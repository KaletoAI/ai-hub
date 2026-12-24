"""The Wyoming listener is what Home Assistant talks to. Its failures are silent there
(a voice satellite just shows a red ring), so the wire format and the error paths are
pinned here against a real socket."""
import asyncio
import io
import json
import unittest
import wave

import wyoming


def _wav(pcm: bytes, rate: int = 24000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm)
    return buf.getvalue()


class WyomingTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.heard = []
        self.said = []

        async def transcribe(wav_bytes, language):
            with wave.open(io.BytesIO(wav_bytes)) as w:
                self.heard.append((w.getframerate(), w.readframes(w.getnframes()), language))
            return "Licht an"

        async def synthesize(text):
            self.said.append(text)
            if text == "kaputt":
                raise RuntimeError("backend down")
            return _wav(b"\x01\x00" * 5000)

        self.server = await wyoming.start("127.0.0.1", 0, wyoming.Service(
            transcribe=transcribe, synthesize=synthesize,
            stt_model="stt-m", tts_model="tts-m", languages=["de"]))
        port = self.server.sockets[0].getsockname()[1]
        self.reader, self.writer = await asyncio.open_connection("127.0.0.1", port)

    async def asyncTearDown(self):
        self.writer.close()
        self.server.close()

    async def send(self, type_, data=None, payload=b""):
        await wyoming.write_event(self.writer, type_, data, payload)

    async def recv(self):
        return await asyncio.wait_for(wyoming.read_event(self.reader), 5)

    async def test_wire_format_with_inline_and_separate_data(self):
        """Peers may put `data` in the header line or behind it; both must read."""
        body = json.dumps({"text": "a"}).encode()
        self.writer.write(json.dumps({"type": "synthesize", "data_length": len(body)}).encode()
                          + b"\n" + body)
        self.writer.write(b'{"type": "synthesize", "data": {"text": "b"}}\n')
        for _ in range(2):
            while (await self.recv())[0] != "audio-stop":
                pass
        self.assertEqual(self.said, ["a", "b"])

    async def test_describe_names_both_models(self):
        await self.send("describe")
        type_, data, _ = await self.recv()
        self.assertEqual(type_, "info")
        self.assertEqual(data["asr"][0]["models"][0]["name"], "stt-m")
        self.assertEqual(data["asr"][0]["models"][0]["languages"], ["de"])
        self.assertEqual(data["tts"][0]["voices"][0]["name"], "tts-m")
        self.assertTrue(data["asr"][0]["installed"] and data["tts"][0]["installed"])

    async def test_speech_to_text(self):
        fmt = {"rate": 16000, "width": 2, "channels": 1}
        await self.send("transcribe", {"language": "de"})
        await self.send("audio-start", fmt)
        await self.send("audio-chunk", fmt, b"\x02\x00" * 10)
        await self.send("audio-chunk", fmt, b"\x03\x00" * 10)
        await self.send("audio-stop")
        type_, data, _ = await self.recv()
        self.assertEqual((type_, data["text"]), ("transcript", "Licht an"))
        self.assertEqual(self.heard, [(16000, b"\x02\x00" * 10 + b"\x03\x00" * 10, "de")])

    async def test_text_to_speech_streams_the_whole_pcm(self):
        await self.send("synthesize", {"text": "Hallo"})
        type_, data, _ = await self.recv()
        self.assertEqual((type_, data["rate"], data["width"], data["channels"]),
                         ("audio-start", 24000, 2, 1))
        pcm = b""
        while True:
            type_, _, payload = await self.recv()
            if type_ == "audio-stop":
                break
            pcm += payload
        self.assertEqual(pcm, b"\x01\x00" * 5000)

    async def test_backend_failure_is_reported_not_swallowed(self):
        with self.assertLogs("wyoming", "WARNING"):
            await self.send("synthesize", {"text": "kaputt"})
            type_, data, _ = await self.recv()
        self.assertEqual(type_, "error")
        self.assertIn("backend down", data["text"])

    async def test_oversized_frame_closes_the_connection(self):
        with self.assertLogs("wyoming", "WARNING"):
            self.writer.write(b'{"type": "audio-chunk", "payload_length": 999999999}\n')
            self.assertEqual(await asyncio.wait_for(self.reader.read(), 5), b"")

    async def test_endless_recording_is_cut_off(self):
        fmt = {"rate": 16000, "width": 2, "channels": 1}
        old, wyoming.MAX_AUDIO = wyoming.MAX_AUDIO, 100
        self.addCleanup(setattr, wyoming, "MAX_AUDIO", old)
        with self.assertLogs("wyoming", "WARNING"):
            await self.send("audio-start", fmt)
            await self.send("audio-chunk", fmt, b"\x00" * 200)
            self.assertEqual((await self.recv())[0], "error")
        self.assertEqual(self.heard, [])


if __name__ == "__main__":
    unittest.main()
