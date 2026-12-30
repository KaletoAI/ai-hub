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


class SentenceTest(unittest.TestCase):
    def test_splits_only_at_real_sentence_ends(self):
        done, rest = wyoming.split_sentences("Licht ist aus. Am 3. Januar, z. B. um 8 Uhr, regnet es. Und")
        self.assertEqual(done, ["Licht ist aus.", "Am 3. Januar, z. B. um 8 Uhr, regnet es."])
        self.assertEqual(rest, "Und")

    def test_a_decimal_or_unfinished_end_waits(self):
        self.assertEqual(wyoming.split_sentences("Es sind 21.5"), ([], "Es sind 21.5"))
        self.assertEqual(wyoming.split_sentences("Fertig."), ([], "Fertig."))

    def test_units_and_markup_become_words(self):
        for raw, said in (("**21,5 °C** bei 48 %", "21,5 Grad bei 48 %"),
                          ("-3°C und 12 km/h", "-3 Grad und 12 Kilometer pro Stunde"),
                          ("350 W, 2,4 kWh 💡", "350 Watt, 2,4 Kilowattstunden"),
                          ("z. B. ca. 5 Grad", "zum Beispiel circa 5 Grad"),
                          ("5 Wochen, 3 Minuten", "5 Wochen, 3 Minuten")):
            self.assertEqual(wyoming.speakable(raw), said)


class StreamingTest(unittest.IsolatedAsyncioTestCase):
    FMT = {"rate": 44100, "width": 2, "channels": 1}

    async def asyncSetUp(self):
        self.said, self.closed = [], []
        self.gate = asyncio.Event()

        async def stream(text):
            self.said.append(text)
            try:
                if "kaputt" in text:
                    raise RuntimeError("backend down")
                yield self.FMT, b"\x01\x00" * 10
                if "warten" in text:
                    await self.gate.wait()
                yield self.FMT, b"\x02\x00" * 10
            finally:
                self.closed.append(text)

        async def synthesize(text):
            raise AssertionError("buffered path used")

        self.server = await wyoming.start("127.0.0.1", 0, wyoming.Service(
            transcribe=None, synthesize=synthesize, stream=stream,
            stt_model="s", tts_model="t", languages=["de"]))
        self.reader, self.writer = await asyncio.open_connection(
            "127.0.0.1", self.server.sockets[0].getsockname()[1])

    async def asyncTearDown(self):
        self.writer.close()
        self.server.close()

    async def send(self, type_, text=None):
        await wyoming.write_event(self.writer, type_, {"text": text} if text else None)

    async def recv(self):
        return await asyncio.wait_for(wyoming.read_event(self.reader), 5)

    async def test_first_sentence_plays_before_the_text_is_complete(self):
        await self.send("synthesize-start")
        await self.send("synthesize-chunk", "Licht ist ")
        await self.send("synthesize-chunk", "aus. Noch et")
        types = [(await self.recv())[0] for _ in range(3)]
        self.assertEqual(types, ["audio-start", "audio-chunk", "audio-chunk"])
        await self.send("synthesize-chunk", "was?")
        await self.send("synthesize", "Licht ist aus. Noch etwas?")
        await self.send("synthesize-stop")
        types = [(await self.recv())[0] for _ in range(4)]
        self.assertEqual(types, ["audio-chunk", "audio-chunk", "audio-stop", "synthesize-stopped"])
        self.assertEqual(self.said, ["Licht ist aus.", "Noch etwas?"])

    async def test_streaming_is_announced(self):
        await self.send("describe")
        self.assertIs((await self.recv())[1]["tts"][0]["supports_synthesize_streaming"], True)

    async def test_failure_is_reported_and_the_stream_ends(self):
        with self.assertLogs("wyoming", "WARNING"):
            await self.send("synthesize-start")
            await self.send("synthesize-chunk", "kaputt")
            await self.send("synthesize-stop")
            self.assertEqual((await self.recv())[0], "error")
            self.assertEqual((await self.recv())[0], "synthesize-stopped")

    async def test_hangup_stops_the_backend(self):
        await self.send("synthesize-start")
        await self.send("synthesize-chunk", "bitte warten")
        await self.send("synthesize-stop")
        await self.recv()
        self.writer.close()
        for _ in range(50):
            if self.closed:
                break
            await asyncio.sleep(0.02)
        self.assertEqual(self.closed, ["bitte warten"])


if __name__ == "__main__":
    unittest.main()
