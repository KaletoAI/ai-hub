"""How the Wyoming listener reaches the hub. A wrong path or credential here surfaces
in Home Assistant only as a satellite that stays silent.

Run: venv/bin/python -m unittest tests.test_wyoming_hub -v
"""
import os
import sys
import tempfile
import unittest

import httpx
from fastapi import Request
from fastapi.responses import Response

_here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_prev = os.getcwd()
_tmp = tempfile.TemporaryDirectory()
with open(os.path.join(_tmp.name, "config.yaml"), "w") as _f:
    _f.write('api_key: ""\nbackends: []\n')
os.chdir(_tmp.name)
sys.path.insert(0, _here)
try:
    import main
finally:
    os.chdir(_prev)
    _tmp.cleanup()
    del _tmp

B = {"name": "llamaswap-strix", "type": "openai", "url": "http://10.0.0.1:8080", "api_key": "bk"}


def _patch(test, name, value):
    old = getattr(main, name)
    setattr(main, name, value)
    test.addCleanup(setattr, main, name, old)


class WyomingHubTest(unittest.IsolatedAsyncioTestCase):
    async def test_stt_posts_to_the_backend_serving_the_model(self):
        seen = []

        def handler(req):
            seen.append((str(req.url), req.headers.get("authorization"), req.content))
            return httpx.Response(200, json={"text": " Licht an \n"})

        _patch(self, "http_client", httpx.AsyncClient(transport=httpx.MockTransport(handler)))
        _patch(self, "resolve_routes", lambda alias, path: ([(B, "whisper-real")], []))
        text = await main._wyoming_transcribe("whisper", b"RIFFdata", "de")
        self.assertEqual(text, "Licht an")
        url, auth, body = seen[0]
        self.assertEqual(url, "http://10.0.0.1:8080/v1/audio/transcriptions")
        self.assertEqual(auth, "Bearer bk")
        for part in (b"whisper-real", b'name="language"', b"RIFFdata"):
            self.assertIn(part, body)

    async def test_stt_without_backend_says_so(self):
        _patch(self, "resolve_routes", lambda alias, path: ([], []))
        with self.assertRaisesRegex(RuntimeError, "no backend serves whisper"):
            await main._wyoming_transcribe("whisper", b"x", "de")

    async def test_tts_goes_through_the_hubs_own_speech_endpoint(self):
        seen = []

        async def fake_route(path, request: Request, authorization):
            seen.append((path, await request.json(), authorization))
            return Response(b"RIFFwav", media_type="audio/wav")

        _patch(self, "route", fake_route)
        _patch(self, "api_key", "master")
        _patch(self, "image_models", {})
        self.assertEqual(await main._wyoming_synthesize("tts-m", "Hallo"), b"RIFFwav")
        self.assertEqual(seen, [("/v1/audio/speech", {"model": "tts-m", "input": "Hallo"},
                                 "Bearer master")])


if __name__ == "__main__":
    unittest.main()
