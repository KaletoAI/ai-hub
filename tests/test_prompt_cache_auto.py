"""Automatic prompt-cache passthrough for translated `/v1/messages` (replaces the
per-backend `prompt_cache` checkbox).

Why this fails SILENTLY: a chat backend serving Claude Code through the Messages
bridge answers either way — with the cache breakpoints dropped it simply bills the
whole context at full price every turn (OpenRouter → Anthropic/Gemini), and nobody sees
an error. The fallback can break just as quietly: a retry that claims a second in-flight
slot (or leaks one), writes a second or a "failed" call-log row, leaks the first 400
into a stream, retries when the client sent no breakpoints, learns from a 400 that had
another cause (caching off for good until restart), or forgets the verdict on a
settings save so every request pays an extra 400 round-trip. An `anthropic` backend
must stay a verbatim passthrough untouched by any of it.

Hermetic: adapters are driven directly against an httpx.MockTransport; the one test
that goes through main.build_backend_adapters imports main from a temp dir and never
touches a store.
"""
import asyncio
import json
import os
import sys
import tempfile
import unittest

import httpx
from starlette.requests import Request

_here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _here)
import adapters  # noqa: E402

CC = {"type": "ephemeral"}
WITH_CC = {"model": "alias", "max_tokens": 10,
           "system": [{"type": "text", "text": "preamble", "cache_control": CC}],
           "messages": [{"role": "user", "content": [
               {"type": "text", "text": "hi", "cache_control": CC}]}]}
WITHOUT_CC = {"model": "alias", "max_tokens": 10,
              "messages": [{"role": "user", "content": [{"type": "text", "text": "hi"}]}]}

PUBLIC = "https://openrouter.test/api"
LAN = "http://192.168.1.50:8080"


def _ok_json(text="retry answer"):
    return httpx.Response(200, json={
        "id": "c1", "object": "chat.completion", "model": "m",
        "choices": [{"index": 0, "finish_reason": "stop",
                     "message": {"role": "assistant", "content": text}}],
        "usage": {"prompt_tokens": 5, "completion_tokens": 2}})


def _ok_sse(text="streamed answer"):
    chunks = [
        {"id": "c1", "object": "chat.completion.chunk", "model": "m",
         "choices": [{"index": 0, "delta": {"role": "assistant", "content": text}}]},
        {"id": "c1", "object": "chat.completion.chunk", "model": "m",
         "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
        {"id": "c1", "object": "chat.completion.chunk", "model": "m", "choices": [],
         "usage": {"prompt_tokens": 5, "completion_tokens": 2}},
    ]
    body = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"
    return httpx.Response(200, content=body.encode(),
                          headers={"content-type": "text/event-stream"})


def _bad(msg="bad request"):
    return httpx.Response(400, json={"error": {"message": msg}})


def _has_cc(body: dict) -> bool:
    return "cache_control" in json.dumps(body)


class _Harness(unittest.TestCase):
    def setUp(self):
        self.sent = []          # outgoing JSON bodies, in order
        self.script = []        # responses to hand out, in order
        self.rows = []          # call-log rows (record_call kwargs)
        self.inflight = {}

        def handler(request):
            self.sent.append(json.loads(request.content))
            return self.script.pop(0)

        self.loop = asyncio.new_event_loop()
        self.client = httpx.AsyncClient(transport=httpx.MockTransport(handler))

        async def record_call(**kw):
            self.rows.append(kw)

        def inc(bid):
            self.inflight[bid] = self.inflight.get(bid, 0) + 1

        def dec(bid):
            self.inflight[bid] = self.inflight.get(bid, 0) - 1

        self.ctx = adapters.AdapterContext(
            auth_headers=lambda b: {}, inflight_inc=inc, inflight_dec=dec,
            cost_usd=lambda *a, **k: 0.0, source_of=lambda r: "test",
            record_call=record_call, log_enabled=lambda: False,
            http_client=lambda: self.client)

    def tearDown(self):
        self.loop.run_until_complete(self.client.aclose())
        self.loop.close()

    def adapter(self, url=PUBLIC, cls=adapters.OpenAIAdapter, type_="openai", **extra):
        return cls({"name": "b1", "type": type_, "url": url, **extra}, self.ctx)

    def call(self, ad, body, stream=False):
        """One client /v1/messages request; returns (status, decoded body)."""
        body = dict(body, stream=True) if stream else body

        async def go():
            raw = Request({"type": "http", "method": "POST", "path": "/v1/messages",
                           "headers": []})
            req = adapters.NormalizedRequest(path="/v1/messages", alias="alias",
                                             real_model="m", body=body, raw=raw,
                                             stream=stream)
            resp = await ad.dispatch(req)
            if hasattr(resp, "body_iterator"):
                parts = [c if isinstance(c, bytes) else c.encode()
                         async for c in resp.body_iterator]
                data = b"".join(parts)
            else:
                data = bytes(resp.body)
            for _ in range(5):                      # let record_call tasks run
                await asyncio.sleep(0)
            return resp.status_code, data.decode("utf-8", "replace")
        return self.loop.run_until_complete(go())

    def assertSettled(self, ad, rows=1):
        self.assertEqual(self.inflight.get(ad.bid, 0), 0, "in-flight slot leaked or double-released")
        self.assertEqual(len(self.rows), rows, "call-log rows")
        self.assertEqual(self.script, [], "an upstream answer was never asked for")


class Rule(_Harness):
    def test_public_url_keeps_breakpoints(self):
        """A vendor URL (OpenRouter) gets the breakpoints — else the whole context
        is billed at full price every turn, silently."""
        ad = self.adapter(PUBLIC)
        self.script = [_ok_json()]
        status, _ = self.call(ad, WITH_CC)
        self.assertEqual(status, 200)
        self.assertEqual(len(self.sent), 1)
        self.assertTrue(_has_cc(self.sent[0]))
        self.assertSettled(ad)

    def test_lan_url_drops_breakpoints(self):
        """A LAN box (no token billing) never sees the part-list shape."""
        ad = self.adapter(LAN)
        self.script = [_ok_json()]
        self.call(ad, WITH_CC)
        self.assertFalse(_has_cc(self.sent[0]))
        self.assertIsInstance(self.sent[0]["messages"][0]["content"], str)
        self.assertSettled(ad)

    def test_stored_prompt_cache_flag_is_ignored(self):
        """The old checkbox value must not override the rule in either direction."""
        ad = self.adapter(LAN, prompt_cache=True)
        self.script = [_ok_json()]
        self.call(ad, WITH_CC)
        self.assertFalse(_has_cc(self.sent[0]))
        ad2 = self.adapter(PUBLIC, prompt_cache=False)
        self.script = [_ok_json()]
        self.call(ad2, WITH_CC)
        self.assertTrue(_has_cc(self.sent[1]))


class Fallback(_Harness):
    def test_400_with_breakpoints_retries_once_and_learns(self):
        """400 → exactly one retry without breakpoints on the same slot, the client
        gets the retry's answer, ONE call-log row (status 200, the body sent last),
        the backend is remembered and the next request goes out plain at once."""
        ad = self.adapter(PUBLIC)
        self.script = [_bad("cache_control not allowed"), _ok_json("retry answer")]
        with self.assertLogs("adapters", level="WARNING") as logs:
            status, data = self.call(ad, WITH_CC)
        self.assertEqual(status, 200)
        self.assertIn("retry answer", data)
        self.assertEqual(len(self.sent), 2)
        self.assertTrue(_has_cc(self.sent[0]))
        self.assertFalse(_has_cc(self.sent[1]))
        self.assertTrue(ad._rejects_cache_control)
        self.assertEqual(len([r for r in logs.output if "b1" in r and "cache_control" in r]), 1)
        self.assertSettled(ad)
        row = self.rows[0]
        self.assertEqual(row["status"], 200)
        self.assertEqual(row["endpoint"], "/v1/messages")
        self.assertNotIn("cache_control", row["request_text"])
        # next request: plain at the first attempt, no retry, no second warning
        self.rows.clear()
        self.script = [_ok_json()]
        status, _ = self.call(ad, WITH_CC)
        self.assertEqual(status, 200)
        self.assertEqual(len(self.sent), 3)
        self.assertFalse(_has_cc(self.sent[2]))
        self.assertSettled(ad)

    def test_retry_keeps_sampling_defaults(self):
        """The retry body is re-derived through _payload — not a bare copy that
        silently loses the backend's sampling defaults."""
        ad = self.adapter(PUBLIC, sampling_defaults={"min_p": 0.05})
        self.script = [_bad(), _ok_json()]
        with self.assertLogs("adapters", level="WARNING"):
            self.call(ad, WITH_CC)
        self.assertEqual(self.sent[0].get("min_p"), 0.05)
        self.assertEqual(self.sent[1].get("min_p"), 0.05)
        self.assertEqual(self.sent[1]["model"], "m")

    def test_400_without_breakpoints_is_not_retried(self):
        """No breakpoints in the client body → nothing to drop, nothing to learn."""
        ad = self.adapter(PUBLIC)
        self.script = [_bad()]
        status, _ = self.call(ad, WITHOUT_CC)
        self.assertEqual(status, 400)
        self.assertEqual(len(self.sent), 1)
        self.assertFalse(ad._rejects_cache_control)
        self.assertSettled(ad)
        self.assertEqual(self.rows[0]["status"], 400)

    def test_retry_also_400_learns_nothing(self):
        """The 400 had another cause: the client gets the (second) 400 and caching
        stays on for this backend."""
        ad = self.adapter(PUBLIC)
        self.script = [_bad("first"), _bad("second")]
        status, data = self.call(ad, WITH_CC)
        self.assertEqual(status, 400)
        self.assertIn("second", data)
        self.assertEqual(len(self.sent), 2)
        self.assertFalse(ad._rejects_cache_control)
        self.assertSettled(ad)
        self.assertEqual(self.rows[0]["status"], 400)

    def test_retry_answering_5xx_learns_nothing(self):
        """A 5xx/429 on the retry does not prove the breakpoints were the problem;
        learning from it would switch caching off until restart."""
        ad = self.adapter(PUBLIC)
        self.script = [_bad(), httpx.Response(503, json={"error": {"message": "busy"}})]
        status, _ = self.call(ad, WITH_CC)
        self.assertEqual(status, 503)
        self.assertFalse(ad._rejects_cache_control)
        self.assertSettled(ad)

    def test_only_400_triggers_a_retry(self):
        ad = self.adapter(PUBLIC)
        for code in (401, 413, 422, 429, 500):
            self.sent.clear()
            self.rows.clear()
            self.script = [httpx.Response(code, json={"error": {"message": "x"}})]
            status, _ = self.call(ad, WITH_CC)
            self.assertEqual(status, code)
            self.assertEqual(len(self.sent), 1, code)
            self.assertSettled(ad)
        self.assertFalse(ad._rejects_cache_control)

    def test_stream_400_at_open_is_retried_before_any_byte(self):
        """Stream: the 400 is known at stream open, so the client sees ONLY the
        retry's stream — one slot, one row (status 200)."""
        ad = self.adapter(PUBLIC)
        self.script = [_bad("no cache_control here"), _ok_sse("streamed answer")]
        with self.assertLogs("adapters", level="WARNING"):
            status, data = self.call(ad, WITH_CC, stream=True)
        self.assertEqual(status, 200)
        self.assertIn("streamed answer", data)
        self.assertNotIn("no cache_control here", data)
        self.assertEqual(len(self.sent), 2)
        self.assertTrue(_has_cc(self.sent[0]))
        self.assertFalse(_has_cc(self.sent[1]))
        self.assertTrue(self.sent[1]["stream"])
        self.assertTrue(self.sent[1]["stream_options"]["include_usage"])
        self.assertTrue(ad._rejects_cache_control)
        self.assertSettled(ad)
        self.assertEqual(self.rows[0]["status"], 200)
        self.assertNotIn("cache_control", self.rows[0]["request_text"])

    def test_stream_retry_also_400(self):
        ad = self.adapter(PUBLIC)
        self.script = [_bad("first"), _bad("second")]
        status, data = self.call(ad, WITH_CC, stream=True)
        self.assertEqual(status, 400)
        self.assertIn("second", data)
        self.assertFalse(ad._rejects_cache_control)
        self.assertSettled(ad)


class AnthropicUntouched(_Harness):
    def test_anthropic_backend_is_verbatim_and_never_retried(self):
        """`type: anthropic` forwards the client body byte-for-byte (breakpoints
        included) and a 400 goes straight back — no bridge retry, nothing learned."""
        ad = self.adapter(PUBLIC, cls=adapters.AnthropicAdapter, type_="anthropic",
                          api_key="k", auth_mode="api_key")
        self.script = [httpx.Response(400, json={"type": "error", "error": {
            "type": "invalid_request_error", "message": "nope"}})]
        status, _ = self.call(ad, WITH_CC)
        self.assertEqual(status, 400)
        self.assertEqual(len(self.sent), 1)
        self.assertEqual(self.sent[0]["system"], WITH_CC["system"])
        self.assertFalse(ad._rejects_cache_control)
        self.assertSettled(ad)


class Survives(_Harness):
    def test_adopt_state_carries_the_verdict_while_the_url_holds(self):
        old = self.adapter(PUBLIC)
        old._rejects_cache_control = True
        same = self.adapter(PUBLIC, max_concurrent=3)
        same.adopt_state(old)
        self.assertTrue(same._rejects_cache_control)
        self.assertFalse(same.keeps_cache_control())
        moved = self.adapter("https://other.test/api")
        moved.adopt_state(old)
        self.assertFalse(moved._rejects_cache_control)

    def test_composite_accounts_carry_their_text_side_verdict(self):
        """NanoGPT/wiro/LU serve chat through an inner text adapter: its verdict
        must ride along with the account's own adopt_state."""
        for cls, type_ in ((adapters.NanoGPTAdapter, "nanogpt"),
                           (adapters.WiroAdapter, "wiro"),
                           (adapters.LuLabsAdapter, "lulabs")):
            old = self.adapter(PUBLIC, cls=cls, type_=type_, api_key="k")
            old._text._rejects_cache_control = True
            new = self.adapter(PUBLIC, cls=cls, type_=type_, api_key="k", max_concurrent=2)
            new.adopt_state(old)
            self.assertTrue(new._text._rejects_cache_control, type_)

    def test_venice_carries_the_verdict(self):
        old = self.adapter(PUBLIC, cls=adapters.VeniceAdapter, type_="venice", api_key="k")
        old._text._rejects_cache_control = True
        new = self.adapter(PUBLIC, cls=adapters.VeniceAdapter, type_="venice", api_key="k",
                           max_concurrent=2)
        new.adopt_state(old)
        self.assertTrue(new._text._rejects_cache_control)

    def test_rebuild_keeps_the_learned_state(self):
        """main.build_backend_adapters (every config reload / backend save): an
        unchanged backend keeps its instance, a changed one adopts the verdict."""
        prev = os.getcwd()
        with tempfile.TemporaryDirectory() as tmp:
            with open(os.path.join(tmp, "config.yaml"), "w") as f:
                f.write('api_key: ""\nbackends: []\n')
            os.chdir(tmp)
            try:
                import main
            finally:
                os.chdir(prev)
        saved = (main.backends, dict(main.backend_adapters))
        try:
            b = {"name": "or", "type": "openai", "url": PUBLIC}
            main.backends = [b]
            main.build_backend_adapters()
            ad = main.backend_adapters["openai:or"]
            ad._rejects_cache_control = True
            main.backends = [dict(b)]                       # reload, same settings
            main.build_backend_adapters()
            self.assertIs(main.backend_adapters["openai:or"], ad)
            main.backends = [dict(b, max_concurrent=4)]     # a save that changes settings
            main.build_backend_adapters()
            fresh = main.backend_adapters["openai:or"]
            self.assertIsNot(fresh, ad)
            self.assertTrue(fresh._rejects_cache_control)
        finally:
            main.backends = saved[0]
            main.backend_adapters.clear()
            main.backend_adapters.update(saved[1])


if __name__ == "__main__":
    unittest.main()
