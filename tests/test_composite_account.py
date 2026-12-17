"""Composite vendor accounts (NanoGPT, Venice, wiro, LU Labs) on ONE generic class,
`adapters.CompositeAccount`.

Why this fails SILENTLY: every case here ends in a plausible answer or a quiet bill.
An account whose type drops out of BILLING_TYPES stops being forced `paid` and is
scheduled before free backends; a refresh that clears the catalog while it is still
pending takes chat and media out of routing for a third of the time, and a failed one
that keeps the callable catalog lets stale metadata validate a paid submit; adopt_state
that carries a snapshot across a key or URL change shows another account's models;
a NanoGPT chat call refused before its first slow snapshot (a restart seeds the routes
from the model cache) breaks working chat; a generate without its own catalog check (NanoGPT's media side skipped it on an EMPTY
catalog) buys a task nobody validated; a ReadTimeout failed over on a chat call buys the
answer twice; a billed media task failed over buys the task twice. The console must show
both sides of the one facet, or "chat works, media catalog empty" is invisible.

Hermetic: every upstream is an httpx.MockTransport (no vendor is contacted); main is
imported from a temp cwd and its state is restored after each test.

Run: venv/bin/python -m unittest tests.test_composite_account -v
"""
import asyncio
import os
import re
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

import httpx

_here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_prev = os.getcwd()
_tmp = tempfile.TemporaryDirectory()
with open(os.path.join(_tmp.name, "config.yaml"), "w") as _f:
    _f.write('api_key: ""\nbackends: []\n')
os.chdir(_tmp.name)
sys.path.insert(0, _here)
try:
    import adapters
    import admin
    import faults
    import main
    import store
finally:
    os.chdir(_prev)
    _tmp.cleanup()
    del _tmp

from fastapi import HTTPException                      # noqa: E402
from fastapi.responses import Response                 # noqa: E402
from starlette.requests import Request                 # noqa: E402

import logging                                          # noqa: E402
logging.getLogger("main").setLevel(logging.CRITICAL)


def _cat(*ids):
    return {mid: {"id": mid} for mid in ids}


# Per vendor: the class, its media endpoint for a generation, a snapshot with BOTH
# sides, the paths its text side serves and an extra adopt-identity key.
VENDORS = {
    "nanogpt": dict(cls=adapters.NanoGPTAdapter, endpoint="images", by_path=True,
                    snapshot={"text": _cat("chat-m"), "tts": _cat("tts-m"),
                              "embedding": _cat("emb-m"), "images": _cat("img-m"),
                              "video": _cat("vid-m"), "3d": {}},
                    sides={"chat": 3, "media": 2}),
    "venice": dict(cls=adapters.VeniceAdapter, endpoint="images", by_path=True,
                   snapshot={"text": _cat("chat-m"), "tts": _cat("tts-m"),
                             "embedding": _cat("emb-m"), "speech": _cat("tts-m"),
                             "images": _cat("img-m"), "video": _cat("vid-m")},
                   sides={"chat": 3, "media": 3}),
    "wiro": dict(cls=adapters.WiroAdapter, endpoint="image", by_path=False,
                 snapshot={"text": _cat("chat-m"), "image": _cat("img-m"),
                           "speech": _cat("sp-m")},
                 sides={"chat": 1, "media": 2}, extra_key="media_url"),
    "lulabs": dict(cls=adapters.LuLabsAdapter, endpoint="image", by_path=False,
                   snapshot={"text": _cat("chat-m"), "image": _cat("img-m")},
                   sides={"chat": 1, "media": 1}),
}


def _chat_ok():
    return httpx.Response(200, json={
        "id": "c1", "object": "chat.completion", "model": "m",
        "choices": [{"index": 0, "finish_reason": "stop",
                     "message": {"role": "assistant", "content": "hi"}}],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1}})


class _Upstream:
    """A fake vendor: records every request; `handler` decides the answer."""

    def __init__(self, handler=None):
        self.requests = []
        self.handler = handler or (lambda request: _chat_ok())

    async def __call__(self, request):
        self.requests.append(request)
        out = self.handler(request)
        if asyncio.iscoroutine(out):
            out = await out
        return out


def _ctx(client):
    async def record_call(**kw):
        return None
    return adapters.AdapterContext(
        auth_headers=lambda b: {"Authorization": "Bearer k"}, inflight_inc=lambda bid: None,
        inflight_dec=lambda bid: None, cost_usd=lambda *a, **k: 0.0,
        source_of=lambda r: "test", record_call=record_call, log_enabled=lambda: False,
        http_client=lambda: client)


def _backend(kind, **extra):
    return {"name": "acct", "type": kind, "url": "https://vendor.test/api",
            "api_key": "key-1", **extra}


class _Async(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.up = _Upstream()
        self.client = httpx.AsyncClient(transport=httpx.MockTransport(self.up))

    async def asyncTearDown(self):
        await self.client.aclose()

    def make(self, kind, **extra):
        return VENDORS[kind]["cls"](_backend(kind, **extra), _ctx(self.client))

    def chat(self, path, model):
        body = ({"model": model, "messages": [{"role": "user", "content": "hi"}]}
                if "chat" in path else {"model": model, "input": "hi"})
        raw = Request({"type": "http", "method": "POST", "path": path, "headers": []})
        return adapters.NormalizedRequest(path=path, alias=model, real_model=model, body=body,
                                          raw=raw)


class Registry(unittest.TestCase):
    def test_every_composite_type_bills_and_is_forced_paid(self):
        """Drop one class flag and the type silently leaves the billing set: main stops
        forcing `paid`, and the scheduler puts a per-request vendor before free boxes."""
        for kind, spec in VENDORS.items():
            with self.subTest(kind=kind):
                self.assertIs(adapters.ADAPTERS[kind], spec["cls"])
                self.assertTrue(issubclass(spec["cls"], adapters.CompositeAccount))
                for types_ in (adapters.GEN_TYPES, adapters.CLOUD_TYPES,
                               adapters.BILLING_TYPES, adapters.DYNAMIC_CATALOG_TYPES):
                    self.assertIn(kind, types_)
        keys = ("backends", "config_backends", "backend_hosts", "host_backends",
                "backend_host_row", "host_rows", "_route_index", "_llm_backends",
                "_gen_backends", "_backend_names")
        saved = {k: getattr(main, k) for k in keys if hasattr(main, k)}
        try:
            main.config_backends = [_backend(k, paid=False) for k in VENDORS]
            with patch.object(store, "is_active", lambda: False):
                main.rebuild_backends()
            self.assertEqual({b["type"]: b["paid"] for b in main.backends},
                             {k: True for k in VENDORS})
        finally:
            for k, v in saved.items():
                setattr(main, k, v)


class Discovery(_Async):
    async def test_pending_refresh_keeps_the_snapshot_failed_one_clears_callables(self):
        """Pending: the LAST COMPLETE snapshot stays published (clearing at the start took
        chat and media out of routing). Failed: callable catalogs clear on the account and
        on both sides; only the console's display copy of the media survives."""
        for kind, spec in VENDORS.items():
            with self.subTest(kind=kind):
                gate = asyncio.Event()

                async def slow(request):
                    await gate.wait()
                    return httpx.Response(500, json={"error": "down"})
                self.up.handler = slow
                ad = self.make(kind)
                ad._publish_catalogs(dict(spec["snapshot"]))
                published = ad.model_catalogs
                media = {k: v for k, v in spec["snapshot"].items() if k in ad.mod.ENDPOINTS}
                task = asyncio.ensure_future(ad.discover(self.client))
                for _ in range(200):
                    if self.up.requests:
                        break
                    await asyncio.sleep(0.005)
                self.assertTrue(self.up.requests)
                self.assertIs(ad.model_catalogs, published)          # still pending
                self.assertEqual(ad.side_counts(), spec["sides"])
                gate.set()
                with self.assertRaises(Exception):
                    await task
                self.assertEqual(ad.model_catalogs, {})
                self.assertEqual(ad._text.model_catalogs, {})
                self.assertEqual(ad._media.model_catalogs, {})
                self.assertEqual(ad.display_media_catalogs, media)
                self.assertEqual(ad.side_counts(), {"chat": 0, "media": 0})
                self.up.requests.clear()

    async def test_venice_account_info_failure_never_takes_the_catalogs_down(self):
        """The tenth GET (rate limits / billing) is optional: a refused or broken one
        marks the billing unknown with an error, and the nine catalogs still publish."""
        from tests.test_venice_adapter import CATALOGS
        for failure in ("connect", "500"):
            with self.subTest(failure=failure):
                def handler(request, failure=failure):
                    if request.url.path.endswith("/api_keys/rate_limits"):
                        if failure == "connect":
                            raise httpx.ConnectError("refused")
                        return httpx.Response(500, json={})
                    return httpx.Response(200, json={"data": CATALOGS[request.url.params["type"]]})
                self.up.handler = handler
                ad = self.make("venice")
                caps = await ad.discover(self.client)
                self.assertIn("chat", caps.models)
                self.assertIn("image", ad.model_catalogs["images"])
                self.assertEqual(ad.account_info["state"], "unknown")
                self.assertEqual(ad.account_info["error"],
                                 "unavailable" if failure == "connect" else "HTTP 500")
                self.assertEqual(sum(r.url.path.endswith("/rate_limits")
                                     for r in self.up.requests), 1)
                self.up.requests.clear()


class Adopt(_Async):
    def _old(self, kind):
        old = self.make(kind)
        old._publish_catalogs(dict(VENDORS[kind]["snapshot"]))
        old._text._rejects_cache_control = True
        return old

    async def test_same_account_carries_catalogs_and_the_cache_verdict(self):
        for kind, spec in VENDORS.items():
            with self.subTest(kind=kind):
                new = self.make(kind, max_concurrent=3)
                new.adopt_state(self._old(kind))
                self.assertEqual(set(new.model_catalogs), set(spec["snapshot"]))
                self.assertEqual(new.side_counts(), spec["sides"])
                self.assertTrue(new._text.model_catalogs)
                self.assertTrue(new._media.model_catalogs)
                self.assertTrue(new._text._rejects_cache_control)

    async def test_another_account_carries_nothing(self):
        """A changed key/URL (wiro: also media_url) is another account: its snapshot
        must not show — nor validate — the old one's models. The cache verdict follows
        the account too, except on Venice, where it has always followed the URL alone."""
        for kind, spec in VENDORS.items():
            changes = [{"url": "https://other.test/api"}, {"api_key": "key-2"}]
            if spec.get("extra_key"):
                changes.append({spec["extra_key"]: "https://media.other.test"})
            for change in changes:
                with self.subTest(kind=kind, change=change):
                    new = self.make(kind, **change)
                    new.adopt_state(self._old(kind))
                    self.assertEqual(new.model_catalogs, {})
                    self.assertEqual(new.display_media_catalogs, {})
                    url_only = kind == "venice" and "url" not in change
                    self.assertEqual(new._text._rejects_cache_control, url_only)


class Generate(_Async):
    async def test_missing_model_and_empty_catalog_are_refused_before_any_request(self):
        """No upstream request at all: the refusal comes from the account's own snapshot.
        NanoGPT's media side skipped its check on an EMPTY catalog."""
        for kind, spec in VENDORS.items():
            for snapshot, model in ((spec["snapshot"], "not-listed"), ({}, "img-m")):
                with self.subTest(kind=kind, empty=not snapshot):
                    ad = self.make(kind)
                    ad._publish_catalogs(dict(snapshot))
                    req = adapters.NormalizedRequest(
                        path="/v1/generations", alias="a", real_model=model,
                        inputs={"prompt": "x"}, cloud={"endpoint": spec["endpoint"]})
                    with self.assertRaises(ad.mod.INPUT_ERROR):
                        await ad.generate(req)
                    self.assertEqual(self.up.requests, [])

    async def test_nanogpt_media_side_refuses_an_empty_catalog_itself(self):
        media = adapters.NanoGPTMediaAdapter(_backend("nanogpt"), _ctx(self.client))
        req = adapters.NormalizedRequest(path="/v1/generations", alias="a",
                                         real_model="img-m", inputs={"prompt": "x"},
                                         cloud={"endpoint": "images"})
        with self.assertRaises(adapters.nanogpt.INPUT_ERROR):
            await media.generate(req)
        self.assertEqual(self.up.requests, [])


class ChatGate(_Async):
    """Each vendor's text-side gate exactly as before the generic class:
    wiro / LU: 503 before a snapshot, chat paths and chat ids only (400 otherwise);
    Venice: the path picks the catalog, an id outside it is a 400 — also before the first
    snapshot, where a `models_extra` id is still forwarded; NanoGPT: no gate at all —
    after a restart its route index is seeded from the persisted model cache, so a chat
    call arrives BEFORE the first (slow) snapshot and must be forwarded, not refused."""

    async def test_before_the_first_snapshot(self):
        for kind in ("wiro", "lulabs"):
            with self.subTest(kind=kind):
                with self.assertRaises(HTTPException) as cm:
                    await self.make(kind).dispatch(self.chat("/v1/chat/completions", "chat-m"))
                self.assertEqual(cm.exception.status_code, 503)
                self.assertIn("Retry-After", cm.exception.headers)
        self.assertEqual(self.up.requests, [])
        with self.assertRaises(HTTPException) as cm:
            await self.make("venice").dispatch(self.chat("/v1/chat/completions", "chat-m"))
        self.assertEqual(cm.exception.status_code, 400)
        self.assertEqual(self.up.requests, [])
        resp = await self.make("venice", models_extra="extra-m").dispatch(
            self.chat("/v1/chat/completions", "extra-m"))
        self.assertEqual((resp.status_code, len(self.up.requests)), (200, 1))
        self.up.requests.clear()
        for path, model in (("/v1/chat/completions", "chat-m"), ("/v1/embeddings", "emb-m")):
            with self.subTest(kind="nanogpt", path=path):
                resp = await self.make("nanogpt").dispatch(self.chat(path, model))
                self.assertEqual(resp.status_code, 200)
                self.assertEqual(len(self.up.requests), 1)
                self.assertTrue(self.up.requests[0].url.path.endswith(path))
                self.up.requests.clear()

    async def test_non_chat_ids_and_paths_are_the_clients_400(self):
        for kind, spec in VENDORS.items():
            if kind == "nanogpt":
                continue                       # no gate: see the class docstring
            ad = self.make(kind)
            ad._publish_catalogs(dict(spec["snapshot"]))
            refused = [("/v1/chat/completions", "img-m")]
            if spec["by_path"]:
                refused += [("/v1/chat/completions", "tts-m"), ("/v1/embeddings", "chat-m"),
                            ("/v1/audio/speech", "emb-m")]
            else:
                refused += [("/v1/embeddings", "chat-m"), ("/v1/audio/speech", "chat-m")]
            for path, model in refused:
                with self.subTest(kind=kind, path=path, model=model):
                    with self.assertRaises(HTTPException) as cm:
                        await ad.dispatch(self.chat(path, model))
                    self.assertEqual(cm.exception.status_code, 400)
            self.assertEqual(self.up.requests, [])

    async def test_text_side_paths_reach_the_vendor(self):
        for kind, spec in VENDORS.items():
            ad = self.make(kind)
            ad._publish_catalogs(dict(spec["snapshot"]))
            allowed = [("/v1/chat/completions", "chat-m")]
            if spec["by_path"]:
                allowed.append(("/v1/embeddings", "emb-m"))
            for path, model in allowed:
                with self.subTest(kind=kind, path=path):
                    self.up.requests.clear()
                    resp = await ad.dispatch(self.chat(path, model))
                    self.assertEqual(resp.status_code, 200)
                    self.assertEqual(len(self.up.requests), 1)
                    self.assertTrue(self.up.requests[0].url.path.endswith(path))


class _Second:
    def __init__(self):
        self.calls = 0

    async def dispatch(self, req):
        self.calls += 1
        return Response(b"{}", status_code=200)


class ChatReadTimeoutIsNotBoughtTwice(unittest.TestCase):
    """Through main._dispatch_over (as tests/test_chat_dispatch.py does for paid
    backends): the composite's `paid` comes from main.rebuild_backends, its text side's
    upstream times out on the read — 504, and the next candidate is never asked."""

    def test_read_timeout_is_a_504_without_failover(self):
        keys = ("backends", "config_backends", "backend_adapters", "backend_hosts",
                "host_backends", "backend_host_row", "host_rows", "hosts_meta",
                "_route_index", "_llm_backends", "_gen_backends", "_backend_names")
        for kind, spec in VENDORS.items():
            with self.subTest(kind=kind):
                saved = {k: getattr(main, k) for k in keys if hasattr(main, k)}
                faults._DB_PATH = None
                faults._MEM.clear()

                def handler(request):
                    raise httpx.ReadTimeout("no answer")
                client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
                try:
                    free = {"name": "local", "type": "openai", "url": "http://192.168.8.35:8080"}
                    main.config_backends = [_backend(kind), free]
                    with patch.object(store, "is_active", lambda: False):
                        main.rebuild_backends()
                    acct = next(b for b in main.backends if b["type"] == kind)
                    local = next(b for b in main.backends if b["type"] == "openai")
                    self.assertTrue(acct["paid"])
                    ad = spec["cls"](acct, _ctx(client))
                    ad._publish_catalogs({**spec["snapshot"], "text": _cat("chat-m", "m")})
                    second = _Second()
                    main.backend_adapters = {main.backend_id(acct): ad,
                                             main.backend_id(local): second}
                    main.hosts_meta = {}
                    request = types.SimpleNamespace(state=types.SimpleNamespace(),
                                                    headers={}, client=None)
                    with self.assertRaises(HTTPException) as cm:
                        asyncio.run(main._dispatch_over(
                            [(acct, "m"), (local, "m")], "/v1/chat/completions", "tool",
                            {"model": "tool", "messages": [{"role": "user", "content": "x"}]},
                            request))
                    self.assertEqual(cm.exception.status_code, 504)
                    self.assertEqual(second.calls, 0)
                finally:
                    asyncio.run(client.aclose())
                    for k, v in saved.items():
                        setattr(main, k, v)
                    faults._MEM.clear()


class _Billing:
    """A composite media side stand-in: creates (bills) a vendor task, then fails."""

    def __init__(self, kind):
        self.kind, self.calls = kind, 0

    async def generate(self, req):
        self.calls += 1
        req.cloud_trace.update({"backend": "a", "cloud": self.kind,
                                "cloud_task_id": f"task-{self.calls}", "endpoint": "x"})
        raise TimeoutError("task not finished within max_wait")

    async def cancel(self, job_id=""):
        return None


class BilledMediaTaskIsFinal(unittest.TestCase):
    """The harness of tests/test_run_job_failover.py, with REAL composite accounts whose
    media side bills and then fails: no self-retry, no second candidate."""

    from tests.test_run_job_failover import RunJobExecFailover as _H
    setUp, tearDown = _H.setUp, _H.tearDown
    del _H

    def test_no_failover_after_a_billed_task(self):
        for kind, spec in VENDORS.items():
            with self.subTest(kind=kind):
                self.jobs.failed = self.jobs.completed = None
                ads, cands = {}, []
                for name in ("a", "b"):
                    b = {"name": name, "type": kind, "self_retries": 2, "url": "https://v.test"}
                    ad = spec["cls"](b, main.adapter_ctx)
                    ad._publish_catalogs(dict(spec["snapshot"]))
                    ad._media = _Billing(kind)
                    ads[f"{kind}:{name}"] = ad
                    cands.append((b, {"backend": name, "model": "img-m",
                                      kind: {"endpoint": spec["endpoint"]}}))
                main.backend_adapters.update(ads)
                asyncio.run(main._run_job(
                    "job1", "alias1", cands,
                    lambda b, c: types.SimpleNamespace(
                        slot_held=False, cloud_trace={}, real_model=c["model"],
                        cloud=c[kind], job_id="job1")))
                self.assertEqual(ads[f"{kind}:a"]._media.calls, 1)
                self.assertEqual(ads[f"{kind}:b"]._media.calls, 0)
                self.assertIsNone(self.jobs.completed)
                self.assertIn("task-1", self.jobs.failed["msg"])
                main.backend_adapters.clear()


from tests import test_ui_form_validation as _ufv    # noqa: E402  (module, not its classes)


class NanoGPTPreflightBeforeFirstSnapshot(_ufv._Fixture):
    """main's "not discovered yet" preflight covered venice/wiro/lulabs only: a NanoGPT
    alias with no snapshot fell through to a job its adapter then refused (a 400 that
    blamed the client for the gateway's state). Now 503 + Retry-After, no job, no call."""

    def test_alias_before_first_catalog_is_retryable(self):
        import nanogpt
        backend = {"name": "nano", "type": "nanogpt", "url": "https://provider.test/api",
                   "paid": True, "max_concurrent": 1}
        ad = adapters.make_adapter(backend, main.adapter_ctx)
        for key, value in {
            "backends": [backend], "backend_adapters": {"nanogpt:nano": ad},
            "backend_models": {"nanogpt:nano": set()}, "backend_healthy": {"nanogpt:nano": True},
            "backend_inflight": {}, "image_models": {}, "virtual_models": {},
            "gen_speed": {}, "gen_exec_faults": {}, "gen_progress": {}, "_backend_names": set(),
            "_llm_backends": [], "_gen_backends": [], "_route_index": {},
        }.items():
            p = patch.object(main, key, value)
            p.start()
            self.addCleanup(p.stop)
        main.rebuild_route_index()
        store.upsert("pics", [nanogpt.candidate_for("nano", "img-m", "images")])
        sent = []
        with patch.object(httpx.AsyncClient, "send", side_effect=lambda *a, **k: sent.append(a)):
            r = self.c.post("/v1/generations", json={"model": "pics", "prompt": "x",
                                                     "output": {"mode": "sync"}})
        self.assertEqual(r.status_code, 503, r.text)
        self.assertIn("retry-after", r.headers)
        self.assertEqual(sent, [])


class Console(unittest.TestCase):
    """One facet, one id — two clearly headed sides, and the per-side counts."""

    def test_form_heads_chat_and_media_and_renders_every_field(self):
        for kind in VENDORS:
            with self.subTest(kind=kind):
                html = admin._facet_form({"name": "acct", "type": kind}, {"name": "acct"})
                chat = html.index('data-side="chat"><legend>Chat</legend>')
                media = html.index('data-side="media"><legend>Media</legend>')
                self.assertLess(chat, html.index('name="decision_models"'))
                self.assertLess(html.index('name="decision_models"'), media)
                self.assertLess(media, html.index('name="cloud_max_wait"'))
                self.assertEqual(html.count("<fieldset"), html.count("</fieldset>"))
                self.assertIn('name="groups" value="core models llm sampling cloud"', html)
        plain = admin._facet_form({"name": "x", "type": "openai"}, {"name": "x"})
        self.assertNotIn('data-side="chat"', plain)

    def _live(self, kind, chat, media):
        return {"name": "acct", "type": kind, "enabled": True, "healthy": True,
                "url": "https://vendor.test", "models": chat + media,
                "catalog_sides": {"chat": chat, "media": media}}

    def test_status_and_table_show_each_side(self):
        for kind in VENDORS:
            with self.subTest(kind=kind):
                fac = {"name": "acct", "type": kind}
                status = admin._facet_status(self._live(kind, 4, 0), fac)
                self.assertIn('class="badge ok"', status)
                self.assertIn("Chat: 4 models", status)
                self.assertIn('class="badge warn"', status)
                self.assertIn("Media: 0 models", status)
                self.assertNotIn("chat 4 models · media 0 models", status)   # not twice
                table = admin._backends_table(
                    [{"name": "acct", "facets": [fac]}],
                    {admin._bid(fac): self._live(kind, 4, 7)}, "")
                self.assertEqual(len(re.findall(r'class="ffacet (?:ok|bad|warn|off)"', table)), 1)  # ONE sign
                self.assertIn("chat 4 models · media 7 models", table)

    def test_main_publishes_the_counts_of_the_live_snapshot(self):
        for kind, spec in VENDORS.items():
            with self.subTest(kind=kind):
                b = _backend(kind)
                ad = spec["cls"](b, main.adapter_ctx)
                ad._publish_catalogs(dict(spec["snapshot"]))
                with patch.dict(main.backend_adapters, {main.backend_id(b): ad}):
                    self.assertEqual(main._cloud_info(b)["catalog_sides"], spec["sides"])
        meshy = {"name": "m", "type": "meshy"}
        self.assertNotIn("catalog_sides", main._cloud_info(meshy))


if __name__ == "__main__":
    unittest.main()
