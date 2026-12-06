"""Offline / unreachable ComfyUI guard for `GET /v1/generations/{alias}/schema`.

Why this fails SILENTLY (Schema-Endpunkt hängt 5 s pro Klasse an ausgeschalteten/
unerreichbaren Backends; Anima-Timeout 10 s):
- `ComfyUIAdapter._field_specs` stores only classes that expose widget constraints;
  link-only classes (e.g. `SaveAudio`) stay in `_node_types` alone, so
  `main._schema_field_specs` treated them as permanently missing on every schema call.
- Every candidate ComfyUI adapter — including disabled (`enabled=False`) and known-down
  (`backend_error`) boxes whose `_oi_cache` was still `None` — was then probed live at
  `/object_info/{cls}` with a 5 s timeout per class, turning one schema GET into a
  12–18 s stall (measured 2026-12-06) that exceeded Anima's 10 s timeout while still
  returning a normal-looking 200 payload.

Run: venv/bin/python -m unittest tests.test_schema_field_specs_offline -v
"""
from contextlib import asynccontextmanager
import os
import sys
import tempfile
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
    import main
finally:
    os.chdir(_prev)
    _tmp.cleanup()
    del _tmp


WF = {"1": {"class_type": "ZonosTTS", "inputs": {"text": "hi"}},
      "2": {"class_type": "SaveAudio", "inputs": {"audio": ["1", 0]}}}
MAPPING = {"text": {"node": "1", "field": "text"}}


class _FakeAdapter:
    def __init__(self, field_specs=None, node_types=None, fetched=None):
        self._field_specs = dict(field_specs or {})
        self._node_types = dict(node_types or {})
        self._fetched = dict(fetched or {})
        self.calls: list[set] = []

    async def field_specs_for(self, classes: set) -> dict:
        self.calls.append(set(classes))
        return dict(self._fetched)


def _ctx() -> adapters.AdapterContext:
    return adapters.AdapterContext(
        auth_headers=lambda b: {}, inflight_inc=lambda b: None,
        inflight_dec=lambda b: None, cost_usd=lambda *a: 0.0,
        source_of=lambda r: "", record_call=lambda **k: None,
        log_enabled=lambda: False,
    )


class TestSchemaFieldSpecsOffline(unittest.IsolatedAsyncioTestCase):
    def _patch_state(self, fake_backends, fake_adapters, healthy=None, errors=None,
                     classes=None):
        def fake_backend_for(name, cand, pool=None):
            src = fake_backends if pool is None else pool
            return next((b for b in src
                         if b.get("name") == name and b.get("enabled", True)
                         and adapters.backend_kind(b) == adapters.cand_kind(cand)), None)

        return (
            patch.object(main, "backends", list(fake_backends)),
            patch.object(main, "backend_adapters", dict(fake_adapters)),
            patch.object(main, "backend_healthy", dict(healthy or {})),
            patch.object(main, "backend_error", dict(errors or {})),
            patch.object(main, "_gen_backend_for", side_effect=fake_backend_for),
            patch.object(adapters, "comfy_schema_classes",
                         return_value=set(classes or {"ZonosTTS", "SaveAudio"})),
        )

    async def test_backend_with_discovery_error_is_not_probed(self):
        b = {"name": "gpu-down", "type": "comfyui", "url": "http://down:8188", "enabled": True}
        bid = main.backend_id(b)
        ad = _FakeAdapter()
        cands = [{"backend": "gpu-down"}]
        p1, p2, p3, p4, p5, p6 = self._patch_state(
            [b], {bid: ad}, healthy={bid: False},
            errors={bid: {"kind": "unreachable", "detail": "ConnectError"}},
        )
        with p1, p2, p3, p4, p5, p6:
            out = await main._schema_field_specs(cands, WF, MAPPING)
        self.assertEqual(out, {})
        self.assertEqual(ad.calls, [])

    async def test_disabled_backend_is_not_probed(self):
        b = {"name": "gpu-off", "type": "comfyui", "url": "http://off:8188", "enabled": False}
        bid = main.backend_id(b)
        ad = _FakeAdapter()
        cands = [{"backend": "gpu-off"}]
        p1, p2, p3, p4, p5, p6 = self._patch_state([b], {bid: ad})
        with p1, p2, p3, p4, p5, p6:
            out = await main._schema_field_specs(cands, WF, MAPPING)
        self.assertEqual(out, {})
        self.assertEqual(ad.calls, [])

    async def test_widgetless_class_in_node_types_skips_live_probe(self):
        b_ok = {"name": "gpu-ok", "type": "comfyui", "url": "http://ok:8188", "enabled": True}
        b_fresh = {"name": "gpu-fresh", "type": "comfyui", "url": "http://fresh:8188", "enabled": True}
        bid_ok, bid_fresh = main.backend_id(b_ok), main.backend_id(b_fresh)
        spec_zonos = {"language": {"choices": ["de", "en"]}}
        ad_ok = _FakeAdapter(
            field_specs={"ZonosTTS": spec_zonos},
            node_types={"ZonosTTS": {"out": ["AUDIO"], "in": {}},
                        "SaveAudio": {"out": [], "in": {"audio": "AUDIO"}}},
        )
        ad_fresh = _FakeAdapter()
        cands = [{"backend": "gpu-ok"}, {"backend": "gpu-fresh"}]
        p1, p2, p3, p4, p5, p6 = self._patch_state(
            [b_ok, b_fresh], {bid_ok: ad_ok, bid_fresh: ad_fresh},
            healthy={bid_ok: True},
        )
        with p1, p2, p3, p4, p5, p6:
            out = await main._schema_field_specs(cands, WF, MAPPING)
        self.assertEqual(out, {"ZonosTTS": spec_zonos})
        self.assertEqual(ad_ok.calls, [])
        self.assertEqual(ad_fresh.calls, [])

    async def test_unpolled_enabled_backend_is_probed_for_unknown_class(self):
        b = {"name": "gpu-boot", "type": "comfyui", "url": "http://boot:8188", "enabled": True}
        bid = main.backend_id(b)
        spec_new = {"voice": {"choices": ["Wolfgang"]}}
        ad = _FakeAdapter(fetched={"NewNode": spec_new})
        cands = [{"backend": "gpu-boot"}]
        p1, p2, p3, p4, p5, p6 = self._patch_state(
            [b], {bid: ad}, classes={"NewNode"},
        )
        with p1, p2, p3, p4, p5, p6:
            out = await main._schema_field_specs(cands, WF, MAPPING)
        self.assertEqual(out, {"NewNode": spec_new})
        self.assertEqual(ad.calls, [{"NewNode"}])


class TestComfyFieldSpecsForAbort(unittest.IsolatedAsyncioTestCase):
    async def test_aborts_after_first_transport_error(self):
        gets: list[str] = []

        class _DeadClient:
            async def get(self, url, timeout=None):
                gets.append(url)
                raise httpx.ConnectError("connection refused")

        @asynccontextmanager
        async def fake_pooled(_ctx):
            yield _DeadClient()

        ad = adapters.ComfyUIAdapter(
            {"name": "gpu-dead", "type": "comfyui", "url": "http://dead:8188"}, _ctx()
        )
        with patch.object(adapters, "_pooled_client", fake_pooled):
            out = await ad.field_specs_for({"ClsA", "ClsB", "ClsC"})
        self.assertEqual(out, {})
        self.assertEqual(len(gets), 1)

    async def test_non_transport_exception_continues_to_remaining_classes(self):
        gets: list[str] = []

        class _WeirdResponse:
            status_code = 200

            def json(self):
                raise ValueError("malformed json")

        class _FlakyParseClient:
            async def get(self, url, timeout=None):
                gets.append(url)
                return _WeirdResponse()

        @asynccontextmanager
        async def fake_pooled(_ctx):
            yield _FlakyParseClient()

        ad = adapters.ComfyUIAdapter(
            {"name": "gpu-weird", "type": "comfyui", "url": "http://weird:8188"}, _ctx()
        )
        with patch.object(adapters, "_pooled_client", fake_pooled):
            out = await ad.field_specs_for({"ClsA", "ClsB", "ClsC"})
        self.assertEqual(out, {})
        self.assertEqual(len(gets), 3)


if __name__ == "__main__":
    unittest.main()
