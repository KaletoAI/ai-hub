"""Managed hosts in the store and in main: entries, attached backends, lookups via `host`.

Why this file exists (every case fails SILENTLY):
- The provider's API token is stored ONCE per provider (`provider_token_<kind>`): a
  token in PLAINTEXT (a dict through `set_settings` is never encrypted, R-W10) or in
  `get_settings()` (the Server tab, the startup overlay) just sits there readable;
  a save that does not reach the running controllers leaves them on the old token; and
  the startup migration must move the first READABLE per-host token to its provider and
  strip every per-host copy — once, idempotently.
- The controller set follows the store: a host whose entry is gone while its instance
  runs must keep its controller (else the instance bills with nobody to stop it), and a
  host with an unknown provider must be SHOWN but never driven — and must not take the
  whole backend rebuild down with it (Ruling M4).
- A config-defined backend naming a managed host is NOT attached (R-K3): its store copy
  would be written on every start/stop and override the config wholesale.
- `local_port` is the gateway's end of the tunnel forward and the backend's URL: a port
  that changes on a Save or a rename moves the backend's URL under running jobs, and two
  services on one port make sshrun refuse the WHOLE tunnel.
- The routing gate and the health view resolve backend → host → controller → service
  (R-W7): a lookup by backend name finds nothing and routes a job onto a box whose
  models are still downloading.
- `bootstrap_template` "auto" (Ruling M5): a fixed `comfy-ui` default gave every
  vLLM-only host the template's ComfyUI and its bundled models.

Run: /home/dev/projekte/ai-hub/venv/bin/python -m unittest tests.test_managed_hosts -v
"""
import asyncio
import json
import os
import shutil
import sqlite3
import sys
import tempfile
import types
import unittest

_here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_prev = os.getcwd()
_tmp = tempfile.TemporaryDirectory()
with open(os.path.join(_tmp.name, "config.yaml"), "w") as _f:
    _f.write('api_key: ""\nbackends: []\n')
os.chdir(_tmp.name)
sys.path.insert(0, _here)
try:
    import main
    import store
    import hostctl
    import thunder
finally:
    os.chdir(_prev)
    _tmp.cleanup()
    del _tmp

from fastapi.testclient import TestClient  # noqa: E402
from tests.fakes import FakeThunder  # noqa: E402
from tests import test_hostctl as th  # noqa: E402

TOKEN = "thunder-SECRET-token-123"


def _host(provider="thunder", **opts):
    return {"provider": provider, "options": dict({"gpu_type": "a6000"}, **opts)}


class _StoreCase(unittest.TestCase):
    """A fresh store per test and main's host globals restored afterwards."""

    NAMES = ("backends", "config_backends", "host_controllers", "_host_tasks",
             "_hosts_booted", "jobs_cfg", "managed_hosts", "_host_errors",
             "_host_not_attachable", "_host_attached", "_not_attach_warned",
             "_host_warned", "_host_error_warned", "backend_hosts", "host_backends",
             "hosts_meta")

    def setUp(self):
        m = main
        self._saved = {n: getattr(m, n) for n in self.NAMES}
        for n in ("_not_attach_warned", "_host_warned", "_host_error_warned"):
            setattr(m, n, set())                # "warned once" starts afresh per test
        self._saved_store = (store._DB_PATH, store._active, store._MASTER_KEY)
        self.tmp = tempfile.mkdtemp(prefix="managed-hosts-")
        self.addCleanup(shutil.rmtree, self.tmp, True)
        store._MASTER_KEY = os.urandom(32)
        store.init(os.path.join(self.tmp, "store.db"))
        m.host_controllers = {}
        m._host_tasks = {}
        m._hosts_booted = False
        m.managed_hosts = {}
        m._host_errors = {}
        m._host_not_attachable = {}
        m._host_attached = {}
        m.config_backends = []
        m.backends = []
        m.jobs_cfg = dict(m.jobs_cfg, store_path=os.path.join(self.tmp, "store.db"))
        store.set_provider_token("thunder", TOKEN)      # once per provider, every host

    def tearDown(self):
        for n, v in self._saved.items():
            setattr(main, n, v)
        store._DB_PATH, store._active, store._MASTER_KEY = self._saved_store

    @staticmethod
    def comfy(name="comfy", host="vm1", **kw):
        return dict({"name": name, "type": "comfyui", "url": "http://placeholder",
                     "host": host}, **kw)

    @staticmethod
    def llm(name="vllm", host="vm1", **kw):
        return dict({"name": name, "type": "openai", "url": "http://placeholder",
                     "host": host, "svc_start": "serve --port 8000"}, **kw)

    def live(self, name, btype="comfyui"):
        return next(b for b in main.backends
                    if b["name"] == name and b.get("type", "openai") == btype)


class StoreEncryption(_StoreCase):
    def raw(self, key):
        with sqlite3.connect(store._DB_PATH) as c:
            row = c.execute("SELECT value_json FROM settings WHERE key=?", (key,)).fetchone()
        return None if row is None else row[0]

    def test_provider_token_encrypted_at_rest_and_never_in_get_settings(self):
        raw = self.raw("provider_token_thunder")
        self.assertNotIn(TOKEN, raw)
        self.assertTrue(json.loads(raw).startswith("enc:"))
        self.assertEqual(store.get_provider_token("thunder"), TOKEN)
        # the Server tab / startup overlay read ALL settings: no token, not even the key
        self.assertNotIn(TOKEN, json.dumps(store.get_settings()))
        self.assertNotIn("provider_token_thunder", store.get_settings())
        with self.assertRaises(ValueError):          # never seeded like a plain setting
            store.setdefault_setting("provider_token_x", "t")
        # "" removes it; an unknown provider has none
        store.set_provider_token("thunder", "")
        self.assertIsNone(self.raw("provider_token_thunder"))
        self.assertEqual(store.get_provider_token("thunder"), "")
        self.assertEqual(store.get_provider_token("runpod"), "")

    def test_share_sha_cache_never_in_get_settings(self):
        """Model sources (review-2 I-2): `modelsrc_sha` grows with the share — one row
        per hashed file — so the "all settings" readers (Server tab, startup overlay)
        must not parse it; its own accessor still reads it."""
        rec = {"host": "src@share", "files": {"models/vae/a.st": [3, "ab" * 32]}}
        store.set_settings({"modelsrc_host": "src@share", "modelsrc_sha": rec})
        self.assertNotIn("modelsrc_sha", store.get_settings())
        self.assertEqual(store.get_settings()["modelsrc_host"], "src@share")
        self.assertEqual(store.get_setting("modelsrc_sha"), rec)
        main._modelsrc_obj = None
        try:
            self.assertEqual(main._share_sha_files(), rec["files"])
        finally:
            main._modelsrc_obj = None

    def test_host_entries_carry_no_token(self):
        store.set_managed_host("vm1", dict(_host(), api_key="per-host-SECRET"))
        self.assertNotIn("per-host-SECRET", self.raw("managed_hosts"))
        got = store.get_managed_hosts()
        self.assertNotIn("api_key", got["vm1"])
        self.assertEqual(got["vm1"]["options"], {"gpu_type": "a6000"})
        got["vm1"]["options"]["x"] = 1                # a copy: nothing written back
        self.assertNotIn("x", store.get_managed_hosts()["vm1"]["options"])

    def test_upsert_and_delete(self):
        store.set_managed_host("vm1", _host())
        store.set_managed_host("vm2", _host())
        store.set_managed_host("vm1", None)
        self.assertEqual(list(store.get_managed_hosts()), ["vm2"])
        store.set_managed_host("gone", None)                 # deleting nothing is fine
        self.assertEqual(list(store.get_managed_hosts()), ["vm2"])

    def test_unreadable_setting_reads_empty(self):
        store.set_settings({"managed_hosts": ["garbage"]})
        with self.assertLogs("store", "WARNING"):
            self.assertEqual(store.get_managed_hosts(), {})


class ControllerSync(_StoreCase):
    def test_create_keep_and_attach(self):
        store.set_managed_host("vm1", _host())
        store.upsert_backend(self.comfy())
        store.upsert_backend(self.llm())
        store.upsert_backend({"name": "far", "type": "openai", "url": "http://10.0.0.9:8000"})
        main.rebuild_backends()
        c = main.host_controllers["vm1"]
        self.assertIsInstance(c, hostctl.Controller)
        self.assertEqual((c.name, c.kind, c.host["api_key"]), ("vm1", "thunder", TOKEN))
        self.assertEqual(sorted(c.service_bids()), ["comfyui:comfy", "openai:vllm"])
        comfy, vllm = self.live("comfy"), self.live("vllm", "openai")
        # the services ARE the live backend dicts (the controller reads the current ones)
        self.assertTrue(any(x is comfy for x in c.services))
        # remote port from the profile, local port assigned, URL derived — all persisted
        self.assertEqual((comfy["remote_port"], vllm["remote_port"]), (8188, 8000))
        for b in (comfy, vllm):
            self.assertTrue(18100 <= b["local_port"] <= 18999)
            self.assertEqual(b["url"], f"http://127.0.0.1:{b['local_port']}")
            row = store.get_backend(b["name"], b["type"])
            self.assertEqual((row["local_port"], row["remote_port"], row["url"]),
                             (b["local_port"], b["remote_port"], b["url"]))
        self.assertNotEqual(comfy["local_port"], vllm["local_port"])
        # a rebuild keeps the INSTANCE and hands it the new dicts
        main.rebuild_backends()
        self.assertIs(main.host_controllers["vm1"], c)
        self.assertTrue(any(x is self.live("comfy") for x in c.services))
        # a new provider token reaches the running controller at once (no rebuild)
        self.assertEqual(main.save_provider_token("thunder", "new-tok"), "")
        self.assertEqual(c.host["api_key"], "new-tok")

    def test_host_without_backends_and_backend_on_no_managed_host(self):
        store.set_managed_host("vm1", _host())
        store.upsert_backend(self.comfy(host="k12"))           # a plain box, not managed
        main.rebuild_backends()
        self.assertEqual(main.host_controllers["vm1"].services, [])
        self.assertNotIn("local_port", self.live("comfy"))
        self.assertEqual(self.live("comfy")["url"], "http://placeholder")

    def test_remove_only_when_off_and_idle(self):
        store.set_managed_host("vm1", _host())
        main.sync_host_controllers()
        c = main.host_controllers["vm1"]
        store.set_managed_host("vm1", None)
        c.state.phase = "ready"
        with self.assertLogs("main", "WARNING") as cm:
            main.sync_host_controllers()
            main.sync_host_controllers()
        self.assertIs(main.host_controllers["vm1"], c)
        self.assertEqual(len([x for x in cm.output if "entry removed" in x]), 1)
        self.assertIn("vm1", main.host_names())               # still shown
        c.state.phase = "off"
        c._op = "starting"                                     # a start is off until created
        main.sync_host_controllers()                           # (warned once already)
        self.assertIs(main.host_controllers["vm1"], c)
        c._op = None
        c.state.pending_snapshot = "s7"                        # the watcher still rotates
        main._host_warned.discard("vm1")
        with self.assertLogs("main", "WARNING") as cm:
            main.sync_host_controllers()
        self.assertIn("s7", "\n".join(cm.output))
        self.assertIs(main.host_controllers["vm1"], c)
        c.state.pending_snapshot = ""
        main.sync_host_controllers()
        self.assertEqual(main.host_controllers, {})
        self.assertNotIn("vm1", main.host_names())

    def test_no_thunder_block_is_read(self):
        # the shim is gone: a comfyui backend with the old block drives nothing
        store.upsert_backend(self.comfy(host="", thunder={"gpu_type": "a6000"}))
        main.rebuild_backends()
        self.assertEqual(main.host_controllers, {})
        self.assertFalse(hasattr(main, "_shim_ctl"))

    def test_booted_gateway_starts_a_new_controller(self):
        runs = []
        self.addCleanup(setattr, main, "_host_run", main._host_run)
        self.addCleanup(setattr, main, "_modelsrc_prepare", main._modelsrc_prepare)
        main._host_run = lambda n, c: runs.append((n, c))
        main._modelsrc_prepare = lambda: runs.append("modelsrc")
        store.set_managed_host("vm1", _host())
        main.sync_host_controllers()
        self.assertEqual(runs, [])                  # before boot: the lifespan starts it
        main._hosts_booted = True
        store.set_managed_host("vm2", _host())
        main.sync_host_controllers()
        self.assertEqual(runs, [("vm2", main.host_controllers["vm2"]), "modelsrc"])


class ConfigBackendNotAttachable(_StoreCase):
    def test_config_backend_naming_a_managed_host_is_not_attached(self):
        store.set_managed_host("vm1", _host())
        main.config_backends = [self.comfy("cb")]
        store.upsert_backend(self.llm())
        with self.assertLogs("main", "WARNING") as cm:
            main.rebuild_backends()
            main.rebuild_backends()
        self.assertEqual(len([x for x in cm.output if "not attached" in x]), 1)
        c = main.host_controllers["vm1"]
        self.assertEqual(c.service_bids(), ["openai:vllm"])
        na = main.host_view("vm1")["not_attachable"]
        self.assertEqual([x["bid"] for x in na], ["comfyui:cb"])
        self.assertIn("config-defined backend", na[0]["reason"])
        # nothing written for it: its URL and ports stay what config says
        self.assertEqual(self.live("cb")["url"], "http://placeholder")
        self.assertIsNone(store.get_backend("cb", "comfyui"))
        # and it is never gated as if it ran there
        self.assertIsNone(main.modelsync_gate(self.live("cb"), "img"))


class LocalPort(_StoreCase):
    def test_stable_over_saves_and_renames(self):
        store.set_managed_host("vm1", _host())
        store.upsert_backend(self.comfy())
        store.upsert_backend(self.llm())
        main.rebuild_backends()
        port = self.live("vllm", "openai")["local_port"]
        self.assertEqual(main.assign_local_port("vllm", "openai"), port)
        # a Save goes from the stored row (admin backend_save) — the port rides along
        row = store.get_backend("vllm", "openai")
        row["svc_start"] = "serve --port 8000 --other"
        store.upsert_backend(row)
        main.rebuild_backends()
        self.assertEqual(self.live("vllm", "openai")["local_port"], port)
        # a rename: the new row is the old one under a new name
        store.delete_backend("vllm", "openai")
        store.upsert_backend(dict(row, name="vllm2"))
        main.rebuild_backends()
        self.assertEqual(self.live("vllm2", "openai")["local_port"], port)
        self.assertEqual(main.assign_local_port("vllm2", "openai"), port)

    def test_unique_over_all_hosts_and_collisions_reassigned(self):
        store.set_managed_host("vm1", _host())
        store.set_managed_host("vm2", _host())
        store.upsert_backend(self.comfy("a", host="vm1"))
        store.upsert_backend(self.llm("b", host="vm1"))
        store.upsert_backend(self.comfy("c", host="vm2", local_port=18100))
        store.upsert_backend(self.llm("d", host="vm2", local_port=18100))   # collides
        store.upsert_backend(self.llm("e", host="vm2", local_port=80))      # out of range
        main.rebuild_backends()
        ports = [self.live(n, t)["local_port"] for n, t in
                 (("a", "comfyui"), ("b", "openai"), ("c", "comfyui"), ("d", "openai"),
                  ("e", "openai"))]
        self.assertEqual(len(set(ports)), 5, ports)
        self.assertTrue(all(18100 <= p <= 18999 for p in ports), ports)
        self.assertIn(18100, ports)                         # one of the two keeps it
        # stable on the next rebuild
        main.rebuild_backends()
        self.assertEqual(ports, [self.live(n, t)["local_port"] for n, t in
                                 (("a", "comfyui"), ("b", "openai"), ("c", "comfyui"),
                                  ("d", "openai"), ("e", "openai"))])

    def test_a_forwarded_port_beats_a_row_that_merely_claims_it(self):
        # "a-run" sorts FIRST and its controller forwards its port; a hand-edited row
        # "b-hand" claiming the same port must move — never the running service
        store.set_managed_host("vm1", _host())
        store.upsert_backend(self.llm("a-run"))
        main.rebuild_backends()
        port = self.live("a-run", "openai")["local_port"]
        store.upsert_backend(self.llm("b-hand", local_port=port))
        main.rebuild_backends()
        self.assertEqual([b["name"] for b in main.backends][:2], ["a-run", "b-hand"])
        self.assertEqual(self.live("a-run", "openai")["local_port"], port)
        self.assertEqual(store.get_backend("a-run", "openai")["local_port"], port)
        moved = self.live("b-hand", "openai")["local_port"]
        self.assertNotEqual(moved, port)
        self.assertEqual(store.get_backend("b-hand", "openai")["local_port"], moved)

    def test_a_retained_controllers_forward_stays_taken(self):
        # a host deleted while running keeps its controller and its forwards: a port
        # it still forwards must not be handed to another backend
        store.set_managed_host("vm1", _host())
        store.set_managed_host("vm2", _host())
        store.upsert_backend(self.comfy("a", host="vm1"))
        main.rebuild_backends()
        pa = self.live("a")["local_port"]
        c1 = main.host_controllers["vm1"]
        c1.state.phase = "ready"
        store.delete_backend("a", "comfyui")
        store.set_managed_host("vm1", None)
        with self.assertLogs("main", "WARNING"):
            main.rebuild_backends()
        self.assertIs(main.host_controllers["vm1"], c1)
        self.assertEqual(c1.services[0]["local_port"], pa)
        store.upsert_backend(self.llm("b", host="vm2"))
        main.rebuild_backends()
        self.assertNotEqual(self.live("b", "openai")["local_port"], pa)

    def test_exhausted_range_raises(self):
        saved = main.LOCAL_PORT_MAX
        self.addCleanup(setattr, main, "LOCAL_PORT_MAX", saved)
        main.LOCAL_PORT_MAX = main.LOCAL_PORT_MIN
        store.upsert_backend(self.llm("x", local_port=main.LOCAL_PORT_MIN))
        with self.assertRaises(RuntimeError):
            main.assign_local_port("y", "openai")


class _FakeCtl:
    """A controller's routing and action face: services, readiness, recorded ops."""

    def __init__(self, name, services, ready=(), phase="ready"):
        self.name = name
        self.kind = "thunder"
        self.host = {"name": name, "provider": "thunder", "options": {}, "api_key": ""}
        self.services = list(services)
        self.ready = set(ready)
        self.state = hostctl.State(phase=phase)
        self.op = None
        self.calls = []

    def service_bids(self):
        return [f"{x.get('type', 'openai')}:{x['name']}" for x in self.services]

    def has_service(self, bid):
        return bid in self.service_bids()

    def is_alias_ready(self, bid, alias):
        return self.has_service(bid) and alias in self.ready

    def alias_status(self, bid, alias):
        return f"models for {alias} are syncing on {bid}"

    def set_services(self, svcs):
        self.services = list(svcs)

    def view(self):
        return {"name": self.name, "provider": "thunder", "phase": self.state.phase,
                "uptime_s": 7, "cost_per_h": 0.5, "error": "",
                "services": {b: {"status": "up"} for b in self.service_bids()},
                "plan": {"aliases": {"solo": {"ready": False}}}}

    async def _rec(self, *a):
        self.calls.append(a)
        await asyncio.sleep(0)

    async def start(self):
        if self.state.phase != "off":               # refused before the first await
            raise RuntimeError(f"already {self.state.phase}")
        await self._rec("start")

    def stop(self):
        return self._rec("stop")

    def restart_service(self, bid):
        return self._rec("restart_service", bid)

    def resetup(self, bid):
        return self._rec("resetup", bid)

    def sync_now(self):
        return self._rec("sync_now")

    def forget_unreconciled(self):
        self.calls.append(("forget",))

    async def delete_unknown(self, paths):
        self.calls.append(("delete_unknown", list(paths)))
        return len(paths)


class LookupsViaHost(_StoreCase):
    def setUp(self):
        super().setUp()
        self.b = self.comfy("tc")
        main.backends = [self.b, self.comfy("tc2", host=""), self.llm("tc", host="vm1")]
        self.ctl = main.host_controllers["vm1"] = _FakeCtl("vm1", [self.b])

    def test_gate_resolves_backend_host_controller(self):
        self.assertEqual(main.modelsync_gate(self.b, "img"),
                         "models for img are syncing on comfyui:tc")
        self.ctl.ready.add("img")
        self.assertIsNone(main.modelsync_gate(self.b, "img"))
        # no host, another host, the same name as a non-ComfyUI service: never gated
        self.assertIsNone(main.modelsync_gate(self.comfy("tc", host=""), "x"))
        self.assertIsNone(main.modelsync_gate(self.comfy("tc", host="vm9"), "x"))
        self.assertIsNone(main.modelsync_gate(self.llm("tc"), "x"))
        # the host names a controller that does not carry this backend (not attached)
        self.assertIsNone(main.modelsync_gate(self.comfy("other"), "x"))

    def test_gated_only_aliases(self):
        store.upsert("solo", [{"backend": "tc", "workflow_json": {}}])
        store.upsert("mixed", [{"backend": "tc", "workflow_json": {}},
                               {"backend": "tc2", "workflow_json": {}}])
        self.assertEqual(main._gated_only_aliases(["solo", "mixed"]), {"solo"})
        rows = main.host_view("vm1")["plan"]["aliases"]
        self.assertTrue(rows["solo"]["gated_only"])

    def test_host_coordination_groups_attached_backends(self):
        store.set_managed_host("vm1", _host())
        store.upsert_backend(self.comfy())
        store.upsert_backend(self.llm())
        main.host_controllers = {}
        main.rebuild_backends()
        self.assertEqual(main.backend_hosts["comfyui:comfy"], "vm1")
        self.assertEqual(main.backend_hosts["openai:vllm"], "vm1")
        self.assertEqual(sorted(main.host_backends["vm1"]), ["comfyui:comfy", "openai:vllm"])
        # the attached backends' URLs point at 127.0.0.1 — the grouping must not follow it
        self.assertNotIn("127.0.0.1", main.host_backends)


class HostActions(_StoreCase):
    def setUp(self):
        super().setUp()
        self.ctl = main.host_controllers["vm1"] = _FakeCtl(
            "vm1", [self.comfy("tc"), self.llm("v")], phase="off")
        main.managed_hosts = {"vm1": _host()}

    def run_(self, *a, **k):
        async def go():
            msg = await main.host_action(*a, **k)
            for ts in main._host_tasks.values():
                await asyncio.gather(*ts, return_exceptions=True)
            return msg
        return asyncio.run(go())

    def test_each_action_reaches_the_controller(self):
        self.assertIn("start", self.run_("vm1", "start"))
        self.ctl.state.phase = "ready"
        self.assertIn("refused: already ready", self.run_("vm1", "start"))
        self.run_("vm1", "stop")
        self.run_("vm1", "restart_service", bid="openai:v")
        self.run_("vm1", "resetup", bid="comfyui:tc")
        self.run_("vm1", "sync")
        self.run_("vm1", "sync_now")
        self.assertIn("forgotten", self.run_("vm1", "forget_unreconciled"))
        self.assertIn("deleted 2 unknown files",
                      self.run_("vm1", "delete_unknown", paths=["models/a", "models/b"]))
        self.assertEqual(self.ctl.calls, [
            ("start",), ("stop",), ("restart_service", "openai:v"),
            ("resetup", "comfyui:tc"), ("sync_now",), ("sync_now",), ("forget",),
            ("delete_unknown", ["models/a", "models/b"])])

    def test_refusals_as_text(self):
        self.assertIn("unknown managed host", self.run_("nope", "start"))
        self.assertIn("unknown action", self.run_("vm1", "explode"))
        self.assertIn("no backend", self.run_("vm1", "restart_service"))
        self.assertIn("nothing deleted", self.run_("vm1", "delete_unknown", paths=[]))
        self.assertEqual(self.ctl.calls, [])

    def test_console_binds(self):
        # the host card posts (host, action[, bid]) straight to host_action — the
        # Thunder-card wrappers are gone with the card
        self.assertEqual(main.host_names(), ["vm1"])
        import admin
        self.assertIs(admin._host_names, main.host_names)
        self.assertIs(admin._host_view, main.host_view)
        self.assertIs(admin._host_longrun, main.host_longrun)
        self.assertIs(admin._host_action, main.host_action)
        self.assertFalse(hasattr(main, "thunder_action"))


class UnknownProvider(_StoreCase):
    def test_shown_not_driven_and_rebuild_survives(self):
        store.set_managed_host("vm1", _host())
        store.set_managed_host("pod", _host(provider="runpod"))
        store.upsert_backend(self.llm("v", host="pod"))
        with self.assertLogs("main", "WARNING") as cm:
            main.rebuild_backends()                          # never raises
            main.rebuild_backends()
        self.assertEqual(len([x for x in cm.output if "unknown provider" in x]), 1)
        self.assertEqual(sorted(main.host_controllers), ["vm1"])
        self.assertEqual(main.host_names(), ["pod", "vm1"])
        v = main.host_view("pod")
        self.assertIn("unknown provider 'runpod'", v["error"])
        self.assertEqual(v["phase"], "off")
        self.assertEqual(list(v["services"]), ["openai:v"])
        self.assertIn("not driven", asyncio.run(main.host_action("pod", "start")))
        h = asyncio.run(main.health(verbose=False))["hosts_managed"]
        self.assertIn("unknown provider", h["pod"]["error"])
        # the Backends tab still renders with it
        import admin
        views = admin._host_views()
        self.assertIn("pod", dict(views))
        # (backends v2 phase 5b: the card is on the row's Managed host tab)
        self.assertIn("unknown provider", admin._managed_tab(store.get_backend_host("pod"), None))
        self.assertIn('data-k="brow-pod"', admin._backends_table(store.list_backend_hosts(), {}, ""))


    def test_running_host_whose_entry_turns_unreadable_keeps_its_controller(self):
        # a hand-edited provider on a host with a live instance: never driven by the
        # new entry, but the controller (its instance bills) stays and keeps its list
        store.set_managed_host("vm1", _host())
        store.upsert_backend(self.comfy())
        main.rebuild_backends()
        c = main.host_controllers["vm1"]
        c.state.phase = "ready"
        store.set_managed_host("vm1", _host(provider="runpod"))
        store.upsert_backend(self.llm())
        with self.assertLogs("main", "WARNING"):
            main.rebuild_backends()
        self.assertIs(main.host_controllers["vm1"], c)
        self.assertEqual(c.host["provider"], "thunder")
        self.assertEqual(sorted(c.service_bids()), ["comfyui:comfy", "openai:vllm"])
        self.assertIn("unknown provider", main.host_view("vm1")["host_error"])
        # fixed again: the error goes, and a later relapse is warned again
        store.set_managed_host("vm1", _host())
        main.rebuild_backends()
        self.assertEqual(main.host_view("vm1")["host_error"], "")
        store.set_managed_host("vm1", _host(provider="runpod"))
        with self.assertLogs("main", "WARNING"):
            main.rebuild_backends()


    def test_a_failing_controller_never_leaks_the_token(self):
        class Boom(Exception):
            pass

        def ctor(h, svcs, deps):
            raise Boom(f"cannot use token {h['api_key']} " + "x" * 500)
        saved = hostctl.Controller
        self.addCleanup(setattr, hostctl, "Controller", saved)
        hostctl.Controller = ctor
        store.set_managed_host("vm1", _host())
        with self.assertLogs("main", "WARNING") as cm:
            main.rebuild_backends()                          # never raises
        self.assertNotIn(TOKEN, "\n".join(cm.output))
        v = main.host_view("vm1")
        self.assertIn("not driven: Boom: cannot use token ***", v["error"])
        self.assertLess(len(v["error"]), 260)                # clipped
        h = asyncio.run(main.health(verbose=False))
        self.assertNotIn(TOKEN, json.dumps(h, default=str))
        self.assertNotIn(TOKEN, json.dumps(v, default=str))
        self.assertIn("Boom", h["hosts_managed"]["vm1"]["error"])


class Health(_StoreCase):
    def test_full_view_carries_hosts_managed(self):
        store.set_managed_host("vm1", _host())
        store.upsert_backend(self.comfy())
        store.upsert_backend(self.llm())
        main.rebuild_backends()
        h = asyncio.run(main.health(verbose=False))
        hm = h["hosts_managed"]["vm1"]
        self.assertEqual((hm["provider"], hm["phase"], hm["uptime_s"]), ("thunder", "off", 0))
        self.assertIn("cost_per_h", hm)
        self.assertEqual(hm["services"], {"comfyui:comfy": "down", "openai:vllm": "down"})
        # the per-backend Thunder block is gone
        for b in h["backends"].values():
            self.assertNotIn("thunder", b)

    def test_stranger_short_form_unchanged(self):
        store.set_managed_host("vm1", _host())
        main.sync_host_controllers()
        saved = (main.api_key, main.users, main._users_by_key)
        self.addCleanup(lambda: (setattr(main, "api_key", saved[0]),
                                 setattr(main, "users", saved[1]),
                                 setattr(main, "_users_by_key", saved[2])))
        main.api_key = "master"
        d = TestClient(main.app).get("/health").json()
        self.assertEqual(set(d), {"status", "backends_total", "backends_healthy"})


class Refusals(_StoreCase):
    def test_name_suggestion_follows_the_save_rules(self):
        # a suggestion the Save then refuses would be worse than none (R-W6)
        self.assertEqual(main.suggest_host_name("thunder"), "thunder-1")
        store.set_managed_host("thunder-1", _host())
        self.assertEqual(main.suggest_host_name("thunder"), "thunder-2")
        store.set_host("thunder-2", {"label": "a box"})             # a Hosts-map key
        self.assertEqual(main.suggest_host_name("thunder"), "thunder-3")
        main.backends = [{"name": "b", "type": "openai", "url": "http://10.0.0.5:8000",
                          "host": "thunder-3"},                       # a backend's host
                         {"name": "c", "type": "comfyui", "url": "http://thunder-4:8188"}]
        self.assertEqual(main.suggest_host_name("thunder"), "thunder-5")
        self.assertIsNone(main.managed_host_refusal("thunder-5", _host()))
        self.assertEqual(main.suggest_host_name("Bad Kind"), "")

    def test_name_rule(self):
        for bad in ("", "VM1", "a_b", "-a", "a-", "vm 1", "x" * 41, "ä"):
            self.assertIsNotNone(main.managed_host_refusal(bad, _host()), bad)
        self.assertIsNone(main.managed_host_refusal("gpu-vm-1", _host()))

    def test_collisions(self):
        store.set_managed_host("vm1", _host())
        store.set_host("k12-box", {"label": "K12"})
        main.backends = [{"name": "k", "type": "comfyui", "url": "http://k12:8188"},
                         {"name": "e", "type": "openai", "url": "http://10.0.0.5:8000",
                          "host": "evo"}]
        main.sync_host_controllers()
        self.assertIn("already exists", main.managed_host_refusal("vm1", _host()))
        self.assertIn("Hosts", main.managed_host_refusal("k12-box", _host()))
        # R-W6: a URL hostname without a dot is a host name too
        self.assertIn("k12", main.managed_host_refusal("k12", _host()))
        self.assertIn("evo", main.managed_host_refusal("evo", _host()))
        # an update of the existing host is no collision with itself
        self.assertIsNone(main.managed_host_refusal("vm1", _host(), new=False))
        self.assertIn("unknown", main.managed_host_refusal("vm9", _host(), new=False))

    def test_provider_and_options(self):
        self.assertIn("unknown provider", main.managed_host_refusal("a", _host("runpod")))
        self.assertIn("vcpus", main.managed_host_refusal("a", _host(vcpus=0)))
        self.assertIsNone(main.managed_host_refusal("a", _host(bootstrap_template="")))
        # the provider of an existing host never changes (snapshots, state are its)
        store.set_managed_host("vm1", _host())
        main.sync_host_controllers()
        self.assertIn("provider", main.managed_host_refusal(
            "vm1", dict(_host(), provider="other"), new=False))

    def _cache_specs(self, name, specs):
        """`name`'s controller with `/v2/specs` in its price cache (what its background
        refresh fetched) — a Save reads the cache only, never the network."""
        c = main.host_controllers[name]
        c._api = types.SimpleNamespace(cached=lambda k: specs if k == "specs" else None,
                                       _token=TOKEN)
        return c

    def test_vcpus_judged_against_the_cached_specs(self):
        specs = {"specs": {"l40_x1": {"vcpuOptions": [6, 12, 24]}}}
        self.assertEqual(main.save_managed_host("vm1", _host(gpu_type="l40"), new=True), "")
        # unknown specs (nothing cached yet): a Save cannot judge — accepted, the start
        # re-checks before the create
        self.assertEqual(main.provider_specs("thunder"), None)
        self.assertEqual(main.save_managed_host("vm1", _host(gpu_type="l40", vcpus=8),
                                                new=False), "")
        self._cache_specs("vm1", specs)
        self.assertEqual(main.provider_specs("thunder"), specs)
        self.assertIsNone(main.provider_specs("runpod"))
        # not offered → refused naming what is, nothing stored
        why = main.save_managed_host("vm1", _host(gpu_type="l40", vcpus=16), new=False)
        self.assertEqual(why, "l40 ×1 offers vCPUs 6, 12, 24")
        self.assertEqual(store.get_managed_hosts()["vm1"]["options"]["vcpus"], 8)
        # a NEW host is judged by another controller's cache (the specs are the provider's)
        self.assertEqual(main.managed_host_refusal("vm2", _host(gpu_type="l40", vcpus=16)),
                         "l40 ×1 offers vCPUs 6, 12, 24")
        # offered, and the blank / the word "included" (stored as "")
        self.assertEqual(main.save_managed_host("vm1", _host(gpu_type="l40", vcpus=12),
                                                new=False), "")
        self.assertEqual(main.save_managed_host("vm1", _host(gpu_type="l40", vcpus="included"),
                                                new=False), "")
        self.assertEqual(store.get_managed_hosts()["vm1"]["options"]["vcpus"], "")
        # a configuration the specs do not list cannot be judged either
        self.assertEqual(main.save_managed_host("vm1", _host(gpu_type="h100", vcpus=16),
                                                new=False), "")

    def test_save_helper(self):
        self.assertEqual(main.save_managed_host("vm1", _host(), new=True), "")
        self.assertIn("vm1", main.host_controllers)
        self.assertIn("already exists", main.save_managed_host("vm1", _host(), new=True))
        self.assertEqual(main.save_managed_host("vm1", _host(vcpus=16), new=False), "")
        self.assertEqual(main.host_controllers["vm1"].cfg["vcpus"], 16)
        # the store holds the provider's normalized options, never what was typed
        self.assertEqual(main.save_managed_host(
            "vm1", _host(vcpus="16", num_gpus=" 2 ", bootstrap_template="auto"),
            new=False), "")
        opts = store.get_managed_hosts()["vm1"]["options"]
        self.assertEqual(opts, thunder.options_of({"opt__vcpus": "16", "opt__num_gpus": "2",
                                                   "opt__gpu_type": "a6000"})[0])
        self.assertEqual((opts["vcpus"], opts["num_gpus"], opts["bootstrap_template"]),
                         (16, 2, ""))
        self.assertNotIn("api_key", store.get_managed_hosts()["vm1"])
        self.assertEqual(main.host_controllers["vm1"].host["api_key"], TOKEN)


class ProviderTokens(_StoreCase):
    """One token per provider: saved through main (refusals, controllers updated),
    shown as set/not set only, and migrated from the per-host tokens of old stores."""

    def legacy(self, entries: dict):
        """A pre-provider-token store: every entry with its own encrypted api_key."""
        m = {}
        for name, tok in entries.items():
            e = _host()
            if tok is not None:
                e["api_key"] = tok if tok.startswith("enc:") else store.encrypt_secret(tok)
            m[name] = e
        store.set_settings({"managed_hosts": m})

    def raw_hosts(self) -> str:
        with sqlite3.connect(store._DB_PATH) as c:
            return c.execute("SELECT value_json FROM settings WHERE key='managed_hosts'"
                             ).fetchone()[0]

    def test_save_refusals_and_controllers(self):
        store.set_managed_host("vm1", _host())
        store.set_managed_host("vm2", _host())
        main.sync_host_controllers()
        self.assertIn("unknown provider", main.save_provider_token("unknown", "x"))
        self.assertIn("not saved", main.save_provider_token("thunder", "has space"))
        self.assertEqual(store.get_provider_token("thunder"), TOKEN)   # nothing written
        self.assertEqual(main.save_provider_token("thunder", "tok-2"), "")
        for n in ("vm1", "vm2"):
            self.assertEqual(main.host_controllers[n].host["api_key"], "tok-2")
        self.assertEqual(main.provider_tokens_info(),
                         {"thunder": True, "runpod": False, "runpod_s3": False})
        self.assertEqual(main.save_provider_token("thunder", ""), "")
        self.assertEqual(main.host_controllers["vm1"].host["api_key"], "")
        self.assertEqual(main.provider_tokens_info(),
                         {"thunder": False, "runpod": False, "runpod_s3": False})
        self.assertFalse(main.host_view("vm1")["api_key_set"])

    def test_view_and_health_never_carry_the_token(self):
        store.set_managed_host("vm1", _host())
        main.sync_host_controllers()
        v = main.host_view("vm1")
        self.assertTrue(v["api_key_set"])
        self.assertNotIn(TOKEN, json.dumps(v, default=str))
        self.assertNotIn(TOKEN, json.dumps(main.provider_tokens_info()))
        # the checklist only where the card shows it (it reads the store per host)
        self.assertIn("checklist", v)
        main.host_controllers["vm1"].state.phase = "ready"
        v = main.host_view("vm1")
        self.assertNotIn("checklist", v)
        self.assertIn("start_blockers", v)
        h = asyncio.run(main.health(verbose=True))
        self.assertNotIn(TOKEN, json.dumps(h, default=str))
        self.assertNotIn(TOKEN, json.dumps(main.gateway_info(), default=str))

    def test_migration_moves_the_first_readable_token_and_strips_all(self):
        store.set_provider_token("thunder", "")
        self.legacy({"a-broken": "enc:v1:AAAA", "b-one": "tok-A-SECRET",
                     "c-two": "tok-B-SECRET", "d-none": None})
        with self.assertLogs("main", "INFO") as cm:
            main.migrate_provider_tokens()
        self.assertEqual(store.get_provider_token("thunder"), "tok-A-SECRET")
        raw = self.raw_hosts()
        self.assertNotIn("api_key", raw)
        self.assertEqual(sorted(store.get_managed_hosts()),
                         ["a-broken", "b-one", "c-two", "d-none"])
        out = "\n".join(cm.output)
        self.assertNotIn("tok-A-SECRET", out)
        self.assertNotIn("tok-B-SECRET", out)
        self.assertIn("thunder", out)
        # c-two's DIFFERENT token is dropped — said by host name, never by value: if
        # c-two runs on another account, its instance must not become unstoppable
        # without a trace
        warn = [x for x in cm.output if x.startswith("WARNING")]
        self.assertTrue(any("c-two" in x and "differs" in x for x in warn), warn)
        self.assertFalse(any("b-one" in x for x in warn), warn)
        # idempotent: nothing left to move, nothing rewritten, nothing logged
        before = self.raw_hosts()
        with self.assertNoLogs("main", "INFO"):
            main.migrate_provider_tokens()
        self.assertEqual(self.raw_hosts(), before)
        self.assertEqual(store.get_provider_token("thunder"), "tok-A-SECRET")

    def test_migration_never_overwrites_a_provider_token(self):
        self.legacy({"vm1": "old-host-tok"})
        with self.assertLogs("main", "WARNING") as cm:
            main.migrate_provider_tokens()
        self.assertEqual(store.get_provider_token("thunder"), TOKEN)
        self.assertNotIn("api_key", self.raw_hosts())
        self.assertTrue(any("vm1" in x and "differs" in x for x in cm.output))
        self.assertNotIn("old-host-tok", "\n".join(cm.output))

    def test_migration_prefers_the_host_whose_record_names_an_instance(self):
        # the token that must survive is the one able to STOP a billing instance —
        # alphabetical order would pick a-idle's
        store.set_provider_token("thunder", "")
        self.legacy({"a-idle": "tok-IDLE", "z-live": "tok-LIVE"})
        store.set_settings({"host_state": {"a-idle": {"phase": "off"},
                                           "z-live": {"phase": "ready", "uuid": "u-1"}}})
        with self.assertLogs("main", "INFO") as cm:
            main.migrate_provider_tokens()
        self.assertEqual(store.get_provider_token("thunder"), "tok-LIVE")
        self.assertTrue(any("a-idle" in x and "differs" in x for x in cm.output
                            if x.startswith("WARNING")))
        # an unreadable state setting: no preference, never a crash
        store.set_provider_token("thunder", "")
        self.legacy({"a-idle": "tok-IDLE", "z-live": "tok-LIVE"})
        store.set_settings({"host_state": ["garbage"]})
        with self.assertLogs("main", "INFO"):
            main.migrate_provider_tokens()
        self.assertEqual(store.get_provider_token("thunder"), "tok-IDLE")

    def test_clearing_refused_while_a_host_of_that_provider_is_not_off(self):
        # clearing reaches EVERY host of the provider at once: a running one's next
        # snapshot/delete would be a 401 → failed, instance kept, billing on
        store.set_managed_host("vm1", _host())
        store.set_managed_host("vm2", _host())
        main.sync_host_controllers()
        c = main.host_controllers["vm1"]
        c.state.phase = "ready"
        why = main.save_provider_token("thunder", "")
        self.assertEqual(why, "Thunder Compute hosts are not off (vm1) — stop them first, "
                              "or enter a new token instead of clearing it")
        self.assertEqual(store.get_provider_token("thunder"), TOKEN)
        self.assertEqual(c.host["api_key"], TOKEN)
        # rotation stays possible
        self.assertEqual(main.save_provider_token("thunder", "tok-rotated"), "")
        self.assertEqual(c.host["api_key"], "tok-rotated")
        # an op in flight or a snapshot still being taken counts as not off too
        c.state.phase = "off"
        c.state.pending_snapshot = "snap-1"
        self.assertIn("(vm1)", main.save_provider_token("thunder", ""))
        c.state.pending_snapshot = ""
        self.assertEqual(main.save_provider_token("thunder", ""), "")
        self.assertEqual(store.get_provider_token("thunder"), "")


class DeleteHost(_StoreCase):
    def test_only_off_without_pending_snapshot(self):
        store.set_managed_host("vm1", _host())
        store.set_host("vm1", {"label": "cloud GPU"})
        store.upsert_backend(self.comfy())
        main.rebuild_backends()
        self.assertIn("comfyui:comfy", main.delete_managed_host("vm1"))
        store.delete_backend("comfy", "comfyui")
        main.rebuild_backends()
        c = main.host_controllers["vm1"]
        main._host_save_state("vm1", {"phase": "off", "snapshot_id": "s1"})
        main._host_save_state("vm2", {"phase": "off"})
        c.state.phase = "ready"
        self.assertIn("stop it first", main.delete_managed_host("vm1"))
        c.state.phase = "off"
        c._op = "starting"
        self.assertIn("busy", main.delete_managed_host("vm1"))
        c._op = None
        c.state.pending_snapshot = "s9"
        self.assertIn("s9", main.delete_managed_host("vm1"))
        self.assertIn("vm1", store.get_managed_hosts())
        c.state.pending_snapshot = ""
        self.assertEqual(main.delete_managed_host("vm1"), "")
        self.assertEqual(store.get_managed_hosts(), {})
        self.assertEqual(main.host_controllers, {})
        # its state goes too: a new host of that name must not adopt the old snapshot
        self.assertEqual(store.get_setting("host_state"), {"vm2": {"phase": "off"}})
        self.assertNotIn("vm1", store.get_hosts())
        self.assertIsNone(main.managed_host_refusal("vm1", _host()))   # name free again
        self.assertIn("unknown managed host", main.delete_managed_host("vm1"))


    def test_undriven_host_is_deleted_only_when_its_record_is_off(self):
        # an unknown provider after a restart: no controller, but the record may name a
        # billing instance — deleting would erase the only pointer to it (and the token)
        store.set_managed_host("pod", _host(provider="runpod"))
        with self.assertLogs("main", "WARNING"):
            main.sync_host_controllers()
        self.assertNotIn("pod", main.host_controllers)
        main._host_save_state("pod", {"phase": "ready", "uuid": "u1"})
        self.assertIn("u1", main.delete_managed_host("pod"))
        main._host_save_state("pod", {"phase": "failed", "index": "4"})
        self.assertIsNotNone(main.delete_managed_host("pod"))
        main._host_save_state("pod", {"phase": "off", "pending_snapshot": "s3"})
        self.assertIn("s3", main.delete_managed_host("pod"))
        store.set_settings({"host_state": ["garbage"]})
        self.assertIn("unreadable", main.delete_managed_host("pod"))
        self.assertIn("pod", store.get_managed_hosts())
        store.set_settings({"host_state": {"pod": {"phase": "off"}}})
        self.assertEqual(main.delete_managed_host("pod"), "")
        self.assertEqual(store.get_managed_hosts(), {})
        # never had a record at all: nothing to lose
        store.set_managed_host("pod2", _host(provider="runpod"))
        self.assertEqual(main.delete_managed_host("pod2"), "")


class AutoTemplate(unittest.IsolatedAsyncioTestCase):
    """Ruling M5: "auto" is the stored blank and the default."""

    def test_options_of_auto(self):
        f = {x["key"]: x for x in thunder.OPTION_FIELDS}["bootstrap_template"]
        self.assertEqual(f["default"], "")
        self.assertIn("", f["choices"])
        self.assertEqual(f["choice_labels"][""], "auto")
        self.assertEqual(thunder.options_of({})[0]["bootstrap_template"], "")
        for v in ("auto", "", None):
            o, errs, _ = thunder.options_of({"opt__bootstrap_template": v})
            self.assertEqual((o["bootstrap_template"], errs), ("", []), v)
        self.assertEqual(thunder.options_of({"opt__bootstrap_template": "base"})[0]
                         ["bootstrap_template"], "base")

    async def test_auto_picks_by_attached_services(self):
        auto = thunder.options_of({"opt__bootstrap_template": "auto"})[0]["bootstrap_template"]
        fake = FakeThunder()
        c, _, _, _ = th.make(fake)
        c.cfg["bootstrap_template"] = auto
        await c.start()
        self.assertEqual(th._creates(fake)[0]["template"], "comfy-ui")
        fake = FakeThunder()
        c, _, _, _ = th.make(fake, services=[th._svc("vllm", "openai", 18200, 8000)])
        c.cfg["bootstrap_template"] = auto
        await c.start()
        self.assertEqual(th._creates(fake)[0]["template"], "base")


if __name__ == "__main__":
    unittest.main()
