"""config.yaml `backends:` is imported into the console store ONCE; the store is the
only source of backends from then on.

Why this fails SILENTLY: every way the hand-over can go wrong still boots a gateway
that answers. A config backend that is not written into the store simply vanishes on
the first start of the new code (a fresh install whose backends live only in
config.yaml comes up with none); one imported on every load comes back after the
operator deleted it in the console (or, through the legacy grouping rule, lands as a
second facet/row); a store copy overwritten by the config entry loses the operator's
console edits; a backend added to config.yaml later is never seen; an `api_key`
copied verbatim sits in plaintext in store.db; NanoGPT's legacy `nanogpt_media`
config entries imported BEFORE their rename would leave an unroutable legacy facet;
a config.yaml without a `backends:` key (now the normal case) would fail the hot
reload and keep the PREVIOUS config without anyone noticing; and the hundreds of tests
that assign `main.config_backends` directly must keep exercising the same merge.

Hermetic: every test runs on its own temporary store.db and config.yaml.

Run: venv/bin/python -m unittest tests.test_config_backend_import -v
"""
import json
import logging
import os
import sqlite3
import sys
import tempfile
import unittest
from unittest.mock import patch

import yaml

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
finally:
    os.chdir(_prev)
    _tmp.cleanup()
    del _tmp

WARN = "config.yaml backends are no longer read"


def _b(name, kind="openai", url="http://10.0.0.5:8080/v1", **extra):
    return {"name": name, "type": kind, "url": url, **extra}


class _Case(unittest.TestCase):
    """A private store.db + config.yaml; main's real load_config/rebuild_backends."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        saved = (store._DB_PATH, store._active, store._MASTER_KEY)

        def restore():
            store._DB_PATH, store._active, store._MASTER_KEY = saved
        self.addCleanup(restore)
        store._MASTER_KEY = os.urandom(32)
        store._active = False
        self.db = os.path.join(self.tmp.name, "store.db")
        self.cfg = os.path.join(self.tmp.name, "config.yaml")
        for attr in ("config", "config_backends", "config_virtual_models", "virtual_models",
                     "health_check_interval", "api_key", "stats_cfg", "log_per_call",
                     "model_prefix", "max_concurrent_default", "image_models", "jobs_cfg"):
            p = patch.object(main, attr, getattr(main, attr))
            p.start()
            self.addCleanup(p.stop)
        for attr, value in (
                ("backends", []), ("backend_inflight", {}), ("backend_hosts", {}),
                ("host_backends", {}), ("backend_host_row", {}), ("host_rows", {}),
                ("hosts_meta", {}), ("_gen_clash_warned", set()), ("backend_vram_key", {}),
                ("backend_last_key", {}), ("_gen_waiting", []), ("CONFIG_PATH", self.cfg)):
            p = patch.object(main, attr, value)
            p.start()
            self.addCleanup(p.stop)
        for attr in ("sync_host_controllers", "sync_volume_controllers", "rebuild_route_index"):
            p = patch.object(main, attr)
            p.start()
            self.addCleanup(p.stop)

    def write_cfg(self, backends="absent", **extra):
        doc = {"api_key": "", **extra}
        if backends != "absent":
            doc["backends"] = backends
        with open(self.cfg, "w") as f:
            yaml.safe_dump(doc, f)

    def boot(self):
        """The real process: the import-time load (store not up yet), then the
        lifespan's store.init → load_config → rebuild_backends."""
        main.load_config()
        pre = [main.backend_id(b) for b in main.config_backends]
        store.init(self.db)
        main.load_config()
        main.rebuild_backends()
        return pre

    def reload(self):
        """config.yaml hot reload — what reload_config does for backends."""
        main.load_config()
        main.rebuild_backends()

    def live_ids(self):
        return sorted(main.backend_id(b) for b in main.backends)

    def store_ids(self):
        return sorted(f'{b.get("type", "openai")}:{b["name"]}' for b in store.list_backends())

    def snapshot(self):
        with sqlite3.connect(self.db) as c:
            return (c.execute("SELECT name, json FROM backends_v2 ORDER BY name").fetchall(),
                    c.execute("SELECT name, type, json FROM backends ORDER BY name, type")
                    .fetchall())


class InstallShapes(_Case):
    def test_fresh_install_with_backends_only_in_config(self):
        """(a) The first start of the new code imports every config backend into the
        store, each gets a row, and the runtime list is what config.yaml gave before."""
        self.write_cfg([_b("llm"), _b("gpu", "comfyui", url="http://10.0.0.5:8188"),
                        _b("cloud", url="https://api.example.com", paid=True)])
        pre = self.boot()
        self.assertEqual(sorted(pre), ["comfyui:gpu", "openai:cloud", "openai:llm"])
        self.assertEqual(main.config_backends, [])
        self.assertEqual(self.live_ids(), ["comfyui:gpu", "openai:cloud", "openai:llm"])
        self.assertEqual(self.store_ids(), self.live_ids())
        for bid in self.live_ids():
            self.assertIsNotNone(main.backend_host_row.get(bid), bid)
        # legacy grouping: the two on 10.0.0.5 share one row
        self.assertEqual(main.backend_host_row["openai:llm"], main.backend_host_row["comfyui:gpu"])
        self.assertEqual(store.config_backends_imported(),
                         ["comfyui:gpu", "openai:cloud", "openai:llm"])
        self.assertTrue(next(b for b in main.backends if b["name"] == "cloud")["paid"])

    def test_install_with_both_keeps_the_store_copy(self):
        """(b) A backend in both: the store copy wins (as the merge always did) and is
        NOT overwritten; the config-only one is imported."""
        store.init(self.db)
        store.upsert_backend(_b("llm", url="http://10.0.0.9:8080/v1", max_concurrent=4))
        store._active = False
        self.write_cfg([_b("llm", url="http://10.0.0.5:8080/v1"), _b("extra", url="http://10.0.0.6:1")])
        self.boot()
        self.assertEqual(self.live_ids(), ["openai:extra", "openai:llm"])
        llm = next(b for b in main.backends if b["name"] == "llm")
        self.assertEqual((llm["url"], llm["max_concurrent"]), ("http://10.0.0.9:8080/v1", 4))
        self.assertEqual(store.get_backend("llm")["url"], "http://10.0.0.9:8080/v1")
        self.assertEqual(store.config_backends_imported(), ["openai:extra", "openai:llm"])
        self.assertEqual(main.config_backends, [])

    def test_store_only_with_missing_empty_or_null_section(self):
        """(c) Backends only in the store; `backends:` missing, empty or null is accepted
        (a KeyError here would fail every hot reload and keep the old config)."""
        store.init(self.db)
        store.upsert_backend(_b("llm"))
        store._active = False
        for shape in ("absent", [], None):
            with self.subTest(shape=shape):
                self.write_cfg(shape)
                store._active = False
                self.boot()
                self.assertEqual(self.live_ids(), ["openai:llm"])
                self.assertEqual(main.config_backends, [])
                self.assertEqual(main.config["backends"], [])
        self.assertEqual(store.config_backends_imported(), [])

    def test_a_non_list_section_is_refused(self):
        self.write_cfg({"name": "x"})
        with self.assertRaises(ValueError):
            main.load_config()


class Reload(_Case):
    def test_hot_reload_neither_duplicates_resurrects_nor_drops(self):
        self.write_cfg([_b("a"), _b("b", url="http://10.0.0.6:1"), _b("c", "comfyui")])
        self.boot()
        snap, ids = self.snapshot(), self.live_ids()
        for _ in range(3):
            self.reload()
            self.assertEqual(self.snapshot(), snap)
            self.assertEqual(self.live_ids(), ids)

    def test_real_reload_config_path(self):
        """reload_config itself (not just its parts) keeps the imported backends."""
        self.write_cfg([_b("a")])
        self.boot()
        with patch.object(main, "build_backend_adapters"), \
                patch.object(main, "_activate_generation_jobs"), \
                patch.object(main, "rebuild_users"), \
                patch.object(main, "apply_server_settings"), \
                patch.object(main, "log_config_summary"):
            main.reload_config()
        self.assertEqual(self.live_ids(), ["openai:a"])
        self.assertEqual(self.store_ids(), ["openai:a"])

    def test_deleted_in_console_stays_deleted(self):
        self.write_cfg([_b("keep"), _b("gone", url="http://10.0.0.6:1")])
        self.boot()
        store.delete_backend("gone")
        self.reload()
        self.assertEqual(self.live_ids(), ["openai:keep"])
        store._active = False                       # also across a restart
        self.boot()
        self.assertEqual(self.live_ids(), ["openai:keep"])
        self.assertIsNone(store.get_backend("gone"))

    def test_edit_in_console_is_not_overwritten_by_config(self):
        self.write_cfg([_b("a", max_concurrent=1)])
        self.boot()
        store.upsert_backend(_b("a", max_concurrent=7))
        self.reload()
        self.assertEqual(next(b for b in main.backends if b["name"] == "a")["max_concurrent"], 7)

    def test_backend_added_to_config_later_is_imported_once(self):
        self.write_cfg([_b("a")])
        self.boot()
        self.write_cfg([_b("a"), _b("late", url="http://10.0.0.8:1")])
        with self.assertLogs(main.logger, logging.INFO) as cm:
            self.reload()
        self.assertTrue(any("[openai:late] imported" in line for line in cm.output), cm.output)
        self.assertEqual(self.live_ids(), ["openai:a", "openai:late"])
        snap = self.snapshot()
        with self.assertLogs(main.logger, logging.INFO) as cm:
            self.reload()
        self.assertFalse(any("imported into the console store" in line for line in cm.output))
        self.assertEqual(self.snapshot(), snap)
        self.assertEqual(store.config_backends_imported(), ["openai:a", "openai:late"])

    def test_warning_on_every_load_with_a_nonempty_section_only(self):
        self.write_cfg([_b("a"), _b("b", url="http://10.0.0.6:1")])
        store.init(self.db)
        for _ in range(2):
            with self.assertLogs(main.logger, logging.WARNING) as cm:
                main.load_config()
            self.assertEqual(sum(WARN in line for line in cm.output), 1, cm.output)
            self.assertTrue(any("2 are in the console store; remove the section" in line
                                for line in cm.output))
        self.write_cfg([])
        with self.assertLogs(main.logger, logging.INFO) as cm:
            main.load_config()
            main.logger.info("marker")
        self.assertFalse(any(WARN in line for line in cm.output))


class Secrets(_Case):
    def test_api_key_is_encrypted_at_rest(self):
        self.write_cfg([_b("cloud", url="https://api.example.com", api_key="sk-plain-123")])
        self.boot()
        with open(self.db, "rb") as f:
            raw = f.read()
        for name in ("-wal",):
            if os.path.exists(self.db + name):
                with open(self.db + name, "rb") as f:
                    raw += f.read()
        self.assertNotIn(b"sk-plain-123", raw)
        with sqlite3.connect(self.db) as c:
            facet = json.loads(c.execute("SELECT json FROM backends_v2").fetchone()[0])["facets"][0]
        self.assertTrue(facet["api_key"].startswith(store._ENC_PREFIX))
        self.assertEqual(store.get_backend("cloud")["api_key"], "sk-plain-123")
        self.assertEqual(next(b for b in main.backends if b["name"] == "cloud")["api_key"],
                         "sk-plain-123")


class NanoGPT(_Case):
    def test_legacy_media_type_in_config_is_renamed_before_the_import(self):
        """The import sees the NORMALIZED identities: no `nanogpt_media` facet, the
        alias candidate points at the renamed account, stable over reloads."""
        self.write_cfg(
            [_b("nano", "nanogpt", url="https://text.test/api", api_key="t"),
             _b("nano", "nanogpt_media", url="https://media.test/api", api_key="m")],
            image_models={"img": [{"backend": "nano", "model": "qwen-image",
                                   "nanogpt_media": {"endpoint": "images", "options": {}}}]})
        self.boot()
        self.assertEqual(self.store_ids(), ["nanogpt:nano", "nanogpt:nano-media"])
        self.assertEqual(store.get_backend("nano-media", "nanogpt")["api_key"], "m")
        self.assertEqual(main.image_models["img"][0]["backend"], "nano-media")
        snap = self.snapshot()
        self.reload()
        self.reload()
        self.assertEqual(self.snapshot(), snap)
        self.assertEqual(self.live_ids(), ["nanogpt:nano", "nanogpt:nano-media"])


class Fallbacks(_Case):
    def test_without_an_active_store_config_backends_stay_as_before(self):
        self.write_cfg([_b("b", priority=5), _b("a", priority=1)])
        main.load_config()
        self.assertEqual([b["name"] for b in main.config_backends], ["a", "b"])

    def test_an_entry_the_store_cannot_hold_stays_a_config_backend(self):
        """A YAML date is not JSON: logged, kept from config (never dropped), no
        "no longer read" warning; the good one is imported."""
        with open(self.cfg, "w") as f:
            f.write("api_key: ''\nbackends:\n"
                    "  - {name: good, url: 'http://10.0.0.5:1'}\n"
                    "  - {name: odd, url: 'http://10.0.0.6:1', since: 2024-01-01}\n")
        store.init(self.db)
        with self.assertLogs(main.logger, logging.INFO) as cm:
            main.load_config()
        main.rebuild_backends()
        self.assertEqual([b["name"] for b in main.config_backends], ["odd"])
        self.assertEqual(self.store_ids(), ["openai:good"])
        self.assertEqual(self.live_ids(), ["openai:good", "openai:odd"])
        self.assertFalse(any(WARN in line for line in cm.output))
        self.assertTrue(any("odd" in line and "not imported" in line for line in cm.output))

    def test_a_failing_import_keeps_every_config_backend(self):
        self.write_cfg([_b("a")])
        store.init(self.db)
        with patch.object(store, "import_config_backends",
                          side_effect=sqlite3.OperationalError("database is locked")):
            main.load_config()
        main.rebuild_backends()
        self.assertEqual([b["name"] for b in main.config_backends], ["a"])
        self.assertEqual(self.live_ids(), ["openai:a"])
        self.assertEqual(store.config_backends_imported(), [])

    def test_import_marker_is_not_a_server_setting(self):
        self.write_cfg([_b("a")])
        self.boot()
        self.assertNotIn(store._CFG_IMPORT_KEY, store.get_settings())


class DirectConfigBackends(_Case):
    def test_assigning_config_backends_directly_still_merges(self):
        """The internal merge the test suite relies on: config_backends set by hand,
        store facets override per (name, type), nothing is written to the store."""
        store.init(self.db)
        store.upsert_backend(_b("both", max_concurrent=3))
        main.config_backends = [_b("cfg-only", url="http://10.0.0.7:1"),
                                _b("both", max_concurrent=1)]
        main.rebuild_backends()
        self.assertEqual(self.live_ids(), ["openai:both", "openai:cfg-only"])
        self.assertEqual(next(b for b in main.backends if b["name"] == "both")["max_concurrent"], 3)
        self.assertEqual(self.store_ids(), ["openai:both"])


if __name__ == "__main__":
    unittest.main()
