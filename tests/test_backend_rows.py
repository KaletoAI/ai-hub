"""Backends v2 phase 4: the host ROW is the authoritative "backend".

Why this fails SILENTLY: membership used to be DERIVED — a facet sat in the row its
`host`/URL matched, and an empty row vanished. Now a facet is in a row because it was
put there, and every way that can break returns plausible data instead of an error:
an edited URL that quietly regroups a backend (its host policies change under it), a
new facet that ignores the row it was put into, an empty row that disappears with its
label/flags, a row delete that leaves the facets in the legacy rollback table, host
keys that travel with a moved facet. The per-host label + GPU-policy flags moved from
settings "hosts" (keyed by the old host string) onto the rows: an entry that does not
reach its row silently resets a box to the defaults (a shared box stops freeing VRAM
after jobs), a second run would overwrite newer edits, and a lost rollback copy makes a
downgrade forget every flag. Managed hosts get their row linked: a missed link leaves
the old console's Hosts panel and the R-W6 name check looking at the wrong row, and an
unlink that also dropped the row would delete its facets. In main, ONE notion of host:
"shared" (an LLM and a ComfyUI on one GPU) and every policy flag must follow the ROW —
two facets on one IP in different rows are not shared, an LLM and a ComfyUI in one row
are, whatever their URLs — while the managed-host ATTACHMENT still follows the facet's
own `host` field (R-K2), never the row.

Hermetic: every test runs on its own temporary store.db and a temporary config.yaml.

Run: venv/bin/python -m unittest tests.test_backend_rows -v
"""
import asyncio
import json
import os
import sqlite3
import sys
import tempfile
import unittest
from unittest.mock import patch

_here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_prev = os.getcwd()
_tmp = tempfile.TemporaryDirectory()
with open(os.path.join(_tmp.name, "config.yaml"), "w") as _f:
    _f.write('api_key: ""\nbackends: []\n')
os.chdir(_tmp.name)
sys.path.insert(0, _here)
try:
    import admin
    import main
    import scheduler
    import store
finally:
    os.chdir(_prev)
    _tmp.cleanup()
    del _tmp


def _f(name, kind="openai", url="http://10.0.0.5:8080/v1", **extra):
    return {"name": name, "type": kind, "url": url, **extra}


def _key(f):
    return (f["name"], f.get("type", "openai"))


class _StoreCase(unittest.TestCase):
    """A private store.db (never the cwd's) with a fresh master key."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        saved = (store._DB_PATH, store._active, store._MASTER_KEY)

        def restore():
            store._DB_PATH, store._active, store._MASTER_KEY = saved
        self.addCleanup(restore)
        store._MASTER_KEY = os.urandom(32)
        self.db = os.path.join(self.tmp.name, "store.db")
        store.init(self.db)

    def rows(self):
        return {r["name"]: r for r in store.list_backend_hosts()}

    def row_of(self, name, kind="openai"):
        return store.backend_host_of(name, kind)

    def legacy_read(self):
        with sqlite3.connect(self.db) as c:
            return [store._decode_secret_json(r[0]) for r in
                    c.execute("SELECT json FROM backends ORDER BY name, type").fetchall()]

    def legacy_hosts(self):
        with sqlite3.connect(self.db) as c:
            r = c.execute("SELECT value_json FROM settings WHERE key='hosts'").fetchone()
        return None if r is None else json.loads(r[0])

    def assert_rollback_equal(self):
        self.assertEqual(self.legacy_read(), store.list_backends())


class Membership(_StoreCase):
    def test_existing_facet_stays_in_its_row_when_url_or_host_changes(self):
        store.upsert_backend(_f("llm"))
        store.upsert_backend(_f("gpu", "comfyui", url="http://10.0.0.9:8188"))
        self.assertNotEqual(self.row_of("llm"), self.row_of("gpu", "comfyui"))
        row = self.row_of("llm")
        store.upsert_backend(_f("llm", url="http://10.0.0.9:8080/v1"))       # gpu's IP now
        self.assertEqual(self.row_of("llm"), row)
        store.upsert_backend(_f("llm", host="elsewhere"))
        self.assertEqual(self.row_of("llm"), row)
        self.assertEqual(store.get_backend("llm")["host"], "elsewhere")
        self.assertEqual(len(self.rows()), 2)
        self.assert_rollback_equal()

    def test_new_facet_with_host_row_lands_there_without_it_follows_the_legacy_rule(self):
        store.upsert_backend(_f("box"))                                    # row "box", key 10.0.0.5
        store.create_backend_host("rack")
        store.upsert_backend(_f("tts", "tts", url="http://10.0.0.5:9000"), host_row="rack")
        self.assertEqual(self.row_of("tts", "tts"), "rack")
        store.upsert_backend(_f("img", "comfyui", url="http://10.0.0.5:8188"))   # legacy: key match
        self.assertEqual(self.row_of("img", "comfyui"), "box")
        store.upsert_backend(_f("far", url="http://10.7.7.7:1"))                 # legacy: new row
        self.assertEqual(self.rows()[self.row_of("far")]["group_key"], "10.7.7.7")
        with self.assertRaises(ValueError):
            store.upsert_backend(_f("lost"), host_row="nope")
        self.assertIsNone(store.get_backend("lost"))
        self.assertNotIn(("lost", "openai"), [_key(b) for b in self.legacy_read()])
        # host_row for an EXISTING facet must name its row (move_facet moves)
        with self.assertRaises(ValueError):
            store.upsert_backend(_f("img", "comfyui"), host_row="rack")
        store.upsert_backend(_f("img", "comfyui", max_concurrent=1), host_row="box")
        self.assertEqual(store.get_backend("img", "comfyui")["max_concurrent"], 1)
        self.assert_rollback_equal()

    def test_empty_rows_persist(self):
        store.upsert_backend(_f("solo"))
        store.set_backend_host_fields("solo", {"max_concurrent": 2, "label": "Solo"})
        store.delete_backend("solo")
        r = self.rows()["solo"]
        self.assertEqual((r["facets"], r["max_concurrent"], r["label"]), ([], 2, "Solo"))
        store.create_backend_host("spare", "10.1.1.1")
        self.assertEqual(self.rows()["spare"]["facets"], [])
        self.assertEqual(self.rows()["spare"]["address"], "10.1.1.1")


class RowApi(_StoreCase):
    def test_create_refuses_clash_and_blank(self):
        store.create_backend_host("a")
        for bad in ("a", "", "   ", None):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                store.create_backend_host(bad)

    def test_rename_takes_facets_and_host_keys_along(self):
        store.upsert_backend(_f("x"))
        store.upsert_backend(_f("x", "comfyui", url="http://10.0.0.5:8188"))
        store.set_backend_host_fields("x", {"max_concurrent": 3, "comfy_free_after_job": True,
                                            "label": "X"})
        store.create_backend_host("taken")
        for bad in ("taken", "", "  "):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                store.rename_backend_host("x", bad)
        with self.assertRaises(ValueError):
            store.rename_backend_host("nope", "y")
        store.rename_backend_host("x", "y")
        rows = self.rows()
        self.assertNotIn("x", rows)
        self.assertEqual(sorted(_key(f) for f in rows["y"]["facets"]),
                         [("x", "comfyui"), ("x", "openai")])
        self.assertEqual((rows["y"]["max_concurrent"], rows["y"]["comfy_free_after_job"],
                          rows["y"]["label"]), (3, True, "X"))
        # its legacy matching key is kept: a new facet on that IP still joins it
        store.upsert_backend(_f("x2", "tts", url="http://10.0.0.5:9000"))
        self.assertEqual(self.row_of("x2", "tts"), "y")

    def test_delete_removes_row_and_facets_in_both_tables_and_returns_ids(self):
        store.upsert_backend(_f("d", api_key="k-secret"))
        store.upsert_backend(_f("d", "comfyui", url="http://10.0.0.5:8188"))
        store.upsert_backend(_f("other", url="http://10.0.0.6:1"))
        self.assertEqual(store.delete_backend_host("d"), ["comfyui:d", "openai:d"])
        self.assertNotIn("d", self.rows())
        self.assertEqual([_key(b) for b in store.list_backends()], [("other", "openai")])
        self.assert_rollback_equal()
        with self.assertRaises(ValueError):
            store.delete_backend_host("d")

    def test_move_keeps_host_keys_with_the_rows_and_the_facet_unchanged(self):
        store.create_backend_host("lan-box")
        store.upsert_backend(_f("m", host="lan-box"), host_row="lan-box")
        store.set_backend_host_fields("lan-box", {"max_concurrent": 1, "label": "LAN"})
        store.create_backend_host("dest")
        store.set_backend_host_fields("dest", {"parallel_facets": False})
        before = store.get_backend("m")
        store.move_facet("m", "openai", "dest")
        rows = self.rows()
        self.assertEqual(self.row_of("m"), "dest")
        self.assertEqual(store.get_backend("m"), before)          # `host` field untouched
        self.assertEqual((rows["lan-box"]["max_concurrent"], rows["lan-box"]["label"],
                          rows["lan-box"]["facets"]), (1, "LAN", []))
        self.assertEqual(rows["dest"]["parallel_facets"], False)
        self.assertNotIn("max_concurrent", rows["dest"])
        self.assert_rollback_equal()
        store.move_facet("m", "openai", "dest")                    # no-op
        for args in (("m", "openai", "nope"), ("ghost", "openai", "dest")):
            with self.subTest(args=args), self.assertRaises(ValueError):
                store.move_facet(*args)

    def test_host_fields_validate(self):
        store.create_backend_host("h")
        for bad in ({"label": 3}, {"address": 5}, {"comfy_free_after_job": 1},
                    {"managed": ""}, {"managed": 4}, {"avoid_llm_during_media": "no"}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                store.set_backend_host_fields("h", bad)
        store.set_backend_host_fields("h", {"address": " 10.0.0.1 ", "label": "H",
                                            "llm_unload_before_media": True})
        r = self.rows()["h"]
        self.assertEqual((r["address"], r["label"], r["llm_unload_before_media"]),
                         ("10.0.0.1", "H", True))
        store.set_backend_host_fields("h", {"address": None, "label": None})
        r = self.rows()["h"]
        self.assertEqual(r["address"], "")
        self.assertNotIn("label", r)

    def test_flag_fields_are_the_scheduler_table(self):
        """store stays dependency-free, so it names the four flags itself — a flag added
        to scheduler.HOST_FLAGS but not here could never be stored on a row."""
        self.assertEqual(store.HOST_FLAG_FIELDS, tuple(scheduler.HOST_FLAGS))
        for k in store.HOST_FLAG_FIELDS + ("label", "address", "managed"):
            self.assertIn(k, store.HOST_FIELDS)


class HostsFacade(_StoreCase):
    def test_get_and_set_host_are_keyed_by_row_name_and_keep_the_rollback_copy(self):
        store.upsert_backend(_f("evo", url="http://192.168.8.228:8080/v1"))
        store.set_host("evo", {"label": " Evo-X2 ", "comfy_free_after_job": False,
                               "bogus": 1})
        self.assertEqual(store.get_hosts(), {"evo": {"label": "Evo-X2",
                                                     "comfy_free_after_job": False}})
        # the rollback copy is keyed by the OLD host string (the row's group_key)
        self.assertEqual(self.legacy_hosts(), {"192.168.8.228": {
            "label": "Evo-X2", "comfy_free_after_job": False}})
        store.set_host("evo", None)
        self.assertEqual(store.get_hosts(), {})
        self.assertEqual(self.legacy_hosts(), {})
        self.assertIn("evo", self.rows())                       # the row is not deleted
        # a host nobody runs on (the old panel could key one) becomes an empty row
        store.set_host("box7", {"label": "Box 7"})
        self.assertEqual(self.rows()["box7"]["facets"], [])
        self.assertEqual(store.get_hosts()["box7"], {"label": "Box 7"})
        store.set_host("never", None)
        self.assertNotIn("never", self.rows())


class HostSettingsMigration(_StoreCase):
    def prepare(self, hosts, managed=None):
        """A store as phase 3 left it: rows, settings "hosts" keyed by host string,
        managed hosts — and no phase-4 marker."""
        store.upsert_backend(_f("k12-llm", url="http://192.168.8.37:8080/v1", host="k12"))
        store.upsert_backend(_f("k12-gpu", "comfyui", url="http://192.168.8.40:8188", host="k12"))
        store.upsert_backend(_f("evo", url="http://192.168.8.228:8080/v1"))
        store.upsert_backend(_f("vm-comfy", "comfyui", url="http://127.0.0.1:18100", host="vm1"))
        with sqlite3.connect(self.db) as c:
            c.execute("DELETE FROM settings WHERE key IN ('host_settings_migrated', 'hosts', "
                      "'managed_hosts')")
            c.execute("INSERT INTO settings (key, value_json, updated) VALUES ('hosts', ?, 0)",
                      (json.dumps(hosts),))
            if managed is not None:
                c.execute("INSERT INTO settings (key, value_json, updated) "
                          "VALUES ('managed_hosts', ?, 0)", (json.dumps(managed),))
        for r in store.backend_host_summaries():      # phase-3 rows: no link, no meta
            self.assertFalse(store.host_meta(r) or r.get("managed"))

    HOSTS = {"k12": {"label": "K12", "comfy_free_after_job": True, "avoid_llm_during_media": "x"},
             "192.168.8.228": {"label": "Evo-X2", "llm_unload_before_media": True},
             "192.168.8.99": {"label": "gone box"}, "old-name": {"comfy_free_before_job": False}}

    def test_entries_move_to_their_rows_unmatched_dropped_with_one_line(self):
        self.prepare(self.HOSTS)
        with self.assertLogs("store", "WARNING") as logs:
            self.assertTrue(store.migrate_host_settings())
        dropped = [m for m in logs.output if "dropped" in m]
        self.assertEqual(len(dropped), 1)
        self.assertIn("192.168.8.99", dropped[0])
        self.assertIn("old-name", dropped[0])
        rows = self.rows()
        k12 = rows[self.row_of("k12-llm")]
        self.assertEqual(store.host_meta(k12), {"label": "K12", "comfy_free_after_job": True})
        evo = rows[self.row_of("evo")]
        self.assertEqual(store.host_meta(evo), {"label": "Evo-X2",
                                                "llm_unload_before_media": True})
        # dual-write on: the old setting stays intact as the rollback copy
        self.assertEqual(self.legacy_hosts(), self.HOSTS)

    def test_idempotent(self):
        self.prepare(self.HOSTS)
        with self.assertLogs("store", "WARNING"):
            store.migrate_host_settings()
        snap = sorted((n, json.dumps(r, sort_keys=True)) for n, r in self.rows().items())
        store.set_host(self.row_of("evo"), {"label": "edited later"})
        self.assertFalse(store.migrate_host_settings())
        store.init(self.db)
        self.assertEqual(store.get_hosts()[self.row_of("evo")], {"label": "edited later"})
        self.assertNotEqual(snap, [])

    def test_without_dual_write_the_setting_is_removed(self):
        self.prepare({"k12": {"label": "K12"}})
        with patch.object(store, "_DUAL_WRITE_LEGACY", False):
            self.assertTrue(store.migrate_host_settings())
        self.assertIsNone(self.legacy_hosts())
        self.assertEqual(store.get_hosts()[self.row_of("k12-llm")], {"label": "K12"})

    def test_managed_hosts_are_linked_renamed_when_free_or_get_an_empty_row(self):
        self.prepare({"vm1": {"label": "cloud GPU"}},
                     managed={"vm1": {"provider": "thunder"}, "vm2": {"provider": "thunder"}})
        old = self.row_of("vm-comfy", "comfyui")
        self.assertNotEqual(old, "vm1")             # named after its facet by phase 1
        self.assertTrue(store.migrate_host_settings())
        rows = self.rows()
        self.assertEqual(self.row_of("vm-comfy", "comfyui"), "vm1")
        self.assertNotIn(old, rows)
        self.assertEqual((rows["vm1"]["managed"], rows["vm1"]["label"]), ("vm1", "cloud GPU"))
        self.assertEqual((rows["vm2"]["managed"], rows["vm2"]["facets"]), ("vm2", []))
        # a later backend attached by its `host` field joins the row by the legacy rule
        store.upsert_backend(_f("vm2-llm", url="http://127.0.0.1:18101", host="vm2"))
        self.assertEqual(self.row_of("vm2-llm"), "vm2")

    def test_a_taken_name_links_without_renaming(self):
        store.upsert_backend(_f("vm1", url="http://10.0.0.77:1"))      # a LAN box named vm1
        self.prepare({}, managed={"vm1": {"provider": "thunder"}})
        old = self.row_of("vm-comfy", "comfyui")
        store.migrate_host_settings()
        rows = self.rows()
        self.assertEqual(rows[old]["managed"], "vm1")
        self.assertNotIn("managed", rows["vm1"])


class ManagedLink(_StoreCase):
    def test_create_links_and_delete_unlinks_keeping_row_and_facets(self):
        store.set_managed_host("vm1", {"provider": "thunder", "options": {}})
        self.assertEqual(self.rows()["vm1"]["managed"], "vm1")
        store.upsert_backend(_f("comfy", "comfyui", url="http://127.0.0.1:18100", host="vm1"))
        self.assertEqual(self.row_of("comfy", "comfyui"), "vm1")
        store.set_managed_host("vm1", {"provider": "thunder", "options": {"x": 1}})  # update
        self.assertEqual([n for n, r in self.rows().items() if r.get("managed")], ["vm1"])
        with self.assertRaises(ValueError):
            store.delete_backend_host("vm1")                 # the managed host's row
        with self.assertRaises(ValueError):
            store.rename_backend_host("vm1", "elsewhere")
        store.set_managed_host("vm1", None)
        r = self.rows()["vm1"]
        self.assertNotIn("managed", r)
        self.assertEqual([_key(f) for f in r["facets"]], [("comfy", "comfyui")])
        self.assertEqual(store.get_managed_hosts(), {})
        # re-creating it links the same row again (its group_key is the name)
        store.set_managed_host("vm1", {"provider": "thunder", "options": {}})
        self.assertEqual(self.rows()["vm1"]["managed"], "vm1")
        store.create_backend_host("z")
        with self.assertRaises(ValueError):
            store.set_backend_host_fields("z", {"managed": "vm1"})   # one row per managed host


class _MainCase(_StoreCase):
    """main's real rebuild over the private store; no controllers, no route index."""

    def setUp(self):
        super().setUp()
        for attr, value in (
                ("backends", []), ("config_backends", []), ("backend_inflight", {}),
                ("backend_hosts", {}), ("host_backends", {}), ("backend_host_row", {}),
                ("host_rows", {}), ("hosts_meta", {}), ("_gen_clash_warned", set()),
                ("backend_vram_key", {}), ("backend_last_key", {}), ("_gen_waiting", [])):
            p = patch.object(main, attr, value)
            p.start()
            self.addCleanup(p.stop)
        for attr in ("sync_host_controllers", "sync_volume_controllers", "rebuild_route_index"):
            p = patch.object(main, attr)
            p.start()
            self.addCleanup(p.stop)

    def live(self, name, kind="openai"):
        return next(b for b in main.backends if main.backend_id(b) == f"{kind}:{name}")


class MainHosts(_MainCase):
    def test_one_row_is_shared_whatever_the_urls_and_one_ip_in_two_rows_is_not(self):
        store.upsert_backend(_f("llm", url="http://10.0.0.5:8080/v1"))
        store.upsert_backend(_f("gpu", "comfyui", url="http://10.0.0.6:8188"), host_row="llm")
        store.create_backend_host("other")
        store.upsert_backend(_f("img", "comfyui", url="http://10.0.0.9:8188"))
        store.upsert_backend(_f("chat", url="http://10.0.0.9:8080/v1"), host_row="other")
        main.rebuild_backends()
        self.assertEqual(main.backend_hosts["openai:llm"], "llm")
        self.assertEqual(main.backend_hosts["comfyui:gpu"], "llm")
        self.assertTrue(main._shared_host("llm"))
        self.assertTrue(main._host_flag("llm", "comfy_free_after_job"))      # shared default
        img_row = main.backend_hosts["comfyui:img"]
        self.assertNotEqual(img_row, main.backend_hosts["openai:chat"])
        self.assertFalse(main._shared_host(img_row))
        self.assertFalse(main._shared_host("other"))
        self.assertFalse(main._host_flag(img_row, "comfy_free_after_job"))   # dedicated default
        self.assertEqual(sorted(main.host_backends["llm"]), ["comfyui:gpu", "openai:llm"])

    def test_flags_and_labels_are_read_from_the_row(self):
        store.upsert_backend(_f("box", "comfyui", url="http://10.0.0.7:8188"))
        store.upsert_backend(_f("box", url="http://10.0.0.7:8080/v1"))
        store.set_backend_host_fields("box", {"label": "K12", "avoid_llm_during_media": False,
                                              "comfy_free_before_job": False})
        main.rebuild_backends()
        self.assertEqual(main.hosts_meta["box"]["label"], "K12")
        self.assertFalse(main._host_flag("box", "comfy_free_before_job"))
        main.backend_inflight["comfyui:box"] = 1
        self.assertEqual(main._media_busy_hosts(), set())    # opted out on the row
        store.set_backend_host_fields("box", {"avoid_llm_during_media": None})
        main.apply_hosts()                                    # the console's save path
        self.assertEqual(main._media_busy_hosts(), {"box"})

    def _free_after(self, backend):
        frees = []

        async def raw_free(b, why, settle_s=0.0, abort_when=None):
            frees.append(b["name"])
            return True
        with patch.object(main, "_comfy_free", raw_free):
            asyncio.run(main._free_comfy_vram(backend, "test"))
        return frees

    def test_free_after_job_follows_the_row_flag_like_before_the_migration(self):
        """The after-job free on a DEDICATED box is off by default; the row's
        comfy_free_after_job=True (moved there from settings "hosts") turns it on —
        through the real rebuild → hosts_meta → _host_flag path."""
        store.upsert_backend(_f("gpu", "comfyui", url="http://10.0.0.8:8188"))
        main.rebuild_backends()
        self.assertEqual(self._free_after(self.live("gpu", "comfyui")), [])
        with sqlite3.connect(self.db) as c:                  # a phase-3 store with the flag
            c.execute("DELETE FROM settings WHERE key='host_settings_migrated'")
            c.execute("INSERT INTO settings (key, value_json, updated) VALUES ('hosts', ?, 0)",
                      (json.dumps({"10.0.0.8": {"comfy_free_after_job": True}}),))
        store.init(self.db)
        main.rebuild_backends()
        self.assertEqual(self._free_after(self.live("gpu", "comfyui")), ["gpu"])

    def test_config_only_backend_joins_the_row_its_legacy_host_names(self):
        store.upsert_backend(_f("k12-gpu", "comfyui", url="http://192.168.8.40:8188"))
        main.config_backends = [_f("k12-llm", url="http://192.168.8.40:8080/v1"),
                                _f("lone", url="http://10.9.9.9:1")]
        main.rebuild_backends()
        row = main.backend_hosts["comfyui:k12-gpu"]
        self.assertEqual(main.backend_hosts["openai:k12-llm"], row)
        self.assertTrue(main._shared_host(row))
        self.assertEqual(main.backend_hosts["openai:lone"], "10.9.9.9")      # old rule
        self.assertNotIn("openai:k12-llm", main.backend_host_row)           # no row caps

    def test_regrouping_at_runtime_keeps_the_maps_consistent(self):
        store.upsert_backend(_f("a"))
        store.upsert_backend(_f("a", "comfyui", url="http://10.0.0.5:8188"))
        store.create_backend_host("b")
        main.rebuild_backends()
        main._inflight_inc("comfyui:a")
        store.move_facet("a", "comfyui", "b")
        main.rebuild_backends()

        def consistent():
            for bid, h in main.backend_hosts.items():
                self.assertIn(bid, main.host_backends[h])
                if bid in main.backend_host_row:
                    self.assertEqual(main.backend_host_row[bid], h)
                    self.assertIn(bid, main.host_rows[h]["bids"])
        consistent()
        self.assertEqual(main.backend_hosts["comfyui:a"], "b")
        self.assertFalse(main._shared_host("a"))
        self.assertEqual(main.backend_inflight["comfyui:a"], 1)            # keyed by bid
        self.assertEqual(store.delete_backend_host("b"), ["comfyui:a"])
        main.rebuild_backends()
        consistent()
        self.assertNotIn("comfyui:a", main.backend_hosts)
        self.assertEqual(main.host_backends, {"a": ["openai:a"]})

    def test_managed_attachment_still_follows_the_facet_host_field(self):
        """R-K2: a backend belongs to the managed host its `host` FIELD names — a facet
        put into another row is still attached to (and only to) that managed host."""
        store.set_managed_host("vm1", {"provider": "thunder", "options": {}})
        store.create_backend_host("lan")
        store.upsert_backend(_f("svc", "comfyui", url="http://127.0.0.1:18100", host="vm1"),
                             host_row="lan")
        store.upsert_backend(_f("plain", url="http://10.0.0.3:1"), host_row="vm1")
        main.rebuild_backends()
        seen = {}
        p = patch.object(main, "_sync_one_host",
                         lambda name, h, svcs: seen.__setitem__(name, [main.backend_id(b)
                                                                        for b in svcs]))
        p.start()
        self.addCleanup(p.stop)
        saved = (main.managed_hosts, dict(main._host_attached), dict(main._host_not_attachable))
        self.addCleanup(lambda: (setattr(main, "managed_hosts", saved[0]),
                                 main._host_attached.clear(), main._host_attached.update(saved[1]),
                                 main._host_not_attachable.clear(),
                                 main._host_not_attachable.update(saved[2])))
        _REAL_SYNC()                         # _MainCase patches it out of the rebuild
        self.assertEqual(seen, {"vm1": ["comfyui:svc"]})
        self.assertEqual(main.backend_hosts["comfyui:svc"], "lan")
        self.assertEqual(main.backend_hosts["openai:plain"], "vm1")


_REAL_SYNC = main.sync_host_controllers      # captured before _MainCase patches it


class ManagedNameCheck(_MainCase):
    def test_rows_take_part_in_r_w6(self):
        store.upsert_backend(_f("gpu-a", url="http://10.0.0.5:1"))            # row gpu-a, facets
        store.create_backend_host("spare")                                  # empty, key ""
        store.set_managed_host("old", {"provider": "thunder", "options": {}})
        store.set_managed_host("old", None)                                 # empty, key "old"
        main.rebuild_backends()
        h = {"provider": "thunder", "options": {"gpu_type": "a6000"}}
        self.assertIn("gpu-a", main.managed_host_refusal("gpu-a", h) or "")
        self.assertIn("spare", main.managed_host_refusal("spare", h) or "")
        self.assertIsNone(main.managed_host_refusal("old", h))             # linkable again


class ConsoleRename(_StoreCase):
    """The old console's rename is delete + upsert of a NEW identity: it must stay in
    the row the backend was in, not regroup by its URL."""

    def test_rename_keeps_the_row(self):
        from fastapi.testclient import TestClient
        store.upsert_backend(_f("old-name", url="http://10.0.0.5:8080/v1"))
        store.create_backend_host("rack")
        store.move_facet("old-name", "openai", "rack")
        saved_auth = (main.api_key, main.users, main._users_by_key)
        main.api_key, main.users, main._users_by_key = "", [], {}
        self.addCleanup(lambda: (setattr(main, "api_key", saved_auth[0]),
                                 setattr(main, "users", saved_auth[1]),
                                 setattr(main, "_users_by_key", saved_auth[2])))
        stubs = {"_gateway_info": lambda: {"backends": [
                     {**b, "source": "ui", "enabled": True, "healthy": True, "models": 0}
                     for b in store.list_backends()], "virtual_models": []},
                 "_apply_backends": lambda: None, "_apply_chat_aliases": lambda: None}
        for k, v in stubs.items():
            self.addCleanup(setattr, admin, k, getattr(admin, k))
            setattr(admin, k, v)
        r = TestClient(main.app).post(
            "/ui/backends/save", data={"name": "new-name", "type": "openai",
                                       "url": "http://10.0.0.5:8080/v1", "orig": "openai:old-name"},
            headers={"sec-fetch-site": "same-origin"}, follow_redirects=False)
        self.assertEqual(r.status_code, 303, r.text[-300:])
        self.assertIsNone(store.get_backend("old-name"))
        self.assertEqual(self.row_of("new-name"), "rack")


if __name__ == "__main__":
    unittest.main()
