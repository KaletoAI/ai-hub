"""Host-level concurrency (backends v2 phase 3): settings on the HOST row, not the facet.

Why this fails SILENTLY: one machine or one subscription account is stored as ONE v2
row whose facets are separate backend ids (chat `openai:arli`, images `arliai:arli`).
Each facet's own max_concurrent still lets one chat AND one image request run at once,
so a host cap that is not summed over every facet double-books the account without
an error. Filtering disabled/draining facets out of the sum frees a slot their running
request still holds; a stream returning its headers is not a finished request.
`parallel_facets: false` that blocks the WORKING facet itself (or a facet of another
host) stalls routing instead of failing. A host key copied onto the flat backend dict
leaks into the next console save; one dropped by a facade write (upsert, delete, facet
move) silently uncaps the host. The `concurrency_group` migration must turn a group on
one row into that row's cap (else the account cap silently vanishes), must not invent
a cap for a group spread over several rows, must not re-run, and must never decrypt
a key.

Hermetic: every test runs on its own temporary store.db and a temporary config.yaml.

Run: venv/bin/python -m unittest tests.test_host_concurrency -v
"""
import asyncio
import json
import os
import sqlite3
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

import httpx

# Importing main reads ./config.yaml; never read a developer's config or start lifespan.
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
    import store
finally:
    os.chdir(_prev)
    _tmp.cleanup()
    del _tmp

URL = "https://account.invalid"
CAP_KEYS = ("max_concurrent", "parallel_facets", "discovery_interval_s")   # phase-3 host keys


def _facet(name, kind="openai", cap=None, url=URL, **extra):
    b = {"name": name, "type": kind, "url": url, **extra}
    if cap is not None:
        b["max_concurrent"] = cap
    return b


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

    def row_of(self, name, kind="openai"):
        for r in store.list_backend_hosts():
            if any((f["name"], f.get("type", "openai")) == (name, kind) for f in r["facets"]):
                return r
        return None


class _RuntimeCase(_StoreCase):
    def setUp(self):
        super().setUp()
        # Rebind, rather than clear, globals so every original object is restored.
        for attr, value in (
                ("backends", []), ("config_backends", []), ("backend_inflight", {}),
                ("max_concurrent_default", None), ("backend_hosts", {}),
                ("host_backends", {}), ("backend_host_row", {}), ("host_rows", {}),
                ("_gen_clash_warned", set()), ("backend_adapters", {}),
                ("_draining", set()), ("_drain_hold", set()), ("_drain_host", {}),
                ("_parked", [])):
            p = patch.object(main, attr, value)
            p.start()
            self.addCleanup(p.stop)
        # Keep backend merging real, but never create controllers.
        for obj, attr in ((main, "sync_host_controllers"), (main, "sync_volume_controllers"),
                          (main, "apply_hosts"), (main, "rebuild_route_index")):
            p = patch.object(obj, attr)
            p.start()
            self.addCleanup(p.stop)

    def install(self, *facets, host=None):
        for f in facets:
            store.upsert_backend(f)
        if host is not None:
            store.set_backend_host_fields(self.row_of(facets[0]["name"],
                                                      facets[0].get("type", "openai"))["name"],
                                          host)
        main.rebuild_backends()
        return [self.live(f) for f in facets]

    def live(self, f):
        bid = main.backend_id(f)
        return next(b for b in main.backends if main.backend_id(b) == bid)

    def busy(self, *bs):
        return [main.backend_busy(b) for b in bs]


class HostCap(_RuntimeCase):
    def test_host_cap_spans_chat_and_image_facets_and_release_wakes_waiters(self):
        chat, image = self.install(_facet("arli"), _facet("arli", "arliai"),
                                   host={"max_concurrent": 1})
        self.assertEqual(main.backend_host_row["openai:arli"], main.backend_host_row["arliai:arli"])
        for held in (chat, image):
            with self.subTest(held=held["type"]):
                waiter = asyncio.Event()
                main._parked = [{"event": waiter}]
                self.assertEqual(self.busy(chat, image), [False, False])
                main._inflight_inc(main.backend_id(held))
                self.assertEqual(self.busy(chat, image), [True, True])
                self.assertFalse(waiter.is_set())
                main._inflight_dec(main.backend_id(held))
                self.assertEqual(self.busy(chat, image), [False, False])
                self.assertTrue(waiter.is_set())

    def test_host_cap_is_a_sum_and_other_hosts_are_independent(self):
        a, b = self.install(_facet("box"), _facet("box", "comfyui"), host={"max_concurrent": 2})
        other, = self.install(_facet("other", url="https://other.invalid"))
        main._inflight_inc("openai:box")
        self.assertEqual(self.busy(a, b), [False, False])
        main._inflight_inc("comfyui:box")
        self.assertEqual(self.busy(a, b, other), [True, True, False])

    def test_facet_cap_and_host_cap_both_apply(self):
        a, b = self.install(_facet("box", cap=1), _facet("box", "comfyui", cap=5),
                            host={"max_concurrent": 3})
        main._inflight_inc("openai:box")
        self.assertEqual(self.busy(a, b), [True, False])      # facet cap, host has room
        main.backend_inflight["comfyui:box"] = 2
        self.assertEqual(self.busy(a, b), [True, True])       # host sum 3 reached
        main.backend_inflight["openai:box"] = 0
        self.assertEqual(self.busy(a, b), [False, False])

    def test_global_default_still_applies_per_facet(self):
        a, b = self.install(_facet("box"), _facet("box", "comfyui"), host={"max_concurrent": 4})
        main.max_concurrent_default = 1
        main._inflight_inc("openai:box")
        self.assertEqual(self.busy(a, b), [True, False])

    def test_disabled_facet_still_holds_the_host_slot(self):
        chat, image = self.install(_facet("arli"), _facet("arli", "arliai"),
                                   host={"max_concurrent": 1})
        main._inflight_inc("arliai:arli")
        store.upsert_backend(dict(_facet("arli", "arliai"), enabled=False))
        main.rebuild_backends()
        chat = self.live(chat)
        self.assertTrue(main.backend_busy(chat))
        main._inflight_dec("arliai:arli")
        self.assertFalse(main.backend_busy(chat))

    def test_draining_facet_still_holds_the_host_slot(self):
        chat, image = self.install(_facet("arli"), _facet("arli", "arliai"),
                                   host={"max_concurrent": 1})
        main._inflight_inc("arliai:arli")
        main._draining.add("arliai:arli")
        main._drain_hold.add("arliai:arli")      # managed-host hold: no persisted disable
        main.rebuild_backends()
        chat, image = self.live(chat), self.live(image)
        self.assertTrue(main.backend_busy(chat))
        main._inflight_dec("arliai:arli")
        self.assertEqual(self.busy(chat, image), [False, False])

    def test_host_keys_stay_off_the_flat_backend_dicts(self):
        self.install(_facet("box"), _facet("box", "comfyui"),
                     host={"max_concurrent": 2, "parallel_facets": False,
                           "discovery_interval_s": 45})
        for b in main.backends:
            self.assertNotIn("parallel_facets", b)
            self.assertNotIn("max_concurrent", b)
            self.assertNotIn("discovery_interval_s", b)
        for f in store.list_backends():
            self.assertNotIn("parallel_facets", f)

    def test_snapshots_expose_host_row_and_cap_read_only(self):
        a, b = self.install(_facet("box"), _facet("box", "comfyui"), host={"max_concurrent": 2})
        cfg, = self.install(_facet("cfg-only", url="https://cfg.invalid"))
        main.config_backends = [_facet("yaml", url="https://yaml.invalid")]
        main.rebuild_backends()
        info = {(r["name"], r["type"]): r for r in main.gateway_info()["backends"]}
        self.assertEqual(info[("box", "comfyui")]["host_row"], "box")
        self.assertEqual(info[("box", "comfyui")]["host_max_concurrent"], 2)
        self.assertEqual(info[("cfg-only", "openai")]["host_max_concurrent"], None)
        self.assertIsNone(info[("yaml", "openai")]["host_row"])
        self.assertNotIn("concurrency_group", info[("box", "openai")])


class ParallelFacets(_RuntimeCase):
    def test_exclusive_host_blocks_only_the_sibling(self):
        llm, comfy = self.install(_facet("gpu"), _facet("gpu", "comfyui"),
                                  host={"parallel_facets": False})
        other, = self.install(_facet("other", url="https://other.invalid"))
        self.assertEqual(self.busy(llm, comfy), [False, False])
        main._inflight_inc("openai:gpu")
        self.assertEqual(self.busy(llm, comfy, other), [False, True, False])
        main._inflight_inc("openai:gpu")                       # still no own cap
        self.assertFalse(main.backend_busy(llm))
        main.backend_inflight["openai:gpu"] = 0
        self.assertEqual(self.busy(llm, comfy), [False, False])

    def test_explicit_true_is_the_default(self):
        llm, comfy = self.install(_facet("gpu"), _facet("gpu", "comfyui"),
                                  host={"parallel_facets": True})
        main._inflight_inc("openai:gpu")
        self.assertEqual(self.busy(llm, comfy), [False, False])

    def test_exclusive_and_host_cap_together(self):
        llm, comfy = self.install(_facet("gpu"), _facet("gpu", "comfyui"),
                                  host={"parallel_facets": False, "max_concurrent": 2})
        main._inflight_inc("openai:gpu")
        self.assertEqual(self.busy(llm, comfy), [False, True])
        main._inflight_inc("openai:gpu")
        self.assertEqual(self.busy(llm, comfy), [True, True])


class WithoutHostSettings(_RuntimeCase):
    def test_store_host_without_settings_matches_config_only_behaviour(self):
        def run(bs):
            out = []
            for inflight in ({}, {"openai:box": 1}, {"openai:box": 1, "comfyui:box": 3}):
                main.backend_inflight = dict(inflight)
                for default in (None, 1, 3):
                    main.max_concurrent_default = default
                    out.append(self.busy(*bs))
            return out
        facets = [_facet("box", cap=2), _facet("box", "comfyui")]
        stored = run(self.install(*facets))
        self.assertTrue(main.host_rows)                       # the row was loaded
        for f in facets:
            store.delete_backend(f["name"], f["type"])
        main.config_backends = [dict(f) for f in facets]
        main.rebuild_backends()
        # phase 4: the emptied row persists, but no backend belongs to it any more
        self.assertEqual(main.backend_host_row, {})
        self.assertEqual([r["bids"] for r in main.host_rows.values()], [[]])
        self.assertEqual(run([self.live(f) for f in facets]), stored)

    def test_inactive_store_loads_no_host_rows(self):
        main.config_backends = [_facet("box")]
        with patch.object(main.store, "is_active", return_value=False):
            main.rebuild_backends()
        self.assertEqual((main.backend_host_row, main.host_rows), ({}, {}))
        self.assertFalse(main.backend_busy(main.backends[0]))


class DiscoveryInterval(_RuntimeCase):
    def test_facet_then_host_then_fallback(self):
        main_hci = main.health_check_interval
        own, inherit = self.install(_facet("box", discovery_interval_s=7),
                                    _facet("box", "comfyui"), host={"discovery_interval_s": 45})
        lone, = self.install(_facet("lone", url="https://lone.invalid"))
        self.assertEqual(main.discovery_interval(own), 7.0)
        self.assertEqual(main.discovery_interval(inherit), 45.0)
        self.assertEqual(main.discovery_interval(lone), float(max(1, main_hci)))
        store.set_backend_host_fields("box", {"discovery_interval_s": None})
        main.rebuild_backends()
        self.assertEqual(main.discovery_interval(self.live(inherit)), float(max(1, main_hci)))


class HostFieldsStore(_StoreCase):
    def test_set_validates_and_none_removes(self):
        store.upsert_backend(_facet("box"))
        for bad in ({"max_concurrent": 0}, {"max_concurrent": True}, {"max_concurrent": "2"},
                    {"parallel_facets": 0}, {"discovery_interval_s": -1},
                    {"discovery_interval_s": False}, {"enabled": True}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                store.set_backend_host_fields("box", bad)
        with self.assertRaises(ValueError):
            store.set_backend_host_fields("nope", {"max_concurrent": 1})
        store.set_backend_host_fields("box", {"max_concurrent": 2, "parallel_facets": False,
                                              "discovery_interval_s": 12.5})
        self.assertEqual({k: store.get_backend_host("box").get(k) for k in CAP_KEYS},
                         {"max_concurrent": 2, "parallel_facets": False,
                          "discovery_interval_s": 12.5})
        store.set_backend_host_fields("box", {"max_concurrent": None})
        r = store.get_backend_host("box")
        self.assertNotIn("max_concurrent", r)
        self.assertEqual(r["parallel_facets"], False)

    def test_keys_survive_upsert_delete_and_stay_with_the_row_on_a_move(self):
        store.upsert_backend(_facet("box", url="http://10.0.0.5:8080/v1"))
        store.upsert_backend(_facet("box", "comfyui", url="http://10.0.0.5:8188"))
        store.upsert_backend(_facet("box", "tts", url="http://10.0.0.5:9000"))
        keys = {"max_concurrent": 2, "parallel_facets": False, "discovery_interval_s": 30}
        store.set_backend_host_fields("box", keys)

        def host_keys(name):
            r = store.get_backend_host(name)
            return {k: r[k] for k in CAP_KEYS if k in r}
        store.upsert_backend(_facet("box", url="http://10.0.0.5:8081/v1", cap=1))   # same host
        self.assertEqual(host_keys("box"), keys)
        store.delete_backend("box", "tts")
        self.assertEqual(host_keys("box"), keys)
        # phase 4: a URL edit no longer moves a facet — move_facet does
        store.upsert_backend(_facet("box", "comfyui", url="http://10.0.0.9:8188"))
        self.assertEqual(self.row_of("box", "comfyui")["name"], "box")
        store.create_backend_host("other")
        store.move_facet("box", "comfyui", "other")
        self.assertEqual(host_keys("box"), keys)
        moved = self.row_of("box", "comfyui")
        self.assertNotEqual(moved["name"], "box")
        self.assertEqual({k: moved[k] for k in CAP_KEYS if k in moved}, {})
        self.assertEqual([r["name"] for r in store.list_backend_hosts()
                          if r["name"] == "box"], ["box"])
        self.assertEqual(store.list_backend_hosts()[0].get("max_concurrent"), 2)

    def test_keys_survive_the_nanogpt_rename(self):
        store.upsert_backend(_facet("nano", "nanogpt_media", url="https://nano.invalid/api"))
        row = self.row_of("nano", "nanogpt_media")["name"]
        store.set_backend_host_fields(row, {"max_concurrent": 3})
        store.migrate_nanogpt()
        r = self.row_of("nano", "nanogpt")
        self.assertIsNotNone(r)
        self.assertEqual(r.get("max_concurrent"), 3)


class StreamHoldsHostSlot(_RuntimeCase):
    def _stream(self, close_early):
        chat, image = self.install(_facet("arli"), _facet("arli", "arliai"),
                                   host={"max_concurrent": 1})

        async def go():
            async def body():
                yield (b'data: {"id":"c","model":"m","choices":[{"index":0,'
                       b'"delta":{"content":"hello"}}]}\n\n')
                yield b'data: [DONE]\n\n'

            def handler(request):
                return httpx.Response(200, headers={"content-type": "text/event-stream"},
                                      content=body())

            async def record_call(**kwargs):
                pass  # no SQLite or stats body writes

            async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
                ctx = adapters.AdapterContext(
                    auth_headers=lambda b: {}, inflight_inc=main._inflight_inc,
                    inflight_dec=main._inflight_dec, cost_usd=lambda *a: 0.0,
                    source_of=lambda r: "test", record_call=record_call,
                    log_enabled=lambda: False, http_client=lambda: client)
                adapter = adapters.OpenAIAdapter(chat, ctx)
                req = adapters.NormalizedRequest(
                    path="/v1/chat/completions", alias="m", real_model="m", stream=True,
                    body={"model": "m", "stream": True,
                          "messages": [{"role": "user", "content": "hi"}]},
                    raw=types.SimpleNamespace(headers={}, client=None,
                                              state=types.SimpleNamespace()))
                resp = await adapter.dispatch(req)
                try:
                    self.assertTrue(main.backend_busy(image))  # headers alone are not completion
                    await resp.body_iterator.__anext__()
                    self.assertTrue(main.backend_busy(image))  # neither is one body chunk
                    if close_early:
                        await resp.body_iterator.aclose()
                    else:
                        async for _ in resp.body_iterator:
                            pass
                    self.assertEqual(self.busy(chat, image), [False, False])
                    self.assertEqual(main.backend_inflight.get("openai:arli"), 0)
                    await asyncio.sleep(0)  # let the in-memory stats coroutine finish
                finally:
                    await resp.body_iterator.aclose()

        asyncio.run(go())

    def test_stream_holds_the_host_slot_until_the_body_ends(self):
        self._stream(close_early=False)

    def test_aborted_stream_releases_the_host_slot(self):
        self._stream(close_early=True)


class ConcurrencyGroupMigration(_StoreCase):
    """A store.db as the pre-phase-3 code left it (v2 migrated, groups on facets)."""

    def old_db(self, rows, default=None, row_cap=None):
        with sqlite3.connect(self.db) as c:
            c.execute("DELETE FROM backends_v2")
            c.execute("DELETE FROM backends")
            c.execute("DELETE FROM settings WHERE key IN "
                      "('backends_v2_migrated', 'concurrency_group_migrated')")
            if default is not None:
                c.execute("INSERT OR REPLACE INTO settings (key, value_json, updated) "
                          "VALUES ('max_concurrent', ?, 0)", (json.dumps(default),))
            for b in rows:
                c.execute("INSERT INTO backends (name, type, json, updated) VALUES (?,?,?,0)",
                          (b["name"], b.get("type", "openai"), store._encode_secret_json(b)))
        store.migrate_backends_v2()
        if row_cap is not None:
            name, cap = row_cap
            store.set_backend_host_fields(name, {"max_concurrent": cap})

    def raw_keys(self):
        with sqlite3.connect(self.db) as c:
            v2 = [f.get("api_key") for (j,) in c.execute("SELECT json FROM backends_v2")
                  for f in json.loads(j)["facets"]]
            legacy = [json.loads(j).get("api_key") for (j,) in c.execute("SELECT json FROM backends")]
        return sorted(filter(None, v2)), sorted(filter(None, legacy))

    def legacy_groups(self):
        with sqlite3.connect(self.db) as c:
            return [json.loads(j).get("concurrency_group")
                    for (j,) in c.execute("SELECT json FROM backends")]

    def test_group_on_one_row_becomes_the_row_cap(self):
        self.old_db([_facet("arli", cap=4, api_key="k1", concurrency_group="core"),
                     _facet("arli", "arliai", cap=2, api_key="k1", concurrency_group="core"),
                     _facet("solo", url="https://solo.invalid", cap=1)])
        keys_before = self.raw_keys()
        with patch.object(store.logger, "warning") as warn:
            self.assertTrue(store.migrate_concurrency_groups())
        warn.assert_not_called()
        arli = store.get_backend_host("arli")
        self.assertEqual(arli["max_concurrent"], 2)
        self.assertNotIn("max_concurrent", store.get_backend_host("solo"))
        for f in store.list_backends():
            self.assertNotIn("concurrency_group", f)
        self.assertEqual(self.legacy_groups(), [None, None, None])
        self.assertEqual(self.raw_keys(), keys_before)          # encrypted keys verbatim
        self.assertEqual(store.get_backend("arli")["api_key"], "k1")
        self.assertNotIn("concurrency_group_migrated", store.get_settings())

    def test_inherited_default_counts_and_an_existing_row_cap_wins(self):
        self.old_db([_facet("arli", cap=4, concurrency_group="core"),
                     _facet("arli", "arliai", concurrency_group="core")], default=3)
        store.migrate_concurrency_groups()
        self.assertEqual(store.get_backend_host("arli")["max_concurrent"], 3)
        self.old_db([_facet("arli", cap=1, concurrency_group="core"),
                     _facet("arli", "arliai", cap=1, concurrency_group="core")],
                    row_cap=("arli", 5))
        store.migrate_concurrency_groups()
        self.assertEqual(store.get_backend_host("arli")["max_concurrent"], 5)

    def test_group_without_a_finite_cap_sets_nothing(self):
        self.old_db([_facet("arli", concurrency_group="core"),
                     _facet("arli", "arliai", cap=0, concurrency_group="core")])
        store.migrate_concurrency_groups()
        self.assertNotIn("max_concurrent", store.get_backend_host("arli"))
        self.assertEqual([f.get("concurrency_group") for f in store.list_backends()],
                         [None, None])

    def test_group_over_several_rows_warns_once_and_sets_no_cap(self):
        self.old_db([_facet("a", url="https://a.invalid", cap=1, concurrency_group="acct"),
                     _facet("b", url="https://b.invalid", cap=1, concurrency_group="acct"),
                     _facet("c", url="https://c.invalid", cap=1, concurrency_group="")])
        with patch.object(store.logger, "warning") as warn:
            self.assertTrue(store.migrate_concurrency_groups())
        self.assertEqual(warn.call_count, 1)
        msg = warn.call_args[0][0]
        for part in ("'acct'", "openai:a", "openai:b", "put them on one backend"):
            self.assertIn(part, msg)
        for name in ("a", "b", "c"):
            self.assertNotIn("max_concurrent", store.get_backend_host(name))
        self.assertEqual([f.get("concurrency_group", "gone") for f in store.list_backends()],
                         ["gone"] * 3)
        self.assertEqual(self.legacy_groups(), [None] * 3)

    def test_idempotent_and_run_by_init(self):
        self.old_db([_facet("arli", cap=2, concurrency_group="core"),
                     _facet("arli", "arliai", cap=2, concurrency_group="core")])
        store.init(self.db)                                     # init runs it
        self.assertEqual(store.get_backend_host("arli")["max_concurrent"], 2)
        store.set_backend_host_fields("arli", {"max_concurrent": None})
        with patch.object(store.logger, "warning") as warn:
            self.assertFalse(store.migrate_concurrency_groups())
            store.init(self.db)
        warn.assert_not_called()
        self.assertNotIn("max_concurrent", store.get_backend_host("arli"))


class GroupFieldGone(unittest.TestCase):
    def test_backend_busy_ignores_a_leftover_group_field(self):
        """A config.yaml backend still carrying concurrency_group shares nothing."""
        a = {"name": "a", "type": "openai", "url": "https://a.invalid", "max_concurrent": 1,
             "concurrency_group": "g"}
        b = dict(a, name="b", url="https://b.invalid")
        with patch.object(main, "backends", [a, b]), \
                patch.object(main, "backend_inflight", {"openai:a": 1}), \
                patch.object(main, "backend_host_row", {}), patch.object(main, "host_rows", {}):
            self.assertTrue(main.backend_busy(a))
            self.assertFalse(main.backend_busy(b))
