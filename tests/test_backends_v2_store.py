"""Backends v2 storage: one row per physical host, its backends as "facets".

Why this fails SILENTLY: the console store moved from one flat row per (name, type)
to `backends_v2` behind the SAME flat API (list/get/upsert/delete_backend). Every way
this can go wrong returns plausible data instead of an error: a migration that groups
by the wrong key (two GPUs merged, or one GPU split), a facade that reorders or drops a
key (routing reads it), an api_key written in plaintext or re-encrypted under a wrong
secret.key (reads as "" — the backend just fails auth), a second boot that migrates
again over newer edits, a facet that silently changes host after a `host`/URL edit
(membership is explicit since phase 4 — tests/test_backend_rows.py), a legacy table that drifts so a ROLLBACK to the old code silently loses edits, renamed
discovery-cache keys (offline backend → 403 instead of 503), and the NanoGPT identity
migration rewriting only one of the two tables.
"""
import json
import os
import sqlite3
import sys
import tempfile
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
finally:
    os.chdir(_prev)
    _tmp.cleanup()
    del _tmp


# A prod-like store: llama-swap + ComfyUI on one IP under one name, a box with an
# explicit host label whose URLs differ, and cloud accounts that must stay alone.
ROWS = [
    {"name": "dx10-02", "type": "openai", "url": "http://192.168.8.32:8080/v1", "enabled": True},
    {"name": "dx10-02", "type": "comfyui", "url": "http://192.168.8.32:8188", "enabled": True},
    {"name": "k12-llm", "type": "openai", "url": "http://192.168.8.37:8080/v1", "host": " k12 "},
    {"name": "k12-gpu", "type": "comfyui", "url": "http://192.168.8.40:8188", "host": "k12"},
    {"name": "together", "type": "openai", "url": "https://api.together.xyz/v1",
     "api_key": "tg-secret", "paid": True},
    {"name": "openrouter", "type": "openai", "url": "https://openrouter.ai/api/v1",
     "api_key": "or-secret"},
    {"name": "claude", "type": "anthropic", "url": "https://openrouter.ai/api",
     "api_key": "an-secret"},
    {"name": "nokey", "url": ""},
]


def _key(b):
    return (b["name"], b.get("type", "openai"))


class _Case(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        saved = (store._DB_PATH, store._active, store._MASTER_KEY)

        def restore():
            store._DB_PATH, store._active, store._MASTER_KEY = saved
        self.addCleanup(restore)
        store._MASTER_KEY = os.urandom(32)
        self.db = os.path.join(self.tmp.name, "store.db")

    def legacy_db(self, rows=ROWS):
        """A store.db as the PREVIOUS code left it: no backends_v2, no marker, the
        flat rows written exactly as its upsert_backend did (api_key encrypted)."""
        store.init(self.db)
        with sqlite3.connect(self.db) as c:
            c.execute("DROP TABLE backends_v2")
            c.execute("DELETE FROM settings WHERE key='backends_v2_migrated'")
            c.execute("DELETE FROM backends")
            for b in rows:
                c.execute("INSERT INTO backends (name, type, json, updated) VALUES (?,?,?,0)",
                          (b["name"], b.get("type", "openai"), store._encode_secret_json(b)))

    def legacy_read(self):
        """The old code's list_backends(): SELECT json FROM backends, decrypt."""
        with sqlite3.connect(self.db) as c:
            return [store._decode_secret_json(r[0]) for r in
                    c.execute("SELECT json FROM backends ORDER BY name, type").fetchall()]

    def raw(self, sql, *args):
        with sqlite3.connect(self.db) as c:
            return c.execute(sql, args).fetchall()

    def hosts(self):
        return {h["name"]: h for h in store.list_backend_hosts()}


class Migration(_Case):
    def test_groups_by_host_like_main_backend_host(self):
        """One GPU box = one v2 backend; an explicit host beats the URL IP; cloud
        accounts on different hostnames are never merged. The grouping rule is the
        one main.backend_host uses (a drift would split/merge boxes differently from
        the host-level policies)."""
        self.legacy_db()
        store.init(self.db)
        h = self.hosts()
        self.assertEqual(sorted(_key(f) for f in h["dx10-02"]["facets"]),
                         [("dx10-02", "comfyui"), ("dx10-02", "openai")])
        self.assertEqual(h["dx10-02"]["address"], "192.168.8.32")
        self.assertEqual(h["dx10-02"]["group_key"], "192.168.8.32")
        self.assertEqual(sorted(_key(f) for f in h["k12"]["facets"]),
                         [("k12-gpu", "comfyui"), ("k12-llm", "openai")])
        self.assertEqual(h["k12"]["group_key"], "k12")
        self.assertEqual(sorted(_key(f) for f in h["claude"]["facets"]),     # first facet's name
                         [("claude", "anthropic"), ("openrouter", "openai")])
        self.assertEqual([_key(f) for f in h["together"]["facets"]], [("together", "openai")])
        self.assertEqual([_key(f) for f in h["nokey"]["facets"]], [("nokey", "openai")])
        self.assertEqual(h["nokey"]["address"], "")
        self.assertEqual(len(h), 5)
        for b in ROWS + [{"name": "x", "url": "not a url"}, {"name": "y", "host": "  ",
                                                             "url": "http://[::1]:80/"}]:
            self.assertEqual(store.backend_group_key(b), main.backend_host(b))

    def test_mixed_names_on_an_ip_take_the_first_facet_name_and_names_stay_unique(self):
        """Without an explicit non-IP host the v2 name is the first facet's name; a
        name already taken gets -2 instead of merging two hosts into one row."""
        self.legacy_db([
            {"name": "b-llm", "url": "http://10.0.0.5:8080/v1"},
            {"name": "a-img", "type": "comfyui", "url": "http://10.0.0.5:8188", "host": "10.0.0.5"},
            {"name": "a-img", "url": "http://10.0.0.9:8080/v1"},
        ])
        store.init(self.db)
        h = self.hosts()
        self.assertEqual(sorted(h), ["a-img", "a-img-2"])
        self.assertEqual(sorted(_key(f) for f in h["a-img"]["facets"]),
                         [("a-img", "comfyui"), ("b-llm", "openai")])
        self.assertEqual([_key(f) for f in h["a-img-2"]["facets"]], [("a-img", "openai")])

    def test_flat_facade_returns_exactly_the_old_dicts(self):
        """main/admin read the facade: every dict, every key, the order and the
        decrypted api_key must be what the old table gave."""
        self.legacy_db()
        before = self.legacy_read()
        store.init(self.db)
        self.assertEqual(store.list_backends(), before)
        for b in before:
            self.assertEqual(store.get_backend(b["name"], b.get("type", "openai")), b)
        self.assertEqual(store.get_backend("nokey"), before[[_key(b) for b in before]
                                                            .index(("nokey", "openai"))])
        self.assertIsNone(store.get_backend("dx10-02", "anthropic"))
        self.assertEqual(self.legacy_read(), before)          # old table untouched

    def test_idempotent(self):
        """A second boot must not migrate again (it would overwrite edits made in v2
        with the stale legacy rows)."""
        self.legacy_db()
        store.init(self.db)
        first = self.raw("SELECT name, json FROM backends_v2 ORDER BY name")
        self.assertFalse(store.migrate_backends_v2())
        store.init(self.db)
        self.assertEqual(self.raw("SELECT name, json FROM backends_v2 ORDER BY name"), first)
        # an edit after migration survives a reboot
        store.upsert_backend({**ROWS[0], "enabled": False})
        store.init(self.db)
        self.assertFalse(store.get_backend("dx10-02")["enabled"])

    def test_empty_and_new_db(self):
        """A fresh install migrates nothing, sets the marker, and works normally."""
        store.init(self.db)
        self.assertEqual(store.list_backends(), [])
        self.assertEqual(self.raw("SELECT key FROM settings WHERE key='backends_v2_migrated'"),
                         [("backends_v2_migrated",)])
        self.assertNotIn("backends_v2_migrated", store.get_settings())
        store.upsert_backend(ROWS[4])
        self.assertEqual(store.list_backends(), [ROWS[4]])

    def test_api_key_never_plaintext_and_copied_verbatim(self):
        """The migration copies the encrypted token byte-for-byte (no decrypt →
        nothing to lose under a wrong secret.key); a legacy plaintext key is
        encrypted; facade writes encrypt; reads decrypt."""
        self.legacy_db()
        with sqlite3.connect(self.db) as c:
            c.execute("UPDATE backends SET json=? WHERE name='nokey'",
                      (json.dumps({"name": "nokey", "url": "", "api_key": "legacy-plain"}),))
        old_tok = {r[0]: json.loads(r[1]).get("api_key") for r in
                   self.raw("SELECT name, json FROM backends WHERE type='openai'")}
        store.init(self.db)
        raw = " ".join(r[0] for r in self.raw("SELECT json FROM backends_v2"))
        for secret in ("tg-secret", "or-secret", "an-secret", "legacy-plain"):
            self.assertNotIn(secret, raw)
        v2_tok = {f["name"]: f.get("api_key") for r in self.raw("SELECT json FROM backends_v2")
                  for f in json.loads(r[0])["facets"] if f.get("type", "openai") == "openai"}
        self.assertEqual(v2_tok["together"], old_tok["together"])
        self.assertTrue(v2_tok["nokey"].startswith("enc:v1:"))
        self.assertEqual(store.get_backend("nokey")["api_key"], "legacy-plain")
        store.upsert_backend({**ROWS[4], "api_key": "new-secret"})
        raw = " ".join(r[0] for r in self.raw("SELECT json FROM backends_v2"))
        legacy = " ".join(r[0] for r in self.raw("SELECT json FROM backends"))
        self.assertNotIn("new-secret", raw + legacy)
        self.assertEqual(store.get_backend("together")["api_key"], "new-secret")
        self.assertEqual([h for h in store.list_backend_hosts() if h["name"] == "together"][0]
                         ["facets"][0]["api_key"], "new-secret")
        self.assertEqual(store.get_backend_host("together")["facets"][0]["api_key"], "new-secret")
        self.assertIsNone(store.get_backend_host("nope"))

    def test_discovery_cache_keys_still_match_every_facet(self):
        """backend_models/backend_context are keyed "type:name"; the migration
        renames nothing, so every facet still finds its cache (offline → 503)."""
        self.legacy_db()
        for b in ROWS:
            bid = f'{b.get("type", "openai")}:{b["name"]}'
            store.save_backend_models(bid, {"m-" + b["name"]})
            store.save_backend_context(bid, {"m": 4096})
        store.init(self.db)
        models, ctx = store.load_backend_models(), store.load_backend_context()
        facets = [f for h in store.list_backend_hosts() for f in h["facets"]]
        self.assertEqual(len(facets), len(ROWS))
        for f in facets:
            self.assertIn(main.backend_id(f), models)
            self.assertIn(main.backend_id(f), ctx)
        self.assertEqual(set(models), {main.backend_id(b) for b in ROWS})


class Facade(_Case):
    def setUp(self):
        super().setUp()
        self.legacy_db()
        store.init(self.db)
        self.model = {_key(b): dict(b) for b in ROWS}       # what the OLD code would hold

    def model_list(self):
        return [self.model[k] for k in sorted(self.model)]

    def check(self):
        self.assertEqual(store.list_backends(), self.model_list())
        self.assertEqual(self.legacy_read(), self.model_list())    # dual-write

    def test_same_host_edit_updates_in_place(self):
        """An edit that keeps the host stays in its row (no new host appears)."""
        b = {**ROWS[1], "url": "http://192.168.8.32:8189", "max_concurrent": 2}
        store.upsert_backend(b)
        self.model[_key(b)] = b
        self.check()
        h = self.hosts()
        self.assertEqual(len(h), 5)
        self.assertIn(b, h["dx10-02"]["facets"])

    def test_host_change_keeps_facet_in_its_row_new_facets_follow_the_legacy_rule(self):
        """Phase 4 (membership explicit): editing host/URL of an EXISTING facet updates
        it in place in its row — it no longer moves to the row its new host matches;
        the row's group_key (the legacy matching key) is not rewritten either. A NEW
        facet without host_row still joins by the legacy rule (made if needed)."""
        edited = {**ROWS[0], "url": "http://192.168.8.40:8080/v1", "host": "k12"}
        store.upsert_backend(edited)
        self.model[_key(edited)] = edited
        self.check()
        h = self.hosts()
        self.assertIn(edited, h["dx10-02"]["facets"])
        self.assertNotIn(_key(edited), [_key(f) for f in h["k12"]["facets"]])
        lone = {**ROWS[4], "url": "https://api.together.ai/v1"}
        store.upsert_backend(lone)
        self.model[_key(lone)] = lone
        self.check()
        h = self.hosts()
        self.assertEqual(h["together"]["group_key"], "api.together.xyz")
        self.assertEqual(h["together"]["facets"], [lone])
        self.assertEqual(len(h), 5)
        joins = {"name": "k12-tts", "type": "tts", "url": "http://192.168.8.41:9000", "host": "k12"}
        store.upsert_backend(joins)
        self.model[_key(joins)] = joins
        self.check()
        self.assertIn(joins, self.hosts()["k12"]["facets"])
        new = {"name": "fresh", "type": "comfyui", "url": "http://10.1.1.1:8188"}
        store.upsert_backend(new)
        self.model[_key(new)] = new
        self.check()
        self.assertEqual(self.hosts()["fresh"]["group_key"], "10.1.1.1")
        # a new facet whose name is already a host's name → unique host name
        clash = {"name": "together", "type": "comfyui", "url": "http://10.2.2.2:8188"}
        store.upsert_backend(clash)
        self.model[_key(clash)] = clash
        self.check()
        self.assertEqual(self.hosts()["together-2"]["facets"], [clash])

    def test_delete_removes_facet_and_leaves_the_row(self):
        """delete_backend removes exactly one facet; since phase 4 the row persists
        when its last facet goes (only delete_backend_host deletes a row)."""
        store.delete_backend("dx10-02", "comfyui")
        del self.model[("dx10-02", "comfyui")]
        self.check()
        self.assertEqual([_key(f) for f in self.hosts()["dx10-02"]["facets"]],
                         [("dx10-02", "openai")])
        store.delete_backend("dx10-02")
        del self.model[("dx10-02", "openai")]
        self.check()
        self.assertEqual(self.hosts()["dx10-02"]["facets"], [])
        store.delete_backend("does-not-exist", "openai")
        self.check()

    def test_rollback_reads_current_data_the_old_way(self):
        """After migration + edits (incl. the admin rename = delete + upsert), the
        old code reading `SELECT json FROM backends` sees exactly the current data."""
        store.delete_backend("k12-llm", "openai")
        renamed = {**ROWS[2], "name": "k12-chat"}
        store.upsert_backend(renamed)
        store.upsert_backend({**ROWS[5], "api_key": "rotated"})
        self.assertEqual(self.legacy_read(), store.list_backends())
        tok = {json.loads(r[0])["name"]: json.loads(r[0]).get("api_key")
               for r in self.raw("SELECT json FROM backends")}
        self.assertTrue(tok["openrouter"].startswith("enc:v1:"))
        self.assertEqual(store.decrypt_secret(tok["openrouter"]), "rotated")


class NanoGPTOrder(_Case):
    LEGACY = [{"name": "nano", "type": "nanogpt_media", "url": "https://nano-gpt.com/api",
               "api_key": "media-secret"},
              {"name": "nano", "type": "nanogpt", "url": "https://nano-gpt.com/api",
               "api_key": "text-secret"},
              ROWS[0]]

    def assert_consistent(self):
        flat = store.list_backends()
        self.assertEqual(self.legacy_read(), flat)
        keys = [_key(b) for b in flat]
        self.assertIn(("nano-media", "nanogpt"), keys)
        self.assertNotIn(("nano", "nanogpt_media"), keys)
        self.assertEqual(store.get_backend("nano-media", "nanogpt")["api_key"], "media-secret")
        self.assertEqual(sorted(_key(f) for f in self.hosts()["nano"]["facets"]),
                         [("nano", "nanogpt"), ("nano-media", "nanogpt")])
        self.assertIn("nanogpt:nano-media", store.load_backend_models())

    def test_nanogpt_then_v2(self):
        """Old code's DB, NanoGPT identities migrated on the legacy table first, then
        the v2 migration copies the already-renamed rows."""
        self.legacy_db(self.LEGACY)
        store.save_backend_models("nanogpt_media:nano", {"img"})
        self.assertEqual(store.migrate_nanogpt(), {"nano": "nano-media"})
        store.init(self.db)
        self.assert_consistent()

    def test_v2_then_nanogpt(self):
        """The real boot order (store.init migrates to v2, then load_config runs the
        NanoGPT migration): the rename must land in backends_v2 AND the legacy copy;
        repeating it (every config hot reload) changes nothing."""
        self.legacy_db(self.LEGACY)
        store.save_backend_models("nanogpt_media:nano", {"img"})
        store.init(self.db)
        self.assertEqual(store.migrate_nanogpt(), {"nano": "nano-media"})
        self.assert_consistent()
        snap = (self.raw("SELECT json FROM backends_v2 ORDER BY name"),
                self.raw("SELECT json FROM backends ORDER BY name, type"))
        store.migrate_nanogpt()
        self.assertEqual((self.raw("SELECT json FROM backends_v2 ORDER BY name"),
                          self.raw("SELECT json FROM backends ORDER BY name, type")), snap)

    def test_facade_written_legacy_type_after_v2(self):
        """A nanogpt_media row written through the facade on a v2 store is renamed
        in both tables, encrypted token moved verbatim."""
        store.init(self.db)
        store.upsert_backend(self.LEGACY[0])
        tok = [f for r in self.raw("SELECT json FROM backends_v2")
               for f in json.loads(r[0])["facets"]][0]["api_key"]
        store.migrate_nanogpt()
        self.assertEqual(self.legacy_read(), store.list_backends())
        self.assertEqual(store.list_backends(), [{**self.LEGACY[0], "type": "nanogpt"}])
        after = [f for r in self.raw("SELECT json FROM backends_v2")
                 for f in json.loads(r[0])["facets"]][0]["api_key"]
        self.assertEqual(after, tok)


if __name__ == "__main__":
    unittest.main()
