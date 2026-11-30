"""Persistent per-(alias, backend) run_profile in jobs.db and VRAM display in admin.

Why this file exists (every failure here is SILENT):
  - `jobs.prune_once` deletes finished job rows past their TTL. While `node_time_records`
    read `jobs.meta_json`, pruning silently erased both the alias's whole-workflow ETA
    profile and its measured VRAM footprint.
  - Keeping every run forever would grow `run_profile` without bound, and keeping the
    60-point `hw` curves would bloat every profile row for data nothing reads.
  - Failed, cancelled, or `node_times`-less jobs reaching `run_profile` would poison
    both the timing median and the VRAM summary.
  - Renaming or deleting an alias without updating `run_profile` orphans history or
    leaks an old alias's measurements onto a newly created one of the same name.
  - In the alias editor (`admin._backends_section`), missing `backend_vram_total` must
    preserve `<option>{name}</option>`, while known capacities show GB VRAM and warn
    when Ø VRAM approaches or exceeds the backend's VRAM.

Run: venv/bin/python -m unittest tests.test_run_profile -v
"""
import json
import os
import sqlite3
import sys
import tempfile
import time
import unittest
from unittest import mock

_here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _here)
import admin  # noqa: E402
import jobs  # noqa: E402
import store  # noqa: E402


def _rec(s=10.0, proc_mib=None, dev_mib=None, total_mib=None, curves=False):
    rec = {"v": 1, "nodes": [{"id": "1", "title": "KSampler", "s": s}],
           "cached": ["4"], "total_s": s, "wait_s": 0.5}
    hw = {}
    if curves:
        hw["gpu"] = [10, 50, 90]
        hw["vram"] = [1024, 2048, 4096]
        hw["gpu_avg"] = 50
    if dev_mib is not None:
        hw["vram_max"] = dev_mib
    if proc_mib is not None:
        hw["vram_proc_max"] = proc_mib
    if total_mib is not None:
        hw["vram_total"] = total_mib
    if hw:
        rec["hw"] = hw
    return rec


class RunProfileStore(unittest.TestCase):

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self._saved = (jobs._DB_PATH, jobs._BLOB_DIR, jobs._DEFAULT_TTL, jobs._active)
        self.db = os.path.join(self._tmp.name, "jobs.db")
        self.blobs = os.path.join(self._tmp.name, "blobs")
        jobs.init(self.db, self.blobs)

    def tearDown(self):
        jobs._DB_PATH, jobs._BLOB_DIR, jobs._DEFAULT_TTL, jobs._active = self._saved
        self._tmp.cleanup()

    def _done_job(self, alias, backend, rec, ttl_s=86400, run_backend=None):
        jid = jobs.create("text2img", alias, backend, ttl_s=ttl_s)
        jobs.set_status(jid, "running")
        meta = {"backend": run_backend or backend}
        if rec is not None:
            meta["node_times"] = rec
        jobs.complete(jid, [], meta)
        return jid

    def test_a_profile_survives_ttl_pruning(self):
        jid = self._done_job("flux", "gpu1", _rec(12.5, proc_mib=14336), ttl_s=1)
        self.assertEqual([r["total_s"] for r in jobs.node_time_records("flux", "gpu1")], [12.5])
        with jobs._conn() as c:
            c.execute("UPDATE jobs SET created = ? WHERE id = ?", (int(time.time()) - 100, jid))
        self.assertEqual(jobs.prune_once(), 1)
        self.assertIsNone(jobs.get(jid))
        recs = jobs.node_time_records("flux", "gpu1")
        self.assertEqual(len(recs), 1)
        self.assertEqual((recs[0]["total_s"], recs[0]["hw"]["vram_proc_max"]), (12.5, 14336))

    def test_b_keeps_newest_ten_per_alias_and_backend(self):
        for i in range(12):
            self._done_job("flux", "gpu1", _rec(float(i + 1), proc_mib=1000 + i))
        self._done_job("flux", "gpu2", _rec(99.0, proc_mib=8000))
        g1 = [r["total_s"] for r in jobs.node_time_records("flux", "gpu1", limit=20)]
        g2 = [r["total_s"] for r in jobs.node_time_records("flux", "gpu2", limit=20)]
        self.assertEqual(g1, [float(i) for i in range(12, 2, -1)])
        self.assertEqual(g2, [99.0])
        by_b = jobs.profile_records_by_backend("flux")
        self.assertEqual(len(by_b["gpu1"]), 10)
        self.assertEqual([r["total_s"] for r in by_b["gpu2"]], [99.0])

        # Failover re-points backend on complete: stored under the backend that actually ran.
        self._done_job("other", "gpu1", _rec(7.0, proc_mib=4096), run_backend="gpu2")
        self.assertEqual(jobs.node_time_records("other", "gpu1"), [])
        self.assertEqual(len(jobs.node_time_records("other", "gpu2")), 1)

    def test_c_backfills_when_run_profile_is_empty(self):
        for i in range(12):
            self._done_job("wan", "gpu1", _rec(float(i + 1), dev_mib=12000 + i), ttl_s=86400)
        self._done_job("wan", "gpu2", _rec(42.0, dev_mib=9000))
        # Corrupt / incomplete rows in `jobs` must be skipped without aborting backfill.
        c = sqlite3.connect(self.db)
        c.execute("INSERT INTO jobs(id,created,updated,status,alias,backend,ttl_s,meta_json) "
                  "VALUES('bad1',1,2,'done','','gpu1',86400,'{\"node_times\":{\"v\":1}}')")
        c.execute("INSERT INTO jobs(id,created,updated,status,alias,backend,ttl_s,meta_json) "
                  "VALUES('bad2',1,2,'done','wan','gpu1',86400,'{not-json\"node_times\"')")
        c.execute("DROP TABLE run_profile")
        c.commit()
        c.close()

        jobs.init(self.db, self.blobs)
        g1 = [r["total_s"] for r in jobs.node_time_records("wan", "gpu1", limit=20)]
        self.assertEqual(g1, [float(i) for i in range(12, 2, -1)])
        self.assertEqual([r["total_s"] for r in jobs.node_time_records("wan", "gpu2")], [42.0])

    def test_d_compact_record_strips_curves_and_keeps_scalars(self):
        orig = _rec(15.0, proc_mib=11000, dev_mib=13000, total_mib=24576, curves=True)
        comp = jobs._compact_record(orig)
        self.assertIn("gpu", orig["hw"])                     # input not mutated
        self.assertEqual(comp["hw"], {"gpu_avg": 50, "vram_max": 13000,
                                      "vram_proc_max": 11000, "vram_total": 24576})
        for k in ("v", "nodes", "cached", "total_s", "wait_s"):
            self.assertEqual(comp[k], orig[k])

    def test_e_failed_missing_node_times_and_cancelled_jobs_write_nothing(self):
        # 1. Failed job (even with node_times merged into meta)
        j1 = jobs.create("text2img", "a", "gpu1")
        jobs.set_status(j1, "running")
        jobs.merge_meta(j1, {"node_times": _rec(5.0, proc_mib=4096)})
        jobs.fail(j1, "OOM")
        # 2. Done job without node_times
        self._done_job("a", "gpu1", None)
        # 3. Cancelled job (no longer live) when complete / complete_json runs late
        j3 = jobs.create("text2img", "a", "gpu1")
        jobs.set_status(j3, "running")
        jobs.fail(j3, "cancelled by user")
        jobs.complete(j3, [], {"backend": "gpu1", "node_times": _rec(8.0, proc_mib=4096)})
        jobs.complete_json(j3, {"ok": 1}, {"backend": "gpu1", "node_times": _rec(9.0, proc_mib=4096)})

        self.assertEqual(jobs.node_time_records("a"), [])
        self.assertEqual(jobs.profile_records_by_backend("a"), {})

    def test_f_rename_and_delete_profile_alias(self):
        self._done_job("old_name", "gpu1", _rec(10.0, proc_mib=8192))
        self._done_job("keep_me", "gpu1", _rec(20.0, proc_mib=6144))

        jobs.rename_profile_alias("old_name", "new_name")
        self.assertEqual(jobs.node_time_records("old_name"), [])
        self.assertEqual([r["total_s"] for r in jobs.node_time_records("new_name")], [10.0])

        jobs.delete_profile_alias("new_name")
        self.assertEqual(jobs.node_time_records("new_name"), [])
        self.assertEqual([r["total_s"] for r in jobs.node_time_records("keep_me")], [20.0])

        # Also wired through admin._rename_gen_alias and admin.delete
        stmp = tempfile.TemporaryDirectory()
        saved_store = (store._DB_PATH, store._active)
        try:
            store.init(os.path.join(stmp.name, "store.db"))
            store.upsert("keep_me", [{"backend": "gpu1", "workflow_json": {}}])
            new_a, taken = admin._rename_gen_alias("keep_me", {"new_alias": "renamed_ui"})
            self.assertEqual((new_a, taken), ("renamed_ui", ""))
            store.upsert("renamed_ui", [{"backend": "gpu1", "workflow_json": {}}])
            self.assertEqual(len(jobs.node_time_records("renamed_ui")), 1)

            import asyncio
            req = type("Req", (), {"query_params": {"alias": "renamed_ui"}})()
            asyncio.run(admin.delete(req))
            self.assertEqual(jobs.node_time_records("renamed_ui"), [])
        finally:
            store._DB_PATH, store._active = saved_store
            stmp.cleanup()

        # Inactive job store: all helpers are safe no-ops
        jobs._active = False
        self.assertEqual(jobs.node_time_records("keep_me"), [])
        self.assertEqual(jobs.profile_records_by_backend("keep_me"), {})
        jobs.rename_profile_alias("x", "y")
        jobs.delete_profile_alias("y")

    def test_g_admin_backends_section_renders_vram_options_and_warnings(self):
        self.addCleanup(lambda: admin.bind(backend_vram_total=lambda n: None))
        self._done_job("portrait", "gpu1", _rec(10.0, proc_mib=14336, dev_mib=16384, total_mib=24576))
        self._done_job("portrait", "gpu1", _rec(12.0, proc_mib=16384, dev_mib=18432, total_mib=24576))

        backends = [{"name": "gpu1", "type": "comfyui"},
                    {"name": "gpu2", "type": "comfyui"},
                    {"name": "rp", "type": "runpod"}]
        admin.bind(backend_vram_total=lambda n: (24 << 30) if n in ("gpu1", "gpu2") else None)
        with mock.patch.object(admin, "_gen_backends", lambda: backends):
            html = admin._backends_section("portrait", [{"backend": "gpu1", "workflow_json": {}}])
        # Ø = 15360 MiB = 15.0 GB, max = 16384 MiB = 16.0 GB, backend VRAM = 24.0 GB
        for want in ("<th>Ø VRAM</th>", "<th>backend VRAM</th>", "15.0 GB", "16.0 GB",
                     "<td>2</td>", "24.0 GB", "Measured for this alias: Ø 15.0 GB (max 16.0 GB, 2 runs)",
                     "ComfyUI process VRAM",
                     "VRAM = peak per run held by ComfyUI's torch, mean of the last 10 runs.",
                     '<option value="gpu2">gpu2 — 24.0 GB VRAM</option>',
                     "<option>rp</option>"):
            self.assertIn(want, html)
        self.assertNotIn("color:#f87171", html)

        # Ø > backend total → red (#f87171)
        admin.bind(backend_vram_total=lambda n: 12 << 30)
        with mock.patch.object(admin, "_gen_backends", lambda: backends):
            over = admin._backends_section("portrait", [{"backend": "gpu1", "workflow_json": {}}])
        self.assertIn("color:#f87171", over)

        # 0.9 < Ø / total <= 1.0 → amber (#fbbf24) (15 GB / 16 GB = 0.9375)
        admin.bind(backend_vram_total=lambda n: 16 << 30)
        with mock.patch.object(admin, "_gen_backends", lambda: backends):
            warn = admin._backends_section("portrait", [{"backend": "gpu1", "workflow_json": {}}])
        self.assertIn("color:#fbbf24", warn)

        # Device fallback when old records have no vram_proc_max
        self._done_job("legacy_alias", "gpu1", _rec(9.0, dev_mib=10240, total_mib=16384))
        admin.bind(backend_vram_total=lambda n: None)
        with mock.patch.object(admin, "_gen_backends", lambda: backends):
            leg = admin._backends_section("legacy_alias", [{"backend": "gpu1", "workflow_json": {}}])
        self.assertIn("10.0 GB (device)", leg)
        self.assertIn('title="whole device incl. other processes"', leg)
        self.assertIn("<option>gpu2</option>", leg)

    def test_h_backends_section_survives_unopenable_jobs_db(self):
        """A stale/deleted `jobs._DB_PATH` while `jobs` is active must never break the
        alias editor — `_backends_section` logs once and renders `—`."""
        jobs._active = True
        jobs._DB_PATH = os.path.join(self._tmp.name, "gone_dir", "gone_sub", "jobs.db")
        with self.assertLogs(admin.logger, level="WARNING"):
            html = admin._backends_section("portrait", [{"backend": "gpu1", "workflow_json": {}}])
        self.assertIn("<td>—</td>", html)
        self.assertIn("<td>0</td>", html)


if __name__ == "__main__":
    unittest.main()
