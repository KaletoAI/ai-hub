"""Job history (`jobs.job_history` + `job_history_thumb`) and the workflow/pin hashes.

Why this file exists (every failure here is SILENT):
  - `jobs.prune_once` deletes a finished job row + its files after the TTL (prod: 48 h).
    If the history were written by the prune, by nothing, or deleted with the job, the
    prompt, seed, parameters, error and output hashes would vanish without a trace.
  - A history write that raises inside a terminal writer would turn a finished job into
    a crash; a summary upsert that overwrote the thumbnail would silently drop it.
  - The terminal state is final: a late second fail/complete must not rewrite history.
  - A cleared Server-tab field is stored as "" — `history_days` must not break startup.
  - Capping `inputs` like any other meta value would cut long prompts and make the
    history useless for reproducing a run.
  - Chat/response jobs and live jobs must not enter the history.
  - `workflow_sha` must be stable across seeds/prompts/job ids (else it identifies
    nothing) and change with the template; `pins_sha` must follow pins/bypass only.

Run: venv/bin/python -m unittest tests.test_job_history -v
"""
import asyncio
import io
import json
import os
import sys
import tempfile
import time
import unittest
import unittest.mock
from types import SimpleNamespace

_here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _here)
import adapters  # noqa: E402
import jobs  # noqa: E402
from PIL import Image  # noqa: E402
from tests import test_gen_build as gb  # noqa: E402


def _png(w=600, h=400, color=(200, 30, 30)):
    buf = io.BytesIO()
    Image.new("RGB", (w, h), color).save(buf, format="PNG")
    return buf.getvalue()


def _blob(data, mime="image/png", kind="image"):
    return SimpleNamespace(data=data, mime=mime, kind=kind, name=None)


class HistoryStore(unittest.TestCase):

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self._saved = (jobs._DB_PATH, jobs._BLOB_DIR, jobs._DEFAULT_TTL, jobs._active,
                       jobs._HISTORY_DAYS)
        self.db = os.path.join(self._tmp.name, "jobs.db")
        self.blobs = os.path.join(self._tmp.name, "blobs")
        jobs.init(self.db, self.blobs)

    def tearDown(self):
        (jobs._DB_PATH, jobs._BLOB_DIR, jobs._DEFAULT_TTL, jobs._active,
         jobs._HISTORY_DAYS) = self._saved
        self._tmp.cleanup()

    def _job(self, task="text2img", ttl_s=86400, owner="default", inputs=None):
        jid = jobs.create(task, "flux", "gpu1", ttl_s=ttl_s, owner=owner)
        jobs.set_inputs(jid, inputs or {"prompt": "a red fox", "params": {"steps": 20}})
        jobs.set_status(jid, "running")
        return jid

    def _expire(self, jid):
        with jobs._conn() as c:
            c.execute("UPDATE jobs SET created=?, ttl_s=1 WHERE id=?",
                      (int(time.time()) - 100, jid))

    def test_a_done_job_history_and_thumb_survive_the_ttl_prune(self):
        """The history row + WebP thumbnail are written at completion and outlive the job."""
        jid = self._job()
        png = _png()
        jobs.complete(jid, [_blob(png)], {"backend": "gpu1", "seed": 7})
        h = jobs.history_get(jid)
        self.assertEqual(h["status"], "done")
        self.assertTrue(h["has_thumb"])
        self.assertEqual(h["summary"]["seed"], 7)
        self.assertEqual(h["summary"]["inputs"]["prompt"], "a red fox")
        out = h["summary"]["outputs"][0]
        self.assertEqual(out["bytes"], len(png))
        self.assertEqual(len(out["sha256"]), 64)
        self.assertNotIn("filename", out)
        data, mime = jobs.history_thumb(jid)
        self.assertEqual(mime, "image/webp")
        with Image.open(io.BytesIO(data)) as im:
            self.assertEqual(im.format, "WEBP")
            self.assertLessEqual(max(im.size), 256)
        self._expire(jid)
        self.assertEqual(jobs.prune_once(), 1)
        self.assertIsNone(jobs.get(jid))
        self.assertFalse(os.path.exists(os.path.join(self.blobs, jid)))
        self.assertEqual(jobs.history_get(jid)["summary"]["seed"], 7)
        self.assertIsNotNone(jobs.history_thumb(jid))

    def test_b_first_terminal_write_wins_in_history(self):
        """fail() records error + attempts; a later fail/complete changes nothing."""
        jid = self._job()
        jobs.fail(jid, "boom", {"attempts": 2})
        jobs.fail(jid, "second", {"attempts": 9})
        jobs.complete(jid, [_blob(_png())], {"backend": "gpu1"})
        h = jobs.history_get(jid)
        self.assertEqual((h["status"], h["error"]), ("failed", "boom"))
        self.assertEqual(h["summary"]["attempts"], 2)
        self.assertFalse(h["has_thumb"])

    def test_c_merge_meta_and_hand_over_update_history_keep_thumb_and_updated(self):
        """Late facts and a new owner reach the history; the thumbnail and `updated` stay."""
        jid = self._job()
        jobs.complete(jid, [_blob(_png())], {"backend": "gpu1"})
        before = jobs.get(jid)["updated"]
        jobs.merge_meta(jid, {"cloud_task_id": "t-1"})
        self.assertTrue(jobs.hand_over(jid, "anima"))
        h = jobs.history_get(jid)
        self.assertEqual(h["summary"]["cloud_task_id"], "t-1")
        self.assertEqual(h["owner"], "anima")
        self.assertTrue(h["has_thumb"])
        self.assertEqual(jobs.get(jid)["updated"], before)
        self.assertEqual(h["finished"], before)
        f = self._job()
        jobs.fail(f, "cancelled")
        jobs.merge_meta(f, {"cloud_task_id": "t-2"})
        self.assertEqual(jobs.history_get(f)["summary"]["cloud_task_id"], "t-2")

    def test_c2_blank_or_bad_history_days_falls_back_to_default(self):
        """A cleared Server-tab field arrives as "" — init must not raise."""
        for v in ("", None, "abc", "  "):
            jobs.init(self.db, self.blobs, history_days=v)
            self.assertEqual(jobs._HISTORY_DAYS, 365.0)
        jobs.init(self.db, self.blobs, history_days="30")
        self.assertEqual(jobs._HISTORY_DAYS, 30.0)

    def test_c3_a_long_prompt_is_kept_whole(self):
        """`inputs` is exempt from the 8 KB value cap — the prompt is the point."""
        prompt = "word " * 2000                     # 10 KB
        jid = self._job(inputs={"prompt": prompt})
        jobs.complete(jid, [], {"backend": "gpu1"})
        self.assertEqual(jobs.history_get(jid)["summary"]["inputs"]["prompt"], prompt)

    def test_d_history_prune_honours_days_and_zero_keeps_forever(self):
        """Rows older than history_days go (with their thumb); 0 deletes nothing."""
        old, new = self._job(), self._job()
        jobs.complete(old, [_blob(_png())], {})
        jobs.complete(new, [], {})
        with jobs._conn() as c:
            c.execute("UPDATE job_history SET finished=? WHERE job_id=?",
                      (int(time.time()) - 400 * 86400, old))
        jobs._HISTORY_DAYS = 0
        self.assertEqual(jobs.history_prune_once(), 0)
        jobs._HISTORY_DAYS = 365
        self.assertEqual(jobs.history_prune_once(), 1)
        self.assertIsNone(jobs.history_get(old))
        self.assertIsNone(jobs.history_thumb(old))
        self.assertIsNotNone(jobs.history_get(new))

    def test_e_summary_shape(self):
        """node_times → run scalars only, input_images without file names, other big
        values capped, unknown keys kept."""
        meta = {"node_times": {"total_s": 12.5, "wait_s": 1.0, "nodes": [{"id": "1", "s": 3}],
                               "hw": {"vram_max": 9000, "gpu": [1, 2, 3]}},
                "input_images": [{"n": 0, "slot": "image", "mime": "image/png",
                                  "filename": "in_0.png", "bytes": 10, "sha256": "ab"}],
                "big": "x" * 20000, "brand_new_key": {"a": 1}}
        s = jobs._history_summary(meta, [{"n": 0, "mime": "image/png", "filename": "0.png",
                                          "sha256": "cd", "bytes": 5}, {"no": "sha"}])
        self.assertEqual(s["run"], {"total_s": 12.5, "wait_s": 1.0, "vram_max": 9000})
        self.assertNotIn("node_times", s)
        self.assertEqual(s["input_images"], [{"n": 0, "slot": "image", "mime": "image/png",
                                              "bytes": 10, "sha256": "ab"}])
        self.assertEqual(s["big"]["_truncated"], 20002)
        self.assertEqual(s["brand_new_key"], {"a": 1})
        self.assertEqual(s["outputs"], [{"n": 0, "mime": "image/png", "sha256": "cd", "bytes": 5}])
        self.assertEqual(s["result_count"], 2)

    def test_f_broken_or_non_image_gives_no_thumb_but_job_is_done(self):
        """A preview failure never costs a job its result."""
        a, b = self._job(), self._job()
        jobs.complete(a, [_blob(b"\x89PNG\r\n\x1a\nbroken", "image/png")], {})
        jobs.complete(b, [_blob(b"glTF....", "model/gltf-binary", "model")], {})
        for jid in (a, b):
            self.assertEqual(jobs.get(jid)["status"], "done")
            self.assertFalse(jobs.history_get(jid)["has_thumb"])

    def test_g_backfill_rows_then_prune_backstop_takes_the_thumb(self):
        """Old jobs get rows at init (no Pillow there) and their thumbnail just before
        the prune deletes their files."""
        jid = self._job()
        jobs.complete(jid, [_blob(_png())], {"seed": 3})
        with jobs._conn() as c:
            c.execute("DELETE FROM job_history")
            c.execute("DELETE FROM job_history_thumb")
        jobs.init(self.db, self.blobs)
        h = jobs.history_get(jid)
        self.assertEqual(h["summary"]["seed"], 3)
        self.assertFalse(h["has_thumb"])
        self._expire(jid)
        jobs.prune_once()
        self.assertIsNone(jobs.get(jid))
        self.assertTrue(jobs.history_get(jid)["has_thumb"])

    def test_h_reconcile_orphans_writes_failed_history(self):
        """A job killed by a restart is history too."""
        jid = self._job()
        jobs.reconcile_orphans()
        h = jobs.history_get(jid)
        self.assertEqual((h["status"], h["error"]), ("failed", "interrupted by process restart"))

    def test_i_live_and_chat_jobs_have_no_history(self):
        """Only finished MEDIA jobs enter the history."""
        live = self._job()
        chat = jobs.create("chat", "llm", "b")
        jobs.complete_json(chat, {"choices": []})
        resp = jobs.create("response", "llm", "b")
        jobs.fail(resp, "upstream said no")
        for jid in (live, chat, resp):
            self.assertIsNone(jobs.history_get(jid))
        with jobs._conn() as c:
            c.execute("DELETE FROM job_history")
        jobs.init(self.db, self.blobs)               # backfill skips chat/response as well
        # (the live job is failed by init's reconcile_orphans — that one IS history)
        self.assertEqual([r["job_id"] for r in jobs.history_recent()], [live])

    def test_i2_delete_and_recent_filters(self):
        """history_delete removes row + thumb; history_recent filters by owner/alias."""
        a = self._job(owner="kai")
        b = self._job(owner="anima")
        jobs.complete(a, [_blob(_png())], {})
        jobs.complete(b, [], {})
        self.assertEqual([r["job_id"] for r in jobs.history_recent(owner="kai")], [a])
        self.assertEqual(len(jobs.history_recent()), 2)
        self.assertEqual(jobs.history_recent(alias="nope"), [])
        self.assertTrue(jobs.history_delete(a))
        self.assertIsNone(jobs.history_get(a))
        self.assertIsNone(jobs.history_thumb(a))

    def test_i3_history_delete_is_permanent_while_the_job_lives(self):
        """A tombstone keeps merge_meta, hand_over, backfill and the prune backstop from
        bringing a deleted history row (with its prompt) back for a year."""
        jid = self._job()
        jobs.complete(jid, [_blob(_png())], {})
        self.assertTrue(jobs.history_delete(jid))
        jobs.merge_meta(jid, {"late": 1})
        jobs.hand_over(jid, "anima")
        jobs.init(self.db, self.blobs)               # backfill of an empty table
        self._expire(jid)
        jobs.prune_once()
        self.assertIsNone(jobs.history_get(jid))
        self.assertIsNone(jobs.history_thumb(jid))
        with jobs._conn() as c:
            self.assertEqual(c.execute("SELECT COUNT(*) FROM job_history").fetchone()[0], 0)
        self.assertIsNone(jobs.get(jid))

    def test_i4_paging_never_skips_rows_of_the_same_second(self):
        """Keyset paging over (finished, rowid): a restart stamps many rows alike."""
        ids = [self._job() for _ in range(5)]
        jobs.reconcile_orphans()                     # one timestamp for all five
        seen, before = [], None
        while True:
            page = jobs.history_recent(limit=2, before_id=before)
            if not page:
                break
            seen += [r["job_id"] for r in page]
            before = page[-1]["job_id"]
        self.assertEqual(sorted(seen), sorted(ids))
        self.assertEqual(jobs.history_recent(before_id="unknown"), [])

    def test_i5_extreme_history_days_never_break_the_prune(self):
        """inf/nan/huge/negative from config.yaml or the Server tab: a bounded value."""
        for v, want in (("inf", 365.0), ("nan", 365.0), (float("inf"), 365.0),
                        (1e300, 36500.0), ("99999999999999999", 36500.0), (-5, 0.0)):
            jobs.init(self.db, self.blobs, history_days=v)
            self.assertEqual(jobs._HISTORY_DAYS, want, v)
            jobs.history_prune_once()                # must not raise


class WorkflowHashes(unittest.TestCase):
    """workflow_sha / pins_sha from the real _build_prompt path (RunPod reuses it)."""

    def _summary(self, req, seed=42):
        with unittest.mock.patch.object(adapters.random, "randint", lambda a, b: seed):
            return asyncio.run(gb._adapter()._build_prompt(req, gb._FakeIO())).summary

    def test_j_hashes_are_stable_and_follow_template_and_pins(self):
        base = self._summary(gb._req())
        self.assertEqual(len(base["workflow_sha"]), 16)
        self.assertEqual(base["pins"], {"4.cfg": 2.5, "4.steps": 12})
        other = gb._req()
        other.params = {"steps": 5, "seed": 999, "prompt": "something else"}
        other.job_id, other.upload_prefix = "job2", "gw_job2"
        s2 = self._summary(other, seed=1)
        self.assertEqual((s2["workflow_sha"], s2["pins_sha"]),
                         (base["workflow_sha"], base["pins_sha"]))
        tmpl = gb._req()
        tmpl.workflow_json["4"]["inputs"]["steps"] = 21
        s3 = self._summary(tmpl)
        self.assertNotEqual(s3["workflow_sha"], base["workflow_sha"])
        self.assertEqual(s3["pins_sha"], base["pins_sha"])
        pin = gb._req()
        pin.fixed[0]["value"] = 3.0
        s4 = self._summary(pin)
        self.assertEqual(s4["workflow_sha"], base["workflow_sha"])
        self.assertNotEqual(s4["pins_sha"], base["pins_sha"])
        byp = gb._req()
        byp.bypass = []
        self.assertNotEqual(self._summary(byp)["pins_sha"], base["pins_sha"])

    def test_j2_stable_sha_never_raises(self):
        class Bad:
            def __str__(self):
                raise ValueError("no")
        self.assertIsNone(adapters._stable_sha({"x": Bad()}))
        self.assertEqual(adapters._stable_sha({"b": 1, "a": 2}),
                         adapters._stable_sha({"a": 2, "b": 1}))


if __name__ == "__main__":
    unittest.main()
