"""Generation job store — Phase 1 of the multimodal-gateway plan.

Self-contained and dependency-free (stdlib `sqlite3` WAL + plain disk blobs),
in the spirit of stats.py. Holds the lifecycle and results of image/video/audio
generation jobs so a result stays retrievable by id for a while (TTL) even after
a synchronous caller has its inline copy.

Layout:
- metadata  → SQLite `jobs` table (status, timing, owner, result manifest)
- artifacts → `<blob_dir>/<job_id>/<n><ext>` on disk (never base64 in the DB)

A job moves queued → running → done | failed, then is pruned once it is older
than its `ttl_s`. `owner` is carried now (default "default") so Phase-3 multi-user
job-ownership checks slot in without a migration.
"""
from __future__ import annotations

import hashlib
import io
import json
import logging
import math
import os
import re
import sqlite3
import time
import uuid
from contextlib import contextmanager
from typing import Optional
from urllib.parse import quote

logger = logging.getLogger(__name__)

_DB_PATH = "jobs.db"
_BLOB_DIR = "jobs"
_DEFAULT_TTL = 86400
PROFILE_KEEP = 10
HISTORY_DAYS_DEFAULT = 365
_HISTORY_DAYS_MAX = 36500.0
_HISTORY_DAYS: float = HISTORY_DAYS_DEFAULT
_active = False

# Job history (see docs/architecture.md, "Job history"): one compact row per finished
# MEDIA job that outlives the job's TTL by `history_days`. Values that are not the
# request itself are capped so one odd meta key cannot bloat a year of rows.
_HIST_VALUE_MAX = 8192          # JSON chars of one top-level summary value
_HIST_INPUT_STR_MAX = 65536     # chars of one string inside `inputs` (prompt, TTS text)
_THUMB_PX = 256
_THUMB_SRC_MAX = 64 * 1024 * 1024
_THUMB_PIXELS_MAX = 64_000_000  # decoded size: a 170 MP PNG would take ~700 MB to convert

_EXT_BY_MIME = {
    "image/png": ".png", "image/jpeg": ".jpg", "image/webp": ".webp",
    "image/gif": ".gif", "video/mp4": ".mp4", "video/webm": ".webm",
    "audio/wav": ".wav", "audio/mpeg": ".mp3", "audio/flac": ".flac",
}


def _history_days(v) -> float:
    """`history_days` as a float; None, "" (a cleared Server-tab field) or junk → the
    default. Never raises — a bad setting must not break the start."""
    if v is None or (isinstance(v, str) and not v.strip()):
        return float(HISTORY_DAYS_DEFAULT)
    try:
        d = float(v)
    except (TypeError, ValueError):
        d = float("nan")
    if not math.isfinite(d):
        logger.warning(f"jobs: invalid history_days {v!r} — using {HISTORY_DAYS_DEFAULT}")
        return float(HISTORY_DAYS_DEFAULT)
    # negative = keep forever like 0; capped so the cutoff stays a sane SQLite integer
    return min(max(d, 0.0), _HISTORY_DAYS_MAX)


def init(db_path: str = "jobs.db", blob_dir: str = "jobs", default_ttl_s: int = 86400,
         history_days=HISTORY_DAYS_DEFAULT) -> None:
    global _DB_PATH, _BLOB_DIR, _DEFAULT_TTL, _active, _HISTORY_DAYS
    _DB_PATH, _BLOB_DIR, _DEFAULT_TTL, _active = db_path, blob_dir, default_ttl_s, True
    _HISTORY_DAYS = _history_days(history_days)
    os.makedirs(_BLOB_DIR, exist_ok=True)
    with _conn() as c:
        c.execute("PRAGMA journal_mode=WAL")   # persistent DB property — set once here
        c.execute("""
            CREATE TABLE IF NOT EXISTS jobs (
                id           TEXT PRIMARY KEY,
                created      INTEGER NOT NULL,
                updated      INTEGER NOT NULL,
                status       TEXT NOT NULL,
                task         TEXT,
                alias        TEXT,
                backend      TEXT,
                owner        TEXT,
                ttl_s        INTEGER NOT NULL,
                error        TEXT,
                result_count INTEGER NOT NULL DEFAULT 0,
                results_json TEXT,
                meta_json    TEXT,
                started      INTEGER
            )
        """)
        c.execute("CREATE INDEX IF NOT EXISTS jobs_created ON jobs(created)")
        # Rows carry whole workflows in meta_json, so a table scan reads megabytes to
        # answer a count. Each of these serves one frequent query (pinned with EXPLAIN
        # in tests/test_jobs_indexes.py): per-alias history (ETA median, node-time
        # profile), the dashboard's status counts, the Media Jobs owner list.
        c.execute("CREATE INDEX IF NOT EXISTS jobs_alias ON jobs(alias, status, created)")
        c.execute("CREATE INDEX IF NOT EXISTS jobs_status ON jobs(status, task)")
        c.execute("CREATE INDEX IF NOT EXISTS jobs_owner ON jobs(owner, task)")
        cols = {r[1] for r in c.execute("PRAGMA table_info(jobs)").fetchall()}
        if "stage" in cols:                    # remove obsolete multi-stage progress
            c.execute("ALTER TABLE jobs DROP COLUMN stage")
        if "started" not in cols:              # migrate: run start, so durations exclude the queue wait
            c.execute("ALTER TABLE jobs ADD COLUMN started INTEGER")
        c.execute("""
            CREATE TABLE IF NOT EXISTS run_profile (
                job_id      TEXT PRIMARY KEY,
                alias       TEXT NOT NULL,
                backend     TEXT NOT NULL,
                finished    INTEGER NOT NULL,
                record_json TEXT NOT NULL
            )
        """)
        c.execute("CREATE INDEX IF NOT EXISTS run_profile_ab ON run_profile(alias, backend, finished)")
        backfilled = _backfill_run_profile(c)
        c.execute("""
            CREATE TABLE IF NOT EXISTS job_history (
                job_id       TEXT PRIMARY KEY,
                created      INTEGER NOT NULL,
                started      INTEGER,
                finished     INTEGER NOT NULL,
                status       TEXT NOT NULL,
                task         TEXT,
                alias        TEXT,
                backend      TEXT,
                owner        TEXT,
                error        TEXT,
                summary_json TEXT NOT NULL
            )
        """)
        # The thumbnail lives in its OWN table: summary upserts (fail, merge_meta,
        # hand_over) never touch it, and history rows stay narrow for list scans.
        c.execute("""
            CREATE TABLE IF NOT EXISTS job_history_thumb (
                job_id TEXT PRIMARY KEY,
                mime   TEXT NOT NULL,
                data   BLOB NOT NULL
            )
        """)
        c.execute("CREATE INDEX IF NOT EXISTS job_history_finished ON job_history(finished)")
        c.execute("CREATE INDEX IF NOT EXISTS job_history_alias ON job_history(alias, finished)")
        c.execute("CREATE INDEX IF NOT EXISTS job_history_owner ON job_history(owner, finished)")
        hist_backfilled = _backfill_history(c)
    if hist_backfilled:
        logger.info(f"jobs: backfilled {hist_backfilled} job_history row(s) from finished jobs")
    logger.info(f"jobs: store at {_DB_PATH}, blobs in {_BLOB_DIR}/ (default ttl {_DEFAULT_TTL}s)")
    if backfilled:
        logger.info(f"jobs: backfilled {backfilled} run_profile record(s) from done jobs")
    n = reconcile_orphans()
    if n:
        logger.info(f"jobs: reconciled {n} orphaned running/queued job(s) → failed (process restart)")


def _compact_record(rec: dict) -> dict:
    """Copy a `node_times` record without the `hw` curves (list values): scalars in `hw`
    and `nodes`/`cached`/`total_s`/`wait_s`/`v` stay unchanged."""
    out = dict(rec)
    hw = rec.get("hw")
    if isinstance(hw, dict):
        out["hw"] = {k: v for k, v in hw.items() if not isinstance(v, list)}
    return out


def _trim_profile(c, alias: str, backend: str) -> None:
    c.execute(
        "DELETE FROM run_profile WHERE alias = ? AND backend = ? AND rowid NOT IN ("
        "  SELECT rowid FROM run_profile WHERE alias = ? AND backend = ? "
        "  ORDER BY finished DESC, rowid DESC LIMIT ?"
        ")",
        (alias, backend, alias, backend, PROFILE_KEEP),
    )


def _keep_profile(c, job_id: str, alias: str, backend: str, rec: dict, finished: int) -> None:
    c.execute(
        "INSERT OR REPLACE INTO run_profile (job_id, alias, backend, finished, record_json) "
        "VALUES (?, ?, ?, ?, ?)",
        (job_id, alias, backend, int(finished), json.dumps(_compact_record(rec))),
    )
    _trim_profile(c, alias, backend)


def _backfill_run_profile(c) -> int:
    """Populate an empty `run_profile` table once from existing `done` jobs."""
    if c.execute("SELECT 1 FROM run_profile LIMIT 1").fetchone() is not None:
        return 0
    rows = c.execute(
        "SELECT id, alias, backend, updated, meta_json FROM jobs "
        "WHERE status = 'done' AND meta_json LIKE '%\"node_times\"%' "
        "ORDER BY created ASC, rowid ASC"
    ).fetchall()
    pairs = set()
    for r in rows:
        alias, backend = r["alias"], r["backend"]
        if not alias or not backend or not r["meta_json"]:
            continue
        try:
            meta = json.loads(r["meta_json"])
        except Exception:
            continue
        rec = meta.get("node_times") if isinstance(meta, dict) else None
        if not isinstance(rec, dict):
            continue
        c.execute(
            "INSERT OR REPLACE INTO run_profile (job_id, alias, backend, finished, record_json) "
            "VALUES (?, ?, ?, ?, ?)",
            (r["id"], alias, backend, int(r["updated"] or 0), json.dumps(_compact_record(rec))),
        )
        pairs.add((alias, backend))
    for alias, backend in pairs:
        _trim_profile(c, alias, backend)
    return c.execute("SELECT COUNT(*) FROM run_profile").fetchone()[0] if pairs else 0


# ── Job history ───────────────────────────────────────────────────────────────────
# `prune_once` deletes a job row + its files after the TTL (prod: 48 h), which used to
# take the prompt, seed, parameters, LoRAs, error, failover facts and the output hashes
# with it. `job_history` keeps one compact row per finished MEDIA job for
# `history_days` (0 = forever) and is NEVER touched by `prune_once`/`_delete`.

def _cap_json(value, limit: int, head: int):
    """`value` unchanged when its JSON fits in `limit` chars, else a marker with the
    original length and the head of the JSON text."""
    try:
        raw = json.dumps(value, default=str)
    except Exception:
        raw = str(value)
    if len(raw) <= limit:
        return value
    return {"_truncated": len(raw), "head": raw[:head]}


def _cap_inputs(inputs):
    """The request itself is what makes a run reproducible, so `inputs` is never
    capped as a whole — only a single huge string inside it (a pasted document)."""
    if isinstance(inputs, dict):
        return {k: _cap_inputs(v) for k, v in inputs.items()}
    if isinstance(inputs, list):
        return [_cap_inputs(v) for v in inputs]
    if isinstance(inputs, str) and len(inputs) > _HIST_INPUT_STR_MAX:
        return {"_truncated": len(inputs), "head": inputs[:4000]}
    return inputs


def _history_summary(meta: dict, results: list) -> dict:
    """The history summary of a finished job — PURE (no file I/O, no Pillow).

    Every meta key is kept (so a key added later is kept too) except `node_times`,
    which becomes `run` (total/wait seconds + the scalar `hw` values; per-node times
    and curves stay in run_profile). Input images keep their identity, not their
    on-disk name; outputs are the result manifest minus file names."""
    meta = meta if isinstance(meta, dict) else {}
    out: dict = {}
    for k, v in meta.items():
        if k == "history_deleted":
            continue
        if k == "node_times":
            if isinstance(v, dict):
                run = {x: v[x] for x in ("total_s", "wait_s") if x in v}
                hw = v.get("hw")
                if isinstance(hw, dict):
                    run.update({hk: hv for hk, hv in hw.items()
                                if not isinstance(hv, (list, dict))})
                if run:
                    out["run"] = run
            continue
        if k == "inputs":
            out[k] = _cap_inputs(v)
            continue
        if k == "input_images" and isinstance(v, list):
            v = [{x: e[x] for x in ("n", "slot", "mime", "bytes", "sha256") if x in e}
                 for e in v if isinstance(e, dict)]
        out[k] = _cap_json(v, _HIST_VALUE_MAX, 2000)
    results = results if isinstance(results, list) else []
    out["outputs"] = [{x: r[x] for x in ("n", "mime", "kind", "name", "sha256", "bytes") if x in r}
                      for r in results if isinstance(r, dict) and r.get("sha256")]
    out["result_count"] = len(results)
    return out


def _record_history(c, job_id: str) -> bool:
    """Upsert the history row of a FINISHED media job from its `jobs` row, over the
    caller's connection. A no-op (False) for a missing, live or chat/response row.
    Never touches the thumbnail table and never writes `jobs` — `finished` is the
    row's `updated`, which only the terminal writers stamp. No file I/O, no Pillow:
    this runs inside fail()/merge_meta(), some of them sync on the event loop."""
    row = c.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone()
    if row is None or row["status"] in ("queued", "running") or row["task"] in _NON_MEDIA_TASKS:
        return False
    try:
        meta = json.loads(row["meta_json"] or "{}")
    except Exception:
        meta = {}
    if isinstance(meta, dict) and meta.get("history_deleted"):
        return False                            # tombstone: history_delete() was asked
    try:
        results = json.loads(row["results_json"] or "[]")
    except Exception:
        results = []
    summary = json.dumps(_history_summary(meta, results), default=str)
    c.execute(
        "INSERT INTO job_history (job_id, created, started, finished, status, task, alias, "
        "backend, owner, error, summary_json) VALUES (?,?,?,?,?,?,?,?,?,?,?) "
        "ON CONFLICT(job_id) DO UPDATE SET created=excluded.created, started=excluded.started, "
        "finished=excluded.finished, status=excluded.status, task=excluded.task, "
        "alias=excluded.alias, backend=excluded.backend, owner=excluded.owner, "
        "error=excluded.error, summary_json=excluded.summary_json",
        (job_id, row["created"], row["started"], int(row["updated"] or row["created"]),
         row["status"], row["task"], row["alias"], row["backend"], row["owner"],
         row["error"], summary))
    return True


def _record_history_safe(c, job_id: str) -> None:
    """_record_history that can never break the caller's terminal write."""
    try:
        _record_history(c, job_id)
    except Exception as e:
        logger.warning(f"jobs: failed to write job_history for job {job_id}: {e}")


def _store_thumb(c, job_id: str, thumb: Optional[tuple]) -> None:
    if thumb:
        c.execute("INSERT OR REPLACE INTO job_history_thumb (job_id, mime, data) VALUES (?,?,?)",
                  (job_id, thumb[1], thumb[0]))


def _make_thumb(data: bytes, mime: str) -> Optional[tuple]:
    """(webp bytes, "image/webp") — at most 256 px, first frame of an animation — or
    None for a non-image, a broken image, a huge source or a missing Pillow. Never
    raises: a missing preview must never cost a job its result."""
    if not data or not (mime or "").startswith("image/") or len(data) > _THUMB_SRC_MAX:
        return None
    try:
        from PIL import Image                      # lazy: jobs.py stays stdlib at import
        with Image.open(io.BytesIO(data)) as im:
            if im.size[0] * im.size[1] > _THUMB_PIXELS_MAX:
                return None
            im.draft("RGB", (_THUMB_PX, _THUMB_PX))    # JPEG: decode scaled down; else no-op
            im.seek(0)
            frame = im.convert("RGBA" if ("A" in im.getbands() or "transparency" in im.info)
                               else "RGB")
        frame.thumbnail((_THUMB_PX, _THUMB_PX))
        buf = io.BytesIO()
        frame.save(buf, format="WEBP", quality=70)
        return buf.getvalue(), "image/webp"
    except Exception as e:
        logger.debug(f"jobs: no thumbnail ({mime}): {e}")
        return None


def _thumb_from_files(job_id: str, results: list) -> Optional[tuple]:
    """Thumbnail from the first usable image result still on disk (prune backstop) —
    tries every image like complete() does."""
    for r in results or []:
        if isinstance(r, dict) and (r.get("mime") or "").startswith("image/") and r.get("filename"):
            path = os.path.join(_BLOB_DIR, job_id, os.path.basename(r["filename"]))
            try:
                if os.path.getsize(path) > _THUMB_SRC_MAX:
                    continue
                with open(path, "rb") as f:
                    thumb = _make_thumb(f.read(), r["mime"])
            except OSError:
                continue
            if thumb:
                return thumb
    return None


def _backfill_history(c) -> int:
    """Populate an empty `job_history` once from the finished media jobs still in
    `jobs` — rows only: init() runs on the event loop, so no Pillow and no file
    reads here. Their thumbnails are taken by the prune backstop before the files go."""
    if c.execute("SELECT 1 FROM job_history LIMIT 1").fetchone() is not None:
        return 0
    ids = [r[0] for r in c.execute(
        f"SELECT id FROM jobs WHERE status NOT IN ('queued','running') AND task NOT IN "
        f"({','.join('?' * len(_NON_MEDIA_TASKS))})", _NON_MEDIA_TASKS).fetchall()]
    n = 0
    for jid in ids:
        try:
            n += 1 if _record_history(c, jid) else 0
        except Exception as e:
            logger.warning(f"jobs: job_history backfill skipped job {jid}: {e}")
    return n


def _history_row(r) -> dict:
    d = dict(r)
    try:
        d["summary"] = json.loads(d.pop("summary_json") or "{}")
    except Exception:
        d["summary"] = {}
    d["has_thumb"] = bool(d.pop("has_thumb", 0))
    return d


_HIST_COLS = ("h.job_id, h.created, h.started, h.finished, h.status, h.task, h.alias, "
              "h.backend, h.owner, h.error, h.summary_json, "
              "EXISTS(SELECT 1 FROM job_history_thumb t WHERE t.job_id = h.job_id) AS has_thumb")


def history_get(job_id: str) -> Optional[dict]:
    """One history row (`summary` parsed, `has_thumb`), or None. Checks NO owner —
    the caller applies the visibility rule (own + default/NULL, see prefix_ids)."""
    if not _active:
        return None
    try:
        with _conn() as c:
            r = c.execute(f"SELECT {_HIST_COLS} FROM job_history h WHERE h.job_id=?",
                          (job_id,)).fetchone()
    except Exception as e:
        logger.warning(f"jobs: history_get failed: {e}")
        return None
    return _history_row(r) if r else None


def history_thumb(job_id: str) -> Optional[tuple]:
    """(bytes, mime) of a job's history thumbnail, or None. Checks NO owner."""
    if not _active:
        return None
    try:
        with _conn() as c:
            r = c.execute("SELECT data, mime FROM job_history_thumb WHERE job_id=?",
                          (job_id,)).fetchone()
    except Exception as e:
        logger.warning(f"jobs: history_thumb failed: {e}")
        return None
    return (bytes(r[0]), r[1]) if r else None


def history_recent(limit: int = 50, owner: Optional[str] = None, alias: Optional[str] = None,
                   before_id: Optional[str] = None) -> list:
    """History rows, newest `finished` first. `owner=None` is the ADMIN view (all
    owners); a given owner filters exactly. `before_id` pages: rows strictly after that
    job in the (finished, rowid) order — a keyset, so rows sharing one second (a restart's
    reconcile stamps them all alike) are never skipped. An unknown `before_id` → []."""
    if not _active:
        return []
    sql, args = f"SELECT {_HIST_COLS} FROM job_history h WHERE 1=1", []
    if owner is not None:
        sql += " AND h.owner=?"
        args.append(owner)
    if alias is not None:
        sql += " AND h.alias=?"
        args.append(alias)
    if before_id is not None:
        sql += (" AND (h.finished, h.rowid) < (SELECT finished, rowid FROM job_history "
                "WHERE job_id=?)")
        args.append(before_id)
    sql += " ORDER BY h.finished DESC, h.rowid DESC LIMIT ?"
    args.append(max(1, int(limit)))
    try:
        with _conn() as c:
            return [_history_row(r) for r in c.execute(sql, args).fetchall()]
    except Exception as e:
        logger.warning(f"jobs: history_recent failed: {e}")
        return []


def history_delete(job_id: str) -> bool:
    """Remove a job's history row and thumbnail before they expire. While the job row
    still lives, a `history_deleted` tombstone goes into its meta so no later writer
    (merge_meta, hand_over, the prune backstop, a backfill) brings the row back. The
    job's `updated` is not touched. False when nothing was there or on any error."""
    if not _active:
        return False
    try:
        with _conn() as c:
            n = c.execute("DELETE FROM job_history WHERE job_id=?", (job_id,)).rowcount
            n += c.execute("DELETE FROM job_history_thumb WHERE job_id=?", (job_id,)).rowcount
            if c.execute("SELECT 1 FROM jobs WHERE id=?", (job_id,)).fetchone():
                c.execute("UPDATE jobs SET meta_json=? WHERE id=?",
                          (json.dumps({**_read_meta(c, job_id), "history_deleted": True},
                                      default=str), job_id))
        return n > 0
    except Exception as e:
        logger.warning(f"jobs: history_delete failed for job {job_id}: {e}")
        return False


def history_prune_once(now: Optional[int] = None) -> int:
    """Delete history rows (and their thumbnails) finished more than `history_days`
    ago; nothing when history_days <= 0 (keep forever). Returns rows removed."""
    if _HISTORY_DAYS <= 0:
        return 0
    cutoff = int(now if now is not None else time.time()) - int(_HISTORY_DAYS * 86400)
    with _conn() as c:
        c.execute("DELETE FROM job_history_thumb WHERE job_id IN "
                  "(SELECT job_id FROM job_history WHERE finished < ?)", (cutoff,))
        return c.execute("DELETE FROM job_history WHERE finished < ?", (cutoff,)).rowcount


@contextmanager
def _conn():
    conn = sqlite3.connect(_DB_PATH, timeout=10)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def new_id() -> str:
    return uuid.uuid4().hex


def is_active() -> bool:
    return _active


# A job's run time in SQL: from the claim (`started`), not from creation — the queue
# wait is not the backend's runtime. Rows from before the column fall back to `created`.
RUN_S = "updated - COALESCE(started, created)"


# Task types that live in the job store but are NOT media generations: parked-chat
# results and background /v1/responses jobs. Media views filter them out.
_NON_MEDIA_TASKS = ("chat", "response")
_MEDIA_FLT = f" WHERE task NOT IN ({','.join('?' * len(_NON_MEDIA_TASKS))})"


def counts(media_only: bool = False) -> dict:
    """Job count per status, for the dashboard. `media_only` drops chat/response rows."""
    if not _active:
        return {}
    flt, args = (_MEDIA_FLT, _NON_MEDIA_TASKS) if media_only else ("", ())
    with _conn() as c:
        rows = c.execute(f"SELECT status, COUNT(*) FROM jobs{flt} GROUP BY status", args).fetchall()
    return {r[0]: r[1] for r in rows}


def count_by_backend_since(ts: int) -> dict:
    """Jobs created per backend since `ts` — the dashboard's per-backend request
    rate for image-generation backends. Empty if the job store is off."""
    if not _active:
        return {}
    with _conn() as c:
        rows = c.execute(
            "SELECT backend, COUNT(*) FROM jobs WHERE created > ? GROUP BY backend", (ts,)).fetchall()
    return {r[0]: r[1] for r in rows if r[0]}


def recent(limit: int = 20, media_only: bool = False, owner: Optional[str] = None,
           before: Optional[str] = None) -> list:
    """Most recent jobs (metadata only), newest first. `media_only` drops the
    chat/response rows (those live under Statistic / the Responses API);
    `owner` narrows to one job owner (the Media Jobs user filter). `before` is a
    job id: the page starts right after it in the same created-DESC, rowid-DESC
    order `neighbors` walks (a keyset, so jobs arriving meanwhile shift nothing);
    an unknown id — pruned since — yields an empty page."""
    if not _active:
        return []
    conds, args = [], []
    if before:
        with _conn() as c:
            cur = c.execute("SELECT created, rowid AS rid FROM jobs WHERE id = ?", (before,)).fetchone()
        if cur is None:
            return []
        conds.append("(created < ? OR (created = ? AND rowid < ?))")
        args += [cur["created"], cur["created"], cur["rid"]]
    if media_only:
        conds.append(f"task NOT IN ({','.join('?' * len(_NON_MEDIA_TASKS))})")
        args += _NON_MEDIA_TASKS
    if owner is not None:
        conds.append("owner = ?")
        args.append(owner)
    flt = f" WHERE {' AND '.join(conds)}" if conds else ""
    with _conn() as c:
        rows = c.execute(
            f"SELECT id, created, updated, status, task, alias, backend, owner, result_count, error, "
            f"started "
            f"FROM jobs{flt} ORDER BY created DESC, rowid DESC LIMIT ?", (*args, limit)).fetchall()
    return [dict(r) for r in rows]


def recent_artifacts(limit: int = 60, media_only: bool = True) -> list:
    """Recent jobs WITH their artifact manifests, newest first — the source of the
    playground's "pick from an earlier job" dropdowns (recent() returns column values
    only, and one get() per job would be N queries per page render).

    Per job: `results` (only for a done job — a queued/failed one has none) and
    `inputs` (the stored reference images, any status). `name` is the manifest's
    original artifact name, else its on-disk filename. Deliberately NO filesystem
    check here: TTL pruning may have deleted the bytes, and the reader that opens
    them is the one place that can report it — a listing that stats 60 jobs' files
    on every render pays for a race it cannot win. `media_only` defaults to True
    (unlike recent()): a chat/response row has no artifacts to pick."""
    if not _active:
        return []
    flt, args = (_MEDIA_FLT, _NON_MEDIA_TASKS) if media_only else ("", ())
    with _conn() as c:
        rows = c.execute(
            f"SELECT id, created, status, task, alias, results_json, meta_json "
            f"FROM jobs{flt} ORDER BY created DESC LIMIT ?", (*args, limit)).fetchall()
    out = []
    for r in rows:
        results = []
        if r["status"] == "done":
            for e in _json_list(r["results_json"]):
                if isinstance(e, dict) and e.get("filename"):
                    results.append({"n": e.get("n"), "kind": e.get("kind"), "mime": e.get("mime"),
                                    "name": e.get("name") or e.get("filename")})
        meta = {}
        if r["meta_json"]:
            try:
                meta = json.loads(r["meta_json"]) or {}
            except Exception:
                meta = {}
        inputs = [{"n": e.get("n"), "slot": e.get("slot"), "mime": e.get("mime"),
                   "filename": e.get("filename")}
                  for e in (meta.get("input_images") or []) if isinstance(e, dict)]
        out.append({"id": r["id"], "created": r["created"], "status": r["status"],
                    "task": r["task"], "alias": r["alias"],
                    "results": results, "inputs": inputs})
    return out


def _json_list(raw) -> list:
    """A stored JSON array column as a list — never raises (a corrupt row must not
    take a whole listing down)."""
    if not raw:
        return []
    try:
        v = json.loads(raw)
    except Exception:
        return []
    return v if isinstance(v, list) else []


def owners(media_only: bool = True) -> list:
    """Distinct job owners, alphabetical — the Media Jobs user-picker options."""
    if not _active:
        return []
    flt, args = (_MEDIA_FLT, _NON_MEDIA_TASKS) if media_only else ("", ())
    with _conn() as c:
        rows = c.execute(f"SELECT DISTINCT owner FROM jobs{flt} ORDER BY owner", args).fetchall()
    return [r[0] for r in rows if r[0]]


def median_duration(alias: str, backend: Optional[str] = None, limit: int = 10) -> Optional[float]:
    """Median runtime (s) of the last `limit` DONE jobs of an alias (optionally
    narrowed to one backend) — the basis for the job view's progress/ETA estimate."""
    if not _active:
        return None
    q = f"SELECT {RUN_S} FROM jobs WHERE status = 'done' AND alias = ?"
    args: list = [alias]
    if backend:
        q += " AND backend = ?"
        args.append(backend)
    q += " ORDER BY created DESC LIMIT ?"
    args.append(limit)
    with _conn() as c:
        vals = sorted(r[0] for r in c.execute(q, args) if r[0] is not None and r[0] >= 0)
    if not vals:
        return None
    n = len(vals)
    return float(vals[n // 2] if n % 2 else (vals[n // 2 - 1] + vals[n // 2]) / 2)


def node_time_records(alias: str, backend: Optional[str] = None, limit: int = 10) -> list:
    """The `node_times` of the last `limit` DONE runs of an alias (optionally one
    backend) from `run_profile`, newest first — the input of nodeprofile.build.
    Survives TTL pruning of `jobs`."""
    if not _active:
        return []
    q = "SELECT record_json FROM run_profile WHERE alias = ?"
    args: list = [alias]
    if backend:
        q += " AND backend = ?"
        args.append(backend)
    q += " ORDER BY finished DESC, rowid DESC LIMIT ?"
    args.append(limit)
    out = []
    with _conn() as c:
        for (raw,) in c.execute(q, args):
            try:
                rec = json.loads(raw)
            except Exception:
                continue
            if isinstance(rec, dict):
                out.append(rec)
    return out


def profile_records_by_backend(alias: str) -> dict:
    """`{backend: [record, …]}` from `run_profile` for `alias`, newest first."""
    if not _active or not alias:
        return {}
    out: dict = {}
    with _conn() as c:
        rows = c.execute(
            "SELECT backend, record_json FROM run_profile WHERE alias = ? "
            "ORDER BY finished DESC, rowid DESC",
            (alias,),
        ).fetchall()
    for backend, raw in rows:
        if not backend:
            continue
        try:
            rec = json.loads(raw)
        except Exception:
            continue
        if isinstance(rec, dict):
            out.setdefault(backend, []).append(rec)
    return out


def rename_profile_alias(old: str, new: str) -> None:
    """Move `run_profile` records when an alias is renamed."""
    if not _active or not old or not new or old == new:
        return
    with _conn() as c:
        c.execute("UPDATE run_profile SET alias = ? WHERE alias = ?", (new, old))
        backends = [r[0] for r in c.execute(
            "SELECT DISTINCT backend FROM run_profile WHERE alias = ?", (new,)
        ).fetchall()]
        for backend in backends:
            _trim_profile(c, new, backend)


def delete_profile_alias(alias: str) -> None:
    """Remove all `run_profile` records of a deleted alias."""
    if not _active or not alias:
        return
    with _conn() as c:
        c.execute("DELETE FROM run_profile WHERE alias = ?", (alias,))


def gen_stats_rows() -> list:
    """(alias, backend, done, failed, avg_done_ms, last_ts) per alias+backend over media
    jobs — the aggregate behind the console's "Media generation" panel.

    Media never reaches `stats.calls` (a ComfyUI generation is a job, not a forwarded
    call), so the Statistic tab could show LLM traffic only and media looked like it was
    never measured at all. It is: this is the same data the scheduler routes on, and the
    panel exists so "why did it pick THAT backend?" is answerable without reading code.
    `avg_done_ms` covers DONE jobs only — averaging a three-second failure into a
    two-minute render would make a broken backend look like the fastest one."""
    if not _active:
        return []
    with _conn() as c:
        rows = c.execute(
            "SELECT alias, backend, "
            "  SUM(CASE WHEN status = 'done' THEN 1 ELSE 0 END), "
            "  SUM(CASE WHEN status = 'failed' THEN 1 ELSE 0 END), "
            f"  AVG(CASE WHEN status = 'done' THEN ({RUN_S}) * 1000.0 END), "
            "  MAX(created) "
            "FROM jobs "
            f"WHERE task NOT IN ({','.join('?' * len(_NON_MEDIA_TASKS))}) "
            "AND alias IS NOT NULL AND alias != '' "
            "AND backend IS NOT NULL AND backend != '' "
            "GROUP BY alias, backend", _NON_MEDIA_TASKS).fetchall()
    return [(r[0], r[1], r[2] or 0, r[3] or 0, r[4], r[5] or 0) for r in rows]


def gen_speed_runs(keep: int = 3) -> list:
    """(alias, backend, [run seconds, oldest first]) — the last `keep` DONE media jobs
    per alias+backend: the boot seed of the scheduler's speed (median of the last runs,
    scheduler.speed_of_runs), so a restart routes on what the backends do NOW. An
    all-time average kept a backend that got 4× faster ranked last (2026-11-14).

    The queue wait is NOT in it (`RUN_S` starts at the claim).
    Empty if the job store is off."""
    if not _active:
        return []
    with _conn() as c:
        rows = c.execute(
            f"SELECT alias, backend, run_s FROM ("
            f"  SELECT alias, backend, updated, ({RUN_S}) AS run_s, ROW_NUMBER() OVER ("
            f"    PARTITION BY alias, backend ORDER BY updated DESC, rowid DESC) AS rn "
            f"  FROM jobs WHERE status = 'done' "
            f"  AND task NOT IN ({','.join('?' * len(_NON_MEDIA_TASKS))}) "
            "  AND alias IS NOT NULL AND alias != '' "
            "  AND backend IS NOT NULL AND backend != '') "
            "WHERE rn <= ? ORDER BY alias, backend, updated", (*_NON_MEDIA_TASKS, keep)).fetchall()
    out: dict = {}
    for alias, backend, secs in rows:
        if secs is not None and secs > 0:
            out.setdefault((alias, backend), []).append(float(secs))
    return [(a, b, runs) for (a, b), runs in out.items()]


def neighbors(job_id: str, media_only: bool = True) -> tuple:
    """(newer_id, older_id) around a job in the media list's created-DESC order
    (rowid tiebreak) — drives the detail page's prev/next navigation. None at the
    list ends or for an unknown id."""
    if not _active:
        return None, None
    flt = f" AND task NOT IN ({','.join('?' * len(_NON_MEDIA_TASKS))})" if media_only else ""
    args = _NON_MEDIA_TASKS if media_only else ()
    with _conn() as c:
        row = c.execute("SELECT created, rowid AS rid FROM jobs WHERE id = ?", (job_id,)).fetchone()
        if row is None:
            return None, None
        cr, rid = row["created"], row["rid"]
        newer = c.execute(
            f"SELECT id FROM jobs WHERE (created > ? OR (created = ? AND rowid > ?)){flt} "
            f"ORDER BY created ASC, rowid ASC LIMIT 1", (cr, cr, rid, *args)).fetchone()
        older = c.execute(
            f"SELECT id FROM jobs WHERE (created < ? OR (created = ? AND rowid < ?)){flt} "
            f"ORDER BY created DESC, rowid DESC LIMIT 1", (cr, cr, rid, *args)).fetchone()
    return (newer["id"] if newer else None, older["id"] if older else None)


def create(task: str, alias: str, backend: str, *,
           owner: str = "default", ttl_s: Optional[int] = None,
           job_id: Optional[str] = None) -> str:
    """Insert a queued job and return its id."""
    jid = job_id or new_id()
    now = int(time.time())
    ttl = ttl_s if (isinstance(ttl_s, int) and ttl_s > 0) else _DEFAULT_TTL
    with _conn() as c:
        c.execute(
            "INSERT INTO jobs (id, created, updated, status, task, alias, backend, owner, ttl_s) "
            "VALUES (?,?,?,?,?,?,?,?,?)",
            (jid, now, now, "queued", task, alias, backend, owner, ttl),
        )
    return jid


# A job's terminal state is FINAL: `done`/`failed` (a cancel is a `failed`) is never
# overwritten by a worker that learns of it late. Every status writer is conditioned on
# the row still being live — the first terminal write wins, and a cancelled job can
# neither be completed nor resurrected to `running` by the task that is winding down.
_LIVE = "status IN ('queued','running')"


def set_status(job_id: str, status: str) -> bool:
    """Move a LIVE job to `status` (in practice queued → running). False when the row is
    already terminal (cancelled meanwhile) or gone — the caller must not start work.

    The FIRST move to `running` stamps `started` (a failover re-claim keeps it):
    the run time is updated − started, not updated − created, which also counted
    the time the job sat parked waiting for a free backend."""
    now = int(time.time())
    with _conn() as c:
        cur = c.execute(f"UPDATE jobs SET status=?, updated=?, "
                        f"started = CASE WHEN ? = 'running' THEN COALESCE(started, ?) ELSE started END "
                        f"WHERE id=? AND {_LIVE}", (status, now, status, now, job_id))
        return cur.rowcount > 0


def set_backend(job_id: str, backend: str) -> None:
    """Re-point a live job's `backend` to where it currently runs after failover,
    so cancel/UI target the active backend. A no-op on a terminal row (_LIVE):
    a cancelled job keeps naming the backend it was on."""
    with _conn() as c:
        c.execute(f"UPDATE jobs SET backend=?, updated=? WHERE id=? AND {_LIVE}",
                  (backend, int(time.time()), job_id))


def fail(job_id: str, error: str, meta: Optional[dict] = None) -> None:
    """Mark failed. Optional `meta` (e.g. {"attempts": 2} from a self-retried
    generation) is merged into meta_json — a retried-and-still-failed job must
    show its attempt count, or retries would mask the fault rate. A no-op on a job that
    is already terminal (see _LIVE)."""
    with _conn() as c:
        sets = "status='failed', error=?, updated=?"
        args: list = [str(error), int(time.time())]
        if meta:
            sets += ", meta_json=?"
            args.append(json.dumps({**_read_meta(c, job_id), **meta}))
        cur = c.execute(f"UPDATE jobs SET {sets} WHERE id=? AND {_LIVE}", (*args, job_id))
        if cur.rowcount == 1:                       # first terminal write only
            _record_history_safe(c, job_id)


def _is_live(job_id: str) -> bool:
    with _conn() as c:
        row = c.execute(f"SELECT 1 FROM jobs WHERE id=? AND {_LIVE}", (job_id,)).fetchone()
    return row is not None


def hand_over(job_id: str, owner: str) -> bool:
    """Give a FINISHED media job to another owner (the /ui "Hand over" action) — the
    recipient then fetches it via /v1/jobs/<id> under their own key. Only a `done`
    media job moves: a live one belongs to the client that is still waiting for it, a
    failed one has nothing to hand over, and a chat/response row is not a media job.

    Two columns stay untouched on purpose: `updated` is the run's END time (RUN_S =
    updated − started feeds the median/ETA and the speed stats — stamping it here would
    make a 10 s render look like a day), and `created` orders the lists. The expiry is
    only ever EXTENDED, to at least the default TTL from now: a job handed over an hour
    before its TTL would otherwise be pruned before the recipient got to it."""
    owner = (owner or "").strip()
    if not owner or not _active:
        return False
    now = int(time.time())
    with _conn() as c:
        cur = c.execute(
            f"UPDATE jobs SET owner=?, ttl_s=MAX(ttl_s, ? - created + ?) "
            f"WHERE id=? AND status='done' AND task NOT IN "
            f"({','.join('?' * len(_NON_MEDIA_TASKS))})",
            (owner, now, _DEFAULT_TTL, job_id, *_NON_MEDIA_TASKS))
        moved = cur.rowcount > 0
        if moved:                                   # the history follows the owner
            _record_history_safe(c, job_id)
        return moved


def merge_meta(job_id: str, meta: dict) -> None:
    """Merge keys into a job's meta WITHOUT touching its status — for facts that must
    reach the row whatever state it is in (a cancelled job's already-billed cloud task:
    cancel_generation has marked the row failed by the time the worker learns of it)."""
    if not meta:
        return
    with _conn() as c:
        c.execute("UPDATE jobs SET meta_json=? WHERE id=?",
                  (json.dumps({**_read_meta(c, job_id), **meta}), job_id))
        _record_history_safe(c, job_id)             # no-op while the job is live


def complete(job_id: str, blobs, meta: Optional[dict] = None) -> list[dict]:
    """Write artifact bytes to disk and mark the job done. Returns the result
    manifest (one entry per blob: n, mime, kind, filename).

    Re-points the job's `backend` column to where it actually ran (`meta["backend"]`)
    — after a failover that differs from the backend recorded at create() time.

    A job that is no longer live (cancelled meanwhile, or its row pruned) gets NOTHING:
    no status change and no artifact directory, which no row would ever point to again
    and no prune would ever remove. Returns [] then."""
    if not _is_live(job_id):
        logger.info(f"jobs: job {job_id} finished after it was cancelled/removed — result dropped")
        return []
    job_dir = os.path.join(_BLOB_DIR, job_id)
    os.makedirs(job_dir, exist_ok=True)
    manifest = []
    for n, blob in enumerate(blobs):
        # On-disk name stays index-based (stable, path-safe) but takes the REAL
        # extension when the source named the artifact — so a Trellis .fbx lands
        # as 0.fbx, not 0.bin. `name` carries the original for display/download.
        orig = getattr(blob, "name", None)
        oext = os.path.splitext(orig)[1].lower() if orig else ""
        ext = oext or _EXT_BY_MIME.get(blob.mime, ".bin")
        fname = f"{n}{ext}"
        with open(os.path.join(job_dir, fname), "wb") as f:
            f.write(blob.data)
        entry = {"n": n, "mime": blob.mime, "kind": blob.kind, "filename": fname,
                 "bytes": len(blob.data), "sha256": hashlib.sha256(blob.data).hexdigest()}
        if orig:
            entry["name"] = orig
        manifest.append(entry)
    # The history preview, made OUTSIDE the transaction (Pillow work; complete() runs
    # in a worker thread): the first image result. Video/audio get none; for a 3D job
    # the first image may be a texture.
    thumb = next((t for t in (_make_thumb(b.data, b.mime) for b in blobs
                              if (b.mime or "").startswith("image/")) if t), None)
    with _conn() as c:                              # one connection: read meta + update
        meta = {**_read_meta(c, job_id), **(meta or {})}   # keep inputs persisted at create time
        _mark_done(c, job_id, meta, manifest, thumb)
    return manifest


def complete_json(job_id: str, payload, meta: Optional[dict] = None) -> None:
    """Mark a job done with an inline JSON result (e.g. a parked chat completion) —
    no disk blob; the payload is retrievable via get()['results'][0]."""
    with _conn() as c:
        _mark_done(c, job_id, meta or {}, [payload])


def _mark_done(c, job_id: str, meta: dict, results: list, thumb: Optional[tuple] = None) -> None:
    """The one done-UPDATE. Re-points `backend` to where the job actually ran
    (meta['backend']) — after a failover that differs from the create() value."""
    now = int(time.time())
    sets = "status='done', error=NULL, updated=?, result_count=?, results_json=?, meta_json=?"
    args = [now, len(results), json.dumps(results), json.dumps(meta, default=str)]
    if meta.get("backend"):
        sets += ", backend=?"
        args.append(meta["backend"])
    cur = c.execute(f"UPDATE jobs SET {sets} WHERE id=? AND {_LIVE}", (*args, job_id))
    rec = meta.get("node_times") if isinstance(meta, dict) else None
    if cur.rowcount == 1 and isinstance(rec, dict):
        try:
            row = c.execute("SELECT alias, backend FROM jobs WHERE id=?", (job_id,)).fetchone()
            if row and row["alias"] and row["backend"]:
                _keep_profile(c, job_id, row["alias"], row["backend"], rec, now)
        except Exception as e:
            logger.warning(f"jobs: failed to persist run_profile for job {job_id}: {e}")
    if cur.rowcount == 1:
        try:
            if _record_history(c, job_id):
                _store_thumb(c, job_id, thumb)
        except Exception as e:
            logger.warning(f"jobs: failed to write job_history for job {job_id}: {e}")


def _read_meta(c, job_id: str) -> dict:
    """Current meta_json of a job, read over the caller's connection."""
    row = c.execute("SELECT meta_json FROM jobs WHERE id=?", (job_id,)).fetchone()
    if row and row[0]:
        try:
            return json.loads(row[0])
        except Exception as e:                       # corrupt meta is worth knowing about
            logger.warning(f"jobs: unreadable meta_json for job {job_id}: {e}")
    return {}


def _img_mime(data: bytes) -> str:
    """Sniff an image's mime from its magic bytes (reference uploads carry no name)."""
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return "image/png"
    if data[:2] == b"\xff\xd8":
        return "image/jpeg"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    if data[:4] == b"GIF8":
        return "image/gif"
    return "image/png"


def set_inputs(job_id: str, inputs: dict, ref_blobs: Optional[list] = None) -> None:
    """Persist a job's request inputs for later inspection (within TTL): the prompt /
    negative_prompt / params inline in `meta.inputs`, reference images as on-disk blobs
    (`in_<n><ext>`) listed in `meta.input_images`. Merges into existing meta so a later
    complete() keeps them.

    Each manifest entry carries the blob's `sha256` (same as a result entry), so the
    job view can prove WHICH image went in — the answer to "did this job process my
    picture?". No migration: the manifest is JSON inside meta_json, older rows simply
    have no `sha256` key."""
    job_dir = os.path.join(_BLOB_DIR, job_id)
    os.makedirs(job_dir, exist_ok=True)
    manifest = []
    for n, item in enumerate(ref_blobs or []):
        slot, data = item
        if not data:
            continue
        raw = bytes(data)
        mime = _img_mime(raw)
        fname = f"in_{n}{_EXT_BY_MIME.get(mime, '.bin')}"
        with open(os.path.join(job_dir, fname), "wb") as f:
            f.write(raw)
        manifest.append({"n": n, "slot": slot, "mime": mime, "filename": fname,
                         "bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()})
    with _conn() as c:                              # one connection: read meta + update
        meta = _read_meta(c, job_id)
        meta["inputs"] = inputs
        meta["input_images"] = manifest
        c.execute("UPDATE jobs SET meta_json=? WHERE id=?", (json.dumps(meta), job_id))


def _manifest_path(job_id: str, n: int, column: str, key: Optional[str]) -> Optional[tuple[str, str]]:
    """(filesystem path, mime) for entry `n` of one manifest column — reads just that
    JSON column (artifact-serving hot path) instead of a full get() with both parses."""
    if not _active:
        return None
    with _conn() as c:
        row = c.execute(f"SELECT {column} FROM jobs WHERE id=?", (job_id,)).fetchone()
    if not row or not row[0]:
        return None
    try:
        entries = json.loads(row[0])
    except Exception:
        return None
    if key is not None:
        entries = (entries or {}).get(key)
    for r in entries or []:
        if isinstance(r, dict) and r.get("n") == n and r.get("filename"):
            path = os.path.join(_BLOB_DIR, job_id, r["filename"])
            if os.path.exists(path):
                return path, r.get("mime"), r.get("name")
    return None


def input_path(job_id: str, n: int) -> Optional[tuple[str, str]]:
    """(filesystem path, mime) for input reference image `n` of a job, or None."""
    r = _manifest_path(job_id, n, "meta_json", "input_images")
    return (r[0], r[1]) if r else None


_ID_PREFIX = re.compile(r"[0-9a-f]{8,31}")


def resolve_id(job_id: str, owner: Optional[str]) -> tuple[Optional[str], int]:
    """A job id as a client typed it → (full id | None, matches). The /ui shows
    `id[:12]` and clients copy exactly that, so a unique prefix of >= 8 hex chars
    stands for the job. Anything else is handed back unchanged as a full id
    (matches 1) when it is full length, else (None, 0) — never searched.

    `owner` None = admin (every job counts); otherwise only jobs that owner may see
    count — its own and the open 'default'/NULL ones, the same rule as
    main._check_owner — so a foreign job neither resolves nor makes a prefix
    ambiguous (no existence leak). (None, n > 1) = ambiguous; the caller says so."""
    if len(job_id) >= 32:
        return job_id, 1
    ids = prefix_ids(job_id, owner)
    return (ids[0] if len(ids) == 1 else None), len(ids)


def prefix_ids(job_id: str, owner: Optional[str]) -> list:
    """Every job id starting with `job_id` (>= 8 hex chars) that `owner` may see —
    the same visibility rule as resolve_id, so the ids an ambiguous-prefix 409 lists
    never include someone else's job. Newest first; [] for anything not a hex prefix."""
    prefix = (job_id or "").lower()
    if not _active or not _ID_PREFIX.fullmatch(prefix):
        return []
    # A RANGE on the primary key, not `LIKE 'abc%'`: SQLite's LIKE is case-insensitive
    # by default and then cannot use the index — every short-id poll scanned the table.
    # Ids are lowercase hex, so everything starting with the prefix sorts below prefix+'g'.
    sql, args = "SELECT id FROM jobs WHERE id >= ? AND id < ?", [prefix, prefix + "g"]
    if owner is not None:
        sql += " AND (owner=? OR owner IS NULL OR owner='default')"
        args.append(owner)
    sql += " ORDER BY created DESC"
    with _conn() as c:
        return [r[0] for r in c.execute(sql, args).fetchall()]


def get(job_id: str) -> Optional[dict]:
    if not _active:            # store off → clean "not found" instead of a 500 on a missing table
        return None
    with _conn() as c:
        row = c.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone()
    if row is None:
        return None
    d = dict(row)
    d["results"] = json.loads(d.pop("results_json") or "[]")
    d["meta"] = json.loads(d.pop("meta_json") or "{}")
    d["expired"] = (d["created"] + d["ttl_s"]) < int(time.time())
    return d


def result_path(job_id: str, n: int) -> Optional[tuple]:
    """(filesystem path, mime, name) for result `n` of a job, or None if absent
    (also for inline-JSON results, e.g. a background response — no file). `name`
    is the original artifact filename (None when the source didn't provide one)."""
    return _manifest_path(job_id, n, "results_json", None)


def content_disposition(name: str, disposition: str = "inline") -> str:
    """Content-Disposition value carrying an artifact's original filename. Response
    headers are latin-1: a non-ASCII or control character in the quoted filename
    would 500 the response (and CR/LF would allow header injection), so the quoted
    fallback is reduced to safe ASCII and the real name travels RFC-5987-encoded
    in `filename*` (which browsers prefer when present)."""
    ascii_name = re.sub(r"[^\x20-\x7e]+", "_", name).replace('"', "_").replace("\\", "_").strip() or "file"
    value = f'{disposition}; filename="{ascii_name}"'
    if ascii_name != name:
        value += f"; filename*=UTF-8''{quote(name, safe='')}"
    return value


def _delete(job_id: str) -> None:
    job_dir = os.path.join(_BLOB_DIR, job_id)
    if os.path.isdir(job_dir):
        for f in os.listdir(job_dir):
            try:
                os.remove(os.path.join(job_dir, f))
            except OSError:
                pass
        try:
            os.rmdir(job_dir)
        except OSError:
            pass
    with _conn() as c:
        c.execute("DELETE FROM jobs WHERE id=?", (job_id,))


_LAST_ORPHANS: list = []


def reconcile_orphans() -> int:
    """Mark jobs still in `running`/`queued` as failed. Called at startup: the async
    tasks that owned them died with the previous process, so they can never finish —
    otherwise they linger as forever-'running' rows (ticking duration) until TTL.
    The rows it fails are remembered (`last_orphans`): a RunPod job behind one is still
    BILLING, and main cancels it once the adapters exist."""
    global _LAST_ORPHANS
    with _conn() as c:
        rows = c.execute(f"SELECT id, backend, meta_json FROM jobs WHERE {_LIVE}").fetchall()
        cur = c.execute(
            "UPDATE jobs SET status='failed', error='interrupted by process restart', updated=? "
            "WHERE status IN ('running','queued')", (int(time.time()),))
        for r in rows:
            _record_history_safe(c, r[0])
    out = []
    for r in rows:
        try:
            meta = json.loads(r[2] or "{}") or {}
        except ValueError:
            meta = {}
        out.append((r[0], r[1] or "", meta))
    _LAST_ORPHANS = out
    return cur.rowcount


def last_orphans() -> list:
    """(job_id, backend, meta) of the rows the last reconcile_orphans() failed."""
    return list(_LAST_ORPHANS)


def prune_once() -> int:
    """Delete FINISHED jobs (rows + blobs) past their ttl. Returns how many were removed.
    A queued/running job is never pruned, however short its client-chosen `ttl_s`: its
    worker would go on to write artifacts for a row that no longer exists."""
    now = int(time.time())
    with _conn() as c:
        ids = [r["id"] for r in c.execute(
            f"SELECT id FROM jobs WHERE (created + ttl_s) < ? AND NOT ({_LIVE})",
            (now,)).fetchall()]
    for jid in ids:
        _history_backstop(jid)
        _delete(jid)
    if ids:
        logger.info(f"jobs: pruned {len(ids)} expired job(s)")
    return len(ids)


def _history_backstop(job_id: str) -> None:
    """Before a prune deletes a job: make sure its history row exists, and take a
    thumbnail from the result file if the row has none yet (rows from the backfill,
    or written before the history existed). Runs in prune_once's worker thread."""
    try:
        with _conn() as c:
            row = c.execute("SELECT task, results_json FROM jobs WHERE id=?", (job_id,)).fetchone()
            if row is None or row["task"] in _NON_MEDIA_TASKS:
                return
            if c.execute("SELECT 1 FROM job_history WHERE job_id=?", (job_id,)).fetchone() is None:
                if not _record_history(c, job_id):
                    return
            if c.execute("SELECT 1 FROM job_history_thumb WHERE job_id=?",
                         (job_id,)).fetchone() is not None:
                return
            try:
                results = json.loads(row["results_json"] or "[]")
            except Exception:
                results = []
        thumb = _thumb_from_files(job_id, results)      # file + Pillow outside the txn
        if thumb:
            with _conn() as c:
                _store_thumb(c, job_id, thumb)
    except Exception as e:
        logger.warning(f"jobs: job_history backstop failed for job {job_id}: {e}")


async def prune_loop(interval_s: int = 3600) -> None:
    import asyncio
    while True:
        try:
            await asyncio.to_thread(prune_once)
        except Exception as e:
            logger.warning(f"jobs: prune failed: {e}")
        try:
            n = await asyncio.to_thread(history_prune_once)
            if n:
                logger.info(f"jobs: removed {n} job_history row(s) older than {_HISTORY_DAYS:g} days")
        except Exception as e:
            logger.warning(f"jobs: history prune failed: {e}")
        await asyncio.sleep(interval_s)
