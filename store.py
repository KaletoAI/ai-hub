"""Generation-alias store — the writable source of truth for the UI.

Per the multimodal-gateway plan (§13b): the store is authoritative, YAML is a
one-way bootstrap. On init we import the config's `image_models` into an empty
store; thereafter the UI reads/writes here and the router resolves from here.
Self-contained stdlib sqlite3 (WAL), in the spirit of stats.py / jobs.py.

An alias maps to an ordered list of candidates, each:
    {backend, task, workflow, model?, mapping?}
where `mapping` is the explicit {param: {node, field}} binding table.
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import logging
import os
import sqlite3
import ipaddress
import struct
import time
from contextlib import contextmanager
from typing import Optional
from urllib.parse import urlparse

logger = logging.getLogger(__name__)

_DB_PATH = "store.db"
_active = False


# ── Secret encryption (stdlib-only, zero-dep) ────────────────────────────────────
# Backend api_keys are stored encrypted, not plaintext. Construction: per-secret
# random nonce → HMAC-SHA256 keystream (CTR-style) XOR plaintext, authenticated with
# a separate-subkey HMAC-SHA256 (encrypt-then-MAC). Master key from $GATEWAY_SECRET_KEY
# or an auto-generated `secret.key` (chmod 600) next to the DB. Protects the DB file
# at rest (leak/backup/commit); not against an attacker who already has the key file.

_ENC_PREFIX = "enc:v1:"
_MASTER_KEY: Optional[bytes] = None


def _master_key() -> bytes:
    global _MASTER_KEY
    if _MASTER_KEY is not None:
        return _MASTER_KEY
    env = os.environ.get("GATEWAY_SECRET_KEY")
    if env:
        _MASTER_KEY = hashlib.sha256(env.encode()).digest()
        return _MASTER_KEY
    path = os.path.join(os.path.dirname(_DB_PATH) or ".", "secret.key")
    try:
        with open(path, "rb") as fh:
            _MASTER_KEY = fh.read()
    except FileNotFoundError:
        _MASTER_KEY = os.urandom(32)
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "wb") as fh:
            fh.write(_MASTER_KEY)
        os.chmod(path, 0o600)
        logger.info(f"store: generated secret key at {path} (chmod 600)")
    return _MASTER_KEY


def _subkey(label: bytes) -> bytes:
    return hmac.new(_master_key(), label, hashlib.sha256).digest()


def _keystream(enc_key: bytes, nonce: bytes, n: int) -> bytes:
    out = bytearray()
    i = 0
    while len(out) < n:
        out += hmac.new(enc_key, nonce + struct.pack(">I", i), hashlib.sha256).digest()
        i += 1
    return bytes(out[:n])


def encrypt_secret(plaintext: str) -> str:
    """Encrypt a secret string → 'enc:v1:<b64>'. Idempotent (already-encrypted and
    empty values pass through)."""
    if not plaintext or plaintext.startswith(_ENC_PREFIX):
        return plaintext
    enc_key, mac_key = _subkey(b"gw-enc-v1"), _subkey(b"gw-mac-v1")
    nonce = os.urandom(16)
    pt = plaintext.encode("utf-8")
    ct = bytes(a ^ b for a, b in zip(pt, _keystream(enc_key, nonce, len(pt))))
    tag = hmac.new(mac_key, nonce + ct, hashlib.sha256).digest()
    return _ENC_PREFIX + base64.b64encode(nonce + ct + tag).decode()


def decrypt_secret(token: str, strict: bool = False) -> str:
    """Inverse of encrypt_secret. Legacy plaintext (no prefix) passes through, so old
    rows keep working until re-saved. Returns '' on tamper/wrong-key.

    `strict` refuses that passthrough ('' instead): for a value that must have been
    minted by this gateway — the /ui session cookie — plaintext is a forgery."""
    if not token or not token.startswith(_ENC_PREFIX):
        return "" if strict else token
    try:
        raw = base64.b64decode(token[len(_ENC_PREFIX):])
        nonce, ct, tag = raw[:16], raw[16:-32], raw[-32:]
        enc_key, mac_key = _subkey(b"gw-enc-v1"), _subkey(b"gw-mac-v1")
        if not hmac.compare_digest(hmac.new(mac_key, nonce + ct, hashlib.sha256).digest(), tag):
            logger.warning("store: secret MAC mismatch (wrong key / tampered)")
            return ""
        pt = bytes(a ^ b for a, b in zip(ct, _keystream(enc_key, nonce, len(ct))))
        return pt.decode("utf-8")
    except Exception:
        logger.warning("store: secret decrypt failed")
        return ""


def init(db_path: str = "store.db") -> None:
    global _DB_PATH, _active
    _DB_PATH = db_path
    with _conn() as c:
        c.execute("PRAGMA journal_mode=WAL")   # persistent DB property — set once here
        c.execute("""
            CREATE TABLE IF NOT EXISTS gen_aliases (
                alias          TEXT PRIMARY KEY,
                candidates_json TEXT NOT NULL,
                updated        INTEGER NOT NULL
            )
        """)
        # Backends are keyed by (name, type), so an LLM and a ComfyUI backend may share
        # a name. Migrate the old single-PK (name) table if present.
        bcols = {r[1] for r in c.execute("PRAGMA table_info(backends)").fetchall()}
        old_rows: list = []
        if bcols and "type" not in bcols:
            old_rows = c.execute("SELECT name, json, updated FROM backends").fetchall()
            c.execute("DROP TABLE backends")
            bcols = set()
        if not bcols:
            c.execute("""
                CREATE TABLE backends (
                    name    TEXT NOT NULL,
                    type    TEXT NOT NULL DEFAULT 'openai',
                    json    TEXT NOT NULL,
                    updated INTEGER NOT NULL,
                    PRIMARY KEY (name, type)
                )
            """)
            for r in old_rows:
                b = json.loads(r["json"])
                c.execute("INSERT INTO backends (name, type, json, updated) VALUES (?,?,?,?)",
                          (r["name"], b.get("type", "openai"), r["json"], r["updated"]))
        c.execute("""
            CREATE TABLE IF NOT EXISTS chat_aliases (
                alias      TEXT PRIMARY KEY,
                value_json TEXT NOT NULL,
                updated    INTEGER NOT NULL
            )
        """)
        c.execute("""
            CREATE TABLE IF NOT EXISTS settings (
                key        TEXT PRIMARY KEY,
                value_json TEXT NOT NULL,
                updated    INTEGER NOT NULL
            )
        """)
        c.execute("""
            CREATE TABLE IF NOT EXISTS users (
                name    TEXT PRIMARY KEY,
                json    TEXT NOT NULL,
                updated INTEGER NOT NULL
            )
        """)
        c.execute("""
            CREATE TABLE IF NOT EXISTS backend_models (
                bid         TEXT PRIMARY KEY,
                models_json TEXT NOT NULL,
                updated     INTEGER NOT NULL
            )
        """)
        c.execute("""
            CREATE TABLE IF NOT EXISTS backend_context (
                bid          TEXT PRIMARY KEY,
                context_json TEXT NOT NULL,
                updated      INTEGER NOT NULL
            )
        """)
        # LoRA trigger words (spec 2026-10-02): metadata keyed by the share file's
        # sha256 — a renamed file finds its record again, a changed one gets a new one.
        c.execute("""
            CREATE TABLE IF NOT EXISTS lora_meta (
                sha256     TEXT PRIMARY KEY,
                value_json TEXT NOT NULL,
                updated    INTEGER NOT NULL
            )
        """)
        # Backends v2: ONE row per physical host, its backends as "facets" (each facet
        # is a verbatim flat backend dict). Filled once from `backends` below.
        c.execute("""
            CREATE TABLE IF NOT EXISTS backends_v2 (
                name    TEXT PRIMARY KEY,
                json    TEXT NOT NULL,
                updated INTEGER NOT NULL
            )
        """)
    migrate_backends_v2()
    migrate_concurrency_groups()
    _active = True
    logger.info(f"store: generation aliases at {_DB_PATH}")


def is_active() -> bool:
    return _active


@contextmanager
def _conn():
    conn = sqlite3.connect(_DB_PATH, timeout=10)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


@contextmanager
def _wconn():
    """A write transaction that holds SQLite's write lock from its FIRST statement
    (BEGIN IMMEDIATE), so a read-modify-write of a JSON row cannot interleave with
    another writer. Commits on success, rolls back on any exception."""
    conn = sqlite3.connect(_DB_PATH, timeout=10)
    conn.row_factory = sqlite3.Row
    try:
        conn.execute("BEGIN IMMEDIATE")
        yield conn
        conn.commit()
    except BaseException:
        conn.rollback()
        raise
    finally:
        conn.close()


# ── Generic single-JSON-column table access ──────────────────────────────────────
# Every store entity shares one shape: PK column(s) + one JSON value column +
# `updated`. These four helpers hold the ONE select/upsert/delete implementation;
# the public per-entity functions below keep their exact signatures, so callers in
# main/admin stay untouched. Table/column names are module constants, never input.

def _row_get(table: str, key_cols: tuple, key_vals: tuple, val_col: str) -> Optional[str]:
    where = " AND ".join(f"{c}=?" for c in key_cols)
    with _conn() as c:
        row = c.execute(f"SELECT {val_col} FROM {table} WHERE {where}", key_vals).fetchone()
    return row[val_col] if row else None


def _row_upsert(table: str, key_cols: tuple, key_vals: tuple, val_col: str, value: str) -> None:
    cols = ", ".join((*key_cols, val_col, "updated"))
    marks = ",".join("?" * (len(key_cols) + 2))
    with _conn() as c:
        c.execute(
            f"INSERT INTO {table} ({cols}) VALUES ({marks}) "
            f"ON CONFLICT({', '.join(key_cols)}) DO UPDATE "
            f"SET {val_col}=excluded.{val_col}, updated=excluded.updated",
            (*key_vals, value, int(time.time())),
        )


def _row_delete(table: str, key_cols: tuple, key_vals: tuple) -> None:
    where = " AND ".join(f"{c}=?" for c in key_cols)
    with _conn() as c:
        c.execute(f"DELETE FROM {table} WHERE {where}", key_vals)


def _rows_all(table: str, cols: tuple, order: str) -> list:
    with _conn() as c:
        return c.execute(f"SELECT {', '.join(cols)} FROM {table} ORDER BY {order}").fetchall()


def _decode_secret_json(raw: str) -> dict:
    """JSON row → dict with `api_key` decrypted (backends and users share this shape)."""
    d = json.loads(raw)
    if d.get("api_key"):
        d["api_key"] = decrypt_secret(d["api_key"])
    return d


def _encode_secret_json(entity: dict) -> str:
    """dict → JSON row with `api_key` encrypted — plaintext is never persisted."""
    d = dict(entity)
    if d.get("api_key"):
        d["api_key"] = encrypt_secret(d["api_key"])
    return json.dumps(d)


# ── LoRA trigger words ────────────────────────────────────────────────────────────

def lora_meta_all() -> dict:
    """Every stored LoRA record, {sha256: record} (main loads it once at startup)."""
    return {r["sha256"]: json.loads(r["value_json"])
            for r in _rows_all("lora_meta", ("sha256", "value_json"), "sha256")}


def lora_meta_put(sha: str, rec: dict) -> None:
    """One LoRA record, replaced whole (the worker writes `civitai`, the console
    `curated` — each on a copy of the record it read)."""
    _row_upsert("lora_meta", ("sha256",), (sha,), "value_json",
                json.dumps(rec, separators=(",", ":"), ensure_ascii=False))


def bootstrap(image_models_cfg: dict) -> None:
    """Seed the store from config `image_models` for aliases not already present
    (one-way import; the store wins once populated)."""
    existing = set(list_aliases().keys())
    seeded = 0
    for alias, candidates in (image_models_cfg or {}).items():
        if alias not in existing:
            upsert(alias, candidates)
            seeded += 1
    if seeded:
        logger.info(f"store: bootstrapped {seeded} generation alias(es) from config")


def list_aliases() -> dict:
    return {r["alias"]: json.loads(r["candidates_json"])
            for r in _rows_all("gen_aliases", ("alias", "candidates_json"), "alias")}


def get(alias: str) -> Optional[list]:
    raw = _row_get("gen_aliases", ("alias",), (alias,), "candidates_json")
    return json.loads(raw) if raw else None


def upsert(alias: str, candidates: list) -> None:
    _row_upsert("gen_aliases", ("alias",), (alias,), "candidates_json", json.dumps(candidates))


def delete(alias: str) -> None:
    _row_delete("gen_aliases", ("alias",), (alias,))


GUIDE_MAX_CHARS = 20000


def _clean_guide_text(val) -> str:
    if not isinstance(val, str):
        return ""
    s = val.replace("\r\n", "\n").replace("\r", "\n")
    return s if s.strip() else ""


def guide_length_error(guide: str, prompt_template: str) -> str:
    """Refusal reason when `guide` or `prompt_template` exceeds GUIDE_MAX_CHARS ("" = ok)."""
    g = (guide or "").replace("\r\n", "\n").replace("\r", "\n")
    t = (prompt_template or "").replace("\r\n", "\n").replace("\r", "\n")
    if len(g) > GUIDE_MAX_CHARS:
        return f"guide is too long ({len(g)} chars, max {GUIDE_MAX_CHARS})"
    if len(t) > GUIDE_MAX_CHARS:
        return f"prompt_template is too long ({len(t)} chars, max {GUIDE_MAX_CHARS})"
    return ""


def alias_guide(cands) -> tuple[str, str]:
    """(guide, prompt_template) of a generation alias — each read from the first
    candidate carrying a non-empty value (alias-wide, like workflow/mapping)."""
    guide = ""
    tmpl = ""
    for c in cands or ():
        if not isinstance(c, dict):
            continue
        if not guide:
            guide = _clean_guide_text(c.get("guide"))[:GUIDE_MAX_CHARS]
        if not tmpl:
            tmpl = _clean_guide_text(c.get("prompt_template"))[:GUIDE_MAX_CHARS]
        if guide and tmpl:
            break
    return guide, tmpl


def set_alias_guide(cands: list, guide: str, prompt_template: str) -> None:
    """Write `guide` and `prompt_template` onto every candidate of an alias; empty text
    removes the key."""
    g = _clean_guide_text(guide)
    t = _clean_guide_text(prompt_template)
    for c in cands:
        if g:
            c["guide"] = g
        else:
            c.pop("guide", None)
        if t:
            c["prompt_template"] = t
        else:
            c.pop("prompt_template", None)


# ── Backends (UI-added, additive to config) ─────────────────────────────────────
# api_key is stored encrypted (encrypt_secret) and decrypted on read, so callers
# always see/store plaintext while the DB never holds it.
#
# Storage (backends v2): table `backends_v2`, ONE row per physical host
#   {"name", "address", "group_key", "facets": [<flat backend dict>, ...]}
# where each facet is a VERBATIM flat backend dict (routing name + type unchanged,
# api_key encrypted). The flat facade below (list/get/upsert/delete_backend) keeps
# its old signatures and results; main/admin see no difference. The old table
# `backends` is the rollback copy: filled by the one-time migration's source and,
# while _DUAL_WRITE_LEGACY is on, kept equal by every facade write.

# Dual-write every facade change into the legacy `backends` table too, so a rollback
# to the pre-v2 code finds current data. REMOVE after backends v2 is accepted.
_DUAL_WRITE_LEGACY = True

_V2_MARKER = "backends_v2_migrated"


def backend_group_key(b: dict) -> str:
    """The host a flat backend belongs to — the same rule as main.backend_host: the
    explicit `host` field (stripped), else the URL's hostname, else its name."""
    h = str(b.get("host") or "").strip()
    if h:
        return h
    try:
        return urlparse(b.get("url") or "").hostname or b["name"]
    except Exception:
        return b["name"]


def _facet_key(f: dict) -> tuple:
    return (f.get("name"), f.get("type", "openai"))


def _facet_sort(f: dict) -> tuple:
    n, t = _facet_key(f)
    return (str(n), str(t))


def _is_ip(s: str) -> bool:
    try:
        ipaddress.ip_address(s.strip("[]"))
        return True
    except ValueError:
        return False


def _url_hostname(f: dict) -> str:
    try:
        return urlparse(f.get("url") or "").hostname or ""
    except Exception:
        return ""


def _new_host_row(group_key: str, facets: list, taken: set) -> dict:
    """A new v2 row for `facets` (sorted): all facets one name → that name; else an
    explicit, non-IP `host` → it; else the first facet's name. Unique in `taken`
    (which is updated) by "-2", "-3", …; `address` = first URL hostname."""
    facets = sorted(facets, key=_facet_sort)
    names = {str(f.get("name")) for f in facets}
    explicit = {str(f.get("host") or "").strip() for f in facets} - {""}
    if len(names) == 1:
        base = names.pop()
    elif group_key in explicit and not _is_ip(group_key):
        base = group_key
    else:
        base = str(facets[0].get("name"))
    name, n = base, 2
    while name in taken:
        name = f"{base}-{n}"
        n += 1
    taken.add(name)
    address = next((h for h in map(_url_hostname, facets) if h), "")
    return {"name": name, "address": address, "group_key": group_key, "facets": facets}


def _enc_facet(backend: dict) -> dict:
    d = dict(backend)
    if d.get("api_key"):
        d["api_key"] = encrypt_secret(d["api_key"])
    return d


def _dec_facet(f: dict) -> dict:
    d = dict(f)
    if d.get("api_key"):
        d["api_key"] = decrypt_secret(d["api_key"])
    return d


def _v2_rows(c) -> list:
    return [json.loads(r["json"]) for r in
            c.execute("SELECT json FROM backends_v2 ORDER BY name").fetchall()]


def _v2_put(c, row: dict) -> None:
    row["facets"] = sorted(row["facets"], key=_facet_sort)
    c.execute("INSERT INTO backends_v2 (name, json, updated) VALUES (?,?,?) "
              "ON CONFLICT(name) DO UPDATE SET json=excluded.json, updated=excluded.updated",
              (row["name"], json.dumps(row), int(time.time())))


def _v2_drop(c, name: str) -> None:
    c.execute("DELETE FROM backends_v2 WHERE name=?", (name,))


def _v2_migrated(c) -> bool:
    return c.execute("SELECT 1 FROM settings WHERE key=?", (_V2_MARKER,)).fetchone() is not None


def migrate_backends_v2() -> bool:
    """One-time copy `backends` → `backends_v2`, grouped by backend_group_key.
    Idempotent (settings marker), one transaction; True when it ran. Encrypted keys
    are copied verbatim (encrypt_secret passes `enc:v1:` through — nothing is
    decrypted, so a wrong secret.key cannot lose a key here); only a LEGACY plaintext
    key gets encrypted. The old table is left untouched (rollback copy)."""
    with _wconn() as c:
        if _v2_migrated(c):
            return False
        c.execute("DELETE FROM backends_v2")      # no marker = nothing committed is v2's
        groups: dict = {}
        for r in c.execute("SELECT json FROM backends ORDER BY name, type").fetchall():
            f = _enc_facet(json.loads(r["json"]))
            groups.setdefault(backend_group_key(f), []).append(f)
        taken: set = set()
        for key, facets in sorted(groups.items(),
                                  key=lambda kv: min(_facet_sort(f) for f in kv[1])):
            _v2_put(c, _new_host_row(key, facets, taken))
        c.execute("INSERT INTO settings (key, value_json, updated) VALUES (?,?,?)",
                  (_V2_MARKER, json.dumps(int(time.time())), int(time.time())))
    logger.info(f"store: backends migrated to backends_v2 ({len(taken)} host(s))")
    return True


def _legacy_put(c, f: dict) -> None:
    c.execute("INSERT INTO backends (name, type, json, updated) VALUES (?,?,?,?) "
              "ON CONFLICT(name, type) DO UPDATE SET json=excluded.json, updated=excluded.updated",
              (f["name"], f.get("type", "openai"), json.dumps(f), int(time.time())))


def list_backends() -> list:
    """Every backend as a flat dict (api_key decrypted), ordered by (name, type)."""
    with _conn() as c:
        rows = _v2_rows(c)
    facets = [f for r in rows for f in r.get("facets") or ()]
    return [_dec_facet(f) for f in sorted(facets, key=_facet_sort)]


def get_backend(name: str, btype: str = "openai") -> Optional[dict]:
    with _conn() as c:
        rows = _v2_rows(c)
    for r in rows:
        for f in r.get("facets") or ():
            if _facet_key(f) == (name, btype):
                return _dec_facet(f)
    return None


def upsert_backend(backend: dict) -> None:
    """Insert/replace the facet (name, type). Same host → replaced in place; another
    host (`host` or URL edited) → moved to that host's row (created if needed), and a
    row left without facets is deleted."""
    key = (backend["name"], backend.get("type", "openai"))
    fac = _enc_facet(backend)
    gkey = backend_group_key(backend)
    with _wconn() as c:
        rows = _v2_rows(c)
        cur = next((r for r in rows if any(_facet_key(f) == key for f in r["facets"])), None)
        if cur is not None and cur.get("group_key") == gkey:
            cur["facets"] = [fac if _facet_key(f) == key else f for f in cur["facets"]]
            _v2_put(c, cur)
        else:
            if cur is not None:
                cur["facets"] = [f for f in cur["facets"] if _facet_key(f) != key]
                if cur["facets"]:
                    _v2_put(c, cur)
                else:
                    _v2_drop(c, cur["name"])
                    rows = [r for r in rows if r is not cur]
            dest = next((r for r in rows if r.get("group_key") == gkey and r is not cur), None)
            if dest is not None:
                dest["facets"].append(fac)
                _v2_put(c, dest)
            else:
                _v2_put(c, _new_host_row(gkey, [fac], {r["name"] for r in rows}))
        if _DUAL_WRITE_LEGACY:
            _legacy_put(c, fac)


def delete_backend(name: str, btype: str = "openai") -> None:
    with _wconn() as c:
        for r in _v2_rows(c):
            kept = [f for f in r["facets"] if _facet_key(f) != (name, btype)]
            if len(kept) == len(r["facets"]):
                continue
            if kept:
                r["facets"] = kept
                _v2_put(c, r)
            else:
                _v2_drop(c, r["name"])
        if _DUAL_WRITE_LEGACY:
            c.execute("DELETE FROM backends WHERE name=? AND type=?", (name, btype))


def list_backend_hosts() -> list:
    """Every v2 backend (host) with its facets, api_keys decrypted; by name."""
    with _conn() as c:
        rows = _v2_rows(c)
    for r in rows:
        r["facets"] = [_dec_facet(f) for f in r.get("facets") or ()]
    return rows


def get_backend_host(name: str) -> Optional[dict]:
    raw = _row_get("backends_v2", ("name",), (name,), "json")
    if not raw:
        return None
    r = json.loads(raw)
    r["facets"] = [_dec_facet(f) for f in r.get("facets") or ()]
    return r


# Host-level settings (backends v2, phase 3): optional keys on the v2 ROW, never on a
# facet — they describe the machine/account, so a facet moved to another row leaves
# them behind. Every facade write above rewrites the whole row dict it loaded, so these
# keys survive upserts, deletes and moves; a row dropped for lack of facets takes them
# along. main.rebuild_backends reads them into its own maps (never onto the flat
# backend dicts, which are what a save writes back).
#   max_concurrent       int > 0  — cap on the SUM of in-flight work over all facets
#   parallel_facets      bool     — False: one facet working makes every other busy
#                                   (absent = True)
#   discovery_interval_s number>0 — default for facets without their own
HOST_FIELDS = ("max_concurrent", "parallel_facets", "discovery_interval_s")


def _valid_host_field(key: str, value) -> bool:
    if key == "max_concurrent":
        return isinstance(value, int) and not isinstance(value, bool) and value > 0
    if key == "parallel_facets":
        return isinstance(value, bool)
    if key == "discovery_interval_s":
        return (isinstance(value, (int, float)) and not isinstance(value, bool)
                and value > 0 and value != float("inf"))
    return False


def set_backend_host_fields(name: str, fields: dict) -> None:
    """Set/remove host-level keys on the v2 row `name`: a None value removes the key.
    Refuses (ValueError, nothing written) an unknown key, an invalid value or a row
    that does not exist."""
    unknown = sorted(set(fields) - set(HOST_FIELDS))
    if unknown:
        raise ValueError(f"unknown backend host field(s): {', '.join(map(str, unknown))}")
    for k, v in fields.items():
        if v is not None and not _valid_host_field(k, v):
            raise ValueError(f"invalid value for backend host field {k}: {v!r}")
    with _wconn() as c:
        r = c.execute("SELECT json FROM backends_v2 WHERE name=?", (name,)).fetchone()
        if r is None:
            raise ValueError(f"no backend host named {name!r}")
        row = json.loads(r["json"])
        for k, v in fields.items():
            if v is None:
                row.pop(k, None)
            else:
                row[k] = v
        _v2_put(c, row)


_CG_MARKER = "concurrency_group_migrated"


def migrate_concurrency_groups() -> bool:
    """One-time removal of the per-facet `concurrency_group` (replaced by the host
    row's `max_concurrent`). A group whose members all sit in ONE v2 row gives that
    row the lowest finite member cap (a member's own `max_concurrent`, else the stored
    server default) unless the row already has a cap; a group spread over several rows
    only loses the field, with one warning. The field is removed from every facet (and
    the legacy rollback table while _DUAL_WRITE_LEGACY is on). Idempotent (settings
    marker), one transaction, runs after migrate_backends_v2; nothing is decrypted.
    True when it ran."""
    warnings: list = []
    with _wconn() as c:
        if c.execute("SELECT 1 FROM settings WHERE key=?", (_CG_MARKER,)).fetchone():
            return False
        if not _v2_migrated(c):
            return False
        rows = _v2_rows(c)
        d = c.execute("SELECT value_json FROM settings WHERE key='max_concurrent'").fetchone()
        default = json.loads(d["value_json"]) if d else None

        def cap(f: dict):
            v = f.get("max_concurrent") if "max_concurrent" in f else default
            return v if isinstance(v, int) and not isinstance(v, bool) and v > 0 else None

        groups: dict = {}
        for r in rows:
            for f in r["facets"]:
                g = f.get("concurrency_group")
                if isinstance(g, str) and g.strip():
                    groups.setdefault(g, []).append((r, f))
        for g, members in sorted(groups.items()):
            owners = {r["name"] for r, _f in members}
            if len(owners) > 1:
                bids = ", ".join(sorted(f"{f.get('type', 'openai')}:{f.get('name')}"
                                        for _r, f in members))
                warnings.append(
                    f"store: concurrency_group '{g}' spans several backends "
                    f"({', '.join(sorted(owners))}: {bids}) — the account-wide cap no "
                    "longer applies; put them on one backend")
                continue
            row = members[0][0]
            caps = [x for x in (cap(f) for _r, f in members) if x is not None]
            if caps and not _valid_host_field("max_concurrent", row.get("max_concurrent")):
                row["max_concurrent"] = min(caps)
        for r in rows:
            had = any("concurrency_group" in f for f in r["facets"])
            for f in r["facets"]:
                f.pop("concurrency_group", None)
            if had:
                _v2_put(c, r)
        if _DUAL_WRITE_LEGACY:
            for lr in c.execute("SELECT name, type, json FROM backends").fetchall():
                data = json.loads(lr["json"])
                if "concurrency_group" in data:
                    data.pop("concurrency_group")
                    c.execute("UPDATE backends SET json=? WHERE name=? AND type=?",
                              (json.dumps(data), lr["name"], lr["type"]))
        c.execute("INSERT INTO settings (key, value_json, updated) VALUES (?,?,?)",
                  (_CG_MARKER, json.dumps(int(time.time())), int(time.time())))
    for w in warnings:
        logger.warning(w)
    return True

def migrate_nanogpt(config_backends=(), legacy_alias_backends=()) -> dict:
    """Cut over the old media type without overwriting another account.

    Persist the name mapping so reloads of an old config keep the same identity.
    Encrypted secrets are moved verbatim, never decrypted or re-encrypted here.

    Backends v2: store.init migrates `backends` → `backends_v2` BEFORE main's
    load_config calls this, so the store rows are read from backends_v2 once it is
    migrated, and a rename is applied to the facet there (same transaction) AND, while
    _DUAL_WRITE_LEGACY is on, to the legacy table — both stay equal in either order.
    """
    with _wconn() as c:
        v2 = _v2_migrated(c)
        v2_rows = _v2_rows(c) if v2 else []
        if v2:
            rows = [{"name": f.get("name"), "type": f.get("type", "openai"), "json": json.dumps(f)}
                    for r in v2_rows for f in r["facets"]]
        else:
            rows = c.execute("SELECT name,type,json FROM backends").fetchall()
        saved = c.execute("SELECT value_json FROM settings WHERE key=?",
                          ("nanogpt_migration_names",)).fetchone()
        names = json.loads(saved["value_json"]) if saved else {}
        previous = dict(names)
        aliases = c.execute("SELECT alias,candidates_json FROM gen_aliases "
                            "WHERE instr(candidates_json,?)>0", ('"nanogpt_media"',)).fetchall()
        config_public = {b["name"] for b in config_backends if b.get("type") == "nanogpt"}
        config_legacy = {b["name"] for b in config_backends if b.get("type") == "nanogpt_media"}
        occupied = {r["name"] for r in rows} | {b["name"] for b in config_backends}
        public = {r["name"] for r in rows if r["type"] == "nanogpt"} | {
            b["name"] for b in config_backends if b.get("type") == "nanogpt"}
        legacy = {r["name"] for r in rows if r["type"] == "nanogpt_media"} | {
            b["name"] for b in config_backends if b.get("type") == "nanogpt_media"}
        legacy |= set(legacy_alias_backends) | {
            cand["backend"] for row in aliases for cand in json.loads(row["candidates_json"])
            if "nanogpt_media" in cand and cand.get("backend")}
        for name in sorted(legacy):
            if name in names:
                if name in config_legacy and names[name] in config_public:
                    raise ValueError(f"NanoGPT migration target '{names[name]}' conflicts "
                                     "with a configured account; rename that account")
                continue
            target = name
            if target in public:
                target = name + "-media"
                n = 2
                while target in occupied:
                    target = f"{name}-media-{n}"
                    n += 1
            names[name] = target
            occupied.add(target)
            public.add(target)
        renamed: set = set()
        for row in rows:
            if row["type"] != "nanogpt_media":
                continue
            target = names[row["name"]]
            data = json.loads(row["json"])
            data.update(name=target, type="nanogpt")
            if target in renamed or any(r["name"] == target and r["type"] == "nanogpt"
                                        for r in rows) or (
                    (not v2 or _DUAL_WRITE_LEGACY) and
                    c.execute("SELECT 1 FROM backends WHERE name=? AND type='nanogpt'",
                              (target,)).fetchone()):
                raise ValueError(f"NanoGPT migration target '{target}' already exists")
            if not v2 or _DUAL_WRITE_LEGACY:
                c.execute("UPDATE backends SET name=?,type='nanogpt',json=? WHERE name=? AND type=?",
                          (target, json.dumps(data), row["name"], row["type"]))
            if v2:
                old_key = (row["name"], row["type"])
                for hr in v2_rows:
                    if any(_facet_key(f) == old_key for f in hr["facets"]):
                        hr["facets"] = [data if _facet_key(f) == old_key else f
                                        for f in hr["facets"]]
                        _v2_put(c, hr)
                        break
            renamed.add(target)
        # Config-only backends also have discovery caches, without a backend row.
        for source, target in names.items():
            old_bid, new_bid = "nanogpt_media:" + source, "nanogpt:" + target
            for table, column in (("backend_models", "models_json"), ("backend_context", "context_json")):
                c.execute(f"INSERT OR IGNORE INTO {table}(bid,{column},updated) "
                          f"SELECT ?,{column},updated FROM {table} WHERE bid=?",
                          (new_bid, old_bid))
                c.execute(f"DELETE FROM {table} WHERE bid=?", (old_bid,))
        for row in aliases:
            candidates = json.loads(row["candidates_json"])
            changed = False
            for cand in candidates:
                if "nanogpt_media" not in cand:
                    continue
                block = cand.pop("nanogpt_media")
                if "nanogpt" in cand and cand["nanogpt"] != block:
                    raise ValueError(f"Conflicting NanoGPT blocks in alias '{row['alias']}'")
                cand["nanogpt"] = block
                cand["backend"] = names.get(cand.get("backend"), cand.get("backend"))
                changed = True
            if changed:
                c.execute("UPDATE gen_aliases SET candidates_json=?,updated=? WHERE alias=?",
                          (json.dumps(candidates), int(time.time()), row["alias"]))
        if names != previous:
            c.execute("INSERT INTO settings(key,value_json,updated) VALUES(?,?,?) "
                      "ON CONFLICT(key) DO UPDATE SET value_json=excluded.value_json,updated=excluded.updated",
                      ("nanogpt_migration_names", json.dumps(names), int(time.time())))
    return names



def rename_backend_references(old: str, new: str) -> int:
    """Re-point every alias that names `old` backend to `new` — generation-alias
    candidates and per-backend chat-alias entries. Returns how many aliases changed,
    so a UI rename doesn't leave dangling 'down' references."""
    changed = 0
    for alias, cands in list_aliases().items():
        hit = False
        for c in cands:
            if c.get("backend") == old:
                c["backend"], hit = new, True
        if hit:
            upsert(alias, cands)
            changed += 1
    for alias, value in list_chat_aliases().items():
        if isinstance(value, dict) and old in value:
            value[new] = value.pop(old)        # keep model/priority, swap the key
            upsert_chat_alias(alias, value)
            changed += 1
    return changed


def backend_references(name: str) -> dict:
    """Everything in the store that names `name` as a backend, WITHOUT touching it:
    generation-alias candidates, per-backend chat-alias entries, reasoning rules and
    whole-backend user grants. Same buckets as delete_backend_references() so the
    UI can show beforehand exactly what a delete would do.

    Three buckets are "would not be removed", because removing them destroys or
    widens something rather than just dropping a dangling name:
      · `gen_last` — the alias's LAST candidate: `workflow_json` lives inside the
        candidate, so dropping it would leave the alias standing without its
        workflow (the editor enforces the same rule: "an alias must keep at least one");
      · `rule_last` — a rule's LAST backend: an empty list means ALL backends in
        reasoning.resolve(), so removing it would silently widen the rule;
      · `user_alias` — an allow-list entry that is also an alias name, which then
        grants that alias rather than the backend.
    """
    out = {k: [] for k in ("gen", "gen_last", "chat", "chat_empty",
                           "rule", "rule_last", "user", "user_alias")}
    gen = list_aliases()
    alias_names = set(gen) | set(list_chat_aliases())
    for alias, cands in sorted(gen.items()):
        if not any((c.get("backend") or "").strip() == name for c in cands):
            continue
        kept = [c for c in cands if (c.get("backend") or "").strip() != name]
        out["gen" if kept else "gen_last"].append(alias)
    for alias, value in sorted(list_chat_aliases().items()):
        if isinstance(value, dict) and name in value:
            out["chat_empty" if len(value) == 1 else "chat"].append(alias)
    for r in get_reasoning_rules() or []:
        bks = r.get("backends") or []
        if name not in bks:
            continue
        label = r.get("match") or "*"
        out["rule_last" if len(bks) == 1 else "rule"].append(label)
    for u in list_users():
        if name in (u.get("models") or []):
            out["user_alias" if name in alias_names else "user"].append(u.get("name") or "?")
    return out


def delete_backend_references(name: str) -> dict:
    """Drop every reference to a backend being removed — the counterpart to
    rename_backend_references(), which is what a delete had been missing: a deleted
    backend used to stay behind in every alias that named it.

    REFERENCES only. No alias, rule or user is ever deleted here, and the three
    buckets documented in backend_references() are left untouched. Returns the same
    dict, now describing what actually happened."""
    found = backend_references(name)
    for alias in found["gen"]:
        cands = get(alias) or []
        kept = [c for c in cands if (c.get("backend") or "").strip() != name]
        if kept and len(kept) != len(cands):
            upsert(alias, kept)
    for alias in found["chat"] + found["chat_empty"]:
        value = get_chat_alias(alias)
        if isinstance(value, dict) and name in value:
            value.pop(name)
            upsert_chat_alias(alias, value)          # the alias itself stays, empty or not
    if found["rule"]:
        rules = get_reasoning_rules() or []
        for r in rules:
            bks = r.get("backends") or []
            if name in bks and len(bks) > 1:
                r["backends"] = [b for b in bks if b != name]
        set_reasoning_rules(rules)
    for uname in found["user"]:
        u = get_user(uname)
        if u and name in (u.get("models") or []):
            u["models"] = [m for m in u["models"] if m != name]
            upsert_user(u)
    return found


# ── Server settings (UI-managed overrides of config.yaml) ────────────────────────
# Secret-valued keys (api_key, the Thunder model sync's hf_token) are encrypted at rest
# like backend keys; a row written before a key joined this set stays readable through
# decrypt_secret's legacy-plaintext passthrough and is encrypted on its next save.

_SECRET_SETTINGS = {"api_key", "hf_token"}
# One managed-host provider's API token per kind (`provider_token_thunder`): a secret
# setting too, read and written only through get_provider_token/set_provider_token and
# never part of `get_settings()` — that dict feeds the Server tab and the startup
# overlay, neither of which has any business holding a billing token.
PROVIDER_TOKEN_PREFIX = "provider_token_"
# Settings that grow with DATA, not with operator input — the share-sha cache
# (`modelsrc_sha`, one row per hashed share file, hundreds of KB on a real share). Read
# only through get_setting() by their own accessor, never part of `get_settings()`:
# every "all settings" reader (the Server tab, the startup overlay) would parse and hold
# them for nothing.
_BULK_SETTINGS = {"modelsrc_sha", "runpod_probe", "runpod_volumes", "runpod_volume_state",
                  "power_state", "backends_v2_migrated", "concurrency_group_migrated"}


def _is_secret(key: str) -> bool:
    return key in _SECRET_SETTINGS or str(key).startswith(PROVIDER_TOKEN_PREFIX)


def save_backend_models(bid: str, models) -> None:
    """Persist a backend's discovered model ids so they survive a restart — lets the
    gateway still resolve a bare model id to its (now offline) backend, returning a
    truthful 503 instead of 403, even if the backend isn't reachable at startup."""
    _row_upsert("backend_models", ("bid",), (bid,), "models_json", json.dumps(sorted(models)))


def load_backend_models() -> dict:
    """{bid: set(model_ids)} from each backend's last successful discovery."""
    if not _active:
        return {}
    with _conn() as c:
        rows = c.execute("SELECT bid, models_json FROM backend_models").fetchall()
    return {r["bid"]: set(json.loads(r["models_json"] or "[]")) for r in rows}


def save_backend_context(bid: str, context: dict) -> None:
    """Persist a backend's LEARNED context windows {model: tokens}. A llama-swap model
    reports its n_ctx only while loaded, so what one poll learned must outlive the
    unload and a gateway restart — that is what makes the value dependable."""
    _row_upsert("backend_context", ("bid",), (bid,), "context_json",
                json.dumps({str(k): int(v) for k, v in (context or {}).items()}, sort_keys=True))


def load_backend_context() -> dict:
    """{bid: {model: tokens}} as last persisted by save_backend_context()."""
    if not _active:
        return {}
    with _conn() as c:
        rows = c.execute("SELECT bid, context_json FROM backend_context").fetchall()
    return {r["bid"]: {k: int(v) for k, v in json.loads(r["context_json"] or "{}").items()}
            for r in rows}


def get_settings() -> dict:
    """ALL settings (server tab / startup overlay). Per-key readers use get_setting()."""
    with _conn() as c:
        rows = c.execute("SELECT key, value_json FROM settings").fetchall()
    out = {}
    for r in rows:
        if str(r["key"]).startswith(PROVIDER_TOKEN_PREFIX):
            continue                    # get_provider_token is their only reader
        if r["key"] in _BULK_SETTINGS:
            continue                    # read through get_setting() by their accessor
        v = json.loads(r["value_json"])
        if _is_secret(r["key"]) and isinstance(v, str):
            v = decrypt_secret(v)
        out[r["key"]] = v
    return out


def get_setting(key: str, default=None):
    """One settings value (single-row read — the per-key helpers below use this
    instead of parsing the whole settings table)."""
    raw = _row_get("settings", ("key",), (key,), "value_json")
    if raw is None:
        return default
    v = json.loads(raw)
    if _is_secret(key) and isinstance(v, str):
        v = decrypt_secret(v)
    return v


def set_settings(values: dict) -> None:
    now = int(time.time())
    with _conn() as c:
        for k, v in values.items():
            if _is_secret(k) and isinstance(v, str) and v:
                v = encrypt_secret(v)
            c.execute(
                "INSERT INTO settings (key, value_json, updated) VALUES (?,?,?) "
                "ON CONFLICT(key) DO UPDATE SET value_json=excluded.value_json, updated=excluded.updated",
                (k, json.dumps(v), now),
            )


def setdefault_setting(key: str, value):
    """Store `value` under `key` only if the key is absent, and return what is stored
    now — one INSERT … DO NOTHING, so a seed written on first read can never overwrite
    a value an operator saved in the same instant. Not for secret settings."""
    if _is_secret(key):
        raise ValueError(f"{key} is a secret setting")
    with _conn() as c:
        c.execute("INSERT INTO settings (key, value_json, updated) VALUES (?,?,?) "
                  "ON CONFLICT(key) DO NOTHING", (key, json.dumps(value), int(time.time())))
    return get_setting(key)


# ── IP aliases (friendly names for caller IPs in stats; auto reverse-DNS) ────────
# Stored as a single settings dict {ip: name}. An empty name means "auto-resolve
# was attempted but found no hostname" — kept so we don't retry every page load.

def get_ip_aliases() -> dict:
    return get_setting("ip_aliases") or {}


def save_ip_aliases(aliases: dict) -> None:
    set_settings({"ip_aliases": dict(aliases)})


def set_ip_alias(ip: str, name: str) -> None:
    a = get_ip_aliases()
    a[ip] = name
    save_ip_aliases(a)


def delete_ip_alias(ip: str) -> None:
    a = get_ip_aliases()
    if ip in a:
        del a[ip]
        save_ip_aliases(a)


# ── Per-alias sync-park time (seconds a call may wait for a free backend) ────────
# Stored as one settings dict {alias: seconds}. Absent → the global default; 0 → no
# parking for that alias (immediate 503 when all its backends are busy).

def get_alias_park() -> dict:
    return get_setting("alias_park") or {}


def set_alias_park(alias: str, park_s) -> None:
    """Set/clear an alias's park seconds. None/'' removes the override (→ global default)."""
    m = get_alias_park()
    if park_s in (None, ""):
        m.pop(alias, None)
    else:
        try:
            m[alias] = max(0, int(park_s))
        except (TypeError, ValueError):
            return
    set_settings({"alias_park": m})


# ── Per-alias reasoning default (normalized thinking toggle) ─────────────────────
# One settings dict {alias: "off"|"on"}; absent = auto. Lets two aliases point at the
# same backend+model with different thinking behavior (e.g. `tool` off /
# `tool-thinking` auto); an explicit client `reasoning` field always wins.

def get_alias_reasoning() -> dict:
    return get_setting("alias_reasoning") or {}


def set_alias_reasoning(alias: str, mode) -> None:
    """Set/clear an alias's reasoning default. Anything but 'on'/'off' clears (→ auto)."""
    m = get_alias_reasoning()
    if mode in ("on", "off"):
        m[alias] = mode
    elif alias in m:
        del m[alias]
    else:
        return
    set_settings({"alias_reasoning": m})


# ── Per-alias sampling defaults ──────────────────────────────────────────────────
# One settings dict {alias: {param: value}} filled into chat bodies when the CLIENT
# omits the key (client always wins). Backends carry their own `sampling_defaults`,
# which apply after these — precedence is client > alias > backend.

def get_alias_sampling() -> dict:
    return get_setting("alias_sampling") or {}


def set_alias_sampling(alias: str, params) -> None:
    """Set/clear an alias's sampling defaults. Empty/None/non-dict clears."""
    m = get_alias_sampling()
    d = dict(params) if isinstance(params, dict) else {}
    if d:
        m[alias] = d
    elif alias in m:
        del m[alias]
    else:
        return
    set_settings({"alias_sampling": m})


def get_alias_voice() -> dict:
    return get_setting("alias_voice") or {}


def set_alias_voice(alias: str, defaults) -> None:
    """Set/clear an alias's TTS voice defaults ({voice, ref_text} — filled into
    /v1/audio/speech bodies when the client omits them). Empty/None clears."""
    m = get_alias_voice()
    d = {k: str(v).strip() for k, v in (defaults or {}).items()
         if k in ("voice", "ref_text") and str(v or "").strip()}
    if d:
        m[alias] = d
    elif alias in m:
        del m[alias]
    else:
        return
    set_settings({"alias_voice": m})


# ── Voice reference library ──────────────────────────────────────────────────────
# Named voice-cloning references for /v1/audio/speech: the WAV blob lives on the
# GATEWAY host (voiceref/<name>.wav — TTS backends read `voice` only as a local
# file, so the blob must additionally be shipped to the backend host via scp).
# Entry: {ref_text, file (gateway path), remote (backend-side abs path), shipped}.

def get_voice_library() -> dict:
    return get_setting("voice_library") or {}


def set_voice_entry(name: str, entry) -> None:
    """Upsert (dict) or delete (None) one library entry."""
    m = get_voice_library()
    if entry:
        m[name] = entry
    elif name in m:
        del m[name]
    else:
        return
    set_settings({"voice_library": m})


# ── Hosts (physical boxes backends run on) ─────────────────────────────────────
# Backends group by host (explicit `host` field on the backend, else URL IP —
# derived in main.backend_host). This map holds the per-host extras: a display
# label now, the shared-GPU coordination flags later (host-coordination plan).

def get_hosts() -> dict:
    return get_setting("hosts") or {}


def set_host(name: str, entry) -> None:
    """Upsert (dict) or delete (None/empty) one host entry."""
    m = get_hosts()
    if entry:
        m[name] = entry
    elif name in m:
        del m[name]
    else:
        return
    set_settings({"hosts": m})


# ── Managed hosts (machines the gateway starts and stops: hostctl.py) ───────────
# One settings dict {name: {provider, options}}. The provider's API token is NOT part of
# an entry: a provider shows its token once, so it is stored once per PROVIDER
# (`provider_token_<kind>`, below). An entry written before that carried its own
# `api_key` (encrypted per entry — `set_settings` encrypts only STRING values of secret
# keys, so a dict would have held it in plaintext, R-W10); `get_managed_hosts` still
# decrypts such a legacy value so main's startup migration can move it to the provider
# token, and `set_managed_host` never writes one.

_MANAGED_HOSTS_KEY = "managed_hosts"


def get_managed_hosts() -> dict:
    """{name: entry} (a copy per call — the caller may keep or change it); a legacy
    `api_key` is DECRYPTED (only the startup migration reads it). A value that is no
    dict reads as {} (logged): a settings row nobody can parse must not take the backend
    rebuild down with it."""
    raw = get_setting(_MANAGED_HOSTS_KEY)
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        logger.warning(f"store: setting {_MANAGED_HOSTS_KEY} is a {type(raw).__name__}, "
                       "not a dict — read as empty")
        return {}
    out = {}
    for name, e in raw.items():
        if not isinstance(e, dict):
            continue
        e = json.loads(json.dumps(e))
        if isinstance(e.get("api_key"), str) and e["api_key"]:
            e["api_key"] = decrypt_secret(e["api_key"])
        out[str(name)] = e
    return out


def set_managed_host(name: str, entry) -> None:
    """Upsert (dict) or delete (None) one managed host. An `api_key` in the entry is
    DROPPED: the token belongs to the provider (`set_provider_token`) — a per-host copy
    would be a second secret to keep in sync, and one nobody shows any more."""
    raw = get_setting(_MANAGED_HOSTS_KEY)
    m = dict(raw) if isinstance(raw, dict) else {}
    if entry is None:
        if name not in m:
            return
        del m[name]
    else:
        e = json.loads(json.dumps(entry))
        e.pop("api_key", None)
        m[str(name)] = e
    set_settings({_MANAGED_HOSTS_KEY: m})


def get_provider_token(kind: str) -> str:
    """A managed-host provider's API token (decrypted), "" when none is stored or it
    cannot be decrypted (a wrong secret.key reads as "not set", never as garbage)."""
    v = get_setting(PROVIDER_TOKEN_PREFIX + str(kind))
    return v if isinstance(v, str) else ""


def set_provider_token(kind: str, token: str) -> None:
    """Store a provider's API token encrypted; "" (or None) removes it."""
    key = PROVIDER_TOKEN_PREFIX + str(kind)
    token = str(token or "")
    if token:
        set_settings({key: token})          # a secret key: encrypted by set_settings
        return
    with _conn() as c:
        c.execute("DELETE FROM settings WHERE key = ?", (key,))


# ── Reasoning rules (normalized thinking toggle) ────────────────────────────────
# Ordered list of {match, backends[], adapter, param} — see reasoning.py. Stored as
# one settings entry; first matching rule (model-glob × backend-set) wins.

def get_reasoning_rules() -> list:
    v = get_setting("reasoning_rules")
    return v if isinstance(v, list) else []


def set_reasoning_rules(rules: list) -> None:
    set_settings({"reasoning_rules": list(rules or [])})


# ── Users (multi-user: api_key → identity, role, quota, model access) ────────────
# Each user: {name, api_key(enc), role, enabled, models[], quota_req_day, quota_cost_month}.
# api_key encrypted at rest; the empty `models` list means "all models allowed".

def list_users() -> list:
    return [_decode_secret_json(r["json"]) for r in _rows_all("users", ("json",), "name")]


def get_user(name: str) -> Optional[dict]:
    raw = _row_get("users", ("name",), (name,), "json")
    return _decode_secret_json(raw) if raw else None


def upsert_user(user: dict) -> None:
    _row_upsert("users", ("name",), (user["name"],), "json", _encode_secret_json(user))


def delete_user(name: str) -> None:
    _row_delete("users", ("name",), (name,))


# ── Chat aliases (UI-added/overridden, merged over config `virtual_models`) ──────
# A value is either a model-id string (same model on every backend) or a per-backend
# dict {backend: model-id | {model, priority}} — exactly the config `virtual_models`
# shapes, so the merged result drops straight into the LLM router.

def list_chat_aliases() -> dict:
    return {r["alias"]: json.loads(r["value_json"])
            for r in _rows_all("chat_aliases", ("alias", "value_json"), "alias")}


def get_chat_alias(alias: str) -> Optional[object]:
    raw = _row_get("chat_aliases", ("alias",), (alias,), "value_json")
    return json.loads(raw) if raw else None


def upsert_chat_alias(alias: str, value) -> None:
    _row_upsert("chat_aliases", ("alias",), (alias,), "value_json", json.dumps(value))


def delete_chat_alias(alias: str) -> None:
    _row_delete("chat_aliases", ("alias",), (alias,))
