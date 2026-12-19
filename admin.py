"""Generation / management UI — a tabbed console mounted on the main app at /ui.

Plain server-rendered (no JS / no build / no extra deps). The nav shell (`TABS` +
`_page`) is the extension point. A small component layer (`_field` / `_btn` /
`_select`) keeps every form consistent — one label width, one input height, one
button size. POST bodies are parsed by hand (`parse_qs` / minimal multipart) to
avoid a `python-multipart` dependency.

Deferred (Phase 3 hardening): admin auth / multi-user, HTMX live validation.
"""
from __future__ import annotations

import asyncio
import base64
import io
import hashlib
import hmac
import html
import ipaddress
import json
import logging
import math
import os
import re
import socket
import struct
import contextvars
import time
from typing import Callable, Optional
from urllib.parse import parse_qs, quote, urlencode, urlsplit

import httpx
from fastapi import HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse, RedirectResponse, Response

import adapters
import arliai
import cloudtask
import hostapi
import jobs
import model_kinds
import nodeprofile
import power
import scheduler
import reasoning
import rpvolume
import services
import stats
import store

logger = logging.getLogger(__name__)


_MODEL_EXTS = (".safetensors", ".gguf", ".ckpt", ".pt", ".pth", ".bin", ".sft", ".onnx")
_LOADER_HINTS = ("loader", "checkpoint", "unet", "clip", "vae", "lora", "gguf", "controlnet")

# Daily views first, administration (Server, Users) last. The route stays /ui/statistic
# — only the label reads "Statistics".
TABS = [
    ("dashboard", "Dashboard"), ("backends", "Backends"),
    ("routing", "Input & Routing"), ("aliases", "Aliases"),
    ("reasoning", "Reasoning"),
    ("playground", "Playground"),
    ("jobs", "Jobs & Calls"),
    ("statistic", "Statistics"), ("server", "Server"), ("users", "Users"),
]
DEFAULT_TAB = "dashboard"

# Sub-tabs: a top-level tab can group child views, picked via `?sub=<key>` on the
# parent route (first child = default). General pattern — future tab groupings
# register here; the parent page dispatches on `sub` and passes
# _page(..., subnav=_subnav(parent, sub)) so the bar renders under the header.
SUBTABS = {"playground": [("chat", "Chat"), ("media", "Media"), ("voice", "Voice")],
           # Server: what applies live, what needs a restart, every secret the server
           # holds (master key, provider tokens, HF token) — one form per key — and the
           # gateway-wide model settings (the ONE LAN model source and the model-sync
           # catalog every managed host of every provider reads).
           "server": [("runtime", "Runtime"), ("restart", "Restart"), ("keys", "API Keys"),
                      ("models", "Models")],
           # Aliases = what used to be split over two tabs: the editor (Mapping) and the
           # live alias→route overview (Input & Routing → Chat/Media aliases). The
           # overview is the right column while no alias is picked.
           "aliases": [("chat", "Chat"), ("media", "Media")],
           "jobs": [("llm", "LLM Calls"), ("media", "Media Jobs"), ("voice", "Voice Calls")],
           "routing": [("input", "Input"), ("llm", "LLM models"),
                       ("image", "Image models"), ("loras", "LoRAs")]}


def _subnav(parent: str, active_sub: str, marks: Optional[dict] = None) -> str:
    """`marks` = {sub: raw HTML} appended to that sub-tab's label (a badge the operator
    must see from every sibling tab, e.g. Server → Restart's pending restart)."""
    subs = SUBTABS.get(parent) or []
    marks = marks or {}
    cur = ' class="on" aria-current="page"'
    links = "".join(f'<a{cur if k == active_sub else ""} '
                    f'href="/ui/{parent}?sub={k}">{_esc(lbl)}{marks.get(k, "")}</a>'
                    for k, lbl in subs)
    return f'<nav class="subnav">{links}</nav>'


# The bar renders OUTSIDE <main>, directly under the header (via _page(subnav=…)) —
# like the top tabs it never scrolls, and the body layout stays untouched.

# Request fields (the params that vary per generation) are NOT a fixed list — each
# alias defines its own by promoting Available fields to request fields in Mapping.
# The model stays a per-alias fixed choice (Pinned values), never a request field.


def _num(s: str):
    """Coerce a submitted string to int/float when it parses cleanly, else leave it
    a string (so free-text params like a sampler name survive untouched)."""
    s = s.strip()
    try:
        return int(s)
    except ValueError:
        try:
            return float(s)
        except ValueError:
            return s


# Injected main.py callables — ONE registry: the module-level defaults below ARE the
# catalog of bindable names; bind(**overrides) rebinds them by keyword (`foo=` sets
# `_foo`). No triple bookkeeping (signature + global stmt + assignments) to keep in sync.
_comfy_backends: Callable[[], list] = lambda: []
_gen_backends: Callable[[], list] = lambda: []      # every generation backend (ComfyUI, Meshy, Tripo)
_generation_models: Callable[[], list] = lambda: []   # healthy direct media catalog rows
_generation_candidate: Callable[[str], Optional[dict]] = lambda model: None
_gateway_info: Callable[[], dict] = lambda: {}
# LAN scan (Backends tab → Scan network): start one, read the snapshot. Bound by main.
_scan_start: Callable[[], bool] = lambda: False
_scan_status: Callable[[], dict] = lambda: {"running": False, "findings": [], "cidrs": [],
                                            "ports": [], "hosts_total": 0, "hosts_done": 0,
                                            "truncated": False, "error": None, "no_range": False}
_gen_speed_info: Callable[[], dict] = lambda: {"speed": {}, "quarantine": {}}
# Backend fault log of the last 24h (main.faults_info → faults.py): per-backend summary + bundles.
_faults_info: Callable[[], dict] = lambda: {"backends": [], "bundles": [], "total": 0,
                                            "persistent": False, "window_s": 86400}
_job_progress: Callable[[str], Optional[dict]] = lambda job_id: None   # live ws progress, None = none
_cancel_generation = None
_drain_backend = None
_cancel_drain = None
_restart_comfy = None
_runpod_probe = None
_runpod_object_info: Callable[[str], Optional[dict]] = lambda name: None
_set_backend_enabled = None
# Backend power control (main.power_*; power.py): the row's buttons (async (bid, action)
# → message; off | on | status | cancel), the form's key/pin block (bid → dict | None,
# no network), and its three actions (async keygen / scan → message, pin (bid, fp) →
# message). Every one of them is a POST.
_power_action: Callable = None
_power_setup: Callable[[str], Optional[dict]] = lambda bid: None
_power_keygen: Callable = None
_power_scan: Callable = None
_power_pin: Callable = None
_apply_backends: Callable[[], None] = lambda: None
_llm_backends: Callable[[], list] = lambda: []
# Price summary of a catalog id (main.price_info: per field [lo, hi] USD per 1M tokens +
# `unknown`), None when no enabled backend serves it.
_price_info: Callable[[str], Optional[dict]] = lambda model: None
# From-price of a media id (main.media_price_info → mediaprice.cheapest), None = no backend.
_media_price: Callable[..., Optional[dict]] = lambda model, aliases=None: None
_config_chat_aliases: Callable[[], dict] = lambda: {}
_apply_chat_aliases: Callable[[], None] = lambda: None
_playground_key: Callable[[str], Optional[str]] = lambda name: None
_routing_snapshot: Callable[[], dict] = lambda: {"aliases": [], "models": [], "conflicts": []}
_server_info: Callable[[], dict] = lambda: {"effective": {}, "runtime": {}}
_apply_server_settings: Callable[[], None] = lambda: None
_apply_users: Callable[[], None] = lambda: None
_resolve_admin: Callable = lambda key: None
_ui_locked: Callable[[], bool] = lambda: False
# Whether anyone can sign in (master key or an enabled admin user with a key).
_admin_credential_exists: Callable[[], bool] = lambda: True
# users-after-the-change → refusal code (see _USER_REFUSALS) or None.
_admin_change_refusal: Callable[[list], Optional[str]] = lambda users_after: None
# (admin name, is_master) → fingerprint of that admin's CURRENT credential, None = no
# longer an admin. Sessions carry it, so revoking the credential revokes them.
_admin_session_tag: Callable[[Optional[str], bool], Optional[str]] = lambda name, master: None
_dashboard_snapshot: Callable[[], dict] = lambda: {}
_apply_reasoning: Callable[[], None] = lambda: None
_llm_backend_names: Callable[[], list] = lambda: []
# (alias_or_model, backend) → real model id; None = alias not mapped on that backend.
_resolve_for_backend: Callable[[str, str], Optional[str]] = lambda m, b: m
# Live reasoning probe: (backend, model, adapter, param, requested, prompt) → result dict.
_probe_reasoning: Callable = None
# Voice reference library (gateway blobs + scp ship to the TTS backend host).
_voice_lib_save: Callable = None          # async (name, data, ref_text) → status dict
_voice_lib_delete: Callable = None        # (name) → None
_voice_lib_ship: Callable = None          # async (name) → (ok, msg)
_voice_ship_config: Callable[[], tuple] = lambda: ([], "")   # → (hosts, dir)
# main's ship-target rules (the ONE gate before ssh/scp) — checked on Save as well, so a
# bad target is refused where it is typed instead of at the next ship.
_parse_voice_target: Callable[[str], Optional[tuple]] = lambda t: (t, "")
_voice_dir_ok: Callable[[str], bool] = lambda d: True
_apply_hosts: Callable[[], None] = lambda: None           # refresh main's hosts_meta cache
# ComfyUI backend name → sorted installed LoRA filenames (discovery, verbatim).
_backend_loras: Callable[[], dict] = lambda: {}
_backend_vram_total: Callable[[str], Optional[int]] = lambda name: None
# LoRA trigger words (main.lora_*; spec 2026-10-02): the LoRAs tab's view (memory only,
# None = not available), the curate save (async (sha, words | None) → refusal, "" =
# saved) and the two refreshes (async → banner text). Information only — nothing here
# edits a prompt.
_lora_meta_view: Callable[[], Optional[dict]] = lambda: None
_lora_curate: Callable = None
_lora_refresh: Callable = None
_lora_refresh_all: Callable = None
# Managed hosts (main.host_*): the names the console shows, a host's view (the
# controller's view + options/api_key_set/managed/not_attachable; None = no such host)
# and the async console action (name, action, bid=None, paths=None) → message — always
# text, a refusal included. Save/delete answer the refusal ("" = done); the delete
# refusal alone decides whether the card offers Delete.
_host_names: Callable[[], list] = lambda: []
_host_view: Callable[[str], Optional[dict]] = lambda name: None
_host_action: Callable = None
# Volume views are cached; rendering must never make a provider request.
_volume_names: Callable[[], list] = lambda: []
_volume_view: Callable = lambda name: None
_save_volume: Callable = None
_delete_volume: Callable = None
_volume_sync_now: Callable = None
_volume_delete_unknown: Callable = None
_volume_field_refusal: Callable = lambda value: ""
_save_managed_host: Callable = None                 # (name, entry, new) → refusal
# (name, type, prev (name, type) of a rename | None) → the tunnel's local port of a
# backend on a managed host (main.assign_local_port; stable over saves and renames).
_assign_local_port: Callable = None
_delete_managed_host: Callable = None               # (name) → refusal
_managed_host_delete_refusal: Callable[[str], Optional[str]] = \
    lambda name: "managed hosts are not available"
# The new-host form's pre-filled name (main.suggest_host_name: the first free
# `<kind>-<n>` by the Save's own rules), the provider tokens as {kind: set?} (never a
# value) and their Save ((kind, token) → refusal, "" = saved; "" as the token removes it).
_suggest_host_name: Callable[[str], str] = lambda kind: ""
# provider kind → its CACHED spec list (main.provider_specs: what a controller last
# fetched, None = none) — the host form's "included (6 for l40 ×1)"; never a fetch
_provider_specs: Callable = lambda kind: None
_provider_tokens: Callable[[], dict] = lambda: {}
_save_provider_token: Callable = None
# [(name, view)] of hosts up for more than 24 h — in memory only (the Dashboard polls
# it every 4 s; main.host_view would read the store per alias).
_host_longrun: Callable[[], list] = lambda: []
# The default custom-node list (ops/thunder-nodes.default.txt) — what a NEW Thunder
# host's nodes textarea is pre-filled with.
_thunder_default_nodes: Callable[[], str] = lambda: ""
# The model-sync catalog setting: the current list, and a save that answers the
# validator's refusals ([] = saved).
_modelsync_catalog: Callable[[], list] = lambda: []
_save_modelsync_catalog: Callable = lambda cat, expect_hash=None: ["catalog store not available"]
# The editor's stale-form guard (R-3): the hash of a catalog (main.modelsync_catalog_hash
# — the editor renders the hash of the very list it shows), the refusal text a Save gets
# when the stored catalog changed since, and whether a Check & save still runs (it may
# write the catalog again — the refusal says so).
_modelsync_catalog_hash: Callable = lambda cat=None: ""
_catalog_stale: str = ("the catalog changed since this form was opened — your text is "
                       "kept below; merge and save again")
_source_checks_pending: Callable[[], bool] = lambda: False
# Model sources (main): the overview (async → dict: rows + the live parts, built in a
# worker thread and memoised), the card's per-path source kinds (BLOCKING — call it
# through asyncio.to_thread) and the three actions (async → banner text).
# remove_source cancels asyncio tasks: AWAIT it on the loop, never in a thread.
_model_sources: Callable = None
_model_source_kinds: Callable[[], dict] = lambda: {}
_check_source: Callable = None
_check_dir_source: Callable = None
_remove_source: Callable = None
# The LAN model source (main.modelsrc*): its view (hostctl.LanSource.view — no
# network), "Fetch host key" (async → message), "Confirm fingerprint" (async
# (fingerprint) → message) and "List now" (async → message; lists the share by ssh).
_modelsrc_view: Callable[[], Optional[dict]] = lambda: None
_modelsrc_scan: Callable = None
_modelsrc_pin: Callable = None
_modelsrc_list: Callable = None
# The LAN share's host (save → refusal text, "" = saved), the HF token (save →
# refusal, "" = saved; "" as the value removes it — the console never shows it, only
# whether one is set) and the `aihub-` snapshots no managed host owns (from the
# controllers' caches — no API call per render).
_save_modelsrc_host: Callable = None
_save_hf_token: Callable = None
_hf_token_set: Callable[[], bool] = lambda: False
_thunder_orphan_snapshots: Callable[[], list] = lambda: []


def bind(**overrides) -> None:
    """Inject main.py's callables: bind(foo=fn) sets the module global `_foo`. Every
    keyword must match a `_`-prefixed default defined above — a typo raises instead
    of silently binding into the void."""
    for name, value in overrides.items():
        g = f"_{name}"
        if g not in globals():
            raise KeyError(f"admin.bind: unknown callback '{name}'")
        globals()[g] = value


# ── Shell + components ──────────────────────────────────────────────────────────

def _esc(s) -> str:
    return html.escape(str(s if s is not None else ""))


def _nav(active: str) -> str:
    cur = ' class="on" aria-current="page"'
    links = "".join(f'<a{cur if k == active else ""} href="/ui/{k}">{_esc(label)}</a>'
                    for k, label in TABS)
    logout = ('<a class="btn secondary sm" href="/ui/logout">Logout</a>'
              if _ui_locked() else "")
    # The live-status chip sits in the header, OUTSIDE <main>: the morph never touches
    # it, and _LIVE_JS is the only writer (it stays hidden on a page that is not live).
    # Chip and Logout share one right-aligned box, so Logout stays at the right edge
    # whether the chip is shown or hidden.
    return (f'<header><span class="brand">AI-Hub</span><nav>{links}</nav>'
            f'<span class="hdr-right"><span id="gwlive" class="livechip" role="status" hidden></span>'
            f'{logout}</span></header>')


_CSS = """
/* The palette, in ONE place. Inline styles elsewhere still carry literal colours
   (moving all ~135 would collide with every other branch); new code uses these. */
:root{--bg:#0f1115;--bg-2:#12151b;--panel:#171a21;--row:#13161c;--input:#0c0e12;--hover:#1b1f27;--sel:#19222e;
--line:#242a33;--line-2:#313a46;--line-3:#272b33;--line-4:#2a313c;
--text:#d7dbe0;--text-hi:#dce4ec;--text-2:#cdd6e0;--dim:#9aa7b4;--dim-2:#8b97a4;
--muted:#7e8b99;--link:#6cb0ef;--accent:#3b82f6;--btn:#2563eb;--btn-hover:#1d4ed8;--focus:#60a5fa;
--ok:#5cb87f;--bad:#e06c6c;--warn:#d8b35a}
*{box-sizing:border-box;scrollbar-width:thin;scrollbar-color:#39414e transparent}
html,body{height:100%}
body{font:14px/1.6 system-ui,-apple-system,sans-serif;margin:0;background:var(--bg);color:var(--text);overflow:hidden;display:flex;flex-direction:column}
a{color:var(--link)}
::-webkit-scrollbar{width:11px;height:11px}
::-webkit-scrollbar-track{background:transparent}
::-webkit-scrollbar-thumb{background:#2d3440;border-radius:7px;border:2px solid var(--bg)}
::-webkit-scrollbar-thumb:hover{background:#3d4654}
::-webkit-scrollbar-corner{background:transparent}
header{display:flex;align-items:center;background:var(--panel);border-bottom:1px solid var(--line-3);padding:0 20px;flex:none}
.brand{white-space:nowrap;font-weight:700;padding:14px 16px 14px 0;color:#e7ebf0}
nav{display:flex;flex-wrap:wrap}
nav a{color:var(--dim);padding:14px 14px;text-decoration:none;border-bottom:2px solid transparent;font-size:13px}
nav a:hover{color:var(--text-hi);background:var(--hover)}
.subnav{display:flex;flex-wrap:wrap;gap:2px;padding:0 20px;background:var(--bg-2);border-bottom:1px solid var(--line-3);flex:none}
.subnav a{color:var(--dim);padding:8px 12px;text-decoration:none;border-bottom:2px solid transparent;font-size:13px}
.subnav a:hover{color:var(--text-hi);background:var(--hover)}
.subnav a.on{color:#fff;border-bottom-color:var(--accent)}
nav a.on{color:#fff;border-bottom-color:var(--accent)}
/* Live-update status (_LIVE_JS drives it): hidden on a static page. */
.hdr-right{margin-left:auto;display:flex;align-items:center;gap:12px;padding-left:12px}
.livechip{font-size:11px;padding:2px 9px;border-radius:10px;white-space:nowrap;background:#16361f;color:var(--ok)}
.livechip.stale{background:#3a2f12;color:var(--warn)}
.livechip.offline{background:#3a1b1b;color:var(--bad)}
main{flex:1;min-height:0;overflow-y:auto;padding:18px 26px}
h2{font-size:12px;font-weight:700;text-transform:uppercase;letter-spacing:.06em;color:var(--muted);margin:28px 0 12px;padding-bottom:7px;border-bottom:1px solid var(--line)}
h2:first-child{margin-top:4px}
p.hint{color:var(--dim);margin:0 0 14px;max-width:62ch;line-height:1.5}
/* A form row is a 2-column GRID: label | control, and the hint (_field(hint=…)) under
   the control in the control's column — never beside it. It was a flex row whose hint
   (basis 100 % but capped by a max-width) still fitted on the control's line in a pane
   wider than ~770 px, and the control (basis 0) shrank to a sliver beside it. */
.field{display:grid;grid-template-columns:var(--flab,140px) minmax(0,1fr);column-gap:14px;row-gap:3px;align-items:center;margin:10px 0}
.field>label{grid-column:1;text-align:left;color:var(--dim);font-size:13px;line-height:1.4}
.field:has(textarea)>label{align-self:start;padding-top:8px}
.field>.control{grid-column:2;min-width:0;max-width:none;display:flex;flex-wrap:wrap;gap:8px;align-items:center}
/* An input next to buttons (API key: Generate, Copy) keeps a usable width — the buttons
   wrap under it instead of squeezing it to a sliver (it measured 82 px at 1000 px). */
.field>.control>input:not([type=checkbox]):not([type=radio]),.field>.control>select{flex:1 1 220px;min-width:0}
.field>.control.wide{max-width:none}
.field>.fhint{grid-column:2;min-width:0;color:var(--muted);font-size:12px;line-height:1.5;overflow-wrap:anywhere}
.control.short input,.control.short select{max-width:150px}
input,select,textarea{width:100%;background:var(--input);color:var(--text-hi);border:1px solid var(--line-2);border-radius:7px;padding:0 10px;height:36px;font:inherit;outline:none}
input:focus,select:focus,textarea:focus{border-color:var(--accent)}
.pg-model{position:relative;width:100%}
.pg-model input{padding-right:30px}
.pg-model::after{content:"▾";position:absolute;right:11px;top:6px;pointer-events:none;color:var(--dim)}
.pg-model-list{position:absolute;top:100%;left:0;right:0;z-index:20;max-height:min(320px,40vh);overflow:auto;background:var(--panel);border:1px solid var(--line-2);border-radius:7px;box-shadow:0 8px 20px #0005}
.pg-model-list [role=option]{padding:6px 10px;cursor:pointer;overflow-wrap:anywhere}
.pg-model-list [role=option]:hover,.pg-model-list [aria-selected=true]{background:var(--sel);color:var(--text-hi)}
.pg-model-group,.pg-model-empty{padding:6px 10px;color:var(--dim);font-size:12px}
.pg-hist{margin-top:4px}
.pg-hist-thumb{display:inline-block;margin-top:6px}
.pg-hist-thumb[hidden]{display:none}
.pg-hist-thumb img{display:block;max-width:160px;max-height:120px;border:1px solid var(--line-2);border-radius:6px;background:var(--input)}
/* Media Playground image slot = one CARD: its name as the heading, the picture that will
   be sent, then every way to change it. A label beside a tall stack of upload, picker,
   "kept" and thumbnail read as belonging to the neighbouring slot. */
.pg-card{border:1px solid var(--line-2);border-radius:10px;padding:10px 12px;margin:12px 0;background:var(--row)}
.pg-card-h{display:flex;align-items:center;gap:8px;margin:0 0 8px}
.pg-card-t{margin:0;font-size:13px;font-weight:600;color:var(--text-hi);flex:1;min-width:0;overflow-wrap:anywhere}
.pg-card-h .badge{margin-left:0}
.pg-card-prevbox{position:relative;display:inline-block;max-width:100%;line-height:0}
.pg-card-prev{display:block;max-width:100%;max-height:360px;border-radius:6px;border:1px solid var(--line-2);background:var(--input)}
.pg-card-prev[hidden]{display:none}
.pg-card-acts{display:flex;flex-wrap:wrap;gap:8px;align-items:center;margin-top:8px}
.pg-card-acts .pg-hist{flex:1 1 240px;margin:0;width:auto}
.pg-up input{display:none}
.pg-card .pg-hist-thumb{display:none!important}
.pg-card-src{font-size:12px;margin-top:4px;overflow-wrap:anywhere}
.pg-price{font-size:13px;color:var(--warn);white-space:nowrap}.pg-price.muted{color:var(--muted)}
.pg-mask-cv{position:absolute;left:0;top:0;width:100%;height:100%;opacity:.45;cursor:crosshair;touch-action:none;border-radius:6px}
.pg-mask-cv[hidden],.pg-mask-tools[hidden]{display:none}
.pg-mask-tools{display:flex;flex-wrap:wrap;gap:8px;align-items:center;margin-top:8px}
.pg-mask-tools input[type=range]{width:120px;height:auto;padding:0;vertical-align:middle}
.pg-mask-tools .btn[aria-pressed=true]{background:var(--btn)}textarea{field-sizing:content;max-height:60vh;height:auto;min-height:60px;padding:8px 10px;font-family:ui-monospace,monospace;font-size:12px;line-height:1.5}
input[type=file]{padding:7px 10px;height:auto}
input[type=checkbox]{width:auto;height:auto;margin:0 6px 0 0;vertical-align:middle;accent-color:var(--btn)}
/* Keyboard focus must be visible — the inputs above set outline:none for the mouse. */
a:focus-visible,.btn:focus-visible,.btab:focus-visible,button:focus-visible,summary:focus-visible,
table.sortable th:focus-visible{outline:2px solid var(--focus);outline-offset:2px}
input:focus-visible,select:focus-visible,textarea:focus-visible{border-color:var(--focus);box-shadow:0 0 0 2px rgba(96,165,250,.45)}
input[type=checkbox]:focus-visible{outline:2px solid var(--focus);outline-offset:1px}
.ckbox{display:inline-flex;align-items:center;margin-right:18px;color:#cdd5de;font-size:13px;cursor:pointer;white-space:nowrap}
.ckbox code{margin:0}
.btn[disabled]{opacity:.55;cursor:not-allowed}
.btn{height:36px;padding:0 18px;background:var(--btn);color:#fff;border:0;border-radius:7px;font:inherit;font-weight:500;cursor:pointer;display:inline-flex;align-items:center;justify-content:center;text-decoration:none;white-space:nowrap}
.btn:hover{background:var(--btn-hover)}
.btn.secondary{background:var(--line-4)}.btn.secondary:hover{background:#343c49}
.btn.danger{background:#b4433f}.btn.danger:hover{background:#9e3a36}
.btn.sm{height:28px;padding:0 11px;font-size:12px;border-radius:6px}
.btn.icon{padding:0;width:32px;min-width:32px;font-size:15px}
.btn.sm.icon{width:28px;min-width:28px;font-size:14px}
.actions{display:flex;gap:10px;margin-top:18px;padding-left:0}
table{border-collapse:collapse;width:100%;margin:6px 0;font-size:13px}
th,td{border-bottom:1px solid var(--line);padding:8px 10px;text-align:left;vertical-align:middle;overflow-wrap:anywhere}
th{color:var(--muted);font-weight:600;font-size:11px;text-transform:uppercase;letter-spacing:.04em;border-bottom-color:var(--line-2)}
td .btn{margin-right:4px}
td input,td select{height:30px}
.muted{color:var(--muted)}.ok{color:var(--ok)}.bad{color:var(--bad)}.warn{color:var(--warn)}
code{background:var(--hover);padding:2px 6px;border-radius:4px;font-size:12px}
.stub{color:var(--muted);border:1px dashed var(--line-2);border-radius:8px;padding:22px;margin-top:8px;line-height:1.8}
/* The boxed look of a picker/filter/download card (was the _BOX_STYLE inline string). */
.box{padding:7px 10px;background:var(--input);border:1px solid var(--line);border-radius:8px;color:var(--text-2)}
img.result,video.result{max-width:512px;border:1px solid var(--line-2);border-radius:8px;margin:8px 0}
audio.result{width:512px;max-width:100%;margin:8px 0}
.txtres{margin:10px 0;max-width:720px}
.txtres-h{margin-bottom:4px}
pre.txtres-body{white-space:pre-wrap;word-break:break-word;background:var(--input);border:1px solid var(--line);border-radius:8px;padding:10px 12px;margin:0;max-height:50vh;overflow:auto;font:13px/1.5 system-ui,sans-serif;color:var(--text-hi);user-select:text}
pre.err{white-space:pre-wrap;word-break:break-word;background:#1a1113;border:1px solid #5a2a2a;color:#f0b6b6;border-radius:8px;padding:12px 14px;margin:8px 0;max-height:340px;overflow:auto;font:12px/1.5 ui-monospace,monospace;user-select:text}
.cols{display:flex;gap:0;align-items:stretch;height:100%}
.col{flex:1;min-width:0;container-type:inline-size}
.cols>.col{flex:1 1 0;min-width:0;height:100%;overflow-y:auto;padding:0 16px 18px 0}
.cols>.col+.col{border-left:1px solid var(--line-4);margin-left:22px;padding-left:22px}
/* Mapping image editor: give the editor (col 2) more room for the request-fields
   table, taken from the Available fields column (col 3). */
.cols.map3>.col:nth-child(2){flex:1.9 1 0}
.cols.map3>.col:nth-child(3){flex:0.84 1 0}
.bar{display:flex;align-items:center;justify-content:space-between;gap:14px;margin:0 0 8px;padding:8px 0 8px;position:sticky;top:0;z-index:10;background:var(--bg)}
.bar h2{margin:0;border:0;padding:0}
td.acts{white-space:nowrap;text-align:right;width:1%}
td.acts .btn{margin:0 0 0 6px}
tr.sel td{background:var(--sel)}
tr.brow{position:relative;cursor:pointer}
tr.brow:hover td{background:var(--hover)}
tr.brow.sel td{background:var(--sel)}
a.rowlink{color:var(--text-hi);font-weight:600;text-decoration:none}
a.rowlink::after{content:"";position:absolute;inset:0}
a.fdots{position:relative;z-index:1;color:inherit;text-decoration:none}
/* A facet in the backends table: its name on a sign FILLED in its state colour
   (facet_state/host_state decide the colour; dark text on the three bright fills). */
.ffacet{display:inline-block;white-space:nowrap;margin:2px 5px 2px 0;padding:2px 9px;border-radius:6px;font-size:13px;font-weight:600;line-height:1.4}
.ffacet.ok{background:var(--ok);color:#0b1a10}.ffacet.bad{background:var(--bad);color:#1f0b0b}
.ffacet.warn{background:var(--warn);color:#1f1806}.ffacet.off{background:#3a414b;color:var(--text)}
/* The list tables (backends, chat + media aliases): a row is selected by a click
   anywhere on it (a.rowlink), searched by the #sf input above, sorted by its head. */
.tfilter{width:100%;box-sizing:border-box;margin:0 0 8px}
/* Alias tables: the name and the task show whole (a very long name is cut at 240px);
   the long columns (targets, backends, mapping) share what is left, cut with an
   ellipsis (full text in the title) — the max-width:0 trick keeps them from widening
   the table. In a narrow list column (the media editor's three columns) they go. */
table.ltable td.nm{white-space:nowrap;max-width:240px;overflow:hidden;text-overflow:ellipsis}
table.ltable td.ell{max-width:0;width:45%;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
table.ltable .nw{white-space:nowrap}
/* an address breaks only after a dot (<wbr>), never inside a number */
table.btable td.addr{overflow-wrap:normal}
/* a name breaks at its hyphens, never inside a word (the address gives way first) */
table.btable td:first-child{overflow-wrap:normal;word-break:normal}
/* an alias editor's head (Save … Copy, Delete) wraps instead of clipping its last buttons */
.formbar.wrap{flex-wrap:wrap}
@container (max-width:420px){table.ltable .opt{display:none}}
.fdot{margin-right:3px}.fdot.ok{color:var(--ok)}.fdot.bad{color:var(--bad)}
.fdot.off{color:var(--muted)}.fdot.warn{color:var(--warn)}
.item{display:flex;align-items:center;justify-content:space-between;gap:10px;padding:9px 4px;border-bottom:1px solid var(--line)}
.item.sel{background:var(--sel)}
.item-main{min-width:0}
.item-title{font-weight:600;font-size:13px}
.item-sub{color:var(--muted);font-size:12px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.item-acts{white-space:nowrap;flex:none}
.item-acts .btn{margin:0 0 0 6px}
/* backend power control: the line under a backend row (state, message, buttons) */
.pwr{display:flex;flex-wrap:wrap;align-items:center;gap:6px 10px;margin-top:4px;font-size:12px;color:var(--dim)}
.pwr .btn{margin:0}
.pwrsafe{background:#16361f;color:var(--ok);font-weight:700;font-size:13px;padding:3px 10px;border-radius:6px}
.pwrhung{background:#3a1b1b;color:var(--bad);font-weight:700;font-size:13px;padding:3px 10px;border-radius:6px}
details.optblock pre.tlog,.bpane pre.tlog{white-space:pre-wrap;word-break:break-all;background:var(--input);border:1px solid var(--line);border-radius:8px;padding:8px 10px;margin:6px 0;font:12px/1.45 ui-monospace,monospace}
details.optblock .tacts{display:flex;flex-wrap:wrap;gap:6px;margin:8px 0 4px}
.badge{font-size:11px;font-weight:500;padding:1px 7px;border-radius:10px;margin-left:7px;white-space:nowrap}
.badge.ok{background:#16361f;color:var(--ok)}.badge.bad{background:#3a1b1b;color:var(--bad)}.badge.muted{background:#23262d;color:var(--dim-2)}
.badge.warn{background:#3a2f12;color:var(--warn)}
.badge.llm{background:#13303a;color:#5fb8c8}.badge.img{background:#2a1d3a;color:#bb8ce6}
tr.grp td{background:var(--row);font-weight:600}
.grouphdr{font-size:11px;text-transform:uppercase;letter-spacing:.6px;color:var(--dim-2);font-weight:600;margin:16px 0 6px;padding-bottom:4px;border-bottom:1px solid var(--line)}
.grouphdr:first-child{margin-top:4px}
.formbar{display:flex;gap:8px;align-items:center;margin:0 0 14px;padding:8px 0 12px;border-bottom:1px solid var(--line);position:sticky;top:0;z-index:10;background:var(--bg)}
.formbar h2{margin:0;border:0;padding:0;flex:1}
.avail tr td:last-child{text-align:right;white-space:nowrap}
.avail .node{color:var(--dim)}.avail .node code{background:#13202f}
table.pins td:nth-child(2){width:62%}
table.pins td:last-child{width:1%;white-space:nowrap;text-align:right}
table.pins.vram td:nth-child(2){width:auto}
table.pins.vram td,table.pins.vram th{white-space:nowrap}
table.pins.vram td:first-child{width:100%}
table.reqf tr[draggable]{cursor:grab}
table.reqf tr.dragging{opacity:.45}
table.reqf tr[draggable]:hover{background:#13202f}
table.reqf th:nth-child(3),table.reqf td:nth-child(3){width:72px}   /* node — just an id */
table.reqf th:nth-child(4),table.reqf td:nth-child(4){width:120px}  /* field */
.grip{color:var(--muted);cursor:grab;user-select:none;margin-right:4px}
/* Keyboard alternative to dragging a request-field row (_reorder_js). */
button.mv{background:none;border:1px solid var(--line-2);border-radius:4px;color:var(--dim);width:20px;height:20px;padding:0;margin:0 2px 0 0;font-size:11px;line-height:1;cursor:pointer;vertical-align:middle}
button.mv:hover{color:var(--text-hi);border-color:var(--accent)}
.tag{font-size:10px;background:#1d3a52;color:#9fd0ff;border-radius:3px;padding:1px 5px;margin-left:4px;vertical-align:middle}
.chatout{white-space:pre-wrap;word-break:break-word;background:var(--input);border:1px solid var(--line);border-radius:8px;padding:12px 14px;user-select:text;font-size:13px}
.ok-banner{background:#16361f;color:var(--ok);border:1px solid #1f5232;border-radius:8px;padding:8px 12px;margin:8px 0}
.ok-banner.fade{animation:okfade 2.2s ease forwards}
@keyframes okfade{0%,65%{opacity:1}100%{opacity:0;visibility:hidden}}
/* Save confirmation that lives INSIDE the sticky form bar: a banner stacked above the
   form would push the whole editor down by its height, so the restored scroll position
   lands on shifted content — the very jump the scroll restore exists to prevent. */
.ok-chip{color:var(--ok);font-size:12px;white-space:nowrap}
.acctbl{max-height:360px;overflow-y:auto;border:1px solid var(--line);border-radius:8px}
.acctbl table{margin:0}
.acctbl td:first-child,.acctbl th:first-child{width:1%;text-align:center}
.acctbl thead th{position:sticky;top:0;background:var(--row);z-index:1}
.cards{display:flex;gap:14px;flex-wrap:wrap;margin:10px 0 6px}
.card{background:var(--row);border:1px solid var(--line);border-radius:10px;padding:12px 18px;min-width:130px}
.card .cnum{font-size:22px;font-weight:600;color:#e8edf2}
.card .cnum.bad{color:var(--bad)}
.card .clbl{font-size:12px;color:var(--dim-2);margin-top:2px}
table.recent{font-size:12px}
table.sortable th{cursor:pointer;user-select:none}
table.sortable th:hover{color:#dfe6ee}
table.sortable th .sind{margin-left:4px;color:#5fb8c8;font-size:10px}
.pager{display:flex;gap:10px;align-items:center;margin:10px 0}
/* Backend form tabs: one form, four panes, only display switched (_TABS_JS). */
.btabs{display:flex;flex-wrap:wrap;gap:2px;margin:0 0 12px;border-bottom:1px solid var(--line)}
.btab{background:none;border:0;border-bottom:2px solid transparent;border-radius:0;color:var(--dim);font:inherit;font-size:13px;height:auto;padding:7px 12px;width:auto;cursor:pointer}
.btabs select.addsel{width:auto;flex:none;height:28px;margin:0 0 4px 8px;align-self:center;font-size:12px}
.btab:hover{color:var(--text-hi);background:var(--hover)}
.btab.on{color:#fff;border-bottom-color:var(--accent)}
details.optblock{border:1px solid var(--line);border-radius:8px;padding:6px 10px;margin:0 0 12px}
details.optblock>summary{cursor:pointer;user-select:none;font-size:12px;color:var(--dim-2);padding:2px 0}
details.optblock>summary:hover{color:var(--text-2)}
details.optblock[open]>summary{margin-bottom:8px;border-bottom:1px solid #1c2129;padding-bottom:6px}
.alias-guide{margin:0 0 12px}
.alias-guide details.optblock{margin:0 0 6px}
pre.guide-pre{white-space:pre-wrap;word-break:break-word;background:var(--input);border:1px solid var(--line);border-radius:8px;padding:8px 10px;margin:6px 0;max-height:320px;overflow:auto;font:12px/1.5 ui-monospace,monospace}
/* Managed hosts: the Backends-tab lifecycle card and the backend form's service block */
fieldset.tblock{border:1px solid var(--line);border-radius:8px;padding:6px 10px;margin:14px 0 12px}
fieldset.tblock>legend{font-size:11px;text-transform:uppercase;letter-spacing:.6px;color:var(--dim-2);font-weight:600;padding:0 4px}
.tcard{background:var(--row);border:1px solid var(--line);border-radius:10px;padding:10px 14px;margin:8px 0 12px}
/* The open backend's tabs (_backend_detail). Every pane starts with ONE header line
   (_pane_head): title left, the tab's Save in the top-right corner, sticky inside the
   scrolling detail column (the backend's name bar above it scrolls away). A second form
   in a pane (managed host settings, a RunPod volume) heads its section with .sechead —
   its button right-aligned, not sticky. A facet's / the power control's live state is
   ONE strip under the header (.fstrip): state + facts left, small actions right. */
.formbar.dhead{position:static}
.bpane{--flab:150px}
.bpane .field>.control{max-width:none}
.bpane .field>.control>input[type=number]{max-width:280px}
.bpane .ckbox{white-space:normal}
.bpane p.hint{max-width:none}
.phead{display:flex;align-items:center;gap:10px;position:sticky;top:0;z-index:9;background:var(--bg);margin:0 0 12px;padding:6px 0 8px;border-bottom:1px solid var(--line)}
.phead h3{flex:1;min-width:0;margin:0;font-size:15px;color:var(--text-hi);overflow-wrap:anywhere}
.phead .btn{flex:none}
.sechead{display:flex;align-items:center;gap:10px;margin:22px 0 10px;padding:0 0 6px;border-bottom:1px solid var(--line)}
.sechead h3{flex:1;min-width:0;margin:0;font-size:11px;text-transform:uppercase;letter-spacing:.6px;color:var(--dim-2);font-weight:600}
.sechead .btn{flex:none}
.fstrip{display:flex;flex-wrap:wrap;align-items:flex-start;justify-content:space-between;gap:8px 16px;background:var(--row);border:1px solid var(--line);border-radius:8px;padding:8px 12px;margin:0 0 14px}
.fstrip .fs-main{flex:1 1 240px;min-width:0;display:flex;flex-direction:column;gap:5px}
.fstrip .fs-state{display:flex;flex-wrap:wrap;align-items:center;gap:6px 10px;font-size:13px}
.fstrip .badge{margin-left:0}
.fstrip .fsides{display:flex;flex-wrap:wrap;gap:6px}
.fstrip .fs-facts{color:var(--dim);font-size:12px;overflow-wrap:anywhere}
.fstrip .fs-acts{display:flex;flex-wrap:wrap;gap:6px;justify-content:flex-end;flex:0 1 auto;margin-left:auto}
.fstrip .fs-acts .btn{margin:0}
.pane-note{color:var(--muted);font-size:12px;line-height:1.5;margin:18px 0 0}
.codebox{display:flex;gap:8px;align-items:flex-start;margin:4px 0 10px}
.codebox pre.tlog{flex:1;min-width:0;margin:0}
.codebox .btn{flex:none;margin-top:3px}
.pinrow{display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:6px 12px;margin:10px 0}
.pinrow p{margin:0}
.pinrow .tacts{display:flex;flex-wrap:wrap;gap:6px;margin-left:auto}
table.ftbl td:nth-child(2),table.ftbl td:nth-child(3){white-space:nowrap}
table.ftbl td:last-child{width:1%;white-space:nowrap;text-align:right}
.tcard .tfacts{color:var(--dim);font-size:13px;margin:4px 0}
.tcard .tacts{display:flex;flex-wrap:wrap;gap:6px;margin:8px 0 4px}
.tcard .tsync{margin:8px 0;font-size:13px}
.tcard .tsync details{margin:6px 0}
.tcard pre.tlog{white-space:pre-wrap;word-break:break-word;background:var(--input);border:1px solid var(--line);border-radius:8px;padding:8px 10px;margin:6px 0;max-height:320px;overflow:auto;font:12px/1.45 ui-monospace,monospace}
/* Server → Models → Model sources: a fill-in worklist (URL inputs per row) */
.msrc form.msrc-act{display:flex;flex-wrap:wrap;gap:4px;align-items:center;margin:2px 0}
.msrc form.msrc-act input[type=text]{min-width:180px;flex:1}
.msrc code.msrc-url{word-break:break-all}
.msrc .msrc-note{color:var(--dim);font-size:12px}
/* Phone / narrow window. Desktop keeps <main> as the scroll container (the fixed
   header + subnav never scroll, see _SCROLL_JS); below 800 px the whole PAGE scrolls
   instead, the master-detail columns stack, a field's label sits above its control,
   and a wide table scrolls sideways inside itself instead of widening the page. */
.m-only{display:none}
@media (max-width:800px){
.m-only{display:inline-flex;align-items:center;min-height:40px;padding:0 12px;margin:4px 0;border:1px solid var(--line-2);border-radius:7px;text-decoration:none}
html,body{height:auto}
body{overflow:visible;display:block}
header{flex-wrap:wrap;padding:0 12px}
.brand{padding:10px 12px 10px 0}
nav a{padding:10px 9px}
.subnav{padding:0 12px}
.subnav a{padding:8px 9px}
main{overflow:visible;padding:12px 16px}
.cols{display:block;height:auto}
.cols>.col{height:auto;overflow:visible;padding:0}
.cols>.col+.col{border-left:0;margin-left:0;padding-left:0;border-top:1px solid var(--line-4);margin-top:16px;padding-top:12px}
.field{grid-template-columns:minmax(0,1fr);row-gap:4px}
.field>label,.field>.control,.field>.fhint{grid-column:1}
.field:has(textarea)>label{padding-top:0}
.field>.control{max-width:none;flex-wrap:wrap}
.control.short input,.control.short select{max-width:none}
table{display:block;overflow-x:auto;max-width:100%}
th,td{overflow-wrap:break-word}
img.result,video.result,audio.result{max-width:100%}
.bar,.formbar{flex-wrap:wrap}
.cards{gap:8px}.card{min-width:0;flex:1 1 40%;padding:10px 12px}
}
/* A narrow COLUMN on a wide screen (the Server tab's halves, an editor beside a list)
   puts the label ABOVE the control too, so the control gets the whole column instead of
   what is left beside a 140 px label. */
@container (max-width:560px){
.field{grid-template-columns:minmax(0,1fr);row-gap:4px}
.field>label,.field>.control,.field>.fhint{grid-column:1}
.field:has(textarea)>label{padding-top:0}
.field>.control{max-width:none}
}
"""


# Preserve each scrolling pane's position across the 303-redirect reloads that every
# inline edit action triggers — otherwise the column jumps back to the top on each
# change. Stored in sessionStorage (survives the reload, not a fresh visit) under ONE
# KEY PER PANE, because the panes differ in what makes a position stale:
#   · the master list (first `.col`) is the SAME list under every `?edit=…` → keyed on
#     the path alone, so picking another entry leaves the list where it was;
#   · every other pane is the selection's detail → keyed on the query too, so alias A's
#     editor position never lands on alias B's editor.
# `saved=1` is stripped from that query: it is a transient banner flag the Save redirect
# appends, and keying on it made every Save read as a fresh URL — the whole point of
# Save being the ONE action that must not move the pane you were working in.
# `<main>` is tracked as a pane too, and stays tracked under the live morph. It is the
# page's scroll container, not the window: `body{overflow:hidden}` + `main{overflow-y:
# auto}` mean `<main>.scrollTop` IS the page scroll. What this block preserves is that
# position across REAL navigation — F5, a nav link back to a long list (Media Jobs, LLM
# Calls, the LoRA list), a form POST's 303 — none of which the morph covers. It does
# NOT exist for the live update any more: the morph patches `<main>`'s children and
# never replaces the container, so the position is simply never lost there and the
# restore, which runs once at load, is inert from the first tick onward. The browser's
# own scroll restoration is no substitute: it applies to history navigation (Back /
# Forward), not to F5 or to re-clicking the same nav link.
# Below 800 px (the phone layout in _CSS) the PAGE scrolls instead of <main>, so the
# document's scrolling element is tracked as a pane too — on desktop it never moves.
# Saving listens ONCE on document in the capture phase (scroll does not bubble, but it
# is captured): a `.col` the morph brings in after load is covered without re-binding,
# where a per-element listener bound at load silently missed it.
_SCROLL_JS = ("<script>(function(){"
              "var q=location.search.replace(/([?&])saved=[^&]*&?/,'$1').replace(/[?&]$/,'');"
              "var b='scr:'+location.pathname;"
              "function t(){var o=[],m=document.querySelector('main'),se=document.scrollingElement;"
              "if(m)o.push([m,b+q+'|main']);"
              "if(se)o.push([se,b+q+'|doc']);"
              "[].slice.call(document.querySelectorAll('.col')).forEach(function(e,j){"
              "o.push([e,j===0?b+'|master':b+q+'|c'+j]);});return o;}"
              "try{t().forEach(function(p){var v=sessionStorage.getItem(p[1]);"
              "if(v!=null)p[0].scrollTop=+v;});}catch(e){}"
              "var d=false;function save(){if(d)return;d=true;requestAnimationFrame(function(){d=false;"
              "try{t().forEach(function(p){sessionStorage.setItem(p[1],p[0].scrollTop);});}catch(e){}});}"
              "document.addEventListener('scroll',save,true);"
              "window.addEventListener('beforeunload',save);"
              "})();</script>")


# Click-a-header to sort any `table.sortable` (numeric-aware: a cell's `data-sv` raw
# value wins; else its text is read as a number, understanding the units the console
# prints — `102 ms`, `1.2 s`, `3.5 min`, `5m`, `2h`, `$0.0012` — else it sorts
# lexically; a number sorts before a non-number such as `—`). Before the units, "1.2 s,
# 10.1 s, 102 ms" was a TEXT sort. Cells whose text is not the quantity itself carry
# `data-sv`: the time stamp (the year is shown only when it differs), `tok i/o` (in+out)
# and a running job's `12.0 s / ~40 s`. The choice persists per table in
# sessionStorage and is re-applied on load — so it survives the dashboard's 4s
# auto-refresh. A gwLiveHooks entry re-applies it after every live morph too:
# the server renders rows in insertion order and the morph re-imposes that order
# on the live DOM, so without the hook a clicked sort is undone on every tick.
# The hook re-reads sessionStorage rather than closing over the state — that
# store is the source of truth and stays it. For the same reason no call site
# captures the storage KEY STRING: the morph reuses an unkeyed table node for a
# different logical table when a dashboard panel appears or disappears, which
# rewrites its data-sk while the header cells keep their old handlers. Every
# read and write therefore derives 'sort:'+key(tbl,i) at the moment it acts, so a
# data-sk table's writer and reader always agree on the node's LIVE data-sk.
# That guarantee stops at data-sk: the `i` fallback (path+index) IS captured —
# wire()'s click handler closes over the load-time index while the post-morph hook
# passes a freshly recomputed one — so a table without data-sk that changes position
# can read under one key and write under another. Latent only: every current
# `table.sortable` carries a data-sk, which is why the fallback is a fallback.
# Tables with `data-sk` get a stable key; others key off path+index.
# The hook also calls `wire()` on every sortable table, not just `applySort()`: a
# table the morph INSERTS mid-session (a dashboard panel appearing) never went
# through the load-time loop and would show a restored sort while silently ignoring
# clicks until the next real reload — a regression the morph introduces, since before
# it every refresh was a reload that re-bound everything. `wire()` is additive and
# marks the node with the JS property `__gwWired` (a property, not an attribute:
# syncAttrs would otherwise strip or re-add it on every tick, and it must vanish with
# the node). That marker only short-circuits the BINDING; the hook still re-applies
# the sort to already-wired tables, which is the whole point — the reconciler puts
# the server's insertion order back on every morph.
# Grouped tables (a `tr.grp` header row followed by its member rows — the routing
# views) sort as BLOCKS, so a group never gets torn apart: the group row supplies the
# key for column 0 (it is the alias name), later columns key off the first member row.
_SORT_JS = ("<script>(function(){"
            "function num(td){var v=td.getAttribute('data-sv');"
            "if(v!==null&&v!==''&&!isNaN(+v))return +v;"
            "var t=(td.textContent||'').trim().replace(/[$,<~\\s]/g,'');"
            "var m=/^(-?\\d+(?:\\.\\d+)?)(ms|s|min|m|h|d)?$/.exec(t);if(!m)return null;"
            "var f={ms:1,s:1e3,min:6e4,m:6e4,h:36e5,d:864e5};"
            "return parseFloat(m[1])*(m[2]?f[m[2]]:1);}"
            "function ind(th,a){var s=th.querySelector('.sind');"
            "if(!s){s=document.createElement('span');s.className='sind';th.appendChild(s);}"
            "s.textContent=a||'';}"
            "function blocks(tbl,hdr){var out=[],cur=null;"
            "[].slice.call(tbl.rows).forEach(function(r){if(r===hdr||r.querySelector('th'))return;"
            "if(/(^|\\s)grp(\\s|$)/.test(r.className)){cur={rows:[r],grp:r};out.push(cur);}"
            "else if(cur){cur.rows.push(r);}else{out.push({rows:[r],grp:null});}});return out;}"
            "function cellOf(b,idx){if(b.grp&&idx===0)return b.grp.cells[0];"
            "for(var i=0;i<b.rows.length;i++){var r=b.rows[i];"
            "if(r!==b.grp&&r.cells[idx])return r.cells[idx];}"
            "return b.grp?b.grp.cells[0]:null;}"
            "function sortIt(tbl,idx,dir){var hdr=tbl.rows[0];var bs=blocks(tbl,hdr);"
            "bs.sort(function(a,b){var x=cellOf(a,idx),y=cellOf(b,idx);if(!x||!y)return 0;"
            "var nx=num(x),ny=num(y),r;if(nx!==null&&ny!==null)r=nx-ny;"
            "else if(nx!==null||ny!==null)r=nx!==null?-1:1;"
            "else r=(x.textContent||'').trim().toLowerCase().localeCompare((y.textContent||'').trim().toLowerCase());"
            "return dir<0?-r:r;});"
            "var tb=tbl.tBodies[0]||tbl;"
            "bs.forEach(function(b){b.rows.forEach(function(r){tb.appendChild(r);});});"
            "var hs=hdr.cells;for(var i=0;i<hs.length;i++)ind(hs[i],i===idx?(dir<0?'\\u25bc':'\\u25b2'):'');}"
            "function key(tbl,i){return tbl.getAttribute('data-sk')||(location.pathname+'#'+i);}"
            "function applySort(tbl,i){var hdr=tbl.rows[0];if(!hdr)return;var s={};"
            "try{s=JSON.parse(sessionStorage.getItem('sort:'+key(tbl,i))||'{}');}catch(e){}"
            "if(s.idx!=null)sortIt(tbl,s.idx,s.dir||1);}"
            "function wire(tbl,i){var hdr=tbl.rows[0];if(!hdr)return;"
            "if(tbl.__gwWired)return;tbl.__gwWired=true;"
            "[].forEach.call(hdr.cells,function(th,idx){th.addEventListener('click',function(){"
            "var k='sort:'+key(tbl,i),c={};"
            "try{c=JSON.parse(sessionStorage.getItem(k)||'{}');}catch(e){}"
            "var dir=(c.idx===idx&&c.dir>0)?-1:1;sortIt(tbl,idx,dir);"
            "try{sessionStorage.setItem(k,JSON.stringify({idx:idx,dir:dir}));}catch(e){}});});"
            "applySort(tbl,i);}"
            "[].slice.call(document.querySelectorAll('table.sortable')).forEach(function(tbl,i){"
            "wire(tbl,i);});"
            "window.gwLiveHooks=window.gwLiveHooks||[];"
            "window.gwLiveHooks.push(function(){"
            "[].slice.call(document.querySelectorAll('table.sortable')).forEach(function(tbl,i){"
            "wire(tbl,i);applySort(tbl,i);});});"
            "})();</script>")


# The backend detail's tabs (General + one per facet, see _backend_detail). Client-side
# only: every pane is in the DOM and only `display` is switched — each pane holds its own
# form, and a pane rendered conditionally would have to be fetched (or its form lost).
#
# Four things this has to survive, all of them silent when they break:
#   · the live morph. An open backend keeps the page live, and the morph rewrites every
#     inline `style` from the server's HTML, which renders the first tab. So the choice
#     lives in sessionStorage and a gwLiveHooks entry re-applies it after every tick —
#     the same pattern the sort and filter hooks use.
#   · the <script> rule: the morph never INSERTS a script, so this must already be on
#     the page before a detail can arrive. It is emitted by `_page()` for every view
#     (it is inert where there is no #btabs) rather than from the detail's own markup.
#   · a tab that disappears (a facet removed, another backend opened): `apply()` falls
#     back to General instead of leaving the pane apparently empty.
#   · a redirect that names its tab (`?tab=`, rendered as #btabs[data-tab-init]): it wins
#     over the remembered tab ONCE, at load — then it is taken out of the URL, so a live
#     tick (which fetches location.href) and a reload no longer force it.
# The click handler is delegated from `document`, so a form the morph brings in later
# needs no re-binding at all. The choice is ALSO kept in a module variable, not only in
# sessionStorage: a browser that refuses site data (private mode, a blocked origin) makes
# every read throw, and a store-only version would then read back "general" on the very
# next tick — the tabs would look dead while nothing errored.
_TABS_JS = ("<script>(function(){"
            "var KEY='gw:btab',mem=null;"
            "function cur(){if(mem)return mem;"
            "try{mem=sessionStorage.getItem(KEY)||'general';}catch(e){mem='general';}"
            "return mem;}"
            "function set(v){mem=v;try{sessionStorage.setItem(KEY,v);}catch(e){}}"
            "function apply(){var bar=document.getElementById('btabs');if(!bar)return;"
            "var btns=bar.querySelectorAll('.btab'),t=cur(),seen={},i,b;"
            "for(i=0;i<btns.length;i++){b=btns[i];"
            "if(b.style.display!=='none')seen[b.getAttribute('data-tab')]=1;}"
            "if(!seen[t]){t='general';set(t);}"
            "for(i=0;i<btns.length;i++){b=btns[i];"
            "b.className=b.getAttribute('data-tab')===t?'btab on':'btab';}"
            "var ps=document.querySelectorAll('.bpane');"
            "for(i=0;i<ps.length;i++){"
            "ps[i].style.display=ps[i].getAttribute('data-btab')===t?'':'none';}}"
            "window.gwBackendTab=apply;"
            "var bar0=document.getElementById('btabs'),it=bar0?bar0.getAttribute('data-tab-init'):'';"
            "if(it){set(it);try{history.replaceState(null,'',location.pathname+"
            "location.search.replace(/([?&])tab=[^&]*&?/,'$1').replace(/[?&]$/,'')+location.hash);}"
            "catch(e){}}"
            "document.addEventListener('click',function(e){var n=e.target;"
            "while(n&&n.getAttribute){"
            "if(n.getAttribute('data-tab')&&/(^|\\s)btab(\\s|$)/.test(n.className||'')){"
            "set(n.getAttribute('data-tab'));apply();return;}"
            "n=n.parentNode;}});"
            "apply();"
            "window.gwLiveHooks=window.gwLiveHooks||[];"
            "window.gwLiveHooks.push(apply);"
            "})();</script>")


# One auto-update mechanism for the whole console. `_page(refresh=N)` marks <main>
# with data-live=N; this poller re-fetches the SAME url and morphs the response's
# <main> into the live one instead of reloading the page. Nodes are matched by id,
# data-k or data-sk (falling back to position+tag), so a table that gains a row keeps
# every other row's identity — which is what preserves scroll, sort order, a focused
# filter input, an open form, playing media and the model-viewer's camera.
# `data-sk` counts as a key because it is the stable, document-unique NAME of a
# sortable table (dash-backends, dash-jobs, …). The dashboard renders three of its
# four tables conditionally; without that key the morph would keep using table node N
# for a DIFFERENT logical table when a panel appears or disappears — syncAttrs would
# rewrite the data-sk while everything attached to the node (handlers, the sort
# indicator, its wired marker) stayed behind from the table it used to be.
# Five things are deliberately never touched: <script> (a re-inserted _JOB_TICK
# would double its setInterval), [data-live-skip] subtrees, form controls that are
# focused or dirty, media whose src is unchanged, and <details open> (user state the
# server knows nothing about). A response without data-live stops the poller — the
# same signal the meta tag's absence used to carry.
# The <script> rule cuts BOTH ways, and the second way bites: `adopt()` also drops a
# script it would otherwise INSERT, so markup that only appears in a LATER state of a
# live page arrives without its script and silently never initialises (a <model-viewer>
# that never upgrades, a viewer div that stays black), and data-live is usually gone in
# that same response, so the poller stops and it cannot self-heal. Hence the invariant
# every live page owes: it must ALREADY contain every <script> any later state of it
# can render — hoist them (see job_detail_page, _playground_body) and, where the script
# has to act on nodes that arrive later, register the action in window.gwLiveHooks.
# The poller also owns the header's #gwlive chip (rendered hidden by _nav, outside
# <main> so the morph never touches it): "live · 4s" after every good tick, "stale
# since hh:mm:ss" when the server answers non-2xx, "offline since …" when the fetch
# itself fails — the time is that of the last GOOD update, i.e. the age of what the
# page shows. Before it, a dead server just left the last numbers standing. Hidden
# again when a response stops the poller: a page that is no longer live has nothing
# to announce.
_LIVE_JS = ("<script>(function(){"
            "var main=document.querySelector('main');"
            "if(!main)return;"
            "window.gwLiveHooks=window.gwLiveHooks||[];"
            "var base=parseInt(main.getAttribute('data-live')||'0',10)*1000;"
            "if(!(base>0))return;"
            "var MEDIA={IMG:1,VIDEO:1,AUDIO:1,IFRAME:1,SOURCE:1,'MODEL-VIEWER':1};"
            "var FORM={INPUT:1,TEXTAREA:1,SELECT:1};"
            "var seq=0;"
            "function keyOf(n){if(n.nodeType!==1)return null;"
            "return n.id||n.getAttribute('data-k')||n.getAttribute('data-sk')||null;}"
            "function dirty(e){if(!FORM[e.tagName])return false;"
            "if(document.activeElement===e)return true;"
            "if(e.tagName==='SELECT'){var sel=e.querySelector('option[selected]');"
            "var def=sel?sel.value:(e.options[0]?e.options[0].value:'');"
            "return e.value!==def;}"
            "if(e.type==='checkbox'||e.type==='radio')return e.checked!==e.defaultChecked;"
            "return e.value!==e.defaultValue;}"
            "function frozen(e){return e.tagName==='SCRIPT'||e.hasAttribute('data-live-skip')||dirty(e);}"
            "function adopt(n){var c=document.importNode(n,true);"
            "if(c.nodeType===1){var s=c.querySelectorAll?c.querySelectorAll('script'):[];"
            "for(var i=0;i<s.length;i++)s[i].parentNode.removeChild(s[i]);"
            "if(c.tagName==='SCRIPT')return document.createComment('gw-script-skipped');}"
            "return c;}"
            "function syncAttrs(o,n){"
            "if(MEDIA[o.tagName]&&o.getAttribute('src')===n.getAttribute('src'))return;"
            "var i,a;"
            "for(i=n.attributes.length-1;i>=0;i--){a=n.attributes[i];"
            "if(o.tagName==='DETAILS'&&a.name==='open')continue;"
            "if(o.getAttribute(a.name)!==a.value)o.setAttribute(a.name,a.value);}"
            "for(i=o.attributes.length-1;i>=0;i--){a=o.attributes[i];"
            "if(o.tagName==='DETAILS'&&a.name==='open')continue;"
            "if(!n.hasAttribute(a.name))o.removeAttribute(a.name);}"
            "if(o.tagName==='INPUT'){"
            "if(o.type==='checkbox'||o.type==='radio')o.checked=n.hasAttribute('checked');"
            "else o.value=n.getAttribute('value')||'';}"
            "else if(o.tagName==='TEXTAREA'){o.value=n.textContent;}}"
            "function same(o,n){if(o.nodeType!==n.nodeType)return false;"
            "if(o.nodeType!==1)return true;"
            "if(o.tagName!==n.tagName)return false;"
            "var ko=keyOf(o),kn=keyOf(n);"
            "if(ko||kn)return ko===kn;"
            "return true;}"
            "function morph(o,n){"
            "if(o.nodeType===3||o.nodeType===8){if(o.data!==n.data)o.data=n.data;return;}"
            "if(o.nodeType!==1)return;"
            "if(frozen(o))return;"
            "syncAttrs(o,n);"
            "if(MEDIA[o.tagName])return;"
            "reconcile(o,n);}"
            "function reconcile(o,n){var pool={},unkeyed=[],c,k,i;"
            "for(c=o.firstChild;c;c=c.nextSibling){k=keyOf(c);"
            "if(k)pool['#'+k]=c;else unkeyed.push(c);}"
            "var out=[],ui=0,m;"
            "for(c=n.firstChild;c;c=c.nextSibling){k=keyOf(c);m=null;"
            "if(k){m=pool['#'+k]||null;"
            "if(m&&m.tagName!==c.tagName)m=null;"
            "else if(m)pool['#'+k]=null;}"
            "else{while(ui<unkeyed.length&&!same(unkeyed[ui],c))ui++;"
            "if(ui<unkeyed.length){m=unkeyed[ui];ui++;}}"
            "if(m){morph(m,c);out.push(m);}"
            "else out.push(adopt(c));}"
            "var stamp=++seq,nx;"
            "for(i=0;i<out.length;i++)out[i].__gwLive=stamp;"
            "c=o.firstChild;"
            "while(c){nx=c.nextSibling;"
            "if(c.__gwLive!==stamp)o.removeChild(c);"
            "c=nx;}"
            "var cur=o.firstChild;"
            "for(i=0;i<out.length;i++){if(cur===out[i])cur=cur.nextSibling;"
            "else o.insertBefore(out[i],cur);}}"
            "var chip=document.getElementById('gwlive'),okAt=Date.now();"
            "function hms(t){var d=new Date(t);return [d.getHours(),d.getMinutes(),d.getSeconds()]"
            ".map(function(x){return ('0'+x).slice(-2);}).join(':');}"
            "function show(st,txt,tip){if(!chip)return;chip.hidden=!st;if(!st)return;"
            "chip.className=st==='live'?'livechip':'livechip '+st;chip.textContent=txt;"
            "chip.title=tip||'';}"
            "function fresh(){okAt=Date.now();show('live','live \\u00b7 '+(base/1000)+'s',"
            "'auto-updating every '+(base/1000)+' s \\u00b7 last update '+hms(okAt));}"
            "var wait=base,timer=null,catchUp=false;"
            "function schedule(ms){if(timer)clearTimeout(timer);timer=setTimeout(tick,ms);}"
            "function stop(){if(timer)clearTimeout(timer);timer=null;}"
            "function tick(){if(document.hidden){catchUp=true;schedule(wait);return;}"
            "fetch(location.href,{cache:'no-store',credentials:'same-origin'})"
            ".then(function(r){"
            "if(r.redirected&&new URL(r.url).pathname!==location.pathname){"
            "stop();location.href=r.url;return null;}"
            "if(!r.ok){wait=Math.min(wait*2,30000);schedule(wait);"
            "show('stale','stale since '+hms(okAt),'the server answered HTTP '+r.status+"
            "' \\u2014 showing what it sent at '+hms(okAt)+'; retrying');return null;}"
            "return r.text();})"
            ".then(function(html){"
            "if(html===null||html===undefined)return;"
            "var doc=new DOMParser().parseFromString(html,'text/html');"
            "var nm=doc.querySelector('main');"
            "if(!nm){stop();return;}"
            "try{morph(main,nm);}"
            "catch(e){main.replaceChildren.apply(main,[].slice.call(nm.childNodes).map(adopt));"
            "if(nm.hasAttribute('data-live'))main.setAttribute('data-live',nm.getAttribute('data-live'));"
            "else main.removeAttribute('data-live');}"
            "for(var i=0;i<window.gwLiveHooks.length;i++){"
            "try{window.gwLiveHooks[i]();}catch(e){}}"
            "var next=parseInt(main.getAttribute('data-live')||'0',10)*1000;"
            "if(!(next>0)){stop();show('');return;}"
            "wait=base=next;fresh();"
            "schedule(wait);})"
            ".catch(function(){wait=Math.min(wait*2,30000);schedule(wait);"
            "show('offline','offline since '+hms(okAt),'the server cannot be reached \\u2014 "
            "showing what it sent at '+hms(okAt)+'; retrying');});}"
            "document.addEventListener('visibilitychange',function(){"
            "if(!document.hidden&&catchUp&&timer){catchUp=false;schedule(0);}});"
            "fresh();schedule(wait);"
            "})();</script>")


# One delegated handler for every `data-confirm` (see _btn). Capture phase on document,
# so it also covers links the live morph inserts later, and runs before any other click
# handler on the element.
# `data-confirm-sum` (a submit button of a checkbox list): the text is recomputed from the
# TICKED boxes at click time — `{n}` = how many, `{gb}` = the sum of their `data-bytes` —
# so "delete 3 files, 4.2 GB" names what will really go, not what was listed. Nothing
# ticked submits nothing. Here, in the one handler every page emits, because a live page
# never gains a <script> later (see _LIVE_JS).
_CONFIRM_JS = ("<script>document.addEventListener('click',function(e){"
               "var a=e.target&&e.target.closest?e.target.closest('[data-confirm]'):null;"
               "if(!a)return;var m=a.getAttribute('data-confirm'),"
               "t=a.getAttribute('data-confirm-sum'),f=a.form;"
               "if(t&&f){var n=0,b=0,xs=f.querySelectorAll('input[type=checkbox][data-bytes]');"
               "for(var i=0;i<xs.length;i++){if(xs[i].checked){n++;"
               "b+=Number(xs[i].getAttribute('data-bytes'))||0;}}"
               "if(!n){window.alert('Nothing selected.');e.preventDefault();e.stopPropagation();"
               "return;}m=t.split('{n}').join(String(n)).split('{gb}').join((b/1e9).toFixed(1));}"
               "if(!window.confirm(m)){e.preventDefault();e.stopPropagation();}},true);</script>")

# Every state-changing console action is a POST (see _POST_ACTIONS). Its button needs a
# form, and a button may sit INSIDE another form (the editors' ✕/∅ buttons) where a
# nested <form> is invalid HTML — so there is ONE empty form per page, outside <main>
# (the live morph never touches it), and every action button names it via `form=` and
# carries its URL in `formaction` (_btn does this for any href in _POST_ACTIONS). It
# rides on _CONFIRM_JS, the block every page already emits. The confirm handler above
# covers these submit buttons too (Enter in a form clicks its default button as well).
# - gwPost(url, formId): POST the named form (default: the empty action form) to `url`
#   through a throw-away submit button — for the "+ Add …" selects. Never by rewriting
#   the form's own action: a page restored from the back/forward cache would then Save
#   into that action URL.
# - the unsaved-changes guard: a form marked `data-guard` that was edited and is left by
#   anything but its own submit (an action button, a link, a tab) asks first. Controls
#   that ARE actions (`data-post` selects) do not count as edits.
_ACT_FORM_ID = "gw-act"
_ACTION_JS = ("window.gwPost=function(u,fid){"
              f"var f=document.getElementById(fid||'{_ACT_FORM_ID}');if(!f)return;"
              "var b=document.createElement('button');b.type='submit';b.hidden=true;"
              "b.setAttribute('formaction',u);b.setAttribute('formmethod','post');"
              "b.setAttribute('formnovalidate','');f.appendChild(b);b.click();f.removeChild(b);};"
              "(function(){var dirty=null;"
              "function mark(e){var t=e.target;if(!t||!t.form||t.hasAttribute('data-post'))return;"
              "if(t.form.hasAttribute('data-guard'))dirty=t.form;}"
              "document.addEventListener('input',mark,true);"
              "document.addEventListener('change',mark,true);"
              "document.addEventListener('submit',function(e){if(e.target===dirty)dirty=null;},true);"
              "window.gwClean=function(f){if(f===dirty)dirty=null;};"
              "window.addEventListener('beforeunload',function(e){"
              "if(dirty&&document.body.contains(dirty)){e.preventDefault();e.returnValue='';return '';}});"
              "})();")
# A `data-copy` button copies its value (e.g. the job page's full id). Delegated, so a
# button the live morph inserts works too. navigator.clipboard exists only in a secure
# context — the console is plain http on the LAN — hence the textarea + execCommand path.
_COPY_JS = ("document.addEventListener('click',function(e){"
            "var b=e.target&&e.target.closest?e.target.closest('[data-copy]'):null;"
            "if(!b)return;var v=b.getAttribute('data-copy'),l=b.textContent;"
            "var d=function(){b.textContent='✓ Copied';setTimeout(function(){b.textContent=l;},1200);};"
            "var fb=function(){var t=document.createElement('textarea'),ok=false;t.value=v;"
            "t.style.position='fixed';t.style.opacity='0';document.body.appendChild(t);"
            "t.focus();t.select();try{ok=document.execCommand('copy');}catch(x){}"
            "document.body.removeChild(t);b.focus();if(ok)d();};"
            "if(navigator.clipboard&&window.isSecureContext){"
            "navigator.clipboard.writeText(v).then(d,fb);return;}fb();});")
# A `data-prompt-template` button (Playground guide block) writes its template into the
# form's prompt / text control (`data-prompt-target`). Delegated here so no live state
# or alias switch ever inserts an inline <script>.
_TPL_JS = ("document.addEventListener('click',function(e){"
           "var b=e.target&&e.target.closest?e.target.closest('[data-prompt-template]'):null;"
           "if(!b)return;var f=b.form||b.closest('form');if(!f)return;"
           "var k=b.getAttribute('data-prompt-target')||'p__prompt';"
           "var t=f.elements.namedItem(k)||f.elements.namedItem('p__prompt')||f.elements.namedItem('input');"
           "if(!t)return;t.value=b.getAttribute('data-prompt-template')||'';"
           "if(t.focus)t.focus();if(t.dispatchEvent){"
           "t.dispatchEvent(new Event('input',{bubbles:true}));"
           "t.dispatchEvent(new Event('change',{bubbles:true}));}});")
# Joined INTO the confirm script (one block) and followed by the empty action form.
_CONFIRM_JS = (_CONFIRM_JS[:-len("</script>")] + _ACTION_JS + _COPY_JS + _TPL_JS + "</script>"
               + f'<form id="{_ACT_FORM_ID}" method="post" hidden></form>')


def _page(title: str, body: str, active: str = "", refresh: Optional[int] = None,
          nologin: bool = False, subnav: str = "", scripts: str = "") -> str:
    # `scripts`: page scripts emitted after </main> on EVERY render of the view (the
    # list tables' _FILTER_JS) — never inside <main>, which a live page must keep free
    # of <script>s (the morph would drop one that appears later).
    # `refresh` no longer reloads the page. It marks <main> as live and _LIVE_JS
    # polls this same URL and MORPHS the new <main> into the old one — the container
    # is never replaced, so scroll position, sort order, a half-typed filter, an
    # open form, playing video and the model-viewer's camera all survive an update.
    # A response without data-live stops the poller, which is exactly what dropping
    # the meta tag used to mean.
    live = f' data-live="{int(refresh)}"' if refresh else ""
    head = "" if nologin else _nav(active)        # login page renders without the nav
    # subnav (see SUBTABS) renders as a second header row — outside <main>, so it
    # never scrolls and sits flush under the tabs.
    return (f'<!doctype html><html lang="en"><head><meta charset="utf-8">'
            f'<meta name="viewport" content="width=device-width,initial-scale=1">'
            f'<title>{_esc(title)} · AI-Hub</title>'
            f"<style>{_CSS}</style></head><body>{head}{subnav}<main{live}>{body}</main>"
            f"{scripts}{_CONFIRM_JS}{_SCROLL_JS}{_SORT_JS}{_TABS_JS}{_LIVE_JS}</body></html>")


# Quoted attribute values are skipped whole: an inline handler may hold a `>`
# (`indexOf(…)>=0`), and a tag that ended there got its label id written INTO the
# handler — whose `"` then cut the attribute short and broke the handler silently.
_CTRL_TAG = re.compile(r"""<(input|select|textarea)\b((?:[^>"']|"[^"]*"|'[^']*')*)>""", re.I)
_ATTR = lambda name: re.compile(r"""\b%s\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s>]+))""" % name, re.I)
_ID_ATTR, _NAME_ATTR, _TYPE_ATTR = _ATTR("id"), _ATTR("name"), _ATTR("type")


def _attr(rx, attrs: str) -> str:
    m = rx.search(attrs)
    return next((g for g in m.groups() if g is not None), "") if m else ""


def _label_target(control: str):
    """(start, end, id, needs_id) of the control a field's <label> names — the first
    input/select/textarea that is not hidden/checkbox/radio and not already wrapped in
    its own <label> (`_checkbox`). None when there is nothing to point at."""
    for m in _CTRL_TAG.finditer(control):
        typ = _attr(_TYPE_ATTR, m.group(2)).lower()
        if typ in ("hidden", "checkbox", "radio", "submit", "button"):
            continue
        before = control[:m.start()].lower()
        if before.count("<label") > before.count("</label"):
            continue
        cid = _attr(_ID_ATTR, m.group(2))
        if cid:
            return m.start(), m.end(), cid, False
        name = _attr(_NAME_ATTR, m.group(2))
        if not name:
            return None
        return m.start(), m.end(), "fld-" + re.sub(r"\s+", "_", name), True
    return None


def _field(label: str, control: str, short: bool = False, wide: bool = False,
           hint: str = "") -> str:
    """One labelled form row. The <label> is tied to its control (`for` = the control's
    id; one derived from its name — `fld-<name>` — is added when it has none), so a
    click on the label focuses the input and a screen reader names it. `hint` is raw
    HTML (callers escape their own text) rendered as its OWN row under the control and
    linked via aria-describedby — appended inside the control it was a flex item that
    squeezed the input down to a sliver."""
    cls = "control short" if short else ("control wide" if wide else "control")
    tgt = _label_target(control)
    lab = f"<label>{_esc(label)}</label>"
    if tgt:
        start, end, cid, add = tgt
        extra = (f' id="{_esc(cid)}"' if add else "") + \
                (f' aria-describedby="{_esc(cid)}-hint"' if hint else "")
        if extra:
            tag = control[start:end]
            cut = len(tag) - (2 if tag.endswith("/>") else 1)
            control = control[:start] + tag[:cut] + extra + tag[cut:] + control[end:]
        lab = f'<label for="{_esc(cid)}">{_esc(label)}</label>'
    hid = f' id="{_esc(tgt[2])}-hint"' if (hint and tgt) else ""
    fh = f'<div class="fhint"{hid}>{hint}</div>' if hint else ""
    return (f'<div class="field{" hashint" if hint else ""}">{lab}'
            f'<div class="{cls}">{control}</div>{fh}</div>')


# Console routes that change state: POST only (register() derives their methods from
# here, and _btn renders a POST button for any href to one of them — so a link to an
# action cannot be written by accident). A GET link was fireable by anything that could
# make the browser navigate (a mail preview, a prefetch, an <img>), and one that a crawler
# or a pasted URL followed deleted things. `{…}` marks a path parameter.
_POST_ACTIONS = frozenset((
    "/ui/backends/delete", "/ui/backends/drain", "/ui/backends/undrain",
    "/ui/backends/restart", "/ui/backends/enable", "/ui/backends/runpod-probe",
    # the backend detail: "+ facet" (the tab bar's select) and "Delete backend"
    "/ui/backends/facet-add", "/ui/backends/host-delete", "/ui/backends/host-new",
    "/ui/backends/host-save2",
    # backend power control (the backend's Power tab): its buttons (do=off|on|status|
    # cancel), key generation and host-key pin
    "/ui/backends/power", "/ui/backends/power-key", "/ui/backends/power-scan",
    "/ui/backends/power-pin",
    # the Power tab's Save (which facet + its power ssh / port / script)
    "/ui/backends/power-save",
    "/ui/volumes/save", "/ui/volumes/sync", "/ui/volumes/delete-unknown", "/ui/volumes/delete",
    # managed hosts (Ruling M1: one prefix, the host as field `host`, a service as `bid`)
    "/ui/hosts/managed/save", "/ui/hosts/managed/delete",
    "/ui/hosts/managed/start", "/ui/hosts/managed/stop", "/ui/hosts/managed/forget",
    "/ui/hosts/managed/restart-service", "/ui/hosts/managed/resetup",
    "/ui/hosts/managed/sync", "/ui/hosts/managed/delete-unknown",
    "/ui/hosts/managed/catalog",
    "/ui/hosts/managed/modelsrc-scan", "/ui/hosts/managed/modelsrc-pin",
    "/ui/hosts/managed/modelsrc-list", "/ui/hosts/managed/modelsrc-host",
    # Server → Models → Model sources (Check & save of a URL or a repo, remove)
    "/ui/hosts/managed/source-check", "/ui/hosts/managed/source-check-dir",
    "/ui/hosts/managed/source-remove",
    # Input & Routing → LoRAs: trigger words (curate, refresh one, refresh all)
    "/ui/loras/curate", "/ui/loras/refresh", "/ui/loras/refresh-all",
    "/ui/chat/badd", "/ui/chat/bdel", "/ui/chat/delete",
    "/ui/mapping/field-add", "/ui/mapping/field-map", "/ui/mapping/field-clear",
    "/ui/mapping/field-del", "/ui/mapping/cand-add", "/ui/mapping/cand-del",
    "/ui/mapping/bypass-add", "/ui/mapping/bypass-del", "/ui/mapping/copy",
    "/ui/mapping/delete",
    "/ui/reasoning/toggle", "/ui/reasoning/delete",
    "/ui/playground/voice-ship", "/ui/playground/voice-del",
    "/ui/job/{job_id}/cancel", "/ui/job/{job_id}/handover",
    "/ui/playground/continue/{job_id}/{n}",
    "/ui/users/delete", "/ui/ipalias/delete", "/ui/ipalias/save-resolved",
    # Server → API Keys: each secret its own small form
    "/ui/server/api-key", "/ui/server/provider-token", "/ui/server/hf-token",
))
_POST_ACTION_RES = [re.compile("^" + re.sub(r"\\\{[^}]*\\\}", "[^/]+", re.escape(p)) + "$")
                    for p in _POST_ACTIONS]


def _is_post_action(href: str) -> bool:
    path = (href or "").split("?", 1)[0].split("#", 1)[0]
    return any(r.match(path) for r in _POST_ACTION_RES)


def _q(v) -> str:
    """A value for a console URL's query string or path segment. `_esc` is the HTML
    escape and the wrong one here: `a&b` became `a&amp;b` and arrived as `a` plus a
    stray `amp;b` parameter, and `+`, `#` or `%` in a name broke the link the same way."""
    return quote(str(v if v is not None else ""), safe="")


def _btn(label: str, href: str = "", kind: str = "", sm: bool = False, submit: bool = False,
         confirm: str = "", title: str = "", icon: bool = False, form: str = "") -> str:
    """A button. `href` to a view renders a link; `href` to an action (_POST_ACTIONS)
    renders a POST button that submits the page's empty action form — or `form`, the id
    of another form whose fields should travel along. `submit` = this form's own submit."""
    cls = "btn" + (f" {kind}" if kind else "") + (" sm" if sm else "") + (" icon" if icon else "")
    t = (f' title="{_esc(title)}"' + (f' aria-label="{_esc(title)}"' if icon else "")) if title else ""
    # The text is DATA read by _CONFIRM_JS, never spliced into an onclick: the browser
    # decodes html.escape's `&#x27;` before parsing a handler, so a `'` in the text broke
    # the JS (the link then navigated without asking) or, chosen by an attacker, ran it.
    dc = f' data-confirm="{_esc(confirm)}"' if confirm else ""
    if submit:
        fa = f' form="{_esc(form)}"' if form else ""
        return f'<button type="submit" class="{cls}"{fa}{dc}{t}>{_esc(label)}</button>'
    if _is_post_action(href):
        return (f'<button type="submit" class="{cls}" form="{_esc(form or _ACT_FORM_ID)}" '
                f'formaction="{_esc(href)}" formmethod="post" formnovalidate{dc}{t}>'
                f'{_esc(label)}</button>')
    return f'<a class="{cls}" href="{_esc(href)}"{dc}{t}>{_esc(label)}</a>'


def _add_select(action_prefix: str, options_html: str) -> str:
    """An "+ Add …" dropdown: picking an option POSTs `action_prefix + <value>` through
    the page's action form (gwPost in _CONFIRM_JS). The URL is DATA in `data-post`, never
    spliced into the handler — see the note on `data-confirm` in _btn."""
    return (f'<select class="addsel" data-post="{_esc(action_prefix)}" '
            "onchange=\"if(this.value)gwPost(this.getAttribute('data-post')"
            "+encodeURIComponent(this.value))\">"
            f"{options_html}</select>")


def _js_json(obj) -> str:
    """json.dumps for a value embedded in a <script> block: `<`, `>` and `&` become
    \\u escapes, so a string like `</script>` stays a string instead of ending the block."""
    return (json.dumps(obj).replace("<", "\\u003c").replace(">", "\\u003e")
            .replace("&", "\\u0026"))


def _icon_acts(*specs) -> str:
    """Compact icon action buttons. Each spec: (glyph, href, kind, title[, confirm])."""
    out = ""
    for s in specs:
        glyph, href, kind, ttl = s[0], s[1], s[2], s[3]
        confirm = s[4] if len(s) > 4 else ""
        out += _btn(glyph, href, kind, sm=True, icon=True, title=ttl, confirm=confirm)
    return out


def _select(name: str, options: list, selected=None) -> str:
    opts = ""
    for o in options:
        val, lbl = (o if isinstance(o, tuple) else (o, o))
        opts += f'<option value="{_esc(val)}"{" selected" if str(val) == str(selected) else ""}>{_esc(lbl)}</option>'
    return f'<select name="{_esc(name)}">{opts}</select>'


_TASK_OPTIONS = ("text2img", "img2img", "text2vid", "img2vid", "text2mesh", "img2mesh",
                 "mesh2mesh", "mesh2rig", "tts", "music", "sfx",
                 "text2audio", "audio2audio", "audio2text")
# JS that shows the Video section (fps/frames) only for a video task, driven by the
# task dropdown; matched loosely so img2vid / img2video / text2video all count.
_TASK_VIDEO_JS = ("var v=document.getElementById('gw-video');"
                  "if(v){var f=v.querySelector('input[name=fps]');"
                  "v.style.display=(/vid/i.test(this.value)||(f&&f.value))?'':'none';}")


def _task_select(current: str = "text2img", onchange: str = "") -> str:
    """The `task` dropdown. Routing is convention-free (task is a label/hint), but the
    editor keys field visibility on it (video → fps/frames). Preserves an unlisted
    stored value so a custom task is never silently dropped."""
    cur = (current or "text2img").strip()
    opts = list(_TASK_OPTIONS) + ([cur] if cur and cur not in _TASK_OPTIONS else [])
    body = "".join(f'<option value="{_esc(o)}"{" selected" if o == cur else ""}>{_esc(o)}</option>'
                   for o in opts)
    oc = f' onchange="{onchange}"' if onchange else ""
    return f'<select name="task"{oc}>{body}</select>'


def _inp(name: str, value="", placeholder: str = "", typ: str = "text", step: str = "",
         readonly: bool = False, id: str = "") -> str:
    # `step` only matters for type=number: without step="any" a browser rejects
    # decimals like 0.85 (the implicit step is 1). `readonly`, never `disabled`: a
    # disabled input is not submitted, and backend_save reads absent as cleared.
    st = f' step="{_esc(step)}"' if step else ""
    ro = " readonly" if readonly else ""
    # a secret field is never pre-filled, and a browser must not fill in (or offer to
    # save) the admin's login password there — a Save would store THAT as the token
    ac = ' autocomplete="new-password"' if typ == "password" else ""
    # an explicit id: needed where two forms on one page post the same field name (the
    # derived `fld-<name>` of _field would then repeat)
    ident = f' id="{_esc(id)}"' if id else ""
    return (f'<input type="{typ}" name="{_esc(name)}" value="{_esc(value)}" '
            f'placeholder="{_esc(placeholder)}"{st}{ro}{ac}{ident}>')


def _textarea(name: str, value="", rows: int = 3, placeholder: str = "") -> str:
    return (f'<textarea name="{_esc(name)}" rows="{rows}" placeholder="{_esc(placeholder)}">'
            f'{_esc(value)}</textarea>')


def _checkbox(name: str, checked: bool, label: str, title: str = "") -> str:
    ck = " checked" if checked else ""
    t = f' title="{_esc(title)}"' if title else ""
    return (f'<label class="ckbox"{t}><input type="checkbox" name="{_esc(name)}" value="1"{ck}> '
            f'{_esc(label)}</label>')


def _item(title: str, sub: str, acts: str, sel: bool = False, extra: str = "") -> str:
    """A compact two-line list item: bold title (may contain a badge) + a muted,
    single-line truncated sub line, with right-aligned actions. `extra` is raw HTML
    (the caller escapes its own text) under the sub line — the power control's line."""
    return (f'<div class="item{" sel" if sel else ""}"><div class="item-main">'
            f'<div class="item-title">{title}</div>'
            f'<div class="item-sub" title="{_esc(sub)}">{_esc(sub)}</div>{extra}</div>'
            f'<div class="item-acts">{acts}</div></div>')


def _badge(text: str, kind: str = "muted", title: str = "") -> str:
    t = f' title="{_esc(title)}"' if title else ""
    return f'<span class="badge {kind}"{t}>{_esc(text)}</span>'


# What a failed discovery poll looked like → the badge that says what to DO about it.
# A rejected credential and an unplugged host both used to read "down", which sends
# you debugging the network when the fix is one field in this very form.
_DOWN_BADGE = {
    "auth": ("🔑 token invalid", "Backend rejected the credential — check the api key "
                                 "field (Anthropic tokens start with sk-ant-oat01- or sk-ant-api03-)"),
    "not_found": ("✖ endpoint not found", "The URL answered 404 — check it: it must be the base "
                                          "URL without /v1, which the gateway appends itself"),
    "rate_limit": ("⏱ rate limited", "The backend is rate-limiting discovery (429) — usually "
                                     "temporary; the next poll retries"),
    "upstream": ("⚠ upstream error", "The backend answered with a server error (5xx)"),
    "unreachable": ("⇥ unreachable", "No TCP connection — host down, wrong port, or firewalled"),
    "timeout": ("⏱ timeout", "The backend accepted the connection but did not answer in time"),
    "stuck": ("⚠ executor stuck", "Answers HTTP but is not draining its queue"),
}


def _down_badge(err: Optional[dict]) -> str:
    """Status chip for an unhealthy backend, naming the actual cause."""
    if not err:
        return _badge("down", "bad")
    label, hint = _DOWN_BADGE.get(err.get("kind") or "", ("down", ""))
    status = err.get("status")
    detail = err.get("detail") or ""
    since = err.get("since")
    parts = [hint] if hint else []
    if status:
        parts.append(f"HTTP {status}")
    if since:
        parts.append(f"for {_age(int(since))}")
    if detail:
        parts.append(detail)
    return _badge(label, "bad", " · ".join(p for p in parts if p))


# Backend power control: the row's state chip per power state (label, badge kind).
_POWER_BADGE = {
    power.ON: ("power on", "ok"),
    power.DRAINING: ("⏳ switching off — draining", "warn"),
    power.SWITCHING_OFF: ("⏳ switching off", "warn"),
    power.OFF: ("off", "ok"),
    power.BUSY: ("✋ not switched off — busy", "warn"),
    power.HUNG: ("⚠ hotplug hung", "bad"),
    power.ERROR: ("⚠ power error", "bad"),
    power.SWITCHING_ON: ("⏳ switching on", "warn"),
    power.STARTING: ("⏳ starting", "warn"),
    power.UNREACHABLE: ("⇥ host unreachable", "muted"),
}


def _power_line(b: dict) -> str:
    """The power control's status strip on the Power tab ("" without power control): state
    chip, the big "Safe to switch off now" / "Do NOT switch off", the drain's count, the
    last message and status summary, and the buttons the state allows — every one a
    POST (`/ui/backends/power?do=…`). Keyed (`data-k`) for the live morph."""
    pw = b.get("power")
    if not isinstance(pw, dict):
        return ""
    bid = _bid(b)
    st = str(pw.get("state") or power.ON)
    running = str(pw.get("running") or "")
    label, kind = _POWER_BADGE.get(st, (st, "muted"))
    state = [f'<span class="badge {kind}" style="margin-left:0">{_esc(label)}</span>']
    parts = []                                  # the facts after the state
    if st == power.OFF and pw.get("safe"):     # only the script's safe_to_power_off earns it
        state.append('<span class="pwrsafe" role="status">✓ Safe to switch off now</span>')
    elif st == power.HUNG:
        state.append('<span class="pwrhung" role="alert">⚠ Do NOT switch off — the host '
                     'needs a reboot</span>')
    if st == power.DRAINING:
        n = int(pw.get("waiting") or 0)
        parts.append(f"<span>waiting for {n} job{'' if n == 1 else 's'} "
                     f"({int(pw.get('inflight') or 0)} running, "
                     f"{int(pw.get('jobs') or 0)} queued)</span>")
    elif pw.get("message"):
        parts.append(f"<span>{_esc(str(pw['message'])[:300])}</span>")
    if running == "status":
        parts.append("<span>checking status…</span>")
    if pw.get("summary"):
        when = (f" ({_age(int(pw['checked']))} ago)" if pw.get("checked") else "")
        parts.append(f'<span class="muted">{_esc(pw["summary"])}{_esc(when)}</span>')
    ready = str(pw.get("ready") or "")
    href = lambda do: f"/ui/backends/power?id={_q(bid)}&do={do}"
    btns = ""
    if st == power.DRAINING:
        btns += _btn("Cancel", href("cancel"), "secondary", sm=True,
                     title="Abort the switch-off — the backend goes back into rotation")
    elif not running and st not in power.RUNNING:
        if ready:
            state.append(f'<span class="warn">{_esc(ready)}</span>')
        else:
            if st in power.OFF_FROM:
                btns += _btn("Switch off", href("off"), "danger", sm=True,
                             title="Drain, then run the host's off script — it says when "
                                   "the power may be cut",
                             confirm=f"Switch {b['name']} off? New jobs that could only run "
                                     "there are refused from now on; running and already "
                                     "queued work finishes first. Cut the power only when "
                                     "the console says so.")
            if st in power.ON_FROM and b.get("enabled") is False:   # main refuses it too
                btns += _btn("Switched on again", href("on"), "secondary", sm=True,
                             title="The device is powered on: run the host's on script and "
                                   "bring the backend back",
                             confirm=f"Is {b['name']}'s device powered on and connected? The "
                                     "host script attaches it and starts its service.")
            btns += _btn("Check status", href("status"), "secondary", sm=True,
                         title="Run the host script's read-only status (never automatic)")
    # the Power tab's status strip: state, the safe/hung box and the facts left, the
    # actions right-aligned (.fstrip, as a facet tab's)
    return (f'<div class="pwr fstrip" data-k="pwr-{_esc(bid)}"><div class="fs-main">'
            f'<div class="fs-state">{"".join(state)}</div>'
            + (f'<div class="fs-facts">{" · ".join(parts)}</div>' if parts else "")
            + "</div>"
            + (f'<div class="fs-acts">{btns}</div>' if btns else "")
            + "</div>")


_MODELVIEWER_SRC ="/ui/static/model-viewer.min.js"   # bundled locally (no CDN); served by static_asset


def _dl_card(src: str, label: str = "download", *, dl: str = " download",
             mime: str = "", compact: bool = False, cls: str = "") -> str:
    """A download anchor for a non-inline job artifact. `compact` = the small card shown
    under a 3D viewer (GLB/FBX); default = a standalone card. `mime` adds a type hint;
    `dl` is the download attribute (a suggested filename, or bare `download`)."""
    c = f' class="{cls}"' if cls else ""
    hint = f" <span class='muted'>({_esc(mime)})</span>" if mime else ""
    pad = "margin-top:6px;padding:8px 12px" if compact else "padding:18px 22px"
    return (f'<a{c} href="{src}" target="_blank"{dl} style="display:inline-block;'
            f'{pad};{_BOX_STYLE};text-decoration:none">⬇ {_esc(label)}{hint}</a>')


def _media_tag(src: str, mime: str = "", kind: str = "", cls: str = "",
               style: str = "", autoplay: bool = False,
               glb_stats: Optional[dict] = None, name: str = "") -> str:
    """Right media element for a generation artifact: <video> for video, <audio>
    for audio, <model-viewer> for glTF/GLB, else <img>. The serving route sets the
    real content-type; mime/kind here only pick the tag (unknown → <img>). `src`
    must already be escaped. `glb_stats` is the shared header-only artifact metadata:
    native clips always play; diagnostic idle is inspection-only for a bare rig."""
    m, k = (mime or "").lower(), (kind or "").lower()
    c = f' class="{cls}"' if cls else ""
    s = f' style="{style}"' if style else ""
    if k == "video" or m.startswith("video/"):
        ap = " autoplay" if autoplay else ""
        return f'<video{c}{s} src="{src}" controls loop muted playsinline preload="metadata"{ap}></video>'
    if k == "audio" or m.startswith("audio/"):
        return f'<audio{c}{s} src="{src}" controls preload="metadata"></audio>'
    if m in ("model/gltf-binary", "model/gltf+json"):
        # <model-viewer> from the locally-bundled ES module (module URLs load once
        # even if the tag repeats). Needs an explicit box or it collapses.
        box = style or "width:720px;max-width:100%;height:640px"
        box += ";background:#0c0e12;border:1px solid #313a46;border-radius:10px"
        head = f'<script type="module" src="{_MODELVIEWER_SRC}"></script>'
        clips = (glb_stats or {}).get("animations") or []
        idle = (autoplay and m == "model/gltf-binary" and glb_stats
                and glb_stats.get("skins") and not clips)
        if clips or idle:
            # Native motion takes precedence over the diagnostic idle. Controls use
            # their own wrapper, not a hashed id (the same artifact can appear twice).
            # Inline ES5 handlers survive live insertion; the module is already hoisted.
            motion_src = src
            animation = ""
            if idle:
                sep = "&amp;" if "?" in src else "?"
                motion_src += sep + "anim=idle"
                animation = ' animation-name="idle"'
            choice = ""
            if len(clips) > 1:
                options = "".join(f'<option value="{i}">{_esc(name)}</option>'
                                  for i, name in enumerate(clips))
                choice = (f'<label style="margin-top:6px;display:block">Animation '
                          f'<select aria-label="Animation clip" onchange="'
                          f'var w=this.closest(\'.glb-motion\'),m=w.querySelector(\'model-viewer\');'
                          f'm.animationName=m.availableAnimations[Number(this.value)];'
                          f'w.querySelector(\'input\').checked?m.play():m.pause();">{options}</select></label>')
            label = ('idle animation <span class="muted">— reveals bad skin weights '
                     '(spikes / crotch ring)</span>') if idle else "play animation"
            return (head + f'<div class="glb-motion"><model-viewer{c} style="{box}" src="{motion_src}" '
                    f'camera-controls autoplay{animation} shadow-intensity="1" '
                    f'interaction-prompt="none" ar-status="not-presenting"></model-viewer>'
                    f'<label class="ckbox" style="margin-top:6px;display:block"><input type="checkbox" '
                    f'checked aria-label="Play animation" onchange="'
                    f'var m=this.closest(\'.glb-motion\').querySelector(\'model-viewer\');'
                    f'this.checked?m.play():m.pause();"> {label}</label>{choice}</div>')
        return (head + f'<model-viewer{c} style="{box}" src="{src}" camera-controls auto-rotate '
                f'shadow-intensity="1" interaction-prompt="none" '
                f'ar-status="not-presenting"></model-viewer>')
    if k == "file" or m.startswith("text/") or m == "application/json" or (m and not m.startswith("image/")):
        # a non-image mime is never an <img> (old ("octet-stream", "image") rows);
        # `name` labels the card, so two variants' sidecars are told apart
        return _dl_card(src, name or "download", dl=f' download="{_esc(name)}"' if name else " download", cls=cls)
    return f'<img{c}{s} src="{src}">'


def _glb_stats(path: str) -> Optional[dict]:
    """Cheap mesh/animation metadata from a GLB's JSON chunk (header-only read,
    never the whole file): geometry, colors/textures, bounds, skins and native clips.
    Any parse problem returns None — metadata is decoration, never an error."""
    try:
        size = os.path.getsize(path)
        with open(path, "rb") as fh:
            magic, _ver, _total = struct.unpack("<4sII", fh.read(12))
            if magic != b"glTF":
                return None
            clen, ctype = struct.unpack("<I4s", fh.read(8))
            if ctype != b"JSON" or clen > 64 * 1024 * 1024:
                return None
            doc = json.loads(fh.read(clen))
        acc = doc.get("accessors", [])

        def _count(i):
            return acc[i].get("count", 0) if isinstance(i, int) and 0 <= i < len(acc) else 0

        verts = tris = 0
        colors = False
        lo: list = [None] * 3
        hi: list = [None] * 3
        for m in doc.get("meshes", []):
            for p in m.get("primitives", []):
                attrs = p.get("attributes", {})
                pa = attrs.get("POSITION")
                n = _count(pa)
                verts += n
                colors = colors or any(k.startswith("COLOR_") for k in attrs)
                if p.get("mode", 4) == 4:                       # triangles only
                    tris += (_count(p["indices"]) if isinstance(p.get("indices"), int) else n) // 3
                a = acc[pa] if isinstance(pa, int) and 0 <= pa < len(acc) else {}
                amin, amax = a.get("min"), a.get("max")
                if isinstance(amin, list) and isinstance(amax, list) and len(amin) == 3 == len(amax):
                    for i in range(3):
                        lo[i] = amin[i] if lo[i] is None else min(lo[i], amin[i])
                        hi[i] = amax[i] if hi[i] is None else max(hi[i], amax[i])
        dims = tuple(hi[i] - lo[i] for i in range(3)) if lo[0] is not None else None
        clips = [a.get("name") or f"Animation {i + 1}"
                 for i, a in enumerate(doc.get("animations", []))
                 if a.get("channels") and a.get("samplers")]
        return {"size": size, "vertices": verts, "triangles": tris,
                "colors": colors, "textures": len(doc.get("images", [])), "dims": dims,
                "skins": len(doc.get("skins", [])), "animations": clips}
    except Exception:
        return None


def _glb_stats_html(st: Optional[dict]) -> str:
    """One muted geometry line, reusing the viewer's already-read GLB metadata."""
    if not st:
        return ""
    parts = [f"{st['vertices']:,} vertices", f"{st['triangles']:,} triangles"]
    if st["textures"]:
        parts.append(f"{st['textures']} texture{'s' if st['textures'] != 1 else ''}")
    if st["colors"]:
        parts.append("vertex colors")
    if not st["textures"] and not st["colors"]:
        parts.append("no color data")
    if st["dims"]:
        parts.append("bbox " + " × ".join(f"{d:.2f}" for d in st["dims"]))
    parts.append(f"{st['size'] / 1048576:.1f} MB")
    return f"<p class='muted' style='margin:4px 0'>{_esc(' · '.join(parts))}</p>"


def _type_badge(t: str) -> str:
    """Color-coded chip for a backend's protocol type, so the two kinds stand out at
    a glance in mixed lists (LLM and image-generation backends share these tables)."""
    t = (t or "openai").lower()
    if t == "comfyui":
        return _badge("🖼 comfyui", "img", "image-generation backend (ComfyUI)")
    if t == "runpod":
        return _badge("🖼 runpod", "img", "ComfyUI on a RunPod Serverless endpoint (paid, per second)")
    if t == "arliai":
        return _badge(t, "img", "ArliAI SDNext image generation (subscription)")
    if t == "nanogpt":
        return _badge("NanoGPT", "llm", "NanoGPT text, speech, embeddings, images, video and 3D (paid)")
    if t == "venice":
        return _badge("Venice", "llm", "Venice text, embeddings, images, video and audio (API account billing)")
    if t == "wiro":
        return _badge("wiro", "llm", "wiro.ai chat (llm.wiro.ai) and task-API images, video, speech and "
                                     "music (paid, USD per run)")
    if t == "lulabs":
        return _badge("LU Labs", "llm", "LU Labs chat, images, video, speech and music (one credit wallet)")
    if t in adapters.CLOUD_TYPES:
        mod = adapters.cloud_module(t)
        return _badge(f"☁ {t}", "img", f"{mod.VENDOR} cloud mesh generation (paid, per task)")
    if t == "anthropic":
        # plain glyph on purpose: the enclosed-A (🅐) renders as a blank box in the
        # console's system font stack
        return _badge("✳ anthropic", "warn", "Anthropic backend — reachable via /v1/messages only")
    return _badge(f"💬 {t}", "llm", "LLM backend (OpenAI-compatible)")


def _qp(request: Request, key: str, default: str = "") -> str:
    return request.query_params.get(key, default)


async def root_redirect():
    return RedirectResponse(f"/ui/{DEFAULT_TAB}", status_code=307)


async def ui_root():
    return RedirectResponse(f"/ui/{DEFAULT_TAB}", status_code=307)


def _inactive():
    return HTMLResponse(_page("UI", '<p class="hint">The generation store is not enabled. '
        'Set <code>image_models</code> or <code>jobs.enabled: true</code> in config.</p>'))


# ── Admin login / session guard (Phase 3 hardening) ──────────────────────────────
# /ui requires an admin login once an admin credential exists (master api_key or an
# admin user). Bootstrap-open until then. Session = a store-signed (encrypt-then-MAC)
# cookie carrying the user name + expiry; tamper-proof, no server-side session store.

_SESSION_COOKIE = "gw_session"
_SESSION_TTL = 12 * 3600


def _make_session(admin: dict, ttl: int = _SESSION_TTL) -> str:
    master = bool(admin.get("_master"))
    return store.encrypt_secret(json.dumps({
        "u": admin["name"], "m": master, "t": _admin_session_tag(admin["name"], master),
        "exp": int(time.time()) + ttl}))


def _session_user(request: Request) -> Optional[str]:
    """The admin a session cookie belongs to, or None. Only a cookie this gateway
    ENCRYPTED counts (strict: the store's legacy-plaintext passthrough would accept a
    hand-typed one), and its credential tag must still match — see _admin_session_tag."""
    tok = request.cookies.get(_SESSION_COOKIE)
    if not tok:
        return None
    try:
        d = json.loads(store.decrypt_secret(tok, strict=True) or "{}")
        if d.get("exp", 0) <= int(time.time()):
            return None
        tag = _admin_session_tag(d.get("u"), bool(d.get("m")))
        if not tag or not hmac.compare_digest(tag, str(d.get("t") or "")):
            return None
        return d["u"]
    except Exception:
        return None


# Sent with every /ui response: the console must not be framed (clickjacking), and a
# response is never re-interpreted as another content type.
_UI_SEC_HEADERS = {"X-Frame-Options": "DENY",
                   "Content-Security-Policy": "frame-ancestors 'none'",
                   "X-Content-Type-Options": "nosniff",
                   "Referrer-Policy": "same-origin"}


def _cross_site(request: Request) -> bool:
    """True when the browser says this request was started by ANOTHER site. Fetch
    metadata first (every current browser sends it; `none` = typed URL/bookmark), else
    Origin/Referer against our own host. No header at all is not a browser context
    (curl, scripts) and passes — the session still gates those."""
    site = request.headers.get("sec-fetch-site")
    if site:
        return site not in ("same-origin", "none")
    src = request.headers.get("origin") or request.headers.get("referer")
    if not src:
        return False
    if src == "null":
        return True
    # A proxy chain appends to X-Forwarded-Host ("a, b"), so every entry counts as ours.
    hosts = [request.headers.get("host", "")] + request.headers.get("x-forwarded-host", "").split(",")
    own = {h.strip().lower() for h in hosts if h.strip()}
    return urlsplit(src).netloc.lower() not in own


def _cross_site_page(target: str) -> str:
    if _is_post_action(target):         # POST-only: no link can start it, none is offered
        return (f"<h2>Opened from another site</h2>"
                f"<p>This console link was opened from a different site and names an "
                f"action, which only runs from the console itself:</p>"
                f"<p><code>{_esc(target)}</code></p><p>{_btn('Dashboard', href='/ui')}</p>")
    return (f"<h2>Opened from another site</h2>"
            f"<p>This console link was opened from a different site. Actions here change "
            f"the gateway, so it only runs when you open it yourself:</p>"
            f"<p><code>{_esc(target)}</code></p>"
            f"<p>{_btn('Continue', href=target)} {_btn('Dashboard', href='/ui')}</p>")


async def _ui_guard(request: Request, call_next):
    """Guard for everything under /ui.

    1. Cross-site requests never reach a handler. About thirty console actions are
       plain GET links, and the session cookie alone does not stop a foreign page from
       firing them (bootstrap-open has no cookie at all). A foreign POST gets 403; a
       foreign GET gets a page whose same-origin link does it — so links from chat or
       mail still work, one click later.
    2. Without a valid admin session → login, but only once the gateway is locked (an
       admin credential exists)."""
    p = request.url.path
    if not p.startswith("/ui"):
        return await call_next(request)
    if _cross_site(request):
        if request.method in ("GET", "HEAD"):
            target = p + (f"?{request.url.query}" if request.url.query else "")
            resp = HTMLResponse(_page("Opened from another site", _cross_site_page(target),
                                      active="", nologin=True), status_code=403)
        else:
            resp = HTMLResponse("cross-site request refused", status_code=403)
    elif not p.startswith("/ui/login") and _ui_locked() and not _session_user(request):
        resp = RedirectResponse(f"/ui/login?next={quote(p)}", status_code=303)
    else:
        resp = await call_next(request)
    for k, v in _UI_SEC_HEADERS.items():
        resp.headers.setdefault(k, v)
    return resp


def _login_page(error: str = "", nxt: str = "/ui") -> str:
    err = f"<p class='bad'>{_esc(error)}</p>" if error else ""
    # Users exist but none can sign in (an old store.db — the editor no longer lets
    # the console get here): name the one way back in instead of a dead login form.
    stuck = ("" if _admin_credential_exists() else
             "<p class='bad'>No admin can sign in: users exist, but none of them is an enabled "
             "<b>admin</b> with a key, and no master key is set. Set <code>api_key: &lt;a long "
             "random key&gt;</code> in <code>config.yaml</code> (reloaded on save, no restart) "
             "and sign in with it.</p>")
    body = (f"<div style='max-width:360px;margin:8vh auto;text-align:left'>"
            f"<h2>AI-Hub login</h2><p class='hint'>Enter an <b>admin API key</b> to access the console.</p>"
            f"{stuck}{err}<form action='/ui/login' method='post'>"
            f"<input type='hidden' name='next' value='{_esc(nxt)}'>"
            f"{_field('admin key', _inp('key', '', placeholder='Bearer token', typ='password'))}"
            f"<div class='field'><label></label><div class='control'>{_btn('Sign in', submit=True)}</div></div>"
            f"</form></div>")
    return body


async def login_page(request: Request):
    if not _ui_locked():
        return RedirectResponse("/ui", status_code=303)
    nxt = request.query_params.get("next", "/ui")
    return HTMLResponse(_page("Login", _login_page(nxt=nxt), active="", nologin=True))


# Login guessing: failed attempts per client IP inside a sliding window. In memory on
# purpose (one instance; a restart forgetting them is harmless). Behind a reverse proxy
# every browser shares the proxy's IP, so a burst of typos there locks the form for
# everyone for the window — X-Forwarded-For is NOT used: it is the attacker's to choose.
_LOGIN_MAX_FAILS = 10
_LOGIN_WINDOW_S = 300
_LOGIN_MAX_IPS = 4096                     # bound on the table (oldest IP evicted first)
_login_fails: dict = {}                   # ip → [monotonic timestamps of failures]


def _login_recent(ip: str, now: float) -> list:
    stamps = [t for t in _login_fails.get(ip, []) if now - t < _LOGIN_WINDOW_S]
    if stamps:
        _login_fails[ip] = stamps
    else:
        _login_fails.pop(ip, None)
    return stamps


def _login_note_fail(ip: str, now: float) -> None:
    stamps = _login_recent(ip, now)
    _login_fails.pop(ip, None)                # re-insert → dict order = least recently failed first
    _login_fails[ip] = stamps + [now]
    while len(_login_fails) > _LOGIN_MAX_IPS:
        _login_fails.pop(next(iter(_login_fails)))


def _is_https(request: Request) -> bool:
    """Whether the browser reached us over TLS — directly, or through a proxy that says
    so. Trusting the header is safe here: a forged `https` only makes the cookie Secure,
    which hurts nobody but the forger."""
    proto = (request.headers.get("x-forwarded-proto") or "").split(",")[0].strip().lower()
    return request.url.scheme == "https" or proto == "https"


async def login_post(request: Request):
    ip = getattr(request.client, "host", None) or "?"
    now = time.monotonic()
    recent = _login_recent(ip, now)
    if len(recent) >= _LOGIN_MAX_FAILS:
        wait = max(1, int(_LOGIN_WINDOW_S - (now - recent[0])) + 1)
        logger.warning(f"ui: login from {ip} refused — {len(recent)} failures in "
                       f"{_LOGIN_WINDOW_S // 60} min")
        return HTMLResponse(_page("Login", _login_page(
            f"Too many failed sign-ins from this address — try again in {wait} s."),
            active="", nologin=True), status_code=429, headers={"Retry-After": str(wait)})
    f = await _form(request)
    key = (f.get("key", "") or "").strip()
    nxt = f.get("next", "/ui") or "/ui"
    admin = _resolve_admin(key)
    if not admin:
        _login_note_fail(ip, now)
        return HTMLResponse(_page("Login", _login_page("Invalid admin key.", nxt), active="", nologin=True),
                            status_code=401)
    _login_fails.pop(ip, None)
    resp = RedirectResponse(nxt if nxt.startswith("/ui") else "/ui", status_code=303)
    resp.set_cookie(_SESSION_COOKIE, _make_session(admin), max_age=_SESSION_TTL,
                    httponly=True, samesite="strict", secure=_is_https(request), path="/")
    logger.info(f"ui: admin '{admin['name']}' logged in")
    return resp


async def logout(request: Request):
    resp = RedirectResponse("/ui/login", status_code=303)
    resp.delete_cookie(_SESSION_COOKIE, path="/")
    return resp


# ── POST body parsing (no python-multipart) ─────────────────────────────────────

# A url-encoded console form is text typed or pasted by an admin — even a pasted
# workflow JSON is a few hundred KB. Uploads (meshes, audio, images) go through
# _multipart, which only the app-wide body cap (main `max_body_mb`) bounds.
_FORM_MAX_BYTES = 16 * 1024 * 1024


async def _form_raw(request: Request) -> str:
    """The url-encoded body, read with a byte cap WHILE it streams (413 past it) —
    `request.body()` would hold whatever arrives before anything could check it."""
    if not hasattr(request, "stream"):                   # a test stub with body() only
        return (await request.body()).decode("utf-8", "replace")
    buf = bytearray()
    async for chunk in request.stream():
        buf += chunk
        if len(buf) > _FORM_MAX_BYTES:
            raise HTTPException(413, f"form body exceeds {_FORM_MAX_BYTES // (1024 * 1024)} MB")
    return bytes(buf).decode("utf-8", "replace")


async def _form(request: Request) -> dict:
    raw = await _form_raw(request)
    return {k: v[-1] for k, v in parse_qs(raw, keep_blank_values=True).items()}


async def _form_multi(request: Request) -> dict:
    """Like _form(), but keeps EVERY value per key ({k: [v, …]}) — for handlers with
    checkbox lists (reasoning backends, user model grants) that _form would collapse."""
    raw = await _form_raw(request)
    return parse_qs(raw, keep_blank_values=True)


async def _multipart(request: Request) -> dict:
    ctype = request.headers.get("content-type", "")
    m = re.search(r"boundary=([^;]+)", ctype)
    if not m:
        return await _form(request)
    body = await request.body()
    delim = b"--" + m.group(1).strip().strip('"').encode()
    out: dict = {}
    for part in body.split(delim):
        part = part.strip(b"\r\n")
        if not part or part == b"--" or b"\r\n\r\n" not in part:
            continue
        head, _, content = part.partition(b"\r\n\r\n")
        head_s = head.decode("utf-8", "replace")
        nm = re.search(r'name="([^"]*)"', head_s)
        if nm:
            fn = re.search(r'filename="([^"]*)"', head_s)
            out[nm.group(1)] = content if fn else content.decode("utf-8", "replace")
            if fn:
                # The upload's own name, under a companion key (callers read fields by
                # name, and the prefix loops all filter by their own prefix). A mesh
                # upload needs it: the extension is what tells the API the file type —
                # the bytes of a .fbx and a .glb are both "some binary".
                out[nm.group(1) + "__filename"] = os.path.basename(fn.group(1).replace("\\", "/"))
    return out


# ── Discovery helpers (object_info → model dropdowns) ────────────────────────────

def _backend_url(name: str):
    for b in _comfy_backends():
        if b["name"] == name:
            return b["url"].rstrip("/")
    return None


def _is_model_field(options, current) -> bool:
    if not isinstance(options, list):                # numeric specs are dicts, not combos
        return False
    sample = [str(o) for o in (options[:8] if options else [])] + [str(current or "")]
    return any(s.lower().endswith(_MODEL_EXTS) for s in sample)


_OI_CACHE: dict = {}              # (backend, class) → (monotonic_ts, fields|None)
_OI_TTL = 300.0                   # node defs change rarely; 5 min keeps edits snappy
_OI_TTL_ERR = 60.0                # a FAILED fetch (backend down / class not installed) expires
                                  # fast: cached as None it silently turns every model dropdown in
                                  # the editor into a text box, so a RETURNING backend must not
                                  # stay invisible for the full TTL. Cost: one probe per minute.


def _oi_fields(spec: dict) -> dict:
    """One class's /object_info `input` spec → the editor's field widgets (combos,
    numeric constraints)."""
    fields = {}
    for section in ("required", "optional"):
        for fn, fspec in (spec.get(section) or {}).items():
            if not (isinstance(fspec, list) and fspec):
                continue
            if isinstance(fspec[0], list):                      # combo (old form) → options list
                fields[fn] = fspec[0]
            elif fspec[0] == "COMBO" and len(fspec) > 1 and isinstance(fspec[1], dict) \
                    and isinstance(fspec[1].get("options"), list):
                fields[fn] = list(fspec[1]["options"])          # combo (new form: ["COMBO", {options}])
            elif fspec[0] in ("FLOAT", "INT") and len(fspec) > 1 and isinstance(fspec[1], dict):
                c = fspec[1]                                    # numeric → discovery constraints
                fields[fn] = {"_num": fspec[0], "default": c.get("default"),
                              "min": c.get("min"), "max": c.get("max"), "step": c.get("step")}
    return fields


async def _fetch_oi_class(client, url: str, cls: str):
    """Fetch + parse one class's input spec from /object_info/{cls}."""
    try:
        r = await client.get(f"{url}/object_info/{cls}")
        if r.status_code != 200:
            return cls, None
        return cls, _oi_fields(r.json()[cls]["input"])
    except Exception:
        return cls, None


async def _object_info(backend_name: str, wf: dict, mapping: Optional[dict] = None,
                       fixed: Optional[list] = None) -> dict:
    """Per-class /object_info for loader, mapped AND pinned nodes. Any scalar field
    can need combo/numeric metadata, not only model-file loaders. Fetches uncached
    classes in parallel and caches them with a short TTL."""
    snap = _runpod_object_info(backend_name)
    if snap:
        # A RunPod endpoint has no /object_info to ask — its probe snapshot answers.
        classes = {n.get("class_type", "") for n in wf.values()}
        for m in (mapping or {}).values():
            cls = (wf.get((m or {}).get("node")) or {}).get("class_type", "")
            if cls:
                classes.add(cls)
        return {cls: _oi_fields((snap.get(cls) or {}).get("input") or {})
                for cls in classes if cls in snap}
    url = _backend_url(backend_name)
    if not url:
        return {}
    classes = {n.get("class_type", "") for n in wf.values()
               if any(h in (n.get("class_type", "") or "").lower() for h in _LOADER_HINTS)}
    bindings = list((mapping or {}).values()) + list(fixed or [])
    for m in bindings:                              # request fields and pins need widgets
        cls = (wf.get((m or {}).get("node")) or {}).get("class_type", "")
        if cls:
            classes.add(cls)
    classes.discard("")
    now = time.monotonic()
    out: dict = {}
    missing = []
    for cls in classes:
        hit = _OI_CACHE.get((backend_name, cls))
        if hit and now - hit[0] < (_OI_TTL if hit[1] is not None else _OI_TTL_ERR):
            if hit[1] is not None:
                out[cls] = hit[1]
        else:
            missing.append(cls)
    if missing:
        async with httpx.AsyncClient(timeout=8.0) as c:
            results = await asyncio.gather(*[_fetch_oi_class(c, url, cls) for cls in missing])
        for cls, fields in results:
            _OI_CACHE[(backend_name, cls)] = (now, fields)
            if fields is not None:
                out[cls] = fields
    return out


async def _editor_object_info(cands: list, wf: dict, mapping: Optional[dict]) -> tuple:
    """The node defs the mapping editor renders its widgets from, with a **fallback
    across the alias's own backends**.

    Every widget in the editor — the model dropdowns under Pinned values, the numeric
    bounds, the `▾ n` hints in Available fields — comes from `/object_info`, and the
    editor used to ask ONLY the first candidate. A first backend that is merely DOWN
    therefore degraded every one of those to a free-text box, silently: no error, just
    a text field where a model list belongs (measured 2026-09-02 on `Qwen BL` — its
    primary `dx10-02` was unreachable, so the two model pins, UNETLoader/LoaderGGUF,
    lost their dropdowns while the alias's healthy `k12-gpu` had the very same classes).
    The extra-backend tabs already borrow the primary's defs when they cannot answer
    (`oi_bn or oi`); this is the same courtesy in the other direction.

    All candidates are probed CONCURRENTLY, so a dead backend costs one timeout for the
    page, not one per backend, and the results warm `_OI_CACHE` for `_pinned_block`'s
    per-backend tabs. Returns `(oi, borrowed_from)` — `borrowed_from` names the backend
    whose defs stood in, and is None when the primary answered (the normal case)."""
    names = [str(c.get("backend") or "") for c in cands]
    fixed = cands[0].get("fixed") if cands else []
    ois = await asyncio.gather(*[_object_info(n, wf, mapping, fixed) for n in names])
    for i, (name, oi) in enumerate(zip(names, ois)):
        if oi:
            return oi, (None if i == 0 else name)
    return {}, None


def _detect_model_bindings(wf: dict, oi: dict) -> list:
    out = []
    for nid, n in wf.items():
        opts_by_field = oi.get(n.get("class_type", ""), {})
        for fn, val in (n.get("inputs") or {}).items():
            opts = opts_by_field.get(fn)
            if opts is not None and _is_model_field(opts, val):
                out.append({"node": nid, "field": fn, "value": val})
    return out


def _num_input(name: str, value, spec: dict) -> str:
    """<input type=number> with discovery default/min/max/step (e.g. LoRA strength,
    steps, cfg). Falls back to the field's default when no value is set."""
    cur = value if value not in (None, "") else spec.get("default")
    attrs = "".join(f' {k}="{_esc(spec[k])}"' for k in ("min", "max", "step") if spec.get(k) is not None)
    return f'<input type="number" name="{_esc(name)}" value="{_esc("" if cur is None else cur)}"{attrs}>'


def _value_control(name: str, node: str, field: str, value, wf: dict, oi: dict) -> str:
    """Render a pinned field's combo, bounded number, true/false, image slot or text.
    Unlisted combo values stay selected and visible instead of being replaced."""
    cls = wf.get(node, {}).get("class_type", "")
    file_val = (wf.get(node, {}).get("inputs") or {}).get(field)
    cur = value if value is not None else file_val
    opts = oi.get(cls, {}).get(field)
    if isinstance(opts, dict) and opts.get("_num"):       # FLOAT/INT with discovery bounds
        return _num_input(name, cur, opts)
    if adapters.is_img_loader_class(cls) and field == "image":
        # A request image is an image SLOT (Request fields); a pin is the admin's fixed
        # value — the 8×8 placeholder or one of the workflow's own files.
        o = [(adapters.PLACEHOLDER_SENTINEL, "8×8 placeholder (always)")]
        if cur and cur != adapters.PLACEHOLDER_SENTINEL:
            o.append((cur, cur))
        return _select(name, o, cur)
    if isinstance(opts, list):
        o = list(opts)
        present = any(str(cur) == str(v) for v in o)
        stale = bool(o) and not present
        if not present:
            o.insert(0, "" if cur is None else cur)
        flag = ' <span class="bad">(stale)</span>' if stale else ""
        return _select(name, o, cur) + flag
    if isinstance(file_val, bool):
        return _select(name, ["true", "false"], str(cur).lower())
    return _inp(name, "" if cur is None else cur)


def _is_int_field(wf: dict, node: str, field: str) -> bool:
    v = (wf.get(node, {}).get("inputs") or {}).get(field)
    return isinstance(v, int) and not isinstance(v, bool)


def _dice_box(name: str, on: bool, title: str) -> str:
    """🎲 checkbox of an int pin / request field (adapters.random_seed draws per job).
    Rendered on every int row, so a Save reads "absent" as "off"."""
    return (f' <label class="rnd" title="{_esc(title)}"><input type="checkbox" class="rnd" '
            f'name="{_esc(name)}"{" checked" if on else ""}> 🎲 random</label>')


# ── Tab: Backends ───────────────────────────────────────────────────────────────
#
# Backends v2 phase 5a: ONE table of backends (store rows) on the left — no buttons in it,
# one coloured symbol per facet — and the selected backend on the right as tabs: General
# (the row: name, address, host limits, GPU policy) and one tab per facet, each its OWN
# form with its own Save. Live while a backend is open: every form sits in a
# [data-live-skip] subtree, the read-only status blocks stay outside it (keyed), so the
# table and the status lines keep updating under an editor the morph never touches.

# The type labels the table, the tab captions and the "+" select show.
_FACET_TYPE_LABEL = {"openai": "OpenAI", "anthropic": "Anthropic", "comfyui": "ComfyUI",
                     "runpod": "RunPod", "arliai": "ArliAI", "nanogpt": "NanoGPT",
                     "venice": "Venice", "wiro": "wiro", "lulabs": "LU Labs",
                     "meshy": "Meshy", "tripo": "Tripo"}


def _facet_types() -> tuple:
    """Every facet type the console can add, in the "+" select's order. Every cloud kind
    comes from adapters.CLOUD_MODULES, so a new one appears without touching this."""
    return ("openai", "anthropic", "comfyui", "runpod", *adapters.CLOUD_MODULES)


def _facet_type_label(t: str) -> str:
    return _FACET_TYPE_LABEL.get(t or "openai", str(t or "openai"))


# Facet field groups: what one facet tab's form renders, and therefore what
# backend_save may read. A field the form does not render is NOT submitted, and
# backend_save reads an absent field as "cleared" — so the form posts the list of groups
# it carries (hidden "groups") and the save touches only those; every other stored value
# is kept as it is. "managed" (the managed-host attachment: host, remote_port,
# local_port, svc_*, and the tunnel url) is rendered only for a facet ATTACHED to a
# managed host (phase 5b; its hidden host_managed keeps the attachment). "power" is
# never a facet tab's group since phase 5b — the Power tab owns it
# (/ui/backends/power-save) — so a POST naming its groups never carries it.
# A POST without "groups" carries every group (the pre-phase-5 contract: one form with
# every field — tests and scripts post that way), "power" included.
_FACET_GROUPS = ("core", "models", "llm", "sampling", "comfy", "cloud", "arliai",
                 "runpod", "anthropic", "power", "managed")


def _facet_managed(fac: dict) -> bool:
    """A facet attached to a managed host: its 'host' FIELD names one (its tunnel url,
    remote/local port and service fields then belong to that attachment)."""
    h = str(fac.get("host") or "").strip()
    return bool(h) and h in (_managed_host_entries() or {})


def _facet_groups(fac: dict) -> tuple:
    """The field groups the facet tab renders for this facet: 'managed' only for a
    facet attached to a managed host, never 'power' (the Power tab's)."""
    t = fac.get("type", "openai")
    g = ["core", "models"]
    if t == "openai" or t in adapters.DYNAMIC_CATALOG_TYPES:
        g += ["llm", "sampling"]
    if t == "comfyui":
        g.append("comfy")
    if t in adapters.CLOUD_TYPES:
        g.append("cloud")
    if t == "arliai":
        g.append("arliai")
    if t == "runpod":
        g.append("runpod")
    if t == "anthropic":
        g.append("anthropic")
    # the service on a managed host (remote port, the command service's fields); the
    # power control is the Power tab's — a facet form never carries it, so a facet Save
    # keeps whatever is stored there
    if _facet_managed(fac):
        g.append("managed")
    return tuple(g)


def _posted_groups(f: dict) -> set:
    """The groups a backend Save carries: the posted 'groups' list ('core' always,
    'power' never — the Power tab's own Save writes it, with its one-facet rule); every
    group when the POST names none (see _FACET_GROUPS)."""
    if "groups" not in f:
        return set(_FACET_GROUPS)
    return ({g for g in str(f.get("groups") or "").split() if g in _FACET_GROUPS}
            - {"power"}) | {"core"}


def _tab_key(fac: dict) -> str:
    return f'f:{fac.get("type", "openai")}:{fac.get("name", "")}'


def _bk_href(row: str, tab: str = "", msg: str = "") -> str:
    """The Backends page with backend 'row' open (tab 'tab' first, a message)."""
    q = f"/ui/backends?b={_q(row)}" if row else "/ui/backends"
    if row and tab:
        q += f"&tab={_q(tab)}"
    if msg:
        q += ("&" if row else "?") + "msg=" + _q(str(msg)[:600])
    return q


def _facet_row(bid: str) -> Optional[str]:
    """The row (backend) facet 'type:name' is in, None when there is none."""
    if not bid or not store.is_active():
        return None
    name, typ = _parse_bid(bid)
    try:
        return store.backend_host_of(name, typ)
    except Exception as e:                              # noqa: BLE001 — a redirect, not the op
        logger.warning(f"ui: backend row unreadable: {type(e).__name__}")
        return None


def _facet_back(bid: str, msg: str = "") -> RedirectResponse:
    """A facet action's redirect: back to its backend and its tab."""
    row = _facet_row(bid)
    name, typ = _parse_bid(bid) if bid else ("", "")
    return RedirectResponse(_bk_href(row or "", f"f:{typ}:{name}" if row else "", msg),
                            status_code=303)


def facet_state(b: dict) -> tuple:
    """The ONE place a facet's colour is decided: its live summary → (state, reason),
    state "ok" | "bad" | "off" | "warn". Transitional states first (warn): draining, a
    power action running or the device starting, off, hung or held off by the power
    control, an executor stuck, a quarantine for any alias. Then "off" = not enabled,
    "bad" = enabled but not healthy, "ok" = enabled and healthy. Pure."""
    pw = b.get("power") if isinstance(b.get("power"), dict) else {}
    st = str(pw.get("state") or "") if pw else ""
    if b.get("draining"):
        return "warn", f"draining · {int(b.get('inflight') or 0)} in-flight"
    if pw and (pw.get("running") or st in power.RUNNING or st == power.STARTING):
        return "warn", "power: " + _POWER_BADGE.get(st, (st or "action running", ""))[0]
    if pw and st in (power.OFF, power.HUNG):
        return "warn", "power: " + _POWER_BADGE[st][0]
    if pw and pw.get("held"):
        return "warn", "held off by the power control"
    if b.get("exec_stuck"):
        return "warn", "executor stuck"
    qs = [q for q in (b.get("quarantined") or []) if isinstance(q, dict)]
    if qs:
        return "warn", "quarantined for " + ", ".join(str(q.get("alias")) for q in qs)
    if not b.get("enabled"):
        return "off", "disabled — not in routing"
    if not b.get("healthy"):
        err = b.get("error") if isinstance(b.get("error"), dict) else {}
        label = _DOWN_BADGE.get(err.get("kind") or "", ("down", ""))[0]
        detail = str(err.get("detail") or "")
        return "bad", label + (f" · {detail}" if detail else "")
    return "ok", "healthy"


# The managed-host symbol of the table (one dot before the facets): (state, colour)
# per controller phase — running = green, off = grey, failed = red, everything else
# (starting, stopping, an op in flight) yellow.
_HOST_RUNNING = ("syncing", "ready")          # hostctl._SYNC_PHASES: the service is up


def host_state(v) -> tuple:
    """The ONE place a managed host's table colour is decided: its view (main.host_view,
    None when there is none) → (state, reason), state "ok" | "bad" | "off" | "warn" —
    the facet palette. An op in flight is "warn" whatever the phase (a Start is still
    'off' until its create); failed or undriven (host_error) is "bad"; off is "off";
    syncing/ready is "ok"; every other phase (creating … starting, draining …
    deleting) is "warn". The reason is the phase (+ the op). Pure."""
    if not isinstance(v, dict):
        return "off", "no controller state"
    phase = str(v.get("phase") or "off")
    op = v.get("op")
    why = phase + (f" · {op}" if op else "")
    if phase == "failed" or v.get("host_error"):
        return "bad", why + (f" · {v.get('host_error')}" if v.get("host_error") else "")
    if op:
        return "warn", why
    if phase == "off":
        return "off", why
    if phase in _HOST_RUNNING:
        return "ok", why
    return "warn", why


def _host_symbol(name: str, v) -> str:
    """The managed host itself in the table: a dot + 'host', before the facets."""
    st, why = host_state(v)
    return (f'<span class="ffacet {st}" title="{_esc(f"managed host {name}: {why}")}" '
            f'data-state="{st}">host</span>')


def _facet_eff_url(fac: dict, row: dict) -> str:
    """The url a facet runs with: its stored one, else the one its row's address
    derives (store.derive_facet_url) — "" when it has none."""
    u = str(fac.get("url") or "").strip()
    return u or store.derive_facet_url(str((row or {}).get("address") or ""),
                                       fac.get("type", "openai"))


def _power_facets(row: dict) -> list:
    """The facets the Power tab may switch: those with a LAN/local url
    (adapters.is_lan_url of the effective url) that are NOT attached to a managed host
    (a rented VM has no hardware to switch) — plus any facet that already carries
    `power_ssh`, so its settings can still be seen and cleared after its url changed.
    Sorted like the tabs."""
    out = []
    for f in sorted(row.get("facets") or [], key=lambda x: (str(x.get("type")), str(x.get("name")))):
        has = bool(str(f.get("power_ssh") or "").strip())
        if has or (not _facet_managed(f) and adapters.is_lan_url(_facet_eff_url(f, row))):
            out.append(f)
    return out


def _power_carrier(row: dict) -> Optional[dict]:
    """The facet the power control is configured on (power_ssh set), None without one."""
    return next((f for f in _power_facets(row) if str(f.get("power_ssh") or "").strip()), None)


def _mhost_row(name: str) -> Optional[str]:
    """The backend row that IS managed host 'name' — by its `managed` link, never by
    name (a row may be suffixed -2); None when there is none."""
    if not name or not store.is_active():
        return None
    try:
        rows = store.backend_host_summaries()
    except Exception as e:                              # noqa: BLE001 — a redirect, not the op
        logger.warning(f"ui: backend rows unreadable: {type(e).__name__}")
        return None
    return next((r["name"] for r in rows if r.get("managed") == name), None)


def _mhost_back(name: str, msg: str) -> RedirectResponse:
    """A managed-host action's answer → that host's backend, Managed host tab (the plain
    Backends page when no row is linked to it)."""
    row = _mhost_row(name)
    if row:
        return RedirectResponse(_bk_href(row, "managed", msg), status_code=303)
    return RedirectResponse("/ui/backends?msg=" + _q(str(msg)[:600]), status_code=303)


def _facet_facts(b: dict) -> list:
    """The facet's facts as plain text pieces — the table symbol's tooltip and the facet
    tab's status line: url, models, what is loaded, flags, sampling, fail rates,
    quarantine, filter counts, credits/billing, RunPod workers/probe, the last restart."""
    out = [str(b.get("url") or "(no url)"), f"{b.get('models', 0)} models"]
    if isinstance(b.get("loaded"), list):
        out.append("loaded " + _loaded_text(b["loaded"], html=False))
    out += [fl for fl in ("chat_only", "serverless_only", "local", "paid") if b.get(fl)]
    if b.get("sampling_defaults"):
        out.append("sampling " + _sampling_text(b["sampling_defaults"]))
    # Two rates, never merged: "conn" says the backend keeps falling over, "exec" says
    # it is up and burning every job handed to it.
    if b.get("fail_rate") is not None:
        fr = f"fail_rate conn {b['fail_rate']:.2f} ({b.get('gen_fails')}/{b.get('gen_attempts')})"
        if b.get("exec_fail_rate") is not None:
            fr += f" · exec {b['exec_fail_rate']:.2f} ({b.get('exec_fails')}/{b.get('gen_attempts')})"
        out.append(fr)
    for q in (b.get("quarantined") or []):
        if isinstance(q, dict):
            out.append(f"⚠ quarantined for {q.get('alias')} "
                       f"({max(1, int(q.get('for_s') or 0) // 60)} min left, "
                       f"{q.get('fails')} execution failures)")
    mf = b.get("models_filtered")
    if isinstance(mf, dict) and mf.get("kept") is not None:
        out.append(f"filtered {mf.get('kept')}/{mf.get('total')}")
    if b.get("models_added"):
        out.append("+ listed manually: " + ", ".join(str(x) for x in b["models_added"]))
    if b.get("credits") is not None:
        cr = f"credits {b['credits']}"
        if b.get("credits_at"):
            cr += f" ({_age(b['credits_at'])} ago)"
        out.append(cr)
    if b.get("type") == "venice" or b.get("billing") is not None:
        out.append(_billing_summary(_backend_billing(b)))
    sides = _side_fact(b)
    if sides:
        out.append(sides)
    rpd = b.get("runpod") or {}
    if rpd:
        pr = rpd.get("probe") or {}
        st = pr.get("state")
        rpi = (f"workers {rpd.get('workers_running') or 0} running / "
               f"{rpd.get('workers_idle') or 0} idle"
               + (f", max {rpd['workers_max']}" if rpd.get("workers_max") is not None else "")
               + f" · queue {rpd.get('in_queue') or 0}")
        if st == "ok":
            rpi += f" · probed {pr.get('worker_version') or '?'}"
            if pr.get("at"):
                rpi += f" ({_age(pr['at'])} ago)"
        elif st == "running":
            rpi += " · probing…"
        elif st == "failed":
            rpi += f" · probe failed: {str(pr.get('error') or '')[:160]}"
        else:
            rpi += " · not probed — node types and models unknown until Probe"
        out.append(rpi)
    if b.get("last_restart_result"):
        out.append(f"restart: {b['last_restart_result']}")
    return [str(x) for x in out if x]


def _catalog_sides(b: dict) -> Optional[tuple]:
    """A composite account's (NanoGPT, Venice, wiro, LU Labs) per-side model counts of the
    last published snapshot, (chat, media) — None for every other facet. The account is
    ONE facet (one id, one key, one cap); only the console tells its two sides apart."""
    s = b.get("catalog_sides") if b.get("type") in adapters.DYNAMIC_CATALOG_TYPES else None
    if not isinstance(s, dict):
        return None
    return int(s.get("chat") or 0), int(s.get("media") or 0)


def _side_fact(b: dict) -> str:
    sides = _catalog_sides(b)
    return f"chat {sides[0]} models · media {sides[1]} models" if sides else ""


def _side_badges(b: dict) -> str:
    """The status block's per-side line: one badge per side, so "chat works, media
    catalog empty" (or the reverse) is visible at a glance. An empty side of a healthy
    account is a warning; an unhealthy one has no snapshot to show at all."""
    sides = _catalog_sides(b)
    if sides is None:
        return ""
    def one(label, n):
        kind = "ok" if n else ("warn" if b.get("healthy") else "muted")
        return _badge(f"{label}: {n} model{'' if n == 1 else 's'}", kind,
                      f"{label} side — ids the last catalog snapshot published")
    return (f'<p class="fsides" style="margin:2px 0">{one("Chat", sides[0])}'
            f'{one("Media", sides[1])}</p>')


def _facet_symbol(b: Optional[dict], fac: dict, named: bool = False) -> str:
    """One facet in the table: the short type label on a sign filled in its state
    colour (+ the facet's name when 'named' — the row has two facets of that type),
    its state and facts in the tooltip. 'b' = the live summary (None: not live yet —
    grey)."""
    if b is None:
        st, why, facts = "off", "not live yet", []
    else:
        (st, why), facts = facet_state(b), _facet_facts(b)
    tip = " · ".join([f"{fac.get('name')} ({fac.get('type', 'openai')}): {why}"] + facts)
    text = _facet_type_label(fac.get("type", "openai"))
    if named:
        text += f" · {fac.get('name')}"
    return f'<span class="ffacet {st}" title="{_esc(tip)}" data-state="{st}">{_esc(text)}</span>'


def _backends_table(rows: list, bmap: dict, sel: str, hviews: Optional[dict] = None) -> str:
    """The ONE backend table: name (+ label) | address | facets. No buttons, no forms —
    selecting is a plain link on the name, stretched over the row by CSS (a.rowlink);
    the facet cell carries the same link, above the stretch, so its tooltips stay
    reachable. A managed host's row shows the host itself first (_host_symbol over
    'hviews' {managed name: view}). Rows keyed for the live morph."""
    hviews = hviews or {}
    if not rows:
        return "<p class='muted' data-k='backends-none'>No backends.</p>"
    trs = ""
    for r in sorted(rows, key=lambda x: str(x.get("name") or "").lower()):
        name = str(r.get("name") or "")
        href = _esc(_bk_href(name))
        lab = f' <span class="muted">{_esc(r.get("label"))}</span>' if r.get("label") else ""
        mg = (" " + _badge("managed", "muted", f"managed host {r.get('managed')}")
              if r.get("managed") else "")
        facets = sorted(r.get("facets") or [], key=lambda f: (str(f.get("type")), str(f.get("name"))))
        per_type: dict = {}
        for f in facets:
            t = str(f.get("type", "openai"))
            per_type[t] = per_type.get(t, 0) + 1
        dots = ("".join(_facet_symbol(bmap.get(_bid(f)), f,
                                      named=per_type[str(f.get("type", "openai"))] > 1)
                        for f in facets)
                or '<span class="muted">no facets</span>')
        states = [facet_state(bmap[_bid(f)])[0] if bmap.get(_bid(f)) is not None else "off"
                  for f in facets]
        if r.get("managed"):
            dots = _host_symbol(str(r["managed"]), hviews.get(r["managed"])) + dots
            states.append(host_state(hviews.get(r["managed"]))[0])
        worst = min((_STATE_RANK.get(s, 3) for s in states), default=len(_STATE_RANK))
        # the filter reads the row's text + data-ft: facet names a sign does not show
        ft = " ".join(f"{f.get('name')} {f.get('type', 'openai')}" for f in facets)
        addr = str(r.get("address") or "")
        asv = _addr_sort_value(addr)
        asv = f' data-sv="{asv}"' if asv is not None else ""
        trs += (f'<tr class="brow{" sel" if name == sel else ""}" data-k="brow-{_esc(name)}" '
                f'data-ft="{_esc(ft)}">'
                f'<td><a class="rowlink" href="{href}">{_esc(name)}</a>{lab}{mg}</td>'
                f'<td class="addr"{asv}>{_esc(addr).replace(".", ".<wbr>")}</td>'
                f'<td data-sv="{worst}"><a class="fdots" href="{href}" tabindex="-1">{dots}</a></td></tr>')
    return ('<input id="sf" class="box tfilter" data-fk="backends" autocomplete="off" '
            'oninput="sfRun()" placeholder="filter backends…" aria-label="filter backends">'
            '<table class="btable sortable filterable" data-sk="backends"><tr><th>name</th>'
            f'<th>address</th><th title="worst state first">facets</th></tr>{trs}</table>')


# Sort value of a row's facet cell: its WORST state first (bad, warn, ok, off; a row
# without facets last) — the rows that need attention come to the top.
_STATE_RANK = {"bad": 0, "warn": 1, "ok": 2, "off": 3}


def _addr_sort_value(addr: str) -> Optional[int]:
    """A numeric sort value for an IPv4 address (with an optional :port), so .9 sorts
    before .10; None for a hostname — that cell sorts by its text, after every IP."""
    m = re.fullmatch(r"(\d{1,3})\.(\d{1,3})\.(\d{1,3})\.(\d{1,3})(?::(\d{1,5}))?", addr.strip())
    if not m or any(int(x) > 255 for x in m.groups()[:4]):
        return None
    ip = 0
    for x in m.groups()[:4]:
        ip = ip * 256 + int(x)
    return ip * 65536 + int(m.group(5) or 0)


def _scope_ids(markup: str, pfx: str) -> str:
    """Prefix the ids _field derives ('fld-<name>', their labels and hints): the detail
    pane holds several forms posting the same field names, and a repeated id would point
    every label at the first form's input."""
    return re.sub(r'\b(id|for|aria-describedby)="fld-',
                  lambda m: f'{m.group(1)}="{pfx}-fld-', markup)


def _pid(s: str) -> str:
    """A short id-safe token for a tab key / row name."""
    return hashlib.sha1(str(s).encode()).hexdigest()[:10]


# A ComfyUI backend on a managed host: bootstrap input directory, filled in where
# the form left it blank. It resolves normal uploaded file paths.
_MANAGED_COMFY_DIRS = {"comfy_input_dir": "/home/ubuntu/ComfyUI/input"}


def _managed_host_entries() -> Optional[dict]:
    """The managed hosts a backend may attach to — the STORE entries (a controller kept
    past its deleted entry runs nothing new). None when the store cannot say: a Save
    must then refuse rather than guess whether the chosen host exists."""
    if not store.is_active():
        return {}
    try:
        return store.get_managed_hosts()
    except Exception as e:
        logger.warning(f"ui: managed hosts unreadable: {type(e).__name__}")
        return None


def _power_fields_html(src: dict) -> str:
    """The power control's three fields (power.py) — inside the Power tab's form
    (POST /ui/backends/power-save). 'src' = the facet that carries them (or a refused
    Save's typed values)."""
    g = lambda k: str(src.get(k) if src.get(k) is not None else "")
    return (_field("power ssh", _inp("power_ssh", g("power_ssh"), placeholder="root@gpu-host"),
                   hint="<code>user@host</code> the gateway runs the host script as. Blank = "
                        "no power control for this backend.")
            + _field("power ssh port", _inp("power_ssh_port", g("power_ssh_port"),
                                            placeholder="22", typ="number"))
            + _field("power script", _inp("power_script", g("power_script"),
                                          placeholder="/usr/local/sbin/egpu-power"),
                     hint="The script's path on that host — only used to show the "
                          "<code>authorized_keys</code> line below; the gateway never sends it."))


# The Power tab's explanation — its last line, small print under the key block.
_POWER_NOTE = ("<p class='pane-note' data-k=\"pnote\">The gateway sends only <code>status --json</code>, "
               "<code>off --stop-ct --json</code> and <code>on --start-ct --json</code> — the "
               "host's <code>authorized_keys</code> forces its script on the key, so the key can "
               "run nothing else. <b>Switch off</b> drains the facet (new jobs that could only "
               "run here are refused, running and already queued ones finish), disables it and "
               "runs <code>off</code>; the status strip at the top says when the power may be "
               "cut. Contract: README → Backend power control.</p>")


def _power_keys_block(src: dict, oid: str) -> str:
    """The Power tab's key block (outside its form, live): for a SAVED facet with
    `power_ssh` its key, the authorized_keys line to install on the host (copy button)
    and the host-key pin (Fetch → compare → Confirm). The buttons are POSTs on the
    page's action form (`form=gw-act`). Never generates or connects. Keyed by the
    facet id: keys and pins belong to the facet (backend id), not to the tab."""
    g = lambda k: str(src.get(k) if src.get(k) is not None else "")
    st = _power_setup(oid) if oid else None
    k = f"pkeys-{_esc(oid)}"
    if not st:
        hint = ("Save with <b>power ssh</b> set — the key and the host-key pin appear here "
                "afterwards." if not oid or not g("power_ssh") else
                "Save first — the key and the host-key pin follow the saved settings.")
        return f'<div data-k="{k}"><p class="hint">{hint}</p></div>'
    bq = _q(oid)
    pub = str(st.get("public_key") or "")
    line = str(st.get("line") or "")
    rows = []
    if pub:
        rows.append(f"<p class='hint'>Public key (<code>{_esc(st.get('key_file'))}</code>):</p>"
                    f'<pre class="tlog">{_esc(pub)}</pre>')
        if line:
            rows.append("<p class='hint'>Append this ONE line to the <code>authorized_keys</code> "
                        f"of <code>{_esc(st.get('target'))}</code> on the host:</p>"
                        f'<div class="codebox"><pre class="tlog">{_esc(line)}</pre>'
                        "<button type='button' class='btn secondary sm' "
                        f'data-copy="{_esc(line)}">Copy line</button></div>')
        else:
            rows.append("<p class='hint'>Set <b>power script</b> to see the "
                        "<code>authorized_keys</code> line.</p>")
    elif st.get("generating"):
        rows.append("<p class='hint'>Generating the key… reload in a moment.</p>")
    else:
        rows.append("<div class=\"pinrow\"><p class='hint'>No key yet.</p><div class=\"tacts\">"
                    + _btn("Generate key", f"/ui/backends/power-key?id={bq}", "secondary",
                           sm=True, title="Create this facet's ed25519 key (once)")
                    + "</div></div>")
    # the pin state and its action on ONE line (.pinrow); a fetched key + Confirm below
    if st.get("pinned_fp"):
        pin = f"<p class='hint'>Host key <code>{_esc(st['pinned_fp'])}</code> pinned.</p>"
    elif st.get("pin_stale"):
        pin = (f"<p class='bad'>The host key is pinned for <code>{_esc(st['pin_stale'])}"
               "</code>, not this host — fetch and confirm it again.</p>")
    else:
        pin = "<p class='hint'>No host key pinned yet — actions are refused until it is.</p>"
    acts = _btn("Fetch host key", f"/ui/backends/power-scan?id={bq}", "secondary", sm=True,
                title="ssh-keyscan the host and show its fingerprint (nothing trusted yet)")
    rows.append(f'<div class="pinrow">{pin}<div class="tacts">{acts}</div></div>')
    fp = str(st.get("scanned_fp") or "")
    if fp:
        conf = _btn("Confirm fingerprint", f"/ui/backends/power-pin?id={bq}&fp={_q(fp)}",
                    "secondary", sm=True, title="Trust this host key for the power control",
                    confirm=f"Pin host key {fp}? Only if the host shows exactly this "
                            "fingerprint.")
        rows.append(f"<div class=\"pinrow\"><p class='hint'>Fetched host key: <code>{_esc(fp)}"
                    "</code> — compare it with <code>ssh-keygen -lf "
                    "/etc/ssh/ssh_host_ed25519_key.pub</code> on the host before confirming.</p>"
                    f'<div class="tacts">{conf}</div></div>')
    return f'<div data-k="{k}"><div class="grouphdr">Key and host key</div>' + "".join(rows) + "</div>"


def _sampling_text(d) -> str:
    """Stored sampling defaults → the editor's textarea value (JSON, blank if unset)."""
    return json.dumps(d, ensure_ascii=False) if isinstance(d, dict) and d else ""


def _filter_badge(mf) -> str:
    """The `models_allow`/`models_deny` verdict as a badge, from the backend summary's
    `models_filtered` = {kept, total} (present only where a filter is configured).

    Two states, because they need different reactions: a filter that trimmed the list is
    working as intended (discreet), while a filter that matched NOTHING leaves the
    backend healthy, discovered and routing nothing at all — which no other signal in
    this list shows. Absent/malformed key = nothing rendered: the summary comes from the
    live gateway, which may not carry it yet."""
    if not isinstance(mf, dict):
        return ""
    try:
        kept, total = int(mf.get("kept")), int(mf.get("total"))
    except (TypeError, ValueError):
        return ""
    if kept == 0:
        return _badge("0 models — filter matches nothing", "bad",
                      f"model whitelist/blacklist active: none of the {total} discovered "
                      "models match — the backend stays healthy but routes nothing")
    if kept < total:
        return _badge(f"filtered {kept}/{total}", "muted", "model whitelist/blacklist active")
    return ""


def _extras_badge(ids) -> str:
    """The summary's `models_added` as a badge — the ids `models_extra` actually put
    into the routing table, added by hand because the backend serves them without
    listing them. (The config string itself travels as `models_extra`, for the form.)

    Rendered because the addition is as invisible as the filter and fails the same
    silent way from the other side: a typo'd id stays in the routing table forever,
    healthy-looking, and every call to it dies at the backend with a model error that
    names the gateway's own configuration nowhere. Seeing the exact strings in the
    backend list is what makes that a five-second check."""
    if not isinstance(ids, (list, tuple)) or not ids:
        return ""
    names = ", ".join(str(x) for x in ids)
    return _badge(f"+{len(ids)} listed manually", "muted",
                  f"models_extra (served but not listed by the backend): {names}")


def _loaded_text(loaded, html: bool = True) -> str:
    """The summary's `loaded` list (llama-swap `/running`): model names, with the kind
    when it is not chat and the state when it is not ready — the two things that decide
    whether a `current` call can use the model. `""` when the key is absent (not a
    llama-swap backend, or down), 'nothing loaded' for an empty list.

    `html=False` returns plain text for the Backends list, whose sub line `_item`
    ESCAPES — markup there would show up as literal tags."""
    if not isinstance(loaded, list):
        return ""
    if not loaded:
        return "<span class='muted'>nothing loaded</span>" if html else "nothing loaded"
    parts = []
    for e in loaded:
        if not isinstance(e, dict):
            continue
        tags = [t for t in ((e.get("kind") if e.get("kind") != "chat" else ""),
                            (e.get("state") if e.get("state") != "ready" else "")) if t]
        name = str(e.get("model", ""))
        if not html:
            parts.append(name + (f" ({', '.join(tags)})" if tags else ""))
            continue
        extra = f" <span class='muted'>({_esc(', '.join(tags))})</span>" if tags else ""
        parts.append(f"<b>{_esc(name)}</b>{extra}")
    return ", ".join(parts)


def _bid(b: dict) -> str:
    """Stable backend id = type:name (so LLM + ComfyUI may share a name)."""
    return f'{b.get("type", "openai")}:{b["name"]}'


def _parse_bid(s: str) -> tuple:
    """'type:name' → (name, type). Bare value (legacy) → (value, 'openai')."""
    t, sep, n = s.partition(":")
    return (n, t) if sep else (s, "openai")


async def backends_page(request: Request):
    return await _backends_view(request.query_params)


def _scan_panel(st: dict) -> str:
    """Scan network: progress while it runs, one row per finding when done. Keyed
    `data-sk="scan"` so the live morph treats it as one logical table."""
    head = '<div class="grouphdr">Scan network</div>'
    cidrs = ", ".join(st.get("cidrs") or []) or "—"
    ports = ", ".join(str(p) for p in (st.get("ports") or [])) or "—"
    if st.get("running"):
        return (f'<div data-sk="scan">{head}<p class="hint">Scanning {_esc(cidrs)} on ports '
                f'{_esc(ports)} … <b>{st.get("hosts_done", 0)} / {st.get("hosts_total", 0)}</b> hosts</p></div>')
    notes = ""
    if st.get("no_range"):
        notes += ("<p class='bad'>No address range: this host reports no IPv4 subnet (no <code>ip</code> "
                  "command?) and <b>scan_cidrs</b> in the <a href='/ui/server?sub=runtime'>Server tab</a> is blank.</p>")
    if st.get("error"):
        notes += f"<p class='bad'>Scan failed: {_esc(st['error'])}</p>"
    if st.get("truncated"):
        notes += ("<p class='bad'>Range cut at 1024 hosts — narrow <b>scan_cidrs</b> "
                  "(<a href='/ui/server?sub=runtime'>Server tab</a>) to scan the rest.</p>")
    rows = ""
    for f in st.get("findings") or []:
        who = _esc(f.get("hostname") or f["host"])
        ip = f" <span class='muted'>{_esc(f['host'])}</span>" if f.get("hostname") else ""
        if f.get("needs_key"):
            detail = "needs api key"
        elif f.get("models") is not None:
            detail = f"{f['models']} models"
        else:
            detail = ""
        act = (f"<span class='muted'>registered as <b>{_esc(f['known_as'])}</b></span>"
               if f.get("known_as") else _scan_add_link(f))
        rows += (f"<tr><td>{who}{ip}</td><td>{f['port']}</td>"
                 f"<td>{_type_badge(f['type'])} {_esc(f['flavor'])}</td>"
                 f"<td>{_esc(detail)}</td><td>{act}</td></tr>")
    if st.get("hosts_total") and not rows and not st.get("error"):
        rows = "<tr><td colspan='5' class='muted'>nothing found</td></tr>"
    table = (f"<table><tr><th>host</th><th>port</th><th>type</th><th></th><th></th></tr>{rows}</table>"
             if rows else "")
    done = (f"<p class='hint'>Last scan: {_esc(cidrs)} on ports {_esc(ports)}, "
            f"{st.get('hosts_total', 0)} hosts.</p>" if st.get("hosts_total") else
            "<p class='hint'>Finds llama-swap / llama.cpp / vLLM / Ollama / ComfyUI servers on this "
            "host's subnet and offers each as a pre-filled backend form. Nothing is added by itself.</p>")
    return f'<div data-sk="scan">{head}{done}{notes}{table}</div>'


async def backend_scan(request: Request):
    """Backends tab → Scan network: start one scan (no-op while one runs), back to the tab."""
    _scan_start()
    return RedirectResponse("/ui/backends", status_code=303)


def _host_is_shared(members: list) -> bool:
    """A box where an LLM and a ComfyUI backend contend for one GPU. Derived from the
    LIVE backend list wherever it is needed (form, panel, save) — never round-tripped
    through the form: a backend added or removed between render and Save would
    otherwise flip which value counts as the default (review 2026-09-08)."""
    types = {b.get("type", "openai") for b in members}
    return "comfyui" in types and len(types) > 1

def _scan_add_link(f: dict) -> str:
    """The Add link of one finding: the new-backend form, pre-filled — name (short
    hostname, else host-port), address (the finding's host), type, and its URL (stored on
    the facet only when it is not the one the address derives). An OpenAI-compatible
    find is a LAN server: 'local' is ticked."""
    host = (f.get("hostname") or "").split(".")[0]
    name = host or f"{str(f['host']).replace('.', '-')}-{f['port']}"
    q = {"new": "1", "name": name, "address": str(f.get("host") or ""), "type": f["type"],
         "url": f["url"]}
    if f["type"] == "openai":
        q["local"] = "1"
    return f'<a class="btn" href="/ui/backends?{_esc(urlencode(q))}">Add</a>'


# General form checkbox ↔ the row's policy flag (scheduler.HOST_FLAGS / store.HOST_FLAG_FIELDS)
_HOST_FLAG_FORM = (("avoid_llm", "avoid_llm_during_media"), ("comfy_free_pre", "comfy_free_before_job"),
                   ("comfy_free", "comfy_free_after_job"), ("llm_unload", "llm_unload_before_media"))


def _general_form(row: dict, vals: Optional[dict] = None, err: str = "") -> str:
    """The General tab's form (POST /ui/backends/host-save2): the backend ROW — name,
    address, label, the host-level limits and, only with a ComfyUI facet, the GPU/VRAM
    policy. The flags' defaults follow 'shared', derived from the row's CURRENT facets
    wherever it is needed (here and in the save) — never round-tripped through the form:
    a facet added or removed between render and Save would otherwise flip which value
    counts as the default. 'vals' = a refused Save's typed values (shown as typed)."""
    v = vals or {}
    name = str(row.get("name") or "")
    facets = row.get("facets") or []
    shared = _host_is_shared(facets)
    g = lambda k: str(v[k]) if k in v else ("" if row.get(k) is None else str(row.get(k)))
    par = v["parallel_facets"] if "parallel_facets" in v else row.get("parallel_facets") is not False
    # no heading or Save of its own: the pane's header line (_pane_head) carries both,
    # its Save a form="…" button outside the form
    out = (f'<form id="{_general_form_id(name)}" action="/ui/backends/host-save2" method="post" '
           f'data-guard><input type="hidden" name="row" value="{_esc(name)}">'
           + _form_err(err)
           + _field("name", _inp("name", g("name")),
                    hint=(f"A managed host's backend is named after it ({_esc(row.get('managed'))})."
                          if row.get("managed") else
                          "The backend's display name — aliases and logs use the facets' "
                          "routing names, not this."))
           + _field("address", _inp("address", g("address"),
                                    placeholder="192.168.8.40 or api.anthropic.com"),
                    hint="IP or host name of the box or API. Each facet's URL is derived from "
                         "it unless the facet overrides it.")
           + _field("label", _inp("label", g("label"), placeholder="e.g. K12 box"))
           + _field("max_concurrent", _inp("max_concurrent", g("max_concurrent"),
                                           placeholder="blank = no backend-wide cap", typ="number"),
                    hint="Cap on the work running on this backend, ALL its facets together. "
                         "A facet's own cap still applies.")
           + _field("discovery interval s", _inp("discovery_interval_s", g("discovery_interval_s"),
                                                 placeholder="blank = type default", typ="number"),
                    hint="Default for the facets that set no interval of their own.")
           + _field("facets", _checkbox("parallel_facets", bool(par),
                                        "facets may be routed at the same time",
                                        "off: while one facet works, every other facet of this "
                                        "backend counts as busy (one GPU, one job)")))
    if any(f.get("type") == "comfyui" for f in facets):
        fl = {}
        for fk, k in _HOST_FLAG_FORM:
            if fk in v:
                fl[k] = bool(v[fk])
            else:
                fl[k] = scheduler.host_flag(store.host_meta(row), k, shared)
        out += (_field("routing", _checkbox("avoid_llm", fl["avoid_llm_during_media"],
                                            "avoid LLM routing during media jobs",
                                            "while this host's ComfyUI is generating, its LLM "
                                            "backends are tried LAST (never skipped) — a llama-swap "
                                            "model load would abort on the VRAM the generation holds"))
                # the three VRAM policies stack VERTICALLY: '.control' is a flex ROW
                + _field("VRAM", '<div style="display:flex;flex-direction:column;gap:6px;'
                                 'align-items:flex-start">'
                         + _checkbox("comfy_free_pre", fl["comfy_free_before_job"],
                                     "free ComfyUI VRAM before a job that changes the model set",
                                     "POST /free once a job is claimed and the weights its workflow "
                                     "loads (its loader nodes, after pins/mapping/LoRAs) are NOT what "
                                     "this box holds — a gateway restart counts as unknown. A job "
                                     "loading the same weights keeps them. Leave on: a node running "
                                     "in its own process (rigging, Make-It-Animatable) cannot share "
                                     "ComfyUI's cache and OOMs on it.")
                         + _checkbox("comfy_free", fl["comfy_free_after_job"],
                                     "free ComfyUI VRAM after each media job",
                                     "POST /free when a job ends, even if no media job follows — "
                                     "only needed where an LLM shares this GPU, since a llama-swap "
                                     "load aborts on VRAM ComfyUI still holds. Skipped when the "
                                     "queued job this box takes next wants the alias it just ran.")
                         + _checkbox("llm_unload", fl["llm_unload_before_media"],
                                     "unload LLMs before media jobs",
                                     "GET /unload on this host's LLM backends before a generation "
                                     "starts (llama-swap). Rarely needed — the swap TTL usually "
                                     "clears the model first.")
                         + "</div>")
                + f"<p class='hint'>Defaults: routing consideration ON · free-before-job ON · "
                  f"free-after-job {'ON (shared box)' if shared else 'OFF (dedicated box)'} · "
                  "unload-before OFF. Free-before-job applies to a dedicated box too; the rest "
                  "only matters when an LLM shares this GPU.</p>")
    return _scope_ids(out + "</form>", "g" + _pid(name))


def _facets_table(row: dict, bmap: dict) -> str:
    """The General tab's facet list (outside the form, live): symbol, type, routing name,
    effective URL, and a POST "remove" (the facet delete, its reference handling
    included)."""
    name = str(row.get("name") or "")
    facets = sorted(row.get("facets") or [], key=lambda f: (str(f.get("type")), str(f.get("name"))))
    if not facets:
        return (f'<div data-k="gfacets-{_esc(name)}"><p class="muted">No facets yet — add one '
                "with <b>+</b> in the tab bar.</p></div>")
    trs = ""
    for f in facets:
        bid = _bid(f)
        b = bmap.get(bid)
        st, why = facet_state(b) if b is not None else ("off", "not live yet")
        url = str(f.get("url") or "")
        if _facet_managed(f):
            eff = (_esc((b or {}).get("url") or url)
                   + ' <span class="muted">(managed host tunnel)</span>')
        elif url:
            eff = _esc(url)
        else:
            d = store.derive_facet_url(row.get("address") or "", f.get("type", "openai"))
            eff = (f'<span class="muted" title="derived from the address">{_esc(d)}</span>' if d
                   else '<span class="bad">no URL — set one in its tab</span>')
        ask = f"Remove facet {f.get('name')} ({f.get('type', 'openai')}) from {name}?"
        trs += (f'<tr data-k="gf-{_esc(bid)}">'
                f'<td><span class="fdot {st}" title="{_esc(why)}">●</span></td>'
                f'<td>{_esc(_facet_type_label(f.get("type", "openai")))}</td>'
                f'<td><code>{_esc(f.get("name"))}</code></td><td>{eff}</td>'
                f'<td>{_btn("remove", f"/ui/backends/delete?id={_q(bid)}", "danger", sm=True, confirm=ask)}'
                "</td></tr>")
    return (f'<div data-k="gfacets-{_esc(name)}"><div class="grouphdr">Facets</div>'
            f'<table class="ftbl"><tr><th></th><th>type</th><th>routing name</th><th>URL</th><th></th></tr>'
            f'{trs}</table></div>')


def _host_delete_block(row: dict) -> str:
    """'Delete backend': a POST, allowed only for a row without facets that is no
    managed host's — otherwise shown disabled, with the reason."""
    name = str(row.get("name") or "")
    why = ""
    if row.get("managed"):
        why = (f"it is managed host {row.get('managed')}'s backend — delete the managed host "
               "first (Managed host tab; the backend then stays as a normal one)")
    elif row.get("facets"):
        why = "remove its facets first"
    if why:
        btn = (f'<button type="button" class="btn danger sm" disabled title="{_esc(why)}">'
               "Delete backend</button>"
               f' <span class="muted">Delete: {_esc(why)}.</span>')
    else:
        btn = _btn("Delete backend", f"/ui/backends/host-delete?b={_q(name)}", "danger", sm=True,
                   confirm=f"Delete backend {name}?")
    return f'<div class="tacts" data-k="ghdel-{_esc(name)}">{btn}</div>'


def _facet_status(b: Optional[dict], fac: dict) -> str:
    """A facet tab's live block (outside its form): the state as badges + the facts,
    whether it is in routing, and its actions as POST buttons on the existing handlers
    with their existing rules — drain / cancel drain / bring online (stepping aside while
    the power control owns the facet), restart ComfyUI, RunPod probe. The power line
    and its actions are the backend's Power tab's (_power_tab)."""
    bid = _bid(fac)
    k = f"fst-{_esc(bid)}"
    if b is None:
        return (f'<div class="fstatus fstrip" data-k="{k}"><div class="fs-main">'
                '<div class="fs-facts">Not live yet — the gateway has not picked this facet '
                "up (a moment after a Save).</div></div></div>")
    st, why = facet_state(b)
    kind = {"ok": "ok", "bad": "bad", "off": "muted", "warn": "warn"}[st]
    if not b.get("healthy") and b.get("enabled") and st == "bad":
        badge = _down_badge(b.get("error"))
    else:
        badge = _badge(why, kind)
    badge += _filter_badge(b.get("models_filtered")) + _extras_badge(b.get("models_added"))
    routing = ("in routing" if b.get("enabled") and not b.get("draining") else
               ("draining — leaves routing when idle" if b.get("draining") else "not in routing"))
    draining = b.get("draining")
    pw = b.get("power") if isinstance(b.get("power"), dict) else {}
    pw_lock = bool(pw) and bool(pw.get("running") or pw.get("state") in power.RUNNING
                                or pw.get("state") in (power.OFF, power.HUNG)
                                or pw.get("held"))
    q = _q(bid)
    acts = ""
    if draining:
        acts += _btn("Cancel drain", f"/ui/backends/undrain?id={q}", "secondary", sm=True,
                     title="Put it back in rotation")
    elif pw_lock:
        pass        # the power control owns it: no plain drain / enable (main refuses too)
    elif b.get("enabled"):
        acts += _btn("Take offline", f"/ui/backends/drain?id={q}", "secondary", sm=True,
                     title="Drain: stop new requests now, disable once in-flight work is done",
                     confirm=f"Take {b['name']} offline once idle? New requests stop now; "
                             "in-flight requests finish first.")
    else:
        acts += _btn("Bring online", f"/ui/backends/enable?id={q}", "secondary", sm=True,
                     title="Enable — the next discovery poll puts it into routing")
    if b.get("type") == "comfyui" and b.get("enabled"):
        acts += _btn("Restart ComfyUI", f"/ui/backends/restart?id={q}", "danger", sm=True,
                     title="Restart the ComfyUI service (ComfyUI-Manager reboot)",
                     confirm=f"Restart ComfyUI on {b['name']}? Pending prompts there are lost.")
    if b.get("type") == "runpod" and b.get("enabled"):
        acts += _btn("Probe", f"/ui/backends/runpod-probe?id={q}", "secondary", sm=True,
                     title="Run one info job on the endpoint (nodes, models, worker version — "
                           "the real-GPU smoke test of a new image)",
                     confirm=f"Probe {b['name']}? This starts a RunPod worker — a few cents.")
    side = _side_fact(b)                # shown as the per-side badges, not twice
    facts = " · ".join(x for x in _facet_facts(b) if not side or x != side)
    # the routing line, unless the state badge already says it ("disabled — not in routing")
    rt = "" if routing in why else f'<span class="muted">{_esc(routing)}</span>'
    # ONE strip under the tab header: state, routing and facts left, the actions right
    return (f'<div class="fstatus fstrip" data-k="{k}"><div class="fs-main">'
            f'<div class="fs-state">{badge}{rt}</div>{_side_badges(b)}'
            + (f'<div class="fs-facts">{_esc(facts)}</div>' if facts else "")
            + "</div>"
            + (f'<div class="fs-acts">{acts}</div>' if acts else "")
            + "</div>")


def _facet_form(fac: dict, row: dict, err: str = "", raw: Optional[dict] = None,
                groups: Optional[tuple] = None, orig: Optional[str] = None) -> str:
    """One facet tab's form (POST /ui/backends/save): the fields of THIS facet's type
    only, as sections in one pane. Hidden: the identity it edits ('orig'), its backend
    ('host_row'), its type (fixed — changing the type = remove + add) and the field
    groups it renders ('groups', see _FACET_GROUPS) — backend_save touches only those.
    'fac' = the stored facet, or a refused Save's merged values (then 'err' says why and
    'raw' holds the posted form: sampling inputs re-shown exactly as typed; 'groups' the
    groups that form carried, so the re-shown form carries the same ones)."""
    t = fac.get("type", "openai")
    groups = tuple(groups) if groups is not None else _facet_groups(fac)
    bid = orig or _bid(fac)             # the identity edited (a refused rename shows the new name)
    g = lambda k, d="": str(fac.get(k) if fac.get(k) is not None else d)
    gb = lambda k: bool(fac.get(k))
    rowname = str(row.get("name") or "")
    managed = _facet_managed(fac)
    derived = store.derive_facet_url(row.get("address") or "", t)
    url = g("url").rstrip("/")
    if managed:
        url_ctl = _field("URL", _inp("url", g("url"), readonly=True),
                         hint="The managed host's tunnel end — derived by the gateway; kept as it is.")
    else:
        shown = "" if url == derived else url
        url_ctl = _field("URL", _inp("url", shown,
                                     placeholder=derived or "required — e.g. http://host:8080"),
                         hint=(f"Blank = derived from the address: <code>{_esc(derived)}</code>. "
                               "Type a URL to override it." if derived else
                               "No default for this type at this address — type the full URL"
                               + (" (https://api.runpod.ai/v2/&lt;endpoint id&gt;)." if t == "runpod"
                                  else ".")))
    hid = (f'<input type="hidden" name="orig" value="{_esc(bid)}">'
           f'<input type="hidden" name="host_row" value="{_esc(rowname)}">'
           f'<input type="hidden" name="type" value="{_esc(t)}">'
           f'<input type="hidden" name="groups" value="{_esc(" ".join(groups))}">')
    cmod = adapters.cloud_module(t) if t in adapters.CLOUD_TYPES else None
    num = lambda x: str(int(x)) if float(x) == int(x) else str(x)
    out = (f'<form id="{_facet_form_id(bid)}" action="/ui/backends/save" method="post" '
           f'data-guard>{hid}'
           + _form_err(err)
           + _field("routing name", _inp("name", g("name")),
                    hint="The name aliases, the model list (<code>name/model</code>) and the logs "
                         "use for this facet. A rename re-points the aliases.")
           + _field("type", f'<span>{_type_badge(t)}</span>',
                    hint="Fixed for an existing facet — to change it, remove the facet and add "
                         "one of the other type.")
           + url_ctl
           # Never rendered back (a secret): blank keeps the stored key, "clear" removes it.
           + _field("api key", _inp("api_key", "", typ="password",
                                    placeholder=("•••• set — blank keeps it" if fac.get("api_key")
                                                 else "optional — cloud backends"))
                    + _checkbox("api_key_clear", False, "clear", "remove the stored key on Save"))
           # A billing type bills per request/task/second: 'paid' is not a choice there —
           # shown checked + disabled (NOT submitted; backend_save forces it).
           + _field("cost tier", ('<label class="ckbox"><input type="checkbox" name="paid" value="1" '
                                  'checked disabled> paid — always, this backend bills per request, '
                                  'task or second</label>')
                    if t in adapters.BILLING_TYPES else
                    _checkbox("paid", gb("paid"), "paid — used only when no unpaid backend is free"))
           + _field("max_concurrent", _inp("max_concurrent", g("max_concurrent"),
                                           placeholder="optional, e.g. 1", typ="number"),
                    hint="This facet only — the backend's cap over all its facets is in General.")
           + _field("discovery interval s", _inp("discovery_interval_s", g("discovery_interval_s"),
                                                 placeholder="blank = backend / type default",
                                                 typ="number"),
                    hint="Seconds between two discovery polls while healthy. Blank: the "
                         "backend's interval (General), else LAN backends follow the health "
                         f"check, cloud catalogs {int(adapters.CLOUD_CATALOG_INTERVAL_S)} s, "
                         f"Meshy/Tripo credits {int(adapters.CLOUD_BALANCE_INTERVAL_S)} s.")
           # ── Models (every type) ─────────────────────────────────────────────────────
           + '<div class="grouphdr">Models</div>'
           + _field("model whitelist", _inp("models_allow", g("models_allow"), placeholder="gpt-*, claude-*"))
           + _field("model blacklist", _inp("models_deny", g("models_deny"), placeholder="*-embed, *:free"))
           + _field("extra models", _inp("models_extra", g("models_extra"),
                                         placeholder="Whisper-V3-Turbo-NPU2, Embedding-Gemma-300M-NPU2"))
           + "<p class='hint'><b>whitelist / blacklist</b>: comma-separated globs applied to what "
             "discovery finds (a ComfyUI checkpoint list too); the whitelist runs first, the "
             "blacklist wins. A filter that matches nothing leaves the facet <b>healthy with no "
             "models</b>. <b>extra models</b>: exact ids this facet serves without listing them — "
             "a typo here is silent: the id routes, and the backend rejects it.</p>")
    # A composite account (NanoGPT, Venice, wiro, LU Labs) is ONE facet — one id, key and
    # cap — that serves two sides; its form heads them "Chat" and "Media" (every field is
    # still rendered: a field not rendered is read as CLEARED).
    sided = t in adapters.DYNAMIC_CATALOG_TYPES
    if sided:
        tk = getattr(adapters.ADAPTERS.get(t), "TEXT_KINDS", ("text",))
        what = "chat" + (", speech and embeddings" if "tts" in tk else " only")
        out += ('<fieldset class="tblock fside" data-side="chat"><legend>Chat</legend>'
                f"<p class='hint'>The OpenAI endpoints of this account ({what}): same key, "
                "same in-flight cap as its media.</p>")
    if "llm" in groups:
        out += ('<div class="grouphdr">LLM</div>'
                + _field("decision models", _inp("decision_models", g("decision_models"),
                                                 placeholder="typesafe/jev-1.14, laya"),
                         hint="Comma-separated globs of the models that answer "
                              "<code>POST /v1/systemone</code> — and nothing else. Blank = none.")
                + _field("discovery filters",
                         _checkbox("chat_only", gb("chat_only"), "chat_only",
                                   "keep only models with type==chat (skip image/video/embedding)")
                         + _checkbox("serverless_only", gb("serverless_only"), "serverless_only",
                                     "keep only priced models (skip dedicated-only; OpenRouter :free)"))
                + _field("list models under bare id", _checkbox("local", gb("local"), "local"),
                         hint="Also list each model under its plain id; several local facets "
                              "sharing an id then form one entry routed across them with failover.")
                + _field("context windows",
                         _textarea("model_context", g("model_context"), rows=3,
                                   placeholder="glm-*=32768\nqwen3.8-flash-next-ple4=131072"),
                         hint="One <code>model-glob=tokens</code> per line, published as "
                              "<code>context_length</code> in <code>/v1/models</code>; beats what "
                              "discovery learned.")
                + _field("prices per 1M tokens",
                         _textarea("model_pricing", g("model_pricing"), rows=3,
                                   placeholder="gpt-5.5=1.25/10\nclaude-sonnet-*=3/15/0.30/3.75"),
                         hint="One <code>model-glob=input/output[/cache read[/cache write]]</code> "
                              "per line, USD per million tokens; beats the discovered price list."))
    if "sampling" in groups:
        out += (f'<details class="optblock"{" open" if fac.get("sampling_defaults") else ""}>'
                "<summary>Sampling defaults <span class='muted'>— used when the caller sends "
                "none</span></summary>"
                + _sampling_inputs(fac.get("sampling_defaults"), raw=raw)
                + "<p class='hint'>Filled into every chat request to this facet for keys the "
                  "caller did <b>not</b> send (a client value and an alias default always win). "
                  "Re-derived per backend, so a failover uses the new backend's values.</p>"
                + "</details>")
    if sided:
        out += ('</fieldset><fieldset class="tblock fside" data-side="media"><legend>Media</legend>'
                "<p class='hint'>Paid generation (<code>/v1/generations</code>) of this account — "
                "every task bills, a submitted one never fails over.</p>")
    if "comfy" in groups:
        out += ('<div class="grouphdr">ComfyUI</div>'
                + _field("comfy input dir", _inp("comfy_input_dir", g("comfy_input_dir"),
                                                 placeholder="e.g. /home/kai/ComfyUI/input"),
                         hint="Absolute path to this ComfyUI's <b>input</b> directory — required "
                              "for uploaded file inputs that need an absolute path.")
                + _field("self retries", _inp("self_retries", g("self_retries"), placeholder="0",
                                              typ="number"),
                         hint="A connection-type fault mid-job retries the SAME backend this many "
                              "times before failing over. Blank/0 = fail over at once.")
                + _field("comfy watchdog",
                         _checkbox("auto_restart", gb("auto_restart"), "auto_restart",
                                   "restart the ComfyUI service automatically when the executor is stuck"))
                + _field("restart cooldown s", _inp("restart_cooldown_s", g("restart_cooldown_s"),
                                                    placeholder="600", typ="number"))
                + _field("stuck after s", _inp("stuck_after_s", g("stuck_after_s"),
                                               placeholder="90", typ="number"))
                + _field("max wait s", _inp("max_wait", g("max_wait"), placeholder="600", typ="number"),
                         hint="Caps ONE generation: how long the gateway polls for a submitted "
                              "prompt before it gives up (spent per candidate backend).")
                + _field("poll interval s", _inp("poll_interval", g("poll_interval"),
                                                 placeholder="1", typ="number", step="0.1")))
    if "cloud" in groups:
        out += ('<div class="grouphdr">Cloud task API</div>'
                + _field("max wait s", _inp("cloud_max_wait", g("max_wait"), typ="number",
                                            placeholder=num(cmod.MAX_WAIT_DEFAULT) if cmod else "900")))
        if t in ("meshy", "tripo") or t in adapters.DYNAMIC_CATALOG_TYPES:
            out += _field("poll interval s", _inp("cloud_poll_interval", g("poll_interval"),
                                                  typ="number", step="0.5",
                                                  placeholder=num(cmod.POLL_INTERVAL_DEFAULT) if cmod else "5"))
        if cmod is not None and getattr(cmod, "BACKEND_HINT", ""):
            out += f"<p class='hint'>{cmod.BACKEND_HINT}</p>"
    if sided:
        out += "</fieldset>"
    if "arliai" in groups:
        out += _field("max image pixels", _inp("max_image_pixels", g("max_image_pixels"),
                                               typ="number", placeholder="3000000"),
                      hint="Core: 3,000,000 pixels per image generation. Blank uses that limit; "
                           "larger requests are refused, not resized.")
    if "runpod" in groups:
        vnames = set(_volume_names())
        if g("volume"):
            vnames.add(g("volume"))         # a refused unknown selection stays visible
        out += ('<div class="grouphdr">RunPod Serverless</div>'
                + _field("volume", _select("volume", [("", "(none)")] + [(n, n) for n in sorted(vnames)],
                                           g("volume")),
                         hint="Models sync to this volume before aliases can run. Blank = ungated.")
                + _field("max wait s", _inp("rp_max_wait", g("max_wait"), placeholder="600", typ="number"))
                + _field("poll interval s", _inp("rp_poll_interval", g("poll_interval"),
                                                 placeholder="2", typ="number", step="0.5"))
                + _field("queue max s", _inp("queue_max_s", g("queue_max_s"), placeholder="300",
                                             typ="number"))
                + _field("cost per hour $", _inp("cost_per_hour", g("cost_per_hour"),
                                                 placeholder="e.g. 1.75", typ="number", step="0.01"))
                + "<p class='hint'><b>max wait s</b> is the job's execution timeout at RunPod too; "
                  "a job still <b>queued</b> after <b>queue max s</b> is cancelled (free) and fails "
                  "over. <b>cost per hour</b> makes the job view show a LOWER-bound estimate. Use "
                  "<b>Probe</b> above after every new worker release.</p>")
    if "anthropic" in groups:
        models = fac.get("models")
        out += ('<div class="grouphdr">Anthropic</div>'
                + "<p class='bad' style='margin:0 0 10px'><b>Licence boundary.</b> A Claude "
                  "<b>subscription</b> token is licensed for your own use of Claude Code — "
                  "<b>not</b> for re-serving Claude to other clients or people. This facet is "
                  "reachable through <code>/v1/messages</code> only; keep it that way, and don't "
                  "hand its gateway key to third parties.</p>"
                + _field("auth mode", _select("auth_mode", [
                    ("subscription", "subscription — claude setup-token (OAuth)"),
                    ("api_key", "api key — console.anthropic.com"),
                    ("passthrough", "client OAuth — Claude Code login")],
                    g("auth_mode", "subscription")),
                    hint="How the credential in <b>api key</b> is sent: subscription → "
                         "<code>Authorization: Bearer</code> + the OAuth beta header; api key → "
                         "<code>x-api-key</code>; client OAuth needs no key — the client's own "
                         "token is forwarded to this facet only.")
                + _field("models", _inp("models", ", ".join(models) if isinstance(models, list)
                                        else g("models"),
                                        placeholder="claude-sonnet-5, claude-opus-5"),
                         hint="Comma-separated exact model ids — required for client OAuth (no "
                              "discovery without a client token), else the fallback when "
                              "discovery is denied.")
                + "<p class='hint'>A verbatim passthrough: sampling defaults, the reasoning "
                  "toggle and cache rewriting are deliberately not applied.</p>")
    if "managed" in groups:
        out += _managed_service_fields(fac, t)
    return _scope_ids(out + "</form>", "f" + _pid(bid))


def _managed_service_fields(fac: dict, t: str) -> str:
    """A facet tab's 'managed' group: the facet is a SERVICE on a managed host. Hidden
    host_managed keeps the attachment (backend_save's 'managed' group then re-checks it
    with _managed_host_problems and keeps local port + tunnel url); shown: the port the
    service listens on inside the VM and, for an OpenAI-compatible server, its setup
    script, start command and health path. No detach here: a facet moves off a managed
    host by being removed."""
    g = lambda k, d="": str(fac.get(k) if fac.get(k) not in (None, "") else d)
    prof = services.profile_for({"type": t})
    rp_default = str(prof.default_port) if prof else ""
    out = (f'<input type="hidden" name="host_managed" value="{_esc(fac.get("host") or "")}">'
           '<div class="grouphdr">Service on the managed host</div>'
           + f"<p class='hint'>Runs on managed host <b>{_esc(fac.get('host'))}</b>, reached "
             "through the gateway's ssh tunnel (url above = the tunnel's end, local port "
             f"{_esc(fac.get('local_port') or '?')}).</p>"
           + _field("remote port", _inp("remote_port", g("remote_port", rp_default),
                                        placeholder=rp_default or "8000", typ="number"),
                    hint="The port the service listens on <b>inside the VM</b>, on "
                         "<code>127.0.0.1</code> — unique per host (ComfyUI 8188, an "
                         "OpenAI-compatible server 8000 by default)."))
    if t == "comfyui":
        out += ("<p class='hint'>ComfyUI is installed and started by the host's ComfyUI "
                "bootstrap (one ComfyUI per host). A blank comfy input dir becomes "
                "<code>/home/ubuntu/ComfyUI/input</code>.</p>")
    elif t == "openai":
        out += (_field("setup script", _textarea("svc_setup", g("svc_setup"), rows=5,
                                                 placeholder="pip install -U vllm"),
                       hint="Optional shell script, run once per host snapshot (again whenever "
                            "it changes). <b>No tokens here</b> — it is stored in plain text; "
                            "the HF token belongs in <b>Server → API Keys</b>. A command that "
                            "reads stdin consumes the rest of the script: use <code>-y</code> "
                            "or <code>&lt;/dev/null</code>.")
                + _field("start command", _textarea("svc_start", g("svc_start"), rows=3,
                                                    placeholder="vllm serve <model> "
                                                                "--host 127.0.0.1 --port 8000"),
                         hint="Required. Runs in a restart loop with its own "
                              "<code>HF_HOME</code>; it must listen on "
                              "<code>127.0.0.1:&lt;remote port&gt;</code>. <b>No tokens here</b> "
                              "— stored in plain text.")
                + _field("health path", _inp("svc_health", g("svc_health"),
                                             placeholder=services.HEALTH_DEFAULT),
                         hint="Probed through the tunnel; 200, 401 or 403 = up. "
                              f"Blank = <code>{services.HEALTH_DEFAULT}</code>."))
    return out


def _pane_head(title: str, form_id: str = "") -> str:
    """A backend tab's header line, the first thing in its pane: 'title' (raw HTML — the
    caller escapes) left and, with 'form_id', that form's Save in the top-right corner.
    The button sits OUTSIDE the form (the header is above the live status strip, the
    form under data-live-skip below it), so it names its form (form="…"); the POST is
    the form's own. Sticky inside the scrolling detail column (.phead)."""
    save = _btn("Save", submit=True, form=form_id) if form_id else ""
    return f'<div class="phead"><h3>{title}</h3>{save}</div>'


def _general_form_id(row_name: str) -> str:
    return "gf-" + _pid(row_name)


def _facet_form_id(bid: str) -> str:
    return "ff-" + _pid(bid)


def _power_form_id(row_name: str) -> str:
    return "pf-" + _pid(row_name)


def _facet_caption(fac: dict, row: dict) -> str:
    """A facet tab's caption: the type label, plus the routing name when it differs from
    the row's name or the row has several facets of that type."""
    t = fac.get("type", "openai")
    same = sum(1 for f in row.get("facets") or [] if f.get("type", "openai") == t)
    lbl = _facet_type_label(t)
    if fac.get("name") != row.get("name") or same > 1:
        lbl += f" · {fac.get('name')}"
    return lbl


def _backend_detail(row: dict, bmap: dict, tab: str = "", *, general: str = "",
                    forms: Optional[dict] = None, note: str = "") -> str:
    """The right column for backend 'row': header, the tab bar (General, Managed host
    for a managed host's row, Power for a backend with a local facet, one tab per
    facet, "+" to add one) and every pane in the DOM (only 'display' switches, _TABS_JS).
    'tab' = the tab to open first (the ?tab= of a redirect, a refused Save's tab) — the
    bar carries it as data-tab-init, which _TABS_JS applies ONCE at load. 'general' /
    'forms' {key: html} replace a form with a refused Save's typed version: a facet tab
    key, "power", "managed" or "vol:<facet tab key>" (that facet's volume form)."""
    forms = forms or {}
    name = str(row.get("name") or "")
    facets = sorted(row.get("facets") or [], key=lambda f: (str(f.get("type")), str(f.get("name"))))
    mname = str(row.get("managed") or "")
    show_power = bool(_power_facets(row))
    head = [("general", "General")]
    if mname:
        head.append(("managed", "Managed host"))
    # Power is the LAST tab (before "+ facet"): it acts on the device under the facets
    tabs = (head + [(_tab_key(f), _facet_caption(f, row)) for f in facets]
            + ([("power", "Power")] if show_power else []))
    keys = [k for k, _l in tabs]
    first = tab if tab in keys else "general"
    btns = "".join(
        f'<button type="button" class="btab{" on" if k == first else ""}" data-tab="{_esc(k)}">'
        f'{_esc(lbl)}</button>' for k, lbl in tabs)
    # a managed host runs services (ComfyUI / OpenAI-compatible), added ATTACHED
    types = _MANAGED_FACET_TYPES if mname else _facet_types()
    add = _add_select(f"/ui/backends/facet-add?b={_q(name)}&type=",
                      '<option value="">' + ("+ service" if mname else "+ facet") + "</option>"
                      + "".join(f'<option value="{_esc(t)}">{_esc(_facet_type_label(t))}</option>'
                                for t in types))
    init = f' data-tab-init="{_esc(tab)}"' if tab in keys else ""
    bar = f'<div class="btabs" id="btabs"{init}>{btns}{add}</div>'
    pane = lambda k: (f'<div class="bpane" data-btab="{_esc(k)}" data-k="pane-{_pid(k)}"'
                      + ("" if k == first else ' style="display:none"') + ">")
    lab = f' <span class="muted">{_esc(row.get("label"))}</span>' if row.get("label") else ""
    mg = (" " + _badge(f"managed host {mname}", "muted")) if mname else ""
    out = (f'<div class="formbar dhead"><h2>{_esc(name)}{lab}{mg}</h2></div>'
           + (f'<p class="hint" role="status">{note}</p>' if note else "")
           + bar
           + pane("general") + _pane_head("General", _general_form_id(name))
           + f'<div data-live-skip data-k="gform-{_pid(name)}">{general or _general_form(row)}</div>'
           + _facets_table(row, bmap) + _host_delete_block(row) + "</div>")
    if mname:
        out += (pane("managed") + _pane_head(f"Managed host · {_esc(mname)}")
                + _managed_tab(row, forms.get("managed")) + "</div>")
    for f in facets:
        k = _tab_key(f)
        out += (pane(k)
                + _pane_head(f"{_esc(_facet_type_label(f.get('type', 'openai')))} · "
                             f"{_esc(f.get('name'))}", _facet_form_id(_bid(f)))
                + _facet_status(bmap.get(_bid(f)), f)
                + f'<div data-live-skip data-k="fform-{_pid(k)}">{forms.get(k) or _facet_form(f, row)}</div>'
                + (_runpod_volume_block(f, forms.get("vol:" + k)) if f.get("type") == "runpod" else "")
                + "</div>")
    if show_power:
        out += pane("power") + _power_tab(row, bmap, forms.get("power")) + "</div>"
    return out


# The facet types "+ service" offers on a managed host: the types with a service
# profile (services.profile_for) — what the old card's "+ ComfyUI / + OpenAI-compatible
# service on this host" links offered.
_MANAGED_FACET_TYPES = ("comfyui", "openai")


def _power_tab(row: dict, bmap: dict, form: Optional[str] = None) -> str:
    """The Power tab (backends v2 phase 5b), top to bottom: the header line (title +
    the form's Save, _pane_head); live, outside any form, the facet the power control
    switches — its status strip and actions exactly as _power_line offers them
    (refusals and confirmations included); under data-live-skip ONE form
    (POST /ui/backends/power-save): which facet, power ssh, port, script; live again,
    its key / authorized_keys line / host-key pin (_power_keys_block); the explanation
    last. The settings stay STORED on that facet: state, keys and pins are keyed by
    its backend id."""
    name = str(row.get("name") or "")
    car = _power_carrier(row)
    title = "Power control"
    keys = ""
    if car is not None:
        title += (f" · {_esc(_facet_type_label(car.get('type', 'openai')))}"
                  f" · {_esc(car.get('name'))}")
        b = bmap.get(_bid(car))
        line = (_power_line(dict(b, name=b.get("name") or car.get("name"))) if b is not None else "")
        live = (line or ('<div class="fstrip"><div class="fs-main"><div class="fs-facts">'
                         + ("Not live yet — the gateway has not picked the facet up (a moment "
                            "after a Save)." if b is None else "No power state yet.")
                         + "</div></div></div>"))
        keys = _power_keys_block(car, _bid(car))
    else:
        live = ("<p class='hint'>No facet of this backend has power control yet: choose the "
                "facet whose device a person switches off by hand, set <b>power ssh</b> and "
                "Save.</p>")
    return (_pane_head(title, _power_form_id(name))
            + f'<div data-k="ptab-{_pid(name)}">{live}</div>'
            f'<div data-live-skip data-k="pform-{_pid(name)}">{form or _power_form(row)}</div>'
            + keys + _POWER_NOTE)


def _power_form(row: dict, vals: Optional[dict] = None, err: str = "") -> str:
    """The Power tab's form: the facet select (the backend's _power_facets, the one
    with power_ssh preselected) and the three fields of that facet. 'vals' = a refused
    Save's typed values (shown as typed). Its Save is the pane header's (form=…)."""
    name = str(row.get("name") or "")
    facs = _power_facets(row)
    car = _power_carrier(row)
    v = vals or {}
    cur = v.get("facet") or (_bid(car) if car is not None else (_bid(facs[0]) if facs else ""))
    src = v if vals is not None else (car or {})
    opts = [(_bid(f), f"{_facet_type_label(f.get('type', 'openai'))} · {f.get('name')}") for f in facs]
    return _scope_ids(
        f'<form id="{_power_form_id(name)}" action="/ui/backends/power-save" method="post" '
        f'data-guard><input type="hidden" name="row" value="{_esc(name)}">'
        '<div class="grouphdr">Settings</div>'
        + _form_err(err)
        + _field("switches facet", _select("facet", opts, cur),
                 hint="The facet whose device is switched off and on. Its settings, key and "
                      "host-key pin belong to that facet; to move them to another facet, "
                      "clear power ssh here first.")
        + _power_fields_html(src) + "</form>", "p" + _pid(name))


def _address_problem(address: str) -> str:
    """Why an address is not one ("" = fine): a host name or IP — no scheme, path, port
    or blank inside (the facet URLs are built from it)."""
    a = address.strip()
    if not a:
        return ""
    if re.search(r"[\s/?#@]", a) or "://" in a:
        return f"address: '{a}' is not a host name or IP (no http://, path or spaces)"
    if ":" in a.strip("[]"):
        try:
            ipaddress.ip_address(a.strip("[]"))
        except ValueError:
            return f"address: '{a}' carries a port — the port belongs to the facet URL"
    return ""


def _new_backend_form(vals: Optional[dict] = None, err: str = "") -> str:
    """"+ New" (and a scan finding's "Add"): name, address and an optional first facet.
    Choosing the type fills an EMPTY address with the vendor's host (cloud APIs). A
    scan finding also carries its URL (stored on the facet when it is not the derived
    one) and, for an OpenAI-compatible server, 'local' (a LAN server is local)."""
    v = vals or {}
    hosts = {t: urlsplit(u).hostname or "" for t, u in store.VENDOR_URLS.items()}
    opts = '<option value="">(none — add facets later)</option>' + "".join(
        f'<option value="{_esc(t)}"{" selected" if v.get("type") == t else ""}>'
        f'{_esc(_facet_type_label(t))}</option>' for t in _facet_types())
    tsel = (f'<select name="type" data-vendor-hosts="{_esc(_js_json(hosts))}" '
            "onchange=\"var m=JSON.parse(this.getAttribute('data-vendor-hosts')),"
            "a=this.form.elements.namedItem('address');"
            "if(a&&!a.value&&m[this.value])a.value=m[this.value];\">" + opts + "</select>")
    extra = "".join(f'<input type="hidden" name="{k}" value="{_esc(v.get(k))}">'
                    for k in ("url", "local") if v.get(k))
    return (_new_kind_bar("backend")
            + f'<form action="/ui/backends/host-new" method="post" data-guard>{extra}'
            f'<div class="formbar"><h2>New backend</h2>'
            f'{_btn("Create", submit=True)}{_btn("Cancel", "/ui/backends", "secondary")}</div>'
            + _form_err(err)
            + _field("name", _inp("name", v.get("name", ""), placeholder="evo-x2"))
            + _field("address", _inp("address", v.get("address", ""),
                                     placeholder="192.168.8.40 or api.anthropic.com"),
                     hint="IP or host name; blank is fine for now.")
            + _field("first facet", tsel,
                     hint="Optional. Created <b>disabled</b>, with its URL derived from the "
                          "address — open its tab to check it, then bring it online.")
            + (f"<p class='hint'>From the scan: <code>{_esc(v.get('url'))}</code></p>"
               if v.get("url") else "")
            + "</form>")


def _free_facet_name(row: str, btype: str, existing: list) -> str:
    """The routing name a new facet of 'btype' gets in backend 'row': the row's name when
    no backend uses it already — names are unique per (name, type), and per (name,
    generation kind) among generation types (an alias candidate names its backend by
    name: a comfyui and a runpod 'x' would be ambiguous) — else '<row>-<type>', then
    '<row>-<type>-2', … ."""
    gen = btype in adapters.GEN_TYPES
    kind = adapters.backend_kind({"type": btype})

    def taken(n: str) -> bool:
        for x in existing:
            if x.get("name") != n:
                continue
            xt = x.get("type", "openai")
            if xt == btype or (gen and xt in adapters.GEN_TYPES
                               and adapters.backend_kind({"type": xt}) == kind):
                return True
        return False
    for cand in [row, f"{row}-{btype}"]:
        if not taken(cand):
            return cand
    n = 2
    while taken(f"{row}-{btype}-{n}"):
        n += 1
    return f"{row}-{btype}-{n}"


def _add_facet(row: dict, btype: str, url: str = "", local: bool = False) -> str:
    """Create a DISABLED facet of 'btype' in backend 'row' → its routing name. Its url
    is stored blank where the address gives a default (derived at runtime), else the
    given one; a cloud / vendor type fills an EMPTY address with the vendor's host."""
    rname = str(row.get("name") or "")
    address = str(row.get("address") or "")
    vendor = store.VENDOR_URLS.get(btype)
    if vendor and not address.strip():
        address = urlsplit(vendor).hostname or ""
        store.set_backend_host_fields(rname, {"address": address})
    existing = [*store.list_backends(), *_gateway_info().get("backends", [])]
    name = _free_facet_name(rname, btype, existing)
    u = (url or "").strip().rstrip("/")
    if u and u == store.derive_facet_url(address, btype):
        u = ""
    fac = {"name": name, "type": btype, "url": u, "enabled": False,
           "paid": btype in adapters.BILLING_TYPES}
    if local and btype == "openai":
        fac["local"] = True
    store.upsert_backend(fac, host_row=rname)
    return name


def _add_managed_facet(row: dict, btype: str) -> tuple:
    """"+ service" / the host card's "+ … on this host" on a managed host's backend: a
    new DISABLED facet ATTACHED to the managed host → (routing name, "") or ("", why
    nothing was written). What the old card's pre-filled form saved: `host` = the
    managed name, `remote_port` = the type's default (the next free one on that host
    when another service holds it), the tunnel's local port from _assign_local_port, url
    = its end, and the same refusals _managed_host_problems applies (unknown host, no
    service profile, a config backend, one ComfyUI per host, a remote port or file-name
    slug in use). A command service's start command is set in its tab afterwards (the
    controller shows it down with the reason until then; it stays disabled)."""
    rname = str(row.get("name") or "")
    mname = str(row.get("managed") or "")
    if btype not in _MANAGED_FACET_TYPES:
        return "", (f"a managed host runs ComfyUI or OpenAI-compatible services only — "
                    f"not {_facet_type_label(btype)}")
    prof = services.profile_for({"type": btype})
    existing = [*store.list_backends(), *_gateway_info().get("backends", [])]
    name = _free_facet_name(rname, btype, existing)
    held = set()
    for x in store.list_backends():
        xp = services.profile_for(x)
        if xp is not None and str(x.get("host") or "").strip() == mname:
            held.add(x.get("remote_port") or xp.default_port)
    rp = prof.default_port if prof is not None else 0
    while rp in held and rp < 65535:
        rp += 1
    problems = _managed_host_problems(mname, name, btype, (name, btype), rp, str(rp))
    if problems:
        return "", problems[0]
    try:
        lp = _assign_local_port(name, btype, None)
    except Exception as e:                              # the range is exhausted
        return "", f"no local port for the tunnel: {e}"
    fac = {"name": name, "type": btype, "url": f"http://127.0.0.1:{lp}", "enabled": False,
           "paid": False, "host": mname, "remote_port": rp, "local_port": lp}
    if btype == "comfyui":
        fac.update(_MANAGED_COMFY_DIRS)
    store.upsert_backend(fac, host_row=rname)
    return name, ""


async def backend_facet_add(request: Request):
    """"+ facet" (POST): a new DISABLED facet of the chosen type in this backend, then
    its tab. On a managed host's backend the facet is a SERVICE attached to the host
    (_add_managed_facet); a refusal comes back as the message, nothing written."""
    f = await _form(request)
    rname = (f.get("b") or request.query_params.get("b", "") or "").strip()
    btype = (f.get("type") or request.query_params.get("type", "") or "").strip()
    row = store.get_backend_host(rname) if (rname and store.is_active()) else None
    if row is None:
        return RedirectResponse(_bk_href("", msg=f"no backend named '{rname}'"), status_code=303)
    if btype not in _facet_types():
        return RedirectResponse(_bk_href(rname, msg=f"unknown facet type '{btype}'"), status_code=303)
    if row.get("managed"):
        name, why = _add_managed_facet(row, btype)
        if why:
            return RedirectResponse(_bk_href(rname, "managed", f"not added: {why}"),
                                    status_code=303)
        _apply_backends()
        logger.info(f"ui: backend '{rname}': added service {btype}:{name} on managed host "
                    f"{row.get('managed')} (disabled)")
        return RedirectResponse(_bk_href(rname, f"f:{btype}:{name}"), status_code=303)
    name = _add_facet(row, btype)
    _apply_backends()
    logger.info(f"ui: backend '{rname}': added facet {btype}:{name} (disabled)")
    return RedirectResponse(_bk_href(rname, f"f:{btype}:{name}"), status_code=303)


async def backend_host_new(request: Request):
    """"+ New" → Create: the backend row and, when a type was chosen, its first facet
    (disabled, via the add-facet path). Refused (400, the form as typed): a blank or
    taken name, an address that is not one."""
    f = await _form(request)
    vals = {k: (f.get(k, "") or "").strip() for k in ("name", "address", "type", "url", "local")}
    problems = []
    if not vals["name"]:
        problems.append("name is required")
    elif store.get_backend_host(vals["name"]) is not None:
        problems.append(f"a backend named '{vals['name']}' already exists — pick another name")
    ap = _address_problem(vals["address"])
    if ap:
        problems.append(ap)
    if vals["type"] and vals["type"] not in _facet_types():
        problems.append(f"unknown facet type '{vals['type']}'")
    if vals["url"] and not re.match(r"^https?://", vals["url"]):
        problems.append(f"url: '{vals['url']}' is not an http(s) URL")
    if problems:
        return await _backends_view({"new": "1"}, detail=_new_backend_form(vals, problems[0]),
                                    status=400)
    try:
        store.create_backend_host(vals["name"], vals["address"])
    except ValueError as e:
        return await _backends_view({"new": "1"}, detail=_new_backend_form(vals, str(e)),
                                    status=400)
    tab = ""
    if vals["type"]:
        row = store.get_backend_host(vals["name"]) or {"name": vals["name"], "address": vals["address"]}
        fname = _add_facet(row, vals["type"], url=vals["url"], local=bool(vals["local"]))
        tab = f"f:{vals['type']}:{fname}"
    _apply_backends()
    logger.info(f"ui: backend '{vals['name']}' created" + (f" with facet {tab[2:]}" if tab else ""))
    return RedirectResponse(_bk_href(vals["name"], tab), status_code=303)


async def backend_host_delete(request: Request):
    """"Delete backend" (POST): only a row without facets that is no managed host's —
    the button says so; this refuses the same way (store.delete_backend_host)."""
    f = await _form(request)
    rname = (f.get("b") or request.query_params.get("b", "") or "").strip()
    row = store.get_backend_host(rname) if (rname and store.is_active()) else None
    if row is None:
        return RedirectResponse(_bk_href("", msg=f"no backend named '{rname}'"), status_code=303)
    if row.get("managed"):
        return RedirectResponse(_bk_href(rname, msg=f"'{rname}' is managed host "
                                                    f"{row.get('managed')}'s backend — delete the "
                                                    "managed host first"), status_code=303)
    if row.get("facets"):
        return RedirectResponse(_bk_href(rname, msg=f"'{rname}' still has facets — remove "
                                                    "them first"), status_code=303)
    try:
        store.delete_backend_host(rname)
    except ValueError as e:
        return RedirectResponse(_bk_href(rname, msg=str(e)), status_code=303)
    _apply_backends()
    logger.info(f"ui: backend '{rname}' deleted")
    return RedirectResponse(_bk_href("", msg=f"backend {rname} deleted"), status_code=303)


async def backend_host_save2(request: Request):
    """General tab → Save: the backend ROW's name (store.rename_backend_host; refused for
    a managed host's row — its name follows the managed host), address, label, the
    host-level limits and — only with a ComfyUI facet — the four GPU/VRAM flags. Blank
    number = unset; a flag equal to its default is stored as absent (an untouched host
    keeps following scheduler.HOST_FLAGS); 'shared' from the row's CURRENT facets.
    Refused (400, the General tab as typed): blank/taken name, managed rename, a bad
    address or number."""
    f = await _form(request)
    orig = (f.get("row", "") or "").strip()
    row = store.get_backend_host(orig) if (orig and store.is_active()) else None
    if row is None:
        return RedirectResponse(_bk_href("", msg=f"no backend named '{orig}' — nothing saved"),
                                status_code=303)
    name = (f.get("name", "") or "").strip()
    address = (f.get("address", "") or "").strip()
    label = (f.get("label", "") or "").strip()
    facets = row.get("facets") or []
    comfy = any(x.get("type") == "comfyui" for x in facets)
    shared = _host_is_shared(facets)
    problems = []
    if not name:
        problems.append("name is required")
    elif name != orig:
        if row.get("managed") and name != row.get("managed"):
            problems.append(f"'{orig}' is managed host {row.get('managed')}'s backend — its name "
                            "follows the managed host and cannot be changed here")
        elif store.get_backend_host(name) is not None:
            problems.append(f"a backend named '{name}' already exists — pick another name")
    ap = _address_problem(address)
    if ap:
        problems.append(ap)
    mc, e1 = _int_field(f.get("max_concurrent"), "max_concurrent", "no backend-wide cap", minimum=1)
    di, e2 = _int_field(f.get("discovery_interval_s"), "discovery interval s", "type default",
                        minimum=1)
    problems += [e for e in (e1, e2) if e]
    parallel = bool(f.get("parallel_facets"))
    if problems:
        typed = {"name": name, "address": address, "label": label,
                 "max_concurrent": (f.get("max_concurrent", "") or "").strip(),
                 "discovery_interval_s": (f.get("discovery_interval_s", "") or "").strip(),
                 "parallel_facets": parallel,
                 **{fk: bool(f.get(fk)) for fk, _k in _HOST_FLAG_FORM}}
        return await _backends_view({"b": orig}, status=400, sel=orig, tab="general",
                                    general=_general_form(row, typed, problems[0]))
    fields = {"address": address or None, "label": label or None, "max_concurrent": mc,
              "discovery_interval_s": di,
              "parallel_facets": None if parallel else False}     # absent = on (the default)
    if comfy:
        for fk, k in _HOST_FLAG_FORM:
            val = bool(f.get(fk))
            fields[k] = None if val == scheduler.host_flag_default(k, shared) else val
    try:
        if name != orig:
            store.rename_backend_host(orig, name)
        store.set_backend_host_fields(name, fields)
    except ValueError as e:
        return await _backends_view({"b": orig}, status=400, sel=orig, tab="general",
                                    general=_general_form(row, {"name": name, "address": address,
                                                                "label": label}, str(e)))
    _apply_backends()                      # host limits + labels/flags (apply_hosts) rebuilt
    logger.info(f"ui: backend '{orig}' saved" + (f" (renamed to '{name}')" if name != orig else ""))
    return RedirectResponse(_bk_href(name, "general"), status_code=303)



async def _backends_view(qp, detail: Optional[str] = None, status: int = 200,
                         notice: Optional[str] = None, sel: Optional[str] = None,
                         tab: str = "", general: str = "",
                         forms: Optional[dict] = None) -> HTMLResponse:
    """The Backends tab. Left: the backend table and, under it, ONLY the scan panel
    (backends v2 phase 5b — managed hosts, power and RunPod volumes are tabs of the
    open backend); above the table, a line per managed host no row is linked to and per
    RunPod volume no backend uses (both may still bill — each opens its card on its own).
    Right: the selected backend ('?b=<row>', '?tab=' = its first tab) — or '?new=1' /
    the new-managed-host form ('?mhost_new=1') / a standalone host or volume card
    ('?mhost=<name>' of an unlinked host, '?vol=<name>'). '?mhost=<name>' of a linked
    host opens its row on the Managed host tab. 'detail' replaces the right column
    outright (a refused new-backend form); 'general' / 'forms' replace one form of the
    open backend with a refused Save's typed version, shown on tab 'tab' (those pages
    are never live: their URL is the POST action). 'notice' = why a POST action was
    refused, shown on top. The old '?edit=<type:name>' opens the facet's backend on its
    tab (links that name only a facet keep working)."""
    binfo = _gateway_info().get("backends", [])
    bmap = {_bid(b): b for b in binfo}
    rows = store.list_backend_hosts() if store.is_active() else []
    refused = detail is not None or bool(general) or bool(forms)
    sel = sel if sel is not None else (qp.get("b", "") or "")
    tab = tab or (qp.get("tab", "") or "")
    note = ""
    edit_id = qp.get("edit", "") or ""
    if edit_id and not sel:
        en, et = _parse_bid(edit_id)
        sel = _facet_row(edit_id) or ""
        tab = tab or (f"f:{et}:{en}" if sel else "")
    linked = {str(r.get("managed")): r["name"] for r in rows if r.get("managed")}
    # an old card link (?mhost=<name>, ?new=1&host=<name>): the host's backend row
    mh = qp.get("mhost", "") or (qp.get("host", "") if qp.get("new") else "")
    if mh and not sel and mh in linked:
        sel, tab = linked[mh], tab or "managed"
    mhost_alone = bool(qp.get("mhost")) and not sel
    static = (refused or notice is not None or (bool(qp.get("new")) and not sel)
              or bool(qp.get("mhost_new")))
    row = next((r for r in rows if r.get("name") == sel), None) if sel else None
    scan_st = _scan_status()
    tviews = _host_views()
    vviews = [(n, dict(v)) for n in _volume_names() if (v := _volume_view(n)) is not None]
    if any(isinstance(v.get("plan"), dict) for _n, v in tviews + vviews):
        # the card's source badges: main's source kinds (memoised there; the first
        # build is a pass over the share listing — a worker thread, never the loop)
        try:
            kinds = await asyncio.to_thread(_model_source_kinds)
        except Exception as e:                          # noqa: BLE001 — badges, not the tab
            logger.warning(f"ui: model source kinds unavailable: {type(e).__name__}: {e}")
            kinds = {}
        for _n, v in tviews + vviews:
            v["_src_kinds"] = kinds if isinstance(kinds, dict) else {}
    hv = dict(tviews)
    # what a console action answered (the buttons redirect here with it) — a refusal
    # raised before the op's first await only ever shows up here
    msg = (qp.get("msg", "") or "")[:600]
    msg_html = (f'<p class="hint" role="status" data-k="backends-msg"><b>{_esc(msg)}</b></p>'
                if msg else "")
    if notice:
        msg_html += f'<p class="bad" role="alert" data-k="backends-notice">{_esc(notice[:600])}</p>'
    # billing things no backend row shows: a controller no row is linked to (its entry
    # gone while not off), a volume no backend uses — both may bill
    for n, _v in tviews:
        if n not in linked:
            msg_html += (f'<p class="bad" data-k="mhost-unlinked-{_esc(n)}">Managed host '
                         f'<b>{_esc(n)}</b> belongs to no backend — '
                         f'<a href="/ui/backends?mhost={_q(n)}">open its card</a></p>')
    for n, v in vviews:
        if not v.get("backends"):
            msg_html += (f'<p class="warn" data-k="vol-unused-{_esc(n)}">RunPod volume '
                         f'<b>{_esc(n)}</b> is used by no backend (it still bills) — '
                         f'<a href="/ui/backends?vol={_q(n)}">open it</a></p>')
    list_html = (f'<div class="bar"><h2>Backends</h2>{_btn("+ New", "/ui/backends?new=1")}'
                 f'<form action="/ui/backends/scan" method="post" style="display:inline">'
                 f'{_btn("Scan network", kind="secondary", submit=True)}</form></div>'
                 + msg_html
                 + _backends_table(rows, bmap, row["name"] if row else "", hv)
                 + (_BILLING_LEGEND if any(_backend_billing(b) is not None for b in binfo) else "")
                 + _scan_panel(scan_st))
    if detail is not None:
        pass
    elif row is not None:
        detail = _backend_detail(row, bmap, tab, general=general, forms=forms, note=_esc(note))
    elif qp.get("new"):
        detail = _new_backend_form({k: qp.get(k, "") for k in ("name", "address", "type", "url", "local")})
    elif qp.get("mhost_new"):
        detail = _new_kind_bar("managed") + _managed_host_form(new=True, provider=qp.get("provider", ""))
    elif mhost_alone:
        mn = qp.get("mhost", "")
        v = hv.get(mn)
        detail = (f"<h2>Managed host {_esc(mn)}</h2>"
                  + (f'<div data-k="mhalone-{_pid(mn)}"><p class="bad">No backend is linked to '
                     "this host — its card stays here while it may still bill.</p>"
                     + _host_card(mn, v) + _orphan_snaps_block() + "</div>"
                     + f'<div data-live-skip data-k="mhalone-form-{_pid(mn)}">'
                     + _managed_host_form(mn, new=False, embedded=True) + "</div>"
                     if v is not None else
                     f"<p class='bad'>There is no managed host named <code>{_esc(mn)}</code>.</p>"))
    elif qp.get("vol"):
        vn = qp.get("vol", "")
        vv = _volume_view(vn)
        detail = (f'<h2>RunPod volume {_esc(vn)}</h2><div data-k="volalone">'
                  + _volume_card(vn, dict(vv)) + "</div><div data-live-skip data-k='volalone-form'>"
                  + _volume_form(dict(vv, name=vn, new=False, current_gb=vv.get("size_gb"),
                                      size_gb=vv.get("start_size_gb", vv.get("size_gb"))))
                  + "</div>" if vv is not None else
                  f"<h2>RunPod volume</h2><p class='bad'>No RunPod volume named <b>{_esc(vn)}</b>.</p>")
    elif sel:
        detail = f"<h2>Details</h2><p class='bad'>No backend named <b>{_esc(sel)}</b>.</p>"
    else:
        detail = ("<h2>Details</h2><p class='hint'>Click a backend in the table to open it, "
                  "or <b>+ New</b> to add one.</p>")
    body = (f'<div class="cols"><div class="col">{list_html}</div>'
            f'<div class="col">{detail}</div></div>')
    draining_now = any(b.get("draining") for b in binfo)      # watch the count drain → offline
    # a managed host that is not off (or an op in flight — a start is still 'off' until
    # its create) changes phase on its own: its card (Managed host tab) and the table's
    # host symbol must follow it
    host_busy = any(v.get("phase") != "off" or v.get("op") for _n, v in tviews)
    probing = any(((b.get("runpod") or {}).get("probe") or {}).get("state") == "running"
                  for b in binfo)
    # live while a volume is being created or synced (incl. 'off': the first create runs
    # in that phase); a ready volume's card has nothing that moves on its own
    vol_busy = any(v.get("phase") in ("syncing", "off") or v.get("transfers") or v.get("fetch_job")
                   for _n, v in vviews)
    # a power action runs (or a backend is 'starting'): its state changes on its own
    power_busy = any(isinstance(b.get("power"), dict)
                     and (b["power"].get("running")
                          or b["power"].get("state") in power.RUNNING
                          or b["power"].get("state") == power.STARTING)
                     for b in binfo)
    # An open backend (or a standalone card) keeps the page live too (the table under
    # its editor must follow): its forms sit in [data-live-skip], so a tick never
    # touches what is being typed.
    open_live = row is not None or mhost_alone or bool(qp.get("vol"))
    live = 4 if draining_now else (2 if scan_st.get("running") else
                                   (3 if (host_busy or probing or vol_busy or power_busy)
                                    else (5 if open_live else None)))
    # _FILTER_JS (the table's search) after </main>, on every render: a live page
    # gains no <script> later, and the cards' "no script in <main>" holds
    return HTMLResponse(_page("Backends", body, "backends", refresh=None if static else live,
                              scripts=_FILTER_JS),
                        status_code=status)


def _new_kind_bar(kind: str) -> str:
    """"+ New"'s choice: a backend on a box / account you have, or a managed host (a
    GPU machine AI-Hub rents, starts and stops) — two plain GET links."""
    items = (("backend", "Backend (LAN box or API account)", "/ui/backends?new=1"),
             ("managed", "Managed host (rented GPU)", "/ui/backends?mhost_new=1"))
    return ('<div class="btabs" data-k="newkind">' + "".join(
        f'<a class="btab{" on" if k == kind else ""}" href="{_esc(h)}">{_esc(lbl)}</a>'
        for k, lbl, h in items) + "</div>")


# Keys a sampling default must never set: they drive routing, streaming, the
# reasoning hand-off and the stats body — a default here would corrupt dispatch.
_SAMPLING_BLOCKED = ("model", "messages", "stream", "stream_options")


# The samplers that get their own named input (label, placeholder). Everything
# else — logit_bias, stop, typical_p, a backend's private knob — goes into the
# free-form "more" JSON box, so no backend sampler is out of reach.
_SAMPLING_FIELDS = (
    ("temperature", "0.85"),
    ("top_p", "0.9"),
    ("top_k", "40"),
    ("min_p", "0.05"),
    ("repetition_penalty", "1.05"),
    ("presence_penalty", "0"),
    ("frequency_penalty", "0"),
)


def _sampling_num(raw: str):
    """A single sampler input → number (or None if blank). Accepts a German
    decimal comma. Returns (value, error)."""
    s = (raw or "").strip().replace(",", ".")
    if not s:
        return None, ""
    try:
        v = json.loads(s)
    except Exception:
        return None, f"'{s}' is not a number"
    if not isinstance(v, (int, float)) or isinstance(v, bool):
        return None, f"'{s}' is not a number"
    return v, ""


def _parse_sampling_form(f: dict, prefix: str = "smp_") -> tuple:
    """Read the sampling defaults out of a submitted form: one named input per
    common sampler plus a free-form JSON box for the rest.
    Returns (values, error) — a non-empty error means reject the save."""
    out: dict = {}
    for key, _ph in _SAMPLING_FIELDS:
        v, err = _sampling_num(f.get(prefix + key, ""))
        if err:
            return {}, f"sampling defaults · {key}: {err}"
        if v is not None:
            out[key] = v
    raw = (f.get(prefix + "more", "") or "").strip()
    if raw:
        try:
            d = json.loads(raw)
        except Exception as e:
            return {}, f"sampling defaults · more: invalid JSON ({e})"
        if not isinstance(d, dict):
            return {}, 'sampling defaults · more: must be a JSON object, e.g. {"typical_p": 0.95}'
        bad = [k for k in d if k in _SAMPLING_BLOCKED or k.startswith("_")]
        if bad:
            return {}, f"sampling defaults · more: these keys are not allowed: {', '.join(sorted(bad))}"
        dup = [k for k in d if k in dict(_SAMPLING_FIELDS)]
        if dup:
            return {}, (f"sampling defaults · more: {', '.join(sorted(dup))} "
                        "has its own field above — set it there, not in the JSON box")
        out.update(d)
    return out, ""


def _sampling_inputs(cur, prefix: str = "smp_", raw: Optional[dict] = None) -> str:
    """Render the sampler inputs, pre-filled from a stored dict. Unknown keys
    (anything without its own field) land in the 'more' JSON box. `raw` (a refused
    form) wins: its strings are shown exactly as typed, the bad one included."""
    d = cur if isinstance(cur, dict) else {}
    known = dict(_SAMPLING_FIELDS)
    rows = "".join(
        _field(key.replace("_", " "),
               _inp(prefix + key, raw.get(prefix + key, "") if raw is not None else d.get(key, ""),
                    placeholder=ph, typ="number", step="any"),
               short=True)
        for key, ph in _SAMPLING_FIELDS)
    rest = {k: v for k, v in d.items() if k not in known}
    more = (raw.get(prefix + "more", "") if raw is not None
            else (json.dumps(rest, ensure_ascii=False) if rest else ""))
    return rows + _field("more (JSON)",
                         _textarea(prefix + "more", more, 2,
                                   '{"typical_p": 0.95, "stop": ["###"]}'))


def _int_field(raw, label: str, blank: str, minimum: int = 0) -> tuple:
    """A whole-number form field → (value, error). Blank → (None, "") = `blank`, the
    ONE way to say "unset". Anything else that is not a plain integer ≥ minimum is an
    error — "1.5", "-1", "1e3" and "5,00" used to fall through to "unset" (for a
    concurrency cap or a quota: unlimited) without a word."""
    s = str(raw or "").strip()
    if not s:
        return None, ""
    if re.fullmatch(r"[0-9]+", s) and int(s) >= minimum:
        return int(s), ""
    return None, f"{label}: '{s}' is not a whole number ≥ {minimum} (blank = {blank})"


def _float_field(raw, label: str, blank: str, minimum: float = 0.0) -> tuple:
    """Like _int_field for a decimal: a German decimal comma is accepted ("5,00" = 5),
    anything non-finite or below `minimum` is an error."""
    s = str(raw or "").strip()
    if not s:
        return None, ""
    try:
        v = float(s.replace(",", "."))
    except ValueError:
        v = None
    if v is None or not math.isfinite(v) or v < minimum:
        return None, f"{label}: '{s}' is not a number ≥ {minimum:g} (blank = {blank})"
    return v, ""


def _apply_power_fields(f: dict, b: dict) -> list:
    """The power control's three fields of form 'f' onto facet dict 'b' (power.py) →
    the problems (empty = fine). ONE implementation for the Power tab's Save and the
    legacy full-field backend Save. Blank 'power ssh' = no power control; the port and
    the script are kept on their own (a script typed before the host is known is not
    thrown away); blank/22 port = the default (absent)."""
    problems = []
    pssh = (f.get("power_ssh", "") or "").strip()
    pport_typed = (f.get("power_ssh_port", "") or "").strip()
    pscript = (f.get("power_script", "") or "").strip()
    if pssh:
        b["power_ssh"] = pssh
        if not power.target_ok(pssh):
            problems.append(f"power ssh: '{pssh}' is not user@host (plain letters, digits, "
                            ". _ -; the user is required)")
    else:
        b.pop("power_ssh", None)
    pport, pport_err = _int_field(pport_typed, "power ssh port", "22", minimum=1)
    if not pport_err and pport is not None and pport > 65535:
        pport_err = f"power ssh port: '{pport_typed}' is not a port (1–65535)"
    if pport_err:
        problems.append(pport_err)
    if pport is not None and not pport_err and pport != 22:
        b["power_ssh_port"] = pport
    else:
        b.pop("power_ssh_port", None)            # blank/22 = the default
    if pscript:
        b["power_script"] = pscript
        if not power.script_ok(pscript):
            problems.append(f"power script: '{pscript}' must be an absolute path without "
                            "spaces, quotes or '..' (it goes into the authorized_keys line)")
    else:
        b.pop("power_script", None)
    return problems


async def backend_power_save(request: Request):
    """The Power tab's Save (POST /ui/backends/power-save): which facet the power
    control switches + its power ssh / port / script, validated by _apply_power_fields
    and stored ON THAT FACET (state, keys and host-key pins are keyed by its backend id
    — nothing moves). Refused (400, the tab's form as typed): a facet that is not one
    of this backend's _power_facets, and ANOTHER facet while one already carries
    power_ssh — clear it there first (never two power-controlled facets on one backend
    through this tab, never keys moved silently). Saved → ?b=<row>&tab=power."""
    f = await _form(request)
    rname = (f.get("row", "") or "").strip()
    row = store.get_backend_host(rname) if (rname and store.is_active()) else None
    if row is None:
        return RedirectResponse(_bk_href("", msg=f"no backend named '{rname}' — nothing saved"),
                                status_code=303)
    bid = (f.get("facet", "") or "").strip()
    typed = {k: (f.get(k, "") or "").strip() for k in ("facet", "power_ssh", "power_ssh_port",
                                                       "power_script")}
    fac = next((x for x in _power_facets(row) if _bid(x) == bid), None)
    problems = []
    if fac is None:
        problems.append(f"'{bid}' is not a local facet of {rname} — the power control switches "
                        "a facet with a LAN url that is not on a managed host")
    else:
        others = [x for x in row.get("facets") or []
                  if _bid(x) != bid and str(x.get("power_ssh") or "").strip()]
        if others:
            o = others[0]
            problems.append(f"{_facet_type_label(o.get('type', 'openai'))} · {o.get('name')} "
                            "already carries this backend's power control — select it, clear "
                            "power ssh and Save first (its key and host-key pin stay with it)")
    b = dict(fac or {})
    if not problems:
        problems += _apply_power_fields(f, b)
    if problems:
        return await _backends_view({"b": rname}, status=400, sel=rname, tab="power",
                                    forms={"power": _power_form(row, typed, problems[0])})
    store.upsert_backend(b, host_row=rname)
    _apply_backends()                       # power_keys_ensure runs on the backend change
    logger.info(f"ui: backend '{rname}': power control of {bid} saved"
                + (" (cleared)" if not b.get("power_ssh") else ""))
    return RedirectResponse(_bk_href(rname, "power"), status_code=303)


async def backend_save(request: Request):
    """A facet's Save (its tab's form; also any POST naming the full field set). Only
    the field groups the POST carries are read (_posted_groups) — a group it does not
    carry keeps every stored value, its type-cleanup included: the facet form renders
    only its own type's fields, and an absent field used to read as "cleared". The url:
    blank, or equal to what the backend's address derives (store.derive_facet_url), is
    stored as "" — derived at runtime — and refused where there is no default; a facet
    attached to a managed host keeps its tunnel url (the 'managed' group owns it).
    Refusals are answered BEFORE the store is touched, with the form as typed (400)."""
    f = await _form(request)
    G = _posted_groups(f)
    name = (f.get("name", "") or "").strip()
    url = (f.get("url", "") or "").strip().rstrip("/")
    new_type = (f.get("type", "openai") or "openai").strip()
    orig = (f.get("orig", "") or "").strip()
    oname, otype = _parse_bid(orig) if orig else (name, new_type)
    problems = []
    # start from the stored facet (by old identity) so fields this form does not carry
    # (enabled, local_port, every group it did not post) survive; merge the form over it
    old = dict(store.get_backend(oname, otype) or {}) if orig else dict(store.get_backend(name, new_type) or {})
    if orig and not old:
        problems.append(f"backend {orig} no longer exists — nothing saved")
    b = dict(old)
    b.pop("thunder", None)       # the pre-managed-hosts Thunder block: nothing reads it
    # The backend (row) it is in — its address derives the url. An existing facet's row
    # is where it IS (membership is explicit); a new one names it (host_row).
    row_name = (store.backend_host_of(oname, otype) if orig else None) or \
        ((f.get("host_row", "") or "").strip() or None)
    row = store.get_backend_host(row_name) if row_name else None
    if row_name and row is None:
        problems.append(f"backend '{row_name}' no longer exists — nothing saved")
    address = str((row or {}).get("address") or "")
    # ── the managed-host attachment (group 'managed'): a managed host (select) or free
    # text — one 'host' stored. A managed host's backend is a SERVICE on its VM, reached
    # through the gateway's ssh tunnel: its url is DERIVED from the tunnel's local port
    # on Save, whatever the (readonly) field still holds.
    mhost = rp = rp_typed = _e = None
    if "managed" in G:
        mhost = (f.get("host_managed", "") or "").strip()
        host_txt = (f.get("host", "") or "").strip()
        rp_typed = (f.get("remote_port", "") or "").strip()
        rp, _e = _int_field(rp_typed, "remote port", "required", minimum=1)
        if rp is not None and not _e and rp > 65535:
            _e = "not a port"
        if mhost:
            problems += _managed_host_problems(mhost, name, new_type, (oname, otype),
                                               None if _e else rp, rp_typed)
        else:
            # Detached (or never attached): the tunnel URL goes with the host — a backend
            # left on a 127.0.0.1 port nothing forwards any more looks configured and is
            # dead, so the real URL must be typed.
            olp = old.get("local_port")
            if olp is not None and url == f"http://127.0.0.1:{olp}":
                url = ""
    attached = bool(mhost) if "managed" in G else _facet_managed(old)
    if attached and "managed" not in G:
        url = str(old.get("url") or "")        # the tunnel end stays the attachment's
    derived = store.derive_facet_url(address, new_type)
    if not attached:
        if url and url == derived:
            url = ""                            # = the default: derived at runtime
        elif (new_type in store.VENDOR_URLS and url
              and url in store.VENDOR_URLS.values()):
            # ANOTHER vendor's base on a vendor facet (a type switched in a hand-written
            # POST, a copied form) is never meant: it would send this account's key to
            # that vendor. Treated as blank — the facet's own vendor is derived.
            url = ""
    if not name:
        problems.insert(0, "name is required")
    elif not url and not attached and not derived:
        problems.insert(0, f"url is required: there is no default for a {new_type} facet"
                        + (f" at '{address}'" if address else " without an address")
                        + (" — type the backend's real URL (the tunnel URL went with the "
                           "managed host)" if old.get("local_port") is not None else
                           " — type the full URL, or set the backend's address (General)"))
    if "llm" in G:
        # A price rule that does not parse would be dropped at read time (a paid model
        # then shows "unknown") — refused here instead, so a typo never goes unnoticed.
        for line in str(f.get("model_pricing", "") or "").splitlines():
            if line.strip() and not line.strip().startswith("#") and not adapters.parse_model_pricing(line):
                problems.append(f"price rule '{line.strip()}' is not model-glob=input/output"
                                "[/cache read[/cache write]] (USD per 1M tokens, non-negative)")
    if name and (not orig or (name, new_type) != (oname, otype)) and (
            store.get_backend(name, new_type)
            or any(_bid(x) == f"{new_type}:{name}" for x in _gateway_info().get("backends", []))):
        # A new backend (or a rename) onto an existing identity used to MERGE into that
        # backend's stored row and overwrite it.
        problems.append(f"a {new_type} backend named '{name}' already exists — pick another "
                        "name, or edit that one")
    if name and new_type in adapters.GEN_TYPES:
        # Generation candidates name their backend by NAME, resolved per kind — and
        # 'comfyui' and 'runpod' are ONE kind. Two such backends named alike make every
        # name-only lookup ambiguous, so local work could silently run (paid) on RunPod.
        kind = adapters.backend_kind({"type": new_type})
        for x in [*store.list_backends(), *_gateway_info().get("backends", [])]:
            xt = x.get("type", "openai")
            if (x.get("name") == name and xt != new_type and xt in adapters.GEN_TYPES
                    and adapters.backend_kind({"type": xt}) == kind
                    and not (orig and (name, xt) == (oname, otype))):
                problems.append(f"a {xt} backend named '{name}' already exists — a {new_type} "
                                "backend may not share its name (alias candidates name their "
                                "backend by name); pick another name")
                break
    # ── core: identity, url, cost tier, the facet's own limits, the api key ──
    b.update({"name": name, "type": new_type, "url": url})
    paid = new_type in adapters.BILLING_TYPES or bool(f.get("paid"))
    if paid or "paid" in old:
        b["paid"] = paid                # absent = unpaid: an unticked box never adds the key
    else:
        b.pop("paid", None)
    mc, mc_err = _int_field(f.get("max_concurrent"), "max_concurrent", "unlimited")
    if mc_err:
        problems.append(mc_err)
    if mc is not None:
        b["max_concurrent"] = mc
    else:
        b.pop("max_concurrent", None)
    di, di_err = _int_field(f.get("discovery_interval_s"), "discovery interval s",
                            "type default", minimum=1)
    if di_err:
        problems.append(di_err)
    if di is not None:
        b["discovery_interval_s"] = di
    else:
        b.pop("discovery_interval_s", None)
    ak = (f.get("api_key", "") or "").strip()
    if ak:
        b["api_key"] = ak
    elif f.get("api_key_clear"):
        b.pop("api_key", None)
    if "managed" in G:
        host = mhost or host_txt
        if host:
            b["host"] = host
        else:
            b.pop("host", None)                    # blank = derive from the URL host/IP
        # The command service's text is kept as typed (a script's whitespace is its
        # own); only a blank one is "unset". Kept for an openai backend whatever its
        # host, so a detach does not throw away a setup script someone wrote.
        for sk in ("svc_setup", "svc_start"):
            sv = f.get(sk, "") or ""
            if new_type == "openai" and sv.strip():
                b[sk] = sv
            else:
                b.pop(sk, None)
        sh = (f.get("svc_health", "") or "").strip()
        if new_type == "openai" and sh:
            b["svc_health"] = sh
        else:
            b.pop("svc_health", None)               # blank = services.HEALTH_DEFAULT
    if "comfy" in G:
        cid = (f.get("comfy_input_dir", "") or "").strip().rstrip("/")
        if cid:
            b["comfy_input_dir"] = cid
        else:
            b.pop("comfy_input_dir", None)
    if "managed" in G:
        if mhost:
            b["remote_port"] = rp if (rp is not None and not _e) else rp_typed
            for dk, dv in _MANAGED_COMFY_DIRS.items():
                if new_type == "comfyui" and not b.get(dk):
                    b[dk] = dv
            prof = services.profile_for(b)
            if prof is not None and not problems:
                problems += prof.validate(b)       # fixed texts — never the admin's own
            if not problems:
                try:
                    lp = _assign_local_port(name, new_type,
                                            (oname, otype) if orig else None)
                except Exception as e:              # the range is exhausted
                    problems.append(f"no local port for the tunnel: {e}")
                else:
                    b["local_port"] = lp
                    b["url"] = url = f"http://127.0.0.1:{lp}"
        else:
            b.pop("remote_port", None)
            b.pop("local_port", None)
    if "llm" in G:
        mctx = (f.get("model_context", "") or "").strip()
        if mctx:
            b["model_context"] = mctx               # 'glob=tokens' lines; parsed on every read
        else:
            b.pop("model_context", None)
        mprc = (f.get("model_pricing", "") or "").strip()
        if mprc:
            b["model_pricing"] = mprc               # 'glob=in/out[/cr[/cw]]' lines; parsed on every read
        else:
            b.pop("model_pricing", None)
    # Model whitelist / blacklist (globs, subtract) and the extra-model list (exact ids,
    # add), applied to the discovered model set of EVERY backend type (a ComfyUI
    # checkpoint list included).
    # (Every group's reads sit in their own `if "<group>" in G` block with literal key
    # tuples — test_backend_form_tabs derives each group's keys from this source.)
    if "models" in G:
        for mk in ("models_allow", "models_deny", "models_extra"):
            mv = (f.get(mk, "") or "").strip()
            if mv:
                b[mk] = mv
            else:
                b.pop(mk, None)                 # blank = no filter (never an empty glob)
    # boolean flags: checkbox present → True, absent → drop the key (= False)
    # ('prompt_cache' is no flag any more — cache breakpoints are kept automatically,
    # adapters.OpenAIAdapter.keeps_cache_control; a stored value is left alone, ignored.)
    if "llm" in G:
        for mk in ("decision_models",):
            mv = (f.get(mk, "") or "").strip()
            if mv:
                b[mk] = mv
            else:
                b.pop(mk, None)
        for flag in ("chat_only", "serverless_only", "local"):
            if f.get(flag):
                b[flag] = True
            else:
                b.pop(flag, None)
    if "comfy" in G:
        for flag in ("auto_restart",):
            if f.get(flag):
                b[flag] = True
            else:
                b.pop(flag, None)
    legacy = len(G) == len(_FACET_GROUPS)       # every group: the full-form contract
    comfy = new_type == "comfyui"
    if "comfy" in G:
        # ComfyUI-only fields: validated for a ComfyUI backend only — in the full-form
        # contract they sat hidden for any other type, and are dropped below anyway.
        for nkey in ("restart_cooldown_s", "stuck_after_s", "self_retries", "max_wait"):
            v, v_err = _int_field(f.get(nkey), nkey.replace("_", " "), "the default")
            if v_err and comfy:
                problems.append(v_err)
            if v:
                b[nkey] = v
            else:
                b.pop(nkey, None)              # blank/0 = defaults (600 / 90 / no self-retry / 600)
        # float — sub-second polling is legitimate
        pi_val, pi_err = _float_field(f.get("poll_interval"), "poll interval s", "1 s")
        if pi_err and comfy:
            problems.append(pi_err)
        if pi_val:
            b["poll_interval"] = pi_val
        else:
            b.pop("poll_interval", None)       # blank/0/garbage = the 1.0 s default
    # A cloud backend (Meshy, Tripo, …): a cloud task API — its max_wait/poll_interval
    # arrive under cloud_* names (the full form also rendered the ComfyUI pair).
    if "cloud" in G and new_type in adapters.CLOUD_TYPES:
        if new_type in adapters.BILLING_TYPES:
            b["paid"] = True                   # billed tasks; flat subscriptions are operator-chosen
        for src, dst, cast in (("cloud_max_wait", "max_wait", int),
                               ("cloud_poll_interval", "poll_interval", float)):
            parse = _int_field if cast is int else _float_field
            fv, fv_err = parse(f.get(src), src[len("cloud_"):].replace("_", " "),
                               "the vendor default")
            if fv_err:
                problems.append(fv_err)
            val = cast(fv or 0)
            if val > 0:
                b[dst] = val
            else:
                b.pop(dst, None)               # blank = the kind's own defaults
        if legacy:
            # the full form's hidden ComfyUI fields never apply to a cloud kind; a facet
            # form does not carry them, so a stored value is left alone there
            for k in ("comfy_input_dir", "auto_restart", "restart_cooldown_s",
                      "stuck_after_s", "self_retries"):
                b.pop(k, None)
    if "arliai" in G:
        if new_type == "arliai":
            pixels, pixel_err = _int_field(f.get("max_image_pixels"), "max image pixels",
                                           "3,000,000", minimum=1)
            if pixel_err:
                problems.append(pixel_err)
            if pixels is not None:
                b["max_image_pixels"] = pixels
            else:
                b.pop("max_image_pixels", None)
            b.pop("poll_interval", None)           # synchronous SDNext call, no task polling
        else:
            b.pop("max_image_pixels", None)
    # RunPod Serverless: paid by nature, its own timing fields (rp_*), and a URL that
    # must name an endpoint — discovery would otherwise go DOWN with a less helpful text.
    if "runpod" in G:
        if new_type == "runpod":
            b["paid"] = True
            volume = (f.get("volume") or "").strip()
            b["volume"] = volume
            refusal = _volume_field_refusal(volume)
            if refusal:
                problems.append(refusal)
            if not volume:
                b.pop("volume", None)
            if url and not adapters.runpod_endpoint_id(url):
                problems.append("url must be https://api.runpod.ai/v2/<endpoint id>")
            for src, dst, cast, blank in (("rp_max_wait", "max_wait", int, "600 s"),
                                          ("rp_poll_interval", "poll_interval", float, "2 s"),
                                          ("queue_max_s", "queue_max_s", int, "300 s"),
                                          ("cost_per_hour", "cost_per_hour", float, "no estimate")):
                fv, fv_err = _float_field(f.get(src), src.replace("rp_", "").replace("_", " "), blank)
                if fv_err:
                    problems.append(fv_err)
                val = cast(fv or 0)
                if val > 0:
                    b[dst] = val
                else:
                    b.pop(dst, None)
            if legacy:
                for k in ("comfy_input_dir", "auto_restart", "restart_cooldown_s",
                          "stuck_after_s"):
                    b.pop(k, None)
        else:
            b.pop("volume", None)
            b.pop("queue_max_s", None)
            b.pop("cost_per_hour", None)
    # Anthropic: stored credential or client OAuth, plus the configured model list.
    # Client OAuth cannot discover models without a request's token.
    if "anthropic" in G:
        if new_type == "anthropic":
            auth_mode = f.get("auth_mode") or "subscription"
            b["auth_mode"] = auth_mode if auth_mode in ("api_key", "passthrough") else "subscription"
            models = [m.strip() for m in (f.get("models", "") or "").split(",") if m.strip()]
            if models:
                b["models"] = models
            else:
                b.pop("models", None)
                if b["auth_mode"] == "passthrough":
                    problems.append("models: client OAuth requires at least one configured model id")
        else:
            b.pop("auth_mode", None)
            b.pop("models", None)
    # ── power control (power.py), its own group: the legacy full-field POST only —
    # a facet tab never posts it (_posted_groups); the Power tab saves through
    # backend_power_save, the same _apply_power_fields
    if "power" in G:
        problems += _apply_power_fields(f, b)
    sd, sd_err = ({}, "")
    if "sampling" in G:
        sd, sd_err = _parse_sampling_form(f)
        if sd_err:
            problems.append(sd_err)
    if problems:
        return await _refuse_backend(problems[0], b, f, orig, row_name, G)
    if "sampling" in G:
        if sd:
            b["sampling_defaults"] = sd
        else:
            b.pop("sampling_defaults", None)        # blank = forward the client body untouched
    renamed = 0
    dest = None if orig else row_name
    if orig and (oname != name or otype != new_type):
        # identity changed (rename / type change): the new identity is a NEW facet, so
        # it is put into the row the old one was in — membership is explicit (backends
        # v2 phase 4), a rename must not regroup the backend by its URL
        dest = store.backend_host_of(oname, otype)
        store.delete_backend(oname, otype)      # the row stays (rows persist when empty)
        if oname != name:
            renamed = store.rename_backend_references(oname, name)   # re-point aliases
    if dest is not None and store.backend_host_of(name, new_type) is not None:
        dest = None                # a taken identity is refused above; never raise here
    store.upsert_backend(b, host_row=dest)
    _apply_backends()
    if renamed:
        _apply_chat_aliases()              # chat aliases changed → rebind the router
    logger.info(f"ui: saved backend '{name}' ({b['type']} {url or '(derived url)'})"
                + (f" — re-pointed {renamed} alias(es) from '{oname}'" if renamed else ""))
    back = store.backend_host_of(name, new_type)
    return RedirectResponse(_bk_href(back or "", f"f:{new_type}:{name}" if back else ""),
                            status_code=303)


def _managed_host_problems(mhost: str, name: str, btype: str, prev: tuple,
                           rp: Optional[int], rp_typed: str) -> list:
    """Why backend `(name, btype)` cannot be a service on managed host `mhost` — the
    rules the host's controller would otherwise only find at runtime (it then shows the
    service `down` and never starts it): the host exists, the type has a service
    profile, a config-defined backend is never attached (R-K3 — its store copy would be
    rewritten on every start/stop and override config wholesale), a remote port that is
    a port and free on that host (the probe would find the OTHER service), one ComfyUI
    per host, and no two command services with one file-name slug (R-W8). The texts are
    fixed and name only backends/ports, never an admin's script."""
    entries = _managed_host_entries()
    if entries is None:
        return ["managed hosts are unreadable right now — nothing saved, try again"]
    if mhost not in entries:
        return [f"managed host '{mhost}' does not exist"]
    if services.profile_for({"type": btype}) is None:
        return [f"type {btype} cannot run on a managed host (only comfyui and openai "
                "services can)"]
    bid, pbid = f"{btype}:{name}", f"{prev[1]}:{prev[0]}"
    config = {_bid(x) for x in _gateway_info().get("backends", [])
              if x.get("source") == "config"}
    if bid in config:
        return [f"'{name}' is a config-defined backend — it cannot be attached to a managed "
                "host; create it in the console instead"]
    if rp is None:
        return [f"remote port: '{rp_typed}' is not a port — a whole number 1–65535 is "
                "required" if rp_typed else "remote port is required (1–65535)"]
    out = []
    for x in store.list_backends():
        xb = _bid(x)
        if (xb in (bid, pbid) or xb in config
                or str(x.get("host") or "").strip() != mhost):
            continue
        xprof = services.profile_for(x)
        if xprof is None:
            continue                            # never runs there — holds nothing
        xrp = x.get("remote_port") or xprof.default_port
        if xrp == rp:
            out.append(f"remote port {rp} is already used by {x.get('name')} on {mhost} "
                       "— pick another port")
        if btype == "comfyui" and xprof is services.COMFY:
            out.append(f"a second ComfyUI on one host is not supported ({x.get('name')} "
                       f"runs on {mhost})")
        if (btype == "openai" and xprof is services.COMMAND
                and services.slug(x.get("name")) == services.slug(name)):
            out.append(f"name slug '{services.slug(name)}' collides with {x.get('name')} on "
                       f"{mhost} (the service's files on the VM) — pick another name")
    return out


async def _refuse_backend(msg: str, b: dict, f: dict, orig: str, row_name: Optional[str] = None,
                          groups: Optional[set] = None) -> HTMLResponse:
    """A refused facet Save: the Backends tab with that facet's tab open, its form as
    TYPED (carrying the same field groups) and the reason, status 400 — the rest of the
    backend as stored. Without a backend to show (a POST naming none) the form alone."""
    shown = dict(b)
    cloud = b.get("type") in adapters.CLOUD_TYPES
    rp = b.get("type") == "runpod"
    for key, src in (("max_concurrent", "max_concurrent"), ("restart_cooldown_s", "restart_cooldown_s"),
                     ("discovery_interval_s", "discovery_interval_s"),
                     ("stuck_after_s", "stuck_after_s"), ("self_retries", "self_retries"),
                     ("remote_port", "remote_port"),
                     ("max_wait", "cloud_max_wait" if cloud else ("rp_max_wait" if rp else "max_wait")),
                     ("poll_interval", "cloud_poll_interval" if cloud else
                      ("rp_poll_interval" if rp else "poll_interval")),
                     ("max_image_pixels", "max_image_pixels"),
                     ("queue_max_s", "queue_max_s"), ("cost_per_hour", "cost_per_hour"),
                     ("power_ssh_port", "power_ssh_port")):
        typed = (f.get(src, "") or "").strip()
        if typed:
            shown[key] = typed                  # the bad value too — the reason names it
    typed_url = (f.get("url", "") or "").strip()
    if typed_url and not _facet_managed(b):
        shown["url"] = typed_url                # as typed (a derived-equal one shows blank)
    row = store.get_backend_host(row_name) if row_name else None
    # the groups the re-shown tab carries: never "power" (the Power tab's), "managed"
    # only for a facet that is attached (a legacy full POST names it for any facet)
    shape = tuple(g for g in _FACET_GROUPS if g in (groups or set()) and g != "power"
                  and (g != "managed" or _facet_managed(b)))
    oname, otype = _parse_bid(orig) if orig else (b.get("name"), b.get("type", "openai"))
    key = f"f:{otype}:{oname}"
    form = _facet_form(shown, row or {"name": row_name or ""}, err=msg, raw=f,
                       groups=shape or None, orig=orig or None)
    if row is not None and any(_tab_key(x) == key for x in row.get("facets") or []):
        return await _backends_view({"b": row["name"]}, status=400, sel=row["name"], tab=key,
                                    forms={key: form})
    head = _pane_head(f"{_esc(_facet_type_label(otype))} · {_esc(oname)}",
                      _facet_form_id(orig or _bid(shown)))
    return await _backends_view({}, detail=head + form, status=400)


# What a delete clears, and what it deliberately does not — the wording the confirm
# and result pages share, so both explain the same rule with the same words.
_REF_CLEARED = (
    ("gen", "media aliases", "the candidate goes; the alias and its workflow stay"),
    ("chat", "chat aliases", "the backend's entry goes"),
    ("chat_empty", "chat aliases left mapping nothing",
     "the alias stays, but routes nowhere until you give it a backend"),
    ("rule", "reasoning rules", "the backend drops out of the rule's list"),
    ("user", "user grants", "the whole-backend grant goes from the allow-list"),
)
_REF_KEPT = (
    ("gen_last", "media aliases whose only backend this is",
     "kept: the workflow lives in that candidate — removing it would leave the alias "
     "standing without its workflow"),
    ("rule_last", "reasoning rules whose only backend this is",
     "kept: an empty backend list means EVERY backend, so removing it would silently "
     "widen the rule"),
    ("user_alias", "allow-list entries that name an alias too",
     "kept: the entry grants that alias, not this backend"),
)


def _refs_rows(found: dict, spec) -> str:
    return "".join(
        f"<tr><td>{len(names)}</td><td>{_esc(label)}</td>"
        f"<td><code>{_esc(', '.join(names))}</code></td>"
        f"<td class='muted'>{_esc(why)}</td></tr>"
        for key, label, why in spec if (names := found.get(key) or []))


def _refs_table(found: dict, spec, title: str, hint: str = "") -> str:
    rows = _refs_rows(found, spec)
    if not rows:
        return ""
    return (f"<h3>{title}</h3>" + (f"<p class='hint'>{hint}</p>" if hint else "")
            + f"<table><tr><th></th><th>what</th><th>which</th><th></th></tr>{rows}</table>")


async def backend_del(request: Request):
    """Delete a backend — and clear its name out of the store with it.

    A delete used to remove the backend row alone, so every alias that named it kept
    a candidate pointing at nothing: the backend stayed visible in Media aliases long
    after it was gone (reported 2026-08-27 for evo-x2-gpu, 25 stale references).
    `rename_backend_references` had done this for renames since forever; this is the
    missing counterpart. When something does point at the backend, the click lands on
    a confirm page first — that is the check that was missing — and REFERENCES are all
    that ever get cleared: no alias, rule or user is deleted here."""
    bid = (request.query_params.get("id", "") or request.query_params.get("name", "") or "").strip()
    if not bid:
        return RedirectResponse("/ui/backends", status_code=303)
    name, typ = _parse_bid(bid)
    row = _facet_row(bid)                       # where to come back to (its General tab)
    back = _bk_href(row or "", "general" if row else "")
    found = store.backend_references(name) if store.is_active() else {}
    hits = sum(len(v) for v in found.values())

    if hits and request.query_params.get("confirm") != "1":
        body = (f"<h2>Delete backend <code>{_esc(name)}</code>?</h2>"
                "<p class='hint'>It is still named in the store. Deleting removes those "
                "references as well — nothing else: every alias, rule and user stays, they "
                "just stop pointing at this backend.</p>"
                + _refs_table(found, _REF_CLEARED, "Will be cleared")
                + _refs_table(found, _REF_KEPT, "Will be left alone",
                              "Removing these would destroy or widen something, so they stay "
                              "and keep naming a backend that no longer exists — handle them "
                              "yourself if that matters.")
                + '<div class="actions">'
                + _btn("Delete and clean up", f"/ui/backends/delete?id={quote(bid)}&confirm=1", "danger")
                + _btn("Cancel", back, "secondary") + "</div>")
        return HTMLResponse(_page(f"Delete {name}", body, "backends"))

    if hits:
        store.delete_backend_references(name)
    store.delete_backend(name, typ)
    _apply_backends()
    if found.get("chat") or found.get("chat_empty"):
        _apply_chat_aliases()
    if found.get("rule"):
        _apply_reasoning()
    if found.get("user"):
        _apply_users()
    logger.info(f"ui: deleted backend '{name}' ({typ})"
                + (f" — cleared {hits} reference(s)" if hits else ""))
    if not hits:
        return RedirectResponse(back, status_code=303)
    body = (f"<h2>Backend <code>{_esc(name)}</code> deleted</h2>"
            + _refs_table(found, _REF_CLEARED, "Cleared")
            + _refs_table(found, _REF_KEPT, "Left alone — still naming a backend that is gone")
            + f'<div class="actions">{_btn("← Backends", back, "secondary")}</div>')
    return HTMLResponse(_page(f"Deleted {name}", body, "backends"))


async def backend_runpod_probe(request: Request):
    """Start a RunPod probe in the background; the list shows its progress (live)."""
    bid = (request.query_params.get("id", "") or "").strip()
    if _runpod_probe and bid:
        _runpod_probe(bid)
    return _facet_back(bid)


async def backend_restart(request: Request):
    """Fire-and-forget ComfyUI service restart (ComfyUI-Manager reboot)."""
    bid = (request.query_params.get("id", "") or "").strip()
    if _restart_comfy and bid:
        _restart_comfy(bid)
    return _facet_back(bid)


async def backend_drain(request: Request):
    """Graceful offline: stop new requests now, disable once in-flight drains to 0."""
    bid = (request.query_params.get("id", "") or "").strip()
    if _drain_backend and bid:
        _drain_backend(bid)
    return _facet_back(bid)


async def backend_undrain(request: Request):
    bid = (request.query_params.get("id", "") or "").strip()
    if _cancel_drain and bid:
        _cancel_drain(bid)
    return _facet_back(bid)


async def backend_enable(request: Request):
    """Bring a disabled backend back online (counterpart to drain)."""
    bid = (request.query_params.get("id", "") or "").strip()
    if _set_backend_enabled and bid:
        _set_backend_enabled(bid, True)
    return _facet_back(bid)


# ── Backend power control (power.py): the row's buttons and the form's key/pin ──

def _power_msg(msg: str, bid: str = "") -> RedirectResponse:
    """A power action's answer → back to the facet's backend, Power tab, the text as
    `msg` (the Backends page when the facet is in no row)."""
    row = _facet_row(bid)
    return RedirectResponse(_bk_href(row or "", "power" if row else "", str(msg)),
                            status_code=303)


async def backend_power(request: Request):
    """Switch off / Switched on again / Check status / Cancel (`do`): runs in the
    background; the row follows live, the answer comes back as the message."""
    f = await _form(request)
    bid = (f.get("id") or request.query_params.get("id", "") or "").strip()
    do = (f.get("do") or request.query_params.get("do", "") or "").strip()
    if _power_action is None or not bid:
        msg = "power control is not available"
    elif do not in ("off", "on", "status", "cancel"):
        msg = "unknown power action"
    else:
        try:
            msg = str(await _power_action(bid, do))
        except Exception as e:                          # noqa: BLE001 — say it, don't 500
            msg = f"power {do} failed: {type(e).__name__}: {e}"
    logger.info(f"ui: power {do!r} on {bid!r} → {msg}")
    return _power_msg(msg, bid)


async def backend_power_key(request: Request):
    """Generate the backend's power key (idempotent) — an explicit POST, never a view."""
    bid = (request.query_params.get("id", "") or "").strip()
    if _power_keygen is None or not bid:
        msg = "power control is not available"
    else:
        try:
            msg = str(await _power_keygen(bid))
        except Exception as e:                          # noqa: BLE001
            msg = f"key not generated: {type(e).__name__}: {e}"
    return _power_msg(msg, bid)


async def backend_power_scan(request: Request):
    """"Fetch host key": ssh-keyscan the power host; the fingerprint comes back as the
    message and is kept in memory until Confirm."""
    bid = (request.query_params.get("id", "") or "").strip()
    if _power_scan is None or not bid:
        msg = "power control is not available"
    else:
        try:
            msg = str(await _power_scan(bid))
        except Exception as e:                          # noqa: BLE001
            msg = f"host key not fetched: {type(e).__name__}: {e}"
    logger.info(f"ui: power host-key scan {bid!r} → {msg}")
    return _power_msg(msg, bid)


async def backend_power_pin(request: Request):
    """"Confirm": pin the fetched key — only if it is still the one whose fingerprint
    the button carried."""
    f = await _form(request)
    bid = (f.get("id") or request.query_params.get("id", "") or "").strip()
    fp = (f.get("fp") or request.query_params.get("fp", "") or "").strip()
    if _power_pin is None or not bid:
        msg = "power control is not available"
    elif not fp:
        msg = "no fingerprint confirmed — nothing pinned"
    else:
        try:
            msg = str(_power_pin(bid, fp))
        except Exception as e:                          # noqa: BLE001
            msg = f"host key not pinned: {type(e).__name__}: {e}"
    logger.info(f"ui: power host-key pin {bid!r} → {msg}")
    return _power_msg(msg, bid)


# ── Managed hosts: form, lifecycle card with its service table, actions ─────────

_HOST_LOG_LINES = 200                        # = hostctl._LOG_MAX: the whole ring
_HOST_PHASE_KIND = {"off": "muted", "ready": "ok", "failed": "bad", "draining": "warn",
                    "pruning": "warn", "snapshotting": "warn", "deleting": "warn"}
_SVC_STATUS_KIND = {"up": "ok", "starting": "warn", "restart pending": "warn",
                    "setup failed": "bad"}


def _provider_name(kind) -> str:
    """The display NAME of a provider kind (hostapi.PROVIDERS), else the kind itself —
    an unknown provider is shown as what the entry says, never hidden."""
    p = hostapi.provider(kind)
    return str(getattr(p[0], "NAME", kind)) if p else str(kind or "?")


def _host_views() -> list:
    """[(name, view)] of every managed host main knows — a controller whose entry is
    gone still shows (its instance may still bill). A view that raises is skipped
    rather than taking the whole Backends tab down."""
    out = []
    for n in sorted(_host_names() or [], key=lambda x: str(x).lower()):
        try:
            v = _host_view(n)
        except Exception as e:                          # noqa: BLE001 — a card, not the tab
            logger.warning(f"ui: host view {n!r} failed: {type(e).__name__}: {e}")
            continue
        if isinstance(v, dict):
            out.append((n, v))
    return out


def _money(v, digits: int = 2) -> str:
    try:
        return f"${float(v):.{digits}f}"
    except (TypeError, ValueError):
        return "—"


def _nbytes(v) -> int:
    """A byte count from the controller's report — 0 for anything that is not one."""
    try:
        return max(0, int(v or 0))
    except (TypeError, ValueError, OverflowError):     # OverflowError: int(inf)
        return 0


def _hms(s) -> str:
    s = _nbytes(s)                       # same guard: a non-number reads as 0
    return f"{s // 3600}h {s % 3600 // 60:02d}m" if s >= 3600 else f"{s // 60}m {s % 60:02d}s"


# ── the model-sync half of the card (hostctl.Controller._plan_view) ──────────
# The view is the controller's in-memory report; every reader below tolerates a missing
# or odd field (the card must never take the Backends tab down). Sizes are decimal GB,
# the unit of the 503 texts (modelsync.status_text), so both say the same number.
_SYNC_PHASES = ("syncing", "ready")          # hostctl._SYNC_PHASES: a plan is made there
_LAN_WAIT_PREFIX = "waiting for LAN source"  # hostctl._LAN_WAIT


def _gb1(n) -> str:
    return f"{_nbytes(n) / 1e9:.1f}"


def _rows(x) -> list:
    """The list items of a view field that are themselves lists (`held`, `unknown`, …)."""
    return [r for r in (x if isinstance(x, list) else []) if isinstance(r, (list, tuple)) and r]


def _sync_status(r: dict) -> str:
    """ready / syncing x % / blocked: reason / waiting for LAN source — one cell."""
    if r.get("ready"):
        return _badge("ready", "ok")
    blocked = [str(b) for b in (r.get("blocked") or []) if b]
    other = [b for b in blocked if not b.startswith(_LAN_WAIT_PREFIX)]
    if other:
        return f'<span class="bad">blocked: {_esc("; ".join(other))}</span>'
    if blocked:
        # configured in Server → Models (the LAN model source is the gateway's)
        return ("<a href='/ui/server?sub=models' title='configure the LAN model source "
                "in Server → Models'>"
                + _badge("waiting for LAN source", "warn", "; ".join(blocked)) + "</a>")
    need, have = _nbytes(r.get("need_bytes")), _nbytes(r.get("have_bytes"))
    pct = min(100, have * 100 // need) if need else 0
    return _badge(f"syncing {pct} %", "warn")


def _sync_notes(r: dict) -> str:
    notes = [_esc(h) for h in (r.get("hints") or []) if h]
    sel = [str(x) for x in (r.get("selectable") or []) if x]
    if sel:
        notes.append(f"client-selectable: <code>{_esc(', '.join(sel))}</code> — only the "
                     "default is synced")
    held = _nbytes(r.get("held"))
    if held:
        notes.append(f"{held} synced file{'s' if held != 1 else ''} held while blocked")
    if r.get("gated_only") and not r.get("ready"):
        notes.append("no other backend serves this alias: its schema and image slots stay "
                     "empty until this sync finishes")
    return "<br>".join(notes)


def _card_src_badge(f: dict, kinds: dict, fallback: dict) -> str:
    """Where this host's plan gets one file — the overview's badge vocabulary: `URL
    failed — LAN` (a URL ended final on this controller, the share's copy syncs), the
    plan's own `source` (`url` → `HF auto` / `URL ✓` by its `origin`), `outdated` (the
    plan syncs the share's copy because the catalog entry no longer matches — known from
    main's source kinds), else `LAN`. A link has no source of its own."""
    if f.get("link"):
        return ""
    p = f.get("path")
    if p in fallback:
        return _badge("URL failed — LAN", "bad", str(fallback.get(p) or ""))
    info = kinds.get(p) if isinstance(kinds.get(p), dict) else {}
    src = f.get("source")
    if src == "url" or (src is None and info.get("kind") in ("url", "hf-auto")):
        hf = (f.get("origin") == "hf-auto") if src == "url" else info.get("kind") == "hf-auto"
        return _badge("HF auto", "ok") if hf else _badge("URL ✓", "ok")
    if info.get("kind") == "outdated":
        return _badge("outdated", "warn", str(info.get("reason") or ""))
    return _badge("LAN", "muted")


def _sync_files_row(alias: str, files, kinds=None, fallback=None) -> str:
    """The expandable per-file rows of one alias: path · size · node <id> (<cls>) ·
    present · source (`_card_src_badge`). `node` names the loader that needs the file —
    the one to `bypass` on this candidate when a switch leaves it unused (spec
    "Doppelte Loader-Zweige")."""
    fs = [f for f in (files if isinstance(files, list) else []) if isinstance(f, dict)]
    if not fs:
        return ""
    kinds = kinds if isinstance(kinds, dict) else {}
    fallback = fallback if isinstance(fallback, dict) else {}
    rows = ""
    for f in fs:
        size = f.get("size")
        node = (f"node {_esc(f.get('node'))} ({_esc(f.get('cls') or '?')})"
                if f.get("node") is not None else "catalog")
        rows += (f'<tr data-k="f-{_esc(f.get("path"))}"><td><code>{_esc(f.get("path"))}</code></td>'
                 f'<td data-sv="{_nbytes(size)}">'
                 + (f"link → <code>{_esc(f['link'])}</code>" if f.get("link")
                    else f"{_gb1(size)} GB" if size is not None else "size unknown")
                 + "</td>"
                 f"<td>{node}</td><td>{'✓ present' if f.get('present') else 'missing'}</td>"
                 f"<td>{_card_src_badge(f, kinds, fallback)}</td></tr>")
    return (f'<tr data-k="ms-{_esc(alias)}-files"><td colspan="6"><details><summary>'
            f"{len(fs)} file{'s' if len(fs) != 1 else ''}</summary><table><tr><th>file</th>"
            f"<th>size</th><th>needed by</th><th></th><th>source</th></tr>{rows}</table>"
            "</details></td></tr>")


def _host_sync(k: str, name: str, v: dict, base="/ui/hosts/managed", qkey="host",
               hidden: str = "") -> str:
    """Model sync of one managed host's ComfyUI: per alias need/have/missing and status, the
    transfers, what the stop will delete, the held and the unknown files."""
    p = v.get("plan") if isinstance(v.get("plan"), dict) else None
    phase = str(v.get("phase") or "off")
    running = phase in _SYNC_PHASES or (qkey == "vol" and phase == "waiting")
    out = []
    if v.get("sync_error"):
        out.append(f'<p class="bad" data-k="{_esc(k)}-syncerr">sync: {_esc(v["sync_error"])}</p>')
    if p is None:
        if running:
            out.append(f'<p class="hint" data-k="{_esc(k)}-noplan">Planning the model sync …</p>')
        if qkey == "host":
            return "".join(out)
        p = {}
    aliases = p.get("aliases") if isinstance(p.get("aliases"), dict) else {}
    ready = sum(1 for r in aliases.values() if isinstance(r, dict) and r.get("ready"))
    out.append(f'<div class="tfacts" data-k="{_esc(k)}-synctot">models {_gb1(p.get("have_total"))}'
               f' of {_gb1(p.get("need_total"))} GB present · {ready} of {len(aliases)} '
               f"alias{'es' if len(aliases) != 1 else ''} ready"
               + ("" if running else f" · last plan (instance is {_esc(phase)})") + "</div>")
    if aliases:
        rows = ""
        for a in sorted(aliases, key=lambda x: str(x).lower()):
            r = aliases[a] if isinstance(aliases[a], dict) else {}
            need, have = _nbytes(r.get("need_bytes")), _nbytes(r.get("have_bytes"))
            rows += (f'<tr data-k="ms-{_esc(a)}"><td>{_esc(a)}</td>'
                     f'<td data-sv="{need}">{_gb1(need)}</td><td data-sv="{have}">{_gb1(have)}</td>'
                     f'<td data-sv="{max(0, need - have)}">{_gb1(max(0, need - have))}</td>'
                     f"<td>{_sync_status(r)}</td><td>{_sync_notes(r)}</td></tr>"
                     + _sync_files_row(a, r.get("files"), v.get("_src_kinds"),
                                       v.get("url_fallback")))
        out.append(f'<table data-k="{_esc(k)}-aliases"><tr><th>alias</th><th>need GB</th>'
                   "<th>have GB</th><th>missing GB</th><th>status</th><th>notes</th></tr>"
                   f"{rows}</table>")
    tx = v.get("transfers")
    tx = list(tx.values()) if isinstance(tx, dict) else (tx if isinstance(tx, list) else [])
    tx = [t for t in tx if isinstance(t, dict) and t.get("file")]
    if tx:
        trs = ""
        for t in tx:
            done, total = _nbytes(t.get("bytes")), t.get("total")
            prog = (f"{_gb1(done)} of {_gb1(total)} GB" if total else f"{_gb1(done)} GB")
            try:
                rate = f"{float(t.get('rate')) / 1e6:.1f} MB/s" if t.get("rate") is not None else "—"
            except (TypeError, ValueError):
                rate = "—"
            eta = _hms(t["eta"]) if t.get("eta") is not None else "—"
            trs += (f'<tr data-k="tx-{_esc(t["file"])}"><td><code>{_esc(t["file"])}</code></td>'
                    f"<td>{_esc(t.get('source') or t.get('via') or '')}</td><td>{prog}</td><td>{rate}</td>"
                    f"<td>{eta}</td></tr>")
        out.append(f'<table data-k="{_esc(k)}-tx"><tr><th>transfer</th><th>source</th>'
                   f"<th>progress</th><th>rate</th><th>ETA</th></tr>{trs}</table>")
    held = _rows(p.get("held"))
    if held:
        hb = sum(_nbytes(h[1]) for h in held if len(h) > 1)
        hr = "".join(f'<tr data-k="h-{_esc(h[0])}"><td><code>{_esc(h[0])}</code></td>'
                     f'<td>{_gb1(h[1]) if len(h) > 1 else "?"} GB</td>'
                     f"<td>{_esc(h[2]) if len(h) > 2 else ''}</td></tr>" for h in held)
        out.append(f'<details data-k="{_esc(k)}-held"><summary>held (alias blocked): {len(held)} '
                   f"file{'s' if len(held) != 1 else ''}, {_gb1(hb)} GB — kept at stop until the "
                   "block is fixed</summary><table><tr><th>file</th><th>size</th><th>alias</th>"
                   f"</tr>{hr}</table></details>")
    prune = _rows(p.get("prune_sizes")) or [[x, None] for x in (p.get("prune") or [])
                                             if isinstance(x, str)]
    if prune:
        pb = sum(_nbytes(x[1]) for x in prune if len(x) > 1)
        unsized = sum(1 for x in prune if len(x) < 2 or x[1] is None)
        pr = "".join(f'<tr data-k="p-{_esc(x[0])}"><td><code>{_esc(x[0])}</code></td>'
                     f'<td>{f"{_gb1(x[1])} GB" if len(x) > 1 and x[1] is not None else "?"}</td></tr>'
                     for x in prune)
        out.append(f'<details data-k="{_esc(k)}-prune"><summary>{"deleted at stop" if qkey == "host" else "deleted when space is needed"}: {len(prune)} '
                   f"file{'s' if len(prune) != 1 else ''}, {_gb1(pb)} GB"
                   + (f" (+ {unsized} of unknown size)" if unsized else "")
                   + " — synced by us, no alias needs them any more</summary><table><tr><th>file"
                   f"</th><th>size</th></tr>{pr}</table></details>")
    unk = [u for u in _rows(p.get("unknown")) if isinstance(u[0], str)]
    if unk and running:
        ub = sum(_nbytes(u[1]) for u in unk if len(u) > 1)
        n = len(unk)
        ur = "".join(
            f'<tr data-k="uk-{_esc(u[0])}"><td><label class="ckbox"><input type="checkbox" '
            f'name="path" value="{_esc(u[0])}" data-bytes="{_nbytes(u[1] if len(u) > 1 else 0)}" '
            f"checked> <code>{_esc(u[0])}</code></label></td>"
            f"<td>{_gb1(u[1] if len(u) > 1 else 0)} GB</td></tr>" for u in unk)
        what = f"on {name}? Nothing synced them and no alias needs them — they are gone for good."
        # the text for the default state (every box ticked); _CONFIRM_JS recomputes it
        # from `data-confirm-sum` for the boxes actually ticked at click time
        confirm = f"Delete {n} unknown file{'s' if n != 1 else ''} ({_gb1(ub)} GB) {what}"
        out.append(
            f'<details data-k="{_esc(k)}-unknown-sync"><summary>unknown files on the {"instance" if qkey == "host" else "volume"}: {n}, '
            f"{_gb1(ub)} GB (never deleted automatically)</summary>"
            f'<form method="post" action="{_esc(base)}/delete-unknown">'
            f'<input type="hidden" name="{_esc(qkey)}" value="{_esc(name)}">{hidden}'
            f"<table><tr><th>file</th><th>size</th></tr>{ur}</table>"
            f'<button type="submit" class="btn danger sm" '
            f'data-confirm="{_esc(confirm)}" '
            f'data-confirm-sum="{_esc("Delete {n} unknown file(s) ({gb} GB) " + what)}">'
            "Delete ticked files</button></form></details>")
    return "".join(out)


def _host_longrun_text(name: str, v: dict) -> str:
    """The cost guard's words (spec "Kosten-Wächter"), one text for the card and the
    Dashboard: the provider (where the bill comes from), whole hours up and the
    session's cost so far — "cost unknown" before the price list arrived, never a
    made-up figure."""
    h = _nbytes(v.get("uptime_s")) // 3600
    cost = v.get("session_cost")
    tail = (f"(≈ {_money(cost)})" if cost is not None
            else "(cost unknown — no price list yet)")
    return f"{_provider_name(v.get('provider'))} host {name} running for {h} h {tail}"


def _svc_table(k: str, name: str, v: dict) -> str:
    """The card's service table: one row per attached backend — ports (VM / local end of
    the tunnel), status, last error, and Restart / Re-run setup, which carry the BACKEND
    id (a host runs several services; the host alone names none of them). The buttons
    mirror the controller's refusals: only on a running instance with no op in flight.
    While a stop drains, each row says how many jobs it still waits for."""
    svcs = v.get("services") if isinstance(v.get("services"), dict) else {}
    phase, op = str(v.get("phase") or "off"), v.get("op")
    running = phase in _SYNC_PHASES and not op and bool(v.get("uuid"))
    wj = v.get("waiting_jobs") if isinstance(v.get("waiting_jobs"), dict) else {}
    rows = ""
    for bid in sorted(svcs, key=lambda x: str(x).lower()):
        s = svcs[bid] if isinstance(svcs[bid], dict) else {}
        st = str(s.get("status") or "down")
        kind = _SVC_STATUS_KIND.get(st, "bad" if phase in _SYNC_PHASES else "muted")
        status = _badge(st, kind)
        if bid in wj:
            n = _nbytes(wj[bid])
            status += f" ⏳ {n} job{'s' if n != 1 else ''} waiting"
        # the listener check (Ruling M6): reachable from outside the VM
        warn = (f'<span class="warn" data-k="{_esc(k)}-svcwarn-{_esc(bid)}">⚠ '
                f"{_esc(s['warning'])}</span>" if s.get("warning") else "")
        rp, lp = s.get("remote_port"), s.get("local_port")
        ports = (f"VM :{_esc(rp) if rp is not None else '?'} → "
                 f"local :{_esc(lp) if lp is not None else '?'}")
        acts = ""
        if running:
            qs = f"host={_q(name)}&bid={_q(bid)}"
            acts = (_btn("Restart", f"/ui/hosts/managed/restart-service?{qs}", "secondary",
                         sm=True, title=f"Restart {bid} on the running instance")
                    + _btn("Re-run setup", f"/ui/hosts/managed/resetup?{qs}", "secondary",
                           sm=True, title="Run this service's setup again (whatever its hash "
                                          "says), then restart it"))
        rows += (f'<tr data-k="{_esc(k)}-svc-{_esc(bid)}"><td>{_esc(s.get("name") or bid)}</td>'
                 f"<td>{_type_badge(s.get('type') or 'openai')}</td><td>{ports}</td>"
                 f"<td>{status}</td><td>{_esc(s.get('error') or '')}{warn}</td>"
                 f"<td>{acts}</td></tr>")
    if not rows:
        return (f'<p class="hint" data-k="{_esc(k)}-nosvc">No backend attached — add one '
                f"with the buttons below, or set a backend's <b>managed host</b> to "
                f"<code>{_esc(name)}</code>.</p>")
    return (f'<table data-k="{_esc(k)}-svcs"><tr><th>backend</th><th>type</th>'
            "<th>port VM → local</th><th>status</th><th>error</th><th></th></tr>"
            f"{rows}</table>")


# The start path as the card's step strip (✓ done · ● current · ○ next) — the host
# phases a start walks through (hostctl's start(); `restoring` is the create step of a
# start from a snapshot). Shown only while the host is on that path.
_START_STEPS = (("creating", "create"), ("connecting", "connect"),
                ("bootstrapping", "set up"), ("starting", "start services"),
                ("syncing", "sync models"), ("ready", "ready"))
# phases of a start before the bootstrap: `bootstrap_incomplete` is already set
_BOOTSTRAP_PENDING = ("creating", "restoring", "connecting")


def _bootstrap_pending(phase: str, v: dict) -> bool:
    """A start that has not reached — or is still in — the ComfyUI bootstrap. In
    `bootstrapping` only while the ComfyUI service is not `setup failed`: after a failed
    ComfyUI bootstrap the start goes on with the OTHER services' setups in that phase
    (M4 g), and the red note must say so then, not 20 minutes later."""
    if phase in _BOOTSTRAP_PENDING:
        return True
    if phase != "bootstrapping":
        return False
    svcs = v.get("services") if isinstance(v.get("services"), dict) else {}
    return not any(isinstance(x, dict) and x.get("type") == "comfyui"
                   and x.get("status") == "setup failed" for x in svcs.values())


def _start_steps_html(k: str, phase: str) -> str:
    """The step strip for a host on the start path, "" otherwise (off, ready, the stop
    path, failed). Pure server markup — no script, so a later live state needs none."""
    cur = "creating" if phase == "restoring" else phase
    order = [p for p, _ in _START_STEPS]
    if cur not in order or cur == "ready":
        return ""
    i = order.index(cur)
    parts = []
    for n, (p, label) in enumerate(_START_STEPS):
        if p == "creating" and phase == "restoring":
            label = "restore"
        if n < i:
            parts.append(f"✓ {label}")
        elif n == i:
            parts.append(f"<b>● {label}</b>")
        else:
            parts.append(f"<span class=\"muted\">○ {label}</span>")
    return (f'<div class="tfacts" data-k="{_esc(k)}-steps" aria-label="start progress">'
            + " → ".join(parts) + "</div>")


def _elapsed(s) -> str:
    """"45 s" / "6 min" / "1 h 05 min" — how long a bootstrap has been running (the view
    always carries `elapsed_s`; a non-number reads as 0 through `_nbytes`)."""
    s = _nbytes(s)
    if s < 60:
        return f"{s} s"
    if s < 3600:
        return f"{s // 60} min"
    return f"{s // 3600} h {s % 3600 // 60:02d} min"


def _bootstrap_running_html(k: str, br: dict) -> str:
    """The running bootstrap/setup (hostctl `bootstrap_running`): what runs, the step of
    its fixed phase order (the node pack i/N during `nodes`), how long, a bar for the
    whole script when the phase is a known one, and the log's last line. Every value
    escaped (the line comes from the instance); no script."""
    which = br.get("which")
    phase = str(br.get("phase") or "starting")
    if which == "comfyui":
        head = "Setting up ComfyUI on the instance"
        note = (" (usually 15–30 min on the first start; do not stop it, a stop throws "
                "the half-done setup away)")
    elif which == "host":
        head, note = "Preparing the instance", ""
    else:
        head, note = f"Running the setup script of {br.get('service') or 'a service'}", ""
    step, steps = br.get("step"), br.get("steps")
    if isinstance(step, int) and isinstance(steps, int):
        pos = f"step {step}/{steps} {phase}"
        nd, nt = br.get("nodes_done"), br.get("nodes_total")
        if isinstance(nd, int) and isinstance(nt, int) and nt:
            pos += f" {nd}/{nt}"
    else:
        pos = f"phase {phase}"
    text = f"{head} — {pos} · {_elapsed(br.get('elapsed_s'))}{note}"
    out = [f'<p class="hint" style="margin:4px 0 2px">⏳ {_esc(text)}</p>']
    frac = br.get("fraction")
    if isinstance(frac, (int, float)) and not isinstance(frac, bool):
        pct = max(0, min(100, int(frac * 100)))
        out.append(
            f'<div role="progressbar" aria-valuemin="0" aria-valuemax="100" '
            f'aria-valuenow="{pct}" style="max-width:520px;height:8px;'
            f'background:var(--line-2);border-radius:4px;overflow:hidden">'
            f'<div style="width:{pct}%;height:8px;background:var(--link)"></div></div>')
    line = br.get("line")
    if line:
        out.append(f'<p class="muted" style="margin:2px 0 0;white-space:nowrap;'
                   f'overflow:hidden;text-overflow:ellipsis">{_esc(line)}</p>')
    return f'<div data-k="{_esc(k)}-bsrun">' + "".join(out) + "</div>"


# a checklist item's `key` (hostctl.Controller.checklist) → where it is set up
_CHECK_LINKS = {"token": "/ui/server?sub=keys", "lan": "/ui/server?sub=models"}


def _vcpu_fact(resolved, option) -> str:
    """The card's vCPU fact: the RESOLVED count (the running instance's, else what a
    start would use — `Controller.vcpus_view`), else the option as typed; a blank option
    whose count nobody knows yet reads "vCPUs included", never a made-up number."""
    if isinstance(resolved, int) and not isinstance(resolved, bool) and resolved > 0:
        return f"{resolved} vCPU"
    if option in (None, ""):
        return "vCPUs included"
    return f"{_esc(option)} vCPU"


def _host_card(name: str, v: dict, row: str = "") -> str:
    """One managed host's lifecycle card: phase, cost, snapshot, the service table, the
    model sync, the log. Every row carries a `data-k` (the live morph matches by key),
    and nothing here needs a script. 'row' = the backend row that IS this host (its
    Managed host tab shows the card): its "+ … on this host" buttons add an ATTACHED
    facet there (POST /ui/backends/facet-add); without a row they are not offered."""
    k = f"host-{name}"
    phase, op = str(v.get("phase") or "off"), v.get("op")
    prov = _provider_name(v.get("provider"))
    head = (f"<b>{_esc(name)}</b> " + _badge(prov, "muted", "managed host — its provider")
            + " " + _badge(phase + (f" ({v['failed_phase']})" if phase == "failed"
                                    and v.get("failed_phase") else ""),
                           _HOST_PHASE_KIND.get(phase, "warn"))
            + (" " + _badge(f"⏳ {op}", "warn", "operation in flight") if op else ""))
    rows = [f'<div class="item-title" data-k="{_esc(k)}-head">{head}</div>']
    steps = _start_steps_html(k, phase)
    if steps:
        rows.append(steps)
    if v.get("long_running"):
        rows.append(f'<p class="bad" data-k="{_esc(k)}-longrun">⚠ '
                    f"{_esc(_host_longrun_text(name, v))} — stop it if nothing needs it.</p>")
    if v.get("managed") is False:
        rows.append(f'<p class="bad" data-k="{_esc(k)}-unmanaged">The entry of this host was '
                    "removed while its instance was not off — the controller is kept until it "
                    "is stopped.</p>")
    if v.get("error"):
        rows.append(f'<p class="bad" data-k="{_esc(k)}-err">{_esc(v["error"])}</p>')
    if v.get("persist_blocked"):
        rows.append(f'<p class="bad" data-k="{_esc(k)}-blocked">State record unreadable — '
                    "start/stop are refused until it is reconciled (see the log).</p>")
    if v.get("persist_error"):
        rows.append(f'<p class="bad" data-k="{_esc(k)}-persist">State not saved: '
                    f"{_esc(v['persist_error'])} — a gateway restart would not know this "
                    "instance; a Start stops before the create while saving fails.</p>")
    if v.get("tunnel_error"):
        # Ruling M3: a tunnel that can never start must not read like a restart
        rows.append(f'<p class="bad" data-k="{_esc(k)}-tunnel">Tunnel will not come up: '
                    f"{_esc(v['tunnel_error'])}</p>")
    wj = v.get("waiting_jobs")
    if wj is not None and (phase == "draining" or op):
        if isinstance(wj, dict):
            # one line per service still busy (a host drains every attached backend)
            waits = "; ".join(
                f"{_nbytes(n)} job{'s' if _nbytes(n) != 1 else ''} on {bid}"
                for bid, n in sorted(wj.items(), key=lambda kv: str(kv[0])))
            rows.append(f'<p class="hint" data-k="{_esc(k)}-drain">Draining — waiting for '
                        f"{_esc(waits or 'the drain to complete')} before the snapshot.</p>")
        else:
            n = _nbytes(wj)
            rows.append(f'<p class="hint" data-k="{_esc(k)}-drain">Draining — waiting for '
                        f"{n} job{'s' if n != 1 else ''} to finish before the snapshot.</p>")
    t = v.get("options") if isinstance(v.get("options"), dict) else {}
    gpu = f"{_esc(t.get('gpu_type') or '?')} ×{_esc(t.get('num_gpus') or 1)}"
    facts = [f"GPU {gpu}", _vcpu_fact(v.get("vcpus"), t.get("vcpus"))]
    if v.get("disk_gb"):
        facts.append(f"disk {_esc(v['disk_gb'])} GB")
    if v.get("uptime_s"):
        facts.append(f"up {_hms(v['uptime_s'])}")
    facts.append(f"{_money(v.get('cost_per_h'))}/h")
    if v.get("session_cost") is not None:
        facts.append(f"session {_money(v['session_cost'])}")
    if v.get("ip"):
        facts.append(f"{_esc(v['ip'])}:{_esc(v.get('port') or '')}")
    if not v.get("api_key_set"):
        facts.append(f'<span class="bad">no {_esc(prov)} API token</span>')
    rows.append(f'<div class="tfacts" data-k="{_esc(k)}-facts">{" · ".join(facts)}</div>')
    sn = v.get("snapshot") or {}
    if sn.get("id") or sn.get("pending") or sn.get("name"):
        sp = [f"snapshot <code>{_esc(sn.get('name') or sn.get('id'))}</code>"]
        if sn.get("status"):
            sp.append(_esc(sn["status"]))
        if sn.get("gb"):
            sp.append(f"≤ {_esc(sn['gb'])} GB")
        if sn.get("monthly") is not None:
            sp.append(f"{_money(sn['monthly'])}/month")
        if sn.get("pending"):
            sp.append(f"pending <code>{_esc(sn.get('pending_name') or sn['pending'])}</code>")
        rows.append(f'<div class="tfacts" data-k="{_esc(k)}-snap">{" · ".join(sp)}</div>')
    else:
        rows.append(f'<div class="tfacts" data-k="{_esc(k)}-snap">no snapshot yet — the '
                    "first start bootstraps from the template</div>")
    br = v.get("bootstrap_running")
    if isinstance(br, dict):
        # a bootstrap/setup RUNS: how far, not a red "did not finish" (thunder-1,
        # 2026-10-01: read as "stuck", and a Stop there throws the half-done install away)
        rows.append(_bootstrap_running_html(k, br))
    elif v.get("bootstrap_incomplete") and not (op and _bootstrap_pending(phase, v)):
        # the flag is set when the ComfyUI bootstrap BEGINS (and already at a start's
        # create): only with nothing running — and no start on its way to it — is it news
        rows.append(f'<p class="bad" data-k="{_esc(k)}-bsinc">The ComfyUI setup did not '
                    "finish (interrupted or failed) — Re-run setup on the ComfyUI service, "
                    "or Stop: a snapshot of this state is marked incomplete and the next "
                    "start sets it up again.</p>")
    uu = [str(x) for x in (v.get("unreconciled_uuids") or [])]
    if uu:
        rows.append(f'<p class="bad" data-k="{_esc(k)}-unrec">Instances seen while the stored '
                    f"state was unreadable: <code>{_esc(', '.join(uu))}</code> — one may be this "
                    f"host's. Delete them at {_esc(prov)} by hand, or forget them if they are "
                    "not.</p>")
    orph = [o for o in (v.get("orphans") or []) if isinstance(o, dict)]
    if orph:
        orows = "".join(
            f'<tr data-k="{_esc(k)}-orphan-{_esc(o.get("uuid") or o.get("index") or i)}">'
            f"<td><code>{_esc(o.get('uuid') or '—')}</code></td><td>{_esc(o.get('index') or '')}</td>"
            f"<td>{_esc(o.get('status') or '')}</td><td>{_esc(o.get('template') or '')}</td>"
            f"<td>{_esc(o.get('gpu_type') or '?')} ×{_esc(o.get('num_gpus') or 1)}</td>"
            f"<td>{(_money(o['cost_per_h']) + '/h') if o.get('cost_per_h') is not None else '—'}</td>"
            f"<td>{_esc(o.get('created_at') or '')}</td>"
            # the operator test of 2026-09-30 made one by hand: say what it is and where
            # it goes — never a delete button here (never adopted, never deleted)
            f"<td>not managed by AI-Hub — billing "
            f"{(_money(o['cost_per_h']) + '/h') if o.get('cost_per_h') is not None else '(price unknown)'}"
            f"; if you created it by hand, delete it in the {_esc(prov)} console</td></tr>"
            for i, o in enumerate(orph))
        rows.append(f'<div data-k="{_esc(k)}-orphans"><p class="bad">Instances on this '
                    f"{_esc(prov)} account that no host owns — they bill; never deleted "
                    "automatically:</p>"
                    "<table><tr><th>uuid</th><th>index</th><th>status</th><th>template</th>"
                    f"<th>GPU</th><th>cost</th><th>created</th><th></th></tr>{orows}"
                    "</table></div>")
    unk = v.get("bootstrap_unknown") or {}
    if unk:
        urows = "".join(
            f'<tr data-k="{_esc(k)}-unk-{_esc(p)}"><td><code>{_esc(p)}</code></td>'
            f'<td data-sv="{_nbytes(n)}">{_nbytes(n) / 1024 ** 3:.1f} GB</td></tr>'
            for p, n in sorted(unk.items()))
        rows.append(f'<details data-k="{_esc(k)}-unknown"><summary>Models the template brought '
                    f"along ({len(unk)})</summary><table><tr><th>file</th><th>size</th></tr>"
                    f"{urows}</table></details>")
    tn = [str(x) for x in (v.get("bootstrap_template_nodes") or [])]
    if tn:
        rows.append(f'<div class="tfacts" data-k="{_esc(k)}-tnodes">Node packs the template '
                    f"brought along: {_esc(', '.join(tn))}</div>")
    # mirrors the controller's refusals: an op in flight refuses Start; `failed` with an
    # instance (uuid or index) refuses Start; a host that is not driven (an unknown
    # provider, a broken entry) has no controller to start anything
    startable = (not op and not v.get("host_error")
                 and (phase == "off" or (phase == "failed" and not v.get("uuid")
                                         and not v.get("index"))))
    ck = [i for i in (v.get("checklist") or []) if isinstance(i, dict)] if startable else []
    if ck:
        # what a Start needs, in setup order — above the service table and its "add"
        # buttons it points to. ✓ done · ✗ required and missing · – optional and missing
        # a missing item links to where it is set up: the provider token (Server → API
        # Keys), the LAN model source (Server → Models)
        li = "".join(
            f'<li data-k="{_esc(k)}-check-{n}">'
            f'{"✓" if i.get("ok") else ("✗" if i.get("required") else "–")} '
            + (f"<a href='{_CHECK_LINKS[i.get('key')]}'>{_esc(i.get('text') or '')}</a>"
               if i.get("key") in _CHECK_LINKS and not i.get("ok")
               else _esc(i.get('text') or ''))
            + "</li>" for n, i in enumerate(ck))
        rows.append(f'<ul class="hint" data-k="{_esc(k)}-check" '
                    f'style="list-style:none;padding-left:0;margin:4px 0">{li}</ul>')
    rows.append(f'<div data-k="{_esc(k)}-svcblock">{_svc_table(k, name, v)}</div>')
    # POSTs: a new DISABLED facet of the row, attached to this host (backend_facet_add →
    # _add_managed_facet, with _managed_host_problems' checks); one ComfyUI per host
    has_comfy = any(isinstance(x, dict) and x.get("type") == "comfyui"
                    for x in (v.get("services") or {}).values()) \
        if isinstance(v.get("services"), dict) else False
    add = ""
    if row:
        fa = f"/ui/backends/facet-add?b={_q(row)}&type="
        if not has_comfy:
            add += _btn("+ ComfyUI on this host", fa + "comfyui", "secondary", sm=True,
                        title=f"A new ComfyUI service running on {name} (created disabled; "
                              "its tab opens)")
        add += _btn("+ OpenAI-compatible service on this host", fa + "openai", "secondary",
                    sm=True,
                    title=f"A new OpenAI-compatible server (vLLM, llama-swap …) running on "
                          f"{name} (created disabled; set its start command in its tab)")
    rows.append(f'<div class="tacts" data-k="{_esc(k)}-addsvc">{add}</div>')
    for na in (v.get("not_attachable") or []):
        if not isinstance(na, dict) or not na.get("bid"):
            continue
        rows.append(f'<p class="bad" data-k="{_esc(k)}-na-{_esc(na["bid"])}">'
                    f"<code>{_esc(na['bid'])}</code> names this host but is not attachable "
                    f"({_esc(na.get('reason') or '')}).</p>")
    sync = _host_sync(k, name, v)
    if sync:
        rows.append(f'<div class="tsync" data-k="{_esc(k)}-sync">{sync}</div>')
    q = _q(name)
    acts = ""
    why_html = ""
    if startable:
        blockers = [str(b) for b in (v.get("start_blockers") or []) if b]
        if blockers:
            # cosmetic: the handler and Controller.start() refuse on their own — this only
            # says so BEFORE the press (two presses refused with a reason the card never
            # showed, operator test 2026-09-30)
            acts += (f'<button type="button" class="btn sm" disabled '
                     f'title="{_esc(blockers[0])}">Start</button>')
            why_html = (f'<p class="hint" data-k="{_esc(k)}-startwhy">Start: '
                        f"{_esc(blockers[0])}</p>")
        else:
            if uu:
                # not a blocker (Start re-checks them against a fresh list inside the
                # op), but said BEFORE the press instead of after it
                why_html = (f'<p class="hint" data-k="{_esc(k)}-startrecheck">'
                            + _esc("Start re-checks the instances above first; forget them "
                                   "if none is this host's.") + "</p>")
            acts += _btn("Start", f"/ui/hosts/managed/start?host={q}", sm=True,
                         confirm=f"Start the {prov} host {name}? It bills per hour until "
                                 "you stop it.",
                         title="Create the instance (from the last snapshot) — it bills from "
                               "now on")
    if phase != "off" or op:
        acts += _btn("Stop", f"/ui/hosts/managed/stop?host={q}", "danger", sm=True,
                     confirm=f"Stop {name}? Running jobs finish first, then the instance is "
                             "snapshotted and deleted.",
                     title="Drain every attached backend, snapshot and delete the instance")
    if phase in _SYNC_PHASES:
        acts += _btn("Sync now", f"/ui/hosts/managed/sync?host={q}", "secondary", sm=True,
                     title="Re-plan the model sync now and retry transfers that gave up")
    if uu:
        acts += _btn("Forget unreconciled", f"/ui/hosts/managed/forget?host={q}", "secondary",
                     sm=True,
                     confirm=f"Forget {', '.join(uu)}? Only if none of them is {name}'s instance "
                             "— a forgotten one of ours bills on unseen.",
                     title="These instances are not this host's")
    del_note = ""
    if phase == "off" and not op:
        try:
            why = _managed_host_delete_refusal(name)
        except Exception as e:                          # noqa: BLE001 — a button, not the tab
            why = f"delete check failed: {type(e).__name__}"
        if why:
            del_note = (f'<p class="hint" data-k="{_esc(k)}-nodel">Delete: '
                        f"{_esc(why)}</p>")
        else:
            acts += _btn("Delete", f"/ui/hosts/managed/delete?host={q}", "danger", sm=True,
                         confirm=f"Delete the managed host {name}? Its state goes; its "
                                 f"READY snapshots bill on at {prov} until deleted by hand. "
                                 f"The backend {row or name} stays as a normal backend.",
                         title="Remove this host (only while off and no backend names it)")
    rows.append(f'<div class="tacts" data-k="{_esc(k)}-acts">{acts}</div>{why_html}{del_note}')
    log = [str(x) for x in (v.get("log") or [])][-_HOST_LOG_LINES:]
    rows.append(f'<details data-k="{_esc(k)}-log"><summary>log (last {len(log)} lines)</summary>'
                f'<pre class="tlog">{_esc(chr(10).join(log)) or "—"}</pre></details>')
    return f'<div class="tcard" data-k="{_esc(k)}">{"".join(rows)}</div>'


def _catalog_hash_of(cat=None) -> str:
    """main.modelsync_catalog_hash of `cat` (None = the stored catalog); "" when it
    cannot be computed — a form with "" is refused as stale by main, never saved blind."""
    try:
        return str(_modelsync_catalog_hash(cat) or "")
    except Exception as e:                              # noqa: BLE001 — a field, not the tab
        logger.warning(f"ui: catalog hash unavailable: {type(e).__name__}: {e}")
        return ""


def _catalog_editor(refused: Optional[tuple] = None) -> str:
    """The model-sync catalog (setting `modelsync_catalog`, one for every managed host's
    ComfyUI) as a JSON textarea. `refused` = (text as typed, [reasons], hash): a Save
    turned down comes back open, with the text exactly as typed and the hash the next
    Save is judged against. The HF token the catalog's gated downloads need lives in
    Server → API Keys.

    Two writers share the setting (Check & save; this editor), so the form carries the
    hash of the catalog it was rendered from (`catalog_hash`, from the SAME list it
    shows) and a Save is refused while the stored one differs (R-3). The form sits under
    `data-live-skip`: the section is live while a check runs, and the morph must never
    swap that hidden hash under a kept, edited textarea."""
    current = None
    if refused is not None:
        text, errs, h = refused[:3]
        current = refused[3] if len(refused) > 3 else None
        n = "?"
    else:
        try:
            cat = _modelsync_catalog()
        except Exception as e:                          # noqa: BLE001 — a panel, not the tab
            logger.warning(f"ui: model-sync catalog unreadable: {type(e).__name__}: {e}")
            cat = []
        text, errs = json.dumps(cat, indent=1, ensure_ascii=False), []
        h = _catalog_hash_of(cat)
        n = str(len(cat)) if isinstance(cat, list) else "?"
    err = "".join(_form_err(e) for e in errs[:30])
    opened = refused is not None
    return (f'<details class="optblock" data-k="hosts-catalog"{" open" if opened else ""}>'
            f"<summary>Model-sync catalog ({n} entries)</summary>"
            '<form method="post" action="/ui/hosts/managed/catalog" data-guard data-live-skip>'
            + err + f'<input type="hidden" name="catalog_hash" value="{_esc(h)}">'
            + "<p class='hint'>What no workflow names, for every managed host's ComfyUI. "
            "Entries: "
            "<code>{\"match\": {\"class\": …, \"value\": …}, \"paths\": […]}</code> "
            "(a node that loads its own model — a hub id needs class AND value), "
            "<code>{\"match\": {\"alias\": …}, \"paths\": []}</code> (an alias without "
            "loader references; <code>[]</code> = needs nothing), "
            "<code>{\"file\": …, \"url\": \"https://…\", \"sha256\": …, \"size\": …}</code> (a "
            "public download source; <code>size</code> = the share file's, an entry the "
            "share has outgrown is ignored), "
            "<code>{\"dir\": \"models/…/\", \"repo\": \"org/name\", \"rev\": "
            "&lt;40-hex commit&gt;, \"files\": {relpath: [size, sha256|null, provisional]}}</code> "
            "(a share directory that is one Hugging Face repo). Files in the share's "
            "Hugging Face cache need no entry: they download from huggingface.co by "
            "themselves. Paths start with <code>models/</code> or "
            "<code>hf-cache/</code>; a trailing <code>/</code> is a whole directory.</p>"
            + _textarea("catalog", text, rows=16)
            + f'<div class="tacts">{_btn("Save catalog", submit=True, sm=True)}</div>'
            "</form>"
            + ("" if current is None else
               '<p class="hint" data-k="hosts-catalog-now">The catalog as stored NOW '
               "(read-only) — merge its changes into your text above, then save:</p>"
               f'<pre class="tlog" data-k="hosts-catalog-current" style="white-space:pre-wrap;'
               f'max-height:320px;overflow:auto">{_esc(current)}</pre>')
            + "<p class='hint' data-k=\"hosts-hfhint\">Gated Hugging Face files need the "
            "<b>Hugging Face token</b> — <a href='/ui/server?sub=keys'>Server → API Keys</a>.</p>"
            "</details>")


# What the operator runs for the LAN source. RECOMMENDED: a VM (or container) that
# already mounts the model share — its existing user, the script in ~/bin and ONE
# appended authorized_keys line (`restrict` = no pty/forwarding/agent/X11/user-rc, the
# key can run only the read-only script): no new user, no root, nothing on a
# hypervisor. The share user needs a REAL login shell — sshd runs the forced command
# through it, and /usr/sbin/nologin would run nothing (every list then fails as
# "unreachable").
_MODELSRC_INSTALL_VM = (
    "# copy ops/modelsrc-serve.sh from the gateway to the VM (e.g. scp to /tmp), then\n"
    "# on the VM, as the user that can read the share (<user>):\n"
    "install -D -m 0755 /tmp/modelsrc-serve.sh ~/bin/modelsrc-serve\n"
    "mkdir -p -m 0700 ~/.ssh\n"
    "echo 'restrict,command=\"MODELSRC_ROOT=<share mount path> "
    "/home/<user>/bin/modelsrc-serve\" {pub}' >> ~/.ssh/authorized_keys\n"
    "chmod 600 ~/.ssh/authorized_keys")
# The alternative, only where no VM mounts the share: a dedicated system user on the
# share host itself, read access by ACL (setfacl comes with the `acl` package).
_MODELSRC_INSTALL = (
    "install -m 0755 /tmp/modelsrc-serve.sh /usr/local/bin/modelsrc-serve\n"
    "useradd --system --home /var/lib/modelsrc --shell /bin/bash modelsrc\n"
    "setfacl -R -m u:modelsrc:rX <share path>\n"
    "setfacl -R -d -m u:modelsrc:rX <share path>\n"
    "install -d -m 0700 -o modelsrc /var/lib/modelsrc/.ssh\n"
    "echo 'restrict,command=\"MODELSRC_ROOT=<share path> /usr/local/bin/modelsrc-serve\" "
    "{pub}' > /var/lib/modelsrc/.ssh/authorized_keys\n"
    "chown modelsrc /var/lib/modelsrc/.ssh/authorized_keys && "
    "chmod 600 /var/lib/modelsrc/.ssh/authorized_keys")


def _ago_text(s) -> str:
    """Seconds → "5 s ago" / "3 min ago" / "2 h ago" (the LAN listing's age)."""
    s = max(0, int(s or 0))
    return (f"{s} s ago" if s < 60 else f"{s // 60} min ago" if s < 3600
            else f"{s // 3600} h ago")


def _modelsrc_block(refused: Optional[tuple] = None) -> str:
    """The LAN model source (one for every managed host): not set up → the public key
    and the install instructions (a VM that mounts the share first, the dedicated-user
    variant as the marked alternative); the host-key pin as two POSTs — "Fetch host
    key" shows the fingerprint (kept in memory only), "Confirm fingerprint" asks with
    that fingerprint and pins it; pinned → the last listing's counts and age and "List
    now". Never takes the tab down."""
    try:
        mv = _modelsrc_view()
    except Exception as e:                              # noqa: BLE001 — a card, not the tab
        logger.warning(f"ui: LAN source view failed: {type(e).__name__}: {e}")
        return ""
    if not isinstance(mv, dict):
        return ""
    k = "hosts-modelsrc"
    host = str(mv.get("host") or "")
    problem = str(mv.get("problem") or "")
    pub = str(mv.get("public_key") or "")
    pinned = bool(mv.get("pinned"))
    # "not set up" = nothing to connect to yet: no host, or a host without its pin
    unset = not host or (not pinned and problem == "not configured")
    badge = (_badge("ready", "ok") if not problem
             else _badge("not set up", "warn") if unset
             else _badge(problem[:80], "bad" if mv.get("error") else "warn", problem))
    rows = [f'<div class="item-title" data-k="{k}-head"><b>LAN model source</b> '
            + (f"<code>{_esc(host)}</code> " if host else "") + f"{badge}</div>"]
    key_html = (f'<pre class="tlog" data-k="{k}-pub">{_esc(pub)}</pre>' if pub else
                f'<p class="hint" data-k="{k}-nopub">The key <code>modelsrc.key</code> is '
                "generated once a managed host exists (its controller starts) — reload shortly "
                "after creating the first one.</p>")
    pub_or = pub or "<public key above>"
    install = (f'<p class="hint" data-k="{k}-howto">Recommended — a VM (or container) that '
               "already mounts the model share: its existing user, no new user, no root. "
               "Copy the script to that user's <code>~/bin/modelsrc-serve</code> and "
               "append ONE line to its <code>~/.ssh/authorized_keys</code> "
               "(<code>restrict</code> = no pty, forwarding, agent, X11 or user rc, OpenSSH "
               "≥ 7.2; the key can run only the read-only script; the user needs a real "
               "login shell — sshd runs the forced command through it; a mount path with "
               "spaces is single-quoted inside: <code>MODELSRC_ROOT='/mnt/my share'</code>):"
               "</p>"
               f'<pre class="tlog" data-k="{k}-install">'
               f"{_esc(_MODELSRC_INSTALL_VM.format(pub=pub_or))}</pre>"
               f'<p class="hint" data-k="{k}-then">Then set the share host below to '
               "<code>&lt;user&gt;@&lt;vm&gt;</code>, press <i>Fetch host key</i>, compare "
               "the fingerprint with <code>ssh-keygen -lf "
               "/etc/ssh/ssh_host_ed25519_key.pub</code> on that machine, and "
               "<i>Confirm</i>.</p>"
               f'<details data-k="{k}-alt"><summary>Alternative — only if no VM mounts the '
               "share (not on a hypervisor if avoidable): a dedicated user on the share "
               "host</summary>"
               '<p class="hint">As root on the share host, after copying the script to '
               "<code>/tmp</code> (the <code>modelsrc</code> user needs a real login shell; "
               "<code>setfacl</code> comes with the <code>acl</code> package):</p>"
               f'<pre class="tlog" data-k="{k}-install-alt">'
               f"{_esc(_MODELSRC_INSTALL.format(pub=pub_or))}</pre></details>")
    if not pinned and problem and not unset:
        # a pin for the PREVIOUS host, or a host that is no plain [user@]host: say so,
        # or every list fails as "unreachable" and points at the network
        rows.append(f'<p class="bad" data-k="{k}-problem">{_esc(problem)}</p>')
    if not pinned:
        lead = (f"{_esc(problem)}." if not host else "LAN source: not set up —")
        rows.append(f'<p class="hint" data-k="{k}-setup">{lead} Model files only the LAN '
                    "share has wait until its host key is pinned. This gateway's public "
                    "key for the share host:</p>" + key_html + install)
    else:
        facts = [f"host key <code>{_esc(mv.get('pinned_fp') or '?')}</code> pinned"]
        if mv.get("listed_at"):
            # the absolute time as a title: with every host off the tab is static, and
            # "0 s ago" would otherwise look fresh until the next reload
            at = time.strftime("%H:%M:%S", time.localtime(float(mv["listed_at"])))
            age = _ago_text(time.time() - float(mv["listed_at"]))
            facts.append(f"listed {_nbytes(mv.get('files'))} files, "
                         f"{_nbytes(mv.get('links'))} links · "
                         f'<span title="listed at {at}">{age}</span>')
        else:
            facts.append("not listed yet — press List now or start a host")
        if problem and problem != "not listed yet":
            facts.append(f'<span class="bad">{_esc(problem)}</span>')
        rows.append(f'<div class="tfacts" data-k="{k}-facts">{" · ".join(facts)}</div>')
        rows.append(f'<details data-k="{k}-keys"><summary>public key and install '
                    f"instructions</summary>{key_html}{install}</details>")
    fp = str(mv.get("scanned_fp") or "")
    if fp:
        rows.append(f'<p class="hint" data-k="{k}-scanned">Fetched host key of '
                    f"<code>{_esc(host)}</code>: <code>{_esc(fp)}</code> — compare it with "
                    "<code>ssh-keygen -lf /etc/ssh/ssh_host_ed25519_key.pub</code> on the share "
                    "host before confirming.</p>")
    acts = ""
    if host:
        acts += _btn("Fetch host key", "/ui/hosts/managed/modelsrc-scan", "secondary", sm=True,
                     title="ssh-keyscan the share host and show its fingerprint (nothing is "
                           "trusted yet)")
    if fp:
        acts += _btn("Confirm fingerprint", f"/ui/hosts/managed/modelsrc-pin?fp={_q(fp)}", sm=True,
                     confirm=f"Pin {host}'s host key {fp}? Only if the share host shows exactly "
                             "this fingerprint — the gateway then trusts it for every model "
                             "transfer.",
                     title="Trust this host key for the LAN source")
    if pinned:
        acts += _btn("List now", "/ui/hosts/managed/modelsrc-list", "secondary", sm=True,
                     title="List the share now (needs only the share host, no running "
                           "instance)")
    if acts:
        rows.append(f'<div class="tacts" data-k="{k}-acts">{acts}</div>')
    typed = refused[0] if refused is not None else host
    rows.append(f'<form method="post" action="/ui/hosts/managed/modelsrc-host" data-k="{k}-hostform" '
                "data-guard>" + (_form_err(refused[1]) if refused is not None else "")
                + _field("share host", _inp("modelsrc_host", typed, placeholder="kai@gpu-vm"),
                         hint="<code>[user@]host</code> of the machine serving the LAN model "
                              "share (blank = no LAN source). A new host needs its key "
                              "fetched and confirmed again; the old listing is dropped at "
                              "once.")
                + f'<div class="tacts">{_btn("Save host", submit=True, sm=True)}</div></form>')
    return f'<div class="tcard" data-k="{k}">{"".join(rows)}</div>'


def _orphan_snaps_block() -> str:
    """`aihub-` snapshots no managed host owns (main.thunder_orphan_snapshots, from the
    controllers' caches) — display only: a hand-made `aihub-…` snapshot lands here too,
    so nothing on this page can delete one."""
    try:
        orph = [o for o in (_thunder_orphan_snapshots() or []) if isinstance(o, dict)]
    except Exception as e:                              # noqa: BLE001 — a card, not the tab
        logger.warning(f"ui: orphan snapshots unavailable: {type(e).__name__}: {e}")
        return ""
    if not orph:
        return ""
    known = [o["monthly"] for o in orph if o.get("monthly") is not None]
    total = (f"{_money(sum(known))}/month" + (" and more" if len(known) < len(orph) else "")
             if known else "an unknown amount per month")
    trs = "".join(
        f'<tr data-k="hosts-osnap-{_esc(o.get("id") or o.get("name") or i)}">'
        f"<td><code>{_esc(o.get('name') or '')}</code></td><td>{_esc(o.get('status') or '')}</td>"
        f"<td>{('≤ ' + _esc(o['gb']) + ' GB') if o.get('gb') else '?'}</td>"
        f"<td>{(_money(o['monthly']) + '/month') if o.get('monthly') is not None else '—'}</td>"
        "</tr>"
        for i, o in enumerate(orph))
    return (f'<div data-k="hosts-orphan-snaps"><p class="bad">Snapshots named like this '
            "gateway's (<code>aihub-…</code>) that no managed host owns — a deleted host "
            f"leaves them behind. They bill {total}; nothing deletes them "
            "automatically (delete them at the provider by hand):</p>"
            "<table><tr><th>snapshot</th><th>status</th><th>size</th><th>cost</th></tr>"
            f"{trs}</table></div>")


# The section's first lines: the setup flow in the order it has to happen (operator
# test 2026-09-30 — the token is entered ONCE per provider, before any host exists; it
# lives in Server → API Keys since 2026-10-01). A constant, rendered raw (its only markup
# is that link — and _esc would turn its ' into &#x27;).
_MHOST_GUIDE = ("<a href='/ui/server?sub=keys'>1. Enter the provider's API token (Server → "
                "API Keys)</a> · 2. + New → managed host (what to rent) · "
                "3. Add a service on the host's card (or + service) · 4. Start")


# The LAN model source and the model-sync catalog are the GATEWAY's (one for every
# managed host of every provider): they live in Server → Models since 2026-10-01, and
# the section only points there. A constant, rendered raw (its only markup is the link).
_MHOST_MODELS = ('<p class="muted" data-k="hosts-models">LAN model source and model '
                 'catalog: <a href="/ui/server?sub=models">Server → Models</a></p>')


def _runpod_volume_block(fac: dict, form: Optional[str] = None) -> str:
    """A RunPod facet tab's volume block (backends v2 phase 5b), below its form: the
    card of the volume it uses (live, outside any form — sync state, transfers, actions)
    and that volume's own form (edit the start size / limit), under data-live-skip; a
    facet without a volume gets the "create a volume" form instead (choosing one is the
    facet form's 'volume' select above). A volume is its own record shared by name —
    nothing here links, changes or deletes it as a side effect of the facet."""
    bid = _bid(fac)
    k = _pid(bid)
    vol = str(fac.get("volume") or "").strip()
    head = '<div class="grouphdr">RunPod volume</div>'
    if vol:
        vv = _volume_view(vol)
        if vv is None:
            live = (f"<p class='bad'>Volume <code>{_esc(vol)}</code> does not exist — choose "
                    "another one above (or none) and Save.</p>")
            edit = ""
        else:
            live = _volume_card(vol, dict(vv), bid=bid)
            edit = form or _volume_form(dict(vv, name=vol, new=False, current_gb=vv.get("size_gb"),
                                             size_gb=vv.get("start_size_gb", vv.get("size_gb"))),
                                        bid=bid)
    else:
        live = ("<p class='hint'>No volume: aliases run ungated. AI-Hub creates and grows a "
                "network volume and syncs the models this facet's aliases need — choose one in "
                "<b>volume</b> above and Save, or create one here (it is used once selected "
                "there).</p>")
        edit = form or _volume_form({"new": True}, bid=bid)
    return (f'<div data-k="rpvol-{k}">{head}{live}</div>'
            + (f'<div data-live-skip data-k="rpvform-{k}">{edit}</div>' if edit else ""))


def _volume_card(name: str, v: dict, bid: str = "") -> str:
    """Show billing and the missing prerequisites before offering volume actions.
    'bid' = the RunPod facet whose tab shows it (its actions come back there, and its
    edit form sits right below — no Edit link); blank = the standalone view (?vol=)."""
    k = "volume-" + name
    bq = f"&bid={_q(bid)}" if bid else ""
    hid = f'<input type="hidden" name="bid" value="{_esc(bid)}">' if bid else ""
    size = v.get("size_gb", 0) or 0
    # before the create RunPod bills nothing: say so instead of "0 GB · $0.00/month"
    sizes = (f'{_esc(size)} GB / {_esc(v.get("max_size_gb", "?"))} GB limit · '
             f'{_gb1(v.get("used_bytes"))} GB used · '
             f'{_money(v.get("cost_month_usd", size * .07))}/month · ' if v.get("id") else
             f'not created yet (start size {_esc(v.get("start_size_gb", v.get("size_gb", "?")))} GB, '
             f'limit {_esc(v.get("max_size_gb", "?"))} GB) · ')
    out = (f'<div class="tblock" data-k="{_esc(k)}"><h3>{_esc(name)} '
           f'{_badge(v.get("phase") or "off", "muted")}</h3>'
           f'<p class="tfacts">RunPod id: {_esc(v.get("id") or "—")} · '
           f'DC: {_esc(v.get("dc") or v.get("datacenter") or "—")} · {sizes}'
           f'sync cost {_money(v.get("sync_cost_usd", 0))}</p>')
    if v.get("backends"):
        out += (f'<p class="tfacts" data-k="{_esc(k)}-backends">backends: '
                + ", ".join(f'<a href="/ui/backends?edit={_q("runpod:" + b)}">{_esc(b)}</a>'
                            for b in v["backends"]) + "</p>")
    for i, why in enumerate(v.get("problems") or []):
        out += f'<p class="warn" data-k="{_esc(k)}-problem-{i}">{_esc(why)}</p>'
    for path, why in (v.get("blocked") or {}).items():
        out += f'<p class="bad" data-k="{_esc(k)}-blocked-{_esc(path)}">{_esc(path)}: {_esc(why)}</p>'
    if isinstance(v.get("plan"), dict) and v["plan"] or v.get("transfers") or v.get("sync_error"):
        sync_view = dict(v, plan=dict(v.get("plan") or {}))
        sync_view["plan"]["unknown"] = list(sync_view["plan"].get("unknown") or []) + list(v.get("leftovers") or [])
        out += _host_sync(k, name, sync_view, base="/ui/volumes", qkey="vol", hidden=hid)
    job = v.get("fetch_job")
    if job:
        out += f'<p data-k="{_esc(k)}-job">Fetch job: {_esc(job.get("id", ""))}</p>'
    gone = v.get("missing", 0) >= 2
    if gone:
        out += '<p class="bad">deleted outside AI-Hub?</p>'
    confirm = f"Re-create {name}? A NEW, EMPTY volume of {size} GB will be billed." if gone else ""
    out += ('<div class="tacts">'
            + _btn("Re-create volume" if gone else "Sync now",
                   "/ui/volumes/sync?vol=" + _q(name) + ("&recreate=1" if gone else "") + bq,
                   confirm=confirm, sm=True))
    if not v.get("backends"):
        out += (f'<form method="post" action="/ui/volumes/delete?vol={_q(name)}" data-guard>'
                + _field("type volume name to delete", _inp("confirm_name", id=k + "-confirm"),
                         hint="Irreversible: every file on the volume is deleted.")
                + _btn("Delete volume", kind="danger", submit=True, sm=True) + '</form>')
    return out + '</div></div>'


def _volume_form(entry: dict, err: str = "", bid: str = "") -> str:
    """Keep invalid text on refusals; a disabled DC also submits its hidden value.
    'bid' = the RunPod facet whose tab carries the form (hidden: the Save comes back to
    that tab; no Cancel there)."""
    new = bool(entry.get("new", True))
    name = entry.get("name", "")
    dc = entry.get("datacenter", entry.get("dc", "EU-RO-1"))
    locked = not new and bool(entry.get("id"))
    name_input = _inp("name", name)
    if not new:
        name_input = name_input.replace('<input ', '<input readonly ', 1)
    choices = [(d, d) for d in rpvolume.DCS]
    if dc not in rpvolume.DCS:
        choices.append((dc, dc))
    dc_input = _select("datacenter", choices, dc)
    size_input = _inp("size_gb", entry.get("size_gb", 50))
    if locked:
        dc_input = (dc_input.replace('<select ', '<select disabled ', 1)
                    + f'<input type="hidden" name="datacenter" value="{_esc(dc)}">')
        # created: the sync grows it; the start size is kept (main ignores a change)
        size_input = size_input.replace('<input ', '<input readonly ', 1)
    return _scope_ids('<form method="post" action="/ui/volumes/save" data-guard>'
            + ('<input type="hidden" name="new" value="1">' if new else '')
            + (f'<input type="hidden" name="bid" value="{_esc(bid)}">' if bid else '')
            + (f'<div class="sechead"><h3>{"Create a volume" if new else "Volume " + _esc(name)}</h3>'
               + _btn("Create" if new else "Save", submit=True) + '</div>' if bid else
               f'<div class="formbar"><h2>{"New RunPod volume" if new else "RunPod volume"}</h2>'
               + _btn("Save", submit=True) + _btn("Cancel", "/ui/backends", "secondary") + '</div>')
            + _form_err(err) + _field("name", name_input)
            + _field("datacenter", dc_input)
            + _field("size GB", size_input,
                     hint=("start size of the create — the sync grows the volume (now "
                           f"{_esc(entry.get('current_gb', '?'))} GB)" if locked
                           else "10…4000; volumes only grow."))
            + _field("max size GB", _inp("max_size_gb", entry.get("max_size_gb", 200)), hint="Required ceiling for automatic growth, up to 4000 GB.")
            + '</form>', "v" + _pid(bid or name or "new"))


def _vol_back(bid: str, msg: str, vol: str = "") -> RedirectResponse:
    """A volume action's answer → the RunPod facet tab it came from ('bid'), else the
    standalone volume view (?vol=, while the volume exists), else the Backends page."""
    if bid and _facet_row(bid):
        return _facet_back(bid, msg)
    if vol and _volume_view(vol) is not None:
        return RedirectResponse(f"/ui/backends?vol={_q(vol)}&msg=" + _q(str(msg)[:600]),
                                status_code=303)
    return RedirectResponse("/ui/backends?msg=" + _q(str(msg)[:600]), status_code=303)


async def volume_save(request: Request):
    """Validate before storing so a refused save returns the operator's full input — on
    the RunPod facet tab it came from (hidden 'bid'), else as the standalone form."""
    f = await _form(request)
    name = (f.get("name") or "").strip()
    new = bool(f.get("new"))
    bid = (f.get("bid") or request.query_params.get("bid") or "").strip()
    entry = {k: f.get(k, "") for k in ("datacenter", "size_gb", "max_size_gb")}
    normalized = dict(entry)
    for k in ("size_gb", "max_size_gb"):
        try:
            normalized[k] = int(entry[k])
        except (TypeError, ValueError):
            pass                        # main refuses it; typed text stays in the form
    try:
        why = str(_save_volume(name, normalized, new) or "") if _save_volume else "volumes cannot be saved here"
    except Exception as e:                          # noqa: BLE001 — refusal keeps the form
        why = f"not saved: {type(e).__name__}"
    if why:
        shown = dict(_volume_view(name) or {}) if not new else {}
        shown.update(entry, name=f.get("name", ""), new=new)
        row = _facet_row(bid) if bid else None
        if row:
            n, t = _parse_bid(bid)
            key = f"f:{t}:{n}"
            return await _backends_view({"b": row}, status=400, sel=row, tab=key,
                                        forms={"vol:" + key: _volume_form(shown, why, bid=bid)})
        return await _backends_view(request.query_params, detail=_volume_form(shown, why), status=400)
    return _vol_back(bid, f"RunPod volume {name} saved"
                     + (" — select it in the facet's volume field and Save to use it"
                        if new and bid else ""), name)


async def volume_sync(request: Request):
    f = await _form(request)
    name = (f.get("vol") or request.query_params.get("vol") or "").strip()
    bid = (f.get("bid") or request.query_params.get("bid") or "").strip()
    recreate = (f.get("recreate") or request.query_params.get("recreate")) == "1"
    why = await _volume_sync_now(name, recreate=recreate) if _volume_sync_now else "volume sync unavailable"
    return _vol_back(bid, why or f"RunPod volume {name}: sync requested", name)


async def volume_delete_unknown(request: Request):
    """The controller checks ticked paths against a fresh plan before deleting."""
    f = await _form_multi(request)
    name = ((f.get("vol") or [""])[-1] or request.query_params.get("vol") or "").strip()
    bid = ((f.get("bid") or [""])[-1] or request.query_params.get("bid") or "").strip()
    paths = [p for p in f.get("path") or [] if p]
    why = (await _volume_delete_unknown(name, paths) if paths and _volume_delete_unknown
           else "no file ticked or volume sync unavailable")
    return _vol_back(bid, why or f"RunPod volume {name}: unknown files deleted", name)


async def volume_delete(request: Request):
    """A typed name is required even for a forged POST that bypasses the card."""
    f = await _form(request)
    name = (f.get("vol") or request.query_params.get("vol") or "").strip()
    if not name or f.get("confirm_name") != name:
        why = "type the volume name to confirm deletion"
    elif (_volume_view(name) or {}).get("backends"):
        why = "backends still reference this volume"
    else:
        why = await _delete_volume(name) if _delete_volume else "volumes cannot be deleted here"
    if why:
        qp = {"vol": name} if name and _volume_view(name) is not None else {}
        return await _backends_view(qp, notice=why, status=400)
    return RedirectResponse("/ui/backends?msg=" + _q(f"RunPod volume {name} deleted"),
                            status_code=303)


def _managed_tab(row: dict, form: Optional[str] = None) -> str:
    """A managed host's backend → its Managed host tab (backends v2 phase 5b): live, the
    setup guide, the pointer to Server → Models, the host card (_host_card: phase,
    start/stop/forget/delete, the service table, model sync, the cost guard — its keys
    and actions unchanged) and the orphaned snapshots; under data-live-skip the host's
    settings form (_managed_host_form, its own Save)."""
    name = str(row.get("name") or "")
    mname = str(row.get("managed") or "")
    try:
        v = _host_view(mname)
    except Exception as e:                              # noqa: BLE001 — a card, not the tab
        logger.warning(f"ui: host view {mname!r} failed: {type(e).__name__}: {e}")
        v = None
    card = (_host_card(mname, v, row=name) if isinstance(v, dict) else
            f'<p class="bad" data-k="host-{_esc(mname)}-none">Managed host {_esc(mname)} has no '
            "controller view right now (store unreadable, or the gateway is starting).</p>")
    live = (f'<div data-k="mtab-{_pid(name)}"><p class="hint" data-k="hosts-guide">{_MHOST_GUIDE}</p>'
            + _MHOST_MODELS + card + _orphan_snaps_block() + "</div>")
    f = form or _managed_host_form(mname, new=False, embedded=True)
    return live + f'<div data-live-skip data-k="mform-{_pid(name)}">{f}</div>'


# A new host's textarea pre-filled from a file (provider kind, option key) → text: the
# default node list is what an empty field means at bootstrap time (Ruling 12) — shown,
# so the operator edits the list instead of guessing it.
_OPTION_PREFILL = {("thunder", "nodes"): lambda: _thunder_default_nodes()}


def _option_control(fld: dict, value, blank: str = "") -> str:
    """One provider option (`OPTION_FIELDS` entry) as its form control `opt__<key>`.
    `blank` = what an empty field means ("included (6 for l40 ×1)"), the placeholder."""
    name, t = f"opt__{fld['key']}", fld.get("type")
    if isinstance(value, (list, tuple)):
        value = "\n".join(str(x) for x in value)
    value = "" if value is None else str(value)
    # a typed alias ("auto", "included") shows as the value it stands for ("")
    value = (fld.get("aliases") or {}).get(value, value)
    if t == "select":
        labels = fld.get("choice_labels") or {}
        return _select(name, [(c, labels.get(c, c)) for c in fld.get("choices") or []], value)
    if t == "textarea":
        return _textarea(name, value, rows=6)
    ph = blank or fld.get("blank_label") or str(fld.get("default", ""))
    return _inp(name, value, placeholder=ph)                              # int / text


def _blank_labels(kind: str, mod, values: dict) -> dict:
    """{option key: what its blank means} from the provider's `blank_label` over the
    CACHED specs (`_provider_specs` — a page view never fetches) and the configuration
    the form shows; {} when the provider has no such rule or anything fails (the field
    then says its static `blank_label`)."""
    fn = getattr(mod, "blank_label", None)
    if fn is None:
        return {}
    try:
        specs = _provider_specs(kind)
        norm = mod.options_of({f"opt__{k}": v for k, v in values.items()})[0]
        return {f["key"]: str(fn(f["key"], norm, specs) or "") for f in mod.OPTION_FIELDS}
    except Exception as e:                              # noqa: BLE001 — a placeholder
        logger.warning(f"ui: option placeholder for {kind} failed: {type(e).__name__}: {e}")
        return {}


def _managed_host_form(name: str = "", new: bool = True, provider: str = "",
                       typed: Optional[dict] = None, err: str = "", embedded: bool = False) -> str:
    """The managed-host form. New: name, **Provider** (one of hostapi.PROVIDERS)
    and its options; an existing host has neither a name field (R-W5: the name is the
    identity of its state and snapshots) nor a provider choice (its state belongs to the
    provider). Options are the provider's OWN `OPTION_FIELDS` as `opt__<key>` — `typed`
    (as the form sent them) wins, then the stored options, then the field default —
    under "What to rent at Start". No token field: the token is the PROVIDER's (its row
    above the cards). The form opens by saying that AI-Hub creates and deletes the
    instance itself; a new host's name is pre-filled with the first free `<kind>-<n>`.
    'embedded' = inside the backend's Managed host tab (an h3 head, no Cancel)."""
    typed = typed or {}
    v = None if new else _host_view(name)
    if not new and v is None:
        return (f"<h2>Managed host</h2>{_form_err(err)}<p class='bad'>There is no managed "
                f"host named <code>{_esc(name)}</code>.</p>")
    kinds = list(hostapi.PROVIDERS)
    kind = provider or (v or {}).get("provider") or (kinds[0] if kinds else "")
    prov = hostapi.provider(kind)
    stored = (v or {}).get("options") if isinstance((v or {}).get("options"), dict) else {}
    head = ("New managed host" if new else f"Managed host {name}")
    pname = _provider_name(kind)
    out = ('<form action="/ui/hosts/managed/save" method="post" data-guard>'
           + ('<input type="hidden" name="new" value="1">' if new else
              f'<input type="hidden" name="host" value="{_esc(name)}">')
           # embedded: the SECTION's header line (.sechead), its Save right-aligned — the
           # tab's own header line (_pane_head) heads the host card above it
           + (f'<div class="sechead"><h3>Settings · what to rent</h3>{_btn("Save", submit=True)}</div>'
              if embedded else
              f'<div class="formbar"><h2>{_esc(head)}</h2>'
              f'{_btn("Save", submit=True)}{_btn("Cancel", "/ui/backends", "secondary")}</div>')
           + _form_err(err)
           # the operator test of 2026-09-30 created the instance by hand first: say who
           # creates it, before anything else
           + f'<p class="hint">AI-Hub rents the machine itself: Start creates the instance at '
             f"{_esc(pname)}, Stop takes a snapshot and deletes it. Do not create an instance "
             f"in the {_esc(pname)} console — AI-Hub could not reach it (no ssh key) and it "
             "would bill on its own.</p>")
    if new:
        if not name and not err:
            try:
                name = str(_suggest_host_name(kind) or "")
            except Exception as e:                      # noqa: BLE001 — a prefill, not the form
                logger.warning(f"ui: host name suggestion failed: {type(e).__name__}: {e}")
        out += (_field("name", _inp("host", name, placeholder="e.g. gpu-a"),
                       hint=f"label inside AI-Hub only — snapshots are named after it; you "
                            f"never enter it at {_esc(pname)}. a-z, 0-9 and <code>-</code>; "
                            "it cannot be changed later. Backends run here by naming it as "
                            "their <b>host</b>.")
                + _field("Provider", _select("provider",
                                              [(k, _provider_name(k)) for k in kinds], kind),
                         hint="The provider that creates, stops and bills the machine."))
    else:
        out += (f'<input type="hidden" name="provider" value="{_esc(kind)}">'
                + _field("Provider", f"<span>{_esc(_provider_name(kind))}</span>",
                         hint="Fixed: the host's state and snapshots belong to it."))
    if prov is None:
        out += _form_err(f"unknown provider {kind!r} — this host cannot be driven; delete "
                         "it once it is off")
    else:
        out += '<div class="grouphdr">What to rent at Start</div>'
        values = {}
        for fld in prov[0].OPTION_FIELDS:
            key = fld["key"]
            if key in typed:
                val = typed[key]
            elif key in stored:
                val = stored[key]
            elif new and (kind, key) in _OPTION_PREFILL:
                try:
                    val = _OPTION_PREFILL[(kind, key)]()
                except Exception as e:                  # noqa: BLE001 — a prefill, not the form
                    logger.warning(f"ui: option prefill {kind}/{key} failed: {e!r}")
                    val = fld.get("default")
            else:
                val = fld.get("default")
            values[key] = val
        blanks = _blank_labels(kind, prov[0], values)
        for fld in prov[0].OPTION_FIELDS:
            key = fld["key"]
            out += _field(fld.get("label") or key,
                          _option_control(fld, values[key], blanks.get(key, "")),
                          hint=fld.get("hint") or "")
    out += ("<p class='hint'>Label and GPU policy of this box: the backend's "
            "<b>General</b> tab.</p></form>")
    return _scope_ids(out, "m" + _pid(name or "new")) if embedded else out


async def managed_host_save(request: Request):
    """Create or update a managed host through `main.save_managed_host` (its refusal
    rules: the name, R-W6 collisions, the provider, `options_of`). What the form typed
    goes over as typed — main validates and stores the normalized options — and a
    refusal is a 400 with the form exactly as typed (a new host's in the detail pane,
    an existing one's on its backend's Managed host tab). No token here: it is the
    provider's (Server → API Keys, `server_provider_token`). Saved → the host's
    backend (store.set_managed_host links/creates its row), Managed host tab."""
    f = await _form(request)
    new = bool(f.get("new"))
    name = (f.get("host") or "").strip()
    kind = (f.get("provider") or "").strip()
    opts = {k[len("opt__"):]: v for k, v in f.items() if k.startswith("opt__")}
    entry = {"provider": kind, "options": opts}
    if _save_managed_host is None:
        why = "managed hosts cannot be saved here"
    else:
        try:
            why = str(_save_managed_host(name, entry, new) or "")
        except Exception as e:                          # noqa: BLE001 — refused, not a 500
            why = f"not saved: {type(e).__name__}: {e}"
    if why:
        row = None if new else _mhost_row(name)
        if row:
            form = _managed_host_form(name, new=False, provider=kind, typed=opts, err=why,
                                      embedded=True)
            return await _backends_view({"b": row}, status=400, sel=row, tab="managed",
                                        forms={"managed": form})
        form = _managed_host_form(name, new=new, provider=kind, typed=opts, err=why)
        return await _backends_view({"mhost_new": "1"} if new else request.query_params,
                                    detail=form, status=400)
    logger.info(f"ui: managed host {name!r} {'created' if new else 'saved'} (provider {kind})")
    return _mhost_back(name, f"managed host {name} saved" + (" (new)" if new else ""))


async def managed_host_delete(request: Request):
    """Delete a managed host — only while `main.managed_host_delete_refusal` has nothing
    against it (R-W5: off, no snapshot being taken, no backend naming it). A refusal is a
    400 naming the reason on its Managed host tab; nothing is deleted. Deleted: its
    backend row stays as a normal backend (unlinked) → back to that row's General tab."""
    f = await _form(request)
    name = (f.get("host") or request.query_params.get("host") or "").strip()
    if not name:
        return _hosts_msg("no managed host named")
    row = _mhost_row(name)                 # found by its link BEFORE the delete unlinks it
    if _delete_managed_host is None:
        why = "managed hosts cannot be deleted here"
    else:
        try:
            why = str(_delete_managed_host(name) or "")
        except Exception as e:                          # noqa: BLE001 — refused, not a 500
            why = f"not deleted: {type(e).__name__}: {e}"
    if why:
        logger.info(f"ui: managed host delete {name!r} refused: {why}")
        if row:
            return await _backends_view({"b": row}, notice=f"{name}: not deleted — {why}",
                                        status=400, sel=row, tab="managed")
        return await _backends_view({}, notice=f"{name}: not deleted — {why}", status=400)
    logger.info(f"ui: managed host {name!r} deleted")
    msg = f"managed host {name} deleted" + (f" — {row} stays as a normal backend" if row else "")
    if row and store.is_active() and store.get_backend_host(row) is not None:
        return RedirectResponse(_bk_href(row, "general", msg), status_code=303)
    return _hosts_msg(msg)


def _hosts_msg(msg: str) -> RedirectResponse:
    return RedirectResponse("/ui/backends?msg=" + _q(msg[:600]), status_code=303)


def _models_msg(msg: str) -> RedirectResponse:
    """A LAN-source or catalog action's answer → Server → Models, where those blocks
    live (the Backends tab only points there since 2026-10-01)."""
    return RedirectResponse("/ui/server?sub=models&msg=" + _q(msg[:600]), status_code=303)


async def _host_post(request: Request, action: str, per_service: bool = False):
    """A card action: the host as form field `host` (or in the query, which is how the
    buttons on the page's action form carry it), a service's backend id as `bid`; the
    controller's answer comes back to the host's backend, Managed host tab, as `?msg=`."""
    f = await _form(request)
    name = (f.get("host") or request.query_params.get("host") or "").strip()
    bid = (f.get("bid") or request.query_params.get("bid") or "").strip()
    if not name:
        msg = "no managed host named"
    elif _host_action is None:
        msg = "host actions are not available"
    else:
        try:
            ans = (await _host_action(name, action, bid=bid) if per_service
                   else await _host_action(name, action))
            msg = f"{name}: {ans}"
        except Exception as e:                          # noqa: BLE001 — say it, don't 500
            msg = f"{name}: {action} failed: {type(e).__name__}: {e}"
    logger.info(f"ui: host {action} {name!r}{f' {bid}' if bid else ''} → {msg}")
    return _mhost_back(name, msg)


async def managed_host_start(request: Request):
    return await _host_post(request, "start")


async def managed_host_stop(request: Request):
    return await _host_post(request, "stop")


async def managed_host_forget(request: Request):
    return await _host_post(request, "forget_unreconciled")


async def managed_host_restart_service(request: Request):
    return await _host_post(request, "restart_service", per_service=True)


async def managed_host_resetup(request: Request):
    return await _host_post(request, "resetup", per_service=True)


async def managed_host_sync(request: Request):
    """"Sync now": re-plan at once and retry the transfers that gave up."""
    return await _host_post(request, "sync")


async def managed_host_delete_unknown(request: Request):
    """Delete the ticked files of a host's `unknown` list. The controller judges them
    against a FRESH plan and refuses the whole request if one became needed meanwhile —
    a stale page can never delete a file an alias now uses."""
    f = await _form_multi(request)
    name = ((f.get("host") or [""])[-1] or request.query_params.get("host") or "").strip()
    paths = [p for p in f.get("path") or [] if p]
    if not name or _host_action is None:
        msg = "no managed host named" if not name else "model sync is not available"
    elif not paths:
        msg = f"{name}: no file ticked — nothing deleted"
    else:
        try:
            msg = f"{name}: {await _host_action(name, 'delete_unknown', paths=paths)}"
        except Exception as e:                          # noqa: BLE001
            msg = f"{name}: delete failed: {type(e).__name__}: {e}"
    logger.info(f"ui: host delete-unknown {name!r} ({len(paths)} path(s)) → {msg}")
    return _mhost_back(name, msg)


async def hosts_modelsrc_scan(request: Request):
    """"Fetch host key": ssh-keyscan the LAN source; the fingerprint comes back as the
    message and stays in memory until "Confirm fingerprint"."""
    if _modelsrc_scan is None:
        msg = "LAN source is not available"
    else:
        try:
            msg = str(await _modelsrc_scan())
        except Exception as e:                          # noqa: BLE001 — say it, don't 500
            msg = f"host key not fetched: {type(e).__name__}: {e}"
    logger.info(f"ui: LAN source host-key scan → {msg}")
    return _models_msg(msg)


async def hosts_modelsrc_pin(request: Request):
    """"Confirm fingerprint": pin the fetched key — only if it is still the one whose
    fingerprint the button carried (the operator's confirmation was about THAT key)."""
    f = await _form(request)
    fp = (f.get("fp") or request.query_params.get("fp") or "").strip()
    if _modelsrc_pin is None:
        msg = "LAN source is not available"
    elif not fp:
        msg = "no fingerprint confirmed — nothing pinned"
    else:
        try:
            msg = str(await _modelsrc_pin(fp))
        except Exception as e:                          # noqa: BLE001
            msg = f"host key not pinned: {type(e).__name__}: {e}"
    logger.info(f"ui: LAN source host-key pin → {msg}")
    return _models_msg(msg)


async def hosts_modelsrc_list(request: Request):
    """"List now": list the LAN share at once (it needs the share host only, not a
    running instance); the counts or the reason come back as the message."""
    if _modelsrc_list is None:
        msg = "LAN source is not available"
    else:
        try:
            msg = str(await _modelsrc_list())
        except Exception as e:                          # noqa: BLE001 — say it, don't 500
            msg = f"not listed: {type(e).__name__}: {e}"
    logger.info(f"ui: LAN source list → {msg}")
    return _models_msg(msg)


async def hosts_catalog_save(request: Request):
    """Save the model-sync catalog. JSON the parser or `modelsync.validate_catalog`
    refuses is a 400 with the textarea exactly as typed — never a partial save: a
    typo'd key would otherwise be dropped silently and its alias stay blocked."""
    f = await _form(request)
    text = f.get("catalog", "")
    # the hash the form was rendered with (R-3). A POST WITHOUT the field is no form of
    # this release — a tab opened before the deploy, a hand-rolled script: judged as
    # stale ("" never matches), and the 400 hands back the current hash
    h = f.get("catalog_hash", "")
    try:
        cat = json.loads(text)
    except ValueError as e:
        errs = [f"catalog is not valid JSON: {e}"]
    else:
        try:
            # on the loop on purpose: main takes a threading lock held only around a
            # store read+write (ms), and the AST guard of test_ui_post_only must see it
            errs = list(_save_modelsync_catalog(cat, expect_hash=h) or [])
        except Exception as e:                          # noqa: BLE001 — refused, not a 500
            errs = [f"catalog not saved: {type(e).__name__}: {e}"]
    if errs:
        current = None
        if _catalog_stale in errs:
            # the text stays as typed; the form now carries the CURRENT hash, so the
            # merged text saves next time — and says when a check may write again —
            # and the catalog as stored now is shown read-only beside it (M-2: "merge"
            # needs the other side)
            h = _catalog_hash_of()
            try:
                current = json.dumps(_modelsync_catalog(), indent=1, ensure_ascii=False)
            except Exception as e:                      # noqa: BLE001 — a courtesy view
                logger.warning(f"ui: stored catalog unreadable: {type(e).__name__}")
            try:
                busy = bool(_source_checks_pending())
            except Exception:                           # noqa: BLE001 — a note only
                busy = False
            if busy:
                errs = errs + ["a Check & save is still running and may change the catalog "
                               "again — wait until Model sources shows it finished"]
        return await _models_view(request, status=400,
                                  catalog_refused=(text, errs, h or "", current))
    logger.info(f"ui: model-sync catalog saved ({len(cat)} entries)")
    return _models_msg(f"model-sync catalog saved ({len(cat)} entries)")


async def hosts_modelsrc_host(request: Request):
    """Save `modelsrc_host`. Anything but a plain `[user@]host` is a 400 with the field
    as typed — it would end up in an ssh argv."""
    f = await _form(request)
    v = (f.get("modelsrc_host") or "")
    if _save_modelsrc_host is None:
        return _models_msg("modelsrc_host cannot be saved here")
    try:
        err = str(_save_modelsrc_host(v) or "")
    except Exception as e:                              # noqa: BLE001 — refused, not a 500
        err = f"modelsrc_host not saved: {type(e).__name__}: {e}"
    if err:
        return await _models_view(request, status=400, modelsrc_refused=(v, err))
    msg = (f"modelsrc_host saved: {v.strip()} — fetch and confirm its host key, then "
           "List now" if v.strip()
           else "modelsrc_host cleared — no LAN source is configured")
    logger.info(f"ui: {msg}")
    return _models_msg(msg)


async def hosts_source_check(request: Request):
    """Model sources: Check & save a public URL for one share file (main.check_source —
    queued, one check at a time; the section follows it live). The answer is the banner
    on Server → Models — main's fixed texts, never the URL (it may carry a token); the
    log line names the path only."""
    f = await _form(request)
    path, url = (f.get("path") or "").strip(), (f.get("url") or "").strip()
    if _check_source is None:
        return _models_msg("model sources are not available here")
    try:
        msg = str(await _check_source(path, url))
    except Exception as e:                              # noqa: BLE001 — say it, don't 500
        msg = f"not checked: {type(e).__name__}"
    # never the answer: a typed URL may carry a token, and only main's FIXED texts may
    # reach the banner — the log names the path alone
    logger.info(f"ui: source check {path!r} requested")
    return _models_msg(msg)


async def hosts_source_check_dir(request: Request):
    """Model sources: Check & save a Hugging Face repo for a share directory
    (main.check_dir_source — every file under it checked by size)."""
    f = await _form(request)
    d, repo = (f.get("dir") or "").strip(), (f.get("repo") or "").strip()
    if _check_dir_source is None:
        return _models_msg("model sources are not available here")
    try:
        msg = str(await _check_dir_source(d, repo))
    except Exception as e:                              # noqa: BLE001 — say it, don't 500
        msg = f"not checked: {type(e).__name__}"
    logger.info(f"ui: source check {d!r} ← {repo!r} → {msg}")
    return _models_msg(msg)


async def hosts_source_remove(request: Request):
    """Model sources: remove a file's or a directory's catalog source (and a check of
    it still waiting). main.remove_source cancels asyncio tasks — awaited HERE, on the
    loop, never in a thread."""
    f = await _form(request)
    key = (f.get("key") or request.query_params.get("key") or "").strip()
    if _remove_source is None:
        return _models_msg("model sources are not available here")
    try:
        msg = str(await _remove_source(key))
    except Exception as e:                              # noqa: BLE001 — say it, don't 500
        msg = f"not removed: {type(e).__name__}"
    logger.info(f"ui: source remove {key!r} → {msg}")
    return _models_msg(msg)


# ── Tab: Input ──────────────────────────────────────────────────────────────────

async def input_page(request: Request):
    """Legacy URL — Input now lives under /ui/routing?sub=input."""
    return RedirectResponse("/ui/routing?sub=input", status_code=307)


def _input_body() -> str:
    info = _gateway_info()
    gen = sorted(store.list_aliases().keys()) if store.is_active() else []
    llm = _llm_backends()

    def chips(items):
        inner = " ".join(f"<code>{_esc(i)}</code>" for i in items) or '<span class="muted">none</span>'
        return f'<div style="flex:1;min-width:0;white-space:nowrap;overflow-x:auto">{inner}</div>'
    # Pass-through: every discovered model is callable WITHOUT an alias — bare (routed
    # by the scheduler across the backends that expose it) or as backend/model. Grouped
    # per backend so the backend/model form is obvious.
    # model → hosting backends (a bare id routes across all of them; backend/model pins
    # one). Chat models only — image models (flux.* on localai etc.)
    # are filtered out here. The backends column shows just the host names (chips), the
    # model name lives in the first column, so backend/model is easy to read.
    model_hosts: dict = {}
    for b in llm:
        for m in b.get("models", []):
            if not _is_image_model(m):
                model_hosts.setdefault(m, []).append(b["name"])
    if model_hosts:
        mrows = ""
        for m in sorted(model_hosts):
            hosts = " ".join(f'<span class="badge muted">{_esc(bn)}</span>'
                             for bn in sorted(model_hosts[m]))
            mrows += f'<tr><td><code>{_esc(m)}</code></td><td>{hosts}</td></tr>'
        models_tbl = (f'<table class="sortable" data-sk="input-models"><tr><th>model id</th>'
                      f'<th>on backends — call bare or <code>backend/id</code></th>'
                      f'</tr>{mrows}</table>')
    else:
        models_tbl = '<p class="muted">none discovered</p>'
    return ("<h2>Input — what clients can call</h2>"
            "<p class='hint'>Anything below can be the request <code>model</code>. Aliases are "
            "shortcuts; every discovered model is <b>also callable without an alias</b> — bare "
            "(routed across its backends by the scheduler, with failover) or pinned as "
            "<code>backend/model</code>.</p>"
            + _field("Chat aliases", chips(info.get("virtual_models", [])), wide=True)
            + _field("Generation models", chips(gen), wide=True)
            + _field("Endpoints", chips(info.get("endpoints", [])), wide=True)
            + "<h2>Chat models · bare or backend/model</h2>"
            + models_tbl)


# ── Tab: Routing (models + chat routing overview) ───────────────────────────────

def _route_status(r: dict) -> str:
    """Status badges for one alias→backend route from routing_snapshot()."""
    if r.get("routable"):
        out = _badge("routable", "ok")
    elif not r.get("enabled"):
        out = _badge("disabled")
    elif not r.get("healthy"):
        out = _down_badge(r.get("error"))
    elif not r.get("present"):
        out = _badge("model absent", "warn")
    else:
        out = _badge("—")
    if r.get("busy"):
        out += _badge("busy", "warn")
    return out


def _host_chip(h: dict) -> str:
    """A backend chip in the models table, coloured by health/busy. Shows measured
    throughput (tok/s) once known — the signal the scheduler ranks ready backends on."""
    if not h.get("healthy"):
        kind, suffix = "bad", " down"
    elif h.get("busy"):
        kind, suffix = "warn", " busy"
    else:
        kind, suffix = "ok", ""
    tps = h.get("tps") or 0
    spd = f" · {tps:g} tok/s" if tps else ""
    ctx = h.get("ctx") or 0
    win = f" · ctx {_ctx_text(ctx)}" if ctx else ""
    return f'<span class="badge {kind}">{_esc(h["backend"])}{spd}{win}{suffix}</span>'


def _ctx_text(n: int) -> str:
    """32768 → 32k, 1048576 → 1M, 202752 → 198k — the way model cards write it."""
    if n >= 1024 * 1024 and n % (1024 * 1024) == 0:
        return f"{n // (1024 * 1024)}M"
    if n >= 1024:
        k = n / 1024
        return f"{int(k)}k" if k == int(k) else f"{k:.0f}k"
    return str(n)


def _models_table(models: list, sk: str = "routing-image-models") -> str:
    """Bare model id → hosting backends. There is nothing to choose per model any
    more: every request takes the fastest free unpaid backend of the set."""
    rows = ""
    for m in models:
        chips = " ".join(_host_chip(h) for h in m["hosts"]) or '<span class="muted">none</span>'
        sh = _badge("shadowed by alias", "warn") if m.get("shadowed_by_alias") else ""
        rows += f'<tr><td><code>{_esc(m["model"])}</code>{sh}</td><td>{chips}</td></tr>'
    head = "<th>model</th><th>backends</th>"
    return (f'<table class="sortable" data-sk="{sk}"><tr>{head}</tr>{rows}</table>'
            if rows else "<p class='muted'>none discovered yet</p>")


def _img_status(bm: Optional[dict]) -> str:
    if not bm:
        return _badge("unknown")
    if not bm.get("enabled"):
        return _badge("disabled")
    if not bm.get("healthy"):
        return _down_badge(bm.get("error"))
    return _badge("healthy", "ok")


def _chat_routes_rows(a: dict) -> str:
    """One chat alias's live routes (backend · model · status) as table rows."""
    if not a["routes"]:
        return '<tr><td colspan="3" class="muted">no mapped backends</td></tr>'
    return "".join(f'<tr><td>{_esc(r["backend"])}</td><td><code>{_esc(r["model"])}</code></td>'
                   f'<td>{_route_status(r)}</td></tr>' for r in a["routes"])


def _chat_alias_routes(snap: dict, alias: str) -> str:
    """The chat editor's live strip: where THIS alias resolves right now."""
    a = next((x for x in snap.get("aliases", []) if x.get("alias") == alias), None)
    if a is None:
        return ""
    return ("<h2>Live routes</h2>"
            '<table data-sk="alias-routes"><tr><th>backend</th><th>model</th><th>status</th></tr>'
            f"{_chat_routes_rows(a)}</table>")


def _routing_chat_body(snap: dict) -> str:
    arows = ""
    for a in snap.get("aliases", []):
        arows += (f'<tr class="grp"><td colspan="3"><a href="/ui/aliases?cedit={_q(a["alias"])}">'
                  f'{_esc(a["alias"])}</a></td></tr>')
        arows += _chat_routes_rows(a)
    html = ("<h2>Chat aliases → routes</h2>"
            "<p class='hint'>Live: where each alias resolves right now. An alias name opens "
            "its editor.</p>" + (
        '<table class="sortable" data-sk="routing-chat"><tr><th>alias / backend</th><th>model</th>'
        f'<th>status</th></tr>{arows}</table>'
        if arows else "<p class='muted'>No chat aliases configured.</p>"))
    conf = snap.get("conflicts", [])
    if conf:
        crows = ""
        for c in conf:
            covered = ", ".join(c["covered"]) or "—"
            shadowed = (f'<span class="bad">{_esc(", ".join(c["shadowed"]))}</span> {_badge("unreachable", "bad")}'
                        if c["shadowed"] else '<span class="muted">—</span>')
            crows += f'<tr><td><code>{_esc(c["name"])}</code></td><td>{_esc(covered)}</td><td>{shadowed}</td></tr>'
        html += ("<h2>Alias / model collisions</h2>"
                 "<p class='hint'>An alias named like a real model shadows it. <b>shadowed</b> "
                 "backends host that exact model id but the alias doesn't map them → unreachable "
                 "by that name.</p>"
                 '<table class="sortable" data-sk="routing-conflicts">'
                 f'<tr><th>alias</th><th>covered</th><th>shadowed</th></tr>{crows}</table>')
    return html


def _routing_gen_body(bmeta: dict, sel: Optional[str] = None) -> str:
    """Media aliases → the backends that serve them, in two views behind one picker.

    Unfiltered it stays alias-first: a group per alias with its candidates — that
    answers "where does THIS alias run". Pick a backend and it
    flips to backend-first: one flat row per alias on that backend, carrying what is
    per-BACKEND about it (pinned values, bypassed nodes) beside the shared mapping.
    Keeping the grouped shape while filtered would print a group header above a
    single row — twice the height for none of the answer.

    The picker is built from the aliases, not from the live backend list, so an alias
    still pointing at a renamed or deleted backend stays visible instead of silently
    dropping out of the very overview you would use to find it."""
    gen_aliases = store.list_aliases() if store.is_active() else {}
    per_backend: dict = {}
    for alias, cands in gen_aliases.items():
        for c in cands:
            per_backend.setdefault((c.get("backend") or "").strip() or "—", []).append((alias, c, cands))

    opts = "<option value=''>all backends</option>" + "".join(
        f"<option value='{_esc(b)}'{' selected' if b == sel else ''}>{_esc(b)} ({len(v)})</option>"
        for b, v in sorted(per_backend.items()))
    # A GET form, not a location.href handler: the picker is a VIEW filter, and the
    # console keeps navigation out of inline handlers (test_ui_post_only).
    picker = ("<form method='get' action='/ui/aliases' style='margin:6px 0 10px'>"
              "<input type='hidden' name='sub' value='media'>"
              f"<select name='backend' class='box' style='width:auto' "
              f"onchange='this.form.submit()'>{opts}</select></form>")

    if sel:
        bm = bmeta.get(sel)
        entries = sorted(per_backend.get(sel, []), key=lambda e: e[0].lower())
        rows = ""
        for alias, c, cands in entries:
            k = adapters.cloud_kind(c)      # a cloud alias has an endpoint where a workflow has a mapping
            mapped = (f"{k} · {adapters.cloud_module(k).endpoint_of(c)}" if k
                      else ", ".join((c.get("mapping") or {}).keys()) or "auto")
            pins = len([b for b in (c.get("fixed") or []) if b.get("node")])
            byp = len(c.get("bypass") or [])
            # pins + bypass are the per-backend half of a workflow — the reason this
            # view exists at all; the mapping beside them is shared across candidates.
            local = " · ".join(x for x in ((f"{pins} pinned" if pins else ""),
                                           (f"{byp} bypassed" if byp else "")) if x) or "—"
            others = ", ".join(sorted(x.get("backend", "") for x in cands
                                      if (x.get("backend") or "").strip() != sel)) or "—"
            rows += (f'<tr><td><a href="/ui/aliases?edit={_q(alias)}"><code>{_esc(alias)}</code></a></td>'
                     f'<td>{_esc(c.get("task", ""))}</td>'
                     f'<td class="muted">{_esc(mapped)}</td><td>{_esc(local)}</td>'
                     f'<td class="muted">{_esc(others)}</td></tr>')
        head = (f"<h2>Media aliases on <b>{_esc(sel)}</b> "
                f"<span class='muted' style='font-weight:normal'>· {len(entries)}</span></h2>"
                f"<p class='hint'>{_img_status(bm)} — <b>mapping</b> is shared by all of an "
                f"alias's backends, <b>pinned</b> and <b>bypassed</b> are this backend's own.</p>")
        return (head + picker
                + ('<table class="sortable" data-sk="routing-gen-on"><tr><th>alias</th><th>task</th>'
                   f'<th>mapping</th><th>this backend</th><th>also on</th></tr>{rows}</table>'
                   if rows else "<p class='muted'>No media alias names this backend.</p>"))

    grows = ""
    for alias, cands in sorted(gen_aliases.items()):
        grows += (f'<tr class="grp"><td colspan="3"><a href="/ui/aliases?edit={_q(alias)}">'
                  f'{_esc(alias)}</a></td></tr>')
        for c in cands:
            bn = c.get("backend", "")
            bm = bmeta.get(bn)
            grows += (f'<tr><td>{_esc(bn)}</td><td>{_esc(c.get("task", ""))}</td>'
                      f'<td>{_img_status(bm)}</td></tr>')
    return ("<h2>Media Generation aliases → backends</h2>"
            "<p class='hint'>A job goes to the fastest free unpaid backend of this set, with "
            "failover. Pick a backend to see everything mapped onto it instead; an alias name "
            "opens its editor.</p>"
            + picker
            + ('<table class="sortable" data-sk="routing-gen"><tr><th>alias / backend</th><th>task</th>'
               f'<th>status</th></tr>{grows}</table>'
               if grows else "<p class='muted'>No generation aliases configured.</p>"))


_LORA_STATUS = {"curated": ("curated", "ok"), "civitai": ("Civitai", "ok"),
                "not_on_civitai": ("not on Civitai", "muted"),
                "pending": ("not determined yet", "warn"),
                "not_on_share": ("not on the share", "muted"),
                "unavailable": ("no LAN share", "muted")}


def _civitai_link(civ: dict) -> str:
    """The Civitai page of a row, built from its integer ids ONLY — the stored `url` is
    third-party-derived text and is never put into an href."""
    mid, vid = civ.get("model_id"), civ.get("version_id")
    if isinstance(mid, int) and not isinstance(mid, bool) and mid > 0:
        link = f"https://civitai.com/models/{mid}"
        if isinstance(vid, int) and not isinstance(vid, bool) and vid > 0:
            link += f"?modelVersionId={vid}"
        return link
    return ""


def _lora_words_cell(it: dict) -> str:
    """Curated entries first (bold; an empty list says so), then Civitai's raw entries,
    muted — one entry per line, every one escaped (third-party text)."""
    cur = it.get("curated")
    raw = (it.get("civitai") or {}).get("trained_words") or []
    out = ""
    if cur is not None:
        out += ("".join(f"<div><b>{_esc(w)}</b></div>" for w in cur)
                or "<div class='muted'><i>deliberately none</i></div>")
    if raw:
        out += ("<div class='muted' style='margin-top:4px'>Civitai:</div>" if cur is not None else "")
        out += "".join(f"<div class='muted'>{_esc(w)}</div>" for w in raw)
    return out or "<span class='muted'>—</span>"


def _lora_editor(it: dict) -> str:
    """The curate form of a row with a sha: one entry per line (entries may hold commas);
    Save stores the lines (blank = deliberately none), *Use Civitai list* drops the
    curated list. Carries the sha it SHOWS — a file changed since is refused."""
    sha = it.get("sha256")
    if not sha:
        return ""
    cur = it.get("curated")
    text = "\n".join(cur) if cur is not None else ""
    refresh = _btn("Refresh", "/ui/loras/refresh?name=" + _q(it["name"]), "secondary",
                   sm=True, title="re-hash this file and ask Civitai again")
    return ("<details><summary class='muted'>edit trigger words</summary>"
            "<form method='post' action='/ui/loras/curate' data-guard>"
            f"<input type='hidden' name='sha' value='{_esc(sha)}'>"
            f"<input type='hidden' name='name' value='{_esc(it['name'])}'>"
            f"<textarea name='words' rows='4' class='box' style='width:100%' "
            f"placeholder='one entry per line — blank = deliberately none'>{_esc(text)}</textarea>"
            f"<div>{_btn('Save', submit=True, sm=True)} "
            "<button type='submit' name='act' value='clear' class='btn secondary sm'>"
            f"Use Civitai list</button> {refresh}</div></form></details>")


def _lora_status_line(v: dict) -> str:
    if not v.get("configured"):
        return ("<p class='hint' data-k='lora-meta-status'>Trigger words: no LAN model "
                "share set up — enter the share host under "
                "<a href='/ui/server?sub=models'>Server → Models</a>. Until then every LoRA "
                "reads “no LAN share”.</p>")
    c = v.get("counts") or {}
    if v.get("problem"):
        parts = [f"LAN share: {_esc(v['problem'])}"]
    else:
        parts = [f"hashed {c.get('hashed', 0)} / {c.get('files', 0)}",
                 f"Civitai: {c.get('found', 0)} found · {c.get('not_found', 0)} not on "
                 f"Civitai · {c.get('civitai_pending', 0)} open"]
        if v.get("hashing"):
            parts.append(f"hashing {_esc(v['hashing'])}")
        if v.get("pause_until"):
            parts.append("Civitai paused until " + _esc(
                time.strftime("%H:%M:%S", time.localtime(v["pause_until"]))))
    if v.get("store_ok") is False:
        parts.append("<span class='bad'>store unreadable at boot — trigger words are not "
                     "saved; restart the gateway</span>")
    if v.get("last_error"):
        parts.append(f"<span class='bad'>last error: {_esc(v['last_error'])}</span>")
    if v.get("last_run"):
        parts.append(f"last pass {_ago_text(time.time() - v['last_run'])}")
    btn = _btn("Refresh all from Civitai", "/ui/loras/refresh-all", "secondary", sm=True,
               confirm="Ask Civitai again for every LoRA hash, including ones not found "
                       "before? Curated lists stay.")
    return f"<p class='hint' data-k='lora-meta-status'>{' · '.join(parts)} {btn}</p>"


def _routing_loras_body(bmeta: dict, view: Optional[dict] = None, msg: str = "",
                        detail: str = "") -> str:
    """LoRA → hosting ComfyUI backends (from discovery) plus each LoRA's trigger words
    (spec 2026-10-02): curated and Civitai's raw list, status, base model, Civitai link
    and the curate editor. Information only — the gateway never edits a prompt."""
    v = view if view is not None else (_lora_meta_view() or {"configured": False, "rows": []})
    per_backend = _backend_loras()
    banner = (f"<p class='hint' role='status' data-k='loras-msg'><b>{_esc(msg[:600])}</b></p>"
              if msg else "")
    if detail:
        banner += f"<p class='bad' role='alert' data-k='loras-refused'>{_esc(detail[:600])}</p>"
    head = "<h2>LoRAs → backends · trigger words</h2>" + banner + _lora_status_line(v)
    if not v.get("rows"):
        return head + ("<p class='muted'>No LoRAs discovered — no ComfyUI backend up, none "
                       "installed, and none on the LAN share.</p>")
    rows = ""
    for it in v["rows"]:
        chips = " ".join(
            f'<span class="badge {"ok" if (bmeta.get(bn) or {}).get("healthy") else "bad"}">{_esc(bn)}</span>'
            for bn in it.get("backends") or []) or "<span class='muted'>share only</span>"
        label, kind = _LORA_STATUS.get(it["status"], (it["status"], "muted"))
        civ = it.get("civitai") or {}
        url = _civitai_link(civ)
        link = ((f'<a href="{_esc(url)}" rel="noopener noreferrer" target="_blank">'
                 f"{_esc(civ.get('model_name') or 'Civitai')}</a>"
                 + (f"<div class='muted'>{_esc(civ['version_name'])}</div>"
                    if civ.get("version_name") else ""))
                if url else "<span class='muted'>—</span>")
        rows += (f'<tr data-k="lora-{_esc(it["name"])}">'
                 f'<td data-sv="{_esc(it["name"])}"><code>{_esc(it["name"])}</code>'
                 f'{_lora_editor(it)}</td><td>{chips}</td>'
                 f'<td data-sv="{_esc(it["status"])}">{_badge(label, kind, title=it.get("error") or "")}</td>'
                 f'<td>{_lora_words_cell(it)}</td>'
                 f'<td>{_esc(civ.get("base_model") or "")}</td><td>{link}</td></tr>')
    search = ("<input id='sf' autocomplete='off' oninput='sfRun()' placeholder='filter LoRAs…' "
              "class='box' style='min-width:260px;max-width:420px'>")
    counts = " · ".join(f"{_esc(bn)}: {len(names)}" for bn, names in sorted(per_backend.items()))
    return (head
            + "<p class='hint'>Installed LoRAs per ComfyUI backend (from discovery, verbatim "
              "incl. subfolder prefixes — requests must match these strings exactly) and every "
              "LoRA on the LAN share. Trigger words come from Civitai by the file's sha256; a "
              "curated list replaces them for clients. The gateway never edits a prompt. "
              f"<span class='muted'>{counts}</span></p>"
            + f"<div style='margin:6px 0 10px'>{search}</div>"
            + "<table class='filterable sortable' data-sk='routing-loras'>"
              "<tr><th>lora</th><th>on backends</th><th>status</th><th>trigger words</th>"
              f"<th>base model</th><th>Civitai</th></tr>{rows}</table>"
            + _FILTER_JS)


async def routing_page(request: Request):
    """Parent tab Input & Routing: what clients can call + how it resolves —
    sub-tabs Input | LLM models | Image models | LoRAs (?sub=, first child = default).
    The alias overviews moved to the Aliases tab; their old URLs redirect there."""
    sub = request.query_params.get("sub") or SUBTABS["routing"][0][0]
    if sub in ("chat", "gen"):
        qs = {"sub": "chat" if sub == "chat" else "media"}
        if request.query_params.get("backend"):
            qs["backend"] = request.query_params["backend"]
        return RedirectResponse(f"/ui/aliases?{urlencode(qs)}", status_code=307)
    info = _gateway_info()
    bmeta = {b["name"]: b for b in info.get("backends", []) if b.get("type") in adapters.GEN_TYPES}
    refresh = None
    # routing_snapshot lists LLM catalogs only (`_llm_models`). A composite account
    # (NanoGPT, Venice) is a GEN type too, but its snapshot ids are its text/TTS/
    # embedding models — classifying by host type put them under Image models.
    if sub == "llm":
        snap = _routing_snapshot()
        on_llm = snap.get("models", [])
        title, body = "LLM models", (
            "<h2>LLM models → backends</h2>"
            "<p class='hint'>A bare model id goes to the fastest free <b>unpaid</b> backend of "
            "this set (measured tok/s, shown on each chip; unmeasured backends are probed first), "
            "failing over on error. <b>shadowed by alias</b> = a chat alias of the same name "
            "intercepts the bare id.</p>"
            + _models_table([m for m in on_llm if not _is_image_model(m["model"])],
                            sk="routing-llm-models"))
    elif sub == "image":
        snap = _routing_snapshot()
        img_on_llm = [m for m in snap.get("models", []) if _is_image_model(m["model"])]
        title, body = "Image models", (
            "<h2>Image models → backends</h2>"
            "<p class='hint'>Image catalogs of cloud accounts (NanoGPT, Venice, wiro, LU Labs — callable "
            "as <code>backend/model</code> or bare), plus image models served by LLM "
            "backends (e.g. flux.* on localai — matched by name, no type metadata). "
            "ComfyUI checkpoints are reached through media aliases.</p>"
            + _models_table(_catalog_image_models() + img_on_llm))
    elif sub == "loras":
        v = _lora_meta_view()
        title = "LoRAs"
        body = _routing_loras_body(bmeta, view=v, msg=request.query_params.get("msg", ""))
        refresh = 5 if (v or {}).get("busy") else None
    else:
        sub, title, body = "input", "Input", _input_body()
    return HTMLResponse(_page(title, body, "routing", refresh=refresh,
                              subnav=_subnav("routing", sub)))


def _loras_msg(msg: str) -> RedirectResponse:
    return RedirectResponse("/ui/routing?sub=loras&msg=" + _q(msg[:600]), status_code=303)


def _loras_refused(detail: str) -> HTMLResponse:
    """A refused curate: 400 with the tab re-rendered and the reason — never a write."""
    info = _gateway_info()
    bmeta = {b["name"]: b for b in info.get("backends", []) if b.get("type") in adapters.GEN_TYPES}
    return HTMLResponse(_page("LoRAs", _routing_loras_body(bmeta, detail=detail), "routing",
                              subnav=_subnav("routing", "loras")), status_code=400)


async def loras_curate(request: Request):
    """LoRAs tab: save a LoRA file's curated trigger words (one entry per line; blank =
    deliberately none) or drop them (`act=clear` → Civitai's list again)."""
    f = await _form(request)
    sha, name = (f.get("sha") or "").strip(), (f.get("name") or "").strip()
    if f.get("act") == "clear":
        words = None
    else:
        words = (f.get("words") or "").replace("\r\n", "\n").replace("\r", "\n").split("\n")
    if _lora_curate is None:
        return _loras_msg("trigger words are not available here")
    refusal = await _lora_curate(sha, words)
    if refusal:
        return _loras_refused(refusal)
    return _loras_msg(f"trigger words of {name}: "
                      + ("back to Civitai's list" if words is None else "saved"))


async def loras_refresh(request: Request):
    f = await _form(request)
    name = (f.get("name") or request.query_params.get("name") or "").strip()
    if _lora_refresh is None:
        return _loras_msg("trigger words are not available here")
    return _loras_msg(str(await _lora_refresh(name)))


async def loras_refresh_all(request: Request):
    if _lora_refresh_all is None:
        return _loras_msg("trigger words are not available here")
    return _loras_msg(str(await _lora_refresh_all()))


# ── Tab: Chat (LLM alias management) ────────────────────────────────────────────
# A chat alias maps to either one model id (same on every backend → stored as a
# string) or a per-backend table {backend: model}. config aliases are the base; UI
# entries (this store) merge over them — exactly the router's shapes. Older entries
# may still carry the {model, priority} shape; the priority is parsed and ignored.

def _chat_summary(value) -> str:
    """One-line routing summary for the list sub-line."""
    if isinstance(value, str):
        return f"all backends → {value}"
    if isinstance(value, dict):
        parts = []
        for bn, entry in value.items():
            if isinstance(entry, dict):
                parts.append(f"{bn}→{entry.get('model')}")
            else:
                parts.append(f"{bn}→{entry}")
        return " · ".join(parts) or "—"
    return "—"


def _backend_billing(backend: dict) -> Optional[dict]:
    billing = backend.get("billing")
    return billing if isinstance(billing, dict) else (
        {"state": "unknown"} if backend.get("type") == "venice" else None)


def _billing_marker(accounts: list) -> str:
    """A sign is definitive only when every possible account confirms the same state."""
    if not any(isinstance(account, dict) for account in accounts):
        return ""
    states = {account.get("state", "unknown") if isinstance(account, dict) else "other"
              for account in accounts}
    if len(states) != 1:
        return "[mixed]"
    return {"credits": "[C]", "included": "[I]"}.get(next(iter(states)), "[?]")


def _billing_description(marker: str) -> str:
    return {"[C]": "[C] API credits / account funds consumed",
            "[I]": "[I] API included (confirmed no-charge account)",
            "[?]": "[?] API billing unknown",
            "[mixed]": "[mixed] billing depends on the selected backend / account"}.get(marker, "")


_BILLING_LEGEND = (
    "<p class='hint'>Venice API: <b>[C]</b> credits / account funds consumed; "
    "<b>[I]</b> included only when the API account confirms no charge; "
    "<b>[?]</b> billing unknown. <b>[mixed]</b> depends on the backend / account; "
    "no free-usage assurance. Pro web included use does not imply free API usage. "
    "Signs describe API account billing, not model prices or web Pro eligibility.</p>")


def _billing_summary(billing: Optional[dict]) -> str:
    billing = billing or {"state": "unknown"}
    text = _billing_description(_billing_marker([billing]))
    balances = billing.get("balances") or {}
    for key, label, multiplier in (("BUNDLED_CREDITS", "bundled credits", 100),
                                    ("USD", "cash USD", 1), ("DIEM", "DIEM", 1)):
        value = balances.get(key)
        if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value >= 0:
            amount = format(value * multiplier, ".8g")
            text += " · available " + (
                amount + " credits (bundled)" if key == "BUNDLED_CREDITS" else label + " " + amount)
        else:
            text += " · " + label + " unavailable"
    if billing.get("checked_at"):
        text += " (" + _age(billing["checked_at"]) + " ago)"
    return text


def _usd_rate(x: float) -> str:
    """A per-million rate for people: 15.00, 0.60, 0.075 — never an exponent."""
    if x >= 1:
        return f"{x:.2f}"
    if x == 0:
        return "0"
    if x < 0.0001:
        return "<0.0001"
    whole, frac = f"{x:.4f}".rstrip("0").split(".")
    return f"{whole}.{frac.ljust(2, '0')}"


def _rate_span(span, open_hi: bool = False) -> str:
    """`$lo` / `$lo–hi`; `open_hi` (a candidate without a price) → `$lo–?`: the call may
    cost more than any known rate, so no upper bound is claimed."""
    lo, hi = span
    if open_hi:
        return f"${_usd_rate(lo)}–?"
    return f"${_usd_rate(lo)}" if lo == hi else f"${_usd_rate(lo)}–{_usd_rate(hi)}"


def _price_summary(p: Optional[dict]) -> Optional[dict]:
    """One backend's exact price (or None = unknown) as a one-candidate summary, so the
    console formats exact prices and alias ranges the same way."""
    return adapters.summarize_prices([p])


def _price_short(summary: Optional[dict]) -> str:
    """Compact price for a model picker label: `$0.15/$0.60` (input/output per 1M),
    `free`, ranges for several backends, `price ?` when nothing is known."""
    if not summary:
        return ""
    if "input" not in summary:
        return "price ?"
    unk = bool(summary.get("unknown"))
    if summary["input"][1] == 0 and summary.get("output", [0, 0])[1] == 0 and not unk:
        return "free"
    return (f"{_rate_span(summary['input'], unk)}/"
            f"{_rate_span(summary.get('output', [0.0, 0.0]), unk)}")


def _price_long(summary: Optional[dict]) -> str:
    """The price hint under a model field: every known rate, and who has none."""
    if not summary:
        return ""
    unk = summary.get("unknown") or 0
    if "input" not in summary:
        return ("Price unknown — this paid backend lists no prices; add a rule under "
                "Backends → Models → prices per 1M tokens.")
    if summary["input"][1] == 0 and summary.get("output", [0, 0])[1] == 0 and not unk:
        return "Free — unpaid backend(s): no per-token cost."
    parts = [f"input {_rate_span(summary['input'], bool(unk))}",
             f"output {_rate_span(summary.get('output', [0.0, 0.0]), bool(unk))}"]
    for k, lbl in (("cache_read", "cache read"), ("cache_write", "cache write")):
        if k in summary:
            parts.append(f"{lbl} {_rate_span(summary[k], bool(unk))}")
    txt = "Price per 1M tokens: " + " · ".join(parts)
    if unk:
        txt += (f" — {unk} backend{'s' if unk > 1 else ''} without a price: "
                "the call may cost more")
    return txt


def _price_js(summary: Optional[dict]) -> Optional[dict]:
    """What the page's estimator needs per model: rate spans + the two texts."""
    if not summary:
        return None
    out = {"s": _price_short(summary), "l": _price_long(summary), "u": summary.get("unknown") or 0}
    for k, short in (("input", "i"), ("output", "o")):
        if k in summary:
            out[short] = summary[k]
    return out


_MEDIA_UNITS = {"image": "image", "video": "video", "run": "run", "second": "s",
                "1k chars": "1k chars", "1M chars": "1M chars", "hour": "h GPU"}


def _media_price_short(p: Optional[dict]) -> str:
    """Picker label for a media from-price: `from $0.008/image`, `from 20 credits`,
    `free`, `price ?`; `+?` when another backend of an alias has no price."""
    if not p:
        return ""
    unk = " +?" if p.get("unknown") else ""
    if p.get("free"):
        return "free" + unk
    if "credits" in p:
        return f"from {p['credits']:g} credits" + unk
    if "usd" not in p:
        return "price ?"
    return f"from ${_usd_rate(p['usd'])}/{_MEDIA_UNITS.get(p.get('unit'), p.get('unit', ''))}" + unk


def _media_price_long(p: Optional[dict]) -> str:
    """The hint under the media model field."""
    if not p:
        return ""
    unk = (f" {p['unknown']} other backend{'s' if p['unknown'] > 1 else ''} of this alias "
           "list no price." if p.get("unknown") else "")
    if p.get("free"):
        return "Free — local or unpaid backend: no per-run cost." + unk
    if "credits" in p:
        return (f"From {p['credits']:g} credits per task (the USD value of a credit depends on the "
                "account's plan); options such as texture add credits." + unk)
    if "usd" not in p:
        return "Price unknown — the provider lists no price for this model."
    usd, unit = _usd_rate(p["usd"]), p.get("unit")
    if unit == "hour":
        return f"RunPod GPU at ${usd}/h — the run time decides the bill." + unk
    per = {"second": "per second of output", "1k chars": "per 1,000 characters",
           "1M chars": "per 1M characters"}.get(unit, f"per {unit}")
    floor = (f" (≥ ${_usd_rate(p['usd'] * p['min_s'])} at the shortest {p['min_s']:g} s)"
             if unit == "second" and p.get("min_s") else "")
    return (f"From ${usd} {per}{floor} — the provider's cheapest option; size, duration, "
            "resolution, quality and references can cost more." + unk)


def _intern_prices(maps: dict, table: Optional[list] = None) -> tuple[list, dict]:
    """Price maps for a page's JS, each distinct price shipped ONCE: `{key: {model: price
    js}}` → (table, `{key: {model: index}}`). Thousands of catalog models share a few
    hundred prices; inlined per model the maps more than doubled the Chat Playground
    (1.24 MB on prod, 2026-11-04, ~690 KB of it prices). `table` extends an existing
    table, so two maps of one page share it."""
    table = [] if table is None else table
    seen = {json.dumps(pj, sort_keys=True): i for i, pj in enumerate(table)}
    out: dict = {}
    for key, per_model in maps.items():
        dst = out.setdefault(key, {})
        for model, pj in per_model.items():
            sig = json.dumps(pj, sort_keys=True)
            if sig not in seen:
                seen[sig] = len(table)
                table.append(pj)
            dst[model] = seen[sig]
    return table, out


def _model_datalist(dlid: str, models: list, markers: dict, prices: Optional[dict] = None) -> str:
    options = []
    for model in models:
        label = model + (" " + markers[model] if markers.get(model) else "")
        pr = ((prices or {}).get(model) or {}).get("s")
        if pr:
            label += " · " + pr
        options.append(f'<option value="{_esc(model)}" label="{_esc(label)}"></option>')
    return f'<datalist id="{_esc(dlid)}">' + "".join(options) + "</datalist>"


def _datalist(dlid: str, models: list) -> str:
    return f'<datalist id="{_esc(dlid)}">' + "".join(f'<option value="{_esc(m)}">' for m in models) + "</datalist>"


def _dl_input(name: str, value, dlid: str, placeholder: str = "model id") -> str:
    """A text input whose suggestions come from `dlid` — and ONLY from there.

    `autocomplete="off"` is load-bearing: a browser merges its own form history for a
    field NAME into the datalist popup, so the carefully narrowed list (the chat
    playground's per-backend models, the reasoning test's, the mapping pickers) gets a
    stranger's leftovers appended — a model id no backend serves any more, or one that
    belongs to a DIFFERENT backend than the one selected, offered as if the gateway had
    proposed it (measured 2026-09-11: `localai-phoenix/qwen3.5-9b-heretic-thinking`
    offered under a backend filtered down to zero models, while that string was in
    neither list the server rendered). Nothing errors, so it reads as a routing bug in
    the console instead of browser autofill."""
    return (f'<input type="text" name="{_esc(name)}" value="{_esc(value)}" list="{_esc(dlid)}" '
            f'autocomplete="off" placeholder="{_esc(placeholder)}">')


def _chat_value_for(alias: str) -> dict:
    """An alias's per-backend mapping for editing: the store entry if present, else
    the config value materialised to per-backend form (a config string expands to
    every LLM backend that currently exposes that model)."""
    v = store.get_chat_alias(alias)
    if v is None:
        v = _config_chat_aliases().get(alias)
    if isinstance(v, dict):
        return dict(v)
    if isinstance(v, str):
        return {b["name"]: v for b in _llm_backends() if v in b.get("models", [])}
    return {}

def _backend_model_types(backend: dict, model: str) -> set:
    kinds = backend.get("model_types") or {}
    return set(kinds[model]) if model in kinds else model_kinds.model_types(model)


def _callable_model_types(backend: dict, model: str) -> set:
    """A backend/model pin resolves a generic alias before selecting its target."""
    kinds = backend.get("callable_model_types") or {}
    if model in kinds:
        return set(kinds[model])
    aliases = dict(_config_chat_aliases())
    if store.is_active():
        aliases.update(store.list_chat_aliases())
    value = aliases.get(model, model)
    target = value.get(backend["name"]) if isinstance(value, dict) else value
    target = target.get("model") if isinstance(target, dict) else target
    if target == adapters.CURRENT_MODEL and backend.get("current"):
        return {"chat"}
    if target and target in backend.get("models", []):
        return _backend_model_types(backend, target)
    return set()


def _backend_models(backend: dict, kind: str, *, callable_models: bool = False) -> list:
    classify = _callable_model_types if callable_models else _backend_model_types
    return sorted(m for m in backend.get("models", [])
                  if kind == "all" or kind in classify(backend, m))


def _backend_picker_models(kind: str, *, current: bool = False,
                           anthropic: bool = False, literal: bool = False) -> dict:
    models: dict = {}
    for b in _llm_backends():
        if b.get("type") == "anthropic" and not anthropic:
            continue
        target = models.setdefault(b["name"], set())
        target.update(_backend_models(b, kind, callable_models=not literal))
        if current and b.get("current") and kind in ("chat", "all"):
            target.add(adapters.CURRENT_MODEL)
    return {name: sorted(values) for name, values in models.items()}


def _alias_model_types(alias: str, info: Optional[dict] = None) -> set:
    info = _gateway_info() if info is None else info
    kinds = info.get("alias_types") or {}
    if alias in kinds:
        return set(kinds[alias])
    aliases = dict(_config_chat_aliases())
    if store.is_active():
        aliases.update(store.list_chat_aliases())
    value = aliases.get(alias)
    if value is None:
        return model_kinds.model_types(alias)
    kinds = set()
    for b in _llm_backends():
        target = value.get(b["name"]) if isinstance(value, dict) else value
        target = target.get("model") if isinstance(target, dict) else target
        if target == adapters.CURRENT_MODEL and b.get("current"):
            kinds.add("chat")
        elif target and target in b.get("models", []):
            kinds.update(_backend_model_types(b, target))
    return kinds


_ALIAS_MODEL_KINDS = ("chat", "image", "video", "3d", "audio", "tts", "asr", "embedding", "rerank",
                      "decision")


def _alias_kind_control(kind: str) -> str:
    return _field("model type", _select("type", [(k, k) for k in _ALIAS_MODEL_KINDS]
                  + [("all", "all types")], kind).replace(
                      "<select ", '<select onchange="amFilter(this.form)" ', 1), short=True)


def _backend_prices() -> dict:
    """{backend name: {model: price js}} — the exact price of each model ON that backend
    (no alias range: the alias editor picks the model per backend). Same-named backends
    of different types merge; their model ids differ."""
    out: dict = {}
    for b in _llm_backends():
        dst = out.setdefault(b["name"], {})
        for m, p in (b.get("prices") or {}).items():
            pj = _price_js(_price_summary(p))
            if pj and m not in dst:
                dst[m] = pj
    return out


def _priced_datalist(dlid: str, models: list, prices: dict) -> str:
    """A model datalist whose options carry the model's price on that backend."""
    return _model_datalist(dlid, models, {}, prices)


def _price_cell(model: str, prices: dict, cell_id: str) -> str:
    pj = prices.get(model) or {}
    return (f"<td class='muted' id='{_esc(cell_id)}' title='{_esc(pj.get('l', ''))}'>"
            f"{_esc(pj.get('s', ''))}</td>")


def _alias_picker_script(datalists: dict) -> str:
    # Generic aliases also serve speech/embedding endpoints. Narrow suggestions,
    # never erase existing mappings when the management filter changes.
    catalogs: dict = {}
    for backend in _llm_backends():
        buckets = catalogs.setdefault(backend["name"], {k: set() for k in (*_ALIAS_MODEL_KINDS, "all")})
        for model in backend.get("models", []):
            buckets["all"].add(model)
            for kind in _backend_model_types(backend, model):
                if kind in buckets:
                    buckets[kind].add(model)
        if backend.get("current"):
            buckets["chat"].add(adapters.CURRENT_MODEL)
            buckets["all"].add(adapters.CURRENT_MODEL)
    kinds = {name: {kind: sorted(models) for kind, models in buckets.items()}
             for name, buckets in catalogs.items()}
    # AM_PR: per backend the model's price (short label + full text) — on the picker's
    # options and in the row's price cell, refreshed as a model is typed or picked.
    pr_table, pr_idx = _intern_prices(_backend_prices())
    return ("<script>var AM_BK=%s,AM_DLS=%s,AM_PRT=%s,AM_PR=%s;"
            "function amP(bk,m){var i=(AM_PR[bk]||{})[m];return i===undefined?null:AM_PRT[i];}"
            "function amFilter(f){"
            "var kind=f.elements.type.value;"
            "Object.keys(AM_DLS).forEach(function(id){"
            "var bk=f.elements.backend?f.elements.backend.value:AM_DLS[id],"
            "ms=(AM_BK[bk]||{})[kind]||[],dl=document.getElementById(id);if(!dl)return;"
            "dl.innerHTML='';ms.forEach(function(m){var o=document.createElement('option'),p=amP(bk,m);"
            "o.value=m;o.label=m+(p?' \\u00b7 '+p.s:'');dl.appendChild(o);});});"
            "amPriceAll(f);}"
            "function amPrice(inp,bk,cell){var c=document.getElementById(cell);if(!c)return;"
            "var p=amP(bk,inp.value);"
            "c.textContent=p?(c.hasAttribute('data-long')?p.l:p.s):'';c.title=p?p.l:'';}"
            "function amPriceAll(f){if(!f||!f.querySelectorAll)return;"
            "var els=f.querySelectorAll('[data-am-cell]');"
            "for(var i=0;i<els.length;i++){var e=els[i],bk=e.getAttribute('data-am-bk')"
            "||(f.elements.backend?f.elements.backend.value:'');"
            "amPrice(e,bk,e.getAttribute('data-am-cell'));}}"
            "</script>") % (_js_json(kinds), _js_json(datalists), _js_json(pr_table), _js_json(pr_idx))



def _chat_new_form(vals: Optional[dict] = None, err: str = "") -> str:
    """Minimal create form — like registering a generation alias. More backends are
    assigned in the editor afterwards. `vals`/`err`: a refused create, shown again."""
    v = vals or {}
    llm = _llm_backends()
    kind = v.get("type") if v.get("type") in (*_ALIAS_MODEL_KINDS, "all") else "chat"
    bk_models = _backend_picker_models(kind, current=True, anthropic=True, literal=True)
    backend = v.get("backend") or next(iter(bk_models), "")
    all_models = bk_models.get(backend, [])
    bopts = [b["name"] for b in llm] or [("", "(no LLM backends)")]
    prices = _backend_prices().get(backend, {})
    pj = prices.get(v.get("model", "")) or {}
    model_inp = _dl_input("model", v.get("model", ""), "cm_all").replace(
        "<input ", '<input data-am-cell="cm_price" oninput="amPriceAll(this.form)" '
                   'onchange="amPriceAll(this.form)" ', 1)
    return ('<form action="/ui/chat/create" method="post" data-guard>'
            f'<div class="formbar"><h2>New Chat Alias</h2>{_btn("Create", submit=True)}'
            f'{_btn("Cancel", "/ui/aliases", "secondary")}</div>'
            + _form_err(err)
            + _field("alias name", _inp("alias", v.get("alias", ""), placeholder="fast"), short=True)
            + _alias_kind_control(kind)
            + _field("backend", _select("backend", bopts, backend).replace(
                "<select ", '<select onchange="amFilter(this.form)" ', 1), short=True)
            + _field("model", model_inp, short=True)
            + f"<p class='hint' id='cm_price' data-long>{_esc(pj.get('l', ''))}</p>"
            + "<p class='hint'>Pick a first backend + model. Assign more backends after "
              "creating.</p>"
            + "</form>" + _priced_datalist("cm_all", all_models, prices) + _alias_picker_script({"cm_all": ""}))


def _chat_delete_btn(alias: str) -> str:
    """The editor head's Delete (it was the list row's ✕): only a UI entry has one —
    over a config alias it removes the override, a config-only alias has nothing to
    delete. A POST action button (the page's action form), confirmed first."""
    ui = store.list_chat_aliases()
    if alias not in ui:
        return ""
    lbl = ("Delete override (revert to config)" if alias in _config_chat_aliases()
           else f"Delete {alias}?")
    return _btn("✕ Delete", f"/ui/chat/delete?alias={_q(alias)}", "danger", confirm=lbl,
                title=lbl if alias in _config_chat_aliases() else "Delete this alias")


def _media_alias_btns(alias: str) -> str:
    """The media editor head's Copy and Delete (they were the list row's ❐/✕) — POST
    action buttons through the page's action form; Delete confirmed first."""
    return (_btn("❐ Copy", f"/ui/mapping/copy?alias={_q(alias)}", "secondary",
                 title="Copy this alias under a new name")
            + _btn("✕ Delete", f"/ui/mapping/delete?alias={_q(alias)}", "danger",
                   confirm=f"Delete {alias}?", title="Delete this alias"))


def _chat_editor(alias: str, raw: Optional[dict] = None, err: str = "") -> str:
    """Editor for an existing alias — same logic as the Mapping editor: a list of
    assigned backends, each with the model to use there; add via dropdown, remove via
    ✕. Models save on Save; add/remove are immediate.
    `raw` = a refused Save's submitted form: every field shows what was TYPED (the
    reason in `err`), never the stored value the user was trying to change."""
    llm = _llm_backends()
    meta = {b["name"]: b for b in llm}
    r = raw or {}
    if raw is not None:
        assigned = {k[len("model__"):]: (v or "").strip() for k, v in raw.items()
                    if k.startswith("model__")}
    else:
        assigned = _chat_value_for(alias)
    alias_types = _alias_model_types(alias)
    kind = (r.get("type") if r.get("type") in (*_ALIAS_MODEL_KINDS, "all")
            else next(iter(alias_types)) if len(alias_types) == 1 else "all" if alias_types else "chat")
    picker_models = _backend_picker_models(kind, current=True, anthropic=True, literal=True)
    all_prices = _backend_prices()
    datalists = {}
    rows, dls = "", ""
    for i, (bn, entry) in enumerate(assigned.items()):
        model = entry.get("model", "") if isinstance(entry, dict) else entry
        b, dlid = meta.get(bn, {}), f"cm_{i}"
        off = "" if b.get("enabled", True) else " <span class='muted'>(disabled)</span>"
        head = f"{_esc(bn)}{off}"
        rm = (_btn("✕", f"/ui/chat/bdel?alias={_q(alias)}&backend={_q(bn)}", "danger",
                   sm=True, icon=True, title="Remove this backend")
              if len(assigned) > 1 else "<span class='muted' title='alias needs ≥1 backend'>—</span>")
        inp = _dl_input('model__' + bn, model, dlid).replace(
            "<input ", f'<input data-am-cell="{dlid}_p" data-am-bk="{_esc(bn)}" '
                       'oninput="amPriceAll(this.form)" onchange="amPriceAll(this.form)" ', 1)
        rows += (f"<tr><td>{head}</td><td>{inp}</td>"
                 + _price_cell(model, all_prices.get(bn, {}), f"{dlid}_p")
                 + f"<td class='acts'>{rm}</td></tr>")
        dls += _priced_datalist(dlid, picker_models.get(bn, []), all_prices.get(bn, {}))
        datalists[dlid] = bn
    rows = rows or "<tr><td colspan=4 class='muted'>no backends — add one below</td></tr>"
    add_opts = [b["name"] for b in llm if b["name"] not in assigned]
    add_sel = ""
    if add_opts:
        opts = "".join(f"<option>{_esc(o)}</option>" for o in add_opts)
        add_sel = _add_select(f"/ui/chat/badd?alias={_q(alias)}&backend=",
                              f'<option value="">+ Add backend…</option>{opts}')
    cur_park = r.get("park_s", "") if raw is not None else store.get_alias_park().get(alias)
    park_field = (_field("park seconds",
                         _inp("park_s", "" if cur_park is None else cur_park,
                              placeholder="blank = global default · 0 = off", typ="number"), short=True)
                  + "<p class='hint' style='margin:-4px 0 10px'>When all backends are busy, a call waits in "
                    "the queue up to this long for a free slot, then gets a 503. Blank = the global default "
                    "(Server tab); <b>0</b> disables parking for this alias.</p>")
    cur_rsn = (r.get("reasoning") if raw is not None else store.get_alias_reasoning().get(alias)) or "auto"
    rsn_opts = "".join(f'<option value="{v}"{" selected" if cur_rsn == v else ""}>{v}</option>'
                       for v in ("auto", "on", "off"))
    rsn_field = (_field("reasoning", f'<select name="reasoning">{rsn_opts}</select>', short=True)
                 + "<p class='hint' style='margin:-4px 0 10px'>Default thinking mode for this alias, applied "
                   "via the <a href='/ui/reasoning'>Reasoning</a> rules (model×backend decide the mechanism). "
                   "<b>auto</b> = model default; an explicit client <code>reasoning</code> field always wins. "
                   "Lets e.g. <code>tool</code> (off) and <code>tool-thinking</code> (auto/on) share one "
                   "backend+model.</p>")
    # Voice defaults are TTS-only and irrelevant for the vast majority of chat aliases,
    # so they collapse out of the way — folded open only when this alias has them set.
    # (They live here, not with the media aliases: /v1/audio/speech routes through a
    # CHAT alias on an openai-type backend, not through the generation store.)
    cur_voice = ({"voice": r.get("voice_ref", ""), "ref_text": r.get("voice_ref_text", "")}
                 if raw is not None else store.get_alias_voice().get(alias) or {})
    voice_field = (
        f'<details class="optblock"{" open" if (cur_voice.get("voice") or cur_voice.get("ref_text")) else ""}>'
        "<summary>Voice defaults <span class='muted'>— TTS aliases only</span></summary>"
        + _field("voice default", _inp("voice_ref", cur_voice.get("voice", ""),
                 placeholder="backend-side reference, e.g. voices/kai-ref.wav"))
        + _field("voice ref text", _inp("voice_ref_text", cur_voice.get("ref_text", ""),
                 placeholder="exact transcript of the reference recording"))
        + "<p class='hint' style='margin:-4px 0 10px'>TTS defaults for <code>/v1/audio/speech</code> "
          "via this alias: filled in when the client sends no <code>voice</code>/<code>ref_text</code> "
          "(explicit client fields always win). Reference recordings are managed in "
          "<a href='/ui/playground?sub=voice'>Playground → Voice</a>.</p>"
        + "</details>")
    # Sampling defaults are set on few aliases, so they collapse like the voice block —
    # folded open only when this alias carries them.
    cur_smp = store.get_alias_sampling().get(alias) if raw is None else None
    smp_open = cur_smp or (raw is not None and any(
        (v or "").strip() for k, v in raw.items() if k.startswith("smp_")))
    smp_field = (
        f'<details class="optblock"{" open" if smp_open else ""}>'
        "<summary>Sampling defaults <span class='muted'>— client &gt; alias &gt; backend</span></summary>"
        + _sampling_inputs(cur_smp, raw=raw)
        + "<p class='hint' style='margin:-4px 0 10px'>Filled into requests on this alias, "
          "for keys the client did <b>not</b> send. Precedence: client &gt; alias &gt; the serving "
          "backend's own <a href='/ui/backends'>sampling defaults</a> (an alias value overrides the "
          "backend's for that key; the backend's other keys still apply). "
          "Chat/completions/responses only.</p>"
        + "</details>")
    return ('<form action="/ui/chat/save" method="post" data-guard>'
            f'<input type="hidden" name="orig" value="{_esc(alias)}">'
            f'<div class="formbar wrap"><h2>Edit Chat Alias</h2>{_btn("Save", submit=True)}'
            f'{_btn("Cancel", "/ui/aliases", "secondary")}{_chat_delete_btn(alias)}</div>'
            + _form_err(err)
            + _field("alias name", _inp("alias", r.get("alias", alias) if raw is not None else alias,
                                        placeholder="fast"), short=True)
            + park_field + rsn_field + voice_field + smp_field
            + "<h2>Backends</h2>"
            + _alias_kind_control(kind)
            + "<p class='hint'>Assign backends to this alias and pick the model on each. A call "
              "takes the fastest free unpaid one of them, with failover.</p>"
            + f"<table class='pins'><tr><th>backend</th><th>model</th>"
              f"<th title='USD per 1M tokens, input/output, on that backend'>price /1M</th>"
              f"<th></th></tr>{rows}</table>"
            + add_sel
            + "</form>" + dls + _alias_picker_script(datalists))


async def chat_create(request: Request):
    f = await _form(request)
    alias = (f.get("alias", "") or "").strip()
    backend = (f.get("backend", "") or "").strip()
    model = (f.get("model", "") or "").strip()

    async def err(msg):
        return await _mapping_view({"sub": "chat", "cnew": "1"}, status=400, detail=_chat_new_form(
            {"alias": alias, "backend": backend, "model": model, "type": f.get("type", "")}, msg))
    if not alias or not backend:
        return await err("alias name and backend are required")
    if _chat_alias_taken(alias):
        # upsert used to REPLACE the existing alias's backend mapping with this one entry
        return await err(f"chat alias '{alias}' already exists — edit it instead")
    store.upsert_chat_alias(alias, {backend: model})
    _apply_chat_aliases()
    logger.info(f"ui: chat alias '{alias}' created → {backend}/{model or '(no model)'}")
    return RedirectResponse(f"/ui/aliases?cedit={_q(alias)}", status_code=303)


def _chat_alias_taken(alias: str) -> bool:
    """A chat alias of that name exists — UI-made or from config.yaml (a store entry
    of the same name would silently OVERRIDE the config one)."""
    return store.get_chat_alias(alias) is not None or alias in _config_chat_aliases()


async def chat_save(request: Request):
    f = await _form(request)
    alias = (f.get("alias", "") or "").strip()
    orig = (f.get("orig", "") or "").strip()
    value = {}                                # one entry per rendered backend row
    for key in f:
        if not key.startswith("model__"):
            continue
        bn = key[len("model__"):]
        value[bn] = (f.get(key) or "").strip()
    park_s = (f.get("park_s", "") or "").strip()
    rsn = (f.get("reasoning", "") or "").strip()
    smp, smp_err = _parse_sampling_form(f)

    async def err(msg):
        return await _mapping_view({"sub": "chat", "cedit": orig}, status=400,
                                   detail=_chat_editor(orig or alias, raw=f, err=msg))
    if smp_err:
        return await err(smp_err)
    if not alias:
        return await err("alias name is required")
    if not value:
        return RedirectResponse(f"/ui/aliases?cedit={_q(orig)}" if orig else "/ui/aliases", status_code=303)
    if alias != orig and _chat_alias_taken(alias):
        # the rename used to land ON the other alias: its mapping replaced, and its
        # park/reasoning/voice/sampling overrides silently adopted by this one
        return await err(f"chat alias '{alias}' already exists — pick another name")
    if orig and orig != alias and store.get_chat_alias(orig) is not None:
        store.delete_chat_alias(orig)         # renamed a store entry → move it
        store.set_alias_park(orig, None)      # drop the old name's overrides
        store.set_alias_reasoning(orig, None)
        store.set_alias_voice(orig, None)
        store.set_alias_sampling(orig, None)
    store.upsert_chat_alias(alias, value)
    store.set_alias_park(alias, park_s if park_s != "" else None)   # blank → global default
    store.set_alias_reasoning(alias, rsn)                           # 'auto'/blank clears
    store.set_alias_voice(alias, {"voice": f.get("voice_ref", ""),  # blank fields clear
                                  "ref_text": f.get("voice_ref_text", "")})
    store.set_alias_sampling(alias, smp)                            # blank clears
    _apply_chat_aliases()
    logger.info(f"ui: chat alias '{alias}' = {value} (park_s={park_s or 'default'}, "
                f"reasoning={rsn or 'auto'}"
                + (f", sampling={smp}" if smp else "") + ")")
    return RedirectResponse("/ui/aliases", status_code=303)


async def chat_badd(request: Request):
    """Assign a backend to an alias (immediate, like the Mapping editor's + Add)."""
    alias, backend = _qp(request, "alias"), _qp(request, "backend")
    valid = {b["name"] for b in _llm_backends()}
    cur = _chat_value_for(alias)
    if backend in valid and backend not in cur:
        cur[backend] = ""                     # model filled in the editor, then Save
        store.upsert_chat_alias(alias, cur)
        _apply_chat_aliases()
    return RedirectResponse(f"/ui/aliases?cedit={_q(alias)}", status_code=303)


async def chat_bdel(request: Request):
    """Unassign a backend from an alias (an alias keeps at least one)."""
    alias, backend = _qp(request, "alias"), _qp(request, "backend")
    cur = _chat_value_for(alias)
    if backend in cur and len(cur) > 1:
        del cur[backend]
        store.upsert_chat_alias(alias, cur)
        _apply_chat_aliases()
    return RedirectResponse(f"/ui/aliases?cedit={_q(alias)}", status_code=303)


async def chat_del(request: Request):
    alias = (request.query_params.get("alias", "") or "").strip()
    if alias:
        store.delete_chat_alias(alias)
        store.set_alias_park(alias, None)     # drop the alias's overrides with it
        store.set_alias_reasoning(alias, None)
        store.set_alias_voice(alias, None)
        store.set_alias_sampling(alias, None)
        _apply_chat_aliases()
        logger.info(f"ui: chat alias '{alias}' deleted")
    return RedirectResponse("/ui/aliases", status_code=303)


# ── Tab: Chat Playground ────────────────────────────────────────────────────────

def _is_image_model(mid: str) -> bool:
    return "image" in model_kinds.model_types(mid)


def _anthropic_backends() -> set:
    return {b["name"] for b in _llm_backends() if b.get("type") == "anthropic"}


def _anthropic_only(alias: str, anthro: set) -> bool:
    """True when only Anthropic backends can serve this alias. Such an alias is
    unreachable outside /v1/messages (see main.serves_path) — the playground must
    not offer it, because a subscription credential is licensed for Claude Code,
    not for a chat console.

    Both alias shapes count: a dict alias names its backends outright, a string
    alias applies to every backend but is only served where the model exists."""
    if not anthro:
        return False
    v = store.get_chat_alias(alias) if store.is_active() else None
    if v is None:
        v = _config_chat_aliases().get(alias)
    if isinstance(v, dict):
        return bool(v) and set(v.keys()) <= anthro
    if isinstance(v, str) and v:
        serving = {b["name"] for b in _llm_backends() if v in (b.get("models") or [])}
        return bool(serving) and serving <= anthro
    return False


def _typed_models(kind: str) -> list:
    """Callable aliases first, then bare and backend/model IDs of the requested type."""
    info = _gateway_info()
    anthro = _anthropic_backends()
    alias_names = info.get("virtual_models", [])
    aliases = [a for a in alias_names
               if kind in _alias_model_types(a, info) and not _anthropic_only(a, anthro)]
    llm = [b for b in _llm_backends() if b.get("type") != "anthropic"]
    # An alias shadows a bare ID, even when its target belongs to another task.
    bare = sorted({m for b in llm for m in _backend_models(b, kind) if m not in alias_names})
    prefixed = sorted({f"{b['name']}/{m}" for b in llm
                       for m in _backend_models(b, kind, callable_models=True)
                       if f"{b['name']}/{m}" not in alias_names})
    return list(dict.fromkeys(aliases + bare + prefixed))


def _chat_models() -> list:
    return _typed_models("chat")


def _chat_billing_markers(llm: list, models: list) -> dict:
    """Resolve all alias routes, never borrow only an alias's first account."""
    aliases = dict(_config_chat_aliases())
    if store.is_active():
        aliases.update(store.list_chat_aliases())
    # Names are unique per TYPE only: an openai and a venice backend may share one, and
    # an alias entry for that name may land on either — keep every same-named backend.
    by_name: dict = {}
    for b in llm:
        if b.get("type") != "anthropic":
            by_name.setdefault(b["name"], []).append(b)
    markers = {}
    for model in models:
        alias = aliases.get(model)
        if isinstance(alias, dict):
            accounts = [_backend_billing(b) for name in alias for b in by_name.get(name, [{}])]
        else:
            target = alias if isinstance(alias, str) else model
            accounts = [_backend_billing(b) for same in by_name.values() for b in same
                        if target in b.get("models", [])
                        or (alias is None and target.startswith(b["name"] + "/")
                            and target[len(b["name"]) + 1:] in b.get("models", []))]
        markers[model] = _billing_marker(accounts)
    return markers


async def _self_api(request: Request, method: str, path: str, **kw) -> httpx.Response:
    """Call the gateway's OWN API as a real client — the playground contract: they
    exist to TEST the API, so they go through it (auth, routing, parking, reasoning,
    stats, quotas) and bypass nothing. Auth = the logged-in admin's own key (correct
    attribution in LLM Calls), else the master key; anonymous in bootstrap-open mode,
    where the x-source header attributes the call as 'playground'."""
    key = _playground_key(_session_user(request) or "admin")
    headers = {"x-source": "playground"}
    if key:
        headers["authorization"] = f"Bearer {key}"
    # IN-PROCESS, through the whole ASGI app (middleware included) — never a URL built
    # from the request: `request.base_url` is the caller's Host header, so anyone
    # holding a session cookie could name their own server there and be SENT the key
    # (a 12-hour session turned into a permanent credential, the master key included).
    transport = httpx.ASGITransport(app=request.app)
    async with httpx.AsyncClient(transport=transport, base_url="http://ai-hub.internal",
                                 timeout=600.0) as c:    # sync calls may park before running
        return await c.request(method, path, headers=headers, **kw)


# On submit, show immediate feedback: replace the (possibly stale) result with a
# "sending…" spinner and disable Send. The full-page POST then re-renders with the
# real reply — so a slow call, or a second Send, no longer leaves the old result up.
_CHATPLAY_JS = ("<script>function cpSending(f){"
                "var r=document.getElementById('cpresult');"
                "if(r)r.innerHTML=\"<h2>Response</h2><p class='muted'>\\u23f3 <b>Sending\\u2026</b> · routing + "
                "waiting for the backend</p>\";"
                "var b=f.querySelector('button[type=submit]');if(b){b.disabled=true;b.textContent='Sending\\u2026';}"
                "return true;}</script>")


# The price hint under the model field + a per-request estimate before Send: prompt
# tokens ≈ characters / 4 (a rough rule — the backend's tokenizer decides the bill; the
# text says "≈"), output priced up to `max tokens` when set, else quoted per 1M. A
# range when the call can land on backends with different prices (an alias). ES5.
_CP_PRICE_JS = (
    "function cpP(prs,m){var i=prs[m];return i===undefined?null:CP_PRT[i];}"
    "function cpUsd(x){return x===0?'0':x<0.0001?'<0.0001':x<1?String(+x.toPrecision(2)):x.toFixed(2);}"
    "function cpSpan(a,n){var lo=a[0]*n/1e6,hi=a[1]*n/1e6;"
    "return '$'+(lo===hi?cpUsd(lo):cpUsd(lo)+'\u2013'+cpUsd(hi));}"
    "function cpUpdatePrice(){var f=document.querySelector('form[action=\"/ui/chatplay/send\"]'),"
    "out=document.getElementById('cpprice'),e=f&&f.elements;"
    "if(!out||!e||!e.model||!e.backend)return;"
    "function val(n){return (e[n]&&e[n].value)||'';}"
    "var bk=e.backend.value,prs=(bk&&CP_PR_BK[bk])?CP_PR_BK[bk]:CP_PR_ALL,"
    "p=cpP(prs,e.model.value);if(!e.model.value||!p){out.textContent='';return;}"
    "var chars=val('system').length+val('user').length,"
    "tin=Math.ceil(chars/4),mt=parseInt(val('max_tokens'),10);"
    "var txt=p.l;if(tin>0&&p.i&&p.o&&!(p.i[1]===0&&p.o[1]===0)){"
    "txt+=' \u2014 this request \u2248 '+cpSpan(p.i,tin)+' input (\u2248'+tin+' tokens)';"
    "txt+=mt>0?' + up to '+cpSpan(p.o,mt)+' output ('+mt+' max tokens)'"
    ":' + output at '+cpSpan(p.o,1e6)+' per 1M (set max tokens for a cap)';"
    "if(p.u)txt+=' \u2014 not counting the backend(s) without a price';}"
    "out.textContent=txt;}")


def _chatplay_form(vals: dict) -> str:
    v = lambda k: vals.get(k, "")
    llm = [b for b in _llm_backends() if b.get("type") != "anthropic"]
    bk_models = _backend_picker_models("chat")
    all_models = _chat_models()                                         # aliases + bare + backend/model
    bk_markers: dict = {}                     # per picker NAME: every same-named backend counts
    for b in llm:
        marks = bk_markers.setdefault(b["name"], {})
        for m in b.get("models", []):
            accounts = [_backend_billing(x) for x in llm
                        if x["name"] == b["name"] and m in x.get("models", [])]
            marks[m] = _billing_marker(accounts)
    all_markers = _chat_billing_markers(llm, all_models)
    cur_bk = v("backend")
    init_models = bk_models[cur_bk] if (cur_bk in bk_models) else all_models   # pre-filter if a backend is picked
    init_markers = bk_markers[cur_bk] if cur_bk in bk_markers else all_markers
    # A model outside the map makes no claim (local aliases, gateways without Venice) —
    # unless a backend is picked: then that account's own sign applies.
    bk_default = {n: _billing_marker([_backend_billing(b) for b in llm if b["name"] == n])
                  for n in bk_models}
    selected_billing = (_billing_description(init_markers.get(v("model"), bk_default.get(cur_bk, "")))
                        if v("model") else "")
    # Prices per picker entry: with a backend picked the call goes to `<backend>/<model>`
    # (chatplay_send), so that is the id priced; otherwise the id as typed, over every
    # backend it can run on (an alias → a range).
    all_prices = {m: pj for m in all_models if (pj := _price_js(_price_info(m)))}
    bk_prices = {bk: {m: pj for m in ms if (pj := _price_js(_price_info(f"{bk}/{m}")))}
                 for bk, ms in bk_models.items()}
    init_prices = bk_prices[cur_bk] if cur_bk in bk_prices else all_prices
    sel_price = init_prices.get(v("model")) if v("model") else None
    pr_table, pr_bk = _intern_prices(bk_prices)
    pr_all = _intern_prices({"": all_prices}, pr_table)[1].get("", {})
    # Backend picker (manual, so it can filter the model datalist on change without a reload).
    opts = f'<option value=""{"" if cur_bk else " selected"}>— all backends (scheduler picks) —</option>'
    for n in bk_models:
        opts += f'<option{" selected" if n == cur_bk else ""}>{_esc(n)}</option>'
    bk_select = f'<select name="backend" onchange="cpFilterModels(this.value)">{opts}</select>'
    filt_js = ("<script>var CP_BK=%s,CP_ALL=%s,CP_BILL_BK=%s,CP_BILL_ALL=%s,CP_BILL_TEXT=%s,"
               "CP_BILL_DEF=%s,CP_PRT=%s,CP_PR_BK=%s,CP_PR_ALL=%s;" + _CP_PRICE_JS +
               "function cpUpdateBilling(){"
               "var model=document.querySelector('form[action=\"/ui/chatplay/send\"] [name=\"model\"]'),"
               "backend=document.querySelector('form[action=\"/ui/chatplay/send\"] [name=\"backend\"]'),"
               "out=document.getElementById('cpbilling');if(!model||!backend||!out)return;"
               "var marks=backend.value&&CP_BILL_BK[backend.value]?CP_BILL_BK[backend.value]:CP_BILL_ALL;"
               "var mark=Object.prototype.hasOwnProperty.call(marks,model.value)?marks[model.value]:(backend.value&&CP_BILL_DEF[backend.value])||'';"
               "out.textContent=model.value?(CP_BILL_TEXT[mark]||''):'';cpUpdatePrice();}"
               "function cpFilterModels(bk){"
               "var dl=document.getElementById('cpmodels');if(!dl)return;"
               "var ms=(bk&&CP_BK[bk])?CP_BK[bk]:CP_ALL,"
               "marks=(bk&&CP_BILL_BK[bk])?CP_BILL_BK[bk]:CP_BILL_ALL;"
               "var input=document.querySelector('form[action=\"/ui/chatplay/send\"] [name=\"model\"]');"
               "if(input&&ms.indexOf(input.value)<0)input.value='';"
               "dl.innerHTML='';ms.forEach(function(m){var o=document.createElement('option');o.value=m;"
               "var prs=(bk&&CP_PR_BK[bk])?CP_PR_BK[bk]:CP_PR_ALL;"
               "var p=cpP(prs,m);o.label=m+(marks[m]?' '+marks[m]:'')+(p?' \\u00b7 '+p.s:'');dl.appendChild(o);});"
               "cpUpdateBilling();}cpUpdatePrice();"
               "</script>") % (
                   _js_json(bk_models), _js_json(all_models), _js_json(bk_markers), _js_json(all_markers),
                   _js_json({m: _billing_description(m) for m in ("[C]", "[I]", "[?]", "[mixed]")}),
                   _js_json(bk_default), _js_json(pr_table), _js_json(pr_bk), _js_json(pr_all))
    return ('<form action="/ui/chatplay/send" method="post" onsubmit="return cpSending(this)">'
            f'<div class="formbar"><h2>Chat Playground</h2>{_btn("Send", submit=True)}</div>'
            + _field("backend", bk_select, short=True)
            + _field("model", _dl_input("model", v("model"), "cpmodels", "alias or model id").replace(
                '<input ', '<input oninput="cpUpdateBilling()" onchange="cpUpdateBilling()" ', 1), short=True)
            + f'<p class="hint"><span id="cpbilling">{_esc(selected_billing)}</span></p>'
            + f'<p class="hint" id="cpprice">{_esc((sel_price or {}).get("l", ""))}</p>'
            + (_BILLING_LEGEND if any(_backend_billing(b) is not None for b in llm) else "")
            + _field("system", _textarea("system", v("system"), 2, "optional system prompt").replace(
                "<textarea ", '<textarea oninput="cpUpdatePrice()" ', 1))
            + _field("message", _textarea("user", v("user"), 6, "your message").replace(
                "<textarea ", '<textarea oninput="cpUpdatePrice()" ', 1))
            + _field("max tokens", _inp("max_tokens", v("max_tokens"), typ="number").replace(
                "<input ", '<input oninput="cpUpdatePrice()" ', 1), short=True)
            + _field("temperature", _inp("temperature", v("temperature"), typ="number"), short=True)
            + _field("reasoning", "<select name='reasoning'>" + "".join(
                f'<option value="{x}"{" selected" if (v("reasoning") or "auto") == x else ""}>{x}</option>'
                for x in ("auto", "on", "off")) + "</select>", short=True)
            + "<p class='hint'>Non-streaming. Routed by the scheduler with failover, exactly like the API. "
              "Pick a <b>backend</b> to pin the call and filter the model list; empty = all backends. "
              "<b>reasoning</b> sends the API's thinking switch (applied via the "
              "<a href='/ui/reasoning'>Reasoning</a> rules; auto = model default — an alias's own "
              "default applies only when calling the alias, not a backend/model form).</p>"
            + "</form>" + _model_datalist("cpmodels", init_models, init_markers, init_prices)
            + filt_js + _CHATPLAY_JS)


def _chatplay_body(vals: dict, result_html: str) -> str:
    return (f'<div class="cols"><div class="col">{_chatplay_form(vals)}</div>'
            f'<div class="col" id="cpresult">{result_html}</div></div>')


def _chat_result_html(res: dict) -> str:
    data, status = res.get("response") or {}, res.get("status")
    rsn = f" · reasoning <b>{_esc(res['reasoning'])}</b>" if res.get("reasoning") else ""
    meta = (f"backend <b>{_esc(res.get('backend'))}</b> · model {_esc(res.get('model'))} · "
            f"HTTP {status}{rsn}")
    if status != 200:
        return (f"<h2>Response</h2><p class='bad'>{meta}</p>"
                f"<pre class='err'>{_esc(json.dumps(data, indent=2)[:4000])}</pre>")
    try:
        content = data["choices"][0]["message"]["content"]
    except Exception:
        content = json.dumps(data, indent=2)[:4000]
    usage = data.get("usage") or {}
    utxt = (f" · tokens {_esc(usage.get('prompt_tokens', '?'))}+{_esc(usage.get('completion_tokens', '?'))}"
            if usage else "")
    return (f"<h2>Response</h2><p class='muted'>{meta}{utxt}</p>"
            f"<div class='chatout'>{_esc(content)}</div>")


_CHATPLAY_KEYS = ("backend", "model", "system", "user", "max_tokens", "temperature", "reasoning")


async def chatplay_page(request: Request):
    """Legacy URL — the Chat Playground now lives under /ui/playground?sub=chat."""
    q = dict(request.query_params)
    q["sub"] = "chat"
    return RedirectResponse(f"/ui/playground?{urlencode(q)}", status_code=307)


async def chatplay_send(request: Request):
    f = await _form(request)
    vals = {k: (f.get(k, "") or "") for k in _CHATPLAY_KEYS}
    model, user = vals["model"].strip(), vals["user"].strip()
    if not model or not user:
        result = "<h2>Response</h2><p class='bad'>model and message are required</p>"
        return HTMLResponse(_page("Chat Playground", _chatplay_body(vals, result), "playground",
                                  subnav=_subnav("playground", "chat")))
    messages = []
    if vals["system"].strip():
        messages.append({"role": "system", "content": vals["system"]})
    messages.append({"role": "user", "content": vals["user"]})
    params = {}
    if vals["max_tokens"].strip():
        try:
            params["max_tokens"] = int(vals["max_tokens"])
        except ValueError:
            pass
    if vals["temperature"].strip():
        try:
            params["temperature"] = float(vals["temperature"])
        except ValueError:
            pass
    backend = vals["backend"].strip()
    # A picked backend pins the request to it via the '<backend>/<model>' convention
    # (same as the API); empty = route across all backends via the scheduler.
    send_model = f"{backend}/{model}" if (backend and not model.startswith(backend + "/")) else model
    # A REAL API call through the gateway's own /v1 endpoint — dispatch, parking,
    # reasoning, stats and quotas all apply, exactly like any external client.
    body = {"model": send_model, "messages": messages, "stream": False, **params}
    if vals["reasoning"].strip() in ("on", "off"):     # auto → field omitted (API default)
        body["reasoning"] = vals["reasoning"].strip()
    try:
        r = await _self_api(request, "POST", "/v1/chat/completions", json=body)
        try:
            data = r.json()
        except Exception:
            data = {"raw": r.text[:4000]}
        result = _chat_result_html({
            "status": r.status_code,
            "backend": r.headers.get("x-gateway-backend", "—"),
            "model": (data.get("model") if isinstance(data, dict) else None) or send_model,
            "alias": send_model, "response": data,
            "reasoning": r.headers.get("x-reasoning-control"),
        })
    except httpx.HTTPError as e:
        result = f"<h2>Response</h2><p class='bad'>Error: {_esc(f'{type(e).__name__}: {e}')}</p>"
    return HTMLResponse(_page("Chat Playground", _chatplay_body(vals, result), "playground",
                              subnav=_subnav("playground", "chat")))


# ── Tab: Aliases (was Mapping) ────────────────────────────────────────────────────────────────

def _form_err(err: str) -> str:
    """The inline reason a create/save form was refused, right under its form bar."""
    return f"<p class='bad' role='alert'>{_esc(err)}</p>" if err else ""


def _register_form(vals: Optional[dict] = None, err: str = "") -> str:
    v = vals or {}
    backend_opts = [b["name"] for b in _gen_backends()] or [("", "(no generation backends)")]
    return ('<form action="/ui/mapping/register" method="post" data-guard enctype="multipart/form-data">'
            f'<div class="formbar"><h2>Register Workflow</h2>{_btn("Register", submit=True)}'
            f'{_btn("Cancel", "/ui/aliases?sub=media", "secondary")}</div>'
            + _form_err(err)
            + (("<p class='hint'>Pick the API JSON file again — a browser never pre-fills a "
                "file field.</p>") if err else "")
            + "<p class='hint'>The gateway <b>owns</b> the API JSON once registered — independent of "
            "later ComfyUI-GUI edits. You'll map fields after registering. For a <b>cloud</b> backend "
            "(meshy, tripo, arliai, nanogpt, venice, wiro, lulabs) no JSON is needed — the alias is created with that vendor's defaults and "
            "edited next.</p>"
            + _field("alias", _inp("alias", v.get("alias", ""), placeholder="flux"))
            + _field("backend", _select("backend", backend_opts, v.get("backend")))
            + _field("task", _task_select(v.get("task") or "text2img"))
            + _field("API JSON file", '<input type="file" name="workflow_file" accept=".json,application/json">')
            + _field("…or share path", _inp("workflow_path", v.get("workflow_path", ""),
                                            placeholder="/mnt/share/flux_api.json"))
            + "</form>")


def _mapping_list(cedit: str, iedit: str, sub: str = "chat") -> str:
    """The left column for ONE sub-tab: chat aliases (?cedit=) or media workflows
    (?edit=). They used to share a single scrolling list, which grew past the point
    where either was findable — the two are edited in completely different ways, so
    they get their own tab each."""
    if sub == "media":
        return _mapping_list_media(iedit)
    return _mapping_list_chat(cedit)


def _list_search(fk: str, placeholder: str) -> str:
    """The #sf input above a list table — its own stable filter key (data-fk, see
    _FILTER_JS), so the typed text survives the row clicks that change the query."""
    return (f'<input id="sf" class="box tfilter" data-fk="{_esc(fk)}" autocomplete="off" '
            f'oninput="sfRun()" placeholder="{_esc(placeholder)}" aria-label="{_esc(placeholder)}">')


def _mapping_list_chat(cedit: str) -> str:
    """Chat aliases (config + UI-managed, merged) as a table: alias | targets. No source
    column — aliases live in the console; only one that exists in config.yaml ALONE says
    so, by a small badge at its name (it has no Delete until an edit overrides it).
    No buttons — a click on the row opens the editor (?cedit=), which carries Delete;
    sortable by its head, searched by the input above it."""
    cfg, ui = _config_chat_aliases(), store.list_chat_aliases()
    trs = ""
    for name in sorted(set(cfg) | set(ui)):
        in_ui = name in ui
        val = ui.get(name) if in_ui else cfg.get(name)
        src = ("" if in_ui else
               _badge("config", "muted", "From config.yaml (read-only base; Edit creates a UI override)"))
        summ = _chat_summary(val)
        trs += (f'<tr class="brow{" sel" if name == cedit else ""}" data-k="calias-{_esc(name)}">'
                f'<td class="nm" title="{_esc(name)}"><a class="rowlink" '
                f'href="/ui/aliases?cedit={_q(name)}">{_esc(name)}</a>{src}</td>'
                f'<td class="ell muted opt" title="{_esc(summ)}">{_esc(summ)}</td></tr>')
    table = (_list_search("aliases-chat", "filter chat aliases…")
             + '<table class="btable ltable sortable filterable" data-sk="aliases-chat">'
               f'<tr><th>alias</th><th class="opt">targets</th></tr>{trs}</table>'
             if trs else "<p class='muted'>No chat aliases — + Chat alias.</p>")
    bar = ('<div class="bar"><h2>Chat aliases</h2>'
           f'<div style="display:flex;gap:8px">{_btn("+ Chat alias", "/ui/aliases?cnew=1")}</div></div>')
    return bar + table


def _mapping_list_media(iedit: str) -> str:
    """Generation aliases (image/video/audio/mesh) as a table: alias | task | backends |
    mapping (or a cloud alias's endpoint). No buttons — a click on the row opens the
    editor (?edit=), which carries Copy and Delete.

    The default order is by task, then alias: you come here to edit "one of the mesh
    flows", not "the 14th alias". Tasks follow _TASK_OPTIONS order (the pipeline's own
    order: image → video → mesh), anything unrecognised trails alphabetically so a
    typo'd task stays visible instead of silently vanishing. The task cell carries that
    position as data-sv, so a click on "task" gives back exactly this order (the group
    headers it replaces could not be sorted)."""
    by_task: dict[str, list] = {}
    for alias, cands in sorted(store.list_aliases().items()):
        by_task.setdefault((cands[0].get("task") or "").strip() or "—", []).append((alias, cands))

    order = [t for t in _TASK_OPTIONS if t in by_task]
    order += sorted(t for t in by_task if t not in _TASK_OPTIONS)

    trs, pos = "", 0
    for task in order:
        for alias, cands in by_task[task]:
            c = cands[0]
            k = adapters.cloud_kind(c)      # a cloud alias has an endpoint where a workflow has a mapping
            mapped = (f"{k} · {adapters.cloud_module(k).endpoint_of(c)}" if k
                      else ", ".join((c.get("mapping") or {}).keys()) or "auto")
            backends = ", ".join(x.get("backend", "") for x in cands)
            trs += (f'<tr class="brow{" sel" if alias == iedit else ""}" data-k="malias-{_esc(alias)}">'
                    f'<td class="nm" title="{_esc(alias)}"><a class="rowlink" '
                    f'href="/ui/aliases?edit={_q(alias)}">{_esc(alias)}</a></td>'
                    f'<td class="nw" data-sv="{pos}">{_esc(task)}</td>'
                    f'<td class="ell muted opt" title="{_esc(backends)}">{_esc(backends)}</td>'
                    f'<td class="ell muted opt" title="{_esc(mapped)}">{_esc(mapped)}</td></tr>')
            pos += 1
    table = (_list_search("aliases-media", "filter media aliases…")
             + '<table class="btable ltable sortable filterable" data-sk="aliases-media">'
               '<tr><th>alias</th><th>task</th><th class="opt">backends</th>'
               f'<th class="opt">mapping / endpoint</th></tr>{trs}</table>'
             if trs else "<p class='muted'>No workflows — + Workflow.</p>")
    bar = ('<div class="bar"><h2>Media workflows</h2>'
           f'<div style="display:flex;gap:8px">'
           f'{_btn("⬇ Export all", "/ui/mapping/export-all", "secondary", title="Download all cleaned workflows as a zip")}'
           f'{_btn("+ Workflow", "/ui/aliases?new=1")}</div></div>')
    return bar + table


async def mapping_page(request: Request):
    if not store.is_active():
        return _inactive()
    return await _mapping_view(request.query_params)


async def mapping_legacy(request: Request):
    """The tab was called Mapping until it absorbed the alias overviews — old bookmarks
    and links (`/ui/mapping?edit=…`) land on the same view, query intact."""
    q = request.url.query
    return RedirectResponse("/ui/aliases" + (f"?{q}" if q else ""), status_code=307)


async def _mapping_view(qp, detail: Optional[str] = None, err: str = "",
                        status: int = 200, cands_override: Optional[list] = None,
                        raw: Optional[dict] = None) -> HTMLResponse:
    """The Mapping tab for `qp`. A handler whose input was refused re-renders through
    here: `detail` replaces the right column (a create form with the typed values and
    the reason), `err` rides in the media editor's form bar — answered 400, never the
    old bare error page whose "← Back" link opened an EMPTY form."""
    cedit, iedit = qp.get("cedit", ""), qp.get("edit", "")
    # Which sub-tab: an explicit ?sub= wins, otherwise the edit target decides. That
    # keeps every existing action link working — they redirect to ?edit=/?cedit= and
    # land in the matching tab without carrying a sub of their own.
    sub = qp.get("sub", "")
    if sub not in ("chat", "media"):
        sub = "media" if (iedit or qp.get("new")) else "chat"
    list_html = _mapping_list(cedit, iedit, sub)

    def cols(*panels):
        return ('<div class="cols">'
                + "".join(f'<div class="col">{p}</div>' for p in panels) + "</div>")

    chat_names = set(_config_chat_aliases()) | set(store.list_chat_aliases())
    if detail is not None:
        body = cols(list_html, detail)
    elif cedit and cedit in chat_names:
        # chat editor (2 cols) + where the alias resolves right now, so an edit is
        # checked against the live routes without switching tabs
        body = cols(list_html, _chat_editor(cedit) + _chat_alias_routes(_routing_snapshot(), cedit))
    elif qp.get("cnew"):
        body = cols(list_html, _chat_new_form())
    elif iedit and (cands_override or store.get(iedit)):
        # image editor (3 cols); the post-Save confirmation rides in the form bar so
        # Save leaves the editor's scroll position untouched
        editor, available = await _alias_editor(iedit, saved=bool(qp.get("saved")),
                                                taken=qp.get("taken", ""), err=err,
                                                cands=cands_override, raw=raw)
        # wider editor (col 2), narrower Available fields (col 3) — see .cols.map3 CSS
        body = ('<div class="cols map3">'
                f'<div class="col">{list_html}</div>'
                f'<div class="col">{editor}</div>'
                f'<div class="col">{available}</div></div>')
    elif qp.get("new"):
        body = cols(list_html, _register_form())
    else:
        # Nothing picked: the right column is the LIVE overview that used to be its own
        # sub-tab under Input & Routing — the list edits, the overview shows the effect.
        if sub == "chat":
            detail = _routing_chat_body(_routing_snapshot())
        else:
            bmeta = {b["name"]: b for b in _gateway_info().get("backends", [])
                     if b.get("type") in adapters.GEN_TYPES}
            detail = _routing_gen_body(bmeta, (qp.get("backend") or "").strip() or None)
        body = cols(list_html, detail)
    # _FILTER_JS once, for the list's #sf (the right column renders no other)
    return HTMLResponse(_page("Aliases", body, "aliases", subnav=_subnav("aliases", sub),
                              scripts=_FILTER_JS),
                        status_code=status)


# Registering a catalog-cloud alias: audio tasks → the catalog endpoint they name.
_AUDIO_TASK_ENDPOINTS = {"tts": "speech", "music": "music", "text2audio": "music",
                         "audio2audio": "voice-changer", "audio2text": "transcription",
                         "stt": "transcription"}


async def register_post(request: Request):
    f = await _multipart(request)
    alias = str(f.get("alias", "")).strip()
    backend = str(f.get("backend", "")).strip()
    picked_task = str(f.get("task", "")).strip()      # "" = field absent (API caller)
    task = picked_task or "text2img"
    upload = f.get("workflow_file")
    path = str(f.get("workflow_path", "")).strip()

    async def err(msg):
        vals = {"alias": alias, "backend": backend, "task": picked_task, "workflow_path": path}
        return await _mapping_view({"sub": "media", "new": "1"}, status=400,
                                   detail=_register_form(vals, msg))
    if not alias or not backend:
        return await err("alias and backend are required")
    if store.get(alias):
        # Registering used to REPLACE an existing alias wholesale — its mapping, pins,
        # extra backends gone, without a word.
        return await err(f"alias '{alias}' already exists — pick another name, or edit "
                         "it and use Update workflow to replace its JSON")
    # A cloud alias (Meshy, Tripo) has no workflow at all: its request fields are the
    # fixed label table in the kind's module, its per-backend half is a set of admin
    # options. Registering creates the default candidate; everything else is edited in
    # the alias editor. The KIND comes from the picked backend, and a name is unique only
    # per type (a ComfyUI and a Meshy backend may both be called "gpu") — so match on
    # (name, type) instead of trusting whichever same-named backend comes first.
    bt = next((b.get("type") for b in _gen_backends()
               if b["name"] == backend and b.get("type") in adapters.CLOUD_TYPES), None)
    if bt:
        mod = adapters.cloud_module(bt)
        cand = mod.default_candidate(backend)
        if getattr(mod, "task_for", None):
            # The picked task names the catalog endpoint. One the vendor lacks (a mesh on
            # Venice, audio on NanoGPT) is a refused form, not a 500 — and an audio task
            # used to fall through to `images` and silently become an image alias.
            endpoint = ("video" if "vid" in task else "3d" if "mesh" in task else
                        _AUDIO_TASK_ENDPOINTS.get(task, "images"))
            if endpoint not in mod.ENDPOINTS:
                return await err(f"{mod.VENDOR} has no {task} endpoint — pick one of its tasks")
            try:
                cand["task"] = mod.task_for(endpoint, task)
            except mod.INPUT_ERROR as e:
                return await err(str(e))
            cand[mod.KIND]["endpoint"] = endpoint
        # Mesh vendors keep img2mesh when the form's text2img default was untouched.
        # ArliAI retains its fixed text2img task and checkpoint contract.
        elif bt != "arliai" and picked_task and picked_task != "text2img":
            cand["task"] = picked_task
        store.upsert(alias, [cand])
        logger.info(f"ui: registered '{alias}' -> {backend} ({bt}, no workflow)")
        return RedirectResponse(f"/ui/aliases?edit={_q(alias)}", status_code=303)
    try:
        if isinstance(upload, (bytes, bytearray)) and upload.strip():
            wf = json.loads(upload.decode("utf-8"))
        elif path:
            with open(path) as fh:
                wf = json.load(fh)
        else:
            return await err("upload an API JSON file or give a share path")
    except Exception as e:
        return await err(f"invalid workflow JSON: {e}")
    if not isinstance(wf, dict):
        return await err("workflow JSON must be an object of nodes (API format)")
    oi = await _object_info(backend, wf)
    cand = {"backend": backend, "task": task, "workflow_json": wf,
            "mapping": adapters.suggest_mapping(wf), "fixed": _detect_model_bindings(wf, oi)}
    # Pre-fill the delivery node when the workflow declares its main export by title
    # (`Output` / `output_final`) — same node the auto mode would pick, but visible
    # and editable here, and a run producing nothing then fails clearly. Note the
    # mesh export classes report nothing themselves; final_output_node redirects to
    # the Preview3D node that consumes them.
    if (out_node := adapters.final_output_node(wf)):
        cand["output_node"] = out_node
    store.upsert(alias, [cand])
    logger.info(f"ui: registered '{alias}' → {backend} ({len(wf)} nodes, {len(cand['fixed'])} model slots)")
    return RedirectResponse(f"/ui/aliases?edit={_q(alias)}", status_code=303)


def _read_workflow_upload(f: dict):
    """The new API JSON of an Update workflow form (file upload, else share path) →
    (workflow, None) or (None, reason). Shared by the diff preview and the update, so
    the dialog refuses exactly what the update would."""
    upload = f.get("workflow_file")
    path = str(f.get("workflow_path", "")).strip()
    try:
        if isinstance(upload, (bytes, bytearray)) and upload.strip():
            wf = json.loads(upload.decode("utf-8"))
        elif path:
            with open(path) as fh:
                wf = json.load(fh)
        else:
            return None, "upload an API JSON file or give a share path"
    except Exception as e:
        return None, f"invalid workflow JSON: {e}"
    if not isinstance(wf, dict):
        return None, "workflow JSON must be an object of nodes (API format)"
    return wf, None


def _nid_key(nid):
    """Node ids in numeric order ("2" < "10"; subgraph ids like "12:3" by part)."""
    return [(0, int(p), "") if p.isdigit() else (1, 0, p) for p in str(nid).split(":")]


def _wf_val(v) -> str:
    """An input value as the diff shows it: a link `["5", 0]` → `5:0`, else JSON."""
    if isinstance(v, list) and len(v) == 2 and isinstance(v[0], str) and isinstance(v[1], int):
        return f"{v[0]}:{v[1]}"
    return v if isinstance(v, str) and v else json.dumps(v, ensure_ascii=False)   # "" stays visible


def _is_link(v) -> bool:
    return isinstance(v, list) and len(v) == 2 and isinstance(v[0], str) and isinstance(v[1], int)


def _workflow_diff(old: dict, new: dict, mapping: dict, fixed: list, bypass: list) -> dict:
    """Node-level diff of two ComfyUI API workflows, for the Update workflow dialog.
    Pure. `added`/`removed`/`changed` per node (class, title, each input: a widget value,
    a link, or an input that appeared/vanished); `stale` names every request field, pin
    and bypass entry that would point at a node or input the new workflow lacks."""
    def node(wf, nid):
        n = wf.get(nid)
        return n if isinstance(n, dict) else {}

    def head(wf, nid):
        n = node(wf, nid)
        return {"id": nid, "class": str(n.get("class_type", "")),
                "title": str((n.get("_meta") or {}).get("title", "") or "")}

    # who points at which node — a removed node names what goes stale with it
    users: dict = {}
    for p, m in (mapping or {}).items():
        if m and m.get("node") is not None:
            users.setdefault(str(m["node"]), []).append(f"request field {p}")
    for b in fixed or []:
        if b and b.get("node") is not None:
            users.setdefault(str(b["node"]), []).append(f"pinned {b.get('field', '')}")
    for n in bypass or []:
        users.setdefault(str(n), []).append("bypass")

    added = [head(new, n) for n in sorted(set(new) - set(old), key=_nid_key)]
    removed = [dict(head(old, n), used_by=list(dict.fromkeys(users.get(n, []))))
               for n in sorted(set(old) - set(new), key=_nid_key)]
    changed = []
    for nid in sorted(set(old) & set(new), key=_nid_key):
        a, b = node(old, nid), node(new, nid)
        ai, bi = a.get("inputs") or {}, b.get("inputs") or {}
        fields = []
        for k in sorted(set(ai) | set(bi)):
            if k not in bi:
                fields.append({"field": k, "kind": "removed", "old": _wf_val(ai[k]), "new": ""})
            elif k not in ai:
                fields.append({"field": k, "kind": "added", "old": "", "new": _wf_val(bi[k])})
            elif ai[k] != bi[k]:
                kind = "link" if _is_link(ai[k]) or _is_link(bi[k]) else "value"
                fields.append({"field": k, "kind": kind, "old": _wf_val(ai[k]), "new": _wf_val(bi[k])})
        h, ho = head(new, nid), head(old, nid)
        if fields or h["class"] != ho["class"] or h["title"] != ho["title"]:
            if h["class"] != ho["class"]:
                h["class_from"] = ho["class"]
            if h["title"] != ho["title"]:
                h["title_from"] = ho["title"]
            changed.append(dict(h, fields=fields))

    stale = []

    def check(who, nid, fld):
        nid = str(nid)
        if nid not in new:
            stale.append(f"{who} → node {nid} (removed)")
        elif fld and fld in (node(old, nid).get("inputs") or {}) \
                and fld not in (node(new, nid).get("inputs") or {}):
            stale.append(f"{who} → {nid}.{fld} (input removed)")
    for p, m in (mapping or {}).items():
        if m and m.get("node") is not None:
            check(f"request field {p}", m["node"], m.get("field"))
    for b in fixed or []:
        if b and b.get("node") is not None:
            check("pinned value", b["node"], b.get("field"))
    for n in bypass or []:
        check("bypass", n, None)
    stale = list(dict.fromkeys(stale))                  # a pin repeats once per backend
    return {"added": added, "removed": removed, "changed": changed, "stale": stale,
            "same": not (added or removed or changed)}


_DIFF_CELL = 90


def _diff_cell(v: str, cls: str = "") -> str:
    short = v if len(v) <= _DIFF_CELL else v[:_DIFF_CELL - 1] + "…"
    tip = f' title="{_esc(v)}"' if short != v else ""
    return f'<td class="wfd-v {cls}"{tip}>{_esc(short)}</td>'


def _workflow_diff_html(d: dict) -> str:
    """The Update workflow dialog's body for a `_workflow_diff` result."""
    if d["same"] and not d["stale"]:
        return "<p class='muted'>No differences — the new workflow is identical to the stored one.</p>"

    def name(n):
        t = f" · {_esc(n['title'])}" if n.get("title") else ""
        return f"<b>{_esc(n['id'])}</b> {_esc(n['class'])}{t}"
    out = [f"<p class='wfd-sum'><span class='ok'>+{len(d['added'])} added</span> · "
           f"<span class='bad'>−{len(d['removed'])} removed</span> · "
           f"<span class='warn'>{len(d['changed'])} changed</span> node(s)</p>"]
    if d["stale"]:
        out.append("<div class='wfd-stale'><b>These bindings would go stale:</b><ul>"
                   + "".join(f"<li>{_esc(s)}</li>" for s in d["stale"]) + "</ul></div>")
    if d["removed"]:
        out.append("<h3>Removed nodes</h3><ul class='wfd-list'>" + "".join(
            f"<li class='bad'>{name(n)}"
            + (f" <span class='badge bad'>used by {_esc(', '.join(n['used_by']))}</span>"
               if n["used_by"] else "") + "</li>" for n in d["removed"]) + "</ul>")
    if d["added"]:
        out.append("<h3>Added nodes</h3><ul class='wfd-list'>"
                   + "".join(f"<li class='ok'>{name(n)}</li>" for n in d["added"]) + "</ul>")
    if d["changed"]:
        out.append("<h3>Changed nodes</h3>")
        for n in d["changed"]:
            notes = []
            if "class_from" in n:
                notes.append(f"class {_esc(n['class_from'])} → {_esc(n['class'])}")
            if "title_from" in n:
                notes.append(f"title “{_esc(n['title_from'])}” → “{_esc(n['title'])}”")
            out.append(f"<div class='wfd-node'>{name(n)}"
                       + (f" <span class='muted'>({'; '.join(notes)})</span>" if notes else "")
                       + "</div>")
            if n["fields"]:
                rows = "".join(
                    f"<tr><td class='wfd-f'>{_esc(r['field'])}"
                    + ("" if r["kind"] in ("value",) else f" <span class='muted'>{r['kind']}</span>")
                    + "</td>" + _diff_cell(r["old"], "bad") + "<td class='muted'>→</td>"
                    + _diff_cell(r["new"], "ok") + "</tr>" for r in n["fields"])
                out.append(f"<table class='wfd-t'>{rows}</table>")
    return "".join(out)


async def workflow_diff(request: Request):
    """The Update workflow dialog's preview: the new API JSON against the stored one.
    Writes nothing. The editor's unsaved bindings are applied to a COPY first, so
    "would go stale" judges the request fields as they were typed."""
    f = await _multipart(request)
    alias = str(f.get("alias", "")).strip()
    cands = store.get(alias)
    if not cands:
        return HTMLResponse(f"<p class='bad'>alias '{_esc(alias)}' not found</p>", status_code=404)
    cands = json.loads(json.dumps(cands))              # a copy: the preview never writes
    if "new_alias" in f:
        _apply_update_form(cands, f)
    wf, why = _read_workflow_upload(f)
    if why:
        return HTMLResponse(f"<p class='bad'>{_esc(why)}</p>", status_code=400)
    old = cands[0].get("workflow_json") or {}
    bypass = sorted({str(n) for c in cands for n in (c.get("bypass") or [])})
    fixed = [b for c in cands for b in (c.get("fixed") or [])]
    d = await asyncio.to_thread(_workflow_diff, old, wf, cands[0].get("mapping") or {}, fixed, bypass)
    return HTMLResponse(_workflow_diff_html(d))


async def update_workflow(request: Request):
    """Replace an existing alias's workflow_json, **keeping** mapping + fixed +
    backends/retries. Lets the user re-export a tweaked ComfyUI workflow without
    redoing the mapping — only bindings whose node id changed need re-pointing."""
    f = await _multipart(request)
    alias = str(f.get("alias", "")).strip()
    cands = store.get(alias)
    if not cands:
        return await _mapping_view({"sub": "media"}, status=404, detail=(
            f"<h2>Update workflow</h2><p class='bad'>alias '{_esc(alias)}' not found</p>"))
    # The button sits in the alias editor and submits the WHOLE editor form: its edits
    # (labels, pins, bypass, …) are applied first, exactly as Save would, so replacing
    # the workflow never throws away what was typed above it — and a refused file keeps
    # them too: they are saved, and the editor comes back with the reason.
    taken = ""
    if "new_alias" in f:
        guide_err = store.guide_length_error(str(f.get("guide", "") or ""),
                                             str(f.get("prompt_template", "") or ""))
        if guide_err:
            preview = json.loads(json.dumps(cands))
            _apply_update_form(preview, f)
            return await _mapping_view({"edit": alias}, err=guide_err, status=400,
                                       cands_override=preview, raw=f)
        _apply_update_form(cands, f)
        alias, taken = _rename_gen_alias(alias, f)

    wf, why = _read_workflow_upload(f)
    if why:
        store.upsert(alias, cands)
        return await _mapping_view({"edit": alias, "taken": taken}, err=why, status=400)
    base_mapping = cands[0].get("mapping") or {}
    for c in cands:
        c["workflow_json"] = wf                          # workflow + mapping are backend-independent →
        c["mapping"] = base_mapping                      # keep synced; `fixed` stays per-backend
    # Pull the node TITLE into the display label (input name) for image-loader slots
    # whose label is still empty — so a re-exported workflow that (re)titles its
    # LoadImage nodes updates their field names. A hand-set label is left untouched.
    for m in base_mapping.values():
        if m and not (m.get("label") or "").strip() and adapters.is_image_field(wf, m.get("node")):
            title = ((wf.get(m.get("node"), {}) or {}).get("_meta") or {}).get("title", "").strip()
            if title:
                m["label"] = title
    store.upsert(alias, cands)
    mapping = base_mapping
    stale = [p for p, m in mapping.items() if (m or {}).get("node") not in wf]
    stale_byp = sorted({str(n) for c in cands for n in (c.get("bypass") or []) if str(n) not in wf})
    logger.info(f"ui: workflow updated for '{alias}' ({len(wf)} nodes); {len(stale)} stale binding(s): {stale}"
                + (f"; {len(stale_byp)} stale bypass node(s): {stale_byp}" if stale_byp else ""))
    return RedirectResponse(_saved_url(alias, taken), status_code=303)


# Update workflow asks first: the button's click is held, the whole editor form goes to
# /ui/mapping/workflow-diff (writes nothing) and the dialog shows what the new API JSON
# changes — nodes added/removed/changed and the bindings that would go stale. "Replace
# workflow" then clicks the SAME button again with the hold lifted, so the update path
# (and the editor edits it saves) stays exactly as before. A refused file disables the
# replace (the update would refuse it too); a failed preview still lets you replace, but
# says that no diff could be made. Without <dialog> support: a plain confirm().
_WFDIFF_DIALOG = (
    '<dialog id="gw-wfdiff" class="wfd"><h2 style="margin-top:0">Replace workflow?</h2>'
    '<div class="wfd-body"></div>'
    '<div class="wfd-bar"><button type="button" class="btn" data-wfd-ok>Replace workflow</button>'
    '<button type="button" class="btn secondary" data-wfd-cancel>Cancel</button></div></dialog>'
    "<style>.wfd{background:var(--panel);color:var(--text);border:1px solid var(--line-2);"
    "border-radius:10px;padding:18px 20px;width:min(960px,92vw);max-height:84vh;box-sizing:border-box}"
    ".wfd[open]{display:flex;flex-direction:column}"
    ".wfd::backdrop{background:rgba(0,0,0,.6)}"
    ".wfd-body{overflow:auto;flex:1 1 auto;min-height:60px}"
    ".wfd-body h3{font-size:13px;margin:14px 0 6px}"
    ".wfd-bar{display:flex;gap:8px;justify-content:flex-end;padding-top:12px;border-top:1px solid var(--line);margin-top:12px}"
    ".wfd-list{margin:0;padding-left:20px}.wfd-node{margin:10px 0 4px}"
    ".wfd-t{width:100%;table-layout:fixed;margin:0 0 6px}.wfd-t td{padding:2px 6px;vertical-align:top}"
    ".wfd-f{width:22%;word-break:break-all}.wfd-t td.muted{width:20px}"
    ".wfd-v{font-family:ui-monospace,monospace;font-size:12px;word-break:break-all}"
    ".wfd-stale{border:1px solid var(--bad);border-radius:8px;padding:8px 12px;margin:8px 0}"
    ".wfd-stale ul{margin:4px 0 0;padding-left:20px}</style>"
    "<script>(function(){var d=document.getElementById('gw-wfdiff');if(!d)return;"
    "var body=d.querySelector('.wfd-body'),ok=d.querySelector('[data-wfd-ok]'),btn=null,seq=0;"
    "function go(){var b=btn;d.close();if(!b)return;b.setAttribute('data-wfd-pass','1');b.click();}"
    "ok.addEventListener('click',go);"
    "d.querySelector('[data-wfd-cancel]').addEventListener('click',function(){btn=null;d.close();});"
    "document.addEventListener('click',function(e){"
    "var b=e.target&&e.target.closest?e.target.closest('[data-wfdiff]'):null;if(!b||!b.form)return;"
    "if(b.getAttribute('data-wfd-pass')){b.removeAttribute('data-wfd-pass');return;}"
    "e.preventDefault();e.stopPropagation();"
    "if(!d.showModal||!window.fetch||!window.FormData){"
    "if(window.confirm('Replace the stored workflow with the new API JSON?')){"
    "b.setAttribute('data-wfd-pass','1');b.click();}return;}"
    "btn=b;var n=++seq;body.innerHTML='<p class=\"muted\">Comparing with the stored workflow…</p>';"
    "ok.disabled=true;d.showModal();"
    "fetch('/ui/mapping/workflow-diff',{method:'POST',body:new FormData(b.form),credentials:'same-origin'})"
    ".then(function(r){return r.text().then(function(t){if(n!==seq)return;"
    "body.innerHTML=t;ok.disabled=!r.ok;});})"
    "['catch'](function(){if(n!==seq)return;body.innerHTML='<p class=\"warn\">Could not compute the diff "
    "(network error). Replace anyway?</p>';ok.disabled=false;});"
    "},true);})();</script>")


def _reorder_js() -> str:
    """Vanilla drag-to-reorder for the request-fields rows. On drop, if the order
    changed, the editor form is SAVED: `update` builds the mapping in the order the
    rows' fields arrive, so the DOM order is the stored order — and the same order then
    drives the Playground. It used to navigate to a GET action instead, which threw
    away every unsaved edit in the form."""
    return ("<script>(function(){"
            "var tb=document.getElementById('reqfields');if(!tb)return;"
            "function ord(){return [].map.call(tb.querySelectorAll('tr[data-p]'),"
            "function(r){return r.getAttribute('data-p')});}"
            "var start=ord().join('\\u0001'),drag=null;"
            "tb.querySelectorAll('tr[draggable]').forEach(function(tr){"
            "tr.addEventListener('dragstart',function(){drag=tr;tr.classList.add('dragging');});"
            "tr.addEventListener('dragend',function(){tr.classList.remove('dragging');});"
            "tr.addEventListener('dragover',function(e){e.preventDefault();"
            "if(!drag||drag===tr)return;var b=tr.getBoundingClientRect();"
            "tb.insertBefore(drag,(e.clientY-b.top)/b.height>0.5?tr.nextSibling:tr);});"
            "tr.addEventListener('drop',function(e){e.preventDefault();"
            "if(ord().join('\\u0001')===start)return;"
            "var f=tb.closest('form');if(f.requestSubmit)f.requestSubmit();"
            "else{if(window.gwClean)gwClean(f);f.submit();}});"
            "});"
            # Keyboard alternative to dragging: ↑/↓ move the row and fire the SAME drop
            # handler, so persisting stays one code path whatever it becomes. The moved
            # button gets focus back after the save's reload.
            "function row(n){while(n&&n.tagName!=='TR')n=n.parentNode;return n;}"
            "tb.addEventListener('click',function(e){var b=e.target;"
            "if(!b||!b.getAttribute||!b.getAttribute('data-mv'))return;e.preventDefault();"
            "var tr=row(b),up=b.getAttribute('data-mv')==='-1',s=tr;"
            "do{s=up?s.previousElementSibling:s.nextElementSibling;}while(s&&!s.hasAttribute('data-p'));"
            "if(!tr||!s)return;tb.insertBefore(tr,up?s:s.nextSibling);"
            "try{sessionStorage.setItem('gw:mv',tr.getAttribute('data-p')+'\\u0001'+b.getAttribute('data-mv'));}catch(x){}"
            "tr.dispatchEvent(new Event('drop',{cancelable:true}));});"
            "try{var f=sessionStorage.getItem('gw:mv');if(f){sessionStorage.removeItem('gw:mv');"
            "f=f.split('\\u0001');[].forEach.call(tb.querySelectorAll('tr[data-p]'),function(r){"
            "if(r.getAttribute('data-p')===f[0]){var k=r.querySelector('[data-mv=\"'+f[1]+'\"]');"
            "if(k)k.focus();}});}}catch(x){}"
            "})();</script>")


def _same_kind(cands: list, backend_name: str) -> bool:
    """An alias is homogeneous: candidates of ONE kind only — ComfyUI, or one cloud kind
    (the editor, schema and playground read the FIRST candidate as the alias's shape).

    Backends are keyed (name, type), so a bare-name lookup could answer about the
    same-named backend of the OTHER kind — match on the wanted kind directly."""
    want = adapters.cand_kind(cands[0]) if cands else "comfyui"
    return any(x["name"] == backend_name and adapters.backend_kind(x) == want
               for x in _gen_backends())


def _vram_gb(mib: float) -> str:
    return f"{mib / 1024.0:.1f} GB"


def _backend_total_mib(name: str) -> Optional[float]:
    bt = _backend_vram_total(name)
    if isinstance(bt, (int, float)) and not isinstance(bt, bool) and bt > 0:
        return bt / 1048576.0
    return None


def _backends_section(alias: str, cands: list) -> str:
    """Allowed backends for an alias — a flat list (no primary/fallback). A job takes
    the fastest free unpaid one of them; on error the job runner moves to the next.
    Add/remove only; adding copies the existing workflow + mapping onto that backend."""
    vram = not (cands and adapters.cloud_kind(cands[0]))
    by_backend = {}
    if vram and jobs.is_active():
        try:
            by_backend = jobs.profile_records_by_backend(alias)
        except Exception as e:
            logger.warning(f"ui: profile_records_by_backend({alias!r}) failed: {e}")
    used = [c.get("backend") for c in cands]
    rows = ""
    for bn in used:
        rm = (_btn("✕", f"/ui/mapping/cand-del?alias={_q(alias)}&backend={_q(bn)}",
                   "danger", sm=True, icon=True, title="Remove this backend")
              if len(used) > 1 else "<span class='muted' title='an alias needs ≥1 backend'>—</span>")
        vram_cells = ""
        if vram:
            s = nodeprofile.vram_summary(by_backend.get(bn) or [])
            bt_mib = _backend_total_mib(str(bn or ""))
            total_mib = bt_mib if bt_mib is not None else (float(s["total"]) if s and s.get("total") else None)
            tot_txt = _vram_gb(total_mib) if total_mib is not None else "—"
            if s:
                use_proc = s["proc_avg"] is not None
                avg_mib = s["proc_avg"] if use_proc else s["dev_avg"]
                max_mib = s["proc_max"] if use_proc else s["dev_max"]
                dev_sfx = "" if use_proc else " (device)"
                dev_ttl = "" if use_proc else ' title="whole device incl. other processes"'
                avg_style = ""
                if avg_mib is not None and total_mib and total_mib > 0:
                    ratio = avg_mib / total_mib
                    if ratio > 1.0:
                        avg_style = ' style="color:#f87171"'
                    elif ratio > 0.9:
                        avg_style = ' style="color:#fbbf24"'
                vram_cells = (f"<td{avg_style}{dev_ttl}>{_vram_gb(avg_mib)}{dev_sfx}</td>"
                              f"<td{dev_ttl}>{_vram_gb(max_mib)}{dev_sfx}</td>"
                              f"<td>{s['runs']}</td><td>{tot_txt}</td>")
            else:
                vram_cells = f"<td>—</td><td>—</td><td>0</td><td>{tot_txt}</td>"
        rows += f"<tr><td>{_esc(bn)}</td>{vram_cells}<td class='acts'>{rm}</td></tr>"

    tbl_hint = ""
    measured = ""
    if vram:
        tbl_hint = "<p class='hint'>VRAM = peak per run held by ComfyUI's torch, mean of the last 10 runs.</p>"
        all_s = nodeprofile.vram_summary([r for recs in by_backend.values() for r in recs])
        if all_s:
            use_proc = all_s["proc_avg"] is not None
            avg_mib = all_s["proc_avg"] if use_proc else all_s["dev_avg"]
            max_mib = all_s["proc_max"] if use_proc else all_s["dev_max"]
            if use_proc:
                measured = (f"<p class='hint'>Measured for this alias: Ø {_vram_gb(avg_mib)} "
                            f"(max {_vram_gb(max_mib)}, {all_s['runs']} runs) — ComfyUI process VRAM</p>")
            else:
                measured = (f'<p class=\'hint\' title="whole device incl. other processes">'
                            f"Measured for this alias: Ø {_vram_gb(avg_mib)} "
                            f"(max {_vram_gb(max_mib)}, {all_s['runs']} runs) (device)</p>")
    add_opts = [b["name"] for b in _gen_backends()
                if b["name"] not in used and _same_kind(cands, b["name"])]
    add_sel = ""
    if add_opts:
        def _opt(o: str) -> str:
            om = _backend_total_mib(o) if vram else None
            if om is not None:
                return f'<option value="{_esc(o)}">{_esc(o)} — {_vram_gb(om)} VRAM</option>'
            return f"<option>{_esc(o)}</option>"
        opts = "".join(_opt(o) for o in add_opts)
        add_sel = _add_select(f"/ui/mapping/cand-add?alias={_q(alias)}&backend=",
                              f'<option value="">+ Add backend…</option>{opts}')
    vram_th = "<th>Ø VRAM</th><th>max</th><th>runs</th><th>backend VRAM</th>" if vram else ""
    return (f"<table class='pins{' vram' if vram else ''}'><tr><th>allowed backend</th>{vram_th}<th></th></tr>{rows}</table>"
            f"{tbl_hint}{measured}{add_sel}")


_PIN_CSS_JS = ("<style>.ptabs{display:flex;gap:4px;margin:10px 0 0;flex-wrap:wrap}"
               ".ptab{padding:6px 14px;background:#0c0e12;border:1px solid #242a33;border-bottom:none;"
               "border-radius:8px 8px 0 0;color:#8b97a4;cursor:pointer;font:inherit}"
               ".ptab.on{color:#dce4ec;background:#11151b;border-color:#3b82f6}"
               ".ppanel{border:1px solid #242a33;border-radius:0 8px 8px 8px;padding:10px 12px}"
               ".ovrow{margin:9px 0}.ovrow label{display:block;font-size:12px;color:#8b97a4;margin-bottom:3px}"
               ".ovrow input,.ovrow select{width:100%;max-width:560px;box-sizing:border-box}"
               ".ovrow input.rnd{width:auto}label.rnd{white-space:nowrap}"
               ".ovrow.inherited{opacity:.5}.ovrow.inherited:focus-within{opacity:1}"
               ".ovact{float:right}.ovtag{font-size:10px;padding:1px 6px;border-radius:6px;margin-left:6px}"
               ".ovtag.inh{background:#1a1f27;color:#7e8b99}.ovtag.set{background:#15301f;color:#7fd6a0}"
               ".ntitle{color:#cbd4de;font-style:italic}</style>"
               "<script>function pinTab(b,p){var f=b.closest('form');"
               "f.querySelectorAll('.ptab').forEach(function(x){x.classList.toggle('on',x===b);});"
               "f.querySelectorAll('.ppanel').forEach(function(x){x.style.display="
               "x.getAttribute('data-pt')===p?'':'none';});}"
               # "default" on an extra tab: copy the primary's live value (unsaved edits
               # included). A select lacking it (model not listed on THIS backend) gets
               # the option added — setting .value to a missing option would blank it.
               "function pinDef(b){var f=b.closest('form'),"
               "s=f.elements.namedItem(b.getAttribute('data-src')),"
               "d=f.elements.namedItem(b.getAttribute('data-dst'));if(!s||!d)return;var v=s.value;"
               "if(d.tagName==='SELECT'){var ok=false;for(var i=0;i<d.options.length;i++)"
               "{if(d.options[i].value===v){ok=true;break;}}"
               "if(!ok){var o=document.createElement('option');o.value=v;o.textContent=v;d.appendChild(o);}}"
               "d.value=v;d.dispatchEvent(new Event('change',{bubbles:true}));"
               "var r=b.closest('.ovrow');r.classList.add('inherited');"
               "var t=r.querySelector('.ovtag');if(t){t.className='ovtag inh';t.textContent='inherited';}}"
               "</script>")


def _map_del_btn(alias: str, qs: str) -> str:
    return _btn("✕", f"/ui/mapping/field-del?alias={_q(alias)}&{qs}", "danger", sm=True,
                icon=True, title="Remove")


def _req_fields_rows(alias: str, wf: dict, mapping: dict, oi: dict) -> str:
    """Request fields: one row PER MAPPED param (dynamic — promoted from the
    Available fields list via →; NOT a fixed list). Rendered in mapping order (NOT
    sorted) so drag-to-reorder sticks; that order drives the Playground. node/field
    stay editable, the `=` column EDITS the workflow default (the value a request
    without this field runs with), ∅ clears it, ✕ removes the param."""
    rows = ""
    for p in mapping:
        m = mapping.get(p) or {}
        node, fld = m.get("node", ""), m.get("field", "")
        is_img = adapters.is_image_field(wf, node)
        cur = (wf.get(node, {}).get("inputs") or {}).get(fld)
        if is_img:
            mode = adapters.slot_empty_mode(m)
            eopts = [("placeholder", "8×8 if empty"), ("required", "required"),
                     ("disable", "disable branch if empty")]
            esel = "".join(f'<option value="{v}"{" selected" if v == mode else ""}>{l}</option>'
                           for v, l in eopts)
            cur_cell = ('image upload <select name="empty__' + _esc(p) + '" style="width:auto" '
                        'title="what to do when the request sends no image for this slot: '
                        '8×8 black placeholder · required (error if missing) · disable the loader '
                        'node AND the dead branch behind it — every node that requires that '
                        'input dies with it, a node whose socket is optional keeps running '
                        'without the image (no depth to configure, it follows the workflow)">'
                        + esel + '</select>'
                        # extra ids for the disable mode: nodes the dead-branch cascade does NOT
                        # reach (optional socket, main path) but that are pointless without the
                        # image — bypassed mode-4, so the path behind them stays connected
                        + ' <input type="text" style="width:9em" name="bypass__' + _esc(p) + '" '
                        'value="' + _esc(", ".join(str(x) for x in (m.get("on_empty_bypass") or [])))
                        + '" placeholder="also bypass: 58,61" '
                        'title="only for &quot;disable branch if empty&quot;: node ids that are '
                        'additionally BYPASSED (ComfyUI mode 4 — consumers reconnect to the '
                        'node\'s same-typed input) when this slot gets no image. For nodes the '
                        'dead-branch cascade cannot take because their image socket is optional, '
                        'but which do nothing useful without it. Comma separated.">')
            cur_cell += _mask_role_cells(p, m, wf, mapping)
        elif isinstance(cur, list):
            cur_cell = "(linked)"                        # wired to another node — not editable
        elif node and fld and node in wf:
            cur_cell = _value_control("default__" + p, node, fld, None, wf, oi)
            if _is_int_field(wf, node, fld):
                cur_cell += _dice_box("random__" + p, bool(m.get("random")),
                                      "a request without this field gets a fresh random "
                                      "value (0..2³¹-1) instead of this default")
        else:
            cur_cell = ""                                # stale/incomplete binding — nothing to edit
        if not is_img and (adapters.is_file_param(p, m) or m.get("client_path")):
            # main._client_param_refusal: a backend path in this FILE field is admin-only
            # unless the entry opts in. Rendered for every file row (and any row that
            # already carries the flag), so the Save below can read "absent" as "off".
            cur_cell += (' <label style="white-space:nowrap" title="Let every API key name a '
                         'path on the backend box in this field (params). Off: only an admin '
                         'key may; everyone else sends the file itself under files.">'
                         f'<input type="checkbox" name="clientpath__{_esc(p)}"'
                         + (" checked" if m.get("client_path") else "")
                         + '> client may send a backend path</label>'
                         # main._missing_required_file: a request without this file → 400
                         ' <label style="white-space:nowrap" title="Refuse a request that '
                         'sends no file (and no backend path) for this field with 400, '
                         'instead of running the workflow on its default.">'
                         f'<input type="checkbox" name="required__{_esc(p)}"'
                         + (" checked" if m.get("required") else "")
                         + '> required</label>')
        tag = " <span class='tag'>image</span>" if is_img else ""
        if node and node not in wf:                      # node vanished after a workflow update
            tag += " <span class='badge bad' title='this node no longer exists in the workflow'>stale</span>"
        actions = ((_btn("∅", f"/ui/mapping/field-clear?alias={_q(alias)}&param={_q(p)}",
                         "secondary", sm=True, icon=True, title="Clear the workflow default")
                    if not is_img else "")
                   + _map_del_btn(alias, "param=" + _q(p)))
        rows += (f'<tr draggable="true" data-p="{_esc(p)}">'
                 f"<td><span class='grip' title='Drag to reorder'>⠿</span>"
                 f'<button type="button" class="mv" data-mv="-1" title="Move up" '
                 f'aria-label="Move {_esc(p)} up">↑</button><button type="button" class="mv" '
                 f'data-mv="1" title="Move down" aria-label="Move {_esc(p)} down">↓</button>'
                 f" {_esc(p)}{tag}</td>"
                 f"<td>{_inp('label__' + p, m.get('label', ''), placeholder=p)}</td>"
                 f"<td>{_inp('node__' + p, node)}</td>"
                 f"<td>{_inp('field__' + p, fld)}</td>"
                 f"<td class='muted'>{cur_cell}</td>"
                 f"<td class='acts'>{actions}</td></tr>")
    return rows or ("<tr><td colspan=6 class='muted'>none yet — promote a field "
                    "from Available fields below (→)</td></tr>")


def _mask_role_cells(p: str, m: dict, wf: dict, mapping: dict) -> str:
    """Image-row role: a plain image, or the MASK of another image slot (white = change).
    The playground's brush and the schema's `role: mask` follow this; a LoadImageMask
    loader is never a mask by itself (adapters._comfy_mask_target)."""
    is_mask = (m or {}).get("role") == "mask"
    role = ('<select name="role__' + _esc(p) + '" style="width:auto" title="image = an input '
            'picture · mask = the mask of another image slot (white = change, black = keep); '
            'the Playground then offers a brush on that image">'
            + "".join(f'<option value="{v}"{" selected" if (v == "mask") == is_mask else ""}>{l}</option>'
                      for v, l in (("image", "image"), ("mask", "mask for →")))
            + "</select>")
    others = [q for q, qm in mapping.items()
              if q != p and adapters.is_image_field(wf, (qm or {}).get("node"))]
    cur = (m or {}).get("mask_for") or ""
    tgt = ('<select name="maskfor__' + _esc(p) + '" style="width:auto">'
           + '<option value="">—</option>'
           + "".join(f'<option value="{_esc(q)}"{" selected" if q == cur else ""}>'
                     f'{_esc((mapping[q] or {}).get("label") or q)}</option>' for q in others)
           + "</select>")
    return f' <span style="white-space:nowrap">{role} {tgt}</span>'


def _pin_tab_rows(alias: str, c: dict, is_primary: bool, fixed: list, wf: dict, oi_bn: dict) -> str:
    """One pinned-values tab — SAME layout in every tab (.ovrow). The PRIMARY (first
    backend) tab is the editor: value + ✕ delete per slot. Extra backends override
    only the VALUE (no delete; the slot set is shared). A value equal to the
    primary's is flagged "inherited" and dimmed; a differing one "override". Where
    the primary has ✕, an extra tab has "default": it copies the primary's CURRENT
    form value into this slot (pinDef), which the save stores as inherited."""
    rows = ""
    for b in fixed:
        nid, fld = str(b["node"]), str(b["field"])
        cls = wf.get(nid, {}).get("class_type", "")
        if is_primary:
            cur, name, inherited = b.get("value"), f"fixed__{nid}__{fld}", False
            acts = (f"<span class='ovact'>"
                    f"{_map_del_btn(alias, 'node=' + _q(nid) + '&field=' + _q(fld))}</span>")
        else:
            cv = next((x.get("value") for x in (c.get("fixed") or [])
                       if str(x.get("node")) == nid and str(x.get("field")) == fld), None)
            inherited = cv is None or cv == b.get("value")
            cur, name = (cv if cv is not None else b.get("value")), \
                "ovr__" + str(c.get("backend")) + "__" + nid + "__" + fld
            # names travel as data-*, never spliced into the handler
            acts = (f"<span class='ovact'><button type='button' class='btn secondary sm' "
                    f"data-src=\"{_esc(f'fixed__{nid}__{fld}')}\" data-dst=\"{_esc(name)}\" "
                    f"title=\"Use the primary backend's value\" onclick='pinDef(this)'>default</button></span>")
        ctl = _value_control(name, nid, fld, cur, wf, oi_bn)
        if is_primary and _is_int_field(wf, nid, fld):
            ctl += _dice_box(f"fixedrnd__{nid}__{fld}", bool(b.get("random")),
                             "drawn fresh per job (0..2³¹-1) on every backend; the value "
                             "beside it is ignored while this is on. Requests cannot override a pin.")
        elif b.get("random"):
            ctl += " <span class='muted'>🎲 random (set on the primary tab)</span>"
        tag = "" if is_primary else (" <span class='ovtag inh'>inherited</span>" if inherited
                                     else " <span class='ovtag set'>override</span>")
        title = wf.get(nid, {}).get("_meta", {}).get("title", "")
        ttl_html = f' <span class="ntitle">“{_esc(title)}”</span>' if title else ""
        rows += (f'<div class="ovrow{" inherited" if inherited else ""}">'
                 f'<label><code>{_esc(nid)}</code> {_esc(cls)}{ttl_html} '
                 f'<span class="muted">· {_esc(fld)}</span>{tag}{acts}</label>{ctl}</div>')
    return rows or "<p class='muted'>none pinned — add from Available fields below</p>"


def _tf_opts(cands: list) -> str:
    """Options for the delivered-texture-format select (blank = as produced)."""
    cur = next((str(c.get("texture_format")) for c in cands if c.get("texture_format")), "")
    return "".join(
        f'<option value="{v}"{" selected" if cur == v else ""}>{lbl}</option>'
        for v, lbl in (("", "as produced (png)"), ("jpeg", "jpeg — smaller, no alpha")))


def _output_section(wf: dict, cands: list) -> str:
    """Which node's artifacts a job returns — rendered under Pinned values.
    Default (auto) keeps the legacy behaviour: every output-producing node, or
    the one the workflow titles as its main export (`output_final` / `Output`).
    Workflows that export intermediate files (Trellis: meshes at several nodes,
    the rigged model at one) pin the REAL result node here — it producing nothing
    then fails the job instead of silently returning leftovers."""
    cur = next((str(c.get("output_node")) for c in cands if c.get("output_node")), "")
    opts = ('<option value="">auto — every output node '
            '(or the one titled "Output" / "output_final")</option>')
    for nid, n in sorted(wf.items(), key=lambda kv: (len(kv[0]), kv[0])):
        title = ((n.get("_meta") or {}).get("title") or "")
        lbl = f"{nid} — {n.get('class_type', '')}" + (f" “{title}”" if title else "")
        opts += f'<option value="{_esc(nid)}"{" selected" if nid == cur else ""}>{_esc(lbl)}</option>'
    if cur and cur not in wf:                        # keep a stale choice visible instead of silently clearing
        opts += f'<option value="{_esc(cur)}" selected>{_esc(cur)} — (stale: node missing)</option>'
    cur_ext = next((str(c.get("output_ext")) for c in cands if c.get("output_ext")), "")
    cur_globs = next((c.get("output_globs") for c in cands if c.get("output_globs")), []) or []
    cur_cases = next((c.get("output_cases") for c in cands if c.get("output_cases")), []) or []
    globs_text = "\n".join([f"{c.get('rig','')}: {', '.join(c.get('globs') or [])}" for c in cur_cases]
                           + list(cur_globs))        # cases and plain globs coexist
    return ("<h2>Output</h2>"
            "<p class='hint'>Which node's artifacts the job returns. <b>auto</b> collects from every "
            "output-producing node. Pin the final node when the workflow also exports intermediates — "
            "the job then fails clearly if that node produces nothing.</p>"
            + _field("output node", f'<select name="output_node">{opts}</select>')
            + _field("deliver file type", _inp("output_ext", cur_ext, placeholder="as reported (e.g. glb)"), short=True)
            + "<p class='hint'>Fetch the SIBLING file with this extension instead of the one the node "
              "reports — some nodes register only one format but write several next to it (UniRig reports "
              "the <code>.fbx</code> but also writes <code>.glb</code>). Blank = deliver what the node "
              "reports. The job fails clearly if the sibling doesn't exist.</p>"
            + _field("deliver textures as", f'<select name="texture_format">{_tf_opts(cands)}</select>', short=True)
            + "<p class='hint'>For <b>generic</b>-rig deliveries: <b>jpeg</b> transcodes the baked texture "
              "PNGs to JPEG (quality 90) at delivery — ComfyUI has no JPEG export, so the gateway shrinks "
              "the multi-MB bake here. A texture with a real alpha channel keeps PNG.</p>"
            + _field("texture check", _checkbox("dummy_check",
                     all(c.get("dummy_check") is not False for c in cands),
                     "fail on a 2×2-dummy texture (known export-node bug)"))
            + "<p class='hint'>On by default: a flat (non-case) GLB whose only embedded texture is a "
              "2×2 dummy is treated as a failed generation. <b>Uncheck</b> for a workflow that legitimately "
              "exports a 1×1/2×2 constant-colour texture (uniform models).</p>"
            + _field("output files", _textarea("output_globs", globs_text, 4,
                     "plain globs (deliver all), or 'rig: globs' lines for conditional cases:\n"
                     "mixamo: *.glb\ngeneric: *.fbx, *_basecolor*.png"), wide=True)
            + "<p class='hint'><b>Multi-file delivery</b>. Plain glob lines deliver EVERY match across all "
              "output nodes, including a same-stem sibling with a glob's extension (so <code>*.glb</code> "
              "grabs the .glb next to a reported <code>.fbx</code>). ComfyUI appends a counter to save/export "
              "nodes (<code>&lt;name&gt;_basecolor_00001_.png</code>), so end an artifact glob with "
              "<code>*</code> before the extension. Without an <b>output node</b> the "
              "globs replace it as the whole delivery; WITH one, the node's result stays authoritative and "
              "plain globs ship as unconditional extras on top (e.g. a baked <code>*_metallic*.png</code> "
              "next to the node's GLB). "
              "<br><b>Cases</b> — <code>rig: glob, glob</code> per line: the FIRST case whose first glob "
              "actually exists wins, and only its files ship, tagged with that <b>rig</b> type "
              "(<code>mixamo</code> → validated as a 52-joint humanoid GLB with embedded texture; "
              "<code>generic</code> → a rigged FBX + its basecolor PNG). Plain glob lines may be MIXED "
              "with cases — they ship unconditionally on top of the matched case. Unmatched cases/globs "
              "are simply absent, so a split workflow still works; the job fails if nothing matches or "
              "validation fails (e.g. the 2×2-dummy-texture bug).</p>")






async def _pinned_block(alias: str, cands: list, fixed: list, wf: dict, oi: dict,
                        oi_from: Optional[str] = None) -> str:
    """Pinned values as per-backend tabs (primary edits; extras override values).
    `oi_from` names the sibling backend whose node defs stood in because the primary
    could not answer — said out loud, because the choices then list what is installed
    THERE (see `_editor_object_info`)."""
    primary_rows = _pin_tab_rows(alias, cands[0], True, fixed, wf, oi)
    if oi_from:
        primary_rows = (f"<p class='hint'>Primary <b>{_esc(str(cands[0].get('backend')))}</b> is not "
                        f"answering — the choices below list what is installed on "
                        f"<b>{_esc(oi_from)}</b>.</p>") + primary_rows
    if len(cands) == 1:
        return f"<h2>Pinned values</h2><div class='ppanel'>{primary_rows}</div>"
    bn0 = str(cands[0].get("backend"))
    tabs = "".join(
        f'<button type="button" class="ptab{" on" if i == 0 else ""}" '
        f"data-pt=\"{_esc(str(c.get('backend')))}\" "
        f"onclick=\"pinTab(this,this.getAttribute('data-pt'))\">{_esc(str(c.get('backend')))}</button>"
        for i, c in enumerate(cands))
    panels = f'<div class="ppanel" data-pt="{_esc(bn0)}">{primary_rows}</div>'
    # Override backends' own pin metadata fetched in PARALLEL.
    oi_others = await asyncio.gather(*[_object_info(str(c.get("backend")), wf, fixed=fixed)
                                      for c in cands[1:]])
    for c, oi_bn in zip(cands[1:], oi_others):
        bn = str(c.get("backend"))
        rows = _pin_tab_rows(alias, c, False, fixed, wf, oi_bn or oi)  # unavailable → primary defs
        panels += (f'<div class="ppanel" data-pt="{_esc(bn)}" style="display:none">'
                   f"<p class='hint'>Models/values installed on <b>{_esc(bn)}</b> "
                   f"(slots from primary <b>{_esc(bn0)}</b>; “inherited” = same as primary).</p>{rows}</div>")
    return (f"<h2>Pinned values <span class='muted' style='font-weight:normal'>— tab per backend</span></h2>"
            f'<div class="ptabs">{tabs}</div>{panels}')


def _bypass_block(alias: str, cands: list, wf: dict) -> str:
    """Per-backend node bypass as a node×backend checkbox grid (ComfyUI mode-4: the node
    is removed and its consumers reconnect to its same-typed input). The managed node set
    is the UNION of every candidate's `bypass`; a hidden `bypass_nodes` field carries it
    so `update` rebuilds each backend's list from present/absent checkboxes."""
    managed = sorted({str(n) for c in cands for n in (c.get("bypass") or [])},
                     key=lambda n: (len(n), n))
    out_nodes = {str(c.get("output_node")) for c in cands if c.get("output_node")}
    hdr = "".join(f"<th>{_esc(str(c.get('backend')))}</th>" for c in cands)
    rows = ""
    for nid in managed:
        node = wf.get(nid) or {}
        title = (node.get("_meta") or {}).get("title", "")
        label = f"<code>{_esc(nid)}</code> {_esc(node.get('class_type', ''))}" + (f" · {_esc(title)}" if title else "")
        if nid not in wf:
            label += " <span class='badge bad' title='this node no longer exists in the workflow'>stale</span>"
        elif nid in out_nodes:
            label += " <span class='badge bad' title='this is the output node — bypassing it yields no result'>output!</span>"
        cells = "".join(
            f"<td><input type='checkbox' value='1' "
            f"name='byp__{_esc(str(c.get('backend')))}__{_esc(nid)}'"
            f"{' checked' if nid in {str(x) for x in (c.get('bypass') or [])} else ''}></td>"
            for c in cands)
        rm = _btn("⊘", f"/ui/mapping/bypass-del?alias={_q(alias)}&node={_q(nid)}",
                  "danger", sm=True, icon=True, title="Remove from bypass")
        rows += f"<tr><td>{label}</td>{cells}<td class='acts'>{rm}</td></tr>"
    body = (f"<table class='pins'><tr><th>node</th>{hdr}<th></th></tr>{rows}</table>"
            if managed else "<p class='muted'>No nodes bypassed — add one below.</p>")
    avail = [nid for nid in sorted(wf, key=lambda n: (len(n), n)) if nid not in set(managed)]
    add_sel = ""
    if avail:
        def _opt(nid):
            t = ((wf[nid] or {}).get("_meta") or {}).get("title", "")
            return (f"<option value='{_esc(nid)}'>{_esc(nid)} — {_esc((wf[nid] or {}).get('class_type', ''))}"
                    + (f" · {_esc(t)}" if t else "") + "</option>")
        add_sel = _add_select(f"/ui/mapping/bypass-add?alias={_q(alias)}&node=",
                              f'<option value="">+ Bypass a node…</option>{"".join(_opt(n) for n in avail)}')
    return (f"<input type='hidden' name='bypass_nodes' value='{_esc(','.join(managed))}'>"
            "<h2 style='margin-top:18px'>Bypass "
            "<span class='muted' style='font-weight:normal'>— skip a node per backend</span></h2>"
            "<p class='hint'>Remove a node from the graph on the checked backends (ComfyUI bypass): its "
            "consumers reconnect to the node's same-typed input. Use for a post-process/switch node some "
            "backends should skip. A <b>required</b> downstream input left unconnected makes ComfyUI error.</p>"
            f"{body}{add_sel}")


def _option_rows(mod, opts: dict, ep: str, schema: Optional[dict] = None) -> str:
    """The vendor option block of a cloud alias editor, rendered from `mod.OPTION_FIELDS`.

    Consecutive bool fields whose label is "" share the previous field's row (Meshy's
    `texture` row = should_texture + enable_pbr). `rig_only` fields carry a marker
    outside the rig endpoint but are still rendered and saved — switching an alias's
    endpoint back and forth must not silently drop what the other endpoint needs."""
    rows, pending_label, pending_ctrls, pending_hint = [], None, [], ""

    def flush():
        if pending_ctrls:
            rows.append(_field(pending_label or "", "".join(pending_ctrls)))
            if pending_hint:
                rows.append(f"<p class='hint' style='margin:-4px 0 10px'>{pending_hint}</p>")

    for fld in mod.OPTION_FIELDS:
        k, t, label = fld["key"], fld["type"], fld.get("label", fld["key"])
        # plain text, not markup: both _field and _checkbox escape their label. It rides
        # on the row label, except for a blank-label box that HAS no row label of its own.
        rig_mark = " (rig only)" if fld.get("rig_only") and ep != mod.RIG_ENDPOINT else ""
        if t == "bool":
            txt = fld.get("checkbox_text") or k
            if label == "" and pending_ctrls:
                pending_ctrls.append(_checkbox(f"opt__{k}", bool(opts.get(k)), txt + rig_mark))
                pending_hint = fld.get("hint") or pending_hint
                continue
            flush()
            pending_label = label + rig_mark
            pending_ctrls = [_checkbox(f"opt__{k}", bool(opts.get(k)), txt)]
            pending_hint = fld.get("hint") or ""
            continue
        flush()
        pending_label, pending_ctrls, pending_hint = None, [], ""
        spec = (schema or {}).get(k, {})
        value = cloudtask.field_value_str(fld, opts.get(k))
        if spec.get("choices"):
            choices = [("", "model default")] + [
                (str(c).lower(), str(c).lower()) if spec.get("type") == "bool" else (c, c or "none")
                for c in spec["choices"]]
            if spec.get("type") == "bool":
                value = value.lower()
            if value and value not in [str(c) for c, _ in choices]:
                choices.insert(0, (value, value))
            ctrl = _select(f"opt__{k}", choices, value)
        elif spec.get("type") in ("int", "float"):
            bounds = {key: spec[key] for key in ("min", "max", "step") if key in spec}
            bounds.setdefault("step", 1 if spec["type"] == "int" else "any")
            ctrl = _num_input(f"opt__{k}", value, bounds)
        elif t == "select":
            # _select treats a bare list as a scalar option — its choices must be TUPLES
            choices = [tuple(c) if isinstance(c, (tuple, list)) else (c, c) for c in fld["choices"]]
            ctrl = _select(f"opt__{k}", choices, cloudtask.field_value_str(fld, opts.get(k)))
        elif t == "tristate":
            ctrl = _select(f"opt__{k}", [("", "model default"), ("true", "always"), ("false", "never")],
                           cloudtask.field_value_str(fld, opts.get(k)))
        elif fld.get("textarea"):
            ctrl = _textarea(f"opt__{k}", cloudtask.field_value_str(fld, opts.get(k)), rows=6,
                             placeholder=fld.get("placeholder", ""))
        else:                                   # int | text | list
            ctrl = _inp(f"opt__{k}", cloudtask.field_value_str(fld, opts.get(k)),
                        placeholder=fld.get("placeholder", ""), typ="number" if t == "int" else "text")
        rows.append(_field(label + rig_mark, ctrl, short=(t == "int"), wide=bool(fld.get("textarea"))))
        if fld.get("hint"):
            rows.append(f"<p class='hint' style='margin:-4px 0 10px'>{fld['hint']}</p>")
    flush()
    return "".join(rows)


def _cloud_editor(kind: str, alias: str, cands: list, saved: bool = False, taken: str = "",
                  err: str = "", raw: Optional[dict] = None) -> str:
    """Editor for a cloud alias (Meshy, Tripo): endpoint, ai model and the admin option
    defaults — no workflow, no mapping, no pins (the public fields are a fixed table, see
    the vendor module). Everything vendor-specific is READ from that module (OPTION_FIELDS,
    the endpoint/model/format tuples, the two hints), so a second cloud kind gets this
    editor instead of a fork of it — and a vendor option can never be offered here without
    the request builder knowing it."""
    mod = adapters.cloud_module(kind)
    vendor = mod.VENDOR
    cand = cands[0]
    ep = mod.endpoint_of(cand)
    opts = mod.options_of(cand)
    if raw is not None:
        ep = raw.get("cloud_endpoint") or ep
        opts.update({fld["key"]: raw.get(f'opt__{fld["key"]}', "") for fld in mod.OPTION_FIELDS})
    image_api = kind == "arliai"
    dynamic_models = getattr(mod, "DYNAMIC_MODELS", False) or not mod.AI_MODELS
    model = ((cand.get("model") or "") if dynamic_models else
             (cand.get("model") if cand.get("model") in mod.AI_MODELS else mod.AI_MODELS[0]))
    if raw is not None:
        model = raw.get("cloud_model", "")
    model_control = _inp("cloud_model", model, placeholder="exact provider model id")
    schema_cand = cand
    picker_js = ""
    endpoint_control = _select("cloud_endpoint", list(mod.ENDPOINTS), ep)
    if kind in adapters.DYNAMIC_CATALOG_TYPES:
        backend_names = {c.get("backend") for c in cands}
        catalog = [row for row in _generation_models() if row.get("backend") in backend_names]
        dlid = "nano-alias-models" if kind == "nanogpt" else kind + "-alias-models"
        suggestions = ""
        by_endpoint: dict = {}
        for row in catalog:
            discovered = row.get("candidate") or {}
            if not discovered.get("model"):
                continue
            label = (str(row.get("backend", "")) + " · " + str(row.get("endpoint", ""))
                     + " · " + str(row.get("name") or discovered["model"]))
            plabel = _media_price_short(_media_price(row["id"])) if row.get("id") else ""
            if plabel:
                label += " · " + plabel
            endpoint = row.get("endpoint") or mod.endpoint_of(discovered)
            by_endpoint.setdefault(endpoint, []).append({"model": discovered["model"], "label": label})
            if endpoint == ep:
                suggestions += f'<option value="{_esc(discovered["model"])}" label="{_esc(label)}">'
        model_control = (_dl_input("cloud_model", model, dlid, "exact discovered model id")
                         + f'<datalist id="{dlid}">{suggestions}</datalist>')
        endpoint_control = endpoint_control.replace(
            "<select ", '<select onchange="caFilter(this.form)" ', 1)
        picker_js = ("<script>var CA_MODELS=%s;function caFilter(f){"
                     "var rows=CA_MODELS[f.elements.cloud_endpoint.value]||[],"
                     "input=f.elements.cloud_model,dl=document.getElementById(%s);if(!dl)return;"
                     "dl.innerHTML='';rows.forEach(function(r){var o=document.createElement('option');"
                     "o.value=r.model;o.label=r.label;dl.appendChild(o);});"
                     "if(!rows.some(function(r){return r.model===input.value;}))input.value='';}"
                     "</script>") % (_js_json(by_endpoint), _js_json(dlid))
        schema_endpoint = ep if ep in mod.ENDPOINTS else mod.endpoint_of(cand)
        metadata = next(((row.get("candidate") or {}).get("model_metadata") for row in catalog
                         if row.get("backend") == cand.get("backend") and row.get("endpoint") == schema_endpoint
                         and (row.get("candidate") or {}).get("model") == model), None)
        schema_cand = {**cand, "model": model,
                       kind: {**(cand.get(kind) or {}), "endpoint": schema_endpoint}}
        if model != cand.get("model") or schema_endpoint != mod.endpoint_of(cand):
            schema_cand.pop("model_metadata", None)
        if metadata is not None:
            schema_cand["model_metadata"] = metadata
    alias_price = _media_price_long(_media_price(alias))
    retries = next((c.get("retries") for c in cands if c.get("retries") not in (None, "")), "")
    if raw is not None:
        retries = raw.get("retries", "")
    cur_task = next((c.get("task") for c in cands if c.get("task")), "") or "img2mesh"
    if raw is not None:
        cur_task = raw.get("task") or cur_task
    # Rigging narrows the formats; providers with native output controls have no
    # gateway format checklist and must not acquire a fabricated target_formats pin.
    fmts = "".join(f'<label style="margin-right:10px"><input type="checkbox" name="fmt__{_esc(f)}"'
                   f'{" checked" if f in opts.get("target_formats", []) else ""}> {_esc(f)}</label>'
                   for f in (mod.RIG_FORMATS if ep == mod.RIG_ENDPOINT else mod.FORMATS))
    params, images, files = adapters.public_fields(schema_cand)
    fields = "".join(f"<tr><td><code>{_esc(i['name'])}</code></td><td>image · {_esc(i['on_empty'])}</td></tr>"
                     for i in images)
    fields += "".join(f"<tr><td><code>{_esc(x['name'])}</code></td><td>file · "
                      f"{'required' if x.get('required') else 'optional'}"
                      f"{' · ' + '/'.join(_esc(a) for a in x['accept']) if x.get('accept') else ''}"
                      "</td></tr>" for x in files)
    fields += "".join(f"<tr><td><code>{_esc(p['name'])}</code></td><td>{_esc(p['type'])}"
                      f"{' · default ' + _esc(str(p['default'])) if p.get('default') not in (None, '') else ''}"
                      f"{' · ' + '/'.join(_esc(c or 'none') for c in p['choices']) if p.get('choices') else ''}"
                      "</td></tr>" for p in params)
    ignored = getattr(mod, "IGNORED_PARAMS", ())
    ign_hint = (" " + " / ".join(f"<code>{_esc(n)}</code>" for n in ignored)
                + " are accepted and ignored.") if ignored else ""
    return (f'<form action="/ui/mapping/cloud-update" method="post" data-guard><input type="hidden" name="alias" value="{_esc(alias)}">'
            f'<div class="formbar wrap"><h2 style="margin:0">{_esc(alias)}</h2>'
            f'{_btn("Save", submit=True)}{_btn("Cancel", "/ui/aliases?sub=media", "secondary")}'
            + _media_alias_btns(alias) + _saved_chip(saved, taken, err) + "</div>"
            + _field("alias name", _inp("new_alias", (raw or {}).get("new_alias", alias)), short=True)
            + (_field("task", "text2img") + '<input type="hidden" name="task" value="text2img">'
               if image_api else _field("task", _task_select(cur_task), short=True))
            + f'<h2 style="margin-top:18px">{_esc(vendor)}</h2>'
            + _field("endpoint", endpoint_control)
            + f"<p class='hint' style='margin:-4px 0 10px'>{mod.ENDPOINT_HINT}</p>"
            + (_field("checkpoint", _inp("cloud_model", model, placeholder="exact ArliAI checkpoint title"),
                      hint="Use an exact checkpoint from Routing → Image models. "
                           "The alias pins it; a client cannot select another checkpoint.")
               if image_api else
               _field("model id", model_control,
                      hint="Choose an exact discovered ID from this backend's catalog, or keep a stored ID. "
                           "The alias pins this model; client parameters cannot override it.")
               if dynamic_models else _field("ai model", _select("cloud_model", list(mod.AI_MODELS), model)))
            + (f"<p class='hint' style='margin:-4px 0 10px'>{_esc(alias_price)}</p>" if alias_price else "")
            + _option_rows(mod, opts, ep, {p["name"]: p for p in params}
                           if kind in adapters.DYNAMIC_CATALOG_TYPES else None)
            + (_field("deliver formats", fmts) if fmts else "")
            + _field("retries", _inp("retries", str(retries), placeholder="blank = try all backends",
                                     typ="number"), short=True)
            + '<h2 style="margin-top:18px">Request fields</h2>'
            + f"<p class='hint'>Request fields for {_esc(vendor)} — what "
              f"<code>GET /v1/generations/{{alias}}/schema</code> advertises.{ign_hint}</p>"
            + f"<table class='pins'><tr><th>name</th><th>type</th></tr>{fields}</table>"
            + _editor_guide_section(cands, raw)
            + "</form>" + picker_js
            + '<h2 style="margin-top:18px">Backends</h2>'
            + "<p class='hint'>Allowed backends for this alias — a job takes the fastest free one. "
              f"Only {_esc(vendor)} backends can be added. A submitted request with an uncertain "
              "outcome is final; it is not generated again on another backend.</p>"
            + _backends_section(alias, cands))


def _cloud_side(kind: str) -> str:
    """The editor's third column ("Available fields") is a workflow view — a cloud alias
    has no workflow, so it carries the reason instead of rendering empty."""
    vendor = adapters.cloud_module(kind).VENDOR
    return (f"<h2>Available fields</h2><p class='hint'>A {_esc(vendor)} alias has no workflow: its request "
            "fields are the fixed table in the editor, and everything else is an admin option "
            "set on the left.</p>")


def _saved_chip(saved: bool, taken: str = "", err: str = "") -> str:
    return (("<span class='ok-chip fade'>✓ Saved</span>" if saved else "")
            + (f"<span class='bad' style='margin-left:8px'>not renamed — "
               f"“{_esc(taken)}” already exists</span>" if taken else "")
            + (f"<span class='bad' style='margin-left:8px'>{_esc(err)}</span>" if err else ""))


def _editor_guide_section(cands: list, raw: Optional[dict] = None) -> str:
    guide, tmpl = store.alias_guide(cands)
    if raw is not None:
        if "guide" in raw:
            guide = str(raw.get("guide") or "")
        if "prompt_template" in raw:
            tmpl = str(raw.get("prompt_template") or "")
    return ('<h2 style="margin-top:18px">Anleitung &amp; Vorlage</h2>'
            "<p class='hint'>Optional authoring instructions and starter template exposed in "
            "<code>GET /v1/generations/&lt;alias&gt;/schema</code> and the Playground "
            f"(plain text, max {store.GUIDE_MAX_CHARS} chars each; blank removes the field).</p>"
            + _field("Anleitung (guide)",
                     _textarea("guide", guide, 6, "optional prompt format / usage instructions"),
                     wide=True)
            + _field("Prompt-Vorlage (prompt_template)",
                     _textarea("prompt_template", tmpl, 4, "optional starter prompt template"),
                     wide=True))


async def _alias_editor(alias: str, saved: bool = False, taken: str = "", err: str = "",
                        cands: Optional[list] = None, raw: Optional[dict] = None) -> str:
    """The alias editor as a single-column fragment for the master-detail right
    side (request fields + pinned values in one form, available fields below).
    `saved` renders the post-Save confirmation inside the sticky form bar (see
    .ok-chip — a stacked banner would shift the restored scroll position)."""
    cands = cands if cands is not None else store.get(alias)
    if not cands:
        return f'<p class="bad">alias \'{_esc(alias)}\' not found</p>'
    cand = cands[0]
    kind = adapters.cloud_kind(cand)             # no workflow, no mapping, no /object_info
    if kind:
        return _cloud_editor(kind, alias, cands, saved, taken, err, raw=raw), _cloud_side(kind)
    wf = cand.get("workflow_json")
    if wf is None and cand.get("workflow"):
        try:
            with open(cand["workflow"]) as fh:
                wf = json.load(fh)
        except Exception:
            wf = {}
    wf = wf or {}
    oi, oi_from = await _editor_object_info(cands, wf, cand.get("mapping"))
    mapping = cand.get("mapping") or {}
    fixed = cand.get("fixed") or []
    mapped = ({(m["node"], m["field"]) for m in mapping.values()}
              | {(b["node"], b["field"]) for b in fixed})

    req_rows = _req_fields_rows(alias, wf, mapping, oi)
    pinned_block = await _pinned_block(alias, cands, fixed, wf, oi, oi_from)
    pin_extra = _PIN_CSS_JS

    retries = next((c.get("retries") for c in cands if c.get("retries") not in (None, "")), "")
    cur_task = next((c.get("task") for c in cands if c.get("task")), "") or "text2img"
    # video aliases registered before the task dropdown carry the old free-text
    # default ('text2img') yet have fps configured — configured fps must never
    # render its own editor fields invisible.
    is_video = "vid" in cur_task.lower() or any(c.get("fps") for c in cands)
    fps_val = ((raw["fps"] if raw is not None and "fps" in raw else None)
               if raw is not None and "fps" in raw else
               str(next((c.get("fps") for c in cands if c.get("fps")), "") or ""))
    snap_val = ((raw["frames_snap"] if raw is not None and "frames_snap" in raw else None)
                if raw is not None and "frames_snap" in raw else
                str(next((c.get("frames_snap") for c in cands if c.get("frames_snap")), "") or ""))
    form = (f'<form action="/ui/mapping/update" method="post" data-guard><input type="hidden" name="alias" value="{_esc(alias)}">'
            f'<div class="formbar wrap"><h2 style="margin:0">{_esc(alias)}</h2>'
            f'{_btn("Save", submit=True)}{_btn("Cancel", "/ui/aliases?sub=media", "secondary")}'
            f'{_btn("⬇ Export", "/ui/mapping/export?alias=" + quote(alias), "secondary", title="Download the gateway-cleaned workflow JSON")}'
            + _media_alias_btns(alias) + _saved_chip(saved, taken, err)
            + '</div>'
            + _field("alias name", _inp("new_alias", (raw or {}).get("new_alias", alias)), short=True)
            + _field("task", _task_select(cur_task, _TASK_VIDEO_JS), short=True)
            + '<h2 style="margin-top:18px">Update workflow</h2>'
            + "<p class='hint'>Replace the ComfyUI API JSON — request fields + pinned values are kept; "
              "bindings whose node vanished are flagged <span class='badge bad'>stale</span> in Request fields.</p>"
            + _field("API JSON", '<input type="file" name="workflow_file" accept="application/json,.json">')
            + _field("…or share path", _inp("workflow_path", "", placeholder="/mnt/share/flux_api.json"))
            + '<div class="field"><label></label><div class="control">'
              '<button class="btn secondary" formaction="/ui/mapping/update-workflow" '
              'formenctype="multipart/form-data" data-wfdiff>Update workflow</button></div></div>'
            + "<h2>Backends</h2>"
            + "<p class='hint'>Allowed backends for this alias — a job takes the fastest free "
              "unpaid one; on a connection error the next one is used.</p>"
            + _backends_section(alias, cands)
            + _field("retries", _inp("retries", str(retries), typ="number"), short=True)
            + "<p class='hint'>Backends to try after the first on error. Blank = try all eligible · 0 = no failover.</p>"
            + f'<div id="gw-video" style="display:{"" if is_video else "none"}">'
            + '<h2 style="margin-top:18px">Video</h2>'
            + _field("fps", _inp("fps", str(fps_val or ""), typ="number"), short=True)
            + _field("frames raster", _inp("frames_snap", str(snap_val or ""),
                                           typ="number"), short=True)
            + "<p class='hint'><b>fps</b> enables <code>params.seconds</code> → frames "
              "(needs a request field named/labelled <code>frames</code>) and shows up in "
              "<code>/v1/generations/&lt;alias&gt;/schema</code>. <b>frames raster</b> S snaps computed "
              "frames onto S·k+1 (Wan: 4). Blank = off.</p>"
            + '</div>'
            + f'<h2>Request fields <span class="muted" style="font-weight:normal">— drag ⠿ to set Playground order</span></h2>'
            "<p class='hint'>label overrides the Playground label / external API field name (blank = param).</p>"
            f'<table class="reqf"><thead><tr><th>param</th>'
            f'<th title="Playground label / API field name (blank = param)">label</th>'
            f'<th>node</th><th>field</th>'
            f'<th title="workflow default — used when a request omits the field '
            f'(a seed field still gets a random value unless the request sends one)">=</th>'
            f'<th></th></tr></thead>'
            f'<tbody id="reqfields">{req_rows}</tbody></table>'
            + pinned_block
            + _bypass_block(alias, cands, wf)
            + _output_section(wf, cands)
            + _editor_guide_section(cands, raw)
            + '</form>' + _WFDIFF_DIALOG + pin_extra + _reorder_js())
    return form, _available_fields(alias, wf, mapped, oi)


_HEAD_MAX = 60


def _node_head(nid: str, n: dict) -> str:
    """Node header for the Available fields pane (mapping column 3): `<id> <class> · <title>`,
    SHORTENED once that runs past `_HEAD_MAX` chars — a wide header widens the whole
    (narrow) column. Custom node packs name a class and then title it with the same words
    again (`Trellis2MeshWithVoxelMultiViewGenerator · Trellis2 - Mesh With Voxel Multi-View
    Generator`), so the shortening drops the class — the title is the readable half — and
    the title's own vendor prefix up to the first ` - `. Whatever is left is hard-capped;
    the full text always stays in the tooltip, so nothing becomes unrecoverable."""
    cls = str(n.get("class_type") or "")
    title = str((n.get("_meta") or {}).get("title") or "")
    full = f"{nid} {cls}" + (f" · {title}" if title else "")
    if len(full) <= _HEAD_MAX:
        return f"<code>{_esc(nid)}</code> {_esc(cls)}" + (f" · {_esc(title)}" if title else "")
    short = (title.split(" - ", 1)[1] if " - " in title else title) or cls
    if len(nid) + 1 + len(short) > _HEAD_MAX:
        short = short[:max(1, _HEAD_MAX - len(nid) - 2)].rstrip() + "…"
    return f'<code>{_esc(nid)}</code> <span title="{_esc(full)}">{_esc(short)}</span>'


def _available_fields(alias: str, wf: dict, mapped: set, oi: dict) -> str:
    """Available scalar fields (not yet mapped) with + (pin) / → (request field)
    actions — stacked below the editor form."""
    avail = ""
    for nid, n in sorted(wf.items(), key=lambda kv: (len(kv[0]), kv[0])):
        arows = ""
        for f2, v2 in (n.get("inputs") or {}).items():
            if isinstance(v2, list) or (nid, f2) in mapped:    # links / already-mapped → skip
                continue
            add = _btn("+", f"/ui/mapping/field-add?alias={_q(alias)}&node={_q(nid)}&field={_q(f2)}",
                       "secondary", sm=True, icon=True, title="Add as pinned value")
            req_btn = _btn("→", f"/ui/mapping/field-map?alias={_q(alias)}&node={_q(nid)}"
                           f"&field={_q(f2)}", "secondary", sm=True, icon=True,
                           title="Add as request field")
            fopts = oi.get(n.get("class_type", ""), {}).get(f2)   # discovery hint: dropdown? bool?
            if isinstance(fopts, list) and _is_model_field(fopts, v2):
                fhint = f" <span class='badge ok' title='becomes a discovery dropdown (e.g. LoRA / model) when pinned or promoted'>▾ {len(fopts)}</span>"
            elif isinstance(fopts, dict) and fopts.get("_num"):
                fhint = f" <span class='muted'>{fopts['_num'].lower()}</span>"
            elif isinstance(v2, bool):
                fhint = " <span class='muted'>bool</span>"
            else:
                fhint = ""
            arows += (f"<tr><td>{_esc(f2)} <span class='muted'>= {_esc(str(v2))[:22]}</span>{fhint}</td>"
                      f"<td class='acts'>{add}{req_btn}</td></tr>")
        if arows:
            avail += f"<tr class='node'><td colspan=2>{_node_head(nid, n)}</td></tr>{arows}"
    return (f"<h2>Available fields</h2>"
            f"<p class='hint'>Add a field to pin it (Switch boolean, reference image, …). "
            f"Unmapped fields keep the workflow's value.</p>"
            f"<table class='avail'>{avail or '<tr><td>all scalar fields mapped</td></tr>'}</table>")


async def edit_add(request: Request):
    alias = _qp(request, "alias")
    node, fld = _qp(request, "node"), _qp(request, "field")
    cands = store.get(alias)
    if cands and node and fld:
        cand = cands[0]
        wf = cand.get("workflow_json") or {}
        cur = (wf.get(node, {}).get("inputs") or {}).get(fld)
        fixed = cand.get("fixed") or []
        if not any(b["node"] == node and b["field"] == fld for b in fixed):
            fixed.append({"node": node, "field": fld, "value": cur})
            cand["fixed"] = fixed
            store.upsert(alias, cands)
    return RedirectResponse(f"/ui/aliases?edit={_q(alias)}", status_code=303)


async def edit_del(request: Request):
    alias = _qp(request, "alias")
    cands = store.get(alias)
    if cands:
        cand = cands[0]
        param, node, fld = _qp(request, "param"), _qp(request, "node"), _qp(request, "field")
        if param:
            (cand.get("mapping") or {}).pop(param, None)
        elif node and fld:
            cand["fixed"] = [b for b in (cand.get("fixed") or [])
                             if not (b["node"] == node and b["field"] == fld)]
        store.upsert(alias, cands)
    return RedirectResponse(f"/ui/aliases?edit={_q(alias)}", status_code=303)


async def bypass_add(request: Request):
    """Add a node to the bypass set — defaults to bypassed on the PRIMARY backend (so it
    joins the union and appears in the grid); toggle per backend + Save afterwards."""
    alias, node = _qp(request, "alias"), _qp(request, "node")
    cands = store.get(alias)
    if cands and node:
        bl = [str(x) for x in (cands[0].get("bypass") or [])]
        if node not in bl:
            cands[0]["bypass"] = bl + [node]
            store.upsert(alias, cands)
    return RedirectResponse(f"/ui/aliases?edit={_q(alias)}", status_code=303)


async def bypass_del(request: Request):
    """Drop a node from the bypass set on EVERY backend (else the union re-adds it)."""
    alias, node = _qp(request, "alias"), _qp(request, "node")
    cands = store.get(alias)
    if cands and node:
        changed = False
        for c in cands:
            bl = [x for x in (c.get("bypass") or []) if str(x) != node]
            if len(bl) != len(c.get("bypass") or []):
                changed = True
                if bl:
                    c["bypass"] = bl
                else:
                    c.pop("bypass", None)
        if changed:
            store.upsert(alias, cands)
    return RedirectResponse(f"/ui/aliases?edit={_q(alias)}", status_code=303)


def _slug_param(s: str) -> str:
    """A ComfyUI node title → a safe request-param name (lowercase, non-alnum → _)."""
    return re.sub(r"_+", "_", re.sub(r"[^a-z0-9]+", "_", (s or "").lower())).strip("_")


async def field_map(request: Request):
    """Promote an available node.field to a request param. For image loaders the param
    name (and label) default to the node TITLE — so 4 titled reference-image nodes get
    distinct, readable names instead of image / image_<id> — else the field name;
    node-qualified on collision. Rename afterwards by editing the cells."""
    alias, node = _qp(request, "alias"), _qp(request, "node")
    fld = _qp(request, "field")
    cands = store.get(alias)
    if cands and node and fld:
        cand = cands[0]
        wf = cand.get("workflow_json") or {}
        title = ((wf.get(node, {}) or {}).get("_meta") or {}).get("title", "").strip()
        is_img = adapters.is_image_field(wf, node)
        base = (_slug_param(title) if (is_img and title) else fld) or fld
        mp = cand.setdefault("mapping", {})
        param = base if base not in mp else f"{base}_{node}"
        entry = {"node": node, "field": fld}
        if is_img and title:
            entry["label"] = title
        mp[param] = entry
        store.upsert(alias, cands)
    return RedirectResponse(f"/ui/aliases?edit={_q(alias)}", status_code=303)


async def field_clear(request: Request):
    """Clear the workflow default of a mapped request field so the playground field
    starts blank. For a combo field whose valid options include "None" (e.g. a LoRA
    loader), clear to "None" — an empty lora_name makes ComfyUI error; "None" is the
    valid 'off' value. Text fields still clear to "". Applied to every candidate so no
    backend keeps the bad value."""
    alias, param = _qp(request, "alias"), _qp(request, "param")
    cands = store.get(alias)
    if cands and param:
        cand = cands[0]
        m = (cand.get("mapping") or {}).get(param)
        wf = cand.get("workflow_json")
        if m and wf and m.get("node") in wf:
            node, field = m["node"], m["field"]
            cls = wf.get(node, {}).get("class_type", "")
            opts = (await _object_info(cand.get("backend", ""), wf, cand.get("mapping"))).get(cls, {}).get(field)
            if isinstance(opts, list):                   # authoritative: does the combo offer "None"?
                none_ok = "None" in opts
            else:                                        # oi unreachable → fall back to a lora name/class hint
                none_ok = "lora" in (field + cls).lower()
            blank = "None" if none_ok else ""
            for c in cands:                              # keep it consistent across backends
                w = c.get("workflow_json")
                if w and node in w:
                    w[node].setdefault("inputs", {})[field] = blank
            store.upsert(alias, cands)
    return RedirectResponse(f"/ui/aliases?edit={_q(alias)}", status_code=303)


async def cand_add(request: Request):
    """Add an allowed backend to an alias — an independent snapshot of the existing
    workflow+mapping on that backend (deduped by backend name)."""
    alias, backend = _qp(request, "alias"), _qp(request, "backend")
    cands = store.get(alias)
    valid = {b["name"] for b in _gen_backends() if _same_kind(cands or [], b["name"])}
    if cands and backend in valid and backend not in [c.get("backend") for c in cands]:
        new = json.loads(json.dumps(cands[0]))     # snapshot workflow+mapping (+retries)
        new["backend"] = backend
        new.pop("fallback", None)                  # legacy flag, no longer used
        store.set_alias_guide([new], *store.alias_guide(cands))
        cands.append(new)
        store.upsert(alias, cands)
        logger.info(f"ui: alias '{alias}' + backend '{backend}'")
    return RedirectResponse(f"/ui/aliases?edit={_q(alias)}", status_code=303)


async def cand_del(request: Request):
    """Remove an allowed backend (an alias must keep at least one)."""
    alias, backend = _qp(request, "alias"), _qp(request, "backend")
    cands = store.get(alias)
    if cands and len(cands) > 1:
        kept = [c for c in cands if c.get("backend") != backend]
        if kept and len(kept) != len(cands):
            store.upsert(alias, kept)
            logger.info(f"ui: alias '{alias}' − backend '{backend}'")
    return RedirectResponse(f"/ui/aliases?edit={_q(alias)}", status_code=303)


async def update(request: Request):
    f = await _form(request)
    alias = f.get("alias", "").strip()
    cands = store.get(alias)
    if not alias or not cands:
        raise HTTPException(404, "alias not found")
    guide_err = store.guide_length_error(f.get("guide", ""), f.get("prompt_template", ""))
    if guide_err:
        preview = json.loads(json.dumps(cands))
        _apply_update_form(preview, f)
        return await _mapping_view({"edit": alias}, err=guide_err, status=400,
                                   cands_override=preview, raw=f)
    summary = _apply_update_form(cands, f)
    alias, taken = _rename_gen_alias(alias, f)
    store.upsert(alias, cands)         # every candidate — keeps the other allowed backends
    logger.info(f"ui: updated '{alias}' ({summary})")
    # Save keeps the editor open (mapping work is iterative); a transient banner
    # confirms the write instead of the editor closing.
    return RedirectResponse(_saved_url(alias, taken), status_code=303)


def _rename_gen_alias(alias: str, f: dict) -> tuple:
    """The editor's `new_alias` field → (name to store under, refused name). A name that
    is already taken is REFUSED and reported, never merged into or overwritten — the
    rename used to be skipped without a word, so the editor saved and showed the old
    name as if nothing had been asked."""
    new_alias = (f.get("new_alias", "") or "").strip()
    if not new_alias or new_alias == alias:
        return alias, ""
    if store.get(new_alias):
        logger.info(f"ui: rename '{alias}' → '{new_alias}' refused (name taken)")
        return alias, new_alias
    store.delete(alias)                # rename: move under the new name
    jobs.rename_profile_alias(alias, new_alias)
    return new_alias, ""


def _saved_url(alias: str, taken: str = "") -> str:
    return (f"/ui/aliases?edit={_q(alias)}&saved=1"
            + (f"&taken={_q(taken)}" if taken else ""))


def _apply_update_form(cands: list, f: dict) -> str:
    """Apply the ComfyUI alias editor's fields to every candidate (not persisted);
    returns a summary for the log line. Shared by Save and by Update workflow, which
    submits the same form and used to read only its file/path fields — every other
    edit in the editor was dropped without a word."""
    task = (f.get("task", "") or "").strip()          # task dropdown (blank keeps the stored value)
    if task:
        for c in cands:
            c["task"] = task
    # Request fields are dynamic: one node__<param>/field__<param> pair per mapped
    # param the editor rendered (no fixed list). Slice after the prefix so param
    # names may themselves contain underscores.
    mapping = {}
    for key, val in f.items():
        if key.startswith("node__"):
            p = key[len("node__"):]
            node = (val or "").strip()
            fld = (f.get(f"field__{p}", "") or "").strip()
            if node and fld:
                entry = {"node": node, "field": fld}
                lbl = (f.get(f"label__{p}", "") or "").strip()
                if lbl:                       # label overrides Playground label / API field name
                    entry["label"] = lbl
                emode = (f.get(f"empty__{p}", "") or "").strip()   # image slot empty-behaviour
                if emode in ("placeholder", "required", "disable"):
                    entry["on_empty"] = emode
                # extra node ids bypassed when THIS slot is empty — only stored for the
                # disable mode, so switching the slot back to placeholder/required leaves
                # no invisible rule behind (adapters.slot_empty_bypass ignores it anyway)
                if emode == "disable":
                    extra = list(dict.fromkeys(
                        x for x in re.split(r"[,\s]+", f.get(f"bypass__{p}", "") or "") if x))
                    if extra:
                        entry["on_empty_bypass"] = extra
                # `client_path` (a file field that takes a backend path from any client,
                # main._client_param_refusal): _req_fields_rows renders the checkbox on every
                # row where it can matter, so an unticked (= absent) box clears it.
                if f.get(f"clientpath__{p}"):
                    entry["client_path"] = True
                if f.get(f"required__{p}"):           # same row, same "absent = off" rule
                    entry["required"] = True
                if f.get(f"random__{p}"):             # 🎲: drawn unless the request sends it
                    entry["random"] = True
                # mask role (absent = a plain image); the target must be ANOTHER posted
                # param — checked again below once the whole mapping is known
                if (f.get(f"role__{p}", "") or "").strip() == "mask":
                    tgt = (f.get(f"maskfor__{p}", "") or "").strip()
                    if tgt and tgt != p:
                        entry["role"], entry["mask_for"] = "mask", tgt
                mapping[p] = entry
    for p, entry in mapping.items():                  # a mask of a slot that is not posted
        if entry.get("role") == "mask" and entry.get("mask_for") not in mapping:
            entry.pop("role", None)
            entry.pop("mask_for", None)
    # Editable workflow defaults (the "=" column): default__<param> writes the
    # value a request-without-this-field runs with into the workflow JSON at the
    # mapped node/field — on EVERY candidate (the workflow is backend-independent,
    # same rule as field_clear). Coerced to the field's current type like pins
    # (adapters._coerce); linked inputs are never touched; a blank only clears
    # string fields (number/bool widgets never submit blank deliberately).
    for key, val in f.items():
        if not key.startswith("default__"):
            continue
        m = mapping.get(key[len("default__"):])
        if not m:
            continue
        for c in cands:
            w = c.get("workflow_json")
            if not w or m["node"] not in w:
                continue
            inputs = w[m["node"]].setdefault("inputs", {})
            old = inputs.get(m["field"])
            if isinstance(old, list):                    # wired to another node — hands off
                continue
            if val == "":
                if isinstance(old, str) and old:
                    inputs[m["field"]] = ""
                continue
            new = adapters._coerce(val, old)
            if new != old:
                inputs[m["field"]] = new
    fixed = []
    for key, val in f.items():
        if key.startswith("fixed__") and val != "":
            _, nid, fld = key.split("__", 2)
            old = ((cands[0].get("workflow_json") or {}).get(nid, {}).get("inputs") or {}).get(fld)
            val = adapters._coerce(val, old)
            pin = {"node": nid, "field": fld, "value": val}
            if f.get(f"fixedrnd__{nid}__{fld}"):     # 🎲: drawn per job, value ignored
                pin["random"] = True
            fixed.append(pin)
    # per-backend overrides of pinned values: ovr__<backend>__<node>__<field>
    ovr = {}
    for key, val in f.items():
        if key.startswith("ovr__") and (val or "").strip() != "":
            parts = key.split("__", 3)
            if len(parts) == 4:
                ovr[(parts[1], parts[2], parts[3])] = val
    # mapping is backend-independent → sync to every candidate. `fixed` (pinned model
    # values) is per-backend: the primary holds the edited values; extra backends use
    # the same slots with optional per-backend value overrides (blank = inherit).
    for c in cands:
        c["mapping"] = mapping
    cands[0]["fixed"] = fixed
    for c in cands[1:]:
        bn = c.get("backend")
        wf = c.get("workflow_json") or {}
        c["fixed"] = [{"node": b["node"], "field": b["field"],
                       "value": adapters._coerce(
                           ovr.get((bn, b["node"], b["field"]), b["value"]),
                           (wf.get(b["node"], {}).get("inputs") or {}).get(b["field"])),
                       **({"random": True} if b.get("random") else {})}
                      for b in fixed]
    # per-backend node bypass: a byp__<backend>__<node> checkbox grid. The hidden
    # bypass_nodes (union managed set) is authoritative — an unchecked (=absent) box clears.
    managed_byp = [n for n in (f.get("bypass_nodes", "") or "").split(",") if n]
    for c in cands:
        bl = [n for n in managed_byp if f.get(f"byp__{c.get('backend')}__{n}")]
        if bl:
            c["bypass"] = bl
        else:
            c.pop("bypass", None)
    # retries is a per-alias setting (blank = try all) — keep it on every candidate so
    # it survives whichever backend is removed first.
    retries = (f.get("retries", "") or "").strip()
    for c in cands:
        c["retries"] = retries
    # video metadata (schema + seconds→frames), same per-candidate persistence
    for key in ("fps", "frames_snap"):
        v = (f.get(key, "") or "").strip()
        for c in cands:
            if v.isdigit() and int(v) > 0:
                c[key] = int(v)
            else:
                c.pop(key, None)
    # explicit output node (Output section; blank = auto/legacy collection)
    out_node = (f.get("output_node", "") or "").strip()
    for c in cands:
        if out_node:
            c["output_node"] = out_node
        else:
            c.pop("output_node", None)
    # deliver-as extension (fetch the sibling with this ext; blank = as reported)
    out_ext = (f.get("output_ext", "") or "").strip().lstrip(".").lower()
    for c in cands:
        if out_ext:
            c["output_ext"] = out_ext
        else:
            c.pop("output_ext", None)
    # delivered texture format (generic-rig deliveries; blank = as produced)
    tf = (f.get("texture_format", "") or "").strip().lower()
    for c in cands:
        if tf in ("jpeg", "jpg"):
            c["texture_format"] = "jpeg"
        else:
            c.pop("texture_format", None)
    # flat-mode 2x2-dummy safety net: on by default (drop the key); unchecked → opt out
    dummy_on = "dummy_check" in f
    for c in cands:
        if dummy_on:
            c.pop("dummy_check", None)
        else:
            c["dummy_check"] = False
    # output files: 'rig: globs' lines → conditional cases, plain glob lines →
    # multi-file delivery (the whole delivery without an output node; extras on
    # top of the node's result with one).
    out_cases, out_flat = [], []
    for line in re.split(r"[\r\n]+", f.get("output_globs", "") or ""):
        line = line.strip()
        if not line:
            continue
        if ":" in line and not line.startswith("*"):
            label, _, rest = line.partition(":")
            gl = [g.strip() for g in rest.split(",") if g.strip()]
            if gl:
                out_cases.append({"rig": label.strip().lower(), "globs": gl})
        else:
            out_flat += [g.strip() for g in line.split(",") if g.strip()]
    for c in cands:
        c.pop("output_globs", None)
        c.pop("output_cases", None)
        if out_cases:
            c["output_cases"] = out_cases
        if out_flat:                       # plain globs may accompany cases: unconditional extras
            c["output_globs"] = out_flat
    cur_guide, cur_tmpl = store.alias_guide(cands)
    store.set_alias_guide(
        cands,
        str(f.get("guide") or "") if "guide" in f else cur_guide,
        str(f.get("prompt_template") or "") if "prompt_template" in f else cur_tmpl,
    )
    return f"{len(mapping)} params, {len(fixed)} pinned, retries={retries or 'all'}"


def _cloud_update_apply(kind: str, cands: list, f: dict) -> None:
    """Apply a cloud alias form to EVERY candidate (they are the alias's shape, not
    per-backend). Options go through `parse_options` (the schema) and then the module's
    `options_of` (the same normalization the request builder applies), so what is stored
    is exactly what will be sent — a combination the vendor refuses cannot survive a Save
    and turn up as a 400 on a paid request."""
    mod = adapters.cloud_module(kind)
    ep = (f.get("cloud_endpoint", "") or "").strip()
    ep = ep if ep in mod.ENDPOINTS else mod.ENDPOINTS[0]
    model = (f.get("cloud_model", "") or "").strip()
    dynamic_models = getattr(mod, "DYNAMIC_MODELS", False) or not mod.AI_MODELS
    if dynamic_models:
        if not model:
            error = getattr(mod, "INPUT_ERROR", arliai.ArliAIInput)
            raise error(f"an exact {mod.VENDOR} {'checkpoint' if kind == 'arliai' else 'model id'} is required")
    else:
        model = model if model in mod.AI_MODELS else mod.AI_MODELS[0]
    opts = (mod.read_options(f) if getattr(mod, "read_options", None) else
            cloudtask.parse_options(mod.OPTION_FIELDS, f, mod.OPTION_DEFAULTS))
    # Assign a fresh list; never mutate vendor defaults or invent unsupported formats.
    if mod.FORMATS:
        opts["target_formats"] = [x for x in mod.FORMATS if f.get(f"fmt__{x}")] or ["glb"]
    opts = mod.options_of({mod.KIND: {"endpoint": ep, "options": opts}, "model": model})
    task = "text2img" if kind == "arliai" else (f.get("task", "") or "").strip()
    if getattr(mod, "task_for", None):
        task = mod.task_for(ep, task or cands[0].get("task", ""))
    retries = (f.get("retries", "") or "").strip()
    if getattr(mod, "INPUT_ERROR", None):
        _, retry_err = _int_field(retries, "retries", "try all backends")
        if retry_err:
            raise mod.INPUT_ERROR(retry_err)
    guide_err = store.guide_length_error(str(f.get("guide", "") or ""),
                                         str(f.get("prompt_template", "") or ""))
    if guide_err:
        raise getattr(mod, "INPUT_ERROR", arliai.ArliAIInput)(guide_err)
    cur_guide, cur_tmpl = store.alias_guide(cands)
    for c in cands:
        # a fresh options dict per candidate — one shared object would let a later
        # in-place edit of one candidate rewrite the others
        c[mod.KIND] = {"endpoint": ep, "options": json.loads(json.dumps(opts))}
        c["model"] = model
        c["retries"] = retries
        if task:
            c["task"] = task
    store.set_alias_guide(
        cands,
        str(f.get("guide") or "") if "guide" in f else cur_guide,
        str(f.get("prompt_template") or "") if "prompt_template" in f else cur_tmpl,
    )


async def cloud_update(request: Request):
    """Save a cloud alias (Meshy, Tripo): endpoint + ai model + the admin options, on
    every candidate. Refuses a ComfyUI alias — its fields live in /ui/mapping/update."""
    f = await _form(request)
    alias = (f.get("alias", "") or "").strip()
    cands = store.get(alias) if alias else []
    kind = adapters.cloud_kind(cands[0]) if cands else None
    if not kind:
        raise HTTPException(404, "cloud alias not found")
    mod = adapters.cloud_module(kind)
    input_error = getattr(mod, "INPUT_ERROR", arliai.ArliAIInput)
    try:
        _cloud_update_apply(kind, cands, f)
    except input_error as e:
        return await _mapping_view({"sub": "media", "edit": alias}, status=400,
                                   detail=_cloud_editor(kind, alias, cands, err=str(e), raw=f))
    alias, taken = _rename_gen_alias(alias, f)
    store.upsert(alias, cands)
    logger.info(f"ui: updated {kind} alias '{alias}' "
                f"({cands[0][kind]['endpoint']}, {cands[0]['model']})")
    return RedirectResponse(_saved_url(alias, taken), status_code=303)


async def delete(request: Request):
    alias = request.query_params.get("alias", "").strip()
    if alias:
        store.delete(alias)
        jobs.delete_profile_alias(alias)
    return RedirectResponse("/ui/aliases?sub=media", status_code=303)


async def copy(request: Request):
    alias = _qp(request, "alias")
    cands = store.get(alias)
    if not cands:
        return RedirectResponse("/ui/aliases?sub=media", status_code=303)
    new = f"{alias}-copy"
    i = 2
    while store.get(new):
        new, i = f"{alias}-copy{i}", i + 1
    store.upsert(new, json.loads(json.dumps(cands)))     # deep copy of the candidate(s)
    logger.info(f"ui: copied alias '{alias}' → '{new}'")
    return RedirectResponse(f"/ui/aliases?edit={_q(new)}", status_code=303)


# ── Tab: Playground ─────────────────────────────────────────────────────────────

# Uploaded inputs stick across generations: stashed in memory PER USER as
# {param: (filename, bytes)} so the file-input (which the browser can't pre-fill)
# doesn't have to be re-picked each time — and so switching the model keeps them:
# same-named slots carry over to the new alias (generate() filters to the alias's
# actual slots). A new upload replaces; the "clear" checkbox drops it. Lost on
# restart. The filename rides along because a MESH's type lives in its extension
# alone (a .fbx and a .glb are both "some binary"); images carry theirs in the bytes.
_pg_images: dict = {}


def _pg_is_image(data) -> bool:
    """A stash entry is an IMAGE (vs. a mesh/audio/video file) by its magic bytes —
    the stash key cannot tell (a slot named `image` may come from any alias)."""
    b = bytes(data or b"")[:12]
    return (b[:8] == b"\x89PNG\r\n\x1a\n" or b[:2] == b"\xff\xd8" or b[:4] == b"GIF8"
            or (b[:4] == b"RIFF" and b[8:12] == b"WEBP"))


_HEIF_BRANDS = (b"heic", b"heix", b"hevc", b"hevx", b"heim", b"heis", b"mif1", b"msf1")


def _is_heif(data) -> bool:
    """A HEIC/HEIF photo (a phone camera's default) by its ISO-BMFF `ftyp` brand."""
    b = bytes(data or b"")[:12]
    return len(b) == 12 and b[4:8] == b"ftyp" and b[8:12] in _HEIF_BRANDS


def _heif_to_jpeg(data: bytes, max_side: int = 2048) -> Optional[bytes]:
    """HEIC → JPEG (EXIF-upright, longest side `max_side`, quality 92), or None when it
    cannot be read. Blocking — call it in a worker thread. Neither browsers (most) nor
    ComfyUI nor plain PIL read HEIC, so a kept HEIC was a silent dead input."""
    try:
        import pillow_heif
        from PIL import Image, ImageOps
        pillow_heif.register_heif_opener()
        im = ImageOps.exif_transpose(Image.open(io.BytesIO(data)))
        im = im.convert("RGB")
        im.thumbnail((max_side, max_side))
        out = io.BytesIO()
        im.save(out, "JPEG", quality=92)
        return out.getvalue()
    except Exception:
        return None


def _pg_mask_pairs(cand: Optional[dict]) -> dict:
    """{mask param: source param} of an alias, in the PLAYGROUND's keys (mapping params
    on a ComfyUI alias, public names on a cloud model) — adapters.mask_slots speaks
    public names (labels)."""
    slots = adapters.mask_slots(cand) if cand else {}
    if not slots or adapters.cloud_kind(cand):
        return dict(slots)
    pub2p = {}
    for p, m in (cand.get("mapping") or {}).items():
        pub2p[((m or {}).get("label") or "").strip() or p] = p
    return {pub2p.get(ms, ms): pub2p.get(src, src) for ms, src in slots.items()}


def _pg_slot_sources(stash: dict, slots, pairs: Optional[dict] = None) -> dict:
    """{image slot of the alias: stash key that fills it} — the ONE rule the form's
    "✓ kept" row and generate() share, so what is shown is what is sent.

    Same-named entries fill their slots. Only when NONE of the alias's slots matches by
    name do the kept images fill its slots in stash order (Send to Playground puts a
    job's inputs there in their order): a Multiview job's `input_image_front` then lands
    in Trellis-Low's `input_image`. A single name match turns that off, so a kept image
    never slides into a slot it was not meant for next to a real match.

    `pairs` ({mask slot: source slot}, _pg_mask_pairs) go FIRST: the last mask edit's
    `@source`/`@mask` fill the model's source and mask slots whatever they are named
    (an inpaint alias' `image`/`mask` → wiro's `input_image`/`input_image_mask`). A
    mask slot is filled by name or `@mask` only, and the mask's bytes never fill
    any other slot — a mask in a reference slot goes out as a black/white picture."""
    slots = list(slots or [])
    pairs = {m: s for m, s in (pairs or {}).items() if m in slots}
    mask_bytes = stash.get("@mask", (None, None))[1] if isinstance(stash.get("@mask"), tuple) else None
    out = {}
    for m, s in pairs.items():
        if "@mask" in stash:
            out[m] = "@mask"
        if s in slots and "@source" in stash:
            out[s] = "@source"
    for sl in slots:
        if sl not in out and sl in stash and (sl in pairs or stash[sl][1] != mask_bytes):
            out[sl] = sl
    if out or not slots:
        return out
    spare = [k for k, v in stash.items()
             if not k.startswith("@") and isinstance(v, tuple) and _pg_is_image(v[1])
             and v[1] != mask_bytes]
    return dict(zip([sl for sl in slots if sl not in pairs], spare))


def _pg_edit_rows(rows: list) -> list:
    """The Media Playground's edit mode (`edit=1`): only models that take a mask —
    an alias with a mask role, a catalog model whose convention is known
    (adapters.mask_slots)."""
    out = []
    for row in rows:
        cand = row.get("candidate") if isinstance(row, dict) else None
        if cand is None:
            cand = (store.get(row["id"]) or [None])[0]
        try:
            if cand and adapters.mask_slots(cand):
                out.append(row)
        except Exception:                 # a broken alias is just not an edit model
            continue
    return out

# Mesh uploads the file picker offers, and what a stashed extension means on the
# wire. Deliberately NOT adapters._mime_and_kind: that maps .fbx/.ply to
# application/octet-stream (right for storage, wrong here — the API recovers the
# file's extension from the data-URI MIME, and octet-stream would lose it).
_PG_FILE_ACCEPT = ".glb,.gltf,.obj,.fbx,.stl,.ply"
_PG_FILE_MIME = {"glb": "model/gltf-binary", "gltf": "model/gltf+json", "obj": "model/obj",
                 "stl": "model/stl", "ply": "model/ply", "fbx": "model/fbx",
                 "mp4": "video/mp4", "webm": "video/webm", "mov": "video/quicktime",
                 "mp3": "audio/mpeg", "wav": "audio/wav", "ogg": "audio/ogg",
                 "wave": "audio/wav", "oga": "audio/ogg",
                 "flac": "audio/flac", "m4a": "audio/mp4", "aac": "audio/aac"}


def _pg_file_mime(name: str) -> str:
    """Data-URI MIME for a stashed mesh, video or audio file, from its extension.
    This preserves the input type when the API reconstructs a filename from the URI.
    """
    return _PG_FILE_MIME.get(os.path.splitext(name or "")[1].lstrip(".").lower(),
                             "application/octet-stream")


_PG_HISTORY_JOBS = 200     # jobs offered by the playground's "from a job…" pickers


# The playground's live tick. While `?job=<id>` is queued/running the page re-fetches
# itself every 2 s (_job_result_html), and only the result column can have changed —
# yet each fetch rebuilt, on the event loop, the model list over every alias and catalog
# model (a price per row) and the artifact picker over the last 200 jobs: tens to
# hundreds of ms per tick in which no stream is forwarded and no request dispatched,
# for as long as one tab watched a video render. A LIVE render therefore reuses those
# two results for `_PG_LIVE_MEMO_S`. A normal render never reads the memo (a just-saved
# alias must be there on the next load) but refreshes it.
_PG_LIVE_MEMO_S = 6.0
_pg_memo: dict = {}                   # key → (expires, value); keys: a handful, fixed
_pg_live = contextvars.ContextVar("pg_live", default=False)


def _pg_cached(key, fn, live: bool):
    now = time.monotonic()
    hit = _pg_memo.get(key)
    if live and hit and hit[0] > now:
        return hit[1]
    val = fn()
    _pg_memo[key] = (now + _PG_LIVE_MEMO_S, val)
    return val


def _pg_model_rows(kind: str, live: bool, build=None) -> list:
    """`_media_models(kind)` through the live memo — as COPIES: a render may annotate
    its rows, and that must not reach the next one."""
    rows = _pg_cached(("models", kind), lambda: (build or _media_models)(kind), live)
    return [dict(r) for r in rows]


def _pg_history_opts() -> dict:
    """{"image": [(value, label, thumb url)…], "file": […]} — every artifact of the
    recent jobs, newest first, as picker options (thumb url only for images, else ""). `value` is "<job>:r:<n>" (a result) or
    "<job>:i:<n>" (a stored input image); generate() resolves it back to bytes.

    An image slot may take any earlier image — a result OR another job's reference
    input (re-running the same picture against a second alias is the common case);
    a mesh param takes result FILES (glb/fbx/…), which is what a mesh stage produces."""
    out = {"image": [], "file": []}
    for j in jobs.recent_artifacts(limit=_PG_HISTORY_JOBS):
        when = time.strftime("%m-%d %H:%M", time.localtime(int(j.get("created") or 0)))
        # the short job id is in the label so it can be READ next to the Jobs tab; the
        # search box matches the full id too (it is the option value's prefix)
        head = f"{when} {str(j['id'])[:8]} {j.get('alias') or '?'}"
        for r in j["results"]:
            kind = r.get("kind")
            if kind in out or kind in ("video", "audio"):
                out[kind if kind in out else "file"].append(
                    (f"{j['id']}:r:{r['n']}", f"{head} · #{r['n']} {r.get('name') or ''}",
                     f"/ui/playground/result/{j['id']}/{r['n']}" if kind == "image" else ""))
        for i in j["inputs"]:
            out["image"].append((f"{j['id']}:i:{i['n']}",
                                 f"{head} · in#{i['n']} {i.get('slot') or i.get('filename') or ''}",
                                 f"/ui/job/{j['id']}/input/{i['n']}"))
    return out


def _pg_history_blob(ref: str):
    """A picked "<job>:r|i:<n>" → (filename, bytes), or None when the artifact is gone
    (TTL pruning deletes a job's files while the row still lists them)."""
    jid, _, rest = (ref or "").partition(":")
    which, _, ns = rest.partition(":")
    if which not in ("r", "i") or not ns.isdigit():
        return None
    n = int(ns)
    p = jobs.result_path(jid, n) if which == "r" else jobs.input_path(jid, n)
    if not p:
        return None
    try:
        with open(p[0], "rb") as fh:
            data = fh.read()
    except OSError:
        return None
    # a result's original name (mesh.glb) if it has one, else the on-disk name —
    # either way the EXTENSION is what the upload's mime is derived from
    name = (p[2] if which == "r" and len(p) > 2 and p[2] else os.path.basename(p[0]))
    return name, data


def _drawn_param(param: str, m: Optional[dict]) -> bool:
    """A request field the gateway DRAWS when the request leaves it blank: 🎲, or the
    auto-seed param (named or labelled `seed`, as adapters._build_prompt finds it)."""
    m = m or {}
    return (bool(m.get("random")) or param == "seed"
            or (m.get("label") or "").strip().lower() == "seed")


def _alias_defaults(cand: dict) -> dict:
    """Default value per request param, read from the workflow at the mapped node.
    A drawn param has none: the playground would prefill the workflow's value and SEND
    it, so every playground run used that one seed while the API drew a fresh one."""
    wf = cand.get("workflow_json") or {}
    out = {}
    for param, m in (cand.get("mapping") or {}).items():
        if _drawn_param(param, m):
            continue
        v = (wf.get(m.get("node"), {}).get("inputs") or {}).get(m.get("field"))
        if v is not None and not isinstance(v, list):
            out[param] = v
    return out


# Model switch in the Media Playground (pgSwitch sends ?from=<old model>): a field only
# rides along when the user changed it away from the OLD model's default, and a
# model-bound field never does — an untouched Turbo "steps 8", a Flux LoRA in a Qwen
# workflow or Ideogram's magic prompt switched off by Qwen's default all failed
# silently. tests/test_pg_switch_carry.py.
_PG_MODEL_BOUND = re.compile(
    r"^(?:.*steps?|.*cfg.*|guidance.*|.*_guidance|sampler.*|scheduler.*|denoise|shift"
    r"|lora_.*|strength(?:_.*)?|use_magic_prompt|use_prompt_upsampler|.*megapixels"
    r"|resolution|value(?:_\d+)?|.*_tokens)$")


def _pg_carries(param: str, value: str, old_default) -> bool:
    """Does a switch keep `value` for `param`? Never for a model-bound field; else
    only when it differs from the old model's default (blank never rides)."""
    if value == "" or _PG_MODEL_BOUND.match(param):
        return False
    if old_default is None or old_default == "":
        return True
    if isinstance(old_default, bool):
        return (value.lower() in ("true", "1", "on")) != old_default
    if isinstance(old_default, (int, float)):
        try:
            return float(value) != float(old_default)
        except (TypeError, ValueError):
            return True
    return value != str(old_default)


def _pg_param_defaults(cand: Optional[dict]) -> dict:
    """{public param: default} of a candidate — workflow defaults, or a cloud alias's
    field table."""
    if not cand:
        return {}
    if adapters.cloud_kind(cand):
        pf, _, _ = adapters.public_fields(cand)
        return {x["name"]: x.get("default") for x in pf}
    return _alias_defaults(cand)


def _pg_switch_vals(qp, cand: Optional[dict], pnames: list, models: Optional[list] = None) -> dict:
    """The form value per param: the URL's p__<param>, else the alias's default. After a
    model switch (`from` names another model) only what _pg_carries keeps is taken
    from the URL; without `from` (Send to Playground, the post-Generate redirect)
    every value lands as before."""
    defaults = _alias_defaults(cand) if cand else {}
    frm, model = qp.get("from", ""), qp.get("model", "")
    old = None
    if frm and frm != model:
        oc = _media_candidate(frm, models) if models else _media_candidate(frm)
        old = _pg_param_defaults(oc)
    out = {}
    for p in pnames:
        q = qp.get(f"p__{p}", "")
        if old is not None and not _pg_carries(p, q, old.get(p)):
            q = ""
        out[p] = q if q != "" else ("" if defaults.get(p) is None else str(defaults[p]))
    return out


def _catalog_modality(row: dict) -> str:
    """A direct catalog row's media type (`images`/`image`, `video`, `3d`, `audio`, …)."""
    cand = row.get("candidate") or {}
    kind = adapters.cloud_kind(cand)
    mod = adapters.cloud_module(kind) if kind else None
    endpoint = row.get("endpoint", "")
    return mod.generation_type(endpoint) if getattr(mod, "generation_type", None) else endpoint


def _catalog_image_models() -> list:
    """Composite accounts' (NanoGPT, Venice) image catalogs as `_models_table` rows:
    bare model id → the accounts that list it (a bare id resolves across all of them)."""
    hosts: dict[str, list] = {}
    for row in _generation_models():
        if _catalog_modality(row) not in ("images", "image"):
            continue
        cand = row.get("candidate") or {}
        hosts.setdefault(cand.get("model") or row["id"], []).append(
            {"backend": row.get("backend", ""), "healthy": not cand.get("unavailable")})
    return [{"model": m, "hosts": h} for m, h in sorted(hosts.items(), key=lambda kv: kv[0].lower())]


def _media_models(kind: str = "media") -> list:
    """Stored aliases win collisions with healthy, directly callable catalog IDs."""
    backend_meta = {(b["name"], adapters.backend_kind(b)): b
                    for b in _gateway_info().get("backends", [])
                    if b.get("type") in adapters.GEN_TYPES}
    stored = store.list_aliases()           # read ONCE: also feeds every row's price below
    rows = [{"id": name, "name": name, "group": "Aliases",
             # Provider filter: only backends that are switched ON — a disabled one would
             # offer aliases that cannot run there (a down-but-enabled one stays: outages
             # are temporary, the list must not jump with every health poll).
             "providers": sorted({str(c.get("backend")) for c in candidates
                                  if (backend_meta.get((c.get("backend"), adapters.cand_kind(c))) or {})
                                  .get("enabled", False)}),
             "model_types": sorted(set().union(*(model_kinds.generation_types(c) for c in candidates))),
             "billing_marker": _billing_marker([
                 _backend_billing(backend_meta.get((c.get("backend"), adapters.cand_kind(c)), {}))
                 or ({"state": "unknown"} if adapters.cloud_kind(c) == "venice" else None)
                 for c in candidates])}
            for name, candidates in stored.items()]
    seen = {row["id"] for row in rows}
    direct = {}
    modalities = {"images": "Images", "image": "Images", "video": "Video", "3d": "3D",
                  "audio": "Audio", "tts": "Speech", "asr": "Transcription"}
    modality = _catalog_modality
    order = {"images": 0, "image": 0, "video": 1, "3d": 2, "audio": 3, "tts": 4, "asr": 5}
    for row in sorted(_generation_models(), key=lambda r: (
            str(r.get("backend", "")).lower(), order.get(modality(r), 6),
            str(r.get("endpoint", "")), str(r.get("name", r.get("id", ""))).lower())):
        kinds = model_kinds.generation_types(row.get("candidate") or row)
        if row.get("id") in direct:
            existing = direct[row["id"]]
            existing["model_types"] = sorted(set(existing["model_types"]) | kinds)
            continue
        if row.get("id") and row["id"] not in seen:
            rows.append({**row, "model_types": sorted(kinds),
                         "providers": [str(row["backend"])] if row.get("backend") else [],
                         "group": str(row.get("backend", "")) + " · "
                         + modalities.get(modality(row), str(row.get("endpoint", "")))})
            direct[row["id"]] = rows[-1]
    wanted = model_kinds.MEDIA_TYPES if kind == "media" else {kind}
    out = [row for row in rows if wanted.intersection(row["model_types"])]
    for row in out:
        row["price"] = _media_price(row["id"], stored)
        row["price_label"] = _media_price_short(row["price"])
    return out

_MEDIA_KIND_OPTIONS = [("media", "All media"), ("image", "Images"), ("video", "Video"),
                       ("3d", "3D"), ("audio", "Audio"), ("tts", "Speech"),
                       ("asr", "Transcription")]


def _media_kind(value) -> str:
    return value if value in dict(_MEDIA_KIND_OPTIONS) else "media"


def _media_providers(rows: list) -> list:
    """(provider, model count) over a model list — the Media Playground's provider
    filter. A provider is a backend; an alias counts under every backend it can run on."""
    counts: dict = {}
    for row in rows:
        for p in row.get("providers") or ():
            counts[p] = counts.get(p, 0) + 1
    return sorted(counts.items(), key=lambda kv: kv[0].lower())


def _media_by_provider(rows: list, provider: str) -> tuple[list, str]:
    """(rows on `provider`, the provider actually applied). An unknown provider — gone
    since the link was made, or not offering this model type — filters nothing rather
    than leaving an empty picker."""
    if provider and any(provider == p for p, _n in _media_providers(rows)):
        return [r for r in rows if provider in (r.get("providers") or ())], provider
    return rows, ""



def _media_candidate(model: str, models: Optional[list] = None) -> Optional[dict]:
    # The live callback enriches aliases with the currently selected model's schema.
    current = _generation_candidate(model)
    if current:
        return current
    stored = store.get(model)
    if stored:
        return stored[0]
    return next((row.get("candidate") for row in
                 (models if models is not None else _generation_models())
                 if row.get("id") == model), None)


_PG_MODEL_JS = """<script>(function(){
var select=document.querySelector('[data-pg-model] select');
if(!select||select.hidden)return;
var root=select.parentNode,input=document.createElement('input'),list=document.createElement('div');
input.type='text';input.id='pg-model-input';input.autocomplete='off';
input.setAttribute('role','combobox');input.setAttribute('aria-label','Model');
input.setAttribute('aria-autocomplete','list');input.setAttribute('aria-expanded','false');
input.setAttribute('aria-controls','pg-model-options');
input.placeholder='Search models…';
list.id='pg-model-options';list.className='pg-model-list';list.hidden=true;
list.setAttribute('role','listbox');list.setAttribute('aria-label','Models');
root.appendChild(input);root.appendChild(list);select.hidden=true;
var active=-1,visible=[];
function restore(){
 input.value=select.selectedIndex<0?'':select.options[select.selectedIndex].text;
}
function close(){
 list.hidden=true;input.setAttribute('aria-expanded','false');
 input.removeAttribute('aria-activedescendant');restore();
}
function highlight(index){
 active=index;
 var rows=list.querySelectorAll('[role=option]');
 for(var i=0;i<rows.length;i++)rows[i].setAttribute('aria-selected',i===active?'true':'false');
 if(rows[active]){
  input.setAttribute('aria-activedescendant',rows[active].id);
  rows[active].scrollIntoView({block:'nearest'});
 }else input.removeAttribute('aria-activedescendant');
}
function show(query){
 list.replaceChildren();visible=[];active=-1;
 var needle=query.toLowerCase(),lastGroup=null;
 for(var i=0;i<select.options.length;i++){
  var option=select.options[i],group=option.parentNode.label||'';
  if(option.disabled||(option.text+' '+option.value+' '+group).toLowerCase().indexOf(needle)<0)continue;
  if(group!==lastGroup){
   var heading=document.createElement('div');heading.className='pg-model-group';
   heading.setAttribute('role','presentation');heading.textContent=group;list.appendChild(heading);
   lastGroup=group;
  }
  var row=document.createElement('div');row.id='pg-model-option-'+i;
  row.setAttribute('role','option');row.setAttribute('data-index',visible.length);
  row.setAttribute('aria-selected','false');row.textContent=option.text;
  visible.push(option);list.appendChild(row);
 }
 if(!visible.length){
  var empty=document.createElement('div');empty.className='pg-model-empty';
  empty.setAttribute('role','status');empty.textContent='No matching models';list.appendChild(empty);
 }
 list.hidden=false;input.setAttribute('aria-expanded','true');highlight(-1);
}
function choose(index){
 var option=visible[index];if(!option)return;
 var changed=select.value!==option.value;select.value=option.value;close();
 if(changed)select.dispatchEvent(new Event('change',{bubbles:true}));
}
input.addEventListener('focus',function(){show('');input.select();});
input.addEventListener('click',function(){if(list.hidden){show('');input.select();}});
input.addEventListener('input',function(){show(input.value);});
input.addEventListener('blur',close);
input.addEventListener('keydown',function(e){
 if(e.key==='Escape'){e.preventDefault();close();return;}
 if(e.key==='Tab'){close();return;}
 if(e.key==='Enter'){e.preventDefault();if(!list.hidden)choose(active);return;}
 if(e.key!=='ArrowDown'&&e.key!=='ArrowUp')return;
 e.preventDefault();if(list.hidden)show('');
 if(visible.length)highlight((active+(e.key==='ArrowDown'?1:active<0?0:-1)+visible.length)%visible.length);
});
list.addEventListener('mousedown',function(e){e.preventDefault();});
list.addEventListener('click',function(e){
 var row=e.target.closest('[data-index]');if(row)choose(Number(row.getAttribute('data-index')));
});
restore();
})();</script>"""


# The "(from a job…)" pickers of the Media Playground: the same search-box pattern as
# the model picker (the hidden <select> stays the form value), matching the option
# text AND value — the value starts with the full job id, so a pasted id finds it.
# An image pick shows a small thumbnail (option data-src) that links to full size.
# Image cards (_playground_form.img_card): a picked file or job artifact shows in the
# card AT ONCE, before anything is posted; "✕ Remove" empties the card and enables its
# hidden clear__<param>. Delegated listeners on document, installed once (gwPgCard), so
# cards a live morph brings in need no re-binding.
_PG_CARD_JS = """<script>(function(){
if(window.gwPgCard)return;window.gwPgCard=1;
function card(el){while(el&&!(el.classList&&el.classList.contains('pg-card')))el=el.parentNode;return el;}
function show(c,src,note){
 var im=c.querySelector('.pg-card-prev');
 if(src){im.src=src;im.hidden=false;}else{im.removeAttribute('src');im.hidden=true;}
 var s=c.querySelector('.pg-card-src');if(s)s.textContent=note||'';
 var st=c.querySelector('.pg-card-st');
 if(st)st.innerHTML=src?'<span class="badge ok">✓ will be sent</span>':'<span class="muted">empty</span>';
 c.dispatchEvent(new CustomEvent('pg-card-image',{bubbles:true}));
}
function clearFlag(c,on){var cl=c.querySelector('input[name^="clear__"]');if(cl)cl.disabled=!on;}
document.addEventListener('change',function(e){
 var t=e.target,c=card(t);if(!c)return;
 if(t.closest&&t.closest('.pg-mask-tools'))return;    /* a mask file is not the picture */
 if(t.type==='file'&&t.files&&t.files[0]){
  var f=t.files[0],r=new FileReader();
  r.onload=function(){show(c,r.result,'new upload · '+f.name);};r.readAsDataURL(f);clearFlag(c,false);
 }else if(t.tagName==='SELECT'&&t.name.indexOf('hist__')===0){
  var o=t.options[t.selectedIndex],s=o?o.getAttribute('data-src'):'';
  if(s){show(c,s,'from job · '+o.text);clearFlag(c,false);}
 }
});
document.addEventListener('click',function(e){
 var b=e.target.closest?e.target.closest('[data-pg-remove]'):null;if(!b)return;
 var c=card(b);if(!c)return;
 var fi=c.querySelector('input[type=file]');if(fi)fi.value='';
 var se=c.querySelector('select[name^="hist__"]');if(se)se.selectedIndex=0;
 var hi=c.querySelector('[data-pg-hist] input[type=text]');if(hi)hi.value='';
 show(c,'','removed — not sent');clearFlag(c,true);
});
})();</script>"""

# The mask brush on a source card (_playground_form.mask_parts). The mask is a canvas
# over the preview at the picture's NATURAL size, red strokes at 45 %; on submit it goes
# out as a black/white PNG data URL in maskdata__<slot> (white = change). Untouched →
# nothing is sent and a kept mask stays; painted empty → clear__<slot>. A new source
# picture clears the mask (it belonged to the old one). Delegated listeners, installed
# once (gwPgMask); the card is data-live-skip so the 2 s live tick never replaces it.
_PG_MASK_JS = """<script>(function(){
if(window.gwPgMask)return;window.gwPgMask=1;
function card(el){while(el&&!(el.classList&&el.classList.contains('pg-card')))el=el.parentNode;return el;}
function st(c){if(!c._m)c._m={tool:'paint',down:false,touched:false,opened:false};return c._m;}
function cv(c){return c.querySelector('.pg-mask-cv');}
function fit(c){
 var im=c.querySelector('.pg-card-prev'),v=cv(c);
 if(!im||im.hidden||!im.naturalWidth)return false;
 if(v.width!==im.naturalWidth||v.height!==im.naturalHeight){v.width=im.naturalWidth;v.height=im.naturalHeight;}
 return true;
}
function loadKept(c){
 var src=c.getAttribute('data-mask-src');if(!src)return;
 var img=new Image();
 img.onload=function(){
  var v=cv(c);if(!fit(c))return;
  var t=document.createElement('canvas');t.width=v.width;t.height=v.height;
  var tx=t.getContext('2d');tx.drawImage(img,0,0,v.width,v.height);
  var d=tx.getImageData(0,0,v.width,v.height),p=d.data;
  for(var i=0;i<p.length;i+=4){var on=(p[i]+p[i+1]+p[i+2])/3>=128&&p[i+3]>=128;p[i]=255;p[i+1]=0;p[i+2]=0;p[i+3]=on?255:0;}
  v.getContext('2d').putImageData(d,0,0);
 };
 img.src=src;
}
function whenLoaded(c,fn){
 var im=c.querySelector('.pg-card-prev');
 if(im.complete&&im.naturalWidth)fn();else im.addEventListener('load',fn,{once:true});
}
function toggle(c){
 var im=c.querySelector('.pg-card-prev');
 if(!im||im.hidden){alert('Pick an image first, then paint its mask.');return;}
 var tools=c.querySelector('.pg-mask-tools'),v=cv(c),on=v.hidden;
 v.hidden=!on;tools.hidden=!on;
 if(on&&!st(c).opened){st(c).opened=true;whenLoaded(c,function(){fit(c);loadKept(c);});}
}
function pos(v,e){var r=v.getBoundingClientRect();return{x:(e.clientX-r.left)*v.width/r.width,y:(e.clientY-r.top)*v.height/r.height,s:v.width/r.width};}
function dot(c,e){
 var v=cv(c),s=st(c),p=pos(v,e),x=v.getContext('2d');
 var r=(Number(c.querySelector('[data-pg-brush]').value)||48)/2*p.s;
 x.globalCompositeOperation=s.tool==='erase'?'destination-out':'source-over';
 x.fillStyle='#f00';x.strokeStyle='#f00';x.lineWidth=2*r;x.lineCap='round';
 if(s.last){x.beginPath();x.moveTo(s.last.x,s.last.y);x.lineTo(p.x,p.y);x.stroke();}
 x.beginPath();x.arc(p.x,p.y,r,0,Math.PI*2);x.fill();s.last=p;s.touched=true;
}
function isCv(t){return t&&t.classList&&t.classList.contains('pg-mask-cv');}
document.addEventListener('pointerdown',function(e){
 if(!isCv(e.target))return;var c=card(e.target);e.preventDefault();
 e.target.setPointerCapture(e.pointerId);st(c).down=true;st(c).last=null;dot(c,e);
});
document.addEventListener('pointermove',function(e){if(isCv(e.target)){var c=card(e.target);if(st(c).down)dot(c,e);}});
document.addEventListener('pointerup',function(e){var c=card(e.target);if(c&&c._m){c._m.down=false;c._m.last=null;}});
document.addEventListener('click',function(e){
 var t=e.target,c=card(t);if(!c||!c.hasAttribute('data-mask-slot')||!t.closest)return;
 if(t.closest('[data-pg-mask]')){toggle(c);return;}
 var tool=t.closest('[data-pg-tool]');
 if(tool){
  st(c).tool=tool.getAttribute('data-pg-tool');
  var bs=c.querySelectorAll('[data-pg-tool]');
  for(var i=0;i<bs.length;i++)bs[i].setAttribute('aria-pressed',bs[i]===tool?'true':'false');
  return;
 }
 var v=cv(c),x=v.getContext('2d');
 if(t.closest('[data-pg-mclear]')){x.clearRect(0,0,v.width,v.height);st(c).touched=true;return;}
 if(t.closest('[data-pg-minvert]')){
  var d=x.getImageData(0,0,v.width,v.height),p=d.data;
  for(var j=0;j<p.length;j+=4){p[j]=255;p[j+1]=0;p[j+2]=0;p[j+3]=p[j+3]>=128?0:255;}
  x.putImageData(d,0,0);st(c).touched=true;
 }
});
document.addEventListener('pg-card-image',function(e){
 var c=e.target;if(!c.hasAttribute||!c.hasAttribute('data-mask-slot'))return;
 var v=cv(c);v.getContext('2d').clearRect(0,0,v.width,v.height);st(c).touched=true;
 var im=c.querySelector('.pg-card-prev');
 if(im.hidden){v.hidden=true;c.querySelector('.pg-mask-tools').hidden=true;}
 else whenLoaded(c,function(){fit(c);});
});
document.addEventListener('submit',function(e){
 var cs=e.target.querySelectorAll?e.target.querySelectorAll('.pg-card[data-mask-slot]'):[];
 for(var k=0;k<cs.length;k++){
  var c=cs[k];if(!c._m||!c._m.touched)continue;
  var v=cv(c),slot=c.getAttribute('data-mask-slot');
  var ta=c.querySelector('textarea[name="maskdata__'+slot+'"]'),cl=c.querySelector('input[name="clear__'+slot+'"]');
  var d=v.getContext('2d').getImageData(0,0,v.width,v.height),p=d.data,any=false;
  for(var i=0;i<p.length;i+=4){var on=p[i+3]>=128;if(on)any=true;p[i]=p[i+1]=p[i+2]=on?255:0;p[i+3]=255;}
  if(!any){ta.value='';if(cl)cl.disabled=false;continue;}
  var t=document.createElement('canvas');t.width=v.width;t.height=v.height;t.getContext('2d').putImageData(d,0,0);
  ta.value=t.toDataURL('image/png');if(cl)cl.disabled=true;
 }
},true);
})();</script>"""

_PG_HIST_JS = """<script>(function(){
var boxes=document.querySelectorAll('[data-pg-hist]');
for(var b=0;b<boxes.length;b++)enhance(boxes[b],b);
function enhance(root,k){
var select=root.querySelector('select');
if(!select||select.hidden)return;
var input=document.createElement('input'),list=document.createElement('div'),
 link=document.createElement('a'),img=document.createElement('img');
input.type='text';input.autocomplete='off';input.id='pg-hist-input-'+k;
input.setAttribute('role','combobox');input.setAttribute('aria-label','From a job');
input.setAttribute('aria-autocomplete','list');input.setAttribute('aria-expanded','false');
input.setAttribute('aria-controls','pg-hist-options-'+k);
input.placeholder='(from a job…) search job id, alias, name';
list.id='pg-hist-options-'+k;list.className='pg-model-list';list.hidden=true;
list.setAttribute('role','listbox');list.setAttribute('aria-label','Job artifacts');
link.className='pg-hist-thumb';link.target='_blank';link.rel='noopener';link.hidden=true;
img.alt='picked image';img.loading='lazy';link.appendChild(img);
root.appendChild(input);root.appendChild(list);root.appendChild(link);select.hidden=true;
var active=-1,visible=[];
function restore(){
 var o=select.selectedIndex>0?select.options[select.selectedIndex]:null;
 input.value=o?o.text:'';
 var src=o?o.getAttribute('data-src'):'';
 if(src){if(img.getAttribute('src')!==src)img.src=src;link.href=src;link.hidden=false;}
 else{link.hidden=true;img.removeAttribute('src');}
}
function close(){
 list.hidden=true;input.setAttribute('aria-expanded','false');
 input.removeAttribute('aria-activedescendant');restore();
}
function highlight(index){
 active=index;
 var rows=list.querySelectorAll('[role=option]');
 for(var i=0;i<rows.length;i++)rows[i].setAttribute('aria-selected',i===active?'true':'false');
 if(rows[active]){
  input.setAttribute('aria-activedescendant',rows[active].id);
  rows[active].scrollIntoView({block:'nearest'});
 }else input.removeAttribute('aria-activedescendant');
}
function show(query){
 list.replaceChildren();visible=[];active=-1;
 var words=query.toLowerCase().split(/\\s+/).filter(Boolean);
 for(var i=0;i<select.options.length;i++){
  var option=select.options[i],hay=(option.text+' '+option.value).toLowerCase(),hit=true;
  for(var w=0;w<words.length;w++)if(hay.indexOf(words[w])<0){hit=false;break;}
  if(!hit)continue;
  var row=document.createElement('div');row.id='pg-hist-'+k+'-option-'+i;
  row.setAttribute('role','option');row.setAttribute('data-index',visible.length);
  row.setAttribute('aria-selected','false');row.textContent=option.text;
  visible.push(option);list.appendChild(row);
 }
 if(!visible.length){
  var empty=document.createElement('div');empty.className='pg-model-empty';
  empty.setAttribute('role','status');empty.textContent='No matching job artifacts';
  list.appendChild(empty);
 }
 list.hidden=false;input.setAttribute('aria-expanded','true');highlight(-1);
}
function choose(index){
 var option=visible[index];if(!option)return;
 var changed=select.value!==option.value;select.value=option.value;close();
 if(changed)select.dispatchEvent(new Event('change',{bubbles:true}));
}
input.addEventListener('focus',function(){show('');input.select();});
input.addEventListener('click',function(){if(list.hidden){show('');input.select();}});
input.addEventListener('input',function(){show(input.value);});
input.addEventListener('blur',close);
input.addEventListener('keydown',function(e){
 if(e.key==='Escape'){e.preventDefault();close();return;}
 if(e.key==='Tab'){close();return;}
 if(e.key==='Enter'){e.preventDefault();if(!list.hidden)choose(active);return;}
 if(e.key!=='ArrowDown'&&e.key!=='ArrowUp')return;
 e.preventDefault();if(list.hidden)show('');
 if(visible.length)highlight((active+(e.key==='ArrowDown'?1:active<0?0:-1)+visible.length)%visible.length);
});
list.addEventListener('mousedown',function(e){e.preventDefault();});
list.addEventListener('click',function(e){
 var row=e.target.closest('[data-index]');if(row)choose(Number(row.getAttribute('data-index')));
});
restore();
}
})();</script>"""

def _playground_form(aliases: list, vals: dict, cand: Optional[dict], oi: Optional[dict] = None,
                     kept: Optional[dict] = None, providers: Optional[list] = None) -> str:
    """`kept` is the user's upload stash ({param: (filename, bytes)}) — membership drives
    the '✓ kept' badge, the name is shown for mesh uploads (which one is loaded?).
    `providers` = (backend, model count) over the UNFILTERED list of this model type —
    the provider filter above the model picker (`aliases` is already filtered)."""
    v = lambda k: str(vals.get(k) if vals.get(k) is not None else "")
    # Job-artifact picker options, loaded AT MOST ONCE per render (one SELECT) and only
    # when a row actually needs them — a text-only alias must not pay for the query.
    hist_cache: list = []

    def hist(param: str, kind: str) -> str:
        if not hist_cache:
            hist_cache.append(_pg_cached(("hist",), _pg_history_opts, _pg_live.get()))
        # A plain <select> stays the form value (hist__<param>); _PG_HIST_JS turns it
        # into a search box (job id / alias / name) plus a thumbnail of the picked image.
        # data-live-skip: a live morph must not strip the enhanced picker back out.
        opts = '<option value="">(from a job…)</option>' + "".join(
            f'<option value="{_esc(val)}"' + (f' data-src="{_esc(src)}"' if src else "")
            + f'>{_esc(lbl)}</option>' for val, lbl, src in hist_cache[0][kind])
        return (f'<div class="pg-model pg-hist" data-pg-hist data-live-skip>'
                f'<select name="hist__{_esc(param)}">{opts}</select></div>')

    def kept_badge(param: str, show_name: bool = False, src: str = "") -> str:
        # `src` = the stash key that fills an IMAGE slot (_pg_slot_sources) — then the
        # row shows that picture as a thumbnail, like a history pick does, plus the slot
        # it was kept from when that is another one. Clear always names THIS slot.
        name = (kept or {}).get(src or param)
        thumb = ""
        if src and isinstance(name, tuple) and _pg_is_image(name[1]):
            url = (f"/ui/playground/kept/{_q(src)}?v="
                   f"{hashlib.sha1(bytes(name[1])).hexdigest()[:12]}")
            thumb = (f'<div><a class="pg-hist-thumb pg-kept" href="{url}" target="_blank" rel="noopener">'
                     f'<img src="{url}" alt="kept image" loading="lazy"></a></div>')
        name = name[0] if isinstance(name, tuple) else ""
        return (' <span class="badge ok">✓ kept</span>'
                + (f' <span class="muted">{_esc(name)}</span>' if show_name and name else "")
                + (f' <span class="muted">from {_esc(src)}</span>' if src and src != param else "")
                + ' <label class="muted" style="font-weight:normal">'
                  f'<input type="checkbox" name="clear__{_esc(param)}"> clear</label>' + thumb)
    pairs = _pg_mask_pairs(cand)                  # {mask param: source param}
    mask_of = {s: mp for mp, s in pairs.items()}

    def mask_parts(mp: str) -> tuple:
        # (status badge, card attributes, tools row, canvas, hidden fields) of the mask
        # that belongs to this card's image — the mask slot has no card of its own.
        mk = (kept or {}).get(mp)
        murl = ""
        if isinstance(mk, tuple) and _pg_is_image(mk[1]):
            murl = (f"/ui/playground/kept/{_q(mp)}?v="
                    f"{hashlib.sha1(bytes(mk[1])).hexdigest()[:12]}")
        badge = ' <span class="badge ok">✓ mask</span>' if isinstance(mk, tuple) else ""
        attrs = f' data-mask-slot="{_esc(mp)}"' + (f' data-mask-src="{murl}"' if murl else "")
        b = 'type="button" class="btn secondary sm"'
        tools = (f'<div class="pg-mask-tools" hidden>'
                 f'<label class="muted">brush <input type="range" min="4" max="300" value="48" '
                 f'data-pg-brush></label>'
                 f'<button {b} data-pg-tool="paint" aria-pressed="true">Paint</button>'
                 f'<button {b} data-pg-tool="erase" aria-pressed="false">Erase</button>'
                 f'<button {b} data-pg-mclear>Clear</button>'
                 f'<button {b} data-pg-minvert>Invert</button>'
                 f'<label class="btn secondary sm pg-up">Mask file<input type="file" '
                 f'name="img__{_esc(mp)}" accept="image/png"></label>'
                 '<span class="muted">red = change</span></div>')
        hidden = (f'<textarea name="maskdata__{_esc(mp)}" hidden></textarea>'
                  f'<input type="hidden" name="clear__{_esc(mp)}" value="on" disabled>')
        return badge, attrs, tools, '<canvas class="pg-mask-cv" hidden></canvas>', hidden

    def img_card(param: str, label: str, accept: str, note: str, src: str = "") -> str:
        # One card per image slot (see .pg-card). `src` = the stash key that fills it
        # (_pg_slot_sources) — its picture is the preview, i.e. exactly what is sent.
        # "✕ Remove" enables the hidden clear__<param> (generate() drops the kept one).
        kept_t = (kept or {}).get(src) if src else None
        url = ""
        if isinstance(kept_t, tuple) and _pg_is_image(kept_t[1]):
            url = (f"/ui/playground/kept/{_q(src)}?v="
                   f"{hashlib.sha1(bytes(kept_t[1])).hexdigest()[:12]}")
        prev = (f'<img class="pg-card-prev" src="{url}" alt="{_esc(label)}">' if url else
                f'<img class="pg-card-prev" hidden alt="{_esc(label)}">')
        if isinstance(kept_t, tuple):
            status = '<span class="badge ok">✓ kept</span>'
            srcline = (_esc(kept_t[0]) + (f" · from {_esc(src)}" if src != param else ""))
        else:
            status, srcline = note, ""
        mbadge = mattrs = mtools = mcanvas = mhidden = mbtn = ""
        if param in mask_of:
            mbadge, mattrs, mtools, mcanvas, mhidden = mask_parts(mask_of[param])
            mbtn = '<button type="button" class="btn secondary sm" data-pg-mask>✏ Mask</button>'
        # data-live-skip on EVERY card: the 2 s tick would put `disabled` back on a
        # Removed card's clear__ (its value equals its default, so dirty() misses it)
        # and swap a fresh upload's preview for the kept picture.
        return (f'<div class="pg-card" data-k="img-{_esc(param)}" data-slot="{_esc(param)}"{mattrs} data-live-skip>'
                f'<div class="pg-card-h"><h3 class="pg-card-t">{_esc(label)}</h3>'
                f'<span class="pg-card-st">{status}</span>{mbadge}</div>'
                f'<div class="pg-card-prevbox">{prev}{mcanvas}</div>'
                '<div class="pg-card-acts">'
                f'<label class="btn secondary sm pg-up">Upload<input type="file" '
                f'name="img__{_esc(param)}" accept="{_esc(accept)}"></label>'
                f'{hist(param, "image")}{mbtn}'
                '<button type="button" class="btn secondary sm" data-pg-remove>✕ Remove</button>'
                f'<input type="hidden" name="clear__{_esc(param)}" value="on" disabled>{mhidden}</div>'
                f'{mtools}<div class="pg-card-src muted">{srcline}</div></div>')
    # Keep the grouped select as the form value; enhance it with an inline search picker.
    groups = {}
    for row in aliases:
        row = row if isinstance(row, dict) else {"id": row, "name": row, "group": "Aliases"}
        groups.setdefault(row.get("group", "Aliases"), []).append(row)
    opts = ""
    for group, models in groups.items():
        opts += f'<optgroup label="{_esc(group)}">'
        for row in models:
            model_id, label = row["id"], row.get("name") or row["id"]
            if row.get("candidate") and row["candidate"].get("model") != label:
                label += " (" + str(row["candidate"].get("model", model_id)) + ")"
            marker = row.get("billing_marker") or _billing_marker([row.get("billing")])
            if not marker and adapters.cloud_kind(row.get("candidate") or {}) == "venice":
                marker = "[?]"
            if marker:
                label += " " + marker
            if row.get("price_label"):
                label += " · " + row["price_label"]
            opts += (f'<option value="{_esc(model_id)}"'
                     f'{" selected" if model_id == vals.get("model") else ""}>{_esc(label)}</option>')
        opts += "</optgroup>"
    # Switching models carries same-named scalar controls the user changed (prompt, a
    # chosen size) across; data-from names the model they were typed for (_pg_switch_vals).
    alias_select = (f'<div class="pg-model" data-pg-model data-live-skip>'
                    f'<select name="model" data-from="{_esc(v("model"))}" onchange="pgSwitch(this)">{opts}</select></div>')
    # one input per MAPPED param of the selected alias (dynamic — mirrors the request
    # fields configured in Mapping, in drag-set order). Image-loader fields render as
    # file uploads (img__<param>, empty → 8×8 placeholder); scalars as p__<param>
    # (number when the default is numeric, else text). The label override (else the
    # param name) is what the user sees.
    mapping = (cand.get("mapping") if cand else {}) or {}
    wf = (cand.get("workflow_json") if cand else {}) or {}
    imgset = set(adapters.image_params(wf, mapping))
    img_src = _pg_slot_sources(kept or {}, [p for p in mapping if p in imgset],
                               _pg_mask_pairs(cand))
    defaults = _alias_defaults(cand) if cand else {}
    rows = ""
    # A cloud alias (Meshy, Tripo) has no workflow to read fields off — its public fields
    # are the fixed label table (same source the schema endpoint uses), so they are
    # rendered from adapters.public_fields and the workflow-driven loop below is skipped.
    if cand and adapters.cloud_kind(cand):
        params, images, mfiles = adapters.public_fields(cand)
        img_src = _pg_slot_sources(kept or {}, [i["name"] for i in images], _pg_mask_pairs(cand))
        for x in mfiles:
            # Same row as a ComfyUI mesh param (upload or an earlier job's artifact) —
            # WITHOUT the "path on the backend" field: Meshy/Tripo read the bytes out of
            # the request, there is no backend disk a path could point into.
            acc = ",".join(a if "/" in a or a.startswith(".") else "." + a
                           for a in (x.get("accept") or [])) or _PG_FILE_ACCEPT
            extra = (kept_badge(x["name"], show_name=True) if kept and x["name"] in kept else
                     ' <span class="muted">required</span>' if x.get("required") else "")
            rows += _field(x["name"], f'<input type="file" name="file__{_esc(x["name"])}" '
                                      f'accept="{_esc(acc)}"> {hist(x["name"], "file")}{extra}')
        for i in images:
            if i["name"] in pairs:
                continue                          # a mask is painted on its image's card
            note = ('<span class="muted">required</span>' if i["required"] else
                    '<span class="muted">optional · empty → not sent</span>')
            rows += img_card(i["name"], i["name"], "image/png,image/jpeg", note,
                             img_src.get(i["name"], ""))
        for p in params:
            cur = v(p["name"]) or ("" if p.get("default") in (None, "") else str(p["default"]))
            if p.get("choices"):
                choices = [(str(c).lower(), str(c).lower()) if p["type"] == "bool" else (c, c or "none")
                           for c in p["choices"]]
                if p["type"] == "bool":
                    cur = cur.lower()
                if cur not in [str(c) for c, _ in choices]:
                    choices.insert(0, (cur, cur or "model default"))
                rows += _field(p["name"], _select(f"p__{p['name']}", choices, cur))
            elif p["type"] == "bool":
                if adapters.cloud_kind(cand) in adapters.DYNAMIC_CATALOG_TYPES:
                    rows += _field(p["name"], _select(f"p__{p['name']}",
                                   [("", "model default"), ("true", "true"), ("false", "false")], cur.lower()))
                else:
                    rows += _field(p["name"], _checkbox(f"p__{p['name']}",
                                                      cur.lower() in ("true", "1", "on"), p["name"]))
            elif p["name"] in ("prompt", "negative_prompt"):
                rows += _field(p["name"], _textarea(f"p__{p['name']}", cur, 4), wide=True)
            elif p["type"] in ("int", "float"):
                rows += _field(p["name"], _num_input(f"p__{p['name']}", cur,
                               {"step": 1 if p["type"] == "int" else "any", **p}))
            else:
                rows += _field(p["name"], _inp(f"p__{p['name']}", cur))
        mapping = {}                       # skip the workflow-driven loop below
    for p, m in mapping.items():
        label = (m or {}).get("label") or p
        if p in imgset and p in pairs:
            continue                              # a mask is painted on its image's card
        if p in imgset:
            emode = adapters.slot_empty_mode(m)
            note = ('<span class="muted">required — no placeholder</span>' if emode == "required" else
                    '<span class="muted">empty → loader node disabled</span>' if emode == "disable" else
                    '<span class="muted">empty → 8×8 placeholder</span>')
            rows += img_card(p, label, "image/*", note, img_src.get(p, ""))
        elif adapters.is_file_param(p, m):
            # A mesh param takes a real file (uploaded, or an earlier job's result) —
            # sent as the API's `files`. The old text field stays as the second way in:
            # a path that already exists ON THE BACKEND needs no upload at all. Upload
            # wins over path when both are set (generate() drops the path then).
            extra = kept_badge(p, show_name=True) if kept and p in kept else ""
            rows += _field(label,
                           f'<input type="file" name="file__{_esc(p)}" accept="{_PG_FILE_ACCEPT}"> '
                           f'{hist(p, "file")}{extra}'
                           f'<div style="margin-top:4px">'
                           + _inp(f"p__{p}", v(p), placeholder="…or a path on the backend")
                           + '</div>')
        else:
            dv = defaults.get(p)
            node, field = (m or {}).get("node"), (m or {}).get("field")
            opts = (oi or {}).get((wf.get(node) or {}).get("class_type", ""), {}).get(field)
            if isinstance(dv, bool):
                cur = v(p) or str(dv)
                rows += _field(label, _select(f"p__{p}",
                               [("true", "true"), ("false", "false")],
                               "true" if cur.lower() in ("true", "1", "on") else "false"))
            elif isinstance(opts, list) and opts:       # ANY combo (model, skeleton_template, …) → dropdown
                cur = v(p) or (str(dv) if dv is not None else "")
                o = list(opts)
                if cur and cur not in o:
                    o = [cur] + o
                rows += _field(label, _select(f"p__{p}", o, cur))
            elif _drawn_param(p, m):                     # blank = drawn per job; a value reruns it
                rows += _field(label, _inp(f"p__{p}", v(p), placeholder="🎲 random", typ="number",
                                           step="1"))
            elif isinstance(opts, dict) and opts.get("_num"):    # FLOAT/INT → bounded number input
                cur = v(p) or (str(dv) if dv is not None else "")
                rows += _field(label, _num_input(f"p__{p}", cur, opts))
            elif "prompt" in p.lower():                          # prompt / negative_prompt → multi-line
                rows += _field(label, _textarea(f"p__{p}", v(p), 4), wide=True)
            else:
                typ = "number" if isinstance(dv, (int, float)) and not isinstance(dv, bool) else "text"
                rows += _field(label, _inp(f"p__{p}", v(p), typ=typ))
    rows = rows or "<p class='hint'>This alias has no request fields — add some in Aliases.</p>"
    bk_list = [c.get("backend") for c in (store.get(vals.get("model")) or [])]
    if not bk_list and cand and cand.get("backend"):
        bk_list = [cand["backend"]]
    sel_bk = vals.get("backend", "")
    bk_opts = ('<option value="">(auto · scheduler picks)</option>'
               + "".join(f'<option value="{_esc(b)}"{" selected" if b == sel_bk else ""}>{_esc(b)}</option>'
                         for b in bk_list))
    backend_field = _field("backend", f'<select name="backend">{bk_opts}</select>') if bk_list else ""
    pg_switch_js = ("<script>function pgSwitch(sel){var f=sel.form,"
                    "q='sub=media&type='+encodeURIComponent(f.elements.type.value);"
                    "if(f.elements.provider)q+='&provider='+encodeURIComponent(f.elements.provider.value);"
                    "if(f.elements.edit&&f.elements.edit.checked)q+='&edit=1';"
                    "if(sel.name!=='type')q+='&model='+encodeURIComponent(f.elements.model.value);"
                    "var fr=f.elements.model&&f.elements.model.getAttribute&&f.elements.model.getAttribute('data-from');"
                    "if(fr)q+='&from='+encodeURIComponent(fr);"
                    "f.querySelectorAll('[name^=\"p__\"]').forEach(function(el){"
                    "if(el.value!=='')q+='&'+encodeURIComponent(el.name)+'='+encodeURIComponent(el.value);});"
                    "location.href='/ui/playground?'+q;}</script>")
    unavailable = bool(cand and cand.get("unavailable"))
    generate = ('<button type="submit" disabled>Generate</button>' if unavailable or not aliases
                else _btn("Generate", submit=True))
    notice = ("<p class='hint'>This backend is temporarily unavailable or refreshing its catalog. "
              "The last successful model list remains visible; generation is disabled "
              "until discovery succeeds. Reload this page to check availability.</p>" if unavailable else "")
    if not aliases:
        notice = ("<p class='hint'>No media models are available for this category. "
                  "Choose another type, enable a media backend in <a href='/ui/backends'>Backends</a>, "
                  "or register a workflow in <a href='/ui/aliases?sub=media'>Aliases</a>.</p>")
    category = _select("type", _MEDIA_KIND_OPTIONS, _media_kind(vals.get("type"))).replace(
        "<select ", '<select onchange="pgSwitch(this)" ', 1)
    sel_row = next((r for r in aliases if isinstance(r, dict) and r.get("id") == vals.get("model")), None)
    sel_price = _media_price_long((sel_row or {}).get("price")) if sel_row else ""
    # The price beside Generate: what one click costs. A cloud model without a known
    # price says so — silence would read as "free".
    if sel_row and sel_row.get("price_label"):
        price_chip = f'<span class="pg-price">{_esc(sel_row["price_label"])}</span>'
    elif cand and adapters.cloud_kind(cand):
        price_chip = '<span class="pg-price muted">price unknown</span>'
    else:
        price_chip = ""
    guide_text, tmpl_text = _playground_guide(str(vals.get("model") or ""), cand)
    guide_html = _guide_block(guide_text, tmpl_text, _media_prompt_target(cand))
    # Provider filter: only when there is a choice (two or more backends offer models).
    provider_field = ""
    if providers and len(providers) > 1:
        popts = [("", "all providers")] + [
            (p, f"{p} ({n})") for p, n in providers]
        provider_field = _field("provider", _select("provider", popts, vals.get("provider", "")).replace(
            "<select ", '<select onchange="pgSwitch(this)" ', 1), short=True)
    return ('<form action="/ui/playground/generate" method="post" enctype="multipart/form-data">'
            f'<div class="formbar"><h2>Media Playground</h2>{_M_LINK_PG}{price_chip}{generate}</div>'
            + _field("model type", category, short=True)
            + provider_field
            + _field("model", alias_select)
            + _field("", '<label class="ckbox"><input type="checkbox" name="edit" value="1"'
                         + (" checked" if vals.get("edit") == "1" else "")
                         + ' onchange="pgSwitch(this)">only models that edit with a mask</label>')
            + (f"<p class='hint' id='pgprice'>{_esc(sel_price)}</p>" if sel_price else "")
            + (_BILLING_LEGEND if any(
                row.get("billing_marker") or row.get("billing") is not None
                or adapters.cloud_kind(row.get("candidate") or {}) == "venice"
                for row in aliases if isinstance(row, dict)) else "")
            + guide_html
            + backend_field
            + notice
            + rows
            + '<p class="hint">Uses <code>POST /v1/generations</code>; results update here. '
              'Catalog models need no alias. Reference uploads are kept for the next generation.</p></form>'
            + pg_switch_js + _PG_MODEL_JS + _PG_HIST_JS + _PG_CARD_JS + _PG_MASK_JS)


def _playground_guide(model: str, cand: Optional[dict] = None) -> tuple[str, str]:
    cands = None
    if model and store.is_active():
        try:
            cands = store.get(model)
        except Exception:
            cands = None
    return store.alias_guide(cands or ([cand] if cand else ()))


def _media_prompt_target(cand: Optional[dict]) -> str:
    if not cand:
        return "p__prompt"
    if adapters.cloud_kind(cand):
        params, _, _ = adapters.public_fields(cand)
        names = [p["name"] for p in params]
        if "prompt" in names:
            return "p__prompt"
        if "text" in names:
            return "p__text"
        for n in names:
            if "prompt" in n.lower() and "neg" not in n.lower():
                return f"p__{n}"
        return "p__prompt"
    mapping = cand.get("mapping") or {}
    if "prompt" in mapping:
        return "p__prompt"
    for p, m in mapping.items():
        if ((m or {}).get("label") or "").strip().lower() == "prompt":
            return f"p__{p}"
    if "text" in mapping:
        return "p__text"
    for p, m in mapping.items():
        if ((m or {}).get("label") or "").strip().lower() == "text":
            return f"p__{p}"
    for p, m in mapping.items():
        lbl = ((m or {}).get("label") or p).lower()
        if "prompt" in lbl and "neg" not in lbl:
            return f"p__{p}"
    return "p__prompt"


def _guide_block(guide: str, prompt_template: str, target_field: str) -> str:
    if not guide and not prompt_template:
        return ""
    details = (f'<details class="optblock"><summary>Anleitung</summary>'
               f'<pre class="guide-pre" style="white-space:pre-wrap">{_esc(guide)}</pre></details>'
               if guide else "")
    btn = (f'<button type="button" class="btn secondary sm" '
           f'data-prompt-template="{_esc(prompt_template)}" '
           f'data-prompt-target="{_esc(target_field)}">Vorlage einfügen</button>'
           if prompt_template else "")
    return f'<div class="alias-guide" data-k="alias-guide">{details}{btn}</div>'


def _playground_body(aliases: list, vals: dict, cand: Optional[dict], result_html: str,
                     oi: Optional[dict] = None, kept: Optional[dict] = None,
                     providers: Optional[list] = None) -> str:
    # model-viewer loads with the page and stays loaded: _LIVE_JS never re-inserts a
    # <script>, so a viewer arriving through a live update upgrades against the
    # definition that is already there. The three.js module (BVH viewer) is hoisted
    # for the same reason, and its import map goes FIRST — see job_detail_page: a map
    # after a module script's load started is rejected and the viewer stays black.
    return (f'{_FBX_VIEWER_JS}<script type="module" src="{_MODELVIEWER_SRC}"></script>'
            f'<div class="cols"><div class="col">{_playground_form(aliases, vals, cand, oi, kept, providers)}</div>'
            f'<div class="col"><div id="resultcol">{result_html}</div></div></div>')


def _job_result_html(job_id: str, job: Optional[dict]):
    """(right-column HTML, refresh-seconds-or-None) for a generation job."""
    if not job:
        return f"<h2>Result</h2><p class='bad'>job {_esc(job_id)} not found</p>", None
    st = job.get("status")
    if st in ("queued", "running"):
        return (f"<h2>Result</h2><p>⏳ <b>Generating…</b></p>"
                f"<p class='muted'>job {_esc(job_id)} · {st} · this view auto-updates</p>"), 2
    if st == "failed":
        return (f"<h2>Result</h2><p class='bad'>✗ failed · job {_esc(job_id)}</p>"
                f"<pre class='err'>{_esc(job.get('error'))}</pre>"), None
    cells, texts = [], []
    base = f"/ui/playground/result/{_esc(job_id)}/"
    tex_url = _fbx_tex_url(job.get("results", []), base)
    for r in job.get("results", []):
        src = f"{base}{r['n']}"
        if _is_text_result(r):                            # readable, below the pictures
            name = r.get("name") or ""
            rp = jobs.result_path(job_id, r["n"])
            texts.append(_text_result_html(rp[0] if rp else None, src, name or f"artifact {r['n']}",
                                           f' download="{_esc(name)}"' if name else " download"))
            continue
        rp = jobs.result_path(job_id, r["n"]) if os.path.splitext(r.get("name") or "")[1].lower() == ".ply" else None
        if _is_splat_ply(r, rp[0] if rp else None):  # 3DGS PLY → splat viewer (hoisted module)
            name = r.get("name") or ""
            dl = f' download="{_esc(name)}"' if name else " download"
            cells.append(_splat_cell(src, name or f"artifact {r['n']}", dl, "width:720px;max-width:100%;height:520px"))
            continue
        if _is_bvh(r) or _is_fbx(r):                  # three.js viewers (hoisted module)
            name = r.get("name") or ""
            label = name or f"artifact {r['n']}"
            dl = f' download="{_esc(name)}"' if name else " download"
            box = "width:720px;max-width:100%;height:520px"
            cells.append(_bvh_cell(src, label, dl, box) if _is_bvh(r)
                         else _fbx_cell(src, tex_url, label, dl, box))
            continue
        st = None
        if (r.get("mime") or "").lower() == "model/gltf-binary":
            rp = jobs.result_path(job_id, r["n"])
            st = _glb_stats(rp[0]) if rp else None
        extra = _glb_stats_html(st)
        if (r.get("mime") or "").lower().startswith("image/"):
            extra += ('<div class="pg-cont">' + _btn("↻ Continue editing",
                      f"/ui/playground/continue/{_q(job_id)}/{r['n']}", "secondary", sm=True,
                      title="use this picture as the next source and paint a new mask")
                      + "</div>")
        cells.append(f"<div>{_media_tag(src, r.get('mime'), r.get('kind'), cls='result', autoplay=True, glb_stats=st, name=r.get('name') or '')}{extra}</div>")
    imgs = "".join(cells) + "".join(texts)
    meta = job.get("meta") or {}
    tags = ""
    if meta.get("rig"):
        tags += " · " + _badge(f"rig: {meta['rig']}", "ok" if meta["rig"] == "mixamo" else "warn")
    wrn = ("<p class='hint'>⚠ " + "; ".join(_esc(w) for w in meta["warnings"]) + "</p>") if meta.get("warnings") else ""
    return (f"<h2>Result</h2><p>✓ done · job {_esc(job_id)} · "
            f"backend {_esc(job.get('backend'))}{tags}</p>{wrn}{imgs or '<p class=muted>No artifacts.</p>'}"), None


async def playground_page(request: Request):
    """Parent tab: dispatches on ?sub= (see SUBTABS; first child = default)."""
    qp = request.query_params
    sub = qp.get("sub") or SUBTABS["playground"][0][0]
    if sub == "chat":
        vals = {k: qp.get(k, "") for k in _CHATPLAY_KEYS}
        result_html = "<h2>Response</h2><p class='hint'>Send a message to see the reply here.</p>"
        return HTMLResponse(_page("Chat Playground", _chatplay_body(vals, result_html), "playground",
                                  subnav=_subnav("playground", "chat")))
    if sub == "voice":
        vals = {k: qp.get(k, "") for k in _VOICEPLAY_KEYS}
        vu_user = _session_user(request) or "default"
        prog = _voice_upload_prog.get(vu_user)
        # A running upload makes the page live at 1s; the final tick renders the
        # finished checklist AND the library table with the new entry, then drops
        # data-live to stop the poller — which is all the old reload ever did.
        # Consumed once it has been SHOWN in its terminal state: _voice_upload_prog
        # lives for the whole process and nothing else clears it, so without this the
        # last upload's verdict is what every later visit to the tab renders instead of
        # the hint — a 303 landing from ship/delete included, where it can describe a
        # reference that no longer exists. `seen` is set on the render that shows the
        # finished checklist (the final live tick still gets it); the NEXT GET drops the
        # entry. A new upload installs a fresh dict, so it is never popped early.
        if prog is not None and prog.get("seen"):
            _voice_upload_prog.pop(vu_user, None)
            prog = None
        vu_refresh = 1 if (prog and not prog.get("done")) else None
        if prog is not None and prog.get("done"):
            prog["seen"] = True
        result_html = (_vu_fragment(prog) if prog else
                       "<h2>Result</h2><p class='hint'>Synthesize to hear the result here.</p>")
        return HTMLResponse(_page("Voice", _voiceplay_body(vals, result_html), "playground",
                                  refresh=vu_refresh, subnav=_subnav("playground", "voice")))
    if not store.is_active():
        return _inactive()
    kind = _media_kind(qp.get("type"))
    job_id = qp.get("job", "")
    job = jobs.get(job_id) if job_id else None
    live = bool(job and job.get("status") in ("queued", "running"))   # a 2 s live tick
    _pg_live.set(live)
    all_rows = _pg_model_rows(kind, live)
    edit_mode = "1" if qp.get("edit") == "1" else ""
    if edit_mode:
        all_rows = _pg_edit_rows(all_rows)
    aliases, provider = _media_by_provider(all_rows, qp.get("provider", ""))
    selected = qp.get("model", "")
    model = selected if any(row["id"] == selected for row in aliases) else (aliases[0]["id"] if aliases else "")
    cand = _media_candidate(model, aliases) if model else None
    # values per request param, keyed by param name; query (p__<param>) overrides the
    # alias's workflow default. Params are dynamic — whatever Mapping configured.
    vals = {"model": model, "backend": qp.get("backend", ""), "type": kind, "provider": provider,
            "edit": edit_mode}
    defaults = _alias_defaults(cand) if cand else {}
    # the alias's public param names: a mapping for a ComfyUI alias, the fixed label
    # table for a cloud one (Meshy, Tripo) — without this a p__<field> from the URL
    # (Send to Playground, or the post-Generate redirect) would never reach the form
    if cand and adapters.cloud_kind(cand):
        _pf, _, _ff = adapters.public_fields(cand)
        pnames = [x["name"] for x in _pf] + [x["name"] for x in _ff]
    else:
        pnames = list((cand.get("mapping") if cand else {}) or {})
    vals.update(_pg_switch_vals(qp, cand, pnames, all_rows))
    if cand and adapters.cloud_kind(cand) in adapters.DYNAMIC_CATALOG_TYPES:
        # Model changes carry compatible controls only. Refused POSTs bypass this
        # GET normalization and still re-render exactly as typed.
        for field in _pf:
            name, value = field["name"], vals.get(field["name"], "")
            if value == "":
                continue
            choices = {str(x).lower() if field.get("type") == "bool" else str(x)
                       for x in field.get("choices") or []}
            selected = value.lower() if field.get("type") == "bool" else value
            if choices and selected not in choices:
                vals[name] = ""
                continue
            if field.get("type") in ("int", "float"):
                try:
                    number = float(value)
                    invalid = (not math.isfinite(number) or
                               (field["type"] == "int" and not number.is_integer()) or
                               ("min" in field and number < field["min"]) or
                               ("max" in field and number > field["max"]))
                except (TypeError, ValueError, OverflowError):
                    invalid = True
                if invalid:
                    vals[name] = ""
    refresh = None
    if job_id:
        result_html, refresh = _job_result_html(job_id, job)
    else:
        result_html = "<h2>Result</h2><p class='hint'>Generate to see the result here.</p>"
    wf = (cand.get("workflow_json") if cand else {}) or {}
    oi = await _object_info(cand.get("backend", ""), wf, cand.get("mapping")) if cand else {}
    kept = dict(_pg_images.get(_session_user(request) or "default", {}))
    return HTMLResponse(_page("Media Playground",
                              _playground_body(aliases, vals, cand, result_html, oi, kept,
                                               providers=_media_providers(all_rows)),
                              "playground", refresh=refresh,
                              subnav=_subnav("playground", "media")))


async def generate(request: Request):
    f = await _multipart(request)
    model = str(f.get("model", ""))
    force_bk = str(f.get("backend", "")).strip()       # pin to one backend (testing per-backend)
    cand = _media_candidate(model)
    schema_types = {}
    if cand and adapters.cloud_kind(cand) in adapters.DYNAMIC_CATALOG_TYPES:
        params, _, _ = adapters.public_fields(cand)
        schema_types = {p["name"]: p.get("type") for p in params}
    elif cand and not adapters.cloud_kind(cand):
        schema_types = {p: "bool" for p, value in _alias_defaults(cand).items()
                        if isinstance(value, bool)}
    # dynamic request fields arrive as p__<param>. prompt/negative_prompt feed the
    # request's inputs; schema strings stay strings, even when they look numeric.
    # Workflow fields without a typed catalog retain their existing numeric coercion.
    submitted = {k[len("p__"):]: str(f.get(k, "")) for k in f if k.startswith("p__")}
    body = {"model": model, "mode": "async", "params": {}}     # async → instant job id
    if force_bk:
        body["backend"] = force_bk
    for p, raw in submitted.items():
        if raw.strip() == "":
            continue
        if p in ("prompt", "negative_prompt"):
            body[p] = raw
        elif schema_types.get(p) == "bool" and raw.lower() in ("true", "false", "1", "0", "on", "off"):
            body["params"][p] = raw.lower() in ("true", "1", "on")
        elif schema_types.get(p) in ("string", "bool"):
            body["params"][p] = raw
        else:
            body["params"][p] = _num(raw)
    # per-field uploads: images (img__<param>, empty → the 8×8 placeholder downstream,
    # so simply omitted here) and mesh files (file__<param>). Both persist across
    # generations AND model switches (one stash per user, keyed by slot/param name —
    # same-named slots carry over to another alias); a new upload replaces, a checked
    # clear__<param> drops the kept one, and hist__<param> takes an earlier job's
    # artifact instead of a fresh upload.
    user = _session_user(request) or "default"
    stash = _pg_images.setdefault(user, {})
    wf_i = (cand.get("workflow_json") if cand else {}) or {}
    map_i = (cand.get("mapping") if cand else {}) or {}
    kind = _media_kind(str(f.get("type", "")))
    vals = {"model": model, "backend": force_bk, "type": kind, **submitted}

    mret = f.get("ret") == "m"                 # submitted from the phone view (/ui/m)

    def _err(msg: str, status: int = 404):
        if mret:
            # The PHONE page as typed — a desktop page on a phone would lose the user.
            import mobile
            qp = {"model": model, **({"edit": "1"} if f.get("edit") == "1" else {}),
                  **{f"p__{p}": v for p, v in submitted.items()}}
            mb, _ = mobile.create_body(qp, user, f"Error {status}: {msg}")
            return HTMLResponse(mobile.page("Create", mb, "create", scripts=mobile.CREATE_SCRIPTS),
                                status_code=status)
        all_rows = _media_models(kind)
        aliases, vals["provider"] = _media_by_provider(all_rows, str(f.get("provider", "") or ""))
        result_html = f'<h2>Result</h2><p class="bad">Error {status}: {_esc(msg)}</p>'
        return HTMLResponse(_page("Media Playground",
                                  _playground_body(aliases, vals, cand, result_html, kept=dict(stash),
                                                   providers=_media_providers(all_rows)),
                                  "playground", subnav=_subnav("playground", "media")))

    # only the slots/params this alias actually has ride along — the stash may carry
    # another alias's inputs (that is the point of it surviving a model switch).
    if cand and adapters.cloud_kind(cand):
        _, m_imgs, m_files = adapters.public_fields(cand)
        slot_order = [i["name"] for i in m_imgs]
        fset = {x["name"] for x in m_files}           # a rigging alias: input_mesh_path
    else:
        slot_order = list(adapters.image_params(wf_i, map_i)) if wf_i else []
        fset = set(adapters.file_params(wf_i, map_i))
    slots = set(slot_order)
    # A kept image the form showed in a DIFFERENTLY named slot (_pg_slot_sources) becomes
    # that slot's own entry now — or, with "clear" ticked, the kept image is dropped, so
    # the next render does not carry it into the slot again.
    if cand is not None:
        for p, src in _pg_slot_sources(stash, slot_order, _pg_mask_pairs(cand)).items():
            if src == p:
                continue
            if f.get(f"clear__{p}") is not None:
                stash.pop(src, None)
            else:
                stash[p] = stash[src]
    # One pass PER PARAM, so the three ways an input arrives have a defined precedence:
    # clear drops what was kept, a fresh upload beats it, a history pick fills what is
    # then still empty. (`__filename` companions are skipped — they are not params.)
    for p in sorted({k.split("__", 1)[1] for k in f
                     if k.startswith(("img__", "file__", "hist__", "clear__"))
                     and not k.endswith("__filename")}):
        if f.get(f"clear__{p}") is not None:          # checkbox present ⇒ checked
            stash.pop(p, None)
        up = next((k for k in (f"file__{p}", f"img__{p}")
                   if isinstance(f.get(k), (bytes, bytearray)) and f[k].strip()), None)
        if up:
            data = bytes(f[up])
            fname = str(f.get(f"{up}__filename") or "")
            if up.startswith("img__") and _is_heif(data):   # a phone photo: HEIC → JPEG
                data = await asyncio.to_thread(_heif_to_jpeg, data)
                if not data:
                    return _err(f"the HEIC photo for `{p}` could not be read — "
                                f"choose a JPEG or PNG", 400)
                fname = (fname.rsplit(".", 1)[0] if fname else p) + ".jpg"
            # the browser's filename, because a mesh's type lives in its extension —
            # and a fallback that HAS one: a name without a suffix would go out as
            # application/octet-stream and the API could not name the file's kind.
            stash[p] = (fname or (f"{p}.glb" if up.startswith("file__") else f"{p}.png"), data)
            continue
        ref = str(f.get(f"hist__{p}", "") or "").strip()
        if ref:
            got = _pg_history_blob(ref)
            if not got:                               # never silently generate without it
                jid, _, rest = ref.partition(":")
                return _err(f"job {jid} #{rest.partition(':')[2]} is no longer available — "
                            f"its files were deleted (job TTL)")
            stash[p] = got
    # The brush's mask (a PNG data URL, white = change) — a readable PNG or nothing.
    for k in [k for k in f if k.startswith("maskdata__")]:
        raw = str(f.get(k) or "").strip()
        if not raw:
            continue
        p = k[len("maskdata__"):]
        mt = re.match(r"data:image/png;base64,(.*)$", raw, re.S)
        try:
            data = base64.b64decode(mt.group(1), validate=True) if mt else b""
        except (ValueError, TypeError):
            data = b""
        if not _pg_is_image(data):
            return _err(f"the painted mask for `{p}` is not a readable PNG — paint it again", 400)
        stash[p] = ("mask.png", data)
    # Role keys: the source image and the mask of a mask edit, kept apart from slot
    # names so a model switch can put them by ROLE (see _pg_slot_sources).
    for mp, sp in _pg_mask_pairs(cand).items():
        for role, key in (("@mask", mp), ("@source", sp)):
            if key in stash:
                stash[role] = stash[key]
            elif f.get(f"clear__{key}") is not None:
                stash.pop(role, None)
    to = str(f.get("switch_to", "") or "").strip()
    if mret and to:
        # The phone's model switch with an unsent photo/mask: kept above like any upload,
        # then the page reopens on the new model — nothing is generated.
        q = {"model": to, "from": model, **({"edit": "1"} if f.get("edit") == "1" else {}),
             **{f"p__{p}": v for p, v in submitted.items() if v.strip()}}
        return RedirectResponse("/ui/m?" + urlencode(q), status_code=303)
    if cand is not None:
        images = {p: v for p, v in stash.items() if p in slots}
        files = {p: v for p, v in stash.items() if p in fset}
    else:
        # An alias the store knows nothing about (no mapping at all): send the stash
        # as images and let downstream ignore extras — EXCEPT a file-ish param. A mesh
        # left in the stash by another alias must never ride as an image; the alias
        # cannot consume it either way, and `images` means images.
        images = {p: v for p, v in stash.items()
                  if not p.startswith("@") and not adapters.is_file_param(p, None)}
        files = {}
    # A REAL API call through POST /v1/generations (reference images as the API's
    # per-field base64 `images` dict, meshes as `files` data-URIs) — the playground
    # tests the API, bypassing nothing.
    if mret and images and any(sp in images for sp in _pg_mask_pairs(cand).values()):
        # Phone inpaint: the photo decides the size — a format chip left on from a
        # text-to-image run would resize (and so shift) the masked edit.
        import mobile
        for k in ("width", "height", *mobile._CHOICE_SIZES):
            body["params"].pop(k, None)
    if images:
        body["images"] = {p: base64.b64encode(d).decode() for p, (_, d) in images.items()}
    if files:
        body["files"] = {p: f"data:{_pg_file_mime(n)};base64,{base64.b64encode(d).decode()}"
                         for p, (n, d) in files.items()}
        for p in files:
            # an upload beats the typed backend path — sending both would bind the
            # same node twice, and the API would reject the pair
            body["params"].pop(p, None)
    try:
        try:
            r = await _self_api(request, "POST", "/v1/generations", json=body)
        except httpx.HTTPError as e:
            raise HTTPException(502, f"{type(e).__name__}: {e}")
        if r.status_code not in (200, 202):
            try:
                detail = str((r.json() or {}).get("detail") or "")[:300] or r.text[:300]
            except Exception:
                detail = r.text[:300]
            raise HTTPException(r.status_code, detail)
        view = r.json()
    except HTTPException as e:
        return _err(str(e.detail), e.status_code)
    if mret:
        import mobile
        return RedirectResponse("/ui/m?" + mobile.return_query(
            model, submitted, cand, view.get("job_id", ""), f.get("edit") == "1") + "#m-result",
            status_code=303)
    # Redirect to the GET view (form re-populated + live-updating) — instant feedback.
    q = urlencode({"sub": "media", "type": kind, "provider": str(f.get("provider", "") or ""),
                   **({"edit": "1"} if f.get("edit") == "1" else {}),
                   "model": model, "backend": force_bk, "job": view.get("job_id", ""),
                   **{f"p__{p}": v for p, v in submitted.items() if v}})
    return RedirectResponse(f"/ui/playground?{q}", status_code=303)


_STATIC_DIR = os.path.realpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "static"))
_STATIC_MIME = {".js": "text/javascript", ".css": "text/css", ".wasm": "application/wasm",
                ".json": "application/json"}   # served extensions (bundled JS libs)


async def static_asset(path: str):
    """Serve a bundled /ui static asset (model-viewer, three.js + FBXLoader). Only
    known JS/CSS extensions under the static dir; the resolved real path must stay
    inside it (no traversal). Long immutable cache — files are content-versioned."""
    ext = os.path.splitext(path)[1].lower()
    full = os.path.realpath(os.path.join(_STATIC_DIR, path))
    if (ext not in _STATIC_MIME or not full.startswith(_STATIC_DIR + os.sep)
            or not os.path.isfile(full)):
        raise HTTPException(404, "not found")
    return FileResponse(full, media_type=_STATIC_MIME[ext],
                        headers={"Cache-Control": "public, max-age=31536000, immutable"})


async def result(job_id: str, n: int, anim: str = ""):
    rp = await asyncio.to_thread(jobs.result_path, job_id, n)
    if rp is None:
        raise HTTPException(404, "result not found")
    path, mime, name = rp
    if anim == "idle" and mime == "model/gltf-binary":   # preview-only: inject a diagnostic idle clip
        import previewanim
        def _read_and_anim():                            # file read + full GLB rebuild (30 MB) off-loop —
            with open(path, "rb") as fh:                 # otherwise it stalls chat streams and /v1 dispatch
                return previewanim.add_idle(fh.read())
        data = await asyncio.to_thread(_read_and_anim)
        return Response(content=data, media_type=mime)
    headers = None
    if name:
        headers = {"Content-Disposition": jobs.content_disposition(name)}
    return FileResponse(path, media_type=mime, headers=headers)


# ── Playground sub-tab: Voice (direct /v1/audio/speech, synchronous) ─────────────
# A real API client like chatplay: POSTs the gateway's own /v1/audio/speech and
# plays the returned WAV. The result bytes live in a per-user stash (like the
# media playground's reference images) served by /ui/playground/voice-audio.

_VOICEPLAY_KEYS = ("model", "input", "voice", "ref_text", "language")
_voice_out: dict = {}          # user → (bytes, mime) — last synthesis result

_VOICEPLAY_JS = ("<script>function vpSending(f){"
                 "var r=document.getElementById('vpresult');"
                 "if(r)r.innerHTML=\"<h2>Result</h2><p class='muted'>\\u23f3 <b>Synthesizing\\u2026</b> · "
                 "routing + waiting for the backend (model load can take a while)</p>\";"
                 "var b=f.querySelector('button[type=submit]');if(b){b.disabled=true;b.textContent='Synthesizing\\u2026';}"
                 "return true;}"
                 "function vpSwitch(el){var f=el.form;if(!f)return;"
                 "var q='sub=voice',ks=['model','input','ref_text','language'];"
                 "for(var i=0;i<ks.length;i++){var x=f.elements[ks[i]];"
                 "if(x&&x.value!=='')q+='&'+ks[i]+'='+encodeURIComponent(x.value);}"
                 "var vs=f.elements.voice_sel,"
                 "v=(vs&&vs.value)?vs.value:(f.elements.voice?f.elements.voice.value:'');"
                 "if(v!=='')q+='&voice='+encodeURIComponent(v);"
                 "location.href='/ui/playground?'+q;}</script>")


def _voice_models() -> list:
    # Stored workflow aliases remain callable (queued) while a backend is busy;
    # the healthy direct media catalog is not the source for configured aliases.
    models = _typed_models("tts")
    aliases = store.list_aliases() if store.is_active() else {}
    # /v1/audio/speech handles stored ComfyUI speech aliases only, not cloud
    # generation aliases. Their TTS entries remain available in Media instead.
    supported = {name for name, candidates in aliases.items() if candidates and all(
        c.get("task") in ("tts", "text2audio") and not adapters.cloud_kind(c) for c in candidates)}
    models = [m for m in models if m not in aliases or m in supported]
    seen = set(models)
    for name in aliases:
        if name in supported and name not in seen:
            models.append(name)
            seen.add(name)
    info = _gateway_info()
    generic_aliases = set(info.get("virtual_models", []))
    native_backends = _llm_backends()
    for row in _generation_models():
        name = row.get("id")
        candidate = row.get("candidate") or row
        if candidate.get("unavailable"):
            continue
        native = [b for b in native_backends if b["name"] == candidate.get("backend")]
        if native and not any("tts" in _callable_model_types(b, candidate.get("model", "")) for b in native):
            continue
        if name in generic_aliases and "tts" not in _alias_model_types(name, info):
            continue
        if (name and name not in aliases and name not in seen
                and "tts" in model_kinds.generation_types(row.get("candidate") or row)):
            models.append(name)
            seen.add(name)
    return models


def _voiceplay_form(vals: dict) -> str:
    v = lambda k: vals.get(k, "")
    lib = store.get_voice_library() if store.is_active() else {}
    vopts = '<option value="">— custom path / model default —</option>' + "".join(
        f'<option value="lib:{_esc(n)}"{" selected" if v("voice") == f"lib:{n}" else ""}>'
        f'📚 {_esc(n)}{"" if (e or {}).get("shipped") else " (not shipped!)"}</option>'
        for n, e in sorted(lib.items()))
    v_model = v("model").strip()
    v_guide, v_tmpl = _playground_guide(v_model, _generation_candidate(v_model) if v_model else None)
    guide_html = _guide_block(v_guide, v_tmpl, "input")
    model_inp = _dl_input("model", v("model"), "vpmodels", "TTS model id or alias").replace(
        "<input ", '<input onchange="vpSwitch(this)" ', 1)
    return ('<form action="/ui/playground/voice" method="post" onsubmit="return vpSending(this)">'
            f'<div class="formbar"><h2>Voice</h2>{_btn("Synthesize", submit=True)}</div>'
            + _field("model", model_inp)
            + guide_html
            + _field("text", _textarea("input", v("input"), 5, "the text to speak"))
            + _field("voice (library)", f'<select name="voice_sel">{vopts}</select>')
            + _field("…or voice / path", _inp("voice", "" if v("voice").startswith("lib:") else v("voice"),
                                      placeholder="voice ID or backend-side path, e.g. /opt/voices/kai.wav"))
            + _field("ref text", _textarea("ref_text", v("ref_text"), 2,
                                           "transcript override (library entries carry their own)"))
            + _field("language", _inp("language", v("language"),
                                      placeholder="optional model-supported language, e.g. de"))
            + "<p class='hint'>Synchronous <code>POST /v1/audio/speech</code> — native TTS uses chat "
              "routing; ComfyUI speech aliases use the generation queue. Library audio is uploaded "
              "to ComfyUI workflows; native file-based backends use the shipped reference path. "
              "The library transcript is used unless overridden above. A raw voice ID or backend "
              "path is forwarded to the model; workflow file paths still require admin access or "
              "an explicitly permitted mapping. Empty voice = the model's default.</p>"
            + "</form>" + _datalist("vpmodels", _voice_models()) + _VOICEPLAY_JS)


def _voice_lib_panel(status_html: str = "", target: Optional[dict] = None) -> str:
    """Library management under the Voice form: scp target, upload, entries table.
    `target` = a refused settings Save ({hosts, dir, whisper_model, err}), shown as typed."""
    lib = store.get_voice_library() if store.is_active() else {}
    rows = ""
    for n, e in sorted(lib.items()):
        e = e or {}
        hosts_state = " · ".join(f"{h.split('@')[-1]}: {v if v == 'ok' else v[:60]}"
                                 for h, v in (e.get("hosts") or {}).items())
        shipped = (_badge("shipped", "ok", f"{e.get('remote', '')} — {hosts_state}") if e.get("shipped")
                   else _badge("pending", "warn", hosts_state or "not on the backend hosts yet — retry ship"))
        rt = (e.get("ref_text") or "")[:60]
        play = (f'<a class="btn secondary sm icon" href="#" data-v="{_esc(n)}" '
                f'onclick="return vlPlay(this)" title="Play the reference in the result column">▶</a>')
        acts = play + _icon_acts(
            ("↻", f"/ui/playground/voice-ship?name={quote(n)}", "secondary", "Ship to the backend host (scp)"),
            ("✕", f"/ui/playground/voice-del?name={quote(n)}", "danger", "Delete", f"Delete voice '{n}'?"))
        rows += (f"<tr><td><code>lib:{_esc(n)}</code></td><td>{shipped}</td>"
                 f"<td class='muted' title='{_esc(e.get('ref_text', ''))}'>{_esc(rt)}</td>"
                 f"<td class='acts'>{acts}</td></tr>")
    rows = rows or "<tr><td colspan=4 class='muted'>no voices yet — upload one below</td></tr>"
    hosts, rdir = _voice_ship_config()
    wm = str((store.get_settings() or {}).get("whisper_model") or "small") if store.is_active() else "small"
    t_err = ""
    if target is not None:
        hosts, rdir = [target.get("hosts", "")], target.get("dir", "")
        wm, t_err = target.get("whisper_model") or wm, target.get("err", "")
    wm_opts = ["tiny", "base", "small", "medium", "large-v3", "large-v3-turbo"]
    if wm not in wm_opts:
        wm_opts = [wm] + wm_opts
    return (
        "<div style='margin-top:18px;padding-top:12px;border-top:1px solid #272b33'>"
        "<h2>Voice library</h2>"
        "<p class='hint'>Uploaded references are stored on the gateway (master copy). ComfyUI speech "
        "workflows receive an upload from that copy, with no scp required. For native file-based "
        "TTS (such as LocalAI), references are <b>shipped via scp to every configured TTS host</b>; "
        "the model reads <code>voice</code> as a local path, including after failover. Empty "
        "<b>ref text</b> is auto-transcribed by the gateway's local faster-whisper (CPU).</p>"
        + status_html
        + f"<table><tr><th>voice</th><th>state</th><th>ref text</th><th></th></tr>{rows}</table>"
        + '<form action="/ui/playground/voice-upload" method="post" enctype="multipart/form-data" '
          'onsubmit="return vuSending(this)" style="margin-top:10px">'
        + _field("name", _inp("name", "", placeholder="kai"), short=True)
        + _field("wav file", '<input type="file" name="file" accept="audio/*">')
        + _field("ref text", _textarea("ref_text", "", 2, "leave empty → auto-transcribe (whisper)"))
        + f'<div class="field"><label></label><div class="control">{_btn("⬆ Upload voice", submit=True)}</div></div>'
        + "</form>"
        + '<form action="/ui/playground/voice-target" method="post" data-guard style="margin-top:6px">'
        + _form_err(t_err)
        + _field("scp targets", _inp("hosts", ", ".join(hosts),
                                     placeholder="user@tts-host:/abs/host/dir, … (comma-separated)"))
        + _field("voice dir (model view)", _inp("dir", rdir,
                                                placeholder="the path the MODEL sees, e.g. its container mount"))
        + _field("whisper model", _select("whisper_model", wm_opts, wm), short=True)
        + f'<div class="field"><label></label><div class="control">{_btn("Save settings", submit=True, kind="secondary")}'
          "<span class='hint' style='margin-left:10px'>one scp target per cloning host (host-side dir — for a "
          "dockerized LocalAI the bind-mount source); <b>voice dir</b> is what goes into <code>voice</code> — the "
          "path from the model's view, identical on every host. Key once per host: <code>ssh-copy-id</code> from "
          "the gateway.</span></div></div>"
        + "</form>"
        + "<script>function vlPlay(a){var r=document.getElementById('vpresult');if(!r)return false;"
          "var n=a.getAttribute('data-v'),x=function(s){return String(s).replace(/[&<>\"']/g,"
          "function(c){return '&#'+c.charCodeAt(0)+';';});};"
          "r.innerHTML=\"<h2>Result</h2><p class='muted'>\\ud83d\\udcda reference: <b>\"+x(n)+\"</b></p>"
          "<audio class='result' controls autoplay src='/ui/playground/voice-lib/\"+x(encodeURIComponent(n))+"
          "\"?t=\"+Date.now()+\"'></audio>\";return false;}"
          "function vuSending(f){var r=document.getElementById('vpresult');"
          "if(r)r.innerHTML=\"<h2>Result</h2><p class='muted'>\\u23f3 <b>Uploading voice\\u2026</b> · "
          "transcribing (local whisper) + shipping to the TTS hosts (scp) — the first run can take a "
          "while (whisper model load)</p>\";"
          "var b=f.querySelector('button[type=submit]');if(b){b.disabled=true;b.textContent='Uploading\\u2026';}"
          "return true;}</script></div>")


def _voiceplay_body(vals: dict, result_html: str, lib_status: str = "",
                    target: Optional[dict] = None) -> str:
    return (f'<div class="cols"><div class="col">{_voiceplay_form(vals)}{_voice_lib_panel(lib_status, target)}</div>'
            f'<div class="col" id="vpresult">{result_html}</div></div>')


async def voiceplay_send(request: Request):
    f = await _form(request)
    vals = {k: (f.get(k, "") or "") for k in _VOICEPLAY_KEYS}
    if (f.get("voice_sel", "") or "").strip():         # picked library voice wins over the path box
        vals["voice"] = f["voice_sel"].strip()
    model, text = vals["model"].strip(), vals["input"].strip()
    if not model or not text:
        result = "<h2>Result</h2><p class='bad'>model and text are required</p>"
        return HTMLResponse(_page("Voice", _voiceplay_body(vals, result), "playground",
                                  subnav=_subnav("playground", "voice")))
    body = {"model": model, "input": text}
    if vals["voice"].strip():
        body["voice"] = vals["voice"].strip()
    params = {k: vals[k].strip() for k in ("ref_text", "language") if vals[k].strip()}
    if params:
        body["params"] = params
    try:
        r = await _self_api(request, "POST", "/v1/audio/speech", json=body)
        ct = r.headers.get("content-type", "")
        if r.status_code == 200 and not ct.startswith(("application/json", "text/")):
            _voice_out[_session_user(request) or "default"] = (r.content, ct or "audio/wav")
            meta = (f"backend <b>{_esc(r.headers.get('x-gateway-backend', '—'))}</b> · "
                    f"{len(r.content) // 1024} KB · {_esc(ct)}")
            src = f"/ui/playground/voice-audio?t={int(time.time())}"   # cache-buster per synthesis
            result = (f"<h2>Result</h2><p class='muted'>✓ {meta}</p>"
                      f"<audio class='result' controls autoplay src='{src}'></audio>"
                      f"<p>{_btn('⬇ Download', src, 'secondary')}</p>")
        else:
            try:
                detail = str((r.json() or {}).get("detail") or "")[:600] or r.text[:600]
            except Exception:
                detail = r.text[:600]
            result = (f"<h2>Result</h2><p class='bad'>HTTP {r.status_code}</p>"
                      f"<pre class='err'>{_esc(detail)}</pre>")
    except httpx.HTTPError as e:
        result = f"<h2>Result</h2><p class='bad'>Error: {_esc(f'{type(e).__name__}: {e}')}</p>"
    return HTMLResponse(_page("Voice", _voiceplay_body(vals, result), "playground",
                              subnav=_subnav("playground", "voice")))


def _audio_headers(mime: Optional[str]) -> tuple:
    """(media_type, headers) for serving bytes a TTS backend CLAIMS are audio. Its
    Content-Type is the backend's to choose, and served as-is from /ui an `image/svg+xml`
    or `text/html` body would run script in the console's origin — so only `audio/*`
    plays; anything else is a download, and nosniff forbids guessing either way."""
    base = (mime or "").split(";", 1)[0].strip().lower()
    if base.startswith("audio/"):
        return mime, {"X-Content-Type-Options": "nosniff"}
    return "application/octet-stream", {"X-Content-Type-Options": "nosniff",
                                        "Content-Disposition": 'attachment; filename="audio.bin"'}


async def voice_audio(request: Request):
    """Serve the current user's last synthesis result (stash — no persistence)."""
    stash = _voice_out.get(_session_user(request) or "default")
    if not stash:
        raise HTTPException(404, "no synthesis result")
    data, mime = stash
    media_type, headers = _audio_headers(mime)
    return Response(data, media_type=media_type, headers=headers)


def _voice_status(kind: str, msg: str) -> str:
    cls = {"ok": "muted", "bad": "bad"}.get(kind, "muted")
    return f"<p class='{cls}'>{msg}</p>"


_voice_upload_prog: dict = {}   # user → {name, steps: [(kind, text)], done, ok} — live upload progress
_ui_tasks: set = set()                  # background tasks a handler started, held till done


def _vu_fragment(prog: dict) -> str:
    """Progress checklist for the result column: ✓/✗ per finished step,
    ⏳ for the one currently running (superseded 'run' markers are dropped)."""
    icons = {"ok": "✓", "err": "✗"}
    steps = prog.get("steps") or []
    rows = ""
    for i, (k, t) in enumerate(steps):
        if k == "run":
            if i == len(steps) - 1 and not prog.get("done"):
                rows += f"<p class='muted'>⏳ <b>{_esc(t)}…</b></p>"
            continue
        rows += f"<p class='{'bad' if k == 'err' else 'muted'}'>{icons.get(k, '·')} {_esc(t)}</p>"
    head = f"<h2>Result</h2><p class='muted'>⬆ upload <b>lib:{_esc(prog.get('name', ''))}</b></p>"
    if not prog.get("done"):
        return head + rows
    tail = ("<p>✓ <b>done — shipped to all hosts</b></p>" if prog.get("ok") else
            "<p class='bad'>finished with problems — see the steps above (↻ retries the ship)</p>")
    return head + rows + tail


async def voice_upload(request: Request):
    """Start the upload as a background task and hand over to the GET view, which
    shows LIVE progress in the result column (store → whisper transcription → scp
    per host) while the live morph keeps the library table in step with it."""
    f = await _multipart(request)
    name = str(f.get("name", "")).strip()
    data = f.get("file")
    ref_text = str(f.get("ref_text", "") or "")
    vals = {k: "" for k in _VOICEPLAY_KEYS}
    if not name or not isinstance(data, (bytes, bytearray)) or not data.strip() or _voice_lib_save is None:
        status = _voice_status("bad", "name and a WAV file are required"
                               if _voice_lib_save else "library unavailable (gateway not bound)")
        result = "<h2>Result</h2><p class='hint'>Synthesize to hear the result here.</p>"
        return HTMLResponse(_page("Voice", _voiceplay_body(vals, result, status), "playground",
                                  subnav=_subnav("playground", "voice")))
    user = _session_user(request) or "default"
    prog = {"name": name, "steps": [], "done": False, "ok": False}
    _voice_upload_prog[user] = prog
    blob = bytes(data)

    async def _run():
        try:
            res = await _voice_lib_save(name, blob, ref_text,
                                        lambda k, t: prog["steps"].append((k, t)))
            prog["ok"] = bool(res.get("shipped"))
        except Exception as ex:
            prog["steps"].append(("err", f"{type(ex).__name__}: {ex}"))
        finally:
            prog["done"] = True
            logger.info(f"ui: voice ref '{name}' uploaded (ok={prog['ok']})")

    t = asyncio.create_task(_run())
    _ui_tasks.add(t)                        # held: the loop only keeps a weak reference (K20)
    t.add_done_callback(_ui_tasks.discard)
    # Redirect to the GET view like every other voice action: _LIVE_JS polls
    # location.href, and this POST-only URL would answer a GET with 405 — the page
    # would render the first checklist and then never move again.
    return RedirectResponse("/ui/playground?sub=voice", status_code=303)


def _voice_target_error(hosts: str, vdir: str) -> str:
    """Why these ship settings cannot work ("" = fine). The same rules the ship applies
    (main.parse_voice_target / _voice_dir_ok, bound in) — before, a bad target was
    stored without a word and only the next ship, possibly much later, said so."""
    targets = [h.strip() for h in hosts.split(",") if h.strip()]
    bad = [t for t in targets if _parse_voice_target(t) is None]
    if bad:
        return ("scp targets are 'user@host:/abs/host/dir' (comma-separated; host and dir "
                "only letters, digits, . _ - /) — refused: " + ", ".join(bad))
    d = vdir.rstrip("/")
    if vdir and not _voice_dir_ok(d):
        return ("voice dir must be an absolute path of letters, digits, . _ - / "
                f"without '..' — refused: {vdir}")
    if targets and not d:
        return "voice dir is required with scp targets — the path the MODEL sees, e.g. /models/voices"
    return ""


async def voice_target(request: Request):
    f = await _form(request)
    hosts = (f.get("hosts", "") or "").strip()
    vdir = (f.get("dir", "") or "").strip()
    wm = (f.get("whisper_model", "") or "").strip() or "small"
    problem = _voice_target_error(hosts, vdir)
    if problem:
        vals = {k: "" for k in _VOICEPLAY_KEYS}
        result = "<h2>Result</h2><p class='hint'>Synthesize to hear the result here.</p>"
        body = _voiceplay_body(vals, result, target={"hosts": hosts, "dir": vdir,
                                                     "whisper_model": wm, "err": problem})
        return HTMLResponse(_page("Voice", body, "playground", subnav=_subnav("playground", "voice")),
                            status_code=400)
    store.set_settings({"voice_ref_hosts": hosts, "voice_ref_dir": vdir, "whisper_model": wm})
    return RedirectResponse("/ui/playground?sub=voice", status_code=303)


async def voice_ship(request: Request):
    name = (request.query_params.get("name", "") or "").strip()
    if name and _voice_lib_ship is not None:
        ok, msg = await _voice_lib_ship(name)
        logger.info(f"ui: voice ref '{name}' ship → {'ok' if ok else msg}")
    return RedirectResponse("/ui/playground?sub=voice", status_code=303)


async def voice_del(request: Request):
    name = (request.query_params.get("name", "") or "").strip()
    if name and _voice_lib_delete is not None:
        _voice_lib_delete(name)
        logger.info(f"ui: voice ref '{name}' deleted")
    return RedirectResponse("/ui/playground?sub=voice", status_code=303)


async def voice_lib_play(name: str):
    """Serve a library reference's gateway blob (listen before/after shipping)."""
    e = (store.get_voice_library() if store.is_active() else {}).get(name)
    p = (e or {}).get("file")
    if not p or not os.path.isfile(p):
        raise HTTPException(404, "voice not found")
    return FileResponse(p, media_type="audio/wav")


# ── Media Jobs tab (G1): inspect a generation's inputs + outputs within its TTL ──

# Ticks every `.jdur[data-since]` once a second. Guarded by window.gwJobTick: several
# views append it (a page can carry it twice), and each copy used to start its own
# setInterval rewriting the same cells. The querySelectorAll runs per tick, so cells
# the live morph brings in later are covered by the one timer.
_JOB_TICK = ("<script>(function(){if(window.gwJobTick)return;window.gwJobTick=1;"
             "function fd(ms){ms=ms|0;if(ms<1000)return ms+' ms';var s=ms/1000;"
             "return s<60?s.toFixed(1)+' s':(s/60).toFixed(1)+' min';}"
             "function td(){var n=Date.now()/1000;document.querySelectorAll('.jdur[data-since]')"
             ".forEach(function(e){e.textContent=fd((n-parseFloat(e.getAttribute('data-since')))*1000);});}"
             "setInterval(td,1000);td();})();</script>")
_JOB_SCLS = {"done": "ok", "failed": "bad", "running": "warn", "queued": "warn"}


def _job_status_text(j: dict) -> str:
    """Status label with the backend's step counter when its websocket feed reports one:
    'running 25/35' is the answer to "is it stuck?", and it is the same number ComfyUI
    prints in its log. Absent for a backend that does not report — never faked."""
    st = j.get("status") or ""
    txt = st
    if st == "running":
        live = _job_progress(j.get("id") or "") or {}
        if live.get("basis") == "profile" and live.get("fraction") is not None:
            txt += f" {min(99, int(live['fraction'] * 100))}%"     # whole workflow
        elif live.get("step") is not None and live.get("steps"):
            txt += f" {live['step']}/{live['steps']}"
    return txt


_DUR_EST: dict = {}          # "alias|backend" → (cached_at, median seconds | None)
_DUR_EST_TTL = 60            # the median of the last 10 runs does not move by the second


def _expected_dur_s(alias: str, backend: str):
    """Expected runtime of a job on this alias, or None without history.

    Same basis as the job detail view's ETA (`jobs.median_duration`: median of the
    alias's last 10 done jobs, narrowed to this backend when it has its own history,
    falling back to the alias across all backends) — the two must not disagree.
    Memoised for `_DUR_EST_TTL`, because a job LIST renders one cell per running row
    and each one would otherwise be its own SQLite query on every live tick."""
    key = f"{alias}|{backend or ''}"
    hit = _DUR_EST.get(key)
    now = time.time()
    if hit and now - hit[0] < _DUR_EST_TTL:
        return hit[1]
    try:
        med = jobs.median_duration(alias, backend) or jobs.median_duration(alias)
    except Exception:                                  # a job store hiccup must not
        med = None                                     # take the whole page down
    _DUR_EST[key] = (now, med)
    return med


def _job_dur_cell(j: dict, now: int) -> str:
    """Duration cell: fixed for finished jobs, JS-ticking (`.jdur` + _JOB_TICK) while
    running, em-dash while queued — each of the two live states followed by the
    EXPECTED runtime ("12.0 s / ~40 s"), so the list answers "is this one stuck or just
    slow?" without opening the job. Shared by Media Jobs and the dashboard.

    The estimate is a SIBLING of `.jdur`, never inside it: _JOB_TICK overwrites that
    element's textContent once a second and would eat it.

    Measured from the claim (`started`), not from creation: a job parked behind a busy
    backend used to show its queue wait as runtime. Rows from before the column, and a
    job cancelled while still queued, fall back to `created` (jobs.RUN_S)."""
    st = j["status"]
    cr = int(j.get("started") or j.get("created") or 0)
    upd = int(j.get("updated") or 0)
    if st in ("done", "failed") and upd >= cr:
        return f"<td class='muted' data-sv=\"{(upd - cr) * 1000}\">{_dur((upd - cr) * 1000)}</td>"
    est = _expected_dur_s(j.get("alias") or "", j.get("backend") or "") \
        if st in ("running", "queued") else None
    exp = f" <span class='muted'>/ ~{_dur(est * 1000)}</span>" if est else ""
    if st == "running":
        # The backend's own step counter beats the median whenever we have it: it knows
        # THIS run's seconds per step, so "8.9 min left" is measured, not typical.
        live = _job_progress(j["id"]) or {}
        if live.get("eta_s") is not None:
            exp = (f" <span class='muted'>/ ~{_dur(live['eta_s'] * 1000)} left</span>")
        return (f"<td class='muted' data-sv=\"{max(0, now - cr) * 1000}\"><span class='jdur' data-since='{cr}'>"
                f"{_dur((now - cr) * 1000)}</span>{exp}</td>")
    if st == "queued" and est:
        return f"<td class='muted'>—<span class='muted'> / ~{_dur(est * 1000)}</span></td>"
    return "<td class='muted'>—</td>"


def _job_row(j: dict, now: int, *, task_col: bool = False, count_col: bool = False,
             actions: bool = False, time_col: bool = False) -> str:
    """One job table row ([time] / id-link / [task] / alias / backend / status /
    [imgs] / age / dur / owner / [actions]) — the ONE template behind Media Jobs
    and the dashboard (which stays compact: age only, no time column)."""
    st, jid = j["status"], j["id"]
    cells = []
    if time_col:
        cells.append(f"<td class='muted' data-sv=\"{int(j.get('created') or 0)}\">{_ts(j.get('created'))}</td>")
    cells.append(f"<td><a href='/ui/job/{_esc(jid)}'><code>{_esc(jid[:8])}</code></a></td>")
    if task_col:
        cells.append(f"<td>{_esc(j.get('task'))}</td>")
    cells += [f"<td>{_esc(j.get('alias'))}</td>", f"<td>{_esc(j.get('backend'))}</td>",
              f"<td><span class='badge {_JOB_SCLS.get(st, 'muted')}'>{_esc(_job_status_text(j))}</span></td>"]
    if count_col:
        cells.append(f"<td class='muted'>{j.get('result_count') or 0}</td>")
    cells += [f"<td class='muted' data-sv=\"{max(0, now - int(j.get('created') or 0))}\">"
              f"{_age(j.get('created'))}</td>", _job_dur_cell(j, now),
              f"<td class='muted'>{_esc(j.get('owner'))}</td>"]
    if actions:
        acts = ((_btn('✕', f'/ui/job/{_q(jid)}/cancel', 'danger', sm=True, icon=True, confirm='Cancel this job?')
                 if st in ('queued', 'running') else '')
                + _btn('view', f'/ui/job/{jid}', 'secondary', sm=True))
        cells.append(f"<td style='text-align:right;white-space:nowrap'>{acts}</td>")
    # data-k keys this row for the live morph: the media job list is newest-first,
    # so a new job shifts every row — without a key the reconciler would match
    # positionally and rewrite every cell instead of inserting one row.
    return f"<tr data-k=\"job-{_esc(jid)}\">" + "".join(cells) + "</tr>"


def _call_kind(endpoint: str) -> str:
    """Which sub-tab a call-log row belongs to: 'voice' | 'media' | 'llm'.

    The stats table is ONE log, but the console shows it in three places, and every
    row must land in exactly one of them. Media endpoints used to have no partition
    of their own, so a refused image request surfaced under LLM Calls. The rule is
    stats.KIND_PREFIXES — the same one the lists' SQL filters by."""
    return stats.call_kind(endpoint)


async def _refused_media_table(user, aliases) -> str:
    """Media requests the gateway turned away, for the Media Jobs sub-tab.

    A refusal on a media endpoint happens BEFORE a job row exists (no eligible
    backend, quota, a malformed request), so the job list cannot show it — and
    without a home here it would either vanish or, as before, be filed under LLM
    Calls. Once a job exists the call log stays out of it: the job owns the outcome
    (see run_generation), which is why a failed generation is NOT in this table."""
    if not stats.is_active():
        return ""
    rows = await asyncio.to_thread(stats.recent_calls, "media", 300, user, refused_only=True)
    if not rows:
        return ""
    return (f"<h2 style='margin-top:26px'>Refused media requests "
            f"<span class='muted' style='font-weight:normal'>· last {len(rows)}</span></h2>"
            "<p class='hint'>Requests turned away before a job existed — they have no job row "
            "above. A generation that ran and <b>failed</b> is a job, not a refusal.</p>"
            + _recent_calls_table(rows, aliases, src="media"))


_MEDIA_JOBS_PAGE = 100


def _media_jobs_pager(user, before, rows) -> str:
    """"← newest" / "older →" under the Media Jobs table. A keyset (`?before=<job id>`,
    see jobs.recent), not an offset: the list is live and newest-first, so an offset
    would shift under the reader with every new job. The live poller re-fetches the
    SAME url, so an older page stays that page while its rows keep updating."""
    base = "/ui/jobs?sub=media" + (f"&amp;user={quote(user)}" if user else "")
    links = []
    if before:
        links.append(f"<a href='{base}'>← newest</a>")
    if len(rows) >= _MEDIA_JOBS_PAGE:
        links.append(f"<a href='{base}&amp;before={quote(rows[-1]['id'])}'>older →</a>")
    return f"<div class='pager'>{' · '.join(links)}</div>" if links else ""


# The phone view (mobile.py, /ui/m): a link only a narrow screen shows (.m-only).
_M_LINK_PG = '<a class="m-only" href="/ui/m">📱 Mobile view</a>'
_M_LINK_JOBS = '<a class="m-only" href="/ui/m/jobs">📱 Mobile view</a>'


async def _jobs_media_body(request: Request) -> tuple[str, Optional[int]]:
    """(body, refresh) — generation jobs (image/video/audio), newest first; excludes
    parked-chat / background-response rows, followed by the media requests that were
    refused before they became a job. Same user picker + row-filter input as the call
    lists (`?user=` filters by job owner)."""
    user = (request.query_params.get("user") or "").strip() or None
    aliases = store.get_ip_aliases()
    refused = await _refused_media_table(user, aliases)
    if not jobs.is_active():
        return ("<h2>Media Jobs</h2><p class='hint'>Job store is off — set <code>image_models</code> "
                "or <code>jobs.enabled: true</code> in config.</p>" + refused + _FILTER_JS, None)
    before = (request.query_params.get("before") or "").strip() or None
    rows = await asyncio.to_thread(jobs.recent, _MEDIA_JOBS_PAGE, media_only=True, owner=user,
                                   before=before)
    if not rows and not user and not before:
        # Live too (the idle 15 s tick): the first job an API client starts must appear
        # without F5. _JOB_TICK rides along because the morph that brings the first
        # rows strips every <script> it inserts (the live-page invariant).
        return ("<h2>Media Jobs</h2>" + _M_LINK_JOBS + "<p class='hint'>No generation jobs yet. Run one in the "
                "<a href='/ui/playground?sub=media'>Media Playground</a>.</p>"
                + refused + _JOB_TICK + _FILTER_JS, 15)
    scope, bar = _user_filter_bar("/ui/jobs?sub=media", user,
                                  [(o,) for o in await asyncio.to_thread(jobs.owners)], aliases)
    now = int(time.time())
    tr = "".join(_job_row(j, now, task_col=True, count_col=True, actions=True, time_col=True)
                 for j in rows)
    tbl = ((f"<table class='filterable sortable' data-sk='media-jobs'><tr><th>time</th><th>id</th>"
            f"<th>task</th><th>alias</th><th>backend</th><th>status</th><th>artifacts</th><th>age</th>"
            f"<th>dur</th><th>owner</th><th></th></tr>{tr}</table>") if rows
           else "<p class='muted'>no media jobs " + ("this far back" if before else "for this user") + "</p>")
    # Always live: a job started from ANOTHER client (the API, a second browser) used to
    # appear only on F5 because an idle list stopped polling. Idle ticks are slow; the
    # rows are keyed (job-<id>), so a new job inserts one row instead of rewriting all.
    refresh = 5 if any(j["status"] in ("running", "queued") for j in rows) else 15
    head = (f"<h2>Media Jobs{scope} <span class='muted' style='font-weight:normal'>"
            f"· {'older · ' if before else 'newest '}{len(rows)}</span></h2>{_M_LINK_JOBS}{bar}")
    return (f"{head}{tbl}{_media_jobs_pager(user, before, rows)}{refused}{_JOB_TICK}{_FILTER_JS}",
            refresh)


async def _calls_view_body(request: Request, kind: str) -> str:
    """Per-call history body for ONE partition (see _call_kind) — LLM Calls or Voice
    Calls. Same table/filter machinery, split by endpoint. Media rows live in the
    Media Jobs sub-tab next to the jobs they belong with."""
    title = "Voice Calls" if kind == "voice" else "LLM Calls"
    if not stats.is_active():
        return (f"<h2>{title}</h2><p class='hint'>Call recording is off. Enable <b>stats</b> in the "
                "<a href='/ui/server?sub=restart'>Server</a> tab (needs a restart) to log per-call history here.</p>")
    user = (request.query_params.get("user") or "").strip() or None
    # Filtered by kind IN SQL: taking the newest 300 of the whole log and filtering
    # afterwards left Voice Calls empty on any busy LLM day.
    rows = await asyncio.to_thread(stats.recent_calls, kind, 300, user)
    srcs = await asyncio.to_thread(stats.sources)
    aliases = store.get_ip_aliases()
    scope, bar = _user_filter_bar(f"/ui/jobs?sub={kind}", user, srcs, aliases)
    head = (f"<h2>{title}{scope} <span class='muted' style='font-weight:normal'>· last {len(rows)}</span></h2>"
            f"{bar}")
    return head + _recent_calls_table(rows, aliases, src=kind) + _FILTER_JS


async def jobs_page(request: Request):
    """Parent tab Jobs & Calls: sub-tabs Media Jobs | LLM Calls | Voice Calls
    (?sub=, first child = default)."""
    sub = request.query_params.get("sub") or SUBTABS["jobs"][0][0]
    refresh = None
    if sub == "llm":
        title, body = "LLM Calls", await _calls_view_body(request, "llm")
    elif sub == "voice":
        title, body = "Voice Calls", await _calls_view_body(request, "voice")
    else:
        sub = "media"
        title, (body, refresh) = "Media Jobs", await _jobs_media_body(request)
    return HTMLResponse(_page(title, body, "jobs", refresh=refresh, subnav=_subnav("jobs", sub)))


# three.js FBX preview: the generic (UniRig) result is an FBX whose texture is only
# a dead temp-path reference, so the sibling basecolor PNG is applied as the material
# map. Import map + module init emitted ONCE per page, HOISTED by the page that can
# ever show an FBX (job_detail_page) rather than appended next to the viewer div:
# _LIVE_JS strips every <script> out of a subtree it morphs in, so a block that only
# arrives WITH the finished artifact never executes (see the invariant in _page).
# All bundled locally under /ui/static/three (no CDN).
# The scan is a named global and a post-morph hook, because hoisting alone only gets
# the code onto the page: the module body runs once at load, when a still-running job
# has no `.fbxview` at all. Each morph that brings one in re-runs gwFbxScan, which
# picks up exactly the ones not yet initialised. The same module and scan also drive
# the `.bvhview` motion preview (MotionBricks clips) — one import map, one hook.
_FBX_VIEWER_JS = (
    '<script type="importmap">{"imports":{"three":"/ui/static/three/three.module.min.js"}}</script>'
    '<script type="module">'
    "import * as THREE from 'three';"
    "import { FBXLoader } from '/ui/static/three/jsm/loaders/FBXLoader.js';"
    "import { BVHLoader } from '/ui/static/three/jsm/loaders/BVHLoader.js';"
    "import { OrbitControls } from '/ui/static/three/jsm/controls/OrbitControls.js';"
    "window.gwFbxScan = function(){"
    "document.querySelectorAll('.fbxview:not([data-init])').forEach(function(el){"
    " el.dataset.init='1';"
    " var W=el.clientWidth||480,H=el.clientHeight||420;"
    " var sc=new THREE.Scene(); sc.background=new THREE.Color(0x0c0e12);"
    " var cam=new THREE.PerspectiveCamera(45,W/H,0.1,1e5);"
    " var rn=new THREE.WebGLRenderer({antialias:true}); rn.setPixelRatio(devicePixelRatio); rn.setSize(W,H);"
    " el.appendChild(rn.domElement);"
    " sc.add(new THREE.HemisphereLight(0xffffff,0x333344,2.2));"
    " var dl=new THREE.DirectionalLight(0xffffff,1.4); dl.position.set(2,3,2); sc.add(dl);"
    " var ct=new OrbitControls(cam,rn.domElement); ct.enableDamping=true;"
    " var tex=null,mixer=null,clock=new THREE.Clock();"
    " if(el.dataset.tex){tex=new THREE.TextureLoader().load(el.dataset.tex); tex.colorSpace=THREE.SRGBColorSpace; tex.flipY=false;}"
    " new FBXLoader().load(el.dataset.src,function(o){"
    "  o.traverse(function(c){ if(c.isMesh&&tex){ c.material=new THREE.MeshStandardMaterial({map:tex,roughness:0.85,metalness:0.0,side:THREE.DoubleSide}); }});"
    "  var b=new THREE.Box3().setFromObject(o),s=b.getSize(new THREE.Vector3()),ce=b.getCenter(new THREE.Vector3());"
    "  var md=Math.max(s.x,s.y,s.z)||1; o.position.sub(ce);"
    "  cam.position.set(0,md*0.25,md*1.9); cam.near=md/200; cam.far=md*200; cam.updateProjectionMatrix();"
    "  ct.target.set(0,0,0); ct.update(); sc.add(o);"
    # Embedded clips (Kimodo/Mixamo takes) play on loop; zero-length takes (an empty
    # "Take 001" next to the real one) are skipped. A small bar: pause/play plus the
    # clip, or a picker when there are several. No clip → the static view as before.
    "  var clips=(o.animations||[]).filter(function(a){ return a.duration>0; });"
    "  if(clips.length){"
    "   mixer=new THREE.AnimationMixer(o); var act=null;"
    "   var play=function(i){ if(act){act.stop();} act=mixer.clipAction(clips[i]); act.reset().play(); };"
    "   play(0);"
    "   var bar=document.createElement('div');"
    "   bar.style.cssText='position:absolute;left:10px;bottom:8px;display:flex;gap:8px;align-items:center;font-size:12px;color:#8a96a8';"
    "   var pb=document.createElement('button'); pb.type='button'; pb.className='btn secondary sm'; pb.textContent='\\u23f8';"
    "   pb.title='pause / play';"
    "   pb.onclick=function(){ mixer.timeScale=mixer.timeScale?0:1; pb.textContent=mixer.timeScale?'\\u23f8':'\\u25b6'; };"
    "   bar.appendChild(pb);"
    "   var lab=function(c,i){ return (c.name||('clip '+(i+1)))+' \\u00b7 '+c.duration.toFixed(2)+' s'; };"
    "   if(clips.length>1){"
    "    var sel=document.createElement('select');"
    "    clips.forEach(function(c,i){ var op=document.createElement('option'); op.value=String(i); op.textContent=lab(c,i); sel.appendChild(op); });"
    "    sel.onchange=function(){ play(+sel.value); }; bar.appendChild(sel);"
    "   } else { var sp=document.createElement('span'); sp.textContent=lab(clips[0],0); bar.appendChild(sp); }"
    "   el.style.position='relative'; el.appendChild(bar);"
    "  }"
    " },undefined,function(e){ el.innerHTML='<p style=\"padding:14px;color:#e89\">FBX-Vorschau fehlgeschlagen</p>'; });"
    " (function loop(){ requestAnimationFrame(loop); if(mixer){mixer.update(clock.getDelta());} ct.update(); rn.render(sc,cam); })();"
    "});"
    # BVH (motion clip, no mesh): the skeleton as a SkeletonHelper stick figure playing
    # its clip on loop over a floor grid, framed on frame 0. Same stage as the FBX one.
    "document.querySelectorAll('.splatview:not([data-init])').forEach(function(el){"
    " el.dataset.init='1'; el.style.position='relative';"
    " import('/ui/static/gaussian-splats-3d/gaussian-splats-3d.module.js').then(function(G){"
    "  var v=new G.Viewer({rootElement:el,selfDrivenMode:true,useBuiltInControls:true,sharedMemoryForWorkers:false,"
    "   dynamicScene:false,gpuAcceleratedSort:false,cameraUp:[0,-1,0],initialCameraPosition:[0,0,3],"
    "   initialCameraLookAt:[0,0,0],logLevel:G.LogLevel.None});"
    "  return v.addSplatScene(el.dataset.src,{format:G.SceneFormat.Ply,progressiveLoad:false,showLoadingUI:true,"
    "   splatAlphaRemovalThreshold:5}).then(function(){"
    "   var b=v.splatMesh.computeBoundingBox(true),s=b.getSize(new THREE.Vector3()),ce=b.getCenter(new THREE.Vector3());"
    "   var md=Math.max(s.x,s.y,s.z)||1;"
    "   v.camera.position.set(ce.x+md*1.7,ce.y-md*0.25,ce.z); v.camera.near=md/200; v.camera.far=md*200;"
    "   v.camera.updateProjectionMatrix(); v.controls.target.copy(ce); v.controls.update(); v.start();"
    "   var cap=document.createElement('div');"
    "   cap.textContent=v.splatMesh.getSplatCount().toLocaleString()+' gaussians \\u00b7 drag = orbit, wheel = zoom';"
    "   cap.style.cssText='position:absolute;left:10px;bottom:8px;font-size:12px;color:#8a96a8;pointer-events:none';"
    "   el.appendChild(cap);"
    "  });"
    " }).catch(function(e){ el.innerHTML='<p style=\"padding:14px;color:#e89\">Splat-Vorschau fehlgeschlagen</p>'; });"
    "});"
    # BVH: see above
    "document.querySelectorAll('.bvhview:not([data-init])').forEach(function(el){"
    " el.dataset.init='1';"
    " var W=el.clientWidth||480,H=el.clientHeight||420;"
    " var sc=new THREE.Scene(); sc.background=new THREE.Color(0x0c0e12);"
    " var cam=new THREE.PerspectiveCamera(45,W/H,0.1,1e5);"
    " var rn=new THREE.WebGLRenderer({antialias:true}); rn.setPixelRatio(devicePixelRatio); rn.setSize(W,H);"
    " el.appendChild(rn.domElement);"
    " var ct=new OrbitControls(cam,rn.domElement); ct.enableDamping=true;"
    " var mixer=null,clock=new THREE.Clock();"
    " new BVHLoader().load(el.dataset.src,function(r){"
    "  var root=r.skeleton.bones[0],grp=new THREE.Group(); grp.add(root);"
    "  var sh=new THREE.SkeletonHelper(root); sc.add(sh); sc.add(grp);"
    "  mixer=new THREE.AnimationMixer(grp); mixer.clipAction(r.clip).play(); mixer.update(0);"
    "  grp.updateMatrixWorld(true);"
    "  var b=new THREE.Box3();"
    "  r.skeleton.bones.forEach(function(bn){ b.expandByPoint(bn.getWorldPosition(new THREE.Vector3())); });"
    "  var s=b.getSize(new THREE.Vector3()),ce=b.getCenter(new THREE.Vector3());"
    "  var md=Math.max(s.x,s.y,s.z)||1;"
    "  var g=new THREE.GridHelper(md*6,24,0x3a4554,0x232a35); g.position.set(ce.x,b.min.y,ce.z); sc.add(g);"
    "  cam.position.set(ce.x+md*0.9,ce.y+md*0.35,ce.z+md*1.9); cam.near=md/200; cam.far=md*200; cam.updateProjectionMatrix();"
    "  ct.target.copy(ce); ct.update();"
    "  var cap=document.createElement('div');"
    "  cap.textContent=r.clip.duration.toFixed(2)+' s \\u00b7 '+r.skeleton.bones.length+' bones';"
    "  cap.style.cssText='position:absolute;left:10px;bottom:8px;font-size:12px;color:#8a96a8';"
    "  el.style.position='relative'; el.appendChild(cap);"
    " },undefined,function(e){ el.innerHTML='<p style=\"padding:14px;color:#e89\">BVH-Vorschau fehlgeschlagen</p>'; });"
    " (function loop(){ requestAnimationFrame(loop); if(mixer){mixer.update(clock.getDelta());} ct.update(); rn.render(sc,cam); })();"
    "});"
    "};"
    "window.gwFbxScan();"
    "window.gwLiveHooks = window.gwLiveHooks || [];"
    "window.gwLiveHooks.push(window.gwFbxScan);"
    '</script>')


def _is_bvh(r: dict) -> bool:
    """A result entry is a BVH motion clip. Keyed on the file EXTENSION, not mime/kind:
    rows stored before .bvh had a label carry ("application/octet-stream", "image")
    and must still get the viewer."""
    return os.path.splitext(r.get("name") or r.get("filename") or "")[1].lower() == ".bvh"


def _is_fbx(r: dict) -> bool:
    """A result entry is an FBX (by extension: .fbx is labelled application/octet-stream,
    so the mime cannot tell it from any other binary)."""
    return os.path.splitext(r.get("name") or r.get("filename") or "")[1].lower() == ".fbx"


def _fbx_tex_url(entries: list, base: str) -> Optional[str]:
    """The texture for an FBX viewer: the generic (UniRig) FBX carries only a dead
    temp-path reference, so a sibling image result is applied as the material map —
    one named *basecolor* if there is one, else the first image."""
    tex_url = None
    for r in entries:
        if (r.get("mime") or "").startswith("image/"):
            u = f"{base}{r['n']}"
            if "basecolor" in (r.get("name") or "").lower():
                return u
            tex_url = tex_url or u
    return tex_url


def _fbx_cell(src: str, tex_url: Optional[str], label: str, dl: str, box: str) -> str:
    """FBX viewer + download card. data-live-skip: the server renders this div EMPTY
    and gwFbxScan fills it client-side (data-init + a three.js canvas). A morph would
    strip both back out — the attribute is not in the server's markup and the canvas
    is not in its children — and the viewer would go black with nothing in any log.
    The page showing it must hoist _FBX_VIEWER_JS."""
    tex_attr = f' data-tex="{_esc(tex_url)}"' if tex_url else ""
    return (f'<div><div class="fbxview" data-live-skip data-src="{src}"{tex_attr} '
            f'style="{box};background:#0c0e12;border:1px solid #313a46;border-radius:10px"></div>'
            f"<div>{_dl_card(src, label, dl=dl, compact=True)}</div></div>")


_SPLAT_PLY: dict = {}        # (path, size, mtime) → bool — results never change


def _is_splat_ply(r: dict, path: Optional[str]) -> bool:
    """A result entry is a 3D Gaussian Splatting PLY (IDOL, Budget3D, …): .ply by name AND
    a header with the 3DGS vertex properties (f_dc_0 + opacity, no faces). A mesh or plain
    point-cloud PLY stays a download card. Header-only read (≤ 16 KB), cached per file."""
    name = r.get("name") or r.get("filename") or ""
    if os.path.splitext(name)[1].lower() != ".ply" or not path:
        return False
    try:
        st = os.stat(path)
        key = (path, st.st_size, st.st_mtime_ns)
        if key not in _SPLAT_PLY:
            with open(path, "rb") as fh:
                head = fh.read(16384)
            end = head.find(b"end_header")
            hdr = head[:end] if end >= 0 else b""
            _SPLAT_PLY[key] = (hdr.startswith(b"ply") and b" f_dc_0" in hdr and b" opacity" in hdr
                               and b"element face" not in hdr)
            if len(_SPLAT_PLY) > 2048:
                _SPLAT_PLY.pop(next(iter(_SPLAT_PLY)))
        return _SPLAT_PLY[key]
    except OSError:
        return False


def _splat_cell(src: str, label: str, dl: str, box: str) -> str:
    """Gaussian-splat viewer (gaussian-splats-3d, MIT, bundled under /ui/static) + download
    card. Rendered EMPTY and filled client-side by gwFbxScan's .splatview half, which
    imports the library only when a splat is on the page; data-live-skip as for FBX."""
    return (f'<div><div class="splatview" data-live-skip data-src="{src}" '
            f'style="{box};background:#0c0e12;border:1px solid #313a46;border-radius:10px;overflow:hidden"></div>'
            f"<div>{_dl_card(src, label, dl=dl, compact=True)}</div></div>")


def _bvh_cell(src: str, label: str, dl: str, box: str) -> str:
    """BVH viewer + download card. The div is rendered EMPTY and filled client-side by
    gwFbxScan's .bvhview half (_FBX_VIEWER_JS), so the page showing it must hoist that
    module; data-live-skip keeps a morph from stripping the canvas back out."""
    return (f'<div><div class="bvhview" data-live-skip data-src="{src}" '
            f'style="{box};background:#0c0e12;border:1px solid #313a46;border-radius:10px"></div>'
            f"<div>{_dl_card(src, label, dl=dl, compact=True)}</div></div>")


_TXT_SHOW_MAX = 64 * 1024          # shown inline; the download card has the rest


def _is_text_result(r: dict) -> bool:
    return (r.get("mime") or "").lower().startswith("text/")


def _text_result_html(path: Optional[str], src: str, label: str, dl: str) -> str:
    """A text artifact (the prompt a magic-prompt node used, a .txt sidecar) as a READABLE
    block, full width under the pictures — a download card hid which prompt drew them.
    Read capped (_TXT_SHOW_MAX); an unreadable file is just the download card."""
    text, cut = None, False
    try:
        with open(path or "", "rb") as fh:
            raw = fh.read(_TXT_SHOW_MAX + 1)
        cut = len(raw) > _TXT_SHOW_MAX
        text = raw[:_TXT_SHOW_MAX].decode("utf-8", "replace")
    except OSError:
        pass
    card = _dl_card(src, label, dl=dl, compact=True)
    if text is None:
        return f"<div>{card}</div>"
    note = (f"<div class='muted' style='font-size:12px'>first {_TXT_SHOW_MAX // 1024} KB shown"
            f" — download for the rest</div>" if cut else "")
    return (f'<div class="txtres"><div class="txtres-h">{card}</div>'
            f'<pre class="txtres-body">{_esc(text.strip())}</pre>{note}</div>')


def _job_thumbs(jid: str, kind: str, entries: list) -> str:
    """Gallery of artifact thumbnails (kind = 'input'|'result'). Images link to the
    full file; video/audio play inline; GLB → <model-viewer>; FBX → a three.js 3D
    viewer textured with the sibling basecolor PNG; BVH → an animated three.js
    skeleton; other files (any non-image mime) → a download card.

    Emits no import map and no viewer INIT of its own: the three.js module and its
    import map (_FBX_VIEWER_JS) and the model-viewer module are hoisted by the calling
    page, because this gallery is exactly the markup a live morph inserts mid-session
    and the morph drops every <script> it would insert. A GLB cell still carries
    _media_tag's own <script type="module" src=...> for model-viewer — byte-identical
    to the hoisted one and turned into a comment by adopt(), so it is inert either
    way."""
    base = f"/ui/job/{_esc(jid)}/input/" if kind == "input" else f"/ui/playground/result/{_esc(jid)}/"
    style = "max-width:260px;max-height:260px;border:1px solid #313a46;border-radius:8px"
    box3d = "width:720px;max-width:100%;height:640px"
    tex_url = _fbx_tex_url(entries, base)
    cells = texts = ""
    for r in entries:
        src = f"{base}{r['n']}"
        m, mk = (r.get("mime") or "").lower(), (r.get("kind") or "").lower()
        name = r.get("name") or ""
        dl = f' download="{_esc(name)}"' if name else " download"
        label = name or f"artifact {r['n']}"
        if _is_text_result(r):                            # readable, below the pictures
            rp = jobs.result_path(jid, r["n"]) if kind == "result" else jobs.input_path(jid, r["n"])
            texts += _text_result_html(rp[0] if rp else None, src, label, dl)
        elif mk in ("video", "audio") or m.startswith("video/") or m.startswith("audio/"):
            cells += f"<div>{_media_tag(src, r.get('mime'), r.get('kind'), style=style)}</div>"
        elif m in ("model/gltf-binary", "model/gltf+json"):   # GLB → <model-viewer> + download
            st = None
            if m == "model/gltf-binary":
                rp = jobs.result_path(jid, r["n"]) if kind == "result" else jobs.input_path(jid, r["n"])
                st = _glb_stats(rp[0]) if rp else None
            stats = _glb_stats_html(st) if kind == "result" else ""
            cells += (f"<div>{_media_tag(src, r.get('mime'), 'file', style=box3d, glb_stats=st)}{stats}"
                      f"<div>{_dl_card(src, label, dl=dl, compact=True)}</div></div>")
        elif _is_fbx(r):                                  # FBX → three.js viewer + download
            cells += _fbx_cell(src, tex_url, label, dl, box3d)
        elif _is_bvh(r):                                  # BVH → animated skeleton + download
            cells += _bvh_cell(src, label, dl, box3d)
        elif _is_splat_ply(r, (lambda rp: rp[0] if rp else None)(
                jobs.result_path(jid, r["n"]) if kind == "result" else jobs.input_path(jid, r["n"]))):
            cells += _splat_cell(src, label, dl, box3d)   # 3DGS PLY → splat viewer + download
        elif (mk == "file" or m.startswith("text/") or m == "application/json"
              or (m and not m.startswith("image/"))):
            # Last clause: a non-image mime is never an <img> — the old fallback label
            # ("application/octet-stream", "image") is how a .json sidecar got drawn
            # as a broken image.
            cells += _dl_card(src, label, dl=dl, mime=(r.get("mime") or "file"))
        else:
            img = f"<a href='{src}' target='_blank'><img src='{src}' style='{style}'></a>"
            dims = None
            if kind == "result":
                rp = jobs.result_path(jid, r["n"])
                dims = _image_dims(rp[0]) if rp else None
            if dims:
                # the delivered file's real pixel size — the thumbnail is scaled to
                # 260 px, so "did the upscale / the 1536² request actually land?" was
                # unanswerable without downloading the file
                cells += (f"<div>{img}<div class='muted' style='font-size:12px;margin-top:2px'>"
                          f"{dims[0]} × {dims[1]} px</div></div>")
            else:
                cells += img
    return f"<div style='display:flex;gap:10px;flex-wrap:wrap;margin:8px 0'>{cells}</div>{texts}"


_IMG_DIMS: dict = {}         # (path, size, mtime) → (w, h) | None — results never change


def _image_dims(path: str) -> Optional[tuple]:
    """(width, height) of an image file from its HEADER (PIL opens lazily; no pixel
    decode), cached per file. None for anything PIL cannot identify — the caption is
    decoration, never an error."""
    try:
        st = os.stat(path)
        key = (path, st.st_size, st.st_mtime_ns)
        if key not in _IMG_DIMS:
            from PIL import Image
            with Image.open(path) as im:
                _IMG_DIMS[key] = (int(im.size[0]), int(im.size[1]))
            if len(_IMG_DIMS) > 2048:
                _IMG_DIMS.pop(next(iter(_IMG_DIMS)))
        return _IMG_DIMS[key]
    except Exception:
        return None


def _runpod_table(m: dict) -> str:
    """A RunPod run's facts on the job page — '' for every other run."""
    if not m.get("runpod_job_id"):
        return ""
    rows = [("RunPod job", _esc(str(m["runpod_job_id"])))]
    if isinstance(m.get("delay_ms"), (int, float)):
        rows.append(("queue + cold start", f"{m['delay_ms'] / 1000:.1f} s"))
    if isinstance(m.get("execution_ms"), (int, float)):
        rows.append(("execution", f"{m['execution_ms'] / 1000:.1f} s"))
    if m.get("cost_est_usd") is not None:
        rows.append(("cost estimate", f"${_esc(str(m['cost_est_usd']))} — {_esc(str(m.get('cost_basis') or ''))}"))
    if m.get("worker_version"):
        rows.append(("worker", _esc(str(m["worker_version"]))))
    if "runpod_cancelled_at_restart" in m:
        rows.append(("cancelled at restart", "yes" if m["runpod_cancelled_at_restart"] else
                     "<b>unconfirmed — check the RunPod console</b>"))
    body = "".join(f"<tr><td class='muted'>{k}</td><td>{v}</td></tr>" for k, v in rows)
    return f"<h3>RunPod</h3><table>{body}</table>"


def _hw_num(v):
    """A device reading from a job row as a float, or None — the row was written by
    whatever version (and whatever backend monitor) ran the job."""
    if isinstance(v, bool) or not isinstance(v, (int, float)) or v != v or v < 0:
        return None
    return float(v)


def _mem(mib) -> str:
    """MiB as the job page prints memory: below 1 GiB in MB, else GB with one decimal."""
    return f"{mib:.0f} MB" if mib < 1024 else f"{mib / 1024:.1f} GB"


def _spark(vals, top, color: str) -> str:
    """A 64x14 inline-SVG curve of `vals` against `top` (area + line) — '' with fewer
    than two usable points. Pure markup: the job page is a live page and gets no
    script for this."""
    pts = [x for x in map(_hw_num, vals if isinstance(vals, list) else []) if x is not None]
    if len(pts) < 2:
        return ""
    top = max(_hw_num(top) or 0.0, max(pts)) or 1.0
    w, h = 64.0, 14.0
    xy = [(i * w / (len(pts) - 1), h - 1 - min(v / top, 1.0) * (h - 2))
          for i, v in enumerate(pts)]
    line = " ".join(f"{x:.1f},{y:.1f}" for x, y in xy)
    return (f"<svg width='64' height='14' viewBox='0 0 64 14' "
            f"style='vertical-align:-2px;margin:0 3px' aria-hidden='true'>"
            f"<polygon points='0,{h:.0f} {line} {w:.0f},{h:.0f}' fill='{color}' fill-opacity='.22'/>"
            f"<polyline points='{line}' fill='none' stroke='{color}' stroke-width='1.2' "
            f"stroke-linejoin='round'/></svg>")


_HW_GPU_COLOR, _HW_VRAM_COLOR = "#7fd18b", "#d6a85c"


def _node_times_table(m: dict) -> str:
    """Where a ComfyUI run's time went: seconds and share per node, in execution
    order — the record (`meta.node_times`, nodeprofile.record) the next run of the
    alias reads its whole-workflow progress against. '' without one.

    With device readings in the record (nodeprofile.note_hw) each node also shows its
    mean GPU load and peak VRAM, and the heading carries the run's two curves. Only
    the columns that HAVE data are rendered: a record without readings is the table
    it always was, and a box without a load monitor shows VRAM alone."""
    rec = m.get("node_times")
    if not isinstance(rec, dict) or not rec.get("nodes"):
        return ""
    total = float(rec.get("total_s") or 0) or sum(float(n.get("s") or 0) for n in rec["nodes"]) or 1.0
    hw = rec.get("hw") if isinstance(rec.get("hw"), dict) else {}
    gpu_avg, vram_max, vram_total = (_hw_num(hw.get(k)) for k in ("gpu_avg", "vram_max", "vram_total"))
    has_gpu = gpu_avg is not None or any(_hw_num(n.get("gpu")) is not None for n in rec["nodes"])
    has_vram = vram_max is not None or any(_hw_num(n.get("vram")) is not None for n in rec["nodes"])
    num = "text-align:right;white-space:nowrap;padding-left:6px"
    rows = []
    for n in rec["nodes"]:
        sec = float(n.get("s") or 0)
        pct = min(100.0, sec * 100.0 / total)
        steps = f" <span class='muted'>· {int(n['steps'])} steps</span>" if n.get("steps") else ""
        g, v = _hw_num(n.get("gpu")), _hw_num(n.get("vram"))
        cells = ""
        if has_gpu:
            cells += (f"<td style='{num};color:{_HW_GPU_COLOR}'>"
                      f"{'' if g is None else f'{min(g, 100.0):.0f}%'}</td>")
        if has_vram:
            cells += (f"<td style='{num};color:{_HW_VRAM_COLOR}'>"
                      f"{'' if v is None else _mem(v)}</td>")
        rows.append(
            f"<tr><td>{_esc(n.get('title') or n.get('id'))} <span class='muted'>#{_esc(n.get('id'))}</span>{steps}</td>"
            f"<td style='text-align:right;white-space:nowrap'>{_dur(sec * 1000)}</td>"
            f"<td style='width:{90 if cells else 160}px'><div style='height:6px;background:#232a35;border-radius:3px;overflow:hidden'>"
            f"<div style='height:6px;width:{pct:.1f}%;background:#6cb0ef'></div></div></td>"
            f"<td class='muted' style='text-align:right;white-space:nowrap'>{pct:.0f}%</td>{cells}</tr>")
    head = ""
    if has_gpu or has_vram:
        head = ("<tr class='muted' style='font-size:11px'><td colspan='4'></td>"
                + (f"<td style='{num}'>GPU</td>" if has_gpu else "")
                + (f"<td style='{num}'>VRAM</td>" if has_vram else "") + "</tr>")
    summary = []
    if gpu_avg is not None:
        summary.append(f"<span style='white-space:nowrap'>GPU{_spark(hw.get('gpu'), 100, _HW_GPU_COLOR)}"
                       f"⌀ {min(gpu_avg, 100.0):.0f}%</span>")
    if vram_max is not None:
        of = f" / {_mem(vram_total)}" if vram_total else ""
        peak = _mem(vram_max)
        if of and peak.endswith(" GB") and of.endswith(" GB"):
            peak = peak[:-3]                  # "3.0 / 8.0 GB", the unit once
        summary.append(f"<span style='white-space:nowrap'>VRAM"
                       f"{_spark(hw.get('vram'), vram_total or vram_max, _HW_VRAM_COLOR)}"
                       f"max {peak}{of}</span>")
    title = "<h3>Time per node</h3>"
    if summary:
        title = ("<div style='display:flex;align-items:baseline;justify-content:space-between;"
                 "gap:4px 12px;flex-wrap:wrap'><h3 style='flex:0 0 auto'>Time per node</h3>"
                 f"<span class='muted' style='font-size:12px;display:flex;gap:12px;flex-wrap:wrap'>"
                 f"{''.join(summary)}</span></div>")
    foot = [f"total {_dur(total * 1000)}"]
    if rec.get("cached"):
        foot.append(f"{len(rec['cached'])} node(s) served from ComfyUI's cache")
    if isinstance(rec.get("wait_s"), (int, float)) and rec["wait_s"] >= 1:
        foot.append(f"{_dur(rec['wait_s'] * 1000)} before the first node ran")
    if has_gpu or has_vram:
        foot.append(("GPU load is the mean, VRAM the highest reading while the node ran" if has_gpu and has_vram
                     else "GPU load is the mean while the node ran" if has_gpu
                     else "VRAM is the highest reading while the node ran")
                    + " (sampled every 1–2 s) — whole device, not this job alone")
    return (f"{title}<table>{head}{''.join(rows)}</table>"
            f"<p class='muted' style='margin:4px 0 0'>{' · '.join(foot)}</p>")


def _cloud_table(title: str, m: dict) -> str:
    """One cloud run (Meshy, Tripo) in the job view: the body actually sent (image data
    replaced by its size) plus the task id — the id is what the vendor's own dashboard is
    searched by, and the body answers "which options did this run use?" without
    re-deriving them from today's config. '' when `m` is not a cloud run (no task id).
    The vendor is substituted from the run's own meta.
    `meshy_task_id` is read as well: rows written before the kind existed carry only that
    key and no `cloud`, and a job view that suddenly renders nothing for them would look
    like the run was never recorded."""
    tid = m.get("cloud_task_id") or m.get("meshy_task_id")
    if not tid or not m.get("request"):
        return ""
    kind = m.get("cloud") or "meshy"
    vendor = adapters.cloud_module(kind).VENDOR if kind in adapters.CLOUD_MODULES else str(kind)
    rows = "".join(f"<tr><td><code>{_esc(str(k))}</code></td>"
                   f"<td>{_esc(json.dumps(v) if isinstance(v, (list, dict)) else str(v))}</td></tr>"
                   for k, v in (m.get("request") or {}).items())
    cr = m.get("consumed_credits")
    # A vendor may run SEVERAL tasks for one generation (Tripo: rig-check, the main task,
    # every convert and animation clip). Each is billed and each has its own id in the
    # vendor's dashboard, so they are listed instead of hidden behind the last one.
    tasks = m.get("tasks") if isinstance(m.get("tasks"), list) else []
    trows = "".join(f"<tr><td>{_esc(str((t or {}).get('role') or ''))}</td>"
                    f"<td><code>{_esc(str((t or {}).get('task_id') or ''))}</code></td>"
                    f"<td>{_esc(str((t or {}).get('credits')))}</td></tr>" for t in tasks)
    sub = (f"<p class='hint' style='margin:8px 0 2px'>tasks</p>"
           f"<table><tr><th>role</th><th>task id</th><th>credits</th></tr>{trows}</table>"
           if trows else "")
    return (f"<h3>{_esc(title.replace('Cloud', vendor))} "
            f"<span class='muted' style='font-weight:normal'>· task "
            f"<code>{_esc(str(tid))}</code> · {_esc(str(m.get('endpoint') or ''))}"
            f"{' · ' + _esc(str(cr)) + ' credits' if cr is not None else ''}</span></h3>"
            f"<table>{rows}</table>{sub}")


def _lora_landing(params: dict, placed: list) -> dict:
    """{client param: 'node.field'} — the stack slot each client `lora_N` (and its
    `strength_N`) actually landed on. The cascade moves a client's `lora_01` past a
    pinned slot (an alias pinning `lora_01` runs it in `lora_02`), so the raw param key
    alone misreads as "slot 1 used twice". `placed` is the job's `meta.loras`
    (`node.field=value`): the `loras:[…]` list placements first, then the cascade's in
    client-index order — so client params are matched by value from the END, highest
    index first. A LoRA that found no free slot gets no entry."""
    pool = []
    for e in placed or []:
        slot, _, val = str(e).partition("=")
        pool.append([slot, val, False])
    client = sorted(((int(m.group(1)), k) for k in params
                     if (m := adapters._LORA_SLOT_RE.match(k))
                     and str(params[k]) not in ("", "None")), reverse=True)
    out = {}
    for idx, k in client:
        hit = next((p for p in reversed(pool) if not p[2] and p[1] == str(params[k])), None)
        if hit is None:
            continue
        hit[2] = True
        out[k] = hit[0]
        node, _, fld = hit[0].partition(".")
        for sk in (f"strength_{idx:02d}", f"strength_{idx}"):
            if sk in params:
                out[sk] = f"{node}.{fld.replace('lora_', 'strength_', 1)}"
    return out




def _job_cost_text(meta: dict, alias: str, status: str = "done") -> str:
    """The cost line next to a cloud job's Output heading: what the vendor billed when
    the run recorded it (wiro `cost_usd`, Meshy/Tripo/LU `consumed_credits`, RunPod's
    execution-time estimate), else the catalog's price for the model, labelled as such
    (Venice and NanoGPT report no per-task cost) — never for a failed job, whose bill
    a list price cannot tell. '' for a local (ComfyUI) job."""
    if not (meta.get("cloud") or meta.get("cloud_task_id") or meta.get("runpod_job_id")):
        return ""
    num = lambda v: v if isinstance(v, (int, float)) and not isinstance(v, bool) else None
    if num(meta.get("cost_usd")) is not None:
        return f"cost ${_usd_rate(float(meta['cost_usd']))}"
    if num(meta.get("consumed_credits")) is not None:
        return f"cost {meta['consumed_credits']:g} credits"
    if num(meta.get("cost_est_usd")) is not None:
        return f"cost ≈ ${_usd_rate(float(meta['cost_est_usd']))} (estimate)"
    if status == "failed":
        return ""
    try:
        listed = _media_price_short(_media_price(alias)) if alias else ""
    except Exception:                       # a price lookup must never break the job view
        listed = ""
    return f"price list {listed}" if listed and listed != "price ?" else "cost unknown"


async def job_detail_page(job_id: str, request: Request):
    """Input (prompt/params/reference images) + output artifacts of one job."""
    if not jobs.is_active():
        return _inactive()
    job = await asyncio.to_thread(jobs.get, job_id)       # live page: a tick every 2 s
    back = _btn("← Back to Media Jobs", "/ui/jobs?sub=media", "secondary")
    if job is None:
        return HTMLResponse(_page("Job", f"<div class='bar'><h2>Job</h2>{back}</div>"
            f"<p class='bad'>job {_esc(job_id)} not found (or pruned past its TTL).</p>", "jobs"), status_code=404)
    st = job["status"]
    meta = job.get("meta") or {}
    inp = meta.get("inputs") or {}
    prompt, neg = inp.get("prompt") or "", inp.get("negative_prompt") or ""
    params = inp.get("params") or {}
    # candidate for the backend this job ran on → mapping (param→node), pinned (fixed),
    # bypass set and workflow. Params + pinned that target a BYPASSED node are struck
    # (they had no effect — the node was removed); a bypassed node with no param/pin is
    # listed separately. Bypass comes from the alias config (matches the pinned source).
    cand = {}
    if store.is_active():
        cs = await asyncio.to_thread(store.get, job["alias"]) or []
        cand = next((x for x in cs if x.get("backend") == job["backend"]), cs[0] if cs else None) or {}
    mapping = cand.get("mapping") or {}
    pinned = cand.get("fixed") or []
    wf = cand.get("workflow_json") or {}
    bypassed = {str(x) for x in (cand.get("bypass") or [])}
    covered = set()                          # bypassed nodes surfaced (struck) via a param/pin
    _STRIKE = " style='text-decoration:line-through;opacity:.55'"

    def _byp(nid):                           # (td-style, tag) if node is bypassed, marking it covered
        if nid and nid in bypassed:
            covered.add(nid)
            return _STRIKE, " <span class='muted'>· bypassed</span>"
        return "", ""

    def _param_node(key):                    # the node a params-table key maps to (param OR label)
        for p, m in mapping.items():
            if p == key or ((m or {}).get("label") or "").strip() == key:
                return str((m or {}).get("node"))
        return None

    landing = _lora_landing(params, meta.get("loras"))   # client lora_N → the slot it ran in
    prow = []
    for k, v in params.items():
        s, tag = _byp(_param_node(k))
        if k in landing:
            node, _, fld = landing[k].partition(".")
            tag += (f" <span class='muted' title='client LoRAs fill the next free stack "
                    f"slot; pinned slots are skipped'>→ {_esc(fld)} · node {_esc(node)}</span>")
        prow.append(f"<tr><td{s}><code>{_esc(k)}</code></td><td{s}>{_esc(str(v))}{tag}</td></tr>")
    prows = "".join(prow)
    frow = []
    for b in pinned:
        s, tag = _byp(str(b.get("node")))
        frow.append(f"<tr><td{s}><code>{_esc(b.get('field'))}</code></td>"
                    f"<td{s}>{_esc(str(b.get('value')))}{tag}</td></tr>")
    frows = "".join(frow)
    in_imgs = meta.get("input_images", [])
    inbox = ""
    if prompt:
        inbox += f"<h3>Prompt</h3><pre class='chatout'>{_esc(prompt)}</pre>"
    if neg:
        inbox += f"<h3>Negative</h3><pre class='chatout'>{_esc(neg)}</pre>"
    ptbl = f"<h3>Params</h3><table>{prows}</table>" if prows else ""
    ftbl = (f"<h3>Pinned values <span class='muted' style='font-weight:normal'>· {_esc(job['backend'])}</span></h3>"
            f"<table>{frows}</table>") if frows else ""
    if ptbl or ftbl:
        inbox += (f"<div style='display:flex;gap:28px;flex-wrap:wrap;align-items:flex-start'>"
                  f"<div>{ptbl}</div><div>{ftbl}</div></div>")
    # bypassed nodes with no param/pin of their own → list them as skipped
    extra_byp = sorted((n for n in bypassed if n not in covered), key=lambda n: (len(n), n))
    if extra_byp:
        def _byp_li(nid):
            n = wf.get(nid) or {}
            t = (n.get("_meta") or {}).get("title", "")
            cls = n.get("class_type", "") or "(stale — not in workflow)"
            return f"<li><code>{_esc(nid)}</code> {_esc(cls)}" + (f" · {_esc(t)}" if t else "") + "</li>"
        inbox += ("<h3>Bypassed nodes <span class='muted' style='font-weight:normal'>· skipped, no param/pin</span></h3>"
                  f"<ul class='muted' style='margin:4px 0 0 18px'>{''.join(_byp_li(n) for n in extra_byp)}</ul>")
    if in_imgs:
        # the content hash identifies WHICH bytes this run actually processed — the
        # same guarantee `results[]` gives for the output side.
        ids = "".join(f"<li><code>{_esc(r.get('slot') or r['n'])}</code> · "
                      f"sha256 <code>{_esc((r.get('sha256') or '?')[:16])}</code>"
                      + (f" · {r['bytes'] / 1024:.0f} kB" if r.get("bytes") else "") + "</li>"
                      for r in in_imgs)
        inbox += (f"<h3>Reference images</h3>{_job_thumbs(job_id, 'input', in_imgs)}"
                  f"<ul class='muted' style='margin:4px 0 0 18px;font-size:12px'>{ids}</ul>")
    if not inbox:
        inbox = "<p class='muted'>No stored inputs (job predates this feature).</p>"
    inbox += _cloud_table("Cloud", meta)
    inbox += _runpod_table(meta)
    if st in ("queued", "running"):
        # A long render used to be a spinner and nothing else — the one question it
        # could not answer was whether anything was still happening. The backend's step
        # feed answers it: a bar that moves, the node that is counting, and an ETA from
        # the seconds per step measured in THIS run. No feed → the plain line as before.
        outbox = f"<p>⏳ <b>{_esc(_job_status_text(job))}</b> · this view auto-updates</p>"
        live = _job_progress(job_id) or {}
        if live.get("fraction") is not None:
            pct = min(100, int(live["fraction"] * 100))
            eta = (f" · ~{_dur(live['eta_s'] * 1000)} left"
                   if live.get("eta_s") is not None else "")
            name = (f"{_esc(live['node_title'])} <span class='muted'>#{_esc(live['node'])}</span>"
                    if live.get("node_title") and live.get("node")
                    else (f"node {_esc(live['node'])}" if live.get("node") else ""))
            counter = (f" {live['step']}/{live['steps']}"
                       if live.get("step") is not None and live.get("steps") else "")
            if live.get("basis") == "profile":
                # whole workflow, read against the node times of earlier runs; the
                # running node (and its sampler counter) is the detail line
                runs = live.get("profile_runs") or 0
                src = ("other backends" if live.get("profile_foreign") else "this backend")
                text = (f"{pct}% of the workflow{eta}"
                        f"<br><span style='font-size:12px'>{name}{counter}"
                        f" · based on {runs} earlier run{'s' if runs != 1 else ''} on {src}</span>")
            else:
                nodes = (f" · {live['nodes_done']}/{live['nodes_total']} nodes"
                         if live.get("nodes_total") else "")
                text = (f"step {live.get('step')}/{live.get('steps')} ({pct}%){eta}"
                        f"{' · ' + name if name else ''}{nodes}")
            outbox += (
                f"<div style='max-width:520px;margin:6px 0 2px'>"
                f"<div style='height:8px;background:#232a35;border-radius:4px;overflow:hidden'>"
                f"<div style='height:8px;width:{pct}%;background:#6cb0ef'></div></div>"
                f"<p class='muted' style='margin:4px 0 0'>{text}</p></div>")
    elif st == "failed":
        outbox = f"<p class='bad'>✗ failed</p><pre class='err'>{_esc(job.get('error'))}</pre>"
    elif job.get("results"):
        outbox = _job_thumbs(job_id, "result", job["results"])
    else:
        outbox = "<p class='muted'>No artifacts.</p>"
    if st not in ("queued", "running"):
        outbox += _node_times_table(meta)
    exp = " · <span class='bad'>expired</span>" if job.get("expired") else ""
    cost = _job_cost_text(meta, job.get("alias") or "", st)
    cost_html = (f" <span class='muted' style='font-weight:normal;font-size:14px'>· {_esc(cost)}</span>"
                 if cost else "")
    info = (f"<p class='muted'>task {_esc(job['task'])} · alias {_esc(job['alias'])} · backend "
            f"{_esc(job['backend'])} · owner {_esc(job['owner'])} · {_age(job['created'])}{exp}</p>")
    cancel_btn = (_btn("✕ Cancel", f"/ui/job/{_q(job_id)}/cancel", "danger", confirm="Cancel this job?")
                  if st in ("queued", "running") else "")
    # Load this job's inputs (prompt/params + reference images) into the Media Playground.
    to_pg = (_btn("→ Send to Playground", f"/ui/job/{_q(job_id)}/to-playground",
                  title="Copy this job's prompt, params and reference images into the Media Playground")
             if store.is_active() and job.get("task") != "response" else "")
    # prev/next in the Media Jobs list (newest first); hidden at the ends.
    handover = await _job_handover_html(job_id, job)
    msg = ((getattr(request, "query_params", None) or {}).get("msg", "") or "")[:600]
    msg_html = f"<p class='hint' role='status' data-k='job-msg'><b>{_esc(msg)}</b></p>" if msg else ""
    newer, older = await asyncio.to_thread(jobs.neighbors, job_id)
    nav = ((_btn("‹ Prev", f"/ui/job/{_q(newer)}", "secondary", title="Newer job") if newer else "")
           + (_btn("Next ›", f"/ui/job/{_q(older)}", "secondary", title="Older job") if older else ""))
    # Both 3D viewers are hoisted UNCONDITIONALLY, exactly as _playground_body hoists
    # model-viewer: this page is live while the job runs, and _LIVE_JS strips every
    # <script> out of the subtree it morphs in. A GLB or FBX that only appears when the
    # job finishes would otherwise arrive without its viewer — an un-upgraded custom
    # element or an uninitialised div, i.e. a permanently black box, and `data-live`
    # vanishes in that same response so the poller stops and it never self-heals.
    # Custom elements upgrade on their own once model-viewer is defined; the FBX side
    # needs the gwFbxScan hook on top (the module body runs when there is nothing to
    # scan yet). Both files are local static and browser-cached.
    # ORDER IS LOAD-BEARING: _FBX_VIEWER_JS carries the import map, and an import map
    # inserted after a module script's load has been triggered is REJECTED outright by
    # every engine without the "multiple import maps" support (Chrome < 133, older
    # Firefox/Safari) — the model-viewer <script type="module" src> starts loading the
    # moment it is parsed. The FBX module would then die on "Failed to resolve module
    # specifier 'three'", gwFbxScan would never exist and the viewer stays a black box
    # with nothing in any log. So the import map goes FIRST. Pinned by
    # test_admin_live.LiveScriptInvariant.test_import_map_precedes_any_module_script.
    page = (f'{_FBX_VIEWER_JS}<script type="module" src="{_MODELVIEWER_SRC}"></script>'
            f"<div class='bar'><h2>Job <code title=\"{_esc(job_id)}\">{_esc(job_id[:12])}</code> "
            f"<button type='button' class='btn secondary sm' data-copy=\"{_esc(job_id)}\" "
            f"title='copy the full job id'>📋 Copy ID</button> "
            f"<span class='badge {_JOB_SCLS.get(st, 'muted')}'>{_esc(_job_status_text(job))}</span></h2>"
            f"<div style='display:flex;gap:8px'>{cancel_btn}{to_pg}{nav}{back}</div></div>{msg_html}{info}{handover}"
            f"<div style='display:flex;gap:28px;flex-wrap:wrap;align-items:flex-start'>"
            f"<div style='flex:1;min-width:320px'><h2>Input</h2>{inbox}</div>"
            f"<div style='flex:1;min-width:320px'><h2>Output{cost_html}</h2>{outbox}</div></div>"
            + (_JOB_TICK if st in ("queued", "running") else ""))
    return HTMLResponse(_page("Job", page, "jobs", refresh=(2 if st in ("queued", "running") else None)))


async def playground_kept(param: str, request: Request):
    """GET: the session user's kept Playground image for one stash key — the thumbnail
    next to "✓ kept". Images only (a kept mesh is never served as a picture); the URL
    carries ?v=<content hash>, so a replaced image is a new URL and may be cached."""
    entry = _pg_images.get(_session_user(request) or "default", {}).get(param)
    if not isinstance(entry, tuple) or not _pg_is_image(entry[1]):
        raise HTTPException(404, "no kept image")
    data = bytes(entry[1])
    return Response(content=data, media_type=jobs._img_mime(data),
                    headers={"Cache-Control": "private, max-age=3600"})


async def job_input(job_id: str, n: int):
    ip = jobs.input_path(job_id, n)
    if ip is None:
        raise HTTPException(404, "input not found")
    path, mime = ip
    return FileResponse(path, media_type=mime)


def _job_drawn_values(mapping: dict, meta: dict) -> dict:
    """{param: value} of the values the GATEWAY drew for a job (auto-seed, 🎲 request
    fields) — they never reach `inputs.params`, which holds only what the client sent,
    so Send to Playground would leave the seed blank and the rerun draws a new one: the
    image you picked cannot be reproduced. Sources are the build summary in the job
    meta: `seed` (the seed param, found as adapters._build_prompt finds it) and `random`
    keyed by node.field. A random PIN is not a request field and is drawn again anyway."""
    out = {}
    drawn = meta.get("random") or {}
    for p, m in mapping.items():
        val = drawn.get(f"{(m or {}).get('node')}.{(m or {}).get('field')}")
        if val is not None:
            out[p] = str(val)
    if meta.get("seed") is not None:
        seed_param = next((p for p, m in mapping.items()
                           if p == "seed" or ((m or {}).get("label") or "").strip().lower() == "seed"),
                          None)
        if seed_param:
            out[seed_param] = str(meta["seed"])
    return out


async def job_to_playground(job_id: str, request: Request):
    """Load a job's stored inputs into the Media Playground and jump there: scalar
    params ride the URL (`p__<param>`, so same-named fields land), reference images go
    into the per-user stash the Playground already reads — same store a real upload
    uses, so they show as '✓ kept'."""
    job = jobs.get(job_id)
    if job is None:
        raise HTTPException(404, "job not found")
    q, ext2param = _job_pg_query(job)
    meta = job.get("meta") or {}
    user = _session_user(request) or "default"
    stash = _pg_images.setdefault(user, {})
    # The job's images REPLACE the kept ones: an older upload left under another slot
    # name would otherwise still match the next alias by name and go out instead of the
    # job's picture (prod 2026-11-14: Multiview job → Trellis-Low ran an old upload). Kept
    # meshes/audio stay — a job does not store its uploaded files, so it cannot restore them.
    for k in [k for k, v in stash.items() if isinstance(v, tuple) and _pg_is_image(v[1])]:
        stash.pop(k, None)
    for r in meta.get("input_images", []):
        ip = jobs.input_path(job_id, r.get("n"))
        if ip:
            try:
                with open(ip[0], "rb") as fh:
                    slot = ext2param.get(r.get("slot"), r.get("slot"))
                    # (filename, bytes) — the stash's shape since mesh uploads joined it
                    stash[slot] = (r.get("filename") or f"{slot}.png", fh.read())
            except OSError:
                pass
    return RedirectResponse(f"/ui/playground?{urlencode(q)}", status_code=303)


async def pg_continue(job_id: str, n: int, request: Request):
    """"↻ Continue editing" under an image result: the result becomes the next SOURCE
    (`@source` and the source slot of the job's alias) and the MASK is the one this
    result was made with — read from the job's stored inputs, never whatever is kept
    (a job opened from the list would get another picture's mask); a job without a mask
    input leaves none. The server sizes a mask to its source, so a result of another
    size still fits. Then the playground opens in edit mode with the job's params. A
    pruned artifact is a 404 and the stash stays as it was."""
    job = jobs.get(job_id)
    rp = jobs.result_path(job_id, n) if job else None
    if rp is None:
        raise HTTPException(404, "this result is gone (finished jobs are pruned) — nothing changed")
    try:
        data = await asyncio.to_thread(_read_bytes, rp[0])
    except OSError:
        raise HTTPException(404, "this result is gone — nothing changed")
    if not _pg_is_image(data):
        raise HTTPException(404, "this result is not an image — nothing changed")
    q, ext2param = _job_pg_query(job)
    q["edit"] = "1"
    # _media_candidate, not store.get: a catalog model (most mask-capable cloud models)
    # is not in the store, and its kept mask would stay for the new picture.
    cand = _media_candidate(job.get("alias", ""))
    pairs = _pg_mask_pairs(cand)
    own = {}                                            # mask param → the job's own mask
    for r in (job.get("meta") or {}).get("input_images", []):
        p = ext2param.get(r.get("slot"), r.get("slot"))
        ip = jobs.input_path(job_id, r.get("n")) if p in pairs else None
        if ip:
            try:
                m = await asyncio.to_thread(_read_bytes, ip[0])
            except OSError:
                continue
            if _pg_is_image(m):
                own[p] = ("mask.png", m)
    stash = _pg_images.setdefault(_session_user(request) or "default", {})
    stash.pop("@mask", None)
    stash["@source"] = ("result.png", data)
    for mp, sp in pairs.items():
        stash.pop(mp, None)
        stash[sp] = ("result.png", data)
        if mp in own:
            stash[mp] = stash["@mask"] = own[mp]
    if (await _form(request)).get("ret") == "m":         # Continue editing on the phone
        import mobile
        sub = {k[len("p__"):]: v for k, v in q.items() if k.startswith("p__")}
        return RedirectResponse("/ui/m?" + mobile.return_query(job.get("alias", ""), sub, cand, "", True),
                                status_code=303)
    return RedirectResponse(f"/ui/playground?{urlencode(q)}", status_code=303)


def _read_bytes(path: str) -> bytes:
    with open(path, "rb") as fh:
        return fh.read()


def _job_pg_query(job: dict) -> tuple:
    """(playground query, {external name: param}) for a job: its alias and the params it
    was sent with (+ the values the gateway drew), as Send to Playground and Continue
    editing open it."""
    alias = job.get("alias", "")
    meta = job.get("meta") or {}
    inp = meta.get("inputs") or {}
    # Stored params/slots are keyed by the EXTERNAL name (a mapping label, e.g.
    # "remove background"), because a client sends them under the schema's label.
    # The playground reads p__<param>/img__<param>, so translate external→param;
    # else nothing lands (this was the "Send to Playground does nothing" for mesh).
    # A cloud alias (Meshy, Tripo) has no mapping at all: its external names ARE its param
    # names, so the empty table below leaves the .get(k, k) lookups as the identity.
    mapping = ((store.get(alias) or [{}])[0]).get("mapping") or {}
    ext2param = {}
    for p, m in mapping.items():
        ext2param[p] = p
        lbl = ((m or {}).get("label") or "").strip()
        if lbl:
            ext2param[lbl] = p
    q = {"sub": "media", "model": alias}
    if inp.get("prompt"):
        q["p__prompt"] = inp["prompt"]
    if inp.get("negative_prompt"):
        q["p__negative_prompt"] = inp["negative_prompt"]
    for k, val in (inp.get("params") or {}).items():
        if val is not None and str(val) != "":
            q[f"p__{ext2param.get(k, k)}"] = str(val)
    for p, val in _job_drawn_values(mapping, meta).items():
        q[f"p__{p}"] = val
    return q, ext2param


async def _job_handover_html(job_id: str, job: dict) -> str:
    """The "Hand over to <user>" row under a FINISHED media job's info line — empty for a
    live/failed job, a chat/response row, or when there are no users to give it to.
    The fields travel in their own form (`form=` on the button), outside the page's
    empty action form; the current owner is preselected so a stray click changes nothing."""
    if job.get("status") != "done" or job.get("task") in jobs._NON_MEDIA_TASKS or not store.is_active():
        return ""
    names = sorted({u["name"] for u in await asyncio.to_thread(store.list_users) if u.get("name")})
    if not names:
        return ""
    cur = job.get("owner")
    opts = "".join(f"<option value=\"{_esc(n)}\"{' selected' if n == cur else ''}>{_esc(n)}</option>"
                   for n in names)
    return ("<form id='gw-handover' data-k='job-handover' "
            "style='display:flex;gap:8px;align-items:center;margin:4px 0 12px'>"
            "<label class='muted' for='gw-handover-user' style='white-space:nowrap'>Hand over to</label>"
            f"<select id='gw-handover-user' name='user' style='width:auto;min-width:160px'>{opts}</select>"
            + _btn("→ Hand over", f"/ui/job/{_q(job_id)}/handover", "secondary", sm=True,
                   form="gw-handover",
                   confirm="Hand this job over? The new owner can fetch it with their own key; "
                           "the current owner loses access.",
                   title="Make the selected user this job's owner (fetch via /v1/jobs/<id>)")
            + "</form>")


async def job_handover(job_id: str, request: Request):
    """POST: give a finished media job to an existing user (jobs.hand_over). Refusals
    come back to the job page as `?msg=` — the job page is where the admin looks."""
    user = ((await _form(request)).get("user") or "").strip()
    names = {u.get("name") for u in await asyncio.to_thread(store.list_users)} if store.is_active() else set()
    if user not in names:
        msg = f"✗ unknown user {user!r} — nothing changed"
    elif await asyncio.to_thread(jobs.hand_over, job_id, user):
        msg = f"✓ handed over to {user} — fetch via /v1/jobs/{job_id} with their key"
    else:
        msg = "✗ only a finished (done) media job can be handed over — nothing changed"
    return RedirectResponse(f"/ui/job/{_q(job_id)}?msg={_q(msg)}", status_code=303)


async def job_cancel(job_id: str, request: Request):
    if _cancel_generation:
        await _cancel_generation(job_id)
    if (await _form(request)).get("ret") == "m":         # Cancel on the phone job page
        return RedirectResponse(f"/ui/m/job/{_q(job_id)}", status_code=303)
    return RedirectResponse(f"/ui/job/{job_id}", status_code=303)


# ── Tabs: stubs ─────────────────────────────────────────────────────────────────

def _cost(v) -> str:
    """ONE call's cost: precision that fits the amount — a local call is "$0", a
    cheap one "$0.0012", a dear one "$3.50". Sums use _cost_sum."""
    v = float(v or 0)
    if v == 0:
        return "$0"
    if abs(v) < 0.0001:
        return "<$0.0001"
    return f"${v:.4f}" if abs(v) < 0.01 else (f"${v:.3f}" if abs(v) < 1 else f"${v:.2f}")


def _cost_sum(v) -> str:
    """A total (cards, per-backend/model/user aggregates): cents, like any bill.
    "$0.0040" beside "$12.3400" was four digits of noise on every figure."""
    v = float(v or 0)
    return "<$0.01" if 0 < v < 0.005 else f"${v:.2f}"


def _ts(ts) -> str:
    """Time stamp in the lists: month-day + time, with the YEAR only when it is not the
    current one — a call log kept for a year otherwise showed last December's rows as
    if they were this week's."""
    t = time.localtime(int(ts or 0))
    fmt = "%m-%d %H:%M:%S" if t.tm_year == time.localtime().tm_year else "%Y-%m-%d %H:%M:%S"
    return time.strftime(fmt, t)


def _age(ts) -> str:
    s = max(0, int(time.time()) - int(ts or 0))
    return f"{s}s" if s < 60 else (f"{s // 60}m" if s < 3600 else f"{s // 3600}h")


def _dur(ms) -> str:
    """Duration in a fitting unit: <1s → ms, <60s → seconds (1 dp), else minutes (1 dp)."""
    ms = int(ms or 0)
    if ms < 1000:
        return f"{ms} ms"
    s = ms / 1000
    return f"{s:.1f} s" if s < 60 else f"{s / 60:.1f} min"


def _looks_like_ip(s: str) -> bool:
    try:
        ipaddress.ip_address(s)
        return True
    except ValueError:
        return False


def _src_name(src: str, aliases: dict) -> str:
    """Display name for a stats source: its IP alias if set, else the raw source."""
    return aliases.get(src) or src


async def _reverse_dns(ip: str) -> str:
    try:
        host = await asyncio.wait_for(asyncio.to_thread(socket.gethostbyaddr, ip), timeout=1.5)
        return host[0]
    except Exception:
        return ""


_ip_resolving: set = set()          # IPs a background lookup is working on right now
_ip_resolve_tasks: set = set()      # strong refs, or the loop may drop a running task
_ip_dns: dict = {}                  # ip -> reverse-DNS name ('' = looked up, none) — MEMORY only
_IP_DNS_MAX = 2000


def _autoresolve_ips(by_source: list) -> None:
    """Best-effort: for caller IPs seen in stats with no alias yet, reverse-DNS them
    into `_ip_dns` (a name, or '' so a dead lookup is not retried every render). Runs
    in the BACKGROUND — up to 20 lookups at 1.5 s each held the Users render whenever
    the resolver was slow or down; the names show on the next render. Never writes the
    store: the Users page is a GET, and a GET changes no state — the names are offered
    there and persisted only by the operator's "Save resolved names" (POST,
    _save_resolved_ips). Takes the caller's already-fetched stats.sources() rows."""
    aliases = store.get_ip_aliases()
    todo = [r[0] for r in by_source
            if _looks_like_ip(r[0]) and r[0] not in aliases and r[0] not in _ip_dns
            and r[0] not in _ip_resolving][:20]
    if not todo:
        return
    _ip_resolving.update(todo)

    async def run():
        try:
            names = await asyncio.gather(*[_reverse_dns(ip) for ip in todo])
            if len(_ip_dns) > _IP_DNS_MAX:
                _ip_dns.clear()
            for ip, name in zip(todo, names):
                _ip_dns[ip] = name
        except Exception as e:
            logger.warning(f"ip alias auto-resolve failed: {e}")
        finally:
            _ip_resolving.difference_update(todo)
    task = asyncio.create_task(run())
    _ip_resolve_tasks.add(task)
    task.add_done_callback(_ip_resolve_tasks.discard)


def _save_resolved_ips() -> int:
    """Persist every resolved name whose IP has no alias yet (an operator's alias is
    never overwritten). Returns how many were stored."""
    current = store.get_ip_aliases()
    new = {ip: name for ip, name in _ip_dns.items() if name and ip not in current}
    if new:
        current.update(new)
        store.save_ip_aliases(current)
    return len(new)


def _dash_cards(d: dict, bes: list, f: Optional[dict] = None) -> str:
    """Headline counters (in-flight / parked / active jobs / backends up / 24h)."""
    up = sum(1 for b in bes if b.get("healthy"))
    jc = d.get("jobs_counts", {})
    active_jobs = (jc.get("queued", 0) or 0) + (jc.get("running", 0) or 0)
    card = lambda num, lbl: f"<div class='card'><div class='cnum'>{num}</div><div class='clbl'>{_esc(lbl)}</div></div>"
    nf = int((f or {}).get("total") or 0)
    fcard = (f"<div class='card' title='backend failures recorded in the last 24h — see Backend faults below'>"
             f"<div class='cnum{' bad' if nf else ''}'>{nf}</div>"
             f"<div class='clbl'>backend faults · 24h</div></div>")
    return ("<div class='cards'>"
            + card(d.get("llm_inflight", 0), "LLM in flight")
            + card(d.get("parked", 0), "calls parked")
            + card(active_jobs, "media jobs active")
            + card(f"{up}/{len(bes)}", "backends up")
            + fcard
            + (card(d.get("calls_24h", 0), "calls · 24h") if d.get("stats_active") else "")
            + "</div>")


_FAULT_RED = " style='color:var(--bad)'"      # legacy inline form; new markup uses class 'bad'
# Fault-log kinds beyond what a discovery poll can report (_DOWN_BADGE covers those).
_FAULT_KIND = {
    "connection_lost": "⚡ connection lost mid-job",
    "execution": "✖ execution failed", "load_failed": "✖ model load failed",
    "max_wait": "⏱ max_wait expired", "no_credits": "💳 no credits",
    "vendor_failed": "⚠ vendor failed the task", "restart": "⟳ restarted",
    "restart_failed": "✖ restart failed", "error": "⚠ error",
    "snapshot_failed": "✖ snapshot failed", "instance_vanished": "⚠ instance vanished",
    "url_fallback": "⚠ URL given up — share's copy synced",
}
_FAULT_SOURCE = {"health": ("health poll", "the discovery poll failed — the backend went DOWN"),
                 "call": ("LLM call", "a chat/completions dispatch failed on this backend "
                                      "(failed over, or a 5xx the client received)"),
                 "job": ("media job", "a generation attempt failed on this backend "
                                      "(the job may still have succeeded after a retry or failover)"),
                 "watchdog": ("watchdog", "a ComfyUI service restart"),
                 "lifecycle": ("host lifecycle",
                               "start/stop/snapshot of a managed host's instance failed"),
                 "sync": ("model sync", "a model transfer to a managed host failed")}


def _fault_kind_label(kind: str) -> str:
    return (_DOWN_BADGE.get(kind) or (_FAULT_KIND.get(kind, kind or "error"),))[0]


def _fault_host(s: dict) -> str:
    """Host cell: the Hosts-tab label first (what the operator calls the box), IP muted."""
    host, label = s.get("host") or "", s.get("host_label") or ""
    if label:
        return f"<td>{_esc(label)} <span class='muted'>{_esc(host)}</span></td>"
    return f"<td>{_esc(host) or '—'}</td>"


def _fault_backend_table(f: dict, sk: str) -> str:
    """One row per backend that failed in the window (or is down right now): the
    headline an operator needs — how often, how long down, what it said last."""
    rows = ""
    for s in f.get("backends") or []:
        if not (s.get("faults") or s.get("downtime_s")):
            continue
        if not s.get("enabled"):
            status = _badge("offline / removed", "muted")
        elif s.get("healthy"):
            status = _badge("up now", "ok")
        else:
            status = _down_badge(s.get("error"))
        nf = int(s.get("faults") or 0)
        msg = s.get("last_detail") or ""
        last = (f"{_badge(_fault_kind_label(s.get('last_kind') or ''), 'bad')} "
                f"<span title='{_esc(msg)}'>{_esc(msg[:140])}{'…' if len(msg) > 140 else ''}</span>"
                if s.get("last_kind") else "<span class='muted'>—</span>")
        down = int(s.get("downtime_s") or 0)
        rows += (f"<tr data-k=\"flt-{_esc(s.get('bid'))}\">{_fault_host(s)}"
                 f"<td>{_esc(s.get('backend'))}</td><td>{_type_badge(s.get('type'))}</td>"
                 f"<td>{status}</td>"
                 f"<td>{_badge(str(nf), 'bad') if nf else '<span class=muted>0</span>'}</td>"
                 f"<td>{int(s.get('outages') or 0)}</td>"
                 f"<td>{_dur(down * 1000) if down else '<span class=muted>—</span>'}</td>"
                 f"<td>{last}</td>"
                 f"<td class='muted'>{(_age(s['last_ts']) + ' ago') if s.get('last_ts') else '—'}</td></tr>")
    if not rows:
        return ""
    return (f"<table class='filterable sortable' data-sk='{sk}'><tr><th>host</th><th>backend</th>"
            f"<th>type</th><th>now</th><th title='failures recorded in the window (every source)'>faults</th>"
            f"<th title='times the health poll saw it go DOWN'>outages</th>"
            f"<th title='time spent DOWN inside the window, incl. an outage still open'>downtime</th>"
            f"<th>last error</th><th>last</th></tr>{rows}</table>")


def _dash_hosts() -> str:
    """The cost guard on the Dashboard (spec "Kosten-Wächter"): one keyed line per managed
    host up for more than 24 h (main.host_longrun — in memory, no store read per tick) —
    the page an operator looks at daily, unlike the Backends tab. Nothing when none is
    (and the wrapper then goes, keyed by `data-sk`)."""
    try:
        views = list(_host_longrun() or [])
    except Exception as e:                              # noqa: BLE001 — a banner, not the page
        logger.warning(f"ui: host long-run check failed: {type(e).__name__}: {e}")
        views = []
    rows = "".join(
        f'<p class="bad" data-k="dash-longrun-{_esc(n)}">⚠ {_esc(_host_longrun_text(n, v))}'
        ' — see <a href="/ui/backends">Backends</a></p>'
        for n, v in views if isinstance(v, dict) and v.get("long_running"))
    return f'<div data-sk="dash-hosts">{rows}</div>' if rows else ""


def _dash_faults(f: dict) -> str:
    """Dashboard panel: which backends failed in the last 24h — shown even once they
    are healthy again, which is exactly when the live status column stops saying so."""
    nf = int(f.get("total") or 0)
    head = (f"<h2>Backend faults <span class='muted' style='font-weight:normal'>· last 24h · "
            f"<a href='/ui/statistic#faults'>all messages</a></span> "
            f"{_badge(f'faults {nf}', 'bad') if nf else ''}</h2>")
    table = _fault_backend_table(f, "dash-faults")
    return head + (table or "<p class='muted'>no backend failures in the last 24h</p>")


def _faults_panel(f: dict) -> str:
    """Statistic section: the per-backend summary plus EVERY message of the last 24h,
    bundled — the same failure repeated twenty times is one line with a count."""
    head = ("<h2 id='faults'>Backend faults · last 24h</h2>"
            "<p class='hint'>Every failure a backend produced: a health poll that saw it go "
            "<b>down</b>, an LLM call that <b>failed over</b> or got a 5xx, a media job attempt "
            "that crashed (also when a retry or another backend then finished the job — which is "
            "why none of this shows in the call log or the job list), and ComfyUI restarts. "
            "A backend that is simply <b>switched off</b> (unreachable) is not a fault and "
            "does not appear here — its live status in the Dashboard says so. "
            "Messages that differ only in ids and numbers are bundled into one line."
            + ("" if f.get("persistent") else
               " <b>Kept in memory only</b> — the fault DB could not be opened, a restart forgets it.")
            + "</p>")
    table = _fault_backend_table(f, "stat-faults")
    if not table:
        return head + "<p class='muted'>no backend failures in the last 24h</p>"
    rows = ""
    for g in f.get("bundles") or []:
        src, tip = _FAULT_SOURCE.get(g.get("source"), (g.get("source"), ""))
        rows += (f"<tr>{_fault_host(g)}<td>{_esc(g.get('backend'))}</td>"
                 f"<td><span class='muted' title='{_esc(tip)}'>{_esc(src)}</span></td>"
                 f"<td>{_badge(_fault_kind_label(g.get('kind') or ''), 'bad')}"
                 f"{(' <span class=muted>HTTP ' + str(g['status']) + '</span>') if g.get('status') else ''}</td>"
                 f"<td style='white-space:normal;max-width:620px'>{_esc(g.get('message'))}</td>"
                 f"<td><b>{int(g.get('count') or 0)}</b></td>"
                 f"<td class='muted'>{_ts(g['first'])}</td><td class='muted'>{_ts(g['last'])}</td></tr>")
    msgs = ("<h3>Messages <span class='muted' style='font-weight:normal'>· bundled, newest first</span></h3>"
            "<table class='filterable sortable' data-sk='stat-fault-msgs'><tr><th>host</th>"
            "<th>backend</th><th>source</th><th>kind</th><th>message (latest)</th><th>count</th>"
            f"<th>first</th><th>last</th></tr>{rows}</table>") if rows else ""
    return head + table + msgs


def _dash_backends(bes: list, offline: list, fmap: Optional[dict] = None) -> str:
    """Per-backend live table, sorted ready → busy → off → disabled."""
    def srank(b):
        if not b.get("enabled"):
            return 3
        if not b.get("healthy"):
            return 2
        return 1 if b.get("busy") else 0

    def bstatus(b):
        if b.get("draining"):
            return _badge(f"⏳ draining · {b.get('inflight', 0)} in-flight", "warn")
        if not b.get("enabled"):
            return _badge("⊘ offline", "warn")
        if not b.get("healthy"):
            return _down_badge(b.get("error"))          # names the cause, not just "off"
        return _badge("busy", "warn") if b.get("busy") else _badge("ready", "ok")

    def fcell(b):
        s = (fmap or {}).get(_bid(b)) or {}
        nf = int(s.get("faults") or 0)
        if not nf:
            return "<td><span class='muted'>0</span></td>"
        tip = f"{nf} failures in 24h · last: {s.get('last_detail') or ''}"
        return (f"<td><a href='/ui/statistic#faults' title='{_esc(tip)}'>"
                f"{_badge(str(nf), 'bad')}</a></td>")

    brows = ""
    for b in sorted(bes, key=lambda x: (srank(x), x.get("name", "").lower())):
        cap = b.get("max_concurrent")
        inf = f"{b.get('inflight', 0)} / {cap if cap else '∞'}"   # no cap = unlimited, say so
        r1h = b.get("reqs_1h", 0)
        r1h_cell = f"{r1h}" if r1h else "<span class='muted'>0</span>"
        # data-k: _bid (type:name) is this row's identity, and the panel re-sorts
        # itself (ready → busy → off), so a backend changing state moves its row —
        # positional matching would rewrite the neighbours it stepped over. The bare
        # name is NOT unique: _bid exists because an LLM and a ComfyUI backend may
        # share one (main.rebuild_backends keys on (name, type)), and two rows with the
        # same key collapse into one pool entry — each tick would then rewrite one row
        # from the other's content, the exact per-tick full-row rewrite keys prevent.
        brows += (f"<tr data-k=\"bk-{_esc(_bid(b))}\"><td>{_esc(b['name'])}</td><td>{_type_badge(b.get('type'))}</td>"
                  f"<td>{bstatus(b)}</td><td>{inf}</td><td>{r1h_cell}</td>"
                  f"{fcell(b)}<td>{b.get('models', 0)}</td>"
                  f"<td>{_loaded_text(b.get('loaded')) or '<span class=muted>—</span>'}</td></tr>")
    off_hint = (f" · {len(offline)} offline hidden (<a href='/ui/backends'>manage</a>)" if offline else "")
    return (f"<h2>Backends <span class='muted' style='font-weight:normal;font-size:12px'>"
            f"· click a header to sort{off_hint}</span></h2>"
            f"<table class='sortable' data-sk='dash-backends'><tr><th>backend</th><th>type</th><th>status</th>"
            f"<th>in flight</th><th title='requests handled in the last hour'>req · 1h</th>"
            f"<th title='failures recorded in the last 24h (health polls, calls, jobs)'>faults · 24h</th>"
            f"<th>models</th><th title='llama-swap: the model(s) loaded right now — what "
            f"&lt;backend&gt;/current routes to'>loaded</th></tr>{brows}</table>")


def _dash_jobs(d: dict, now: int) -> str:
    """Media jobs panel: running/queued now + finished within the last 5 min."""
    if not d.get("jobs_active"):
        return "<h2>Media jobs</h2><p class='hint'>Media generation is off.</p>"
    order = (("running", "warn"), ("queued", "warn"), ("done", "ok"), ("failed", "bad"))
    recent_jobs = [j for j in d.get("jobs_recent", [])
                   if j.get("status") in ("running", "queued") or int(j.get("updated") or 0) > now - 300]
    # Badges count this same window — not lifetime totals — so they can't claim
    # "done 12" while the list shows nothing recent (lifetime is in the Media Jobs tab).
    wc = {k: sum(1 for j in recent_jobs if j.get("status") == k) for k, _ in order}
    badges = " ".join(_badge(f"{k} {wc[k]}", kind) for k, kind in order if wc[k])
    jr = "".join(_job_row(j, now, time_col=True) for j in recent_jobs)
    return (f"<h2>Media jobs <span class='muted' style='font-weight:normal'>· running + last 5 min</span> "
            f"{badges}</h2>"
            + (f"<table class='sortable' data-sk='dash-jobs'><tr><th>time</th><th>id</th><th>alias</th>"
               f"<th>backend</th><th>status</th><th>age</th><th>dur</th><th>owner</th></tr>{jr}</table>" if jr
               else "<p class='muted'>nothing running or recently finished</p>"))


def _dash_llm(d: dict, now: int, aliases: dict) -> str:
    """Recent LLM calls: currently running (live registry) + finished within the last
    5 min (stats, via the shared _call_row template — same columns as LLM Calls)."""
    lr = ""
    for c in d.get("llm_running", []):
        started = int(c.get("started") or 0)
        model, alias = c.get("model"), c.get("alias")
        am = (_esc(alias) or "") + (("→" + _esc(model)) if model else "")
        lr += (f"<tr><td class='muted'>now</td><td>{_esc(_src_name(c.get('source', ''), aliases))}</td>"
               f"<td>{_esc(c.get('backend'))}</td><td>{am}</td>"
               f"<td class='muted'>{_esc((c.get('endpoint') or '').replace('/v1/', ''))}</td>"
               f"<td><span class='badge warn'>running</span></td>"
               f"<td class='muted jdur' data-since='{started}'>{_dur((now - started) * 1000)}</td>"
               f"<td class='muted'>—</td><td class='muted'>—</td><td class='muted'>—</td>"
               f"<td class='muted'>—</td></tr>")
    lr += "".join(_call_row(r, aliases) for r in d.get("llm_recent", []))
    nrun = len(d.get("llm_running", []))
    runbadge = _badge(f"running {nrun}", "warn") if nrun else ""
    head = (f"<h2>Recent LLM calls <span class='muted' style='font-weight:normal'>· running + last 5 min</span> "
            f"{runbadge}</h2>")
    if lr:
        return head + _calls_table(lr, sk="dash-llm")
    if not d.get("stats_active") and not nrun:
        return (head + "<p class='hint'>Call recording is off — only currently-running calls show here. "
                "Enable <b>stats</b> in the <a href='/ui/server?sub=restart'>Server</a> tab for the 5-minute history "
                "and the full <a href='/ui/jobs?sub=llm'>LLM Calls</a> log.</p>")
    return head + "<p class='muted'>nothing running or in the last 5 min</p>"


def _dash_parked(d: dict) -> str:
    """Parked calls panel: chat requests queued because all their backends are busy,
    waiting for a free slot up to the alias's park time (empty when nothing parks)."""
    parked = d.get("parked_calls", [])
    if not parked:
        return ""
    prows = "".join(f"<tr><td>{_esc(p.get('alias'))}</td><td>{_esc(p.get('source'))}</td>"
                    f"<td class='muted'>{_dur(float(p.get('waited_s') or 0) * 1000)}</td>"
                    f"<td class='muted'>{_dur(float(p.get('remaining_s') or 0) * 1000)}</td></tr>"
                    for p in parked)
    return (f"<h2>Parked calls <span class='muted' style='font-weight:normal'>· queued, waiting for a "
            f"free backend</span> {_badge(f'parked {len(parked)}', 'warn')}</h2>"
            f"<table class='sortable' data-sk='dash-parked'><tr><th>alias</th><th>user</th>"
            f"<th>waited</th><th>park left</th></tr>{prows}</table>")


async def dashboard_page(request: Request):
    d = await asyncio.to_thread(_dashboard_snapshot)   # runs several stats/jobs queries off-loop
    # Backends taken offline (disabled) are intentionally out of rotation — hide them
    # from the live view (they stay manageable in the Backends tab). Draining ones stay
    # enabled until idle, so they remain visible while finishing in-flight work.
    bes_all = d.get("backends", [])
    offline = [b for b in bes_all if not b.get("enabled")]
    bes = [b for b in bes_all if b.get("enabled")]
    now = int(time.time())
    f = await asyncio.to_thread(_faults_info)
    aliases = await asyncio.to_thread(store.get_ip_aliases)
    fmap = {s.get("bid"): s for s in f.get("backends") or []}
    body = ("<h2>Dashboard</h2>" + _dash_hosts()
            + _dash_cards(d, bes, f) + _dash_backends(bes, offline, fmap) + _dash_faults(f)
            + _dash_parked(d) + _dash_llm(d, now, aliases) + _dash_jobs(d, now) + _JOB_TICK)
    return HTMLResponse(_page("Dashboard", body, "dashboard", refresh=4))


def _reasoning_cell(rsn) -> str:
    """Table cell for the applied reasoning control (off:prefill / on:enable_thinking /
    unsupported / — for auto). Says what the GATEWAY did with the requested switch,
    not whether the model can think."""
    if not rsn:
        return "<td class='muted' title='no reasoning switch sent (auto) — request untouched'>—</td>"
    rsn = str(rsn)
    if rsn == "unsupported":
        return ("<td><span class='badge muted' title='off/on was requested, but NO reasoning rule "
                "covers this model×backend — the request was forwarded UNCHANGED. Not a statement "
                "about the model: add a rule in the Reasoning tab.'>unsupported</span></td>")
    if rsn.endswith("noop"):
        kind, tip = "muted", "on requested — the model thinks by default, nothing to change"
    elif rsn.startswith("off"):
        kind, tip = "warn", "thinking switched OFF via this mechanism"
    else:
        kind, tip = "ok", "thinking switched ON via this mechanism"
    return f"<td><span class='badge {kind}' title='{tip}'>{_esc(rsn)}</span></td>"


def _call_row(r, aliases) -> str:
    """One finished-call row (15-col stats tuple) — the ONE template behind the
    LLM Calls list and the dashboard's running+5min panel. The detail link's `src`
    is derived from the endpoint so a row carries its own way back regardless of
    which list rendered it."""
    cid, ts, dur, backend, source, alias, model, endpoint, status, intk, outk, cost, prev, has_body, rsn = r
    scls = "ok" if (status and 200 <= int(status) < 300) else "bad"
    if has_body:
        src = _call_kind(endpoint)
        view = f"<a href='/ui/call/{cid}?src={src}' title='{_esc(prev or '')}'>view</a>"
    elif prev:
        view = f"<span class='muted' title='{_esc(prev)}'>{_esc(prev[:30])}…</span>"
    else:
        view = "<span class='muted'>—</span>"
    # data-k keys this row for the live morph — the call lists are newest-first, so a
    # finished call shifts every row down and positional matching would rewrite the
    # whole table instead of inserting one row. Prefixed to keep the key space apart
    # from the job rows', in case the two ever share a parent node.
    return (f"<tr data-k=\"call-{_esc(cid)}\">"
            f"<td class='muted' data-sv=\"{int(ts or 0)}\">{_ts(ts)}</td><td>{_esc(_src_name(source, aliases))}</td><td>{_esc(backend)}</td>"
            f"<td>{_esc(alias) or ''}{('→' + _esc(model)) if model else ''}</td>"
            f"<td class='muted'>{_esc((endpoint or '').replace('/v1/', ''))}</td>"
            f"<td><span class='badge {scls}'>{_esc(status)}</span></td>"
            f"<td data-sv=\"{int(dur or 0)}\">{_dur(dur)}</td>"
            f"<td data-sv=\"{int(intk or 0) + int(outk or 0)}\">{intk}/{outk}</td>"
            f"<td data-sv=\"{float(cost or 0)}\">{_cost(cost)}</td>{_reasoning_cell(rsn)}<td>{view}</td></tr>")


def _calls_table(rows_html: str, sk: str) -> str:
    """Header + shell around _call_row rows (one column set everywhere)."""
    return (f"<table class='recent filterable sortable' data-sk='{sk}'><tr><th>time</th><th>source</th>"
            f"<th>backend</th><th>alias→model</th><th>endpoint</th><th>status</th><th>dur</th><th>tok i/o</th>"
            f"<th>cost</th><th title='normalized reasoning control applied to this call'>reasoning</th>"
            f"<th>req</th></tr>{rows_html}</table>")


def _recent_calls_table(rows, aliases, src: str = "llm") -> str:
    """The per-call history table (time/source/backend/alias→model/…/reasoning/req body).
    `src` only names the sort-key so the three lists keep their own sort state."""
    rec = "".join(_call_row(r, aliases) for r in rows)
    if not rec:
        return "<p class='muted'>no calls yet</p>"
    return _calls_table(rec, sk=f"{src}-calls")


# The `.box` class in _CSS is the same look; this inline form stays only for the
# download card, where it comes AFTER the card's own `pad` and therefore wins — the
# class would lose to that inline padding and resize every download card.
_BOX_STYLE = ("padding:7px 10px;background:var(--input);border:1px solid var(--line);"
              "border-radius:8px;color:var(--text-2)")
# Row filter for `table.filterable`, driven by the ONE `#sf` input a view renders.
# The typed text is persisted in sessionStorage per view and re-applied on load — like
# the sort order above, and for the same reason: it must survive REAL navigation (a tab
# switch, a form POST, F5), which the live morph does not cover.
# Focus and caret are deliberately NOT saved any more. That was pure compensation for
# the old full-page auto-refresh, which yanked the page out from under someone typing;
# the morph never replaces a focused or dirty control (see _LIVE_JS), so the input the
# caret sits in is exactly the node it was, and the 15-second "was someone typing"
# window it needed had itself been made meaningless by the hook below re-saving on
# every tick. Every write is now just the text, so a tick rewriting it is a no-op.
# A gwLiveHooks entry re-runs the filter after every live morph, because rows the
# morph brings in fresh carry no display style and would otherwise ignore it.
# The hook is registered outside the `if(i)` guard and no-ops when the view has no
# #sf input, so it is harmless on a page that never renders one.
# The key is 'flt:'+path+query — per view. A list whose query changes with every row
# click (Backends ?b=…, Aliases ?cedit=/?edit=) would start empty after each click, so
# its input names a stable key in `data-fk` (backends, aliases-chat, aliases-media);
# without it the old per-URL key stands. A row's `data-ft` is searched with its text
# (the backends table: facet names its signs do not show).
_FILTER_JS = ("<script>(function(){var K0='flt:'+location.pathname+location.search;"
              "function el(){return document.getElementById('sf');}"
              "function K(){var i=el(),f=i?i.getAttribute('data-fk'):'';"
              "return f?'flt:'+f:K0;}"
              "function save(){var i=el();if(!i)return;try{sessionStorage.setItem(K(),"
              "JSON.stringify({v:i.value}));}catch(e){}}"
              "window.sfRun=function(){var i=el();if(!i)return;"
              "var q=(i.value||'').toLowerCase();"
              "document.querySelectorAll('.filterable tr').forEach(function(r){"
              "if(r.getElementsByTagName('th').length)return;"
              "var t=r.textContent+' '+(r.getAttribute('data-ft')||'');"
              "r.style.display=t.toLowerCase().indexOf(q)>-1?'':'none';});save();};"
              "var i=el();if(i){var s=null;"
              "try{s=JSON.parse(sessionStorage.getItem(K())||'null');}catch(e){}"
              "if(s&&s.v){i.value=s.v;window.sfRun();}}"
              "window.gwLiveHooks=window.gwLiveHooks||[];"
              "window.gwLiveHooks.push(function(){if(window.sfRun)window.sfRun();});"
              "})();</script>")


def _user_filter_bar(path: str, user, by_source, aliases) -> tuple[str, str]:
    """(scope_suffix, bar_html) — the user picker + row-filter input shared by the
    LLM Calls and Statistic pages. Append _FILTER_JS to the page body once."""
    opts = "<option value=''>all users</option>" + "".join(
        f"<option value='{_esc(r[0])}'{' selected' if r[0] == user else ''}>{_esc(_src_name(r[0], aliases))}</option>"
        for r in by_source)
    sep = "&" if "?" in path else "?"                  # path may already carry ?sub=…
    picker = (f"<select class='box' style='width:auto' onchange=\"location.href='{path}'+"
              f"(this.value?('{sep}user='+encodeURIComponent(this.value)):'')\">{opts}</select>")
    search = (f"<input id='sf' autocomplete='off' oninput='sfRun()' "
              f"placeholder='filter rows: backend / alias / model / user…' "
              f"class='box' style='flex:1;min-width:220px;max-width:420px'>")
    scope = (f" · <span class='muted' style='font-weight:normal'>user <b>{_esc(user)}</b> · "
             f"<a href='{path}'>clear</a></span>") if user else ""
    bar = f"<div style='display:flex;gap:10px;align-items:center;margin:6px 0 10px'>{picker}{search}</div>"
    return scope, bar


async def llmcalls_page(request: Request):
    """Legacy URL — LLM Calls now lives under /ui/jobs?sub=llm."""
    q = dict(request.query_params)
    q["sub"] = "llm"
    return RedirectResponse(f"/ui/jobs?{urlencode(q)}", status_code=307)


def _cache_cells(in_tok: int, read: int, write: int, series: Optional[list]) -> str:
    """The prompt-cache columns of a By-backend row: cached / written / fresh, plus
    a 24h hit-rate sparkline. A backend that reported no cache numbers at all shows
    dashes rather than a row of zeros — zeros would read as "cache missed
    everything", which is a different statement from "does not do caching"."""
    in_tok, read, write = int(in_tok or 0), int(read or 0), int(write or 0)
    if not read and not write:
        return "<td class='muted'>—</td><td class='muted'>—</td>" \
               f"<td>{in_tok or '—'}</td><td class='muted'>—</td>"
    fresh = max(0, in_tok - read - write)
    pct = f" <span class='muted'>{read * 100 // in_tok}%</span>" if in_tok else ""
    return (f"<td>{read}{pct}</td><td>{write}</td><td>{fresh}</td>"
            f"<td>{_cache_spark(series)}</td>")


def _cache_spark(series: Optional[list]) -> str:
    """Inline-SVG sparkline of the hit rate (cache_read / input) per bucket. Bars
    only where the bucket saw traffic, so a gap means "no calls", not "no hits".
    Inline SVG keeps the console dependency-free (no chart library, no JS)."""
    if not series:
        return "<span class='muted'>—</span>"
    n = len(series)
    w, h, gap = 4, 18, 1
    bars = []
    for i, (in_tok, read, _write) in enumerate(series):
        if not in_tok:
            continue
        rate = min(1.0, read / in_tok)
        bh = max(1, round(rate * h))
        bars.append(f"<rect x='{i * (w + gap)}' y='{h - bh}' width='{w}' height='{bh}' "
                    f"fill='#5cb87f' opacity='{0.35 + 0.65 * rate:.2f}'></rect>")
    if not bars:
        return "<span class='muted'>—</span>"
    total_in = sum(i for i, _r, _w in series)
    total_read = sum(r for _i, r, _w in series)
    title = f"{(total_read * 100 // total_in) if total_in else 0}% of input served from cache (24h)"
    width = n * (w + gap)
    # A baseline + a full-height frame: without them a single bar reads as a stray
    # mark instead of "one hour out of twenty-four".
    axis = (f"<rect x='0' y='0' width='{width}' height='{h}' fill='#1b2028'></rect>"
            f"<rect x='0' y='{h - 1}' width='{width}' height='1' fill='#2a313c'></rect>")
    return (f"<svg width='{width}' height='{h}' viewBox='0 0 {width} {h}' "
            f"role='img' aria-label='{_esc(title)}'><title>{_esc(title)}</title>"
            f"{axis}{''.join(bars)}</svg>")


def _media_gen_panel() -> str:
    """"Media generation" — the aggregate for media jobs, and the ONLY place the media
    routing decision is legible.

    A ComfyUI/cloud generation is a job, not a forwarded call, so it never reaches
    `stats.calls` and every table on this page was blind to it — media looked entirely
    unmeasured. It is measured, and by exactly the number in the `routing` column: the
    scheduler orders candidates unpaid-first, then fastest, on that per alias+backend
    median of the last runs. An unmeasured pair sorts FIRST once (probe-once), which is why a brand-new
    backend gets one job before the ordering settles."""
    rows = jobs.gen_stats_rows()
    if not rows:
        return ""
    info = _gen_speed_info() or {}
    speed, quar = info.get("speed") or {}, info.get("quarantine") or {}
    out = []
    for alias, backend, done, failed, avg_ms, last_ts in rows:
        key = f"{alias}|{backend}"
        secs = speed.get(key)
        routing = (f"{_dur(secs * 1000)}" if secs
                   else "<span class='muted'>unmeasured — tried first</span>")
        held = quar.get(key)
        note = (f"<b>⚠ quarantined, {max(1, held // 60)} min left</b>" if held
                else (f"<span class='muted'>{failed} failed</span>" if failed else ""))
        total = done + failed
        out.append((alias, secs if secs else 0.0,
                    f"<tr><td>{_esc(alias)}</td><td>{_esc(backend)}</td>"
                    f"<td>{done}</td><td>{failed}</td>"
                    f"<td>{round(100.0 * done / total) if total else 0}%</td>"
                    f"<td>{_dur(avg_ms) if avg_ms else '—'}</td>"
                    f"<td>{routing}</td><td class='muted'>{_age(last_ts)}</td>"
                    f"<td>{note}</td></tr>"))
    out.sort(key=lambda r: (r[0].lower(), r[1]))
    tr = "".join(r[2] for r in out)
    return (f"<h2>Media generation</h2>"
            f"<p class='hint'>Media jobs never reach the call log (a generation is a job, "
            f"not a forwarded call) — this is their aggregate. <b>routing</b> is what the "
            f"scheduler orders on: unpaid backends first, then the fastest measured "
            f"runtime for that alias+backend. A pair with no measurement yet is tried "
            f"first once, so a new backend gets one probe job. <b>avg</b> counts finished "
            f"jobs only — averaging a three-second failure in would make a broken backend "
            f"look like the fastest one.</p>"
            f"<table class='filterable sortable' data-sk='stat-media'>"
            f"<tr><th>alias</th><th>backend</th><th>done</th><th>failed</th><th>ok</th>"
            f"<th>avg</th><th title='median of the last 3 runs — what the scheduler routes on'>routing</th>"
            f"<th>last</th><th></th></tr>{tr}</table>")


async def statistic_page(request: Request):
    # The fault log is its own store (faults.py), not stats.calls — shown either way.
    fpanel = _faults_panel(await asyncio.to_thread(_faults_info))
    if not stats.is_active():
        # Media aggregates live in the JOB store, not in stats.calls — they are there to
        # show even when call recording is off, and this is the page they belong on.
        media = await asyncio.to_thread(_media_gen_panel)
        return HTMLResponse(_page("Statistics", "<h2>Statistics</h2><p class='hint'>Call recording is off. "
            "Enable <b>stats</b> in the <a href='/ui/server?sub=restart'>Server</a> tab (needs a restart) to collect "
            "per-call stats here.</p>" + fpanel + media + _FILTER_JS, "statistic"))
    user = (request.query_params.get("user") or "").strip() or None
    s = await asyncio.to_thread(stats.summary, user=user)
    aliases = store.get_ip_aliases()
    scope, bar = _user_filter_bar("/ui/statistic", user, await asyncio.to_thread(stats.sources),
                                  aliases)
    # Refused calls are counted in the totals but never in the tables below (they had no
    # backend and no model) — this card is where they stay visible, and it explains the
    # gap between "calls total" and the sum of the By-backend column. Deliberately NOT
    # a link: _call_kind() files each row under LLM Calls, Media Jobs or Voice Calls by
    # endpoint, so no single list holds them all (measured on prod: a whole day of 401s
    # on /v1/models next to media 503s). The tooltip names the three places instead.
    ref_tip = (f"{s['refused_count']} in total. Turned away before any backend saw them "
               f"(no healthy backend, park timeout, quota, unknown alias, bad key) — "
               f"counted in the totals above, but not in the tables below. The rows sit "
               f"under LLM Calls, Media Jobs or Voice Calls, by endpoint.")
    cards = (f"<div class='cards'>"
             f"<div class='card'><div class='cnum'>{s['total_count']}</div><div class='clbl'>calls total</div></div>"
             f"<div class='card'><div class='cnum'>{_cost_sum(s['total_cost'])}</div><div class='clbl'>cost total</div></div>"
             f"<div class='card'><div class='cnum'>{s['h24_count']}</div><div class='clbl'>calls · 24h</div></div>"
             f"<div class='card'><div class='cnum'>{_cost_sum(s['h24_cost'])}</div><div class='clbl'>cost · 24h</div></div>"
             f"<div class='card' title='{_esc(ref_tip)}'>"
             f"<div class='cnum'>{s['refused_24h']}</div>"
             f"<div class='clbl'>refused · 24h</div></div>"
             f"</div>")
    trend = await asyncio.to_thread(stats.cache_trend, user=user)
    be = "".join(f"<tr><td>{_esc(r[0])}</td><td>{r[1]}</td><td>{r[2]}</td>"
                 + _cache_cells(r[2], r[6] if len(r) > 6 else 0, r[7] if len(r) > 7 else 0,
                                trend.get(r[0]))
                 + f"<td>{r[3]}</td><td>{_cost_sum(r[4])}</td><td>{_dur(r[5])}</td></tr>"
                 for r in s["by_backend"])
    by_backend = (f"<h2>By backend</h2>"
                  f"<p class='hint'>Prompt cache: <b>cached</b> = input served from the backend's "
                  f"cache (a fraction of the fresh price), <b>written</b> = input stored into it "
                  f"(a surcharge, paid once), <b>fresh</b> = the rest, billed in full. The trend is "
                  f"the hit rate over the last 24h — a session whose cache stops being hit starts "
                  f"paying full price for its whole context again.</p>"
                  f"<table class='filterable sortable' data-sk='stat-backend'>"
                  f"<tr><th>backend</th><th>calls</th><th>in tok</th>"
                  f"<th title='input served out of the prompt cache'>cached</th>"
                  f"<th title='input written into the prompt cache'>written</th>"
                  f"<th title='input processed fresh — neither read nor written'>fresh</th>"
                  f"<th title='cache hit rate per hour, last 24h'>24h trend</th>"
                  f"<th>out tok</th><th>cost</th><th>avg</th></tr>{be}</table>" if be
                  # "no calls yet" would be a lie when every call was refused — that is
                  # exactly the state this table can no longer show by itself.
                  else "<h2>By backend</h2><p class='muted'>" + (
                      f"no forwarded calls — all {s['refused_count']} were refused"
                      if s["refused_count"] else "no calls yet") + "</p>")
    mo = "".join(f"<tr><td>{_esc(r[0]) or '—'}</td><td><code>{_esc(r[1])}</code></td><td>{r[2]}</td>"
                 f"<td>{r[3]}</td><td>{r[4]}</td><td>{_cost_sum(r[5])}</td></tr>" for r in s["by_model"])
    by_model = (f"<h2>By alias / model</h2><table class='filterable sortable' data-sk='stat-model'>"
                f"<tr><th>alias</th><th>model</th><th>calls</th>"
                f"<th>in</th><th>out</th><th>cost</th></tr>{mo}</table>" if mo else "")
    so = "".join(f"<tr><td>{_esc(_src_name(r[0], aliases))}</td><td>{r[1]}</td><td>{_cost_sum(r[2])}</td></tr>" for r in s["by_source"])
    by_source = (f"<h2>By user / source</h2><table class='filterable sortable' data-sk='stat-source'>"
                 f"<tr><th>source</th><th>calls</th><th>cost</th></tr>"
                 f"{so}</table>" if so else "")
    # Per-call history lives in its own tab now (the LLM Calls list) — keep Statistic
    # to the aggregates. Point there so the link is discoverable.
    recent = ("<p class='hint' style='margin-top:18px'>Per-call history (with request/response bodies) "
              "moved to the <a href='/ui/jobs?sub=llm'>LLM Calls</a> tab.</p>")
    media = await asyncio.to_thread(_media_gen_panel)
    head = f"<h2>Statistics{scope}</h2>{bar}"
    body = head + cards + fpanel + by_backend + by_model + by_source + media + recent + _FILTER_JS
    return HTMLResponse(_page("Statistics", body, "statistic"))


async def call_view(call_id: int, request: Request):
    """Full stored request + response body for one call (E3). Binary audio
    responses (/v1/audio/speech) render as an inline player instead of JSON."""
    body = await asyncio.to_thread(stats.get_body, call_id)     # file read + gunzip
    if body is None:
        inner = "<p class='muted'>No stored body for this call (predates the feature, or pruned).</p>"
    else:
        req = json.dumps(body.get("request"), indent=2, ensure_ascii=False)
        respobj = body.get("response")
        if isinstance(respobj, dict) and respobj.get("_audio"):
            resp_html = (f"<p class='muted'>binary audio · {int(respobj.get('bytes', 0)) // 1024} KB · "
                         f"{_esc(respobj['_audio'])}</p>"
                         f"<audio class='result' controls src='/ui/call/{call_id}/audio'></audio>"
                         f"<p>{_btn('⬇ Download', f'/ui/call/{call_id}/audio', 'secondary')}</p>")
        else:
            resp_html = f"<pre class='chatout'>{_esc(json.dumps(respobj, indent=2, ensure_ascii=False))}</pre>"
        inner = (f"<h3>Request</h3><pre class='chatout'>{_esc(req)}</pre>"
                 f"<h3>Response</h3>{resp_html}")
    src = request.query_params.get("src") or "llm"
    if src not in ("voice", "media"):
        src = "llm"
    back = _btn({"voice": "← Back to Voice Calls", "media": "← Back to Media Jobs"}
                .get(src, "← Back to LLM Calls"), f"/ui/jobs?sub={src}", "secondary")
    # prev/next within the same list partition (newest first: prev = newer row
    # above, next = older row below); hidden at the list ends. `call_neighbors`
    # only partitions voice vs. rest, so media rows — a handful of refusals, listed
    # under their jobs — get the Back button and no stepping.
    nav = ""
    if src != "media":
        newer, older = await asyncio.to_thread(stats.call_neighbors, call_id, src == "voice")
        nav = ((_btn("‹ Prev", f"/ui/call/{newer}?src={src}", "secondary", title="Newer call") if newer else "")
               + (_btn("Next ›", f"/ui/call/{older}?src={src}", "secondary", title="Older call") if older else ""))
    page = (f"<div class='bar'><h2>Call #{call_id}</h2>"
            f"<div style='display:flex;gap:8px'>{nav}{back}</div></div>{inner}")
    return HTMLResponse(_page("Call", page, "jobs"))


async def call_audio(call_id: int):
    """Serve a call's stored binary audio response (within the stats retention)."""
    hit = await asyncio.to_thread(stats.get_audio, call_id)
    if hit is None:
        raise HTTPException(404, "no audio stored for this call")
    path, mime = hit
    media_type, headers = _audio_headers(mime)       # the stored type is the backend's claim
    return FileResponse(path, media_type=media_type, headers=headers)


# ── Reasoning tab: normalized thinking toggle (per-model × per-backend rules) ────

_REASON_ADAPTERS = ["enable_thinking", "reasoning_effort", "nothink_token", "prefill", "none"]
_REASON_HINT = {
    "enable_thinking": "Adds <code>chat_template_kwargs: {enable_thinking:false}</code> to the request. Works "
                       "<b>only if the backend forwards chat_template_kwargs</b> to the model template — vLLM: yes · "
                       "llama.cpp: only with <code>--jinja</code> · <b>LocalAI: usually NOT</b> (then use "
                       "<b>nothink_token</b> or <b>prefill</b> instead). <b>param:</b> leave empty.",
    "reasoning_effort": "Sets the OpenAI <code>reasoning_effort</code> field: off → the param value (default "
                        "<code>minimal</code>), on → <code>high</code>. For gpt-oss / harmony models. "
                        "<b>param:</b> the off value, e.g. <code>minimal</code>.",
    "nothink_token": "Appends a soft-switch token to the last <b>user</b> message — message-level, so it always "
                     "reaches the model. <b>Qwen3.x: <code>/no_think</code></b> · GLM: <code>/nothink</code>. "
                     "<b>param:</b> the token (default <code>/nothink</code> — set <code>/no_think</code> for Qwen).",
    "prefill": "Appends an assistant turn with a closed, empty think block so the model skips reasoning. "
               "Message-level, works regardless of backend, but some backends reject a trailing assistant message. "
               "<b>param:</b> the block content (default <code>&lt;think&gt;\\n\\n&lt;/think&gt;</code>).",
    "none": "Do nothing — reasoning off/on is reported as <code>unsupported</code> (for models that can't toggle "
            "thinking). <b>param:</b> unused.",
}
_REASON_PKEY = {"reasoning_effort": "off", "nothink_token": "token", "prefill": "content"}


def _reason_pval(rule: dict) -> str:
    k = _REASON_PKEY.get(rule.get("adapter", ""))
    return str((rule.get("param") or {}).get(k, "")) if k else ""


_REASON_TEST_PROMPT = "Say hello in one short sentence."

# Probe verdict → badge kind. ok = mechanism works; bad = no-op / still thinks;
# warn = suppressed but answer empty; error = backend rejected / unreachable;
# info = model doesn't think by default (nothing to suppress).
_VERDICT_KIND = {"ok": "ok", "warn": "warn", "bad": "bad", "error": "bad", "info": "muted"}


def _reason_verdict(res: dict) -> tuple:
    """(kind, headline) summarising a probe result for the tested adapter. Only 'ok'
    (baseline provably thinks → adapter suppressed it, answer intact) offers auto-save."""
    if res.get("error"):
        return ("error", res["error"])
    req = res.get("requested", "off")
    base, cand = res["baseline"], res["candidate"]
    if cand["status"] != 200:
        return ("error", f"backend returned HTTP {cand['status']} with this adapter"
                + (" — some backends reject a trailing assistant turn (prefill)"
                   if res.get("adapter") == "prefill" else ""))
    if req == "off":
        thinks_by_default = base["status"] == 200 and base["reasoning_len"] > 0
        if cand["reasoning_len"] > 0:
            return ("bad", "no-op — the model still emitted reasoning")
        if cand["content_len"] == 0:                       # suppressed but broke the answer
            return ("warn", "no reasoning, but this adapter left the answer empty")
        if thinks_by_default:                              # proven: thought → suppressed → answer intact
            return ("ok", "reasoning suppressed, answer intact — this adapter works")
        return ("info", "model didn't reason by default here — adapter is harmless but unproven")
    # requested == "on"
    if cand["reasoning_len"] > 0:
        return ("ok", "reasoning present (on)")
    return ("warn", "no reasoning produced with 'on'")


def _reason_test_result(res: dict) -> str:
    """Render a probe result: verdict badge, baseline vs. adapter numbers, preview,
    and — on a positive verdict — an inline 'Save this rule' submit (auto-create)."""
    kind, headline = _reason_verdict(res)
    badge = _badge({"ok": "✓ works", "warn": "⚠ partial", "bad": "✗ no-op",
                    "error": "✗ error", "info": "· n/a"}[kind], _VERDICT_KIND[kind])
    if res.get("error"):
        return f"<h2 style='margin-top:18px'>Test result</h2><p>{badge} <b>{_esc(headline)}</b></p>"
    base, cand = res["baseline"], res["candidate"]
    tbl = ("<table style='margin:8px 0'><tr><th></th><th>HTTP</th><th>reasoning</th><th>answer</th></tr>"
           f"<tr><td class='muted'>baseline (no adapter)</td><td>{base['status']}</td>"
           f"<td>{base['reasoning_len']} chars</td><td>{base['content_len']} chars</td></tr>"
           f"<tr><td><b>with {_esc(res['adapter'])}</b> "
           f"<code>{_esc(res.get('control') or '—')}</code></td><td>{cand['status']}</td>"
           f"<td><b>{cand['reasoning_len']}</b> chars</td><td>{cand['content_len']} chars</td></tr></table>")
    prev = _esc(cand.get("content_preview") or "")
    prev_html = f"<p class='muted' style='margin:6px 0'>answer preview: <code>{prev or '(empty)'}</code></p>"
    save = ("" if kind not in ("ok",) else
            "<p style='margin-top:10px'>" + _btn("✔ Save this rule", submit=True) +
            " <span class='muted'>— persists the rule exactly as tested (match · backends · "
            "adapter · param) and applies it live.</span></p>")
    return (f"<h2 style='margin-top:18px'>Test result</h2><p>{badge} <b>{_esc(headline)}</b> "
            f"<span class='muted'>· {_esc(res['model'])} on {_esc(res['backend'])} · requested "
            f"{_esc(res['requested'])}</span></p>{tbl}{prev_html}{save}")


def _reasoning_form(rule: Optional[dict], idx, test: Optional[dict] = None,
                    tvals: Optional[dict] = None) -> str:
    r = rule or {}
    tv = tvals or {}
    hidden = f'<input type="hidden" name="idx" value="{idx}">' if idx is not None else ""
    sel = set(r.get("backends") or [])
    allck = " checked" if ("*" in sel or not sel) else ""
    bk = (f'<label class="ckbox"><input type="checkbox" name="bk_all" value="1"{allck} onclick="rAll(this)"> '
          f'<b>all backends</b></label><div style="margin:6px 0">')
    for n in _llm_backend_names():
        ck = " checked" if (n in sel and "*" not in sel) else ""
        bk += (f'<label class="ckbox" style="margin:0 12px 4px 0"><input type="checkbox" name="bk" '
               f'value="{_esc(n)}" class="rbk"{ck}> {_esc(n)}</label>')
    bk += "</div>"
    ad = r.get("adapter", "enable_thinking")
    aopts = "".join(f'<option{" selected" if a == ad else ""}>{a}</option>' for a in _REASON_ADAPTERS)
    asel = f'<select name="adapter" onchange="rAd(this.value)">{aopts}</select>'
    hints = "".join(f'<div class="hint rh" data-a="{a}" style="display:{"block" if a == ad else "none"};'
                    f'margin:-4px 0 10px">{_REASON_HINT[a]}</div>' for a in _REASON_ADAPTERS)
    js = ("<script>function rAll(c){document.querySelectorAll('.rbk').forEach(function(x){"
          "x.disabled=c.checked; if(c.checked) x.checked=false;});}"
          "function rAd(a){document.querySelectorAll('.rh').forEach(function(e){"
          "e.style.display=e.getAttribute('data-a')===a?'block':'none';});}"
          "function rTest(f){var r=document.getElementById('rtresult');"
          "if(r)r.innerHTML=\"<h2 style='margin-top:18px'>Test result</h2><p class='muted'>\\u23f3 "
          "<b>Testing\\u2026</b> · calling the backend twice (baseline + adapter)</p>\";return true;}"
          "rAll(document.querySelector('input[name=bk_all]'));</script>")
    # Live test panel — shares the form, so 'Run test' and 'Save' submit the same
    # rule fields (match · backends · adapter · param); the backend is called directly
    # with the chosen adapter applied, so a candidate mechanism is validated before save.
    tb_pre = (tv.get("test_backend") or next((n for n in (r.get("backends") or []) if n != "*"), ""))
    bopts = '<option value="">backend…</option>' + "".join(
        f"<option{' selected' if n == tb_pre else ''}>{_esc(n)}</option>" for n in _llm_backend_names())
    ropts = "".join(f'<option value="{x}"{" selected" if (tv.get("test_requested") or "off") == x else ""}>{x}</option>'
                    for x in ("off", "on"))
    # Picking a backend filters the model datalist to THAT backend's models (like the
    # Chat Playground) — a rule is per (model×backend), so the model list should follow.
    rt_bk = _backend_picker_models("chat")
    rt_all = _chat_models()
    rt_js = ("<script>var RT_BK=%s,RT_ALL=%s;function rtFilter(bk){"
             "var dl=document.getElementById('rtmodels');if(!dl)return;"
             "var ms=(bk&&RT_BK[bk])?RT_BK[bk]:RT_ALL;"
             "var input=document.querySelector('[name=\"test_model\"]');"
             "if(input&&ms.indexOf(input.value)<0)input.value='';"
             "dl.innerHTML=ms.map(function(m){var o=document.createElement('option');"
             "o.value=m;return o.outerHTML;}).join('');}</script>") % (_js_json(rt_bk), _js_json(rt_all))
    test_panel = (
        "<div style='margin-top:16px;padding-top:12px;border-top:1px solid #272b33'>"
        "<h2>Live test</h2><p class='hint'>Fire a real call to one backend with the "
        "<b>adapter above</b> applied, and see if the model's reasoning is actually "
        "suppressed. A green result → <b>Save this rule</b>.</p>"
        + _field("test on backend",
                 f"<select name='test_backend' onchange='rtFilter(this.value)'>{bopts}</select>", short=True)
        + _field("test model / alias",
                 _dl_input("test_model", tv.get("test_model", ""), "rtmodels", "alias or real model id"), short=True)
        + _field("requested", f"<select name='test_requested'>{ropts}</select>", short=True)
        + _field("prompt", _inp("test_prompt", tv.get("test_prompt", "") or _REASON_TEST_PROMPT))
        + '<button type="submit" class="btn secondary" formaction="/ui/reasoning/test" '
          'formnovalidate onclick="return rTest(this.form)">▶ Run test</button>'
        + f"<div id='rtresult'>{_reason_test_result(test) if test else ''}</div>"
        + "</div>" + _datalist("rtmodels", rt_bk[tb_pre] if tb_pre in rt_bk else rt_all))
    return ('<form action="/ui/reasoning/save" method="post" data-guard>' + hidden +
            f'<div class="formbar"><h2>{"Edit rule" if rule else "New rule"}</h2>'
            f'{_btn("Save", submit=True)}{_btn("Cancel", "/ui/reasoning", "secondary")}</div>'
            + _field("enabled", _checkbox("enabled", r.get("enabled", True), "rule is active"))
            + _field("order", _inp("order", str(r.get("order", "")), placeholder="1", typ="number"), short=True)
            + _field("match (model glob)", _inp("match", r.get("match", ""),
                     placeholder="qwen3.5*  ·  gemma-4-12b-it  ·  *"), short=True)
            + _field("backends", bk)
            + _field("adapter (off)", asel) + hints
            + _field("param", _inp("param", _reason_pval(r), placeholder="optional — see the adapter hint above"))
            + test_panel
            + "</form>" + js + rt_js)


def _reasoning_testbox(rules: list, qp) -> str:
    tm = (qp.get("test_model") or "").strip()
    tb = (qp.get("test_backend") or "").strip()
    res = ""
    if tm and tb:
        # Accept an ALIAS like the API does: resolve it to this backend's real model
        # first (rules always match against real model ids, never alias names).
        real = _resolve_for_backend(tm, tb)
        if real is None:
            res = (f"<p style='margin-top:8px'><code>{_esc(tm)}</code> on <b>{_esc(tb)}</b> → "
                   + _badge("not mapped", "bad")
                   + " <span class='muted'>(this alias has no entry for this backend — "
                     "a call would never route there)</span></p>")
        else:
            via = f" → <code>{_esc(real)}</code>" if real != tm else ""
            rule = reasoning.resolve(rules, tb, real)
            res = (f"<p style='margin-top:8px'><code>{_esc(tm)}</code>{via} on <b>{_esc(tb)}</b> → "
                   + (f"{_badge(rule.get('adapter'), 'ok')} <span class='muted'>(rule #{rules.index(rule) + 1})</span>"
                      if rule else _badge("unsupported", "muted") + " <span class='muted'>(no matching rule)</span>")
                   + "</p>")
    bopts = "".join(f"<option{' selected' if n == tb else ''}>{_esc(n)}</option>" for n in _llm_backend_names())
    return ("<h2 style='margin-top:22px'>Test resolution</h2>"
            "<p class='hint'>See which rule would apply for a (model, backend) — without a real call. "
            "Takes an <b>alias or a real model id</b>; aliases resolve to the backend's model first, "
            "exactly like the API.</p>"
            "<form method='get' action='/ui/reasoning' style='display:flex;gap:8px;align-items:center;flex-wrap:wrap'>"
            f"{_inp('test_model', tm, placeholder='alias or model id, e.g. tool / qwen3.5-9b')}"
            f"<select name='test_backend'><option value=''>backend…</option>{bopts}</select>"
            f"{_btn('Resolve', submit=True, kind='secondary')}</form>{res}")


def _reasoning_list_html(rules: list, edit_i: Optional[int]) -> str:
    rows = ""
    for i, r in enumerate(rules):
        bks = r.get("backends") or ["*"]
        bstr = "all" if "*" in bks else ", ".join(bks)
        on = r.get("enabled", True)
        state = _badge("on", "ok") if on else _badge("off", "muted")
        toggle = (("⏸", f"/ui/reasoning/toggle?idx={i}", "secondary", "Disable this rule") if on
                  else ("▶", f"/ui/reasoning/toggle?idx={i}", "secondary", "Enable this rule"))
        acts = _icon_acts(toggle, ("✎", f"/ui/reasoning?edit={i}", "secondary", "Edit"),
                          ("✕", f"/ui/reasoning/delete?idx={i}", "danger", "Delete", "Delete this rule?"))
        cls = "sel" if edit_i == i else ""
        if not on:
            cls = (cls + " muted").strip()
        cls = f" class='{cls}'" if cls else ""
        rows += (f"<tr{cls}><td>{_esc(r.get('order', ''))}</td><td><code>{_esc(r.get('match', '*'))}</code></td>"
                 f"<td>{_esc(bstr)}</td><td>{_esc(r.get('adapter', 'none'))}</td>"
                 f"<td class='muted'>{_esc(_reason_pval(r))}</td><td>{state}</td><td class='acts'>{acts}</td></tr>")
    rows = rows or ("<tr><td colspan=7 class='muted'>no rules — reasoning off/on is reported "
                    "'unsupported' for every model</td></tr>")
    return (f'<div class="bar"><h2>Reasoning</h2>{_btn("+ New rule", "/ui/reasoning?new=1")}</div>'
            "<p class='hint'>Clients send <code>reasoning: \"off\" | \"on\" | \"auto\"</code> (default auto → "
            "unchanged). The first <b>enabled</b> rule whose <b>model glob</b> matches the real model <b>and</b> "
            "whose <b>backend set</b> contains the serving backend is applied; no match → "
            "<code>unsupported</code> (never fails). Applied control shows in <a href='/ui/jobs?sub=llm'>LLM Calls</a> "
            "+ the <code>x-reasoning-control</code> header.</p>"
            f"<table class='sortable' data-sk='reason'><tr><th>#</th><th>match</th><th>backends</th>"
            f"<th>adapter</th><th>param</th><th>state</th><th></th></tr>{rows}</table>")


def _reasoning_shell(rules: list, detail: str, edit_i: Optional[int]) -> HTMLResponse:
    body = (f'<div class="cols"><div class="col">{_reasoning_list_html(rules, edit_i)}</div>'
            f'<div class="col">{detail}</div></div>')
    return HTMLResponse(_page("Reasoning", body, "reasoning"))


def _rule_from_form(qs: dict) -> tuple:
    """Build a rule dict + edit-index from a submitted reasoning form (shared by save
    and the live test). `qs` is the _form_multi mapping ({k:[v,…]})."""
    g = lambda k, d="": (qs.get(k) or [d])[-1]
    adapter = (g("adapter", "none").strip() or "none")
    if adapter not in _REASON_ADAPTERS:
        adapter = "none"
    o = g("order").strip()
    backends = ["*"] if qs.get("bk_all") else ([b for b in qs.get("bk", []) if b] or ["*"])
    param = {}
    pv = g("param").strip()
    key = _REASON_PKEY.get(adapter)
    if key and pv:
        param[key] = pv
    rule = {"order": (int(o) if o.lstrip("-").isdigit() else None),
            "match": (g("match").strip() or "*"), "backends": backends,
            "adapter": adapter, "param": param, "enabled": bool(qs.get("enabled"))}
    idx = g("idx")
    return rule, (int(idx) if idx.isdigit() else None)


async def reasoning_page(request: Request):
    rules = store.get_reasoning_rules() if store.is_active() else []
    qp = request.query_params
    edit_i = int(qp["edit"]) if (qp.get("edit", "").isdigit() and int(qp["edit"]) < len(rules)) else None
    if qp.get("new"):
        detail = _reasoning_form(None, None)
    elif edit_i is not None:
        detail = _reasoning_form(rules[edit_i], edit_i)
    else:
        detail = ("<h2>Details</h2><p class='hint'>Select a rule's <b>✎</b>, or <b>+ New rule</b> to add one.</p>"
                  + _reasoning_testbox(rules, qp))
    return _reasoning_shell(rules, detail, edit_i)


async def reasoning_test(request: Request):
    """Live-test the (unsaved) rule in the form against one backend+model, then
    re-render the form with the verdict + an inline Save (auto-create on success)."""
    qs = await _form_multi(request)
    g = lambda k, d="": (qs.get(k) or [d])[-1]
    rule, idx = _rule_from_form(qs)
    if rule.get("order") is None:
        rule["order"] = ""
    rules = store.get_reasoning_rules() if store.is_active() else []
    tvals = {"test_backend": g("test_backend").strip(), "test_model": g("test_model").strip(),
             "test_prompt": g("test_prompt"), "test_requested": (g("test_requested", "off").strip() or "off")}
    tb, tm = tvals["test_backend"], tvals["test_model"]
    if not tb or not tm:
        res = {"error": "pick a test backend and a model/alias first"}
    elif _probe_reasoning is None:
        res = {"error": "probe unavailable (gateway not bound)"}
    else:
        real = _resolve_for_backend(tm, tb)      # alias → this backend's real model, like the API
        if real is None:
            res = {"error": f"'{tm}' is not mapped on backend '{tb}' — a call would never route there"}
        else:
            res = await _probe_reasoning(tb, real, rule["adapter"], rule["param"],
                                         tvals["test_requested"], tvals["test_prompt"])
    detail = _reasoning_form(rule, idx, test=res, tvals=tvals)
    return _reasoning_shell(rules, detail, idx)


async def reasoning_save(request: Request):
    qs = await _form_multi(request)                     # backends arrive as a checkbox list
    g = lambda k, d="": (qs.get(k) or [d])[-1]
    rules = store.get_reasoning_rules() if store.is_active() else []
    adapter = (g("adapter", "none").strip() or "none")
    if adapter not in _REASON_ADAPTERS:
        adapter = "none"
    o = g("order").strip()
    order = int(o) if o.lstrip("-").isdigit() else (len(rules) + 1)
    backends = ["*"] if qs.get("bk_all") else ([b for b in qs.get("bk", []) if b] or ["*"])
    param = {}
    pv = g("param").strip()
    key = _REASON_PKEY.get(adapter)
    if key and pv:
        param[key] = pv
    rule = {"order": order, "match": (g("match").strip() or "*"),
            "backends": backends, "adapter": adapter, "param": param,
            "enabled": bool(qs.get("enabled"))}
    idx = g("idx")
    if idx.isdigit() and int(idx) < len(rules):
        rules[int(idx)] = rule
    else:
        rules.append(rule)
    rules.sort(key=lambda r: r.get("order") if isinstance(r.get("order"), int) else 999)
    store.set_reasoning_rules(rules)
    _apply_reasoning()
    logger.info(f"ui: reasoning rule saved — {rule['match']} @ {backends} → {adapter} "
                f"({'on' if rule['enabled'] else 'off'})")
    return RedirectResponse("/ui/reasoning", status_code=303)


async def reasoning_toggle(request: Request):
    idx = request.query_params.get("idx") or ""
    rules = store.get_reasoning_rules() if store.is_active() else []
    if idx.isdigit() and int(idx) < len(rules):
        rules[int(idx)]["enabled"] = not rules[int(idx)].get("enabled", True)
        store.set_reasoning_rules(rules)
        _apply_reasoning()
    return RedirectResponse("/ui/reasoning", status_code=303)


async def reasoning_del(request: Request):
    idx = request.query_params.get("idx") or ""
    rules = store.get_reasoning_rules() if store.is_active() else []
    if idx.isdigit() and int(idx) < len(rules):
        rules.pop(int(idx))
        store.set_reasoning_rules(rules)
        _apply_reasoning()
    return RedirectResponse("/ui/reasoning", status_code=303)


def _show_user_keys() -> bool:
    """Whether the user editor pre-fills an existing user's API key so it can be
    copied again. Default ON; turn it off in Server → flags to keep the key out of
    the rendered page and show only keys generated right there in the form."""
    return bool(store.get_setting("show_user_keys", True)) if store.is_active() else True


# The Model-access table's "all <kind>" boxes. gwTogAll sets a whole group from its
# header box; the delegated `change` listener is the other direction — ticking or
# unticking ONE row used to leave the header claiming the opposite (review U22). The
# header shows checked when every row is, indeterminate when some are.
_USER_ACC_JS = ("<script>function gwTogAll(c,g){var s='input[name=model][data-grp=\"'+g+'\"]';"
                "document.querySelectorAll(s).forEach(function(x){x.checked=c.checked;});"
                "c.indeterminate=false;}"
                "(function(){function sync(g){var a=document.querySelector('input[data-grp-all=\"'+g+'\"]');"
                "if(!a)return;var bs=document.querySelectorAll('input[name=model][data-grp=\"'+g+'\"]'),on=0,i;"
                "for(i=0;i<bs.length;i++)if(bs[i].checked)on++;"
                "a.checked=bs.length>0&&on===bs.length;a.indeterminate=on>0&&on<bs.length;}"
                "document.addEventListener('change',function(e){var x=e.target;"
                "if(x&&x.name==='model'&&x.getAttribute('data-grp'))sync(x.getAttribute('data-grp'));});"
                "[].forEach.call(document.querySelectorAll('input[data-grp-all]'),function(a){"
                "sync(a.getAttribute('data-grp-all'));});})();</script>")


# The user editor's group boxes — the tokens main._model_allowed resolves per request
# (main.GRANT_ALL_*; admin does not import main, test_user_group_grants pins the match).
_GRANT_TOKENS = {"chat": "@chat", "image": "@image", "backend": "@backends"}


def _grant_groups() -> dict:
    """kind → the names the Model-access table lists under it."""
    info = _gateway_info()
    # Backend grants apply to LLM backends only (generation backends aren't in
    # /v1/models; image access is granted via image aliases). Filtering them out also
    # removes the confusing duplicate when an LLM and a media backend share a name.
    # A composite account (NanoGPT, Venice) is its own kind WITHOUT a group token: ticked
    # by name it grants the whole account incl. paid media, while `@backends` covers only
    # its text side (main._model_allowed) — so the token must never absorb its name.
    backends = info.get("backends", [])
    return {"chat": sorted(set(info.get("virtual_models", []))),
            "image": sorted(store.list_aliases().keys()) if store.is_active() else [],
            "backend": sorted({b["name"] for b in backends
                               if b.get("name") and b.get("type", "openai") not in adapters.GEN_TYPES}),
            "account": sorted({b["name"] for b in backends
                               if b.get("name") and b.get("type") in adapters.DYNAMIC_CATALOG_TYPES})}


def _normalize_grants(models: list, groups: dict) -> list:
    """Drop the member names a group token already covers (the table ticks them for
    display, the browser submits them too) — the token is the grant, and a stored copy of
    today's members would outlive their removal from the group."""
    covered = set()
    for kind, tok in _GRANT_TOKENS.items():
        if tok in models:
            covered |= set(groups.get(kind) or [])
    out = []
    for m in models:
        if m not in covered and m not in out:
            out.append(m)
    return out


def _user_form(u: Optional[dict], orig: Optional[str] = None, err: str = "") -> str:
    """`orig`/`err`: a refused Save shown again — `u` then holds what was typed and
    `orig` the stored name it was editing ("" = a new user)."""
    g = lambda k, d="": str((u or {}).get(k) if (u or {}).get(k) is not None else d)
    has_key = bool((u or {}).get("api_key"))
    # A stored key is only prefilled for an EXISTING user (a new one has none) and
    # only with the setting on. Masked as a password field; the Copy button reveals
    # it, exactly as it does for a freshly generated key.
    show_key = has_key and _show_user_keys()
    key_val = (u or {}).get("api_key", "") if show_key else ""
    oname = (u or {}).get("name", "") if orig is None else orig
    orig = f'<input type="hidden" name="orig" value="{_esc(oname)}">' if oname else ""
    # model allow-list as a table — ALIASES only (chat + image generation aliases),
    # since access is granted at the alias level; raw model ids would be noise.
    # Empty selection = all allowed.
    allowed = set((u or {}).get("models") or [])
    groups = _grant_groups()
    chat_al, img_al, bk_al = groups["chat"], groups["image"], groups["backend"]
    acct_al = groups.get("account") or []
    # chat/image aliases granted by name; a backend grants ALL of its models (and filters
    # what this user's key sees in /v1/models). Each kind gets a "select all" header row.
    rows = ""
    for kind, items in (("chat", chat_al), ("image", img_al), ("backend", bk_al),
                        ("account", acct_al)):
        if not items:
            continue
        tok = _GRANT_TOKENS.get(kind)
        grp = tok in allowed if tok else False
        if tok is None:                          # accounts: granted one by one only
            rows += ('<tr class="grp"><td></td><td colspan="2"><b>cloud accounts</b> '
                     '<span class="muted">(whole account: text + paid media; <b>all backend</b> '
                     'covers only their text models)</span></td></tr>')
        else:
            # The group box is a real grant: it submits the kind's TOKEN, which the gateway
            # resolves per request — so "all chat" also covers aliases added later.
            all_ck = " checked" if grp else ""
            rows += (f'<tr class="grp"><td><input type="checkbox" name="model" value="{tok}"{all_ck} '
                     f'data-grp-all="{kind}" onclick="gwTogAll(this,\'{kind}\')" '
                     f'title="every {kind} entry, including ones added later"></td>'
                     f'<td colspan="2"><b>all {kind}</b> <span class="muted">({len(items)} now, '
                     f'incl. future ones)</span></td></tr>')
        for a in items:
            ck = " checked" if (grp or a in allowed) else ""
            rows += (f'<tr><td><input type="checkbox" name="model" value="{_esc(a)}" data-grp="{kind}"{ck}></td>'
                     f'<td><code>{_esc(a)}</code></td><td class="muted">{kind}</td></tr>')
    acc = ((f'<div class="acctbl"><table><thead><tr><th title="allow this entry">✓</th>'
            f'<th>name</th><th>kind</th></tr></thead><tbody>{rows}</tbody></table></div>'
            + _USER_ACC_JS) if rows
           else "<p class='muted'>no aliases or backends yet</p>")
    return (f'<form action="/ui/users/save" method="post" data-guard>{orig}'
            f'<div class="formbar"><h2>{"Edit User" if oname else "Add User"}</h2>'
            f'{_btn("Save", submit=True)}{_btn("Cancel", "/ui/users", "secondary")}</div>'
            + _form_err(err)
            + _field("name", _inp("name", g("name"), placeholder="alice"))
            + _field("API key",
                     _inp("api_key", key_val, typ=("password" if show_key else "text"),
                          placeholder=("" if show_key else
                                       ("•••• set — blank keeps it" if has_key
                                        else "the user's bearer token")))
                     + ' <button type="button" class="btn secondary sm" onclick="gwGenKey(this)" '
                       'title="generate a random key">🔑 Generate</button>'
                     + ' <button type="button" class="btn secondary sm" onclick="gwCopyKey(this)" '
                       'title="copy to clipboard">📋 Copy</button>'
                     + "<script>function _gwKeyInp(b){return b.closest('.control').querySelector('input[name=api_key]');}"
                       "function gwGenKey(b){var a=new Uint8Array(24);crypto.getRandomValues(a);"
                       "var k='sk-'+Array.from(a).map(function(x){return ('0'+x.toString(16)).slice(-2);}).join('');"
                       "var i=_gwKeyInp(b);i.type='text';i.value=k;i.focus();i.select();}"
                       "function gwCopyKey(b){var i=_gwKeyInp(b);i.type='text';i.focus();i.select();"
                       "var d=function(){b.textContent='✓ Copied';setTimeout(function(){b.textContent='📋 Copy';},1200);};"
                       "if(navigator.clipboard&&navigator.clipboard.writeText){"
                       "navigator.clipboard.writeText(i.value).then(d,function(){document.execCommand('copy');d();});}"
                       "else{document.execCommand('copy');d();}}</script>",
                     # What happens to the key after Save depends on show_user_keys — the
                     # hint used to say "shown once" even with the setting ON, where the
                     # editor pre-fills it again next time.
                     hint=("This user's key is filled in and hidden — <b>📋 Copy</b> reveals and "
                           "copies it. Overwrite the field to change the key. Turn off "
                           "<code>show_user_keys</code> in <a href='/ui/server?sub=runtime'>Server</a> to keep "
                           "stored keys out of this page." if show_key else
                           "Generate or paste a key. It is stored encrypted; with "
                           "<code>show_user_keys</code> on (Server tab) it can be copied here again "
                           "later." if _show_user_keys() else
                           "The key is shown once here — copy it now; after Save it is stored "
                           "encrypted and no longer displayed (<code>show_user_keys</code> is off)."))
            + _field("role", _select("role", ["user", "admin"], g("role", "user")))
            + _field("enabled", _checkbox("enabled", (u or {}).get("enabled", True), "enabled"))
            + _field("quota req/day", _inp("quota_req_day", g("quota_req_day"),
                                           placeholder="blank = unlimited", typ="number"))
            + _field("quota cost/month ($)", _inp("quota_cost_month", g("quota_cost_month"),
                                                  placeholder="blank = unlimited, e.g. 5.00"))
            + "<h2>Model access</h2>"
            + "<p class='hint'>Leave <b>all unchecked</b> to allow every model (default). Checking rows "
              "restricts this user to them <b>and</b> filters what their key sees in <code>/v1/models</code>. "
              "A <b>backend</b> grants all of its models; an <b>image</b> alias is what an image client "
              "(e.g. anima-verse) should be limited to.</p>"
            + acc
            + "</form>")


# Why the users editor refused a change (admin_change_refusal's codes). A fixed table,
# so the redirect's query string can never inject text into the page.
_USER_REFUSALS = {
    "last_admin": "that would remove the last admin who can sign in — the console would "
                  "open to everyone. Make another user an <b>admin</b> (enabled, with a key) "
                  "or set a master API key in <a href='/ui/server?sub=keys'>Server</a> first.",
    "last_admin_open": "that would remove the last admin who can sign in — the console AND the "
                       "API would open to everyone. Set a master API key in "
                       "<a href='/ui/server?sub=keys'>Server</a> first if that is really what you want.",
    "no_admin": "the first user must be an enabled <b>admin</b> with a key (or set a master API "
                "key in <a href='/ui/server?sub=keys'>Server</a>) — a user locks the console, and without "
                "an admin nobody could sign in.",
}


async def users_page(request: Request):
    return await _users_view(request.query_params)


async def _users_view(qp, detail: Optional[str] = None, status: int = 200) -> HTMLResponse:
    """The Users tab; `detail` replaces the right column (a refused Save, re-rendered)."""
    edit = qp.get("edit", "")
    open_auth = (not store.list_users()) and not _server_info().get("effective", {}).get("api_key_set")
    items = ""
    for u in store.list_users():
        role_b = _badge(u.get("role", "user"), "ok" if u.get("role") == "admin" else "muted")
        st = "" if u.get("enabled", True) else _badge("disabled")
        key_b = _badge("key set", "ok") if u.get("api_key") else _badge("no key", "warn")
        acts = _icon_acts(("✎", f"/ui/users?edit={_q(u['name'])}", "secondary", "Edit"),
                          ("✕", f"/ui/users/delete?name={_q(u['name'])}", "danger", "Delete",
                           f"Delete user {u['name']}?"))
        allow = u.get("models") or []
        cq = u.get('quota_cost_month')
        sub = (f"quota/day {u.get('quota_req_day') or '∞'} · "
               f"cost/mo {('$' + format(float(cq), '.2f')) if cq else '∞'} · "
               f"models {', '.join(allow) if allow else 'all'}")
        items += _item(f"{_esc(u['name'])} {role_b}{st} {key_b}", sub, acts, sel=(u["name"] == edit))
    items = items or "<p class='muted'>No users — the gateway is open (bootstrap). Add one to require keys.</p>"
    warn = ("<p class='ok-banner'>Bootstrap mode: no users and no master key → the API and /ui are "
            "open. Add an <b>admin</b> user first (or set a master API key in "
            "<a href='/ui/server?sub=keys'>Server → API Keys</a>) to lock it "
            "down.</p>" if open_auth else "")
    why = _USER_REFUSALS.get(qp.get("refused", ""))
    if why:
        warn = f"<p class='bad'>Not saved: {why}</p>" + warn
    list_html = (f'<div class="bar"><h2>Users</h2>{_btn("+ New user", "/ui/users?new=1")}</div>'
                 "<p class='hint'>Each user authenticates with their API key; calls are attributed to "
                 "them (stats, job ownership). Empty model list = all allowed.</p>" + items)
    if detail is not None:
        pass
    elif edit and store.get_user(edit):
        detail = _user_form(store.get_user(edit))
    elif qp.get("new"):
        detail = _user_form(None)
    else:
        detail = "<h2>Details</h2><p class='hint'>Select a user's <b>Edit</b>, or <b>+ New user</b>.</p>"
    by_source = (await asyncio.to_thread(stats.sources)) if stats.is_active() else []
    _autoresolve_ips(by_source)
    ipa = store.get_ip_aliases()
    seen_ips = sorted({r[0] for r in by_source if _looks_like_ip(r[0])} | set(ipa.keys()))
    iprows = ""
    pending = 0
    for ip in seen_ips:
        dns = _ip_dns.get(ip, "") if ip not in ipa else ""
        pending += bool(dns)
        hint = (f" <span class='muted' title='reverse DNS — not saved yet'>{_esc(dns)} "
                f"(resolved)</span>" if dns else "")
        iprows += (f"<tr><td><code>{_esc(ip)}</code>{hint}</td>"
                   f"<td><form action='/ui/ipalias/save' method='post' style='display:flex;gap:6px;align-items:center;margin:0'>"
                   f"<input type='hidden' name='ip' value='{_esc(ip)}'>"
                   f"{_inp('name', ipa.get(ip, ''), placeholder=dns or 'alias')}"
                   f"{_btn('Save', submit=True)}</form></td>"
                   f"<td style='text-align:right;white-space:nowrap'>"
                   f"{_icon_acts(('✕', f'/ui/ipalias/delete?ip={quote(ip)}', 'danger', 'Delete', f'Delete IP alias {ip}?'))}</td></tr>")
    save_all = (" " + _btn(f"Save resolved names ({pending})", "/ui/ipalias/save-resolved",
                           "secondary", sm=True,
                           title="Store every reverse-DNS name shown as (resolved) as that "
                                 "IP's alias — existing aliases are kept") if pending else "")
    ip_section = ("<h2 style='margin-top:26px'>IP aliases</h2>"
                  "<p class='hint'>Friendly names for caller IPs (unauthenticated / <code>x-source</code> calls) as shown in "
                  "Statistics. Hostnames are looked up via reverse DNS on load and offered as "
                  "<i>(resolved)</i> — nothing is stored until you save it." + save_all + "</p>"
                  + (f"<table><tr><th>IP</th><th>alias</th><th></th></tr>{iprows}</table>" if iprows
                     else "<p class='muted'>No caller IPs seen yet (calls are currently attributed to authenticated users).</p>"))
    # Design convention (mirrors Mapping): the master-detail .cols is the SOLE full-height
    # block — intro/extra sections live INSIDE a column, never as a sibling after it — so
    # the detail form's sticky Save/Cancel bar stays visible while scrolling.
    body = (warn + f'<div class="cols"><div class="col">{list_html}{ip_section}</div>'
            f'<div class="col">{detail}</div></div>')
    return HTMLResponse(_page("Users", body, "users"), status_code=status)


async def ipalias_save(request: Request):
    f = await _form(request)
    ip = (f.get("ip", "") or "").strip()
    name = (f.get("name", "") or "").strip()
    if ip:
        store.set_ip_alias(ip, name)
        logger.info(f"ui: ip alias '{ip}' → '{name or '(cleared)'}'")
    return RedirectResponse("/ui/users", status_code=303)


async def ipalias_save_resolved(request: Request):
    n = _save_resolved_ips()
    logger.info(f"ui: {n} reverse-DNS name(s) saved as IP aliases")
    return RedirectResponse("/ui/users", status_code=303)


async def ipalias_del(request: Request):
    ip = (request.query_params.get("ip", "") or "").strip()
    if ip:
        store.delete_ip_alias(ip)
        logger.info(f"ui: ip alias '{ip}' deleted")
    return RedirectResponse("/ui/users", status_code=303)


async def users_save(request: Request):
    qs = await _form_multi(request)                     # model allow-list is a checkbox list
    g = lambda k, d="": (qs.get(k) or [d])[-1]
    name = g("name").strip()
    orig = g("orig").strip()
    q, q_err = _int_field(g("quota_req_day"), "quota req/day", "unlimited")
    qc, qc_err = _float_field(g("quota_cost_month"), "quota cost/month", "unlimited")
    taken = name != orig and store.get_user(name) is not None
    problem = ("name is required" if not name else
               (f"user '{name}' already exists — pick another name" if taken else q_err or qc_err))
    if problem:
        # Shown again as typed. Before, a duplicate name MERGED into (new user) or
        # REPLACED (rename) the existing user, and a bad quota saved as unlimited.
        typed = {"name": name, "role": g("role", "user"), "enabled": bool(qs.get("enabled")),
                 "quota_req_day": g("quota_req_day"), "quota_cost_month": g("quota_cost_month"),
                 "models": [m for m in qs.get("model", []) if m], "api_key": g("api_key").strip()}
        qp = {"edit": orig} if orig else {"new": "1"}
        return await _users_view(qp, detail=_user_form(typed, orig=orig, err=problem), status=400)
    u = dict(store.get_user(orig) or store.get_user(name) or {})
    u["name"] = name
    u["role"] = (g("role", "user") or "user").strip()
    u["enabled"] = bool(qs.get("enabled"))
    u["quota_req_day"] = q
    u["quota_cost_month"] = qc
    u["models"] = _normalize_grants([m for m in qs.get("model", []) if m], _grant_groups())
    ak = g("api_key").strip()
    if ak:
        u["api_key"] = ak
    after = [x for x in store.list_users() if x.get("name") not in (orig, name)] + [u]
    refused = _admin_change_refusal(after)
    if refused:
        back = f"edit={quote(orig)}" if orig and store.get_user(orig) else "new=1"
        logger.warning(f"ui: user '{name}' not saved — {refused}")
        return RedirectResponse(f"/ui/users?{back}&refused={refused}", status_code=303)
    if orig and orig != name and store.get_user(orig) is not None:
        store.delete_user(orig)
    store.upsert_user(u)
    _apply_users()
    logger.info(f"ui: user '{name}' saved (role={u['role']}, models={len(u['models'])})")
    return RedirectResponse("/ui/users", status_code=303)


async def users_del(request: Request):
    name = (request.query_params.get("name", "") or "").strip()
    if name:
        refused = _admin_change_refusal([u for u in store.list_users() if u.get("name") != name])
        if refused:
            logger.warning(f"ui: user '{name}' not deleted — {refused}")
            return RedirectResponse(f"/ui/users?refused={refused}", status_code=303)
        store.delete_user(name)
        _apply_users()
        logger.info(f"ui: user '{name}' deleted")
    return RedirectResponse("/ui/users", status_code=303)


# Server settings, split by when they take effect. Each: (key, kind, label, note).
_SRV_RUNTIME = [
    ("health_check_interval", "int", "health check interval", "seconds"),
    ("max_concurrent", "int", "default max_concurrent", "blank = unlimited"),
    ("park_timeout_s", "int", "default park time", "seconds calls, generation jobs and background responses wait for a free backend (blank = 60; chat per-alias override in Aliases; 0 = off)"),
    ("max_parked", "int", "max parked calls", "queue cap — beyond this a busy call gets 503 (blank = 100)"),
    ("max_queued_gen", "int", "max queued media jobs",
     "async generation jobs queued or running at once — beyond this a new async job gets 503 "
     "(default 200; 0 = no cap)"),
    ("affinity_max_wait_s", "float", "affinity max wait",
     "seconds — a queued request older than this beats the same-type preference and takes "
     "the next free backend"),
    ("fast_probe_interval_s", "int", "fast probe interval",
     "seconds — how often an UNHEALTHY backend is re-checked while calls or jobs wait for "
     "capacity, so one that came back is picked up in seconds instead of a whole health "
     "check interval (blank = 3; 0 = off)"),
    ("scan_cidrs", "text", "scan cidrs",
     "Backends tab → Scan network: comma-separated ranges, e.g. 192.168.8.0/24, 10.20.0.0/30 "
     "(blank = the /24 of every IPv4 address of this host; at most 1024 hosts per scan)"),
    ("scan_ports", "text", "scan ports",
     "ports tried on every host (blank = 8080, 8000, 11434, 8188, 1234, 5000)"),
]
_SRV_RESTART = [
    ("__grp", "", "AI-Hub", ""),
    ("port", "int", "port", "set by launch cmd (uvicorn --port / systemd)"),
    ("__grp", "", "Stats (call log)", ""),
    ("stats_enabled", "bool", "enabled", "record calls (dashboard in Statistics tab)"),
    ("stats_db_path", "text", "db path", ""),
    ("stats_retention_days", "int", "retention days", "0 = keep forever"),
    ("stats_body_retention_days", "int", "body retention days",
     "request/response bodies are deleted after this many days, the call row stays "
     "(blank = 14; 0 = keep with the row)"),
    ("__grp", "", "Jobs (image/video generation)", ""),
    ("jobs_enabled", "bool", "enabled", "auto-on when image models exist"),
    ("jobs_db_path", "text", "db path", ""),
    ("jobs_blob_dir", "text", "blob dir", ""),
    ("jobs_default_ttl_s", "int", "default TTL", "hours — how long a generation job + its images are kept before deletion"),
    ("jobs_prune_interval_s", "int", "prune interval", "minutes — how often expired jobs are purged"),
    ("jobs_history_days", "int", "history days",
     "metadata of finished jobs (prompt, parameters, hashes, thumbnail) is kept this many "
     "days — independent of the TTL above (blank = 365; 0 = keep forever)"),
]
_SRV_RESTART_KEYS = [k for k, kind, *_ in _SRV_RESTART if kind]
# These settings are stored (and used) in SECONDS but shown/edited in a friendlier unit.
_SRV_UNITS = {"jobs_default_ttl_s": 3600, "jobs_prune_interval_s": 60}


def _srv_disp(k, v):
    """Seconds-stored setting → its display unit (TTL→hours, prune→minutes)."""
    if k in _SRV_UNITS and isinstance(v, (int, float)) and v not in ("", None):
        q = v / _SRV_UNITS[k]
        return int(q) if q == int(q) else round(q, 2)
    return v


def _srv_runtime_row(k: str, kind: str, lbl: str, note: str, value) -> str:
    """One Server-tab runtime row. Numeric kinds render a number input; `text` a text
    input — a CIDR or port LIST in a number input cannot be submitted at all."""
    typ = "text" if kind == "text" else "number"
    # A list (scan cidrs/ports) gets the column's full width — capped like a number
    # field it cut "8080, 8000, 11434, 8188, 1234, 5000" off mid-list.
    # a decimal setting needs step="any": with the implicit step 1 the browser refuses
    # "2.5" and blocks the whole form's Save
    return _field(lbl, _inp(k, "" if value in (None, "") else value, typ=typ,
                            step=("any" if kind == "float" else "")),
                  wide=(kind == "text"), hint=_esc(note))


# Lowest accepted value per whole-number setting (blank = the default, always allowed):
# a 0 s health interval spins the discovery loop, port 0 is no port. Everything else ≥ 0.
_SRV_MIN = {"port": 1, "health_check_interval": 1}
_SRV_BOOLS = ("log_per_call", "model_prefix", "show_user_keys")


def _srv_state(request: Request) -> dict:
    """What every Server sub-tab needs: the effective settings and whether a restart is
    pending (a configured restart-only value differs from what is running)."""
    si = _server_info()
    eff, rt = si.get("effective", {}), si.get("runtime", {})
    running_port = request.url.port      # the port THIS request hit = the gateway port

    def rdiff(key):                      # configured value differs from what's running
        return key in rt and str(eff.get(key)) != str(rt.get(key))
    port_diff = bool(running_port and str(eff.get("port")) != str(running_port))
    any_restart = port_diff or any(rdiff(k) for k in _SRV_RESTART_KEYS if k != "port")
    return {"eff": eff, "rdiff": rdiff, "port_diff": port_diff,
            "any_restart": any_restart, "running_port": running_port}


def _srv_mark(cond) -> str:
    return (" " + _badge("↻ restart", "warn")) if cond else ""


def _srv_runtime_form(st: dict, typed: Optional[dict] = None, errs=()) -> str:
    """Runtime settings (applied on Save). `typed` = the refused form as sent — every
    row shows what was typed, not the stored value."""
    eff = st["eff"]
    val = (lambda k: typed.get(k, "")) if typed is not None else eff.get
    flag = ((lambda k: bool(typed.get(k))) if typed is not None else
            (lambda k: _show_user_keys() if k == "show_user_keys" else bool(eff.get(k))))
    rows = (
        "".join(_srv_runtime_row(k, kind, lbl, n, val(k)) for k, kind, lbl, n in _SRV_RUNTIME)
        + _field("flags",
                 _checkbox("log_per_call", flag("log_per_call"), "log_per_call",
                           "one log line per forwarded request")
                 + _checkbox("model_prefix", flag("model_prefix"), "model_prefix",
                             "list models as backend/model in /v1/models")
                 + _checkbox("show_user_keys", flag("show_user_keys"), "show_user_keys",
                             "let an existing user's API key be copied again in the user "
                             "editor (off: only a key generated right there is shown)")))
    return ('<form action="/ui/server/save" method="post" data-guard>'
            '<input type="hidden" name="_form" value="runtime">'
            f'<div class="formbar"><h2>Runtime settings</h2>{_btn("Save", submit=True)}</div>'
            + "".join(_form_err(e) for e in errs)
            + "<p class='hint'>Applied immediately on Save (no restart).</p>" + rows + "</form>")


def _srv_restart_form(st: dict, typed: Optional[dict] = None, errs=()) -> str:
    """Restart-required settings, each with its ↻ badge while configured ≠ running."""
    eff, rdiff, port_diff = st["eff"], st["rdiff"], st["port_diff"]
    rows = ""
    for k, kind, lbl, n in _SRV_RESTART:
        if kind == "":                                   # subsection header
            rows += f'<div class="grouphdr">{_esc(lbl)}</div>'
        elif kind == "bool":
            on = bool(typed.get(k)) if typed is not None else bool(eff.get(k))
            rows += _field(lbl, _checkbox(k, on, "enabled", n) + _srv_mark(rdiff(k)))
        else:
            d = port_diff if k == "port" else rdiff(k)
            v = typed.get(k, "") if typed is not None else _srv_disp(k, eff.get(k, ""))
            # a unit field (TTL in hours, prune in minutes) may hold a decimal there
            rows += _field(lbl, _inp(k, v, typ=("number" if kind == "int" else "text"),
                                     step=("any" if k in _SRV_UNITS else ""))
                           + _srv_mark(d), hint=_esc(n))
    return ('<form action="/ui/server/save" method="post" data-guard>'
            '<input type="hidden" name="_form" value="restart">'
            f'<div class="formbar"><h2>Restart-required{_srv_mark(st["any_restart"])}</h2>'
            f'{_btn("Save", submit=True)}</div>'
            + "".join(_form_err(e) for e in errs)
            + f"<p class='hint'>AI-Hub is listening on port <b>{_esc(st['running_port'] or '?')}"
            "</b>. These take effect on the next restart.</p>" + rows + "</form>")


def _srv_key_row(dk: str, action: str, label: str, is_set: bool, name: str, unset_ph: str,
                 hint: str, hidden: str = "", clear: str = "", err: str = "") -> str:
    """One API-Keys row = its OWN form (a Save never touches another key): a set / not
    set badge, a password input that is NEVER pre-filled (blank keeps the stored value),
    an optional clear box, the hint (raw HTML — callers escape their text)."""
    badge = _badge("set", "ok") if is_set else _badge("not set", "warn")
    # an id per row: two rows post the same field name (`api_key`), and the derived
    # `fld-<name>` would give the page two equal ids (each label then names the first)
    inp = _inp(name, "", typ="password",
               placeholder=("•••• set — blank keeps it" if is_set else unset_ph),
               id=f"{dk}-input")
    ctrl = (badge + " " + inp
            + (_checkbox(clear, False, "clear", "remove the stored value on Save")
               if clear else ""))
    return (f'<form method="post" action="{action}" data-k="{dk}" data-guard>{hidden}'
            + _form_err(err) + _field(label, ctrl, hint=hint)
            + f'<div class="tacts">{_btn("Save", submit=True, sm=True)}</div></form>')


def _srv_keys_body(st: dict, key_errs: Optional[dict] = None,
                   notice: Optional[str] = None) -> str:
    """Every secret the SERVER holds, one row each: the master API key, one API token per
    provider in `hostapi.PROVIDERS`, the RunPod keys and the Hugging Face token. `key_errs` = {row: why a
    Save was refused} (never the value); `notice` = a refusal no row owns."""
    key_errs = key_errs or {}
    rows = _srv_key_row(
        "srvkey-master", "/ui/server/api-key", "Master API key (client auth)",
        bool(st["eff"].get("api_key_set")), "api_key", "unset — clients need no key",
        "Clients send it as <code>Authorization: Bearer</code> or <code>x-api-key</code>; a "
        "set key also locks this console. Stored encrypted. Saving a new one ends every "
        "console session opened with the old key.", err=key_errs.get("master", ""))
    try:
        ptok = _provider_tokens() or {}
    except Exception as e:                              # noqa: BLE001 — a row, not the tab
        logger.warning(f"ui: provider tokens unreadable: {type(e).__name__}")
        ptok = {}
    for kind in hostapi.PROVIDERS:
        name = _provider_name(kind)
        rows += _srv_key_row(
            f"srvkey-provider-{_esc(kind)}", "/ui/server/provider-token", f"{name} API token",
            bool(ptok.get(kind)), "api_key", f"the {name} API token",
            f"Create it once in the {_esc(name)} console (shown only once there); every "
            f"{_esc(name)} managed host uses it.",
            hidden=f'<input type="hidden" name="provider" value="{_esc(kind)}">',
            clear="api_key_clear", err=key_errs.get(f"provider-{kind}", ""))
    rows += _srv_key_row(
        "srvkey-provider-runpod", "/ui/server/provider-token", "RunPod API key",
        bool(ptok.get("runpod")), "api_key", "RunPod account API key",
        "Used for network volumes and RunPod backends with a blank API key.",
        hidden='<input type="hidden" name="provider" value="runpod">',
        clear="api_key_clear", err=key_errs.get("provider-runpod", ""))
    rows += ('<form method="post" action="/ui/server/provider-token" '
             'data-k="srvkey-provider-runpod_s3" data-guard>'
             '<input type="hidden" name="provider" value="runpod_s3">'
             + _form_err(key_errs.get("provider-runpod_s3", ""))
             + _field("RunPod S3 key", _badge("set", "ok") if ptok.get("runpod_s3") else _badge("not set", "warn"))
             + _field("access key id", _inp("s3_id", "", typ="password", placeholder="user_…"))
             + _field("secret", _inp("s3_secret", "", typ="password", placeholder="rps_…"))
             + _checkbox("api_key_clear", False, "clear", "remove the stored value on Save")
             + f'<div class="tacts">{_btn("Save", submit=True, sm=True)}</div></form>')
    try:
        hf_set = bool(_hf_token_set())
    except Exception as e:                              # noqa: BLE001 — a row, not the tab
        logger.warning(f"ui: HF token state unreadable: {type(e).__name__}")
        hf_set = False
    rows += _srv_key_row(
        "srvkey-hf", "/ui/server/hf-token", "Hugging Face token", hf_set, "hf_token",
        "not set — needed for gated repos",
        "Used by the model sync of managed hosts to download gated Hugging Face files; sent "
        "only to huggingface.co / hf.co.", clear="hf_token_clear", err=key_errs.get("hf", ""))
    return ('<div class="formbar"><h2>API Keys</h2></div>' + _form_err(notice or "")
            + "<p class='hint'>Each key is saved on its own; none is ever shown again — a "
            "blank field keeps the stored one.</p>" + rows
            + '<p class="muted">User API keys are managed in the <a href="/ui/users">Users</a> '
            "tab.</p>")


# ── Server → Models → "Model sources" ─────────────────────────────────────────────
# One row per NEEDED file (main.model_sources_overview): where an instance gets it —
# a public URL (fast, downloaded ON the instance) or only the LAN share (through this
# gateway's uplink). A fill-in worklist: the big LAN-only files first, each with a URL
# input whose Check & save verifies the URL against the share before the catalog gets
# the entry. URLs are TEXT, never links (a catalog URL may carry a query token, and a
# click would hand the operator's browser to whatever it names).
_MSRC_SMALL = 1_000_000                     # LAN-only files below this collapse per dir
# filter values → label, in the order the table sorts them
_MSRC_CATS = (("lan", "LAN only"), ("outdated", "outdated"), ("failed", "URL failed"),
              ("url", "URL ✓"), ("hf", "HF auto"))
_MSRC_ORDER = {"lan": 0, "outdated": 1, "failed": 2, "url": 3, "hf": 3}
_MSRC_PENDING = ("queued", "heading", "hashing")


def _msrc_cat(row: dict, fallback: dict) -> str:
    """The row's display source: a public source whose URL failed on an instance this
    session reads `failed` (the share's copy synced instead) — whatever the catalog says."""
    kind = row.get("kind")
    if kind in ("url", "hf-auto") and row.get("path") in fallback:
        return "failed"
    return {"url": "url", "hf-auto": "hf", "outdated": "outdated"}.get(kind, "lan")


def _msrc_size(n) -> str:
    if not isinstance(n, int) or isinstance(n, bool):
        return "?"
    if n >= 10 ** 9:
        return f"{n / 1e9:.1f} GB"
    if n >= 10 ** 6:
        return f"{n / 1e6:.1f} MB"
    return f"{n / 1e3:.0f} kB" if n >= 10 ** 3 else f"{n} B"


def _msrc_badge(row: dict, cat: str, fallback: dict) -> str:
    if cat == "failed":
        # the record is persisted: it holds until Sync now, a new Check & save or a
        # remove of the entry — not "this session" (final review M-3)
        return _badge("URL failed — LAN", "bad",
                      str(fallback.get(row.get("path")) or ""))
    if cat == "outdated":
        return _badge("outdated — re-check", "warn", str(row.get("reason") or ""))
    if cat == "hf":
        return _badge("HF auto", "ok", "derived from the share's Hugging Face cache path")
    if cat == "url":
        if row.get("verified") == "size":
            return _badge("URL ✓ size only", "ok", "size-verified only: the URL named no "
                          "sha256 — the instance checks the share's sha256 after the download")
        if row.get("provisional"):
            return _badge("URL ✓", "ok", "sha256 is Hugging Face's — the share's own hash "
                          "is still pending")
        return _badge("URL ✓", "ok")
    return _badge("LAN only", "warn", "only the LAN share has it: it streams through "
                  "this gateway's uplink")


def _msrc_parent(path: str) -> str:
    return path.rsplit("/", 1)[0] + "/" if "/" in path else ""


def _msrc_items(rows: list, fallback: dict) -> list:
    """The table in display order: `("row", row, cat)` and `("small", dir, [rows])` — two
    or more LAN-only files under 1 MB in one directory collapse into one line (configs
    and `refs/main` are noise in a fill-in worklist). LAN only (largest first), then
    outdated, failed, public."""
    cats = [(r, _msrc_cat(r, fallback)) for r in rows]
    small: dict = {}
    for r, c in cats:
        n = r.get("size")
        if c == "lan" and isinstance(n, int) and not isinstance(n, bool) and n < _MSRC_SMALL:
            small.setdefault(_msrc_parent(r["path"]), []).append(r)
    small = {d: rs for d, rs in small.items() if len(rs) >= 2}
    gone = {r["path"] for rs in small.values() for r in rs}
    items = [((_MSRC_ORDER[c], -(r.get("size") or 0), r["path"]), ("row", r, c))
             for r, c in cats if r["path"] not in gone]
    items += [((0, -sum(r.get("size") or 0 for r in rs), d), ("small", d, rs))
              for d, rs in small.items()]
    return [it for _k, it in sorted(items, key=lambda x: x[0])]


def _msrc_summary(rows: list, fallback: dict) -> str:
    """"N files · X GB public (HF auto Y GB · URL Z GB) · W GB LAN only · V GB
    outdated" — a failed URL synced the share's copy, so it counts as LAN only."""
    tot = {c: 0 for c, _l in _MSRC_CATS}
    for r in rows:
        n = r.get("size")
        tot[_msrc_cat(r, fallback)] += n if isinstance(n, int) and not isinstance(n, bool) else 0
    g = lambda n: f"{n / 1e9:.1f}"          # noqa: E731
    out = (f"{len(rows)} file{'s' if len(rows) != 1 else ''} · "
           f"{g(tot['url'] + tot['hf'])} GB public (HF auto {g(tot['hf'])} GB · URL "
           f"{g(tot['url'])} GB) · {g(tot['lan'] + tot['failed'])} GB LAN only · "
           f"{g(tot['outdated'])} GB outdated")
    if tot["failed"]:
        out += (f" (LAN only includes {g(tot['failed'])} GB whose URL failed — given up "
                "until Sync now or a new Check & save)")
    return out


def _msrc_chip(st) -> str:
    """One Check & save's state, for its row / directory form."""
    if not isinstance(st, dict):
        return ""
    state = str(st.get("state") or "")
    if state in _MSRC_PENDING:
        prog = f" {st['progress']}" if st.get("progress") else ""
        return _badge(f"checking: {state}{prog}"[:120], "warn")
    if state == "done":
        return _badge("checked ✓", "ok", str(st.get("note") or ""))
    if state == "refused":
        return (_badge("refused", "bad") + f' <span class="msrc-note">'
                f"{_esc(str(st.get('reason') or '')[:300])}</span>")
    return ""


def _msrc_check_form(path: str, url: str = "") -> str:
    """URL input + Check & save for one share file (POST; the answer lands on ?sub=models)."""
    return ('<form method="post" action="/ui/hosts/managed/source-check" class="msrc-act">'
            f'<input type="hidden" name="path" value="{_esc(path)}">'
            f'<input type="text" name="url" value="{_esc(url)}" placeholder="https://…" '
            f'aria-label="public URL of {_esc(path)}">'
            + _btn("Check & save", submit=True, sm=True,
                   title="HEAD the URL and compare it with the share's file before saving")
            + "</form>")


def _msrc_dir_form(d: str, repo: str, n: int, chip: str) -> str:
    """"Repo for this directory": one Hugging Face repo for every file under `d` (a dir
    entry, every file checked by size). The directory is editable — the repo's root may
    sit higher than the folder these files are in."""
    return ('<form method="post" action="/ui/hosts/managed/source-check-dir" class="msrc-act">'
            f'<input type="text" name="dir" value="{_esc(d)}" aria-label="share directory">'
            f'<input type="text" name="repo" value="{_esc(repo)}" placeholder="org/name" '
            f'aria-label="Hugging Face repo for {_esc(d)}">'
            + _btn("Check & save directory", submit=True, sm=True,
                   title=f"every file under the directory ({n} LAN-only here) checked "
                         "against the repo at its current commit")
            + f"</form>{chip}")


def _msrc_remove(row: dict) -> str:
    key = str(row.get("entry_key") or "")
    if not key:
        return ""
    what = (f"the directory source {key} (every file under it then syncs from the LAN "
            "share again)" if key.endswith("/") else
            f"the public URL of {key} (it then syncs from the LAN share again)")
    return _btn("remove", f"/ui/hosts/managed/source-remove?key={_q(key)}", "secondary",
                sm=True, confirm=f"Remove {what}?", title="Remove this catalog source")


def _msrc_aliases(pairs) -> str:
    out = []
    for p in pairs if isinstance(pairs, list) else []:
        if not (isinstance(p, (list, tuple)) and len(p) == 2):
            continue
        a, why = str(p[0]), str(p[1] or "")
        out.append(f'<span class="bad" title="{_esc(why)}">{_esc(a)} (blocked)</span>'
                   if why else _esc(a))
    return ", ".join(out) or "—"


def _msrc_notes(row: dict, cat: str) -> str:
    notes = []
    if cat == "outdated" and row.get("reason"):
        notes.append(str(row["reason"]))
    if row.get("outdated_entry"):
        notes.append(f"a catalog entry for it is outdated: {row['outdated_entry']}")
    if row.get("dir_entry"):
        notes.append(f"not in the checked directory {row['dir_entry']} (added after its "
                     "check) — re-check the directory")
    if not row.get("in_share"):
        notes.append("not on the LAN share")
    return "".join(f'<div class="msrc-note">{_esc(n)}</div>' for n in notes)


def _model_sources_block(ov, show) -> str:
    """The "Model sources" section (spec "The overview"). `ov` = main's overview (None =
    not bound, `{"error"}` = it failed), `show` = the filter's categories (None = all).
    Live (`data-live`, set by the caller) only while a check or a share hash runs;
    nothing here needs a <script>: the filter is a GET form, every action a POST form."""
    k = "msrc"
    head = f'<div class="item-title" data-k="{k}-head"><b>Model sources</b>'
    if not isinstance(ov, dict) or ov.get("error"):
        why = f": {ov['error']}" if isinstance(ov, dict) else ""
        return (f'<div class="tcard msrc" data-k="{k}">{head}</div>'
                f'<p class="hint" data-k="{k}-na">The overview is not available{_esc(why)} '
                "— see the gateway log.</p></div>")
    rows = [r for r in (ov.get("rows") or []) if isinstance(r, dict) and r.get("path")]
    fb = ov.get("fallback") if isinstance(ov.get("fallback"), dict) else {}
    checks = ov.get("checks") if isinstance(ov.get("checks"), dict) else {}
    if ov.get("pending"):
        head += " " + _badge("checking …", "warn", "a Check & save or a share hash runs — "
                             "this section follows it")
    out = [head + "</div>",
           f'<p class="hint" data-k="{k}-intro">Where an instance gets each model file its '
           "aliases need: a <b>public URL</b> (downloaded on the instance itself, fast) or "
           "only the <b>LAN share</b> (streamed through this gateway's uplink). Hugging Face "
           "cache files are public by themselves; for a big LAN-only file enter its URL — "
           "<i>Check &amp; save</i> compares it with the share's file before the catalog "
           "gets the entry.</p>"]
    if not ov.get("listed"):
        prob = str(ov.get("problem") or "")
        why = f" ({prob})" if prob and prob != "not listed yet" else ""
        out.append(f'<p class="hint" data-k="{k}-unlisted">The share is not listed yet'
                   f"{_esc(why)} — press <i>List now</i> in the LAN model source above (it "
                   "needs only the share host); until then only catalog URLs show here.</p>")
    out.append(f'<div class="tfacts" data-k="{k}-sum">{_esc(_msrc_summary(rows, fb))}</div>')
    hq = [str(x) for x in (ov.get("hashing") or [])]
    if hq:
        more = f" · {len(hq) - 1} more waiting" if len(hq) > 1 else ""
        out.append(f'<div class="tfacts" data-k="{k}-hashing">share hashes: hashing '
                   f"<code>{_esc(hq[0])}</code>{more}</div>")
    if checks:
        lis = ""
        recent = sorted(checks.items(), key=lambda kv: -float((kv[1] or {}).get("at") or 0)
                        if isinstance(kv[1], dict) else 0)[:20]
        for key, st in recent:
            if not isinstance(st, dict):
                continue
            src = (st.get("url") if st.get("kind") == "file"
                   else f"{st.get('repo') or ''}@{st.get('commit') or st.get('rev') or ''}")
            detail = ""
            for sub, label in (("left_out", "left out"), ("outdated", "outdated")):
                m = st.get(sub) if isinstance(st.get(sub), dict) else {}
                detail += "".join(f'<div class="msrc-note">{label}: <code>{_esc(r)}</code> — '
                                  f"{_esc(w)}</div>" for r, w in list(m.items())[:10])
                if len(m) > 10:
                    detail += f'<div class="msrc-note">… {len(m) - 10} more {label}</div>'
            note = str(st.get("note") or "") if st.get("state") == "done" else ""
            lis += (f'<li data-k="{k}-chk-{_esc(key)}"><code>{_esc(key)}</code> ← '
                    f'<code class="msrc-url">{_esc(src or "")}</code> {_msrc_chip(st)}'
                    + (f' <span class="msrc-note">{_esc(note)}</span>' if note else "")
                    + f"{detail}</li>")
        out.append(f'<details data-k="{k}-checks"><summary>Checks this session '
                   f"({len(checks)})</summary><ul>{lis}</ul></details>")
    shown = set(show) if show else {c for c, _l in _MSRC_CATS}
    counts = {c: 0 for c, _l in _MSRC_CATS}
    for r in rows:
        counts[_msrc_cat(r, fb)] += 1
    boxes = "".join(
        f'<label class="ckbox"><input type="checkbox" name="src" value="{c}"'
        f'{" checked" if c in shown else ""}> {_esc(label)} ({counts[c]})</label>'
        for c, label in _MSRC_CATS)
    out.append('<form method="get" action="/ui/server" class="msrc-act" '
               f'data-k="{k}-filter"><input type="hidden" name="sub" value="models">'
               f"{boxes}{_btn('Filter', kind='secondary', submit=True, sm=True)}"
               '<span class="msrc-note">none ticked = all</span></form>')
    # "repo for this directory": a models/… folder with several LAN-only files (or one
    # whose directory source predates a file) gets ONE directory form, on its first row
    lan_by_dir: dict = {}
    for r in rows:
        if _msrc_cat(r, fb) == "lan" and r["path"].startswith("models/"):
            lan_by_dir.setdefault(_msrc_parent(r["path"]), []).append(r)
    dir_forms = {}
    for d, rs in lan_by_dir.items():
        entry = next((r for r in rs if r.get("dir_entry")), None)
        if len(rs) >= 2 or entry is not None:
            dd = entry["dir_entry"] if entry else d
            dir_forms[d] = _msrc_dir_form(dd, (entry or {}).get("dir_repo") or "", len(rs),
                                          _msrc_chip(checks.get(dd)))
    trs = ""
    for it in _msrc_items(rows, fb):
        if it[0] == "small":
            _t, d, rs = it
            if "lan" not in shown:
                continue
            total = sum(r.get("size") or 0 for r in rs)
            names = "".join(f"<div><code>{_esc(r['path'])}</code></div>" for r in rs)
            als = sorted({a for r in rs for a, _w in (r.get("aliases") or [])})
            trs += (f'<tr data-k="{k}-s-{_esc(d)}"><td><details><summary>{len(rs)} small '
                    f"files, {_esc(_msrc_size(total))} — LAN · <code>{_esc(d)}</code>"
                    f"</summary>{names}</details></td>"
                    f'<td data-sv="{total}">{_esc(_msrc_size(total))}</td>'
                    f"<td>{_badge('LAN only', 'warn')}</td><td>{_esc(', '.join(als)) or '—'}"
                    f"</td><td>—</td><td>{dir_forms.pop(d, '')}</td></tr>")
            continue
        _t, r, cat = it
        if cat not in shown:
            continue
        path = r["path"]
        act = ""
        if cat in ("lan", "outdated", "failed"):
            act += _msrc_check_form(path, (r.get("url") or "") if cat == "outdated" else "")
            act += _msrc_chip(checks.get(path))
        if cat in ("url", "outdated", "failed"):
            # a failed explicit mirror may be dropped here too (an HF-auto row has no
            # entry_key: nothing stored, nothing to remove)
            act += _msrc_remove(r)
        if cat == "lan":
            act += dir_forms.pop(_msrc_parent(path), "")
        url = str(r.get("url") or "")
        url_html = f'<code class="msrc-url">{_esc(url)}</code>' if url else "—"
        trs += (f'<tr data-k="{k}-f-{_esc(path)}"><td><code>{_esc(path)}</code>'
                f"{_msrc_notes(r, cat)}</td>"
                f'<td data-sv="{r.get("size") or 0}">{_esc(_msrc_size(r.get("size")))}</td>'
                f"<td>{_msrc_badge(r, cat, fb)}</td><td>{_msrc_aliases(r.get('aliases'))}</td>"
                f"<td>{url_html}</td>"
                f"<td>{act}</td></tr>")
    if rows:
        out.append(f'<table data-k="{k}-files"><tr><th>file</th><th>size</th><th>source</th>'
                   "<th>aliases</th><th>URL</th><th></th></tr>"
                   + (trs or '<tr><td colspan="6" class="muted">nothing matches the filter'
                      "</td></tr>") + "</table>")
    elif ov.get("listed"):
        out.append(f'<p class="muted" data-k="{k}-none">No ComfyUI alias needs a model file '
                   "from the share.</p>")
    return f'<div class="tcard msrc" data-k="{k}">{"".join(out)}</div>'


def _srv_models_body(catalog_refused: Optional[tuple] = None,
                     modelsrc_refused: Optional[tuple] = None, sources=None,
                     show=None) -> str:
    """Server → Models: what the model sync of EVERY managed host reads — the one LAN
    model source (`_modelsrc_block`), the model-sync catalog (`_catalog_editor`) and the
    "Model sources" overview below them (`sources`, `show` = its filter). Static unless
    a Check & save or a share hash runs (`_server_view` makes it live then): each action
    redirects back here with its answer as the banner."""
    return ('<div class="formbar"><h2>Models</h2></div>'
            "<p class='hint'>For the model sync of every managed host: model files only "
            "the LAN share has come from the <b>LAN model source</b>; the <b>catalog</b> "
            "names what no workflow does. Per-host sync state is on each host's card in "
            "<a href='/ui/backends'>Backends</a>.</p>"
            + _modelsrc_block(modelsrc_refused) + _catalog_editor(catalog_refused)
            + _model_sources_block(sources, show))


async def _models_overview():
    """main.model_sources_overview() (built off the loop, memoised there); None when
    not bound, `{"error"}` when it failed — the tab never goes down with it."""
    if _model_sources is None:
        return None
    try:
        return await _model_sources()
    except Exception as e:                              # noqa: BLE001 — a section, not the tab
        logger.warning(f"ui: model sources overview failed: {type(e).__name__}: {e}")
        return {"error": type(e).__name__}


async def _models_view(request: Request, status: int = 200, **kw) -> HTMLResponse:
    """Server → Models with its overview (the GET, and every refusal re-rendered there)."""
    return _server_view(request, "models", status=status, sources=await _models_overview(),
                        **kw)


def _msrc_show(qp):
    """The filter's ticked categories (`?src=lan&src=url…`); None = no filter (all)."""
    vals = qp.getlist("src") if hasattr(qp, "getlist") else [qp.get("src")]
    known = {c for c, _l in _MSRC_CATS}
    got = [v for v in vals if v in known]
    return got or None


def _server_view(request: Request, sub: str = "", status: int = 200,
                 typed: Optional[dict] = None, errs=(), key_errs: Optional[dict] = None,
                 notice: Optional[str] = None, catalog_refused: Optional[tuple] = None,
                 modelsrc_refused: Optional[tuple] = None, sources=None) -> HTMLResponse:
    """The Server tab: Runtime | Restart | API Keys | Models (`SUBTABS["server"]`, first
    = default). A refused Save re-renders its own sub-tab with `typed`/`errs`
    (runtime/restart), `key_errs`/`notice` (keys) or `catalog_refused`/`modelsrc_refused`
    (models: the text / host as typed and the reasons) and answers `status` 400."""
    subs = [k for k, _ in SUBTABS["server"]]
    sub = sub if sub in subs else subs[0]
    qp = request.query_params
    st = _srv_state(request)
    saved, msg = qp.get("saved"), qp.get("msg")
    banner = ""
    if status == 200 and saved == "1" and sub == "runtime":
        banner = "<p class='ok-banner'>✓ Saved — runtime settings applied live.</p>"
    elif status == 200 and saved == "restart" and sub == "restart":
        banner = "<p class='ok-banner'>✓ Saved — port/stats/jobs changes need a <b>restart</b> to apply.</p>"
    elif status == 200 and msg and sub == "models":
        # a LAN-source/catalog action's answer may be a refusal ("host key not fetched:
        # …", "not listed: …") — neutral, as it was on the Backends tab, never the ✓ style
        banner = (f"<p class='hint' role='status' data-k='server-msg'>"
                  f"<b>{_esc(msg[:600])}</b></p>")
    elif status == 200 and msg:
        banner = (f"<p class='ok-banner' role='status' data-k='server-msg'>"
                  f"{_esc(msg[:600])}</p>")
    if st["any_restart"] and sub != "restart":
        # a state, not an error: the warn badge, never the red refusal style
        banner += ("<p class='hint' role='status' data-k='server-restart'>"
                   + _badge("↻ restart", "warn") + " A restart is pending — "
                   "<a href='/ui/server?sub=restart'>Restart</a> shows what changed.</p>")
    info = ("<h2>Server</h2><p class='hint'>These override <code>config.yaml</code> and are stored in "
            "the gateway (API key encrypted at rest), so config.yaml only needs backends, aliases and "
            "the launch port.</p>")
    if sub == "runtime":
        content = _srv_runtime_form(st, typed, errs)
    elif sub == "restart":
        content = _srv_restart_form(st, typed, errs)
    elif sub == "models":
        content = _srv_models_body(catalog_refused, modelsrc_refused, sources,
                                   _msrc_show(qp))
    else:
        content = _srv_keys_body(st, key_errs, notice)
    # intro/banner live inside the column (not as a sibling before .cols) so the sticky
    # Save bar stays visible — see the Users design-convention note.
    body = f'<div class="cols"><div class="col">{info}{banner}{content}</div></div>'
    marks = {"restart": _srv_mark(True)} if st["any_restart"] else None
    # Models is live only while a Check & save or a share hash runs (the overview then
    # changes by itself), and never on a refusal: its URL is the POST action, which the
    # poller's GET cannot fetch
    live = (3 if sub == "models" and status == 200 and isinstance(sources, dict)
            and sources.get("pending") else None)
    return HTMLResponse(_page("Server", body, "server", refresh=live,
                              subnav=_subnav("server", sub, marks)),
                        status_code=status)


async def server_page(request: Request):
    sub = request.query_params.get("sub") or ""
    if sub == "models":
        return await _models_view(request)
    return _server_view(request, sub)


async def server_save(request: Request):
    """Save the Runtime or the Restart form (`_form`). Numbers go through
    `_int_field`/`_float_field`: blank is the ONE unset ("" stored = the default), and
    "1.5" in a whole-number field, "abc" or "-1" is a 400 with the form as typed and the
    reason — nothing stored (it used to turn silently into "unset"). A unit field (TTL in
    hours, prune in minutes) takes decimals in its unit and is stored in seconds."""
    f = await _form(request)
    which = f.get("_form", "")
    if which not in ("runtime", "restart"):
        # read as the Restart form, every field blank, this CLEARED every restart-only
        # override — a scripted or half-sent POST must not wipe the settings
        logger.warning("ui: server settings not saved — no valid _form")
        return _server_view(request, "runtime", status=400,
                            errs=["not saved: the request names no settings form "
                                  "(runtime or restart)"])
    spec = _SRV_RUNTIME if which == "runtime" else _SRV_RESTART
    vals, errs, grp = {}, [], ""
    for k, kind, lbl, *_ in spec:
        if not kind:
            grp = lbl                                     # subsection: names the error
            continue
        name = f"{grp} · {lbl}" if grp else lbl
        raw = (f.get(k, "") or "").strip()
        err = ""
        if kind == "bool":
            vals[k] = bool(f.get(k))
        elif kind == "int" and k in _SRV_UNITS:
            v, err = _float_field(raw, name, "the default")
            vals[k] = "" if v is None else int(round(v * _SRV_UNITS[k]))
        elif kind == "int":
            v, err = _int_field(raw, name, "the default", _SRV_MIN.get(k, 0))
            vals[k] = "" if v is None else v
        elif kind == "float":
            v, err = _float_field(raw, name, "the default")
            vals[k] = "" if v is None else v
        else:
            vals[k] = raw
        if err:
            errs.append(err)
    if which == "runtime":
        for b in _SRV_BOOLS:
            vals[b] = bool(f.get(b))
    if errs:
        logger.warning(f"ui: server settings not saved ({which}): {'; '.join(errs)[:300]}")
        return _server_view(request, which, status=400, typed=dict(f), errs=errs)
    store.set_settings(vals)
    _apply_server_settings()
    logger.info(f"ui: server settings saved ({which}: {', '.join(vals)})")
    return RedirectResponse(f"/ui/server?sub={which}&saved={'1' if which == 'runtime' else 'restart'}",
                            status_code=303)


_MASTER_KEY_MAX = 1024


def _keys_msg(msg: str) -> RedirectResponse:
    return RedirectResponse("/ui/server?sub=keys&msg=" + _q(msg[:600]), status_code=303)


async def server_api_key(request: Request):
    """Save the master API key (client auth; setting `api_key`, encrypted at rest). Blank
    keeps it — there is no clear here, as before. Applied live by
    `_apply_server_settings`; the /ui sessions carry `main.admin_session_tag`, so every
    session opened with the old key ends with this Save."""
    f = await _form(request)
    ak = (f.get("api_key") or "").strip()
    if not ak:
        return _keys_msg("master API key unchanged (blank keeps it)")
    # a key with a space or a control character can never match an Authorization
    # header, and this Save also ends the console session — clients AND the console
    # would be locked out. Fixed text: the value is never echoed.
    if len(ak) > _MASTER_KEY_MAX or any(not ch.isprintable() or ch.isspace() for ch in ak):
        return _server_view(request, "keys", status=400, key_errs={"master": (
            "the master API key may hold only printable characters without spaces "
            f"(at most {_MASTER_KEY_MAX}) — not saved")})
    store.set_settings({"api_key": ak})
    _apply_server_settings()
    logger.info("ui: master API key saved (encrypted)")
    return _keys_msg("master API key saved (encrypted) — console sessions opened with the "
                     "old key have ended")


async def server_provider_token(request: Request):
    """Save a provider's API token (one per provider, every host of it uses it): a typed
    value replaces it, blank keeps it, the box removes it. Unknown provider or a refused
    value → 400 with the API Keys tab and the reason — never the value. Main re-syncs
    the controllers (`main.save_provider_token`, which also refuses a clear while a host
    of that provider is not idle-off)."""
    f = await _form(request)
    kind = (f.get("provider") or "").strip()
    tok = (f.get("api_key") or "").strip()
    if kind == "runpod_s3":
        sid, secret = (f.get("s3_id") or "").strip(), (f.get("s3_secret") or "").strip()
        tok = f"{sid}:{secret}" if sid or secret else ""
    if kind in ("runpod", "runpod_s3") and f.get("api_key_clear"):
        tok = ""
    if _save_provider_token is None:
        return _keys_msg("provider tokens cannot be saved here")
    if kind not in hostapi.PROVIDERS and kind not in ("runpod", "runpod_s3"):
        return _server_view(request, "keys", status=400,
                            notice=f"unknown provider {kind[:40]!r} — token not saved")
    name = {"runpod": "RunPod", "runpod_s3": "RunPod S3"}.get(kind) or _provider_name(kind)
    if not tok and not f.get("api_key_clear"):
        return _keys_msg(f"{name} API token unchanged (blank keeps it)")
    try:
        err = str(_save_provider_token(kind, tok) or "")
    except Exception as e:                              # noqa: BLE001 — refused, not a 500
        err = f"not saved: {type(e).__name__}"
    if err:
        return _server_view(request, "keys", status=400,
                            key_errs={f"provider-{kind}": f"{name} API token: {err}"})
    msg = f"{name} API token saved (encrypted)" if tok else f"{name} API token removed"
    logger.info(f"ui: {msg}")
    return _keys_msg(msg)


async def server_hf_token(request: Request):
    """Save the HF token (setting `hf_token`, encrypted at rest): a typed value replaces
    it, blank keeps it, the box removes it (the backend-key rule). A refused value is a
    400 with the API Keys tab naming why — never the value."""
    f = await _form(request)
    tok = (f.get("hf_token") or "").strip()
    if _save_hf_token is None:
        return _keys_msg("the HF token cannot be saved here")
    if not tok and not f.get("hf_token_clear"):
        return _keys_msg("HF token unchanged (blank keeps it)")
    try:
        err = str(_save_hf_token(tok) or "")
    except Exception as e:                              # noqa: BLE001 — refused, not a 500
        err = f"HF token not saved: {type(e).__name__}"
    if err:
        return _server_view(request, "keys", status=400, key_errs={"hf": err})
    msg = "HF token saved (encrypted)" if tok else "HF token removed"
    logger.info(f"ui: {msg}")
    return _keys_msg(msg)


# ── Registration ────────────────────────────────────────────────────────────────

def _wf_filename(s: str) -> str:
    """Filesystem-safe name for a workflow download."""
    return re.sub(r"[^A-Za-z0-9._-]+", "_", str(s)).strip("_") or "workflow"


async def mapping_export(request: Request):
    """Download an alias's gateway-owned (Mapping-cleaned) workflow JSON — the
    request-field defaults you cleared in Mapping are already gone from it."""
    alias = _qp(request, "alias")
    cands = store.get(alias) if store.is_active() else None
    wf = cands[0].get("workflow_json") if cands else None
    if not wf:
        raise HTTPException(404, f"no stored workflow for alias '{alias}'")
    body = json.dumps(wf, indent=2, ensure_ascii=False)
    return Response(body, media_type="application/json",
                    headers={"Content-Disposition": f'attachment; filename="{_wf_filename(alias)}.json"'})


async def mapping_export_all(request: Request):
    """Download every generation alias's cleaned workflow as one zip (bundle)."""
    if not store.is_active():
        raise HTTPException(404, "generation store inactive")
    import io
    import zipfile
    buf, n = io.BytesIO(), 0
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for alias in store.list_aliases():
            cands = store.get(alias) or []
            wf = cands[0].get("workflow_json") if cands else None
            if wf:
                z.writestr(f"{_wf_filename(alias)}.json", json.dumps(wf, indent=2, ensure_ascii=False))
                n += 1
    if not n:
        raise HTTPException(404, "no workflows to export")
    return Response(buf.getvalue(), media_type="application/zip",
                    headers={"Content-Disposition": 'attachment; filename="comfyui_workflows.zip"'})


# Where a GET to a POST-only action sends the operator back to, when the parent path
# is not itself a page.
_ACTION_BACK = {"/ui/chat": "/ui/aliases?sub=chat", "/ui/ipalias": "/ui/users",
                "/ui/mapping": "/ui/aliases", "/ui/hosts/managed": "/ui/backends",
                # these stayed under /ui/hosts/managed/, their page is Server → Models
                "/ui/hosts/managed/catalog": "/ui/server?sub=models",
                "/ui/hosts/managed/modelsrc-scan": "/ui/server?sub=models",
                "/ui/hosts/managed/modelsrc-pin": "/ui/server?sub=models",
                "/ui/hosts/managed/modelsrc-list": "/ui/server?sub=models",
                "/ui/hosts/managed/modelsrc-host": "/ui/server?sub=models"}


def _action_back(path: str, get_res: list) -> str:
    if path in _ACTION_BACK:                # an action whose page is not its parent's
        return _ACTION_BACK[path]
    parent = path.rsplit("/", 1)[0]
    if parent in _ACTION_BACK:
        return _ACTION_BACK[parent]
    if any(r.match(parent) for r in get_res):
        return parent
    return "/ui"


def _register_post_only_gets(app) -> None:
    """A GET to a POST-only console action — a typed URL, a bookmark, a script written
    when the actions were still links — answered with Starlette's bare
    `{"detail":"Method Not Allowed"}`: no console, no explanation, no way back. Every
    such path gets a GET twin that renders a 405 CONSOLE page instead (Allow: POST).
    It runs nothing; the action itself stays POST-only. Registered from here, after
    every route exists, so the list derives itself — and outside register(), whose
    literal route table test_ui_post_only reads by AST."""
    def rx(p):
        return re.compile("^" + re.sub(r"\\\{[^}]*\\\}", "[^/]+", re.escape(p)) + "$")
    gets = {r.path for r in app.routes if "GET" in (getattr(r, "methods", None) or ())}
    get_res = [rx(p) for p in gets if p.startswith("/ui")]
    post_only = sorted({r.path for r in app.routes
                        if r.path.startswith("/ui/") and r.path not in gets
                        and "POST" in (getattr(r, "methods", None) or ())})

    async def post_only_get(request: Request):
        path = request.url.path
        back = _action_back(path, get_res)
        body = ("<h2>This is an action, not a page</h2>"
                f"<p><code>{_esc(path)}</code> changes the gateway's state, so it only runs "
                "from its button in the console (a POST) — a typed URL, a bookmark or a "
                "link cannot trigger it, and nothing was changed.</p>"
                f"<p><a class='btn' href='{_esc(back)}'>Back to the console</a></p>")
        return HTMLResponse(_page("Action", body), status_code=405,
                            headers={"Allow": "POST"})

    for p in post_only:
        app.add_api_route(p, post_only_get, methods=["GET"], include_in_schema=False)


def register(app) -> None:
    # Every state-changing route is POST-only — _POST_ACTIONS is the list, and
    # tests/test_ui_post_only.py checks both directions against the handlers' bodies.
    app.middleware("http")(_ui_guard)          # admin-login guard for /ui
    app.add_api_route("/", root_redirect, methods=["GET"], include_in_schema=False)
    app.add_api_route("/ui", ui_root, methods=["GET"], include_in_schema=False)
    app.add_api_route("/ui/login", login_page, methods=["GET"])
    app.add_api_route("/ui/login", login_post, methods=["POST"])
    app.add_api_route("/ui/static/{path:path}", static_asset, methods=["GET"])
    app.add_api_route("/ui/logout", logout, methods=["GET"])
    app.add_api_route("/ui/backends", backends_page, methods=["GET"])
    app.add_api_route("/ui/backends/save", backend_save, methods=["POST"])
    app.add_api_route("/ui/backends/scan", backend_scan, methods=["POST"])
    app.add_api_route("/ui/backends/host-save2", backend_host_save2, methods=["POST"])
    app.add_api_route("/ui/backends/host-new", backend_host_new, methods=["POST"])
    app.add_api_route("/ui/backends/host-delete", backend_host_delete, methods=["POST"])
    app.add_api_route("/ui/backends/facet-add", backend_facet_add, methods=["POST"])
    app.add_api_route("/ui/backends/delete", backend_del, methods=["POST"])
    app.add_api_route("/ui/backends/drain", backend_drain, methods=["POST"])
    app.add_api_route("/ui/backends/undrain", backend_undrain, methods=["POST"])
    app.add_api_route("/ui/backends/restart", backend_restart, methods=["POST"])
    app.add_api_route("/ui/backends/runpod-probe", backend_runpod_probe, methods=["POST"])
    app.add_api_route("/ui/backends/enable", backend_enable, methods=["POST"])
    app.add_api_route("/ui/backends/power", backend_power, methods=["POST"])
    app.add_api_route("/ui/backends/power-key", backend_power_key, methods=["POST"])
    app.add_api_route("/ui/backends/power-scan", backend_power_scan, methods=["POST"])
    app.add_api_route("/ui/backends/power-pin", backend_power_pin, methods=["POST"])
    app.add_api_route("/ui/backends/power-save", backend_power_save, methods=["POST"])
    app.add_api_route("/ui/volumes/save", volume_save, methods=["POST"])
    app.add_api_route("/ui/volumes/sync", volume_sync, methods=["POST"])
    app.add_api_route("/ui/volumes/delete-unknown", volume_delete_unknown, methods=["POST"])
    app.add_api_route("/ui/volumes/delete", volume_delete, methods=["POST"])
    app.add_api_route("/ui/hosts/managed/save", managed_host_save, methods=["POST"])
    app.add_api_route("/ui/hosts/managed/delete", managed_host_delete, methods=["POST"])
    app.add_api_route("/ui/hosts/managed/start", managed_host_start, methods=["POST"])
    app.add_api_route("/ui/hosts/managed/stop", managed_host_stop, methods=["POST"])
    app.add_api_route("/ui/hosts/managed/forget", managed_host_forget, methods=["POST"])
    app.add_api_route("/ui/hosts/managed/restart-service", managed_host_restart_service,
                      methods=["POST"])
    app.add_api_route("/ui/hosts/managed/resetup", managed_host_resetup, methods=["POST"])
    app.add_api_route("/ui/hosts/managed/sync", managed_host_sync, methods=["POST"])
    app.add_api_route("/ui/hosts/managed/delete-unknown", managed_host_delete_unknown,
                      methods=["POST"])
    app.add_api_route("/ui/hosts/managed/modelsrc-scan", hosts_modelsrc_scan, methods=["POST"])
    app.add_api_route("/ui/hosts/managed/modelsrc-pin", hosts_modelsrc_pin, methods=["POST"])
    app.add_api_route("/ui/hosts/managed/modelsrc-list", hosts_modelsrc_list, methods=["POST"])
    app.add_api_route("/ui/hosts/managed/catalog", hosts_catalog_save, methods=["POST"])
    app.add_api_route("/ui/hosts/managed/modelsrc-host", hosts_modelsrc_host, methods=["POST"])
    app.add_api_route("/ui/hosts/managed/source-check", hosts_source_check, methods=["POST"])
    app.add_api_route("/ui/hosts/managed/source-check-dir", hosts_source_check_dir,
                      methods=["POST"])
    app.add_api_route("/ui/hosts/managed/source-remove", hosts_source_remove, methods=["POST"])
    app.add_api_route("/ui/input", input_page, methods=["GET"])
    app.add_api_route("/ui/routing", routing_page, methods=["GET"])
    app.add_api_route("/ui/loras/curate", loras_curate, methods=["POST"])
    app.add_api_route("/ui/loras/refresh", loras_refresh, methods=["POST"])
    app.add_api_route("/ui/loras/refresh-all", loras_refresh_all, methods=["POST"])
    app.add_api_route("/ui/chat/create", chat_create, methods=["POST"])
    app.add_api_route("/ui/chat/save", chat_save, methods=["POST"])
    app.add_api_route("/ui/chat/badd", chat_badd, methods=["POST"])
    app.add_api_route("/ui/chat/bdel", chat_bdel, methods=["POST"])
    app.add_api_route("/ui/chat/delete", chat_del, methods=["POST"])
    app.add_api_route("/ui/chatplay", chatplay_page, methods=["GET"])
    app.add_api_route("/ui/chatplay/send", chatplay_send, methods=["POST"])
    app.add_api_route("/ui/aliases", mapping_page, methods=["GET"])
    app.add_api_route("/ui/mapping", mapping_legacy, methods=["GET"])
    app.add_api_route("/ui/mapping/register", register_post, methods=["POST"])
    app.add_api_route("/ui/mapping/update-workflow", update_workflow, methods=["POST"])
    app.add_api_route("/ui/mapping/workflow-diff", workflow_diff, methods=["POST"])
    app.add_api_route("/ui/mapping/field-add", edit_add, methods=["POST"])
    app.add_api_route("/ui/mapping/field-map", field_map, methods=["POST"])
    app.add_api_route("/ui/mapping/field-clear", field_clear, methods=["POST"])
    app.add_api_route("/ui/mapping/field-del", edit_del, methods=["POST"])
    app.add_api_route("/ui/mapping/cand-add", cand_add, methods=["POST"])
    app.add_api_route("/ui/mapping/cand-del", cand_del, methods=["POST"])
    app.add_api_route("/ui/mapping/bypass-add", bypass_add, methods=["POST"])
    app.add_api_route("/ui/mapping/bypass-del", bypass_del, methods=["POST"])
    app.add_api_route("/ui/mapping/update", update, methods=["POST"])
    app.add_api_route("/ui/mapping/cloud-update", cloud_update, methods=["POST"])
    app.add_api_route("/ui/mapping/export", mapping_export, methods=["GET"])
    app.add_api_route("/ui/mapping/export-all", mapping_export_all, methods=["GET"])
    app.add_api_route("/ui/mapping/copy", copy, methods=["POST"])
    app.add_api_route("/ui/mapping/delete", delete, methods=["POST"])
    app.add_api_route("/ui/reasoning", reasoning_page, methods=["GET"])
    app.add_api_route("/ui/reasoning/save", reasoning_save, methods=["POST"])
    app.add_api_route("/ui/reasoning/test", reasoning_test, methods=["POST"])
    app.add_api_route("/ui/reasoning/toggle", reasoning_toggle, methods=["POST"])
    app.add_api_route("/ui/reasoning/delete", reasoning_del, methods=["POST"])
    app.add_api_route("/ui/playground", playground_page, methods=["GET"])
    app.add_api_route("/ui/playground/voice", voiceplay_send, methods=["POST"])
    app.add_api_route("/ui/playground/voice-audio", voice_audio, methods=["GET"])
    app.add_api_route("/ui/playground/voice-upload", voice_upload, methods=["POST"])
    app.add_api_route("/ui/playground/voice-target", voice_target, methods=["POST"])
    app.add_api_route("/ui/playground/voice-ship", voice_ship, methods=["POST"])
    app.add_api_route("/ui/playground/voice-del", voice_del, methods=["POST"])
    app.add_api_route("/ui/playground/voice-lib/{name}", voice_lib_play, methods=["GET"])
    app.add_api_route("/ui/playground/generate", generate, methods=["POST"])
    app.add_api_route("/ui/playground/result/{job_id}/{n}", result, methods=["GET"])
    app.add_api_route("/ui/playground/kept/{param}", playground_kept, methods=["GET"])
    app.add_api_route("/ui/jobs", jobs_page, methods=["GET"])
    app.add_api_route("/ui/job/{job_id}", job_detail_page, methods=["GET"])
    app.add_api_route("/ui/job/{job_id}/input/{n}", job_input, methods=["GET"])
    app.add_api_route("/ui/job/{job_id}/to-playground", job_to_playground, methods=["GET"])
    app.add_api_route("/ui/playground/continue/{job_id}/{n}", pg_continue, methods=["POST"])
    import mobile                       # late: mobile imports admin (phone view /ui/m)
    mobile.register(app)
    app.add_api_route("/ui/job/{job_id}/cancel", job_cancel, methods=["POST"])
    app.add_api_route("/ui/job/{job_id}/handover", job_handover, methods=["POST"])
    app.add_api_route("/ui/dashboard", dashboard_page, methods=["GET"])
    app.add_api_route("/ui/llmcalls", llmcalls_page, methods=["GET"])
    app.add_api_route("/ui/statistic", statistic_page, methods=["GET"])
    app.add_api_route("/ui/call/{call_id}", call_view, methods=["GET"])
    app.add_api_route("/ui/call/{call_id}/audio", call_audio, methods=["GET"])
    app.add_api_route("/ui/users", users_page, methods=["GET"])
    app.add_api_route("/ui/users/save", users_save, methods=["POST"])
    app.add_api_route("/ui/users/delete", users_del, methods=["POST"])
    app.add_api_route("/ui/ipalias/save", ipalias_save, methods=["POST"])
    app.add_api_route("/ui/ipalias/delete", ipalias_del, methods=["POST"])
    app.add_api_route("/ui/ipalias/save-resolved", ipalias_save_resolved, methods=["POST"])
    app.add_api_route("/ui/server", server_page, methods=["GET"])
    app.add_api_route("/ui/server/save", server_save, methods=["POST"])
    app.add_api_route("/ui/server/api-key", server_api_key, methods=["POST"])
    app.add_api_route("/ui/server/provider-token", server_provider_token, methods=["POST"])
    app.add_api_route("/ui/server/hf-token", server_hf_token, methods=["POST"])
    _register_post_only_gets(app)              # LAST: derives its list from the table above
