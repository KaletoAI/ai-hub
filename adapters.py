"""Backend adapters — the pluggable per-backend protocol layer.

Phase 0 of the multimodal-gateway plan (see docs/archive/multimodal-gateway-plan.md):
introduce the seam *without any behaviour change*. `OpenAIAdapter` is a 1:1 move
of the former module-level `proxy()` (dispatch) and the `/v1/models` discovery
helpers (`extract_models` / `extract_pricing` / …). New protocols (ComfyUI, …)
implement `BackendAdapter` and register in `ADAPTERS`.

Design notes:
- Adapters never import `main` (avoids an import cycle). Everything they need
  from the app — the in-flight counter, stats sink, pricing, log flag — is
  injected via `AdapterContext`, with hot-reloadable values read through
  callables so nothing is cached at construction time.
- The discovery helpers below are pure functions of (payload, backend dict);
  they live here because they are OpenAI-`/v1/models`-payload-specific.
"""
from __future__ import annotations

import asyncio
import base64
import contextlib
import contextvars
import copy
import fnmatch
import gzip
import hashlib
import ipaddress
import json
import logging
import math
import mimetypes
import os
import random
import re
import socket
import struct
import time
import uuid
import zlib
from abc import ABC, abstractmethod
from contextlib import asynccontextmanager
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Optional
from urllib.parse import quote, urljoin, urlsplit

import httpx

import model_kinds
import scheduler
from fastapi import HTTPException, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse

import anthropic_bridge
import arliai
import cloudtask
import meshy
import nanogpt
import tripo
import venice
import wiro
import lulabs
import nodeprofile

logger = logging.getLogger(__name__)

# Outbound timeouts (seconds): discovery is short (health tick must stay snappy),
# chat generous (long completions), ComfyUI uploads sized for LAN image posts.
# The chat budget is a READ budget: a scalar 300 also let a host that swallows SYNs
# hold the failover for five minutes before the next candidate got a chance. Connect
# (incl. the TLS handshake) and waiting for a pooled connection stay short.
_CHAT_TIMEOUT = httpx.Timeout(300.0, connect=10.0, pool=30.0)
# A decision answers in ~0.3 s (OpenRouter p90 0.35 s, measured by Anima-Versa
# 2026-10-18) and its caller gives up after 2-6 s. On a cloud backend 30 s is plenty;
# past that a hung upstream only holds a slot the chat traffic shares. A LAN server
# (llama-swap) loads the model on the first call: measured 2026-10-31, laya 28.8 s and
# openjev-4b over 30 s — so the LAN budget is 90 s, or every cold start is a 503 plus a
# fault row. The load finishes either way; the budget only decides whether it counts.
_DECISION_TIMEOUT = httpx.Timeout(30.0, connect=5.0, pool=10.0)
_DECISION_TIMEOUT_LAN = httpx.Timeout(90.0, connect=5.0, pool=10.0)
_DISCOVERY_TIMEOUT = 5.0
_COMFY_DISCOVERY_TIMEOUT = 8.0
# NanoGPT's direct API host (the one its docs recommend for API keys) answered the six
# catalog GETs in 1–18 s first byte measured 2026-10-13 from prod, and 25–30+ s an hour
# later; the website host was 0.1 s. 5 s put the backend DOWN in ~17 % of all time.
_NANOGPT_DISCOVERY_TIMEOUT = 60.0
# Background discovery cadence by what a poll can learn (seconds). LAN backends keep the
# global `health_check_interval`: their loaded model and ComfyUI's watchdog change by
# the second. A cloud catalog changes when the vendor ships a model; a balance when a
# job runs or the account is topped up — a failed submit reports either itself.
CLOUD_CATALOG_INTERVAL_S = 600.0
CLOUD_BALANCE_INTERVAL_S = 300.0
_UPLOAD_TIMEOUT = 20.0             # floor; the real budget scales with the file (_upload_timeout_for)
_COMFY_STUCK_AFTER_S = 90.0        # default: pending-with-idle-executor this long → stuck
_COMFY_RESTART_WAIT_S = 120.0      # restart(): max wait for the server to come back


def _upload_timeout_for(nbytes: int) -> float:
    """Seconds to allow one ComfyUI `/upload/image` POST of `nbytes`.

    Large mesh uploads use the same endpoint as LAN images. A measured 70 MB
    mesh cannot reliably finish on a flat 20 s budget. Allow a conservative
    1 MiB/s on top of the flat floor."""
    return max(_UPLOAD_TIMEOUT, 20.0 + max(0, nbytes) / (1024 * 1024))


class ComfyExecutorStuck(Exception):
    """ComfyUI answers HTTP but its prompt executor is not draining the queue
    (queue_pending non-empty, queue_running empty, same head across checks)."""


class ComfyPromptInterrupted(RuntimeError):
    """Our prompt was interrupted ON the backend (ComfyUI's `execution_interrupted`) — a
    deliberate stop by someone, not a fault of the backend or the request: main ends the
    job without failing over and books no execution fault for it."""


class CloudNoCredits(ConnectionError):
    """A cloud task account has no credits (balance 0 on discovery; Meshy 402 / Tripo
    403+2010 on submit). A ConnectionError on purpose: _GEN_FAILOVER_ERRORS moves the job
    to the next candidate without touching that tuple; _fault_label names it apart and
    `vendor` says whose account."""

    def __init__(self, msg: str = "", vendor: str = "cloud"):
        super().__init__(msg)
        self.vendor = vendor


class CloudBusy(ConnectionError):
    """The cloud refused the task with 429 (Meshy NoMoreConcurrentTasks /
    RateLimitExceeded): the account's concurrency limit is full — other API keys of the
    same account fill it too, so the gateway's own max_concurrent cannot rule it out.
    Failover-class."""

    def __init__(self, msg: str = "", vendor: str = "cloud"):
        super().__init__(msg)
        self.vendor = vendor


class CloudTaskRetryable(ConnectionError):
    """The vendor failed the task on ITS side and says so in a machine-readable field
    (Meshy `task_error.type` = server_error / timeout / service_unavailable — the docs
    answer each with "retry the request"). Failover-class for the same reason CloudBusy
    is: the fault is the service's, so another attempt is worth making, and the gateway
    already owns that machinery (`self_retries`, then the next candidate). The narrow
    part is what does NOT come here — a permanent `invalid_input` stays a final
    RuntimeError, because a rejected input is rejected on every candidate alike, and a
    task the vendor already BILLED is never re-run whatever it says (CloudTaskAdapter.
    _poll checks the credits): retrying that would buy the same mesh twice."""

    def __init__(self, msg: str = "", vendor: str = "cloud"):
        super().__init__(msg)
        self.vendor = vendor


class CloudArtifactLost(RuntimeError):
    """A cloud task FINISHED (and is billed) but fetching its files kept failing
    (CloudTaskAdapter._download gave up). A RuntimeError on purpose — never failover-class:
    a re-run would pay for the same mesh again. Its own class so the job row can say the
    task is done and its files wait under the task id, instead of the generic
    "may still be running (and billing)" (main._billed_final_msg)."""

    def __init__(self, msg: str = "", vendor: str = "cloud"):
        super().__init__(msg)
        self.vendor = vendor


# ── OpenAI /v1/models discovery helpers (moved verbatim from main.py) ──────────

def _to_float(v) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return 0.0


def normalize_pricing(m: dict) -> Optional[dict[str, float]]:
    """Per-model pricing normalized to USD per **million** tokens, or None.

    Handles the two upstream schemas we see in the wild:
      - Together:   pricing.input / pricing.output  — numbers, already per-million
      - OpenRouter: pricing.prompt / pricing.completion — strings, per *single*
                    token, so multiplied by 1e6 to match the per-million convention
    Local backends (llama-swap / vLLM) carry no pricing → None.

    OpenRouter also prices the prompt cache (`input_cache_read`/`input_cache_write`)
    → `cache_read`/`cache_write`, set only when listed: absent means "billed as
    input", never 0 — a read is often 1/50 of the input price, and pricing it as
    fresh input booked an agent session at 5× its bill (2026-09-23, MiMo).
    Together's `cached_input` likewise sets `cache_read`, already per-million.
    """
    p = m.get("pricing")
    if not isinstance(p, dict):
        return None
    if "input" in p or "output" in p:            # Together-style (per-million)
        out = {"input": _to_float(p.get("input")), "output": _to_float(p.get("output"))}
        if p.get("cached_input") not in (None, ""):
            out["cache_read"] = _to_float(p.get("cached_input"))
        return out
    if "prompt" in p or "completion" in p:        # OpenRouter-style (per-token)
        out = {"input": _to_float(p.get("prompt")) * 1_000_000,
               "output": _to_float(p.get("completion")) * 1_000_000}
        for key, src in (("cache_read", "input_cache_read"), ("cache_write", "input_cache_write")):
            if p.get(src) not in (None, ""):
                out[key] = _to_float(p.get(src)) * 1_000_000
        return out
    return None


def reported_cost(usage) -> Optional[float]:
    """USD the BACKEND says a call cost (OpenRouter: `usage.cost`, on every answer and
    in the stream's usage chunk), or None when it names none. Wins over any price
    list: it already carries discounts, provider routing and price changes the
    listing cached at discovery cannot know. Under BYOK `cost` is only OpenRouter's
    fee — the provider bills the key separately (`cost_details.
    upstream_inference_cost`), so both are added. A 0 is a figure (a free model);
    anything not a finite, non-negative number is no figure at all."""
    def num(v):
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            return None
        return float(v) if math.isfinite(v) and v >= 0 else None
    if not isinstance(usage, dict):
        return None
    cost = num(usage.get("cost"))
    if cost is not None and usage.get("is_byok") is True:
        upstream = num((usage.get("cost_details") or {}).get("upstream_inference_cost"))
        cost += upstream or 0.0
    return cost


def _is_priced(m: dict) -> bool:
    pr = normalize_pricing(m)
    return bool(pr and (pr["input"] or pr["output"]))


def extract_pricing(payload) -> dict[str, dict[str, float]]:
    """Per-model pricing from a /v1/models response, keyed by model id. Values
    are USD per million tokens (see normalize_pricing). Together + OpenRouter
    expose pricing; OpenAI/llama-swap don't → empty dict."""
    data = payload["data"] if isinstance(payload, dict) else payload
    out: dict[str, dict[str, float]] = {}
    for m in data or []:
        if "id" not in m:
            continue
        if _is_priced(m):
            out[m["id"]] = normalize_pricing(m)  # type: ignore[assignment]
    return out


def extract_context(payload) -> dict[str, int]:
    """Per-model context window (tokens) from a /v1/models response, keyed by id —
    the number a client sizes its prompts by. ONE reader for every listing shape:
    OpenRouter / Together `context_length`, vLLM `max_model_len`, llama-server
    `meta.n_ctx` (the SERVING size — `n_ctx_train` is what the weights could do,
    not what this server accepts). Models without a usable number are absent, never
    0: a client treats 0 as "unknown" at best and as "no room" at worst."""
    data = payload["data"] if isinstance(payload, dict) else payload
    out: dict[str, int] = {}
    for m in data or []:
        if not isinstance(m, dict) or "id" not in m:
            continue
        meta = m.get("meta") if isinstance(m.get("meta"), dict) else {}
        for v in (m.get("context_length"), m.get("max_model_len"), meta.get("n_ctx")):
            if isinstance(v, (int, float)) and not isinstance(v, bool) and v > 0:
                out[m["id"]] = int(v)
                break
    return out


def parse_model_context(text) -> list[tuple[str, int]]:
    """The backend's `model_context` rules: one `glob=tokens` per line (blank lines and
    `#` comments skipped). A line that does not parse is DROPPED, not fatal — a typo
    must not take the whole backend's rules with it. Order is kept: the first
    matching rule wins in model_context_for()."""
    rules: list[tuple[str, int]] = []
    for line in str(text or "").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        pat, _, num = line.partition("=")
        pat, num = pat.strip(), num.strip()
        if not pat or not num.isdigit() or int(num) <= 0:
            continue
        rules.append((pat, int(num)))
    return rules


def model_context_for(backend: dict, model: str, learned: dict) -> Optional[int]:
    """Context window for `model` on `backend`: the admin's `model_context` rule
    (first glob match) beats the discovery-learned value — the rule exists for the
    llama-swap model that is not loaded right now and never reported its n_ctx, and
    for the operator who knows better than a listing. None = unknown; the catalog
    then omits `context_length` rather than invent one."""
    for pat, n in parse_model_context(backend.get("model_context")):
        if fnmatch.fnmatchcase(model, pat):
            return n
    v = (learned or {}).get(model)
    return int(v) if isinstance(v, (int, float)) and v > 0 else None


PRICE_FIELDS = ("input", "output", "cache_read", "cache_write")


def parse_model_pricing(text) -> list[tuple[str, dict[str, float]]]:
    """The backend's `model_pricing` rules: one `glob=input/output[/cache_read[/cache_write]]`
    per line, USD per MILLION tokens (blank lines and `#` comments skipped). A line that
    does not parse is DROPPED, not fatal — a typo must not take the backend's other
    rules with it, and must never become a 0 that reads as "free". An omitted cache
    rate stays absent ("billed as input", see normalize_pricing), never 0. Order is
    kept: the first matching rule wins in model_price_for()."""
    rules: list[tuple[str, dict[str, float]]] = []
    for line in str(text or "").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        pat, _, rest = line.partition("=")
        pat, parts = pat.strip(), [p.strip() for p in rest.split("/")]
        if not pat or not 2 <= len(parts) <= 4:
            continue
        try:
            nums = [float(p) for p in parts]
        except ValueError:
            continue
        if not all(math.isfinite(n) and n >= 0 for n in nums):
            continue
        rules.append((pat, dict(zip(PRICE_FIELDS, nums))))
    return rules


def model_price_for(backend: dict, model: str, learned: dict) -> Optional[dict[str, float]]:
    """USD per million tokens for `model` on `backend`, or None = unknown.

    The admin's `model_pricing` rule (first glob match) beats the discovered price list —
    the rule exists for the vendor whose /v1/models names no prices (OpenAI, Anthropic)
    and for the operator who knows better than a listing. An UNPAID backend without
    either is free: local hardware or a flat subscription bills nothing per call. A
    PAID backend without a price is unknown — never shown or published as 0, since a
    client that budgets by it would read "free" for a call that bills."""
    for pat, price in parse_model_pricing(backend.get("model_pricing")):
        if fnmatch.fnmatchcase(model, pat):
            return dict(price)
    p = (learned or {}).get(model)
    if isinstance(p, dict) and ("input" in p or "output" in p):
        rates = {k: float(p[k]) for k in PRICE_FIELDS if isinstance(p.get(k), (int, float))}
        # OpenRouter lists a ROUTER model (openrouter/auto, …/jev-router) at -1: the
        # price is whatever model it routes to. That is "unknown", never a rate — it
        # was published as `"prompt": "-1"` (prod, 2026-11-04).
        return None if any(v < 0 for v in rates.values()) else rates
    if not backend.get("paid"):
        return {"input": 0.0, "output": 0.0}
    return None


def summarize_prices(prices) -> Optional[dict]:
    """One figure for a catalog entry SEVERAL backends may serve (an alias, a bare local
    id): per field the cheapest and the dearest known rate, `[lo, hi]`, plus `unknown` =
    how many candidates have no price. None when there are no candidates at all. A cache
    rate a candidate does not list counts at that candidate's input rate (how it bills)."""
    prices = list(prices)
    if not prices:
        return None
    known = [p for p in prices if p is not None]
    out: dict = {"unknown": len(prices) - len(known)}
    for k in PRICE_FIELDS:
        vals = [p.get(k, p.get("input", 0.0)) if k.startswith("cache") else p.get(k, 0.0)
                for p in known]
        if vals and (not k.startswith("cache") or any(k in p for p in known)):
            out[k] = [min(vals), max(vals)]
    return out


def _per_token(usd_per_million: float) -> str:
    """A per-token USD string the way OpenRouter writes it ("0.00000015", never
    "1.5e-07" — some parsers are naive about exponents)."""
    s = f"{usd_per_million / 1_000_000:.12f}".rstrip("0").rstrip(".")
    return s or "0"


def openrouter_pricing(summary: Optional[dict]) -> Optional[dict[str, str]]:
    """The `/v1/models` `pricing` object in OpenRouter's schema (per-token strings:
    prompt / completion / input_cache_read / input_cache_write) — the shape clients
    already read from OpenRouter's catalog (Oh My Pi, LiteLLM, OpenCode), and the one
    normalize_pricing reads back, so a gateway chained behind this one learns the same
    numbers. From a summarize_prices() summary it publishes the DEAREST rate: the client
    cannot pick the backend. None (omit the field) when any candidate is unknown — a
    lower bound published as the price is the error that costs money."""
    if not summary or summary.get("unknown") or "input" not in summary:
        return None
    out = {"prompt": _per_token(summary["input"][1]),
           "completion": _per_token(summary.get("output", [0.0, 0.0])[1])}
    for key, src in (("input_cache_read", "cache_read"), ("input_cache_write", "cache_write")):
        if src in summary:
            out[key] = _per_token(summary[src][1])
    return out


def parse_model_filter(value) -> list[str]:
    """The backend's `models_allow` / `models_deny` patterns: a comma-separated string
    OR an already-parsed list (config.yaml may write either). Entries are trimmed and
    empty ones dropped, so a trailing comma or a stray space cannot become a pattern
    that matches nothing (or, worse, everything)."""
    items = value if isinstance(value, (list, tuple, set)) else str(value or "").split(",")
    return [s for s in (str(x).strip() for x in items) if s]


def is_lan_url(url) -> bool:
    """A backend URL that points into our own network: a non-global IP (RFC 1918,
    loopback — a managed host's tunnel —, link-local, Tailscale's CGNAT range) or a
    bare / .local / .lan / .internal / .home.arpa name. Everything else is a vendor."""
    host = (urlsplit(str(url or "")).hostname or "").lower()
    if not host:
        return False
    try:
        return not ipaddress.ip_address(host).is_global
    except ValueError:
        return "." not in host or host.endswith((".local", ".lan", ".internal", ".home.arpa"))


def filter_models(models: set[str], backend: dict) -> set[str]:
    """Narrow a discovered model set by the backend's allow/deny globs.

    Allow first: a non-empty `models_allow` keeps only ids matching at least one of
    its patterns. Deny then removes every match of `models_deny`, so deny WINS over
    allow — that ordering is what makes "all of `gpt-*` except `gpt-*-embed`"
    expressible with two lines instead of an enumeration. Both empty/absent = no
    filter, the set comes back unchanged. Matching is `fnmatch.fnmatchcase` (as in
    model_context_for), so an exact id is just a pattern without wildcards, and the
    case of the backend's own ids is respected."""
    allow = parse_model_filter(backend.get("models_allow"))
    deny = parse_model_filter(backend.get("models_deny"))
    if not allow and not deny:
        return models
    out = {m for m in models
           if not allow or any(fnmatch.fnmatchcase(m, p) for p in allow)}
    if deny:
        out = {m for m in out if not any(fnmatch.fnmatchcase(m, p) for p in deny)}
    return out


def add_model_extras(models: set[str], backend: dict) -> set[str]:
    """Add the backend's `models_extra` ids to a discovered set.

    The counterpart of `filter_models`, which can only ever NARROW what discovery
    found. Some backends serve a model they do not list: FastFlowLM (the NPU box)
    answers `/v1/embeddings` and `/v1/audio/transcriptions` while `/v1/models` and
    `/api/tags` return the chat models only — so the embedding and whisper models are
    reachable but, to the gateway, do not exist. Routing checks `real in
    backend_models[bid]` in three places, so an unlisted model is unroutable by any
    name, alias or `backend/model` prefix included; no whitelist can bring it back,
    because a filter subtracts.

    Entries are EXACT ids, never globs — there is nothing for a pattern to expand
    against when the point is that discovery never saw the name. They are added AFTER
    filter_models, so a narrow whitelist cannot take them straight back out (the two
    knobs would otherwise have to be kept in sync for no reason).

    It is applied only where discovery SUCCEEDED (see `main.refresh_backend`): a
    backend that is unreachable must not publish models the caller can only fail on.
    """
    extra = parse_model_filter(backend.get("models_extra"))
    return (models | set(extra)) if extra else models


def _is_chat_model(m: dict) -> bool:
    """True unless the model is clearly not chat-completions routable.

    - Together tags models with `type`; keep only type=="chat".
    - OpenRouter has no `type` but exposes architecture.output_modalities;
      drop models that can't emit text (image-/audio-only output).
    - Backends without either field (llama-swap, vLLM) always pass.
    """
    if m.get("type", "chat") != "chat":
        return False
    om = (m.get("architecture") or {}).get("output_modalities")
    if om is not None and "text" not in om:
        return False
    return True


def extract_models(payload, backend: dict) -> set[str]:
    """Return model IDs from a /v1/models response, applying per-backend filters.

    Accepts both `{"data": [...]}` (OpenAI / llama-swap) and a bare `[...]`
    (e.g. together.ai). Optional per-backend filters:
      - chat_only:       keep only models with type=="chat" (skip image/video/embedding/…)
      - serverless_only: keep only models with non-zero token pricing
                         (excludes Together's dedicated-only endpoints)
    Filters are skipped silently for backends that don't expose the relevant
    metadata field — llama-swap etc. stay unaffected.
    """
    data = payload["data"] if isinstance(payload, dict) else payload
    if backend.get("chat_only"):
        data = [m for m in data if _is_chat_model(m)]
    if backend.get("serverless_only"):
        data = [m for m in data if _is_priced(m)]
    return {m["id"] for m in data if "id" in m}


def extract_model_metadata(payload) -> dict[str, dict]:
    """Keep provider capability declarations instead of flattening discovery to IDs."""
    data = payload.get("data", []) if isinstance(payload, dict) else payload
    return {row["id"]: row for row in data or []
            if isinstance(row, dict) and isinstance(row.get("id"), str)}


# ── Decision models (System One: `POST /v1/systemone`) ────────────────────────
# A decision model writes no text: it gets a `state` and typed `questions` and answers
# each with a probability distribution over the given options. It is no chat model, so
# routing keeps it on DECISION_PATH and keeps every chat model off it (main.serves_model).
DECISION_PATH = "/v1/systemone"
DECISION_MODALITY = "decisions"


def is_decision_entry(m: dict, patterns: list) -> bool:
    """Is this `/v1/models` entry a decision model on a backend whose `decision_models`
    globs are `patterns`? The glob must match the id, AND a listing that names its
    output modalities must name `decisions` among them — so `*` on OpenRouter takes its
    decision catalog without turning every chat model into one. A listing that names no
    modalities (llama-swap, vLLM) leaves it to the globs alone."""
    mid = m.get("id") if isinstance(m, dict) else None
    if not isinstance(mid, str) or not any(fnmatch.fnmatchcase(mid, p) for p in patterns):
        return False
    om = (m.get("architecture") or {}).get("output_modalities")
    return om is None or DECISION_MODALITY in om


def extract_decisions(payload, backend: dict) -> set[str]:
    """Ids in a `/v1/models` payload that are decision models (is_decision_entry)."""
    patterns = parse_model_filter(backend.get("decision_models"))
    if not patterns:
        return set()
    data = payload["data"] if isinstance(payload, dict) else payload
    return {m["id"] for m in data or [] if is_decision_entry(m, patterns)}


def decision_url(backend: dict, model: str, llamaswap: bool) -> str:
    """Where a decision call for `model` goes on this backend.

    - llama-swap (`/running` answered): `/upstream/<model>/v1/systemone` — its proxy
      routes only the OpenAI paths by the body's `model`; anything else needs the
      upstream prefix (what Anima-Versa called directly before the hub served it);
    - a cloud backend: OpenRouter's Decisions API `/alpha/decisions`, which takes the
      full id (`typesafe/jev-1.14`) and the same body. Chosen over its `/v1/systemone`
      because it is the one measured: 1,284 calls without an error (2026-10-18);
    - any other LAN server: `/v1/systemone` itself."""
    url = backend["url"]
    if llamaswap:
        return f"{url}/upstream/{quote(model, safe='/')}{DECISION_PATH}"
    if not is_lan_url(url):
        return f"{url}/alpha/decisions"
    return f"{url}{DECISION_PATH}"


# ── Adapter contracts ─────────────────────────────────────────────────────────

@dataclass
class Capabilities:
    """What a backend exposes, as seen by a discovery poll. Phase 0 carries the
    OpenAI shape (models + pricing); later phases add tasks/workflows."""
    models: set[str]
    pricing: dict[str, dict[str, float]]
    loras: set = field(default_factory=set)         # ComfyUI: installed LoRA filenames
    context: dict = field(default_factory=dict)     # model → context window (tokens), where the listing says
    decisions: set = field(default_factory=set)     # the decision models among `models` (DECISION_PATH only)
    # llama-swap `/running` as parse_running() reads it; None = the backend has no such
    # endpoint (vLLM, OpenRouter, LocalAI), which is what makes `current` unroutable there.
    running: Optional[list] = None
    metadata: dict[str, dict] = field(default_factory=dict)  # original provider rows, for catalog capabilities


# ── `current`: whatever model a llama-swap backend has loaded right now ────────
# llama-swap cannot address a call without a model name, and naming one swaps it in.
# `<backend>/current` (or `current` as an alias's per-backend model) resolves to a model
# the backend ALREADY runs — never to one it would have to load: nothing suitable loaded
# means the candidate is skipped, not that something gets loaded.
CURRENT_MODEL = "current"
_CURRENT_STATES = ("ready", "starting")       # starting: llama-swap queues the call, no swap
_EMBED_FLAGS = ("--embedding", "--embeddings")
_RERANK_FLAGS = ("--rerank", "--reranking")


def parse_running(payload) -> Optional[list[dict]]:
    """llama-swap `GET /running` → `[{model, state, kind}]`, or None when the payload is
    not that shape (a server whose `/running` is something else must not look like an
    empty llama-swap).

    `kind` comes from the llama-server flags in `cmd`: `embedding`, `rerank` or `chat`.
    It is what keeps `current` from handing a chat call to the embedding model llama-swap
    keeps loaded beside it (measured 2026-09-13: bge-m3 with `ttl 0` on both boxes). An
    entry without `cmd` counts as `chat` — nothing says otherwise."""
    if not isinstance(payload, dict) or not isinstance(payload.get("running"), list):
        return None
    out = []
    for ent in payload["running"]:
        if not isinstance(ent, dict) or not ent.get("model"):
            continue
        flags = {t.split("=", 1)[0] for t in str(ent.get("cmd") or "").split()}
        kind = ("embedding" if flags & set(_EMBED_FLAGS)
                else "rerank" if flags & set(_RERANK_FLAGS) else "chat")
        out.append({"model": str(ent["model"]), "state": str(ent.get("state") or ""), "kind": kind})
    return out


def current_kind_for(path: str) -> str:
    """The model kind a `current` call on `path` needs."""
    return "embedding" if path.startswith("/v1/embeddings") else "chat"


def pick_current(running: Optional[list], path: str, served, last: Optional[str]) -> Optional[str]:
    """The loaded model a `current` call on `path` goes to, or None (→ skip the backend).

    Eligible: the endpoint's kind (current_kind_for), state ready or starting, and in the
    backend's served set — so `models_allow`/`models_deny` hold for `current` too. Ready
    beats starting; among equals the model the gateway last sent there (`last`) wins,
    else llama-swap's own order."""
    want = current_kind_for(path)
    cands = [e for e in (running or [])
             if e.get("kind") == want and e.get("state") in _CURRENT_STATES
             and e.get("model") in served]
    if not cands:
        return None
    pool = [e for e in cands if e["state"] == "ready"] or cands
    if last and any(e["model"] == last for e in pool):
        return last
    return pool[0]["model"]


@dataclass
class NormalizedRequest:
    """Container threaded from input adapter → router → backend adapter.

    Chat/LLM path (Phase 0) uses path/alias/real_model/body/raw/stream and the
    OpenAI adapter forwards `body` verbatim. The generation path (Phase 1+) adds
    task/inputs/params/output/workflow, populated by the native input adapter and
    rendered into a backend protocol by e.g. ComfyUIAdapter.
    """
    path: str = ""
    alias: str = ""
    real_model: Optional[str] = None
    body: dict = field(default_factory=dict)
    raw: Optional[Request] = None
    stream: bool = False
    stats_endpoint: Optional[str] = None            # stats label when it differs from path (e.g. /v1/responses)
    # CONVENTION: body keys starting with "_" are gateway-private control fields
    # (e.g. route() stashes body["_reasoning"]); _prepare() strips them all before
    # forwarding, so they never reach a backend.
    reasoning: Optional[str] = None                 # normalized reasoning control: "off" | "on" | None(auto)
    # ── generation extension ──
    inputs: dict = field(default_factory=dict)      # prompt, negative_prompt, …
    params: dict = field(default_factory=dict)      # width, height, steps, cfg, seed, …
    workflow: Optional[str] = None                  # workflow file path (share/legacy)
    workflow_json: Optional[dict] = None            # gateway-owned API workflow (preferred)
    node_mapping: dict = field(default_factory=dict)  # {param: {node, field}} request-time
    fixed: list = field(default_factory=list)       # [{node, field, value}] admin-pinned (models, …)
    upload_images: dict = field(default_factory=dict)  # {param: bytes} per request-field image uploads
    upload_files: dict = field(default_factory=dict)  # {param: (suggested filename, bytes)} client-supplied
                                                    # non-image files (meshes) — uploaded PER dispatch, so
                                                    # parking/failover re-uploads onto the running backend.
                                                    # The filename is only a hint: the extension is kept, the
                                                    # NAME is rebuilt from `upload_prefix` (see below).
    upload_prefix: str = ""                         # job-unique namespace for EVERY input file this request
                                                    # uploads (`<prefix>_<param>.<ext>`). Filled from the job
                                                    # id by run_generation; blank → the adapter
                                                    # mints a random one. NEVER a name shared between jobs:
                                                    # ComfyUI opens an input file at EXECUTION time, so a
                                                    # queued prompt reads whatever bytes sit under that name
                                                    # by then — a shared slot silently swaps one job's
                                                    # reference image for another's.
    loras: Optional[list] = None                    # [{name, strength}] — pairs resolved server-side
    output_node: Optional[str] = None               # alias setting: ONLY this node's artifacts count
    output_ext: Optional[str] = None                # alias setting: fetch the sibling with THIS extension
    output_globs: Optional[list] = None             # alias setting: deliver every file matching these globs
    output_cases: Optional[list] = None             # alias setting: [{rig, globs}] — first detected case wins
    texture_format: Optional[str] = None            # alias setting: "jpeg" transcodes generic texture PNGs
    dummy_check: bool = True                         # alias setting: flat-mode 2x2-dummy safety net (opt-out
                                                    # for workflows that legitimately export a 1x1/2x2 texture)
    bypass: list = field(default_factory=list)      # per-backend node ids to bypass (ComfyUI mode-4: remove
                                                    # the node, rewire consumers to its same-typed input)
    cloud: Optional[dict] = None                    # cloud alias candidate block {endpoint, options} of
                                                    # whatever kind — `cloud_block(cand)`; None on ComfyUI
                                                    # candidates
    slot_held: bool = False                         # caller already holds the in-flight slot —
                                                    # generate() must not inc/dec it a second time
    job_id: str = ""                                # the job row this request runs for. Only live progress
                                                    # uses it (ctx.note_progress keys on it); blank simply
                                                    # means "report nothing", never an error.
    cloud_trace: dict = field(default_factory=dict)  # what a cloud adapter has BILLABLY done so far, written
                                                    # the moment the vendor's task exists rather than on the
                                                    # way out: a failed run returns no GenOutput, so without
                                                    # this the job row keeps no task id, endpoint or request
                                                    # and the one question a failure raises ("which task, and
                                                    # what did we send?") is answerable only from the vendor's
                                                    # dashboard. Per-REQUEST, so concurrent jobs on one
                                                    # adapter cannot overwrite each other's facts.
    cache_fallback: Optional[Callable[[], list]] = None  # Messages bridge only: set when the translated
                                                    # chat body carries kept `cache_control` breakpoints;
                                                    # returns the same `messages` WITHOUT them. A 400 on
                                                    # such a body is retried ONCE with these inside the
                                                    # same dispatch (OpenAIAdapter._cache_retry_fwd).


# ── cloud task kinds (Meshy, Tripo): the one seam main/admin ask "which kind?" ──
CLOUD_MODULES: dict = {meshy.KIND: meshy, tripo.KIND: tripo, arliai.KIND: arliai,
                       nanogpt.KIND: nanogpt, venice.KIND: venice,
                       wiro.KIND: wiro, lulabs.KIND: lulabs}  # kind → pure module

# Composite accounts expose purpose-separated live catalogs to routing and admin.
DYNAMIC_CATALOG_TYPES: frozenset = frozenset((nanogpt.KIND, venice.KIND, wiro.KIND,
                                                    lulabs.KIND))


def cloud_kind(cand: dict) -> Optional[str]:
    """The cloud kind of a generation alias candidate (the key its block sits under),
    None for a ComfyUI (workflow) candidate."""
    for k in CLOUD_MODULES:
        if (cand or {}).get(k) is not None:
            return k
    return None


def cand_kind(cand: dict) -> str:
    return cloud_kind(cand) or "comfyui"


def backend_kind(b: dict) -> str:
    """A generation backend's kind: its type for a cloud backend, else comfyui. A
    candidate may run on a backend iff cand_kind(cand) == backend_kind(b) — backends are
    keyed (name, type), so a bare-name match could route a cloud alias onto a GPU box."""
    t = (b or {}).get("type")
    return t if t in CLOUD_MODULES else "comfyui"


def cloud_module(kind: str):
    return CLOUD_MODULES[kind]


def cloud_block(cand: dict) -> Optional[dict]:
    """The candidate's cloud block, whatever kind it is — what NormalizedRequest.cloud
    carries. A copy: the request must not write through into the stored candidate."""
    k = cloud_kind(cand)
    return dict(cand.get(k) or {}) if k else None


@dataclass
class GenBlob:
    """One produced artifact (image/video/audio/file) as raw bytes + type hints."""
    data: bytes
    mime: str
    kind: str                                       # "image" | "video" | "audio" | "file"
    name: Optional[str] = None                      # original ComfyUI filename (display/download)


@dataclass
class GenOutput:
    """Result of a generation dispatch: the artifacts plus run metadata."""
    blobs: list[GenBlob]
    meta: dict = field(default_factory=dict)


@dataclass
class AdapterContext:
    """App services injected into every adapter. Keeps adapters import-cycle-free
    and hot-reload-safe: `log_enabled` is a callable so the live flag value is
    read per-call, never cached."""
    auth_headers: Callable[[dict], dict]
    inflight_inc: Callable[[str], None]
    inflight_dec: Callable[[str], None]
    cost_usd: Callable[..., float]        # (bid, model, in, out, cache_read, cache_write)
    source_of: Callable[[Request], str]
    record_call: Callable[..., Any]
    log_enabled: Callable[[], bool]
    # Live LLM-call registry (dashboard "running calls"). Same lifecycle as the
    # in-flight counter — register at dispatch start, drop on completion incl. the
    # streamed-finally. Default no-ops so non-main constructions stay valid.
    active_register: Callable[[dict], Any] = lambda meta: None
    active_done: Callable[[Any], None] = lambda token: None
    # Speed-routing signal: fold a completed call's throughput into the backend's
    # tok/s EWMA — (bid, out_tok, duration_ms, status). Default no-op keeps non-main
    # constructions valid; the guard (200-only, min tokens) lives in main._note_speed.
    note_speed: Callable[[str, int, int, int], None] = \
        lambda bid, out_tok, dur_ms, status: None
    # Live generation progress: (job_id, info | None) — info None clears the entry.
    # Fed by ComfyUI's /ws feed (see _ws_progress), read by the job view. A no-op
    # default keeps every non-main construction (and every test) valid.
    note_progress: Callable[[str, Optional[dict]], None] = lambda job_id, info: None
    # Per-node timing profile of an alias on a backend (nodeprofile.build over the
    # recent done jobs' meta.node_times), or None without one. (alias, backend name)
    # → profile. Blocking (SQLite) — called once per run, in a worker thread.
    gen_profile: Callable[[str, str], Optional[dict]] = lambda alias, backend: None
    # Normalized reasoning toggle: (backend, model, requested, payload) -> (payload, control).
    # Default no-op (auto) so non-main constructions stay valid.
    apply_reasoning: Callable[[dict, Optional[str], Optional[str], dict], Any] = \
        lambda backend, model, requested, payload: (payload, None)
    # App-shared pooled httpx client (connection reuse / keep-alive across requests).
    # Callable so hot paths always see the live instance; None → adapters fall back
    # to a transient per-call client, keeping non-main constructions valid.
    http_client: Callable[[], Optional[httpx.AsyncClient]] = lambda: None
    # Installed LoRAs of a backend (discovery) — the `loras:[…]` pair resolution
    # validates against this. Default empty = no validation (non-main constructions).
    loras_of: Callable[[str], set] = lambda bid: set()
    # Facts a running job must carry on its ROW before it ends (RunPod: the job id, so a
    # gateway restart mid-run can still cancel what is billing). (job_id, meta) → merged
    # via jobs.merge_meta. No-op default keeps non-main constructions valid.
    note_job_meta: Callable[[str, dict], None] = lambda job_id, meta: None
    # RunPod probe snapshot persistence (store setting `runpod_probe`, per backend name).
    runpod_probe_load: Callable[[str], Optional[dict]] = lambda name: None
    runpod_probe_save: Callable[[str, dict], None] = lambda name, rec: None
    # Live account key fallback so backends without their own key survive hot reload.
    runpod_account_key: Callable[[], str] = lambda: ""
    # Does this backend (bid) answer llama-swap's `/running`? Picks the decision URL
    # (decision_url). Default False keeps non-main constructions valid.
    is_llamaswap: Callable[[str], bool] = lambda bid: False


@asynccontextmanager
async def _pooled_client(ctx: AdapterContext):
    """The app-shared pooled client when injected (NOT closed here — main owns its
    lifecycle), else a transient one closed on exit. The shared client carries no
    per-client timeout, so every call site passes its own `timeout=`."""
    shared = ctx.http_client()
    if shared is not None:
        yield shared
    else:
        async with httpx.AsyncClient() as client:
            yield client


class BackendAdapter(ABC):
    """One instance per configured backend. Owns protocol-specific discovery and
    dispatch; the router (main.py) stays protocol-agnostic."""

    type: str = "base"
    bills = False          # True: every run costs money → main forces `paid` (BILLING_TYPES)
    serves_generation: bool = False   # True → the backend is a POST /v1/generations candidate

    def __init__(self, backend: dict, ctx: AdapterContext):
        self.backend = backend
        self.ctx = ctx
        self.name = backend["name"]                 # display label (stats / logs)
        # stable id = type:name — keys in-flight + pricing so an LLM and a ComfyUI
        # backend can share a name without colliding.
        self.bid = f'{backend.get("type", "openai")}:{backend["name"]}'

    def remote(self) -> bool:
        """A vendor API rather than a box we run: the 3 s fast probe leaves it alone."""
        return bool(getattr(self, "cloud", False)) or not is_lan_url(self.backend.get("url"))

    def discovery_interval_default(self) -> Optional[float]:
        """This type's background discovery cadence; None = `health_check_interval`.
        A backend's own `discovery_interval_s` beats it (main.discovery_interval)."""
        return None

    @abstractmethod
    async def discover(self, client: httpx.AsyncClient) -> Capabilities:
        """Poll liveness + capabilities. Raise on failure → caller marks DOWN."""
        raise NotImplementedError

    async def dispatch(self, req: NormalizedRequest):
        """Forward an OpenAI-shaped (chat/completions/embeddings) request and
        return a Starlette Response. Owns the in-flight counter lifecycle —
        critically including decrementing when a *streamed* response finishes (in
        the generator's `finally`), not when headers are sent. May raise
        httpx.ConnectError/TimeoutException for the router to fail over.

        Default: unsupported (e.g. a pure image backend has no chat path)."""
        raise NotImplementedError(f"{self.type} adapter has no chat dispatch")

    async def generate(self, req: NormalizedRequest) -> GenOutput:
        """Run a generation task (image/video/audio) and return its artifacts.
        Owns the in-flight counter lifecycle. Default: unsupported."""
        raise NotImplementedError(f"{self.type} adapter has no generate path")

    async def cancel(self, job_id: str = "") -> None:
        """Best-effort: stop what this backend runs for job `job_id` — and nothing else
        (a cancelled job whose worker task is not in this process). Default no-op — a
        cloud task API has nothing to interrupt."""
        return None

    def adopt_state(self, old: "BackendAdapter") -> None:
        """Take over the runtime state of the instance this one REPLACES after the
        backend's settings changed (main.build_backend_adapters). Default: nothing."""
        return None

    def adopt_discovery(self, old: "BackendAdapter") -> None:
        """Take over what a discovery poll wrote onto `old` after this instance replaced
        it (a backend save landed while the poll was in flight — main.refresh_backend).
        Only what still describes THIS backend; the rest of the poll is discarded.
        Default: nothing."""
        return None



# ── OpenAI-compatible adapter (the only one in Phase 0) ───────────────────────

def _estimate_prompt_tokens(fwd: dict) -> int:
    """~chars/4 over the request's text parts — the fallback when a backend
    streams its usage block as all zeros (LocalAI does; measured 2026-07-09,
    non-streaming reports real numbers). Image parts are skipped: a base64
    image would explode a char-based estimate."""
    texts = []
    if isinstance(fwd.get("prompt"), str):
        texts.append(fwd["prompt"])
    for m in fwd.get("messages") or []:
        c = m.get("content") if isinstance(m, dict) else None
        if isinstance(c, str):
            texts.append(c)
        elif isinstance(c, list):
            texts.extend(p["text"] for p in c
                         if isinstance(p, dict) and isinstance(p.get("text"), str))
    chars = sum(len(t) for t in texts)
    return (chars // 4 + 1) if chars else 0


class _StreamNormalizer:
    """Rewrites a backend's chat SSE into strict OpenAI shape. Strict clients
    (Hermes) abort mid-stream on the deviations LocalAI ships, so:

    - `delta` never carries null-valued keys (LocalAI puts `content:null` on
      the role/finish chunks) or an empty-string `content` — the keys are
      dropped; the finish chunk becomes the spec's `"delta":{}`.
    - the terminal usage chunk (`"choices":[]`) reaches the client only if it
      asked via `stream_options.include_usage` (WE always ask upstream, for
      stats); without the flag a stray `usage` key on delta chunks is dropped
      too. A client that did ask gets the chunk exactly once, directly before
      [DONE] — synthesized from the last chunk's id/model if the backend never
      sent one.
    - usage numbers are the backend's; if it only ever reported zeros, the
      fallback is counted content/reasoning deltas (llama.cpp-family streams
      ≈ one token per delta) + the caller's prompt estimate.

    Non-`data:` lines, [DONE], unparseable JSON and non-chunk payloads pass
    through verbatim; buffering is bytes-based so multi-byte UTF-8 split
    across network chunks survives. `flush()` returns the unterminated tail
    (error bodies aren't newline-framed)."""

    def __init__(self, want_usage: bool, prompt_estimate: int,
                 reasoning_as_content: bool = False):
        self.want_usage = want_usage
        self.prompt_est = prompt_estimate
        # LocalAI mislabels EVERY stream delta as `reasoning` when the rendered
        # prompt contains a thinking marker (e.g. Gemma-4's pre-closed
        # `<|channel>thought\n<channel|>` tail) — even though the model, with its
        # thought channel pre-closed, can only produce plain answer text. For
        # (backend, model)s flagged via the backend's `stream_reasoning_as_content`
        # globs those deltas ARE the content, so they are relabeled here.
        self.reasoning_as_content = reasoning_as_content
        self.buf = b""
        self.in_tok = self.out_tok = 0      # best backend-reported usage so far
        self.cache_read = self.cache_write = 0   # prompt-cache shares of in_tok
        self.cache_reported = False         # preserve explicit zero, not empty details
        self.cost: Optional[float] = None   # what the backend says it charged (stats only)
        self.pieces = 0                     # content-bearing deltas ≈ completion tokens
        self.meta: dict = {}                # id/model/created of the last chunk seen
        self.usage_sent = False
        # The backend reported a failure IN the stream (OpenRouter: an `error` chunk
        # under HTTP 200). Passed through untouched — the client's SDK raises on it —
        # but the call is booked 502, not as a clean 200 or as the client leaving.
        self.error = False

    def feed(self, chunk: bytes) -> bytes:
        self.buf += chunk
        out = []
        while b"\n" in self.buf:
            raw, self.buf = self.buf.split(b"\n", 1)
            out.append(self._line(raw.decode("utf-8", "ignore")))
        return "".join(out).encode()

    def flush(self) -> bytes:
        tail, self.buf = self.buf, b""
        return tail

    def tokens(self) -> tuple:
        """(prompt, completion) for stats + the client chunk — backend numbers,
        zeros replaced by the estimates."""
        return (self.in_tok or self.prompt_est, self.out_tok or self.pieces)

    def _usage_json(self) -> str:
        it, ot = self.tokens()
        usage = {"prompt_tokens": it, "completion_tokens": ot, "total_tokens": it + ot}
        if self.cache_reported:
            details = {"cached_tokens": self.cache_read}
            if self.cache_write:
                details["cache_write_tokens"] = self.cache_write
            usage["prompt_tokens_details"] = details
        return json.dumps({**self.meta, "object": "chat.completion.chunk",
                           "choices": [], "usage": usage},
                          ensure_ascii=False, separators=(",", ":"))

    def _line(self, line: str) -> str:
        data = line.strip()
        if not data.startswith("data:"):
            return line + "\n"
        payload = data[5:].strip()
        if payload == "[DONE]":
            if self.want_usage and not self.usage_sent:      # backend never sent one
                self.usage_sent = True
                return f"data: {self._usage_json()}\n\ndata: [DONE]\n"
            return line + "\n"
        try:
            obj = json.loads(payload)
        except Exception:
            return line + "\n"
        if isinstance(obj, dict) and obj.get("error"):
            self.error = True
        if not isinstance(obj, dict) or "choices" not in obj:
            return line + "\n"
        for k in ("id", "model", "created", "system_fingerprint"):
            if k in obj and obj[k] is not None:
                self.meta[k] = obj[k]
        u = obj.get("usage")
        if isinstance(u, dict):
            self.in_tok = max(self.in_tok, int(u.get("prompt_tokens") or 0))
            self.out_tok = max(self.out_tok, int(u.get("completion_tokens") or 0))
            # Keep only known cache shares for stats and the public usage chunk;
            # provider cost fields remain private.
            det = u.get("prompt_tokens_details") or {}
            self.cache_reported = self.cache_reported or (
                "cached_tokens" in det or "cache_write_tokens" in det
                or "cached_tokens" in u or "cache_creation_input_tokens" in u)
            self.cache_read = max(self.cache_read,
                                  int(det.get("cached_tokens") or u.get("cached_tokens") or 0))
            self.cache_write = max(self.cache_write,
                                   int(det.get("cache_write_tokens")
                                       or u.get("cache_creation_input_tokens") or 0))
            c = reported_cost(u)
            if c is not None:
                self.cost = c
        if not obj.get("choices"):                            # terminal usage chunk
            if u is None:
                return line + "\n"                            # odd keepalive — leave it
            if self.want_usage and not self.usage_sent:
                self.usage_sent = True
                return f"data: {self._usage_json()}\n"        # own blank line follows
            return ""                                         # client didn't ask → swallow
        changed = False
        for ch in obj["choices"]:
            d = ch.get("delta") if isinstance(ch, dict) else None
            if isinstance(d, dict):
                if self.reasoning_as_content:
                    moved = ""
                    for k in ("reasoning", "reasoning_content"):
                        if k in d:
                            v = d.pop(k)
                            changed = True
                            if isinstance(v, str):
                                moved += v
                    if moved:
                        c = d.get("content")
                        d["content"] = (c + moved) if isinstance(c, str) else moved
                for k in [k for k, v in d.items()
                          if v is None or (k == "content" and v == "")]:
                    del d[k]
                    changed = True
                if any(isinstance(d.get(k), str) and d[k]
                       for k in ("content", "reasoning", "reasoning_content")):
                    self.pieces += 1
            if isinstance(ch, dict) and isinstance(ch.get("text"), str) and ch["text"]:
                self.pieces += 1                              # legacy /v1/completions
        if "usage" in obj and not self.want_usage:            # no flag → no usage anywhere
            del obj["usage"]
            changed = True
        if not changed:
            return line + "\n"
        return "data: " + json.dumps(obj, ensure_ascii=False,
                                     separators=(",", ":")) + "\n"


# Stats status of a stream that did not end normally. Recorded from the stream's
# `finally`, so an aborted call still books its tokens (the month-cost quota reads
# them): the client leaving — Starlette closes the body iterator (GeneratorExit) or
# cancels its task — is 499, nginx's "client closed request"; anything else is the
# upstream failing mid-answer, 502.
def _stream_end_status(e: BaseException) -> int:
    return 499 if isinstance(e, (GeneratorExit, asyncio.CancelledError)) else 502


def _upstream_drop_msg(e: BaseException) -> str:
    return f"upstream stream failed: {type(e).__name__}: {str(e) or 'connection lost'}"


# A stream the UPSTREAM broke mid-answer (client already has a 200 and part of the
# text). Re-raising used to abort the connection — the client saw a truncated body with
# no [DONE] and no reason (and uvicorn logged an ASGI traceback) — which many clients
# take for a finished answer. Both protocols have an in-band error for this: OpenAI
# clients raise on a `data: {"error": …}` chunk, Anthropic ones on an `error` event.
def _sse_openai_error(e: BaseException) -> bytes:
    return ("data: " + json.dumps({"error": {"message": _upstream_drop_msg(e),
                                             "type": "upstream_error", "code": 502}})
            + "\n\n").encode()


def _sse_anthropic_error(e: BaseException) -> bytes:
    return ("event: error\ndata: " + json.dumps({"type": "error", "error": {
        "type": "api_error", "message": _upstream_drop_msg(e)}}) + "\n\n").encode()


class _StreamEnd:
    """Ends a streamed dispatch exactly ONCE: closes the upstream response and the
    client context, then releases the in-flight slot and writes the call-log row
    (`release(status)`, sync). Whoever gets there first wins — the body generator's
    `finally`, a close of a body that never started, or the finalizer."""

    def __init__(self, stream_cm, client_cm, release: Callable[[int], None]):
        self._stream_cm, self._client_cm, self._release = stream_cm, client_cm, release
        self.done = False

    async def _disconnect(self) -> None:
        try:
            await self._stream_cm.__aexit__(None, None, None)
        finally:
            await self._client_cm.__aexit__(None, None, None)

    async def __call__(self, status: int) -> None:
        if self.done:
            return
        self.done = True
        try:
            await self._disconnect()
        finally:
            self._release(status)

    def now(self, status: int) -> None:
        """From a finalizer, where nothing can be awaited: slot + row right away, the
        connection closed by a task (if a loop still runs to take one)."""
        if self.done:
            return
        self.done = True
        try:
            self._release(status)
        finally:
            try:
                asyncio.get_running_loop().create_task(self._disconnect())
            except RuntimeError:
                pass


class _StreamBody:
    """The body iterator of a streamed dispatch — an async generator wrapped so its
    cleanup does not depend on the generator having STARTED.

    The upstream stream is open and the in-flight slot claimed BEFORE the adapter
    answers, and the generator's `finally` releases them. But a generator that never
    ran its first step runs no `finally`: `aclose()` on it is a no-op. Both bridges
    (Messages, Responses) yield their own opening events before they read from here,
    so a client that left in that window — Claude Code's Esc after a long park —
    leaked the slot for good, lost the pooled connection and wrote no 499 row. Here
    `aclose()` ends the call itself in that case, and so does the finalizer when the
    consumer is dropped without ever running (no `aclose()` at all); a STARTED
    generator is left to its own `finally` and asyncio's async-generator finalizer."""

    def __init__(self, agen, end: _StreamEnd):
        self._agen, self._end, self._started = agen, end, False

    def __aiter__(self):
        return self

    async def __anext__(self):
        self._started = True
        return await self._agen.__anext__()

    async def aclose(self) -> None:
        try:
            await self._agen.aclose()          # a started generator ends itself here
        finally:
            await self._end(499)               # no-op unless it never started

    def __del__(self):
        if not self._started and not self._end.done:
            try:
                self._end.now(499)
            except Exception:
                pass


@dataclass
class _Call:
    """Per-dispatch bookkeeping shared by the stream and non-stream paths —
    built once in OpenAIAdapter._prepare()."""
    url: str
    headers: dict                       # outgoing headers (client's, minus hop-by-hop, plus backend auth)
    fwd: dict                           # outgoing payload (private keys stripped, reasoning applied)
    real_model: Optional[str]
    reasoning_ctl: Optional[str]        # x-reasoning-control value ("off:prefill", …) or None
    rheaders: dict                      # gateway response headers (serving backend + reasoning control)
    source: str
    req_text: str                       # the body as SENT — set by _encode(), reused by stats
    started: float
    log_on: bool
    act: Any                            # live-call registry token


# Anthropic error `type` per HTTP status — a client steers its retry off the status,
# but shows the type, so a 429 must not read as a generic api_error.
_ANTHROPIC_ERROR_TYPE = {400: "invalid_request_error", 401: "authentication_error",
                         403: "permission_error", 404: "not_found_error",
                         413: "request_too_large", 429: "rate_limit_error",
                         529: "overloaded_error"}


def _ratelimit_headers(headers) -> dict:
    """The upstream's `retry-after`, lowercased — the ONE response header of a
    backend error that is not diagnostics but an instruction to the caller.

    Everything else a backend sends is either the gateway's own business or
    describes a body the gateway is about to re-serialize (`content-length`), so
    the response builders below keep only `x-gateway*`/`x-reasoning*`. Dropping
    this one with them is silent: the client still gets its 429 and simply retries
    on a blind 1-2-4-8 s backoff. Measured 2026-09-01 on prod — one Claude Code
    request turned into ~10 upstream calls inside 20 s, against a rate limit that
    had told the gateway exactly how long to wait."""
    val = None
    for k, v in (headers or {}).items():
        if k.lower() == "retry-after":
            val = v
    return {"retry-after": val} if val else {}


def _gateway_headers(headers) -> dict:
    """The gateway's own diagnostics headers of a dispatch response —
    `x-gateway-backend` (who answered) and `x-reasoning-control` (what the reasoning
    toggle did) — for every builder that re-wraps that response (the bridges)."""
    return {k: v for k, v in (headers or {}).items()
            if k.lower().startswith(("x-gateway", "x-reasoning"))}


def _anthropic_error(status: int, etype: str, message: str, headers=None) -> JSONResponse:
    """An error in the shape Claude Code expects — it parses `error.message` and
    shows it; an OpenAI-shaped error body would surface as an unhelpful blank."""
    keep = _gateway_headers(headers)
    keep.update(_ratelimit_headers(headers))
    return JSONResponse({"type": "error", "error": {"type": etype, "message": message[:2000]}},
                        status_code=status, headers=keep)


def _error_text(resp) -> str:
    """Readable message out of a failed upstream response (OpenAI error shape,
    Anthropic error shape, or raw body)."""
    parsed = getattr(resp, "parsed_json", None)
    if not isinstance(parsed, dict):
        try:
            parsed = json.loads(bytes(getattr(resp, "body", b"") or b"{}"))
        except Exception:
            parsed = {}
    err = parsed.get("error") if isinstance(parsed, dict) else None
    if isinstance(err, dict) and err.get("message"):
        return str(err["message"])
    if isinstance(err, str):
        return err
    try:
        return bytes(getattr(resp, "body", b"") or b"").decode("utf-8", "ignore") or "upstream error"
    except Exception:
        return "upstream error"


# Client headers that must NEVER be forwarded to a backend. A DENYLIST on purpose,
# not an allowlist: the verbatim Anthropic passthrough depends on whatever Claude Code
# sends (`anthropic-*`, `x-stainless-*`, `x-app`, its user-agent — the subscription path
# checks them), OpenRouter reads `HTTP-Referer`/`X-Title` for attribution, and a list
# of what backends may see would silently strip the next such header. What is dropped:
# - gateway credentials: `authorization`, `x-api-key` and `x-ai-hub-key` — forwarding
#   them hands the caller's credential to whoever serves the call. Only the
#   Anthropic passthrough mode may restore an authenticated client's OAuth bearer;
# - what describes THIS hop: `host`, `content-length`, RFC 7230 hop-by-hop
#   (`connection` + every header it names, `keep-alive`, `te`, `trailer`,
#   `transfer-encoding`, `upgrade`, `proxy-*`) and `expect`. A client's
#   `transfer-encoding: chunked` next to httpx's own content-length makes an invalid
#   request;
# - `accept-encoding`: httpx negotiates what IT can decode. A browser's `br`/`zstd`
#   was honoured by the backend and the gateway then passed on — and parsed for usage —
#   a body it could not decompress;
# - what identifies the CLIENT to a third party: `cookie` (the /ui session cookie rides
#   along on a browser's same-origin call), `forwarded`/`x-forwarded-*`/`x-real-ip`/
#   `via`/`cf-connecting-ip`/`true-client-ip`, the browser's `origin`/`referer`/`sec-*`
#   metadata, and the gateway's own `x-source` attribution and `x-park-mode`.
_HOP_BY_HOP = frozenset((
    "host", "content-length", "authorization", "x-api-key", "x-ai-hub-key", "x-park-mode", "x-source",
    "connection", "keep-alive", "te", "trailer", "transfer-encoding", "upgrade", "expect",
    "accept-encoding", "cookie", "forwarded", "x-real-ip", "via", "cf-connecting-ip",
    "true-client-ip", "origin", "referer",
))
_HOP_BY_HOP_PREFIXES = ("proxy-", "x-forwarded-", "sec-")


def _forward_headers(headers) -> dict:
    """The client's headers a backend may see (see _HOP_BY_HOP), names lowercased."""
    items = [(str(k).lower(), v) for k, v in (headers or {}).items()]
    named = {h.strip().lower() for k, v in items if k == "connection"
             for h in str(v).split(",") if h.strip()}
    return {k: v for k, v in items
            if k not in _HOP_BY_HOP and k not in named and not k.startswith(_HOP_BY_HOP_PREFIXES)}


def _carries_cache_control(messages) -> bool:
    """Does a translated chat `messages` list carry at least one kept `cache_control`
    breakpoint? Only then can a 400 be the breakpoints' fault (and worth a retry)."""
    for m in messages or []:
        content = m.get("content") if isinstance(m, dict) else None
        if isinstance(content, list) and any(isinstance(p, dict) and p.get("cache_control")
                                             for p in content):
            return True
    return False


class OpenAIAdapter(BackendAdapter):
    """llama.cpp / llama-swap / vLLM / Ollama / Together / OpenRouter / OpenAI —
    anything that speaks `/v1/models` + `/v1/chat|completions|embeddings`.

    Also serves `/v1/messages` (Anthropic) for these backends by translating both
    directions through `anthropic_bridge` — so one alias can list an Anthropic
    backend AND an OpenRouter model, and the router's failover works across them
    without knowing anything about protocols."""

    type = "openai"

    def discovery_interval_default(self) -> Optional[float]:
        # Together/OpenRouter/Anthropic list a catalog; a LAN llama-swap's loaded model
        # (`/running`) changes by the second.
        return None if is_lan_url(self.backend.get("url")) else CLOUD_CATALOG_INTERVAL_S

    async def discover(self, client: httpx.AsyncClient) -> Capabilities:
        b = self.backend
        resp = await client.get(
            f"{b['url']}/v1/models", headers=self.ctx.auth_headers(b), timeout=_DISCOVERY_TIMEOUT
        )
        resp.raise_for_status()
        payload = resp.json()
        context = extract_context(payload)
        pricing = extract_pricing(payload)
        decisions = extract_decisions(payload, b)
        extra = await self._decision_listing(client)
        if extra:
            decisions |= {m["id"] for m in extra}
            pricing.update(extract_pricing(extra))
            context.update(extract_context(extra))
        running = await self.fetch_running(client)
        context.update(await self._llamaswap_context(client, b, running or []))
        # `| decisions`: `chat_only` must not drop a decision model the listing carried.
        return Capabilities(models=extract_models(payload, b) | decisions, pricing=pricing,
                            context=context, running=running, decisions=decisions,
                            metadata={**extract_model_metadata(extra), **extract_model_metadata(payload)})

    _decision_cache: Optional[list] = None      # last good decision listing (per instance once set)

    async def _decision_listing(self, client: httpx.AsyncClient) -> list:
        """A cloud catalog's decision models, which its normal `/v1/models` leaves out
        (OpenRouter lists them under `?output_modalities=decisions` only). Asked only
        when the backend names `decision_models` and is no LAN server — a LAN server
        lists its decision models with the rest, and polls far more often.

        A failed fetch keeps the last good listing: dropping the models on one bad poll
        would 503 every decision call until the next one, ten minutes later."""
        b = self.backend
        patterns = parse_model_filter(b.get("decision_models"))
        if not patterns or is_lan_url(b.get("url")):
            return []
        try:
            r = await client.get(f"{b['url']}/v1/models",
                                 params={"output_modalities": DECISION_MODALITY},
                                 headers=self.ctx.auth_headers(b), timeout=_DISCOVERY_TIMEOUT)
            r.raise_for_status()
            payload = r.json()
            data = payload["data"] if isinstance(payload, dict) else payload
            self._decision_cache = [m for m in data or []
                                    if isinstance(m, dict) and is_decision_entry(m, patterns)]
        except Exception as e:
            logger.warning(f"[{self.name}] decision model listing failed: "
                           f"{type(e).__name__}: {e} — keeping the last one")
        return self._decision_cache or []

    async def fetch_running(self, client: httpx.AsyncClient,
                            timeout: float = _DISCOVERY_TIMEOUT) -> Optional[list]:
        """llama-swap `GET /running` through parse_running(); None when the backend has
        no such endpoint or did not answer. Silent on purpose — a server without
        `/running` (vLLM, OpenRouter, LocalAI: 404) is the normal case. Called by
        discovery and, per request, by main for `current` calls (short timeout)."""
        b = self.backend
        try:
            r = await client.get(f"{b['url']}/running", headers=self.ctx.auth_headers(b),
                                 timeout=timeout)
            if r.status_code != 200:
                return None
            return parse_running(r.json())
        except Exception:
            return None

    async def _llamaswap_context(self, client: httpx.AsyncClient, b: dict,
                                 running: list) -> dict[str, int]:
        """llama-swap's own /v1/models carries no n_ctx (only the llama-server behind
        each model knows it), so read each model `/running` reports as loaded through
        its `/upstream/<model>/v1/models` and the same extract_context(). ONLY loaded
        (`state == ready`) models are asked: `/upstream/…` on an unloaded model makes
        llama-swap LOAD it, and a discovery poll must never swap a model in. Every
        failure is silent, and the listing's own values still count."""
        out: dict[str, int] = {}
        for ent in running:
            if ent.get("state") != "ready":
                continue
            mid = str(ent["model"])
            try:
                r = await client.get(f"{b['url']}/upstream/{mid}/v1/models",
                                     headers=self.ctx.auth_headers(b), timeout=_DISCOVERY_TIMEOUT)
                if r.status_code != 200:
                    continue
                found = extract_context(r.json())
            except Exception:
                continue
            # The upstream answers with ITS id (the --alias), which llama-swap keys the
            # same way; if it differs, the value still belongs to the model we asked for.
            if mid in found:
                out[mid] = found[mid]
            elif len(found) == 1:
                out[mid] = next(iter(found.values()))
        return out

    async def dispatch(self, req: NormalizedRequest):
        if req.path.startswith("/v1/messages"):
            return await self._dispatch_messages(req)
        call = self._prepare(req)                 # claims the in-flight slot
        if req.path == DECISION_PATH:
            call.url = decision_url(self.backend, call.real_model or "",
                                    self.ctx.is_llamaswap(self.bid))
            timeout = (_DECISION_TIMEOUT_LAN if is_lan_url(self.backend.get("url"))
                       else _DECISION_TIMEOUT)
            return await self._dispatch_once(req, call, timeout=timeout)
        if req.body.get("stream"):
            return await self._dispatch_stream(req, call)
        return await self._dispatch_once(req, call)

    # Learned at runtime: this backend answered a request carrying kept cache_control
    # breakpoints with a 400 and the same request without them with a non-error. In
    # memory only (a restart re-learns it with one extra 400), carried over a settings
    # change by adopt_state while the URL holds.
    _rejects_cache_control = False

    def keeps_cache_control(self) -> bool:
        """Carry Claude Code's `cache_control` breakpoints into a translated
        `/v1/messages` body? ON for a public (vendor) URL — OpenRouter forwards them to
        Anthropic/Gemini models, and dropping them bills the whole context at full
        price every turn —, OFF for a LAN box (no token billing, and llama.cpp-style
        servers gain nothing from the part-list shape) and OFF once this backend was
        learned to reject them (`_note_cache_retry`). Replaces the per-backend
        `prompt_cache` flag, which is ignored."""
        return not self._rejects_cache_control and not is_lan_url(self.backend.get("url"))

    def adopt_state(self, old: BackendAdapter) -> None:
        if (isinstance(old, OpenAIAdapter)
                and old.backend.get("url") == self.backend.get("url")):
            self._rejects_cache_control = old._rejects_cache_control

    def _cache_retry_fwd(self, req: NormalizedRequest, call: "_Call") -> dict:
        """The outgoing body of the ONE retry after a 400 on a body with kept
        breakpoints: the same chat request with the plain (breakpoint-free) messages,
        re-derived through `_payload` so sampling defaults and reasoning apply exactly
        as on the first attempt. Becomes `call.fwd` — the call log shows what was
        sent last."""
        body = {**req.body, "messages": req.cache_fallback()}
        call.fwd, call.reasoning_ctl = self._payload(replace(req, body=body, cache_fallback=None))
        return call.fwd

    def _note_cache_retry(self, status: int) -> None:
        """Verdict of the breakpoint-free retry. Only a non-error answer proves the
        breakpoints caused the 400: a 400 again had another cause, and a 429/5xx says
        nothing either way — learning from those would silently switch caching off
        (full-price context) for this backend until the next restart."""
        if status < 400 and not self._rejects_cache_control:
            self._rejects_cache_control = True
            logger.warning(f"[{self.name}] rejects cache_control breakpoints (HTTP 400, "
                           f"accepted without them) — translated /v1/messages requests "
                           f"go out without them from now on (until restart)")

    async def _dispatch_messages(self, req: NormalizedRequest):
        """Serve an Anthropic Messages request off a chat-completions backend.

        The request is translated, dispatched down the NORMAL chat path (so
        in-flight accounting, sampling defaults, reasoning and stats behave exactly
        as they do for any other call), and the answer is translated back. The
        recorded endpoint stays `/v1/messages` so the console shows what the client
        actually called."""
        estimate = anthropic_bridge.estimate_input_tokens(req.body)
        if req.path.startswith("/v1/messages/count_tokens"):
            # No chat backend has this endpoint; answering from the estimate is the
            # whole point (Claude Code uses it to size the context, not to bill).
            return JSONResponse({"input_tokens": estimate})
        try:
            # Keep Claude Code's cache breakpoints on a public backend (see
            # keeps_cache_control). A strict server may reject the part-list shape they
            # produce: then the dispatch retries ONCE without them (cache_fallback) and
            # this adapter remembers it.
            keep = self.keeps_cache_control()
            chat_body = anthropic_bridge.messages_to_chat(req.body, keep_cache_control=keep)
        except anthropic_bridge.UnsupportedContent as e:
            return _anthropic_error(400, "invalid_request_error", str(e))
        fallback = None
        if keep and _carries_cache_control(chat_body.get("messages")):
            # Lazy: a second translation of a multi-MB context only on an actual 400.
            def fallback():
                return anthropic_bridge.messages_to_chat(req.body)["messages"]
        chat_body["model"] = req.real_model
        chat_req = replace(req, path="/v1/chat/completions", body=chat_body,
                           stats_endpoint=req.stats_endpoint or "/v1/messages",
                           stream=bool(chat_body.get("stream")), cache_fallback=fallback)
        if chat_body.get("stream"):
            # The bridge reads the chat usage chunk for message_delta; ask for it
            # explicitly — the client never sees the raw chunk.
            chat_body["stream_options"] = {"include_usage": True}
        resp = await self.dispatch(chat_req)
        status = getattr(resp, "status_code", 200)
        if status >= 400:
            # A backend-local load failure (llama-swap's "unable to start process"
            # 502) must reach the router UNTOUCHED: it recognises that body and fails
            # over to the next candidate. Re-shaping it here would leave that
            # detection depending on where the marker happens to land in the new body.
            if status == 502 and b"unable to start process" in (getattr(resp, "body", b"") or b""):
                return resp
            return _anthropic_error(status, _ANTHROPIC_ERROR_TYPE.get(status, "api_error"),
                                    _error_text(resp), headers=getattr(resp, "headers", None))
        if chat_body.get("stream") and isinstance(resp, StreamingResponse):
            return StreamingResponse(
                anthropic_bridge.messages_stream(resp, req.alias, input_tokens=estimate),
                media_type="text/event-stream", headers=_gateway_headers(resp.headers))
        chat_json = getattr(resp, "parsed_json", None)
        if not isinstance(chat_json, dict):
            try:
                chat_json = json.loads(bytes(resp.body))
            except Exception:
                chat_json = {}
        return JSONResponse(anthropic_bridge.chat_to_messages(chat_json, req.alias),
                            headers=_gateway_headers(resp.headers))

    def _prepare(self, req: NormalizedRequest) -> _Call:
        """Shared per-dispatch setup: outgoing headers + payload (gateway-private
        `_` keys stripped, normalized reasoning applied for THIS backend — a
        per-backend, failover-safe copy), stats fields, live-call registry entry.
        Claims the in-flight slot LAST (after anything that could raise), with no
        await before dispatch uses it — the dispatching path's `finally` MUST
        release it via _finish()."""
        b = self.backend
        ctx = self.ctx
        headers = _forward_headers(req.raw.headers)
        headers["content-type"] = "application/json"   # the body is sent as encoded bytes
        headers.update(self._backend_auth())
        real_model = req.body.get("model")
        fwd, reasoning_ctl = self._payload(req)
        ctx.inflight_inc(self.bid)        # released on completion (stream close / return / error)
        act = ctx.active_register({       # dropped on completion (both finally paths)
            "alias": req.alias, "model": real_model, "backend": self.name,
            "source": ctx.source_of(req.raw), "endpoint": (req.stats_endpoint or req.path),
            "stream": bool(req.body.get("stream")),
        })
        # Response headers: which backend served the call (so API clients — incl. the
        # /ui playgrounds, which are plain clients — can show routing), plus the
        # reasoning control actually applied.
        rheaders = {"x-gateway-backend": self.name}
        if reasoning_ctl:
            rheaders["x-reasoning-control"] = reasoning_ctl
        return _Call(
            url=f"{b['url']}{req.path}", headers=headers, fwd=fwd, real_model=real_model,
            reasoning_ctl=reasoning_ctl, rheaders=rheaders,
            source=ctx.source_of(req.raw), req_text="",
            started=time.monotonic(), log_on=ctx.log_enabled(), act=act,
        )

    @staticmethod
    def _encode(call: _Call, body: dict) -> bytes:
        """Serialize the outgoing body ONCE: the bytes go to the backend (`content=`,
        not httpx's `json=`, which would serialize it again) and the same text is the
        stats row's request body. A Claude Code context or a base64 image is several
        MB, and every pass over it is ~25-30 ms/MB on the event loop. Compact UTF-8,
        like httpx's own encoder."""
        call.req_text = json.dumps(body, ensure_ascii=False, separators=(",", ":"))
        return call.req_text.encode("utf-8")

    def _backend_auth(self) -> dict:
        """Credential headers for THIS backend. Overridden where the protocol wants
        a different scheme (Anthropic: x-api-key / OAuth bearer)."""
        return self.ctx.auth_headers(self.backend)

    def _payload(self, req: NormalizedRequest) -> tuple[dict, Optional[str]]:
        """(outgoing body, reasoning-control label). Gateway-private `_` keys are
        stripped, the backend's sampling defaults fill only keys the request does
        NOT carry (client > alias > backend), and the normalized reasoning toggle is
        applied to a COPY — all of it derived per backend, so a failover re-derives
        it from the backend actually serving the call. Text endpoints only:
        embeddings have no sampling and /v1/audio is a binary passthrough.

        Overridden by adapters that must forward the client's body verbatim.

        A decision call goes out as the client sent it (bar the `_` keys): no sampling,
        no reasoning — the state it carries must reach the model unchanged."""
        b = self.backend
        fwd = {k: v for k, v in req.body.items() if not k.startswith("_")}
        if req.path == DECISION_PATH:
            return fwd, None
        sd = b.get("sampling_defaults")
        if sd and not (req.path.startswith("/v1/embeddings") or req.path.startswith("/v1/audio/")):
            if isinstance(sd, dict):
                for k, v in sd.items():
                    if k not in fwd:
                        fwd[k] = v
            else:
                logger.warning(f"backend '{self.name}': sampling_defaults is not a dict — ignored")
        return self.ctx.apply_reasoning(b, req.body.get("model"), req.reasoning, fwd)

    def _usage_of(self, resp_json: dict) -> tuple[int, int]:
        """(input, output) tokens out of a non-streamed response body. Overridden
        where the protocol names them differently (Anthropic).

        `input_tokens`/`output_tokens` are the fallback: OpenRouter's Decisions API
        (/v1/systemone) reports them that way, and the call log showed those calls
        with their cost but 0 tokens."""
        usage = (resp_json.get("usage") or {}) if isinstance(resp_json, dict) else {}
        return (int(usage.get("prompt_tokens") or usage.get("input_tokens") or 0),
                int(usage.get("completion_tokens") or usage.get("output_tokens") or 0))

    def _cache_of(self, resp_json: dict) -> tuple[int, int]:
        """(cache_read, cache_write) — how much of the input came out of the
        backend's prompt cache, and how much was written into it. Both are SUBSETS
        of the input figure, so the console can show what was actually paid fresh.

        OpenAI-shaped backends report reads under `prompt_tokens_details.cached_
        tokens` (OpenAI, vLLM, OpenRouter) and have no write counter — except
        OpenRouter serving an Anthropic model, which passes Anthropic's through."""
        usage = (resp_json.get("usage") or {}) if isinstance(resp_json, dict) else {}
        details = usage.get("prompt_tokens_details") or {}
        read = int(details.get("cached_tokens") or usage.get("cached_tokens") or 0)
        write = int(details.get("cache_write_tokens") or usage.get("cache_creation_input_tokens") or 0)
        return read, write

    def _finish(self, call: _Call) -> None:
        """Release the in-flight slot + live-registry entry (every path's finally)."""
        self.ctx.inflight_dec(self.bid)
        self.ctx.active_done(call.act)

    def _record(self, req: NormalizedRequest, call: _Call, status: int,
                in_tok: int, out_tok: int, response_text: Optional[str] = None,
                response_audio: Optional[tuple] = None,
                cache: tuple[int, int] = (0, 0), cost: Optional[float] = None) -> int:
        """Fire-and-forget stats row for this dispatch; returns the elapsed ms.
        `cache` is (read, write) — the prompt-cache share of `in_tok`; `cost` is what
        the backend reported (`reported_cost`), else it is priced from the listing."""
        ctx = self.ctx
        elapsed_ms = int((time.monotonic() - call.started) * 1000)
        ctx.note_speed(self.bid, out_tok, elapsed_ms, status)   # speed-routing EWMA (guarded in main)
        asyncio.create_task(ctx.record_call(
            duration_ms=elapsed_ms, backend=self.name, source=call.source,
            alias=req.alias, model=call.real_model, endpoint=(req.stats_endpoint or req.path),
            status=status, input_tokens=in_tok, output_tokens=out_tok,
            cost_usd=(cost if cost is not None else
                      ctx.cost_usd(self.bid, call.real_model, in_tok, out_tok, cache[0], cache[1])),
            request_text=call.req_text or None, response_text=response_text,
            response_audio=response_audio,
            reasoning=call.reasoning_ctl,
            cache_read=cache[0], cache_write=cache[1],
        ))
        return elapsed_ms

    def _record_end(self, req: NormalizedRequest, call: _Call, status: int,
                    in_tok: int, out_tok: int, **kw) -> None:
        """`_record` for the END of a stream — called from its `finally`, where an
        exception would replace the GeneratorExit/CancelledError being handled."""
        try:
            self._record(req, call, status, in_tok, out_tok, **kw)
        except Exception as e:
            logger.warning(f"[{self.name}] stats: could not record a streamed call: {e}")

    async def _dispatch_stream(self, req: NormalizedRequest, call: _Call) -> Response:
        ctx = self.ctx
        # Ask the backend to emit a final usage chunk so streamed calls record
        # real tokens/cost (graceful: backends that ignore the field just yield
        # no usage line → the normalizer's estimates kick in). The client only
        # sees that chunk if IT asked (call.fwd still holds its stream_options).
        def with_usage(fwd: dict) -> dict:
            return {**fwd, "stream_options": {**(fwd.get("stream_options") or {}),
                                              "include_usage": True}}
        want_usage = bool((call.fwd.get("stream_options") or {}).get("include_usage"))
        r2c = any(fnmatch.fnmatch(call.real_model or "", g)
                  for g in (self.backend.get("stream_reasoning_as_content") or []))

        # Open the upstream stream BEFORE building the client response: status +
        # headers arrive first, so a backend that answers with an error (llama-swap
        # "unable to start process" 502 when the model can't load) returns a plain
        # Response with its REAL status — previously the SSE shell went out as
        # HTTP 200 before upstream ever replied — and _dispatch_over can fail over
        # on it. Connect/timeout raise into _dispatch_over's failover exactly like
        # the non-stream path; every error exit releases the in-flight slot.
        #
        # A 400 on a Messages-bridge body with kept cache_control breakpoints is known
        # here, at stream OPEN — before a single byte went to the client — so the one
        # breakpoint-free retry (cache_fallback) happens right here, on the same slot.
        client_cm = _pooled_client(ctx)
        client = None
        retried = False
        try:
            payload = self._encode(call, with_usage(call.fwd))
            client = await client_cm.__aenter__()
            stream_cm = client.stream("POST", call.url, content=payload,
                                      headers=call.headers, timeout=_CHAT_TIMEOUT)
            resp = await stream_cm.__aenter__()
            if resp.status_code == 400 and req.cache_fallback is not None:
                try:
                    await resp.aread()
                finally:
                    await stream_cm.__aexit__(None, None, None)
                if call.log_on:
                    logger.info(f"← [{self.name}] {req.path} HTTP 400 with cache_control "
                                f"breakpoints — retrying once without them")
                payload = self._encode(call, with_usage(self._cache_retry_fwd(req, call)))
                retried = True
                stream_cm = client.stream("POST", call.url, content=payload,
                                          headers=call.headers, timeout=_CHAT_TIMEOUT)
                resp = await stream_cm.__aenter__()
        except BaseException:
            if client is not None:
                await client_cm.__aexit__(None, None, None)
            self._finish(call)
            raise
        if retried:
            self._note_cache_retry(resp.status_code)
        norm = _StreamNormalizer(want_usage, _estimate_prompt_tokens(call.fwd),
                                 reasoning_as_content=r2c)
        if call.log_on:
            logger.info(f"← [{self.name}] {req.path} HTTP {resp.status_code} "
                        f"(stream open, {(time.monotonic() - call.started):.2f}s)")
        if resp.status_code >= 400:               # error body, not SSE — real status through
            try:
                err = await resp.aread()
            finally:
                await stream_cm.__aexit__(None, None, None)
                await client_cm.__aexit__(None, None, None)
                self._finish(call)
            self._record(req, call, resp.status_code, 0, 0,
                         response_text=err.decode("utf-8", "ignore"))
            return Response(content=err, status_code=resp.status_code,
                            media_type=resp.headers.get("content-type"),
                            headers={**call.rheaders, **_ratelimit_headers(resp.headers)})

        def release(status: int) -> None:
            self._finish(call)
            if norm.error and status in (200, 499):   # the backend failed, in-band
                status = 502
            in_tok, out_tok = norm.tokens()
            self._record_end(req, call, status, in_tok, out_tok,
                             cache=(norm.cache_read, norm.cache_write), cost=norm.cost)
        end = _StreamEnd(stream_cm, client_cm, release)

        async def generate():
            status = resp.status_code
            try:
                async for chunk in resp.aiter_bytes():
                    out = norm.feed(chunk)
                    if out:
                        yield out
                tail = norm.flush()
                if tail:
                    yield tail
            except BaseException as e:
                status = _stream_end_status(e)
                if status != 502:                  # the CLIENT left — nobody to tell
                    raise
                logger.warning(f"✗ [{self.name}] {_upstream_drop_msg(e)} (mid-stream)")
                yield _sse_openai_error(e)
            finally:
                await end(status)

        return StreamingResponse(_StreamBody(generate(), end), media_type="text/event-stream",
                                 headers=call.rheaders)

    async def _dispatch_once(self, req: NormalizedRequest, call: _Call,
                             timeout: httpx.Timeout = _CHAT_TIMEOUT) -> Response:
        try:
            payload = self._encode(call, call.fwd)
            async with _pooled_client(self.ctx) as client:
                resp = await client.post(call.url, content=payload,
                                         headers=call.headers, timeout=timeout)
                if resp.status_code == 400 and req.cache_fallback is not None:
                    # Messages bridge, kept cache_control breakpoints refused: ONE retry
                    # without them, same slot, same call-log row (see _dispatch_stream).
                    if call.log_on:
                        logger.info(f"← [{self.name}] {req.path} HTTP 400 with cache_control "
                                    f"breakpoints — retrying once without them")
                    payload = self._encode(call, self._cache_retry_fwd(req, call))
                    resp = await client.post(call.url, content=payload,
                                             headers=call.headers, timeout=timeout)
                    self._note_cache_retry(resp.status_code)
        finally:
            self._finish(call)
        # Parse ONCE (usage → tokens/cost); the body itself passes through as the
        # backend's raw bytes — the gateway doesn't transform it, so the old
        # parse → re-serialize (stats) → re-serialize (JSONResponse) round-trip
        # is gone. Internal callers (Responses bridge) still read resp.body.
        # Binary bodies (e.g. /v1/audio/speech WAV) are neither parsed nor stored
        # in the stats blob — charset-decoding audio bytes is garbage + waste.
        ct = resp.headers.get("content-type", "")
        is_texty = ct.startswith(("application/json", "text/"))
        resp_json = {}
        if is_texty:
            try:
                resp_json = resp.json()
            except Exception:
                pass
        in_tok, out_tok = self._usage_of(resp_json if isinstance(resp_json, dict) else {})
        # Successful binary audio (TTS) → stored as its own stats blob so the call
        # view can play it back; other binary bodies stay unstored.
        resp_audio = ((resp.content, ct) if ct.startswith("audio/") and resp.status_code == 200
                      else None)
        elapsed_ms = self._record(req, call, resp.status_code, in_tok, out_tok,
                                  response_text=(resp.text if is_texty else None),
                                  response_audio=resp_audio,
                                  cache=self._cache_of(resp_json if isinstance(resp_json, dict) else {}),
                                  cost=reported_cost((resp_json or {}).get("usage")
                                                     if isinstance(resp_json, dict) else None))
        if call.log_on:
            logger.info(f"← [{self.name}] {req.path} HTTP {resp.status_code} ({elapsed_ms} ms)")
        out = Response(resp.content, status_code=resp.status_code,
                       media_type=resp.headers.get("content-type", "application/json"),
                       headers={**call.rheaders, **_ratelimit_headers(resp.headers)})
        out.parsed_json = resp_json    # internal callers (Responses bridge) reuse this — no re-parse
        return out


# ── NanoGPT OpenAI-compatible text / speech / embeddings ──────────────────────

class NanoGPTTextAdapter(OpenAIAdapter):
    """NanoGPT's three callable catalogs, with dispatch inherited unchanged.

    Discovery is atomic: any failed catalog marks the backend DOWN, never fresh
    with stale speech/embedding routes. A failed refresh clears the catalogs; a pending
    one leaves the last complete snapshot in place (see NanoGPTAdapter.discover).
    """

    type = "nanogpt"
    bills = True
    serves_generation = False
    _CATALOGS = (
        ("text", "/v1/models?detailed=true"),
        ("tts", "/v1/audio-models?type=tts&detailed=true"),
        ("embedding", "/v1/embedding-models"),
    )

    def __init__(self, backend: dict, ctx: AdapterContext):
        super().__init__(backend, ctx)
        self.model_catalogs: dict[str, dict[str, dict]] = {}

    async def discover(self, client: httpx.AsyncClient) -> Capabilities:
        try:
            caps, catalogs = await self._fetch_snapshot(client)
        except BaseException:
            self.model_catalogs = {}
            raise
        self.model_catalogs = catalogs
        return caps

    async def _fetch_snapshot(self, client: httpx.AsyncClient) -> tuple[Capabilities, dict]:
        """The three catalogs → (caps, catalogs), publishing nothing."""
        b = self.backend
        headers = self.ctx.auth_headers(b)
        responses = await asyncio.gather(*(
            client.get(f"{b['url'].rstrip('/')}{path}", headers=headers,
                       timeout=_NANOGPT_DISCOVERY_TIMEOUT)
            for _, path in self._CATALOGS
        ), return_exceptions=True)
        # Settle all three GETs before propagating an error; no orphan poll remains.
        for response in responses:
            if isinstance(response, BaseException):
                raise response
            response.raise_for_status()
        return await asyncio.to_thread(self._parse_snapshot, responses, b)

    @staticmethod
    def _pricing(price, kind: str) -> Optional[dict[str, float]]:
        """Only reported USD token rates; chars/seconds/generations are not tokens."""
        if not isinstance(price, dict) or price.get("currency", "USD") != "USD":
            return None

        def number(value):
            if value is None or isinstance(value, bool):
                return None
            try:
                value = float(value)
            except (TypeError, ValueError):
                return None
            return value if math.isfinite(value) and value >= 0 else None

        if kind == "embedding":
            rate = number(price.get("per_million_tokens"))
            return {"input": rate, "output": 0.0} if rate is not None else None
        if kind != "text" or price.get("unit") != "per_million_tokens":
            return None
        inp, out = number(price.get("prompt")), number(price.get("completion"))
        if inp is None or out is None:
            return None
        result = {"input": inp, "output": out}
        # These explicit NanoGPT field names document PER THOUSAND token units,
        # independently of prompt/completion's per-million unit.
        for key, source in (("cache_read", "cacheReadInputPer1kTokens"),
                            ("cache_write", "cacheWriteInputPer1kTokens")):
            rate = number(price.get(source))
            if rate is not None:
                result[key] = rate * 1000
        return result

    @classmethod
    def _parse_snapshot(cls, responses: list, backend: dict) -> tuple[Capabilities, dict]:
        """Keep original metadata alongside token-only pricing and filtered IDs."""
        models, pricing, context, catalogs = set(), {}, {}, {}
        for (kind, _), response in zip(cls._CATALOGS, responses):
            payload = response.json()
            data = payload.get("data") if isinstance(payload, dict) else payload
            if not isinstance(data, list):
                raise ValueError(f"NanoGPT {kind} catalog has no model list")
            rows, metadata = [], {}
            for model in data:
                if (not isinstance(model, dict) or not isinstance(model.get("id"), str)
                        or not model["id"].strip()):
                    raise ValueError(f"NanoGPT {kind} catalog has an invalid model id")
                if kind == "tts" and not (model.get("capabilities") or {}).get("text_to_speech"):
                    # The public type=tts catalog also returns music/effects.
                    continue
                if kind == "text" and not _is_chat_model(model):
                    # A provider cross-listing media cannot make it chat-routable.
                    continue
                metadata[model["id"]] = model
                model = dict(model)
                price = cls._pricing(model.get("pricing"), kind)
                model["pricing"] = price
                if price is not None:
                    # Keep explicit zero rates; missing rates stay absent/unknown.
                    pricing[model["id"]] = price
                if kind == "embedding":
                    model["context_length"] = model.get("max_tokens")
                rows.append(model)
            # Legacy Together filters apply to TEXT only. Dedicated catalogs list
            # callable speech/embedding APIs, even when TTS is character-priced.
            filters = backend if kind == "text" else {}
            kept = filter_models(extract_models(rows, filters), backend)
            catalogs[kind] = {mid: metadata[mid] for mid in kept}
            models.update(kept)
            context.update({mid: value for mid, value in extract_context(rows).items()
                            if mid in kept})
        pricing = {mid: value for mid, value in pricing.items() if mid in models}
        return Capabilities(models=models, pricing=pricing, context=context), catalogs


# ── Anthropic adapter ─────────────────────────────────────────────────────────
# Claude Code's own protocol, forwarded VERBATIM. Nothing on this path may rewrite
# the body or the stream: `cache_control` breakpoints, thinking signatures and
# fine-grained tool streaming only survive untouched, and without cache
# breakpoints Claude Code re-reads the whole context at full price every turn.
# Concretely, three things that run for every other backend must NOT run here:
# `_StreamNormalizer` (OpenAI-SSE-specific), `apply_reasoning()` (Claude Code sets
# `thinking` itself) and `sampling_defaults`.

_ANTHROPIC_VERSION = "2023-06-01"           # sent only when the client didn't
_OAUTH_BETA = "oauth-2025-04-20"            # required for subscription (setup-token) auth


class AnthropicAdapter(OpenAIAdapter):
    """`type: anthropic` — api.anthropic.com (or a compatible endpoint).

    Reachable ONLY through `/v1/messages`: the credential is normally a personal
    Claude subscription token, and a subscription is licensed for Claude Code, not
    for serving a general-purpose API. Keeping the other endpoints shut is the
    enforcement; the README and the console say the same thing in words.
    Inherits the OpenAI adapter's in-flight/stats/failover bookkeeping and replaces
    exactly what is protocol-specific: auth headers, payload (verbatim), usage
    field names, and the streamed passthrough."""

    type = "anthropic"

    def _subscription(self) -> bool:
        """A subscription (OAuth setup-token) credential rather than an API key."""
        return (self.backend.get("auth_mode") or "subscription") == "subscription"

    def _passthrough(self) -> bool:
        """OAuth belongs to this request's authenticated client, never the backend."""
        return self.backend.get("auth_mode") == "passthrough"

    def _backend_auth(self) -> dict:
        if self._passthrough():
            return {}
        key = self.backend.get("api_key") or ""
        if not key:
            return {}
        if self._subscription():
            # setup-token → OAuth bearer + the beta that unlocks it. The client's own
            # anthropic-beta list is preserved by _prepare and merged in dispatch().
            return {"authorization": f"Bearer {key}"}
        return {"x-api-key": key}

    def _payload(self, req: NormalizedRequest) -> tuple[dict, Optional[str]]:
        """Verbatim, minus the gateway's private `_` keys. No sampling defaults, no
        reasoning rewrite — see the module note above."""
        return {k: v for k, v in req.body.items() if not k.startswith("_")}, None

    def _usage_of(self, resp_json: dict) -> tuple[int, int]:
        """Anthropic names them input_tokens/output_tokens; cache reads and writes
        are input the model processed, so they count toward the input figure the
        console shows (with `_cache_of` breaking that total back down)."""
        u = (resp_json.get("usage") or {}) if isinstance(resp_json, dict) else {}
        in_tok = (int(u.get("input_tokens") or 0) + int(u.get("cache_read_input_tokens") or 0)
                  + int(u.get("cache_creation_input_tokens") or 0))
        return in_tok, int(u.get("output_tokens") or 0)

    def _cache_of(self, resp_json: dict) -> tuple[int, int]:
        """Anthropic reports the cache explicitly — a read costs a tenth of a fresh
        token, a write a quarter more, so the split is what makes a session's cost
        readable."""
        u = (resp_json.get("usage") or {}) if isinstance(resp_json, dict) else {}
        return (int(u.get("cache_read_input_tokens") or 0),
                int(u.get("cache_creation_input_tokens") or 0))

    async def discover(self, client: httpx.AsyncClient) -> Capabilities:
        """Client OAuth discovery is configured-only: there is no client token here.
        Other modes GET /v1/models with configured-model fallback, since stored
        subscription tokens are not guaranteed access to the models endpoint."""
        b = self.backend
        configured = b.get("models") or []
        if isinstance(configured, str):
            configured = [m.strip() for m in configured.split(",") if m.strip()]
        if self._passthrough():
            models = {m.strip() for m in configured if isinstance(m, str) and m.strip()}
            if not models:
                raise ValueError("Anthropic passthrough discovery requires configured models")
            return Capabilities(models=models, pricing={})
        headers = {"anthropic-version": _ANTHROPIC_VERSION, **self._backend_auth()}
        if self._subscription():
            headers["anthropic-beta"] = _OAUTH_BETA
        try:
            resp = await client.get(f"{b['url']}/v1/models", headers=headers,
                                    timeout=_DISCOVERY_TIMEOUT)
            resp.raise_for_status()
            payload = resp.json()
            models = extract_models(payload, b) | set(configured)
            return Capabilities(models=models, pricing={}, metadata=extract_model_metadata(payload))
        except Exception as e:
            if configured:
                logger.info(f"[{self.name}] /v1/models unavailable ({type(e).__name__}) — "
                            f"using the {len(configured)} configured model(s)")
                return Capabilities(models=set(configured), pricing={})
            raise

    async def dispatch(self, req: NormalizedRequest):
        if not req.path.startswith("/v1/messages"):
            # Unreachable through the router (resolve_routes filters this backend out
            # for every other path); explicit so a future caller can't slip past it.
            return _anthropic_error(404, "not_found_error",
                                    f"backend '{self.name}' serves /v1/messages only")
        authorization = ""
        if self._passthrough():
            raw = req.raw
            authorization = raw.headers.get("authorization", "") if raw is not None else ""
            token = authorization[len("Bearer "):]
            if (not getattr(getattr(raw, "state", None), "gw_oauth_passthrough", False)
                    or not authorization.startswith("Bearer sk-ant-oat")
                    or len(token) <= len("sk-ant-oat")
                    or any(c.isspace() for c in token)):
                return _anthropic_error(
                    401, "authentication_error",
                    "Anthropic passthrough requires client OAuth (Bearer sk-ant-oat...) "
                    "and separate authenticated x-ai-hub-key")
        call = self._prepare(req)                  # claims the in-flight slot
        if authorization:
            call.headers["authorization"] = authorization
        # Preserve the client's betas; OAuth needs its own beta exactly once even
        # when the caller surrounds its existing entry with whitespace.
        if self._subscription() or self._passthrough():
            betas = [b.strip() for b in (call.headers.get("anthropic-beta") or "").split(",")
                     if b.strip()]
            if _OAUTH_BETA not in betas:
                betas.append(_OAUTH_BETA)
            call.headers["anthropic-beta"] = ",".join(betas)
        call.headers.setdefault("anthropic-version", _ANTHROPIC_VERSION)
        call.headers.pop("accept-encoding", None)  # httpx re-negotiates its own
        if req.body.get("stream"):
            return await self._dispatch_stream_raw(req, call)
        return await self._dispatch_once(req, call)

    async def _dispatch_stream_raw(self, req: NormalizedRequest, call: _Call) -> Response:
        """Byte-for-byte SSE passthrough. The gateway only READS along (usage for
        stats); it never rewrites an event, so thinking signatures and partial tool
        JSON reach Claude Code exactly as Anthropic sent them."""
        ctx = self.ctx
        client_cm = _pooled_client(ctx)
        client = None
        try:
            payload = self._encode(call, call.fwd)
            client = await client_cm.__aenter__()
            stream_cm = client.stream("POST", call.url, content=payload,
                                      headers=call.headers, timeout=_CHAT_TIMEOUT)
            resp = await stream_cm.__aenter__()
        except BaseException:
            if client is not None:
                await client_cm.__aexit__(None, None, None)
            self._finish(call)
            raise
        if call.log_on:
            logger.info(f"← [{self.name}] {req.path} HTTP {resp.status_code} "
                        f"(stream open, {(time.monotonic() - call.started):.2f}s)")
        if resp.status_code >= 400:
            try:
                err = await resp.aread()
            finally:
                await stream_cm.__aexit__(None, None, None)
                await client_cm.__aexit__(None, None, None)
                self._finish(call)
            self._record(req, call, resp.status_code, 0, 0,
                         response_text=err.decode("utf-8", "ignore"))
            return Response(content=err, status_code=resp.status_code,
                            media_type=resp.headers.get("content-type"),
                            headers={**call.rheaders, **_ratelimit_headers(resp.headers)})

        counted = {"in": 0, "out": 0, "read": 0, "write": 0, "text": [], "error": False}

        def sniff(raw: str) -> None:
            """Read usage + text off the passing events (stats only). The cache
            figures ride in `message_start`'s usage — the very numbers that say
            whether a long Claude Code session is still being served cheaply."""
            for line in raw.split("\n"):
                if not line.startswith("data:"):
                    continue
                try:
                    obj = json.loads(line[5:].strip())
                except Exception:
                    continue
                if not isinstance(obj, dict):
                    continue
                if obj.get("type") == "error":      # Anthropic's in-band failure event
                    counted["error"] = True
                u = obj.get("usage") or (obj.get("message") or {}).get("usage") or {}
                if u:
                    counted["in"] = max(counted["in"], self._usage_of({"usage": u})[0])
                    counted["out"] = max(counted["out"], int(u.get("output_tokens") or 0))
                    read, write = self._cache_of({"usage": u})
                    counted["read"] = max(counted["read"], read)
                    counted["write"] = max(counted["write"], write)
                d = obj.get("delta") or {}
                if d.get("type") == "text_delta" and d.get("text"):
                    counted["text"].append(d["text"])

        def release(status: int) -> None:
            self._finish(call)
            if counted["error"] and status in (200, 499):   # the backend failed, in-band
                status = 502
            self._record_end(req, call, status, counted["in"], counted["out"],
                             response_text="".join(counted["text"]) or None,
                             cache=(counted["read"], counted["write"]))
        end = _StreamEnd(stream_cm, client_cm, release)

        async def generate():
            buf = ""
            status = resp.status_code
            try:
                async for chunk in resp.aiter_bytes():
                    buf += chunk.decode("utf-8", "ignore")
                    while "\n" in buf:
                        line, buf = buf.split("\n", 1)
                        sniff(line)
                    yield chunk                       # verbatim, always
            except BaseException as e:
                status = _stream_end_status(e)
                if status != 502:                  # the CLIENT left — nobody to tell
                    raise
                # The only bytes the gateway ever adds to this stream: the upstream is
                # gone, so there is no verbatim left to preserve. A blank line first
                # closes a half-received event, so ours is parsed on its own.
                logger.warning(f"✗ [{self.name}] {_upstream_drop_msg(e)} (mid-stream)")
                yield (b"\n\n" if buf else b"") + _sse_anthropic_error(e)
            finally:
                await end(status)

        return StreamingResponse(_StreamBody(generate(), end), media_type="text/event-stream",
                                 headers=call.rheaders)


# ── ComfyUI adapter ───────────────────────────────────────────────────────────
# A focused async port of anima-verse's ComfyUIBackend (text2img path). Workflows
# are stored API-format JSON whose injectable knobs are *named Primitive nodes*
# (by `_meta.title`) with class-based fallbacks. Dispatch is submit → poll → view.

_MIME_BY_EXT = {
    ".png": ("image/png", "image"), ".jpg": ("image/jpeg", "image"),
    ".jpeg": ("image/jpeg", "image"), ".webp": ("image/webp", "image"),
    ".gif": ("image/gif", "image"), ".mp4": ("video/mp4", "video"),
    ".webm": ("video/webm", "video"), ".wav": ("audio/wav", "audio"),
    ".mp3": ("audio/mpeg", "audio"), ".flac": ("audio/flac", "audio"),
    # 3D artifacts (Trellis/rigging workflows) — kind "file" renders as download
    ".glb": ("model/gltf-binary", "file"), ".gltf": ("model/gltf+json", "file"),
    ".obj": ("model/obj", "file"), ".fbx": ("application/octet-stream", "file"),
    ".ply": ("application/octet-stream", "file"), ".stl": ("model/stl", "file"),
    # Meshy target formats beyond the ComfyUI set — without them a delivered mesh
    # falls through to the ("application/octet-stream", "image") default and would be
    # stored/rendered as an IMAGE.
    ".usdz": ("model/vnd.usdz+zip", "file"), ".3mf": ("model/3mf", "file"),
}
# Labels ONLY — deliberately not in _MIME_BY_EXT, which is also the set of bare string
# paths _view_params fetches (and the RunPod worker's ARTIFACT_EXTS): adding `.json`
# there would start delivering every JSON path a custom node reports. These files
# already arrive by dict item or output glob (MotionBricks: a .bvh clip + .json sidecar
# per variant); without a label they were stored as IMAGES and /ui drew broken <img>s.
_LABEL_ONLY_EXT = {
    ".bvh": ("application/octet-stream", "file"), ".json": ("application/json", "file"),
    ".txt": ("text/plain", "file"),
}


def _mime_and_kind(filename: str) -> tuple[str, str]:
    ext = os.path.splitext(filename)[1].lower()
    return _MIME_BY_EXT.get(ext) or _LABEL_ONLY_EXT.get(ext, ("application/octet-stream", "image"))


def _image_dims(b: bytes) -> Optional[tuple]:
    """(width, height) from a PNG, baseline-JPEG or WebP header, else None. Enough to
    catch the 2x2 dummy — no image library needed. None means "format not recognised"
    (unknown ≠ absent — the caller tracks image PRESENCE separately)."""
    if b[:8] == b"\x89PNG\r\n\x1a\n" and len(b) >= 24:
        w, h = struct.unpack(">II", b[16:24])
        return int(w), int(h)
    if b[:2] == b"\xff\xd8":                          # JPEG: scan for a SOF marker
        i = 2
        while i + 9 < len(b):
            if b[i] != 0xFF:
                i += 1
                continue
            marker = b[i + 1]
            if marker in (0xC0, 0xC1, 0xC2, 0xC3):
                h, w = struct.unpack(">HH", b[i + 5:i + 9])
                return int(w), int(h)
            if marker in (0xD8, 0xD9) or 0xD0 <= marker <= 0xD7:
                i += 2
                continue
            i += 2 + struct.unpack(">H", b[i + 2:i + 4])[0]
    if b[:4] == b"RIFF" and b[8:12] == b"WEBP" and len(b) >= 20:   # WebP (VP8/VP8L/VP8X)
        fmt = b[12:16]
        if fmt == b"VP8X" and len(b) >= 30:          # extended: 24-bit width-1/height-1
            w = 1 + int.from_bytes(b[24:27], "little")
            h = 1 + int.from_bytes(b[27:30], "little")
            return w, h
        if fmt == b"VP8 " and len(b) >= 30:          # lossy: 14-bit dims after the start code
            return (int.from_bytes(b[26:28], "little") & 0x3FFF,
                    int.from_bytes(b[28:30], "little") & 0x3FFF)
        if fmt == b"VP8L" and len(b) >= 25:          # lossless: 14-bit dims packed after the 0x2f sig
            bits = int.from_bytes(b[21:25], "little")
            return (bits & 0x3FFF) + 1, ((bits >> 14) & 0x3FFF) + 1
    return None


def glb_chunks(data: bytes) -> Optional[tuple]:
    """Walk a glTF-binary into `(json-dict, BIN-bytes-or-None)`, or None if `data`
    isn't a parseable GLB. `bin` is None when the file carries no BIN chunk (buffer 0
    is external). The shared pure leaf under `_glb_info` (delivery validation) and
    `previewanim` (idle preview) — no gateway state, importable by either."""
    try:
        if data[:4] != b"glTF" or len(data) < 20:
            return None
        off, json_chunk, bin_chunk = 12, None, None
        while off + 8 <= len(data):
            clen, ctype = struct.unpack_from("<I4s", data, off)
            body = data[off + 8: off + 8 + clen]
            if ctype == b"JSON":
                json_chunk = body
            elif ctype == b"BIN\x00":
                bin_chunk = body
            off += 8 + clen                          # chunkLength already includes padding
        if json_chunk is None:
            return None
        return json.loads(json_chunk), bin_chunk
    except Exception:
        return None


def _glb_info(data: bytes) -> Optional[dict]:
    """Parse a GLB (via `glb_chunks`) into `{texture_dims:[(w,h),…], embedded_images:int,
    mixamorig_joints:int, skins:int, meshes:int}`, or None if `data` isn't a parseable
    glTF-binary. Backs the delivery validation (2x2 dummy, 52-joint mixamorig skin,
    embedded texture present)."""
    parsed = glb_chunks(data)
    if parsed is None:
        return None
    try:
        gltf, bin_chunk = parsed
        bufviews = gltf.get("bufferViews") or []
        dims, embedded_images = [], 0
        for im in (gltf.get("images") or []):
            bv_i = im.get("bufferView")
            if bv_i is None or bin_chunk is None or bv_i >= len(bufviews):
                continue
            embedded_images += 1                     # an embedded texture IS present…
            bv = bufviews[bv_i]
            start = bv.get("byteOffset", 0)
            # …readable dims are a bonus (2x2-dummy check): a 64 KB window clears a
            # large EXIF/ICC preamble before a JPEG SOF; an unrecognised format (KTX2,
            # …) yields no dims but still counts as present above.
            head = bin_chunk[start: start + min(bv.get("byteLength", 0), 65536)]
            wh = _image_dims(head)
            if wh:
                dims.append(wh)
        joints = sum(1 for n in (gltf.get("nodes") or [])
                     if str(n.get("name", "")).lower().startswith("mixamorig"))
        return {"texture_dims": dims, "embedded_images": embedded_images,
                "mixamorig_joints": joints, "skins": len(gltf.get("skins") or []),
                "meshes": len(gltf.get("meshes") or [])}
    except Exception:
        return None


def _is_dummy(dims) -> bool:
    """True when a GLB's readable embedded-texture dims are ALL the tell-tale ≤2 px
    export-node stub (the known bug). Empty/None dims (no readable image) → not a
    positive dummy verdict — presence is judged separately (`embedded_images`)."""
    return bool(dims) and max(max(w, h) for w, h in dims) <= 2


def _check_glb_not_dummy(blobs) -> None:
    """Safety net for the flat/single-file modes: a GLB whose ONLY embedded texture
    is the 2x2 dummy is the known texture-export node bug, not a result — fail the
    job clearly (raises → final content error, never retried across backends).
    Case mode runs the fuller _validate_delivery instead."""
    for b in blobs:
        if b.mime != "model/gltf-binary":
            continue
        info = _glb_info(b.data)
        dims = info["texture_dims"] if info else None
        if _is_dummy(dims):
            w, h = dims[0]
            raise RuntimeError(f"GLB '{b.name or 'output'}' carries only a {w}x{h} dummy texture "
                               "(known texture-export node bug) — no real texture was embedded; "
                               "treated as a failed generation")


_SIZE_LIMIT_MB = 30                                  # web-suitability guideline (warn, not fail)


def normalize_delivery(blobs: list, rig: Optional[str],
                       texture_format: Optional[str] = None) -> None:
    """Fix known mesh-pipeline artifacts IN PLACE, before validation.

    generic (FBX + separate texture PNGs): the bake writes the textures
    V-flipped relative to the FBX UVs — a native consumer (the /ui preview,
    the 3D client, a DCC import) sees the mapping mirrored; only GL-style
    loaders that flip images on upload happen to render it right. The gateway
    is the ONE place that corrects this, so every consumer renders the pair
    as delivered, without client-side compensation. All PNGs of a generic
    delivery share the FBX's UV set (basecolor, metallic, …), so all are
    flipped. A blob flag guards against double application when a delivery is
    normalized more than once.
    A failed normalize delivers the original bytes instead of failing the job.

    `texture_format="jpeg"` (alias Output option) additionally transcodes the
    flipped texture PNGs to JPEG (quality 90) in the same decode pass —
    ComfyUI has no JPEG export, so the gateway is the one place to shrink a
    multi-MB bake for delivery. A texture with a REAL alpha channel keeps PNG
    (JPEG has none). The FBX references its texture by a temp path anyway
    (clients re-bind by delivered name), so the extension change is safe.
    """
    if rig != "generic":
        return
    for b in blobs:
        if getattr(b, "_normalized", False):
            continue
        if not (b.name or "").lower().endswith(".png"):
            continue
        try:
            import io
            from PIL import Image
            img = Image.open(io.BytesIO(b.data)).transpose(Image.FLIP_TOP_BOTTOM)
            fmt = "PNG"
            if (texture_format or "").lower() in ("jpg", "jpeg"):
                if img.mode == "P" and "transparency" in img.info:
                    img = img.convert("RGBA")
                translucent = ("A" in img.getbands()
                               and img.getchannel("A").getextrema()[0] < 255)
                if not translucent:
                    img = img.convert("RGB")
                    fmt = "JPEG"
            buf = io.BytesIO()
            img.save(buf, format=fmt, **({"quality": 90} if fmt == "JPEG" else {}))
            b.data = buf.getvalue()
            if fmt == "JPEG":
                b.name = b.name[:-len(".png")] + ".jpg"
                b.mime = "image/jpeg"
            b._normalized = True
        except Exception as e:
            logger.warning(f"normalize_delivery: texture normalize failed for "
                           f"'{b.name}' — delivering as produced: {e}")


def _delivered_names(blobs: list) -> str:
    """What actually arrived, for a failure message. "no GLB was delivered" on its
    own sends you into the backend's ComfyUI history to find out what the node
    DID produce — measured 2026-09-02: a Trellis2→mesh-mia chain shipped
    `<name>_mia.fbx`, because MIAAutoRig reports only the FBX while writing a
    same-stem .glb beside it (what `output_ext` exists for)."""
    return ", ".join((b.name or "?") for b in blobs) or "nothing"


def validate_delivery(blobs: list, rig: Optional[str]) -> list:
    """Gate a case-mode delivery before reporting success (returns warnings; raises
    on hard failure). Per the character-model spec:
    - mixamo (humanoid): a valid GLB with a mixamorig skin and a real embedded
      texture; a 2x2 texture is the known node bug → fail.
    - generic (non-humanoid): a rigged FBX AND its basecolor PNG (the FBX only
      references the texture by a temp path, so the PNG must ship with it).
    - both: files over ~30 MB warn (web-suitability guideline, not a hard fail).
    Orientation/scale are the client's to normalise — not checked."""
    warnings = []
    for b in blobs:
        mb = len(b.data) / (1024 * 1024)
        if mb > _SIZE_LIMIT_MB:
            warnings.append(f"{b.name} is {mb:.0f} MB (> {_SIZE_LIMIT_MB} MB guideline)")
    if rig == "mixamo":
        glb = next((b for b in blobs if b.mime == "model/gltf-binary"), None)
        if glb is None:
            hint = (" — a rigger that reports only its FBX usually writes a same-stem "
                    ".glb beside it: set the alias's deliver file type to 'glb'"
                    if any((b.name or "").lower().endswith(".fbx") for b in blobs) else "")
            raise RuntimeError(f"humanoid (mixamo) result: no GLB was delivered "
                               f"(delivered: {_delivered_names(blobs)}){hint}")
        info = _glb_info(glb.data)
        if info is None:
            raise RuntimeError(f"humanoid result '{glb.name}': not a valid GLB")
        if info["skins"] == 0 or info["mixamorig_joints"] == 0:
            raise RuntimeError(f"humanoid result '{glb.name}': no mixamorig skin "
                               f"(skins={info['skins']}, mixamorig joints={info['mixamorig_joints']})")
        if info["embedded_images"] == 0:             # presence is separate from readable dims:
            raise RuntimeError(f"humanoid result '{glb.name}': no embedded texture")
        if _is_dummy(info["texture_dims"]):          # a WebP/KTX2 texture is present but may be unreadable
            raise RuntimeError(f"humanoid result '{glb.name}': embedded texture is a 2x2 dummy "
                               "(known node bug) — no result")
        if info["mixamorig_joints"] < 50:
            warnings.append(f"{glb.name}: {info['mixamorig_joints']} mixamorig joints (expected ~52)")
    elif rig == "generic":
        fbx = next((b for b in blobs if (b.name or "").lower().endswith(".fbx")), None)
        png = next((b for b in blobs if (b.mime or "").startswith("image/")), None)
        if fbx is None:
            raise RuntimeError(f"non-humanoid (generic) result: no rigged FBX was delivered "
                               f"(delivered: {_delivered_names(blobs)})")
        if not (fbx.data[:23].find(b"Kaydara FBX") != -1 or fbx.data[:4] == b"; FB"):
            warnings.append(f"{fbx.name}: does not look like an FBX (magic missing)")
        if png is None:
            raise RuntimeError(f"non-humanoid (generic) result: no basecolor PNG — the FBX only "
                               f"references its texture by a temp path, so the PNG must ship with it "
                               f"(delivered: {_delivered_names(blobs)})")
    return warnings


def _view_params(item) -> Optional[tuple]:
    """Map ONE item from a ComfyUI output list to (filename, /view params), or
    None when it isn't a fetchable file. Two shapes seen in the wild:

    - dict `{filename, subfolder?, type?}` — core save nodes (SaveImage/Video/…).
    - str absolute/relative PATH — custom nodes emit the on-disk path instead
      (UniRig's `fbx_file`: '/…/ComfyUI/output/x_mia.fbx'; Preview3D's `result`).
      ComfyUI still serves it via /view by basename; the dir before an
      output/temp/input segment becomes the subfolder + type. Only paths with a
      known artifact extension are taken, so booleans/status strings are ignored."""
    if isinstance(item, dict):
        fn = item.get("filename")
        if not fn:
            return None
        view = {"filename": fn, "type": item.get("type", "output")}
        if item.get("subfolder"):
            view["subfolder"] = item["subfolder"]
        return fn, view
    if isinstance(item, str) and item:
        p = item.replace("\\", "/")
        if os.path.splitext(p)[1].lower() not in _MIME_BY_EXT:   # not a recognised artifact
            return None
        # Default when no output/temp/input segment names the dir type: an absolute
        # path is reduced to its basename (best guess — /view can't take its dirs),
        # but a RELATIVE path is already output-relative, so its dirs are the subfolder.
        typ = "output"
        rel = p.rsplit("/", 1)[-1] if (p.startswith("/") or ":" in p.split("/", 1)[0]) else p
        for t in ("output", "temp", "input"):
            i = p.rfind(f"/{t}/")
            if i != -1:
                typ, rel = t, p[i + len(t) + 2:]
                break
        fn = rel.rsplit("/", 1)[-1]
        sub = rel[:len(rel) - len(fn)].strip("/")
        view = {"filename": fn, "type": typ}
        if sub:
            view["subfolder"] = sub
        return fn, view
    return None


_PROGRESS_TICK_S = 1.0   # live progress re-computed this often while the feed is silent
_HW_SAMPLE_S = 2.0       # VRAM probe (/system_stats) at most this often while a prompt runs
_WS_READY_WAIT_S = 2.0   # how long the submit waits for the progress socket to connect


def _node_titles(wf: dict) -> dict:
    """node id → what a person calls it: the workflow's own title, else the class."""
    return {str(nid): str((n.get("_meta") or {}).get("title") or n.get("class_type") or nid)
            for nid, n in (wf or {}).items() if isinstance(n, dict)}


def _comfy_prompt_error(status: int, text: str, wf: dict, mapping: dict) -> str:
    """Human-readable ComfyUI /prompt rejection. Raw node_errors name only node ids —
    meaningless in the console, where everything is wired by node TITLE. Each error
    line therefore carries the node's title, class, field, the REQUEST PARAM mapped
    onto that field (the thing the user actually typed), and the received value.
    Falls back to the raw body when the payload shape is unknown."""
    try:
        err = json.loads(text or "")
        node_errors = err.get("node_errors") or {}
    except (ValueError, AttributeError):
        return f"ComfyUI /prompt HTTP {status}: {text}"
    lines = []
    for nid, ne in node_errors.items():
        node = (wf or {}).get(str(nid)) or {}
        title = (node.get("_meta") or {}).get("title") or ""
        cls = ne.get("class_type") or node.get("class_type") or "?"
        where = f"node {nid} “{title}”" if title else f"node {nid}"
        for e in ne.get("errors") or []:
            extra = e.get("extra_info") or {}
            fldn = extra.get("input_name") or ""
            param = next((p for p, m in (mapping or {}).items()
                          if str((m or {}).get("node")) == str(nid) and (m or {}).get("field") == fldn), None)
            via = f" ← request param '{param}'" if param else ""
            recv = extra.get("received_value")
            recv_s = f" (received {recv!r})" if recv is not None else ""
            lines.append(f"{where} ({cls}).{fldn}{via}: {e.get('message', 'error')}{recv_s}")
    # status 200 = ComfyUI ACCEPTED the prompt and only flagged individual nodes, so it
    # is not a rejection: saying "HTTP 200" or "rejected" would both mislead.
    accepted = status == 200
    where = "queued with unrunnable nodes" if accepted else f"HTTP {status}"
    if not lines:
        msg = (err.get("error") or {}).get("message") or text
        return f"ComfyUI /prompt {where}: {msg}"
    head = (err.get("error") or {}).get("message") or ("workflow incomplete" if accepted
                                                       else "prompt rejected")
    return f"ComfyUI {head} ({where}): " + " · ".join(lines)


def _node_by_title(wf: dict, title: str) -> Optional[str]:
    t = title.lower()
    for nid, node in wf.items():
        if node.get("_meta", {}).get("title", "").lower() == t:
            return nid
    return None


_FINAL_TITLES = ("output_final", "Output")           # image workflows / mesh convention


def _preview_consumer(wf: dict, nid: str) -> Optional[str]:
    """The `Preview*` node (Preview3D, …) that consumes node `nid`'s output, if any.
    Links are `[<source-node-id>, <slot>]` in an input value."""
    for cid in sorted(wf, key=lambda n: (len(n), n)):
        if not str((wf[cid] or {}).get("class_type") or "").startswith("Preview"):
            continue
        for v in ((wf[cid] or {}).get("inputs") or {}).values():
            if isinstance(v, list) and v and str(v[0]) == str(nid):
                return cid
    return None


def final_output_node(wf: dict) -> Optional[str]:
    """The node whose `/history` outputs ARE the workflow's main result — the
    delivery node. Found by title: `output_final` (image workflows) or `Output`
    (the mesh convention, see sample_comfyui_workflows/README.md — the export that
    writes `<name>.<ext>` next to intermediates like `<name>_whitemesh.glb`).

    One redirect on top: the mesh export classes (`Trellis2ExportMesh`,
    `Hy3D21ExportMesh`) return a bare tuple and NO `ui` dict, so despite
    OUTPUT_NODE=True they never appear in `/history.outputs` — measured on
    k12-gpu. Their file reaches the client through the `Preview3D` node that
    consumes them, so a Preview consumer of the titled node becomes the delivery
    node (trellis2_high 82→83, low 100→101, Pixal3D 312→317, hunyuan3d 50→51,
    mesh-shrink 30→31). Core save nodes carry their own `ui` dict and have no
    such consumer, so they stay themselves (triposplat's SaveGLB 107).

    Backs the auto delivery mode and the registration pre-fill; None when the
    workflow declares neither title."""
    for t in _FINAL_TITLES:
        nid = _node_by_title(wf, t)
        if nid is not None:
            return _preview_consumer(wf, nid) or nid
    return None


def _node_by_class(wf: dict, class_type: str) -> Optional[str]:
    for nid, node in wf.items():
        if node.get("class_type") == class_type:
            return nid
    return None


def _clip_nodes(wf: dict, want: str) -> Optional[str]:
    """Positive/negative CLIPTextEncode by title hint, falling back to order
    (first = positive, second = negative)."""
    found = []
    for nid, node in wf.items():
        if node.get("class_type") == "CLIPTextEncode":
            title = node.get("_meta", {}).get("title", "").lower()
            if want == "positive" and ("positive" in title or "prompt" in title):
                return nid
            if want == "negative" and "negative" in title:
                return nid
            found.append(nid)
    if want == "positive":
        return found[0] if found else None
    return found[1] if len(found) > 1 else None


_IMG_LOADER_CLASSES = ("LoadImage", "LoadAndResizeImage", "LoadImageMask")
PLACEHOLDER_SENTINEL = "__gw_placeholder__"          # fixed-binding value → upload + use an 8×8 image
# The removed "playground upload (8×8 if empty)" pin. Nothing ever supplied that upload,
# so such a pin always ran on the placeholder; a request image belongs in an image SLOT
# of the mapping. Stored pins are rewritten at startup (migrate_upload_pins); the
# resolver still reads a leftover as the placeholder rather than sending the raw string.
LEGACY_UPLOAD_SENTINEL = "__gw_upload__"


def migrate_upload_pins(cands: list) -> int:
    """Rewrite LEGACY_UPLOAD_SENTINEL pins to PLACEHOLDER_SENTINEL in place (what they
    did at run time anyway); returns how many were rewritten."""
    n = 0
    for c in cands or []:
        for b in (c or {}).get("fixed") or []:
            if b.get("value") == LEGACY_UPLOAD_SENTINEL:
                b["value"] = PLACEHOLDER_SENTINEL
                n += 1
    return n


def is_img_loader_class(cls) -> bool:
    """Image-loader detection: the known core classes plus any class whose name
    carries 'LoadImage' — custom node packs bring their own loaders (Trellis2's
    Trellis2LoadImageWithTransparency) that must behave like LoadImage: upload
    slot in playground/mapping, placeholder/required empty handling."""
    return cls in _IMG_LOADER_CLASSES or "loadimage" in str(cls or "").lower()


def is_image_field(wf: dict, node: str) -> bool:
    """True if a mapped node is an image-loader (its request field takes an uploaded
    image, not a scalar). Drives the per-field file inputs in the playground."""
    return is_img_loader_class((wf or {}).get(node, {}).get("class_type"))


_AUDIO_LOADER_CLASSES = ("LoadAudio", "VHS_LoadAudioUpload")
_AUDIO_ACCEPT = ("wav", "flac", "mp3", "ogg")


def is_audio_loader_class(cls) -> bool:
    """True for ComfyUI input-dir audio loaders (LoadAudio, VHS_LoadAudioUpload, …)
    that expect a bare filename inside ComfyUI/input/ — like LoadImage — rather than
    an absolute filesystem path. Path loaders (*LoadAudioPath, VHS_LoadAudio) stay False."""
    s = str(cls or "")
    low = s.lower()
    if s in _AUDIO_LOADER_CLASSES:
        return True
    return "loadaudio" in low and "path" not in low and low != "vhs_loadaudio"


def _is_audio_file_param(wf: dict, param: str, m: Optional[dict]) -> bool:
    """True when a mapped file param carries audio (for `files[].accept` and TTS
    voice-override detection), never true for mesh/rig paths."""
    m = m or {}
    cls = str(((wf or {}).get(m.get("node")) or {}).get("class_type") or "")
    if is_audio_loader_class(cls) or "audio" in cls.lower():
        return True
    for raw in (param, m.get("label"), m.get("field")):
        s = str(raw or "").lower()
        if any(tok in s for tok in ("audio", "voice", "speaker", "speech", "wav")):
            return True
    return False


_WF_FILE_CACHE: dict = {}                    # path -> ((mtime_ns, size), workflow)


def cand_workflow(cand: Optional[dict]) -> Optional[dict]:
    """The workflow a ComfyUI candidate RUNS, read the way ComfyUIAdapter._workflow_for
    reads it: the stored `workflow_json` when there is one, else the `workflow` FILE
    (a config alias names its workflow by path and has no JSON at all). None when
    neither is determinable — callers must then not judge by an empty workflow: reading
    `{}` as "this alias has no image slots" dropped every reference image of a
    path-workflow alias while the adapter would have matched them. READ-ONLY result
    (cached per path + mtime)."""
    cand = cand or {}
    wj = cand.get("workflow_json")
    if wj is not None:
        return wj
    path = str(cand.get("workflow") or "").strip()
    if not path:
        return None
    try:
        st = os.stat(path)
        sig = (st.st_mtime_ns, st.st_size)
        hit = _WF_FILE_CACHE.get(path)
        if hit and hit[0] == sig:
            return hit[1]
        with open(path) as f:
            wf = json.load(f)
    except (OSError, ValueError):
        return None
    if not isinstance(wf, dict):
        return None
    _WF_FILE_CACHE[path] = (sig, wf)
    return wf


def image_params(wf: dict, mapping: dict) -> list:
    """Request params whose target node is an image loader → rendered as uploads and
    filled per-field (uploaded file, else an 8×8 placeholder)."""
    return [p for p, m in (mapping or {}).items() if is_image_field(wf, (m or {}).get("node"))]


# Workflow fields that take a path to a client file. A mapped node is a plain
# Primitive/string node either way, so the workflow itself never says "this is a
# file" — the NAME is the only signal there is.
_FILE_FIELDS = ("file_path", "mesh_path", "path", "filename", "file", "audio",
                "reference_audio")


def is_file_param(param: str, m: Optional[dict]) -> bool:
    """A mapped NON-image param that takes a client file (a mesh): its public name ends in
    `path` or IS a file field name, or the workflow field is one (_FILE_FIELDS). Heuristic
    on purpose — the mapping has no kind flag, and every rig/shrink alias in the wild names
    it `input_mesh_path`. Deliberately NOT "mesh anywhere in the name": `mesh_format: glb`,
    `remesh_mode: quad` and `mesh_cluster_smooth_strength` are settings, which that rule
    rendered as file uploads and refused as backend paths. Never true for image loaders
    (the caller checks is_image_field first)."""
    names = {(param or "").lower(), ((m or {}).get("label") or "").lower()}
    if any((n.endswith("path") or n in _FILE_FIELDS) for n in names if n):
        return True
    return ((m or {}).get("field") or "").lower() in _FILE_FIELDS


_PATHISH_EXT = re.compile(r"\.[A-Za-z][A-Za-z0-9]{0,5}$")


def looks_like_path(v) -> bool:
    """A client string that NAMES a file: a separator, a home-relative start, or a file
    extension (a bare `other.glb` resolves in ComfyUI's input dir, where every job's
    uploads live). Not a path: `quad`, `glb`, `v1.0-20240301` — enum words and tags a
    file-NAMED param may still legitimately carry."""
    if not isinstance(v, str):
        return False
    v = v.strip()
    return bool(v) and ("/" in v or "\\" in v or v.startswith("~")
                        or bool(_PATHISH_EXT.search(v)))


def file_params(wf: dict, mapping: dict) -> list:
    """Mapped params rendered as file uploads: not an image loader, and is_file_param.
    Deliberately NOT part of public_fields' `images` list — that schema means images
    (the API carries these under `files`, with no placeholder/empty-mode semantics)."""
    return [p for p, m in (mapping or {}).items()
            if not is_image_field(wf, (m or {}).get("node")) and is_file_param(p, m)]


def slot_empty_mode(m: dict) -> str:
    """What a mapped image slot does when the request sends no image for it:
    'placeholder' (8×8 black, the default) · 'required' (no fallback → ComfyUI errors
    if it is missing) · 'disable' (drop the loader node, any link to it, and the dead
    branch behind it — every node that REQUIRED that input, see _prune_branch — so an
    OPTIONAL downstream input runs without this image). Reads the `on_empty` field,
    falling back to the legacy `no_placeholder` boolean."""
    mode = (m or {}).get("on_empty")
    if mode in ("placeholder", "required", "disable"):
        return mode
    return "required" if (m or {}).get("no_placeholder") else "placeholder"


def prompt_max_chars(cand: dict) -> Optional[int]:
    """The prompt character limit a candidate's backend enforces, None = unknown. Only a
    cloud kind whose catalog states one implements `<kind>.prompt_max_chars` (Venice);
    a ComfyUI workflow and every other vendor answer None — never a guess. Cheap (no
    workflow read): `/v1/models` asks it for every media id."""
    k = cloud_kind(cand)
    fn = getattr(cloud_module(k), "prompt_max_chars", None) if k else None
    return fn(cand) if fn else None


_MING_DEFAULT_LANGUAGES = [
    "German", "English", "Chinese", "French", "Spanish",
    "Japanese", "Korean", "Italian", "Portuguese", "Russian",
]
_ENGLISH_LANG_NAMES = frozenset({
    "arabic", "bengali", "bulgarian", "cantonese", "catalan", "chinese", "croatian",
    "czech", "danish", "dutch", "english", "estonian", "finnish", "french", "german",
    "greek", "hebrew", "hindi", "hungarian", "indonesian", "italian", "japanese",
    "korean", "latvian", "lithuanian", "malay", "mandarin", "norwegian", "persian",
    "polish", "portuguese", "romanian", "russian", "serbian", "slovak", "slovenian",
    "spanish", "swedish", "thai", "turkish", "ukrainian", "urdu", "vietnamese",
})
_LANG_SENTINELS = frozenset({"", "auto", "none", "default", "all", "multilingual"})
_VOICE_SENTINELS = ("", "None", "none", "off", "Off", "custom", "Custom",
                    "clone", "Clone", "reference", "Reference")
_VOICE_SENTINELS_LOWER = frozenset(s.lower() for s in _VOICE_SENTINELS)
_TTS_TEXT_PARAMS = ("text", "input", "prompt", "script", "tts_text", "transcript")
_TTS_LANG_PARAMS = ("language", "lang", "language_code", "lang_code", "language_type", "target_language")
_TTS_VOICE_PARAMS = ("voice", "voice_id", "speaker", "speaker_name", "voice_name",
                     "preset_voice", "voice_preset")
_TTS_REF_TEXT_PARAMS = ("reference_text", "ref_text", "prompt_text", "reference_transcript",
                        "ref_transcript", "audio_text", "transcript")
_TTS_SPEED_PARAMS = ("speed", "speaking_rate", "speech_rate", "rate", "tempo",
                     "speed_factor", "voice_speed")
_TTS_STYLE_PARAMS = ("instruction", "instructions", "style", "style_prompt",
                     "style_instruction", "style_instructions", "prompt", "emotion",
                     "emotion_prompt", "instruct", "voice_instruction", "delivery")
_TTS_AUDIO_SLOTS = ("reference_audio", "input_audio", "ref_audio", "speaker_audio",
                    "voice_audio", "prompt_audio", "audio")
_KOKORO_LANG_PREFIX = {"a": "en", "b": "en", "e": "es", "f": "fr", "h": "hi",
                       "i": "it", "j": "ja", "p": "pt", "z": "zh"}


def _is_ming_tts(alias: str, wf: dict, cand: dict) -> bool:
    hay = " ".join([
        str(alias or ""),
        str((cand or {}).get("model") or ""),
        *(str(n.get("class_type") or "") for n in (wf or {}).values() if isinstance(n, dict)),
    ]).lower()
    return "ming" in hay


def _is_zonos_tts(alias: str, wf: dict, cand: dict) -> bool:
    hay = " ".join([
        str(alias or ""),
        str((cand or {}).get("model") or ""),
        *(str(n.get("class_type") or "") for n in (wf or {}).values() if isinstance(n, dict)),
    ]).lower()
    return "zonos" in hay


def _downstream_targets(wf: dict, node: str, max_hops: int = 2) -> list[tuple[str, str]]:
    """Follow outgoing links `[node, slot]` in `wf` up to `max_hops` and yield
    `(target_node_id, target_field)` pairs — lets a mapped PrimitiveString/Float inherit
    combo choices and numeric bounds from the TTS/sampler node it feeds."""
    out: list[tuple[str, str]] = []
    frontier = [str(node)]
    seen = {str(node)}
    for _ in range(max_hops):
        nxt: list[str] = []
        for src in frontier:
            for cid, cnode in (wf or {}).items():
                if not isinstance(cnode, dict):
                    continue
                for dfld, val in (cnode.get("inputs") or {}).items():
                    if _is_link(val) and str(val[0]) == src:
                        out.append((str(cid), str(dfld)))
                        if str(cid) not in seen:
                            seen.add(str(cid))
                            nxt.append(str(cid))
        frontier = nxt
        if not frontier:
            break
    return out


def comfy_schema_classes(wf: dict, mapping: dict) -> set[str]:
    """Node class names whose `/object_info` specs `public_fields` needs for this
    workflow: every mapped node plus up to 2 hops of downstream consumers."""
    classes: set[str] = set()
    for m in (mapping or {}).values():
        nid = (m or {}).get("node")
        if not nid:
            continue
        cls = ((wf or {}).get(str(nid)) or {}).get("class_type")
        if cls:
            classes.add(str(cls))
        for cid, _ in _downstream_targets(wf, str(nid)):
            ccls = ((wf or {}).get(cid) or {}).get("class_type")
            if ccls:
                classes.add(str(ccls))
    return classes


_LANG_NAME_TO_ISO = {
    "german": "de", "english": "en", "french": "fr", "spanish": "es", "italian": "it",
    "portuguese": "pt", "dutch": "nl", "polish": "pl", "russian": "ru", "chinese": "zh",
    "mandarin": "zh", "japanese": "ja", "korean": "ko", "arabic": "ar", "hindi": "hi",
    "turkish": "tr", "swedish": "sv", "norwegian": "no", "danish": "da", "finnish": "fi",
    "czech": "cs", "greek": "el", "hebrew": "he", "ukrainian": "uk", "vietnamese": "vi",
}


def _parse_tooltip_voices(tooltip: str) -> tuple[list[str], dict[str, list[str]]]:
    """Extract documented voice names (and optional language tags) from a STRING voice
    widget tooltip like `"Release voice (German: Wolfgang, Liesel; English: Savannah, …)"`."""
    if not isinstance(tooltip, str) or "(" not in tooltip:
        return [], {}
    m = re.search(r"\(([^()]+)\)", tooltip)
    if not m:
        return [], {}
    inside = m.group(1)
    if ":" not in inside:
        return [], {}
    names: list[str] = []
    langs_by_name: dict[str, list[str]] = {}
    for seg in inside.split(";"):
        if ":" not in seg:
            continue
        lang_part, _, rest = seg.partition(":")
        iso = _LANG_NAME_TO_ISO.get(lang_part.strip().lower())
        if not iso:
            continue
        for raw in rest.split(","):
            tok = raw.strip().strip(".…").strip()
            if tok and re.fullmatch(r"[A-Za-z][A-Za-z0-9 _-]{0,40}", tok) and tok not in names:
                names.append(tok)
                langs_by_name[tok] = [iso]
    return names, langs_by_name


def _lookup_field_spec(class_specs: dict, fld: str, node_inputs: Optional[dict] = None) -> dict:
    if not class_specs or not fld:
        return {}
    if "." in fld:
        parent, _, sub = fld.partition(".")
        branch = (node_inputs or {}).get(parent)
        if isinstance(branch, str) and branch:
            hit = class_specs.get(f"{parent}[{branch}].{sub}")
            if hit:
                return hit
    return class_specs.get(fld) or {}


def _resolve_comfy_field_spec(wf: dict, node: Optional[str], fld: Optional[str],
                              field_specs: Optional[dict]) -> dict:
    """Widget spec (`choices`, `min`, `max`, `step`, `audio_upload`, `tooltip_voices`)
    for `(node, fld)`, resolving `COMFY_DYNAMICCOMBO_V3` dotted fields (`task.language`)
    and following outgoing workflow links from primitive/passthrough nodes."""
    if not (field_specs and node and fld):
        return {}
    nd = (wf or {}).get(str(node)) or {}
    cls = nd.get("class_type")
    direct = _lookup_field_spec(field_specs.get(cls) or {}, fld, nd.get("inputs")) if cls else {}
    if (direct.get("choices") or direct.get("tooltip_voices")
            or "min" in direct or "max" in direct or direct.get("audio_upload")):
        return direct
    for cid, dfld in _downstream_targets(wf, str(node)):
        cnd = (wf or {}).get(cid) or {}
        ccls = cnd.get("class_type")
        spec = _lookup_field_spec(field_specs.get(ccls) or {}, dfld, cnd.get("inputs")) if ccls else {}
        if (spec.get("choices") or spec.get("tooltip_voices")
                or "min" in spec or "max" in spec or spec.get("audio_upload")):
            return spec
    return direct


def public_fields(cand: dict, field_specs: Optional[dict] = None,
                  alias: str = "") -> tuple[list, list, list]:
    """The public request fields of a generation alias candidate — what the schema
    endpoint advertises, the playground renders and the OpenAI shims map reference
    images onto. ONE seam for both candidate kinds: a ComfyUI candidate derives them
    from workflow + mapping (labels are the external names) enriched with `/object_info`
    `field_specs` when supplied, a cloud candidate from its fixed label table.

    Three lists: params (scalars), images (loader slots) and files (uploads that are
    not images — a mesh or reference audio). A ComfyUI file param ALSO stays in `params`:
    there it is the backend-side path, which is the second, upload-free way to name the
    same input."""
    k = cloud_kind(cand)
    if k:
        return cloud_module(k).public_fields(cand)
    wf = cand_workflow(cand) or {}
    mapping = cand.get("mapping") or {}
    files = []
    for p in file_params(wf, mapping):
        m = mapping.get(p) or {}
        fentry: dict = {"name": (m.get("label") or "").strip() or p,
                        "required": bool(m.get("required"))}   # main._missing_required_file
        if isinstance(m.get("accept"), list) and m["accept"]:
            fentry["accept"] = list(m["accept"])
        elif _is_audio_file_param(wf, p, m):
            fentry["accept"] = list(_AUDIO_ACCEPT)
        files.append(fentry)
    params, images = [], []
    for p, m in mapping.items():
        m = m or {}
        name = (m.get("label") or "").strip() or p
        node, fld = m.get("node"), m.get("field")
        if is_image_field(wf, node):
            mode = slot_empty_mode(m)
            images.append({"name": name, "on_empty": mode, "required": mode == "required"})
            continue
        cur = (wf.get(node, {}).get("inputs") or {}).get(fld)
        if isinstance(cur, list):                # linked to another node — no scalar default
            cur = None
        typ = ("bool" if isinstance(cur, bool) else
               "int" if isinstance(cur, int) else
               "float" if isinstance(cur, float) else "string")
        entry: dict = {"name": name, "type": typ}
        # Advertise ONLY the LABEL (`name`). The internal param key can be node-based
        # (`value_307`) and changes when the workflow is rebuilt, so it must never be a
        # public field — the adapter still accepts it on input, but clients bind to the
        # stable label. Set a label on every param for a fully node-id-free schema.
        if cur is not None:
            entry["default"] = cur
        is_auto_seed = name == "seed" or (p == "seed" and name == p) or bool(m.get("random"))
        if is_auto_seed:
            entry["auto"] = "random unless sent"
        is_file = is_file_param(p, m)
        fspec = _resolve_comfy_field_spec(wf, node, fld, field_specs)
        if isinstance(m.get("choices"), list) and m["choices"]:
            entry["choices"] = list(m["choices"])
        elif not is_file and not fspec.get("audio_upload") and fspec.get("choices"):
            entry["choices"] = list(fspec["choices"])
        elif not is_file and name.lower() in _TTS_VOICE_PARAMS and fspec.get("tooltip_voices"):
            tv = list(fspec["tooltip_voices"])
            if isinstance(cur, str) and cur.strip() and cur.strip() not in tv:
                tv.insert(0, cur.strip())
            entry["choices"] = tv
        elif not is_file and name.lower() in ("language", "lang") and _is_ming_tts(alias, wf, cand):
            langs = list(_MING_DEFAULT_LANGUAGES)
            if isinstance(cur, str) and cur.strip() and cur.strip() not in langs:
                langs.insert(0, cur.strip())
            entry["choices"] = langs
        if typ in ("int", "float") and not is_auto_seed and fspec:
            for bk in ("min", "max"):
                bv = fspec.get(bk)
                if isinstance(bv, (int, float)) and not isinstance(bv, bool) and -1e9 <= bv <= 1e9:
                    entry[bk] = bv
        params.append(entry)
    return params, images, files


def _infer_language_format(choices: list, default: Any, param_name: str) -> str:
    samples = [str(x).strip() for x in (choices or []) if str(x).strip().lower() not in _LANG_SENTINELS]
    if not samples and isinstance(default, str) and default.strip().lower() not in _LANG_SENTINELS:
        samples = [default.strip()]
    if not samples:
        return "iso639_1" if "code" in (param_name or "").lower() else "raw"
    if all(re.fullmatch(r"[a-z]{2,3}[-_][A-Za-z]{2,4}", s) for s in samples):
        return "bcp47"
    if all(re.fullmatch(r"[a-z]{2}", s) for s in samples):
        return "iso639_1"
    # Mixed ISO-639-1 + regional codes (e.g. Zonos: de, es, it, en_us, fr_fr, cmn)
    if (all(re.fullmatch(r"[a-z]{2,3}(?:[-_][A-Za-z]{2,4})?", s) for s in samples)
            and sum(1 for s in samples if re.fullmatch(r"[a-z]{2}", s)) * 2 >= len(samples)):
        return "iso639_1"
    if all(s.lower() in _ENGLISH_LANG_NAMES for s in samples):
        if all(s == s.lower() for s in samples):
            return "english_name_lower"
        return "english_name"
    return "raw"


def _normalize_tts_voice(raw: Any, fallback_langs: Optional[list] = None) -> Optional[dict]:
    if isinstance(raw, dict):
        vid = str(raw.get("id") or raw.get("name") or raw.get("voice") or "").strip()
        if not vid or vid.lower() in _VOICE_SENTINELS_LOWER:
            return None
        label = str(raw.get("label") or raw.get("display_name") or vid).strip()
        gender = raw.get("gender")
        gender = str(gender).strip().lower() if isinstance(gender, str) and gender.strip() else None
        langs_raw = raw.get("languages") or ([raw["language"]] if raw.get("language") else [])
        langs = [str(x).strip() for x in langs_raw if str(x).strip()] if isinstance(langs_raw, list) else []
        return {"id": vid, "label": label, "gender": gender, "languages": langs}
    vid = str(raw or "").strip()
    if not vid or vid.lower() in _VOICE_SENTINELS_LOWER:
        return None
    low = vid.lower()
    gender: Optional[str] = None
    langs: list[str] = []
    # Kokoro-style voice IDs: af_bella (American female), bm_george (British male), …
    m_kokoro = re.fullmatch(r"([abefhijpz])([fm])_[a-z0-9_]+", low)
    if m_kokoro:
        langs = [_KOKORO_LANG_PREFIX[m_kokoro.group(1)]]
        gender = "female" if m_kokoro.group(2) == "f" else "male"
    else:
        if re.search(r"(?:^|[_\-\s(])female(?:$|[_\-\s)])", low):
            gender = "female"
        elif re.search(r"(?:^|[_\-\s(])male(?:$|[_\-\s)])", low):
            gender = "male"
        m_lang = re.match(r"^([a-z]{2})[-_]", low) or re.search(r"\(([a-z]{2})\)", low)
        if m_lang and m_lang.group(1) not in ("af", "am", "bf", "bm"):
            langs = [m_lang.group(1)]
    if not langs and fallback_langs and len(fallback_langs) == 1:
        langs = list(fallback_langs)
    return {"id": vid, "label": vid, "gender": gender, "languages": langs}


def _tts_output_format(cand: dict, params: list, wf: dict) -> str:
    ext = str((cand or {}).get("output_ext") or "").strip().lstrip(".").lower()
    if ext:
        return ext
    for p in params:
        if str(p.get("name") or "").lower() in ("response_format", "output_format", "format"):
            d = str(p.get("default") or "").strip().lower()
            if d:
                return d
    if cloud_kind(cand) == "venice":
        return "mp3"
    for node in (wf or {}).values():
        if not isinstance(node, dict):
            continue
        cls = str(node.get("class_type") or "").lower()
        if "saveaudiomp3" in cls:
            return "mp3"
        if "saveaudioopus" in cls:
            return "opus"
        if "saveaudioflac" in cls:
            return "flac"
    return "wav"


def tts_schema(alias: str, cand: dict, params: list, files: list, *,
               is_local: bool = False, field_specs: Optional[dict] = None) -> Optional[dict]:
    """Standardized top-level `tts` semantic block for `GET /v1/generations/{alias}/schema`.
    Returns None for non-TTS aliases (image, video, 3D, music, STT, SFX)."""
    k = cloud_kind(cand)
    wf = {} if k else (cand_workflow(cand) or {})
    if model_kinds.audio_task(cand, alias=alias, workflow=wf) != "tts":
        return None
    file_names = {str(f.get("name") or "").lower() for f in (files or [])}
    by_lower = {str(p.get("name") or "").lower(): p for p in (params or []) if p.get("name")}

    def pick_param(names: tuple[str, ...], *, exclude: set[str] = frozenset(),
                   allow_file: bool = False) -> Optional[dict]:
        for nm in names:
            if nm in exclude:
                continue
            if not allow_file and nm in file_names:
                continue
            if nm in by_lower:
                return by_lower[nm]
        return None

    text_p = pick_param(_TTS_TEXT_PARAMS)
    text_param = text_p["name"] if text_p else None
    used_text = {text_param.lower()} if text_param else set()

    lang_p = pick_param(_TTS_LANG_PARAMS)
    language_param = lang_p["name"] if lang_p else None
    language_choices = list(lang_p.get("choices") or []) if lang_p else []
    language_format = (_infer_language_format(language_choices, lang_p.get("default"), language_param)
                       if lang_p else None)

    voice_p = pick_param(_TTS_VOICE_PARAMS)
    voice_param = voice_p["name"] if voice_p else None
    raw_voices: list = []
    if voice_p and isinstance(voice_p.get("choices"), list) and voice_p["choices"]:
        raw_voices = list(voice_p["choices"])
    elif k == "venice":
        spec = ((cand.get("model_metadata") or {}).get("model_spec") or {})
        if isinstance(spec.get("voices"), list) and spec["voices"]:
            raw_voices = list(spec["voices"])
    if not raw_voices and voice_p and isinstance(voice_p.get("default"), str) and voice_p["default"].strip():
        raw_voices = [voice_p["default"].strip()]
    iso_langs = [c for c in language_choices if isinstance(c, str) and re.fullmatch(r"[a-z]{2}", c)]
    tooltip_langs: dict[str, list[str]] = {}
    if not k and voice_param and field_specs:
        vm = next((m for p, m in ((cand or {}).get("mapping") or {}).items()
                   if (((m or {}).get("label") or "").strip() or p) == voice_param), None)
        if vm:
            vspec = _resolve_comfy_field_spec(wf, vm.get("node"), vm.get("field"), field_specs)
            tooltip_langs = vspec.get("tooltip_voice_langs") or {}
    voices = []
    for rv in raw_voices:
        item = _normalize_tts_voice(rv, fallback_langs=iso_langs)
        if item is not None:
            if not item["languages"] and item["id"] in tooltip_langs:
                item["languages"] = list(tooltip_langs[item["id"]])
            voices.append(item)

    ref_text_p = pick_param(_TTS_REF_TEXT_PARAMS, exclude=used_text)
    ref_text_param = ref_text_p["name"] if ref_text_p else None

    audio_file = next((f for f in (files or [])
                       if str(f.get("name") or "").lower() in _TTS_AUDIO_SLOTS
                       or any(ext in (f.get("accept") or []) for ext in ("wav", "mp3", "flac", "ogg"))),
                      None)
    if audio_file is not None:
        clone_required = bool(audio_file.get("required"))
        if not clone_required and not k and voice_param is None:
            # Zero-shot local TTS workflows (e.g. ming-3.0-tts-0.5b) have no preset voice
            # parameter: cloning via `reference_audio` is required when paired with a
            # reference transcript or an empty loader default.
            mapping = (cand or {}).get("mapping") or {}
            am = next((m for p, m in mapping.items()
                       if ((m or {}).get("label") or p) == audio_file["name"]), None)
            default_audio = ((wf.get((am or {}).get("node"), {}).get("inputs") or {}).get(
                (am or {}).get("field")) if am else None)
            if ref_text_param is not None or not str(default_audio or "").strip():
                clone_required = True
        max_dur: Optional[int] = None
        if k == "venice":
            vc = ((cand.get("model_metadata") or {}).get("model_spec") or {}).get("voice_cloning") or {}
            if isinstance(vc, dict):
                raw_md = vc.get("max_duration_s") or vc.get("max_duration_seconds")
                if isinstance(raw_md, (int, float)) and not isinstance(raw_md, bool) and raw_md > 0:
                    max_dur = int(raw_md)
        elif _is_zonos_tts(alias, wf, cand):
            max_dur = 15
        elif _is_ming_tts(alias, wf, cand):
            max_dur = 10
        clone = {
            "supported": True,
            "required": clone_required,
            "file_slot": audio_file["name"],
            "accept": list(audio_file.get("accept") or _AUDIO_ACCEPT),
            "max_duration_s": max_dur,
            "reference_text_param": ref_text_param,
            "overrides_voice": True,
        }
    else:
        clone = {
            "supported": False,
            "required": False,
            "file_slot": None,
            "accept": [],
            "max_duration_s": None,
            "reference_text_param": ref_text_param,
            "overrides_voice": False,
        }

    speed_p = pick_param(_TTS_SPEED_PARAMS)
    speed_ctrl: Optional[dict] = None
    if speed_p is not None:
        lo = speed_p.get("min")
        hi = speed_p.get("max")
        dval = speed_p.get("default")
        has_num_default = isinstance(dval, (int, float)) and not isinstance(dval, bool)
        signed = (isinstance(lo, (int, float)) and lo < 0
                  and (hi is None or (isinstance(hi, (int, float)) and hi > 0)))
        if not has_num_default:
            dval = 0.0 if (signed or "speaking_rate" in speed_p["name"].lower()) else 1.0
        else:
            dval = float(dval)
        if signed or (dval == 0.0 and "speaking_rate" in speed_p["name"].lower()):
            neutral = 0.0
        elif (isinstance(lo, (int, float)) and isinstance(hi, (int, float))
              and lo <= 1.0 <= hi and dval == 1.0):
            neutral = 1.0
        elif isinstance(lo, (int, float)) and lo > 0 and (hi is None or hi >= 1.0) and lo <= 1.0:
            neutral = 1.0
        else:
            neutral = dval
        speed_ctrl = {
            "param": speed_p["name"],
            "default": dval,
            "min": lo,
            "max": hi,
            "neutral": neutral,
        }

    style_exclude = used_text | ({ref_text_param.lower()} if ref_text_param else set())
    style_p = pick_param(_TTS_STYLE_PARAMS, exclude=style_exclude)
    style_ctrl = {"param": style_p["name"]} if style_p is not None else None

    # Per-alias overrides (candidate key `tts`) where the heuristics cannot know the model:
    # a zero-shot model that also speaks without a reference (OmniVoice), or a style
    # parameter that only accepts a fixed attribute vocabulary.
    overrides = cand.get("tts") if isinstance(cand.get("tts"), dict) else {}
    if clone["supported"] and isinstance(overrides.get("clone_required"), bool):
        clone["required"] = overrides["clone_required"]
    instruct_attributes = _tts_instruct_attributes(overrides.get("instruct_attributes"))
    if instruct_attributes is not None and style_ctrl is not None:
        style_ctrl["attributes"] = instruct_attributes

    block = {
        "task": "tts",
        "text_param": text_param,
        "language_param": language_param,
        "language_format": language_format,
        "language_choices": language_choices,
        "voice_param": voice_param,
        "voices": voices,
        "clone": clone,
        "controls": {
            "speed": speed_ctrl,
            "style": style_ctrl,
        },
        "preferred_mode": "sync",
        "output_format": _tts_output_format(cand, params, wf),
    }
    if instruct_attributes is not None:
        block["instruct_attributes"] = instruct_attributes
    return block


def _tts_instruct_attributes(raw) -> Optional[dict]:
    """{category: [allowed value, ...]} from the candidate's `tts.instruct_attributes`;
    None when absent or malformed (a wrong type must not break the schema)."""
    if not isinstance(raw, dict) or not raw:
        return None
    out = {}
    for cat, vals in raw.items():
        if not isinstance(cat, str) or not isinstance(vals, list):
            return None
        if not all(isinstance(v, str) for v in vals):
            return None
        out[cat] = list(vals)
    return out


def slot_empty_bypass(m: dict) -> list:
    """Extra node ids to BYPASS when this slot's image is missing — the `on_empty_bypass`
    companion to `on_empty: disable`. Pruning the loader only kills what REQUIRES the
    image; a node in the main path that merely passes something through (an apply/switch
    node whose image socket is optional) survives the cascade and would still run on
    nothing, and one whose image socket is REQUIRED (a colour match against the
    reference) would take the whole path behind it down. Listing it here removes it
    ComfyUI mode-4 style instead — the cascade stops at it (`_prune_branch(keep=)`) and
    its consumers are rewired to its same-typed input, so the main path stays connected.

    Bypass, not prune, on purpose — pruning such a node would cut the path behind it.
    The ids join the backend's own `bypass` list, so ONE `_apply_bypass` pass handles
    both and the job summary reports them together under `bypassed`.

    Only meaningful for `on_empty: disable`; any other mode returns []."""
    if slot_empty_mode(m) != "disable":
        return []
    ids = (m or {}).get("on_empty_bypass") or []
    if isinstance(ids, str):                       # tolerate a comma/space separated string
        ids = re.split(r"[,\s]+", ids)
    return list(dict.fromkeys(s for s in (str(x).strip() for x in ids) if s))


def _prune_branch(wf: dict, nid: str, node_types: dict, keep=()) -> list:
    """Deactivate a node AND the dead branch it leaves behind. Removes `nid`, drops every
    input link pointing at it (`[nid, slot]`), and CASCADES onto any consumer that thereby
    lost a REQUIRED input — ComfyUI aborts the whole prompt on a missing required input,
    so such a consumer cannot run either and is part of the same dead branch. A consumer
    that only lost an OPTIONAL socket stays: running without that image is the entire
    point of `on_empty: disable`.

    Measured on img2mesh-trellis2_multiview (2026-08-30): dropping the `back` loader
    leaves its Trellis2PreProcessImage with no `image` — required, so it dies too — while
    the generator's `back_image` is optional and the mesh is built from the other views.
    Pruning only the loader (the pre-cascade behaviour) failed the job at /prompt.

    `node_types` is the /object_info-derived map (`req` per class). A class missing from
    it stops the cascade there — the old single-node behaviour, never a guess about what
    a node needs. Returns the ids removed, in removal order.

    `keep` = the slot's `on_empty_bypass` ids: such a node loses its dead link like any
    other consumer but is never cascaded into, even over a REQUIRED socket — it is about
    to be BYPASSED, which rewires its consumers past it. Pruning it instead took the path
    behind it along (measured 2026-09-24, Qwen2.1: ColorMatchV2's required `image_ref`
    pulled the only PreviewImage with it → "Prompt has no outputs" on every text-only
    request)."""
    keep = {str(k) for k in keep}
    removed: list = []
    queue = [str(nid)]
    while queue:
        cur = queue.pop(0)
        if wf.pop(cur, None) is None:            # absent, or already taken by this cascade
            continue
        removed.append(cur)
        for cid, n in list(wf.items()):
            inp = n.get("inputs")
            if not isinstance(inp, dict):
                continue
            lost = [k for k, v in inp.items()
                    if isinstance(v, list) and v and str(v[0]) == cur]
            if not lost:
                continue
            for fld in lost:
                inp.pop(fld, None)
            req = (node_types.get(n.get("class_type")) or {}).get("req")
            if req is None:
                logger.warning(f"node {cid} ({n.get('class_type')}) lost input(s) "
                               f"{lost} to a disabled node, but /object_info for that "
                               "class is unavailable — not cascading")
                continue
            if cid not in keep and any(fld in req for fld in lost):
                queue.append(cid)
    return removed


def _is_link(v) -> bool:
    """An input value that is a wired link `[src_node_id, src_slot]` (vs a literal)."""
    return isinstance(v, list) and len(v) == 2 and not isinstance(v[0], (list, dict))


def _bypass_passthrough(wf: dict, nid: str, out_slot: int, node_types: dict):
    """The link `[src, slot]` that ComfyUI mode-4 passes through a bypassed node for its
    output slot `out_slot`, or None (→ consumer disconnected). Rule: the out_slot is the
    k-th output of its type T; it maps to the k-th LINK-valued input of type T (both in
    the node's declared socket order). Fallback when the class has no known types: a node
    with exactly one link input passes it through type-free; otherwise None."""
    node = wf.get(nid) or {}
    inputs = node.get("inputs") or {}
    types = node_types.get(node.get("class_type"))
    link_fields = [f for f, v in inputs.items() if _is_link(v)]
    if not types:                                    # unknown class → single-link passthrough only
        return inputs[link_fields[0]] if len(link_fields) == 1 else None
    outs = types.get("out") or []
    if out_slot >= len(outs):
        return None
    T = outs[out_slot]
    if not T:
        return None
    k = sum(1 for s in range(out_slot) if outs[s] == T)   # this output's index among type-T outputs
    same_type_link_inputs = [f for f in types.get("in", {})
                             if types["in"][f] == T and f in inputs and _is_link(inputs[f])]
    return inputs[same_type_link_inputs[k]] if k < len(same_type_link_inputs) else None


def _apply_bypass(wf: dict, bypass_ids: list, node_types: dict) -> list:
    """Bypass nodes (ComfyUI mode 4): remove each and rewire its consumers to the input
    that passes through (type-matched), following chains of bypassed nodes. Stale/absent
    ids are skipped. An input that resolves to nothing is dropped (the consuming socket
    must be optional, else ComfyUI errors — bypass does NOT cascade the way _prune_branch
    does: a bypassed node is deliberately transparent, not dead). Returns the
    ids actually applied. Pure: `node_types` is injected (adapter owns the cache/fetch)."""
    byp = [n for n in (str(x) for x in bypass_ids) if n in wf]
    if not byp:
        return []
    byp_set = set(byp)

    def resolve(nid: str, slot: int, seen: frozenset):
        if nid not in byp_set:
            return [nid, slot]
        if (nid, slot) in seen:                      # bypass cycle → give up (disconnect)
            return None
        src = _bypass_passthrough(wf, nid, slot, node_types)
        if not _is_link(src):
            return None
        return resolve(str(src[0]), src[1], seen | {(nid, slot)})

    for mid, node in wf.items():
        if mid in byp_set:
            continue
        inp = node.get("inputs")
        if not isinstance(inp, dict):
            continue
        for fld in [k for k, v in inp.items() if _is_link(v) and str(v[0]) in byp_set]:
            r = resolve(str(inp[fld][0]), inp[fld][1], frozenset())
            if r is None:
                inp.pop(fld, None)                   # unresolved → drop (ComfyUI parity)
            else:
                inp[fld] = r
    for nid in byp:
        wf.pop(nid, None)
    return byp


def upload_prefix_for(prefix: Optional[str]) -> str:
    """The per-JOB namespace every input upload of one request is named under.

    A blank prefix (playground/mapping probes, any caller without a job) gets a
    random time-based one — there is deliberately NO shared fallback name: input
    files are read by ComfyUI when the prompt EXECUTES, not when it is submitted,
    so any name two jobs can both write is a data-corruption window (measured: a
    client job delivered another subject's mesh)."""
    p = "".join(ch if ch.isalnum() else "_" for ch in (prefix or "").strip())[:60]
    return p or f"gw_{int(time.time() * 1000):x}_{random.randint(0, 0xFFFFFF):06x}"


def upload_slot_name(prefix: str, param: str, ext: str = "png") -> str:
    """`<job prefix>_<param>.<ext>` — the input filename ONE upload slot of ONE job
    uses. Job-unique by construction, so concurrent jobs (same alias or not, same
    backend or not) never share input state."""
    keep = "".join(ch if ch.isalnum() else "_" for ch in (param or "img"))[:40] or "img"
    e = "".join(ch for ch in (ext or "").lstrip(".").lower() if ch.isalnum()) or "bin"
    return f"{prefix}_{keep}.{e}"


def _placeholder_png(size: int = 8) -> bytes:
    """A tiny valid gray PNG, so an admin can pin an unused reference-image node to
    a real (but empty) image instead of letting ComfyUI choke on an empty input."""
    def chunk(tag: bytes, data: bytes) -> bytes:
        body = tag + data
        return struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body) & 0xFFFFFFFF)
    raw = b"".join(b"\x00" + b"\x7f\x7f\x7f" * size for _ in range(size))   # filter byte + RGB row
    return (b"\x89PNG\r\n\x1a\n"
            + chunk(b"IHDR", struct.pack(">IIBBBBB", size, size, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw))
            + chunk(b"IEND", b""))


_PLACEHOLDER_PNG = _placeholder_png(8)
# The ONE input filename that is deliberately shared across jobs, aliases and clients:
# its content is a CONSTANT 8×8 grey PNG, so two jobs overwriting each other's copy
# cannot mix any client data up — the file is byte-identical either way. Every other
# upload name carries the job prefix (see upload_slot_name).
_PLACEHOLDER_NAME = "gw_placeholder.png"


def _coerce(value, current):
    """Coerce a string form value to the type of the field it overrides, so a
    pinned Switch boolean / int stays the right JSON type for ComfyUI."""
    if isinstance(current, bool):
        return str(value).strip().lower() in ("true", "1", "yes", "on")
    if isinstance(current, int) and not isinstance(current, bool):
        try:
            return int(value)
        except (TypeError, ValueError):
            return value
    if isinstance(current, float):
        try:
            return float(value)
        except (TypeError, ValueError):
            return value
    return value


# One draw range for every value the gateway rolls itself (the auto-seed, a 🎲 pin, a 🎲
# request field): 0..2**31-1 is inside every common seed widget — KSampler takes 2**64-1,
# but the Trellis2 nodes declare max 0x7fffffff and refuse anything above, and numpy
# seeds stop at 2**32-1.
RANDOM_SEED_MAX = 0x7fffffff


def random_seed() -> int:
    return random.randint(0, RANDOM_SEED_MAX)


def _stable_sha(obj) -> Optional[str]:
    """First 16 hex chars of sha256 over canonical JSON of `obj` — a stable identity
    for a workflow template or a pin set (job history: `workflow_sha` / `pins_sha`).
    None on any failure: a hash is a fact for later comparison, never a reason to fail
    a run."""
    try:
        raw = json.dumps(obj, sort_keys=True, default=str, separators=(",", ":"))
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]
    except Exception:
        return None


def _apply_fixed(wf: dict, fixed: list) -> dict:
    """Apply admin-pinned constant bindings: each `{node, field, value}` sets
    `workflow[node].inputs[field] = value` (type-coerced to the field's current
    type). This is the general mechanism for pre-setting nodes the admin chose —
    model/clip/vae loader slots, a Switch's boolean, a reference image, etc. — so
    a registered workflow runs without the gateway guessing.

    A pin flagged `random: true` (🎲 in the editor) is drawn fresh per job instead of
    taking its stored value — a seed the admin wants varied, but not client-settable."""
    applied = {}
    for b in fixed or []:
        node, fieldn, value = b.get("node"), b.get("field"), b.get("value")
        if b.get("random"):
            value = random_seed()
        if node in wf and fieldn and value is not None and value != "":
            inputs = wf[node].setdefault("inputs", {})
            inputs[fieldn] = _coerce(value, inputs.get(fieldn))
            applied[f"{node}.{fieldn}"] = inputs[fieldn]
    return applied


def _apply_mapping(wf: dict, mapping: dict, values: dict, protected: Optional[set] = None) -> dict:
    """The runtime injector: dumb and convention-free. For each logical param
    bound to `{node, field}`, set `workflow[node].inputs[field] = values[param]`.

    `mapping` is an explicit per-workflow binding table (authored in config or,
    later, in the registration UI). `values` is the merged logical params
    (prompt, negative_prompt, width, height, steps, cfg, seed, sampler, model, …
    plus any `params.extra`). Missing values are skipped. Returns what was set.

    `protected` is the set of admin-pinned `(node, field)` pairs: a request param
    that maps onto a pinned node/field is **ignored** — a pin is authoritative and
    the API must not override it."""
    protected = protected or set()
    applied = {}
    for param, binding in mapping.items():
        if values.get(param) is None:
            continue
        node, field = binding.get("node"), binding.get("field")
        if node in wf and field and (node, field) not in protected:
            inputs = wf[node].setdefault("inputs", {})
            v = values[param]
            # In ComfyUI's API format a list IS a link (`["12", 0]` = node 12's output 0):
            # a value that is one would re-plumb the workflow, not set a field. An object
            # only goes where the workflow itself holds one (a structured widget value).
            if isinstance(v, (list, tuple)) or (isinstance(v, dict)
                                                and not isinstance(inputs.get(field), dict)):
                logger.warning(f"mapping: '{param}' → node {node}.{field} skipped — "
                               f"{type(v).__name__} is not a workflow value")
                continue
            inputs[field] = v
            applied[param] = v
    return applied


def _format_comfy_error(messages) -> str:
    """Readable one-liner from ComfyUI /history error `messages` (a list of
    [type, data] pairs): the failing node + exception, else a trimmed raw fallback."""
    for m in (messages or []):
        if isinstance(m, (list, tuple)) and len(m) == 2 and m[0] == "execution_error":
            d = m[1] or {}
            where = " ".join(str(x) for x in (d.get("node_id"), d.get("node_type")) if x)
            msg = d.get("exception_message") or "execution error"
            return f"node {where}: {msg}" if where else msg
    try:
        return json.dumps(messages)[:600]
    except Exception:
        return str(messages)[:600]


def _prompt_queue_state(queue: dict, prompt_id: str) -> Optional[str]:
    """Where `prompt_id` sits in a ComfyUI /queue response: "running", "pending" or None."""
    for key, state in (("queue_running", "running"), ("queue_pending", "pending")):
        for item in (queue.get(key) or []):
            if isinstance(item, (list, tuple)) and len(item) > 1 and item[1] == prompt_id:
                return state
    return None


def _prompt_in_queue(queue: dict, prompt_id: str) -> bool:
    """Is `prompt_id` still running or pending in a ComfyUI /queue response? Each entry
    is [number, prompt_id, prompt, extra, …]; the id sits at index 1."""
    for key in ("queue_running", "queue_pending"):
        for item in (queue.get(key) or []):
            if isinstance(item, (list, tuple)) and len(item) > 1 and item[1] == prompt_id:
                return True
    return False


_LORA_SLOT_RE = re.compile(r"^lora_0*(\d+)$")          # rgthree stack: lora_01..lora_NN
_STR_SLOT_RE = re.compile(r"^strength_0*(\d+)$")
# standalone high/low token in a LoRA filename — '-HIGH.', '_High_', '-low-' …
# but NOT substrings inside words ('Thigh Gap' carries no token).
_LORA_TOKEN_RE = re.compile(r"(?i)(?<![a-z0-9])(high|low)(?![a-z0-9])")


def lora_counterpart(name: str) -> Optional[str]:
    """The other half of a high/low LoRA pair: the standalone high/low token in
    the filename swapped case-preservingly (…-HIGH.safetensors ↔ …-LOW.…,
    …-High-i2v_e70 ↔ …-Low-i2v_e70). None when the name carries no token."""
    def swap(m):
        t = m.group(1)
        other = {"high": "low", "low": "high"}[t.lower()]
        return other.upper() if t.isupper() else other.capitalize() if t[0].isupper() else other
    new, n = _LORA_TOKEN_RE.subn(swap, name or "")
    return new if n else None


def _lora_kind(name: str) -> Optional[str]:
    m = _LORA_TOKEN_RE.search(name or "")
    return m.group(1).lower() if m else None


def lora_groups(wf: dict, mapping: dict) -> list:
    """The workflow's LoRA stack nodes as placement groups [(node_id, kind)].
    kind 'high'/'low'/None comes from the node title (Wan: input_lora_high/_low),
    else from a mapping label bound to that node ('lora1_high'), else None."""
    groups = []
    for nid, n in wf.items():
        inp = n.get("inputs") or {}
        if not any(_LORA_SLOT_RE.match(f) for f in inp):
            continue
        kind = _lora_kind(((n.get("_meta") or {}).get("title") or ""))
        if kind is None:
            for p, m in (mapping or {}).items():
                if str((m or {}).get("node")) == str(nid) and _LORA_SLOT_RE.match(str((m or {}).get("field") or "")):
                    kind = _lora_kind(((m or {}).get("label") or "")) or _lora_kind(p)
                    if kind:
                        break
        groups.append((nid, kind))
    return sorted(groups, key=lambda g: (len(g[0]), g[0]))


def _free_stack_slots(wf: dict, nid: str) -> list:
    """(lora_field, strength_field) pairs currently empty/'None' on one stack node."""
    inp = wf.get(nid, {}).get("inputs") or {}
    out = []
    for f in sorted((f for f in inp if _LORA_SLOT_RE.match(f)),
                    key=lambda f: int(_LORA_SLOT_RE.match(f).group(1))):
        if inp.get(f) in (None, "", "None"):
            idx = int(_LORA_SLOT_RE.match(f).group(1))
            sf = next((s for s in (f"strength_{idx:02d}", f"strength_{idx}") if s in inp), None)
            out.append((f, sf))
    return out


def _apply_lora_list(wf: dict, mapping: dict, loras: list, avail: set) -> list:
    """The `loras: [{name, strength}]` request shape: place each logical LoRA into
    EVERY stack group, resolving high/low pairs server-side — the client sends ONE
    name, the group whose kind differs gets the token-swapped counterpart (checked
    against the backend's installed set). Clients never learn the pairing. Raises
    RuntimeError (→ job fails with the message) when a name/counterpart is not
    installed or the stacks run out of free slots. Returns [(node, field, value)]."""
    if not loras:
        return []
    groups = lora_groups(wf, mapping)
    if not groups:
        raise RuntimeError("this workflow has no LoRA stack")
    free = {nid: _free_stack_slots(wf, nid) for nid, _ in groups}
    placed = []
    for entry in loras:
        if isinstance(entry, str):
            entry = {"name": entry}
        name = str((entry or {}).get("name") or "").strip()
        if not name or name == "None":
            continue
        strength = (entry or {}).get("strength", 1.0)
        base_kind = _lora_kind(name)
        counterpart = lora_counterpart(name)
        for nid, kind in groups:
            if kind is None or base_kind is None or kind == base_kind:
                val = name                       # kindless file goes into every group as-is
            else:
                val = counterpart
                if val is None or (avail and val not in avail):
                    raise RuntimeError(f"LoRA pair incomplete: '{name}' needs a {kind} "
                                       f"counterpart ('{counterpart or '?'}' is not installed)")
            if avail and val not in avail:
                raise RuntimeError(f"LoRA '{val}' is not installed on this backend")
            slots = free.get(nid) or []
            if not slots:
                raise RuntimeError(f"no free LoRA slot left on stack node {nid}")
            lf, sf = slots.pop(0)
            inp = wf[nid].setdefault("inputs", {})
            inp[lf] = val
            if sf:
                try:
                    inp[sf] = float(strength)
                except (TypeError, ValueError):
                    inp[sf] = 1.0
            placed.append((nid, lf, val))
    return placed


def _apply_lora_cascade(wf: dict, values: dict) -> list:
    """Place client-supplied LoRAs into the next FREE stack slots, never overwriting an
    occupied (pinned/baked) one.

    A client numbers its loras from 1 and cannot know which physical slot is reserved,
    so each client `lora_N` (with optional `strength_N`) is dropped onto the next slot
    whose current value is empty/'None'; occupied slots are skipped. Consumes the
    matched `lora_*`/`strength_*` keys from `values` so the normal mapping doesn't also
    place them at fixed slots. Returns [(node, field, value)] placed."""
    client, cstr = [], {}
    for k in [k for k in values if _LORA_SLOT_RE.match(k)]:
        idx, val = int(_LORA_SLOT_RE.match(k).group(1)), values.pop(k)
        if val is not None and str(val) not in ("", "None"):
            client.append((idx, val))
    for k in [k for k in values if _STR_SLOT_RE.match(k)]:
        cstr[int(_STR_SLOT_RE.match(k).group(1))] = values.pop(k)
    if not client:
        return []
    client.sort(key=lambda t: t[0])
    free = []                                          # (node, lora_field, strength_field) currently empty
    for nid, n in wf.items():
        inp = n.get("inputs") or {}
        for f in sorted((f for f in inp if _LORA_SLOT_RE.match(f)),
                        key=lambda f: int(_LORA_SLOT_RE.match(f).group(1))):
            if inp.get(f) in (None, "", "None"):
                idx = int(_LORA_SLOT_RE.match(f).group(1))
                sf = next((s for s in (f"strength_{idx:02d}", f"strength_{idx}") if s in inp), None)
                free.append((nid, f, sf))
    placed = []
    for (cidx, val), (nid, lf, sf) in zip(client, free):
        inp = wf[nid].setdefault("inputs", {})
        inp[lf] = val
        if sf:
            inp[sf] = cstr.get(cidx, 1.0)
        placed.append((nid, lf, val))
    return placed


def suggest_mapping(wf: dict) -> dict:
    """Convention-based *suggestion* of a {param: {node, field}} binding table —
    the seed for a "register workflow" UI to pre-fill, NOT the runtime mechanism.
    Also used as a zero-config fallback when a candidate omits an explicit mapping.

    Heuristics mirror common ComfyUI templates (named `input_*` Primitive nodes
    by `_meta.title`, with class-based fallbacks). Anything it gets wrong, the
    explicit mapping overrides."""
    m: dict = {}

    def _prompt_binding(titles, want):
        for title in titles:
            nid = _node_by_title(wf, title)
            if nid is not None:
                inputs = wf[nid].get("inputs", {})
                field = "value" if "value" in inputs else ("prompt" if "prompt" in inputs else "text")
                return {"node": nid, "field": field}
        nid = _clip_nodes(wf, want)
        return {"node": nid, "field": "text"} if nid else None

    if (b := _prompt_binding(["input - prompt - positive", "input_prompt_positiv"], "positive")):
        m["prompt"] = b
    if (b := _prompt_binding(["input - prompt - negative", "input_prompt_negativ"], "negative")):
        m["negative_prompt"] = b

    for which in ("width", "height"):
        nid = _node_by_title(wf, f"input_{which}")
        if nid is not None:
            m[which] = {"node": nid, "field": "value"}
        else:
            nid = _node_by_class(wf, "EmptyLatentImage")
            if nid is not None:
                m[which] = {"node": nid, "field": which}

    seed_node = _node_by_title(wf, "input_seed")
    if seed_node is not None:
        m["seed"] = {"node": seed_node, "field": "value"}
    elif (ks := _node_by_class(wf, "KSampler")) is not None:
        m["seed"] = {"node": ks, "field": "seed"}
    elif (rn := _node_by_class(wf, "RandomNoise")) is not None:
        m["seed"] = {"node": rn, "field": "noise_seed"}

    if (ks := _node_by_class(wf, "KSampler")) is not None:
        for param, fname in (("steps", "steps"), ("cfg", "cfg"),
                             ("sampler", "sampler_name"), ("scheduler", "scheduler")):
            m[param] = {"node": ks, "field": fname}

    # Every REMAINING node titled `input_<name>` is a declared bind point (the mesh
    # workflows follow this strictly — see sample_comfyui_workflows/README.md): the
    # title IS the param's public name, so bind it under the title AND set it as the
    # label, giving clients a stable public name. Nodes already bound above (prompt /
    # width / seed / …) keep their conventional param name; multi-field nodes (a
    # LoRA stack) are skipped — those are placed by _apply_lora_*.
    bound = {(b or {}).get("node") for b in m.values()}
    for nid, node in sorted(wf.items(), key=lambda kv: (len(kv[0]), kv[0])):
        title = ((node.get("_meta") or {}).get("title") or "").strip()
        if not title.lower().startswith("input_") or nid in bound or title in m:
            continue
        scalars = [f for f, v in (node.get("inputs") or {}).items() if not isinstance(v, list)]
        field = ("value" if "value" in scalars else "image" if "image" in scalars else
                 scalars[0] if len(scalars) == 1 else None)
        if field and not field.endswith("_name"):   # *_name = model/file picker → pinned, see below
            m[title] = {"node": nid, "field": field, "label": title}

    # Note: the model loader is NOT mapped as a request param here — it's an
    # admin-fixed binding (detected separately) / Pinned values dropdown, since the
    # model is a per-alias choice, not something varied per request.
    return m


def _comfy_models(object_info: dict) -> set[str]:
    """Best-effort: pull available checkpoint/unet filenames out of /object_info
    so routing can validate a workflow's model binding exists on the backend."""
    out: set[str] = set()
    for cls, fieldn in (("CheckpointLoaderSimple", "ckpt_name"), ("UNETLoader", "unet_name"),
                        ("UnetLoaderGGUF", "unet_name"), ("VAELoader", "vae_name")):
        spec = (object_info.get(cls, {}).get("input", {}).get("required", {}).get(fieldn))
        if isinstance(spec, list) and spec and isinstance(spec[0], list):
            out.update(str(x) for x in spec[0])
    return out


def _comfy_loras(object_info: dict) -> set[str]:
    """Installed LoRA filenames from /object_info — the combo options of any LoRA
    loader's `lora_name` / `lora_NN` field ('None' sentinel excluded)."""
    out: set[str] = set()
    for cls, spec in (object_info or {}).items():
        if "lora" not in str(cls).lower():
            continue
        inp = spec.get("input", {}) or {}
        for fn, fspec in {**(inp.get("required") or {}), **(inp.get("optional") or {})}.items():
            if not (fn == "lora_name" or _LORA_SLOT_RE.match(fn)):
                continue
            if isinstance(fspec, list) and fspec and isinstance(fspec[0], list):
                out.update(str(x) for x in fspec[0] if x and x != "None")
    return out


def _node_type_entry(info: dict) -> dict:
    """Reduce ONE /object_info class entry to
    `{"out":[type|None,…], "in":{field:type}, "req":[field,…]}`.
    Only string type tokens (data links: IMAGE/LATENT/MODEL/…) are kept in `in` —
    combo/enum specs (a list, or "COMBO") are never wired links, so they carry no
    passthrough type. Input order is required-then-optional = the node's socket order
    (dict order preserved), which the bypass rewiring relies on for the k-th-same-type
    pairing. `req` names EVERY field of the required section, typed or not: it answers
    "does losing this input kill the node?" for _prune_branch, and a required combo
    can be link-fed too."""
    outs = [t if isinstance(t, str) else None for t in (info.get("output") or [])]
    ins: dict = {}
    req: list = []
    inp = info.get("input") or {}
    for section in ("required", "optional"):
        for field_name, spec in (inp.get(section) or {}).items():
            if section == "required":
                req.append(field_name)
            t = spec[0] if isinstance(spec, list) and spec and isinstance(spec[0], str) else None
            if t and t != "COMBO":
                ins[field_name] = t
    return {"out": outs, "in": ins, "req": req}


def _field_spec_entry(info: dict) -> dict:
    """Extract combo choices (legacy, V3 `COMBO` and V3 `COMFY_DYNAMICCOMBO_V3` dotted
    sub-fields), numeric bounds, tooltip voice hints and `audio_upload` flags for ONE
    `/object_info` class entry."""
    fields: dict = {}
    inp = info.get("input") or {}
    for section in ("required", "optional"):
        for fn, fspec in (inp.get(section) or {}).items():
            if not (isinstance(fspec, list) and fspec):
                continue
            head = fspec[0]
            meta = fspec[1] if len(fspec) > 1 and isinstance(fspec[1], dict) else {}
            entry: dict = {}
            if isinstance(head, list):
                entry["choices"] = list(head)
            elif head == "COMBO" and isinstance(meta.get("options"), list):
                entry["choices"] = list(meta["options"])
            elif head == "COMFY_DYNAMICCOMBO_V3" and isinstance(meta.get("options"), list):
                opt_keys = []
                for opt in meta["options"]:
                    if not isinstance(opt, dict):
                        continue
                    okey = opt.get("key")
                    if okey not in (None, ""):
                        opt_keys.append(okey)
                    sub_inp = opt.get("inputs")
                    if isinstance(sub_inp, dict):
                        sub_fields = _field_spec_entry({"input": sub_inp})
                        for sfn, sspec in sub_fields.items():
                            if okey not in (None, ""):
                                fields[f"{fn}[{okey}].{sfn}"] = sspec
                            fields.setdefault(f"{fn}.{sfn}", sspec)
                if opt_keys:
                    entry["choices"] = opt_keys
            elif head in ("INT", "FLOAT") and meta:
                for k in ("min", "max", "step", "default"):
                    v = meta.get(k)
                    if isinstance(v, (int, float)) and not isinstance(v, bool):
                        entry[k] = v
            elif head == "STRING" and fn.lower() in _TTS_VOICE_PARAMS and meta.get("tooltip"):
                vnames, vlangs = _parse_tooltip_voices(meta["tooltip"])
                if vnames:
                    entry["tooltip_voices"] = vnames
                    entry["tooltip_voice_langs"] = vlangs
            if meta.get("audio_upload"):
                entry["audio_upload"] = True
            if entry:
                fields[fn] = entry
    return fields


def _comfy_field_specs(object_info: dict) -> dict:
    """`{class: {field: {"choices": [...], "min": ..., "audio_upload": ...}}}` for
    every class in `/object_info` — feeds schema choices/ranges and LoadAudio upload
    detection without any extra HTTP request."""
    out: dict = {}
    for cls, info in (object_info or {}).items():
        if isinstance(info, dict):
            spec = _field_spec_entry(info)
            if spec:
                out[cls] = spec
    return out


def _comfy_node_types(object_info: dict) -> dict:
    """`{class: {"out":[type],"in":{field:type}}}` for every class in /object_info —
    the slot-type map the bypass rewiring needs. Built once at discovery from the same
    fetch as _comfy_models/_comfy_loras (no extra request)."""
    return {cls: _node_type_entry(info) for cls, info in (object_info or {}).items()
            if isinstance(info, dict)}


def _gen_values(req: NormalizedRequest) -> dict:
    """Flatten a request's logical generation values into one {param: value} dict
    the mapping can draw from: inputs (prompt/negative), params (width/steps/…),
    `params.extra` (workflow-specific knobs), and the resolved model."""
    values = {k: v for k, v in req.inputs.items() if v is not None}
    params = dict(req.params)
    extra = params.pop("extra", None) or {}
    values.update({k: v for k, v in params.items() if v is not None})
    values.update(extra)
    if req.real_model:
        values["model"] = req.real_model
    return values


def comfy_input_dir(backend: dict) -> str:
    """The explicitly configured input directory as the ComfyUI process sees it."""
    return (backend.get("comfy_input_dir") or "").rstrip("/")


def input_path_ref(backend: dict, stored: str) -> str:
    """The uploaded file's absolute path in this backend's input dir, so the
    workflow can load it without a load-from-input node. Falls back to the bare
    stored name when no input dir is known — only a load-from-input node can
    resolve that."""
    indir = comfy_input_dir(backend)
    return f"{indir}/{stored}" if indir else stored


def _parse_object_info(raw: bytes) -> tuple:
    """(node_types, models, loras, field_specs) from a raw /object_info body — the CPU
    part of a ComfyUI discovery, run via asyncio.to_thread."""
    oi = json.loads(raw)
    return _comfy_node_types(oi), _comfy_models(oi), _comfy_loras(oi), _comfy_field_specs(oi)


@dataclass
class BuiltPrompt:
    """What `_build_prompt` produced: the final workflow, the mapping it was built with,
    the job summary, the input names this job wrote (post-success cleanup) and the
    GenIO that holds them — RunPod's io carries the collected inputs to `_execute`."""
    wf: dict
    mapping: dict
    summary: dict
    uploaded: list
    io: "GenIO"


class GenIO:
    """Every backend I/O `_build_prompt` does, behind one per-REQUEST object (never
    stored on the adapter: concurrent jobs on one adapter must not share inputs).
    ComfyIO talks to a ComfyUI over HTTP; RunpodIO collects the inputs into the /run
    payload. Keeping the build behind this seam is what makes a local and a RunPod
    candidate of one alias run the SAME workflow (tests/test_gen_build.py)."""

    async def put_image(self, name: str, data: bytes) -> str:
        raise NotImplementedError

    async def put_file(self, name: str, data: bytes) -> str:
        raise NotImplementedError

    async def placeholder(self) -> str:
        raise NotImplementedError

    def files_unsupported(self) -> Optional[str]:
        """Why client files cannot be placed on this backend, None when they can."""
        return None

    def name_refusal(self, name: str, param: str) -> Optional[str]:
        """Why input file `name` (for request param `param`) cannot be placed on this
        backend, None when it can — asked BEFORE anything is sent."""
        return None

    def input_ref(self, stored: str) -> str:
        raise NotImplementedError

    async def node_types(self, wf: dict, ids: list) -> dict:
        raise NotImplementedError

    async def field_specs(self, classes: set) -> dict:
        return {}

    async def cleanup(self, names: list) -> None:
        return None


class ComfyIO(GenIO):
    """GenIO of a ComfyUI backend — today's upload/object_info code, unchanged."""

    def __init__(self, adapter: "ComfyUIAdapter"):
        self.a = adapter

    async def put_image(self, name: str, data: bytes) -> str:
        async with _pooled_client(self.a.ctx) as c:
            return await self.a._upload_image(c, data, name)       # raises → job fails

    async def put_file(self, name: str, data: bytes) -> str:
        return await self.a.upload_input(data, name)               # raises with the reply

    async def placeholder(self) -> str:
        async with _pooled_client(self.a.ctx) as c:
            return await self.a._upload_placeholder(c)

    def files_unsupported(self) -> Optional[str]:
        if comfy_input_dir(self.a.backend):
            return None
        return (f"backend '{self.a.name}' has no comfy_input_dir "
                "— cannot resolve uploaded file to an absolute path")

    def input_ref(self, stored: str) -> str:
        return input_path_ref(self.a.backend, stored)

    async def node_types(self, wf: dict, ids: list) -> dict:
        return await self.a._node_types_for(wf, ids)

    async def field_specs(self, classes: set) -> dict:
        return await self.a.field_specs_for(classes)

    async def cleanup(self, names: list) -> None:
        await self.a._cleanup_uploads(names)


class ComfyUIAdapter(BackendAdapter):
    """ComfyUI image/video/audio backend. discover() via /object_info; generate()
    submits a parametrized workflow and polls /history, then fetches /view."""

    type = "comfyui"
    serves_generation = True

    def __init__(self, backend: dict, ctx: AdapterContext):
        super().__init__(backend, ctx)
        self._node_types: dict = {}      # {class: {"out":[type],"in":{field:type}}} — bypass slot types
        self._field_specs: dict = {}     # {class: {field: {"choices":[...], "min":..., "audio_upload":...}}}
        # executor watchdog (discover-driven): pending head seen while nothing ran
        self._stuck_head: Optional[str] = None
        self._stuck_since: float = 0.0
        self.exec_stuck: bool = False
        self.last_restart: float = 0.0        # ts of the last restart() call (cooldown)
        self.last_restart_result: str = ""    # "" | running | ok | timeout | no-manager
        self._prompts: dict = {}              # job id → the ComfyUI prompt it runs (cancel target)
        self._oi_cache: Optional[tuple] = None  # (sha256 of /object_info, its parsed result)
        self.device_vram_total: Optional[int] = None

    async def discover(self, client: httpx.AsyncClient) -> Capabilities:
        url = self.backend["url"].rstrip("/")
        resp = await client.get(f"{url}/object_info", timeout=_COMFY_DISCOVERY_TIMEOUT)
        resp.raise_for_status()
        # Several MB of JSON per poll (every 30 s, every 3 s while DOWN and calls wait):
        # parsed and walked in a worker thread, never on the event loop. A thread does
        # not free the loop from json.loads, though — it holds the GIL (~16 ms stall per
        # poll, measured 2026-11-18) — so an UNCHANGED body is not parsed at all: its
        # sha256 (hashlib releases the GIL) is compared with the last poll's.
        raw = resp.content
        digest = await asyncio.to_thread(lambda: hashlib.sha256(raw).digest())
        if self._oi_cache is None or self._oi_cache[0] != digest:
            self._oi_cache = (digest, await asyncio.to_thread(_parse_object_info, raw))
        node_types, models, loras, field_specs = self._oi_cache[1]
        self._node_types = node_types                 # cache slot types for bypass (free — same fetch)
        self._field_specs = field_specs               # cache combo choices + numeric bounds for schema
        # copies: what a caller does to the sets must not reach the next poll's result
        caps = Capabilities(models=set(models), loras=set(loras), pricing={})
        qr = await client.get(f"{url}/queue", timeout=_COMFY_DISCOVERY_TIMEOUT)
        qr.raise_for_status()
        self._check_executor(qr.json())               # raises ComfyExecutorStuck → DOWN path
        await self._probe_device_vram(client, url)
        return caps

    async def _probe_device_vram(self, client: httpx.AsyncClient, url: str) -> None:
        """Best-effort total device VRAM (bytes) from /system_stats — never fails
        discovery, and any error or non-200 leaves the previous value standing."""
        try:
            r = await client.get(f"{url}/system_stats", timeout=3.0)
            if r.status_code != 200:
                return
            _, total = nodeprofile.parse_system_stats(r.json())
            if total:
                self.device_vram_total = total
        except Exception:
            pass

    def _check_executor(self, queue: dict) -> None:
        """Watchdog: prompts waiting while nothing runs, same head prompt across
        ≥2 consecutive checks AND ≥stuck_after_s → ComfyExecutorStuck. A transient
        idle moment between dequeues changes the head / empties pending → reset."""
        pending = queue.get("queue_pending") or []
        running = queue.get("queue_running") or []
        head = None
        if pending and not running:
            entry = pending[0]
            head = entry[1] if isinstance(entry, (list, tuple)) and len(entry) > 1 else str(entry)
        if head is None or head != self._stuck_head:
            self._stuck_head = head               # None (healthy) or new tracking baseline
            self._stuck_since = time.time()
            self.exec_stuck = False
            return
        # same head again, still nothing running
        after = float(self.backend.get("stuck_after_s") or _COMFY_STUCK_AFTER_S)
        if time.time() - self._stuck_since >= after:
            self.exec_stuck = True
            raise ComfyExecutorStuck(
                f"executor stuck: {len(pending)} prompt(s) pending, none running for "
                f"{int(time.time() - self._stuck_since)}s (head {head})")

    def adopt_state(self, old: BackendAdapter) -> None:
        """Keep what a settings change does not invalidate: the restart cooldown (a stuck
        box must not be restarted again because someone edited its form), the running
        jobs' prompts — the SAME dict, since the old instance's generate() keeps writing
        it — and, while the URL is unchanged, the slot-type cache and the watchdog."""
        if not isinstance(old, ComfyUIAdapter):
            return
        self._prompts = old._prompts
        self.last_restart, self.last_restart_result = old.last_restart, old.last_restart_result
        self.adopt_discovery(old)

    def adopt_discovery(self, old: BackendAdapter) -> None:
        """The slot-type cache, watchdog and device VRAM — while the URL is unchanged
        (a poll of the old host says nothing about the new one)."""
        if isinstance(old, ComfyUIAdapter) and old.backend.get("url") == self.backend.get("url"):
            self._node_types = old._node_types
            self._field_specs = old._field_specs
            self._oi_cache = old._oi_cache
            self._stuck_head, self._stuck_since = old._stuck_head, old._stuck_since
            self.exec_stuck = old.exec_stuck
            if old.device_vram_total is not None:
                self.device_vram_total = old.device_vram_total

    async def cancel(self, job_id: str = "") -> None:
        """Stop the prompt job `job_id` submitted here — only that one (_stop_prompt). A job
        with no submitted prompt (still queued in the gateway) touches nothing. The normal
        cancel path does not come here: main cancels the worker task, whose generate()
        stops its own prompt on the way out; this is the fallback without such a task."""
        pid = self._prompts.get(job_id) if job_id else None
        if not pid:
            return
        try:
            async with _pooled_client(self.ctx) as client:
                await self._stop_prompt(client, self.backend["url"].rstrip("/"), pid)
        except Exception:
            pass

    async def _stop_prompt(self, client, url: str, prompt_id: str) -> str:
        """Stop ONE prompt of ours and nothing else; returns where it was.

        ComfyUI's bare `POST /interrupt` stops whatever is EXECUTING. Sent for a job whose
        prompt was still waiting — a cancel of a queued job, a `max_wait` expiry while the
        box ran someone else's prompt — it killed another job's run, which then failed
        over and could even be charged an execution fault (review 2026-09-18, K3). So ask
        /queue first: running → `/interrupt` naming the prompt (current ComfyUI interrupts
        only a matching prompt; an older one ignores the body, and ours IS the one running);
        pending → `/queue {"delete": [id]}`; neither, or /queue unreadable → leave the
        backend alone (a stop we cannot aim is worse than one we skip)."""
        try:
            qr = await client.get(f"{url}/queue", timeout=5.0)
            where = _prompt_queue_state(qr.json(), prompt_id) if qr.status_code == 200 else None
            if qr.status_code != 200:
                return "unknown"
            if where == "running":
                await client.post(f"{url}/interrupt", json={"prompt_id": prompt_id}, timeout=5.0)
            elif where == "pending":
                await client.post(f"{url}/queue", json={"delete": [prompt_id]}, timeout=5.0)
            return where or "gone"
        except Exception:
            return "unknown"

    async def restart(self) -> str:
        """Restart the ComfyUI service via the ComfyUI-Manager reboot endpoint.
        The process kills itself mid-response, so a transport error on the POST is
        the EXPECTED success signal; systemd (Restart=always) brings it back. A 404
        means the Manager extension is missing → RuntimeError, no wait loop."""
        url = self.backend["url"].rstrip("/")
        self.last_restart = time.time()
        self.last_restart_result = "running"
        try:
            async with _pooled_client(self.ctx) as client:
                r = await client.post(f"{url}/manager/reboot", timeout=5.0)
            if r.status_code == 404:
                self.last_restart_result = "no-manager"
                raise RuntimeError("ComfyUI-Manager not installed (/manager/reboot → 404)")
        except (httpx.TransportError, httpx.TimeoutException):
            pass                                   # process died mid-response — expected
        deadline = time.time() + _COMFY_RESTART_WAIT_S
        while time.time() < deadline:
            await asyncio.sleep(3.0)
            try:
                async with _pooled_client(self.ctx) as client:
                    r = await client.get(f"{url}/object_info", timeout=_COMFY_DISCOVERY_TIMEOUT)
                if r.status_code == 200:
                    self._stuck_head = None
                    self.exec_stuck = False
                    self.last_restart_result = "ok"
                    logger.info(f"[{self.name}] ComfyUI back up after restart")
                    return "ok"
            except Exception:
                pass                               # still rebooting
        self.last_restart_result = "timeout"
        logger.warning(f"[{self.name}] ComfyUI not back {_COMFY_RESTART_WAIT_S:.0f}s after restart")
        return "timeout"

    async def _node_types_for(self, wf: dict, bypass_ids: list) -> dict:
        """Slot types for the classes of the nodes about to be bypassed. Uses the
        discovery cache; lazily fetches per-class /object_info/{class} for any class the
        cache lacks (a generate() before the first discovery). A failed fetch just leaves
        that class absent → _apply_bypass falls back to its single-link heuristic."""
        need = {(wf.get(str(n)) or {}).get("class_type") for n in bypass_ids}
        need = {c for c in need if c and c not in self._node_types}
        if not need:
            return self._node_types
        url = self.backend["url"].rstrip("/")
        async with _pooled_client(self.ctx) as c:
            for cls in need:
                try:
                    r = await c.get(f"{url}/object_info/{cls}", timeout=_COMFY_DISCOVERY_TIMEOUT)
                    if r.status_code == 200:
                        info = (r.json() or {}).get(cls)
                        if isinstance(info, dict):
                            self._node_types[cls] = _node_type_entry(info)
                            spec = _field_spec_entry(info)
                            if spec:
                                self._field_specs[cls] = spec
                except Exception as e:
                    logger.warning(f"[{self.name}] object_info for bypass class '{cls}' "
                                   f"unavailable ({type(e).__name__}) — single-link fallback")
        return self._node_types

    async def field_specs_for(self, classes: set) -> dict:
        """Widget specs (`choices`, numeric bounds, `audio_upload`) for `classes` from
        the discovery cache, lazily fetching `/object_info/{cls}` only before the first
        full discovery poll (once `_oi_cache` is populated, every installed class is
        already in `_node_types` / `_field_specs`). Aborts on the first
        `httpx.TransportError` instead of spending a 5 s timeout per class on an
        unreachable host."""
        if self._oi_cache is not None:
            return self._field_specs
        need = {str(c) for c in (classes or ())
                if c and str(c) not in self._field_specs and str(c) not in self._node_types}
        if not need:
            return self._field_specs
        url = (self.backend.get("url") or "").rstrip("/")
        if not url:
            return self._field_specs
        async with _pooled_client(self.ctx) as c:
            for cls in need:
                try:
                    r = await c.get(f"{url}/object_info/{cls}", timeout=5.0)
                    if r.status_code == 200:
                        info = (r.json() or {}).get(cls)
                        if isinstance(info, dict):
                            self._node_types[cls] = _node_type_entry(info)
                            spec = _field_spec_entry(info)
                            if spec:
                                self._field_specs[cls] = spec
                except httpx.TransportError as e:
                    logger.debug(f"[{self.name}] object_info for schema class '{cls}' "
                                 f"unavailable ({type(e).__name__}) — aborting live probe")
                    break
                except Exception as e:
                    logger.debug(f"[{self.name}] object_info for schema class '{cls}' "
                                 f"unavailable ({type(e).__name__})")
        return self._field_specs

    def _load_workflow(self, path: Optional[str]) -> dict:
        if not path:
            raise FileNotFoundError(f"{self.name}: no workflow configured for this alias")
        if not os.path.exists(path):
            raise FileNotFoundError(f"{self.name}: workflow file not found: {path}")
        with open(path) as f:
            return json.load(f)

    def _workflow_for(self, req: NormalizedRequest) -> dict:
        """A fresh, mutable copy of the workflow to inject into — preferring the
        gateway-owned JSON (registered via the UI), else a file path (share)."""
        if req.workflow_json is not None:
            return copy.deepcopy(req.workflow_json)            # never mutate the stored one
        return self._load_workflow(req.workflow)

    async def _post_upload(self, client: httpx.AsyncClient, data: bytes, name: str,
                           content_type: str):
        """The one ComfyUI `/upload/image` POST (overwrite=true; ComfyUI has no
        delete-input API, so overwriting is also how we release the space again —
        see _cleanup_uploads). Returns the raw response; callers apply their own
        success/subfolder + error policy."""
        url = self.backend["url"].rstrip("/")
        return await client.post(f"{url}/upload/image",
                                 files={"image": (name, data, content_type)},
                                 data={"overwrite": "true"},
                                 timeout=_upload_timeout_for(len(data)))

    async def _upload_image(self, client: httpx.AsyncClient, data: bytes, name: str) -> str:
        """Upload one input image into this backend's ComfyUI input dir; returns the
        stored name. RAISES on failure, like upload_input(): a swallowed error used to
        leave the workflow pointing at a name whose file was never written — ComfyUI
        would then run against whatever bytes already sat there (another job's image).
        Failing the job is the only honest outcome."""
        r = await self._post_upload(client, data, name, "image/png")
        if r.status_code != 200:
            raise RuntimeError(f"image upload '{name}' to '{self.backend.get('name')}' failed "
                               f"(HTTP {r.status_code}: {r.text[:200]})")
        try:
            return (r.json() or {}).get("name", name)
        except Exception:
            return name                                  # 200 without JSON: the name we asked for

    async def _upload_placeholder(self, client: httpx.AsyncClient) -> str:
        """The 8×8 grey filler for empty image slots. Best-effort ON PURPOSE (the one
        exception to the rule above): the file is a shared CONSTANT, so a failed upload
        can only mean the already-present placeholder stays — never someone else's data."""
        try:
            return await self._upload_image(client, _PLACEHOLDER_PNG, _PLACEHOLDER_NAME)
        except Exception as e:
            logger.debug(f"[{self.name}] placeholder upload failed ({e}) — "
                         f"using '{_PLACEHOLDER_NAME}' as-is")
            return _PLACEHOLDER_NAME

    async def _cleanup_uploads(self, names: list) -> None:
        """Best-effort garbage control for job-unique input files: overwrite each with
        the 72-byte placeholder, so a finished job leaves a stub instead of a 40 MB mesh
        (ComfyUI has no delete-input API). Call ONLY after a clean success — after a
        timeout/interrupt the ComfyUI prompt may still be running and about to read the
        file. Never raises: cleanup failure is cosmetic, the job is already done."""
        if not names:
            return
        try:
            async with _pooled_client(self.ctx) as c:
                for n in dict.fromkeys(names):           # dedupe, keep order
                    try:
                        await self._post_upload(c, _PLACEHOLDER_PNG, n, "image/png")
                    except Exception as e:
                        logger.debug(f"[{self.name}] input cleanup '{n}' failed: {e}")
        except Exception as e:                           # client/pool trouble — still not the job's problem
            logger.debug(f"[{self.name}] input cleanup skipped: {e}")

    async def upload_input(self, data: bytes, name: str,
                           content_type: str = "application/octet-stream") -> str:
        """Upload an arbitrary input file into this backend's ComfyUI input dir
        and return its stored name. Raises on failure rather than letting a
        workflow run against an absent or stale input."""
        if content_type == "application/octet-stream" and name:
            content_type = mimetypes.guess_type(name)[0] or content_type
        async with _pooled_client(self.ctx) as c:
            r = await self._post_upload(c, data, name, content_type)
        if r.status_code != 200:
            raise RuntimeError(f"file upload '{name}' to '{self.backend.get('name')}' failed "
                               f"(HTTP {r.status_code}: {r.text[:200]})")
        j = r.json() or {}
        sub = (j.get("subfolder") or "").strip("/")
        nm = j.get("name", name)
        return f"{sub}/{nm}" if sub else nm


    async def _resolve_image_sentinels(self, fixed: list, io: Optional["GenIO"] = None) -> list:
        """Replace the placeholder sentinel in fixed bindings with the uploaded 8×8
        placeholder's name (a leftover legacy upload pin counts as one — see
        LEGACY_UPLOAD_SENTINEL)."""
        sentinels = (PLACEHOLDER_SENTINEL, LEGACY_UPLOAD_SENTINEL)
        if not any(b.get("value") in sentinels for b in fixed):
            return fixed
        ph = await (io or ComfyIO(self)).placeholder()
        return [({**b, "value": ph} if b.get("value") in sentinels and ph else b) for b in fixed]

    async def _apply_image_params(self, wf: dict, mapping: dict, params: list,
                                  uploads: dict, prefix: str, used: list,
                                  node_types: dict, pruned: dict,
                                  extra_bypass: list, io: "GenIO") -> list:
        """Per request-field image params: upload that field's image (or the 8×8
        placeholder when none was provided) and set the loader node's field to the
        stored name. Each param gets its own JOB-UNIQUE input file (`<prefix>_<param>`),
        so several images coexist within a job and no concurrent job can overwrite one
        of them between /prompt and execution. `used` collects the names for the
        post-success cleanup; `pruned` collects `{param: [node ids]}` for the ones an
        `on_empty: disable` slot took out (job summary + the output-node check) and
        `extra_bypass` the same slot's `on_empty_bypass` ids, handed to the one
        `_apply_bypass` pass at the end of `_build_prompt` (see slot_empty_bypass)."""
        if not params:
            return []
        applied = []
        for p in params:
            m = mapping.get(p) or {}
            nid, fld = m.get("node"), m.get("field")
            if not (nid and fld):
                continue
            data = uploads.get(p)
            if data:
                slot = upload_slot_name(prefix, p)
                why = io.name_refusal(slot, p)
                if why:
                    raise RuntimeError(why)
                name = await io.put_image(slot, bytes(data))   # raises → job fails
                used.append(slot)
            else:
                mode = slot_empty_mode(m)
                if mode == "required":
                    continue              # no 8×8 fallback (e.g. inpaint image/mask) →
                                          # keep the workflow's own value / error if empty
                if mode == "disable":     # drop the loader AND whatever cannot run
                    # without it (dead branch) — except the slot's opt-in extras,
                    # which are bypassed (not pruned), so a node in the main path is
                    # skipped without cutting the path behind it
                    extras = slot_empty_bypass(m)
                    gone = _prune_branch(wf, nid, node_types, keep=extras)
                    if gone:
                        pruned[p] = gone
                    extra_bypass.extend(extras)
                    applied.append(p)
                    continue
                name = await io.placeholder()
            wf.setdefault(nid, {}).setdefault("inputs", {})[fld] = name
            applied.append(p)
        return applied

    def _is_input_dir_file_target(self, wf: dict, nid: str, fld: str,
                                  field_specs: Optional[dict] = None) -> bool:
        """True when `(nid, fld)` is a ComfyUI input-dir loader (e.g. `LoadAudio` or any
        field declaring `audio_upload: true` in `/object_info`) that expects the bare
        stored filename inside `ComfyUI/input/` rather than an absolute filesystem path."""
        cls = ((wf or {}).get(str(nid)) or {}).get("class_type")
        if is_audio_loader_class(cls):
            return True
        specs = field_specs if field_specs is not None else self._field_specs
        return bool(((specs.get(cls) or {}).get(fld) or {}).get("audio_upload")) if cls else False

    async def _apply_file_params(self, wf: dict, mapping: dict, files: dict,
                                 protected: set, prefix: str, used: list,
                                 io: "GenIO") -> list:
        """Client-supplied non-image files (`files:{param: …}`, e.g. a mesh or reference
        audio): upload each into THIS backend's input dir under a JOB-UNIQUE name
        (`<prefix>_<param>.<ext>`; the client's filename only contributes the extension)
        and inject it into the mapped param.

        Input-dir loaders (`LoadAudio`, `audio_upload: true`) receive the bare stored
        filename inside `ComfyUI/input/` (just like `LoadImage`) and do not require
        `comfy_input_dir`. Path loaders (`PrimitiveString`, `GeomPackLoadMeshPath`,
        `VHS_LoadAudio`) receive the ABSOLUTE path via `io.input_ref(stored)` and fail
        if `comfy_input_dir` is unknown."""
        if not files:
            return []
        targets = {}
        needs_abs = False
        file_classes = set()
        for p in files:
            m = mapping.get(p) or {}
            nid, fld = m.get("node"), m.get("field")
            if nid and fld:
                cls = ((wf or {}).get(str(nid)) or {}).get("class_type")
                if cls:
                    file_classes.add(str(cls))
        fspecs = await io.field_specs(file_classes) if file_classes else {}
        for p in files:
            m = mapping.get(p) or {}                    # keyed by param — the endpoint already
            nid, fld = m.get("node"), m.get("field")    # resolved label→param against the mapping
            if not (nid and fld):
                raise RuntimeError(f"uploaded file for '{p}' has no mapping on this backend's "
                                   "workflow — cannot place it")
            if (nid, fld) in protected:
                targets[p] = (nid, fld, True, False)
                continue
            bare = self._is_input_dir_file_target(wf, nid, fld, fspecs)
            targets[p] = (nid, fld, False, bare)
            if not bare:
                needs_abs = True
        if needs_abs:
            why = io.files_unsupported()
            if why:
                raise RuntimeError(why)
        applied = []
        for p, (name, data) in files.items():
            nid, fld, is_prot, bare = targets[p]
            if is_prot:                                 # admin pin stays authoritative (repo-wide rule)
                logger.warning(f"[{self.name}] uploaded file for '{p}' ignored — "
                               f"node {nid}.{fld} is pinned by the alias")
                continue
            slot = upload_slot_name(prefix, p, os.path.splitext(name or "")[1] or "bin")
            why = io.name_refusal(slot, p)
            if why:
                raise RuntimeError(why)
            stored = await io.put_file(slot, bytes(data))   # raises → job fails with the reply
            used.append(slot)
            wf.setdefault(nid, {}).setdefault("inputs", {})[fld] = stored if bare else io.input_ref(stored)
            applied.append(p)
        return applied

    async def _autofill_empty_images(self, wf: dict, mapping: dict, io: "GenIO") -> list:
        """Any image-loader node still left with an empty `image` (not a mapped
        request field) → fill it with the 8×8 placeholder, so ComfyUI never tries to
        open the input/ directory. Mapped image fields are handled per-field above.

        Slots a `required`/`disable` request-field maps to are never auto-filled:
        `required` is left empty so ComfyUI errors clearly, `disable` was already pruned."""
        skip = {(m or {}).get("node") for m in (mapping or {}).values()
                if slot_empty_mode(m) in ("required", "disable")}
        empty = [nid for nid, n in wf.items()
                 if is_img_loader_class(n.get("class_type"))
                 and not (n.get("inputs") or {}).get("image")
                 and nid not in skip]
        if not empty:
            return []
        name = await io.placeholder()
        for nid in empty:
            wf[nid].setdefault("inputs", {})["image"] = name
        return empty

    def model_set_key(self, req: NormalizedRequest) -> Optional[str]:
        """What THIS request will load, as `scheduler.model_set_key` sees it — the
        workflow after the same injections `generate()` applies to its loaders (pins,
        the LoRA list/cascade, mapped params, label aliasing), minus the uploads and
        the bypass resolution, which touch no weight set. Pure: no I/O, and the stored
        workflow is copied first. None when nothing recognisable is loaded (the caller
        keys on the alias then)."""
        try:
            wf = self._workflow_for(req)
            fixed = [f for f in (req.fixed or []) if isinstance(f, dict)]
            _apply_fixed(wf, fixed)
            protected = {(f.get("node"), f.get("field")) for f in fixed if f.get("node") and f.get("field")}
            values = _gen_values(req)
            mapping = req.node_mapping or suggest_mapping(wf)
            for prm, m in mapping.items():
                lbl = ((m or {}).get("label") or "").strip()
                if lbl and lbl != prm and lbl in values and prm not in values:
                    values[prm] = values.pop(lbl)
            _apply_lora_list(wf, mapping, req.loras or [], self.ctx.loras_of(self.bid))
            _apply_lora_cascade(wf, values)
            _apply_mapping(wf, mapping, values, protected)
            return scheduler.model_set_key(wf, req.bypass or [])
        except Exception as e:                      # a key is a hint, never a failure
            logger.debug(f"model_set_key on [{self.name}] failed: {e}")
            return None

    def _new_io(self, req: NormalizedRequest) -> "GenIO":
        return ComfyIO(self)

    async def _build_prompt(self, req: NormalizedRequest, io: "GenIO") -> BuiltPrompt:
        """Everything before the submit: the workflow with pins, mapped values, LoRAs,
        image/file inputs, the dead-branch prune and the bypass applied. Its ONLY backend
        I/O goes through `io` — so a RunPod candidate builds exactly what a local
        ComfyUI candidate builds (tests/test_gen_build.py)."""
        wf = self._workflow_for(req)
        # Identities for the job history, hashed BEFORE anything is injected: the
        # template + explicit mapping is the alias's workflow (an empty mapping means
        # suggest_mapping(wf), a pure function of the template, so the template covers
        # it); the RAW pins + backend bypass (before image sentinels become per-job
        # upload names) are per backend. Request-dependent slot bypasses stay out.
        workflow_sha = _stable_sha({"workflow": wf, "mapping": req.node_mapping or None})
        pins_sha = _stable_sha({"fixed": req.fixed or [], "bypass": req.bypass or []})
        # Every input file this job uploads lives under ONE job-unique prefix, and the
        # names it actually wrote are collected in `uploaded` for the post-success
        # cleanup. No two jobs ever address the same input file (see upload_slot_name).
        prefix = upload_prefix_for(req.upload_prefix)
        uploaded: list = []
        fixed = await self._resolve_image_sentinels(list(req.fixed or []), io)
        fixed_applied = _apply_fixed(wf, fixed)                # pin models / switches / ref-images
        protected = {(b.get("node"), b.get("field")) for b in fixed   # pins the API cannot override
                     if b.get("node") and b.get("field")}
        values = _gen_values(req)
        mapping = req.node_mapping or suggest_mapping(wf)      # explicit wins, convention is fallback
        # Labels are the EXTERNAL field names (mapping editor: "label overrides the
        # Playground label / API field name") — honor them as aliases: a client may
        # send {"seed": …} when the param is wired as e.g. `value` labelled "seed".
        for p, m in mapping.items():
            lbl = ((m or {}).get("label") or "").strip()
            if lbl and lbl != p and lbl in values and p not in values:
                values[p] = values.pop(lbl)
        # Auto-seed keys on the EFFECTIVE name (param or label), so a PrimitiveInt
        # wired as `value` + label "seed" gets a random seed instead of int('') 400s.
        seed_param = next((p for p, m in mapping.items()
                           if p == "seed" or ((m or {}).get("label") or "").strip().lower() == "seed"),
                          None)
        if seed_param and values.get(seed_param) in (None, ""):
            values[seed_param] = random_seed()
        # 🎲 request fields: drawn the same way unless the request sends a value. A pin
        # on the same node/field wins (protected) — its own draw is what runs.
        rolled = [p for p, m in mapping.items()
                  if (m or {}).get("random") and values.get(p) in (None, "")]
        for p in rolled:
            values[p] = random_seed()
        # every drawn value by node.field, for the job summary — the only place a good
        # random result can be reproduced from
        drawn = {f"{b['node']}.{b['field']}": fixed_applied[f"{b['node']}.{b['field']}"]
                 for b in fixed if b.get("random")
                 and f"{b.get('node')}.{b.get('field')}" in fixed_applied}
        # image request-fields are filled per-field (upload or 8×8 placeholder), not
        # via the scalar mapping — keep them out of _apply_mapping.
        img_params = image_params(wf, mapping)
        uploads = dict(req.upload_images or {})
        # Label aliasing for image slots (same as scalar params above): the schema
        # advertises a slot under its LABEL, so a client sends the image under the
        # label (`input_image`); remap it to the param the upload path keys on
        # (`image`), else the loader keeps its baked-in value.
        for p in img_params:
            lbl = ((mapping.get(p) or {}).get("label") or "").strip()
            if lbl and lbl != p and lbl in uploads and p not in uploads:
                uploads[p] = uploads.pop(lbl)
        upload_files = dict(req.upload_files or {})
        for p, m in mapping.items():
            lbl = ((m or {}).get("label") or "").strip()
            if lbl and lbl != p and lbl in upload_files and p not in upload_files:
                upload_files[p] = upload_files.pop(lbl)
        for p in img_params:
            values.pop(p, None)
        for p in upload_files:
            values.pop(p, None)              # the uploaded file feeds this param, not a stale scalar
        # TTS voice cloning: when a reference audio file is uploaded alongside a preset
        # `voice` param (e.g. ZONOS3-Mini), the reference audio overrides the preset —
        # drop any client `voice` value and neutralize the workflow's baked-in default.
        has_audio_upload = any(_is_audio_file_param(wf, p, mapping.get(p)) for p in upload_files)
        voice_targets: list[tuple[str, str, str]] = []
        if has_audio_upload:
            for p, m in mapping.items():
                if p in upload_files:
                    continue
                m = m or {}
                nid, fld = m.get("node"), m.get("field")
                if (not (nid and fld) or (nid, fld) in protected
                        or is_file_param(p, m) or is_image_field(wf, nid)):
                    continue
                ext_name = ((m.get("label") or "").strip() or p).lower()
                if ext_name in _TTS_VOICE_PARAMS or p.lower() in _TTS_VOICE_PARAMS:
                    voice_targets.append((p, str(nid), str(fld)))
                    values.pop(p, None)
        # `loras:[{name,strength}]` first (pairs resolved per group), then the flat
        # legacy lora_N params → remaining free slots.
        lora_placed = _apply_lora_list(wf, mapping, req.loras or [], self.ctx.loras_of(self.bid))
        lora_placed += _apply_lora_cascade(wf, values)    # client loras → next free stack slots
        applied = _apply_mapping(wf, mapping, values, protected)
        voice_overridden: list[str] = []
        if voice_targets:
            vnode_ids: list[str] = []
            vclasses: set[str] = set()
            for _, nid, _ in voice_targets:
                vnode_ids.append(nid)
                cls = ((wf.get(nid) or {}).get("class_type"))
                if cls:
                    vclasses.add(str(cls))
                for cid, _ in _downstream_targets(wf, nid):
                    vnode_ids.append(cid)
                    ccls = ((wf.get(cid) or {}).get("class_type"))
                    if ccls:
                        vclasses.add(str(ccls))
            vfspecs = await io.field_specs(vclasses) if vclasses else {}
            vntypes = await io.node_types(wf, vnode_ids) if vnode_ids else {}
            for p, nid, fld in voice_targets:
                if nid not in wf:
                    continue
                inputs = wf[nid].setdefault("inputs", {})
                fspec = _resolve_comfy_field_spec(wf, nid, fld, vfspecs)
                choices = fspec.get("choices") or []
                cls = ((wf.get(nid) or {}).get("class_type")) or ""
                req_fields = (vntypes.get(cls) or {}).get("req")
                if choices:
                    sentinel = next((s for s in _VOICE_SENTINELS if s in choices), None)
                    if sentinel is not None:
                        inputs[fld] = sentinel
                    elif req_fields is not None and fld not in req_fields:
                        inputs.pop(fld, None)
                    # Required combo without a neutral sentinel: leave the valid workflow
                    # default so ComfyUI validation succeeds while reference_audio runs.
                elif req_fields is not None and fld not in req_fields:
                    inputs.pop(fld, None)
                elif isinstance(inputs.get(fld), str):
                    inputs[fld] = ""
                voice_overridden.append(p)
        for p in rolled:
            m = mapping[p]
            if p in applied:                 # not shadowed by a pin on the same node/field
                drawn[f"{m.get('node')}.{m.get('field')}"] = applied[p]
        # An `on_empty: disable` slot left empty prunes a whole dead branch, which needs
        # each candidate class's required-input set. Loaded ONLY when such a slot is
        # actually empty; after discovery the cache already holds every class, so this
        # normally costs no request at all (and a cold cache stops the cascade safely).
        pruned: dict = {}
        extra_bypass: list = []          # the empty slots' `on_empty_bypass` ids (mode-4)
        prune_types = ({} if not any(not uploads.get(p)
                                     and slot_empty_mode(mapping.get(p)) == "disable"
                                     for p in img_params)
                       else await io.node_types(wf, list(wf)))
        img_applied = await self._apply_image_params(wf, mapping, img_params, uploads,
                                                     prefix, uploaded, prune_types, pruned,
                                                     extra_bypass, io)
        # A disabled slot that takes the alias's output node with it would submit a
        # workflow that cannot deliver anything — name the slot instead of letting the
        # job fail later as "produced no output".
        if pruned and req.output_node and req.output_node not in wf:
            culprit = next((p for p, ids in pruned.items() if req.output_node in ids),
                           next(iter(pruned)))
            raise RuntimeError(
                f"no image for '{culprit}' disabled node "
                f"{(mapping.get(culprit) or {}).get('node')} and everything downstream that "
                f"requires it, including the alias's output node {req.output_node} — "
                f"this slot is not optional in this workflow")
        files_applied = await self._apply_file_params(wf, mapping, upload_files,
                                                      protected, prefix, uploaded, io)
        autofilled = await self._autofill_empty_images(wf, mapping, io)
        # Bypass LAST — after every injection, so it rewires the FINAL link graph
        # (remove each bypassed node, reconnect consumers to its same-typed input).
        # The backend's own `bypass` and the empty image slots' `on_empty_bypass` run in
        # ONE pass: same mechanics, one `bypassed` entry in the summary, and a chain of
        # bypassed nodes resolves across both sources instead of only within one.
        # de-duplicated: a node may sit in the backend's list AND in an empty slot's
        # extras, and `_apply_bypass` reports what it was given — a doubled id in the
        # summary reads like the node was skipped twice.
        byp_ids = list(dict.fromkeys(str(x) for x in (list(req.bypass or []) + extra_bypass)))
        bypassed = _apply_bypass(wf, byp_ids,
                                 await io.node_types(wf, byp_ids))
        summary = {"applied": sorted(applied.keys()),
                   "seed": values.get(seed_param) if seed_param else None,
                   "fixed": sorted(fixed_applied.keys()),
                   "pins": fixed_applied,
                   "workflow_sha": workflow_sha, "pins_sha": pins_sha,
                   **({"random": drawn} if drawn else {}),
                   "loras": [f"{n}.{f}={v}" for n, f, v in lora_placed],
                   "images": sorted(img_applied), "autofilled_images": autofilled,
                   **({"disabled_nodes": pruned} if pruned else {}),
                   **({"files": sorted(files_applied)} if files_applied else {}),
                   **({"voice_overridden": sorted(voice_overridden)} if voice_overridden else {}),
                   **({"bypassed": bypassed} if bypassed else {})}
        return BuiltPrompt(wf, mapping, summary, uploaded, io)

    async def generate(self, req: NormalizedRequest) -> GenOutput:
        b = self.backend
        bname = self.name
        io = self._new_io(req)
        built = await self._build_prompt(req, io)
        wf, summary, uploaded = built.wf, built.summary, built.uploaded

        if not req.slot_held:            # a chain claims the slot itself and holds it across stages
            self.ctx.inflight_inc(self.bid)
        started = time.monotonic()
        log_on = self.ctx.log_enabled()
        try:
            # short per-request read timeout (NOT max_wait): a hung /history or /view read
            # then fails fast → the disconnect-grace/failover logic kicks in instead of
            # blocking the whole job for max_wait. The overall budget is the poll deadline.
            # Deliberately a per-job client (not the shared pool): the client-level
            # timeout shapes every submit/poll/fetch call below, and one client per
            # multi-second generation job costs nothing.
            timeout = httpx.Timeout(30.0, read=float(b.get("read_timeout", 60)))
            async with httpx.AsyncClient(timeout=timeout) as client:
                outputs, fetch, extra = await self._execute(req, built, client)
                blobs, rig, warnings = await self._deliver(req, wf, outputs, fetch)
        finally:
            if not req.slot_held:
                self.ctx.inflight_dec(self.bid)

        # Clean success only (any raise above skipped this): the prompt has finished, so
        # nothing will read these inputs again — shrink them to the 72-byte placeholder.
        # After a timeout/interrupt the ComfyUI prompt may STILL run and open the file,
        # so the failure paths deliberately leave the inputs alone.
        await io.cleanup(uploaded)
        elapsed_ms = int((time.monotonic() - started) * 1000)
        if log_on:
            logger.info(f"← [{bname}] {len(blobs)} artifact(s) in {elapsed_ms} ms")
        return GenOutput(blobs=blobs, meta={
            "backend": bname, "workflow": req.workflow,
            "elapsed_ms": elapsed_ms, **summary, **extra,
            **({"rig": rig} if rig else {}),
            **({"warnings": warnings} if warnings else {}),
        })

    async def _execute(self, req: NormalizedRequest, built: BuiltPrompt, client):
        """Submit the built prompt and wait for it: ComfyUI's /prompt + ws progress +
        /history poll. Returns (outputs, fetch, extra_meta) — `fetch(params)` reads one
        file the way delivery expects ((status, bytes), 404 = absent)."""
        b, wf, mapping = self.backend, built.wf, built.mapping
        url = b["url"].rstrip("/")
        bname = self.name
        log_on = self.ctx.log_enabled()
        poll_interval = float(b.get("poll_interval", 1.0))
        max_wait = float(b.get("max_wait", 600))
        # A client_id ties this prompt to our websocket listener below. ComfyUI
        # 0.30 broadcasts progress to everyone, 0.34 measurably does not — sending
        # the id is what makes the feed work on both, and it is inert otherwise.
        client_id = f"gw-{req.job_id or uuid.uuid4().hex[:12]}"
        profile = await self._load_profile(req)
        # Live progress runs BESIDE the /history poll, never instead of it: the
        # poll owns the job's outcome (and its timeout, disconnect grace and
        # failover), the socket only says how far along it is. If the socket
        # never connects the job is completely unaffected.
        # `run` times every node (nodeprofile.fold): it becomes this job's
        # meta.node_times on success, and with a `profile` from earlier runs the
        # feed reports the WHOLE workflow's progress instead of one node's.
        # The socket connects BEFORE the submit: ComfyUI drops messages addressed
        # to a client that is not connected yet, and on an idle box the first
        # `executing` (the loader) goes out right after /prompt answers. Until the
        # prompt_id is known, messages are buffered (`early`) and replayed through
        # the prompt_id gate.
        ws_state = {"prompt_id": None, "began": time.monotonic(),
                    "run": {}, "plan": list(wf),
                    "titles": _node_titles(wf), "profile": profile,
                    "ready": asyncio.Event()}
        ws_task = asyncio.create_task(
            self._ws_progress(url, client_id, req.job_id, ws_state))
        try:
            with contextlib.suppress(asyncio.TimeoutError):
                await asyncio.wait_for(ws_state["ready"].wait(), _WS_READY_WAIT_S)
            ws_state["run"]["submit_at"] = time.monotonic()
            pr = await client.post(f"{url}/prompt",
                                   json={"prompt": wf, "client_id": client_id})
            if pr.status_code != 200:
                raise RuntimeError(_comfy_prompt_error(pr.status_code, pr.text, wf, mapping))
            submitted = pr.json() or {}
            # A PARTLY invalid workflow still returns 200 AND a prompt_id: ComfyUI
            # queues the branches it can run and reports the rest in `node_errors`
            # (measured — one wrong link type). Letting that run would deliver
            # silently less than the alias configures, so a non-empty node_errors
            # fails the job here, before anything occupies the GPU.
            if submitted.get("node_errors"):
                raise RuntimeError(_comfy_prompt_error(pr.status_code, pr.text, wf, mapping))
            prompt_id = submitted.get("prompt_id")
            if not prompt_id:
                raise RuntimeError("ComfyUI returned no prompt_id")
        except BaseException:
            ws_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await ws_task
            raise
        ws_state["prompt_id"] = prompt_id

        async def sample_vram():
            # VRAM in use, booked on the node that runs right now (nodeprofile.note_hw).
            # /system_stats works on every ComfyUI; GPU LOAD is not in it — that comes
            # from the Crystools broadcast on the socket (_note_monitor), where present.
            r = await client.get(f"{url}/system_stats", timeout=3.0)
            if r.status_code != 200:
                return
            body = r.json()
            used, total = nodeprofile.parse_system_stats(body)
            proc = nodeprofile.parse_torch_vram(body)
            if used is not None or proc is not None:
                nodeprofile.note_hw(ws_state["run"], time.monotonic(),
                                    vram=used, vram_total=total, vram_proc=proc)
        if log_on:
            logger.info(f"→ [{bname}] queued {prompt_id} (workflow {os.path.basename(req.workflow or '?')})")
        if req.job_id:
            self._prompts[req.job_id] = prompt_id      # what a cancel may stop
        try:
            outputs = await self._poll(client, url, prompt_id, poll_interval, max_wait,
                                       sample=sample_vram)
        except asyncio.CancelledError:
            # The job was cancelled (main.cancel_generation cancels this task): stop
            # OUR prompt on the way out — targeted, see _stop_prompt — or it keeps
            # the GPU busy for a result nobody will fetch.
            with contextlib.suppress(Exception):
                await asyncio.wait_for(self._stop_prompt(client, url, prompt_id), 10.0)
            raise
        finally:
            ws_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await ws_task
            if req.job_id:
                self.ctx.note_progress(req.job_id, None)   # the row owns it now
                if self._prompts.get(req.job_id) == prompt_id:
                    self._prompts.pop(req.job_id, None)

        # Success only: the ws task is gone (finally above), so the run state is ours.
        # The record lands in the job's meta and feeds the next run's profile.
        extra = {}
        rec = nodeprofile.record(ws_state["run"], ws_state["titles"], time.monotonic())
        if rec:
            extra["node_times"] = rec

        async def fetch(params: dict):
            r = await client.get(f"{url}/view", params=params)
            return r.status_code, r.content
        return outputs, fetch, extra

    async def _load_profile(self, req: NormalizedRequest) -> Optional[dict]:
        """The alias's per-node timing profile for this backend (or, flagged foreign,
        from its other backends) — None without history. Best-effort: a store hiccup
        just means the node-level progress of before."""
        if not req.job_id or not req.alias:
            return None
        try:
            return await asyncio.to_thread(self.ctx.gen_profile, req.alias, self.name)
        except Exception as e:
            logger.debug(f"[{self.name}] node profile unavailable: {e}")
            return None

    async def _deliver(self, req: NormalizedRequest, wf: dict, outputs: dict, fetch):
        """Turn the outputs into the delivery (cases / node / globs, normalisation,
        validation) — reading every file through `fetch`."""
        rig, warnings = None, []
        if req.output_cases:                 # conditional case delivery (+ rig + validation)
            blobs, rig = await self._fetch_by_cases(fetch, outputs, req.output_cases)
            if not blobs:
                raise RuntimeError(f"no output case matched (rigs: "
                                   f"{[c.get('rig') for c in req.output_cases]}; nodes with "
                                   f"outputs: {', '.join(sorted(outputs)) or 'none'})")
            if req.output_globs:             # plain glob lines mixed with cases: unconditional extras
                have = {b.name for b in blobs}
                blobs += [b for b in await self._fetch_by_globs(fetch, outputs, req.output_globs)
                          if b.name not in have]
            # PIL work on multi-MB textures: off the event loop, which every other
            # request and every other job's poll shares (P9)
            await asyncio.to_thread(normalize_delivery, blobs, rig,
                                    req.texture_format)   # V-flip (+ optional jpeg) textures
            warnings = await asyncio.to_thread(validate_delivery, blobs, rig)
        else:
            blobs = await self._fetch_outputs(fetch, wf, outputs, req.output_node,
                                              req.output_ext, req.output_globs)
            if req.output_globs and not req.output_node and not blobs:
                raise RuntimeError(f"no output file matched {req.output_globs} "
                                   f"(nodes with outputs: {', '.join(sorted(outputs)) or 'none'})")
            if req.output_node and not blobs:
                extra = (f" as a '.{req.output_ext}' sibling" if req.output_ext else "")
                raise RuntimeError(f"configured output node {req.output_node} produced "
                                   f"no fetchable artifact{extra} (no matching file in its outputs)")
            if req.dummy_check:          # 2x2-dummy safety net (case mode does it in validate);
                await asyncio.to_thread(_check_glb_not_dummy, blobs)   # opt-out: legit 1x1/2x2 exports
            warnings = await asyncio.to_thread(validate_delivery, blobs, None)   # rig-less: >30 MB guideline
        return blobs, rig, warnings

    async def _ws_progress(self, url: str, client_id: str, job_id: str, state: dict) -> None:
        """Follow ComfyUI's /ws feed and report this job's real step progress.

        REST cannot answer "how far along is it?": `/queue` says only WHICH prompt runs
        and `/history` appears once it is over, which is why the job view had to
        estimate from the median of past runs. The sampler's per-step counter — the
        `25/35` in ComfyUI's own log — is published over the websocket only:
          progress:       {"value": 25, "max": 35, "node": "34", "prompt_id": …}
          progress_state: {"prompt_id": …, "nodes": {"34": {value, max, state}, …}}
        We submit with a `client_id` and connect with the SAME id: ComfyUI 0.30 happens
        to broadcast progress to every listener, but that is not something to rely on —
        measured 2026-09-03, a 0.34 box sent a fresh listener nothing at all while a job
        was running. Messages for another prompt are ignored either way (`prompt_id` is
        on every one), so one stray broadcast cannot mislabel this job's progress.

        Best-effort by construction: any failure — no `websockets` module, a refused
        connection, a message shape we do not know — just leaves the estimate as it was.
        It never raises into the job, and it is never the reason a generation fails.
        `state` is the caller's dict, so the poll loop can read what arrived (and notice
        that nothing has arrived for a while) while this task runs.
        """
        ready = state.get("ready")
        try:
            import websockets                       # ships with uvicorn[standard], like watchfiles
        except ImportError:
            if ready:
                ready.set()
            return
        ws_url = re.sub(r"^http", "ws", url) + f"/ws?clientId={quote(client_id)}"
        ticker = None

        def emit(view):
            if view is not None:
                state["emit_at"] = time.monotonic()
                self.ctx.note_progress(job_id, view)
        try:
            async with websockets.connect(ws_url, max_size=None,
                                          open_timeout=10) as ws:
                if ready:
                    ready.set()
                ticker = asyncio.create_task(self._progress_ticker(state, emit))
                while True:
                    raw = await ws.recv()
                    if isinstance(raw, (bytes, bytearray)):
                        continue                    # binary = a preview image frame
                    try:
                        msg = json.loads(raw)
                    except ValueError:
                        continue
                    now = time.monotonic()
                    if self._note_monitor(state, msg, now):
                        continue                    # a device reading, not job progress
                    if state.get("prompt_id") is None:          # submit still in flight
                        early = state.setdefault("early", [])
                        if len(early) < 500:
                            early.append((now, msg))
                        continue
                    emit(self._drain_early(state))
                    emit(self._progress_apply(state, msg, now))
        except asyncio.CancelledError:
            raise
        except Exception as e:                      # never a reason for a job to fail
            # A feed that dies mid-run leaves its node timings incomplete — the run
            # must not become a record (nodeprofile.record checks `broken`).
            state.setdefault("run", {})["broken"] = True
            logger.debug(f"[{self.backend.get('name')}] ws progress unavailable: {e}")
        finally:
            if ready:
                ready.set()
            if ticker is not None:
                ticker.cancel()

    def _note_monitor(self, state: dict, msg: dict, now: float) -> bool:
        """True when `msg` is a resource-monitor broadcast (ComfyUI-Crystools sends
        `crystools.monitor` about once a second, to everyone, without a prompt_id) —
        the only place a ComfyUI box tells us its GPU LOAD. It is folded into the run's
        device readings and goes no further: it is not progress, so it must not reset
        `quiet_s`, and it must not fill the pre-submit buffer (500 messages can be
        gone while a slow submit is in flight). Readings before OUR prompt executes
        are dropped (`note_hw`). Its VRAM is the FALLBACK series only (`vram2`): the
        /system_stats probe is the better source — Crystools says -1 on unified memory
        and counts "used" its own way. Never raises: a failure here would mark the
        feed broken and cost the run its timing record."""
        if not isinstance(msg, dict) or msg.get("type") != "crystools.monitor":
            return False
        if state.get("prompt_id") is None:
            return True
        with contextlib.suppress(Exception):
            gpu, used, total = nodeprofile.parse_monitor(msg.get("data"))
            nodeprofile.note_hw(state.setdefault("run", {}), now, gpu=gpu,
                                vram2=used, vram2_total=total)
        return True

    async def _progress_ticker(self, state: dict, emit) -> None:
        """A VAE decode or a mesh export sends nothing for minutes; with a profile the
        bar still moves (elapsed vs expected), so the view is recomputed on a CLOCK.
        A separate task, not a recv() timeout: a box that broadcasts something (a
        resource monitor) more often than the tick would starve a timeout forever."""
        while True:
            await asyncio.sleep(_PROGRESS_TICK_S)
            now = time.monotonic()
            emit(self._drain_early(state))
            if now - (state.get("emit_at") or 0.0) >= _PROGRESS_TICK_S:
                emit(self._progress_tick(state, now))

    def _drain_early(self, state: dict) -> Optional[dict]:
        """Replay the messages that arrived before the prompt_id was known, through
        the same gate as every other message. Returns the last view, if any."""
        early = state.pop("early", None) if state.get("prompt_id") else None
        view = None
        for t, msg in early or []:
            view = self._progress_apply(state, msg, t) or view
        return view

    def _progress_apply(self, state: dict, msg: dict, now: float) -> Optional[dict]:
        """Fold one /ws message into `state`; return the view to report, or None to
        ignore the message. Pure apart from `state` — this is where every rule that
        would fail SILENTLY lives, so it is unit-tested (`test_ws_progress.py`,
        `test_node_profile.py`).

        The `prompt_id` gate is the important one: ComfyUI 0.30 broadcasts progress for
        EVERY prompt on the box to every listener, so without it a job would happily
        display the step count of somebody else's render."""
        data = msg.get("data") or {}
        if data.get("prompt_id") != state.get("prompt_id"):
            return None                             # another job on the same backend
        kind = msg.get("type")
        run = state.setdefault("run", {})
        state["msg_at"] = now
        if kind == "progress":
            val, mx = data.get("value"), data.get("max")
            if not (isinstance(val, (int, float)) and isinstance(mx, (int, float)) and mx > 0):
                return None
            node = str(data.get("node") or "")
            # Time the steps from the FIRST one, not from the submit: everything before
            # it is model loading, and charging that to step one predicted 250 s for a
            # job that took 15 (measured 2026-09-04). A new node — or a counter that
            # went backwards — starts a fresh measurement; a graph can hold several
            # samplers, and each has its own pace.
            if node != state.get("node") or val < state.get("value", 0):
                state.update({"first_at": now, "first_val": float(val)})
            state.update({"value": float(val), "max": float(mx), "node": node, "at": now})
            nodeprofile.note_steps(run, node, float(val), float(mx))
            return self._progress_view(state, now)
        if kind == "progress_state":
            nodes = data.get("nodes") or {}
            if not nodes:
                return None
            done = sum(1 for n in nodes.values()
                       if isinstance(n, dict) and n.get("state") == "finished")
            state.update({"nodes_done": done, "nodes_total": len(nodes), "at": now})
            return self._progress_view(state, now)
        if nodeprofile.fold(run, kind, data, now):
            if kind == "executing" and run.get("cur") != state.get("node"):
                # the sampler counter belongs to the node that was counting — a node
                # that follows it must not keep showing "35/35"
                for k in ("value", "max", "node", "first_at", "first_val"):
                    state.pop(k, None)
            return self._progress_view(state, now) if state.get("profile") else None
        return None

    def _progress_tick(self, state: dict, now: float) -> Optional[dict]:
        """The clock-driven re-computation between messages: only a profile view
        changes with time alone, and only while a node is running."""
        if state.get("profile") and (state.get("run") or {}).get("cur"):
            return self._progress_view(state, now)
        return None

    def _progress_view(self, state: dict, now: Optional[float] = None) -> dict:
        """The public shape of live progress: fraction + an ETA derived from the
        MEASURED seconds per step of THIS run — far better than a median over past
        jobs, which cannot know that this one is a 1536² render on a busy box.

        With a node profile from earlier runs (nodeprofile) `fraction`/`eta_s` cover
        the WHOLE workflow (`basis: "profile"`); the sampler's own counter stays in
        `step`/`steps`/`step_fraction`/`node_eta_s`. The overall fraction never goes
        backwards — a bar that jumps back reads as broken."""
        now = state.get("at") if now is None else now
        val, mx = state.get("value"), state.get("max")
        run = state.get("run") or {}
        cur = run.get("cur") or state.get("node") or None
        out = {"basis": "live", "backend": self.backend.get("name"),
               "node": cur,
               "nodes_done": state.get("nodes_done"), "nodes_total": state.get("nodes_total"),
               "updated_ago_s": 0}
        if now is not None and state.get("msg_at") is not None:
            # seconds since the feed last SAID something: the clock tick re-emits the
            # view every second, and a stalled node must still read as stalled
            out["quiet_s"] = max(0, int(now - state["msg_at"]))
        title = (state.get("titles") or {}).get(cur) if cur else None
        if title:
            out["node_title"] = title
        step = None
        if isinstance(val, (int, float)) and isinstance(mx, (int, float)) and mx > 0:
            out.update({"step": int(val), "steps": int(mx),
                        "fraction": round(min(val / mx, 1.0), 3)})
            out["step_fraction"] = out["fraction"]
            # Needs at least one step-to-step interval; before that there is no rate to
            # extrapolate from and NO eta is far better than a wrong one.
            first_at, first_val, t0 = state.get("first_at"), state.get("first_val"), state.get("at")
            if first_at and t0 and val > (first_val or 0):
                per_step = (t0 - first_at) / (val - first_val)
                out["eta_s"] = max(0, int(per_step * (mx - val)))
                out["node_eta_s"] = out["eta_s"]
            step = (state.get("node") or "", float(val), float(mx), out.get("node_eta_s"))
        prof = state.get("profile")
        if prof and now is not None:
            ov = nodeprofile.overall(prof, run, state.get("plan") or [], now, step)
            if ov is not None:
                best = max(ov["fraction"], state.get("best_fraction") or 0.0)
                state["best_fraction"] = best
                out.update({"basis": "profile", "fraction": best,
                            "expected_s": ov["expected_s"], "profile_runs": prof.get("runs"),
                            "profile_foreign": bool(prof.get("foreign"))})
                out.pop("eta_s", None)          # a node's ETA is not the job's
                if ov.get("eta_s") is not None:
                    out["eta_s"] = ov["eta_s"]
        return out

    async def _poll(self, client, url, prompt_id, poll_interval, max_wait,
                    sample=None) -> dict:
        """Wait for the prompt's /history entry (`_poll_run`). `sample` is an optional
        coroutine function probed while the prompt is still running, at most every
        `_HW_SAMPLE_S`: it runs as its OWN single-flight task, so a slow or failing
        probe can neither delay a poll tick nor end the job, and it never counts as
        "the backend answered" for the disconnect grace."""
        probe = {"task": None, "at": 0.0}

        async def guarded():
            with contextlib.suppress(Exception):
                await sample()

        def tick():
            now = time.monotonic()
            t = probe["task"]
            if (t is None or t.done()) and now - probe["at"] >= _HW_SAMPLE_S:
                probe["at"] = now
                probe["task"] = asyncio.create_task(guarded())
        try:
            return await self._poll_run(client, url, prompt_id, poll_interval, max_wait,
                                        tick if sample else None)
        finally:
            if probe["task"] is not None:       # gone before the caller reads the run state
                probe["task"].cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await probe["task"]

    async def _poll_run(self, client, url, prompt_id, poll_interval, max_wait,
                        tick=None) -> dict:
        # If /history stops responding *after* the run was reachable for a while,
        # ComfyUI most likely crashed ("Reconnecting"). Fail fast with a clear
        # ConnectionError (→ the router can fail over) instead of waiting out the
        # full timeout. `disconnect_grace` = seconds of continuous unreachability
        # tolerated before declaring the backend gone.
        grace = float(self.backend.get("disconnect_grace", 30))
        deadline = time.monotonic() + max_wait
        last_ok = time.monotonic()
        gone_since = None
        last_exc = None
        # The vanished-prompt /queue probe only needs to fire a few times within the
        # grace window (not every 1 s tick) — checking ~3× per grace still detects a
        # restart within grace + one interval, at a fraction of the request load.
        queue_every = max(poll_interval, grace / 3)
        last_queue_check = 0.0
        while time.monotonic() < deadline:
            await asyncio.sleep(poll_interval)
            try:
                hr = await client.get(f"{url}/history/{prompt_id}")
                last_ok = time.monotonic()
                if hr.status_code != 200:
                    continue
                hist = hr.json()
                if prompt_id in hist:
                    entry = hist[prompt_id]
                    status = entry.get("status", {})
                    if status.get("status_str") == "error":
                        msgs = status.get("messages") or []
                        if any(isinstance(m, (list, tuple)) and m and m[0] == "execution_interrupted"
                               for m in msgs):
                            raise ComfyPromptInterrupted(
                                f"ComfyUI: prompt {prompt_id} was interrupted on the backend")
                        raise RuntimeError(f"ComfyUI: {_format_comfy_error(msgs)}")
                    return entry.get("outputs", {})
                # Not done yet. Confirm it's still queued/running — if ComfyUI restarted,
                # the prompt is gone from BOTH history and queue, yet /history keeps
                # answering 200 (so the disconnect-grace never fires). Detecting the
                # vanished prompt fails fast instead of polling out the full max_wait.
                # Throttled: a skipped tick leaves `still = None` (unknown), so the
                # gone-timer carries over exactly as an errored probe would.
                if tick:
                    tick()
                still = None
                now = time.monotonic()
                if now - last_queue_check >= queue_every:
                    last_queue_check = now
                    try:
                        qr = await client.get(f"{url}/queue")
                        if qr.status_code == 200:
                            still = _prompt_in_queue(qr.json(), prompt_id)
                    except Exception:
                        still = None            # unknown → leave the gone-timer as is
                if still is True:
                    gone_since = None
                elif still is False:
                    gone_since = gone_since or time.monotonic()
                    if time.monotonic() - gone_since > grace:
                        raise ConnectionError(
                            f"ComfyUI prompt {prompt_id} gone from history AND queue for "
                            f">{grace:.0f}s — ComfyUI likely restarted mid-job")
                continue
            except (RuntimeError, ConnectionError):
                raise
            except Exception as e:
                last_exc = e
                if time.monotonic() - last_ok > grace:
                    raise ConnectionError(
                        f"ComfyUI unreachable for >{grace:.0f}s during execution "
                        f"(likely crashed/restarting): {type(e).__name__}: {e}")
                continue
        # free the GPU: stop the still-running prompt — ours only (a bare /interrupt would
        # stop whatever runs, and a prompt still waiting behind another job's is not it)
        await self._stop_prompt(client, url, prompt_id)
        raise TimeoutError(f"ComfyUI timeout after {max_wait:.0f}s (prompt {prompt_id}); "
                           f"last poll error: {last_exc}")

    async def _fetch_outputs(self, fetch, wf, outputs,
                             output_node: Optional[str] = None,
                             output_ext: Optional[str] = None,
                             output_globs: Optional[list] = None) -> list[GenBlob]:
        # Glob mode (multi-file): deliver EVERY file matching the alias's patterns,
        # gathered across ALL output nodes. A workflow that rigs twice + bakes
        # textures registers several files (…_articulationxl.fbx, …_basecolor_*.png,
        # …_mia.fbx); the client wants a specific subset AND a sibling (…_mia.glb,
        # written next to …_mia.fbx but not registered). For each reported file we
        # also try its stem swapped to each glob's extension, so a glob picks up an
        # on-disk sibling via /view. Unmatched globs are simply absent (a later
        # split workflow producing only some files still works). Without an
        # output_node the globs ARE the delivery; with one, the node stays
        # authoritative and the globs ship as unconditional extras (appended
        # below) — same semantics as globs mixed with output_cases.
        if output_globs and not output_node:
            return await self._fetch_by_globs(fetch, outputs, output_globs)
        # Single-node mode: the alias's explicit output node (mapping editor
        # "Output" section) is authoritative — a workflow may export intermediate
        # files from several nodes, and only the configured one is the result. It
        # producing nothing is an ERROR, not a fallback. Without the setting: the
        # node the workflow titles as its main export (`output_final` / `Output`),
        # else everything (legacy behaviour).
        if output_node:
            if output_node not in outputs:
                raise RuntimeError(f"configured output node {output_node} produced no output "
                                   f"(nodes with outputs: {', '.join(sorted(outputs)) or 'none'})")
            targets = {output_node: outputs[output_node]}
        else:
            final = final_output_node(wf)
            targets = {final: outputs[final]} if (final and final in outputs) else outputs
        blobs: list[GenBlob] = []
        seen: set = set()
        for _nid, out in targets.items():
            # Scan every list-valued output key (images / gifs / videos / audio /
            # fbx_file / result / …), not just images+gifs, so SaveVideo/SaveAudio
            # AND custom nodes that report an on-disk PATH (UniRig's `fbx_file`,
            # Preview3D's `result`) are all caught regardless of the key. Two item
            # shapes: a {filename, subfolder?, type?} dict (core save nodes) or a
            # bare path string (custom nodes) — _view_params handles both and
            # ignores non-file items (booleans, status strings). Deduped by
            # (filename, subfolder).
            for _key, items in out.items():
                if not isinstance(items, list):
                    continue
                for item in items:
                    parsed = _view_params(item)
                    if parsed is None:
                        continue
                    fn, view = parsed
                    # With output_ext, prefer the SIBLING with that extension over the
                    # reported file: UniRig registers only `fbx_file` but writes
                    # <stem>.fbx AND <stem>.glb (+ a .fbm folder); the client wants
                    # the textured .glb. A reported file WITHOUT such a sibling (the
                    # basecolor PNG next to the mesh) still ships itself — swapping
                    # it away would silently drop it from the delivery.
                    tries = [(fn, view)]
                    if output_ext:
                        stem = fn[:-(len(fn.split(".")[-1]) + 1)] if "." in fn else fn
                        sib = f"{stem}.{output_ext}"
                        if sib != fn:
                            tries.insert(0, (sib, {**view, "filename": sib}))
                    r = None
                    for fn, view in tries:
                        key = (fn, view.get("subfolder", ""))
                        if key in seen:          # already delivered/probed for an earlier item
                            r = None
                            break
                        seen.add(key)
                        status, content = await fetch(view)
                        if status == 200:
                            r = content
                            break
                        if status != 404:          # only "no such file" may probe on — a backend
                            raise RuntimeError(    # error must not silently shrink the delivery
                                f"/view '{fn}' → HTTP {status}")
                        r = None
                    if r is None:
                        continue
                    mime, kind = _mime_and_kind(fn)
                    if mime == "application/octet-stream" and isinstance(item, dict):
                        fmt = item.get("format")               # dict items carry a format hint
                        if isinstance(fmt, str) and "/" in fmt:
                            top = fmt.split("/", 1)[0].lower()
                            if top in ("video", "audio"):
                                kind = top
                                mime = {"video": "video/mp4", "audio": "audio/mpeg"}[top]
                    blobs.append(GenBlob(data=r, mime=mime, kind=kind, name=fn))
        # output_node + output_globs: glob extras on top of the node's result (e.g.
        # the metallic PNG a SaveImage bakes next to a Preview3D-delivered GLB).
        # Only on a delivered node result — an empty one stays empty so the caller's
        # "output node produced no fetchable artifact" error fires instead of a
        # partial extras-only delivery.
        if output_globs and blobs:
            have = {b.name for b in blobs}
            blobs += [b for b in await self._fetch_by_globs(fetch, outputs, output_globs)
                      if b.name not in have]
        return blobs

    async def _fetch_by_cases(self, fetch, outputs, cases) -> tuple:
        """Conditional delivery: pick the FIRST case whose detect file (its first
        glob) actually exists in this run, then deliver all of that case's globs.
        Two riggers may share a workflow (humanoid MIA vs non-humanoid UniRig) or
        live in split workflows — either way exactly one case's detect file is
        present, so the client gets that case's files + its rig type. Returns
        (blobs, rig).

        A case is fetched ONCE and the detect condition checked on the result —
        a separate detect probe would download the (often large) detect file
        twice per job. A /view failure that is not a plain 404 raises inside
        _fetch_by_globs, so a transiently unreachable file fails the job loudly
        instead of silently selecting the wrong case."""
        for case in cases:
            globs = case.get("globs") or []
            if not globs:
                continue
            blobs = await self._fetch_by_globs(fetch, outputs, globs)
            if not any(fnmatch.fnmatch((b.name or "").lower(), globs[0].lower()) for b in blobs):
                continue                              # detect file absent → this case didn't run
            return blobs, case.get("rig")
        return [], None

    async def _fetch_by_globs(self, fetch, outputs, globs) -> list[GenBlob]:
        """Deliver every registered file (or a same-stem sibling) matching a glob.
        Order follows the globs, so results come out predictable for the client."""
        glob_exts = {g.rsplit(".", 1)[-1].lower() for g in globs if "." in g}
        # collect (filename, view-params) candidates across all output nodes: the
        # reported file plus its stem swapped to each requested extension (siblings).
        cands: list = []
        seen_cand: set = set()
        for out in outputs.values():
            for items in out.values():
                if not isinstance(items, list):
                    continue
                for item in items:
                    parsed = _view_params(item)
                    if parsed is None:
                        continue
                    fn, view = parsed
                    stem = fn[:-(len(fn.rsplit(".", 1)[-1]) + 1)] if "." in fn else fn
                    # reported file first, then its siblings in sorted-extension order —
                    # a DETERMINISTIC candidate order (a set literal would hash-shuffle,
                    # so a wildcard-ext glob like *_mia.??? could pick a different
                    # "result 0" per process).
                    for cfn in [fn, *(f"{stem}.{e}" for e in sorted(glob_exts))]:
                        key = (cfn, view.get("subfolder", ""))
                        if key not in seen_cand:
                            seen_cand.add(key)
                            cands.append((cfn, {**view, "filename": cfn}))
        blobs, fetched = [], set()
        for g in globs:                                  # glob order → stable result order
            for cfn, view in cands:
                if (cfn, view.get("subfolder", "")) in fetched:
                    continue
                if not fnmatch.fnmatch(cfn.lower(), g.lower()):
                    continue
                status, content = await fetch(view)
                if status == 404:                        # sibling for this glob doesn't exist
                    continue
                if status != 200:                        # a backend error is not "file absent" —
                    raise RuntimeError(                  # it must not shrink or mis-detect a delivery
                        f"/view '{cfn}' → HTTP {status}")
                fetched.add((cfn, view.get("subfolder", "")))
                mime, kind = _mime_and_kind(cfn)
                blobs.append(GenBlob(data=content, mime=mime, kind=kind, name=cfn))
        return blobs


# ── Cloud task backends (Meshy, Tripo): POST a task, poll, download ────────────

_CLOUD_DISCOVERY_TIMEOUT = 8.0
_CLOUD_HTTP_TIMEOUT = 30.0
_CLOUD_DOWNLOAD_TIMEOUT = 120.0
_CLOUD_DOWNLOAD_ATTEMPTS = 4          # artifact GETs are free — see CloudTaskAdapter._download
_CLOUD_DOWNLOAD_BACKOFF_S = 1.0       # 1, 2, 4 s between the tries
_CLOUD_DOWNLOAD_MAX_BYTES = 1 << 30   # one artifact; a body past this is refused, not buffered
_CLOUD_DOWNLOAD_REDIRECTS = 5


async def _resolve_asset_host(host: str, port: int) -> list:
    """Every address `host` resolves to (the tests replace this: they never do DNS)."""
    infos = await asyncio.get_running_loop().getaddrinfo(host, port, type=socket.SOCK_STREAM)
    return [i[4][0] for i in infos]


async def _checked_asset_url(url: str, trusted: frozenset = frozenset()) -> str:
    """`url` if a vendor's artifact may be fetched from it, else RuntimeError.

    The URL is DATA from the vendor's task answer (or a redirect of its CDN), and the
    gateway fetches it from inside the LAN and hands the body to the caller as the
    job's artifact — so it must not name the gateway itself, a backend's admin port or
    a metadata service. Refused: anything but http(s), credentials in the URL, and a
    host that IS or RESOLVES TO a non-public address (loopback, RFC 1918, link-local,
    CGNAT, ULA; an IPv4-mapped address is judged as its IPv4). A name that does not
    resolve is let through — the GET fails on its own. Not pinned: a name that changes
    its answer between this check and the connect gets past it (client-supplied URLs,
    where that attack is cheap, go through main._fetch_ref_url, which pins).
    `trusted` = the (host, port) pairs the OPERATOR configured as this backend's API:
    a vendor stub or proxy on the LAN serves its artifacts from there, and that address
    was the operator's choice, not the vendor's data."""
    p = urlsplit(str(url or ""))
    host = p.hostname
    if p.scheme not in ("http", "https") or not host or p.username or p.password:
        raise RuntimeError(f"refused artifact URL (not a plain http(s) URL): {str(url).split('?')[0][:120]}")
    port = p.port or (443 if p.scheme == "https" else 80)
    if (host.lower(), port) in trusted:
        return url
    try:
        addrs = [str(ipaddress.ip_address(host))]
    except ValueError:
        try:
            addrs = await _resolve_asset_host(host, port)
        except (OSError, UnicodeError):
            addrs = []
    for a in addrs:
        try:
            ip = ipaddress.ip_address(a.split("%", 1)[0])
        except ValueError:
            continue
        if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped:
            ip = ip.ipv4_mapped
        if not ip.is_global or ip.is_multicast:
            raise RuntimeError(f"refused artifact URL: {host} is a private, loopback or "
                               f"link-local address ({ip})")
    return url


def _asset_endpoint(url) -> Optional[tuple]:
    """(host, port) of a configured API URL, for `_checked_asset_url(trusted=…)`."""
    try:
        p = urlsplit(str(url or ""))
        if p.scheme in ("http", "https") and p.hostname:
            return p.hostname.lower(), p.port or (443 if p.scheme == "https" else 80)
    except ValueError:
        pass
    return None


async def _get_asset_once(client, url: str, trusted: frozenset = frozenset()):
    """One credential-free GET of an artifact: every redirect hop re-checked
    (`_checked_asset_url`), the body streamed under `_CLOUD_DOWNLOAD_MAX_BYTES`.
    Returns (status, bytes) — bytes only for a 200."""
    for _ in range(_CLOUD_DOWNLOAD_REDIRECTS + 1):
        url = await _checked_asset_url(url, trusted)
        async with client.stream("GET", url, timeout=_CLOUD_DOWNLOAD_TIMEOUT,
                                 follow_redirects=False) as r:
            if r.is_redirect and r.headers.get("location"):
                url = urljoin(url, r.headers["location"])
                continue
            if r.status_code != 200:
                return r.status_code, b""
            limit = _CLOUD_DOWNLOAD_MAX_BYTES
            too_big = RuntimeError(f"artifact exceeds {limit // (1 << 20)} MB: {url.split('?')[0]}")
            if r.headers.get("content-length", "").isdigit() and int(r.headers["content-length"]) > limit:
                raise too_big
            buf = bytearray()
            async for chunk in r.aiter_bytes():
                buf += chunk
                if len(buf) > limit:
                    raise too_big
            return 200, bytes(buf)
    raise RuntimeError(f"artifact download redirected too many times: {url.split('?')[0]}")


class _TaskVerdict(RuntimeError):
    """A 200 poll whose body says the task cannot be read (Tripo `code != 0`) — counted
    like a 4xx by CloudTaskAdapter._poll (three in a row = final)."""


@dataclass
class RunResult:
    """What a vendor's `_run` hands back: the PRIMARY task (its id, endpoint and the body
    sent) and the final TaskState whose `downloads` already include every follow-up task's
    file (converts, clips). `extra_meta` is merged into the job meta."""
    task_id: str
    endpoint: str
    body: dict
    state: "cloudtask.TaskState"
    extra_meta: dict = field(default_factory=dict)


# The job a cloud poll reports progress for — set by CloudTaskAdapter.generate for ONE
# request. A ContextVar, so concurrent jobs on one adapter stay apart without threading
# the id through every vendor's _run and every _poll call.
_CLOUD_JOB: contextvars.ContextVar = contextvars.ContextVar("cloud_job", default="")


class ArliAIImageAdapter(BackendAdapter):
    """Synchronous SDNext image generation; a lost POST answer is final, not rerun."""

    type = arliai.KIND
    mod = arliai
    cloud = True
    serves_generation = True
    bills = False                       # subscription, not per-generation credits
    vendor = arliai.VENDOR

    def discovery_interval_default(self) -> Optional[float]:
        return CLOUD_CATALOG_INTERVAL_S

    def __init__(self, backend: dict, ctx: AdapterContext):
        super().__init__(backend, ctx)
        self.checkpoint_metadata: dict = {}

    def _url(self, path: str) -> str:
        return (self.backend.get("url") or arliai.URL).rstrip("/") + path

    def _error_text(self, response) -> str:
        text = response.text
        key = self.backend.get("api_key") or ""
        if key:
            text = text.replace(key, "[redacted]")
        # An injected account credential can differ from the backend's own key.
        for value in self.ctx.auth_headers(self.backend).values():
            secret = str(value).split(" ", 1)[-1]
            if secret:
                text = text.replace(secret, "[redacted]")
        return text[:200]

    async def discover(self, client: httpx.AsyncClient) -> Capabilities:
        response = await client.get(self._url("/sdapi/v1/sd-models"),
                                    headers=self.ctx.auth_headers(self.backend),
                                    timeout=_DISCOVERY_TIMEOUT)
        if response.status_code >= 400:
            raise RuntimeError(f"ArliAI discovery HTTP {response.status_code}: "
                               f"{self._error_text(response)}")
        payload = await asyncio.to_thread(response.json)
        if not isinstance(payload, list):
            raise RuntimeError("ArliAI checkpoint listing must be a list")
        rows, metadata = [], {}
        for entry in payload:
            if not isinstance(entry, dict):
                raise RuntimeError("ArliAI checkpoint listing contains a malformed entry")
            name = entry.get("title") or entry.get("model_name") or entry.get("name")
            if not isinstance(name, str) or not name.strip():
                raise RuntimeError("ArliAI checkpoint listing contains no checkpoint name")
            rows.append({**entry, "id": name})
            metadata[name] = dict(entry)
        models = filter_models(extract_models(rows, self.backend), self.backend)
        self.checkpoint_metadata = {name: metadata[name] for name in models}
        return Capabilities(models=models, pricing={}, context={})

    def adopt_state(self, old: BackendAdapter) -> None:
        if (isinstance(old, ArliAIImageAdapter)
                and old.backend.get("url") == self.backend.get("url")
                and old.backend.get("api_key") == self.backend.get("api_key")):
            self.checkpoint_metadata = dict(old.checkpoint_metadata)

    def adopt_discovery(self, old: BackendAdapter) -> None:
        self.adopt_state(old)

    @staticmethod
    def _decode_result(response) -> tuple[list, dict]:
        # JSON, base64 and PIL all run on the worker: the response can be many MiB.
        from io import BytesIO
        from PIL import Image
        try:
            payload = response.json()
            if not isinstance(payload, dict):
                raise ValueError("response must be an object")
            images = payload.get("images")
            if not isinstance(images, list) or len(images) != 1:
                raise ValueError("response must contain exactly one image")
            encoded = images[0]
            if not isinstance(encoded, str) or not encoded:
                raise ValueError("image must be a nonempty base64 string")
            data = base64.b64decode(encoded, validate=True)
            with Image.open(BytesIO(data)) as image:
                image.load()
                fmt = image.format
                mime = Image.MIME.get(fmt)
            extensions = {"PNG": "png", "JPEG": "jpg", "WEBP": "webp", "GIF": "gif",
                          "BMP": "bmp", "TIFF": "tiff", "AVIF": "avif"}
            if not mime or not mime.startswith("image/") or fmt not in extensions:
                raise ValueError("unsupported image format")
            info = payload.get("info", {})
            if isinstance(info, str):
                info = json.loads(info)
            if not isinstance(info, dict):
                raise ValueError("info must be an object or JSON object string")
            return [GenBlob(data=data, mime=mime, kind="image",
                            name=f"image.{extensions[fmt]}")], info
        except Exception as e:
            # Neither malformed vendor content nor invalid images permit another POST.
            raise RuntimeError("ArliAI returned a malformed image generation result") from e

    async def generate(self, req: NormalizedRequest) -> GenOutput:
        cand = {"model": req.real_model, arliai.KIND: req.cloud or {}}
        values = {**req.params, **req.inputs}
        body = arliai.build_request(
            cand, values, req.upload_images, req.upload_files,
            max_image_pixels=self.backend.get("max_image_pixels",
                                               arliai.MAX_IMAGE_PIXELS_DEFAULT))
        raw = await asyncio.to_thread(lambda: json.dumps(body).encode())
        max_wait = float(self.backend.get("max_wait", arliai.MAX_WAIT_DEFAULT))
        if not req.slot_held:
            self.ctx.inflight_inc(self.bid)
        started = time.monotonic()
        try:
            async with _pooled_client(self.ctx) as client:
                try:
                    response = await client.post(
                        self._url("/v1/txt2img"), content=raw,
                        headers={**self.ctx.auth_headers(self.backend),
                                 "Content-Type": "application/json"},
                        timeout=httpx.Timeout(max_wait, connect=10.0, pool=30.0))
                except (httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout):
                    raise                       # no request submitted; normal routing semantics
                except (httpx.TransportError, ConnectionError, TimeoutError) as e:
                    req.cloud_trace.update(backend=self.name, cloud=arliai.KIND,
                                           endpoint="txt2img", create_unconfirmed=True,
                                           request=arliai.request_summary(body))
                    raise RuntimeError("ArliAI submit outcome is uncertain; generation "
                                       "will not be retried") from e
                if response.status_code >= 400:
                    raise RuntimeError(f"ArliAI generation HTTP {response.status_code}: "
                                       f"{self._error_text(response)}")
                blobs, info = await asyncio.to_thread(self._decode_result, response)
        finally:
            if not req.slot_held:
                self.ctx.inflight_dec(self.bid)
        return GenOutput(blobs=blobs, meta={
            "backend": self.name, "cloud": arliai.KIND, "endpoint": "txt2img",
            "ai_model": req.real_model, "request": arliai.request_summary(body),
            "info": info, "elapsed_ms": int((time.monotonic() - started) * 1000)})


async def _download_asset(client, url: str, trusted: frozenset = frozenset()) -> bytes:
    # NO auth header: signed asset URLs on a CDN host; the bearer must not leak there.
    # A GET of a finished task's artifact is free and idempotent, so a dropped
    # transfer or a 5xx is retried here. assets.meshy.ai (CloudFront) cuts a download
    # mid-body now and then (measured 2026-10-15: 1 in 3 GETs of one 9 MB GLB died
    # after 1–2 MB, the next took 0.4 s); with one try that failed two paid meshes.
    # A 4xx (expired/wrong signed URL) is final at once — and so is a URL (or a
    # redirect hop) that points into a private network, or a body past the cap
    # (`_get_asset_once`): both are RuntimeErrors, never retried.
    for attempt in range(_CLOUD_DOWNLOAD_ATTEMPTS):
        last = attempt == _CLOUD_DOWNLOAD_ATTEMPTS - 1
        try:
            status, data = await _get_asset_once(client, url, trusted)
        except httpx.TransportError as e:
            if last:
                raise
            logger.warning(f"cloud artifact download {attempt + 1}/{_CLOUD_DOWNLOAD_ATTEMPTS} "
                           f"broke ({e}) — retrying {url.split('?')[0]}")
        else:
            if status == 200:
                return data
            if status < 500 or last:
                raise RuntimeError(f"asset download failed ({status}) for "
                                   f"{url.split('?')[0]}")
        await asyncio.sleep(_CLOUD_DOWNLOAD_BACKOFF_S * 2 ** attempt)


class CloudTaskAdapter(BackendAdapter):
    """Everything a cloud task API shares: the in-flight slot, the create/poll/download
    loop with its grace rules, the job meta and the chain roles. A vendor subclass
    supplies the URLs, the response envelope and the run order (see the hooks below).

    The request/response SHAPE lives in the pure module (`mod`: meshy.py / tripo.py);
    this class owns the HTTP, the in-flight slot and the credit balance seen at
    discovery."""

    cloud = True
    bills = True
    serves_generation = True
    mod = meshy                      # the pure module; every subclass overrides it
    type = mod.KIND

    def discovery_interval_default(self) -> Optional[float]:
        return CLOUD_BALANCE_INTERVAL_S          # discovery = the credit balance call

    def __init__(self, backend: dict, ctx: AdapterContext):
        super().__init__(backend, ctx)
        self.credits: Optional[float] = None
        self.credits_at: float = 0.0
        self.vendor: str = self.mod.VENDOR

    def _headers(self) -> dict:
        key = (self.backend.get("api_key") or "").strip()
        return {"Authorization": f"Bearer {key}"} if key else {}

    def adopt_state(self, old: BackendAdapter) -> None:
        """The last balance stays valid while it describes the same ACCOUNT (url + key)."""
        if (isinstance(old, CloudTaskAdapter)
                and old.backend.get("url") == self.backend.get("url")
                and old.backend.get("api_key") == self.backend.get("api_key")):
            self.credits, self.credits_at = old.credits, old.credits_at

    def adopt_discovery(self, old: BackendAdapter) -> None:
        self.adopt_state(old)            # the balance is all a cloud poll writes

    # ── vendor hooks ──────────────────────────────────────────────────────────
    async def discover(self, client: httpx.AsyncClient) -> Capabilities:
        """The balance call: models + the credits shown in /health. 0 → CloudNoCredits."""
        raise NotImplementedError

    async def _run(self, client, req: NormalizedRequest, cand: dict, opts: dict,
                   poll_interval: float, max_wait: float) -> RunResult:
        """Everything between the request values and the downloads: build the body,
        `_create` it, `_poll` it — plus whatever follow-up tasks the vendor needs."""
        raise NotImplementedError

    async def _task_request(self, client, endpoint: str, task_id: str):
        """One poll of a task (the HTTP response, not the body)."""
        raise NotImplementedError

    def _task_body(self, r) -> dict:
        """The task object out of a 200 poll response; raise _TaskVerdict for a body that
        is a verdict about the task (Tripo's code != 0)."""
        return r.json() or {}

    def _classify_create(self, r) -> Optional[str]:
        """'nocredits' | 'busy' | 'server' | 'rejected' | None (= accepted) for a create
        response — every vendor spells the same four verdicts differently."""
        raise NotImplementedError

    def _task_id_of(self, js: dict) -> str:
        """The new task's id out of an accepted create response."""
        raise NotImplementedError

    def _msg(self, r) -> str:
        try:
            return str((r.json() or {}).get("message") or r.text[:200])
        except Exception:
            return r.text[:200]

    def _thumb_name(self) -> str:
        return "preview.png"

    # ── the shared run ────────────────────────────────────────────────────────
    async def generate(self, req: NormalizedRequest) -> GenOutput:
        b, mod = self.backend, self.mod
        cand = {"model": req.real_model, mod.KIND: req.cloud or {}}
        opts = mod.options_of(cand)
        poll_interval = float(b.get("poll_interval", mod.POLL_INTERVAL_DEFAULT))
        max_wait = float(b.get("max_wait", mod.MAX_WAIT_DEFAULT))
        if not req.slot_held:
            self.ctx.inflight_inc(self.bid)
        started = time.monotonic()
        log_on = self.ctx.log_enabled()
        job_token = _CLOUD_JOB.set(req.job_id or "")
        try:
            # The client default stays SHORT (30 s): every poll runs on it, and the
            # disconnect_grace logic in _poll only reacts as fast as a poll gives up.
            # The create POST carries the whole input and gets its own budget (_create).
            async with httpx.AsyncClient(timeout=_CLOUD_HTTP_TIMEOUT) as client:
                run = await self._run(client, req, cand, opts, poll_interval, max_wait)
                # `run.endpoint`, never the alias's: a vendor whose `_run` chases several
                # tasks names the PRIMARY one there, and the rig/thumbnail decisions and
                # the job meta must all describe the task that was actually run.
                state, endpoint = run.state, run.endpoint
                blobs = []
                for name, url in state.downloads:      # the pure module named them
                    try:
                        data = await self._download(client, url)
                    except (httpx.HTTPError, ConnectionError, TimeoutError) as e:
                        # The task is DONE and BILLED by now, so a blip fetching its
                        # artifact must not raise a member of main._GEN_FAILOVER_ERRORS
                        # (httpx's transport errors are listed there literally): _run_job
                        # would re-run the whole task on the next candidate and pay again.
                        # Final, naming the paid task so the file can be fetched by hand.
                        raise CloudArtifactLost(f"{self.vendor} artifact download failed after "
                                                f"the paid task {run.task_id}: {name}: {e}",
                                                vendor=self.vendor) from e
                    mime, kind = _mime_and_kind(name)
                    blobs.append(GenBlob(data=data, mime=mime, kind=kind, name=name))
                # the rig endpoint has no thumbnail — its input already had a preview
                if endpoint != mod.RIG_ENDPOINT and opts.get("thumbnail") and state.thumbnail:
                    try:
                        thumb = await self._download(client, state.thumbnail)
                        blobs.append(GenBlob(data=thumb, mime="image/png", kind="image",
                                             name=self._thumb_name()))
                    except Exception as e:           # a preview is a courtesy, the mesh is the job
                        logger.warning(f"[{self.name}] {mod.KIND} thumbnail download failed: {e}")
        finally:
            if not req.slot_held:
                self.ctx.inflight_dec(self.bid)
            _CLOUD_JOB.reset(job_token)
            if req.job_id:
                self.ctx.note_progress(req.job_id, None)   # the job row owns it from here
        elapsed_ms = int((time.monotonic() - started) * 1000)
        if log_on:
            logger.info(f"← [{self.name}] {len(blobs)} artifact(s) in {elapsed_ms} ms, "
                        f"{state.credits} credits")
        meta = {"backend": self.name, "cloud": mod.KIND, "cloud_task_id": run.task_id,
                "endpoint": endpoint,
                "ai_model": run.body.get("ai_model") or run.body.get("model"),
                "request": mod.request_summary(run.body), "consumed_credits": state.credits,
                "elapsed_ms": elapsed_ms, **run.extra_meta}
        if endpoint == mod.RIG_ENDPOINT:
            # A standalone rig job is a rig delivery like a chain's stage 2 is — `main._job_view`
            # reads meta["rig"], so name it here too or the job view shows no rig type at all
            # for the one endpoint that always produces one.
            meta.setdefault("rig", mod.KIND)
        return GenOutput(blobs=blobs, meta=meta)

    def _note_task(self, req: Optional[NormalizedRequest], task_id: str, endpoint: str,
                   body: Optional[dict] = None, role: Optional[str] = None) -> None:
        """Record a vendor task on the request the moment it EXISTS, under the same keys
        the success meta uses — so `admin._cloud_table` renders a failed run with no
        special case, and `main` can put the facts on the failed job row.

        Deliberately called from `_create` rather than from each vendor's `_run`: every
        task a job creates passes through there, so none can be forgotten (Tripo's
        converts and clips included), and the LAST one to be created is the one the job
        died on."""
        if req is None:
            return                              # a direct _create caller (tests) traces nothing
        tr = req.cloud_trace
        tr.setdefault("backend", self.name)
        tr.setdefault("cloud", self.mod.KIND)
        # `role` given = a SIDE task (Tripo's rig-check, convert:<fmt>, clip:<preset>): it
        # joins the task list but must not claim `cloud_task_id`/`endpoint`, which name the
        # PRIMARY task in the success meta and mean the same thing here.
        if role is None:
            tr.update({"cloud_task_id": task_id, "endpoint": endpoint})
            if body is not None:
                tr["request"] = self.mod.request_summary(body)
        # No `credits` here: what a task consumed is only known from its POLL, and a
        # guess on a failed row is worse than the silence (the vendor bills what it bills).
        tr.setdefault("tasks", []).append({"role": role or endpoint, "task_id": task_id})

    async def _create(self, client, url: str, body: dict, endpoint: str,
                      req: Optional[NormalizedRequest] = None,
                      role: Optional[str] = None) -> str:
        """POST the task and return its id, or raise the verdict `_classify_create` gives."""
        # The create POST is the one call that carries the whole INPUT in its body — image
        # data URIs, and for rigging the entire mesh as base64. Measured 2026-09-02 on
        # prod: a no-remesh 70 MB GLB became a ~93 MB JSON body, the POST hit the 30 s
        # client timeout, and httpx's WriteTimeout has an EMPTY str() — the job died as
        # "chain failed: " with nothing after the colon. So the create gets its OWN
        # size-scaled budget (~4 s per MiB ≈ a 256 KiB/s floor) without slowing the polls.
        # Serialised ONCE, straight to the bytes httpx sends. A rigging body is ~93 MB of
        # base64: dumping it on the loop stalled every other request for a third of a
        # second (P10) — and so did dumping it in a worker thread, because json.dumps
        # and base64 hold the GIL for the whole call (measured 2026-11-18). So a body
        # that carries a mesh (`cloudtask.DataUri`) is never one object: json_stream
        # yields it in ~2 MB slices (a few ms each, the socket write between them), with
        # the exact Content-Length announced. A body without one is small — as before.
        length, chunks, blobs = cloudtask.json_stream(body)
        headers = {**self._headers(), "Content-Type": "application/json"}
        if blobs:
            async def stream():
                for chunk in chunks:
                    yield chunk
            raw = stream()
            headers["Content-Length"] = str(length)
        else:
            raw = b"".join(chunks)
        mb = length / (1024 * 1024)
        try:
            pr = await client.post(
                url, content=raw,
                headers=headers,
                timeout=httpx.Timeout(connect=30.0, read=max(120.0, mb * 4),
                                      write=max(60.0, mb * 4), pool=30.0))
        except (httpx.ReadTimeout, httpx.ReadError, httpx.RemoteProtocolError):
            # The request went out WHOLE and only the answer was lost: the vendor may well
            # have created (and will bill) the task. The error class stays as it is —
            # main names and fault-logs by it — but the trace says so, and main then
            # refuses to create the task a second time (main._billed_cloud_task). A
            # connect/write failure never reached the vendor and stays freely retryable.
            if req is not None and role is None:
                tr = req.cloud_trace
                tr.setdefault("backend", self.name)
                tr.setdefault("cloud", self.mod.KIND)
                tr.update({"endpoint": endpoint, "create_unconfirmed": True})
            raise
        verdict = self._classify_create(pr)
        if verdict == "nocredits":
            raise CloudNoCredits(f"{self.vendor}: {self._msg(pr)}", vendor=self.vendor)
        if verdict == "busy":
            raise CloudBusy(f"{self.vendor} queue full: {self._msg(pr)}", vendor=self.vendor)
        if verdict == "server":
            raise ConnectionError(f"{self.vendor} {pr.status_code}: {self._msg(pr)}")
        if verdict == "rejected":
            raise RuntimeError(f"{self.vendor} rejected the task ({pr.status_code}): {self._msg(pr)}")
        task_id = self._task_id_of(pr.json() or {})
        if not task_id:
            raise RuntimeError(f"{self.vendor} returned no task id")
        if self.ctx.log_enabled():
            logger.info(f"→ [{self.name}] {self.mod.KIND} {endpoint} task {task_id}")
        self._note_task(req, task_id, endpoint, body, role)
        return task_id

    async def _poll(self, client, endpoint: str, task_id: str, formats: list, opts: dict,
                    poll_interval: float, max_wait: float) -> "cloudtask.TaskState":
        # A poll that answers is not proof the task is running. A revoked key (401) or a
        # task that is gone (404) would otherwise be reported as a max_wait TimeoutError —
        # the wrong cause, AND only after holding the in-flight slot for the full wait.
        # So: a 4xx is a verdict about the TASK (three in a row, so one edge hiccup does
        # not end a job) → final RuntimeError; transport errors, 5xx and a 429 are about
        # the SERVICE and get `disconnect_grace` seconds of CONTINUOUS failure before the
        # failover-class ConnectionError — same key and default as ComfyUIAdapter._poll.
        # 429 sits on the service side deliberately: a poll-rate limit says nothing about
        # the task, which is running and already paid for — ending it would burn credits.
        # Any 200 resets both counters: only an unbroken run of failures means anything.
        # `max_wait` is a budget from HERE, so a vendor that runs several tasks for one
        # job passes the REMAINDER of the job's budget to each poll.
        grace = float(self.backend.get("disconnect_grace", 30))
        deadline = time.monotonic() + max_wait
        client_errs, gone_since = 0, None
        while time.monotonic() < deadline:
            await asyncio.sleep(poll_interval)
            try:
                r = await self._task_request(client, endpoint, task_id)
            except httpx.HTTPError as e:            # one failed poll is not a verdict
                gone_since = gone_since or time.monotonic()
                if time.monotonic() - gone_since > grace:
                    raise ConnectionError(
                        f"{self.vendor} unreachable for >{grace:.0f}s while polling task {task_id}"
                        f": {type(e).__name__}: {e}")
                continue
            if 400 <= r.status_code < 500 and r.status_code != 429:
                client_errs += 1
                if client_errs >= 3:
                    raise RuntimeError(f"{self.vendor} task {task_id}: poll answered "
                                       f"{r.status_code} — {self._msg(r)}")
                continue
            if r.status_code != 200:                # 5xx / 429 — the service, not this task
                gone_since = gone_since or time.monotonic()
                if time.monotonic() - gone_since > grace:
                    raise ConnectionError(
                        f"{self.vendor} unreachable for >{grace:.0f}s while polling task {task_id}"
                        f": HTTP {r.status_code}")
                continue
            gone_since = None                       # the service answered — it is reachable
            try:
                task = self._task_body(r)
            except _TaskVerdict as e:               # a 200 whose BODY refuses the task: the
                client_errs += 1                    # same class of verdict as a 4xx, counted alike
                if client_errs >= 3:
                    raise RuntimeError(f"{self.vendor} task {task_id}: {e}")
                continue
            client_errs = 0
            state = self.mod.parse_task(task, formats, endpoint, options=opts)
            self._note_cloud_progress(state)
            if state.error:            # failed/cancelled — or a status this gateway does not know
                detail = f"{self.vendor} task {task_id} {state.status.lower()}: {state.error}"
                # A failure the vendor blames on itself is the one kind worth attempting
                # again — UNLESS it was already billed, in which case a retry would buy the
                # same result twice (the paid-task rule the convert/clip paths follow too).
                if state.retryable and not (state.credits or 0):
                    raise CloudTaskRetryable(detail, vendor=self.vendor)
                raise RuntimeError(detail)
            if state.status == self.mod.SUCCESS_STATUS:
                return state
        raise TimeoutError(f"{self.vendor} task {task_id} not finished within max_wait={max_wait:.0f}s "
                           f"(still running at {self.vendor} — fetch it by id from the "
                           f"{self.vendor} dashboard)")

    def _note_cloud_progress(self, state) -> None:
        """The vendor's own percentage → the job view's live progress (the feed ComfyUI's
        step counter uses, as step N/100). Per polled TASK: a Tripo convert or clip
        counts from 0 again, which is what is running."""
        job_id = _CLOUD_JOB.get()
        if job_id and not state.error and isinstance(state.progress, int):
            pct = min(max(state.progress, 0), 100)
            self.ctx.note_progress(job_id, {"basis": "live", "backend": self.name, "step": pct,
                                            "steps": 100, "fraction": round(pct / 100, 3)})

    def _trusted_asset_hosts(self) -> frozenset:
        """The backend's own configured API endpoints — see `_checked_asset_url`."""
        return frozenset(e for e in (_asset_endpoint(self.backend.get(k))
                                     for k in ("url", "media_url")) if e)

    async def _download(self, client, url: str) -> bytes:
        return await _download_asset(client, url, self._trusted_asset_hosts())


class NanoGPTMediaAdapter(CloudTaskAdapter):
    """NanoGPT paid media: synchronous images or real asynchronous vendor tasks."""

    mod = nanogpt
    type = mod.KIND

    def __init__(self, backend: dict, ctx: AdapterContext):
        super().__init__(backend, ctx)
        # Endpoint -> callable model id -> original catalog metadata. Never partial.
        self.model_catalogs: dict[str, dict[str, dict]] = {}

    def _api(self, path: str) -> str:
        return (self.backend.get("url") or self.mod.URL).rstrip("/") + path

    def _headers(self) -> dict:
        key = (self.backend.get("api_key") or "").strip()
        return {"x-api-key": key} if key else {}

    def _redact(self, text: str) -> str:
        key = (self.backend.get("api_key") or "").strip()
        return text.replace(key, "[redacted]") if key else text

    def _msg(self, response) -> str:
        return self._redact(response.text)[:200]

    def adopt_state(self, old: BackendAdapter) -> None:
        super().adopt_state(old)
        if (isinstance(old, NanoGPTMediaAdapter)
                and old.backend.get("url") == self.backend.get("url")
                and old.backend.get("api_key") == self.backend.get("api_key")):
            self.model_catalogs = copy.deepcopy(old.model_catalogs)

    async def discover(self, client: httpx.AsyncClient) -> Capabilities:
        try:
            caps, catalogs = await self._fetch_snapshot(client)
        except BaseException:
            self.model_catalogs = {}
            raise
        self.model_catalogs = catalogs
        return caps

    async def _fetch_snapshot(self, client: httpx.AsyncClient) -> tuple[Capabilities, dict]:
        """The media catalogs → (caps, catalogs), publishing nothing."""
        responses = await asyncio.gather(*(
            client.get(self._api(path), headers=self._headers(),
                       timeout=_NANOGPT_DISCOVERY_TIMEOUT)
            for path in self.mod.CATALOG_PATHS.values()), return_exceptions=True)
        for response in responses:
            if isinstance(response, BaseException):
                raise response
            response.raise_for_status()
        catalogs = await asyncio.to_thread(self._parse_catalogs, responses)
        return Capabilities(models=set().union(*(set(c) for c in catalogs.values())),
                            pricing={}, context={}), catalogs

    def _parse_catalogs(self, responses) -> dict:
        catalogs = {}
        for endpoint, response in zip(self.mod.CATALOG_PATHS, responses):
            payload = response.json()
            rows = payload.get("data") if isinstance(payload, dict) else payload
            if not isinstance(rows, list):
                raise RuntimeError(f"NanoGPT {endpoint} catalog has no model list")
            metadata = {}
            for row in rows:
                if (not isinstance(row, dict) or not isinstance(row.get("id"), str)
                        or not row["id"].strip()):
                    raise RuntimeError(f"NanoGPT {endpoint} catalog has an invalid model id")
                if endpoint == "3d" and (row.get("capabilities") or {}).get("model_3d_generation") is False:
                    continue
                metadata[row["id"]] = row
            kept = filter_models(set(metadata), self.backend)
            catalogs[endpoint] = {mid: metadata[mid] for mid in kept}
        return catalogs

    async def _download(self, client, url: str) -> bytes:
        # Sora's content proxy is authenticated; CDN assets are not. Never let
        # httpx carry the custom x-api-key header through a cross-origin redirect.
        content = urlsplit(self._api("/generate-video/content"))
        asset = urlsplit(url)
        if (asset.scheme, asset.netloc, asset.path) != (content.scheme, content.netloc, content.path):
            return await super()._download(client, url)
        response = await client.get(url, headers=self._headers(), timeout=_CLOUD_DOWNLOAD_TIMEOUT,
                                    follow_redirects=False)
        if response.is_redirect and response.headers.get("location"):
            return await super()._download(client, urljoin(url, response.headers["location"]))
        if response.status_code != 200:
            raise RuntimeError(f"NanoGPT video content download failed ({response.status_code})")
        return response.content


    async def _task_request(self, client, endpoint: str, task_id: str):
        method, path, values = self.mod.status_request(endpoint, task_id)
        if method.upper() == "GET":
            response = await client.get(self._api(path), params=values, headers=self._headers())
        else:
            raw = await asyncio.to_thread(lambda: json.dumps(values).encode())
            response = await client.post(self._api(path), content=raw,
                headers={**self._headers(), "Content-Type": "application/json"})
        if response.status_code == 200:
            response.nanogpt_payload = await asyncio.to_thread(response.json)
        return response

    def _task_body(self, response) -> dict:
        return response.nanogpt_payload

    @staticmethod
    def _image_blob(data: bytes, index: int) -> GenBlob:
        from io import BytesIO
        from PIL import Image
        with Image.open(BytesIO(data)) as image:
            image.load()
            fmt = image.format
            mime = Image.MIME.get(fmt)
        extensions = {"PNG": "png", "JPEG": "jpg", "WEBP": "webp", "GIF": "gif",
                      "BMP": "bmp", "TIFF": "tiff", "AVIF": "avif"}
        if not mime or fmt not in extensions:
            raise RuntimeError("NanoGPT returned an unsupported image format")
        return GenBlob(data=data, mime=mime, kind="image", name=f"image-{index}.{extensions[fmt]}")

    async def generate(self, req: NormalizedRequest) -> GenOutput:
        cand = {"model": req.real_model, self.mod.KIND: req.cloud or {}}
        endpoint = self.mod.endpoint_of(cand)
        if self.model_catalogs and req.real_model not in self.model_catalogs.get(endpoint, {}):
            raise self.mod.INPUT_ERROR(f"NanoGPT model is unavailable for {endpoint}")
        cand["model_metadata"] = self.model_catalogs.get(endpoint, {}).get(req.real_model)
        opts = await asyncio.to_thread(self.mod.options_of, cand)
        values = {**(req.inputs or {}), **(req.params or {})}
        await asyncio.to_thread(self.mod.validate_request, cand, values,
            (req.upload_images or {}).keys(), (req.upload_files or {}).keys(),
            model_meta=cand["model_metadata"])
        body = await asyncio.to_thread(self.mod.build_request, cand, values,
                                       req.upload_images or {}, req.upload_files or {})
        raw = await asyncio.to_thread(lambda: json.dumps(body).encode())
        max_wait = float(self.backend.get("max_wait", self.mod.MAX_WAIT_DEFAULT))
        interval = float(self.backend.get("poll_interval", self.mod.POLL_INTERVAL_DEFAULT))
        headers = {**self._headers(), "Content-Type": "application/json"}
        if endpoint == "images":
            key = (self.backend.get("api_key") or "").strip()
            if key:
                headers["Authorization"] = "Bearer " + key
        started = time.monotonic()
        task_id, state = "", None
        token = _CLOUD_JOB.set(req.job_id or "")
        if not req.slot_held:
            self.ctx.inflight_inc(self.bid)
        try:
            async with httpx.AsyncClient(timeout=_CLOUD_HTTP_TIMEOUT) as client:
                try:
                    response = await client.post(self._api(self.mod.SUBMIT_PATHS[endpoint]),
                        content=raw, headers=headers,
                        timeout=httpx.Timeout(connect=30.0, pool=30.0, read=max_wait,
                                              write=max(60.0, len(raw) / (1024 * 1024) * 4)))
                except (httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout):
                    raise
                except (httpx.TransportError, ConnectionError, TimeoutError) as e:
                    req.cloud_trace.update(backend=self.name, cloud=self.mod.KIND,
                        endpoint=endpoint, create_unconfirmed=True,
                        request=self.mod.request_summary(body))
                    raise RuntimeError("NanoGPT submit outcome is uncertain; generation "
                                       "will not be retried") from e
                # Any answer after a paid submit can hide an accepted upstream request.
                # Neither a 5xx nor malformed success permits another generation POST.
                req.cloud_trace.update(backend=self.name, cloud=self.mod.KIND,
                    endpoint=endpoint, create_unconfirmed=True,
                    request=self.mod.request_summary(body))
                if not 200 <= response.status_code < 300:
                    raise RuntimeError(f"NanoGPT generation HTTP {response.status_code}: {self._msg(response)}")
                try:
                    payload = await asyncio.to_thread(response.json)
                    task_id = self.mod.task_id_of(payload, endpoint)
                    blobs = []
                    if task_id:
                        self._note_task(req, task_id, endpoint, body)
                        req.cloud_trace.pop("create_unconfirmed", None)
                        if req.job_id:
                            self.ctx.note_job_meta(req.job_id, dict(req.cloud_trace))
                        remaining = max_wait - (time.monotonic() - started)
                        state = await self._poll(client, endpoint, task_id, [], opts, interval, remaining)
                        for index, (name, url) in enumerate(state.downloads, 1):
                            data = await self._download(client, url)
                            mime, kind = _mime_and_kind(name)
                            if endpoint == "images":
                                blob = await asyncio.to_thread(self._image_blob, data, index)
                            else:
                                blob = GenBlob(data=data, mime=mime, kind=kind, name=name)
                            if not data:
                                raise RuntimeError("NanoGPT returned an empty artifact")
                            blobs.append(blob)
                        if endpoint == "3d" and state.thumbnail:
                            try:
                                thumb = await self._download(client, state.thumbnail)
                                preview = await asyncio.to_thread(self._image_blob, thumb, 0)
                                preview.name = "preview" + os.path.splitext(preview.name)[1]
                                blobs.append(preview)
                            except Exception:
                                logger.warning(f"[{self.name}] NanoGPT thumbnail download failed")
                    elif endpoint == "images":
                        outputs = await asyncio.to_thread(self.mod.image_outputs, payload)
                        for index, (_, source, is_base64) in enumerate(outputs, 1):
                            if is_base64:
                                data = await asyncio.to_thread(base64.b64decode, source, validate=True)
                            else:
                                data = await self._download(client, source)
                            blobs.append(await asyncio.to_thread(self._image_blob, data, index))
                    else:
                        raise RuntimeError("NanoGPT returned no task id")
                    expected_kind = {"images": "image", "video": "video", "3d": "file"}[endpoint]
                    if not any(blob.kind == expected_kind for blob in blobs):
                        raise RuntimeError(f"NanoGPT returned no {endpoint} artifact")
                    if endpoint == "images" and len(blobs) != int(body.get("n", 1)):
                        raise RuntimeError("NanoGPT returned a different image count than requested")
                except Exception as e:
                    raise RuntimeError(f"NanoGPT {endpoint} result failed"
                        f"{' after task ' + task_id if task_id else ' after paid submit'}: "
                        f"{self._redact(str(e))}") from e
        finally:
            if not req.slot_held:
                self.ctx.inflight_dec(self.bid)
            _CLOUD_JOB.reset(token)
            if req.job_id:
                self.ctx.note_progress(req.job_id, None)
        meta = {"backend": self.name, "cloud": self.mod.KIND, "endpoint": endpoint,
                "ai_model": req.real_model, "request": self.mod.request_summary(body),
                "elapsed_ms": int((time.monotonic() - started) * 1000)}
        if task_id:
            meta["cloud_task_id"] = task_id
            if state.credits is not None:
                meta["consumed_credits"] = state.credits
        return GenOutput(blobs=blobs, meta=meta)



class NanoGPTAdapter(BackendAdapter):
    """One account, identity and concurrency pool for all six NanoGPT catalogs.

    The protocol components share the configured backend and injected context;
    neither is registered as an independently schedulable backend.
    """

    type = "nanogpt"
    serves_generation = True
    cloud = True
    bills = True

    def discovery_interval_default(self) -> Optional[float]:
        return CLOUD_CATALOG_INTERVAL_S

    def __init__(self, backend: dict, ctx: AdapterContext):
        super().__init__(backend, ctx)
        self._text = NanoGPTTextAdapter(backend, ctx)
        self._media = NanoGPTMediaAdapter(backend, ctx)
        self.model_catalogs: dict[str, dict[str, dict]] = {}
        # Display-only snapshot: never consulted by dispatch or paid validation.
        self.display_media_catalogs: dict[str, dict[str, dict]] = {}

    def _publish_catalogs(self, catalogs: dict) -> None:
        self.model_catalogs = catalogs
        if catalogs:
            self.display_media_catalogs = {kind: catalogs[kind]
                                          for kind in nanogpt.ENDPOINTS if kind in catalogs}
        self._text.model_catalogs = {kind: catalogs[kind]
                                    for kind, _ in self._text._CATALOGS if kind in catalogs}
        self._media.model_catalogs = {kind: catalogs[kind]
                                     for kind in nanogpt.ENDPOINTS if kind in catalogs}

    async def discover(self, client: httpx.AsyncClient) -> Capabilities:
        # While the six GETs are pending, the LAST COMPLETE snapshot stays published: a
        # refresh takes up to a minute on NanoGPT's direct host, and clearing at its start
        # took chat and media out of routing for ~a third of all time (2026-10-13, 30 s
        # polls of ~11 s). Nothing partial is ever published — the components fetch
        # without publishing and one snapshot replaces the other here — and a FAILED
        # refresh still clears everything, so no metadata the vendor did not just
        # confirm validates a paid submit after an error.
        try:
            results = await asyncio.gather(self._text._fetch_snapshot(client),
                                          self._media._fetch_snapshot(client),
                                          return_exceptions=True)
            for result in results:
                if isinstance(result, BaseException):
                    raise result
            (text, text_catalogs), (media, media_catalogs) = results
            catalogs = {**text_catalogs, **media_catalogs}
        except BaseException:
            self._publish_catalogs({})
            raise
        self._publish_catalogs(catalogs)
        return Capabilities(models=text.models | media.models, pricing=text.pricing,
                            context=text.context)

    def adopt_state(self, old: BackendAdapter) -> None:
        if (not isinstance(old, NanoGPTAdapter)
                or old.backend.get("url") != self.backend.get("url")
                or old.backend.get("api_key") != self.backend.get("api_key")):
            return
        self._media.adopt_state(old._media)
        self._text.adopt_state(old._text)       # the learned cache_control verdict
        for source, display_only in ((old.model_catalogs, False),
                                     (old.display_media_catalogs, True)):
            catalogs = copy.deepcopy(source)
            for kind, metadata in catalogs.items():
                kept = set(metadata)
                if kind == "text":
                    # Legacy text filters need normalized token prices, not flat fees.
                    rows = [dict(row, pricing=self._text._pricing(row.get("pricing"), kind))
                            for row in metadata.values()]
                    kept = extract_models(rows, self.backend)
                kept = filter_models(kept, self.backend)
                catalogs[kind] = {mid: metadata[mid] for mid in kept}
            if display_only:
                self.display_media_catalogs = catalogs
            else:
                self._publish_catalogs(catalogs)

    def adopt_discovery(self, old: BackendAdapter) -> None:
        self.adopt_state(old)

    async def dispatch(self, req: NormalizedRequest):
        return await self._text.dispatch(req)

    async def generate(self, req: NormalizedRequest) -> GenOutput:
        cand = {"model": req.real_model, nanogpt.KIND: req.cloud or {}}
        endpoint = nanogpt.endpoint_of(cand)
        if req.real_model not in self.model_catalogs.get(endpoint, {}):
            raise nanogpt.INPUT_ERROR(f"NanoGPT model is unavailable for {endpoint}")
        return await self._media.generate(req)


# ── Venice composite text / media account ────────────────────────────────────

_VENICE_HICCUP_S = 1.0     # least pause after a failed (free) retrieve before the next one
# Download labels that say nothing about the bytes (S3's default is binary/octet-stream).
_GENERIC_MIMES = frozenset(("", "application/octet-stream", "binary/octet-stream",
                            "application/binary", "application/download"))
_AUDIO_EXT_MIME = {"wav": "audio/wav", "flac": "audio/flac", "ogg": "audio/ogg",
                   "opus": "audio/opus", "aac": "audio/aac", "mp3": "audio/mpeg",
                   "pcm": "audio/pcm"}


class _VeniceVerdict(RuntimeError):
    """A retrieve answer that is a verdict about the queue item — never re-fetched."""

class VeniceMediaAdapter(CloudTaskAdapter):
    """Venice's paid media seam. A submitted request is NEVER failover-class.

    Retrieve/complete are not generation calls: retrieve reads the existing queue;
    complete deletes its media and is called only after validated bytes are local.
    """

    mod = venice
    type = mod.KIND
    _ASYNC_PATHS = {"video": "/v1/video", "music": "/v1/audio",
                    "voice-changer": "/v1/audio/voice-changer"}
    _IMAGE_ENDPOINTS = frozenset(("images", "edit", "upscale", "background-remove"))

    def __init__(self, backend: dict, ctx: AdapterContext):
        super().__init__(backend, ctx)
        self.model_catalogs: dict[str, dict[str, dict]] = {}

    def _api(self, path: str) -> str:
        return (self.backend.get("url") or venice.URL).rstrip("/") + path

    def _redact(self, text: str) -> str:
        key = (self.backend.get("api_key") or "").strip()
        return text.replace(key, "[redacted]") if key else text

    async def discover(self, client: httpx.AsyncClient) -> Capabilities:
        # Only the registered composite publishes a complete catalog snapshot.
        raise NotImplementedError("Venice discovery belongs to the composite account")

    def _persist(self, req: NormalizedRequest) -> None:
        if req.job_id:
            self.ctx.note_job_meta(req.job_id, copy.deepcopy(req.cloud_trace))

    async def _post(self, client, path: str, body: dict, max_wait: float,
                    upload: Optional[tuple] = None):
        if upload is not None:
            # Native multipart endpoints use a file field, never a base64 JSON field.
            name, data = upload
            mime, _ = _mime_and_kind(name)
            fields = {key: (json.dumps(value) if not isinstance(value, str) else value)
                      for key, value in body.items()}
            return await client.post(self._api(path), headers=self._headers(),
                data=fields, files={"file": (name, data, mime)}, follow_redirects=False,
                timeout=httpx.Timeout(max_wait, connect=30.0, pool=30.0))
        raw = await asyncio.to_thread(lambda: json.dumps(body).encode())
        return await client.post(self._api(path), content=raw,
            headers={**self._headers(), "Content-Type": "application/json"},
            follow_redirects=False,
            timeout=httpx.Timeout(max_wait, connect=30.0, pool=30.0,
                                  write=max(60.0, len(raw) / (1024 * 1024) * 4)))

    @staticmethod
    def _check_response(response, purpose: str) -> None:
        if not 200 <= response.status_code < 300:
            # Do not expose vendor response bodies: they can echo credentials,
            # signed links and large uploaded base64 input.
            raise RuntimeError(f"Venice {purpose} HTTP {response.status_code}")

    @staticmethod
    def _download_url(url: str) -> str:
        parsed = urlsplit(url)
        if (parsed.scheme != "https" or not parsed.hostname or parsed.username
                or parsed.password or is_lan_url(url)):
            raise RuntimeError("Venice returned an unsafe artifact URL")
        return url

    async def _asset(self, client, url: str):
        """No account auth/cookies on ANY asset hop, including injected clients.

        The GET of a finished, paid result is free and idempotent: a dropped transfer
        or a 5xx is retried like CloudTaskAdapter._download (CDNs cut bodies, measured
        2026-10-15); a 4xx or an unsafe redirect is final at once."""
        url = self._download_url(url)
        for attempt in range(_CLOUD_DOWNLOAD_ATTEMPTS):
            last = attempt == _CLOUD_DOWNLOAD_ATTEMPTS - 1
            try:
                response = await self._asset_once(client, url)
            except httpx.TransportError:
                if last:
                    raise
            else:
                if response.status_code < 500 or last:
                    self._check_response(response, "artifact download")
                    return response
            await asyncio.sleep(_CLOUD_DOWNLOAD_BACKOFF_S * 2 ** attempt)

    async def _asset_once(self, client, url: str):
        for _ in range(6):
            request = client.build_request("GET", url, timeout=_CLOUD_DOWNLOAD_TIMEOUT)
            for key in ("authorization", "x-api-key", "cookie", "proxy-authorization"):
                request.headers.pop(key, None)
            response = await client.send(request, auth=None, follow_redirects=False)
            if response.is_redirect:
                location = response.headers.get("location")
                if not location:
                    raise RuntimeError("Venice artifact redirect has no location")
                url = self._download_url(urljoin(url, location))
                continue
            return response
        raise RuntimeError("Venice artifact download redirected too many times")

    @staticmethod
    def _iso_kind(data: bytes) -> str:
        """Validate ISO-BMFF box boundaries and read actual audio/video track types.

        M4A and MP4 share ftyp/moov/mdat, so file signatures alone cannot keep an
        audio job from accepting video (or discard a paid M4A as an unknown format).
        Fragmented containers are valid too: their sample bytes live in root mdat.
        """
        if len(data) < 16 or data[4:8] != b"ftyp":
            raise RuntimeError("Venice returned an invalid MP4/M4A container")
        handlers, movie, media = set(), False, False

        def boxes(start: int, end: int, depth: int) -> None:
            nonlocal movie, media
            if depth > 8:
                raise RuntimeError("Venice returned an invalid MP4/M4A container")
            offset = start
            while offset < end:
                if end - offset < 8:
                    raise RuntimeError("Venice returned a truncated MP4/M4A container")
                size, kind = struct.unpack_from(">I4s", data, offset)
                header = 8
                if size == 1:
                    if end - offset < 16:
                        raise RuntimeError("Venice returned a truncated MP4/M4A container")
                    size, header = struct.unpack_from(">Q", data, offset + 8)[0], 16
                elif size == 0:
                    size = end - offset
                if size < header or size > end - offset:
                    raise RuntimeError("Venice returned a truncated MP4/M4A container")
                payload, stop = offset + header, offset + size
                if kind in (b"moov", b"trak", b"mdia"):
                    movie = movie or kind == b"moov" and depth == 0
                    boxes(payload, stop, depth + 1)
                elif kind == b"hdlr" and depth == 3:
                    if stop - payload < 12:
                        raise RuntimeError("Venice returned an invalid media track")
                    handlers.add(data[payload + 8:payload + 12])
                elif kind == b"mdat" and depth == 0 and stop > payload:
                    media = True
                offset = stop

        boxes(0, len(data), 0)
        if not movie or not media or not handlers.intersection((b"vide", b"soun")):
            raise RuntimeError("Venice returned no playable MP4/M4A media track")
        return "video" if b"vide" in handlers else "audio"

    @staticmethod
    def _binary_blob(data: bytes, mime: str, endpoint: str,
                     requested_format: Optional[str] = None) -> GenBlob:
        """Check format signatures before deleting the vendor's only stored copy."""
        mime = mime.split(";", 1)[0].strip().lower()
        if not data:
            raise RuntimeError("Venice returned an empty artifact")
        if endpoint in VeniceMediaAdapter._IMAGE_ENDPOINTS:
            blob = NanoGPTMediaAdapter._image_blob(data, 1)
            return blob
        # The CONTENT decides, the declared type only refuses: CDNs label the same file
        # `binary/octet-stream`, nothing at all, or a sibling type (video/quicktime,
        # audio/x-flac), and a correct, paid file must not fail on its label. A declared
        # type of the wrong family (text/html error page, application/pdf) still refuses.
        generic = mime in _GENERIC_MIMES
        if endpoint == "video":
            if ((not generic and not mime.startswith("video/"))
                    or VeniceMediaAdapter._iso_kind(data) != "video"):
                raise RuntimeError("Venice returned an invalid MP4 video artifact")
            if mime == "video/quicktime":
                return GenBlob(data=data, mime=mime, kind="video", name="video.mov")
            return GenBlob(data=data, mime="video/mp4", kind="video", name="video.mp4")
        if not generic and not mime.startswith("audio/"):
            raise RuntimeError("Venice returned an invalid audio artifact")
        if data[4:8] == b"ftyp":
            if VeniceMediaAdapter._iso_kind(data) != "audio":
                raise RuntimeError("Venice returned video for an audio job")
            return GenBlob(data=data, mime=(mime if mime in ("audio/mp4", "audio/x-m4a", "audio/m4a")
                                            else "audio/mp4"), kind="audio", name="audio.m4a")
        # An ID3v2 tag (Venice puts its C2PA manifest there) can front ANY container:
        # name the codec after the tag, else a FLAC is served as MP3 and plays as noise.
        # The stored bytes keep the tag.
        tagged = VeniceMediaAdapter._id3_length(data)
        body = data[tagged:]
        if requested_format == "pcm" and (generic or mime in ("audio/pcm", "audio/l16")):
            # Raw PCM has no signature (its first bytes can even look like an MP3 sync).
            ext = "pcm" if data and len(data) % 2 == 0 else None
        else:
            ext = VeniceMediaAdapter._sniff_audio(body, requested_format)
            if ext is None and tagged and body:
                ext = "mp3"                                # tag + padding before the frames
        if ext is None:
            raise RuntimeError("Venice returned an invalid audio artifact")
        if ext == "wav" and not VeniceMediaAdapter._wav_complete(body):
            raise RuntimeError("Venice returned a truncated WAV artifact")
        return GenBlob(data=data, mime=_AUDIO_EXT_MIME[ext], kind="audio", name=f"audio.{ext}")

    @staticmethod
    def _id3_length(data: bytes) -> int:
        """Bytes taken by leading (possibly stacked) ID3v2 tags: 10-byte header, synchsafe
        size, a 10-byte footer when flagged. 0 when there is no tag."""
        offset = 0
        while (data[offset:offset + 3] == b"ID3" and len(data) >= offset + 10
               and all(b < 0x80 for b in data[offset + 6:offset + 10])):
            b = data[offset + 6:offset + 10]
            size = b[0] << 21 | b[1] << 14 | b[2] << 7 | b[3]
            offset += 10 + size + (10 if data[offset + 5] & 0x10 else 0)
        return min(offset, len(data))

    @staticmethod
    def _sniff_audio(data: bytes, requested_format: Optional[str] = None) -> Optional[str]:
        if data[:4] == b"RIFF" and data[8:12] == b"WAVE":
            return "wav"
        if data.startswith(b"fLaC"):
            return "flac"
        if data.startswith(b"OggS"):
            return "opus" if requested_format == "opus" else "ogg"
        if len(data) > 1 and data[0] == 255 and data[1] & 0xF6 == 0xF0:
            return "aac"                                   # ADTS: sync + layer bits 00
        if data.startswith(b"ID3") or (len(data) > 1 and data[0] == 255 and data[1] & 224 == 224):
            return "mp3"
        return None

    @staticmethod
    def _wav_complete(data: bytes) -> bool:
        """A `fmt ` chunk and a `data` chunk the file actually holds. Any codec (float
        WAV too); a streaming writer's placeholder size (0 / 0xFFFFFFFF / 0x7FFFFFFF) is
        accepted when bytes follow — only a REAL declared size larger than the file is
        a cut-off body."""
        offset, fmt = 12, False
        while offset + 8 <= len(data):
            kind = data[offset:offset + 4]
            size = int.from_bytes(data[offset + 4:offset + 8], "little")
            body = offset + 8
            if kind == b"data":
                remaining = len(data) - body
                if not fmt or remaining <= 0:
                    return False
                return size in (0, 0xFFFFFFFF, 0x7FFFFFFF) or 0 < size <= remaining
            if kind == b"fmt ":
                fmt = size >= 16 and body + size <= len(data)
            offset = body + size + (size & 1)
        return False

    async def _sync_blobs(self, response, endpoint: str, body: dict) -> list[GenBlob]:
        mime = response.headers.get("content-type", "").split(";", 1)[0].lower()
        if endpoint == "transcription":
            if mime == "application/json":
                payload = await asyncio.to_thread(response.json)
                if not isinstance(payload, dict) or not isinstance(payload.get("text"), str):
                    raise RuntimeError("Venice returned no transcription text")
                data = await asyncio.to_thread(lambda: json.dumps(payload, ensure_ascii=False).encode())
                return [GenBlob(data=data, mime="application/json", kind="file",
                                name="transcript.json")]
            if mime == "text/plain":
                return [GenBlob(data=response.content, mime="text/plain", kind="file",
                                name="transcript.txt")]
            raise RuntimeError("Venice returned an invalid transcription format")
        if endpoint == "images" and mime == "application/json":
            payload = await asyncio.to_thread(response.json)
            images = payload.get("images") if isinstance(payload, dict) else None
            if not isinstance(images, list) or len(images) != int(body.get("variants", 1)):
                raise RuntimeError("Venice returned a different image count than requested")
            blobs = []
            for index, encoded in enumerate(images, 1):
                if not isinstance(encoded, str):
                    raise RuntimeError("Venice returned an invalid base64 image")
                data = await asyncio.to_thread(base64.b64decode, encoded, validate=True)
                blob = await asyncio.to_thread(self._binary_blob, data, "image/png", endpoint)
                blob.name = f"image-{index}" + os.path.splitext(blob.name)[1]
                blobs.append(blob)
            return blobs
        return [await asyncio.to_thread(self._binary_blob, response.content, mime,
                                        endpoint, body.get("response_format"))]

    async def _retrieve(self, client, req: NormalizedRequest, endpoint: str,
                        queued: dict, max_wait: float, interval: float) -> list[GenBlob]:
        # The job is paid; retrieve and the artifact GET are free and repeatable until
        # `/complete`. So a 429/5xx/transport hiccup, a malformed body, a JSON COMPLETED
        # that carries no URL yet, or an artifact that fails validation (cut-off body) is
        # polled again until max_wait — one hiccup in a 30-minute video must not discard
        # it. Only three 4xx / error bodies in a row are a verdict about the queue item
        # (same rule as CloudTaskAdapter._poll), and a failed/unknown status is final.
        prefix = self._ASYNC_PATHS[endpoint]
        identity = {"model": queued["model"], "queue_id": queued["queue_id"]}
        deadline = time.monotonic() + max_wait
        verdicts = bad_artifacts = 0
        last = "no answer"

        async def pause(seconds: float) -> None:
            await asyncio.sleep(max(0.0, min(seconds, deadline - time.monotonic())))

        while time.monotonic() < deadline:
            try:
                response = await self._post(client, prefix + "/retrieve", identity,
                                            max(0.1, deadline - time.monotonic()))
            except httpx.HTTPError as error:
                last = type(error).__name__
                await pause(max(interval, _VENICE_HICCUP_S))
                continue
            if 400 <= response.status_code < 500 and response.status_code != 429:
                verdicts += 1
                if verdicts >= 3:
                    self._check_response(response, "retrieve")
                last = f"HTTP {response.status_code}"
                await pause(max(interval, _VENICE_HICCUP_S))
                continue
            if not 200 <= response.status_code < 300:
                last = f"HTTP {response.status_code}"
                await pause(max(interval, _VENICE_HICCUP_S))
                continue
            mime = response.headers.get("content-type", "").split(";", 1)[0].lower()
            try:
                if mime != "application/json":
                    blobs = [await asyncio.to_thread(self._binary_blob, response.content, mime, endpoint)]
                    break
                try:
                    status = await asyncio.to_thread(response.json)
                except ValueError:
                    status = None
                if not isinstance(status, dict):
                    last = "malformed retrieve body"
                    await pause(max(interval, _VENICE_HICCUP_S))
                    continue
                if status.get("error"):
                    verdicts += 1
                    if verdicts >= 3:
                        raise _VeniceVerdict("Venice queue retrieval failed")
                    last = "error body"
                    await pause(max(interval, _VENICE_HICCUP_S))
                    continue
                verdicts = 0
                state = str(status.get("status") or "").upper()
                if state == "COMPLETED":
                    url = queued.get("download_url") or status.get("download_url") or status.get("url")
                    if not url:
                        # Public models deliver the bytes on a later retrieve, not a URL.
                        last = "completed without a download URL yet"
                        await pause(interval)
                        continue
                    if req.cloud_trace.get("download_url") != url:
                        req.cloud_trace["download_url"] = url
                        self._persist(req)
                    asset = await self._asset(client, url)
                    blobs = [await asyncio.to_thread(self._binary_blob, asset.content,
                        asset.headers.get("content-type", ""), endpoint)]
                    break
                if state not in ("PROCESSING", "QUEUED", "PENDING"):
                    raise _VeniceVerdict("Venice returned an unknown or failed queue status")
            except _VeniceVerdict:
                raise
            except (RuntimeError, httpx.TransportError) as error:
                # An artifact that failed validation or a download that broke after its
                # retries: the queue still holds it — fetch it again, a bounded number of times.
                bad_artifacts += 1
                if bad_artifacts >= _CLOUD_DOWNLOAD_ATTEMPTS:
                    raise
                last = str(error) or type(error).__name__
                await pause(max(interval, _VENICE_HICCUP_S))
                continue
            if req.job_id:
                self.ctx.note_progress(req.job_id, {"basis": "live", "backend": self.name,
                                                   "status": state.lower()})
            await pause(interval)
        else:
            raise RuntimeError(f"Venice queue did not finish within max_wait (last: {last}); "
                               "it may still be running")
        # This is deletion, NOT cancellation. Failed/cancelled/download-lost jobs
        # retain their queue and URL so the paid result can still be recovered.
        try:
            cleanup = await self._post(client, prefix + "/complete", identity, _CLOUD_HTTP_TIMEOUT)
            self._check_response(cleanup, "cleanup")
        except Exception:
            # Bytes are already validated locally; cleanup failure cannot discard them.
            req.cloud_trace["cleanup_failed"] = True
            self._persist(req)
        return blobs

    @staticmethod
    def _build_body(cand: dict, values: dict, images: dict, files: dict) -> dict:
        """Runs wholly in a worker: decoded image bounds precede the paid POST."""
        dimensions = {}
        if images and venice.image_constraints(cand):
            from io import BytesIO
            from PIL import Image
            try:
                for name, data in images.items():
                    with Image.open(BytesIO(data)) as image:
                        image.load()
                        dimensions[name] = image.size
            except Exception as error:
                raise venice.INPUT_ERROR("Venice reference image cannot be decoded") from error
        return venice.build_request(cand, values, images, files, image_dimensions=dimensions)

    async def generate(self, req: NormalizedRequest) -> GenOutput:
        cand = {"model": req.real_model, venice.KIND: req.cloud or {}}
        endpoint = venice.endpoint_of(cand)
        metadata = self.model_catalogs.get(endpoint, {}).get(req.real_model)
        if metadata is None:
            raise venice.INPUT_ERROR(f"Venice model is unavailable for {endpoint}")
        # Snapshot before the first await: a failed refresh must never erase the
        # metadata preflight is about to use for this request.
        cand["model_metadata"] = metadata
        values = {**(req.inputs or {}), **(req.params or {})}
        await asyncio.to_thread(venice.validate_request, cand, values,
            (req.upload_images or {}).keys(), (req.upload_files or {}).keys(),
            model_meta=metadata)
        body = await asyncio.to_thread(self._build_body, cand, values,
                                       req.upload_images or {}, req.upload_files or {})
        max_wait = float(self.backend.get("max_wait", venice.MAX_WAIT_DEFAULT))
        interval = float(self.backend.get("poll_interval", venice.POLL_INTERVAL_DEFAULT))
        audio = (req.upload_files or {}).get("input_audio")
        if audio is not None:
            original_name, audio_data = audio
            prefix = req.upload_prefix or "gw_" + (req.job_id or uuid.uuid4().hex)
            prefix = re.sub(r"[^A-Za-z0-9_-]", "_", prefix)
            audio = (prefix + "_input_audio" + os.path.splitext(original_name)[1].lower(),
                     audio_data)
        started = time.monotonic()
        if not req.slot_held:
            self.ctx.inflight_inc(self.bid)
        try:
            async with _pooled_client(self.ctx) as client:
                if endpoint == "speech" and audio is not None:
                    try:
                        response = await self._post(client, "/v1/audio/voices",
                                                    {"model": req.real_model}, max_wait, audio)
                    except (httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout):
                        raise                    # nothing was sent: failover is safe
                    except (httpx.HTTPError, ConnectionError, TimeoutError) as error:
                        # Sent, answer lost: the voice may exist (and be billed) — a
                        # retry/failover would upload it again. Final, like an uncertain submit.
                        raise RuntimeError("Venice voice upload outcome is uncertain; "
                                           "generation will not be retried") from error
                    self._check_response(response, "voice upload")
                    voice = await asyncio.to_thread(response.json)
                    if (not isinstance(voice, dict) or not isinstance(voice.get("id"), str)
                            or not voice["id"].startswith("vv_")
                            or voice.get("model") != req.real_model):
                        raise RuntimeError("Venice returned an invalid cloned voice handle")
                    body["voice"] = voice["id"]
                    req.cloud_trace["voice_id"] = voice["id"]
                    self._persist(req)
                req.cloud_trace.update(backend=self.name, cloud=venice.KIND,
                    endpoint=endpoint, model=req.real_model, create_unconfirmed=True,
                    request=venice.request_summary(body))
                try:
                    response = await self._post(client, venice.submit_path(endpoint, body), body,
                        max_wait, audio if endpoint in ("transcription", "voice-changer") else None)
                except (httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout):
                    req.cloud_trace.pop("create_unconfirmed", None)
                    raise
                except asyncio.CancelledError:
                    self._persist(req)
                    raise
                except (httpx.HTTPError, ConnectionError, TimeoutError) as error:
                    self._persist(req)
                    raise RuntimeError("Venice submit outcome is uncertain; generation will not be retried") from error
                if not 200 <= response.status_code < 300:
                    self._persist(req)
                    self._check_response(response, "generation")
                try:
                    if endpoint in self._ASYNC_PATHS:
                        queued = await asyncio.to_thread(response.json)
                        if not isinstance(queued, dict) or not isinstance(queued.get("queue_id"), str) or not queued["queue_id"]:
                            raise RuntimeError("Venice returned no queue id")
                        # Persist the ID even when the rest of the queue envelope is
                        # malformed: it is the only handle for recovering a paid job.
                        self._note_task(req, queued["queue_id"], endpoint, body)
                        req.cloud_trace["queue_id"] = queued["queue_id"]
                        req.cloud_trace.pop("create_unconfirmed", None)
                        req.cloud_trace["model"] = queued.get("model") or req.real_model
                        if queued.get("download_url") is not None:
                            req.cloud_trace["download_url"] = queued["download_url"]
                        self._persist(req)
                        if queued.get("model") != req.real_model:
                            raise RuntimeError("Venice returned a different queue model")
                        blobs = await self._retrieve(client, req, endpoint, queued,
                            max_wait - (time.monotonic() - started), interval)
                    else:
                        blobs = await self._sync_blobs(response, endpoint, body)
                        req.cloud_trace.pop("create_unconfirmed", None)
                except Exception as error:
                    self._persist(req)
                    # No transport exception after submit may escape to failover.
                    raise RuntimeError(f"Venice {endpoint} result failed after paid submit: "
                                       f"{self._redact(str(error))}") from error
        finally:
            if not req.slot_held:
                self.ctx.inflight_dec(self.bid)
            if req.job_id:
                self.ctx.note_progress(req.job_id, None)
        meta = {**req.cloud_trace, "ai_model": req.real_model,
                "elapsed_ms": int((time.monotonic() - started) * 1000)}
        return GenOutput(blobs=blobs, meta=meta)


class VeniceAdapter(OpenAIAdapter):
    """One account and concurrency identity for text, speech, embeddings and media."""

    type = venice.KIND
    serves_generation = True
    cloud = True
    bills = True
    _CATALOG_TYPES = ("text", "tts", "embedding", "image", "inpaint", "upscale",
                      "video", "music", "asr")
    _MEDIA_CATALOGS = {"image": "images", "inpaint": "edit", "upscale": "upscale",
                       "video": "video", "asr": "transcription"}

    def __init__(self, backend: dict, ctx: AdapterContext):
        super().__init__(backend, ctx)
        self._media = VeniceMediaAdapter(backend, ctx)
        self.model_catalogs: dict[str, dict[str, dict]] = {}
        self.display_media_catalogs: dict[str, dict[str, dict]] = {}
        self.account_info = venice.normalize_account_info(None)

    def discovery_interval_default(self) -> Optional[float]:
        return CLOUD_CATALOG_INTERVAL_S

    @staticmethod
    def _pricing(model: dict, kind: str) -> Optional[dict]:
        if kind not in ("text", "embedding"):
            return None
        spec = model.get("model_spec") or {}
        pricing = spec.get("pricing") or {}
        if not isinstance(pricing, dict):
            return None

        def usd(key):
            value = pricing.get(key)
            value = value.get("usd") if isinstance(value, dict) else None
            if isinstance(value, bool) or value is None:
                return None
            try:
                number = float(value)
            except (ValueError, TypeError):
                return None
            return number if math.isfinite(number) and number >= 0 else None

        inp, out = usd("input"), usd("output")
        if inp is None or (kind == "text" and out is None):
            return None
        result = {"input": inp, "output": out if kind == "text" else 0.0}
        cache = usd("cache_input")
        if cache is not None:
            result["cache_read"] = cache
        return result

    def _filtered(self, kind: str, metadata: dict) -> dict:
        kept = filter_models(set(metadata), self.backend)
        if kind == "text":
            kept = {mid for mid in kept if metadata[mid].get("type", "text") == "text"}
            if self.backend.get("serverless_only"):
                kept = {mid for mid in kept if (price := self._pricing(metadata[mid], kind))
                        and (price["input"] or price["output"])}
        return {mid: metadata[mid] for mid in kept}

    def _publish_catalogs(self, catalogs: dict) -> None:
        self.model_catalogs = catalogs
        media = {endpoint: catalogs[endpoint] for endpoint in venice.ENDPOINTS if endpoint in catalogs}
        self._media.model_catalogs = media
        if catalogs:
            self.display_media_catalogs = media

    def _parse_snapshot(self, responses: list) -> tuple[Capabilities, dict]:
        catalogs, pricing, context = {}, {}, {}
        for kind, response in zip(self._CATALOG_TYPES, responses):
            payload = response.json()
            rows = payload.get("data") if isinstance(payload, dict) else payload
            if not isinstance(rows, list):
                raise ValueError(f"Venice {kind} catalog has no model list")
            metadata = {}
            for row in rows:
                if (not isinstance(row, dict) or not isinstance(row.get("id"), str)
                        or not row["id"].strip()
                        or not isinstance(row.get("model_spec", {}), dict)):
                    raise ValueError(f"Venice {kind} catalog has an invalid model entry")
                if row.get("type", kind) != kind:
                    continue
                metadata[row["id"]] = row
            metadata = self._filtered(kind, metadata)
            if kind in ("text", "tts", "embedding"):
                catalogs[kind] = metadata
                for mid, row in metadata.items():
                    price = self._pricing(row, kind)
                    if price is not None:
                        pricing[mid] = price
                    spec = row.get("model_spec") or {}
                    size = (row.get("context_length") or spec.get("availableContextTokens")
                            if kind == "text" else spec.get("maxInputTokens")
                            if kind == "embedding" else None)
                    if isinstance(size, (int, float)) and not isinstance(size, bool) and size > 0:
                        context[mid] = int(size)
                if kind == "tts":
                    catalogs["speech"] = metadata
            elif kind == "music":
                catalogs["music"] = {mid: row for mid, row in metadata.items()
                                     if not (row.get("model_spec") or {}).get("voice_changer")}
                catalogs["voice-changer"] = {mid: row for mid, row in metadata.items()
                                             if (row.get("model_spec") or {}).get("voice_changer")}
            else:
                catalogs[self._MEDIA_CATALOGS[kind]] = metadata
        operation = {"background-remove": {
            "id": "background-remove", "type": "operation",
            "model_spec": {"name": "Background removal (fixed operation)"}}}
        catalogs["background-remove"] = self._filtered("background-remove", operation)
        models = set().union(*(set(metadata) for metadata in catalogs.values()))
        return Capabilities(models=models, pricing=pricing, context=context), catalogs

    @staticmethod
    def _parse_account_info(response) -> dict:
        checked_at = time.time()
        try:
            response.raise_for_status()
            return venice.normalize_account_info(response.json(), checked_at)
        except httpx.HTTPStatusError:
            error = f"HTTP {response.status_code}"
        except Exception:
            error = "unavailable"
        return {**venice.normalize_account_info(None, checked_at), "error": error}

    async def _discover_account_info(self, client: httpx.AsyncClient, base: str) -> dict:
        try:
            response = await client.get(base + "/v1/api_keys/rate_limits",
                headers=self.ctx.auth_headers(self.backend), timeout=_NANOGPT_DISCOVERY_TIMEOUT)
        except Exception:
            # Optional account metadata must never make healthy model discovery fail.
            return {**venice.normalize_account_info(None, time.time()), "error": "unavailable"}
        info = await asyncio.to_thread(self._parse_account_info, response)
        key = (self.backend.get("api_key") or "").strip()
        if key and key in info.get("api_tier", ""):
            info.pop("api_tier", None)
        return info

    async def discover(self, client: httpx.AsyncClient) -> Capabilities:
        try:
            base = (self.backend.get("url") or venice.URL).rstrip("/")
            responses = await asyncio.gather(*(
                client.get(base + "/v1/models", params={"type": kind},
                    headers=self.ctx.auth_headers(self.backend), timeout=_NANOGPT_DISCOVERY_TIMEOUT)
                for kind in self._CATALOG_TYPES),
                self._discover_account_info(client, base), return_exceptions=True)
            account_info = responses.pop()
            if isinstance(account_info, BaseException):
                raise account_info
            # Publish only a settled account result, including when catalogs fail.
            # A failure replaces prior inclusion/balances, never stale assurance.
            self.account_info = account_info
            for response in responses:
                if isinstance(response, BaseException):
                    raise response
                response.raise_for_status()
            caps, catalogs = await asyncio.to_thread(self._parse_snapshot, responses)
        except BaseException:
            self._publish_catalogs({})
            raise
        self._publish_catalogs(catalogs)
        return caps

    def adopt_state(self, old: BackendAdapter) -> None:
        super().adopt_state(old)               # the learned cache_control verdict (URL rule)
        if (not isinstance(old, VeniceAdapter)
                or old.backend.get("url") != self.backend.get("url")
                or old.backend.get("api_key") != self.backend.get("api_key")):
            return
        self.account_info = copy.deepcopy(old.account_info)
        for source, display_only in ((old.model_catalogs, False), (old.display_media_catalogs, True)):
            catalogs = {kind: self._filtered(kind, metadata)
                        for kind, metadata in copy.deepcopy(source).items()}
            if display_only:
                self.display_media_catalogs = catalogs
            else:
                self._publish_catalogs(catalogs)

    def adopt_discovery(self, old: BackendAdapter) -> None:
        self.adopt_state(old)

    async def dispatch(self, req: NormalizedRequest):
        kind = ("tts" if req.path.startswith("/v1/audio/speech") else
                "embedding" if req.path.startswith("/v1/embeddings") else "text")
        if (req.real_model not in self.model_catalogs.get(kind, {})
                and req.real_model not in parse_model_filter(self.backend.get("models_extra"))):
            # The client's mistake (a TTS id on chat, a text id on embeddings, …), not a
            # backend failure: a deliberate 400, never a 502 + fault row against Venice.
            raise HTTPException(400, f"Venice model '{req.real_model}' is not a {kind} model")
        return await super().dispatch(req)

    async def generate(self, req: NormalizedRequest) -> GenOutput:
        return await self._media.generate(req)


# ── wiro.ai composite text / media account ────────────────────────────────────


async def _composite_chat_dispatch(account, req: NormalizedRequest, vendor: str):
    """wiro / LU Labs serve CHAT only on their text side (no speech or embeddings
    there; their speech models are paid media under `speech`). A non-chat id is the
    client's mistake: a 400, never a 502 + fault row. Before the first snapshot (or
    after a failed refresh) it is the gateway's state: 503 + Retry-After."""
    if not account.model_catalogs:
        raise HTTPException(503, f"{vendor} catalog is not discovered yet — retry shortly",
                            headers={"Retry-After": "30"})
    if not req.path.startswith(("/v1/chat/completions", "/v1/completions", "/v1/messages",
                                "/v1/responses")):
        raise HTTPException(400, f"{vendor} serves chat only on this path")
    if (req.real_model not in account.model_catalogs.get("text", {})
            and req.real_model not in parse_model_filter(account.backend.get("models_extra"))):
        raise HTTPException(400, f"{vendor} model '{req.real_model}' is not a chat model")
    return await account._text.dispatch(req)



class WiroTextAdapter(OpenAIAdapter):
    """The llm.wiro.ai side: OpenAI dispatch unchanged, one discovery override.

    The wiro LLM endpoint pages its /v1/models catalog (default page size is small), so
    discovery ALWAYS asks for limit=1000 (W4). Auth is the api_key verbatim — KEY or
    KEY:SECRET, llm.wiro.ai accepts both; the HMAC headers are NOT accepted there.
    """

    type = wiro.KIND
    bills = True
    serves_generation = False

    async def _fetch_snapshot(self, client: httpx.AsyncClient) -> tuple[Capabilities, dict]:
        """GET /v1/models?limit=1000 → (caps, {"text": metadata}), publishing nothing."""
        b = self.backend
        resp = await client.get(f"{(b.get('url') or wiro.URL).rstrip('/')}/v1/models",
                                params={"limit": "1000"}, headers=self.ctx.auth_headers(b),
                                timeout=_NANOGPT_DISCOVERY_TIMEOUT)
        resp.raise_for_status()
        payload = await asyncio.to_thread(resp.json)
        models = filter_models(extract_models(payload, b), b)
        metadata = extract_model_metadata(payload)
        caps = Capabilities(models=models, pricing=extract_pricing(payload),  # null = unknown
                            context=extract_context(payload))
        return caps, {"text": {mid: metadata.get(mid, {}) for mid in models}}

    async def discover(self, client: httpx.AsyncClient) -> Capabilities:
        raise NotImplementedError("wiro discovery belongs to the composite account")


_WIRO_MEM = "wiro-mem://"          # a text output handed to the base run as a download


class WiroMediaAdapter(CloudTaskAdapter):
    """The api.wiro.ai task side: Tool/List catalog → Run → Task/Detail → outputs.

    A submit that wiro REFUSED provably created nothing (code 96/97) keeps failover
    semantics; anything after a sent submit whose answer is uncertain is final and
    never re-POSTed (G3/W7). Poll errors are about the free service, retried until
    max_wait; only task_postprocess_end/task_cancel are terminal (W8).
    """

    mod = wiro
    type = mod.KIND

    def __init__(self, backend: dict, ctx: AdapterContext):
        super().__init__(backend, ctx)
        self.model_catalogs: dict[str, dict[str, dict]] = {}
        self._live_task_ids: dict[str, str] = {}       # gateway job id → wiro task id
        self._fetched: dict[str, bytes] = {}            # text outputs handed to the base run

    async def _download(self, client, url: str) -> bytes:
        if url.startswith(_WIRO_MEM):
            return self._fetched.pop(url[len(_WIRO_MEM):])
        return await CloudTaskAdapter._download(self, client, url)

    def _api(self, path: str) -> str:
        return (self.backend.get("media_url") or wiro.MEDIA_URL).rstrip("/") + path

    def _headers(self) -> dict:
        return wiro.signature_headers(self.backend.get("api_key"))

    def _redact(self, text: str) -> str:
        return wiro.redact(text, self.backend.get("api_key"))

    def _msg(self, response) -> str:
        return self._redact(response.text)[:300]

    def adopt_state(self, old: BackendAdapter) -> None:
        super().adopt_state(old)
        if (isinstance(old, WiroMediaAdapter)
                and old.backend.get("url") == self.backend.get("url")
                and old.backend.get("api_key") == self.backend.get("api_key")
                and old.backend.get("media_url") == self.backend.get("media_url")):
            self.model_catalogs = copy.deepcopy(old.model_catalogs)

    async def discover(self, client: httpx.AsyncClient) -> Capabilities:
        # Only the registered composite publishes a complete catalog snapshot.
        raise NotImplementedError("wiro discovery belongs to the composite account")

    async def _fetch_snapshot(self, client: httpx.AsyncClient) -> tuple[Capabilities, dict]:
        """Every Tool/List page → (caps, catalogs), publishing nothing. Tool/List is
        PUBLIC: no account headers on it, and a refused page (result:false or an
        unexpected envelope) fails the whole refresh — a partial catalog must never
        validate a paid submit."""
        rows, start, limit = [], 0, 100
        for _page in range(200):            # a server that ignores `start` must not loop forever
            raw = await asyncio.to_thread(
                lambda: json.dumps({"start": str(start), "limit": str(limit),
                                    "hideworkflows": True}).encode())
            response = await client.post(self._api("/Tool/List"), content=raw,
                headers={"Content-Type": "application/json"},
                timeout=_NANOGPT_DISCOVERY_TIMEOUT)
            response.raise_for_status()
            payload = await asyncio.to_thread(response.json)
            if not isinstance(payload, dict) or payload.get("result") is not True:
                raise RuntimeError("wiro Tool/List refused the catalog request")
            page = payload.get("tool")
            if not isinstance(page, list):
                raise RuntimeError("wiro Tool/List returned no tool list")
            rows.extend(page)
            try:
                total = int(payload.get("total"))
            except (TypeError, ValueError):
                total = None
            # `total` decides when the catalog is complete — a server that caps `limit`
            # below ours returns short pages that are NOT the end.
            if not page or (total is not None and len(rows) >= total) or (
                    total is None and len(page) < limit):
                break
            start += len(page)
        else:
            raise RuntimeError("wiro Tool/List did not finish paging")
        catalogs = await asyncio.to_thread(self._parse_catalog, rows)
        return Capabilities(models=set().union(*(set(c) for c in catalogs.values())),
                            pricing={}, context={}), catalogs

    def _parse_catalog(self, rows) -> dict:
        catalogs: dict[str, dict[str, dict]] = {endpoint: {} for endpoint in wiro.ENDPOINTS}
        for row in rows:
            if not isinstance(row, dict):
                raise RuntimeError("wiro Tool/List returned an invalid tool entry")
            entry = wiro.tool_metadata(row)
            if entry is None:                    # realtime / llm / chat / uncategorized
                continue
            model, endpoint, metadata = entry
            catalogs[endpoint][model] = metadata
        for endpoint in wiro.ENDPOINTS:
            kept = filter_models(set(catalogs[endpoint]), self.backend)
            catalogs[endpoint] = {mid: catalogs[endpoint][mid] for mid in kept}
        return catalogs

    async def _run(self, client, req: NormalizedRequest, cand: dict, opts: dict,
                   poll_interval: float, max_wait: float) -> RunResult:
        endpoint = wiro.endpoint_of(cand)
        model = cand.get("model") or req.real_model
        # The run body is built from the model's own parameter list (catalog snapshot);
        # without it every client value would read as unknown.
        meta = self.model_catalogs.get(endpoint, {}).get(model)
        if meta is None:
            raise wiro.INPUT_ERROR(f"wiro model is unavailable for {endpoint}")
        cand = {**cand, "model_metadata": meta}
        body, parts = await asyncio.to_thread(
            wiro.build_request, cand, {**(req.inputs or {}), **(req.params or {})},
            req.upload_images or {}, req.upload_files or {})
        url = self._api(f"/Run/{model}")
        started = time.monotonic()
        # The submit POST carries the inputs and gets its own size-scaled budget; a
        # connect/pool failure never reached the vendor and may fail over (G3).
        size = len(json.dumps(body)) + sum(len(data) for _, _, data in (parts or []))
        timeout = httpx.Timeout(max(120.0, size / (1024 * 1024) * 4), connect=30.0,
                                write=max(60.0, size / (1024 * 1024) * 4), pool=30.0)
        if parts:
            data_fields = {key: (json.dumps(value) if not isinstance(value, str) else value)
                           for key, value in body.items()}
            for fid, filename, data in parts:
                if filename is None:                       # fileinput's empty {id}Url field
                    data_fields[fid] = ""
            file_fields = [(fid, (filename, data, _mime_and_kind(filename)[0]))
                           for fid, filename, data in parts if filename is not None]
            posting = client.post(url, headers=self._headers(), data=data_fields,
                                  files=file_fields, timeout=timeout)
        else:
            raw = await asyncio.to_thread(lambda: json.dumps(body).encode())
            posting = client.post(url, content=raw,
                headers={**self._headers(), "Content-Type": "application/json"}, timeout=timeout)
        try:
            response = await posting
        except (httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout):
            raise                        # nothing was sent: failover is safe
        except (httpx.HTTPError, ConnectionError, TimeoutError) as error:
            # Sent, answer lost: wiro may have created (and will bill) the task —
            # never re-POST it (W7), and the trace says why (create_unconfirmed).
            req.cloud_trace.update(backend=self.name, cloud=wiro.KIND, endpoint=endpoint,
                create_unconfirmed=True, request=wiro.request_summary(body, parts))
            raise RuntimeError("wiro submit outcome is uncertain; generation will not be retried"
                               ) from error
        if response.status_code in (401, 403):
            raise RuntimeError(f"wiro authentication failed ({response.status_code}): "
                               f"{self._msg(response)}")
        if response.status_code == 429:
            retry_after = response.headers.get("retry-after")
            error = CloudBusy(f"wiro rate limited: {self._msg(response)}", vendor=self.vendor)
            error.retry_after = retry_after
            raise error
        if response.status_code >= 500:
            raise RuntimeError(f"wiro run HTTP {response.status_code}: {self._msg(response)}")
        payload = await asyncio.to_thread(response.json) if response.content else {}
        created = wiro.run_created(payload)
        if created is None:
            code = wiro.error_code(payload)
            message = self._redact(wiro.error_message(payload))
            if code == 96:
                raise CloudTaskRetryable(f"wiro concurrency limit: {message}", vendor=self.vendor)
            if code == 97:
                raise CloudNoCredits(f"wiro: {message}", vendor=self.vendor)
            if code in (98, 99):
                raise RuntimeError(f"wiro authentication failed (code {code}): {message}")
            # 0/1 and anything else: the vendor's verdict on the INPUT or the model —
            # nothing was created, but it fails the same way on every candidate.
            raise RuntimeError(f"wiro refused the task (code {code}): {message}")
        task_id, token = created
        req.cloud_trace.update(backend=self.name, cloud=wiro.KIND, endpoint=endpoint,
            cloud_task_id=task_id, request=wiro.request_summary(body, parts))
        req.cloud_trace.setdefault("tasks", []).append({"role": endpoint, "task_id": task_id})
        if req.job_id:
            self._live_task_ids[req.job_id] = task_id
            self.ctx.note_job_meta(req.job_id, copy.deepcopy(req.cloud_trace))
        # Polled by the numeric task id: the socket access token never lands in an error
        # text, a log line or a job row.
        state = await self._poll(client, endpoint, task_id, [], opts, poll_interval,
                                 max_wait - (time.monotonic() - started))
        texts = getattr(state, "texts", None) or []
        if texts:                                    # a transcript arrives as text, not a file
            token = uuid.uuid4().hex
            self._fetched[token] = "\n\n".join(texts).encode()
            state.downloads = list(state.downloads) + [("transcript.txt", _WIRO_MEM + token)]
        extra = {}
        if state.credits is not None:            # wiro's totalcost is USD, not credits
            extra["cost_usd"], state.credits = state.credits, None
        return RunResult(task_id, endpoint, body, state, extra)

    async def _task_request(self, client, endpoint: str, task_id: str):
        raw = await asyncio.to_thread(lambda: json.dumps({"taskid": str(task_id)}).encode())
        return await client.post(self._api("/Task/Detail"), content=raw,
            headers={**self._headers(), "Content-Type": "application/json"})

    def _task_body(self, r) -> dict:
        try:
            task = wiro.task_of_detail(json.loads(self._redact(r.text) or "{}"))
        except (wiro.WiroInput, ValueError) as error:
            raise _TaskVerdict(str(error)) from error
        return task

    async def cancel(self, job_id: str = "") -> None:
        """Best-effort vendor stop for the fallback path: Kill covers queued AND
        running tasks, and cancelled tasks are not billed (G4). The vendor's task id
        sits in the live in-memory trace of the job (persisted via note_job_meta);
        without it there is nothing to aim at. Never claims the vendor stopped."""
        task_id = self._live_task_ids.get(job_id)
        if not job_id or not task_id:
            return
        try:
            async with httpx.AsyncClient(timeout=_CLOUD_HTTP_TIMEOUT) as client:
                raw = json.dumps({"taskid": str(task_id)}).encode()
                await client.post(self._api("/Task/Kill"), content=raw,
                                  headers={**self._headers(), "Content-Type": "application/json"})
        except Exception as error:
            logger.warning(f"[{self.name}] wiro Task/Kill failed: {self._redact(str(error))}")

    def _classify_create(self, r) -> Optional[str]:
        return None                 # the run answer is classified inside _run (W7)

    def _task_id_of(self, js: dict) -> str:
        return ""

    async def generate(self, req: NormalizedRequest) -> GenOutput:
        try:
            return await super().generate(req)
        except asyncio.CancelledError:
            # The gateway job was cancelled while the wiro task runs: Kill it (cancelled
            # tasks are not billed). Shielded and bounded — the cancellation still wins;
            # the job meta says a stop was REQUESTED, never that wiro stopped (G4).
            if req.job_id and req.job_id in self._live_task_ids:
                req.cloud_trace["stop_requested"] = True
                self.ctx.note_job_meta(req.job_id, copy.deepcopy(req.cloud_trace))
                try:
                    await asyncio.wait_for(asyncio.shield(self.cancel(req.job_id)), 15.0)
                except BaseException:
                    pass
            raise
        finally:
            self._live_task_ids.pop(req.job_id, None)


class WiroAdapter(BackendAdapter):
    """One wiro account: the llm.wiro.ai chat catalog and the api.wiro.ai task
    catalogs share one identity, in-flight pool and discovery snapshot (G2)."""

    type = wiro.KIND
    serves_generation = True
    cloud = True
    bills = True

    def discovery_interval_default(self) -> Optional[float]:
        return CLOUD_CATALOG_INTERVAL_S

    def __init__(self, backend: dict, ctx: AdapterContext):
        super().__init__(backend, ctx)
        self._text = WiroTextAdapter(backend, ctx)
        self._media = WiroMediaAdapter(backend, ctx)
        self.model_catalogs: dict[str, dict[str, dict]] = {}
        self.display_media_catalogs: dict[str, dict[str, dict]] = {}

    def _publish_catalogs(self, catalogs: dict) -> None:
        self.model_catalogs = catalogs
        if catalogs:
            self.display_media_catalogs = {kind: catalogs[kind]
                                           for kind in wiro.ENDPOINTS if kind in catalogs}
        self._text.model_catalogs = {"text": catalogs["text"]} if "text" in catalogs else {}
        self._media.model_catalogs = {kind: catalogs[kind]
                                      for kind in wiro.ENDPOINTS if kind in catalogs}

    async def discover(self, client: httpx.AsyncClient) -> Capabilities:
        # NanoGPT rule: while a refresh is pending the last COMPLETE snapshot stays
        # published; a FAILED refresh clears callable catalogs, so nothing the vendor
        # did not just confirm validates a paid submit after an error.
        try:
            results = await asyncio.gather(self._text._fetch_snapshot(client),
                                          self._media._fetch_snapshot(client),
                                          return_exceptions=True)
            for result in results:
                if isinstance(result, BaseException):
                    raise result
            (text, text_catalogs), (media, media_catalogs) = results
            catalogs = {**text_catalogs, **media_catalogs}
        except BaseException:
            self._publish_catalogs({})
            raise
        self._publish_catalogs(catalogs)
        return Capabilities(models=text.models | media.models, pricing=text.pricing,
                            context=text.context)

    def adopt_state(self, old: BackendAdapter) -> None:
        if (not isinstance(old, WiroAdapter)
                or old.backend.get("url") != self.backend.get("url")
                or old.backend.get("api_key") != self.backend.get("api_key")
                or old.backend.get("media_url") != self.backend.get("media_url")):
            return
        self._media.adopt_state(old._media)
        self._text.adopt_state(old._text)       # the learned cache_control verdict
        for source, display_only in ((old.model_catalogs, False),
                                     (old.display_media_catalogs, True)):
            catalogs = copy.deepcopy(source)
            for kind, metadata in catalogs.items():
                kept = filter_models(set(metadata), self.backend)
                catalogs[kind] = {mid: metadata[mid] for mid in kept}
            if display_only:
                self.display_media_catalogs = catalogs
            else:
                self._publish_catalogs(catalogs)

    def adopt_discovery(self, old: BackendAdapter) -> None:
        self.adopt_state(old)

    async def dispatch(self, req: NormalizedRequest):
        return await _composite_chat_dispatch(self, req, "wiro")

    async def generate(self, req: NormalizedRequest) -> GenOutput:
        cand = {"model": req.real_model, wiro.KIND: req.cloud or {}}
        endpoint = wiro.endpoint_of(cand)
        if req.real_model not in self.model_catalogs.get(endpoint, {}):
            raise wiro.INPUT_ERROR(f"wiro model is unavailable for {endpoint}")
        return await self._media.generate(req)

    async def cancel(self, job_id: str = "") -> None:
        await self._media.cancel(job_id)


# ── LU Labs composite text / media account ───────────────────────────────────

_LULABS_MEM = "lulabs-mem://"      # an already-fetched result handed to the base run


class LuLabsTextAdapter(OpenAIAdapter):
    """LU's OpenAI-compatible chat. LU STREAMS BY DEFAULT: a body without `stream`
    would come back as SSE while the gateway reads JSON — so the flag is always sent.
    Chat prices are credits, not USD: no token pricing is published (unknown, not 0)."""

    type = lulabs.KIND
    bills = True
    serves_generation = False

    async def _fetch_snapshot(self, client: httpx.AsyncClient) -> tuple[Capabilities, dict]:
        b = self.backend
        resp = await client.get(f"{(b.get('url') or lulabs.URL).rstrip('/')}/v1/models",
                                headers=self.ctx.auth_headers(b), timeout=_NANOGPT_DISCOVERY_TIMEOUT)
        resp.raise_for_status()
        payload = await asyncio.to_thread(resp.json)
        models = filter_models(extract_models(payload, b), b)
        metadata = extract_model_metadata(payload)
        caps = Capabilities(models=models, pricing={}, context=extract_context(payload))
        return caps, {"text": {mid: metadata.get(mid, {}) for mid in models}}

    async def discover(self, client: httpx.AsyncClient) -> Capabilities:
        raise NotImplementedError("LU Labs discovery belongs to the composite account")

    async def dispatch(self, req: NormalizedRequest):
        if (req.path.startswith("/v1/chat/completions") and isinstance(req.body, dict)
                and "stream" not in req.body):
            req = replace(req, body={**req.body, "stream": False})
        return await super().dispatch(req)


class LuLabsMediaAdapter(CloudTaskAdapter):
    """LU's create API: upload inputs → free quote → ONE booked job (capped at the quote,
    idempotent by client_request_id) → poll → /content. The one sanctioned re-POST of a
    paid submit in this repo: the SAME body with the SAME client_request_id, because LU
    answers it with the job already booked instead of a second one."""

    mod = lulabs
    type = mod.KIND

    def __init__(self, backend: dict, ctx: AdapterContext):
        super().__init__(backend, ctx)
        self.model_catalogs: dict[str, dict[str, dict]] = {}
        self._live_jobs: dict[str, str] = {}          # gateway job id → LU job id
        self._fetched: dict[str, bytes] = {}          # in-memory results (see _run)

    def _api(self, path: str) -> str:
        return (self.backend.get("url") or lulabs.URL).rstrip("/") + "/v1" + path

    def _redact(self, text: str) -> str:
        key = (self.backend.get("api_key") or "").strip()
        return text.replace(key, "[redacted]") if key and isinstance(text, str) else text

    def _msg(self, response) -> str:
        return self._redact(response.text)[:300]

    def adopt_state(self, old: BackendAdapter) -> None:
        super().adopt_state(old)
        if (isinstance(old, LuLabsMediaAdapter)
                and old.backend.get("url") == self.backend.get("url")
                and old.backend.get("api_key") == self.backend.get("api_key")):
            self.model_catalogs = copy.deepcopy(old.model_catalogs)

    async def discover(self, client: httpx.AsyncClient) -> Capabilities:
        raise NotImplementedError("LU Labs discovery belongs to the composite account")

    async def _fetch_snapshot(self, client: httpx.AsyncClient) -> tuple[Capabilities, dict]:
        resp = await client.get(self._api("/models"), params={"type": "create"},
                                headers=self._headers(), timeout=_NANOGPT_DISCOVERY_TIMEOUT)
        resp.raise_for_status()
        payload = await asyncio.to_thread(resp.json)
        catalogs = await asyncio.to_thread(lulabs.parse_create_catalog, payload)
        for endpoint in lulabs.ENDPOINTS:
            kept = filter_models(set(catalogs[endpoint]), self.backend)
            catalogs[endpoint] = {mid: catalogs[endpoint][mid] for mid in kept}
        return Capabilities(models=set().union(*(set(c) for c in catalogs.values())),
                            pricing={}, context={}), catalogs

    @staticmethod
    def _payload(response):
        try:
            return response.json()
        except ValueError:
            return {}

    def _refusal(self, response, what: str):
        """A non-2xx answer that provably booked nothing → the gateway's error class."""
        payload = self._payload(response)
        code = lulabs.error_code(payload)
        text = self._redact(lulabs.error_text(payload) or response.text[:300])
        status = response.status_code
        if status == 402 or code in ("credits_exhausted", "video_budget_exhausted"):
            return CloudNoCredits(f"LU Labs {what}: {text}", vendor=self.vendor)
        if status == 429:
            error = CloudBusy(f"LU Labs {what} rate limited: {text}", vendor=self.vendor)
            error.retry_after = response.headers.get("retry-after")
            return error
        if status == 503:
            return CloudTaskRetryable(f"LU Labs {what} unavailable ({code or status}): {text}",
                                      vendor=self.vendor)
        if status in (401, 403):
            return RuntimeError(f"LU Labs {what} refused ({status} {code}): {text}")
        return RuntimeError(f"LU Labs {what} HTTP {status} {code}: {text}")

    async def _upload(self, client, slot: str, filename: str, data: bytes) -> str:
        role, _param = lulabs.SLOT_ROLES[slot]
        mime = _mime_and_kind(filename)[0]
        resp = await client.post(self._api("/files"), headers=self._headers(),
                                 data={"role": role}, files={"file": (filename, data, mime)},
                                 timeout=httpx.Timeout(connect=30.0, pool=30.0,
                                                       read=max(120.0, len(data) / 2 ** 20 * 4),
                                                       write=max(60.0, len(data) / 2 ** 20 * 4)))
        if not 200 <= resp.status_code < 300:
            raise self._refusal(resp, f"upload of {slot}")
        path = (self._payload(resp) or {}).get("path")
        if not isinstance(path, str) or not path.strip():
            raise RuntimeError(f"LU Labs upload of {slot} returned no path")
        return path

    async def _run(self, client, req: NormalizedRequest, cand: dict, opts: dict,
                   poll_interval: float, max_wait: float) -> RunResult:
        endpoint = lulabs.endpoint_of(cand)
        model = cand.get("model") or req.real_model
        meta = self.model_catalogs.get(endpoint, {}).get(model)
        if meta is None:
            raise lulabs.INPUT_ERROR(f"LU Labs model is unavailable for {endpoint}")
        cand = {**cand, "model_metadata": meta}
        values = {**(req.inputs or {}), **(req.params or {})}
        images, files = req.upload_images or {}, req.upload_files or {}
        params = await asyncio.to_thread(lulabs.validate_request, cand, values,
                                         images.keys(), files.keys())
        started = time.monotonic()
        # Uploads and the quote book nothing: a connect failure there may fail over.
        paths = {}
        for slot, data in images.items():
            paths[lulabs.SLOT_ROLES[slot][1]] = await self._upload(client, slot, f"{slot}.png"
                                                                   if not lulabs.sniff(data) else
                                                                   f"{slot}.{lulabs.sniff(data)[0]}", data)
        for slot, (filename, data) in files.items():
            paths[lulabs.SLOT_ROLES[slot][1]] = await self._upload(client, slot, filename or slot, data)
        crid = str(uuid.uuid4())
        quote_body = lulabs.build_job(cand, params, values.get("prompt"), paths, crid)
        raw = await asyncio.to_thread(lambda: json.dumps(quote_body).encode())
        headers = {**self._headers(), "Content-Type": "application/json"}
        resp = await client.post(self._api("/jobs/quote"), content=raw, headers=headers)
        if not 200 <= resp.status_code < 300:
            raise self._refusal(resp, "quote")
        quoted = lulabs.quote_credits(self._payload(resp))
        if quoted is None:
            # Nothing booked yet; booking without the cap is what the quote prevents.
            raise RuntimeError(f"LU Labs quote is unreadable ({self._msg(resp)}); job not booked")
        body = lulabs.build_job(cand, params, values.get("prompt"), paths, crid, quoted)
        raw = await asyncio.to_thread(lambda: json.dumps(body).encode())
        summary = lulabs.request_summary(body)
        job_id, sent = "", False
        for attempt in range(lulabs.SUBMIT_ATTEMPTS):
            last = attempt == lulabs.SUBMIT_ATTEMPTS - 1
            try:
                resp = await client.post(self._api("/jobs"), content=raw, headers=headers,
                                         timeout=httpx.Timeout(connect=30.0, read=120.0,
                                                               write=60.0, pool=30.0))
            except (httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout):
                if not sent:
                    raise                     # nothing ever reached LU: failover is safe
                error = None                  # an earlier attempt may have booked: same id again
            except (httpx.HTTPError, ConnectionError, TimeoutError) as e:
                sent, error = True, e
            else:
                sent = True
                if 200 <= resp.status_code < 300:
                    job_id = lulabs.job_id_of(self._payload(resp))
                    if not job_id:
                        req.cloud_trace.update(backend=self.name, cloud=lulabs.KIND,
                            endpoint=endpoint, create_unconfirmed=True, request=summary)
                        raise RuntimeError("LU Labs accepted the job but returned no id")
                    break
                code = lulabs.error_code(self._payload(resp))
                if attempt == 0 and (
                        (resp.status_code < 500 and resp.status_code != 429)
                        or code in ("rate_limited", "credits_exhausted", "video_budget_exhausted",
                                    "media_not_live", "model_unavailable")):
                    # The first answer and LU's OWN refusal (a 4xx, or a 429/503 that names
                    # its LU code): nothing was booked. A bare 429/5xx may come from a proxy
                    # after LU booked — that is re-sent with the same id below.
                    raise self._refusal(resp, "job")
                if resp.status_code < 500:
                    req.cloud_trace.update(backend=self.name, cloud=lulabs.KIND,
                        endpoint=endpoint, create_unconfirmed=True, request=summary)
                    raise RuntimeError(f"LU Labs job re-submit answered {resp.status_code} "
                                       f"after an uncertain first attempt: {self._msg(resp)}")
                error = RuntimeError(f"LU Labs job HTTP {resp.status_code}: {self._msg(resp)}")
            req.cloud_trace.update(backend=self.name, cloud=lulabs.KIND, endpoint=endpoint,
                                   create_unconfirmed=True, request=summary)
            if last:
                raise RuntimeError("LU Labs submit outcome is uncertain after "
                                   f"{lulabs.SUBMIT_ATTEMPTS} attempts with one "
                                   f"client_request_id ({crid}); not re-created") from error
            await asyncio.sleep(min(2.0 * (attempt + 1), 5.0) if poll_interval else 0)
        req.cloud_trace.pop("create_unconfirmed", None)
        self._note_task(req, job_id, endpoint, body)
        req.cloud_trace["client_request_id"] = crid
        if req.job_id:
            self._live_jobs[req.job_id] = job_id
            self.ctx.note_job_meta(req.job_id, copy.deepcopy(req.cloud_trace))
        state = await self._poll(client, endpoint, job_id, [], opts, poll_interval,
                                 max_wait - (time.monotonic() - started))
        # /content is the documented delivery (a fresh signed link); result URLs in the
        # job JSON are only the fallback. Fetched HERE — the file's type is known only from
        # its bytes — and handed to the base run as an in-memory download, so a concurrent
        # job on this adapter can never pick up another job's file.
        data, found, last_error = b"", None, None
        for url in [self._api(f"/jobs/{job_id}/content")] + [u for _, u in state.downloads]:
            try:
                data = await self._fetch_result(client, url)
            except (httpx.HTTPError, ConnectionError, TimeoutError, RuntimeError) as e:
                last_error = e
                continue
            found = lulabs.sniff(data) if data else None
            if found:
                break
            last_error = RuntimeError("not a recognised media file")
        if not found:
            # Billed and done: never a failover-class error (it would book the job twice).
            raise CloudArtifactLost(f"LU Labs result download failed after the paid job "
                                    f"{job_id}: {self._redact(str(last_error))}", vendor=self.vendor)
        token = uuid.uuid4().hex
        self._fetched[token] = data
        state.downloads = [(f"result.{found[0]}", _LULABS_MEM + token)]
        extra = {"quoted_credits": quoted} if quoted is not None else {}
        return RunResult(job_id, endpoint, body, state, extra)

    async def _task_request(self, client, endpoint: str, task_id: str):
        return await client.get(self._api(f"/jobs/{task_id}"), headers=self._headers())

    def _task_body(self, r) -> dict:
        # The job's error text ends up on the job row: never with the key in it.
        try:
            return json.loads(self._redact(r.text) or "{}")
        except ValueError as e:                  # a garbled 200 is counted like a 4xx
            raise _TaskVerdict("LU Labs job status is not JSON") from e

    async def _download(self, client, url: str) -> bytes:
        if url.startswith(_LULABS_MEM):
            return self._fetched.pop(url[len(_LULABS_MEM):])
        return await CloudTaskAdapter._download(self, client, url)

    async def _fetch_result(self, client, url: str) -> bytes:
        """`/jobs/{id}/content` is authenticated and REDIRECTS to the file: fetch it with
        the key and without following, then the target WITHOUT the key (a CDN must never
        see it). A result URL from the job JSON is a plain credential-free download."""
        if not url.startswith(self._api("/jobs/")):
            return await CloudTaskAdapter._download(self, client, url)
        resp = await client.get(url, headers=self._headers(), follow_redirects=False,
                                timeout=_CLOUD_DOWNLOAD_TIMEOUT)
        if resp.is_redirect and resp.headers.get("location"):
            return await CloudTaskAdapter._download(self, client, urljoin(url, resp.headers["location"]))
        if resp.status_code == 200:
            return resp.content
        raise RuntimeError(f"LU Labs result download failed ({resp.status_code})")

    async def generate(self, req: NormalizedRequest) -> GenOutput:
        try:
            return await super().generate(req)
        except asyncio.CancelledError:
            job_id = self._live_jobs.get(req.job_id or "")
            if job_id:
                req.cloud_trace["stop_requested"] = True
                self.ctx.note_job_meta(req.job_id, copy.deepcopy(req.cloud_trace))
                try:
                    await asyncio.wait_for(asyncio.shield(self.cancel(req.job_id)), 15.0)
                except BaseException:
                    pass
            raise
        finally:
            self._live_jobs.pop(req.job_id or "", None)

    async def cancel(self, job_id: str = "") -> None:
        """Best-effort: LU cancels (and refunds) only a still-QUEUED job; a running one
        answers 409 and finishes. Never claims the vendor stopped."""
        lu_job = self._live_jobs.get(job_id)
        if not job_id or not lu_job:
            return
        try:
            async with httpx.AsyncClient(timeout=_CLOUD_HTTP_TIMEOUT) as client:
                await client.post(self._api(f"/jobs/{lu_job}/cancel"), headers=self._headers())
        except Exception as error:
            logger.warning(f"[{self.name}] LU Labs cancel failed: {self._redact(str(error))}")

    def _classify_create(self, r) -> Optional[str]:
        return None

    def _task_id_of(self, js: dict) -> str:
        return ""


class LuLabsAdapter(BackendAdapter):
    """One LU account: chat and the create catalog share one identity, one in-flight
    pool and one discovery snapshot (NanoGPT/Venice composite rules)."""

    type = lulabs.KIND
    serves_generation = True
    cloud = True
    bills = True

    def discovery_interval_default(self) -> Optional[float]:
        return CLOUD_CATALOG_INTERVAL_S

    def __init__(self, backend: dict, ctx: AdapterContext):
        super().__init__(backend, ctx)
        self._text = LuLabsTextAdapter(backend, ctx)
        self._media = LuLabsMediaAdapter(backend, ctx)
        self.model_catalogs: dict[str, dict[str, dict]] = {}
        self.display_media_catalogs: dict[str, dict[str, dict]] = {}

    def _publish_catalogs(self, catalogs: dict) -> None:
        self.model_catalogs = catalogs
        if catalogs:
            self.display_media_catalogs = {kind: catalogs[kind]
                                           for kind in lulabs.ENDPOINTS if kind in catalogs}
        self._text.model_catalogs = {"text": catalogs["text"]} if "text" in catalogs else {}
        self._media.model_catalogs = {kind: catalogs[kind]
                                      for kind in lulabs.ENDPOINTS if kind in catalogs}

    async def discover(self, client: httpx.AsyncClient) -> Capabilities:
        try:
            results = await asyncio.gather(self._text._fetch_snapshot(client),
                                          self._media._fetch_snapshot(client),
                                          return_exceptions=True)
            for result in results:
                if isinstance(result, BaseException):
                    raise result
            (text, text_catalogs), (media, media_catalogs) = results
            catalogs = {**text_catalogs, **media_catalogs}
        except BaseException:
            self._publish_catalogs({})
            raise
        self._publish_catalogs(catalogs)
        return Capabilities(models=text.models | media.models, pricing=text.pricing,
                            context=text.context)

    def adopt_state(self, old: BackendAdapter) -> None:
        if (not isinstance(old, LuLabsAdapter)
                or old.backend.get("url") != self.backend.get("url")
                or old.backend.get("api_key") != self.backend.get("api_key")):
            return
        self._media.adopt_state(old._media)
        self._text.adopt_state(old._text)       # the learned cache_control verdict
        for source, display_only in ((old.model_catalogs, False),
                                     (old.display_media_catalogs, True)):
            catalogs = copy.deepcopy(source)
            for kind, metadata in catalogs.items():
                kept = filter_models(set(metadata), self.backend)
                catalogs[kind] = {mid: metadata[mid] for mid in kept}
            if display_only:
                self.display_media_catalogs = catalogs
            else:
                self._publish_catalogs(catalogs)

    def adopt_discovery(self, old: BackendAdapter) -> None:
        self.adopt_state(old)

    async def dispatch(self, req: NormalizedRequest):
        return await _composite_chat_dispatch(self, req, "LU Labs")

    async def generate(self, req: NormalizedRequest) -> GenOutput:
        cand = {"model": req.real_model, lulabs.KIND: req.cloud or {}}
        endpoint = lulabs.endpoint_of(cand)
        if req.real_model not in self.model_catalogs.get(endpoint, {}):
            raise lulabs.INPUT_ERROR(f"LU Labs model is unavailable for {endpoint}")
        return await self._media.generate(req)

    async def cancel(self, job_id: str = "") -> None:
        await self._media.cancel(job_id)


# ── Meshy.ai (cloud image → 3D) ───────────────────────────────────────────────

_MESHY_API = "/openapi/v1"


class MeshyAdapter(CloudTaskAdapter):
    """Meshy.ai: POST /openapi/v1/<endpoint>, poll GET …/<endpoint>/{id}, download the
    model urls. Everything vendor-neutral is CloudTaskAdapter's — this class only says
    where the URLs are and how Meshy spells its answers."""

    mod = meshy
    type = mod.KIND

    def _api(self, path: str) -> str:
        return f"{self.backend['url'].rstrip('/')}{_MESHY_API}{path}"

    async def discover(self, client: httpx.AsyncClient) -> Capabilities:
        r = await client.get(self._api("/balance"), headers=self._headers(),
                             timeout=_CLOUD_DISCOVERY_TIMEOUT)
        r.raise_for_status()                       # 401 → auth kind in main._classify_error
        bal = int((r.json() or {}).get("balance") or 0)
        self.credits, self.credits_at = bal, time.time()
        if bal <= 0:
            raise CloudNoCredits("no credits left on the Meshy account", vendor=self.vendor)
        return Capabilities(models=set(meshy.AI_MODELS), pricing={}, loras=set())

    async def _run(self, client, req: NormalizedRequest, cand: dict, opts: dict,
                   poll_interval: float, max_wait: float) -> RunResult:
        """One task, one delivery: Meshy answers every requested format off the same
        task, so there is nothing to chase after the poll."""
        endpoint = meshy.endpoint_of(cand)
        # In a thread: a rigging body base64-encodes the whole mesh (P10). MeshyInput → final.
        body = await asyncio.to_thread(meshy.build_request, cand, _gen_values(req),
                                       req.upload_images or {}, req.upload_files or {})
        task_id = await self._create(client, self._api(f"/{endpoint}"), body, endpoint, req)
        req.cloud_trace["meshy_task_id"] = task_id      # the name existing rows/views read
        state = await self._poll(client, endpoint, task_id, opts["target_formats"], opts,
                                 poll_interval, max_wait)
        # `meshy_task_id`, not the neutral key: existing job rows and the job view read
        # it by that name.
        return RunResult(task_id, endpoint, body, state, {"meshy_task_id": task_id})

    async def _task_request(self, client, endpoint: str, task_id: str):
        return await client.get(self._api(f"/{endpoint}/{task_id}"), headers=self._headers())

    def _classify_create(self, r) -> Optional[str]:
        if r.status_code == 402:
            return "nocredits"
        if r.status_code == 429:                   # NoMoreConcurrentTasks / RateLimitExceeded
            return "busy"
        if r.status_code >= 500:
            return "server"
        # Meshy ACCEPTS a task with 202 (measured 2026-09-02 on prod: the first live job
        # died as "rejected (202)" while Meshy had created and billed it) — any 2xx that
        # carries a task id is a success, not just 200.
        return None if 200 <= r.status_code < 300 else "rejected"

    def _task_id_of(self, js: dict) -> str:
        return str(js.get("result") or "")


# ── Tripo3D (cloud image → 3D, and its rigger) ────────────────────────────────


class TripoAdapter(CloudTaskAdapter):
    """Tripo3D V3: every input is uploaded to `/v3/files` FIRST (the API takes no inline
    bytes — no data URI, no base64), then one task per endpoint under
    `/v3/generation|animations|models`, all polled at `/v3/tasks/{id}`.

    Where Meshy answers one job with one task, a Tripo job is SEVERAL: a rig runs
    rig-check → rig → one convert per extra format → one retarget per clip. They share
    the backend's `max_wait` (each poll gets the REMAINDER), their ids are recorded under
    `meta.tasks` so the job view can name every billed task, and their credits are summed."""

    mod = tripo
    type = mod.KIND

    # The endpoints an ALIAS can be configured on → the path that creates their task. The
    # follow-up tasks (rig-check, convert, retarget) are created by _run itself.
    _CREATE_PATH = {"image-to-model": "/generation/image-to-model",
                    "multiview-to-model": "/generation/multiview-to-model",
                    tripo.RIG_ENDPOINT: "/animations/rig"}

    def _api(self, path: str) -> str:
        return f"{self.backend['url'].rstrip('/')}{tripo.API}{path}"

    async def discover(self, client: httpx.AsyncClient) -> Capabilities:
        r = await client.get(self._api("/account/balance"), headers=self._headers(),
                             timeout=_CLOUD_DISCOVERY_TIMEOUT)
        r.raise_for_status()                       # 401 → auth kind in main._classify_error
        js = r.json() or {}
        if js.get("code", 0) != 0:                 # a 200 that carries a refusal
            raise RuntimeError(f"{self.vendor} balance: {js.get('message') or js.get('code')}")
        bal = _to_float((js.get("data") or {}).get("balance"))
        self.credits, self.credits_at = bal, time.time()
        if bal <= 0:
            raise CloudNoCredits("no credits left on the Tripo account", vendor=self.vendor)
        return Capabilities(models=set(tripo.AI_MODELS), pricing={}, loras=set())

    # ── the response envelope ────────────────────────────────────────────────
    def _msg(self, r) -> str:
        """Tripo's error body is `{code, message, suggestion}` — the suggestion is half
        the answer ("Check whether the API Key is correct"), so it travels with it."""
        try:
            js = r.json() or {}
            m = str(js.get("message") or "")
            s = str(js.get("suggestion") or "")
            return (m + (f" — {s}" if s else "")) or r.text[:200]
        except Exception:
            return r.text[:200]

    @staticmethod
    def _code_of(r):
        try:
            return (r.json() or {}).get("code")
        except Exception:
            return None

    def _classify_create(self, r) -> Optional[str]:
        code = self._code_of(r)
        if r.status_code == 403 and code == 2010:  # Tripo has no 402: 403 + 2010 = broke
            return "nocredits"
        if r.status_code == 429:                   # 1007 request rate / 2000 concurrency
            return "busy"
        if r.status_code >= 500:
            return "server"
        # A non-zero `code` is a refusal even under HTTP 200 — the envelope is the truth.
        if not 200 <= r.status_code < 300 or code not in (None, 0):
            return "rejected"
        return None

    def _task_id_of(self, js: dict) -> str:
        return str((js.get("data") or {}).get("task_id") or "")

    async def _task_request(self, client, endpoint: str, task_id: str):
        # ONE poll url for every task kind — the endpoint is not part of it.
        return await client.get(self._api(f"/tasks/{task_id}"), headers=self._headers())

    def _task_body(self, r) -> dict:
        js = r.json() or {}
        if js.get("code", 0) != 0:
            # HTTP 200 with a non-zero code says the task cannot be READ (gone, wrong
            # key): a verdict, which _poll counts like a 4xx (three in a row = final).
            raise _TaskVerdict(str(js.get("message") or f"code {js.get('code')}"))
        return js.get("data") or {}

    # ── uploads ──────────────────────────────────────────────────────────────
    async def _upload(self, client, name: str, data: bytes) -> str:
        """One `POST /v3/files` → file token. Every image and every mesh goes this way.

        A transport error or a 5xx is re-raised as ConnectionError so the job FAILS OVER
        to the next candidate: httpx's own transport exceptions are not ConnectionErrors,
        and the message names the step — an upload failure and a create failure send you
        looking in different places. A 4xx (or a non-zero envelope code) is Tripo's
        verdict on the FILE and is final."""
        try:
            r = await client.post(self._api("/files"),
                                  files={"file": (name, data, _mime_and_kind(name)[0])},
                                  headers=self._headers(),
                                  timeout=_upload_timeout_for(len(data)))
        except httpx.HTTPError as e:
            raise ConnectionError(f"{self.vendor} upload of {name} failed: "
                                  f"{type(e).__name__}: {e}")
        if r.status_code >= 500:
            raise ConnectionError(f"{self.vendor} upload of {name} failed "
                                  f"({r.status_code}): {self._msg(r)}")
        if not 200 <= r.status_code < 300 or self._code_of(r) not in (None, 0):
            raise RuntimeError(f"{self.vendor} refused upload {name}: {self._msg(r)}")
        token = str(((r.json() or {}).get("data") or {}).get("file_token") or "")
        if not token:
            raise RuntimeError(f"{self.vendor} returned no file_token for {name}")
        return token

    def _collect_inputs(self, req: NormalizedRequest, endpoint: str,
                        cand: dict, values: dict) -> tuple[dict, dict]:
        """({slot: (filename, bytes)}, {file field: (filename, bytes)}) for the endpoint —
        and every reason to refuse the request, checked BEFORE the first upload.

        The pure module refuses the same requests when it builds the body, but by then the
        files are already in the Tripo account: an upload for a request that can never run
        is litter nobody cleans up. So the slot count, the format sniff and the client's
        rig type (a 150 MB mesh pushed for a rig the alias's model cannot do) happen
        here — the rig-type RULE itself stays in the pure module, which build_request
        reads too."""
        got = req.upload_images or {}
        images = {s: got[s] for s in tripo.SLOTS[endpoint] if got.get(s)}
        if endpoint == "multiview-to-model" and ("input_image_front" not in images
                                                 or len(images) < 2):
            raise tripo.TripoInput("Tripo multiview needs `input_image_front` plus at "
                                   "least one more view")
        if endpoint == "image-to-model" and "input_image" not in images:
            raise tripo.TripoInput("`images.input_image` is required")
        named = {s: (f"{s}.{tripo.image_ext(b)}", b) for s, b in images.items()}
        files = {}
        for fname in tripo.FILES[endpoint]:
            f = (req.upload_files or {}).get(fname)
            data = f[1] if isinstance(f, tuple) else f
            if not data:
                raise tripo.TripoInput(f"`files.{fname}` is required")
            files[fname] = (f"{fname}.{tripo.mesh_ext(data)}", data)
        if endpoint == tripo.RIG_ENDPOINT:
            tripo.check_rig_type(cand, values)
        return named, files

    # ── the run ──────────────────────────────────────────────────────────────
    async def _run(self, client, req: NormalizedRequest, cand: dict, opts: dict,
                   poll_interval: float, max_wait: float) -> RunResult:
        endpoint = tripo.endpoint_of(cand)
        deadline = time.monotonic() + max_wait
        tasks: list = []
        credits = 0.0

        def left() -> float:
            """`max_wait` caps the WHOLE job, not one task: every follow-up poll gets
            what is left of the budget (the backend form says so)."""
            return max(0.0, deadline - time.monotonic())

        def took(role: str, tid: str, st) -> None:
            nonlocal credits
            tasks.append({"role": role, "task_id": tid, "credits": st.credits})
            credits += _to_float(st.credits)

        # 1. inputs → file tokens (validated first, see _collect_inputs)
        values = _gen_values(req)
        images, files = self._collect_inputs(req, endpoint, cand, values)
        tokens = {s: await self._upload(client, n, b) for s, (n, b) in images.items()}
        ftokens = {f: await self._upload(client, n, b) for f, (n, b) in files.items()}
        body = tripo.build_request(cand, values, tokens, ftokens)
        # The format the primary task delivers ITSELF leads the list: generation is always
        # GLB, a rig its `out_format`. parse_task names that download after formats[0], so
        # an alias asking for obj alone would otherwise ship a GLB called `model.obj`;
        # every OTHER requested format is a convert task below.
        native = opts["target_formats"][0] if endpoint == tripo.RIG_ENDPOINT else tripo.NATIVE_FORMAT
        formats = [native] + [f for f in opts["target_formats"] if f != native]
        extra: dict = {}
        # 2. the free rig-check: a verdict about the MESH, before the rig's 25 credits
        if endpoint == tripo.RIG_ENDPOINT and opts.get("rig_check"):
            cid = await self._create(client, self._api("/animations/rig-check"),
                                     tripo.build_rig_check(body["input"]),
                                     tripo.RIG_CHECK_ENDPOINT, req,
                                     role=tripo.RIG_CHECK_ENDPOINT)
            cst = await self._poll(client, tripo.RIG_CHECK_ENDPOINT, cid, formats, opts,
                                   poll_interval, left())
            took(tripo.RIG_CHECK_ENDPOINT, cid, cst)
            if not cst.riggable:
                raise RuntimeError(f"{self.vendor} rig-check: mesh is not riggable "
                                   f"(detected rig_type={cst.rig_type or '?'})")
            if cst.rig_type and cst.rig_type != body.get("rig_type"):
                # Tripo rigs what the REQUEST asked for; the check only reports what it saw.
                # A mismatch is a silently wrong skeleton (a quadruped rigged as a biped),
                # so it is named here — meta.rig_type records the DETECTED type.
                logger.warning(f"[{self.name}] tripo rig-check for {req.alias}: mesh looks "
                               f"like {cst.rig_type}, but the request rigs as "
                               f"{body.get('rig_type')}")
            extra["rig_type"] = cst.rig_type or body.get("rig_type")
        # 3. the primary task
        task_id = await self._create(client, self._api(self._CREATE_PATH[endpoint]), body,
                                     endpoint, req)
        state = await self._poll(client, endpoint, task_id, formats, opts, poll_interval, left())
        took(endpoint, task_id, state)
        stem = "rigged" if endpoint == tripo.RIG_ENDPOINT else "model"
        # 4. extra formats — each its own paid convert task. A failed one FAILS the job:
        #    a requested delivery must never silently shrink (same rule as Meshy's
        #    missing url), and the caller asked for that format on purpose.
        #    From HERE on the job is FINAL, whatever goes wrong: the primary task is done
        #    and billed (30 credits for a generation), and every failover-class error —
        #    CloudBusy from a 429 (converts run in Tripo's separate model-processing pool,
        #    so a rate limit there is routine), ConnectionError from a 5xx, TimeoutError
        #    from the job's max_wait running out, and the RAW httpx errors a create's POST
        #    can raise (ConnectError/WriteTimeout/ReadError are subclasses of NEITHER, and
        #    main._GEN_FAILOVER_ERRORS lists them literally) — would otherwise make
        #    _run_job re-run the WHOLE image-to-model task on the next Tripo candidate,
        #    paying for it again.
        #    The message names the format AND the paid task id, so the operator can fetch
        #    the finished mesh from Tripo's dashboard instead of buying it twice.
        for fmt in formats[1:]:
            cbody = tripo.build_convert(task_id, fmt, endpoint == tripo.RIG_ENDPOINT)
            try:
                cid = await self._create(client, self._api("/models/convert"), cbody,
                                         f"convert:{fmt}", req, role=f"convert:{fmt}")
                cst = await self._poll(client, "convert", cid, [fmt], opts, poll_interval, left())
            except (httpx.HTTPError, ConnectionError, TimeoutError, RuntimeError) as e:
                raise RuntimeError(f"{self.vendor} convert to {fmt} failed after the paid "
                                   f"task {task_id}: {e}") from e
            took(f"convert:{fmt}", cid, cst)
            state.downloads.append((f"{stem}.{fmt}", cst.downloads[0][1]))
        # 5. animation clips (rig only) — a courtesy, like Meshy's: a clip that fails is
        #    skipped with a warning, never the rigged mesh the job is actually about.
        if endpoint == tripo.RIG_ENDPOINT:
            extra["rig_spec"] = body.get("spec")
            extra.setdefault("rig_type", body.get("rig_type"))
            for preset in opts.get("animations") or []:
                rbody = tripo.build_retarget(task_id, preset, native)
                try:
                    cid = await self._create(client, self._api("/animations/retarget"),
                                             rbody, f"clip:{preset}", req,
                                             role=f"clip:{preset}")
                    cst = await self._poll(client, "retarget", cid, [native], opts,
                                           poll_interval, left())
                except (httpx.HTTPError, RuntimeError, ConnectionError, TimeoutError) as e:
                    # Every class, create and poll alike — a 429 on the create is a
                    # ConnectionError-derived CloudBusy, and a raw httpx transport error is
                    # neither a ConnectionError nor a TimeoutError but IS in
                    # main._GEN_FAILOVER_ERRORS. The job's max_wait running out, the clip
                    # pool being busy or the connection dropping must not throw away the
                    # rigged mesh, which is finished, paid for and in hand — and must not
                    # fail the job into a failover that would rig and bill it a second time.
                    logger.warning(f"[{self.name}] tripo clip {preset} skipped: {e}")
                    continue
                took(f"clip:{preset}", cid, cst)
                state.downloads.append((f"{tripo.clip_name(preset)}.{native}",
                                        cst.downloads[0][1]))
        state.credits = credits
        extra["tasks"] = tasks
        return RunResult(task_id, endpoint, body, state, extra)


# ── RunPod Serverless: ComfyUI on a RunPod endpoint (spec 2026-10-02) ────────────

RUNPOD_REST = "https://rest.runpod.io/v1"
_RP_URL_RE = re.compile(r"^https://api\.runpod\.ai/v2/([A-Za-z0-9]+)/?$")
_RP_INPUT_MAX = 9 * 1024 * 1024          # /run takes 10 MB; leave room for the envelope
_RP_TERMINAL = ("COMPLETED", "FAILED", "CANCELLED", "TIMED_OUT")
_RP_VENDOR = "RunPod"
# = ops/runpod/handler.py NAME_RE — the worker refuses every other input name
_RP_INPUT_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,200}$")


def _rp_json(r) -> Optional[dict]:
    """A RunPod answer's JSON object, or None when the body is no JSON or not an object
    (a proxy's HTML page under 200) — the caller treats that like a transient fault."""
    try:
        d = r.json()
    except Exception:
        return None
    return d if isinstance(d, dict) else None


def runpod_endpoint_id(url: str) -> Optional[str]:
    m = _RP_URL_RE.match((url or "").strip())
    return m.group(1) if m else None


def _rp_check_url(url: str) -> None:
    """The RunPod API key travels as a bearer header: it may only ever go to
    api.runpod.ai. A url the endpoint rule does not accept (a config typo, a hand-edited
    store row — the console refuses those) is refused before any request is made."""
    if not runpod_endpoint_id(url):
        raise RuntimeError("url must be https://api.runpod.ai/v2/<endpoint id> — "
                           "nothing sent (the API key goes to api.runpod.ai only)")


class RunpodIO(GenIO):
    """Inputs go INTO the /run payload (base64) instead of onto a box; the placeholder
    is baked into the worker image; node types come from the probe snapshot."""

    def __init__(self, adapter: "RunpodAdapter"):
        self.a = adapter
        self.inputs: list = []

    async def put_image(self, name: str, data: bytes) -> str:
        self.inputs.append({"name": name, "b64": base64.b64encode(data).decode()})
        return name

    async def put_file(self, name: str, data: bytes) -> str:
        return await self.put_image(name, data)

    def name_refusal(self, name: str, param: str) -> Optional[str]:
        # The worker writes only names its NAME_RE accepts (ops/runpod/handler.py);
        # upload_slot_name keeps any `isalnum` character — unicode letters included — so
        # such a param would only fail inside the worker, after /run was billed.
        if _RP_INPUT_NAME_RE.match(name) and ".." not in name:
            return None
        return (f"parameter '{param}' cannot be sent to RunPod: its input file name "
                f"'{name[:80]}' holds characters the worker refuses (A-Z a-z 0-9 . _ - only)")

    async def placeholder(self) -> str:
        return _PLACEHOLDER_NAME

    def input_ref(self, stored: str) -> str:
        return f"/comfyui/input/{stored}"

    async def node_types(self, wf: dict, ids: list) -> dict:
        return self.a._node_types

    async def field_specs(self, classes: set) -> dict:
        return self.a._field_specs


class RunpodAdapter(ComfyUIAdapter):
    """A ComfyUI workflow run on a RunPod Serverless endpoint. The build is ComfyUI's
    (`_build_prompt`, same GenIO seam), so a local and a RunPod candidate of one alias run
    the same workflow; what differs is HOW it runs: /run → /status → /cancel, and the
    delivery reads the worker's manifest instead of /view.

    Billing rules (main._billed_cloud_task reads the trace this class writes):
      - /run refused (connect error, 5xx, 429): nothing exists → normal failover.
      - /run answer lost: `create_unconfirmed` → FINAL; the orphan ends by its own ttl.
      - job known, then poll grace / max_wait / queue cap: /cancel first; only a confirmed
        cancel or a terminal status sets `runpod_settled`, and only a settled job may be
        re-run elsewhere. Otherwise the row says the job may still be running.
    """

    type = "runpod"
    bills = True

    def __init__(self, backend: dict, ctx: AdapterContext):
        super().__init__(backend, ctx)
        self._rp_jobs: dict = {}          # gateway job id → (endpoint url, RunPod job id): cancel target
        self.health: dict = {}
        self.endpoint_info: dict = {}
        self.probe_state: dict = {"state": "none"}
        self.object_info_full: Optional[dict] = None   # admin's editor reads class specs here
        self.models_index: dict = {}
        self._models: set = set()
        self._loras: set = set()
        self._snap_loaded = False
        self._probe_prev: dict = {"state": "none"}    # probe_state before the probe in flight

    def _headers(self) -> dict:
        key = (self.backend.get("api_key") or "").strip()
        if not key:
            try:
                key = str(self.ctx.runpod_account_key() or "").strip()
            except Exception:
                key = ""
        return {"Authorization": f"Bearer {key}"} if key else {}

    async def run_op(self, payload: dict, max_wait: float, on_id: Callable[[str], None]) -> dict:
        """One non-generation job (`op: fetch|link|info`) — the volume sync's. The id goes
        to `on_id` before the first poll: a restart must find a job that may still write."""
        b = self.backend
        url = b["url"].rstrip("/")
        _rp_check_url(url)
        req = NormalizedRequest(alias="(volume sync)")
        raw = json.dumps({"input": payload,
                          "policy": {"executionTimeout": int(max_wait * 1000),
                                     "ttl": int((max_wait + float(b.get("queue_max_s", 300))) * 1000)}}
                         ).encode()
        async with _pooled_client(self.ctx) as c:
            rp_id = await self._submit(c, url, raw, req)
            try:
                on_id(rp_id)
            except BaseException:
                await self._cancel_rp(c, url, rp_id)
                raise
            return await self._poll_rp(c, url, rp_id, req, float(b.get("poll_interval", 2.0)), max_wait)

    async def job_status(self, rp_id: str) -> Optional[dict]:
        """One status read for restart recovery; a missing job no longer holds a writer."""
        url = self.backend["url"].rstrip("/")
        _rp_check_url(url)
        async with _pooled_client(self.ctx) as c:
            r = await c.get(f"{url}/status/{rp_id}", headers=self._headers(), timeout=10.0)
        if r.status_code == 404:
            return None
        r.raise_for_status()
        return _rp_json(r)

    def _new_io(self, req: NormalizedRequest) -> GenIO:
        return RunpodIO(self)

    _SNAP_FIELDS = ("object_info_full", "models_index", "_models", "_loras", "_node_types", "_field_specs")

    async def field_specs_for(self, classes: set) -> dict:
        return self._field_specs

    def _settled_probe(self) -> dict:
        """probe_state without a probe in flight: a "running" state belongs to the instance
        whose probe() runs — copied, it would never end (main.runpod_probe refuses every
        new probe while it says running, and the Backends tab stays live for good)."""
        ps = self.probe_state
        return dict(self._probe_prev if ps.get("state") == "running" else ps)

    def _same_endpoint(self, old: BackendAdapter) -> bool:
        return isinstance(old, RunpodAdapter) and old.backend.get("url") == self.backend.get("url")

    def adopt_state(self, old: BackendAdapter) -> None:
        super().adopt_state(old)                  # → adopt_discovery: the snapshot, same URL
        if isinstance(old, RunpodAdapter):
            self._rp_jobs = old._rp_jobs          # running jobs keep their cancel target

    def adopt_discovery(self, old: BackendAdapter) -> None:
        """What a discovery of `old` saw — /health, the endpoint record and the probe
        snapshot it loaded from the store — while the URL is unchanged. The snapshot only
        while this instance has none of its own yet (a probe finished here is newer).
        Deliberately NOT ComfyUI's: its watchdog fields do not apply, and its unconditional
        `_node_types` copy would overwrite a snapshot probed on this instance."""
        if not self._same_endpoint(old):
            return
        self.health, self.endpoint_info = old.health, old.endpoint_info
        if not self._snap_loaded and self.probe_state.get("state") != "running":
            for k in self._SNAP_FIELDS:
                setattr(self, k, getattr(old, k))
            self._snap_loaded = old._snap_loaded
            self.probe_state = old._settled_probe()

    def adopt_probe(self, old: "RunpodAdapter") -> None:
        """A probe that ran to its end on `old` after this instance replaced it (main's
        runpod_probe hands it over): its result is the newest — unless a probe runs here."""
        if not self._same_endpoint(old) or self.probe_state.get("state") == "running":
            return
        for k in self._SNAP_FIELDS:
            setattr(self, k, getattr(old, k))
        self._snap_loaded = old._snap_loaded
        self.probe_state = old._settled_probe()

    def _apply_snapshot(self, rec: dict) -> None:
        """Parse a probe record (CPU work — call via asyncio.to_thread)."""
        raw = gzip.decompress(base64.b64decode(rec["object_info_gz"]))
        node_types, models, loras, field_specs = _parse_object_info(raw)
        self.object_info_full = json.loads(raw)
        self._node_types, self._models, self._loras = node_types, models, loras
        self._field_specs = field_specs
        self.models_index = rec.get("models") or {}
        self.probe_state = {"state": "ok", "at": rec.get("at"),
                            "worker_version": rec.get("worker_version")}

    async def discover(self, client: httpx.AsyncClient) -> Capabilities:
        """Never submits a job (that costs money): /health + the REST endpoint record,
        models/LoRAs/node types from the probe snapshot. workersMax 0 — RunPod's silent
        scale-down after 7 idle days — is DOWN with its cause."""
        url = self.backend["url"].rstrip("/")
        ep = runpod_endpoint_id(url)
        if not ep:
            raise RuntimeError("url must be https://api.runpod.ai/v2/<endpoint id>")
        h = self._headers()
        r = await client.get(f"{url}/health", headers=h, timeout=_COMFY_DISCOVERY_TIMEOUT)
        if r.status_code in (401, 403):
            raise RuntimeError("RunPod API key refused (/health)")
        if r.status_code == 404:
            raise RuntimeError(f"RunPod endpoint {ep} not found — check the endpoint id in the url")
        r.raise_for_status()
        self.health = r.json() or {}
        e = await client.get(f"{RUNPOD_REST}/endpoints/{ep}", headers=h,
                             timeout=_COMFY_DISCOVERY_TIMEOUT)
        if e.status_code in (401, 403):
            raise RuntimeError("RunPod API key refused (REST /endpoints)")
        if e.status_code == 404:
            raise RuntimeError(f"RunPod endpoint {ep} not found — check the endpoint id in the url")
        e.raise_for_status()
        info = e.json() or {}
        self.endpoint_info = {k: info.get(k) for k in ("workersMax", "workersMin", "gpuTypeIds",
                                                       "allowedCudaVersions", "idleTimeout")}
        if info.get("workersMax") == 0:
            raise RuntimeError("scaled to 0 by RunPod after 7 idle days — raise max workers "
                               "in the RunPod console")
        if not self._snap_loaded:
            # `_snap_loaded` only once the load attempt is OVER: set before the await, a
            # rebuild during it handed the replacement "loaded" with an empty snapshot.
            rec = await asyncio.to_thread(self.ctx.runpod_probe_load, self.name)
            # Records are stored per backend NAME: one probed on another endpoint (the url
            # was changed, or a deleted backend's name reused) describes another image.
            if rec and rec.get("endpoint") != ep:
                rec = None
            if rec and not self._snap_loaded:      # a probe may have finished meanwhile
                try:
                    await asyncio.to_thread(self._apply_snapshot, rec)
                except Exception as ex:
                    self.probe_state = {"state": "failed", "error": f"stored probe unreadable: {ex}"}
            self._snap_loaded = True
        return Capabilities(models=set(self._models), loras=set(self._loras), pricing={})

    async def probe(self) -> dict:
        """One `op: info` job: /object_info, the model index and the worker version —
        and the real-GPU smoke test of a new image. Costs one cold start."""
        b = self.backend
        url = b["url"].rstrip("/")
        prev = self._settled_probe()
        self._probe_prev = prev
        self.probe_state = {**prev, "state": "running", "started": int(time.time())}
        req = NormalizedRequest(alias="(probe)")
        try:
            _rp_check_url(url)
            max_wait = float(b.get("max_wait", 600))
            raw = json.dumps({"input": {"op": "info"},
                              "policy": {"executionTimeout": int(max_wait * 1000),
                                         "ttl": int((max_wait + float(b.get("queue_max_s", 300))) * 1000)}}
                             ).encode()
            async with _pooled_client(self.ctx) as c:
                rp_id = await self._submit(c, url, raw, req)
                st = await self._poll_rp(c, url, rp_id, req, float(b.get("poll_interval", 2.0)),
                                         max_wait)
            out = st.get("output") or {}
            if out.get("error") or not out.get("object_info_gz"):
                raise RuntimeError(str(out.get("error") or "worker returned no object_info"))
            rec = {"at": int(time.time()), "worker_version": out.get("worker_version"),
                   "endpoint": runpod_endpoint_id(url),
                   "object_info_gz": out["object_info_gz"], "models": out.get("models") or {}}
            await asyncio.to_thread(self._apply_snapshot, rec)
            self._snap_loaded = True
            await asyncio.to_thread(self.ctx.runpod_probe_save, self.name, rec)
        except Exception as e:
            self.probe_state = {**prev, "state": "failed", "at": int(time.time()),
                                "error": (str(e) or type(e).__name__)[:500]}
        return self.probe_state

    async def restart(self) -> str:
        raise RuntimeError("a RunPod endpoint has no service to restart")


    async def cancel(self, job_id: str = "") -> None:
        ent = self._rp_jobs.get(job_id) if job_id else None
        if ent:
            await self.cancel_runpod_id(ent[1], ent[0])

    async def cancel_runpod_id(self, rp_id: str, url: str = "") -> bool:
        try:
            u = (url or self.backend["url"]).rstrip("/")
            _rp_check_url(u)
            async with _pooled_client(self.ctx) as c:
                return await self._cancel_rp(c, u, rp_id)
        except Exception:
            return False

    async def _cancel_rp(self, client, url: str, rp_id: str) -> bool:
        """POST /cancel; True only once RunPod confirms the job is no longer running
        (CANCELLED, or a /status that is terminal) — the condition for a re-run."""
        return (await self._cancel_settle(client, url, rp_id))[0]

    async def _cancel_settle(self, client, url: str, rp_id: str) -> tuple:
        """(settled, completed status | None). /cancel, then — unless the cancel answer
        itself confirms a non-COMPLETED end — /status: a job that COMPLETED meanwhile is
        returned whole, because its work is done and paid; giving up on it would throw
        a finished result away (and the caller would raise an error about a success)."""
        try:
            r = await client.post(f"{url}/cancel/{rp_id}", headers=self._headers(), timeout=10.0)
            cs = _rp_json(r) if r.status_code == 200 else None
            if cs is not None and cs.get("status") in _RP_TERMINAL and cs.get("status") != "COMPLETED":
                return True, None
            s = await client.get(f"{url}/status/{rp_id}", headers=self._headers(), timeout=10.0)
            if s.status_code == 404:
                return True, None
            st = _rp_json(s) if s.status_code == 200 else None
            if st is None:
                return (cs is not None and cs.get("status") == "COMPLETED"), None
            if st.get("status") == "COMPLETED":
                return True, st
            return st.get("status") in _RP_TERMINAL, None
        except Exception:
            return False, None

    async def _submit(self, client, url: str, raw: bytes, req: NormalizedRequest) -> str:
        tr = req.cloud_trace
        tr.setdefault("backend", self.name)
        tr["runpod"] = True
        # A request may be reused across attempts: each attempt's trace must
        # describe only that attempt, or a settled earlier job hides a lost answer now.
        for k in ("runpod_job_id", "runpod_settled", "create_unconfirmed"):
            tr.pop(k, None)
        mb = len(raw) / (1024 * 1024)
        try:
            r = await client.post(
                f"{url}/run", content=raw,
                headers={**self._headers(), "Content-Type": "application/json"},
                timeout=httpx.Timeout(connect=10.0, read=60.0, write=max(60.0, mb * 4), pool=30.0))
        except (httpx.ReadTimeout, httpx.ReadError, httpx.RemoteProtocolError,
                asyncio.CancelledError):
            tr["create_unconfirmed"] = True       # sent whole, answer lost/abandoned — may exist
            raise
        if r.status_code == 429:
            raise CloudBusy("RunPod rate limit on /run (429)", vendor=_RP_VENDOR)
        if r.status_code >= 500:
            raise ConnectionError(f"RunPod /run {r.status_code}: {r.text[:200]}")
        if r.status_code in (401, 403):
            raise RuntimeError("RunPod refused the API key (/run)")
        if r.status_code >= 400:
            raise RuntimeError(f"RunPod rejected /run ({r.status_code}): {r.text[:300]}")
        try:
            rp_id = str((r.json() or {}).get("id") or "")
        except Exception:
            rp_id = ""
        if not rp_id:
            tr["create_unconfirmed"] = True       # a 2xx we cannot read — the job may exist
            raise RuntimeError("RunPod answered /run without a readable job id")
        tr["runpod_job_id"] = rp_id
        tr["runpod_settled"] = False
        if self.ctx.log_enabled():
            logger.info(f"→ [{self.name}] RunPod job {rp_id}")
        return rp_id

    def _progress(self, req: NormalizedRequest, st: dict) -> None:
        if not req.job_id:
            return
        if st.get("status") == "IN_QUEUE":
            self.ctx.note_progress(req.job_id, {"basis": "live", "backend": self.name,
                                                "phase": "queued at RunPod", "updated_ago_s": 0})
            return
        p = st.get("output")
        if isinstance(p, dict) and isinstance(p.get("step"), (int, float)) \
                and isinstance(p.get("steps"), (int, float)) and p["steps"] > 0:
            self.ctx.note_progress(req.job_id, {
                "basis": "live", "backend": self.name, "node": p.get("node") or None,
                "step": int(p["step"]), "steps": int(p["steps"]),
                "fraction": round(min(p["step"] / p["steps"], 1.0), 3), "updated_ago_s": 0})

    async def _poll_rp(self, client, url: str, rp_id: str, req: NormalizedRequest,
                       poll_interval: float, max_wait: float) -> dict:
        """Poll /status to a terminal state. Two clocks, like RunPod's own policy: the
        queue phase is bounded by `queue_max_s`, and `max_wait` counts EXECUTION only —
        from the first IN_PROGRESS, as `executionTimeout` does. Started at submit, a cold
        start's queue + boot ate the execution budget and the gateway gave up on a job
        RunPod would still have let finish. Both together never exceed the job's ttl."""
        b, tr = self.backend, req.cloud_trace
        grace = float(b.get("disconnect_grace", 30))
        queue_max = float(b.get("queue_max_s", 300))
        start = last_ok = time.monotonic()
        hard_end = start + queue_max + max_wait     # = the ttl the job was submitted with
        exec_start: Optional[float] = None
        bad4 = 0

        async def give_up(exc: BaseException) -> dict:
            settled, done = await self._cancel_settle(client, url, rp_id)
            if settled:
                tr["runpod_settled"] = True
            if done is not None:
                logger.info(f"RunPod job {rp_id} COMPLETED while being given up "
                            f"({type(exc).__name__}) — delivering it")
                return done
            raise exc

        def transient(what: str):
            if time.monotonic() - last_ok > grace:
                return give_up(ConnectionError(f"{what} for >{grace:.0f}s while job {rp_id} ran"))
            return None

        while True:
            now = time.monotonic()
            if (exec_start is not None and now - exec_start > max_wait) or now > hard_end:
                break
            await asyncio.sleep(poll_interval)
            try:
                r = await client.get(f"{url}/status/{rp_id}", headers=self._headers())
            except httpx.HTTPError as e:
                g = transient(f"RunPod unreachable ({type(e).__name__})")
                if g is not None:
                    return await g
                continue
            if r.status_code == 404:
                tr["runpod_settled"] = True
                raise RuntimeError(f"RunPod job {rp_id} expired at RunPod (ttl) — no result")
            if r.status_code == 429 or r.status_code >= 500:
                g = transient(f"RunPod /status answered {r.status_code}")
                if g is not None:
                    return await g
                continue
            if r.status_code >= 400:
                bad4 += 1
                if bad4 >= 3:
                    return await give_up(RuntimeError(
                        f"RunPod /status {r.status_code} three times for job {rp_id}"))
                continue
            st = _rp_json(r)
            if st is None:                         # a 200 we cannot read: the service, not the job
                g = transient("RunPod /status answered an unreadable 200")
                if g is not None:
                    return await g
                continue
            bad4, last_ok = 0, time.monotonic()
            s = st.get("status")
            if s == "COMPLETED":
                tr["runpod_settled"] = True
                return st
            if s == "FAILED":
                tr["runpod_settled"] = True
                raise RuntimeError(f"RunPod: {str(st.get('error') or 'job failed')[:4000]}")
            if s == "CANCELLED":
                tr["runpod_settled"] = True
                raise ComfyPromptInterrupted(f"RunPod job {rp_id} was cancelled at RunPod")
            if s == "TIMED_OUT":
                tr["runpod_settled"] = True
                if not st.get("executionTime"):
                    raise CloudBusy(f"RunPod job {rp_id} timed out before a worker took it",
                                    vendor=_RP_VENDOR)
                raise RuntimeError(f"RunPod job {rp_id} hit the endpoint's execution timeout")
            if s == "IN_PROGRESS" and exec_start is None:
                exec_start = time.monotonic()
            self._progress(req, st)
            if s == "IN_QUEUE" and exec_start is None and time.monotonic() - start > queue_max:
                return await give_up(CloudBusy(
                    f"RunPod job {rp_id} waited >{queue_max:.0f}s for a worker — cancelled",
                    vendor=_RP_VENDOR))
        settled, done = await self._cancel_settle(client, url, rp_id)
        if settled:
            tr["runpod_settled"] = True
        if done is not None:
            return done
        raise TimeoutError(f"RunPod job {rp_id} not finished after {max_wait:.0f}s of execution"
                           + ("" if settled else " — cancel unconfirmed, it may still be running"))

    def _sibling_exts(self, req: NormalizedRequest) -> list:
        exts = set()
        if req.output_ext:
            exts.add(str(req.output_ext).lower())
        globs = list(req.output_globs or [])
        for c in req.output_cases or []:
            globs += list((c or {}).get("globs") or [])
        for g in globs:
            if "." in g:
                exts.add(g.rsplit(".", 1)[-1].lower())
        return sorted(exts)

    async def _execute(self, req: NormalizedRequest, built: BuiltPrompt, client):
        b = self.backend
        url = b["url"].rstrip("/")
        _rp_check_url(url)                       # before a byte of the request is sent
        poll_interval = float(b.get("poll_interval", 2.0))
        max_wait = float(b.get("max_wait", 600))
        queue_max = float(b.get("queue_max_s", 300))
        payload = {"input": {"op": "prompt", "workflow": built.wf,
                             "inputs": list(getattr(built.io, "inputs", [])),
                             "deliver": {"sibling_exts": self._sibling_exts(req)},
                             "gw_job": req.job_id or ""},
                   "policy": {"executionTimeout": int(max_wait * 1000),
                              "ttl": int((max_wait + queue_max) * 1000)}}
        raw = await asyncio.to_thread(lambda: json.dumps(payload).encode())
        if len(raw) > _RP_INPUT_MAX:
            raise RuntimeError(f"inputs too large for RunPod /run ({len(raw) / 1048576:.1f} MB "
                               "> 9 MB) — milestone 1 has no bucket upload")
        rp_id = await self._submit(client, url, raw, req)
        try:
            if req.job_id:
                self._rp_jobs[req.job_id] = (url, rp_id)
                await asyncio.to_thread(self.ctx.note_job_meta, req.job_id,
                                        {"runpod_job_id": rp_id, "backend": self.name,
                                         "runpod_endpoint": runpod_endpoint_id(url)})
            st = await self._poll_rp(client, url, rp_id, req, poll_interval, max_wait)
        except asyncio.CancelledError:
            with contextlib.suppress(Exception):
                if await asyncio.wait_for(self._cancel_rp(client, url, rp_id), 10.0):
                    req.cloud_trace["runpod_settled"] = True
            raise
        finally:
            if req.job_id:
                self.ctx.note_progress(req.job_id, None)
                if self._rp_jobs.get(req.job_id) == (url, rp_id):
                    self._rp_jobs.pop(req.job_id, None)
        out = st.get("output") or {}
        if isinstance(out, dict) and out.get("error") and not isinstance(out.get("outputs"), dict):
            # the worker's own refusal (a ComfyUI node error, an oversized output) — the
            # text is the diagnosis; "no outputs" would hide it
            raise RuntimeError(f"RunPod job {rp_id}: {str(out['error'])[:4000]}")
        if not isinstance(out, dict) or not isinstance(out.get("outputs"), dict):
            raise RuntimeError(f"RunPod job {rp_id}: the worker returned no outputs")
        manifest = out.get("manifest") or {}

        async def fetch(params: dict):
            key = "/".join(p for p in (params.get("type") or "output",
                                       params.get("subfolder") or "",
                                       params.get("filename") or "") if p)
            ent = manifest.get(key)
            if not ent:
                return 404, b""
            data = base64.b64decode(ent.get("b64") or "")
            if len(data) != ent.get("size") or hashlib.sha256(data).hexdigest() != ent.get("sha256"):
                raise RuntimeError(f"RunPod job {rp_id}: '{key}' arrived damaged (size/sha256)")
            return 200, data

        exec_ms, cph = st.get("executionTime"), float(b.get("cost_per_hour") or 0)
        extra = {"runpod_job_id": rp_id, "delay_ms": st.get("delayTime"),
                 "execution_ms": exec_ms, "worker_version": out.get("worker_version")}
        if cph > 0 and isinstance(exec_ms, (int, float)):
            extra["cost_est_usd"] = round(exec_ms / 3_600_000 * cph, 4)
            extra["cost_basis"] = ("execution only — lower bound (boot, model load and "
                                   "idle timeout are billed too)")
        return out["outputs"], fetch, extra


# ── Registry ──────────────────────────────────────────────────────────────────

ADAPTERS: dict[str, type[BackendAdapter]] = {
    "openai": OpenAIAdapter,
    "nanogpt": NanoGPTAdapter,
    "venice": VeniceAdapter,
    "wiro": WiroAdapter,
    "lulabs": LuLabsAdapter,
    "anthropic": AnthropicAdapter,
    "comfyui": ComfyUIAdapter,
    "meshy": MeshyAdapter,
    "tripo": TripoAdapter,
    "arliai": ArliAIImageAdapter,
    "runpod": RunpodAdapter,
}

# Backend types that take POST /v1/generations work. Multi-protocol adapters may
# also dispatch text; their model_catalogs separates route purposes.
GEN_TYPES: frozenset = frozenset(t for t, cls in ADAPTERS.items() if cls.serves_generation)

# The cloud task backends among them (Meshy, Tripo) — a candidate's kind must match its
# backend's (see backend_kind). Derived from the classes for the same reason as above.
CLOUD_TYPES: frozenset = frozenset(t for t, cls in ADAPTERS.items() if getattr(cls, "cloud", False))

# Types whose every run costs money but which are not cloud TASK kinds (RunPod runs a
# ComfyUI workflow): main forces them `paid` like the cloud types.
BILLING_TYPES: frozenset = frozenset(t for t, cls in ADAPTERS.items() if getattr(cls, "bills", False))


def make_adapter(backend: dict, ctx: AdapterContext) -> BackendAdapter:
    """Instantiate the adapter for a backend, dispatched on its `type` field
    (default `openai` → unchanged behaviour for every existing backend)."""
    cls = ADAPTERS.get(backend.get("type", "openai"), OpenAIAdapter)
    return cls(backend, ctx)
