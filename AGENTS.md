# AGENTS.md

Guidance for AI coding agents (Claude Code, Gemini/Antigravity, Codex) when working in this repository.

Renamed from llm-gateway on 2026-09-08 (prod: /opt/ai-hub, unit ai-hub.service).

## What this is

An OpenAI-compatible reverse proxy that fans one endpoint out across many backends:
local LLM servers (llama.cpp / llama-swap / vLLM / Ollama), cloud APIs (Together.ai /
OpenAI / OpenRouter / Anthropic), ComfyUI image/video/3D servers and cloud 3D services
(Meshy, Tripo), and composite cloud accounts that serve chat AND paid media under one key
(wiro, LU Labs, NanoGPT, Venice). A backend is a host ROW (a box or an account) with one
facet per service on it. It adds per-backend discovery, one queued scheduler with failover,
virtual aliases, concurrency caps, multi-user auth + quotas, call parking, a
media-generation subsystem (workflow mapping, LoRAs, jobs), a normalized
reasoning toggle, **managed hosts** (GPU machines rented on demand from Thunder Compute,
with tunnels, service setup and a model sync) and a server-rendered `/ui` console.

## Where things are documented

- **`README.md`** — every config knob, endpoint and routing rule (operator view).
- **`docs/architecture.md`** — the detailed design reference: per module what it does,
  the rules it keeps and WHY (most name the measurement that found them), plus request
  flow, routing rules, auth, stats and what each test guards. **Grep it for the symbol
  before changing a mechanism**, and update it when a mechanism changes.
- **Test docstrings** (`tests/test_*.py`) — each says which silent failure it pins.
- `docs/superpowers/` — specs/plans, **local only** (gitignored; the repo is public —
  never stage them). Managed-host rulings `R-K*`/`R-W*`/`M*` cited in code live there.

## Run / develop

```bash
python3 -m venv venv && venv/bin/pip install -r requirements.txt
cp config.example.yaml config.yaml          # then edit api_key; backends: /ui → Backends
venv/bin/uvicorn main:app --host 0.0.0.0 --port 4000   # add --reload for dev
```

- `config.yaml` is gitignored and **hot-reloaded** on save (watchfiles; the watch is on
  the directory, so rename-replace saves and a symlinked config work). Read **only at
  startup**: `stats.enabled` and the stats/jobs/faults DB paths.
- Backends live in the store only (`store.db`, edited in `/ui` → Backends). A
  `backends:` section in `config.yaml` is imported ONCE per id (`type:name`,
  `store.import_config_backends`) and then ignored — later edits, and entries deleted in
  the console, are never re-read; each load warns while the section is still there.
- `requirements.txt` omits `watchfiles` and `websockets`; both ship with
  `uvicorn[standard]`. Keep it that way.
- **No linter, no build step, no blanket test suite** — only targeted stdlib `unittest`
  files for mechanisms that fail SILENTLY:
  `venv/bin/python -m unittest discover -s tests -t .`
  Everything else is verified by running the server and hitting endpoints with `curl`
  (README "Try it"), or `curl -H "Authorization: Bearer <admin key>" localhost:4000/health`
  for a routing snapshot (`?verbose=1` lists model ids; without an admin key a locked
  gateway answers only status + counts).
- Compile-gate before every deploy: `venv/bin/python -m py_compile *.py` — a broken file
  fails the restart silently.
- `/ui` changes: verify in a real browser (headless Chromium via CDP against a test
  instance), since most console failures are silent in the HTML.

## Deploy

`DEPLOY_HOST=root@host ./deploy.sh` (rsync — present on both ends — or tar over SSH,
remote venv install, systemd sync, restart). `ai-hub.service` runs as root inside a
root-compatible sandbox (NoNewPrivileges, PrivateTmp, ProtectSystem=full, kernel/cgroup
protections, AF_NETLINK kept for Scan network); ProtectHome / ProtectSystem=strict would
silently break voice shipping and DB writes — `test_service_unit.py` pins both halves.

`deploy.sh` has TWO exclude lists (`RSYNC_EXCLUDES`/`TAR_EXCLUDES`). Every runtime file
must be in both AND in `.gitignore`, or `rsync --delete` wipes it on prod: `config.yaml`,
`store.db` + `secret.key`, `stats.db*`, `jobs.db*`, `faults.db*`, `jobs/`, `calls/`,
`voiceref/`, `thunder.key*`, `thunder-known_hosts/`, `thunder-ctl/`,
`modelsrc.key*`, `modelsrc-known_hosts`, `power-keys/`, `power-known_hosts/`. Never commit any
of them. Gitignored sample workflows that live only on prod (a store alias may load one
by path) need the same exclude — `tests/test_deploy_excludes.py` pins that.

## Architecture map

Thirty-eight Python files at the top level (`ls *.py` is the count of record), tests in
`tests/`, scripts that run on OTHER boxes in `ops/` (`ops/runpod/` is the RunPod worker's Docker build context). `main.py` owns all app state as
module globals; **no other module imports `main`** — they get what they need through
injected callables (`AdapterContext`, `admin.bind(...)`, hostctl `Deps`) and stay
hot-reload-safe. Modules marked *pure* do no I/O and import neither `main` nor
`adapters`.

| Module | Role |
|---|---|
| `main.py` | Config load/hot reload, discovery loop, routing, every HTTP endpoint, auth/quotas, parking, generation orchestration, Responses bridge endpoints. `load_config` → `rebuild_backends` (flat backends from the store rows: derived urls, `host_rows`) / `rebuild_virtual_models` → `rebuild_route_index`; `refresh_backend` = discovery; `build_backend_adapters` keeps unchanged adapter instances (`adopt_state`). |
| `adapters.py` | Per-backend protocol seam: `OpenAIAdapter` (chat/completions/embeddings/TTS, stream normalizer, automatic `cache_control` passthrough), `AnthropicAdapter` (verbatim `/v1/messages` passthrough), `ComfyUIAdapter` (workflow mapping, bypass/prune, watchdog, ws progress, targeted stop), `CloudTaskAdapter` + `MeshyAdapter`/`TripoAdapter`, `RunpodAdapter` (ComfyUI workflows on RunPod Serverless, via the `GenIO` build seam), `CompositeAccount` (one account = an internal text side + media side, one bid/pool/snapshot) with thin subclasses `NanoGPTAdapter` / `VeniceAdapter` / `WiroAdapter` / `LuLabsAdapter`. |
| `wiro.py`, `lulabs.py`, `nanogpt.py`, `venice.py` | *Pure* media halves of the composite accounts (catalog rows → endpoints, native fields, request bodies, task/job states). |
| `meshy.py`, `tripo.py` | *Pure* halves of the cloud 3D vendors; same duck-typed module interface (`KIND`, `ENDPOINTS`, `OPTION_FIELDS`, `build_request`, `parse_task`, …). |
| `cloudtask.py` | *Pure* leaf for both: `TaskState`, the `opt__<key>` option-form reader/writer. |
| `s3vol.py` | S3 SigV4 client for RunPod volumes. |
| `rpvolume.py` | RunPod network volume: REST + `VolumeController` model sync. |
| `wyoming.py` | Wyoming listener for Home Assistant voice (frames, STT/TTS events); gets transcribe/synthesize as callables from `main.py`. |
| `scheduler.py` | *Pure* ordering: fastest free unpaid backend, freed-backend type affinity, overdue guard, exec-fault quarantine, VRAM-free decisions, host flag table. |
| `reasoning.py` | *Pure* `reasoning: off\|on\|auto` → per-(model, backend) mechanism. |
| `responses_bridge.py`, `anthropic_bridge.py`, `openai_image_bridge.py` | *Pure* protocol translation (Responses↔Chat, Messages↔Chat, OpenAI image shims). |
| `jobs.py` | Generation job store (SQLite + `jobs/<id>/` artifacts); terminal states are final. |
| `stats.py` | Optional call log (SQLite WAL + gzip body files), aggregates, month-cost quota. Data only — `admin` renders. |
| `faults.py` | Backend fault log (memory ring + `faults.db`), always on. |
| `store.py` | Writable SQLite store — the console's source of truth and the ONLY source of backends: `backends_v2` = one row per host/account (`HOST_FIELDS`: address, label, `max_concurrent`/`parallel_facets`/`discovery_interval_s`, GPU flags, `managed`) holding its facets (flat backend dicts, keys encrypted via `secret.key`); flat facade `list/get/upsert/delete_backend`, `derive_facet_url`, the legacy `backends` table dual-written as rollback copy. |
| `admin.py` | The `/ui` console (tabs, live morph, forms). Backends: one table of rows, the open row as tabs — General (the row), Managed host, Power, one per facet (each its own form posting only its field groups). |
| `previewanim.py` | Idle animation injected into a rigged GLB for the `/ui` inspection view only. |
| `netscan.py` | *Pure* LAN scan behind Backends → Scan network. |
| `power.py` | *Pure* half of backend power control (switch a device off/on safely via a host script over ssh): the fixed command contract, `parse_result`, state mapping, boot reconciliation, the `authorized_keys` line. |
| `thunder.py` / `hostapi.py` | Thunder Compute provider: *pure* half / HTTP half + the `PROVIDERS` registry. |
| `hostctl.py` | One lifecycle `Controller` per managed host: start/stop via snapshots, tunnel, services, model sync. |
| `services.py` | What runs a backend on a managed VM, by type (ComfyUI loop, generic command service). |
| `sshrun.py` | System-`ssh` argv builders, ControlMaster tunnel `Supervisor`, streams. |
| `modelsync.py` | *Pure*: which model files a ComfyUI alias needs, where they come from (LAN share, catalog URL, derived HF URL). |
| `mediaprice.py` | *Pure* media "from" price per candidate (NanoGPT/Venice catalog prices, Tripo/Meshy credits, RunPod $/h); feeds `/v1/models` `pricing.request` and the console. |
| `nodeprofile.py` | *Pure* per-node timing of a ComfyUI run: record (`meta.node_times`), profile (median per node), whole-workflow progress + ETA for the next run of the alias. |
| `maskedit.py` | *Pure* mask edits: the hub's mask contract (white = change), the per-model convention table (`MASK_CONVENTIONS`, each entry proven by a run) and the conversion `to_vendor`. |
| `mobile.py` | The phone view `/ui/m` of the Media Playground + Media Jobs (GET pages only; generates through `admin.generate` with `ret=m`), with its touch mask editor. |
| `loratags.py` | *Pure* half of LoRA trigger words (stored and delivered, never put into a prompt); metadata keyed on the share file's sha256, Civitai by hash. |

Requests: chat/completions/embeddings/speech, `/v1/systemone` and `/v1/messages` all funnel through
`_dispatch_or_park()` (resolve → ready/busy split → dispatch with failover → park FIFO
when all busy). Generation (`/v1/generations` + OpenAI image shims) runs as a job via
`get_gen_routes` → `_run_job`. Each job runs one alias. Details: `docs/architecture.md`.

## Invariants — the rules that break silently

Each of these once failed without an error; the full story is in `docs/architecture.md`.

**Routing & dispatch**
- Never mutate `backends` / `virtual_models` outside their rebuild functions — the
  precomputed route index goes stale.
- No `await` between `resolve_routes`/busy check and `_inflight_inc`, and the releasing
  `try` starts right after the inc (else caps overrun or slots leak).
- Failover on transport errors only; a `ReadTimeout` on a `paid`/`anthropic` backend is a
  504, never a failover (it would buy the answer twice). `PoolTimeout` is the gateway's
  own 503 — no failover, no fault row.
- A billed cloud task never fails over or self-retries (only `CloudTaskRetryable`);
  after the primary task is billed, follow-up failures are final `RuntimeError`s.
- A RunPod job that may still run is never re-run: only a `/cancel`-confirmed or terminal
  job (`runpod_settled`) may fail over (`docs/architecture.md`, RunPod Serverless).
- Sampling precedence is client > alias > backend; backend defaults and reasoning are
  derived per backend inside the adapter so a failover re-derives them.
- `<backend>/current` never loads a model.
- A decision model (`decision_models`) serves `POST /v1/systemone` only, and only decision
  models serve it (`serves_model`); its body goes out verbatim (no sampling/reasoning).

**Anthropic / protocols**
- An `anthropic` backend serves `/v1/messages` ONLY (licence boundary, `serves_path`)
  and is a verbatim passthrough: no `_StreamNormalizer`, `apply_reasoning` or
  `sampling_defaults` (they destroy cache breakpoints and thinking signatures).
- `_forward_headers` is a DENYLIST on purpose; `authorization` and `x-api-key` are
  gateway credentials and never forwarded. Response builders keep only their own
  headers, except upstream `retry-after`, which must be passed through everywhere.
- Serialize an outgoing body ONCE (`_encode`); big JSON/PIL/`/object_info` work runs in
  a worker thread, never on the event loop.

**Generation**
- Every uploaded input is named `gw_<job id>…` — never a shared name or fallback.
- Pinned `(node, field)` values and per-backend `bypass` beat any client param; client
  values that are lists, or paths in file fields, are refused unless trusted.
- Job terminal states are final (first terminal write wins); `prune_once` removes
  finished jobs only. Once a job row exists, the JOB owns the outcome, not the call log.
- ComfyUI stops are targeted (`_stop_prompt`) — never a bare `/interrupt`.

**Console (`/ui`)**
- Every action is a POST (`_POST_ACTIONS`); GET routes never write. Query values go
  through `_q`, never `_esc`.
- Live pages morph `<main>` and never insert `<script>`s: a live page must already
  contain every script any later state renders (hoist them / `window.gwLiveHooks`).
  List rows carry keys (`data-k`); JS is ES5 *syntax*.
- Values into JavaScript only via `data-*` attributes or `_js_json` — never
  `html.escape` into an inline handler.
- Refused saves answer 400 with the form re-rendered as typed; blank is the only
  "unset" for numbers; taken names are refused, never merged.
- A form switches panes by `display` only — a field not rendered is read as CLEARED.
- Secrets are never rendered back (backend keys, provider/HF tokens); provider tokens
  are not part of `store.get_settings()`.

**Backends (host rows + facets)** (`store.py` Backends v2, `admin.py` Backends console)
- A backend ROW is the host/account; it owns `max_concurrent` (cap on the SUM of in-flight
  over all its facets, draining/disabled ones included), `parallel_facets` (absent = on),
  the default `discovery_interval_s` and the GPU flags (absent = the default; stored only
  with a ComfyUI facet). `main` reads them into `host_rows` — never onto facet dicts.
- A facet keeps its routing id `type:name` across row renames and `move_facet`; membership
  is explicit (an existing facet stays in its row whatever its url/`host` says).
- A blank facet url is DERIVED from the row's address at runtime (`derive_facet_url`,
  filled on the fresh rebuild dicts only) and never written back to `backends_v2`; a Save
  stores a url equal to the derived one as "". The legacy table gets the derived url. A
  facet on a managed host keeps its tunnel url.
- A console Save writes only the field groups its form posted (`_posted_groups`; an
  absent field reads as CLEARED); an untouched Save changes nothing (no default written
  out, no secret cleared) — `test_backends_untouched_save.py`.
- Power control data stays ON its facet (keys and pins are keyed by its id); one power
  facet per row — a second is refused until the first is cleared.
- A composite cloud account (wiro, LU Labs, NanoGPT, Venice) is ONE facet: one id, one
  cap, one key. Never split it into a chat and a media facet (double cap/grants, can bill
  twice).
- `cache_control` passthrough on the Messages bridge is automatic: on for a public URL,
  off for a LAN one; an HTTP 400 on a body with kept breakpoints gets ONE retry without
  them, and only a success of that retry is learned (per adapter, memory only). The
  `prompt_cache` flag is ignored.

**Managed hosts** (billing money — read `docs/architecture.md` first)
- A mutating provider call only on an item found BY UUID in a fresh list; an instance
  is `off` only after two consecutive lists without it.
- Nothing secret in argv (world-readable); admin text goes over stdin, never into a
  command line; every ssh argv ends `-- <host>`.
- A backend's `enabled` belongs to the host it is on NOW (R-K2): a detach never disables.
- Tunnel forwards change via ControlMaster `-O forward|cancel`, never a respawn.
- A RunPod volume is created only after a fresh list (adopt a matching name/DC);
  growth or deletion requires its id in a fresh matching list. A fetch job or open
  multipart upload saved in `runpod_volume_state` is settled before any new writer
  (`docs/architecture.md`, RunPod volume sync).

**Backend power control** (`power.py`; real hardware — read `docs/architecture.md`)
- Only `safe_to_power_off == true` on a successful `off` shows "Safe to switch off now";
  only `power.COMMANDS` go over ssh (strict, pinned host key, per-backend key).
- A generation job admitted BEFORE the switch-off keeps the backend (`_gen_routes(…,
  admitted)`); the disable + `off` run only after in-flight AND those jobs are done
  (queue copied on the loop, in-flight read AFTER the thread hop). `_run_job` claims
  nothing `_power_dispatch_ok` refuses (failover tails included); a held-off backend is
  enabled only by "Switched on again" (`_power_holds`; ▶ and hostctl refused).
- A restart never re-runs a power action (`power.reconcile_boot` → `error`).

**Every new silently-failing mechanism gets a test** in `tests/` whose docstring says
what it guards, and a line in `docs/architecture.md`.

## Conventions

- Discovery handles two pricing schemas and two `/v1/models` shapes (`{"data":[…]}` vs
  bare list) defensively (`extract_models`/`extract_pricing`/`_is_chat_model`). Keep it.
- Keep `stats.py`/`jobs.py`/`store.py`/`reasoning.py`/`responses_bridge.py`
  dependency-free and hot-reload-safe (no config values cached at import time).
- Generation: workflow + mapping are shared across an alias's candidates; `fixed` pins
  and `bypass` are per backend. A cloud alias has an option block instead, and an alias
  is homogeneous in kind (`cand_kind == backend_kind`).
- The Responses bridge supports `stream` and `background`; not built: stream reconnect
  for a background response (poll only).
- Voice cloning: TTS backends read `voice` as a file on THEIR host, so the voice library
  ships references via scp to every `voice_ref_hosts` target.
- Single prod instance. Verify with compile + a route/render check; restart only when
  the user says the gateway is idle.
