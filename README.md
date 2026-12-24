# AI-Hub

*(formerly `llm-gateway` — renamed 2026-09-08; the old GitHub URL redirects.)*

An OpenAI-compatible reverse proxy that fans one endpoint out across many
backends — local LLM servers (llama.cpp / llama-swap / vLLM / Ollama …), cloud
APIs (together.ai, OpenAI, OpenRouter …), **and ComfyUI image-generation
servers**. Callers see a single OpenAI endpoint; the gateway handles discovery,
one queue with a unified scheduler, failover, virtual aliases, per-backend
concurrency, an optional multi-user layer, call parking, and a built-in
management console.

It sits between OpenAI-compatible clients (N8N, LibreChat, Open WebUI, LangChain
code, image clients like anima-verse, …) and a fleet of backends.

---

## Contents

- [Why](#why)
- [Quick start](#quick-start)
- [Configuration](#configuration) — backends, aliases, knobs
- [Authentication & multi-user](#authentication--multi-user) — keys, allow-lists, quotas
- [Routing](#routing) — the scheduler, prefixing, `local`, concurrency, parking
- [Call parking](#call-parking) — queue instead of `503` when busy
- [Reasoning control](#reasoning-control) — thinking on/off per request, per alias, per model×backend
- [Claude Code / Anthropic Messages](#claude-code--anthropic-messages) — `/v1/messages`, mixed Anthropic + open-weight
- [Media generation](#media-generation) — ComfyUI image/video/audio, RunPod Serverless ComfyUI + Meshy.ai and Tripo3D cloud meshes & rigging, aliases, mapping, chains, LoRA, jobs
- [Managed hosts](#managed-hosts-thunder-compute-runpod-later) — on-demand GPU machines (Thunder Compute) the gateway starts and stops; ComfyUI and OpenAI-compatible backends attach to them, with model sync
- [Backend power control](#backend-power-control) — drain, detach and switch a backend's device off safely (host script over ssh)
- [The `/ui` console](#the-ui-console)
- [Stats & routing dashboard](#stats--routing-dashboard)
- [Endpoint reference](#endpoint-reference)
- [Try it](#try-it)
- [Running & deploying](#running--deploying)

---

## Why

- **One endpoint for many backends.** Point your tools at one URL; add/remove
  backends without touching clients. Chat, embeddings, the Responses API, *and*
  image generation all go through the same gateway.
- **Auto-discovery.** Each backend's catalog is polled — `/v1/models` for LLMs,
  `/object_info` for ComfyUI (models + installed LoRAs). No manual registry.
- **One queue, one scheduling rule + failover.** Every request queues; the
  **fastest free unpaid** backend that can serve it takes it, a backend that
  frees up prefers the request type it just ran (no model reload), and nothing
  waits longer than `affinity_max_wait_s` for that preference.
- **Live progress for generation jobs.** ComfyUI's own step counter (`25/35`) is read
  off its websocket, so a running job shows `running 25/35` with a bar and an ETA
  computed from the seconds per step measured in that very run — not a guess from past
  jobs. Backends that do not report it simply fall back to the old estimate.
  Every finished ComfyUI run also records how long each node took; from the next run of
  the same alias on, bar and ETA cover the WHOLE workflow (`progress_basis: "profile"`)
  instead of the one sampler — decode, remesh and export included — and the job page
  shows a finished run's time per node.
- **A backend that burns jobs is taken out of rotation.** A generation backend can
  answer every health check and still fail every prompt (a broken driver update, a
  missing custom node). Such a job now moves on to the next backend instead of dying,
  and a backend that fails twice where another one succeeded is skipped for that alias
  for 15 minutes — shown as `quarantined` in `/health` and the Backends tab. If they
  all fail alike the request is the suspect, so nothing is quarantined.
- **Virtual aliases.** `fast`, `vision`, `translator` map to different real model
  IDs per backend.
- **Cloud-as-backend.** A per-backend `api_key` wires in any OpenAI-compatible
  provider as just another backend; mark it `paid: true` and it is used only
  when no unpaid backend is free.
- **Multi-user.** Optional per-user API keys with model/alias/backend allow-lists
  (which also filter what each key sees in `/v1/models`) and monthly cost quotas.
- **Call parking (default).** When every matching backend is busy, the call
  queues until one frees instead of returning `503` — no client change needed.
  Park time is per-alias; async is the standard Responses background mode.
- **Media generation.** ComfyUI workflows exposed as OpenAI image endpoints + a
  native job API — **image, video, and audio** outputs — with a convention-free
  node mapping, dynamic LoRAs, and LoRA-aware backend routing.
- **Built-in console at `/ui`.** Manage backends, aliases, workflow mappings,
  users, server settings; run a chat/media playground; watch jobs, stats, parked
  calls, and the live routing map. Server-rendered, zero JS framework.
- **Hot config reload.** `config.yaml` changes apply live; most management also
  lives in a writable store edited from the console.

---

## Quick start

Prerequisites: Python 3.10+ with the `venv` module, `git`, and — only for `deploy.sh` —
`rsync`. A minimal Debian/Ubuntu has none of the three:
`apt install -y git python3 python3-venv rsync` (verified 2026-09-08 on a fresh Debian 13
container with 512 MB RAM and 2 GB disk — the install needs ~450 MB of it, most of that
`faster-whisper`/`ctranslate2`/`onnxruntime` for the voice library).

```bash
git clone https://github.com/KaletoAI/ai-hub.git
cd ai-hub
python3 -m venv venv && venv/bin/pip install -r requirements.txt
cp config.example.yaml config.yaml
$EDITOR config.yaml                    # set api_key (backends: /ui → Backends)
venv/bin/uvicorn main:app --host 0.0.0.0 --port 4000   # add --reload for dev
```

Point any OpenAI-compatible client at `http://<host>:4000/v1` with the `api_key`
you set. Open `http://<host>:4000/ui` for the management console.

> `requirements.txt` omits `watchfiles`; it ships transitively with
> `uvicorn[standard]` and powers the hot-reload of `config.yaml`. Keep that extra.

---

## Configuration

`config.example.yaml` is the documented template. Copy to `config.yaml`
(gitignored, hot-reloaded on save). Two things read **only at startup**:
`stats.enabled` and the jobs/stats DB paths.

**Config vs. store.** `config.yaml` is the bootstrap source. Once the console is
used, most state (chat aliases, generation aliases + mappings, users, server
settings) lives in a writable SQLite **store** (`store.db`) which then becomes the
source of truth. The store is seeded once from config and merged over it.
**Backends** are the exception: they are managed in the console only (`/ui` →
**Backends**). A `backends:` section in `config.yaml` is optional and imported into
the store **once** on startup (or hot reload) — each backend not yet there, its
`api_key` encrypted; a backend added to the section later is imported once too, and
one you delete in the console stays deleted. After that the section is not read (a
warning says so on every load) — remove it. The `backends:` YAML snippets in this
README show a backend's fields as stored; enter them in the backend editor.

```yaml
api_key: "sk-change-me"                # master/admin key (see Authentication)
health_check_interval: 30              # seconds between discovery polls of LAN backends
log_per_call: true                     # one log line per forwarded request
model_prefix: true                     # list models as <backend>/<model>
# max_concurrent: 1                    # global default in-flight cap per backend

# Backends (here: `local-gpu`, `together`) are added in /ui → Backends.

virtual_models:                        # chat aliases
  "translator": "Aya-Expanse-8B"       # same model on every backend
  "fast":                              # per-backend mapping
    local-gpu: "Qwen3.5-9B"
    together:  "meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo"
```

A backend's value under an alias is just the model name to call there.

---

## Authentication & multi-user

Two layers, both optional:

- **Master key** — the top-level `api_key`. Clients send
  `Authorization: Bearer <key>`. Also unlocks the `/ui` console (sign in with an
  admin key). Leave empty to run fully open (bootstrap mode).
- **Per-user keys** — created in the **Users** tab. Each user has its own API
  key (generate one in the form, or paste your own), a role (`user` / `admin`),
  an enabled flag, an optional model **allow-list**, and an optional **monthly
  cost quota**. Calls are attributed to the user (stats source, job owner).
  An existing user's key can be **copied again** later: the editor pre-fills it
  (masked; 📋 Copy reveals and copies). Keys are stored encrypted, and the
  pre-fill is a console convenience you can switch off — clear
  `show_user_keys` in Server → Runtime and only a key generated right there in the
  form is ever shown, as before.

For Claude Code's **own subscription login**, keep OAuth in `Authorization` and
send the AI-Hub key separately as `x-ai-hub-key: Bearer <key>`. This is supported
on the Messages/count_tokens and model-catalog endpoints; other APIs keep their
normal Bearer authentication. The separate key is checked first, with no fallback
if it is empty or invalid. See [client OAuth setup](#keep-the-claude-code-subscription-login-client-oauth)
for `auth_mode: passthrough`, login settings and picker limitations.

**Bootstrap-open → locked.** With no users *and* no master key, the gateway and
console are fully open. Add an admin user (or set a master key — Server → API Keys)
to lock it down:
from the first user or master key on, the API needs a key AND the console a login.
The Users tab therefore refuses a first user that is not an admin, and refuses
deleting, demoting or disabling the last admin while no master key is set — either
would leave nobody able to sign in, or silently open the console again. A gateway
already in that state (users, but no enabled admin with a key and no master key)
stays locked; set `api_key:` in `config.yaml` (hot-reloaded) and sign in with it.

**Limits on what clients send.** Request bodies are capped at `max_body_mb`
(config.yaml, default 200, hot-reloaded; `0` = off) → `413`. A reference image or
`files` entry given as a URL is fetched by the gateway only from a PUBLIC address:
every address the host resolves to is checked, the connection goes to the checked
address, redirects are not followed and the body is capped at 64 MB. A host that
resolves to loopback/private/link-local/multicast is refused with `400` — list the
ranges you trust (a LAN NAS) in `ref_url_allow_cidrs`. `images` keys that are not an
image slot of the alias (read from its stored workflow, or its `workflow:` file; a file
the gateway cannot read filters nothing) are ignored without being fetched, and the OpenAI shims'
`ref_images` beyond the alias's slot count are never downloaded.

**Job ownership.** Generation jobs and background responses are owner-gated:
`GET`/cancel of a job (and its result/input artifacts) is allowed only for its
owner; admin/master see all. Authenticated calls are owned by the user. In
bootstrap-open mode an anonymous caller is owned by its **client IP** (`ip:<addr>`),
so keyless LAN services get a best-effort separation — each sees only its own
jobs. This is convenience, **not** a security boundary (NAT/spoofing); for a real
boundary give each service its own user + key. Legacy/`default`-owned jobs stay
visible to everyone.

### Allow-list (what a key may use — and see)

A user's allow-list can contain any mix of:

| Entry kind | Grants |
|---|---|
| **chat alias** (`fast`) | that chat alias |
| **image alias** (`Qwen`) | that generation alias |
| **backend name** (`together`) | **all** of that backend's models |
| model id (`together/llama-3…` or bare) | that specific model |
| `<backend>/current` | whatever that llama-swap backend has loaded (a backend-name grant covers it too) |
| `@chat` / `@image` / `@backends` | every chat alias / generation alias / LLM backend, incl. ones added later |

A NanoGPT, Venice, wiro or LU Labs account named one by one grants the whole
account, paid media included. `@backends` covers only its text, TTS and embedding models; paid media
need `@image`, an alias or the exact id.

An **empty** allow-list = everything allowed (the default). A non-empty list both
**restricts usage** (a disallowed model → `403`) **and filters `/v1/models`** so
the key only sees what it's allowed. This is how you point an image client at the
gateway and have it see just the image aliases instead of the whole 400-model
catalog: give it a key whose allow-list is the image alias(es) (or the ComfyUI
backend), and `GET /v1/models` returns only those. `?type=chat`, `image`, `video`,
`3d`, `tts`, `embedding`, `rerank`, `audio`, `asr` and `decision` narrow the catalog.
`?type=media` selects the union of image, video, 3D, TTS, audio and transcription
models. Without `type`, the endpoint remains the complete permitted catalog.
NanoGPT, Venice, wiro and LU Labs expose typed inventories; `audio` and `asr` include Venice
music/voice conversion and transcription respectively.

Task-specific console model choices use the same type classification: Chat and
reasoning tests suggest chat models, Voice suggests TTS models, and Media can be
narrowed by category as well as backend. Backend-specific suggestions respect the
selected type. Alias types follow their actual targets, not their display names;
models with multiple supported capabilities can appear in multiple categories.
Explicit provider task/capability metadata takes precedence over conservative legacy
model-name inference. Generic text-only output metadata is not proof of chat support.
Model access permissions and dispatch rules are unchanged by catalog filtering.

### Quotas

- **`quota_req_day`** — requests per day (in-memory counter) → `429` when exceeded.
- **`quota_cost_month`** — summed USD cost for the month (from the stats log) →
  blocked when exceeded. Needs stats enabled and priced backends; streaming calls
  are costed from the backend's usage chunk (the gateway always requests
  `stream_options.include_usage`) and fall back to gateway estimates only on a
  backend that reports nothing or all zeros (as LocalAI does).

---

## Routing

A backend is a **candidate** for a request when it is (1) enabled, (2) healthy
(last discovery poll ok), (3) mapped for the alias (or exposes the bare/real
model), and (4) actually has the resolved model. Every request then goes through
one queue, and one rule set decides who runs where — LLM calls and media jobs
alike:

- **Fastest free unpaid backend first.** Ready (not busy) candidates are ordered
  by `(paid, speed)`: unpaid before paid, then fastest first. Speed is measured —
  tok/s per LLM backend, seconds per media job per alias+backend — and a backend
  that has never been measured sorts first, so it gets probed once. `paid: true`
  is the cost guard: a paid backend (a cloud API) is used **only when no unpaid
  candidate is free**, which is the old "spill to the cloud" behaviour without
  per-backend priority numbers.
- **A freed backend prefers what it just ran.** When a backend frees, it takes
  the oldest waiting request whose *type key* matches what it last ran — the
  generation alias for media (same workflow = same loaded models), the real model
  id for LLMs (no llama-swap model reload). Only the request the scheduler
  designates may claim that backend; the others stay queued.
- **Nobody waits on that preference forever.** A request queued longer than
  `affinity_max_wait_s` (default **120 s**, Server → Runtime, hot-reloaded) counts as
  *overdue* and is served strictly oldest-first by the next free backend that can
  run it.

If the chosen backend errors on the forward, the remaining candidates are tried
in the same order. When every candidate is busy the call **parks** (queues) by
default until one frees, and only `503`s if the park time runs out (below).
`priority` is no longer a routing input — the key may stay in a config for
listing order, but nothing routes by it.

### Provider-prefixed model names

With `model_prefix: true` (default), `/v1/models` lists every model as
`<backend>/<model>` so the provider is visible. Input is liberal: a prefixed id
routes to exactly that backend; a bare id or an alias goes through the
scheduler. Backend
names never collide with vendor prefixes (`moonshotai/…`), so the leading segment
disambiguates. `model_prefix: false` → legacy bare, de-duplicated listing.

**`local: true`** on a backend *additionally* lists its models bare (alongside
the prefixed id). A bare request then routes across every `local`
backend that serves it — same failover/busy-spill as a virtual alias; shared ids
collapse to one entry. Independent of `model_prefix`.

### Whatever is loaded (`<backend>/current`, llama-swap)

llama-swap needs a model name on every call, and naming one swaps it in. For calls
where the model does not matter, send **`<backend>/current`**: the gateway asks
llama-swap's `GET /running` right before routing and rewrites `model` to what is
loaded **now** — it never loads anything.

- **Which loaded model**: the endpoint decides the kind, read from the llama-server
  flags in `/running`'s `cmd` — `/v1/embeddings` takes a model started with
  `--embedding`, every other endpoint one started without it (and without
  `--reranking`). So an embedding model llama-swap keeps loaded beside a chat model
  never receives a chat call. `ready` beats `starting` (a starting model still counts —
  llama-swap queues the call, no swap); among several, the one the gateway last sent
  there wins. `models_allow`/`models_deny` apply.
- **Nothing suitable loaded** → that backend is not a candidate: a busy backend with
  the right model loaded **parks** the call, otherwise `503 "no chat model loaded on
  <backend> — 'current' never loads one"`.
- **Across backends**: put `current` as the per-backend model of a chat alias
  (`egal: {llamaswap-strix: current, llamaswap-phoenix: current}`) — the scheduler
  picks a backend, each resolves to its own loaded model. A bare `current` does not
  exist (it would be ambiguous); name an alias `current` if you want one.
- Available only on backends whose `/running` answers (llama-swap); a backend that
  really lists a model named `current` keeps it. `/v1/models` lists `<backend>/current`
  without `context_length` (it changes with every swap). Allowed by a whole-backend
  grant or the exact entry `<backend>/current` — a grant for one model is not enough,
  since `current` may land on any of them.
- The **Backends** tab and the Dashboard's Backends panel show the loaded model(s) per
  llama-swap backend (`loaded` in `/health`), kind and state included.

### Per-backend concurrency cap (`max_concurrent`)

A live per-backend in-flight counter; at/above the cap the backend is **busy** and
skipped, so the request spills to the next backend instead of overloading a slow
one. Match it to real parallelism (`1` for `llama.cpp --parallel 1`; unset for a
cloud API). Missing/`0` = unlimited. The counter is released when the response
**completes** — including when a streamed response finishes, not when headers are
sent. Busy state shows in `/health` and the **Input & Routing → Chat aliases** tab.

A **host-level** cap shares a budget across all the backends of one host (one
machine or one account, stored as one backend row with several types): the host's
`max_concurrent` caps the **sum** of in-flight requests over all of them, including
different protocols, and `parallel_facets: false` lets only one of them work at a
time (while one has requests in flight, the others are busy). Disabled/draining
backends of the host still count while their requests run. Each backend's own cap
applies as well. A host without these settings behaves exactly as before. Host
settings live in the console store only (not in `config.yaml`); the former
per-backend `concurrency_group` is gone — a store upgrade moves a group whose members
share one host onto that host's `max_concurrent` (lowest finite member cap) and only
logs a warning for a group spread over several hosts.

### Per-backend model filters

| Flag | Effect (at discovery) |
|---|---|
| `chat_only` | keep only `type == "chat"` models (drops image/video/embedding). Understands Together's `type` and OpenRouter's `architecture.output_modalities`. Backends without those fields (llama-swap, vLLM) are unaffected — so **don't** set it on a backend whose embedding models you want routable. |
| `serverless_only` | keep only models with non-zero pricing (Together's dedicated-only models are `0/0`; on OpenRouter this also drops `:free`). |
| `models_allow` | keep only models matching one of these globs (comma-separated, or a YAML list): `models_allow: "gpt-*, claude-*"`. Empty/unset = no filter. |
| `models_deny` | drop every model matching one of these globs, **after** `models_allow` — so deny wins, and `gpt-*` allow + `gpt-*-embed` deny is "all the GPTs except the embedders". Empty/unset = no filter. |
| `models_extra` | **exact** ids (no globs) this backend serves but does not list, added to the discovered set: `models_extra: "Whisper-V3-Turbo-NPU2"`. Applied last, so a narrow `models_allow` can't take them back out. Empty/unset = nothing added. |
| `decision_models` | globs naming this backend's **decision models** — they serve `POST /v1/systemone` and nothing else (see [Decision models](#decision-models-system-one-v1systemone)). OpenAI-type backends. Empty/unset = none. |

`models_allow`/`models_deny` are glob-matched case-sensitively (an exact id is just a
pattern without wildcards) and, unlike the two flags above, apply to **every** backend
type, because they narrow the discovered set itself. One source: `/v1/models`,
routing, alias candidates and the
Aliases editor's checkpoint dropdowns all see the filtered set. Edit them in the Backends
tab under **Models**.

A backend that filters reports `models_filtered: {kept, total}` in `/health`, and the
Backends tab badges it — `filtered 3/6`, or the red `0 models — filter matches nothing`
when the globs match none of the discovered ids. Without that badge a whitelist typo
would leave the backend **healthy, discovered and routing nothing**, with every symptom
pointing somewhere else. The numbers are what a discovery poll measured: a backend that
has not polled successfully reports none at all, so an unreachable host is never blamed
on its filter.

`models_extra` is the one knob that goes the other way. Some servers serve more than
they publish: FastFlowLM (an AMD NPU box) answers `/v1/embeddings` and
`/v1/audio/transcriptions` while `/v1/models` lists its chat models only — so its
embedding and whisper models are reachable but, to the gateway, do not exist, and no
whitelist can bring them back because a filter only ever subtracts. List the exact ids
here and they join the discovered set: routable by alias, by bare id and by
`backend/model`, and eligible as the whisper fallback for voice-reference
transcription. They are added only once discovery has SUCCEEDED, so an unreachable
backend never advertises a model. `/health` reports them as `models_added: [ids]` and
the Backends tab badges `+2 listed manually` — a typo'd id is otherwise silent: it
routes, and the backend rejects the call.

### Decision models (System One, `/v1/systemone`)

A decision model writes no text. It gets a `state` and typed `questions`
(`choice` / `noul` / `score`) and answers each with a probability distribution over the
options it was given — so it is no chat model and `/v1/chat/completions` cannot carry
it. The hub serves them on their own endpoint, with the normal hub key:

```bash
curl -s localhost:4000/v1/systemone -H "Authorization: Bearer $KEY" \
  -H 'Content-Type: application/json' -d '{
    "model": "typesafe/jev-1.14",
    "state": {"text": "smiles and waves at a friend"},
    "questions": {"entry": {"type": "choice",
      "instructions": "Which facial expression fits the text best?",
      "criteria": {"neutral": "no particular emotion", "positive": "happy, warm",
                   "sad": "unhappy", "none": "none of these fits"}}}}'
# → {"answers": {"entry": {"type": "choice", "choice": "positive",
#                          "probabilities": {"neutral": 0.03, "positive": 0.95, …}}}, "usage": {…}}
```

A backend names its decision models in **`decision_models`** (globs, Backends tab →
the backend's facet tab → *Models*). They join the discovered set like any model — the allow-list, aliases, quotas,
failover and LLM Calls (with OpenRouter's `usage.cost`) all work as for chat — but they
answer **`/v1/systemone` only**, and only they answer it: a decision model asked on a chat
path, or a chat model on `/v1/systemone`, is `404` with the endpoint to use instead.
`/v1/models?type=decision` lists them (and aliases that map one); `?type=chat` leaves
them out.

- **OpenRouter** leaves decision models out of its normal `/v1/models`; with
  `decision_models` set the hub also reads `?output_modalities=decisions` (cloud
  backends only) and keeps the matching ids whose listing names the `decisions`
  modality — so `decision_models: "*"` takes its whole decision catalog without turning
  a chat model into one. Calls go to its **Decisions API** (`/api/alpha/decisions`, full
  id). Pin the version (`typesafe/jev-1.14`, not `~typesafe/jev-latest`): thresholds on
  the caller's side hold for one build only.
- **llama-swap** lists them with the rest (`decision_models: "laya, openjev-4b"`); calls go
  to `/upstream/<model>/v1/systemone`. Any other LAN server gets `/v1/systemone` itself.

The body is forwarded as sent — no sampling defaults, no reasoning, no `stream` — and the
answer comes back verbatim. The read timeout is 30 s (not chat's 300), and a call parks
at most **2 s** (or the alias's shorter park time) when every candidate is busy: the
caller falls back without a model after a few seconds, so a clear `503` beats a late
answer. A `max_concurrent` on the OpenRouter backend also caps decision calls; give them
their own budget with a second backend entry (same URL and key, `decision_models` set,
`models_allow` narrowed to them).

### Context windows (`context_length` in `/v1/models`)

Every `/v1/models` entry (and `GET /v1/models/{id}`) carries `context_length` when
the gateway knows it — the number agent clients (Oh My Pi, Hermes, OpenCode) size
their prompts by. Without it a client assumes a default (Oh My Pi: 128k) and a
33k prompt to a 32k model comes back as a `400 exceed_context_size_error`. Two
sources, in this order:

1. **`model_context`** on the backend (Backends tab → the facet's tab → *context
   windows*, or config): one `model-glob=tokens` per line, first match wins.
   ```yaml
   model_context: |
     glm-*=32768
     qwen3.8-flash-next-nvfp4-ple4=131072
   ```
2. **Discovery** — read from the listing where it carries the value: OpenRouter /
   Together `context_length`, vLLM `max_model_len`, llama-server `meta.n_ctx`. A
   **llama-swap** listing has none, so the gateway also asks `/running` and reads
   each **loaded** model's `/upstream/<model>/v1/models` (never an unloaded one —
   that would load it). Learned values are remembered across unloads and restarts.

A bare id served by several backends, and a chat alias, publish the **smallest**
window among them — the client cannot pick the backend. Unknown stays absent,
never `0`. The **Input & Routing → LLM models** tab shows the value on each
backend chip (`ctx 32k`), so "why does my client think 128k?" is answerable there.

### Prices before you send (`pricing` in `/v1/models`)

Every LLM model has a price per million tokens the gateway knows before a request is
sent, from three sources in this order:

1. **`model_pricing`** on the backend (Backends tab → the facet's tab → *prices per 1M
   tokens*, or config): one `model-glob=input/output[/cache read[/cache write]]` per line, USD
   per million tokens, first match wins. Use it for a vendor whose listing names no
   prices (OpenAI, Anthropic) or to correct a listing. A cache rate left out bills as
   input. A line that does not parse is refused on save.
   ```yaml
   model_pricing: |
     gpt-5.5=1.25/10
     claude-sonnet-*=3/15/0.30/3.75
   ```
2. **Discovery** — the listing's own prices: OpenRouter, Together, NanoGPT, Venice.
3. **Unpaid backend** (no `paid`) — free: local hardware or a flat subscription bills
   nothing per call. A **paid** backend without a price is *unknown*, never `0`.

Where it shows:

- **`/v1/models`** and `GET /v1/models/{id}`: `pricing` in OpenRouter's schema —
  per-token USD strings `prompt` / `completion` / `input_cache_read` /
  `input_cache_write`, the shape clients already read from OpenRouter's catalog (Oh My
  Pi, LiteLLM, OpenCode). A chat alias or a bare id several backends serve publishes
  its **dearest** backend's rate (the client cannot pick the backend); when any of them
  is unknown the field is **absent**.
- **Chat Playground**: the model picker lists each model's price (`$in/$out` per 1M,
  `free`, a range for an alias, `$0–?` when a backend has no price), and the hint under
  the model shows every rate plus an estimate for the request as typed — prompt
  tokens ≈ characters ÷ 4, output up to *max tokens* (rough: the backend's tokenizer
  decides the bill).
- **Aliases → chat alias editor / new alias**: the model picker of each backend lists
  that backend's price, and a *price /1M* column shows the picked model's.
- **LLM Calls** costs use the same price (a backend-reported cost such as OpenRouter's
  `usage.cost` still wins), so what a client budgets by is what gets booked.

**Media models** (image, video, 3D, audio) carry a **from price** — what the cheapest
request costs at least; size, duration, resolution, quality, references and options
can cost more:

| Provider | Source | Shown as |
|---|---|---|
| NanoGPT | the catalog's `pricing` (per image by size, per run/variant, per video, per second, per 1k chars, minimum) | `from $0.008/image`, `from $0.07/s` |
| Venice | `model_spec.pricing` (flat, by resolution/quality, by duration, per second, per characters); Venice video lists none | `from $0.01/image` |
| wiro | the catalog's `dynamicprice` (per request / per output, per output-second, per prompt character); output-metered models show none | `from $0.039/image` |
| LU Labs | the create catalog's `credits` (LU sells credits in EUR plans and packs) | `from 1200 credits` |
| Tripo | credit table (20 per generation without texture, 25 per rig; 1 credit = $0.01) | `from $0.20/run` |
| Meshy | credit table (20 per task, 5 per rig) — USD per credit depends on the plan | `from 20 credits` |
| RunPod | the backend's `cost_per_hour` | `from $1.75/h GPU` |
| ComfyUI / unpaid | — | `free` |

It shows in the Media Playground's model picker (plus a hint under the model), in a
cloud alias editor's model suggestions and under its model id, and in `/v1/models` as
`pricing: {"request": "<usd>"}` — the cheapest per-request floor, published only when
every backend of the entry has one (a per-second rate counts when the shortest
billable duration is known).

### Scan network (find backends on the LAN)

Backends tab → **Scan network** sweeps this host's own subnet(s) for servers the
gateway can register — llama-swap / llama.cpp / vLLM / Ollama (`openai`) and
ComfyUI (`comfyui`) — and lists each find with an **Add** link that opens **+ New** pre-filled (name from
reverse DNS, address, type, its url; `local` ticked for an OpenAI-compatible find) —
the first facet is created **disabled**; check it in its tab, then bring it online. A find
already registered says *registered as `name`* instead. Nothing is ever added by
itself, and nothing is scanned unless someone clicks.

| Setting (Server → Runtime) | Meaning |
|---|---|
| `scan_cidrs` | comma-separated ranges; blank = the /24 of every IPv4 address of this host. Capped at **1024** hosts per scan. |
| `scan_ports` | ports tried on every host; blank = `8080, 8000, 11434, 8188, 1234, 5000`. |

Detection per open port, first hit wins: `GET /v1/models` (a `data` list → openai,
flavor from `owned_by`; 401/403 → openai that *needs api key*), `GET /system_stats`
(`comfyui_version` → comfyui), `GET /api/tags` (Ollama's native API). TCP connect
0.5 s, 256 in parallel, so a /24 with six ports takes a few seconds. Progress and
the result table update live.

### Sampling defaults (`sampling_defaults`)

Some backends sample with bare server defaults when a request carries no sampling
parameters. vLLM without a truncation sampler (`top_p=1`, `top_k=-1`, `min_p=0`)
at temperature ≈ 1 will emit token salad — foreign-script and code fragments
spliced into the text (measured on an FP8 70B: 1.6–3.5 % non-Latin characters,
0 % with `min_p: 0.05` or `temperature: 0.85`). Clients that send nothing —
OpenWebUI, the `/ui` Chat Playground with its fields left blank — hit exactly
that.

Both a **backend** (Backends tab) and a **chat alias** (chat-alias editor) can
carry defaults, filled into a request only for keys the caller did **not** send.
The editors show one input per common sampler — `temperature`, `top_p`, `top_k`,
`min_p`, `repetition_penalty`, `presence_penalty`, `frequency_penalty` — plus a
**more (JSON)** box for anything else a backend understands (`typical_p`,
`stop`, `logit_bias`, …). A decimal comma is accepted; a key that has its own
input is rejected in the JSON box, so a value can never be set twice.

Stored shape (the form a one-time `config.yaml` import also takes):

```yaml
# Backend "Infermatic"
sampling_defaults: {temperature: 0.85, min_p: 0.05}
```

**Precedence: client > alias > backend.** With the backend above and an alias
carrying `temperature: 1.0`, a request that sends no sampling parameters runs at
`temperature` 1.0 (alias) plus `min_p` 0.05 (backend); a client sending
`temperature: 0.2` keeps 0.2.

Any key is allowed except `model`, `messages`, `stream`, `stream_options` and
anything starting with `_` — those drive routing, streaming and the reasoning
hand-off, and are rejected when you save. Values may be scalars, lists (`stop`)
or objects (`logit_bias`).

Applies to `/v1/chat/completions`, `/v1/completions` and `/v1/responses` — plus a
`/v1/messages` request served by a **translated** (`type: openai`) backend, where
only the backend stage runs (the alias stage is deliberately skipped, see
[Claude Code](#claude-code--anthropic-messages)). Never `/v1/embeddings`, never
`/v1/audio/*`, never generation, and never the Anthropic passthrough. The backend stage is
derived **per backend**, so a failover uses the values of the backend that
actually serves the call. The forwarded body is what gets logged, so the
**LLM Calls** tab shows exactly which values went out.

### Alias / model-name collisions

Naming an alias the same as a real model id *shadows* that model. The
**Input & Routing → Chat aliases** tab flags every collision, split into
**covered** (in the mapping → still routable) and **shadowed** (hosts the model
but isn't mapped → unreachable by that name); `/health`'s `alias_model_conflicts`
carries only the entries that actually shadow a backend — the actionable case.

---

## Call parking

When **all** backends that map an alias are busy (at their in-flight cap), the
call is **held in a FIFO queue** until a mapping backend frees (then dispatched)
instead of returning `503`. This is the **default** — no client field needed, so
callers stay plain-OpenAI. A standard request just sees a slightly slower `200`,
or a `503` (with `Retry-After`) if the wait runs out.

- **Park time is per-alias** (`park_s` in the chat-alias editor, or config
  `alias_park`): blank = the global default (`park_timeout_s`, **60 s**, Server
  tab), `0` = parking off for that alias (immediate `503` when busy). Generation
  jobs and Responses background workers use the same global `park_timeout_s`
  (no chat-alias override); there is no separate async timeout. `max_parked`
  caps the call queue. Async generation jobs have their own cap, `max_queued_gen`
  (Server → Runtime, default **200** queued or running; `0` = none): beyond it a new
  `mode: async` job gets `503` + `Retry-After`. A client's job `ttl_s` is capped at
  `jobs.max_ttl_s` (config, default 7 days).
- **Fair:** when a slot frees, the scheduler designates one waiter for it —
  overdue first, else the one whose type key the backend just ran, else the
  oldest it can serve (no head-of-line blocking across aliases). Live queue is
  visible in the **Parked calls** panel on the Dashboard.
- **A backend reserved for a designated waiter is not overtaken.** With parking
  off for an alias (`park_s: 0`) or a full queue, a fresh request that finds only
  such a backend free gets a `503` + `Retry-After` instead of jumping the queue.
- **On timeout** the call leaves the queue with a `503` + `Retry-After`.
- **A backend that comes back is picked up immediately.** Waiting work is never
  pinned to the backend it was queued for: a parked call re-evaluates its routes
  whenever a backend goes healthy or gains models, and a parked generation job
  re-resolves its candidates every 2 s — so a returning or newly added backend is
  used the moment it is available. To keep *noticing* it
  fast, unhealthy backends are re-polled every `fast_probe_interval_s` (**3 s**,
  Server → Runtime; `0` = off) for as long as something is waiting, instead of only once
  per `health_check_interval`. Nothing waiting → no extra polling. Cloud backends
  (vendor APIs, RunPod) are left out of the fast probe; a DOWN one is retried every
  `health_check_interval`.

**Discovery cadence.** Every backend is polled on its own clock, so a slow vendor
never delays a LAN poll. A healthy backend is polled every `discovery_interval_s`
(per backend, Backends tab; blank = its host's `discovery_interval_s` if set, else the
type default): LAN backends and ComfyUI/RunPod
follow `health_check_interval` (30 s), cloud catalogs (OpenAI-compatible vendors,
Anthropic, NanoGPT, Venice, wiro, LU Labs, ArliAI) 600 s, Meshy/Tripo credit balance 300 s. A saved change
to a backend polls that backend at once; a DOWN backend is retried at least every
`health_check_interval`. A fault row names the request that failed
(`ReadTimeout (GET /api/v1/models)`).

Applies to `/v1/chat/completions`, `/v1/completions`, `/v1/embeddings`,
`/v1/responses`, and the generation path (a busy ComfyUI backend queues the job
rather than `503`-ing). The distinction "all busy" vs. "no backend at all" is
explicit — a genuine no-backend still `503`s.

**Async LLM requests** don't use a custom field: they follow the official OpenAI
**Responses background mode** — `POST /v1/responses` with `background:true`
returns immediately with `{id, status:"queued"}`; poll `GET /v1/responses/{id}`
(→ `in_progress`/`completed`/`failed`/`cancelled`) and cancel via
`POST /v1/responses/{id}/cancel`. The background worker parks in the same queue.

---

## Reasoning control

One normalized switch turns a thinking model's reasoning **off/on** — regardless
of which mechanism the model actually needs. Clients send a single field:

```jsonc
{ "model": "tool", "reasoning": "off", "messages": [...] }   // "off" | "on" | "auto"
```

`"auto"` (or omitting the field) leaves the request untouched. The OpenAI
`reasoning_effort` field works as an alias (`minimal` → off, anything else → on),
and `/v1/responses` also accepts the `reasoning: {effort}` object shape.

**Rules decide the mechanism.** The switch is translated per (model × backend)
by an ordered rule list (UI → **Reasoning** tab; stored, hot). The first enabled
rule whose **model glob** matches the real model and whose **backend set**
contains the serving backend wins; its *adapter* does the work:

| Adapter | What it does |
|---|---|
| `enable_thinking` | sets `chat_template_kwargs: {enable_thinking: bool}` (vLLM; llama.cpp with `--jinja`) |
| `reasoning_effort` | sets `reasoning_effort` (off → `minimal`, on → `high`; overridable per rule) |
| `nothink_token` | appends a token (default `/nothink`) to the last user message |
| `prefill` | appends a closed `<think>…</think>` assistant turn |
| `none` | no mechanism — reported as `unsupported` |

No matching rule → the request is forwarded unchanged and the control is
reported as `unsupported` — **it never fails a call**. What was actually applied
comes back in the **`x-reasoning-control`** response header (e.g. `off:prefill`,
`on:noop`, `unsupported`) and is logged per call in the **LLM Calls** tab.

**Per-alias default.** A chat alias can carry a reasoning default (chat-alias
editor → `reasoning: auto|on|off`), applied when the client sends nothing — so
`tool` (off) and `tool-thinking` (auto) can point at the **same backend and
model**. An explicit client `reasoning` field always wins.

**Thinking output on `/v1/responses`.** Models that stream their thinking in the
`reasoning` delta channel are translated to Responses-API reasoning events
(`response.reasoning_summary_text.delta`) and a `reasoning` output item —
`output_text` stays answer-only; clients that don't know reasoning events simply
ignore them.

---

## Claude Code / Anthropic Messages

The gateway speaks Anthropic's Messages protocol as a **frontdoor**, so
[Claude Code](https://claude.com/claude-code) can run through it — mixing Claude
models with open-weight models behind gateway aliases, while keeping routing,
parking, failover, quotas and stats:

For a gateway-managed backend credential (the client does **not** use its saved
subscription login):

```bash
export ANTHROPIC_BASE_URL=http://gateway:4000
export ANTHROPIC_AUTH_TOKEN=<your gateway key>   # or ANTHROPIC_API_KEY (sent as x-api-key)
export ANTHROPIC_MODEL=claude-sub                # any gateway alias
claude
```

Two kinds of backend can serve `POST /v1/messages`:

| Backend | What happens | Why |
|---|---|---|
| `type: anthropic` | **verbatim passthrough** to `api.anthropic.com` | `cache_control` breakpoints, thinking signatures and fine-grained tool streaming survive untouched — without cache breakpoints, Claude Code re-reads the whole context at full price every turn |
| `type: openai` (OpenRouter, LocalAI, vLLM …) | **translated** by `anthropic_bridge.py` — Messages → chat and back, streaming included | one alias can list both, so a failing Anthropic backend fails over to an open-weight model |

Nothing on the passthrough path rewrites body or stream: the SSE normalizer,
the reasoning rewrite and `sampling_defaults` are all skipped there. On the
translated path they apply as usual, and Claude Code's `thinking: {type:
enabled}` maps onto the gateway's [reasoning control](#reasoning-control) so an
open-weight model thinks when asked to.

### Keep the Claude Code subscription login (client OAuth)

Use this mode to keep Claude Code signed in with **Claude account with
subscription** and switch between Claude and foreign models through AI-Hub.
Claude Code owns login and token refresh; AI-Hub neither stores nor refreshes
the client's OAuth token. This differs from the stored `claude setup-token`
configuration below.

Configure an Anthropic backend with **client OAuth** in the console's Anthropic
tab, and enter its exact model ids in the Models tab. The YAML equivalent:

```yaml
backends:
  - name: claude-seat
    type: anthropic
    url: https://api.anthropic.com
    auth_mode: passthrough
    models: [claude-sonnet-5]       # required; use ids available to your account
    # No backend api_key: only the requesting client's OAuth token is used.

  - name: foreign
    type: openai
    url: https://your-provider.example
    api_key: <provider API key>

virtual_models:
  kimi-claude-compatible:
    foreign: <exact model id discovered from your provider>
  glm-claude-compatible:
    foreign: <another model id discovered from your provider>
```

Use separate aliases for Claude and foreign models; do not put a foreign
fallback behind a Claude alias if you want an explicit provider choice.
Passthrough discovery uses only `models:`: it makes no unauthenticated provider
request and does not take the backend down because one client's token expired.
An upstream 401 is returned to that client, not retried on another backend.

Create an AI-Hub user key with the desired model grants (or use the master
key); **bootstrap-open mode cannot forward OAuth**. In
`~/.claude/settings.json`, merge:

```json
{
  "env": {
    "ANTHROPIC_BASE_URL": "http://localhost:4000",
    "ANTHROPIC_CUSTOM_HEADERS": "x-ai-hub-key: Bearer <AI-Hub key>",
    "CLAUDE_CODE_ENABLE_GATEWAY_MODEL_DISCOVERY": "1",
    "ANTHROPIC_CUSTOM_MODEL_OPTION": "kimi-claude-compatible",
    "ANTHROPIC_CUSTOM_MODEL_OPTION_NAME": "Kimi"
  }
}
```

Do **not** set `ANTHROPIC_AUTH_TOKEN`, `ANTHROPIC_API_KEY`, or `apiKeyHelper`
for this mode: those override the saved subscription login. Remove conflicting
values from both shell and applicable settings files. Choose **Claude account
with subscription** at login and check `/status` for your account and gateway
base URL. Do not append `/v1` to `ANTHROPIC_BASE_URL`.

AI-Hub authenticates the separate `x-ai-hub-key` on `/v1/messages`,
`/v1/messages/count_tokens` and both `/v1/models` endpoints. This header takes
precedence even when invalid or empty: it never falls back to another identity.
Normal model grants, quotas and call attribution apply to that gateway key.
Only `auth_mode: passthrough` may forward `Authorization: Bearer sk-ant-oat…`;
stored-key Anthropic backends use their configured key and foreign backends
receive only their own provider credential. Neither gateway credential header
is forwarded.

**Picker limitation:** the current
[Claude Code discovery protocol](https://code.claude.com/docs/en/llm-gateway-protocol#model-discovery)
says discovery is skipped unless Claude Code resolves an API key, auth token
or helper credential; `ANTHROPIC_CUSTOM_HEADERS` alone does not enable it.
Do not add one of those credentials just to enable discovery in subscription
mode. The manual `ANTHROPIC_CUSTOM_MODEL_OPTION` above is the reliable fallback;
switch to it and back to Claude with `/model` without restarting the session.
Other aliases can be selected by their exact id with `/model <alias>`.

If your Claude Code version does perform discovery with your login, AI-Hub's
catalog already supports `GET /v1/models?limit=1000` with the separate gateway
header and user-specific filtering. Claude Code filters on the **id**, not the
display name: include `claude` or `anthropic` in foreign alias ids. Before
v2.1.223 the id must **start** with one of those strings; use
`claude-compatible-kimi` on those versions. A `display_name` cannot bypass the
filter. Automatic “From gateway” entries with a subscription-only login are
client-version-dependent, not guaranteed by AI-Hub.

For a transport/auth smoke without a real subscription token, configure a
test upstream. A real Claude Code session is required to verify subscription
entitlement, token refresh and picker behavior against Anthropic.


### Prompt caching and cost

Claude Code marks cache breakpoints with `cache_control`, and they are what keeps
a long session cheap — without them the whole context is billed again every turn.

- **Passthrough** (`type: anthropic`): the request body reaches Anthropic
  byte-for-byte, with the alias resolved to the real model id as the only change.
  Breakpoints, thinking signatures and tool streaming all survive.
- **Translated** (`type: openai` and the other chat backends): the breakpoints
  are kept automatically for a backend with a **public** URL — **OpenRouter**
  forwards `cache_control` to Anthropic and Gemini models, and without it the
  whole context is billed again every turn — and dropped for a **LAN** backend
  (local models have no token billing). Kept breakpoints turn a message into a
  content-part list, which a strict server may reject with `400`: the gateway then
  retries that request once without them on the same backend, and if that
  succeeds it remembers the backend (logged once as a warning, forgotten on
  restart) and sends it plain from then on. There is nothing to configure; an old
  `prompt_cache` key on a backend is ignored.

`POST /v1/messages/count_tokens` is passed through to Anthropic and answered from
an estimate for chat backends (they have no such endpoint).

**One caveat for mixed aliases with thinking on:** a translated backend produces
thinking blocks without Anthropic's cryptographic `signature`. Claude Code sends
those blocks back in the next turn, and if that turn lands on the Anthropic
backend, Anthropic rejects unsigned thinking blocks with a `400`. Failover
between the two is fine as long as thinking is off; with thinking on, give
Claude and the open-weight model **separate aliases** and switch with `/model`.

**Point Claude Code's background model somewhere cheap** — it runs a small model
for titles and summaries:

```bash
export ANTHROPIC_SMALL_FAST_MODEL=cheap          # a gateway alias on a local/OpenRouter model
```

Recent Claude Code versions carry one slot per model class, each taking any
gateway alias or bare model id — so you can mix providers inside a single
session and switch with `/model`:

```bash
export ANTHROPIC_DEFAULT_OPUS_MODEL=opus         # alias → your Anthropic backend
export ANTHROPIC_DEFAULT_SONNET_MODEL=sonnet
export ANTHROPIC_DEFAULT_FABLE_MODEL=fable
export ANTHROPIC_DEFAULT_HAIKU_MODEL=glm         # background model → OpenRouter/local
```

`ANTHROPIC_CUSTOM_MODEL_OPTION` (plus `…_NAME` / `…_DESCRIPTION`) adds an entry of
your own to the `/model` menu instead of overwriting one of the built-in slots.
Note that a *reasoning* model in the Haiku slot spends its budget thinking about
titles and summaries — a small local model is usually the better fit there.

### Licence boundary (please keep it)

A Claude **subscription** token (`claude setup-token`) is licensed for *your own*
use of Claude Code — not for re-serving Claude as a general-purpose API to other
clients or other people. This is enforced in the gateway, not just documented:

- an `anthropic` backend is routable **only** on `/v1/messages` (`serves_path()`);
  it can never be reached through `/v1/chat/completions`, `/v1/responses`,
  `/v1/embeddings` or the console's Playground, whatever alias points at it,
- an alias served exclusively by Anthropic backends is hidden from the Playground
  and answers other endpoints with `404 … reachable through POST /v1/messages only`,
- the Backends tab states the same rule at the credential field.

The reverse direction (Claude models behind `/v1/chat/completions`) is
deliberately **not** built — that is precisely the path that would turn a
subscription into an API. If you have a paid API key from console.anthropic.com,
set the backend's auth mode to `api key`; the same endpoint restriction still
applies.

### Getting the subscription token

`claude setup-token` mints a **long-lived (1-year)** token from your Claude
subscription. It works fine on a headless server — including the gateway box
itself — because the flow does **not** use a localhost callback: it prints a URL,
you sign in wherever you have a browser, and paste the code it shows back into the
CLI. No X server, no SSH tunnel.

On the gateway machine (Debian/Ubuntu container, root, no Node required):

```bash
# 1. install the CLI once — native binary, lands in ~/.local/bin
curl -fsSL https://claude.ai/install.sh | bash
export PATH="$HOME/.local/bin:$PATH"

# 2. mint the token
claude setup-token
#    "Opening browser to sign in…"
#    "Browser didn't open? Use the url below to sign in (c to copy)"
#    → copy that URL into any browser, sign in with the subscription account,
#      then paste the code it displays back into the waiting CLI
#    → prints a token starting with sk-ant-oat01-…
```

The token belongs to the *account*, not the machine — minting it on your laptop
and pasting it into the console works exactly as well. Either way it goes into the
backend's **api key** field (stored encrypted in `store.db`).

For a **stored backend key**, do **not** copy `accessToken` out of
`~/.claude/.credentials.json`: that short-lived token is refreshed by Claude Code,
not AI-Hub. To use that login, choose `auth_mode: passthrough` above instead of
storing the token in a backend.

### Backend setup

In the console: **Backends → + New**, first facet `anthropic` (the URL
`https://api.anthropic.com` is derived — no `/v1`, the gateway appends the path), then
in the facet's tab the token in **api key**, auth mode `subscription`, and **Bring
online**. Stored shape (a `config.yaml` section in this form is imported once — see
[Configuration](#configuration)):

```yaml
backends:
  - name: anthropic-sub
    type: anthropic
    url: https://api.anthropic.com
    api_key: <output of `claude setup-token`>   # sk-ant-oat01-…
    auth_mode: subscription        # → Authorization: Bearer + OAuth beta header
    # auth_mode: api_key           # → x-api-key (console.anthropic.com key)
    models: [claude-sonnet-5]      # fallback list; discovery tries GET /v1/models first
    paid: true                     # a subscription/API backend — used when no free unpaid one
```

Then check the Backends tab: the row should read **UP** with the model count
(a subscription token is served on `GET /v1/models`, so discovery finds them all).
`401 Unauthorized` in the log means the credential is wrong — a real one always
starts with `sk-ant-oat01-` (subscription) or `sk-ant-api03-` (API key).

Discovery asks Anthropic's `GET /v1/models` and falls back to `models:` when the
token isn't allowed there — so a 401 on that endpoint doesn't take the backend
down. Then map an alias to it (console → **Input & Routing → Chat aliases**, or
`virtual_models`) and hand that alias to Claude Code as `ANTHROPIC_MODEL`. A bare
model id works too: `ANTHROPIC_MODEL=claude-sonnet-5` routes straight to whichever
backend serves it.

Smoke-test it from the gateway box before pointing Claude Code at it:

```bash
curl -s localhost:4000/v1/messages -H "x-api-key: $GATEWAY_KEY" \
  -H 'anthropic-version: 2023-06-01' -H 'content-type: application/json' \
  -d '{"model":"claude-sonnet-5","max_tokens":16,
       "system":"You are Claude Code, Anthropic'\''s official CLI for Claude.",
       "messages":[{"role":"user","content":"Reply with: gateway works"}]}'
```

**That `system` line is not decoration.** With a subscription token, Anthropic
serves the stronger models only when the request identifies itself as Claude Code:
without it, `claude-sonnet-5` and `claude-opus-5` answer `429 rate_limit_error`
while the rate-limit headers report the account barely used (measured 2026-08-19:
5h utilization 0.1 with Haiku going through fine). Haiku is exempt; Sonnet and
Opus are not. So a bare curl failing with 429 is expected and says nothing about
your quota.

This matters not at all for normal use — Claude Code sends that system prompt
itself and the passthrough forwards it untouched. And the gateway deliberately
does **not** inject it on your behalf: doing so would disguise arbitrary clients
as Claude Code, which is exactly the licence boundary this backend type exists to
respect.

---

## Media generation

Generation runs on seven backend types: **`type: comfyui`** — a ComfyUI server on
your own GPU, or on a GPU rented on demand as a
[managed host](#managed-hosts-thunder-compute-runpod-later) —, **`type: runpod`** (the
same workflows on a [RunPod Serverless](#runpod-serverless-comfyui-workflows-pay-per-second)
endpoint), the two cloud mesh APIs **`type: meshy`** (Meshy.ai) and **`type: tripo`**
(Tripo3D), **`type: arliai`** (SDNext text-to-image), **`type: nanogpt`**
(NanoGPT: text, TTS, embeddings and media), **`type: venice`**
(Venice: text, embeddings, image/video/audio generation and transcription),
**`type: wiro`** (wiro.ai: chat plus image/video/speech/music/transcription tasks) and
**`type: lulabs`** (LU Labs / LU Cloud: chat plus image/video/speech/music jobs). A ComfyUI
backend speaks a different protocol, so it declares `type: comfyui`.
Discovery is via `/object_info` (checkpoints/UNETs/VAEs **and** installed LoRAs);
dispatch submits a parametrised workflow, polls `/history`, and fetches whatever
artifacts it produced — **image, video (e.g. SaveVideo), or audio** — with each
artifact's kind/mime carried through the API and rendered in the console.

```yaml
backends:
  - name: gpu-3090
    type: comfyui
    url: http://192.168.1.20:8188
    max_concurrent: 1        # one generation at a time on this GPU
    # poll_interval: 1.0     # seconds between /history polls (Backends tab)
    # max_wait: 600          # hard cap for a single generation (Backends tab)
    # read_timeout: 60       # per-HTTP-request read timeout (hung read → failover)
    # disconnect_grace: 30   # tolerated unreachability before failing over
    # stuck_after_s: 90      # executor watchdog: pending prompts + idle executor
    #                        # this long → backend goes down (see below)
    # auto_restart: true     # opt-in: restart the ComfyUI service when stuck
    # restart_cooldown_s: 600  # at most one auto-restart per this window
```

**How long a generation may take** is the gateway's call, not ComfyUI's: `max_wait`
(default **600 s**) caps one generation — the span from submitting the prompt until
its result shows up in `/history`, polled every `poll_interval` (default 1 s). On
expiry the gateway sends `/interrupt` (freeing the GPU) and fails the attempt over to
the next candidate, so the cap is spent **per candidate backend** — with two
candidates a client can wait twice that long. Raise it for slow workflows (video,
mesh, rigging). Both fields are editable in the **Backends** tab — the only place
backends are edited (a `config.yaml` `backends:` section is imported once, then not
read).

**Executor watchdog.** ComfyUI's HTTP server keeps answering even when its
prompt executor has died (e.g. after a CUDA fault) — prompts then pile up in
`queue_pending` while nothing runs, and every generation runs into its poll
timeout. The health loop therefore also checks `/queue`: the same head prompt
pending with an idle executor across ≥2 checks and ≥`stuck_after_s` (default
90 s) marks the backend **down** (`exec_stuck: true` in `/health`, "executor
stuck" badge in the Backends tab). The ⟳ action there — or `auto_restart` —
restarts the service via the **ComfyUI-Manager** reboot endpoint (requires the
Manager extension and a systemd unit with `Restart=always`); auto-restart fires
at most once per `restart_cooldown_s` (default 600 s). A GPU that fell off the
bus needs a host reboot instead — the backend then simply stays down.

### ArliAI Core (LLM + image generation)

ArliAI uses two protocols at the same origin, <https://api.arliai.com>:
**`type: openai`** for LLM requests and **`type: arliai`** for SDNext images.
Do not append `/v1` to the backend URL. Both use the account's Bearer API key.
The [Core plan](https://www.arliai.com/pricing) includes a 32,768-token context
limit, one simultaneous request, and image generation up to 3 megapixels per
generation. Both backends below share the URL host, so in the console they are ONE
backend (host) with a chat and an image type; give that backend `max_concurrent: 1`
to serialize chat and image work across the account.

```yaml
backends:
  - name: arli-chat
    type: openai
    url: https://api.arliai.com
    api_key: "<ArliAI API key>"
    max_concurrent: 1
    model_context: "*=32768"
    paid: true
  - name: arli-images
    type: arliai
    url: https://api.arliai.com
    api_key: "<ArliAI API key>"
    max_concurrent: 1
    max_image_pixels: 3000000
    max_wait: 600
    paid: true
image_models:
  arli-image:
    - backend: arli-images
      task: text2img
      model: "<exact checkpoint title from the image catalog>"
      arliai:
        endpoint: txt2img
        options:
          width: 1024
          height: 1024
          steps: 20
          cfg_scale: 6.0
          sampler_name: Euler
          seed: -1
```

`paid: true` chooses fallback priority and prevents LLM read-timeout failover;
it does not invent per-token/image prices for this subscription. The image type
does not force that flag, unlike per-task Meshy/Tripo and per-second RunPod.

In `/ui`, add both backends (same URL host, so they become one backend with two
types) and give each `max_concurrent` 1; the shared host cap is a host-level
setting that the console does not edit yet (it is kept by a store upgrade from an
old `concurrency_group`). For the
LLM backend, set **Models → context windows** to `*=32768`; do not enable
`serverless_only`, which requires token pricing. Create a media alias on the
ArliAI backend without a workflow JSON, then enter its exact **checkpoint** in
the alias editor. Discovery reads `/v1/models` for chat and
`/sdapi/v1/sd-models` for images. No account-specific model name is assumed.

Clients call the normal gateway APIs:

```bash
curl "$B/v1/chat/completions" -H "Authorization: Bearer $KEY" \
  -H "Content-Type: application/json" \
  -d '{"model":"arli-chat/<model id from /v1/models>","messages":[{"role":"user","content":"Hello"}]}'

curl "$B/v1/images/generations" -H "Authorization: Bearer $KEY" \
  -H "Content-Type: application/json" \
  -d '{"model":"arli-image","prompt":"a red apple on a wooden table","size":"1024x1024","response_format":"b64_json"}'
```

Native `/v1/generations` also supports this alias, synchronous or asynchronous,
with the usual job/result endpoints. The media Playground uses the same path.
Client `width`, `height`, `steps`, `cfg`/`cfg_scale`, `sampler`/`sampler_name`,
`seed`, `clip_skip` and negative prompt override alias defaults; explicit SDNext
names beat their short aliases. The checkpoint remains pinned by the alias.
One image per request (`n=1`, `batch_size=1`, `n_iter=1`); larger counts, image
edits/reference images and requests exceeding `max_image_pixels` are refused,
not silently ignored or resized. There is no upstream task polling or targeted
cancellation API: cancelling the gateway job does not promise the vendor stopped.
A lost generation POST answer is final and never submitted again.
See the [ArliAI API reference](https://www.arliai.com/docs/api) and
[image guide](https://www.arliai.com/docs/imggen).

### NanoGPT (text, image, 3D, TTS, video, embeddings)

Add **one `nanogpt` backend and one API key** for all six capabilities. Use
**`https://api.nano-gpt.com/api`**, without a trailing `/v1`: the gateway appends
endpoint paths. `https://nano-gpt.com/api` also works as a configured base, but the
[direct API host](https://docs.nano-gpt.com/api-reference/miscellaneous/api-hosts)
is recommended for larger uploads and longer-running calls. Choose model IDs
from the configured host's catalog. The direct host answers its catalogs slowly
(1–18 s, at times over 30 s measured), so NanoGPT discovery allows 60 s per catalog and
runs every 600 s.

| Capability | Gateway endpoint | Catalog filter |
|---|---|---|
| Text, including streaming | `/v1/chat/completions` | `?type=chat` |
| Embeddings | `/v1/embeddings` | `?type=embedding` |
| Decisions (System One) | `/v1/systemone` | `?type=decision` |
| TTS | `/v1/audio/speech` | `?type=tts` |
| Images | `/v1/images/generations`, `/v1/generations` | `?type=image` |
| Video | `/v1/generations` | `?type=video` |
| 3D, text or image input | `/v1/generations` | `?type=3d` |

```yaml
backends:
  - name: nano
    type: nanogpt
    url: https://api.nano-gpt.com/api
    api_key: "<NanoGPT API key>"
    max_concurrent: 2
    max_wait: 1800
    poll_interval: 5
```

The backend is always **paid**. `max_concurrent` covers text **and** media together;
no second backend or host-level cap is required. The job store starts for a
generation backend even without configured aliases.

In `/ui → Backends`, select `nanogpt`. Then open **Playground → Media** and select
a discovered model, grouped by backend and modality. **No alias or workflow is
required.** The form derives its task, choices, numeric bounds and reference
slots from the current model's metadata. For example, Qwen Image 2.1 Turbo
advertises three reference images, 1k/2k resolution and at most four outputs;
an explicitly text-to-image-only model has no reference uploads. Unadvertised
native controls can still be supplied through API `params`.
Structured native controls, such as MiniMax LoRA arrays, remain JSON through API
`params` or optional alias `options_json`; they are not turned into text-only form fields.
During a catalog refresh or discovery failure, the last successful media list
stays visible with the selected model and its fields. **Generate is disabled**
and the form explains the temporary unavailability; reload after discovery
recovers. This display-only snapshot never permits submission using stale metadata.

Discovered IDs are directly callable as `nano/<exact model ID>` (bare IDs also
route; `model_prefix: false` lists them bare). Optional media aliases retain
defaults and take precedence over same-named catalog IDs; their candidate block
is `nanogpt: {endpoint: images|video|3d, options: {...}}`. Their model field has
catalog suggestions instead of requiring an external ID lookup.

Legacy `nanogpt_media` config/store entries and alias blocks are migrated at the
boundary. Different account profiles and their secrets/caps are preserved, not
merged. A collision with an existing `nanogpt` name gets `-media` (then a numeric
suffix); the persisted mapping keeps that identity stable across old-config
reloads. Update old YAML to the unified type when convenient.
If a later old-YAML reload adds an account that conflicts with a saved migration
target, the reload is refused rather than redirecting existing aliases to that
account. Orphaned legacy alias references remain unroutable instead of binding to
an unrelated same-named backend.

Discovery publishes all six catalogs together: text `/v1/models?detailed=true`,
TTS `/v1/audio-models?type=tts&detailed=true`, `/v1/embedding-models`,
`/v1/images/models`, `/v1/video-models` and `/v1/3d-models`. Non-TTS music and
3D retexture-only entries are excluded. `chat_only`/`serverless_only` affect text
only; allow/deny filters apply across modalities. Text prices are already USD
per million tokens; embeddings use `per_million_tokens`. Character, image,
second and per-run prices are not converted into token prices or invented credits.

```bash
curl "$B/v1/chat/completions" -H "Authorization: Bearer $KEY" \
  -H "Content-Type: application/json" \
  -d '{"model":"nano/<text model ID>","messages":[{"role":"user","content":"Hello"}],"stream":true}'

curl "$B/v1/embeddings" -H "Authorization: Bearer $KEY" \
  -H "Content-Type: application/json" \
  -d '{"model":"nano/<embedding model ID>","input":["first text","second text"]}'

curl "$B/v1/audio/speech" -H "Authorization: Bearer $KEY" \
  -H "Content-Type: application/json" \
  -d '{"model":"nano/<TTS model ID>","input":"Hello","voice":"<model-supported voice>","response_format":"mp3"}' \
  -o speech.mp3

curl "$B/v1/images/generations" -H "Authorization: Bearer $KEY" \
  -H "Content-Type: application/json" \
  -d '{"model":"nano/qwen-image-2.1-turbo","prompt":"a ceramic lamp","n":2,"response_format":"b64_json"}'

curl "$B/v1/generations" -H "Authorization: Bearer $KEY" \
  -H "Content-Type: application/json" \
  -d '{"model":"nano/<video model ID>","prompt":"sunrise over a lake","params":{"seconds":8},"output":{"mode":"async"}}'

curl "$B/v1/generations" -H "Authorization: Bearer $KEY" \
  -H "Content-Type: application/json" \
  -d '{"model":"nano/wavespeed-ai/hunyuan-3d-v3.1-rapid","prompt":"a ceramic lamp","output":{"mode":"async"}}'
```

Media jobs use the usual `/v1/jobs/<id>` and result endpoints. Image models support
multiple outputs and the advertised reference slots `input_image`, `input_image_2` …;
single references use `imageDataUrl`, multiple references `imageDataUrls`. Where
advertised, video/3D accept `images.input_image`; video also accepts
`files.input_video` and `files.input_audio` (data URLs or downloadable URLs).
The Playground uploads and
retains these inputs. Choose model-supported controls only: alias defaults are
optional; `options_json` carries additional model-specific defaults, and native
client `params` override them. The model stays pinned. Explicit native
`guidance_scale`/`num_inference_steps` beat `cfg`/`steps`; video `seconds` is passed
to NanoGPT, not translated into workflow frames. The image shim retains quality,
output format and model-specific sizes; explicit `auto` reaches the provider, while
an omitted size or count leaves alias/provider defaults intact. Fractional/zero
counts, excess references and discovered count
limits are refused rather than silently changed. Multipart image references work
through `/v1/images/edits`; masks use native `params.maskDataUrl` instead.

For 3D models whose catalog omits the reference count, an alias's **3D image views**
control explicitly selects `front` or `front,back,left,right` (`mesh_views` in its
`nanogpt.options`). This publishes `input_image_front` and, for multiview,
`input_image_back`, `input_image_left`, `input_image_right`. The front is required;
missing other views are skipped. Uploads are sent in that camera order, regardless
of request-key order. An explicit catalog image limit is never overridden. Leave
the control blank to retain the catalog's numbered slots. This setting stays on
the gateway and is not sent as a NanoGPT generation parameter.
The 3D transport always sends the primary as `imageDataUrl`; multiple 3D views
add the complete ordered set as `images` (not the Image API's `imageDataUrls`).
See the [NanoGPT multiview studio](https://nano-gpt.com/studio/3d?model=meshy%2Fv7.1%2Fmulti-image-to-3d).

For Anima Verse, use separate `img2mesh` aliases for
`meshy/v7.1/image-to-3d` (single view) and `meshy/v7.1/multi-image-to-3d`
(multiview), with the corresponding view control. Pin native defaults through
**Model-specific defaults (JSON)**, for example:
`{"should_texture":true,"topology":"triangle","target_polycount":150000,"geometry_resolution":"standard","enable_rigging":false,"enable_animation":false}`.
These produce unrigged meshes; Anima performs local rigging in its separate step.
Native `params` can override generation defaults, not the alias's camera layout.

NanoGPT supports prepaid API usage without a subscription:
[pricing and balance top-ups](https://nano-gpt.com/pricing).
Mesh generation needs a positive balance sufficient for the selected variant.
The Meshy 7.1 catalog currently lists a textured, standard-detail, static result
at USD 1.44 for either image-input model; consult the live catalog before submitting.

Video and 3D share NanoGPT's submit/status transport; real task IDs and progress
are saved on the gateway job. GLB and additional delivered mesh/texture assets
become downloadable job artifacts, with the existing 3D viewer. CDN downloads
receive no API key; only the configured host's Sora content proxy is authenticated,
and its redirect is followed without credentials. Accepted or uncertain paid
submits are never re-created after poll/download failures. Cancelling a gateway
job stops waiting; it does **not** promise cancellation at NanoGPT.

Provider contracts: [Images](https://docs.nano-gpt.com/api-reference/endpoint/image-generation-openai),
[video submit](https://docs.nano-gpt.com/api-reference/endpoint/video-generation),
[unified status](https://docs.nano-gpt.com/api-reference/endpoint/video-status-unified)
and [3D model reference](https://nano-gpt.com/models/3d/wavespeed-ai/hunyuan-3d-v3.1-rapid).


### Venice (images, video, music, speech, transcription, embeddings)

Use one **`type: venice`** backend for the account. Chat keeps using the existing
OpenAI dispatch; typed discovery adds media and speech without aliases or workflows.
For an existing console-managed Venice chat backend, edit its type to `venice`,
keeping its name, URL and key. For a YAML-managed backend, change the existing
row's `type` instead of adding a duplicate account. Chat aliases retain their
backend-name references. Unrelated `openai` backends are not changed automatically.

```yaml
backends:
  - name: venice
    type: venice
    url: https://api.venice.ai/api     # NOT /api/v1; gateway adds /v1 paths
    api_key: "<Venice API key>"
    max_concurrent: 2                # shared by chat and media; always paid
    max_wait: 1800
    poll_interval: 5
```

Open **Playground → Media** and select a discovered model. Form choices, bounds,
reference slots and required inputs come from Venice's model metadata. Models
remain visible but disabled during a failed discovery refresh.

| Capability | Gateway API | Venice alias endpoint |
|---|---|---|
| Text | `/v1/chat/completions` and existing protocol bridges | chat alias |
| Embeddings | `/v1/embeddings` | chat-family routing |
| Image generation | `/v1/images/generations`, `/v1/generations` | `images` |
| Image edit, multiple references | `/v1/images/edits`, `/v1/generations` | `edit` |
| Image upscale / background removal | `/v1/generations` | `upscale` / `background-remove` |
| Video, including supported reference/upgrade operations | `/v1/generations` | `video` |
| Music / sound effects | `/v1/generations` | `music` |
| Speech-to-speech conversion | `/v1/generations` | `voice-changer` |
| TTS / reference-voice speech | `/v1/audio/speech`, `/v1/generations` | `speech` |
| Transcription | `/v1/generations` | `transcription` |

The rightmost values are for optional stored candidates:
`venice: {endpoint: video, options: {...}}`. Their `model` pins an exact discovered
ID. The direct form is `<backend>/<model ID>`; background removal instead uses the
explicit operation ID `<backend>/background-remove`, not a fabricated vendor model.
Voice-changer models appear only when the music catalog advertises
`model_spec.voice_changer`; other music models never route to that API.

Native requests use `params` for controls, `images` for named image-reference
uploads and `files.input_audio` / `files.input_video` for audio/video data URIs or
URLs. Inspect `GET /v1/generations/<backend>/<model ID>/schema` for that model's
exact fields. Video durations remain native seconds, not workflow frame counts.
The image shims translate `n`, `size` and output-format controls; Venice image
editing has **no mask channel**. Transcription produces a downloadable JSON/text
artifact, not an image preview. There is no separate public transcription route.

AI-Hub defaults Venice image generation and editing to `safe_mode: false`, including
direct model calls through `/v1/generations` and the OpenAI image shims. This overrides
Venice's native adult-blur default. An explicit alias option or request value wins;
use `params.safe_mode: true` on `/v1/generations` (or `safe_mode: true` in an image-shim
request) to enable blur. This does not disable model/provider content-policy rejections.

For a TTS model advertising `voice_cloning`, its media form accepts an optional
`input_audio` reference file. The gateway uploads it to `/audio/voices`, then uses
the returned handle for `/audio/speech`; a cloned reference and an explicit voice
handle are mutually exclusive. Venice currently expires these handles after seven
days. This cloud flow does not scp references to the provider.

Nine catalog GETs publish one complete snapshot. Legacy chat-only/serverless filters
apply to text, not to the dedicated media catalogs. Text and embedding USD token
prices are normalized from `model_spec.pricing`; character/second/image prices are
not misreported as token rates.

The console reads `/api_keys/rate_limits` to label Venice models without changing
their IDs: **`[C]`** uses API credits/account funds, **`[I]`** is included only when
the API account explicitly confirms no charge, **`[?]`** means billing is unknown,
and **`[mixed]`** depends on the selected backend/account. Chat suggestions retain
these signs when filtering by backend; media labels carry the same information.
These are **API account** indicators, not a list of models included in Pro web use.
Pro access in the Venice app must never be treated as unlimited free API usage.

Backends shows available bundled credits, USD cash and DIEM separately.
`BUNDLED_CREDITS` is returned in USD and displayed at Venice's published
**100 credits = 1 USD** rate; no initial/monthly allocation is assumed.
The balance query is optional: an unavailable or refused query changes the
indicator to unknown without taking otherwise healthy catalogs/chat offline.
See [API account balances](https://docs.venice.ai/api-reference/endpoint/api_keys/rate_limits).

Generation submits are never blindly retried. Queue IDs and private download URLs
are saved before polling; download requests carry no account credentials.
`/video/complete` and `/audio/complete` delete stored media and are called only
after validated bytes have been downloaded. Cancelling a gateway job stops local
waiting, **not the vendor job or its billing**.

Provider contracts: [model catalogs](https://docs.venice.ai/api-reference/endpoint/models/list),
[images](https://docs.venice.ai/guides/media/image-generation),
[video](https://docs.venice.ai/guides/media/video-generation),
[music](https://docs.venice.ai/guides/media/music-and-sound-effects),
[voice cloning](https://docs.venice.ai/guides/media/voice-cloning),
[transcription](https://docs.venice.ai/guides/media/speech-to-text).


### wiro.ai (chat + images, video, speech, music, transcription)

One **`type: wiro`** backend is one wiro project. Chat runs through wiro's
OpenAI-compatible LLM endpoint (`https://llm.wiro.ai/v1`, discovered with
`?limit=1000`); media runs as tasks on `https://api.wiro.ai/v1` (`Run` →
`Task/Detail` → output download). The media catalog (`Tool/List`, about 400 media
models) is read in full at discovery; each model lands on exactly one endpoint by its
wiro categories — `image`, `video`, `audio` (music, voice conversion), `speech` (TTS) or
`asr` (transcripts arrive as a text file).
Realtime and LLM rows are not media.

```yaml
  - name: wiro
    type: wiro
    url: https://llm.wiro.ai          # chat base; the task API is api.wiro.ai/v1
    api_key: "KEY"                    # or "KEY:SECRET" for a signature-auth project
    max_concurrent: 2                 # one cap for chat and media; always paid
    max_wait: 1800
    poll_interval: 3
```

`api_key` is `KEY` for a key-only project or `KEY:SECRET` for a signature project:
chat sends it verbatim as `Authorization: Bearer …`, the task API signs every call
(`x-nonce`, `x-signature` = HMAC-SHA256 of SECRET+NONCE keyed with KEY).

Media ids are `wiro/<owner>/<project>` (`wiro/google/nano-banana`) and are callable
without an alias. Request parameters are the model's own wiro parameters under the
gateway's snake_case names (`aspectRatio` → `aspect_ratio`, `negativePrompt` →
`negative_prompt`), listed by `GET /v1/generations/wiro/<owner>/<project>/schema` and
the Playground; wiro's
own ids are still accepted as params (and in `options_json`), and go out on the wire.
Image inputs use the same slot names as Venice/NanoGPT — `input_image`,
`input_image_2` … (`inputImage2` → `input_image_2`), named extras like
`input_image_last` / `input_image_mask` / `input_image_reference`; other files are
`input_audio`, `input_video`, … uploads. Two ids that would share a name keep wiro's ids.
wiro's catalog defaults for **controls** (selects, numbers, checkboxes) are sent
when the client is silent; its defaults for **files and prose** are vendor samples
and are never sent — a required prompt or input image without a value is a 400.
Unknown parameters are a 400 before anything is paid. `negative_prompt` maps onto a
model's `negative` control where it has no `negativePrompt`; the OpenAI Images shim's
`size` maps onto the model's `width`/`height` or a matching `aspect_ratio`, its `n` onto `samples`, and its other
generic keys (`quality`, `style`, …) are dropped when the model has no such control.

A submitted task is never re-submitted: a lost answer is final (the job names the
task). A refusal that created nothing (concurrency limit, code 96) may fail over; no
balance (code 97) marks the account out of credits. Only `task_postprocess_end` with
`pexit` `"0"` is success. Cancelling a gateway job sends `Task/Kill` (wiro does not
bill cancelled tasks). The job meta carries wiro's `totalcost` as `cost_usd`.

### LU Labs (LU Cloud — chat + images, video, speech, music)

One **`type: lulabs`** backend is one LU account (one credit wallet; API keys always
spend credits, also on the Hosted plan). Chat is OpenAI-compatible; LU streams by
default, so the gateway always sends `stream` explicitly. Media runs through LU's
create API: inputs are uploaded (`/v1/files`), the job is **quoted first** (free) and
booked with that quote as its `max_credits` cap, then polled and fetched from
`/v1/jobs/{id}/content` (the key is never sent to the redirect target).

```yaml
  - name: lu
    type: lulabs
    url: https://lu-labs.ai/api/inference   # gateway adds /v1 paths
    api_key: "lu_…"                          # Account → Cloud API keys
    max_concurrent: 1
```

| Endpoint | LU op | Inputs |
|---|---|---|
| `image` | `generate`, or `edit` when `input_image` is sent (`input_image_mask` optional) | prompt, `negative_prompt`, `size`, `seed` |
| `image-removebg` / `image-upscale` | `removebg` / `upscale` | `input_image` (+ `target_resolution` 2k/4k/8k) |
| `video` | `generate`, or `animate` when `input_image` is sent | prompt, `duration` (the model's published durations), `seed` |
| `video-lipsync` / `video-motion` | `lipsync` / `motion` | `input_audio` + `input_image` or `input_video` / `input_image` + `input_video` |
| `speech` / `music` | `tts` (optional `input_audio` voice clone) / `music` | prompt, `duration` (music) |

Ids are `lu/<model>` (e.g. `lu/flux-dev`); the OpenAI edits shim maps one image and
its mask onto `input_image` / `input_image_mask` (slot names as on every other
provider, so Playground uploads carry across). One job delivers one result (`n` must be
1). Every job carries a `client_request_id`: a lost answer to the booking call is
re-sent **with the same id** (LU answers with the job it already booked) — never a
new booking and never on another backend. A quote whose credits cannot be read books
nothing. The OpenAI shim's `quality`/`style`/`background`/`output_format` are dropped. Chat prices are credits, not USD: chat
cost in the stats stays 0 unless a `model_pricing` rule sets one. Cancelling a
gateway job asks LU to cancel the job; LU only cancels (and refunds) a job that is
still queued.


### Meshy.ai (cloud mesh generation)

A Meshy backend (`type: meshy`, <https://docs.meshy.ai>) serves **image → 3D**,
**multi-image → 3D** and **rigging** through the same `POST /v1/generations` API as a
ComfyUI mesh alias — same `input_*` labels, same image slots, same job endpoints. It is
always a **paid** backend: the scheduler reaches for it only when no unpaid backend is
free.

```yaml
backends:
  - name: meshy
    type: meshy
    url: https://api.meshy.ai
    api_key: msy_…              # Meshy dashboard → API
    max_concurrent: 4           # keep it ≤ your tier's concurrent-task limit (Pro: 10)
    # poll_interval: 5          # seconds between task polls
    # max_wait: 900             # cap for one task incl. Meshy's own queue
    # disconnect_grace: 30      # unreachability tolerated while polling a task
```

Register an alias on the Meshy backend in **Aliases › Media** (no workflow JSON) and
pick the endpoint: `image-to-3d` takes `images.input_image`; `multi-image-to-3d` takes
`images.input_image_front` (required) plus optional `input_image_back`,
`input_image_left`, `input_image_right` — the slot names of the Trellis2 multiview
alias, so a client can switch by changing `model` only. On those two endpoints an
upload under `files` is refused with a `400` (images belong under `images`) — `rigging`
is the endpoint that takes a file, see below.

Client params: `input_name`, `input_face_num`, `input_texture_resolution` (pixels →
2k/4k/8k), `input_texture_prompt`, `input_pose` (`a-pose`/`t-pose`);
`input_remove_background` and `input_no_fingers` are accepted and ignored.
`input_face_num` becomes Meshy's `target_polycount` **and turns the remesh pass on**
for that request. Its default is the alias's **target polycount** option (100–300000,
blank = none): set, it is applied to every request that omits the label (and shows up
as the param's `default` in the schema); blank, Meshy's own per-model default decides
the face count. Set it on any alias that **chains into a rigger** — Meshy's rigging
endpoint refuses a mesh above 300k faces, and a no-remesh humanoid came back at 70 MB
(measured 2026-09-02), which the hand-off then has to push through as base64. Textures,
PBR, texture resolution, topology, ultra mode, delivered formats and the preview
thumbnail are alias defaults set by the admin too.

The job records what was sent (`meta.request`), the Meshy task id and
`consumed_credits`; `/health` and the Backends tab show the credit balance together
with the age of that reading (`credits 120 (3m ago)`) and the same rolling fail-rate
the ComfyUI backends carry — a balance of 0 takes the backend **down** with that
reason. A failed Meshy task is final (Meshy refunds the credits); `402` (out of
credits) and `429` (tier's concurrent-task limit) fail over to the next candidate.
While a task is polled, a persistent `4xx` (three in a row, `429` excepted) fails the
job with that status named, while transport errors, `5xx` and `429` are tolerated for
`disconnect_grace` seconds (default 30) and then fail over. Cancelling stops the
gateway's job only — Meshy finishes the task and bills it.

**Cloud rigging (`Meshy-Rig`).**
The third endpoint, `rigging`, takes a **mesh** instead of an image: a `.glb` biped
under `files.input_mesh_path` (5 credits), and gives it Meshy's own skeleton. Register
it as its own alias — `Meshy-Rig`, task `mesh2rig` — and it works standalone on any GLB,
including one a local ComfyUI pipeline produced:

```json
{"model": "Meshy-Rig", "mode": "async",
 "params": {"input_name": "Held", "input_height_m": 1.8},
 "files":  {"input_mesh_path": "data:model/gltf-binary;base64,…"}}
```

Client params are `input_name` and `input_height_m` (float, default `1.7`);
`input_no_fingers` is accepted and ignored, and **none** of the image-to-3D options
apply. Delivered artifacts are `rigged.glb` — plus `rigged.fbx` when the alias's
*deliver formats* include `fbx`, the only two formats rigging knows — and, with the
alias option **animations**, Meshy's `walking.*` / `running.*` clips as extra results.
A missing file, or one that is not a binary glTF (sniffed by magic, so a renamed OBJ
is caught), is refused *before* the task is created and costs nothing.

A mesh result can be rigged in a separate request to a local ComfyUI rigger,
`Meshy-Rig` or `Tripo-Rig`. The caller downloads the result and submits it through
the rigging alias's normal `files.input_mesh_path` upload.

*Console note:* since Tripo joined, **one** schema-driven editor serves every cloud
alias, and its form posts to `/ui/mapping/cloud-update`. The Meshy-only
`POST /ui/mapping/meshy-update` route is **gone** — a saved script or bookmark against
it now answers `404`. Nothing changed for the form's field names, for a stored alias,
or for the public API.

### Tripo3D (cloud mesh generation + Mixamo rigging)

A Tripo backend (`type: tripo`, <https://developers.tripo3d.ai/en/docs>, **API V3**) is
the second cloud mesh backend and serves **image → 3D**, **multiview → 3D** and
**auto-rigging** through the same `POST /v1/generations` API as a Meshy or a ComfyUI
mesh alias — same `input_*` labels, same image slots, same job endpoints. Like Meshy it
is always **paid**: the scheduler reaches for it only when no unpaid backend is free.

```yaml
backends:
  - name: tripo
    type: tripo
    url: https://openapi.tripo3d.ai   # V3 only (V2 ends 2026-11-01) — the form pre-fills it
    api_key: tsk_…                    # Tripo console → API Keys
    max_concurrent: 4                 # keep it ≤ Tripo's per-account pool: 10 for the
                                      # H-series (v2.5/v3.0/v3.1) and for animation
                                      # tasks, 5 for the P-series — beyond it: 429
    # poll_interval: 2                # seconds between task polls (the docs' own advice)
    # max_wait: 900                   # cap for the WHOLE job — every task shares it
    # disconnect_grace: 30            # unreachability tolerated while polling
```

What is different from Meshy (none of it visible to a client):

- **Uploads instead of base64.** Tripo takes no inline bytes at all. Every image and
  every mesh is `POST`ed to `/v3/files` first and travels as a file token. Clients keep
  sending `images` / `files` exactly as before; the upload is the gateway's business.
- **Only GLB is native.** A generation task delivers `model.glb`, a rig task
  `rigged.<first deliver format>`. **Every other ticked format is its own convert task
  at 5 credits**, delivered as `model.<fmt>` / `rigged.<fmt>`. A convert that fails
  fails the job — a requested delivery must never silently shrink.
- **A free rig-check before every rig.** The `rig` endpoint first runs Tripo's
  0-credit rig-check; a mesh it calls unriggable ends the job *before* the rig's 25
  credits are spent, naming the rig type it did detect. The alias option **rig check**
  turns it off.
- **Mixamo-compatible skeletons.** The rig alias's **skeleton** option (`spec`) decides
  the bone names — `mixamo` by default, `tripo` for Tripo's own — and the job records
  it as `meta.rig_spec`, lifted to the job object's top-level `rig_spec` next to
  `rig: "tripo"` (the client spec's §3.1 field).
- **Animation clips by preset.** The rig alias's **animations** option is a list of
  Tripo preset names (`preset:walk`, …); each is a retarget task at 10 credits,
  delivered as its own artifact (`walk.glb`). A clip that fails or runs out of time is
  skipped with a log warning — never the rigged mesh, which is finished and paid for.
- **One `max_wait` for the whole job.** Rig-check, the main task, every convert and
  every clip share the backend's budget, so an alias with extra formats or clips needs
  a bigger one than a plain single-task alias.
- **Two rig models.** `v1.0-20240301` rigs **bipeds only** (90+ animation presets),
  `v2.5-20260210` all seven rig types (`biped`, `quadruped`, `hexapod`, `octopod`,
  `avian`, `serpentine`, `aquatic`; 16 presets). On a v1.0 alias the schema narrows
  `input_rig_type` to `["biped"]`, and a client that asks for another type has its job
  refused *before* the rig task is created (so no credits) instead of quietly receiving
  a biped skeleton.

Register a Tripo alias in **Aliases › Media** (no workflow JSON — endpoint plus admin
option defaults) and pick the endpoint: `image-to-model` takes `images.input_image`;
`multiview-to-model` takes `images.input_image_front` **plus at least one** of
`input_image_back` / `input_image_left` / `input_image_right` — Tripo refuses a
multiview job with fewer than two views, and the gateway refuses it before the upload;
`rig` takes no image at all, only the file `files.input_mesh_path`.

Client params:

| Param | Endpoint | Effect |
|---|---|---|
| `input_image` | image-to-model | the source image (required) |
| `input_image_front` (+ `_back` / `_left` / `_right`) | multiview-to-model | `front` required, at least two views in total |
| `input_mesh_path` | rig | the mesh as a **file** (`files`, not `params`) — binary glTF only, sniffed by magic |
| `input_face_num` | the two generation ones | Tripo's `face_limit`, clamped to 100 … the model's maximum (v3.1 1.5M, v3.0 1M, v2.5 500k, P-series 50k; 150k with `quad`) |
| `input_texture_resolution` | the two generation ones | pixels → Tripo's texture quality: ≤2048 `standard`, ≤4096 `detailed`, else `extreme` |
| `input_rig_type` | rig | overrides the alias's rig-type default — but only a type the **rig model** supports; anything else fails the job before the rig task is created (no credits), never a silent fallback to `biped` |
| `input_name`, `input_remove_background`, `input_no_fingers` | all | accepted and ignored (Tripo has no such field) |

`input_texture_prompt`, `input_pose` and `input_height_m` are **not** advertised for a
Tripo alias and are ignored like any unknown param — Tripo has no field for them, and
listing them would promise something the request builder never sends. Textures, PBR,
geometry quality, the face budget, quads, parts, orientation, compression, the
delivered formats and the preview thumbnail are alias defaults set by the admin.

**Cloud rigging (`Tripo-Rig`).** The `rig` endpoint takes a `.glb` under
`files.input_mesh_path` (25 credits after the free rig-check) and returns
`rigged.<format>` with the texture embedded. Register it as its own alias — `Tripo-Rig`,
task `mesh2rig` — and it works standalone on any GLB, including one a local ComfyUI
pipeline produced:

```bash
MESH="data:model/gltf-binary;base64,$(base64 -w0 Held.glb)"
jq -n --arg m "$MESH" '{model:"Tripo-Rig", mode:"async",
                        params:{input_rig_type:"biped"},
                        files:{input_mesh_path:$m}}' \
  | curl -s "$B/v1/generations" -H "Authorization: Bearer $KEY" \
         -H "Content-Type: application/json" -d @-
```

The job records the kind (`meta.cloud: "tripo"`), the primary task id
(`meta.cloud_task_id`), the endpoint, the body actually sent (`meta.request`), the
credits **summed over every task**, and `meta.tasks` — one row per billed task with its
`role` (`rig-check`, the endpoint, `convert:<fmt>`, `clip:<preset>`), id and credits, so
each one can be looked up in Tripo's own dashboard. A rig job additionally carries
`rig: "tripo"`, `rig_spec` (`mixamo` | `tripo`) and `rig_type` (what the rig-check
detected, else what was submitted). `/health` and the Backends tab show the credit
balance with the age of that reading and the same rolling fail-rate the ComfyUI backends
carry — a balance of 0 takes the backend **down** with that reason.

Errors: `403` + code `2010` (out of credits) and `429` (concurrency or request rate)
fail over to the next candidate, as do `5xx` and transport errors — including a failed
upload. Any other `4xx`, and a non-zero `code` in the response envelope, is Tripo's
verdict on the request and ends the job. While a task is polled, a persistent `4xx` or a
non-zero `code` (three in a row, `429` excepted) fails the job with that message named,
while transport errors, `5xx` and `429` are tolerated for `disconnect_grace` seconds and
then fail over. Cancelling stops the gateway's job only — Tripo has no cancel endpoint in
V3, so the task finishes and is billed.

The Tripo alias set this is built for (register them in **Aliases › Media**):

| Alias | Task | Tripo endpoint |
|---|---|---|
| `Tripo-Object` | `img2mesh` | image-to-model |
| `Tripo-Multiview` | `img2mesh` | multiview-to-model (front + ≥1 more view) |
| `Tripo-Humanoid` | `img2mesh` | image-to-model, `face_limit: 150000` |
| `Tripo-Rig` | `mesh2rig` | rig (`spec: mixamo`) |

### RunPod Serverless (ComfyUI workflows, pay per second)

A RunPod backend (`type: runpod`, <https://docs.runpod.io/serverless/overview>) runs the
**same ComfyUI workflows** as a `comfyui` backend on a Serverless endpoint: it costs
nothing while idle and bills per second of GPU time while a job runs (plus the cold
start). An alias may hold a local ComfyUI candidate and a RunPod candidate — both are
built from the same workflow, mapping, pins and LoRA settings; RunPod is always
**paid**, so the scheduler reaches for it only when no unpaid backend is free.

```yaml
backends:
  - name: runpod-image
    type: runpod
    url: https://api.runpod.ai/v2/<endpoint id>   # the id from the RunPod console
    api_key: rpa_…                    # RunPod console → Settings → API Keys (sent to api.runpod.ai only)
    # max_wait: 600                   # seconds of EXECUTION (counted from the first
                                      # IN_PROGRESS; also the endpoint's execution timeout)
    # queue_max_s: 300                # a job still queued after this long (no worker free,
                                      # e.g. no CUDA 13 host) is cancelled — free — and fails over
    # poll_interval: 2                # seconds between /status polls
    # cost_per_hour: 1.75             # $/h of the endpoint's GPU (RunPod's pricing page);
                                      # the job view then shows a cost estimate
    # disconnect_grace: 30            # unreachability tolerated while polling
```

Setup, once (the facet's fields are the same: **Backends → + New** or a backend's **+** → RunPod;
its url — the endpoint — must be typed, there is no default):

1. **Network volume** (AI-Hub can create and fill it; see [RunPod volumes](#runpod-volumes))
   in a datacenter that has the GPU you want and CUDA 13 hosts
   (`EU-CZ-1` or `EU-RO-1` at the time of writing), holding the model set under
   `models/<folder>/` (`checkpoints`, `diffusion_models`, `text_encoders`, `vae`, `loras`,
   …, the same tree as `ComfyUI/models`). The worker reads it at `/runpod-volume/models`.
2. **Private worker repo.** The worker image is built by RunPod from a private GitHub
   repo, never from this one. Fill it with `ops/runpod/sync.sh <checkout of that repo>`
   (copies the build context, writes `worker.json` with the version every job reports),
   commit and push it, then `gh release create v<N>` — the release starts the (billed)
   build through RunPod's GitHub integration.
3. **Serverless endpoint** from that release: GPU of your choice, **allowed CUDA
   versions ≥ 13.0** (the image's torch needs it), the network volume attached, max
   workers ≥ 1. RunPod scales an endpoint with no traffic to 0 workers after 7 idle
   days; the backend then shows DOWN with that reason — raise max workers again.
4. **Backend + Probe + alias.** Add the backend with the endpoint url and your API key,
   then press **⚡ Probe** in the backend list: one cold-start job reads the worker's
   nodes, models and LoRAs (and smoke-tests the image on a real GPU). The result is
   stored; models, LoRAs and the mapping editor's widgets come from it, so probe again
   after every new worker release. Finally add the backend as a candidate to a media
   alias (**Aliases › Media**) — an existing ComfyUI alias works unchanged.

Behaviour worth knowing:

- **Nothing is billed twice.** A job that may still be running at RunPod is never re-run
  elsewhere: on a timeout, a lost connection or a cancel the gateway sends `/cancel` and
  only a confirmed end allows a failover; a lost answer to the submit ends the job (the
  orphan stops by its own ttl) and the job row says so. A job that finished while the
  gateway was giving up is delivered. After a gateway restart, running RunPod jobs of
  interrupted rows are cancelled.
- The job view shows the RunPod job id, queue + cold-start time, execution time, the
  worker version and — with `cost_per_hour` — a **cost estimate that is a lower bound**:
  boot, model load and the endpoint's idle timeout are billed too.
- Fail rate, the execution-fault quarantine and `/health` (`runpod`: idle/running
  workers, queue, probe state) work as for ComfyUI backends.
- A backend named like a `comfyui` backend is refused (alias candidates name their
  backend by name).

Milestone 1 limits: files travel **base64 inside the request/response** — all inputs
together ≤ 9 MB, outputs ≤ 7 MB (images and small files; larger ones fail with a message
naming the limit); **no 3D, no video**; one workflow image profile (Qwen-Image 2.1
nodes); the cost figure is an estimate only.

### RunPod volumes

AI-Hub can create, grow and fill a RunPod network volume with the models needed by
its referencing backends' media aliases. Several backends can share one volume;
a backend with a `volume` selected routes an alias only after its models are ready.
Blank `volume` keeps the ungated Serverless behavior.

1. **Server → API Keys:** save the **RunPod** account API key and **RunPod S3** access
   id (`user_…`) plus secret (`rps_…`). They are encrypted and never displayed again;
   blank keeps a saved key, clear removes it. The account key also backs a RunPod
   backend with an empty `api_key`.
2. **Backends → (the RunPod backend) → its RunPod tab → Create a volume** (below the
   facet's form): choose a name, S3-capable datacenter, start size and growth ceiling.
   AI-Hub creates `aihub-<name>` and shows its id; the volume's card and form then
   stay in that tab. A volume no backend uses is named above the backends table.
   Removing the facet never deletes or changes its volume.
3. Attach that volume to your Serverless endpoint in RunPod, then select it in the
   backend editor's **RunPod → volume** field. Endpoint/image/template provisioning
   remains manual until M2b; several AI-Hub backends may reference the same volume.
4. Add the backend to the media aliases that need the models and press **Sync now**.
   Configure the URL catalog / LAN share under **Server → Models**. URL files download
   on the endpoint; LAN-only files stream from the share via S3. The card's checklist,
   sync table, source badges and progress explain what is missing or blocked.

Volumes live in the store setting `runpod_volumes`:

| Field | Meaning |
|---|---|
| name | Identity matching `[a-z0-9-]{1,40}`; no rename. |
| `datacenter` | S3-capable DC selected in the form; fixed after creation. |
| `size_gb` | Start size, 10…4000 GB; read-only after creation. The card separately shows the current, possibly grown size. |
| `max_size_gb` | Required automatic-growth ceiling, start size…4000 GB; after growth it cannot fall below the current size. |

Supported DCs: `EU-RO-1`, `EU-CZ-1`, `EUR-IS-1`, `EUR-NO-1`, `US-CA-2`, `US-GA-2`,
`US-IL-1`, `US-KS-2`, `US-MD-1`, `US-MO-1`, `US-MO-2`, `US-NC-1`, `US-NC-2`,
`US-NE-1`, `US-WA-1`. The backend field `volume` must name a configured volume.
`runpod_volume_state` is controller-owned persisted state, including the actual size,
volume/job/upload ids and accumulated sync costs.

All actions are POSTs. **Sync now** requests another round, clears transfer failures
and URL fallbacks for paths without an active writer, and retries size/hash lookups; if a saved volume has
vanished from two lists, recreation requires confirming that a new empty volume will
be billed. **Delete unknown** deletes only checked files after confirmation.
**Delete volume** requires its name typed and no referencing backend, including
disabled ones; pending writers must be settled. A never-created volume's delete
removes its config and saved state. A volume confirmed deleted outside AI-Hub can
also be removed without a RunPod DELETE. Existing-volume growth/deletion verifies ownership
against a fresh RunPod list; a lost create answer is adopted on the next round.

Volumes only grow. Capacity pressure first prunes unneeded manifest-owned files,
then grows within the ceiling; unknown files are never automatically removed. A need
above the ceiling blocks the affected aliases with a readable reason. Completed or
blocked transfers do not add to growth needs. Partial `.gw-part` downloads count
toward used space and subtract from that file’s remaining growth need; they appear
under unknown cleanup, and active writers protect their parts.
Billing is by **provisioned size**, estimated at **$0.07/GB/month**: deleting files does not lower
that charge. The card shows monthly volume cost and cumulative fetch execution cost
(`execution_ms / 3.6e6 * cost_per_hour`), an estimate that excludes cold-start/idle
charges. Fetch jobs normally batch up to 20 GB and 50 files; a larger file goes alone.
Downloads get a separate execution budget based on bytes, from ten minutes up to
four hours. If HEAD cannot determine the size, the file goes alone with a four-hour
budget and its completed size is verified through S3. The worker requires the
network volume to be mounted before fetch/link work. It skips already published
files at the expected size. Size-less downloads start from zero and require a
response length or sha256; announced response lengths are checked before publishing.
Interrupted sized downloads retain their partial bytes for resume; a stale range
gets one fresh download attempt within the job.

For gated Hugging Face downloads, set **`HF_TOKEN` in the endpoint environment**;
it never travels in a job input. Until M2b this is manual. Three per-item failures
or a final item error trigger fallback to a LAN copy; job/queue failures back off
without consuming item retries. After a job-level failure, S3 checks salvage any
files already published. Three consecutive job-level failures pause URL fetching
until **Sync now**; LAN streams continue. Item results reset this persisted counter,
and endpoint failures do not trigger LAN fallback. The card shows the last scrubbed
error, including an unattached mount. A failed HEAD still allows a worker download.
Without a LAN copy the file blocks and the checklist explains the problem. The
AI-Hub HF token is used only for the preliminary size HEAD to HF hosts, while the
worker uses its endpoint token for downloads. Saved jobs/uploads are recovered before
new transfers after restart, and transient sync errors back off while retaining the
last good routing snapshot. Each completed file/batch refreshes alias readiness
immediately; remaining uploads proceed one unit per tick. Offline or blocked volumes
show **waiting** and stop live polling. Lost submit answers reserve their paths
across restart for the download budget plus queue time and a safety margin; expired
job results are logged and shown on the card.

### Generation aliases + mapping

A **generation alias** (the `model` of a generation request) maps to an ordered
list of candidate backends. Each candidate carries the **workflow** (a ComfyUI
**API-format JSON**) and a **mapping** that binds logical params to concrete
workflow nodes+fields:

```yaml
image_models:
  "flux":
    - backend: gpu-3090
      task: text2img
      workflow_json: { … }          # the ComfyUI API JSON (owned by the gateway)
      mapping:
        prompt:          { node: "6", field: "text" }
        width:           { node: "5", field: "width" }
        seed:            { node: "3", field: "seed" }
      fixed:                          # pinned node values (models, switches, …)
        - { node: "4", field: "unet_name", value: "flux1-dev.safetensors" }
```

The mapping is **convention-free** — it works with any workflow regardless of node
naming. (An auto-detect heuristic pre-fills it for templated workflows; the
explicit mapping always wins.) In practice you author all this in the **Aliases**
tab of the console rather than by hand: paste the ComfyUI API JSON, the gateway
owns it, auto-suggests the mapping, and gives you discovery-fed dropdowns.

Key mapping concepts:

- **Workflow + mapping are backend-independent** (shared across an alias's
  candidates). Only **Pinned values** are per-backend (one tab per backend), so
  the same alias can use a different checkpoint on each GPU while looking
  identical from outside. A request param that targets a pinned node/field is
  **ignored** — a pin is authoritative; the API can't override it.
  Enum pins (sampler, pipeline type, resolution, etc.) offer the backend's
  `/object_info` choices even on non-loader nodes; numeric choices remain numbers
  on save, including zero. Unlisted saved choices stay selected and marked stale,
  never silently replaced. A backend that cannot answer borrows the available
  candidate's definitions, as with model dropdowns.
- **Boolean workflow controls.** The Media Playground renders mapped boolean
  defaults as explicit `true`/`false` choices and submits real JSON booleans.
  A disabled option stays `false`, not the truthy string `"False"`. String-valued
  workflow fields keep their text, even when it happens to be `"false"`.
- **🎲 random values.** Every integer pin and integer request field has a
  `🎲 random` box (`random: true` on the `fixed` / `mapping` entry). A random pin is
  drawn fresh per job on every backend (its stored value is ignored, requests still
  cannot override it); a random request field is drawn unless the request sends a
  value. A field named or labelled `seed` is drawn that way without the box. All
  draws use `0..2³¹-1`, the range every common seed widget accepts (Trellis2 nodes
  refuse more than `0x7fffffff`), and the job summary lists each drawn value under
  `random` (`{"34.seed": 1234}`) so a good result can be reproduced.
  **→ Send to Playground** on a job fills in those drawn values (the seed included)
  next to the sent params, so the next Generate runs with the same seed (a 🎲 pin is
  still drawn fresh — requests cannot override it). In the Media Playground a
  drawn field (🎲 or the seed) starts blank with a `🎲 random` placeholder instead
  of the workflow's value: blank is drawn per job, a typed value is sent as is.
- **Mask slots.** An image slot can instead be the **mask** of another image slot
  (Aliases editor: `mask for →` next to the slot; stored as `role: "mask"`,
  `mask_for: "<param>"`). The hub's mask contract is the same for every model: a PNG,
  **white = change, black = keep** — the hub scales it to the source image and converts
  it to the target's own convention. `GET /v1/generations/<alias>/schema` marks such a
  slot with `"role": "mask", "mask_for": "<source slot>"`; the Media Playground then
  offers a brush on the source image. A `LoadImageMask` loader is never a mask by itself
  (its default channel is alpha — an opaque black/white PNG reads as an empty mask);
  inpaint workflows read the mask via `LoadImage` + `ImageToMask(red)`. Cloud catalog
  models (`input_image_mask` / `mask_image`) carry the role only where their
  convention is verified (`maskedit.MASK_CONVENTIONS`); others stay plain image slots.
- **Phone view** (`/ui/m`, linked as "📱 Mobile view" on narrow screens): Create and
  Jobs for image models with only prompt, negative prompt, format, seed, magic prompt
  and the image slots; photos are shrunk to 2048 px in the browser, the mask is painted
  full-screen (one finger paints, two fingers zoom), results show one below the other
  with Continue editing. Same login, same jobs and kept uploads as the desktop console.
  Installable as a web app ("Install app" / "Add to Home Screen"); Android Chrome
  installs only from HTTPS, or over HTTP with the chrome://flags entry "Insecure
  origins treated as secure" set to the hub's URL.
- **Image input slots** (a `LoadImage` / `LoadImageMask` node) become file-upload
  request fields. The Aliases media editor picks one of three behaviours per slot for a
  request that sends no image:
  - **`8×8 if empty`** (default) — the loader gets a black 8×8 placeholder.
  - **`required`** — the slot is left empty so ComfyUI errors clearly when a needed
    image/mask is missing (inpaint).
  - **`disable branch if empty`** — the loader node is removed together with the
    **dead branch behind it**: every node that declares that input **required** in
    `/object_info` cannot run and is removed too, transitively; a node whose socket
    is **optional** keeps running without the image. Nothing to configure — it
    follows the workflow. Example (`img2mesh-trellis2_multiview`): leaving
    `input_image_back` empty drops the back loader *and* its
    `Trellis2PreProcessImage` (whose `image` is required), while the multi-view
    generator's optional `back_image` is simply unwired and the mesh is built from
    the remaining views. If the branch would take the alias's **output node** with
    it (e.g. the *front* view, which the generator requires), the job is refused up
    front naming that slot, instead of submitting a workflow that cannot deliver.
    Removed nodes are listed as `disabled_nodes` in the job's parameter summary.

    Next to the dropdown, **`also bypass`** takes extra node ids (comma separated)
    for the same empty slot. The cascade only takes what *requires* the image, so a
    node sitting in the **main path** with an optional image socket survives it and
    then runs on nothing — an apply/switch node that exists solely for that image.
    Listed here, such a node is **bypassed** instead (ComfyUI mode 4: its consumers
    reconnect to its same-typed input), so the path behind it stays connected —
    pruning it would cut that path, which is why this is bypass and not prune. The
    ids join the backend's own **Bypass** list for one pass and show up together
    under `bypassed` in the job summary. Only stored for `disable branch if empty`.
- **Numeric fields** (strength, steps, cfg) render with `min`/`max`/`step` pulled
  live from `/object_info`.

### Independent mesh, shrink and rigging jobs

Each generation request runs one alias and delivers that alias's output. To shrink
or rig a generated mesh, the caller downloads the desired result and submits a
new request to `mesh-shrink`, `mesh-shrink-quad`, `mesh-rig-unirig`, `mesh-mia`,
`Meshy-Rig` or `Tripo-Rig`, using the normal `files.input_mesh_path` upload.
Parameters belong to the requested alias; they are not forwarded to another job.
Each request has its own job id, scheduling, cancellation and cloud billing.

When using an FBX rigger, the caller must retain the mesh job's texture files and
bind them to the rigged asset as needed: separate jobs do not merge their results.
Cloud rigging deliveries carry `rig: meshy` or `rig: tripo` and follow the vendor's
conventions without local texture normalization or rig validation.

**UniRig on Ampere GPUs (verified on RTX 3090).** Use the official, matched
[`spconv-cu126==2.3.8`](https://pypi.org/project/spconv-cu126/2.3.8/) and
[`cumm-cu126==0.7.11`](https://pypi.org/project/cumm-cu126/0.7.11/) wheels in
UniRig's isolated environment, with a backend pin on `UniRigLoadModel.precision`
set to `fp16`. `auto` selects BF16 on an RTX 3090, which this spconv pair does
not support. These wheels do not depend on the PyTorch binary; ComfyUI's
CUDA-13 torch environment need not be downgraded.
For a rebuild, remove `cumm` and `spconv` from the node pack's
`nodes/comfy-env.toml` `[cuda].packages` and pin the two official packages in
`[pypi-dependencies]`. Uninstall the old `cumm`/`spconv` distributions before
installing the replacements: both package families own the same import paths.
The CUDA-13 `cuda-wheels` builds tested on 2026-10-13 omitted native `sm_86`
kernels and failed NVRTC compilation with incompatible bundled TensorView/CCCL
headers (`cuda/std/cassert`); merely installing more CUDA headers was not enough.

Example Meshy aliases (register them in **Aliases › Media**):

| Alias | Task | Meshy endpoint |
|---|---|---|
| `Meshy-Object`, `Meshy-Multiview` | `img2mesh` | image-to-3d / multi-image-to-3d |
| `Meshy-Humanoid` | `img2mesh` | image-to-3d, `pose_mode: t-pose` |
| `Meshy-Humanoid-Multiview` | `img2mesh` | multi-image-to-3d, `pose_mode: t-pose` |
| `Meshy-Humanoid-Cloud` | `img2mesh` | image-to-3d, `pose_mode: t-pose` |
| `Meshy-Rig` | `mesh2rig` | rigging |

### Standalone ComfyUI face-texture workflow

[`ops/comfyui-face-texture/`](ops/comfyui-face-texture/) contains an optional
`FaceTextureOnly` custom node and a **frontend workflow**, not just API JSON.
Copy that directory into ComfyUI's `custom_nodes/ComfyUI-FaceTextureOnly`,
run `bash install-worker.sh` there, and restart ComfyUI when its queue is idle.
The installer uses a separate Python 3.12 CPU environment; it does not change
ComfyUI's Python/torch packages. Python 3.12 or `uv` is required.

Open `workflows/face-texture-only.json` in ComfyUI, upload the original
static textured Trellis GLB and its matching frontal RGB image, then Run.
The graph shows the source model, reference image, texture node, corrected
3D viewer, before/after image and `SaveGLB` output (`3d/FaceTextureOnly_*`).
Replace the example input filenames with your own uploads.

The node detects and registers the face anew, then projects the photograph
only onto visible face triangles with feathered skin/hair masks. Original
positions, UVs, triangle winding and embedded images remain unchanged;
a private face material prevents shared UVs from recoloring the body.
It does not improve geometry or recover details absent from the photograph.
The source must have one unskinned, opaque, uncompressed mesh primitive with
embedded PNG/JPEG textures. This is a standalone ComfyUI tool:
**no AI-Hub alias is registered or modified, and no Anima integration is added.**

### LoRAs

LoRAs are first-class:

- **Pinned LoRA** — a `fixed` binding on a LoRA-loader slot; the API can't change it.
- **Dynamic LoRAs** — the client sends `lora_1`, `lora_2`, … (+ optional
  `strength_N`). The gateway **cascades** them into the next *free* slots of the
  workflow's LoRA stack, never overwriting a pinned/occupied slot — so a client
  needn't know which slot is reserved.
- **LoRA-aware routing** — a backend that lacks a requested LoRA is dropped from
  the candidate set (decided over all candidates incl. busy, so the request parks
  for the backend that has it rather than spilling to one that doesn't). A LoRA
  installed on no backend is ignored (the normal ordering decides). An explicit `backend`
  pin is never overridden.
- **`GET /v1/generations/{alias}/loras`** returns the LoRA filenames valid for an
  alias (`loras`, the union installed across its backends — for building a correct
  picker) and `items`: per LoRA its **trigger words** and where they come from —
  `{name, status, trigger_words, curated, civitai: {trained_words, model_id, version_id,
  model_name, version_name, base_model, url, fetched_at}, sha256, pair}`. `status` is
  `curated` (an operator list, Input & Routing → LoRAs, wins — also when empty),
  `civitai`, `not_on_civitai`, `pending` (not determined yet; `error` says why),
  `not_on_share` (the LoRA exists only on a backend) or `unavailable` (no LAN model
  share configured). The words are looked up on Civitai by the sha256 of the file on the
  LAN model share, in the background — only the hash leaves the gateway, and **the
  gateway never inserts them into a prompt**: the client builds the prompt. When the
  alias's workflow has high and low LoRA stacks, a pair half's `trigger_words` include
  its counterpart's (`pair` names it). `GET /v1/generations/{alias}/loras/{name}` returns
  one item.

### Jobs & TTL

Every generation is a **job**: SQLite metadata + on-disk artifacts under
`jobs/<id>/<n>.<ext>` (**image, video, or audio** — the artifact's kind/mime flow
through the API and the console), lifecycle `queued → running → done|failed`,
retrievable by id until its TTL (default 24 h), then pruned. The job also keeps
its **inputs** (prompt, params, reference images) so it stays inspectable in the
**Media Jobs** tab. A finished media job also leaves a compact **history** row that
outlives the TTL by far: `jobs.history_days` (default 365, 0 = forever; Server →
Restart → *history days*) keeps its prompt and parameters, seed, LoRAs, pinned values,
`workflow_sha` / `pins_sha`, error and attempts, the sha256 + size of every input and
output, and a 256 px WebP thumbnail of the first image result — no artifacts. Prompts are
user content: they are kept as long as `history_days` says, not as long as the TTL. A running job can be cancelled (`POST /v1/jobs/{id}/cancel` or the ✕ button),
which interrupts the ComfyUI prompt to free the GPU. On a restart, any job left
`running`/`queued` is reconciled to `failed`. An admin can **hand over** a finished
media job to a user (job page → *Hand over to* → user): the job's owner becomes that
user, who fetches it via `GET /v1/jobs/{id}` with their own key; its expiry is extended
to at least the default TTL from the handover.

### Hosts & VRAM policy

Backends group by the physical box (host) they belong to — each row of the Backends
table is one, its services (facets) under it; shown in `/health` too. A facet stays in
the backend it was created in, and the per-host label and flags below are stored on the
backend (its **General** tab; the four flags appear there once it has a ComfyUI facet).
Per host, four flags decide who may use its GPU and when ComfyUI's VRAM is freed.
ComfyUI never releases its model cache by itself, so the gateway does:

| Flag | Default | What |
|---|---|---|
| `comfy_free_before_job` | **on** (every ComfyUI box) | At claim time, when the job's **model set** differs from what the box holds, `POST /free` is awaited **and watched** (`/system_stats` VRAM, re-posted every 2 s) before the prompt goes out. The model set is what the workflow's loader nodes name after pins/mapping/LoRAs — two aliases on one model keep the cache, a mapped model change under one alias frees. Needed even on a dedicated box: a node that runs in its own process (rigging, Make-It-Animatable) cannot share ComfyUI's cache and OOMs on it. |
| `comfy_free_after_job` | on **iff shared** (an LLM and a ComfyUI backend on one GPU) | `POST /free` when a job ends, so the next llama-swap load does not abort on VRAM ComfyUI still holds. Skipped while another job runs there, and when the queued job the scheduler will hand this box next wants the model set it just ran. |
| `avoid_llm_during_media` | on | Chat candidates on a box with a running media job sort **last** (never dropped). |
| `llm_unload_before_media` | off | `GET /unload` on the box's llama-swap backends before a media job. |

Defaults come from one table (`scheduler.HOST_FLAGS`); only a non-default value is
stored per host. A gateway restart counts the VRAM as unknown (it never empties
ComfyUI's cache), so the first job after one frees.

### Two ways to call it

- **OpenAI Images API** (for OpenAI image clients):
  - `POST /v1/images/generations` — JSON, text→image. Bonus: LocalAI-style
    `ref_images` (base64/URL list). Extra keys pass through as workflow params.
  - `POST /v1/images/edits` — multipart; `image` file(s) map positionally onto the
    workflow's image slots. The OpenAI `mask` (transparent = edit; an opaque
    black/white mask is read white = edit) goes into the alias's **mask slot** when it
    has one (`role: mask`, e.g. the `… Inpaint` aliases, verified cloud models), else
    into the next positional slot. Other form fields are workflow params; `"true"` /
    `"false"` reach a boolean widget as real booleans. `response_format` = `url`
    (job-result URL, needs the Bearer key to fetch) or `b64_json` (inline).
  - Both answer `data[]` with media only (`url`|`b64_json` + `mime`). When the
    workflow writes a text result — the prompt a magic-prompt node actually used
    (`use_magic_prompt`), or the raw prompt with it off — every entry carries it as
    `revised_prompt`; no text result → no field.
  These are **synchronous** and block until the image is ready (and **park** if
  the backend is busy rather than `503`-ing).
- **Native job API** — `POST /v1/generations` with `{model, prompt, mode, params}`.
  `mode: "async"` returns `202 {job_id}`; poll `GET /v1/jobs/{id}` and fetch
  `GET /v1/jobs/{id}/result/{n}`. `mode: "sync"` blocks and returns inline.
  Files ride along in their own fields, keyed by param or label: `images:
  {param: base64|data-URI|URL}` for image slots, `files: {param: …}` for any
  other file input (a mesh to shrink/rig). A `files` entry is uploaded into the
  input dir of whichever backend runs the job — after parking and across
  failover — and the param gets that file's absolute path, so a client never
  needs a path on a backend; on a cloud backend it rides in the request
  instead (Meshy embeds it as a `model_url` data URI, Tripo uploads it to `/v3/files`
  and sends the token), so no path exists. The bytes are not kept as a job input.
  Unlike `params`, `files` is strict: unknown key or unreadable value → `400`,
  over 64 MB → `413`. Naming a backend PATH for such a file field in `params`
  instead is admin-only (`400` for a user key, unless the admin ticked *client may send
  a backend path* on that field in the Aliases media editor — `client_path: true`). A file
  field ticked *required* in the same row (`required: true`, advertised as
  `files[].required` in the schema) refuses a request that sends neither the file nor a
  backend path for it with `400`, before any job exists. A file
  field is one whose name ends in `path` (`input_mesh_path`) or whose workflow field is
  a file field, and only a value that names a file (`/`, `\`, `~` or an extension) is
  judged — `mesh_format: glb` is a setting, not a path. And a list or object is never accepted as a mapped
  `params` value, nor as `prompt`/`negative_prompt` (`400`; in ComfyUI's API format a
  list is a link between nodes).
- **`GET /v1/generations/{alias}/schema`** self-describes an alias in three lists:
  `params`, `images` (loader slots with their empty behaviour) and **`files`** — the
  uploads that are not images. A ComfyUI alias lists its mapped mesh params there
  (`required: false`; the same input can also be named as a backend-side path in
  `params`), a Meshy or Tripo rigging alias lists
  `{"name": "input_mesh_path", "required": true, "accept": ["glb"]}`. When configured on
  the alias (in **Aliases › Media** or on the stored candidate dicts, up to 20,000
  characters each), the schema also carries **`guide`** (free-form prompt/authoring
  instructions) and **`prompt_template`** (a starter prompt template; the gateway never
  rewrites prompts itself), and `GET /v1/models` (plus `GET /v1/models/{id}`) flags
  guided generation aliases with `"has_guide": true`. In the **Media** and **Voice**
  Playgrounds, `guide` appears as a collapsible *Anleitung* block under the model picker
  and `prompt_template` adds a *Vorlage einfügen* button that fills the prompt/text
  field. It is the
  machine-readable source of truth — a client builds a valid request from it without
  out-of-band docs. `{alias}` may be a catalog id with slashes
  (`/v1/generations/wiro/google/nano-banana/schema`); `/loras` takes the same ids.
- **Prompt length limit.** The schema carries
  `prompt_limit: {"max_chars": 1500, "unit": "characters", "status": "known",
  "candidates": [{"backend", "model", "max_chars"}]}` — the **strictest** limit over
  every candidate the alias may run on (a failover onto the strictest one would refuse
  the prompt too). `status` is `known` (every candidate states one), `partial` (some)
  or `unknown` (`max_chars: null`). Every media entry of `/v1/models` (and
  `GET /v1/models/{id}`) carries the same number as **`prompt_max_chars`** (`null` =
  unknown). Today only Venice states a limit (its catalog's `promptCharacterLimit` /
  `prompt_character_limit`); ComfyUI workflows and the other vendors are `null`. The
  gateway never shortens a prompt: a longer one is refused with `400` before any job
  exists, naming both numbers (`Venice prompt is too long: 1551 characters, the model
  allows at most 1500`) — the client shortens.

**Playground.** In the console's **Media** playground a mesh parameter takes a real
file (glb/gltf/obj/fbx/stl/ply — sent as `files`) or, as before, a path that already
exists on the backend; when both are filled the upload wins. Every upload field —
image slot or mesh param — can alternatively take an **artifact of an earlier job**
from a dropdown (results and stored reference images of the 60 most recent media
jobs), so rigging the mesh a previous job produced needs no download/upload detour.

**Input isolation (guarantee).** Every file the gateway uploads into a backend
(`images`, `files`, chain hand-off meshes) is named per job —
`gw_<job id>_<param>.<ext>` — so **no two jobs ever share input state**, not
across aliases, not across clients, not on the same backend. This is a
correctness requirement, not tidiness: ComfyUI opens an input file when the
prompt *executes*, not when it is submitted, so a name two jobs can both write
is a window in which one job's reference image is silently swapped for
another's. An upload that fails now **fails the job** instead of running on
whatever bytes were already there. After a clean success the job's input files
are overwritten with a 72-byte placeholder (ComfyUI has no delete-input API), so
they do not accumulate; after a timeout or cancel they are left alone, because
the prompt may still be running. The one deliberately shared input file is
`gw_placeholder.png`, the 8×8 filler for empty slots — its content is constant,
so overwriting it can mix nothing up. Job inputs are recorded with their
**sha256** (`input_images[].sha256`, same as `results[]`), so a client can prove
which bytes a delivered artifact was made from.

See [docs/anima-versa-integration.md](docs/anima-versa-integration.md) for a full
client-integration walkthrough.

**Post-img2mesh face texture correction:** the separate
`mesh-face-retexture_api.json` workflow takes the original GLB via
`files.input_mesh_path` and its matching RGB photo via `images.reference_image`.
Register it as a new `GLB-Face-Retexture` (`mesh2mesh`) alias before use; existing
aliases are unchanged. Run it before rigging, not on normal maps or already-rigged
meshes. It preserves geometry rather than generating a new face or mesh.
See [the concrete Anima-Versa handoff](docs/anima-versa-face-retexture.md)
for authenticated downloads, the async request, supported GLBs and installation.


---

## Managed hosts (Thunder Compute; RunPod later)

A **managed host** is a GPU machine rented on demand that the gateway **starts and
stops** for you — image, 3D mesh, video or LLM work on a big GPU for an evening, without
paying for it around the clock. The machine and what runs on it are two levels:

- the **host** carries the **provider** — the company whose API creates, snapshots and
  deletes the machine (today **Thunder Compute**, <https://www.thundercompute.com>;
  RunPod is planned and plugs into the same seam) — and its options (what to rent);
  the provider's **API token** is entered once per provider, not per host;
- **backends attach to it** by naming it as their `host`. The backend keeps its own
  type: a `comfyui` backend is set up, started and model-synced fully automatically; an
  `openai` backend (vLLM, llama-swap, any OpenAI-compatible server) brings a **setup
  script** and a **start command**. **One VM can carry several services** — e.g. one
  ComfyUI plus a vLLM.

For every attached backend the gateway then:

- reaches the service **only through one SSH tunnel** it supervises — an ssh
  ControlMaster with one forward per service
  (`127.0.0.1:<local port>` → `127.0.0.1:<remote port>` inside the VM), so the backend's
  URL is `http://127.0.0.1:<local port>` and the ordinary adapter does everything else
  (discovery, jobs, watchdog, VRAM policy, chat routing);
- enables it at Start and disables it at Stop (nothing polls a dead tunnel port);
- for ComfyUI, copies onto the machine **exactly the model files** the aliases that name
  this backend need — every GB on that disk bills, running or snapshotted.

**Setting one up — four steps** (the order the host's *Managed host* tab shows on top):

1. **Enter the provider's API token** — the *Thunder Compute API token* row in
   **Server → API Keys** (the guide's step 1 links there). Once per provider: every host
   of that provider uses it.
2. **+ New → Managed host (rented GPU)** — what to rent (GPU, vCPUs, …). The name is
   pre-filled (`thunder-1`, `thunder-2`, …) and is a label inside AI-Hub only. Saving
   opens the host's backend on its **Managed host** tab (card + settings).
3. **Add a service on the host's card** — *+ ComfyUI on this host* /
   *+ OpenAI-compatible service on this host* (or the tab bar's *+ service*): the
   service is created disabled and attached to the host (remote port = the type's
   default, the tunnel's local port assigned); an OpenAI-compatible service then needs
   its start command in its own tab.
4. **Start** — the card's checklist says what is still missing; Start stays disabled,
   naming the reason, until nothing is.

**Never create the instance in the provider's console.** AI-Hub rents the machine
itself: Start creates the instance (with AI-Hub's ssh key), Stop takes a snapshot and
deletes it. An instance made by hand in the Thunder console cannot be reached by AI-Hub
(no ssh key) and bills on its own — the card lists it as *not managed by AI-Hub* with
its $/h; delete it in the Thunder console.

**Why SSH only.** Thunder's own port forwarding (`https://<uuid>-<port>.thundercompute.net`)
is public **without authentication** — ComfyUI behind it is code execution (the Manager)
and file read (`/view`) for anyone who finds the URL, and an LLM server is free compute
for strangers. So the gateway never opens one: after every create and restore, and
before a service is attached to a running host, it reads the instance's forwarded HTTP
ports and removes any it finds, and it never starts a service while one is open. Every
service listens on `127.0.0.1` inside the VM (the host bootstrap switches a template's
own autostart off). No new dependency — the system `ssh`, `ssh-keygen` and
`ssh-keyscan`.

**Prerequisites.**

- A Thunder Compute account and an **API token** (Thunder console → API tokens; Thunder
  shows it only once). It goes into the **Thunder Compute API token** row in
  **Server → API Keys** — **one token per provider**, used by every host of that provider;
  stored encrypted (store setting `provider_token_thunder`), never rendered back (the row
  says *set* / *not set*), never sent to a service, never in `/health`. Blank keeps it,
  *clear* removes it (refused while a host of that provider is not off — its stop would
  fail without a token; entering a new token is always possible), and a Save reaches
  running hosts at once. (Until 2026-10-01 this row and the HF token sat in the Managed
  hosts section, `POST /ui/hosts/managed/provider-token|hf-token`; those routes are gone —
  use `/ui/server/provider-token|hf-token`.) A store from before this change is migrated at startup: a
  readable per-host token becomes the provider token (unless one is set) — that of a
  host with a running instance first — and every per-host copy is removed; a dropped
  token that differs is logged as a warning naming the host.
- `ssh` / `ssh-keygen` / `ssh-keyscan` on the gateway host. The gateway generates its
  instance key `thunder.key` (ed25519, one per provider kind: `<kind>.key`) next to
  `store.db` on first need and hands the public half to every create — there is nothing
  to install on Thunder's side.
- For ComfyUI models that have no public download URL: the **LAN model source** below
  (set up in **Server → Models** — one for the whole gateway, every host uses it).

### Creating a managed host

*Backends* tab → **Managed hosts** (below the backend list) → **+ Managed host**. The form
opens by saying what happens: Start creates the instance at the provider, Stop
snapshots and deletes it — do not create one in the provider's console.

- **name** — pre-filled with the first free `<provider>-<n>` (`thunder-1`, …); a label
  inside AI-Hub only (you never enter it at the provider). `a-z`, `0-9` and `-`. It is
  the host's identity: its snapshots
  (`aihub-<name>-<stamp>`), its state record and its tunnel socket are named after it, so
  it **cannot be renamed**. A name that is already a managed host, the name of a backend (a row of the
  Backends table), or the host any backend derives today (from its `host`
  field or its URL — `http://gpu-a:8188` counts as host `gpu-a`) is refused, or two boxes
  would share one host policy.
- **Provider** — today only *Thunder Compute*. Fixed once saved: the
  host's state and snapshots belong to it.
- **What to rent at Start** — the provider's **options** (Thunder):

  | Field | Default | What |
  |---|---|---|
  | gpu | `a6000` | Thunder GPU type (`a6000`, `l40`, `a100xl`, `h100`) |
  | gpus | `1` | GPUs per instance; each includes 100 GB of disk |
  | vcpus | *included* (blank) | blank or `included` = the GPU configuration's included vCPUs — the smallest `vcpuOptions` entry of Thunder's `/v2/specs`, resolved at Start (the form shows it, e.g. `included (6 for l40 ×1)`, once the price list was fetched). Every vCPU above it bills extra (`additional_vcpus`), so a typed count costs more; it must be one the configuration offers |
  | template | `auto` | Thunder's image for the **first** start: `auto` = `comfy-ui` when a ComfyUI backend is attached at that start, else `base` (so a vLLM-only host does not inherit the template's ComfyUI and its bundled models) |
  | disk reserve GB | `20` | free space kept on top of the models and the install when the disk is sized |
  | ComfyUI commit | `1d61dcc3…` | the full 40-hex sha the ComfyUI bootstrap pins ComfyUI to |
  | custom nodes | `ops/thunder-nodes.default.txt` | one pack per line: `<git-url>@<commit>` or `registry:<id>@<version>`; `#` comments allowed; empty = the default list (a new host's field is pre-filled with it) |

An invalid value (a GPU the provider does not know, `1.5` vCPUs, a commit that is no
full sha) is refused on Save — a `400` with the form as typed, nothing stored — before
anything can bill. So is a vCPU count the GPU configuration does not offer
(`l40 ×1 offers vCPUs 6, 8, 12`), as far as the cached spec list knows it; with no
spec list cached yet the Save accepts it and the Start checks it before the create.
A Start never guesses a vCPU count: a failing fetch falls back to the last fetched
spec list (Thunder's own, refreshed hourly), and when there is none (or it names no
option for that GPU configuration) a blank vcpus ends the Start in `off` with
*cannot read Thunder's vCPU options for … — set vcpus explicitly or try again*, and no
instance is created. Hosts saved with an explicit count (the old default was `8`) keep
it — clear the field to switch to the included count. The host's label and GPU flags live on its backend (a row
of the Backends table, badge *managed*), like any other box; the attached services are
its facets. Managed hosts are console-only (store setting `managed_hosts`; the token is
the provider's, see Prerequisites).

### Attaching backends

> **This release:** the new Backends console (table + tabs) does not attach services
> yet — the managed-host tab follows. An attached service keeps its attachment when its
> facet tab is saved. The fields below are what an attachment carries.

An attachment (a `POST /ui/backends/save` naming **managed host**) carries:

- **remote port** — the port the service listens on **inside the VM**, on
  `127.0.0.1`; required, unique per host. Pre-filled with the default of the type the
  form opened with (ComfyUI `8188`, OpenAI-compatible `8000`) — switching the type in the
  open form does not change it, so check it.
- **url** becomes read-only and is **derived on Save**: `http://127.0.0.1:<local port>`,
  where the local port is the gateway's end of the tunnel, picked from `18100–18999`,
  unique across all hosts and **stable** over Saves, renames and a move to another host
  (a URL that moved would pull the backend out from under running jobs).
- **ComfyUI** (`type: comfyui`) needs nothing else: it is installed and started by the
  host's ComfyUI bootstrap. Blank output/input dirs (ComfyUI tab) become
  `/home/ubuntu/ComfyUI/output|input`.
- **OpenAI-compatible** (`type: openai`) needs:
  - **setup script** (optional) — a shell script run once per host disk and again
    whenever it changes (see below), e.g. `pip install -U vllm`. A command in it that
    reads stdin consumes the rest of the script: give it `-y` or `</dev/null`.
  - **start command** (required) — e.g.
    `vllm serve <model> --host 127.0.0.1 --port 8000`. It must listen on
    `127.0.0.1:<remote port>`.
  - **health path** (default `/v1/models`) — probed through the tunnel; `200`, `401` or
    `403` count as up (a server with its own API key answers `401` and is running).

  Once a command service is up, the gateway lists the VM's listeners (`ss -ltnH`); one on
  the service's remote port bound to anything but loopback (`--host 0.0.0.0` copied from
  a tutorial) puts a **warning** on its row — *listening on all interfaces — reachable
  from outside the VM; bind to 127.0.0.1* — because through the tunnel it looks exactly
  like a loopback bind. Nothing is stopped; fix the start command.

  **No tokens in the setup script or start command** — both are stored in plain text.
  The Hugging Face token belongs in **Server → API Keys** (*Hugging Face token*).

Refused on Save (`400`, the form as typed): a type that cannot run on a managed host
(`meshy`, `tripo`, `anthropic`), a missing or out-of-range remote port, a remote port
another service of the host already uses, a **second ComfyUI** on one host, a command
service whose file-name slug (the name reduced to `[a-z0-9-]`) another command service
of the host already uses, a missing start command, a health path with odd characters.
A backend from a `config.yaml` `backends:` section is imported into the console
store once (see [Configuration](#configuration)) and from then on attaches like any
console backend.

**Detaching**: set the backend's host back to *(none / free text)* and type its real URL
(the old tunnel URL is refused — nothing would forward it any more), or move it to
another managed host. A running host then ends that service's process on the VM and
removes its forward. **A detach never disables the backend** — `enabled` belongs to the
host it is attached to now: Start enables what is attached, Stop disables what is
attached at that moment.

**Changes while the host runs** are applied within ~5 s, without restarting the tunnel:
a new service gets its forward added to the running ssh master (`ssh -O forward`), the
port check, its setup if needed, its start and its probe; a detached one gets its
process ended and its forward cancelled; a changed start command, setup script or
remote port restarts that one service — **after its requests in flight finished**: new
ones go elsewhere meanwhile, and its row shows `restart pending` (at most 10 min, then it
restarts anyway). A changed health path only re-probes. Other services keep serving
throughout — a
stream in flight on the vLLM is not cut because a ComfyUI was attached. A forward that
cannot be added (the local port is busy) marks only that service `down` with ssh's
reason and is retried with a backoff. Changes made while a Stop runs wait until the host
is `off` — except that a backend moved to another host (or detached) leaves the stop's
drain at once: it is not waited for and is never disabled by the old host.

**Per-service setup (command services).** The setup script is streamed over SSH on
stdin (`bash -s`, never on a command line), its output goes to the card log and to
`~/gw-svc-<slug>.setup.log` on the VM. Success records the script's **sha256** for the
host's disk — a start from a snapshot taken after it runs nothing, a start from the
template or from an older snapshot runs it again, and an edited script runs again at the
next start, or at once when the host is running. A failing script (exit ≠ 0) marks only
that service **`setup failed`** (naming its last output line and the log) — the host
stays `ready` and the other services keep running. **Re-run setup** in the service
table forces it, whatever the hash says, then restarts the service. The start command
runs inside a gateway-written wrapper `~/gw-svc-<slug>.sh` (a `flock`ed lock so a
second start is a no-op, a `while :` restart loop, log `~/gw-svc-<slug>.log`), started
with `setsid nohup`.

**Separate Hugging Face caches.** A command service runs with
`HF_HOME=~/hf-cache-<slug>` — its own cache. `~/hf-cache` belongs to ComfyUI and the
model sync alone; LLM weights never appear there, so the sync never lists them as
*unknown* files or prunes them.

### Start / Stop

The host's **card** (Backends tab → Managed hosts; live while an instance runs) shows the
phase, the provider, costs, the snapshot, the log — and the **service table**: one row
per attached backend with its type, `VM :<remote> → local :<local>`, status
(`starting`, `up`, `restart pending`, `setup failed`, `down`), the last error or
warning, and per service **Restart**
and **Re-run setup** (while the host runs and no operation is in flight).

- While the host is off, the card shows a **checklist** — ✓ / ✗ for the *Thunder Compute
  API token* (a missing one links to Server → API Keys) and an attached backend that can
  run, – for the optional *LAN model source*
  (only with a ComfyUI attached; needed only for model files no URL/catalog entry
  provides; while it is not usable the item links to Server → Models). **Start** is rendered disabled, its first reason as tooltip and as a line
  under the buttons, whenever the controller would refuse it; the refusal itself stays in
  the controller (one list — `start_blockers()` — feeds both the card and `start()`).
- **Start** (asks first) is refused without the provider's API token ("no Thunder
  Compute API token set — enter it under Server → API Keys"),
  without an attached backend, or when no attached backend can run — before any
  API call; the host stays `off`. Otherwise it enables every attached backend that can run, then
  creates an instance from the host's **newest READY snapshot**
  (`aihub-<host name>-<YYYYmmdd>t<HHMMSS>z`, all lowercase). With none yet, the **first
  start bootstraps** a fresh instance from the template (`auto`: see the options): first
  the **host bootstrap** (`ops/host-bootstrap.sh`, whatever is attached: the template's
  own autostart off, the models and node packs the template brought reported, `flock`
  and `uv` installed when missing; log `~/gw-host-bootstrap.log`), then — only with a
  ComfyUI backend attached — the **ComfyUI bootstrap** (`ops/thunder-bootstrap.sh`: pins
  ComfyUI to the commit, builds its own venv — Python 3.13, torch 2.11.0+cu130, unless
  the template's already matches — installs the node packs, ComfyUI-Manager and a
  looping `~/start-comfy.sh <port>`, and ends with a CUDA smoke test; up to a few hours;
  log `~/gw-bootstrap.log`), then each command service's setup. A ComfyUI attached later
  is bootstrapped then (at once on a running host, else at the next start). The disk is
  sized from the models the aliases need + the base install + the reserve (never below
  the snapshot's minimum or 100 GB per GPU; Thunder disks only grow). A restore from a
  snapshot takes up to **~8 min per 100 GB** (Thunder's figure). Then: port check,
  tunnel, every service started and probed, model sync, `ready`.
  The host is `ready` once the VM runs and the tunnel stands; each service has its own
  status, and routing follows each backend's normal health poll. A service whose setup
  or start fails is that service's `setup failed` / `down` — the host stays up. A
  failure of the machine itself before the instance exists ends in `off`; after it in
  `failed (<phase>)` with the instance **kept** for diagnosis — it bills until you press
  Stop. A failed host bootstrap is `failed (bootstrapping)`.
  **While a bootstrap or a service's setup runs, the card shows it live**: a step strip
  for the whole start (create → connect → set up → start services → sync models →
  ready), and for the running script its step in the script's fixed phase order (the
  node pack *i/N* during `nodes`), a progress bar, the time so far and the log's last
  line — read from the log on the instance every 15 s. The first ComfyUI setup on a
  template usually takes 15–30 min; **do not Stop it** — a Stop throws the half-done
  setup away and the next start does it all again. The red "The ComfyUI setup did not
  finish" note appears only when nothing runs any more (interrupted or failed): Re-run
  setup on the ComfyUI service, or Stop (that snapshot is marked incomplete).
- **Stop** (asks first) drains **every** attached backend (running jobs finish, new ones
  go elsewhere; the card says how many jobs it still waits for, per service), ends
  running transfers, deletes the synced files no selected alias needs any more (see
  below), takes a snapshot, deletes the instance and disables the attached backends →
  `off`. The instance only counts as gone once two fresh instance lists in a row no
  longer show it; one that stays is `failed (deleting)` — press Stop again, every step
  resumes where it stopped. The snapshot settles in the background: READY → this host's
  older snapshots are deleted (never the newest READY one); FAILED → a fault entry, and
  the previous READY snapshot stays the one the next start uses. A Stop during a Start
  **aborts** the start and stops from wherever it got (before the create: just `off`;
  before any bootstrap ran: deleted without a snapshot). A snapshot taken before a
  bootstrap finished is marked, and the next start from it runs that bootstrap again.
- **Restart** (service table) restarts one service on the running instance: its loop is
  ended and started fresh on its port (so a changed start command takes effect) at once,
  without waiting for requests in flight. For ComfyUI this is also the way out of a
  failed ComfyUI service start once the cause is fixed on the box;
  the ⟳ restart via ComfyUI-Manager works too (`start-comfy.sh` is a loop).
- There is **no auto-stop**: an instance runs, and bills, until Stop. A gateway restart
  does not touch it — the state (`host_state` store setting, one record per host name)
  is persisted on every phase change and reconciled with Thunder's instance list on
  boot: the tunnel comes back with every forward, each service is probed on its own
  forward and only one that does not answer is restarted; an interrupted stop runs on.
  The node list and the ComfyUI commit are applied by the bootstrap only — a start from
  a snapshot keeps what the snapshot holds.

**Deleting a host** (*Delete* on its card, asks first) is allowed only while it is `off`
with no operation in flight, no snapshot still settling, and **no backend naming it**
(re-point or delete those first). Its state goes; its READY snapshots **bill on** at the
provider until you delete them there by hand — another host's card lists them as
*foreign* (with their $/month), but nothing deletes them automatically, and with the last
host gone nothing lists them at all.

### Model sync (ComfyUI services)

**Selecting aliases.** An alias runs on the managed host when one of its candidates
names the ComfyUI backend attached to it — in *Aliases → Media*, add that backend as a
candidate (with its own pins and bypassed nodes, like any other). There is no second
list: every alias that names the backend is synced, every other one is not, and removing
the candidate frees its files at the next Stop. There is no model sync for command
services yet — their setup script or start command fetches what they need (into their
own HF cache).

**Model sync rules.** The sync runs when the instance comes up, when an alias's
candidates change (checked every 5 s), when the LAN source changes, and on *Sync now*.

- **What a candidate needs** is its workflow after **that candidate's** `fixed` pins and
  without its `bypass` nodes — the same two per-backend rules the adapter applies —
  so bypassing the unused one of two loader branches on the managed candidate saves that
  download. Counted are the weight inputs of loader nodes (not the per-job image, mask,
  mesh, path, video, audio loaders; not inputs that only say HOW to load —
  dtype/format/quant/mode…), plus any string input of any node ending in
  `.safetensors`, `.gguf`, `.ckpt`, `.pt`, `.pth`, `.bin`, `.onnx` or `.sft`. Empty LoRA
  slots do not count. For a loader field clients may choose (mapped), only the default is
  synced — the card says so.
- **Resolution never guesses:** a file name is looked up in the loader's own folders
  (ComfyUI's order), then as a unique suffix anywhere in the source; two hits are
  *ambiguous*, none is *missing* — the alias is blocked with the reason.
- **Hub ids and bare names.** A value like `org/repo` (a node that fetches its own
  model) is only covered by a catalog entry matching the node **class and value**;
  without one the alias is blocked and the reason names the entry it needs. A bare name
  (a variant name a node resolves itself) counts only when a catalog entry matches it.
  An alias with **no** model reference at all is `blocked: no model references known`
  until a catalog alias entry says what it needs (`"paths": []` = nothing).
- **Two roots:** `models/…` ↔ `~/ComfyUI/models/…` and `hf-cache/…` ↔ `~/hf-cache/…`
  (ComfyUI runs with `HF_HOME=~/hf-cache`, so nodes that load through the Hugging Face
  cache read the synced copy; its `snapshots/` symlinks are recreated). `hf-cache/token`
  and anything with a dot segment are never synced.
- **Where files come from:** a catalog `file` + `url` entry → the instance downloads it
  itself (`curl`, ≤ 3 at a time, resumable, sha256-checked when the entry has one, else
  by size; the HF token is attached only for `huggingface.co`/`hf.co`, and only via
  stdin, never on a command line). Everything else streams from the LAN source through
  the gateway — one stream per host, resumed from the partial file, sha256-verified on
  both sides. A file is *present* when the instance holds it at the source's size;
  partial `.part` files never are. Aliases with the fewest missing bytes go first.
- **Disk:** when the downloads do not fit, the gateway grows the instance's disk through
  the API; beyond the GPU's maximum the alias is `blocked: disk`.
- **Failures:** three attempts with backoff, then the alias is blocked with the file and
  the error, and a `sync` fault is logged; *Sync now* tries again.
- **Nothing is deleted during a session.** At **Stop**, files the gateway synced that no
  selected alias needs any more are deleted before the snapshot (the card previews
  "deleted at stop: N files, X GB"). A **blocked** alias's files are *held*, never
  deleted, until the block is fixed. Files the gateway did not put there and nobody needs
  — models the template brought, a node's own downloads — are listed as **unknown** with
  their size and deleted only when you tick them in the card. Delete template models
  before the first Stop, or every snapshot carries them. What ComfyUI ships itself is
  not listed (nor deletable there): its `put_…_here` placeholders, any empty file, and
  the stock `models/configs/*.yaml` under 1 MB.
- **Routing waits for the sync.** Until all of an alias's files are present and nothing
  blocks it, the managed candidate is out of routing **and** of the queue — other
  candidates of the alias are unaffected. An alias that runs **only** there answers at
  once with a `503` that says why:
  `models for <alias> are syncing on <backend> (12.3 of 31.0 GB)` or
  `models for <alias> are blocked on <backend>: <reason>`. Meanwhile its schema, image
  slots and LoRA list read empty (the card notes it).

**Catalog.** *Server → Models → Model-sync catalog* (a managed host's tab on the
Backends tab only points there — it is the gateway's, not one host's):
one JSON list for every managed host (store setting `modelsync_catalog`), validated as a
whole on Save — a refused Save comes back with the text as typed and saves nothing.
Entries:

```json
[
 {"match": {"class": "SomeModelLoader", "value": "org/model"}, "paths": ["models/org/model/"]},
 {"match": {"alias": "my-rig-alias"}, "paths": []},
 {"file": "models/vae/x.safetensors", "url": "https://huggingface.co/…/x.safetensors", "sha256": "…"}
]
```

Paths start with `models/` or `hf-cache/`; a trailing `/` is a whole directory. The
catalog is seeded **once** with entries for public hub models some 3D nodes load
themselves (TRELLIS.2, Pixal3D, StableX normals, Hunyuan3D-2.1's texture stage); after
that it is yours — emptied, it stays empty. The **Hugging Face token** (for gated
Hugging Face downloads; sent only to `huggingface.co` / `hf.co`) is entered in
**Server → API Keys**, stored encrypted, never shown again: blank keeps it, *clear*
removes it.

**Public download sources.** A file the instance can download from a public URL is
fetched there, ON the instance — hundreds of MB/s instead of your uplink — and only
the rest streams from the LAN share. Where the URL comes from:

- **The share's Hugging Face cache, automatically.** A file under
  `hf-cache/hub/models--<org>--<name>/snapshots/<commit>/…` is downloaded from
  `huggingface.co/<org>/<name>/resolve/<commit>/…` (checked against its content
  sha256 when the blob name is one). Nothing to enter.
- **A URL you enter once — Check & save.** For a share file under `models/…` that is
  public somewhere (Hugging Face, a GitHub release, your own mirror), name its URL; for a
  share **directory** that mirrors a Hugging Face repo, name the repo (`org/name`). The
  gateway checks before it saves, in the background and one check at a time: it HEADs
  the URL (each redirect followed by hand, at most 5, every hop refused when it leads
  to a private address; your Hugging Face token goes only to `huggingface.co`/`hf.co`
  and only on the first request), compares the size with the share's file, and compares
  the content sha256 Hugging Face names (`X-Linked-Etag`, LFS files) with the share's
  own sha256 — hashed on the share once and remembered (`modelsrc_sha`; every LAN
  transfer stores it too). Accepted entries store the **share's** sha256, so every
  download is verified against your bytes. A URL that names no sha256 is accepted on
  its size and marked *size only*. A refusal says why: `size differs: share 7.70 GB
  (…), URL 7.50 GB (…)`, `hash differs: …`, `HTTP 404`, `redirect to a private
  address`, … (never the server's answer text). A **directory** is checked file by file
  at ONE commit (the repo's branch is resolved to its commit and stored, so the URLs
  never move): each file is accepted on its size, a file the repo lacks or holds at
  another size is left out (it keeps syncing from the LAN, and the check names why), and
  the directory is refused only when no file verifies. Its large files carry Hugging
  Face's sha256 until the share's own hash is known — hashed in the background, after
  any transfer waiting for one — and a file whose share copy then differs from Hugging
  Face's is marked *outdated* and syncs from the LAN.
- **Precedence**: a per-file entry beats a directory entry beats the automatic
  Hugging Face derivation (a mirror URL you entered wins). An entry whose stored size no
  longer matches the share's listing (the file was replaced) is *outdated* and the file
  syncs from the LAN until you check it again.
- **On the instance**: a download whose size or sha256 does not match is not retried
  (the same URL serves the same bytes), nor is an HTTP 4xx other than 408/429; for a
  file the share also
  holds, the gateway then ends that download, discards its partial file and syncs the
  share's copy instead (a `url_fallback` entry in the fault log). A URL given up on
  network trouble (5xx, 429, a dead connection — three attempts) is tried again by the
  next instance; a mismatch or a 4xx stays given up until the entry changes, you press
  *Sync now*, or a new *Check & save* (or a *remove*) of that file clears it — on every
  host, a stopped one included.

**Filling in the sources — Server → Models → Model sources.** Below the LAN model
source and the catalog, the console lists every model file a media alias needs (over
every ComfyUI backend, blocked aliases included; no running host needed) and where an
instance would get it:

- a summary — `N files · X GB public (HF auto Y GB · URL Z GB) · W GB LAN only · V GB
  outdated` — and one row per file: path, size, source badge, the aliases that need it
  (a blocked one is marked, its reason on hover), the URL (as text, never a link);
- badges: **HF auto** (from the share's Hugging Face cache), **URL ✓** / **URL ✓ size
  only** (a catalog source, sha256- or size-verified), **outdated — re-check** (the
  share's file changed since the check), **LAN only**, **URL failed — LAN** (an
  instance found the URL's bytes wrong or got a 4xx, and synced the share's copy; it
  stays so until *Sync now* or a new *Check & save*);
- sorted as a worklist: LAN only (largest first), outdated, failed, public; two or
  more LAN-only files under 1 MB in one directory collapse into one line; the filter boxes narrow it to
  one or more sources;
- **how to fill it**: enter a URL in a LAN-only (or outdated) row and press *Check &
  save*; for a `models/…` directory with several LAN-only files, name its Hugging Face
  repo (`org/name`) in the row's directory form instead — edit the directory first if
  the repo's root sits higher. *remove* drops a stored source (it asks first) — also
  one whose URL failed on an instance. A refused URL is answered with a fixed text,
  never echoed (a URL may carry a token). The
  section follows a running check or share hash live (state, progress, refusal reason,
  the files a directory check left out) and is static otherwise. A share that has not
  been listed yet shows only catalog URLs — press *List now* above.

Each host card's model-sync file list carries the same badge per file (`HF auto`,
`URL ✓`, `outdated`, `LAN`, `URL failed — LAN`), as that host's plan decided it: the
CURRENT source — where the plan would fetch the file now — not where a file already on
the disk came from (one LAN-synced before its URL entry existed reads `URL ✓`/`HF
auto`). A file that turns *outdated* after it was downloaded is not fetched again while
it is present at the same size; the badge tells you the entry needs a re-check, it does
not change what a running host holds.

The entries Check & save writes are ordinary catalog entries (you may also write them
by hand):

```json
[
 {"file": "models/vae/x.safetensors", "url": "https://example.org/x.safetensors",
  "size": 334643268, "sha256": "…", "verified": "sha256"},
 {"dir": "models/org/repo/", "repo": "org/repo", "rev": "<40-hex commit>",
  "files": {"model.safetensors": [7700000000, "…", false], "config.json": [512, null, false]}}
]
```

`size` is the share file's, `sha256` the share file's (or, with `provisional: true` as
the third value of a directory row, Hugging Face's until the share's is known),
`verified` what Check & save proved (`sha256` or `size`). The catalog editor refuses a
Save when the catalog changed since it was opened (a Check & save meanwhile) — your
text stays in the form, with the catalog as stored now shown read-only beside it to
merge from. Viewing the tab never writes the catalog: until the first Save (or a
host's first plan) the default is shown from memory.

**LAN model source.** Files without a public URL come from a model share on the LAN,
served read-only by the SSH forced command `ops/modelsrc-serve.sh` (verbs `list`,
`cat <rel> <offset>`, `sha256 <rel>`; no absolute paths, no `..`, no dot files, no
`*.log`, of the HF cache only `hf-cache/hub/…`, no symlink on the path — everything
else is refused). The
share root is env `MODELSRC_ROOT` (set in the key's `command=`, see below); share
path `<x>` is `models/<x>`, and the Hugging Face cache must be a **real directory**
`hf-cache/` inside the share (a symlinked one makes `list` fail with exit 1 — it
would otherwise silently lack the HF half of the share). The LAN card lives in **Server → Models** (one LAN source for every managed host of
every provider; a managed host's tab on the Backends tab only points there, a host card's
checklist links there, and so does the sync table's *waiting for LAN source* badge). The
share host is set in `modelsrc_host` (field at the end of the LAN card). There is
**no default**: while it is blank the LAN source is simply not configured (the card
says *LAN model source not configured — enter the share host under Server → Models*) and the gateway
never opens an ssh connection for it. **Upgrading from a build that had the
`modelsrc@…` default:** enter the host explicitly — blank is now *not configured*, and
aliases that need LAN files just wait (a pin left from the old default is ignored until
a host is set; the card then names it). The LAN card shows the gateway's public key
(`modelsrc.key.pub`, generated by the gateway) and the install instructions with that
key filled in.

**Recommended: a VM (or container) that already mounts the model share.** It needs no
new user and no root: the user that can read the share gets the script and ONE line in
its `authorized_keys`. Copy the script over first
(`scp ops/modelsrc-serve.sh <user>@<vm>:/tmp/`), then on the VM, as that user:

```bash
install -D -m 0755 /tmp/modelsrc-serve.sh ~/bin/modelsrc-serve
mkdir -p -m 0700 ~/.ssh
echo 'restrict,command="MODELSRC_ROOT=<share mount path> /home/<user>/bin/modelsrc-serve" <public key from the LAN card>' \
  >> ~/.ssh/authorized_keys
chmod 600 ~/.ssh/authorized_keys
```

`restrict` (OpenSSH ≥ 7.2) turns off pty, port/agent/X11 forwarding and `~/.ssh/rc`;
with the forced `command=` the key can run only the read-only script, whatever the
client asks for. Set `MODELSRC_ROOT` to where the share is mounted on that machine (a
path with spaces is single-quoted inside the command: `MODELSRC_ROOT='/mnt/my share'`). Then set the share
host to `<user>@<vm>`.

**Alternative — only if no VM mounts the share** (not on a hypervisor if avoidable,
e.g. a Proxmox host that exports the share): a dedicated system user on the share host
itself, read access by ACL. As root there, after copying the script to `/tmp`:

```bash
install -m 0755 /tmp/modelsrc-serve.sh /usr/local/bin/modelsrc-serve
useradd --system --home /var/lib/modelsrc --shell /bin/bash modelsrc
setfacl -R -m u:modelsrc:rX <share path>
setfacl -R -d -m u:modelsrc:rX <share path>
install -d -m 0700 -o modelsrc /var/lib/modelsrc/.ssh
echo 'restrict,command="MODELSRC_ROOT=<share path> /usr/local/bin/modelsrc-serve" <public key from the LAN card>' \
  > /var/lib/modelsrc/.ssh/authorized_keys
chown modelsrc /var/lib/modelsrc/.ssh/authorized_keys && chmod 600 /var/lib/modelsrc/.ssh/authorized_keys
```

Either way the share user needs a **real login shell** (`/bin/bash`): sshd runs the
forced command through the user's shell, and with `/usr/sbin/nologin` it runs nothing —
every listing then fails as "unreachable". (`setfacl` comes with the `acl` package.)

Then **pin the host key** in the LAN card: *Fetch host key* runs `ssh-keyscan` and shows
the fingerprint (nothing is trusted yet); compare it with
`ssh-keygen -lf /etc/ssh/ssh_host_ed25519_key.pub` on the share machine, then
*Confirm fingerprint* pins exactly that key (`modelsrc-known_hosts`; every later
connection checks it strictly). Until then aliases that need LAN files show
`waiting for LAN source (…)` and fetch nothing yet — not even their URL
files: nothing that cannot make an alias ready this session goes onto the paid disk
(aliases that need only URL files sync normally). A changed
share host drops the old listing and needs a new pin. *List now* lists the share at
once — it needs only the share machine, not a running instance — and the card then
shows `listed N files, M links · 3 min ago` (before the first listing: *not listed yet
— press List now or start a host*). The listing is cached for 10 min and re-read at
every start and on *Sync now*.

### Costs, warnings and orphans

The card shows GPU × count, vCPUs (the running instance's, else what a Start would
use; *vCPUs included* while the count is not known yet), disk, uptime, **$/h** (from
Thunder's public price list: the GPU rate + the extra vCPUs + disk beyond the included
100 GB per GPU), the
session total so far, and the snapshot (size, **$/month** while off). Snapshots and the
account's instance list are re-read every 10 minutes, the price list hourly.
An instance up for more than **24 h** puts a banner on its card **and** on the
Dashboard. Instances in the account that no managed host owns are listed on the card
with their $/h — *not managed by AI-Hub; if you created it by hand, delete it in the
Thunder Compute console* — and `aihub-…` snapshots no host owns (a deleted host leaves them behind)
with their $/month — **neither is ever deleted automatically**.
`/health` (full view) carries
`hosts_managed: {<host>: {provider, phase, uptime_s, cost_per_h, services: {<backend id>: <status>}}}`
— never the token. Failures land in the [fault log](#backend-fault-log): the machine's
(create, snapshot, delete, an instance that vanished) under the pseudo backend
`managed-host:<host>`, a service's (its setup, its start, a model transfer) under that
backend — sources `lifecycle` and `sync`.

### Known limits — verify on the first live run

- Not yet checked against the live API: the exact instance status values; whether the
  listed `port` is the SSH port; which id form `/instances/{id}/delete|modify` and the
  port removal accept (the gateway tries the uuid first and the index only on a `404` —
  a `400`/`422` for the wrong form would not fall back); that deleting an already-gone
  snapshot answers `404` (treated as "gone"); the `additional_vcpus` share of the $/h
  against a real invoice; and whether the 3D CUDA extensions run on Thunder's GPUs (the
  ComfyUI bootstrap's smoke test says so).
- `flock` is required on the instance (the service loops, the lock-based stop and the
  LAN append lock use it); the host bootstrap installs it via `sudo -n apt-get` when the
  image lacks it — an image without passwordless sudo and without `flock` fails the host
  bootstrap.
- On the first sync, check `~/comfy.log` on the instance: the 3D nodes should read the
  synced `models/…` / `hf-cache/…` copies and download nothing from Hugging Face. A node
  that does download puts its files on the disk as *unknown*.
- A catalog directory entry syncs the whole directory: `facebook/dinov2-giant` brings
  its weights twice (`.bin` and `.safetensors`, ~4.5 GB extra), and the TRELLIS.2
  directory ~1.5 GB of checkpoints only another pipeline loads. The catalog cannot
  exclude single files inside a directory yet.
- While a bootstrap or setup script runs, the card shows its phase and LAST log line
  (polled every 15 s); the whole output reaches the card's log only when it ends.
- One LAN stream per host: the first sync of a large alias set is bounded by the share
  host's uplink.
- The tunnel's control socket path must fit a Unix socket (at most 86 bytes). It lives in
  `<datadir>/<kind>-ctl/` next to `store.db`; a data directory too long for that moves it
  to `/tmp/ai-hub-<uid>-ctl/` (0700, private to the service under `PrivateTmp`). A path
  that fits neither leaves the tunnel down, and the card says so ("Tunnel will not come
  up: …").
- A running service that a later edit makes unrunnable (e.g. its remote port now collides) shows `down` but keeps
  running on the VM until the next Stop.
- A failed setup script's last output line is shown on the card and in the fault log —
  one more reason to keep secrets out of it.
- No model sync for LLM services; one ComfyUI per host; RunPod and a provider "stop" that
  keeps the volume are not built yet.

The instance key, the LAN key, the known_hosts files and the tunnel sockets
(`thunder.key*`, `thunder-known_hosts/`, `thunder-ctl/`, `modelsrc.key*`,
`modelsrc-known_hosts`) live next to `store.db`; they are gitignored and excluded by
`deploy.sh`, so a deploy never deletes them.

---

## Backend power control

Some backends run on hardware you switch off by hand — an eGPU on USB4/Thunderbolt, a
box on a power strip. Cutting the power while the OS still holds the device is a
*surprise removal*: with some drivers the host's PCI hotplug then hangs until a reboot,
and every OTHER backend on that host goes down with it. A small script on the host can
detach the device cleanly first. The gateway drives that script per backend:

- **Switch off** — the backend is drained (running work and jobs that were already
  waiting for it finish; new jobs that could only run there are refused at once with
  `<backend> is being switched off`), then disabled, then the script's `off` runs. When
  it answers `safe_to_power_off: true` the Backends row shows **Safe to switch off now**
  — that is the moment to cut the power, never earlier. A *Cancel* button aborts while
  it still waits ("waiting for N jobs").
- **Switched on again** — after you powered the device on: the script's `on` runs, the
  backend is enabled and gets work only after its first healthy discovery (up to 10 min;
  no fault-log noise meanwhile).
- **Check status** — runs the script's read-only `status` and shows its summary
  (present, driver, users, container, `safe_to_power_off`, `hotplug_hung`). Never on a
  timer: the script may start `nvidia-smi`.

If the script reports a hung hotplug the row says **Do NOT switch off — the host needs
a reboot** and nothing happens automatically. `busy` (the device is in use) puts the
backend back the way it was before the click. A host that is not reachable over ssh is
shown as *host unreachable* (an on-demand host that is off is a state, not an error).
A gateway restart in the middle of an action never re-runs it: the row shows
*interrupted by gateway restart — run Status*. One action per backend at a time.

### Setting it up

In the backend's **Power** tab (shown for a backend with a LAN service that is not on a
managed host): choose the service whose device is switched, then

| field | meaning |
|---|---|
| `power ssh` | `user@host` the gateway runs the script as (blank = no power control) |
| `power ssh port` | ssh port, blank = 22 |
| `power script` | the script's absolute path on that host — **display only**, used to build the `authorized_keys` line below; never sent |

Save (the settings are stored on that service; to move power control to another
service of the same backend, clear `power ssh` on the first and Save, then choose the
other — its key and pin are that service's own). The gateway generates one ed25519 key
**per backend** (`power-keys/<name>-<type>.key` next to `store.db`; or press *Generate
key*) and the tab shows its public key and the line to install. Append that ONE line to `~user/.ssh/authorized_keys` on the host — a
forced command, so the key can run that script and nothing else:

```
restrict,command="/usr/local/sbin/egpu-power --ssh-forced" ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAA… ai-hub-power-rtx-4070
```

Then press *Fetch host key*, compare the fingerprint with `ssh-keygen -lf
/etc/ssh/ssh_host_ed25519_key.pub` on the host and *Confirm fingerprint* (pinned in
`power-known_hosts/<name>-<type>`; every later connect is `StrictHostKeyChecking=yes`).
Until key and pin exist the row says why instead of offering buttons.

Key, pin and the power record belong to the backend's NAME: **renaming a power-controlled
backend means a new key** (install its `authorized_keys` line, remove the old one) **and
a new host-key pin**; the old files under `power-keys/` / `power-known_hosts/` are left
behind and can be deleted. While the power control holds a backend switched off, the
plain ▶ enable is refused — use *Switched on again*; if the host script itself is
broken, clear `power ssh` to take the backend out of power control.

### The host-script contract (v1)

The gateway sends exactly one of these three commands — never anything an admin typed
(with the forced command above the script reads it from `SSH_ORIGINAL_COMMAND`, and must
refuse anything else with exit 3):

| action | remote command | timeout |
|---|---|---|
| status | `status --json` | 60 s |
| off | `off --stop-ct --json` | 240 s |
| on | `on --start-ct --json` | 360 s |

`off` must stop the device's service (`--stop-ct`), wait until no process holds the
device and detach it; `on` must attach it, wait for the driver and start the service.
The script prints ONE JSON object on stdout (the gateway takes the last line that
parses as one), diagnostics on stderr, and exits with:

| exit | `result` | the gateway shows |
|---|---|---|
| 0 | `ok` | `off`: **Safe to switch off now** (only with `safe_to_power_off: true`); `on`: backend enabled, `starting` |
| 0 | `absent` | device not on the bus — already off / detached (safe when `safe_to_power_off: true`) |
| 0 | `ready` | `status` only: normal operation |
| 1 | `busy` | not possible right now (in use); the message is shown, the backend restored |
| 1 | `absent` | `on` only: "device not found — is it powered on and its cable connected?" |
| 2 | `hung` | **Do NOT switch off — the host needs a reboot**; backend stays disabled |
| 3 | – | call error — a gateway bug |
| 4 | `error` / `degraded` | the message |

```json
{"action": "off", "result": "ok", "exit_code": 0, "message": "detached, safe to power off",
 "gpu": {"present": false, "driver": null, "users": []},
 "hotplug_hung": false, "ct": {"id": 462, "status": "stopped"},
 "safe_to_power_off": true}
```

`safe_to_power_off == true` is the ONLY thing that earns "Safe to switch off now";
`hotplug_hung: true` is treated as `hung` whatever the exit code. ssh's own failure
(exit 255) is "host unreachable", unless ssh reports a host-key or key refusal.

---

## The `/ui` console

A server-rendered console mounted at `/ui` (sign in with an admin key once
locked). Ten failed sign-ins from one address within five minutes block the form for
that address until the window has passed (429); behind a reverse proxy that address is
the proxy's. Served over HTTPS (directly or with `X-Forwarded-Proto: https`), the
session cookie is marked `Secure`. Tabs:

| Tab | What |
|---|---|
| **Dashboard** | live per-backend status (a down backend names its cause) + in-flight, a **backend faults · 24h** card, column and panel (see [Backend fault log](#backend-fault-log)), parked calls, media-job counts/recent, recent LLM calls |
| **Backends** | one table of backends (boxes / accounts: name, address, a coloured dot per service — green ok, red down, grey off, amber draining/power/quarantine; a rented managed host shows a ■ host symbol first — grey off, green running, amber starting/stopping/busy, red failed; hover for the facts). Click a row to open it on the right: **General** (name, address, label, backend-wide concurrency, discovery interval, whether its services may run at once, and — with a ComfyUI service — the GPU/VRAM flags, see [Hosts & VRAM policy](#hosts--vram-policy)), **Managed host** for a rented GPU machine (the setup guide, the lifecycle card — a what-Start-needs checklist, Start/Stop, *+ ComfyUI / + OpenAI-compatible service on this host*, costs, service table with Restart / Re-run setup, model sync, log — and what to rent), **Power** for a backend with a LAN service (the power line, key / host-key pin and the power control's settings) plus one tab per service (*facet*: its type's own form — url, derived from the address when left blank; credential, never shown again once stored: blank keeps it, *clear* removes it; cost tier, concurrency, model filters, context windows, prices, sampling defaults, the type's settings — with its status line and Drain / Bring online / Restart / Probe above it; a RunPod service's tab carries its network volume below). **+** adds a service (created disabled; on a managed host attached to it), **+ New** a backend or a managed host (rented GPU, see [Managed hosts](#managed-hosts-thunder-compute-runpod-later)); *Delete backend* once it has no services. Under the table only *Scan network*; a managed host no backend is linked to and a volume no backend uses are named above it (both may bill). The LAN model source and the model-sync catalog live in **Server → Models** |
| **Input & Routing** | sub-tabs **Input** (what clients can call — chat aliases, generation models, endpoints), **LLM models**, **Image models**, **LoRAs** — all searchable |
| **Aliases** | sub-tabs **Chat** and **Media** — the alias list on the left; with nothing picked the right column is the LIVE overview (chat: alias → backend · model · status + alias/model collisions; media: alias → backends, or pick a backend to see everything mapped onto it); pick an alias for its editor. Chat editor: per-alias `park_s`, reasoning/voice/sampling defaults, backends — plus that alias's live routes. Media editor: register a ComfyUI workflow, wire its node mapping, pin values (a cloud alias — Meshy, Tripo — needs no workflow: one schema-driven editor renders its endpoint + option defaults instead). Old `/ui/mapping?…` and `/ui/routing?sub=chat|gen` links redirect here. |
| **Reasoning** | the normalized-thinking rule list (model glob × backend set → adapter) + test resolver |
| **Playground** | one tab, sub-tabs **Chat** (default — chat completion through `/v1/chat/completions`), **Media** (generation via `POST /v1/generations` — image/video/audio, upload refs + mesh files, or an earlier job's artifact) and **Voice** (TTS via `POST /v1/audio/speech`, inline player + download) — all as **real API clients** (auth, routing, parking, stats all apply) |
| **Jobs & Calls** | sub-tabs **LLM Calls** (per-call history with stored request/response bodies — LLM endpoints only), **Media Jobs** (list + detail of generation jobs, inputs + outputs, within TTL, plus the media requests that were refused before they became a job) and **Voice Calls** |
| **Statistics** | **Backend faults · last 24h** (per backend + every message, bundled — shown even with stats off), then the call-stats dashboard (search, aggregates, drilldown) — empty until `stats.enabled: true` (the example config ships it `false`; set it in `config.yaml` or Server → Restart, then restart — the flag is read at startup only). The same switch feeds the LLM Calls list under Jobs & Calls. |
| **Server** | sub-tabs **Runtime** (default — applied on Save: caps, park time/queue, `affinity_max_wait_s`, probe interval, scan ranges, flags), **Restart** (port, stats/jobs, TTL/prune — take effect on the next restart; a pending restart is badged on the Restart sub-tab from every sub-tab), **API Keys** (every secret the server holds, each its own Save, never shown again — blank keeps it: the master API key, one API token per managed-host provider, the Hugging Face token; user keys live in Users) and **Models** (what the model sync of every managed host reads: the LAN model source — share host, public key, install instructions, host-key pin, *List now* — and the model-sync catalog — whose Save is refused, your text kept, when the catalog changed since the form was opened — and below them **Model sources**, the per-file worklist of public URL vs LAN only with *Check & save* / *remove*, live while a check runs; each action comes back to this sub-tab with its answer, a refused Save with the value as typed). A number that does not parse (`1.5` in a whole-number field, `abc`) is refused with the form as typed — blank is the only "default" |
| **Users** | multi-user keys, allow-lists, quotas, IP aliases |

**Live views update in place — an update never reloads the page.** Anything that
moves on its own (the Dashboard, Media Jobs, a running job's detail page, the
Backends tab while a backend drains or a managed host runs, the Media Playground while a job generates,
the Voice sub-tab while a reference uploads) re-fetches its own URL every few
seconds and patches only the parts of the page that actually changed. So an update
never interrupts you: your scroll position, a sort order you clicked, half-typed
text in a filter or a form field, an open `<details>`, playing audio/video and the
3D viewer's camera angle all stay exactly where they were, and you can keep editing
the playground form while the job you just started renders into the column beside
it. The one case that does navigate for real is a redirect to a different page —
that is how an expired session takes you to the login form instead of pasting it
into the view you were on. Updating stops on its own once there is nothing live
left to watch (the job finished, the drain completed) — no timer keeps running in
the background, except that a server answering non-200 is retried with a doubling
backoff up to every 30 s rather than given up on. Tabs in the background are
skipped entirely and catch up the moment you switch back. A chip at the right of
the tab bar says what the page shows: **live · 4s**, or **stale since 14:35:07**
(the server answered with an error) / **offline since 14:35:07** (it could not be
reached) — the time of the last good update, i.e. how old the numbers are. The
Media Jobs list is always live (every 15 s when idle, so a job started from another
client shows up without F5), sortable like the other lists, and pages back through
older jobs 100 at a time (`older →`).

**Searchable media model picker:** click the Model field in the Media Playground
to see the grouped model list, or type in that same field to narrow it by name,
model ID or group (case-insensitive). Select with a click or Arrow Up/Down + Enter;
Escape or leaving the field restores the current model without switching.
Only listed models can be selected, and switching keeps same-named prompt fields.
A **provider** select above it (shown when two or more backends offer models of the
chosen type) narrows the list to one backend — its catalog models plus every alias that
can run there; the choice survives Generate.

**Image edits with a mask:** every image slot is a card showing the picture that will
be sent (a new upload or job pick shows at once; **✕ Remove** empties it). On a model
with a mask slot the source card has **✏ Mask**: paint the area to change in red (brush
size, Paint/Erase, Clear, Invert, or upload a mask PNG), write the prompt, Generate.
**only models that edit with a mask** narrows the model list to local inpaint aliases and
the cloud models whose mask convention is verified; the price of one run shows beside
Generate ("price unknown" for a cloud model without one). Switching models carries source
and mask by role. Under an image result, **↻ Continue editing** makes it the next source
(the old mask is dropped) — edit, repaint, generate again.

**Animated GLB previews** in Media Playground and Media Job detail play the file's
own animation, with a play/pause checkbox and clip selection when the file contains
multiple animations. The camera stays still while motion plays; you can orbit it
manually. For a rigged GLB with no animation, the Playground inspection still offers
the diagnostic idle that reveals bad skin weights. That idle is preview-only —
downloads always keep the original artifact.

---

## Backend fault log

A backend's live status only says what it is doing NOW: the moment the next health
poll succeeds its error is gone, a chat call that failed over to another backend is
logged as a 200, and a media job that crashed on one ComfyUI and then finished after a
retry is a clean `done`. So a box that fell over five times in twenty minutes looks
perfectly healthy by the time anyone opens the console. The fault log keeps those
failures — always on, independent of `stats.enabled`:

| source | recorded when |
|---|---|
| `health` | a discovery poll sees the backend FAIL (once per outage, with the cause: `timeout`, `auth`, `not_found`, `upstream`, `stuck`, …); coming back UP closes the outage and stores its length |
| `call` | a chat dispatch fails over (connect error/timeout, llama-swap "unable to start process") or returns a 5xx to the client — with the backend's own error text |
| `job` | a generation attempt fails on the backend (`connection_lost` mid-job, `max_wait`, execution error) — also when a self-retry or another backend then completed the job |
| `watchdog` | a ComfyUI service restart (auto or manual) and a failed restart |
| `lifecycle` | a managed host: a snapshot that FAILED (`snapshot_failed`), an instance that vanished outside a stop (`instance_vanished`), a failed start/stop step (booked on the pseudo backend `managed-host:<host>`), a service's failed setup or start (booked on that backend) |
| `sync` | a managed host's model transfer that gave up after three attempts (`transfer`) |

**A backend that is switched off is not a fault.** `unreachable` — no connection at all:
host powered off, service stopped — is left out everywhere: no outage, no downtime, no
failed-over call, no job attempt that never connected. The live status still shows it.
A connection that drops WHILE a job runs is booked as `connection_lost` — the box died
mid-work, which is a real error.

The **Dashboard** shows a *backend faults · 24h* card, a per-backend column and a panel
listing every backend that failed in the last 24h (faults, outages, downtime incl. an
outage still open, the last error). **Statistics → Backend faults** adds every message of
the window, bundled: messages that differ only in ids and numbers are one line with a
count, first and last time. Hosts appear under their label (a backend's **General** tab).
`/health` carries `faults_24h: {faults, outages, downtime_s}` per backend.

```yaml
faults:                 # optional — these are the defaults; read at startup only
  db_path: faults.db    # SQLite; if it cannot be opened the log stays in memory
  retention_days: 7     # pruned hourly
```

---

## Stats & routing dashboard

Opt-in SQLite call log, surfaced in the **Statistics** and **Input & Routing** tabs of the
console (no separate port — the old standalone dashboard was folded into `/ui`).
Every call records timestamp, duration, backend, source, alias, model, endpoint,
HTTP status, tokens, and USD cost.

```yaml
stats:
  enabled: false        # read at startup only — toggling needs a restart
  db_path: stats.db
  retention_days: 0     # 0 = keep forever; else prune older rows hourly
  body_retention_days: 14   # request/response bodies go after 14 days, rows stay (0 = keep)
  body_max_kb: 256      # per side; larger bodies keep their first and last 128 KB
```

- **Cost** uses backend-reported call costs when available, otherwise the backend's
  `model_pricing` rule or its discovery pricing (see [Prices before you
  send](#prices-before-you-send-pricing-in-v1models)), normalised to USD/million tokens. Together's `cached_input`
  and OpenRouter's cache rates price cached input separately; an absent cache rate
  falls back to the fresh-input rate, not free input. Local unpriced backends → 0.
  Statistics keep total input, while translated `/v1/messages` usage separates
  fresh `input_tokens`, `cache_read_input_tokens` and `cache_creation_input_tokens`.
  The stream starts with zero unknown input and reports the real split at the end,
  avoiding clients retaining a preliminary estimate when fresh input is actually zero.
  Claude Code computes its own cost estimate using its configured model rates;
  correct token accounting does not install Together's rates in the client.
  Historical stored costs are not rewritten automatically by this correction.
- **Source** is the authenticated user, else the `X-Source` header, else client IP
  (IP aliases give those friendly names; the Users page offers reverse-DNS names and
  stores them on *Save resolved names*).
- **Streaming** calls record real tokens when the backend honors
  `stream_options.include_usage` (requested automatically); a backend that reports
  nothing — or all-zero usage, as LocalAI does — is replaced by gateway estimates
  (content-bearing deltas ≈ completion tokens, ~chars/4 for the prompt), never by
  `0`, so a priced backend still books a cost.
- The applied **reasoning control** is logged per call (LLM Calls tab column).
- **Refused calls are logged too** — a request turned away before any backend saw
  it (no healthy backend, park timeout, quota exceeded, unknown alias, bad key)
  appears with backend `(refused)`, its status, and the reason in the stored body:
  in **LLM Calls** for the chat endpoints, in **Media Jobs** for the image ones.
  Without that, the calls you most want to investigate were the only ones missing
  from the log. A generation that *ran* and failed is **not** in this list — once a
  job exists the job owns the outcome, with the real backend, duration and error.
- **Prompt cache** — the *By backend* table breaks the input tokens down into
  `cached` (served out of the backend's prompt cache, at a fraction of the fresh
  price), `written` (stored into it, a one-off surcharge) and `fresh` (billed in
  full), plus a **24h trend** sparkline of the hit rate. This is what tells you a
  long [Claude Code](#claude-code--anthropic-messages) session is still cheap — a
  cache that stops being hit (changed prefix, expired window) shows up as the
  trend falling to zero while input keeps climbing. Anthropic reports the split
  natively (`cache_read_input_tokens` / `cache_creation_input_tokens`);
  OpenAI-shaped backends report reads via `prompt_tokens_details.cached_tokens`.
  A backend that reports nothing shows `—` rather than zeros — "no cache
  reporting" is not the same statement as "the cache missed everything".
- Recent calls store the request/response body on disk (gzip, `calls/<id>.json.gz`),
  viewable per-call. A body side larger than `body_max_kb` keeps its head and tail
  only — a Claude Code turn re-sends the whole context, ~1 MB per call — and bodies
  are deleted after `body_retention_days` (default 14) while the row, and with it every
  aggregate and the monthly cost quota, stays. A **refused** call stores its reason but
  not its request (the list's preview column still shows what was asked). All stats
  settings are read at startup only.

---

## Endpoint reference

### OpenAI-compatible

| Method | Path | Notes |
|---|---|---|
| `GET` | `/v1/models` | catalog filtered by the caller's allow-list; `?type=chat\|decision\|image`; auth via Bearer, `x-api-key`, or separate `x-ai-hub-key: Bearer` |
| `GET` | `/v1/models/{id}` | single-model lookup; same authentication and allow-list |
| `POST` | `/v1/chat/completions` | chat; scheduled dispatch + failover; streaming; parking; `reasoning: off\|on\|auto` |
| `POST` | `/v1/completions` | completions; same routing |
| `POST` | `/v1/embeddings` | embeddings; same routing |
| `POST` | `/v1/systemone` | [decision models](#decision-models-system-one-v1systemone) (System One); same routing, decision models only; body forwarded verbatim; no stream; parks ≤ 2 s |
| `POST` | `/v1/audio/speech` | Native TTS binary passthrough; configured ComfyUI `tts`/`text2audio` aliases run synchronously through the generation queue and return audio |
| `POST` | `/v1/responses` | Responses API ↔ chat bridge; streaming; parking; `background:true` (async) |
| `GET` | `/v1/responses/{id}` | poll a background response (queued→…→completed/failed/cancelled) |
| `POST` | `/v1/responses/{id}/cancel` | cancel a background response |
| `POST` | `/v1/images/generations` | text→image (sync); may return a video/audio URL for such aliases |
| `POST` | `/v1/images/edits` | multipart image+mask edit (sync) |

### Anthropic-compatible

| Method | Path | Notes |
|---|---|---|
| `POST` | `/v1/messages` | [Claude Code frontdoor](#claude-code--anthropic-messages); verbatim on `anthropic` backends, translated on chat backends; streaming; parking; gateway auth via `x-api-key`, `Authorization: Bearer`, or separate `x-ai-hub-key: Bearer` |
| `POST` | `/v1/messages/count_tokens` | native upstream count, estimated for chat backends; same gateway authentication |

### Wyoming (Home Assistant voice)

With a `wyoming:` section in `config.yaml` (see `config.example.yaml`) the hub also
listens for the Wyoming protocol, so Home Assistant's "Wyoming Protocol" integration
gets speech-to-text and text-to-speech from it. The hub only translates: `stt_model` is
posted to a backend's `/v1/audio/transcriptions`, `tts_model` goes through
`/v1/audio/speech`. The protocol has **no authentication** and the listener speaks with
the master key, so keep the port inside a trusted LAN. Read at startup.

### Voice cloning & the reference library

**ComfyUI speech:** configure a generation alias with `task: tts` or `text2audio`,
an audio-saving output node and public mapping names `text` (or `prompt`),
`reference_audio` (a file input), `reference_text` and optionally `language`.
All candidates must share the reference-file mapping key, as well as the alias's
shared workflow/mapping contract. Inconsistent reference keys are refused before
dispatch. The backend needs `comfy_input_dir` for reference-file uploads. The Voice playground
lists these aliases even when their backend is busy/offline and offers an optional
model-specific language value (for example `German`, if that model expects it).

`/v1/audio/speech` accepts the same optional `"backend": "<name>"` pin as
`/v1/generations` (playground/testing); the response header `x-gateway-backend` names
where it ran.

The schema's `tts` block guesses `clone.required` (a zero-shot workflow without a preset
voice but with a transcript field counts as reference-only). An optional candidate key
`tts` corrects what the heuristics cannot know: `"clone_required": false` for a model that
also speaks without a reference (OmniVoice), and `"instruct_attributes": {category: [values]}`
for a style parameter with a fixed vocabulary. The latter appears as `tts.instruct_attributes`
and as `tts.controls.style.attributes`, so a client can offer a selection instead of free text.

```json
{"model":"ming-speech","input":"Guten Morgen.","voice":"lib:kai","params":{"language":"German","ref_text":"Transkript der Referenzaufnahme"}}
```

`input` supplies the workflow text; `params` supplies mapped controls.
`voice: "lib:<name>"` uploads the gateway's master recording to the selected
backend under a job-unique name, without requiring prior scp shipping. The explicit
`params.reference_text` / `params.ref_text` wins over the library transcript.
An alias transcript default is only a fallback for its own selected default voice;
it is never paired with a different library voice or an explicit audio upload.
Alternatively, `input_audio` accepts a base64 recording, data URI or permitted HTTP(S)
URL; it cannot be combined with an explicit `voice` and overrides an alias's voice
default. A raw `voice` maps to the workflow's
`voice` field, or to its reference-file field when no voice field exists; backend
paths retain the normal admin/`client_path` restrictions.

The response contains the first audio artifact, with its actual Content-Type and
`x-gateway-backend` / `x-gateway-job-id` headers. No format conversion is performed:
omitting `response_format` returns the workflow's format; explicit `wav`, `mp3`,
`flac`, `opus` or `aac` must match the generated artifact or the call returns 400
after generation (the audio remains in the job). Unsupported formats are refused
before generation. Workflow failures or missing audio return 502. Jobs remain
inspectable through `/v1/jobs`; `/v1/generations` is unchanged.

The following scp requirements apply to **native file-based TTS**, not ComfyUI:

**Backend constraint (measured, not assumed):** LocalAI has **no upload API**, and
cloning-capable TTS models (e.g. `qwen3-tts-cpp-customvoice`) read `voice` strictly
as a **local file on the backend host** — base64/data-URIs are ignored and URLs are
treated as file names. (`omnivoice-cpp` ignores `voice` entirely — it never clones.)

The gateway therefore keeps a **voice reference library** (Playground → Voice):

- **Upload a WAV once** — the master copy lives on the gateway (`voiceref/`, kept
  out of git and deploys). Listen, re-ship or delete entries from the panel.
- An empty *ref text* is **auto-transcribed** by the gateway's local faster-whisper
  (CPU; `whisper_model` setting, default `small`). A backend serving a `whisper*`
  model is used as fallback.
- The file is **shipped via scp to every configured target** (one per LocalAI host
  that serves a cloning model — routing/failover may pick any of them). A target is
  `user@host:/abs/host/dir` — the **host-side** dir, e.g. the source of the docker
  bind mount (`/root/localai/models/voices`). Separately, *voice dir (model view)*
  is the path **as the model sees it** (the container path, e.g. `/models/voices`);
  that single path goes into `voice`, so it must be identical on every host.
  One-time setup per host: `ssh-copy-id` from the gateway host (root login via
  password is usually disabled — `PermitRootLogin prohibit-password`; append the
  gateway's `/root/.ssh/id_ed25519.pub` to the host's `authorized_keys` instead).
- Use an entry as `voice: "lib:<name>"` — API body, playground picker, or an
  alias's voice default; the gateway substitutes the shipped path + ref text
  (explicit client fields always win). Not-yet-shipped entries return a clear 409.

### Native generation + jobs

| Method | Path | Notes |
|---|---|---|
| `POST` | `/v1/generations` | run a generation alias (sync or `mode:"async"`); per-field reference images via `images: {param: base64\|URL}`, other file inputs (meshes) via `files: {param: base64\|URL}` |
| `GET` | `/v1/generations/{alias}/schema` | alias self-description: `params`, `images`, `files` (mesh uploads), optional `guide` / `prompt_template`, LoRA/fps info, `prompt_limit` |
| `GET` | `/v1/generations/{alias}/loras` | LoRAs valid for an alias (+ trigger words) |
| `GET` | `/v1/generations/{alias}/loras/{name}` | One LoRA's trigger words + status |
| `GET` | `/v1/jobs/{id}` | job status + results |
| `GET` | `/v1/jobs/{id}/result/{n}` | a result artifact (owner-gated) |
| `GET` | `/v1/jobs/{id}/input/{n}` | a stored reference image (owner-gated) |
| `POST` | `/v1/jobs/{id}/cancel` | cancel a queued/running job (interrupts ComfyUI; a cloud task — Meshy, Tripo — keeps running and is billed) |

`{id}` in the four `/v1/jobs/…` routes may also be a unique prefix of at least 8 hex
characters — e.g. the 12-character short id the console shows. Answers always carry the
full `job_id`. An ambiguous prefix is `409` ("ambiguous job id prefix, N matches: <id>,
<id>, …" — the full ids the caller may see, newest first, at most 20); a prefix that
matches nothing — or only another owner's job — is `404`.

### Other

| Method | Path | Notes |
|---|---|---|
| `GET` | `/health` | liveness (`status` + backend counts) for anyone; with an admin key (Bearer or `x-api-key`), a `/ui` session, or in bootstrap-open mode the full snapshot: per-backend health/`models_count`/`paid`/tok-s + busy/inflight + hosts + conflicts; `?verbose=1` adds every backend's model ids |
| `*` | `/ui/**` | the management console |

Every proxied LLM response carries **`x-gateway-backend`** (which backend served
the call) and, when a reasoning switch was requested, **`x-reasoning-control`**
(what was actually applied).

### Responses API bridge

Clients on LangChain.js (N8N's AI Agent, …) call `/v1/responses`; most backends
only speak `/v1/chat/completions`. The gateway translates request
(`input`/`instructions`/`tools` → `messages`/system/tool schema) and response
(`choices[0].message` → `output[…]`, token field renames) transparently, and
routes through the same dispatch/parking path as chat. `stream: true` is
supported (chat SSE → Responses SSE events). **`background: true`** runs the
request asynchronously per the official OpenAI pattern: it returns immediately
with a `queued` response object; poll `GET /v1/responses/{id}` until a terminal
state and cancel via `POST /v1/responses/{id}/cancel`. The background worker
parks in the shared queue using the Server tab's default park time — so long-running or busy
requests never time out the client connection. Thinking-model output arrives as
Responses-API **reasoning items/events** (see [Reasoning control](#reasoning-control)).

---

## Try it

```bash
KEY=sk-change-me ; B=http://localhost:4000

# List models (filtered by your key's allow-list)
curl $B/v1/models -H "Authorization: Bearer $KEY"

# Chat through an alias
curl $B/v1/chat/completions -H "Authorization: Bearer $KEY" \
  -H "Content-Type: application/json" \
  -d '{"model":"fast","messages":[{"role":"user","content":"hi"}]}'

# Embeddings
curl $B/v1/embeddings -H "Authorization: Bearer $KEY" \
  -H "Content-Type: application/json" \
  -d '{"model":"embedding","input":["hallo welt"]}'

# Text→image (sync, inline base64)
curl $B/v1/images/generations -H "Authorization: Bearer $KEY" \
  -H "Content-Type: application/json" \
  -d '{"model":"flux","prompt":"a red apple","size":"1024x1024","response_format":"b64_json"}'

# LoRAs valid for an alias
curl $B/v1/generations/flux/loras -H "Authorization: Bearer $KEY"

# Backend health snapshot (full view needs an admin key once the gateway is locked;
# add ?verbose=1 for every backend's model ids)
curl $B/health -H "Authorization: Bearer $KEY"
```

---

## Running & deploying

`ai-hub.service` is an example systemd unit (assumes `/opt/ai-hub` with
`venv/` next to `main.py`):

```bash
sudo install -m 0644 ai-hub.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now ai-hub
journalctl -u ai-hub -f
```

The unit runs as `root` (the voice-reference ship uses root's SSH key) inside a systemd
sandbox that works for root: `NoNewPrivileges`, `PrivateTmp`, `ProtectSystem=full`
(/usr, /boot, /etc read-only), the kernel/cgroup/clock protections, `RestrictSUIDSGID`,
`RestrictNamespaces` and a socket-family allow-list. It deliberately leaves `ProtectHome`
off (`~/.ssh`, the faster-whisper cache in `~/.cache`) and uses `full`, not `strict`
(the DBs, `jobs/`, `voiceref/` live in `/opt/ai-hub`). Running as a dedicated user is
possible but needs that user to own `/opt/ai-hub` and to hold its own SSH key on every
voice host — a decision for the operator, not the unit file.

`deploy.sh` is an rsync-over-SSH helper (`DEPLOY_HOST=root@host ./deploy.sh`):
syncs code (excluding `config.yaml`, `venv/`, the databases, `jobs/`, the managed-host/LAN
ssh keys, known_hosts files and tunnel sockets), installs requirements in a remote venv, syncs the
systemd unit, restarts.

**Upgrading an install from before 2026-09-08** (the rename) — do this BEFORE the
first `deploy.sh`, because a deploy into a fresh `/opt/ai-hub` brings none of the
excluded state with it (`config.yaml`, `store.db`, `secret.key`, `jobs/` are never
synced), and the `secret.key` a fresh install generates cannot decrypt the old
store's API keys. So MOVE the install, never re-create it beside the old one:

```bash
sudo systemctl stop llm-gateway.service
sudo mv /opt/llm-gateway /opt/ai-hub
sudo rm -rf /opt/ai-hub/venv          # its shebangs carry the old absolute path
DEPLOY_HOST=root@host ./deploy.sh     # rebuilds the venv, installs ai-hub.service
sudo systemctl disable llm-gateway.service
sudo rm /etc/systemd/system/llm-gateway.service
```

**Upgrading to the 2026-09-23 review release.** No manual migration: `stats.db` gets a
new index (`idx_calls_ts_backend`, the old `idx_calls_ts` is dropped) and `faults.db` a
`bkey` column on first start, both in place. What an operator will notice:

- **Console sign-in.** Every `/ui` session ends once — sign in again. The console now
  locks as soon as ANY user or a master `api_key` exists (before: only with an admin);
  the Users tab refuses a first user that is not an admin, and refuses removing,
  demoting or disabling the last admin while no master key is set.
- **Console actions are POST-only.** Old bookmarks or scripts that fired an action by
  GET (`/ui/backends/delete?…`, `/ui/job/<id>/cancel`, …) no longer run it: they get a
  `405` console page. A link into `/ui` from another site (or another port on the same
  host) lands on an intermediate page with a *Continue* link first. The Users page no
  longer stores reverse-DNS names by itself — they are offered as *(resolved)*, and
  *Save resolved names* stores them.
- **`/health` without an admin credential** answers `status` + backend counts only; the
  full snapshot needs the master or an admin key (or a console session), and model ids
  appear only with `?verbose=1` — adjust monitoring that parsed the old body.
- **Generation requests:** a reference image or `files` URL pointing at a private /
  loopback / link-local address is `400` until its range is listed in
  `ref_url_allow_cidrs`; a backend PATH in a file field's `params` is admin-only unless
  the field ticks *client may send a backend path* (`client_path`) in the Aliases media editor;
  a list or object in `params`, `prompt` or `negative_prompt` is `400`; an unreadable
  reference image is `400` instead of a silent placeholder.
- **Limits:** request bodies capped at `max_body_mb` (default 200 → `413`), async
  generation jobs at `max_queued_gen` (default 200 queued/running → `503`), a client's
  `ttl_s` at `jobs.max_ttl_s` (7 days).
- **Stats:** stored request/response bodies are now gzipped, capped at `body_max_kb`
  (256 per side, head + tail kept) and deleted after `body_retention_days` (14; the call
  rows stay) — the first start prunes older bodies. Statistic aggregates may be up to
  30 s old, the fault summary up to 5 s; at most 60 `401` rows per minute are logged.
- **Chat dispatch:** a `ReadTimeout` on a `paid` backend answers `504` instead of failing
  over (it was buying the answer twice); the connect timeout is 10 s (was 300 s), and
  every transport error (a reset, a closed keep-alive) now fails over. Client headers
  such as cookies, `x-forwarded-*`, `origin`/`referer`/`sec-*` and `accept-encoding` are
  no longer forwarded to backends. A stream the upstream breaks mid-answer ends with an
  in-band error event instead of a cut connection; aborted and dropped streams are
  booked (499/502) and count toward the cost quota.
- **Generation jobs:** a cloud task (Meshy/Tripo) is never created a second time once it
  exists — no failover or self-retry after that point, timeouts and outages end the job;
  a sync generation keeps running when the client disconnects (it is a job; poll it);
  a cancel stops only that job's own ComfyUI prompt and may take up to 15 s to return.
- **Service unit:** `ai-hub.service` gains a systemd sandbox (still `root`, see above);
  `deploy.sh` installs it — after the restart, check the voice-reference ship, *Scan
  network* and whisper transcription once.

> **Secrets & data never to commit:** `config.yaml`, `store.db` (+ `secret.key` —
> they travel together, keys encrypted at rest), `stats.db*`, `jobs.db*`,
> `jobs/`, `*.key`, and the managed-host files `thunder.key*`, `thunder-known_hosts/`,
> `thunder-ctl/`, `modelsrc.key*`, `modelsrc-known_hosts`, and the power-control files
> `power-keys/`, `power-known_hosts/`. All gitignored.

## License

Apache License 2.0 — see [LICENSE](LICENSE) and [NOTICE](NOTICE).
Copyright 2026 Kai.
