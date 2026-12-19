"""Phone view of the Media Playground and Media Jobs (/ui/m).

Read-only pages (GET only): generating posts to the desktop's own
/ui/playground/generate and /ui/playground/continue with `ret=m`, so there is ONE
generate/mask/stash path (admin.generate). Imports admin, never main; admin
registers the routes with a late import (mobile.register).
Spec: docs/superpowers/specs/2026-12-19-mobile-media-design.md (local).
"""
import html
import math
from typing import Optional

from fastapi import Request
from fastapi.responses import HTMLResponse

import adapters
import admin

_esc = lambda s: html.escape(str(s if s is not None else ""), quote=True)

CSS = """
html,body{height:auto;overflow:visible;display:block;margin:0}
body{font-size:16px;-webkit-text-size-adjust:100%}
.m-head{position:sticky;top:0;z-index:5;display:flex;align-items:center;gap:4px;
 background:var(--bg-2,#151920);border-bottom:1px solid var(--line-2,#2a313b);padding:0 8px}
.m-head a{color:var(--dim,#9aa5b1);text-decoration:none;padding:13px 12px;font-weight:500}
.m-head a.on{color:#fff;box-shadow:inset 0 -2px 0 var(--btn,#2563eb)}
.m-head .m-desk{margin-left:auto;font-size:13px}
main.m-main{padding:12px 12px 80px;overflow:visible;height:auto;max-width:720px;margin:0 auto}
.m-main h2{font-size:15px;margin:14px 0 8px}
.m-main label.m-l{display:block;font-size:13px;color:var(--dim,#9aa5b1);margin:12px 0 4px}
.m-main select,.m-main input[type=text],.m-main input[type=number],.m-main textarea{
 width:100%;box-sizing:border-box;font-size:16px;min-height:44px;padding:8px 10px}
.m-main textarea{min-height:96px}
.m-btn{min-height:44px;padding:0 16px;font-size:16px}
.m-row{display:flex;gap:8px;flex-wrap:wrap;align-items:center}
.m-chips{display:flex;gap:6px;flex-wrap:wrap}
.m-chips label{display:inline-flex;align-items:center;min-height:40px;padding:0 12px;border:1px solid var(--line-2,#2a313b);
 border-radius:20px;cursor:pointer;font-size:14px}
.m-chips input{position:absolute;opacity:0;pointer-events:none}
.m-chips input:checked+span{color:#fff}
.m-chips label:has(input:checked){background:var(--btn,#2563eb);border-color:var(--btn,#2563eb)}
.m-card{border:1px solid var(--line-2,#2a313b);border-radius:10px;padding:10px;margin:10px 0;background:var(--bg-2,#151920)}
.m-card-h{display:flex;justify-content:space-between;align-items:center;font-size:14px;margin-bottom:8px}
.m-prev{position:relative}
.m-prev img{display:block;width:100%;border-radius:6px}
.m-prev img.m-mprev{position:absolute;left:0;top:0;height:100%;opacity:.45;mix-blend-mode:screen;pointer-events:none}
.m-card .m-row>*{flex:1 1 auto}
.m-file{position:relative;overflow:hidden}
.m-file input{position:absolute;inset:0;opacity:0}
.m-gen{position:fixed;left:0;right:0;bottom:0;padding:10px 12px;background:var(--bg,#0f1115);
 border-top:1px solid var(--line-2,#2a313b);display:flex;gap:10px;align-items:center;z-index:4}
.m-gen button{flex:1;min-height:48px;font-size:17px}
.m-res img.result{width:100%;height:auto;border-radius:8px;display:block}
.m-res .m-acts{display:flex;gap:8px;margin:8px 0 18px}
.m-res .m-acts>*{flex:1}
.m-grid{display:grid;grid-template-columns:1fr 1fr;gap:8px}
.m-tile{display:block;text-decoration:none;color:inherit;border:1px solid var(--line-2,#2a313b);border-radius:8px;overflow:hidden;background:var(--bg-2,#151920)}
.m-tile .m-th{aspect-ratio:1/1;background:#0b0d11 center/cover no-repeat;display:flex;align-items:center;justify-content:center;color:var(--dim,#9aa5b1);font-size:12px}
.m-tile .m-th img{width:100%;height:100%;object-fit:cover;display:block}
.m-tile .m-tt{padding:6px 8px;font-size:12px;line-height:1.35}
.m-more{display:block;text-align:center;margin:14px 0}
"""


FORMATS = [("1:1", 1, 1), ("4:5", 4, 5), ("3:4", 3, 4), ("2:3", 2, 3),
           ("9:16", 9, 16), ("3:2", 3, 2), ("16:9", 16, 9)]
_PROMPTS = ("prompt", "text", "input_prompt")
_MAGIC = ("use_magic_prompt", "use_prompt_upsampler")
_CHOICE_SIZES = ("aspect_ratio", "size", "image_size", "resolution")


def format_sizes(w: int, h: int) -> list:
    """[(label, w, h)] — "Original" (the alias default), then every FORMATS ratio at the
    same pixel area, each side a multiple of 16 (latent models want that)."""
    area = w * h
    out = [("Original", w, h)]
    for label, a, b in FORMATS:
        fw = math.sqrt(area * a / b)
        out.append((label, max(16, int(round(fw / 16)) * 16), max(16, int(round(area / fw / 16)) * 16)))
    return out


def fields(cand: dict) -> dict:
    """What the phone shows for a candidate: prompt / negative / seed / magic param
    names (or None), the size control, the image slots (mask slots excluded — a mask
    is painted on its source's card) and {mask slot: source slot}. Everything else
    (steps, cfg, LoRAs, sampler, …) is not rendered and so never sent."""
    pairs = admin._pg_mask_pairs(cand)
    if adapters.cloud_kind(cand):
        pf, images, _ = adapters.public_fields(cand)
        params = {x["name"]: x for x in pf}
        defaults = {x["name"]: x.get("default") for x in pf}
        slots = [i["name"] for i in images]
        seed = "seed" if "seed" in params else None
    else:
        mapping = cand.get("mapping") or {}
        wf = cand.get("workflow_json") or {}
        imgs = set(adapters.image_params(wf, mapping))
        params = {p: {"name": p} for p in mapping if p not in imgs
                  and not adapters.is_file_param(p, mapping.get(p))}
        defaults = admin._alias_defaults(cand)
        slots = [p for p in mapping if p in imgs]
        seed = next((p for p in params if admin._drawn_param(p, mapping.get(p))
                     and (p == "seed" or (mapping[p] or {}).get("label", "").strip().lower() == "seed")), None)
    pick = lambda names: next((n for n in names if n in params), None)
    size = None
    if "width" in params and "height" in params:
        num = lambda v: int(v) if isinstance(v, (int, float)) and not isinstance(v, bool) and v > 0 else 1024
        size = {"kind": "wh", "w": "width", "h": "height",
                "dw": num(defaults.get("width")), "dh": num(defaults.get("height"))}
    else:
        ch = next((n for n in _CHOICE_SIZES if n in params and params[n].get("choices")), None)
        if ch:
            d = defaults.get(ch)
            size = {"kind": "choice", "name": ch, "choices": [str(c) for c in params[ch]["choices"]],
                    "default": "" if d is None else str(d)}
    return {"prompt": pick(_PROMPTS), "negative": pick(("negative_prompt",)), "seed": seed,
            "magic": pick(_MAGIC), "size": size,
            "slots": [s for s in slots if s not in pairs], "pairs": pairs}


def visible_params(cand: Optional[dict]) -> list:
    """The scalar params the phone renders (and so the only p__ values it carries)."""
    if not cand:
        return []
    f = fields(cand)
    out = [f[k] for k in ("prompt", "negative", "seed", "magic") if f[k]]
    s = f["size"]
    if s:
        out += [s["w"], s["h"]] if s["kind"] == "wh" else [s["name"]]
    return out


def page(title: str, body: str, active: str, refresh: Optional[int] = None,
         scripts: str = "") -> str:
    """The phone page shell: own small header (Create | Jobs | Desktop), the console's
    colours and live morph (_LIVE_JS), scripts after </main> on EVERY render (a live
    page never gains a <script> later)."""
    live = f' data-live="{int(refresh)}"' if refresh else ""
    tab = lambda href, key, label: (f'<a href="{href}"{" class=on" if active == key else ""}>'
                                    f'{label}</a>')
    desk = "/ui/jobs?sub=media" if active == "jobs" else "/ui/playground?sub=media"
    head = (f'<div class="m-head">{tab("/ui/m", "create", "Create")}'
            f'{tab("/ui/m/jobs", "jobs", "Jobs")}'
            f'<a class="m-desk" href="{desk}">Desktop</a></div>')
    return (f'<!doctype html><html lang="en"><head><meta charset="utf-8">'
            f'<meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover">'
            f'<title>{_esc(title)} · AI-Hub</title>'
            f'<style>{admin._CSS}{CSS}</style></head><body>{head}'
            f'<main class="m-main"{live}>{body}</main>'
            f'{scripts}{admin._CONFIRM_JS}{admin._LIVE_JS}</body></html>')


async def create_page(request: Request):
    return HTMLResponse(page("Create", "<h2>Create</h2>", "create"))


async def jobs_page(request: Request):
    return HTMLResponse(page("Jobs", "<h2>Jobs</h2>", "jobs"))


async def job_page(job_id: str, request: Request):
    return HTMLResponse(page("Job", "<h2>Job</h2>", "jobs"))


async def thumb(job_id: str, request: Request):
    return HTMLResponse("", status_code=404)


def register(app) -> None:
    app.add_api_route("/ui/m", create_page, methods=["GET"])
    app.add_api_route("/ui/m/jobs", jobs_page, methods=["GET"])
    app.add_api_route("/ui/m/job/{job_id}", job_page, methods=["GET"])
    app.add_api_route("/ui/m/thumb/{job_id}", thumb, methods=["GET"])
