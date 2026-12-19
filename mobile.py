"""Phone view of the Media Playground and Media Jobs (/ui/m).

Read-only pages (GET only): generating posts to the desktop's own
/ui/playground/generate and /ui/playground/continue with `ret=m`, so there is ONE
generate/mask/stash path (admin.generate). Imports admin, never main; admin
registers the routes with a late import (mobile.register).
Spec: docs/superpowers/specs/2026-12-19-mobile-media-design.md (local).
"""
import hashlib
import html
import math
from typing import Optional
from urllib.parse import urlencode

from fastapi import Request
from fastapi.responses import HTMLResponse

import adapters
import admin
import jobs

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


def return_query(model: str, submitted: dict, cand: Optional[dict], job_id: str = "",
                 edit: bool = False) -> str:
    """The /ui/m query after a mobile generate / Continue editing: model, edit, job and
    only the p__ values of the fields the phone shows (visible_params)."""
    keep = set(visible_params(cand))
    q = {"model": model, **({"edit": "1"} if edit else {}), **({"job": job_id} if job_id else {})}
    q.update({f"p__{p}": v for p, v in submitted.items() if p in keep and str(v) != ""})
    return urlencode(q)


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


# ── Create page ────────────────────────────────────────────────────────────────
# Photo shrink (Kai 2026-12-19: longest side 2048 px, JPEG ~0.92, EXIF applied), the
# card actions (Remove / new photo), the format chips and the model switch. ES5.
SHRINK_JS = r"""<script>(function(){
if(window.gwMCreate)return;window.gwMCreate=1;
var MAX=2048;
function card(el){while(el&&!(el.classList&&el.classList.contains('m-card')))el=el.parentNode;return el;}
function setFile(inp,blob,name){
 try{var dt=new DataTransfer();dt.items.add(new File([blob],name,{type:blob.type}));inp.files=dt.files;return true;}
 catch(e){return false;}
}
function shown(c,url){
 var im=c.querySelector('.m-prev img.m-src');im.src=url;im.hidden=false;
 var cl=c.querySelector('input[data-clear]');if(cl)cl.disabled=true;
 var st=c.querySelector('.m-st');if(st)st.textContent='new photo';
 var e=document.createEvent('Event');e.initEvent('m-image',true,true);c.dispatchEvent(e);
}
function draw(src,w,h,done){
 var s=Math.min(1,MAX/Math.max(w,h)),cw=Math.round(w*s),ch=Math.round(h*s);
 var cv=document.createElement('canvas');cv.width=cw;cv.height=ch;
 cv.getContext('2d').drawImage(src,0,0,cw,ch);cv.toBlob(function(b){done(b,cw,ch);},'image/jpeg',0.92);
}
document.addEventListener('change',function(e){
 var inp=e.target;if(!inp||!inp.hasAttribute||!inp.hasAttribute('data-shrink'))return;
 var f=inp.files&&inp.files[0],c=card(inp);if(!f||!c)return;
 var url=URL.createObjectURL(f);
 function fin(b,w,h){
  if(b&&setFile(inp,b,(f.name||'photo').replace(/\.[^.]*$/,'')+'.jpg')){shown(c,URL.createObjectURL(b));c.setAttribute('data-w',w);c.setAttribute('data-h',h);}
  else shown(c,url);
 }
 var img=new Image();
 img.onload=function(){
  var w=img.naturalWidth,h=img.naturalHeight;
  if(Math.max(w,h)<=MAX&&f.type!=='image/heic'){c.setAttribute('data-w',w);c.setAttribute('data-h',h);shown(c,url);return;}
  draw(img,w,h,fin);
 };
 img.onerror=function(){shown(c,url);};
 img.src=url;
});
document.addEventListener('click',function(e){
 var t=e.target;if(!t||!t.closest)return;
 var rm=t.closest('[data-remove]');
 if(rm){var c=card(rm),im=c.querySelector('.m-prev img.m-src'),mp=c.querySelector('img.m-mprev');
  im.hidden=true;im.removeAttribute('src');if(mp){mp.hidden=true;}
  var cl=c.querySelector('input[data-clear]');if(cl)cl.disabled=false;
  var fi=c.querySelector('input[type=file]');if(fi)fi.value='';
  var st=c.querySelector('.m-st');if(st)st.textContent='empty';
  var ta=c.querySelector('textarea[data-maskdata]');if(ta)ta.value='';
  var mc=c.querySelector('input[data-mclear]');if(mc)mc.disabled=false;
  var e2=document.createEvent('Event');e2.initEvent('m-image',true,true);c.dispatchEvent(e2);return;}
 var fmt=t.closest('input[data-fmt]');
 if(fmt){var f=fmt.form,w=f.querySelector('input[data-fw]'),h=f.querySelector('input[data-fh]');
  var v=fmt.value;if(!w||!h)return;
  if(v===''){w.disabled=true;h.disabled=true;}else{var p=v.split('x');w.value=p[0];h.value=p[1];w.disabled=false;h.disabled=false;}}
});
window.gwMSwitch=function(sel){
 var f=sel.form,q='model='+encodeURIComponent(f.elements.model.value);
 var fr=sel.getAttribute('data-from');if(fr)q+='&from='+encodeURIComponent(fr);
 if(f.elements.edit&&f.elements.edit.checked)q+='&edit=1';
 var xs=f.querySelectorAll('[name^="p__"]');
 for(var i=0;i<xs.length;i++){var x=xs[i];
  if(x.disabled||x.value===''||(x.type==='hidden'&&x.hasAttribute('data-off')))continue;
  if((x.type==='checkbox'||x.type==='radio')&&!x.checked)continue;
  q+='&'+encodeURIComponent(x.name)+'='+encodeURIComponent(x.value);}
 location.href='/ui/m?'+q;
};
})();</script>"""


def _kept_url(stash: dict, key: str) -> str:
    v = stash.get(key) if key else None
    if isinstance(v, tuple) and admin._pg_is_image(v[1]):
        return (f"/ui/playground/kept/{admin._q(key)}?v="
                f"{hashlib.sha1(bytes(v[1])).hexdigest()[:12]}")
    return ""


def _card(slot: str, label: str, url: str, mask_slot: str = "", murl: str = "") -> str:
    """One image slot: preview of exactly what is sent (the kept picture, or the new
    photo), Choose photo (shrunk in the browser), Remove; a mask source also gets
    Paint mask + the hidden mask fields the editor writes (same names as the desktop)."""
    st = "kept" if url else "empty"
    prev = (f'<img class="m-src" src="{_esc(url)}" alt="">' if url else '<img class="m-src" hidden alt="">')
    mprev = ""
    mfields = mbtn = ""
    if mask_slot:
        mprev = (f'<img class="m-mprev" src="{_esc(murl)}" alt="">' if murl else
                 '<img class="m-mprev" hidden alt="">')
        mbtn = (f'<button type="button" class="btn secondary m-btn" data-paint="{_esc(mask_slot)}">'
                f'✏ Paint mask</button>')
        mfields = (f'<textarea name="maskdata__{_esc(mask_slot)}" data-maskdata hidden></textarea>'
                   f'<input type="hidden" name="clear__{_esc(mask_slot)}" value="on" data-mclear disabled>')
    return (f'<div class="m-card" data-slot="{_esc(slot)}"'
            f'{f" data-mask-slot={chr(34)}{_esc(mask_slot)}{chr(34)}" if mask_slot else ""}>'
            f'<div class="m-card-h"><b>{_esc(label)}</b><span class="m-st muted">{st}</span></div>'
            f'<div class="m-prev">{prev}{mprev}</div>'
            f'<div class="m-row" style="margin-top:8px">'
            f'<label class="btn secondary m-btn m-file">📷 Choose photo'
            f'<input type="file" name="img__{_esc(slot)}" accept="image/*" data-shrink></label>'
            f'{mbtn}<button type="button" class="btn secondary m-btn" data-remove>✕</button></div>'
            f'<input type="hidden" name="clear__{_esc(slot)}" value="on" data-clear disabled>'
            f'{mfields}</div>')


def _model_select(rows: list, model: str) -> str:
    opts = ""
    for r in rows:
        label = r.get("name") or r["id"]
        if r.get("price_label"):
            label += " · " + r["price_label"]
        opts += (f'<option value="{_esc(r["id"])}"{" selected" if r["id"] == model else ""}>'
                 f'{_esc(label)}</option>')
    return (f'<select name="model" data-from="{_esc(model)}" onchange="gwMSwitch(this)">'
            f'{opts}</select>')


def result_html(job_id: str, job: Optional[dict], *, ret_query: str = "") -> tuple:
    """(HTML, live seconds or None) of a job's result on the phone: pictures full width,
    one below the other, each with Continue editing (POST, ret=m) and Download; text
    results (the prompt) readable below."""
    if not job:
        return f"<p class='bad'>job {_esc(job_id)} not found</p>", None
    st = job.get("status")
    if st in ("queued", "running"):
        return (f"<p>⏳ <b>Generating…</b> <span class='muted'>{_esc(st)} · "
                f"{_esc(job.get('alias'))}</span></p>"), 2
    if st == "failed":
        return (f"<p class='bad'>✗ failed</p><pre class='err'>{_esc(job.get('error'))}</pre>"), None
    cells, texts = [], []
    for r in job.get("results", []):
        src = f"/ui/playground/result/{admin._q(job_id)}/{r['n']}"
        name = r.get("name") or ""
        dl = f' download="{_esc(name)}"' if name else " download"
        if admin._is_text_result(r):
            rp = jobs.result_path(job_id, r["n"])
            texts.append(admin._text_result_html(rp[0] if rp else None, src, name or f"artifact {r['n']}", dl))
            continue
        if (r.get("mime") or "").lower().startswith("image/"):
            cells.append(
                f'<div><img class="result" src="{src}" alt="">'
                f'<div class="m-acts">'
                f'<form method="post" action="/ui/playground/continue/{admin._q(job_id)}/{r["n"]}">'
                f'<input type="hidden" name="ret" value="m">'
                f'<button class="btn m-btn" style="width:100%">↻ Continue editing</button></form>'
                f'<a class="btn secondary m-btn" href="{src}"{dl}>⬇ Download</a></div></div>')
        else:
            cells.append(f"<div>{admin._media_tag(src, r.get('mime'), r.get('kind'), cls='result', name=name)}</div>")
    body = "".join(cells) + "".join(texts)
    return (f"<div class='m-res'>{body or '<p class=muted>No artifacts.</p>'}</div>"), None


def create_body(qp, user: str, status_msg: str = "") -> tuple:
    """(body, live seconds) of /ui/m — also what generate() renders on a refused
    mobile submit (with `status_msg`), so the typed prompt and kept photos survive."""
    job_id = qp.get("job", "") or ""
    job = jobs.get(job_id) if job_id else None
    live = bool(job and job.get("status") in ("queued", "running"))
    edit = qp.get("edit", "") == "1"
    rows = admin._pg_model_rows("image", live)
    if edit:
        rows = admin._pg_edit_rows(rows)
    model = qp.get("model", "") or ""
    if not any(r["id"] == model for r in rows):
        model = rows[0]["id"] if rows else ""
    cand = admin._media_candidate(model, rows) if model else None
    row = next((r for r in rows if r["id"] == model), None)
    msg = f"<p class='bad'>{_esc(status_msg)}</p>" if status_msg else ""
    if not cand:
        return (msg + "<p class='hint'>No image models available"
                + (" that edit with a mask" if edit else "") + ".</p>"), None
    f = fields(cand)
    vqp = dict(qp)
    vqp["model"] = model
    vals = admin._pg_switch_vals(vqp, cand, visible_params(cand), rows)
    stash = admin._pg_images.get(user, {})
    pairs = f["pairs"]
    src_of_mask = {s: m for m, s in pairs.items()}
    srcmap = admin._pg_slot_sources(stash, f["slots"] + list(pairs), pairs)
    price = admin._media_price_long((row or {}).get("price")) if row else ""
    h = (f'{msg}<form method="post" action="/ui/playground/generate" enctype="multipart/form-data" '
         f'data-live-skip>'
         f'<input type="hidden" name="ret" value="m"><input type="hidden" name="type" value="image">'
         f'<label class="m-l">Model</label>{_model_select(rows, model)}'
         f'<label class="ckbox" style="margin-top:8px"><input type="checkbox" name="edit" value="1"'
         f'{" checked" if edit else ""} onchange="gwMSwitch(this.form.elements.model)"> '
         f'only models that edit with a mask</label>'
         + (f"<div class='muted' style='font-size:13px'>{price}</div>" if price else ""))
    for slot in f["slots"]:
        ms = src_of_mask.get(slot, "")
        h += _card(slot, slot.replace("_", " "), _kept_url(stash, srcmap.get(slot, "")),
                   ms, _kept_url(stash, srcmap.get(ms, "")) if ms else "")
    if f["prompt"]:
        h += (f'<label class="m-l">Prompt</label>'
              f'<textarea name="p__{_esc(f["prompt"])}">{_esc(vals.get(f["prompt"], ""))}</textarea>')
    if f["negative"]:
        h += (f'<label class="m-l">Negative prompt</label>'
              f'<textarea name="p__{_esc(f["negative"])}" style="min-height:60px">'
              f'{_esc(vals.get(f["negative"], ""))}</textarea>')
    s = f["size"]
    if s and s["kind"] == "wh":
        cur = (vals.get(s["w"], ""), vals.get(s["h"], ""))
        chosen = qp.get(f"p__{s['w']}") and qp.get(f"p__{s['h']}")
        chips = ""
        for label, w, hh in format_sizes(s["dw"], s["dh"]):
            val = "" if label == "Original" else f"{w}x{hh}"
            on = (not chosen and label == "Original") or (chosen and label != "Original"
                                                          and (str(w), str(hh)) == cur)
            chips += (f'<label><input type="radio" name="m_fmt" value="{val}" data-fmt'
                      f'{" checked" if on else ""}><span>{label}</span></label>')
        dis = "" if chosen else " disabled"
        h += (f'<label class="m-l">Format <span class="muted">(text → image; an edited photo keeps its size)</span></label>'
              f'<div class="m-chips">{chips}</div>'
              f'<input type="hidden" name="p__{_esc(s["w"])}" value="{_esc(cur[0])}" data-fw{dis}>'
              f'<input type="hidden" name="p__{_esc(s["h"])}" value="{_esc(cur[1])}" data-fh{dis}>')
    elif s:
        cur = qp.get(f"p__{s['name']}", "")
        chips = (f'<label><input type="radio" name="p__{_esc(s["name"])}" value=""'
                 f'{" checked" if not cur else ""}><span>Default</span></label>')
        for c in s["choices"]:
            chips += (f'<label><input type="radio" name="p__{_esc(s["name"])}" value="{_esc(c)}"'
                      f'{" checked" if c == cur else ""}><span>{_esc(c)}</span></label>')
        h += f'<label class="m-l">Format</label><div class="m-chips">{chips}</div>'
    if f["seed"]:
        h += (f'<label class="m-l">Seed <span class="muted">(empty = 🎲)</span></label>'
              f'<input type="number" name="p__{_esc(f["seed"])}" inputmode="numeric" '
              f'value="{_esc(qp.get("p__" + f["seed"], ""))}" placeholder="🎲 random">')
    if f["magic"]:
        on = str(vals.get(f["magic"], "")).lower() in ("true", "1", "on")
        h += (f'<input type="hidden" name="p__{_esc(f["magic"])}" value="false">'
              f'<label class="ckbox" style="margin-top:12px"><input type="checkbox" '
              f'name="p__{_esc(f["magic"])}" value="true"{" checked" if on else ""}> Magic prompt</label>')
    h += ('<div class="m-gen"><button class="btn">Generate</button></div></form>')
    refresh = None
    if job_id:
        res, refresh = result_html(job_id, job)
        h += f"<h2>Result</h2>{res}"
    return h, refresh


async def create_page(request: Request):
    body, refresh = create_body(request.query_params, admin._session_user(request) or "default")
    return HTMLResponse(page("Create", body, "create", refresh=refresh, scripts=SHRINK_JS))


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
