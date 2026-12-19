"""Phone view of the Media Playground and Media Jobs (/ui/m).

Read-only pages (GET only): generating posts to the desktop's own
/ui/playground/generate and /ui/playground/continue with `ret=m`, so there is ONE
generate/mask/stash path (admin.generate). Imports admin, never main; admin
registers the routes with a late import (mobile.register).
Spec: docs/superpowers/specs/2026-12-19-mobile-media-design.md (local).
"""
import asyncio
import hashlib
import html
import io
import json
import math
import time
from typing import Optional
from urllib.parse import urlencode

from fastapi import Request
from fastapi.responses import FileResponse, HTMLResponse, Response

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
.m-chips label{position:relative;display:inline-flex;align-items:center;min-height:40px;padding:0 12px;border:1px solid var(--line-2,#2a313b);
 border-radius:20px;cursor:pointer;font-size:14px}
.m-chips input{position:absolute;left:0;top:0;width:1px;height:1px;opacity:0;pointer-events:none}
.m-chips input:checked+span{color:#fff}
.m-chips label:has(input:checked){background:var(--btn,#2563eb);border-color:var(--btn,#2563eb)}
.m-card{border:1px solid var(--line-2,#2a313b);border-radius:10px;padding:10px;margin:10px 0;background:var(--bg-2,#151920)}
.m-card-h{display:flex;justify-content:space-between;align-items:center;font-size:14px;margin-bottom:8px}
.m-prev{position:relative}
.m-prev img{display:block;width:100%;border-radius:6px}
.m-prev img.m-mprev{position:absolute;left:0;top:0;height:100%;opacity:.45;mix-blend-mode:screen;pointer-events:none}
.m-card .m-row>*{flex:1 1 auto}
.m-card .m-row>.m-x{flex:0 0 56px}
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
        labels = {i["name"]: i.get("label") or i["name"] for i in images}
        seed = "seed" if "seed" in params else None
    else:
        mapping = cand.get("mapping") or {}
        wf = cand.get("workflow_json") or {}
        imgs = set(adapters.image_params(wf, mapping))
        params = {p: {"name": p} for p in mapping if p not in imgs
                  and not adapters.is_file_param(p, mapping.get(p))}
        defaults = admin._alias_defaults(cand)
        slots = [p for p in mapping if p in imgs]
        labels = {p: ((mapping[p] or {}).get("label") or "").strip() or p for p in slots}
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
            "slots": [s for s in slots if s not in pairs], "pairs": pairs,
            "labels": {s: labels.get(s, s) for s in slots}}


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
            f'<title>{_esc(title)} · AI-Hub</title>{APP_HEAD}'
            f'<style>{admin._CSS}{CSS}{EDITOR_CSS}</style></head><body>{head}'
            f'<main class="m-main"{live}>{body}</main>'
            f'{scripts}{admin._CONFIRM_JS}{admin._LIVE_JS}{APP_JS}</body></html>')


# ── Web app (install to the home screen) ───────────────────────────────────────
# Manifest, icons and service worker live OUTSIDE /ui: the browser fetches them without
# the session cookie, and a locked gateway answers /ui with the login redirect — no
# "Install app" then, and no error anywhere. Scope /ui/ keeps login, results and
# downloads inside the app window; it starts on the phone view.
THEME = "#0f1115"
APP_HEAD = ('<link rel="manifest" href="/m-app/manifest.webmanifest">'
            f'<meta name="theme-color" content="{THEME}">'
            '<meta name="mobile-web-app-capable" content="yes">'
            '<meta name="apple-mobile-web-app-capable" content="yes">'
            '<meta name="apple-mobile-web-app-status-bar-style" content="black-translucent">'
            '<meta name="apple-mobile-web-app-title" content="AI-Hub">'
            '<link rel="apple-touch-icon" href="/m-app/icon-180.png">')
APP_JS = ("<script>if('serviceWorker' in navigator){try{"
          "navigator.serviceWorker.register('/m-app/sw.js',{scope:'/ui/'})"
          "['catch'](function(){});}catch(e){}}</script>")
ICON_SIZES = (180, 192, 512)
MANIFEST = {
    "name": "AI-Hub", "short_name": "AI-Hub", "id": "/ui/m",
    "start_url": "/ui/m", "scope": "/ui/", "display": "standalone",
    "orientation": "portrait", "background_color": THEME, "theme_color": THEME,
    "icons": [{"src": f"/m-app/icon-{s}.png", "sizes": f"{s}x{s}", "type": "image/png",
               "purpose": "any maskable"} for s in (192, 512)],
}
# Network only — the hub is live data; the worker exists so browsers treat it as an app.
# It never answers a request itself (uploads, redirects and downloads stay untouched).
SW_JS = ("self.addEventListener('install',function(){self.skipWaiting();});"
         "self.addEventListener('activate',function(e){e.waitUntil(self.clients.claim());});"
         "self.addEventListener('fetch',function(){});")   # no respondWith: the browser fetches as always
_icons: dict = {}


def _draw_icon(size: int) -> bytes:
    """Blue→violet square (full bleed, so a maskable crop never shows an edge) with a
    white sparkle inside the 60 % safe zone. Drawn 4× and scaled down (smooth edges)."""
    from PIL import Image, ImageDraw
    S = size * 4
    top, bot = (37, 99, 235), (124, 58, 237)
    im = Image.new("RGB", (S, S))
    d = ImageDraw.Draw(im)
    for y in range(S):
        t = y / (S - 1)
        d.line([(0, y), (S, y)], fill=tuple(round(a + (b - a) * t) for a, b in zip(top, bot)))

    def star(cx, cy, r, w):
        d.polygon([(cx, cy - r), (cx + w, cy - w), (cx + r, cy), (cx + w, cy + w),
                   (cx, cy + r), (cx - w, cy + w), (cx - r, cy), (cx - w, cy - w)],
                  fill=(255, 255, 255))
    star(S * 0.46, S * 0.54, S * 0.26, S * 0.06)
    star(S * 0.70, S * 0.30, S * 0.10, S * 0.025)
    out = io.BytesIO()
    im.resize((size, size), Image.LANCZOS).save(out, "PNG", optimize=True)
    return out.getvalue()


async def app_manifest(request: Request):
    return Response(json.dumps(MANIFEST), media_type="application/manifest+json",
                    headers={"Cache-Control": "public, max-age=3600"})


async def app_icon(size: int, request: Request):
    if size not in ICON_SIZES:
        return Response(status_code=404)
    if size not in _icons:
        _icons[size] = await asyncio.to_thread(_draw_icon, size)
    return Response(_icons[size], media_type="image/png",
                    headers={"Cache-Control": "public, max-age=86400"})


async def app_sw(request: Request):
    return Response(SW_JS, media_type="text/javascript",
                    headers={"Service-Worker-Allowed": "/ui/", "Cache-Control": "no-cache"})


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
 img.onerror=function(){            // HEIC & co.: the server makes a JPEG of it
  var st=c.querySelector('.m-st');if(st)st.textContent='converting…';
  var fd=new FormData();fd.append('file',f,f.name||'photo');
  var x=new XMLHttpRequest();x.open('POST','/ui/m/convert');x.responseType='blob';
  x.onload=function(){
   if(x.status===200&&x.response){var b=x.response,j=new Image(),u=URL.createObjectURL(b);
    j.onload=function(){setFile(inp,b,(f.name||'photo').replace(/\.[^.]*$/,'')+'.jpg');
     c.setAttribute('data-w',j.naturalWidth);c.setAttribute('data-h',j.naturalHeight);shown(c,u);};
    j.onerror=bad;j.src=u;}
   else bad();};
  x.onerror=bad;x.send(fd);
 };
 function bad(){inp.value='';var st=c.querySelector('.m-st');if(st)st.textContent='empty';
  window.alert('This photo format cannot be read. Choose a JPEG or PNG.');}
 img.src=url;
});
// Generate uploads the photo and waits for the job row: show that at once, and take
// the button away so a second tap cannot start a second job.
document.addEventListener('submit',function(e){
 var b=e.target.querySelector&&e.target.querySelector('[data-gen]');if(!b)return;
 if(b.disabled){e.preventDefault();return;}
 setTimeout(function(){b.disabled=true;b.textContent='\u23f3 Sending\u2026';},0);
});
window.addEventListener('pageshow',function(){       // back button (bfcache): usable again
 var b=document.querySelector('[data-gen]');if(b){b.disabled=false;b.textContent='Generate';}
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
 var add=t.closest('[data-addref]');
 if(add){var nx=add.form.querySelector('.m-card[hidden]');if(nx)nx.hidden=false;
  if(!add.form.querySelector('.m-card[hidden]'))add.hidden=true;return;}
 var fmt=t.closest('input[data-fmt]');
 if(fmt){var f=fmt.form,w=f.querySelector('input[data-fw]'),h=f.querySelector('input[data-fh]');
  var v=fmt.value;if(!w||!h)return;
  if(v===''){w.disabled=true;h.disabled=true;}else{var p=v.split('x');w.value=p[0];h.value=p[1];w.disabled=false;h.disabled=false;}}
});
window.gwMSwitch=function(sel){
 var f=sel.form,q='model='+encodeURIComponent(f.elements.model.value);
 // A picked photo or painted mask is not on the server yet: a plain link would drop it.
 // Post the form instead (model = the old one, its slots); it reopens on the new one.
 var fr0=sel.getAttribute('data-from')||'',pend=false,ins=f.querySelectorAll('input[type=file]'),i0;
 for(i0=0;i0<ins.length;i0++)if(ins[i0].files&&ins[i0].files.length)pend=true;
 ins=f.querySelectorAll('textarea[data-maskdata]');
 for(i0=0;i0<ins.length;i0++)if(ins[i0].value)pend=true;
 ins=f.querySelectorAll('input[data-clear],input[data-mclear]');
 for(i0=0;i0<ins.length;i0++)if(!ins[i0].disabled)pend=true;
 if(pend&&fr0){var h=document.createElement('input');h.type='hidden';h.name='switch_to';
  h.value=f.elements.model.value;f.appendChild(h);f.elements.model.value=fr0;
  var gb=f.querySelector('[data-gen]');if(gb){gb.disabled=true;gb.textContent='\u23f3 Switching\u2026';}
  f.submit();return;}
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


# ── Full-screen mask editor ────────────────────────────────────────────────────
# Outside <main> (a running job's live tick morphs <main>; an open editor must survive
# it). One finger paints/erases, two fingers pinch-zoom and pan (a stroke the second
# finger interrupts is taken back). Done writes the desktop's mask contract into the
# card's maskdata__<slot>: black/white PNG at the photo's own size, white = change.
EDITOR_CSS = """
#m-editor{position:fixed;left:0;top:0;right:0;bottom:0;z-index:50;background:#000;display:flex;flex-direction:column}
#m-editor[hidden]{display:none}
.me-stage{flex:1;position:relative;overflow:hidden;touch-action:none}
.me-wrap{position:absolute;left:0;top:0}
.me-wrap img,.me-wrap canvas{position:absolute;left:0;top:0;width:100%;height:100%;display:block;max-width:none}
.me-wrap canvas{opacity:.45}
.me-bar{display:flex;flex-wrap:wrap;gap:6px;align-items:center;padding:8px 8px calc(8px + env(safe-area-inset-bottom));background:#151920}
.me-bar button{min-height:44px;min-width:44px;font-size:16px}
.me-bar button[aria-pressed=true]{background:var(--btn,#2563eb);color:#fff}
.me-bar input[type=range]{flex:1 1 100%;height:32px}
.me-bar .me-done{margin-left:auto}
"""

EDITOR_HTML = (
    '<div id="m-editor" hidden><div class="me-stage"><div class="me-wrap">'
    '<img alt=""><canvas></canvas></div></div>'
    '<div class="me-bar"><input type="range" class="me-size" min="8" max="160" value="48" '
    'aria-label="Brush size">'
    '<button type="button" class="btn secondary" data-me="paint" aria-pressed="true">🖌 Paint</button>'
    '<button type="button" class="btn secondary" data-me="erase" aria-pressed="false">⌫ Erase</button>'
    '<button type="button" class="btn secondary" data-me="undo" aria-label="Undo">↶</button>'
    '<button type="button" class="btn secondary" data-me="clear" aria-label="Clear">🗑</button>'
    '<button type="button" class="btn secondary" data-me="cancel">Cancel</button>'
    '<button type="button" class="btn me-done" data-me="done">Done</button></div></div>')

EDITOR_JS = r"""<script>
function mMaskToBW(a){var o=new Uint8ClampedArray(a.length);
 for(var i=0;i<a.length;i+=4){var v=a[i+3]>=128?255:0;o[i]=o[i+1]=o[i+2]=v;o[i+3]=255;}return o;}
(function(){
if(typeof document==='undefined'||window.gwMEditor)return;
var ed,stage,wrap,img,cv,cx,card=null,tool='paint',undo=[],pts={},drawing=false,last=null,
 v={s:1,tx:0,ty:0},pinch=null,W=0,H=0;
function q(s){return ed.querySelector(s);}
function apply(){var s=wrap.style;s.left=v.tx+'px';s.top=v.ty+'px';s.width=(W*v.s)+'px';s.height=(H*v.s)+'px';}
function fit(){var r=stage.getBoundingClientRect(),s=Math.min(r.width/W,r.height/H);
 v.s=s;v.tx=(r.width-W*s)/2;v.ty=(r.height-H*s)/2;apply();}
function ipt(e){var r=stage.getBoundingClientRect();return {x:(e.clientX-r.left-v.tx)/v.s,y:(e.clientY-r.top-v.ty)/v.s};}
function dot(e){var p=ipt(e),r=(Number(q('.me-size').value)||48)/2/v.s;
 cx.globalCompositeOperation=tool==='erase'?'destination-out':'source-over';
 cx.fillStyle='#f00';cx.strokeStyle='#f00';cx.lineWidth=2*r;cx.lineCap='round';
 if(last){cx.beginPath();cx.moveTo(last.x,last.y);cx.lineTo(p.x,p.y);cx.stroke();}
 cx.beginPath();cx.arc(p.x,p.y,r,0,Math.PI*2);cx.fill();last=p;}
function snap(){undo.push(cx.getImageData(0,0,W,H));
 var max=Math.max(3,Math.min(25,Math.floor(8e7/(W*H*4))));while(undo.length>max)undo.shift();}
function two(){var k=[],i;for(i in pts)if(pts.hasOwnProperty(i))k.push(pts[i]);return k;}
function mid(a,b){return {x:(a.clientX+b.clientX)/2,y:(a.clientY+b.clientY)/2};}
function dist(a,b){var dx=a.clientX-b.clientX,dy=a.clientY-b.clientY;return Math.sqrt(dx*dx+dy*dy)||1;}
function loadMask(src){var m=new Image();m.onload=function(){
  var t=document.createElement('canvas');t.width=W;t.height=H;var tx=t.getContext('2d');tx.drawImage(m,0,0,W,H);
  var d=tx.getImageData(0,0,W,H),p=d.data;
  for(var i=0;i<p.length;i+=4){var on=p[i]>=128;p[i]=255;p[i+1]=0;p[i+2]=0;p[i+3]=on?255:0;}
  cx.putImageData(d,0,0);};m.src=src;}
function open(c){
 var src=c.querySelector('img.m-src');
 if(!src||src.hidden||!src.getAttribute('src')){window.alert('Choose a photo first.');return;}
 card=c;ed.hidden=false;document.body.style.overflow='hidden';
 img.onload=function(){W=img.naturalWidth;H=img.naturalHeight;
  cv.width=W;cv.height=H;
  cx=cv.getContext('2d');cx.clearRect(0,0,W,H);undo=[];fit();
  var ta=c.querySelector('textarea[data-maskdata]'),mp=c.querySelector('img.m-mprev');
  if(ta&&ta.value)loadMask(ta.value);else if(mp&&!mp.hidden&&mp.getAttribute('src'))loadMask(mp.getAttribute('src'));};
 img.onerror=function(){window.alert('This photo could not be opened here.');close();};
 img.src=src.getAttribute('src');}
function close(){ed.hidden=true;document.body.style.overflow='';card=null;pts={};drawing=false;pinch=null;}
function done(){
 var d=cx.getImageData(0,0,W,H),bw=mMaskToBW(d.data),any=false;
 for(var i=0;i<bw.length;i+=4){if(bw[i]){any=true;break;}}
 var ta=card.querySelector('textarea[data-maskdata]'),cl=card.querySelector('input[data-mclear]'),
  mp=card.querySelector('img.m-mprev');
 if(any){var t=document.createElement('canvas');t.width=W;t.height=H;
  t.getContext('2d').putImageData(new ImageData(bw,W,H),0,0);var url=t.toDataURL('image/png');
  ta.value=url;if(cl)cl.disabled=true;if(mp){mp.src=url;mp.hidden=false;}}
 else{ta.value='';if(cl)cl.disabled=false;if(mp){mp.hidden=true;mp.removeAttribute('src');}}
 var st=card.querySelector('.m-st');if(st)st.textContent=any?'mask painted':'no mask';
 close();}
function init(){
 ed=document.getElementById('m-editor');if(!ed)return;
 stage=q('.me-stage');wrap=q('.me-wrap');img=q('.me-wrap img');cv=q('.me-wrap canvas');
 stage.addEventListener('pointerdown',function(e){e.preventDefault();
  try{stage.setPointerCapture(e.pointerId);}catch(x){}
  pts[e.pointerId]=e;var k=two();
  if(k.length===1){snap();drawing=true;last=null;dot(e);}
  else if(k.length===2){
   if(drawing&&undo.length){cx.putImageData(undo.pop(),0,0);}drawing=false;last=null;
   var m=mid(k[0],k[1]),r=stage.getBoundingClientRect();
   pinch={d:dist(k[0],k[1]),s:v.s,ix:(m.x-r.left-v.tx)/v.s,iy:(m.y-r.top-v.ty)/v.s};}
 });
 stage.addEventListener('pointermove',function(e){if(!pts[e.pointerId])return;pts[e.pointerId]=e;
  var k=two();
  if(pinch&&k.length>=2){var r=stage.getBoundingClientRect(),m=mid(k[0],k[1]),fs=Math.min(stage.clientWidth/W,stage.clientHeight/H);
   v.s=Math.max(fs*0.5,Math.min(fs*8,pinch.s*dist(k[0],k[1])/pinch.d));
   v.tx=m.x-r.left-pinch.ix*v.s;v.ty=m.y-r.top-pinch.iy*v.s;apply();}
  else if(drawing)dot(e);});
 function up(e){delete pts[e.pointerId];if(two().length<2)pinch=null;if(!two().length){drawing=false;last=null;}}
 stage.addEventListener('pointerup',up);stage.addEventListener('pointercancel',up);
 ed.addEventListener('click',function(e){var b=e.target.closest?e.target.closest('[data-me]'):null;if(!b)return;
  var a=b.getAttribute('data-me');
  if(a==='paint'||a==='erase'){tool=a;var bs=ed.querySelectorAll('[data-me=paint],[data-me=erase]');
   for(var i=0;i<bs.length;i++)bs[i].setAttribute('aria-pressed',bs[i]===b?'true':'false');}
  else if(a==='undo'){if(undo.length)cx.putImageData(undo.pop(),0,0);}
  else if(a==='clear'){snap();cx.clearRect(0,0,W,H);}
  else if(a==='cancel')close();
  else if(a==='done')done();});
 window.addEventListener('resize',function(){if(!ed.hidden&&W)fit();});
}
document.addEventListener('click',function(e){var b=e.target.closest?e.target.closest('[data-paint]'):null;
 if(!b)return;var c=b;while(c&&!(c.classList&&c.classList.contains('m-card')))c=c.parentNode;if(c)open(c);});
document.addEventListener('m-image',function(e){var c=e.target;if(!c.querySelector)return;
 var ta=c.querySelector('textarea[data-maskdata]');if(!ta)return;ta.value='';
 var mp=c.querySelector('img.m-mprev');if(mp){mp.hidden=true;mp.removeAttribute('src');}
 var cl=c.querySelector('input[data-mclear]');if(cl)cl.disabled=false;});
window.gwMEditor={open:open};
if(document.readyState==='loading')document.addEventListener('DOMContentLoaded',init);else init();
})();</script>"""


def _kept_url(stash: dict, key: str) -> str:
    v = stash.get(key) if key else None
    if isinstance(v, tuple) and admin._pg_is_image(v[1]):
        return (f"/ui/playground/kept/{admin._q(key)}?v="
                f"{hashlib.sha1(bytes(v[1])).hexdigest()[:12]}")
    return ""


def _card(slot: str, label: str, url: str, mask_slot: str = "", murl: str = "",
          folded: bool = False, kept: bool = False) -> str:
    """One image slot: preview of exactly what is sent (the kept picture, or the new
    photo), Choose photo (shrunk in the browser), Remove; a mask source also gets
    Paint mask + the hidden mask fields the editor writes (same names as the desktop)."""
    st = "kept" if url else ("kept (no preview)" if kept else "empty")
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
            f'{f" data-mask-slot={chr(34)}{_esc(mask_slot)}{chr(34)}" if mask_slot else ""}'
            f'{" hidden" if folded else ""}>'
            f'<div class="m-card-h"><b>{_esc(label)}</b><span class="m-st muted">{st}</span></div>'
            f'<div class="m-prev">{prev}{mprev}</div>'
            f'<div class="m-row" style="margin-top:8px">'
            f'<label class="btn secondary m-btn m-file">📷 Choose photo'
            f'<input type="file" name="img__{_esc(slot)}" accept="image/*" data-shrink></label>'
            f'{mbtn}<button type="button" class="btn secondary m-btn m-x" data-remove aria-label="Remove">✕</button></div>'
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
    # The photo(s) to edit, every filled slot and ONE empty reference slot show; the
    # other empty ones fold away behind "+ Add reference image" (nine empty cards
    # buried the prompt on a phone).
    empty_shown = False
    folded_any = False
    for slot in f["slots"]:
        ms = src_of_mask.get(slot, "")
        url = _kept_url(stash, srcmap.get(slot, ""))
        # kept = anything in the stash for this slot — generate() sends it whether or
        # not it has a preview, so it must never look empty or fold away
        kept = isinstance(stash.get(srcmap.get(slot, "")), tuple)
        fold = not ms and not kept and empty_shown
        if not ms and not kept:
            empty_shown = True
        folded_any = folded_any or fold
        h += _card(slot, f["labels"].get(slot, slot), url,
                   ms, _kept_url(stash, srcmap.get(ms, "")) if ms else "", folded=fold, kept=kept)
    if folded_any:
        h += ('<button type="button" class="btn secondary m-btn" data-addref '
              'style="width:100%">+ Add reference image</button>')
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
        sizes = format_sizes(s["dw"], s["dh"])
        # a carried size counts only when one of THIS model's chips shows it — else it
        # would go out while no chip says so
        chosen = bool(qp.get(f"p__{s['w']}") and qp.get(f"p__{s['h']}")
                      and any((str(w), str(hh)) == cur for lb, w, hh in sizes if lb != "Original"))
        chips = ""
        for label, w, hh in sizes:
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
    h += ('<div class="m-gen"><button class="btn" data-gen>Generate</button></div></form>')
    refresh = None
    if job_id:
        res, refresh = result_html(job_id, job)
        h += f'<h2 id="m-result">Result</h2>{res}'
    return h, refresh


async def create_page(request: Request):
    body, refresh = create_body(request.query_params, admin._session_user(request) or "default")
    return HTMLResponse(page("Create", body, "create", refresh=refresh, scripts=CREATE_SCRIPTS))


# ── Jobs ───────────────────────────────────────────────────────────────────────
JOBS_PAGE = 24


def _age(ts) -> str:
    s = max(0, int(time.time()) - int(ts or 0))
    return (f"{s}s" if s < 60 else f"{s // 60}m" if s < 3600 else
            f"{s // 3600}h" if s < 86400 else f"{s // 86400}d")


def _tile(j: dict) -> str:
    st = j.get("status") or ""
    badge = {"done": "ok", "failed": "bad", "cancelled": "warn"}.get(st, "warn")
    th = (f'<img src="/ui/m/thumb/{admin._q(j["id"])}" loading="lazy" alt="">'
          if st == "done" and j.get("result_count") else f"<span>{_esc(st)}</span>")
    return (f'<a class="m-tile" data-k="job-{_esc(j["id"])}" href="/ui/m/job/{admin._q(j["id"])}">'
            f'<div class="m-th">{th}</div><div class="m-tt"><b>{_esc(j.get("alias"))}</b><br>'
            f'<span class="badge {badge}">{_esc(st)}</span> <span class="muted">{_age(j.get("created"))}'
            f'{" · " + _esc(j.get("owner")) if j.get("owner") else ""}</span></div></a>')


async def jobs_page(request: Request):
    qp = request.query_params
    user = (qp.get("user") or "").strip() or None
    before = (qp.get("before") or "").strip() or None
    rows = await asyncio.to_thread(jobs.recent, JOBS_PAGE, media_only=True, owner=user, before=before)
    owners = await asyncio.to_thread(jobs.owners)
    opts = '<option value="">all users</option>' + "".join(
        f'<option value="{_esc(o)}"{" selected" if o == user else ""}>{_esc(o)}</option>' for o in owners)
    head = (f'<form method="get" action="/ui/m/jobs" class="m-row" style="margin:6px 0 10px">'
            f'<select name="user" onchange="this.form.submit()" aria-label="User">{opts}</select></form>')
    grid = ("<div class='m-grid'>" + "".join(_tile(j) for j in rows) + "</div>") if rows else (
        "<p class='muted'>No media jobs" + (" this far back" if before else "") + ".</p>")
    more = ""
    if len(rows) == JOBS_PAGE:
        more = (f'<a class="btn secondary m-btn m-more" href="/ui/m/jobs?'
                f'{urlencode({**({"user": user} if user else {}), "before": rows[-1]["id"]})}">Load more</a>')
    refresh = 5 if any(j["status"] in ("running", "queued") for j in rows) else 15
    return HTMLResponse(page("Jobs", head + grid + more, "jobs", refresh=refresh))


async def job_page(job_id: str, request: Request):
    job = await asyncio.to_thread(jobs.get, job_id)
    if not job:
        return HTMLResponse(page("Job", f"<p class='bad'>job {_esc(job_id)} not found</p>", "jobs"),
                            status_code=404)
    res, refresh = result_html(job_id, job)
    cand = admin._media_candidate(job.get("alias", ""))
    q, _ = admin._job_pg_query(job)
    sub = {k[len("p__"):]: v for k, v in q.items() if k.startswith("p__")}
    acts = (f'<a class="btn secondary m-btn" href="/ui/m?{return_query(job.get("alias", ""), sub, cand)}">'
            f'Open in Create</a>')
    if job.get("status") in ("queued", "running"):
        acts += (f'<form method="post" action="/ui/job/{admin._q(job_id)}/cancel">'
                 f'<input type="hidden" name="ret" value="m">'
                 f'<button class="btn danger m-btn" data-confirm="Cancel this job?">✕ Cancel</button></form>')
    dur = ""
    if job.get("started") and job.get("updated") and job.get("status") == "done":
        dur = f" · {int(job['updated']) - int(job['started'])}s"
    head = (f"<h2>{_esc(job.get('alias'))} <span class='muted' style='font-weight:normal'>"
            f"· {_esc(job.get('status'))}{dur} · {_age(job.get('created'))} ago</span></h2>"
            f"<div class='m-row' style='margin-bottom:10px'>{acts}</div>")
    return HTMLResponse(page("Job", head + res, "jobs", refresh=refresh))


async def thumb(job_id: str, request: Request):
    """A tile's picture: the job's history thumbnail, else its first image result as
    stored. Never a non-image (a GLB/text result is no tile picture)."""
    t = await asyncio.to_thread(jobs.history_thumb, job_id)
    if t:
        return Response(t[0], media_type=t[1], headers={"Cache-Control": "private, max-age=86400"})
    job = await asyncio.to_thread(jobs.get, job_id)
    for r in (job or {}).get("results", []):
        if (r.get("mime") or "").lower().startswith("image/"):
            rp = jobs.result_path(job_id, r["n"])
            if rp:
                return FileResponse(rp[0], media_type=r["mime"],
                                    headers={"Cache-Control": "private, max-age=86400"})
    return Response(status_code=404)


async def convert(request: Request):
    """POST a photo the phone's browser cannot decode (HEIC) → a viewable JPEG for the
    card preview and the mask editor. Writes nothing; Generate converts again anyway."""
    f = await admin._multipart(request)
    data = f.get("file")
    if not isinstance(data, (bytes, bytearray)) or not admin._is_heif(data):
        return Response("not a HEIC photo", status_code=415)
    out = await asyncio.to_thread(admin._heif_to_jpeg, bytes(data))
    if not out:
        return Response("this HEIC photo could not be read", status_code=415)
    return Response(out, media_type="image/jpeg")


def register(app) -> None:
    app.add_api_route("/ui/m", create_page, methods=["GET"])
    app.add_api_route("/ui/m/jobs", jobs_page, methods=["GET"])
    app.add_api_route("/ui/m/job/{job_id}", job_page, methods=["GET"])
    app.add_api_route("/ui/m/thumb/{job_id}", thumb, methods=["GET"])
    app.add_api_route("/ui/m/convert", convert, methods=["POST"])
    app.add_api_route("/m-app/manifest.webmanifest", app_manifest, methods=["GET"])
    app.add_api_route("/m-app/icon-{size}.png", app_icon, methods=["GET"])
    app.add_api_route("/m-app/sw.js", app_sw, methods=["GET"])


# Everything the Create page (and generate()'s mobile error render) puts after </main>.
CREATE_SCRIPTS = EDITOR_HTML + SHRINK_JS + EDITOR_JS
