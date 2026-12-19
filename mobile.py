"""Phone view of the Media Playground and Media Jobs (/ui/m).

Read-only pages (GET only): generating posts to the desktop's own
/ui/playground/generate and /ui/playground/continue with `ret=m`, so there is ONE
generate/mask/stash path (admin.generate). Imports admin, never main; admin
registers the routes with a late import (mobile.register).
Spec: docs/superpowers/specs/2026-12-19-mobile-media-design.md (local).
"""
import html
from typing import Optional

from fastapi import Request
from fastapi.responses import HTMLResponse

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
