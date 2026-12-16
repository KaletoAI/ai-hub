"""An UNTOUCHED Save changes nothing. Opening a backend and pressing Save on any of its
tabs — General, Power, every facet tab — without typing must leave the store exactly as
it was. Every way this breaks is silent: the form "works" (303, the tab comes back),
and what changed is only visible in the stored row:

  · a field added (a default written out — 'paid: false' on a facet that never had
    it), dropped (a key the form does not render, read as "cleared"), or retyped
    (int ↔ str, None ↔ "");
  · a secret cleared (the api key is never rendered back — blank must keep it);
  · a facet renamed, moved or enabled/disabled, a host flag flipped, a power field lost;
  · the url of a facet written out where the row's address derives it.

Also here (same prod-shaped page): the Power tab's key and authorized_keys line are
<pre class="tlog"> blocks that were styled only inside the old facet form's
details.optblock — in the tab they kept white-space:pre and pushed the detail pane
to twice its width (the line clipped, a horizontal scrollbar), with no error anywhere.

The fixture is prod-shaped: one row per facet type present in production (openai LAN
and cloud, anthropic, comfyui with power control, meshy, wiro, lulabs, nanogpt, venice
and a ComfyUI facet attached to a managed host), each facet carrying the keys the real
rows carry, stored the way the console stores them (derived urls blank). The page is
fetched, every Save form serialised as a browser submits it untouched (hidden inputs,
checked boxes only, the selected option, textarea text, disabled controls omitted) and
posted; the redirect must name the same row and tab.

Run: python -m unittest tests.test_backends_untouched_save -v
"""
import copy
import json
import sqlite3
import unittest
from html.parser import HTMLParser
from urllib.parse import parse_qs, urlencode, urlsplit

from tests.test_backends_console import SAME
from tests.test_backends_tabs_5b import _Hosts
import admin
import store


class _Forms(HTMLParser):
    """Every <form> of a page with its controls (also those tied by form=<id>)."""

    def __init__(self, html: str):
        super().__init__(convert_charrefs=True)
        self.forms, self._cur, self._sel, self._ta, self._loose = [], None, None, None, []
        self.feed(html)
        byid = {f["attrs"]["id"]: f for f in self.forms if f["attrs"].get("id")}
        for owner, form, rec in self._loose:
            f = byid.get(owner) if owner else form
            if f is not None:
                f["controls"].append(rec)

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag == "form":
            self._cur = {"attrs": a, "controls": []}
            self.forms.append(self._cur)
        elif tag in ("input", "select", "textarea", "button"):
            rec = {"tag": tag, "a": a, "opts": [], "text": ""}
            self._loose.append((a.get("form"), None if a.get("form") else self._cur, rec))
            if tag == "select":
                self._sel = rec
            elif tag == "textarea":
                self._ta = rec
        elif tag == "option" and self._sel is not None:
            self._sel["opts"].append({"a": a, "text": ""})

    def handle_startendtag(self, tag, attrs):
        self.handle_starttag(tag, attrs)

    def handle_data(self, d):
        if self._ta is not None:
            self._ta["text"] += d
        elif self._sel is not None and self._sel["opts"]:
            self._sel["opts"][-1]["text"] += d

    def handle_endtag(self, tag):
        if tag == "form":
            self._cur = None
        elif tag == "select":
            self._sel = None
        elif tag == "textarea":
            self._ta = None


def _submission(form: dict) -> tuple:
    """(action, [(name, value)]) as a browser submits the form untouched with its first
    submit button."""
    data, submitter = [], None
    for r in form["controls"]:
        a, tag = r["a"], r["tag"]
        typ = (a.get("type") or ("submit" if tag == "button" else "text")).lower()
        if typ == "submit" and tag in ("input", "button"):
            submitter = submitter or r
            continue
        if tag == "button" or "disabled" in a or not a.get("name"):
            continue
        name = a["name"]
        if tag == "input":
            if typ in ("checkbox", "radio"):
                if "checked" in a:
                    data.append((name, a.get("value", "on")))
            elif typ not in ("file", "reset", "button"):
                data.append((name, a.get("value", "")))
        elif tag == "textarea":
            t = r["text"]
            data.append((name, t[1:] if t.startswith("\n") else t))
        else:
            opts = [o for o in r["opts"] if "disabled" not in o["a"]]
            sel = [o for o in opts if "selected" in o["a"]]
            o = sel[-1] if sel else (opts[0] if opts else None)
            if o is not None:
                data.append((name, o["a"].get("value", o["text"].strip())))
    action = form["attrs"].get("action", "")
    if submitter is not None:
        if submitter["a"].get("name"):
            data.append((submitter["a"]["name"], submitter["a"].get("value", "")))
        action = submitter["a"].get("formaction") or action
    return action, data


SAVES = {"/ui/backends/host-save2": "general", "/ui/backends/power-save": "power",
         "/ui/backends/save": None}

# (row, address, [facets]) — the production rows' keys, urls as the console stores them
PROD = [
    ("dx10-01", "192.168.8.35", [
        {"name": "dx10-01", "type": "openai", "url": "", "max_concurrent": 3,
         "priority": 10, "enabled": False, "local": True}]),
    ("npu-strix", "192.168.8.30", [
        {"name": "npu-strix", "type": "openai", "url": "http://192.168.8.30:52625",
         "paid": False, "local": True, "max_concurrent": 1, "enabled": True,
         "models_allow": "qwen3:0.6b, qwen3-it:4b,  qwen3vl-it:4b",
         "models_extra": "whisper-v3:turbo, embed-gemma:300m",
         "decision_models": "laya, openjev-4b",
         "sampling_defaults": {"temperature": 0.85, "min_p": 0.05}}]),
    ("openrouter", "openrouter.ai", [
        {"name": "openrouter", "type": "openai", "url": "https://openrouter.ai/api",
         "priority": 98, "max_concurrent": 3, "paid": True, "chat_only": True,
         "enabled": True, "api_key": "sk-or", "prompt_cache": True}]),
    ("claude", "api.anthropic.com", [
        {"name": "claude", "type": "anthropic", "url": "", "priority": 1,
         "auth_mode": "subscription", "enabled": True, "paid": False,
         "models": ["claude-opus-5", "claude-sonnet-5"], "api_key": "sk-ant"}]),
    ("rtx-4070", "192.168.8.46", [
        {"name": "rtx-4070", "type": "comfyui", "url": "", "paid": False,
         "max_concurrent": 1, "comfy_input_dir": "/home/kai/ComfyUI/input",
         "max_wait": 3600, "host": "k12-4070", "enabled": True,
         "disconnect_grace": 15, "stuck_after_s": 60, "auto_restart": True,
         "restart_cooldown_s": 1200, "self_retries": 1,
         "power_ssh": "root@192.168.8.24", "power_script": "/usr/local/sbin/egpu-4070"},
        {"name": "rtx-4070", "type": "openai", "url": "", "priority": 10, "local": True,
         "max_concurrent": 3, "enabled": False, "paid": False,
         "models_deny": "for-her-darkside-12b-v1.4-q8-0"}]),
    ("meshy", "api.meshy.ai", [
        {"name": "meshy", "type": "meshy", "url": "", "paid": True, "max_concurrent": 4,
         "max_wait": 900, "poll_interval": 5.0, "self_retries": 1, "enabled": True,
         "api_key": "msy"}]),
    ("wiro", "llm.wiro.ai", [
        {"name": "wiro", "type": "wiro", "url": "", "paid": True, "max_concurrent": 1,
         "prompt_cache": True, "enabled": True, "api_key": "k:s"}]),
    ("lulabs", "lu-labs.ai", [
        {"name": "lulabs", "type": "lulabs", "url": "", "paid": True,
         "prompt_cache": True, "enabled": False, "api_key": "lu"}]),
    ("nano-gpt", "api.nano-gpt.com", [
        {"name": "nano-gpt", "type": "nanogpt", "url": "", "paid": True,
         "enabled": True, "prompt_cache": True, "api_key": "ng"}]),
    ("venice.ai", "api.venice.ai", [
        {"name": "venice.ai", "type": "venice", "url": "", "paid": True,
         "max_concurrent": 1, "prompt_cache": True, "enabled": True, "api_key": "vv"}]),
]


def _loc(r) -> dict:
    return {k: v[0] for k, v in parse_qs(urlsplit(r.headers["location"]).query).items()}


class UntouchedSaveChangesNothing(_Hosts):
    def setUp(self):
        super().setUp()
        for row, address, facets in PROD:
            if store.get_backend_host(row) is None:
                store.create_backend_host(row, address)
            for fac in facets:
                store.upsert_backend(copy.deepcopy(fac), host_row=row)
        store.set_backend_host_fields("rtx-4070", {"label": "K12 4070", "max_concurrent": 2,
                                                    "parallel_facets": False,
                                                    "comfy_free_after_job": False})
        store.set_backend_host_fields("dx10-01", {"discovery_interval_s": 60})
        # a ComfyUI facet attached to a managed host (its tunnel url, ports, input dir)
        self.mrow = self.host("thunder-1")
        name, why = admin._add_managed_facet(store.get_backend_host(self.mrow), "comfyui")
        self.assertFalse(why, why)
        fac = store.get_backend(name, "comfyui")
        store.upsert_backend({**fac, "comfy_input_dir": "/home/ubuntu/ComfyUI/input"},
                             host_row=self.mrow)

    def post_raw(self, action: str, data: list):
        """POST the pairs in order (a repeated name stays repeated), as a browser does."""
        return self.c.post(action, content=urlencode(data).encode(), follow_redirects=False,
                           headers={**SAME,
                                    "content-type": "application/x-www-form-urlencoded"})

    def state(self) -> dict:
        """Every stored row raw (api keys decrypted: a re-encryption is not a change),
        plus the flat facade's view."""
        c = sqlite3.connect(store._DB_PATH)
        try:
            raw = {n: json.loads(j) for n, j in c.execute("SELECT name, json FROM backends_v2")}
        finally:
            c.close()
        for r in raw.values():
            for f in r.get("facets") or []:
                if "api_key" in f:
                    f["api_key"] = store.decrypt_secret(f["api_key"])
        flat = {f"{b.get('type')}:{b['name']}": b for b in store.list_backends()}
        return {"rows": raw, "flat": flat}

    def test_every_save_form_of_every_row_changes_nothing(self):
        rows = [r for r, _a, _f in PROD] + [self.mrow]
        seen_types = set()
        for row in rows:
            html = self.page(f"/ui/backends?b={row}")
            posted = 0
            for form in _Forms(html).forms:
                action, data = _submission(form)
                if action.split("?")[0] not in SAVES:
                    continue
                before = self.state()
                r = self.post_raw(action, data)
                where = f"{row} {action} {dict(data).get('orig', '')}"
                self.assertEqual(r.status_code, 303, f"{where}: {r.text[-400:]}")
                q = _loc(r)
                tab = SAVES[action] or f"f:{dict(data)['orig']}"
                self.assertEqual((q.get("b"), q.get("tab")), (row, tab), where)
                self.assertEqual(self.state(), before, where)
                if action == "/ui/backends/save":
                    seen_types.add(dict(data)["type"])
                posted += 1
            self.assertGreaterEqual(posted, 2, row)       # General + at least one facet
        self.assertLessEqual({"openai", "anthropic", "comfyui", "meshy", "wiro", "lulabs",
                              "nanogpt", "venice"}, seen_types)
        # the secrets are still there (blank password field = keep)
        self.assertEqual(store.get_backend("venice.ai", "venice")["api_key"], "vv")
        self.assertEqual(store.get_backend("openrouter", "openai")["api_key"], "sk-or")

    def test_a_facet_without_paid_does_not_get_paid_false(self):
        """The core group's cost-tier checkbox, unchecked, must not write 'paid: false'
        onto a facet that never carried the key (a default written out)."""
        html = self.page("/ui/backends?b=dx10-01")
        form = next(f for f in _Forms(html).forms
                    if f["attrs"].get("action") == "/ui/backends/save")
        action, data = _submission(form)
        r = self.post_raw(action, data)
        self.assertEqual(r.status_code, 303)
        self.assertNotIn("paid", store.get_backend("dx10-01", "openai"))
        # ticked → stored; unticked again → False (the key existed: an explicit choice)
        r = self.post_raw(action, data + [("paid", "1")])
        self.assertIs(store.get_backend("dx10-01", "openai")["paid"], True)
        r = self.post_raw(action, data)
        self.assertIs(store.get_backend("dx10-01", "openai")["paid"], False)


class PowerKeyLinesWrapInTheTab(unittest.TestCase):
    def test_a_pre_tlog_in_a_tab_pane_wraps(self):
        rules = [r for r in admin._CSS.split("}") if "pre.tlog" in r]
        tab_rule = next((r for r in rules
                         if any(s.strip() == ".bpane pre.tlog" for s in r.split("{")[0].split(","))),
                        None)
        self.assertIsNotNone(tab_rule, "no CSS rule styles pre.tlog inside a .bpane")
        self.assertIn("white-space:pre-wrap", tab_rule)
        self.assertIn("word-break:break-all", tab_rule)


if __name__ == "__main__":
    unittest.main()
