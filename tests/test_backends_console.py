"""The Backends console (backends v2 phase 5a): one table of backends, the open backend
as tabs — General (the row) and one per facet, each tab its own form. Every half of it
fails SILENTLY when broken:

- facet_state is the ONE place a facet's colour is decided; a state routed to the wrong
  colour (a draining or power-held facet shown green, a disabled one red) misleads
  without an error.
- The table holds no button and no form — selecting is a link; a POST button in a row
  would act on a click meant to open the backend.
- The open backend keeps the page live (the table must follow); a form outside a
  [data-live-skip] subtree would be reset by every tick while being typed into.
- The General Save writes the ROW: a blank number must unset, a rename must follow,
  a managed host's row must never be renamed, the GPU flags exist only with a ComfyUI
  facet, and a flag equal to its default (derived from the CURRENT facets) is stored
  absent — a round-tripped default would pin the old default after a facet change.
- A facet form posts only its own field groups; a group it does not post must keep every
  stored value (the managed-host attachment and the power control included) — an
  absent field used to read as "cleared".
- The url is DERIVED from the row's address (store.derive_facet_url): a blank or
  equal-to-derived url is stored "", filled at runtime only (never written back), an
  override is kept, and a type with no default refuses a blank url.
- "+ facet" creates a DISABLED facet under a free routing name; "Delete backend" is
  refused while facets or a managed host hang on it.
- A refused save answers 400 with the form as typed, on the tab it came from.
- Every new action is POST-only (and same-origin): a GET link could fire it.

Run: python -m unittest tests.test_backends_console -v
"""
import asyncio
import html as html_mod
import os
import re
import unittest
from html.parser import HTMLParser
from unittest.mock import patch
from urllib.parse import parse_qs, urlsplit

from tests.test_ui_form_validation import _Fixture, SAME
import adapters
import admin
import main
import power
import scheduler
import store


def _qs(url: str) -> dict:
    return {k: v[0] for k, v in parse_qs(urlsplit(url).query).items()}


_VOID = {"input", "br", "hr", "img", "meta", "link", "source", "col", "area", "base", "wbr"}


class _Tree(HTMLParser):
    """Each start tag with the attrs of its open ancestors (for 'is X inside Y')."""

    def __init__(self, html: str):
        super().__init__(convert_charrefs=True)
        self.stack: list = []
        self.tags: list = []           # (tag, attrs, ancestors' attrs)
        self.feed(html)

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        self.tags.append((tag, a, [x for _t, x in self.stack]))
        if tag not in _VOID:
            self.stack.append((tag, a))

    def handle_endtag(self, tag):
        for i in range(len(self.stack) - 1, -1, -1):
            if self.stack[i][0] == tag:
                del self.stack[i:]
                break


# ── facet_state: the truth table ─────────────────────────────────────────────────────
class FacetState(unittest.TestCase):
    def st(self, **b):
        return admin.facet_state({"enabled": True, "healthy": True, **b})

    def test_ok_off_bad(self):
        self.assertEqual(self.st(), ("ok", "healthy"))
        self.assertEqual(self.st(enabled=False)[0], "off")
        self.assertEqual(self.st(enabled=False, healthy=False)[0], "off")   # off beats down
        s, why = self.st(healthy=False, error={"kind": "", "detail": "refused"})
        self.assertEqual(s, "bad")
        self.assertIn("refused", why)

    def test_transitional_states_are_warn_and_beat_off_and_bad(self):
        for extra, word in (({"draining": True, "inflight": 2}, "draining"),
                            ({"power": {"state": power.SWITCHING_OFF}}, "power"),
                            ({"power": {"state": power.STARTING}}, "power"),
                            ({"power": {"running": True}}, "power"),
                            ({"power": {"state": power.OFF}}, "power"),
                            ({"power": {"state": power.HUNG}}, "power"),
                            ({"power": {"held": True}}, "held"),
                            ({"exec_stuck": True}, "stuck"),
                            ({"quarantined": [{"alias": "a1"}]}, "a1")):
            for base in ({}, {"enabled": False}, {"healthy": False}):
                s, why = self.st(**base, **extra)
                self.assertEqual(s, "warn", (extra, base))
                self.assertIn(word, why, extra)

    def test_a_quiet_power_block_changes_nothing(self):
        self.assertEqual(self.st(power={"state": "on"})[0], "ok")
        self.assertEqual(self.st(power=None)[0], "ok")
        self.assertEqual(self.st(quarantined=["junk"])[0], "ok")


class _Console(_Fixture):
    def setUp(self):
        super().setUp()
        store.create_backend_host("box", "192.168.8.40")
        self.live: dict = {}            # bid → overrides of the live summary
        live = self.live
        admin._gateway_info = lambda: {"backends": [
            {**b, "source": "ui", "enabled": b.get("enabled", True) is not False,
             "healthy": True, "models": 0, **live.get(f"{b.get('type', 'openai')}:{b['name']}", {})}
            for b in store.list_backends()], "virtual_models": []}

    def page(self, url):
        r = self.c.get(url)
        self.assertEqual(r.status_code, 200, url)
        return r.text

    def facet(self, name, typ, row="box", **kw):
        store.upsert_backend({"name": name, "type": typ, "url": "", **kw}, host_row=row)
        return store.get_backend(name, typ)


# ── the table ────────────────────────────────────────────────────────────────────────
class Table(_Console):
    def test_rows_symbols_no_buttons_selection(self):
        self.facet("box", "comfyui")
        self.facet("box", "openai", enabled=False)
        store.create_backend_host("empty", "10.0.0.1")
        store.set_backend_host_fields("box", {"label": "K12 box"})
        self.live["comfyui:box"] = {"draining": True}
        html = self.page("/ui/backends?b=box")
        table = re.search(r'<table class="btable .*?</table>', html, re.S).group(0)
        rows = re.findall(r'<tr class="(brow[^"]*)" data-k="brow-([^"]+)"[^>]*>(.*?)</tr>', table, re.S)
        self.assertEqual([(c, n) for c, n, _ in rows], [("brow sel", "box"), ("brow", "empty")])
        box = rows[0][2]
        self.assertIn("K12 box", box)
        self.assertIn("192.168.8.40", box.replace("<wbr>", ""))   # breaks only after a dot
        self.assertIn('href="/ui/backends?b=box"', box)
        # each facet: its label on a sign filled in its state colour (one per type: no name)
        self.assertRegex(box, r'<span class="ffacet warn" title="[^"]*" data-state="warn">ComfyUI</span>')
        self.assertRegex(box, r'<span class="ffacet off" title="[^"]*" data-state="off">OpenAI</span>')
        self.assertIn("draining", box)                          # the tooltip says why
        self.assertIn("no facets", rows[1][2])
        for t in ("<button", "<form", "formaction", "data-post"):
            self.assertNotIn(t, table, t)

    def test_an_open_backend_makes_the_page_live(self):
        # quiet and nothing open: static, as the old list was; an open backend: live
        self.facet("box", "comfyui")
        self.assertIn("<main>", self.page("/ui/backends"))
        self.assertRegex(self.page("/ui/backends?b=box"), r"<main data-live=")
        self.live["comfyui:box"] = {"draining": True}
        self.assertRegex(self.page("/ui/backends"), r"<main data-live=")

    def test_open_backend_forms_sit_under_data_live_skip_and_status_outside(self):
        self.facet("box", "comfyui")
        self.facet("box", "openai")
        tree = _Tree(self.page("/ui/backends?b=box"))
        forms = [(a, anc) for t, a, anc in tree.tags if t == "form"
                 and a.get("action") in ("/ui/backends/save", "/ui/backends/host-save2")]
        self.assertEqual(len(forms), 3)                         # General + 2 facets
        for a, anc in forms:
            self.assertTrue(any("data-live-skip" in x for x in anc), a)
        st = [(a, anc) for t, a, anc in tree.tags if "fstatus" in (a.get("class") or "")]
        self.assertEqual(len(st), 2)
        for a, anc in st:
            self.assertTrue(a.get("data-k"))
            self.assertFalse(any("data-live-skip" in x for x in anc))

    def test_refused_and_editor_pages_are_static(self):
        r = self.c.post("/ui/backends/host-save2", data={"row": "box", "name": ""}, headers=SAME)
        self.assertEqual(r.status_code, 400)
        self.assertIn("<main>", r.text)
        self.assertIn("<main>", self.page("/ui/backends?new=1"))


# ── General ──────────────────────────────────────────────────────────────────────────
class General(_Console):
    def save(self, **form):
        return self.c.post("/ui/backends/host-save2", data={"row": "box", "name": "box", **form},
                           headers=SAME, follow_redirects=False)

    def test_each_field_is_stored_and_blank_unsets(self):
        r = self.save(address="10.1.1.1", label="K12", max_concurrent="2",
                      discovery_interval_s="60")
        self.assertEqual(r.status_code, 303, r.text[-300:])
        self.assertEqual(_qs(r.headers["location"]), {"b": "box", "tab": "general"})
        row = store.get_backend_host("box")
        self.assertEqual((row["address"], row["label"], row["max_concurrent"],
                          row["discovery_interval_s"]), ("10.1.1.1", "K12", 2, 60))
        self.assertIs(row.get("parallel_facets"), False)        # unticked = off
        self.save(address="10.1.1.1", parallel_facets="1")
        row = store.get_backend_host("box")
        self.assertIsNone(row.get("label"))
        self.assertIsNone(row.get("max_concurrent"))            # blank = no cap, never 0
        self.assertIsNone(row.get("discovery_interval_s"))
        self.assertIsNone(row.get("parallel_facets"))           # on = the default: absent

    def test_rename_moves_the_row_and_its_facets(self):
        self.facet("box", "comfyui")
        r = self.save(name="k12", address="192.168.8.40")
        self.assertEqual(_qs(r.headers["location"])["b"], "k12")
        self.assertIsNone(store.get_backend_host("box"))
        self.assertEqual(store.backend_host_of("box", "comfyui"), "k12")

    def test_taken_name_and_managed_rename_are_refused(self):
        store.create_backend_host("other", "")
        r = self.save(name="other")
        self.assertEqual(r.status_code, 400)
        self.assertIn("already exists", r.text)
        store.set_managed_host("vm1", {"provider": "thunder", "options": {}})
        r = self.c.post("/ui/backends/host-save2", data={"row": "vm1", "name": "renamed"},
                        headers=SAME, follow_redirects=False)
        self.assertEqual(r.status_code, 400)
        self.assertIn("follows the managed host", r.text)
        self.assertIsNotNone(store.get_backend_host("vm1"))

    def test_gpu_flags_only_with_a_comfyui_facet(self):
        self.facet("box", "openai")
        html = self.page("/ui/backends?b=box")
        for fk, _k in admin._HOST_FLAG_FORM:
            self.assertNotIn(f'name="{fk}"', html)
        self.save(address="192.168.8.40", avoid_llm="", comfy_free_pre="")   # posted anyway
        meta = store.host_meta(store.get_backend_host("box"))
        for _fk, k in admin._HOST_FLAG_FORM:
            self.assertNotIn(k, meta)                           # ignored: no ComfyUI facet
        self.facet("box", "comfyui")
        html = self.page("/ui/backends?b=box")
        for fk, _k in admin._HOST_FLAG_FORM:
            self.assertIn(f'name="{fk}"', html)

    def test_defaults_are_never_round_tripped(self):
        # dedicated ComfyUI box: free-after-job defaults OFF; ticking nothing else
        self.facet("box", "comfyui")
        on = {"avoid_llm": "1", "comfy_free_pre": "1"}          # = the defaults
        self.save(address="192.168.8.40", **on)
        row = store.get_backend_host("box")
        for _fk, k in admin._HOST_FLAG_FORM:
            self.assertIsNone(row.get(k), k)                    # all defaults → absent
        # an LLM joins the box: the free-after-job default follows (shared → ON)
        self.facet("box", "openai")
        row = store.get_backend_host("box")
        self.assertTrue(scheduler.host_flag(store.host_meta(row), "comfy_free_after_job",
                                            admin._host_is_shared(row["facets"])))
        self.assertIn('name="comfy_free" value="1" checked', self.page("/ui/backends?b=box"))
        # explicit off on the shared box is stored (differs from its default)
        self.save(address="192.168.8.40", **on)
        self.assertIs(store.get_backend_host("box").get("comfy_free_after_job"), False)

    def test_refused_save_is_400_on_general_as_typed(self):
        r = self.save(address="192.168.8.40", label="typed", max_concurrent="1.5")
        self.assertEqual(r.status_code, 400)
        self.assertIn('data-tab-init="general"', r.text)
        self.assertRegex(r.text, r'name="max_concurrent"[^>]*value="1.5"')
        self.assertRegex(r.text, r'name="label"[^>]*value="typed"')
        self.assertIsNone(store.get_backend_host("box").get("label"))


# ── facet save: the groups it does not post keep every stored value ─────────────────
# (type, stored values of that group's keys)
_KEEP = {
    "models": ("openai", {"models_allow": "a*", "models_deny": "b*", "models_extra": "x"}),
    "llm": ("openai", {"chat_only": True, "local": True, "model_context": "glm-*=32768",
                       "decision_models": "d", "model_pricing": "gpt-*=1/2"}),
    "sampling": ("openai", {"sampling_defaults": {"temperature": 0.7}}),
    "comfy": ("comfyui", {"comfy_input_dir": "/i", "auto_restart": True, "self_retries": 1,
                          "max_wait": 600, "stuck_after_s": 90, "restart_cooldown_s": 600,
                          "poll_interval": 1.5}),
    "cloud": ("meshy", {"max_wait": 900, "poll_interval": 3}),
    "arliai": ("arliai", {"max_image_pixels": 1000000}),
    "runpod": ("runpod", {"volume": "models", "queue_max_s": 120, "cost_per_hour": 1.75,
                          "max_wait": 1200, "poll_interval": 2}),
    "anthropic": ("anthropic", {"auth_mode": "passthrough", "models": ["claude-x"]}),
    "power": ("comfyui", {"power_ssh": "root@gpu", "power_ssh_port": 2222,
                          "power_script": "/usr/local/sbin/egpu"}),
}


class FacetSaveKeeps(_Console):
    def keep(self, group):
        typ, vals = _KEEP[group]
        url = "https://api.runpod.ai/v2/x" if typ == "runpod" else ""
        self.facet("f1", typ, url=url, **vals)
        r = self.c.post("/ui/backends/save", headers=SAME, follow_redirects=False, data={
            "orig": f"{typ}:f1", "host_row": "box", "type": typ, "name": "f1", "url": url,
            "groups": "core"})
        self.assertEqual(r.status_code, 303, r.text[-400:])
        b = store.get_backend("f1", typ)
        for k, v in vals.items():
            self.assertEqual(b.get(k), v, f"{group}: {k}")


for _g in _KEEP:
    setattr(FacetSaveKeeps, f"test_keeps_group_{_g}",
            lambda self, g=_g: self.keep(g))


class FacetSaveKeepsTheAttachment(_Console):
    def test_a_managed_facets_tab_saves_without_touching_its_attachment(self):
        store.set_managed_host("vm1", {"provider": "thunder", "options": {}})
        att = {"host": "vm1", "local_port": 18100, "remote_port": 8001,
               "svc_setup": "apt-get install -y x", "svc_start": "serve", "svc_health": "/h"}
        store.upsert_backend({"name": "vllm", "type": "openai",
                              "url": "http://127.0.0.1:18100", **att}, host_row="vm1")
        fac = store.get_backend("vllm", "openai")
        html = admin._facet_form(fac, store.get_backend_host("vm1"))
        p = _Tree(html)
        data = {}
        for t, a, _anc in p.tags:
            if t in ("input", "select", "textarea") and a.get("name") and "disabled" not in a:
                if a.get("type") == "checkbox" and "checked" not in a:
                    continue
                data[a["name"]] = a.get("value", "")
        # a textarea posts its CONTENT (the service fields are textareas since the
        # 'managed' group is on the tab, phase 5b)
        for m in re.finditer(r'<textarea[^>]*name="([^"]+)"[^>]*>(.*?)</textarea>', html, re.S):
            data[m.group(1)] = html_mod.unescape(m.group(2))
        self.assertIn("managed", data["groups"].split())
        data["models_allow"] = "q*"
        r = self.c.post("/ui/backends/save", data=data, headers=SAME, follow_redirects=False)
        self.assertEqual(r.status_code, 303, r.text[-400:])
        b = store.get_backend("vllm", "openai")
        self.assertEqual(b["models_allow"], "q*")
        for k, v in att.items():
            self.assertEqual(b.get(k), v, k)
        self.assertEqual(b["url"], "http://127.0.0.1:18100")   # the tunnel end stays

    def test_power_fields_round_trip_through_the_power_tab(self):
        # backends v2 phase 5b: not on the facet form (a facet Save never posts them) —
        # on the backend's Power tab, preselecting the facet that carries them
        self.facet("g", "comfyui", power_ssh="root@gpu", power_script="/s")
        html = admin._facet_form(store.get_backend("g", "comfyui"), store.get_backend_host("box"))
        self.assertNotIn("power", re.search(r'name="groups" value="([^"]*)"', html).group(1).split())
        self.assertNotIn("root@gpu", html)
        tab = admin._backend_detail(store.get_backend_host("box"), {}, "power")
        self.assertIn('action="/ui/backends/power-save"', tab)
        self.assertIn('value="root@gpu"', tab)
        self.assertRegex(tab, r'<option value="comfyui:g" selected>')


# ── the derived url ──────────────────────────────────────────────────────────────────
class DerivedUrl(_Console):
    def test_vendor_urls_mirror_the_adapters(self):
        for t, mod in adapters.CLOUD_MODULES.items():
            self.assertEqual(store.VENDOR_URLS[t], mod.URL, t)
        self.assertEqual(set(store.VENDOR_URLS) - set(adapters.CLOUD_MODULES), {"anthropic"})

    def test_derive_table(self):
        d = store.derive_facet_url
        self.assertEqual(d("192.168.8.40", "comfyui"), "http://192.168.8.40:8188")
        self.assertEqual(d("192.168.8.40", "openai"), "http://192.168.8.40:8080")
        self.assertEqual(d("gpu.lan", "openai"), "http://gpu.lan:8080")
        self.assertEqual(d("api.together.xyz", "openai"), "")    # a public name: no guess
        self.assertEqual(d("", "comfyui"), "")
        self.assertEqual(d("x", "runpod"), "")
        self.assertEqual(d("whatever", "anthropic"), "https://api.anthropic.com")
        for bad in ("a b", "h/x", "h?x", "u@h"):
            self.assertEqual(d(bad, "comfyui"), "", bad)

    def test_render_blank_or_equal_shows_the_default_as_placeholder(self):
        for stored in ("", "http://192.168.8.40:8188"):
            fac = self.facet("c", "comfyui", url=stored)
            tag = re.search(r'<input[^>]*name="url"[^>]*>',
                            admin._facet_form(fac, store.get_backend_host("box"))).group(0)
            self.assertIn('value=""', tag, stored)
            self.assertIn('placeholder="http://192.168.8.40:8188"', tag, stored)

    def _save(self, typ, url, **kw):
        return self.c.post("/ui/backends/save", headers=SAME, follow_redirects=False, data={
            "host_row": "box", "type": typ, "name": "c", "url": url, "groups": "core", **kw})

    def test_save_blank_or_equal_stores_blank_and_an_override_is_kept(self):
        self.assertEqual(self._save("comfyui", "").status_code, 303)
        self.assertEqual(store.get_backend("c", "comfyui")["url"], "")
        self._save("comfyui", "http://192.168.8.40:8188/", orig="comfyui:c")
        self.assertEqual(store.get_backend("c", "comfyui")["url"], "")
        self._save("comfyui", "http://other:9000", orig="comfyui:c")
        self.assertEqual(store.get_backend("c", "comfyui")["url"], "http://other:9000")

    def test_no_default_refuses_a_blank_url(self):
        r = self._save("runpod", "")
        self.assertEqual(r.status_code, 400)
        self.assertIn("url is required", r.text)
        self.assertIsNone(store.get_backend("c", "runpod"))

    def test_runtime_fill_never_written_back(self):
        self.facet("c", "comfyui")
        self.facet("o", "openai", url="http://override:1")
        for attr, value in (("backends", []), ("config_backends", []), ("backend_inflight", {}),
                            ("backend_hosts", {}), ("host_backends", {}), ("backend_host_row", {}),
                            ("host_rows", {}), ("hosts_meta", {}), ("_gen_clash_warned", set()),
                            ("backend_vram_key", {}), ("backend_last_key", {}), ("_gen_waiting", [])):
            p = patch.object(main, attr, value)
            p.start()
            self.addCleanup(p.stop)
        for attr in ("sync_host_controllers", "sync_volume_controllers", "rebuild_route_index"):
            p = patch.object(main, attr)
            p.start()
            self.addCleanup(p.stop)
        main.rebuild_backends()
        live = {main.backend_id(b): b["url"] for b in main.backends}
        self.assertEqual(live["comfyui:c"], "http://192.168.8.40:8188")
        self.assertEqual(live["openai:o"], "http://override:1")
        self.assertEqual(store.get_backend("c", "comfyui")["url"], "")


# ── + facet / + New / Delete backend ─────────────────────────────────────────────────
class FacetAdd(_Console):
    def add(self, typ, row="box"):
        r = self.c.post(f"/ui/backends/facet-add?b={row}&type={typ}", headers=SAME,
                        follow_redirects=False)
        self.assertEqual(r.status_code, 303)
        return _qs(r.headers["location"])

    def test_names_are_free_per_type_and_generation_kind_and_disabled(self):
        self.facet("box", "comfyui")
        self.assertEqual(self.add("openai")["tab"], "f:openai:box")
        self.assertEqual(self.add("runpod")["tab"], "f:runpod:box-runpod")   # same gen kind
        self.assertEqual(self.add("openai")["tab"], "f:openai:box-openai")
        self.assertEqual(self.add("openai")["tab"], "f:openai:box-openai-2")
        for n, t in (("box", "openai"), ("box-runpod", "runpod"), ("box-openai-2", "openai")):
            b = store.get_backend(n, t)
            self.assertIs(b.get("enabled"), False, n)
            self.assertEqual(store.backend_host_of(n, t), "box")
        self.assertTrue(store.get_backend("box-runpod", "runpod")["paid"])

    def test_vendor_type_fills_an_empty_address(self):
        store.create_backend_host("acct", "")
        self.add("meshy", row="acct")
        self.assertEqual(store.get_backend_host("acct")["address"], "api.meshy.ai")
        self.assertEqual(store.get_backend("acct", "meshy")["url"], "")

    def test_managed_row_adds_an_attached_service(self):
        # backends v2 phase 5b: a facet added to a managed host's row is a SERVICE on
        # that host (host, remote port, tunnel url) — the detail is in ManagedFacetAdd
        store.set_managed_host("vm1", {"provider": "thunder", "options": {}})
        q = self.add("openai", row="vm1")
        self.assertEqual(q.get("tab"), "f:openai:vm1")
        b = store.get_backend("vm1", "openai")
        self.assertEqual((b["host"], b["remote_port"], b["enabled"]), ("vm1", 8000, False))
        # a type with no service profile is refused, nothing written
        q = self.add("meshy", row="vm1")
        self.assertEqual(q.get("tab"), "managed")
        self.assertIn("not added", q.get("msg", ""))
        self.assertIsNone(store.get_backend("vm1", "meshy"))

    def test_new_backend_with_a_first_facet_from_the_scan(self):
        r = self.c.post("/ui/backends/host-new", headers=SAME, follow_redirects=False, data={
            "name": "gx", "address": "192.168.8.36", "type": "comfyui",
            "url": "http://192.168.8.36:8188"})
        self.assertEqual(r.status_code, 303, r.text[-300:])
        self.assertEqual(_qs(r.headers["location"]), {"b": "gx", "tab": "f:comfyui:gx"})
        b = store.get_backend("gx", "comfyui")
        self.assertEqual((b["url"], b["enabled"]), ("", False))     # derived, disabled
        r = self.c.post("/ui/backends/host-new", headers=SAME, data={"name": "gx", "address": ""})
        self.assertEqual(r.status_code, 400)
        self.assertIn("already exists", r.text)


class HostDelete(_Console):
    def delete(self, row):
        return self.c.post(f"/ui/backends/host-delete?b={row}", headers=SAME,
                           follow_redirects=False)

    def test_refused_with_facets_or_managed_allowed_when_empty(self):
        self.facet("box", "comfyui")
        self.delete("box")
        self.assertIsNotNone(store.get_backend_host("box"))
        html = self.page("/ui/backends?b=box")
        self.assertNotIn('formaction="/ui/backends/host-delete', html)
        store.set_managed_host("vm1", {"provider": "thunder", "options": {}})
        self.delete("vm1")
        self.assertIsNotNone(store.get_backend_host("vm1"))
        store.create_backend_host("empty", "")
        self.assertIn('formaction="/ui/backends/host-delete?b=empty"',
                      self.page("/ui/backends?b=empty"))
        self.delete("empty")
        self.assertIsNone(store.get_backend_host("empty"))


# ── refused facet save: 400, its own tab, as typed ───────────────────────────────────
class RefusedFacetSave(_Console):
    def test_400_on_the_facets_tab_with_the_typed_values(self):
        self.facet("box", "comfyui")
        r = self.c.post("/ui/backends/save", headers=SAME, data={
            "orig": "comfyui:box", "host_row": "box", "type": "comfyui", "name": "box",
            "url": "", "groups": "core models", "max_concurrent": "1.5",
            "models_allow": "typed-*"})
        self.assertEqual(r.status_code, 400)
        self.assertIn('data-tab-init="f:comfyui:box"', r.text)
        self.assertRegex(r.text, r'name="max_concurrent"[^>]*value="1.5"')
        self.assertIn("typed-*", r.text)
        self.assertNotIn("models_allow", store.get_backend("box", "comfyui"))


# ── POST only, same origin ───────────────────────────────────────────────────────────
class PostOnly(_Console):
    ACTIONS = ("/ui/backends/host-save2", "/ui/backends/host-new", "/ui/backends/host-delete",
               "/ui/backends/facet-add")

    def test_listed_get_refused_cross_site_refused(self):
        for a in self.ACTIONS:
            self.assertTrue(admin._is_post_action(a + "?b=box"), a)
            self.assertEqual(self.c.get(a + "?b=box&type=openai").status_code, 405, a)
            r = self.c.post(a + "?b=box&type=openai", data={"row": "box", "name": "x"},
                            headers={"sec-fetch-site": "cross-site"}, follow_redirects=False)
            self.assertEqual(r.status_code, 403, a)
        self.assertIsNotNone(store.get_backend_host("box"))
        self.assertEqual(store.get_backend_host("box")["facets"], [])

    def test_no_page_links_to_them(self):
        self.facet("box", "comfyui")
        for url in ("/ui/backends", "/ui/backends?b=box", "/ui/backends?new=1"):
            for t, a, _anc in _Tree(self.page(url)).tags:
                self.assertFalse(admin._is_post_action(a.get("href") or ""), (url, t, a))


if __name__ == "__main__":
    unittest.main()
