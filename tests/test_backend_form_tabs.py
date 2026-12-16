"""The backend detail is tabs (General + one per facet), each facet tab its OWN form —
and every half of that fails silently.

backend_save reads an absent field as "cleared", so since backends v2 phase 5a a facet
form posts the list of FIELD GROUPS it carries (hidden 'groups') and the save touches
only those. That trades one silent failure for two new ones, both pinned here, for every
facet type:
  · a field rendered OUTSIDE the groups the form posts is read by nobody — the edit
    is dropped on Save and nothing says so;
  · a field the save reads for a posted group but that is NOT rendered is "cleared" on
    every Save (the api key, a ComfyUI dir, the sampling defaults);
  · a field rendered twice saves whichever copy the browser sent last.
The group → keys map is derived from backend_save's own source (each group's reads sit
in an 'if "<group>" in G' block), so a new field cannot be forgotten here.

The tabs themselves: a pane without a button (or a button without a pane) is simply
unreachable in the browser, a tab <button> without type=button submits its form, and
the switching script must already be on the page before a live morph brings a detail
in (the morph never inserts a script).

Run: python -m unittest tests.test_backend_form_tabs -v
"""
import ast
import asyncio
import inspect
import os
import re
import sys
import tempfile
import textwrap
import unittest
from html.parser import HTMLParser
from urllib.parse import urlencode

# 'import main' reads ./config.yaml at import time — give it a minimal one in a temp cwd
# (same dance as test_cloud_editor.py).
_here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_prev = os.getcwd()
_tmp = tempfile.TemporaryDirectory()
with open(os.path.join(_tmp.name, "config.yaml"), "w") as _f:
    _f.write('api_key: ""\nbackends: []\n')
os.chdir(_tmp.name)
sys.path.insert(0, _here)
try:
    import main            # noqa: F401  (admin needs it importable, not bound)
    import admin
    import store
finally:
    os.chdir(_prev)
    _tmp.cleanup()
    del _tmp


TYPES = admin._facet_types()

# A facet with EVERY editable key set, so a render has a value to lose.
FULL = {
    "name": "b1", "url": "http://x:8188", "paid": True,
    "max_concurrent": 2, "api_key": "sek", "models_allow": "gpt-*, claude-*",
    "models_deny": "*-embed, *:free", "chat_only": True, "serverless_only": True,
    "local": True, "model_context": "glm-*=32768",
    "comfy_input_dir": "/i", "auto_restart": True,
    "restart_cooldown_s": 600, "stuck_after_s": 90, "self_retries": 1,
    "max_wait": 600, "poll_interval": 1.5, "auth_mode": "api_key",
    "models": ["claude-sonnet-5"], "sampling_defaults": {"temperature": 0.85},
    "power_ssh": "root@gpu-host", "power_script": "/usr/local/sbin/egpu",
}
ROW = {"name": "box", "address": "192.168.8.40"}
HIDDEN = {"orig", "host_row", "type", "groups"}


class _Fields(HTMLParser):
    """Every named control of a markup (name → count) and the start tags (for ids)."""

    def __init__(self, html: str):
        super().__init__(convert_charrefs=True)
        self.fields: dict = {}
        self.tags: list = []
        self.feed(html)

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        self.tags.append((tag, a))
        if tag in ("input", "select", "textarea") and a.get("name"):
            self.fields[a["name"]] = self.fields.get(a["name"], 0) + 1

    def handle_startendtag(self, tag, attrs):
        self.handle_starttag(tag, attrs)


def _group_of(test) -> str:
    """'x' for an If test that is (or contains, in an 'and') the compare "x" in G."""
    nodes = test.values if isinstance(test, ast.BoolOp) else [test]
    for n in nodes:
        if (isinstance(n, ast.Compare) and isinstance(n.left, ast.Constant)
                and isinstance(n.ops[0], ast.In) and isinstance(n.comparators[0], ast.Name)
                and n.comparators[0].id == "G"):
            return n.left.value
    return ""


def _reads(node) -> set:
    """The form keys read inside 'node': f.get("k") / f["k"], and the literal tuples a
    for-loop feeds into f.get(loop var) — how the flags and numeric keys are read."""
    def get_args(nd):
        for n in ast.walk(nd):
            if (isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
                    and n.func.attr == "get" and isinstance(n.func.value, ast.Name)
                    and n.func.value.id == "f" and n.args):
                yield n.args[0]
    keys = {a.value for a in get_args(node) if isinstance(a, ast.Constant) and isinstance(a.value, str)}
    for n in ast.walk(node):
        if not (isinstance(n, ast.For) and isinstance(n.iter, ast.Tuple)):
            continue
        used = {a.id for a in get_args(n) if isinstance(a, ast.Name)}
        tgt = n.target
        names = [tgt.id] if isinstance(tgt, ast.Name) else [
            e.id for e in getattr(tgt, "elts", []) if isinstance(e, ast.Name)]
        idxs = [i for i, nm in enumerate(names) if nm in used]
        for elt in n.iter.elts:
            vals = [elt] if not isinstance(elt, ast.Tuple) else list(elt.elts)
            for i in idxs:
                if i < len(vals) and isinstance(vals[i], ast.Constant):
                    keys.add(vals[i].value)
    return keys


def _helper_reads(node) -> set:
    """The form keys read by an admin helper a group block hands the form to —
    '_apply_power_fields(f, b)' (one implementation for the facet Save and the Power
    tab's own Save)."""
    keys: set = set()
    for n in ast.walk(node):
        if (isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
                and n.args and isinstance(n.args[0], ast.Name) and n.args[0].id == "f"
                and callable(getattr(admin, n.func.id, None))):
            keys |= _reads(ast.parse(textwrap.dedent(
                inspect.getsource(getattr(admin, n.func.id)))))
    return keys


def _save_groups() -> dict:
    """group → the form keys backend_save reads for it (also through a helper it hands
    the form to); 'core' = read outside every group block."""
    tree = ast.parse(textwrap.dedent(inspect.getsource(admin.backend_save)))
    fn = tree.body[0]
    out: dict = {}
    grouped: set = set()
    for n in ast.walk(fn):
        if isinstance(n, ast.If) and _group_of(n.test):
            ks = set()
            for st in n.body:
                ks |= _reads(st) | _helper_reads(st)
            out.setdefault(_group_of(n.test), set()).update(ks)
            grouped |= ks
    out["core"] = _reads(fn) - grouped
    return out


GROUP_KEYS = _save_groups()


def _facet(t: str) -> dict:
    return dict(FULL, type=t, name=t)


def _render(t: str) -> str:
    return admin._facet_form(_facet(t), ROW)


def _groups_posted(html: str) -> list:
    return re.search(r'name="groups" value="([^"]*)"', html).group(1).split()


class GroupKeysAreDerivable(unittest.TestCase):
    """Guards the derivation: a walker that found nothing would pass everything below."""

    def test_every_group_is_found_with_its_keys(self):
        self.assertEqual(set(GROUP_KEYS), set(admin._FACET_GROUPS), GROUP_KEYS.keys())
        want = {"core": {"name", "url", "api_key", "api_key_clear", "paid", "max_concurrent",
                         "discovery_interval_s", "orig", "type", "host_row"},
                "models": {"models_allow", "models_deny", "models_extra"},
                "llm": {"decision_models", "chat_only", "serverless_only", "local",
                        "model_context", "model_pricing"},
                "comfy": {"comfy_input_dir", "auto_restart", "self_retries", "max_wait",
                          "poll_interval", "stuck_after_s", "restart_cooldown_s"},
                "cloud": {"cloud_max_wait", "cloud_poll_interval"},
                "arliai": {"max_image_pixels"},
                "runpod": {"volume", "rp_max_wait", "rp_poll_interval", "queue_max_s",
                           "cost_per_hour"},
                "anthropic": {"auth_mode", "models"},
                "power": {"power_ssh", "power_ssh_port", "power_script"},
                "managed": {"host", "host_managed", "remote_port", "svc_setup", "svc_start",
                            "svc_health"}}
        for g, keys in want.items():
            self.assertEqual(GROUP_KEYS[g], keys, g)
        self.assertEqual([k for ks in GROUP_KEYS.values() for k in ks if k.startswith("thunder")], [])


class EveryCarriedFieldRenderedOnce(unittest.TestCase):
    def test_rendered_fields_match_the_posted_groups_exactly(self):
        for t in TYPES:
            html = _render(t)
            groups = _groups_posted(html)
            self.assertIn("core", groups, t)
            self.assertNotIn("managed", groups, t)            # never rendered in phase 5a
            fields = _Fields(html).fields
            want = set().union(*(GROUP_KEYS[g] for g in groups)) - HIDDEN
            if t == "arliai":
                want.discard("cloud_poll_interval")             # synchronous: no polling
            if t in admin.adapters.BILLING_TYPES:
                want.discard("paid")        # shown checked + disabled; the save forces it
                self.assertIn('name="paid" value="1" checked disabled', html, t)
            rendered = {k for k in fields if not k.startswith("smp_")} - HIDDEN
            self.assertEqual(rendered - {"paid"} if t in admin.adapters.BILLING_TYPES else rendered,
                             want, f"{t}: rendered vs read for groups {groups}")
            for k in rendered | HIDDEN:
                self.assertEqual(fields.get(k), 1, f"{t}: '{k}' rendered {fields.get(k)}×")

    def test_sampling_inputs_appear_once_exactly_where_the_group_is_posted(self):
        names = re.findall(r'name="(smp_[^"]+)"', admin._sampling_inputs(None))
        self.assertTrue(names)
        for t in TYPES:
            html = _render(t)
            fields = _Fields(html).fields
            on = "sampling" in _groups_posted(html)
            for nm in names:
                self.assertEqual(fields.get(nm, 0), 1 if on else 0, f"{t}: {nm}")

    def test_model_filters_for_every_type(self):
        # they filter a ComfyUI checkpoint list just as an LLM catalog
        for t in TYPES:
            fields = _Fields(_render(t)).fields
            for key in ("models_allow", "models_deny", "models_extra"):
                self.assertEqual(fields.get(key), 1, f"{t}: {key}")
        html = _render("comfyui")
        self.assertIn("healthy with no", html)          # the failure mode worth naming

    def test_power_group_is_never_on_a_facet_form(self):
        # backends v2 phase 5b: the power fields live on the backend's Power tab (their
        # own form, /ui/backends/power-save) — a facet form neither renders nor posts
        # them, so a facet Save never clears what that tab set
        for fac in ({"name": "c", "type": "comfyui", "url": "http://x:8188"},
                    {"name": "o", "type": "openai", "url": "http://x:8080", "power_ssh": "r@h"}):
            html = admin._facet_form(fac, ROW)
            self.assertNotIn("power", _groups_posted(html))
            self.assertNotIn('name="power_ssh"', html)


class FilterBadge(unittest.TestCase):
    """'models_filtered' is written by main's discovery; the console only reads it. It
    must survive the key being absent (an older gateway, a backend with no filter) and
    must make "matches nothing" impossible to miss — that backend stays healthy and
    routes nothing, which no other badge would show."""

    def test_absent_or_malformed_renders_nothing(self):
        for v in (None, {}, {"kept": None, "total": 3}, "12/340", {"total": 3}):
            self.assertEqual(admin._filter_badge(v), "")

    def test_partial_filter_is_discreet(self):
        html = admin._filter_badge({"kept": 12, "total": 340})
        self.assertIn("filtered 12/340", html)
        self.assertIn("badge muted", html)
        self.assertIn("model whitelist/blacklist active", html)

    def test_empty_result_is_loud(self):
        html = admin._filter_badge({"kept": 0, "total": 340})
        self.assertIn("badge bad", html)
        self.assertIn("filter matches nothing", html)

    def test_unfiltered_is_silent(self):
        self.assertEqual(admin._filter_badge({"kept": 5, "total": 5}), "")


class _Req:
    """Enough of a Request for '_form()': it reads the raw body and parses it itself."""

    def __init__(self, form):
        self._body = urlencode(form).encode()
        self.query_params = {}

    async def body(self):
        return self._body


class _StoreCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self._db, self._active = store._DB_PATH, store._active
        self.addCleanup(lambda: setattr(store, "_DB_PATH", self._db))
        self.addCleanup(lambda: setattr(store, "_active", self._active))
        store.init(os.path.join(self.tmp.name, "store.db"))
        for cb in ("_apply_backends", "_apply_chat_aliases"):
            self.addCleanup(setattr, admin, cb, getattr(admin, cb))
            setattr(admin, cb, lambda: None)
        store.create_backend_host("box", "192.168.8.40")

    def _save(self, form):
        return asyncio.run(admin.backend_save(_Req(form)))

    def _post_form(self, html: str, **over) -> list:
        """The fields a browser would submit from a rendered facet form (text values as
        rendered, checked boxes, selected options), with 'over' replacing values."""
        p = _Fields(html)
        out, seen = [], set()
        for tag, a in p.tags:
            n = a.get("name")
            if not n or tag not in ("input", "textarea", "select") or "disabled" in a:
                continue
            if a.get("type") == "checkbox" and "checked" not in a:
                continue
            seen.add(n)
            out.append((n, over.pop(n) if n in over else a.get("value", "")))
        out += list(over.items())
        return out


class SaveRoundtrip(_StoreCase):
    """Rendered → posted → stored → rendered again, for EVERY facet type: what the tab
    shows is what a Save stores, and a field blanked there is cleared."""

    def test_filters_are_stored_and_cleared_for_every_type(self):
        for t in TYPES:
            url = "https://api.runpod.ai/v2/abc" if t == "runpod" else "http://x:1"
            store.upsert_backend({"name": f"b-{t}", "type": t, "url": url}, host_row="box")
            html = admin._facet_form(store.get_backend(f"b-{t}", t), store.get_backend_host("box"))
            r = self._save(self._post_form(html, models_allow=" gpt-*, claude-* ",
                                           models_deny="*-embed"))
            self.assertEqual(r.status_code, 303, t)
            b = store.get_backend(f"b-{t}", t)
            self.assertEqual(b["models_allow"], "gpt-*, claude-*", t)   # stripped
            self.assertEqual(b["models_deny"], "*-embed", t)
            html = admin._facet_form(b, store.get_backend_host("box"))
            self.assertRegex(html, r'name="models_allow" value="gpt-\*, claude-\*"')
            # blank clears the key entirely — never an empty glob that matches nothing
            r = self._save(self._post_form(html, models_allow="", models_deny="  "))
            self.assertEqual(r.status_code, 303, t)
            b = store.get_backend(f"b-{t}", t)
            self.assertNotIn("models_allow", b, t)
            self.assertNotIn("models_deny", b, t)


class _Tabs(HTMLParser):
    def __init__(self, html):
        super().__init__(convert_charrefs=True)
        self.tabs, self.panes, self.ids, self.fors, self.btns = [], {}, [], [], []
        self.feed(html)

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if a.get("data-tab") and "btab" in (a.get("class") or ""):
            self.tabs.append(a["data-tab"])
            self.btns.append((tag, a))
        if a.get("data-btab"):
            self.panes[a["data-btab"]] = a.get("style") or ""
        if a.get("id"):
            self.ids.append(a["id"])
        if tag == "label" and a.get("for"):
            self.fors.append(a["for"])


class DetailTabs(_StoreCase):
    def _detail(self, tab=""):
        for t in ("openai", "comfyui", "anthropic"):
            if store.get_backend("box", t) is None:
                store.upsert_backend({"name": "box", "type": t, "url": ""}, host_row="box")
        return admin._backend_detail(store.get_backend_host("box"), {}, tab)

    def test_every_pane_has_a_button_and_vice_versa(self):
        p = _Tabs(self._detail())
        self.assertEqual(sorted(p.tabs), sorted(p.panes))
        self.assertEqual(len(p.tabs), len(set(p.tabs)))
        # a LAN box: its Power tab too (backends v2 phase 5b)
        self.assertEqual(sorted(p.tabs), sorted(["general", "power", "f:anthropic:box",
                                                 "f:comfyui:box", "f:openai:box"]))

    def test_general_is_the_pane_the_server_renders_open(self):
        # The JS restores the last tab, but a first visit (or no JS) must land on a pane
        # that is actually visible — and a redirect's ?tab= on THAT pane.
        p = _Tabs(self._detail())
        self.assertEqual(p.panes["general"], "")
        self.assertTrue(all("display:none" in s for k, s in p.panes.items() if k != "general"))
        html = self._detail("f:comfyui:box")
        p = _Tabs(html)
        self.assertEqual(p.panes["f:comfyui:box"], "")
        self.assertIn("display:none", p.panes["general"])
        self.assertIn('data-tab-init="f:comfyui:box"', html)
        self.assertNotIn("data-tab-init", self._detail("f:nope:x"))   # unknown: ignored

    def test_buttons_never_submit_a_form(self):
        for tag, a in _Tabs(self._detail()).btns:
            self.assertEqual((tag, a.get("type")), ("button", "button"))

    def test_ids_are_unique_and_every_label_points_at_one(self):
        # several forms post the same names: a derived id 'fld-<name>' repeated would
        # tie every label to the first form's input (_scope_ids)
        p = _Tabs(self._detail())
        dup = {i for i in p.ids if p.ids.count(i) > 1}
        self.assertEqual(dup, set())
        self.assertEqual([f for f in p.fors if f not in p.ids], [])


class TabScript(unittest.TestCase):
    """The tab switching is client-side, and every way it can break is silent in the
    browser: a script the live morph never inserts, a hook that lets the morph reset the
    open tab on every tick, a redirect's tab that never wins (or wins forever)."""

    def test_tab_js_is_on_every_page(self):
        self.assertIn(admin._TABS_JS, admin._page("T", "<p>x</p>", "backends", refresh=4))
        self.assertIn(admin._TABS_JS, admin._page("T", "<p>x</p>", "backends"))

    def test_tab_js_registers_a_post_morph_hook(self):
        self.assertIn("gwLiveHooks.push", admin._TABS_JS)
        self.assertIn("window.gwBackendTab", admin._TABS_JS)

    def test_redirect_tab_wins_once_then_leaves_the_url(self):
        js = admin._TABS_JS
        self.assertIn("data-tab-init", js)
        self.assertIn("history.replaceState", js)
        # read once at load (outside apply(), which every tick runs)
        self.assertLess(js.index("data-tab-init"), js.index("apply();window.gwLiveHooks"))
        self.assertNotIn("data-tab-init", js[js.index("function apply()"):js.index("window.gwBackendTab")])

    def test_tab_js_is_es5(self):
        for bad in ("=>", "let ", "const ", chr(96)):
            self.assertNotIn(bad, admin._TABS_JS, f"{bad!r} is not ES5")


if __name__ == "__main__":
    unittest.main()
