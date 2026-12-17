"""Backends v2 phase 5b: Power, Managed host and RunPod-volume blocks are TABS of the
open backend; under the table only the scan panel stays. Each failure pinned here is
silent in the browser:

  · the host colour in the table decided in two places (or wrongly: a host that bills
    shown grey) — host_state is the one pure rule, pinned as a truth table;
  · a Power tab on a backend that has no hardware to switch (a cloud account, a rented
    VM), or none on a LAN box;
  · the power settings moving to another facet (its key and host-key pin are keyed by
    the backend id — they would stay behind, and two facets could switch one device);
  · a facet Save clearing the power fields (they are no longer on its form);
  · an action answering on a page that no longer shows what it acted on (the old
    sections are gone: every power / managed-host / volume redirect must land on the
    tab that shows it — the managed tab found by the row's `managed` link, never by
    name);
  · a facet added to a managed host's backend saved half-attached (no host, no remote
    port, a url nothing forwards) — or a second ComfyUI / a taken port slipping past
    the checks the controller would otherwise only fail at runtime;
  · a volume deleted or changed as a side effect of removing its facet (it bills, and
    other facets may share it);
  · a host / volume / power state that changes on its own, on a page that stopped
    being live;
  · a rollback finding a blank url in the legacy `backends` table (the previous code
    reads it and needs a real url).

Run: python -m unittest tests.test_backends_tabs_5b -v
"""
import asyncio
import json
import re
import sqlite3
import unittest
from urllib.parse import parse_qs, urlsplit

from tests.test_backends_console import _Console, SAME, _qs
from tests.test_hosts_ui import _view, _svcs
import admin
import store


CROSS = {"sec-fetch-site": "cross-site"}


def _loc(r) -> dict:
    return {k: v[0] for k, v in parse_qs(urlsplit(r.headers["location"]).query).items()}


# ── host_state: the truth table ──────────────────────────────────────────────────────
class HostStateTruthTable(unittest.TestCase):
    """The table's host symbol: off = grey, running = green, starting / stopping / any
    op = yellow, failed or undriven = red — decided ONLY by admin.host_state."""

    def test_table(self):
        rows = [
            (None, "off"),
            ("not a dict", "off"),
            ({"phase": "off"}, "off"),
            ({}, "off"),
            ({"phase": "off", "op": "start"}, "warn"),          # a Start is 'off' until its create
            ({"phase": "creating"}, "warn"),
            ({"phase": "restoring"}, "warn"),
            ({"phase": "connecting"}, "warn"),
            ({"phase": "bootstrapping"}, "warn"),
            ({"phase": "starting"}, "warn"),
            ({"phase": "syncing"}, "ok"),
            ({"phase": "ready"}, "ok"),
            ({"phase": "ready", "op": "restart-service"}, "warn"),
            ({"phase": "draining"}, "warn"),
            ({"phase": "pruning"}, "warn"),
            ({"phase": "snapshotting"}, "warn"),
            ({"phase": "deleting"}, "warn"),
            ({"phase": "failed"}, "bad"),
            ({"phase": "failed", "op": "start"}, "bad"),
            ({"phase": "off", "host_error": "unknown provider 'x'"}, "bad"),
            ({"phase": "ready", "host_error": "x"}, "bad"),
        ]
        for v, want in rows:
            self.assertEqual(admin.host_state(v)[0], want, v)

    def test_reason_is_the_phase_and_op(self):
        self.assertEqual(admin.host_state({"phase": "ready", "op": "sync"}),
                         ("warn", "ready · sync"))
        self.assertIn("unknown provider", admin.host_state({"phase": "off",
                                                            "host_error": "unknown provider"})[1])

    def test_symbol_carries_state_and_tooltip(self):
        html = admin._host_symbol("vm1", {"phase": "starting"})
        self.assertIn('data-state="warn"', html)
        self.assertIn('class="ffacet warn"', html)                     # the sign, filled warn
        self.assertIn('title="managed host vm1: starting"', html)


# ── a fixture with managed-host stubs ────────────────────────────────────────────────
class _Hosts(_Console):
    def setUp(self):
        super().setUp()
        self.views: dict = {}
        self.actions: list = []
        self.saved_hosts: list = []
        self.ports = iter(range(18300, 18400))

        async def act(name, action, bid=None, paths=None):
            self.actions.append((name, action))
            return f"{action} requested"

        def save_host(name, entry, new):
            self.saved_hosts.append((name, new))
            store.set_managed_host(name, {"provider": "thunder", "options": {}})
            self.views.setdefault(name, _view(name=name))
            return ""

        def delete_host(name):
            store.set_managed_host(name, None)
            self.views.pop(name, None)
            return ""
        stubs = {"_host_names": lambda: list(self.views),
                 "_host_view": lambda n: self.views.get(n),
                 "_host_action": act,
                 "_save_managed_host": save_host,
                 "_delete_managed_host": delete_host,
                 "_managed_host_delete_refusal": lambda n: None,
                 "_assign_local_port": self.assign,
                 "_apply_backends": lambda: None}
        for k, v in stubs.items():
            self.addCleanup(setattr, admin, k, getattr(admin, k))
            setattr(admin, k, v)

    def assign(self, name, typ, prev):
        """main.assign_local_port's contract: stable for a backend over saves."""
        self.lports = getattr(self, "lports", {})
        key = f"{typ}:{(prev or (name, typ))[0]}"
        if key not in self.lports:
            self.lports[key] = next(self.ports)
        return self.lports[key]

    def host(self, name="vm1", **view):
        store.set_managed_host(name, {"provider": "thunder", "options": {}})
        self.views[name] = _view(name=name, **view)
        return next(r["name"] for r in store.backend_host_summaries() if r.get("managed") == name)


# ── Power tab ────────────────────────────────────────────────────────────────────────
class PowerTab(_Hosts):
    def tabs(self, row):
        return re.findall(r'class="btab[^"]*" data-tab="([^"]+)"', self.page(f"/ui/backends?b={row}"))

    def test_shown_for_a_local_facet_only(self):
        self.facet("box", "comfyui")                    # blank url → 192.168.8.40:8188 (LAN)
        self.assertIn("power", self.tabs("box"))
        store.create_backend_host("acct", "api.meshy.ai")
        self.facet("acct", "meshy", row="acct")
        self.assertNotIn("power", self.tabs("acct"))    # a cloud account: nothing to switch
        row = self.host("vm1")
        admin._add_managed_facet(store.get_backend_host(row), "comfyui")
        self.assertNotIn("power", self.tabs(row))       # a rented VM's tunnel end (127.0.0.1)

    def test_facet_tab_has_no_power_fields_the_power_tab_has(self):
        self.facet("box", "comfyui", power_ssh="root@127.0.0.1", power_script="/usr/local/sbin/x")
        html = self.page("/ui/backends?b=box&tab=power")
        pane = re.search(r'data-btab="f:comfyui:box".*?(?=data-btab=|$)', html, re.S).group(0)
        self.assertNotIn('name="power_ssh"', pane)
        ppane = re.search(r'data-btab="power".*?(?=data-btab=|$)', html, re.S).group(0)
        self.assertIn('action="/ui/backends/power-save"', ppane)
        self.assertIn('value="root@127.0.0.1"', ppane)
        self.assertIn('data-k="pkeys-comfyui:box"', ppane)   # the key / pin flow is there
        self.assertIn('data-tab-init="power"', html)


class PowerSave(_Hosts):
    def setUp(self):
        super().setUp()
        self.facet("box", "comfyui")
        self.facet("box", "openai")

    def save(self, **data):
        return self.c.post("/ui/backends/power-save", headers=SAME, follow_redirects=False,
                           data={"row": "box", **data})

    def test_saved_on_the_chosen_facet_only(self):
        r = self.save(facet="comfyui:box", power_ssh="root@127.0.0.1", power_ssh_port="2222",
                      power_script="/usr/local/sbin/egpu")
        self.assertEqual(r.status_code, 303, r.text[-300:])
        self.assertEqual(_loc(r), {"b": "box", "tab": "power"})
        c = store.get_backend("box", "comfyui")
        self.assertEqual((c["power_ssh"], c["power_ssh_port"], c["power_script"]),
                         ("root@127.0.0.1", 2222, "/usr/local/sbin/egpu"))
        self.assertNotIn("power_ssh", store.get_backend("box", "openai"))

    def test_validation_refuses_and_writes_nothing(self):
        for bad in ({"power_ssh": "nouser"}, {"power_ssh": "root@h", "power_ssh_port": "x"},
                    {"power_ssh": "root@h", "power_script": "rel/path"}):
            r = self.save(facet="comfyui:box", **bad)
            self.assertEqual(r.status_code, 400, bad)
            self.assertIn('data-tab-init="power"', r.text)
            self.assertIn(f'value="{bad["power_ssh"]}"', r.text)    # as typed
            self.assertNotIn("power_ssh", store.get_backend("box", "comfyui"))
        r = self.save(facet="anthropic:nope", power_ssh="root@h")
        self.assertEqual(r.status_code, 400)
        self.assertIn("is not a local facet", r.text)

    def test_second_facet_refused_until_the_first_is_cleared(self):
        self.assertEqual(self.save(facet="comfyui:box", power_ssh="root@127.0.0.1").status_code, 303)
        r = self.save(facet="openai:box", power_ssh="root@127.0.0.2")
        self.assertEqual(r.status_code, 400)
        self.assertIn("already carries this backend", r.text)
        self.assertNotIn("power_ssh", store.get_backend("box", "openai"))
        self.assertEqual(store.get_backend("box", "comfyui")["power_ssh"], "root@127.0.0.1")
        # cleared on its facet, then the other one may take it
        self.assertEqual(self.save(facet="comfyui:box", power_ssh="").status_code, 303)
        self.assertNotIn("power_ssh", store.get_backend("box", "comfyui"))
        self.assertEqual(self.save(facet="openai:box", power_ssh="root@127.0.0.2").status_code, 303)
        self.assertEqual(store.get_backend("box", "openai")["power_ssh"], "root@127.0.0.2")

    def test_a_facet_save_keeps_the_power_fields(self):
        self.save(facet="comfyui:box", power_ssh="root@127.0.0.1", power_script="/usr/local/sbin/x")
        r = self.c.post("/ui/backends/save", headers=SAME, follow_redirects=False, data={
            "orig": "comfyui:box", "host_row": "box", "type": "comfyui", "name": "box",
            "url": "", "groups": "core comfy power"})        # 'power' in groups is ignored
        self.assertEqual(r.status_code, 303, r.text[-300:])
        self.assertEqual(store.get_backend("box", "comfyui")["power_ssh"], "root@127.0.0.1")

    def test_legacy_full_post_still_saves_power(self):
        r = self.c.post("/ui/backends/save", headers=SAME, follow_redirects=False, data={
            "orig": "openai:box", "host_row": "box", "type": "openai", "name": "box",
            "url": "", "power_ssh": "root@127.0.0.3", "power_script": "/usr/local/sbin/y"})
        self.assertEqual(r.status_code, 303, r.text[-300:])
        self.assertEqual(store.get_backend("box", "openai")["power_ssh"], "root@127.0.0.3")
        r = self.c.post("/ui/backends/save", headers=SAME, data={
            "orig": "openai:box", "host_row": "box", "type": "openai", "name": "box",
            "url": "", "power_ssh": "bad"})
        self.assertEqual(r.status_code, 400)


class PowerRedirects(_Hosts):
    def setUp(self):
        super().setUp()
        self.facet("box", "comfyui", power_ssh="root@127.0.0.1")

        async def a(bid, do):
            return f"{do} refused locally"

        async def k(bid):
            return "key ready"
        stubs = {"_power_action": a, "_power_keygen": k, "_power_scan": k,
                 "_power_pin": lambda bid, fp: "pinned"}
        for n, v in stubs.items():
            self.addCleanup(setattr, admin, n, getattr(admin, n))
            setattr(admin, n, v)

    def test_every_power_action_comes_back_to_the_power_tab(self):
        for url in ("/ui/backends/power?id=comfyui:box&do=status",
                    "/ui/backends/power-key?id=comfyui:box",
                    "/ui/backends/power-scan?id=comfyui:box",
                    "/ui/backends/power-pin?id=comfyui:box&fp=SHA256:x"):
            r = self.c.post(url, headers=SAME, follow_redirects=False)
            self.assertEqual(r.status_code, 303, url)
            q = _loc(r)
            self.assertEqual((q["b"], q["tab"]), ("box", "power"), url)
            self.assertTrue(q.get("msg"), url)
        self.assertEqual(self.c.get("/ui/backends/power-save").status_code, 405)
        self.assertEqual(self.c.post("/ui/backends/power-save", headers=CROSS,
                                     data={"row": "box"}).status_code, 403)
        self.assertIn("/ui/backends/power-save", admin._POST_ACTIONS)


# ── Managed host tab ─────────────────────────────────────────────────────────────────
class ManagedTab(_Hosts):
    def test_card_live_form_skipped(self):
        row = self.host("vm1", phase="ready", services=_svcs())
        html = self.page(f"/ui/backends?b={row}&tab=managed")
        pane = re.search(r'data-btab="managed".*?(?=data-btab=|$)', html, re.S).group(0)
        self.assertIn('data-k="host-vm1"', pane)                      # the card, keys unchanged
        self.assertIn('formaction="/ui/hosts/managed/stop?host=vm1"', pane)
        m = re.search(r'<form action="/ui/hosts/managed/save"', pane)
        before = pane[:m.start()]
        self.assertGreater(before.rfind("data-live-skip"), before.rfind("</div>"))
        self.assertIn('data-live="3"', html)                           # ready: live
        # the table's host symbol: green, its phase as tooltip
        tr = re.search(rf'data-k="brow-{row}"[ >].*?</tr>', html, re.S).group(0)
        self.assertIn('data-state="ok"', tr)
        self.assertIn("managed host vm1: ready", tr)

    def test_old_links_open_the_tab(self):
        row = self.host("vm1")
        for url in ("/ui/backends?mhost=vm1", "/ui/backends?new=1&type=comfyui&host=vm1"):
            html = self.page(url)
            self.assertIn('data-tab-init="managed"', html, url)
            self.assertRegex(html, rf'<tr class="brow sel" data-k="brow-{row}"[ >]')


class ManagedActions(_Hosts):
    ACTIONS = ("start", "stop", "forget", "restart-service", "resetup", "sync",
               "delete-unknown")

    def test_post_only_csrf_checked_back_on_the_linked_rows_tab(self):
        # a row named like the host but NOT linked to it: the answer must go to the
        # row the `managed` link names, never to the one with the same name
        store.create_backend_host("vm1", "10.0.0.5")
        row = self.host("vm1")
        self.assertNotEqual(row, "vm1")
        for a in self.ACTIONS:
            url = f"/ui/hosts/managed/{a}?host=vm1&id=comfyui:vm1&path=x"
            self.assertIn(f"/ui/hosts/managed/{a}", admin._POST_ACTIONS, a)
            self.assertEqual(self.c.get(url).status_code, 405, a)
            self.assertEqual(self.c.post(url, headers=CROSS).status_code, 403, a)
            r = self.c.post(url, headers=SAME, follow_redirects=False)
            self.assertEqual(r.status_code, 303, a)
            q = _loc(r)
            self.assertEqual((q["b"], q["tab"]), (row, "managed"), a)
        self.assertTrue(self.actions)

    def test_save_comes_back_to_the_tab_and_messages_show_there(self):
        row = self.host("vm1")
        r = self.c.post("/ui/hosts/managed/save", headers=SAME, follow_redirects=False,
                        data={"host": "vm1", "opt__gpu_type": "a6000"})
        self.assertEqual(r.status_code, 303, r.text[-300:])
        q = _loc(r)
        self.assertEqual((q["b"], q["tab"]), (row, "managed"))
        html = self.page(r.headers["location"])
        self.assertIn("managed host vm1 saved", html)
        self.assertIn('data-tab-init="managed"', html)

    def test_delete_leaves_the_row_as_a_normal_backend(self):
        row = self.host("vm1")
        html = self.page(f"/ui/backends?b={row}&tab=managed")
        self.assertIn("stays as a normal backend", html)
        r = self.c.post("/ui/hosts/managed/delete?host=vm1", headers=SAME, follow_redirects=False)
        self.assertEqual(r.status_code, 303)
        q = _loc(r)
        self.assertEqual((q["b"], q["tab"]), (row, "general"))
        self.assertIn("stays as a normal backend", q["msg"])
        r2 = store.get_backend_host(row)
        self.assertIsNotNone(r2)
        self.assertFalse(r2.get("managed"))
        self.assertNotIn('data-tab="managed"', self.page(f"/ui/backends?b={row}"))


class NewManagedHost(_Hosts):
    def test_plus_new_offers_it_and_save_opens_the_new_rows_tab(self):
        self.assertIn('href="/ui/backends?mhost_new=1"', self.page("/ui/backends?new=1"))
        form = self.page("/ui/backends?mhost_new=1")
        self.assertIn('action="/ui/hosts/managed/save"', form)
        self.assertIn('name="new" value="1"', form)
        r = self.c.post("/ui/hosts/managed/save", headers=SAME, follow_redirects=False,
                        data={"new": "1", "host": "gpu-1", "provider": "thunder",
                              "opt__gpu_type": "a6000"})
        self.assertEqual(r.status_code, 303, r.text[-300:])
        self.assertEqual(self.saved_hosts, [("gpu-1", True)])
        q = _loc(r)
        self.assertEqual(q["tab"], "managed")
        self.assertEqual(store.get_backend_host(q["b"]).get("managed"), "gpu-1")


# ── attached facets on a managed host's backend ──────────────────────────────────────
class ManagedFacetAdd(_Hosts):
    def add(self, row, typ):
        r = self.c.post(f"/ui/backends/facet-add?b={row}&type={typ}", headers=SAME,
                        follow_redirects=False)
        self.assertEqual(r.status_code, 303)
        return _loc(r)

    def test_attached_with_ports_url_and_refusals(self):
        row = self.host("vm1")
        q = self.add(row, "comfyui")
        self.assertEqual(q["tab"], f"f:comfyui:{row}")
        c = store.get_backend(row, "comfyui")
        self.assertEqual((c["host"], c["remote_port"], c["local_port"], c["url"], c["enabled"]),
                         ("vm1", 8188, 18300, "http://127.0.0.1:18300", False))
        self.assertTrue(c.get("comfy_input_dir"))                 # the managed ComfyUI dirs
        q = self.add(row, "comfyui")                              # one ComfyUI per host
        self.assertEqual(q["tab"], "managed")
        self.assertIn("second ComfyUI", q["msg"])
        o1 = self.add(row, "openai")["tab"].split(":", 2)[2]
        o2 = self.add(row, "openai")["tab"].split(":", 2)[2]
        ports = sorted(store.get_backend(n, "openai")["remote_port"] for n in (o1, o2))
        self.assertEqual(ports, [8000, 8001])                     # the next free port
        self.assertIn("not added", self.add(row, "anthropic")["msg"])
        # the add select offers the service types only
        html = self.page(f"/ui/backends?b={row}")
        self.assertIn("+ service", html)

    def test_managed_group_round_trip(self):
        row = self.host("vm1")
        name = self.add(row, "openai")["tab"].split(":", 2)[2]
        fac = store.get_backend(name, "openai")
        html = admin._facet_form(fac, store.get_backend_host(row))
        groups = re.search(r'name="groups" value="([^"]*)"', html).group(1)
        self.assertIn("managed", groups.split())
        base = {"orig": f"openai:{name}", "host_row": row, "type": "openai", "name": name,
                "url": fac["url"], "groups": groups, "host_managed": "vm1"}
        r = self.c.post("/ui/backends/save", headers=SAME, follow_redirects=False, data={
            **base, "remote_port": "8010", "svc_start": "vllm serve m --port 8010",
            "svc_health": "/health"})
        self.assertEqual(r.status_code, 303, r.text[-400:])
        b = store.get_backend(name, "openai")
        self.assertEqual((b["host"], b["remote_port"], b["local_port"], b["url"], b["svc_start"]),
                         ("vm1", 8010, fac["local_port"], fac["url"], "vllm serve m --port 8010"))
        # a taken remote port is refused, nothing written
        other = self.add(row, "openai")["tab"].split(":", 2)[2]
        r = self.c.post("/ui/backends/save", headers=SAME, data={
            **base, "orig": f"openai:{other}", "name": other,
            "url": store.get_backend(other, "openai")["url"], "remote_port": "8010",
            "svc_start": "x"})
        self.assertEqual(r.status_code, 400)
        self.assertIn("already used", r.text)
        self.assertNotEqual(store.get_backend(other, "openai")["remote_port"], 8010)


# ── RunPod volume block ──────────────────────────────────────────────────────────────
class RunpodVolume(_Hosts):
    def setUp(self):
        super().setUp()
        self.vols = {"models": dict(name="models", dc="EU-RO-1", id="vol-1", size_gb=50,
                                    start_size_gb=50, max_size_gb=200, used_bytes=0,
                                    phase="ready", problems=[], backends=["rp"], plan=None)}
        self.calls: list = []

        async def sync(name, recreate=False):
            self.calls.append(("sync", name))
            return ""

        async def delete(name):
            self.calls.append(("delete", name))
            return ""

        def save(name, entry, new):
            self.calls.append(("save", name))
            return ""
        stubs = {"_volume_names": lambda: list(self.vols),
                 "_volume_view": lambda n: self.vols.get(n),
                 "_volume_sync_now": sync, "_delete_volume": delete, "_save_volume": save}
        for n, v in stubs.items():
            self.addCleanup(setattr, admin, n, getattr(admin, n))
            setattr(admin, n, v)
        store.create_backend_host("pod", "")
        self.facet("rp", "runpod", row="pod", url="https://api.runpod.ai/v2/x", volume="models")

    def test_card_and_form_in_the_runpod_tab(self):
        html = self.page("/ui/backends?b=pod&tab=f:runpod:rp")
        pane = re.search(r'data-btab="f:runpod:rp".*?(?=data-btab=|$)', html, re.S).group(0)
        self.assertIn('data-k="volume-models"', pane)
        m = re.search(r'<form method="post" action="/ui/volumes/save"', pane)
        self.assertIsNotNone(m)
        self.assertIn('name="bid" value="runpod:rp"', pane)
        before = pane[:m.start()]
        self.assertGreater(before.rfind("data-live-skip"), before.rfind("</div>"))
        # without a volume: the create form
        self.facet("rp2", "runpod", row="pod", url="https://api.runpod.ai/v2/y")
        html = self.page("/ui/backends?b=pod&tab=f:runpod:rp2")
        pane = re.search(r'data-btab="f:runpod:rp2".*?(?=data-btab=|$)', html, re.S).group(0)
        self.assertIn("Create a volume", pane)
        self.assertIn('name="new" value="1"', pane)

    def test_volume_actions_come_back_to_the_facet_tab(self):
        for url in ("/ui/volumes/sync?vol=models&bid=runpod:rp",):
            r = self.c.post(url, headers=SAME, follow_redirects=False)
            self.assertEqual(_loc(r)["tab"], "f:runpod:rp", url)
        r = self.c.post("/ui/volumes/save", headers=SAME, follow_redirects=False,
                        data={"name": "models", "bid": "runpod:rp", "datacenter": "EU-RO-1",
                              "size_gb": "60", "max_size_gb": "200"})
        q = _loc(r)
        self.assertEqual((q["b"], q["tab"]), ("pod", "f:runpod:rp"))

    def test_removing_the_facet_never_touches_the_volume(self):
        r = self.c.post("/ui/backends/delete?id=runpod:rp&confirm=1", headers=SAME,
                        follow_redirects=False)
        self.assertEqual(r.status_code, 303, r.text[-300:])
        self.assertIsNone(store.get_backend("rp", "runpod"))
        self.assertEqual(self.calls, [])                 # no save, sync or delete of it


# ── the table: nothing but the scan panel under it ───────────────────────────────────
class OnlyTheScanPanelUnderTheTable(_Hosts):
    def test_left_column(self):
        self.facet("box", "comfyui", power_ssh="root@127.0.0.1")
        self.host("vm1", phase="ready")
        html = self.page("/ui/backends?b=box")
        left = html[html.index('<div class="col">'):]
        left = left[:left.index('<div class="col">', 10)]
        tail = left[left.index("</table>"):]
        self.assertIn('data-sk="scan"', tail)
        for gone in ('data-sk="mhosts"', "tcard", "/ui/hosts/managed/", "/ui/volumes/",
                     "power-save", "<form action=\"/ui/hosts"):
            self.assertNotIn(gone, tail, gone)
        for helper in ("_managed_hosts_section", "_runpod_volumes_section", "_power_section"):
            self.assertFalse(hasattr(admin, helper), helper)

    def test_unlinked_host_and_unused_volume_are_named_above_the_table(self):
        # both may bill: never silently gone with the sections
        self.views["ghost"] = _view(name="ghost", phase="ready")
        self.addCleanup(setattr, admin, "_volume_names", admin._volume_names)
        self.addCleanup(setattr, admin, "_volume_view", admin._volume_view)
        admin._volume_names = lambda: ["spare"]
        admin._volume_view = lambda n: {"name": n, "phase": "ready", "backends": []}
        html = self.page("/ui/backends")
        head = html[:html.index('<table class="btable ')]
        self.assertIn('data-k="mhost-unlinked-ghost"', head)
        self.assertIn('href="/ui/backends?mhost=ghost"', head)
        self.assertIn('data-k="vol-unused-spare"', head)
        self.assertIn('data-k="host-ghost"', self.page("/ui/backends?mhost=ghost"))


# ── live conditions ──────────────────────────────────────────────────────────────────
class LiveConditions(_Hosts):
    def view_live(self, qp=None):
        html = asyncio.run(admin._backends_view(qp or {})).body.decode()
        m = re.search(r'<main data-live="(\d+)"', html)
        return int(m.group(1)) if m else None

    def test_host_volume_and_open_backend(self):
        self.assertIsNone(self.view_live())              # nothing moves, nothing open
        self.facet("box", "comfyui")
        self.assertEqual(self.view_live({"b": "box"}), 5)   # an open backend
        self.host("vm1", phase="starting")
        self.assertEqual(self.view_live(), 3)            # host busy
        self.views["vm1"] = _view(name="vm1", phase="off", op="start")
        self.assertEqual(self.view_live(), 3)            # an op in flight while 'off'
        self.views["vm1"] = _view(name="vm1", phase="off")
        self.assertIsNone(self.view_live())
        self.addCleanup(setattr, admin, "_volume_names", admin._volume_names)
        self.addCleanup(setattr, admin, "_volume_view", admin._volume_view)
        admin._volume_names = lambda: ["models"]
        admin._volume_view = lambda n: {"name": n, "phase": "syncing", "backends": ["x"]}
        self.assertEqual(self.view_live(), 3)            # volume busy
        admin._volume_view = lambda n: {"name": n, "phase": "ready", "backends": ["x"]}
        self.assertIsNone(self.view_live())

    def test_power_draining_and_scan(self):
        self.facet("box", "comfyui", power_ssh="root@127.0.0.1")
        self.assertIsNone(self.view_live())
        self.live["comfyui:box"] = {"power": {"state": "off", "running": True}}
        self.assertEqual(self.view_live(), 3)            # a power action runs
        self.live["comfyui:box"] = {"draining": True}
        self.assertEqual(self.view_live(), 4)            # draining
        self.live["comfyui:box"] = {}
        self.addCleanup(setattr, admin, "_scan_status", admin._scan_status)
        admin._scan_status = lambda: {"running": True, "findings": [], "cidrs": [], "ports": []}
        self.assertEqual(self.view_live(), 2)            # a scan runs


# ── store: the legacy copy keeps a real url ──────────────────────────────────────────
class LegacyCopyFillsTheDerivedUrl(unittest.TestCase):
    """While _DUAL_WRITE_LEGACY is on, the legacy `backends` table is what a rollback
    reads — and the previous code needs a real url on every row."""

    def setUp(self):
        import tempfile, os
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        saved = (store._DB_PATH, store._active)
        self.addCleanup(lambda: (setattr(store, "_DB_PATH", saved[0]),
                                 setattr(store, "_active", saved[1])))
        store.init(os.path.join(self.tmp.name, "store.db"))
        self.assertTrue(store._DUAL_WRITE_LEGACY)

    def legacy(self, name, typ):
        with sqlite3.connect(store._DB_PATH) as c:
            row = c.execute("SELECT json FROM backends WHERE name=? AND type=?",
                            (name, typ)).fetchone()
        return json.loads(row[0]) if row else None

    def test_blank_url_written_derived_and_rewritten_on_address_change(self):
        store.create_backend_host("box", "192.168.8.40")
        store.upsert_backend({"name": "box", "type": "comfyui", "url": ""}, host_row="box")
        store.upsert_backend({"name": "o", "type": "openai", "url": "http://10.1.1.1:9"},
                             host_row="box")
        self.assertEqual(store.get_backend("box", "comfyui")["url"], "")        # v2 keeps blank
        self.assertEqual(self.legacy("box", "comfyui")["url"], "http://192.168.8.40:8188")
        store.set_backend_host_fields("box", {"address": "192.168.8.41"})
        self.assertEqual(store.get_backend("box", "comfyui")["url"], "")
        self.assertEqual(self.legacy("box", "comfyui")["url"], "http://192.168.8.41:8188")
        self.assertEqual(self.legacy("o", "openai")["url"], "http://10.1.1.1:9")  # typed: kept
        # no address → nothing to derive: stays blank (the row has no default)
        store.set_backend_host_fields("box", {"address": ""})
        self.assertEqual(self.legacy("box", "comfyui")["url"], "")


if __name__ == "__main__":
    unittest.main()
