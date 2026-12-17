"""The open backend's tabs, laid out the same way in every pane (2026-12-17 polish).
Each failure pinned here is silent in the browser:

  · a tab's Save sitting OUTSIDE its form (the pane's header line is above the live
    status strip, the form under data-live-skip below it): a `form="…"` naming no form
    of that pane renders a button that submits nothing — or another tab's form;
  · a pane whose first thing is not its header line (Save no longer top-right);
  · Power not the last tab (it acts on the device under every facet);
  · the managed host's settings Save moved into the tab header, where it would sit
    above the host card's actions instead of heading its own section.

Run: python -m unittest tests.test_backends_pane_layout -v
"""
import re
import unittest

from tests.test_backends_tabs_5b import _Hosts
import admin
import store


def _panes(html: str) -> dict:
    """{tab key: pane html} of the open backend."""
    out = {}
    for m in re.finditer(r'<div class="bpane" data-btab="([^"]+)"', html):
        rest = html[m.start():]
        nxt = re.search(r'<div class="bpane" data-btab=', rest[10:])
        out[m.group(1)] = rest[:nxt.start() + 10] if nxt else rest
    return out


class PaneHeader(_Hosts):
    def check(self, row: str, want: dict):
        html = self.page(f"/ui/backends?b={row}")
        panes = _panes(html)
        self.assertEqual(set(panes), set(want), row)
        for key, action in want.items():
            pane = panes[key]
            first = re.search(r'<div class="bpane"[^>]*>(.{0,40})', pane, re.S).group(1)
            self.assertTrue(first.startswith('<div class="phead">'), f"{key}: {first!r}")
            head = re.search(r'<div class="phead">.*?</div>', pane, re.S).group(0)
            save = re.search(r'<button type="submit" class="btn" form="([^"]+)">Save</button>', head)
            if action is None:
                self.assertIsNone(save, key)
                continue
            self.assertIsNotNone(save, key)
            fid = save.group(1)
            # the id is unique on the page and its form is in THIS pane, posting there
            self.assertEqual(html.count(f'id="{fid}"'), 1, key)
            self.assertRegex(pane, rf'<form id="{re.escape(fid)}" action="{re.escape(action)}"',
                             key)

    def test_every_pane_heads_with_its_save(self):
        self.facet("box", "comfyui", power_ssh="root@127.0.0.1", power_script="/x")
        self.facet("box", "openai", row="box")
        self.check("box", {"general": "/ui/backends/host-save2",
                           "f:comfyui:box": "/ui/backends/save",
                           "f:openai:box": "/ui/backends/save",
                           "power": "/ui/backends/power-save"})

    def test_managed_host_settings_head_their_own_section(self):
        row = self.host("vm1")
        admin._add_managed_facet(store.get_backend_host(row), "comfyui")
        html = self.page(f"/ui/backends?b={row}")
        panes = _panes(html)
        self.assertIn("managed", panes)
        self.check(row, {k: (None if k == "managed" else
                             "/ui/backends/host-save2" if k == "general" else "/ui/backends/save")
                         for k in panes})
        self.assertRegex(panes["managed"],
                         r'<form action="/ui/hosts/managed/save"[^>]*>.*?<div class="sechead">'
                         r'<h3>[^<]*</h3><button type="submit"')

    def test_power_is_the_last_tab(self):
        self.facet("box", "comfyui", power_ssh="root@127.0.0.1")
        self.facet("box", "openai", row="box")
        html = self.page("/ui/backends?b=box")
        tabs = re.findall(r'class="btab[^"]*" data-tab="([^"]+)"', html)
        self.assertEqual(tabs[0], "general")
        self.assertEqual(tabs[-1], "power")
        self.assertEqual(sorted(tabs[1:-1]), ["f:comfyui:box", "f:openai:box"])


if __name__ == "__main__":
    unittest.main()
