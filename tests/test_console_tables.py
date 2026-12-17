"""The list tables of the console: Backends and the two Aliases sub-tabs (chat, media).

All three are `table.sortable.filterable` with an `#sf` search input above them, and a
click on a row selects it (a plain link, ?b= / ?cedit= / ?edit=). Every part fails
SILENTLY when broken:

- The filter's sessionStorage key. _FILTER_JS keys the typed text by path + query, and
  these lists change their query on every row click — without the stable `data-fk` key
  the search box comes back EMPTY after each click and nothing says why. Pages without
  data-fk (LLM Calls, Statistic, LoRAs, Media jobs) must keep the old per-URL key.
- The scripts. A live page never gains a <script> later (the morph drops it), and the
  Backends page is live — _FILTER_JS must be on every render of both pages, once, and
  outside <main> (the cards pin "no script inside <main>").
- The facet sign: the state colour is the CLASS of the sign and data-state says the same;
  a sign that lost its class shows a grey box for a failing facet. Two facets of one type
  in a row carry their names, or they cannot be told apart.
- The sort values (data-sv): the facets cell sorts worst-first (bad, warn, ok, off, then
  rows without facets) and an IPv4 address numerically (.9 before .10); the media task
  cell carries the row's DEFAULT position, so a click on "task" gives back exactly the
  server's order (task in _TASK_OPTIONS order, unknown tasks after, then alias). A text
  sort would put text2img after mesh2rig without an error.
- No button or form inside a table: a POST button in a row fires on a click meant to
  select it. Copy and Delete moved to the editor's head — still POST buttons through the
  page's action form, Delete still confirmed; a chat alias from config.yaml only has
  nothing to delete.

Run: python -m unittest tests.test_console_tables -v
"""
import re
import unittest

from tests.test_backends_console import _Console
from tests.test_aliases_tab import _Fixture as _AliasFixture
import admin
import store


def _table(html: str, sk: str) -> str:
    return re.search(rf'<table class="[^"]*" data-sk="{sk}">.*?</table>', html, re.S).group(0)


def _main(html: str) -> str:
    return re.search(r"<main[^>]*>(.*)</main>", html, re.S).group(1)


class FilterKey(unittest.TestCase):
    def test_a_data_fk_input_names_a_stable_key_else_the_url_keys_it(self):
        js = admin._FILTER_JS
        self.assertIn("getAttribute('data-fk')", js)
        self.assertIn("return f?'flt:'+f:K0;", js)                  # data-fk wins …
        self.assertIn("K0='flt:'+location.pathname+location.search", js)   # … else per URL
        # every read and write goes through K() — none through a load-time constant
        self.assertNotIn("setItem(K,", js)
        self.assertNotIn("getItem(K)", js)
        self.assertIn("sessionStorage.setItem(K(),", js)
        self.assertIn("sessionStorage.getItem(K())", js)
        self.assertIn("getAttribute('data-ft')", js)                # hidden search text

    def test_other_pages_render_no_data_fk(self):
        for src in (admin._user_filter_bar("/ui/calls", "", [], {})[1],):
            self.assertNotIn("data-fk", src)


class BackendsTable(_Console):
    def test_signs_sort_values_search_and_no_buttons(self):
        self.facet("box", "comfyui")
        self.facet("box", "openai", enabled=False)
        store.upsert_backend({"name": "box-b", "type": "openai", "url": "http://192.168.8.40:9090"},
                             host_row="box")
        store.create_backend_host("api", "api.example.com")
        store.create_backend_host("nine", "192.168.8.9")
        store.create_backend_host("empty", "10.0.0.1")
        store.upsert_backend({"name": "nine", "type": "openai", "url": "http://192.168.8.9:8080"},
                             host_row="nine")
        self.live["comfyui:box"] = {"healthy": False}
        self.live["openai:nine"] = {"draining": True}
        html = self.page("/ui/backends?b=box")
        t = _table(html, "backends")
        self.assertIn('class="btable sortable filterable"', t)
        # the search box sits right above the table, with its stable key
        self.assertRegex(html, r'<input id="sf" class="box tfilter" data-fk="backends"[^>]*>'
                               r'<table class="btable sortable filterable"')
        rows = dict(re.findall(r'data-k="brow-([^"]+)"[^>]*>(.*?)</tr>', t, re.S))
        box = rows["box"]
        # the sign: class = state = data-state; two OpenAI facets carry their names
        self.assertRegex(box, r'<span class="ffacet bad" title="box \(comfyui\): [^"]*" '
                              r'data-state="bad">ComfyUI</span>')
        self.assertRegex(box, r'<span class="ffacet off" [^>]*data-state="off">OpenAI · box</span>')
        self.assertRegex(box, r'<span class="ffacet ok" [^>]*data-state="ok">OpenAI · box-b</span>')
        for st in re.findall(r'class="ffacet (\w+)"[^>]*data-state="(\w+)"', t):
            self.assertEqual(st[0], st[1])
        self.assertNotIn('class="fdot ', t)                          # the old dot is gone
        # facets cell: worst state first — bad 0, warn 1, off 3, none 4
        sv = lambda n: re.search(r'<td data-sv="(\d+)"><a class="fdots"', rows[n]).group(1)
        self.assertEqual((sv("box"), sv("nine"), sv("api"), sv("empty")), ("0", "1", "4", "4"))
        # address: IPv4 numeric (.9 < .40 < 10.x is larger), a host name by its text
        asv = lambda n: re.search(r'<td class="addr"(?: data-sv="(\d+)")?>', rows[n]).group(1)
        self.assertLess(int(asv("nine")), int(asv("box")))
        self.assertGreater(int(asv("box")), int(asv("empty")))     # 192.168 > 10.0
        self.assertIsNone(asv("api"))
        self.assertEqual(admin._addr_sort_value("192.168.8.9:8080") - admin._addr_sort_value("192.168.8.9"), 8080)
        self.assertIsNone(admin._addr_sort_value("300.1.1.1"))
        # the facet names a sign does not show are searchable (data-ft)
        self.assertRegex(t, r'data-k="brow-box" data-ft="[^"]*box-b openai')
        self.assertIn('<tr class="brow sel" data-k="brow-box"', t)
        for tag in ("<button", "<form", "formaction", "data-post"):
            self.assertNotIn(tag, t)

    def test_filter_script_once_outside_main_on_every_render(self):
        self.facet("box", "openai")
        for url in ("/ui/backends", "/ui/backends?b=box", "/ui/backends?new=1"):
            html = self.page(url)
            self.assertEqual(html.count(admin._FILTER_JS), 1, url)
            self.assertNotIn("<script", _main(html), url)
            self.assertEqual(html.count(admin._SORT_JS), 1, url)
        self.assertIn('data-live="', self.page("/ui/backends?b=box"))   # it IS live


class AliasTables(_AliasFixture):
    def setUp(self):
        super().setUp()
        for name, task in (("v1", "text2vid"), ("m1", "img2mesh"), ("a2", "text2img"),
                           ("z1", "zz-custom"), ("b0", "")):
            store.upsert(name, [{"backend": "gpu", "task": task, "workflow_json": {}}])
        store.upsert_chat_alias("mine", {"llm-a": "qwen"})
        store.upsert_chat_alias("tool", "qwen")                  # overrides config's "tool"

    def text(self, url):
        r = self.get(url)
        self.assertEqual(r.status_code, 200, url)
        return r.text

    def test_media_task_sort_value_is_the_default_order(self):
        html = self.text("/ui/aliases?sub=media")
        t = _table(html, "aliases-media")
        order = re.findall(r'data-k="malias-([^"]+)">.*?<td class="nw" data-sv="(\d+)">([^<]*)</td>', t, re.S)
        # _TASK_OPTIONS order, then unknown tasks alphabetically ("—" = none sorts last)
        self.assertEqual([a for a, _sv, _t in order], ["a2", "img1", "v1", "m1", "z1", "b0"])
        self.assertEqual([int(sv) for _a, sv, _t in order], list(range(len(order))))
        self.assertNotIn("grouphdr", t)

    def test_no_buttons_rows_link_to_the_editor_and_search_has_its_own_key(self):
        for sub, sk, fk, link in (("chat", "aliases-chat", "aliases-chat", "/ui/aliases?cedit=mine"),
                                  ("media", "aliases-media", "aliases-media", "/ui/aliases?edit=img1")):
            html = self.text(f"/ui/aliases?sub={sub}")
            t = _table(html, sk)
            self.assertIn("sortable filterable", t)
            for tag in ("<button", "<form", "formaction", "data-post", "data-confirm"):
                self.assertNotIn(tag, t, sub)
            self.assertIn(f'<a class="rowlink" href="{link}">', t)
            self.assertIn(f'data-fk="{fk}"', html)
            self.assertEqual(html.count(admin._FILTER_JS), 1, sub)
            self.assertNotIn("<script", _main(html), sub)
        sel = _table(self.text("/ui/aliases?edit=img1"), "aliases-media")
        self.assertIn('<tr class="brow sel" data-k="malias-img1">', sel)
        chat = _table(self.text("/ui/aliases?cedit=mine"), "aliases-chat")
        self.assertIn('<tr class="brow sel" data-k="calias-mine">', chat)
        self.assertNotIn('source', chat)                 # no source column, no "ui" badge
        self.assertNotIn('class="badge ok"', chat)

    def test_copy_and_delete_sit_in_the_editors(self):
        def head(html):
            return re.search(r'<div class="formbar wrap">.*?</div>', html, re.S).group(0)
        media = head(self.text("/ui/aliases?edit=img1"))
        self.assertIn('formaction="/ui/mapping/copy?alias=img1" formmethod="post"', media)
        self.assertRegex(media, r'form="gw-act" formaction="/ui/mapping/delete\?alias=img1" '
                                r'formmethod="post" formnovalidate data-confirm="Delete img1\?"')
        ui_only = head(self.text("/ui/aliases?cedit=mine"))
        self.assertRegex(ui_only, r'formaction="/ui/chat/delete\?alias=mine"[^>]*'
                                  r'data-confirm="Delete mine\?"')
        override = head(self.text("/ui/aliases?cedit=tool"))
        self.assertIn('data-confirm="Delete override (revert to config)"', override)
        store.delete_chat_alias("tool")                               # config only now
        self.assertNotIn("/ui/chat/delete", head(self.text("/ui/aliases?cedit=tool")))


if __name__ == "__main__":
    unittest.main()
