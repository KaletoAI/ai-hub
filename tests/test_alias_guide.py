"""Generation-alias authoring guide (`guide`) and starter template (`prompt_template`).

Why this fails SILENTLY:
- Reading only `cands[0]` loses `guide` or `prompt_template` when a partial write or
  backend addition left the value on a later candidate, while emitting empty strings
  instead of omitting unset keys makes clients render blank instructions.
- Saving an alias on `cands[0]` alone loses the guide once that backend is removed, and
  rebuilding candidate dicts on Save quietly wipes external candidate keys
  (`output_globs`, custom builder fields); truncating over-long text instead of answering
  400 with the form as typed discards part of an operator's paste without warning.
- Rendering `guide` unescaped or splicing `prompt_template` into an inline JS handler
  breaks quotes/HTML, and adding a `<script>` in a Playground alias state breaks
  `_LIVE_JS` morphing (which strips scripts inserted in later live ticks).

Run: venv/bin/python -m unittest tests.test_alias_guide -v
"""
from html.parser import HTMLParser
import json
import re
import shutil
import subprocess
import unittest
from unittest.mock import patch

from tests.test_ui_form_validation import _Fixture
import admin
import arliai
import main
import store


WF = {
    "1": {"class_type": "CLIPTextEncode", "inputs": {"text": "default prompt"}},
    "2": {"class_type": "KSampler", "inputs": {"steps": 20}},
}
MAPPING = {
    "prompt": {"node": "1", "field": "text"},
    "steps": {"node": "2", "field": "steps"},
}

SPEECH_WF = {
    "1": {"class_type": "ZonosTTS", "inputs": {"text": "Hallo"}},
    "2": {"class_type": "SaveAudio", "inputs": {"audio": ["1", 0]}},
}
SPEECH_MAP = {"text": {"node": "1", "field": "text"}}


class _GuideHTMLParser(HTMLParser):
    def __init__(self, markup: str):
        super().__init__()
        self.details_attrs: list[dict] = []
        self.buttons: list[tuple[dict, str]] = []
        self.textareas: dict[str, str] = {}
        self.inputs: dict[str, dict] = {}
        self._in_btn: dict | None = None
        self._btn_text: list[str] = []
        self._in_ta: str | None = None
        self._ta_text: list[str] = []
        self.feed(markup)

    def handle_starttag(self, tag, attrs):
        d = dict(attrs)
        if tag == "details":
            self.details_attrs.append(d)
        elif tag == "button":
            self._in_btn = d
            self._btn_text = []
        elif tag == "textarea" and d.get("name"):
            self._in_ta = d["name"]
            self._ta_text = []
        elif tag == "input" and d.get("name"):
            self.inputs[d["name"]] = d

    def handle_data(self, data):
        if self._in_btn is not None:
            self._btn_text.append(data)
        if self._in_ta is not None:
            self._ta_text.append(data)

    def handle_endtag(self, tag):
        if tag == "button" and self._in_btn is not None:
            self.buttons.append((self._in_btn, "".join(self._btn_text).strip()))
            self._in_btn = None
        elif tag == "textarea" and self._in_ta is not None:
            self.textareas[self._in_ta] = "".join(self._ta_text)
            self._in_ta = None



class AliasGuideSchema(_Fixture):
    def setUp(self):
        super().setUp()
        b1 = {"name": "gpu1", "type": "comfyui", "url": "http://127.0.0.1:9", "enabled": True}
        b2 = {"name": "gpu2", "type": "comfyui", "url": "http://127.0.0.1:10", "enabled": True}
        for attr, val in (
            ("backends", [b1, b2]),
            ("_gen_backends", [b1, b2]),
            ("backend_healthy", {"comfyui:gpu1": True, "comfyui:gpu2": True}),
            ("backend_adapters", {}),
        ):
            p = patch.object(main, attr, val)
            p.start()
            self.addCleanup(p.stop)

    def test_schema_reads_first_non_empty_candidate_and_omits_when_absent(self):
        store.upsert("sana-vid", [
            {"backend": "gpu1", "task": "text2vid", "workflow_json": WF, "mapping": MAPPING,
             "guide": "   "},
            {"backend": "gpu2", "task": "text2vid", "workflow_json": WF, "mapping": MAPPING,
             "guide": "Strict format:\n1. Scene\n2. Motion",
             "prompt_template": "[Scene] ...\n[Motion] ..."},
        ])
        r = self.c.get("/v1/generations/sana-vid/schema")
        self.assertEqual(r.status_code, 200, r.text)
        body = r.json()
        self.assertEqual(body["guide"], "Strict format:\n1. Scene\n2. Motion")
        self.assertEqual(body["prompt_template"], "[Scene] ...\n[Motion] ...")

        store.upsert("plain-img", [
            {"backend": "gpu1", "task": "text2img", "workflow_json": WF, "mapping": MAPPING},
            {"backend": "gpu2", "task": "text2img", "workflow_json": WF, "mapping": MAPPING},
        ])
        r_plain = self.c.get("/v1/generations/plain-img/schema")
        self.assertEqual(r_plain.status_code, 200, r_plain.text)
        plain_body = r_plain.json()
        self.assertNotIn("guide", plain_body)
        self.assertNotIn("prompt_template", plain_body)

        store.upsert("guide-only", [
            {"backend": "gpu1", "task": "text2img", "workflow_json": WF, "mapping": MAPPING,
             "guide": "Only instructions, no starter template."},
        ])
        only_body = self.c.get("/v1/generations/guide-only/schema").json()
        self.assertEqual(only_body["guide"], "Only instructions, no starter template.")
        self.assertNotIn("prompt_template", only_body)

    def test_models_catalog_flags_has_guide_only_when_set(self):
        store.upsert("guided-alias", [
            {"backend": "gpu1", "task": "text2vid", "workflow_json": WF, "mapping": MAPPING,
             "guide": "Follow the shot format."},
        ])
        store.upsert("unguided-alias", [
            {"backend": "gpu1", "task": "text2img", "workflow_json": WF, "mapping": MAPPING},
        ])
        r = self.c.get("/v1/models")
        self.assertEqual(r.status_code, 200)
        by_id = {m["id"]: m for m in r.json()["data"]}
        self.assertIs(by_id["guided-alias"].get("has_guide"), True)
        self.assertNotIn("has_guide", by_id["unguided-alias"])

        single_guided = self.c.get("/v1/models/guided-alias").json()
        self.assertIs(single_guided.get("has_guide"), True)
        single_plain = self.c.get("/v1/models/unguided-alias").json()
        self.assertNotIn("has_guide", single_plain)


class AliasGuideEditor(_Fixture):
    def setUp(self):
        super().setUp()
        p = patch.object(admin, "_gen_backends", lambda: [
            {"name": "gpu1", "type": "comfyui"},
            {"name": "gpu2", "type": "comfyui"},
            {"name": "arli1", "type": "arliai"},
        ])
        p.start()
        self.addCleanup(p.stop)

    def test_editor_writes_all_candidates_clears_blank_and_preserves_extra_keys(self):
        store.upsert("sana", [
            {"backend": "gpu1", "task": "text2vid", "workflow_json": WF, "mapping": MAPPING,
             "output_globs": ["extra_*.png"], "builder_meta": {"rev": 7}},
            {"backend": "gpu2", "task": "text2vid", "workflow_json": WF, "mapping": MAPPING,
             "output_globs": ["extra_*.png"], "builder_meta": {"rev": 7}},
        ])
        page = self.c.get("/ui/aliases?edit=sana")
        self.assertEqual(page.status_code, 200)
        self.assertIn("Anleitung (guide)", page.text)
        self.assertIn("Prompt-Vorlage (prompt_template)", page.text)

        form = {
            "alias": "sana",
            "new_alias": "sana",
            "task": "text2vid",
            "node__prompt": "1",
            "field__prompt": "text",
            "node__steps": "2",
            "field__steps": "steps",
            "output_globs": "extra_*.png",
            "guide": "Line 1\r\nLine 2",
            "prompt_template": "[Shot] wide\r\n[Subject] cat",
        }
        r = self.post("/ui/mapping/update", form)
        self.assertEqual(r.status_code, 303)
        cands = store.get("sana")
        self.assertEqual(len(cands), 2)
        for c in cands:
            self.assertEqual(c.get("guide"), "Line 1\nLine 2")
            self.assertEqual(c.get("prompt_template"), "[Shot] wide\n[Subject] cat")
            self.assertEqual(c.get("output_globs"), ["extra_*.png"])
            self.assertEqual(c.get("builder_meta"), {"rev": 7})

        parsed = _GuideHTMLParser(self.c.get("/ui/aliases?edit=sana").text)
        self.assertEqual(parsed.textareas["guide"], "Line 1\nLine 2")
        self.assertEqual(parsed.textareas["prompt_template"], "[Shot] wide\n[Subject] cat")

        r_clear = self.post("/ui/mapping/update", {**form, "guide": "", "prompt_template": "  \n "})
        self.assertEqual(r_clear.status_code, 303)
        for c in store.get("sana"):
            self.assertNotIn("guide", c)
            self.assertNotIn("prompt_template", c)
            self.assertEqual(c.get("output_globs"), ["extra_*.png"])
            self.assertEqual(c.get("builder_meta"), {"rev": 7})

    def test_editor_refuses_overlong_input_with_400_and_rerenders_as_typed(self):
        orig = [{"backend": "gpu1", "task": "text2vid", "workflow_json": WF, "mapping": MAPPING,
                 "guide": "kept guide"}]
        store.upsert("sana", json.loads(json.dumps(orig)))
        too_long = "x" * (store.GUIDE_MAX_CHARS + 1)
        r = self.post("/ui/mapping/update", {
            "alias": "sana",
            "new_alias": "sana-renamed",
            "task": "text2vid",
            "node__prompt": "1",
            "field__prompt": "text",
            "guide": too_long,
            "prompt_template": "draft template",
        })
        self.refused(r, "guide is too long")
        self.assertEqual(store.get("sana"), orig)
        self.assertIsNone(store.get("sana-renamed"))
        parsed = _GuideHTMLParser(r.text)
        self.assertEqual(parsed.textareas.get("guide"), too_long)
        self.assertEqual(parsed.textareas.get("prompt_template"), "draft template")
        self.assertEqual(parsed.inputs["new_alias"].get("value"), "sana-renamed")

    def test_cloud_editor_round_trips_and_validates_guide(self):
        c1 = arliai.default_candidate("arli1")
        c1["model"] = "Model A"
        c2 = json.loads(json.dumps(c1))
        c2["backend"] = "arli2"
        store.upsert("cloud-guided", [c1, c2])
        r = self.post("/ui/mapping/cloud-update", {
            "alias": "cloud-guided",
            "cloud_endpoint": "txt2img",
            "cloud_model": "Model A",
            "guide": "Cloud guide",
            "prompt_template": "Cloud template",
        })
        self.assertEqual(r.status_code, 303)
        for c in store.get("cloud-guided"):
            self.assertEqual(c.get("guide"), "Cloud guide")
            self.assertEqual(c.get("prompt_template"), "Cloud template")

        r_bad = self.post("/ui/mapping/cloud-update", {
            "alias": "cloud-guided",
            "cloud_endpoint": "txt2img",
            "cloud_model": "Model A",
            "guide": "Cloud guide",
            "prompt_template": "y" * (store.GUIDE_MAX_CHARS + 5),
        })
        self.refused(r_bad, "prompt_template is too long")
        self.assertEqual(store.get("cloud-guided")[0].get("prompt_template"), "Cloud template")


class AliasGuidePlayground(_Fixture):
    GUIDE = 'Write <Scene> & "Action" — no markdown **bold**.'
    TEMPLATE = "[Scene] 'hero' </script><img src=x onerror=alert(1)>\n[Motion] slow pan"

    def setUp(self):
        super().setUp()
        store.upsert("guided-vid", [
            {"backend": "gpu", "task": "text2vid", "workflow_json": WF, "mapping": MAPPING},
            {"backend": "gpu2", "task": "text2vid", "workflow_json": WF, "mapping": MAPPING,
             "guide": self.GUIDE, "prompt_template": self.TEMPLATE},
        ])
        store.upsert("plain-vid", [
            {"backend": "gpu", "task": "text2vid", "workflow_json": WF, "mapping": MAPPING},
        ])
        store.upsert("guided-tts", [
            {"backend": "gpu", "task": "tts", "workflow_json": SPEECH_WF, "mapping": SPEECH_MAP,
             "guide": self.GUIDE, "prompt_template": self.TEMPLATE},
        ])
        store.upsert("plain-tts", [
            {"backend": "gpu", "task": "tts", "workflow_json": SPEECH_WF, "mapping": SPEECH_MAP},
        ])

    @staticmethod
    def _scripts(html_text: str) -> list[str]:
        return re.findall(r"<script\b[^>]*>.*?</script>", html_text, re.S)

    def test_media_playground_renders_escaped_guide_data_button_and_no_extra_script(self):
        r_guided = self.c.get("/ui/playground?sub=media&model=guided-vid")
        r_plain = self.c.get("/ui/playground?sub=media&model=plain-vid")
        self.assertEqual(r_guided.status_code, 200)
        self.assertEqual(r_plain.status_code, 200)

        # Escaped text in pre-wrap <details> (closed by default), no raw HTML injection.
        self.assertIn("<summary>Anleitung</summary>", r_guided.text)
        self.assertIn("white-space:pre-wrap", r_guided.text)
        self.assertIn("Write &lt;Scene&gt; &amp; &quot;Action&quot;", r_guided.text)
        self.assertNotIn("<Scene>", r_guided.text)
        self.assertNotIn("<img src=x onerror=alert(1)>", r_guided.text)

        parsed = _GuideHTMLParser(r_guided.text)
        guide_details = [d for d in parsed.details_attrs if d.get("class") == "optblock"]
        self.assertTrue(guide_details)
        self.assertNotIn("open", guide_details[0])

        tpl_btns = [(a, lbl) for a, lbl in parsed.buttons if "data-prompt-template" in a]
        self.assertEqual(len(tpl_btns), 1)
        attrs, label = tpl_btns[0]
        self.assertEqual(label, "Vorlage einfügen")
        self.assertNotIn("onclick", attrs)
        self.assertEqual(attrs["data-prompt-template"], self.TEMPLATE)
        self.assertEqual(attrs["data-prompt-target"], "p__prompt")

        # Switching to an alias without a guide removes the block, and no inline <script>
        # was added for the guided state.
        self.assertNotIn("<summary>Anleitung</summary>", r_plain.text)
        self.assertNotIn('data-prompt-template="', r_plain.text)
        self.assertEqual([b for b in _GuideHTMLParser(r_plain.text).buttons
                          if "data-prompt-template" in b[0]], [])
        self.assertEqual(self._scripts(r_guided.text), self._scripts(r_plain.text))

    def test_voice_playground_renders_guide_switches_and_adds_no_extra_script(self):
        with patch.object(admin, "_generation_models", lambda: []), \
                patch.object(admin, "_llm_backends", lambda: []):
            r_guided = self.c.get("/ui/playground?sub=voice&model=guided-tts")
            r_plain = self.c.get("/ui/playground?sub=voice&model=plain-tts")
        self.assertEqual(r_guided.status_code, 200)
        self.assertEqual(r_plain.status_code, 200)

        self.assertIn("<summary>Anleitung</summary>", r_guided.text)
        self.assertIn("Write &lt;Scene&gt; &amp; &quot;Action&quot;", r_guided.text)
        parsed = _GuideHTMLParser(r_guided.text)
        self.assertEqual(parsed.inputs["model"].get("onchange"), "vpSwitch(this)")
        tpl_btns = [(a, lbl) for a, lbl in parsed.buttons if "data-prompt-template" in a]
        self.assertEqual(len(tpl_btns), 1)
        attrs, label = tpl_btns[0]
        self.assertEqual(label, "Vorlage einfügen")
        self.assertNotIn("onclick", attrs)
        self.assertEqual(attrs["data-prompt-template"], self.TEMPLATE)
        self.assertEqual(attrs["data-prompt-target"], "input")

        self.assertNotIn("<summary>Anleitung</summary>", r_plain.text)
        self.assertNotIn('data-prompt-template="', r_plain.text)
        self.assertEqual([b for b in _GuideHTMLParser(r_plain.text).buttons
                          if "data-prompt-template" in b[0]], [])
        self.assertEqual(self._scripts(r_guided.text), self._scripts(r_plain.text))

    def test_hoisted_template_click_handler_fills_target_field(self):
        if not shutil.which("node"):
            self.skipTest("node not installed")
        prog = (
            "var handler=null;"
            "var document={addEventListener:function(ev,fn){if(ev==='click')handler=fn;}};"
            + admin._TPL_JS +
            "var events=[],focused=false;"
            "var field={value:'old',focus:function(){focused=true;},"
            "dispatchEvent:function(e){events.push(e.type);}};"
            "function Event(t){this.type=t;}"
            "var form={elements:{namedItem:function(k){return k==='p__prompt'?field:null;}}};"
            "var btn={form:form,closest:function(){return this;},"
            "getAttribute:function(k){return k==='data-prompt-template'?'TPL\\nLINE2':"
            "(k==='data-prompt-target'?'p__prompt':null);}};"
            "handler({target:btn});"
            "console.log(JSON.stringify({v:field.value,f:focused,e:events}));"
        )
        p = subprocess.run(["node", "-e", prog], capture_output=True, text=True)
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertEqual(json.loads(p.stdout),
                         {"v": "TPL\nLINE2", "f": True, "e": ["input", "change"]})


if __name__ == "__main__":
    unittest.main()
