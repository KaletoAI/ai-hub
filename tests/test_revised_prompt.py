"""The OpenAI image shims and a magic-prompt alias.

Silent failures pinned here:
- `revised_prompt`: the prompt a magic-prompt node really used is a text/plain side
  result, kept out of `data[]` (clients decode every entry as media). Without the
  field an OpenAI client never sees which prompt drew its picture.
- `/v1/images/edits` sends every field as a STRING: "false" set into a BOOLEAN widget
  is truthy for ComfyUI, so `use_magic_prompt=false` switched the magic prompt ON.
- `/v1/images/edits` put the `mask` file into the NEXT positional slot — on an inpaint
  alias with reference slots that is a reference image, and the job "succeeds". OpenAI
  masks are alpha (transparent = edit); the hub contract is white = change.

Run: venv/bin/python -m unittest tests.test_revised_prompt -v
"""
import io
import os
import sys
import tempfile
import unittest
from unittest import mock

_here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_prev = os.getcwd()
_tmp = tempfile.TemporaryDirectory()
with open(os.path.join(_tmp.name, "config.yaml"), "w") as _f:
    _f.write('api_key: ""\nbackends: []\n')
os.chdir(_tmp.name)
sys.path.insert(0, _here)
try:
    from fastapi import HTTPException
    import main
    import adapters
    import maskedit
    import openai_image_bridge as oib
finally:
    os.chdir(_prev)
    _tmp.cleanup()
    del _tmp

from PIL import Image


def _png(mode="RGB", size=(8, 8), color=(0, 0, 0)):
    b = io.BytesIO()
    Image.new(mode, size, color).save(b, "PNG")
    return b.getvalue()


class RevisedPrompt(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.files = {}

    def _file(self, n, data):
        p = os.path.join(self.tmp.name, f"{n}")
        with open(p, "wb") as fh:
            fh.write(data)
        self.files[n] = p

    def _resp(self, results, fmt="url"):
        with mock.patch.object(oib.jobs, "result_path",
                               lambda jid, n: (self.files[n], "x") if n in self.files else None):
            return oib.images_response({"job_id": "j", "results": results}, fmt)

    def test_revised_prompt_in_every_image(self):
        self._file(0, b"\x89PNG")
        self._file(1, b"\x89PNG")
        self._file(2, "a red fox, cinematic light \u2014 gro\u00dfe Augen\n".encode())
        data = self._resp([{"n": 0, "mime": "image/png", "url": "u0"},
                           {"n": 1, "mime": "image/png", "url": "u1"},
                           {"n": 2, "mime": "text/plain", "url": "u2"}])["data"]
        self.assertEqual(len(data), 2)
        for d in data:
            self.assertEqual(d["revised_prompt"], "a red fox, cinematic light \u2014 gro\u00dfe Augen")

    def test_b64_mode_too(self):
        self._file(0, b"\x89PNG")
        self._file(1, b"the prompt")
        data = self._resp([{"n": 1, "mime": "text/plain", "url": "u1"},
                           {"n": 0, "mime": "image/png", "url": "u0"}], "b64_json")["data"]
        self.assertEqual(data[0]["revised_prompt"], "the prompt")
        self.assertIn("b64_json", data[0])

    def test_no_text_result_no_field(self):
        self._file(0, b"\x89PNG")
        data = self._resp([{"n": 0, "mime": "image/png", "url": "u0"}])["data"]
        self.assertNotIn("revised_prompt", data[0])

    def test_json_is_not_a_prompt(self):
        self._file(0, b"\x89PNG")
        self._file(1, b'{"a": 1}')
        data = self._resp([{"n": 0, "mime": "image/png", "url": "u0"},
                           {"n": 1, "mime": "application/json", "url": "u1"}])["data"]
        self.assertNotIn("revised_prompt", data[0])


class FormBool(unittest.TestCase):
    def test_string_false_into_bool_widget(self):
        wf = {"1": {"class_type": "ComfySwitchNode", "inputs": {"switch": True}}}
        adapters._apply_mapping(wf, {"use_magic_prompt": {"node": "1", "field": "switch"}},
                                {"use_magic_prompt": "false"})
        self.assertIs(wf["1"]["inputs"]["switch"], False)

    def test_string_true_and_real_bool(self):
        wf = {"1": {"inputs": {"switch": False}}, "2": {"inputs": {"switch": True}}}
        adapters._apply_mapping(wf, {"a": {"node": "1", "field": "switch"},
                                     "b": {"node": "2", "field": "switch"}},
                                {"a": "true", "b": False})
        self.assertIs(wf["1"]["inputs"]["switch"], True)
        self.assertIs(wf["2"]["inputs"]["switch"], False)

    def test_string_into_string_widget_untouched(self):
        wf = {"1": {"inputs": {"text": "x"}}}
        adapters._apply_mapping(wf, {"p": {"node": "1", "field": "text"}}, {"p": "false"})
        self.assertEqual(wf["1"]["inputs"]["text"], "false")


class OpenAIMask(unittest.TestCase):
    def test_alpha_hole_becomes_white(self):
        im = Image.new("RGBA", (8, 8), (255, 255, 255, 255))      # white wall, opaque
        for x in range(4):
            for y in range(4):
                im.putpixel((x, y), (0, 0, 0, 0))                  # the hole = edit
        b = io.BytesIO()
        im.save(b, "PNG")
        out = Image.open(io.BytesIO(maskedit.from_openai(b.getvalue()))).convert("L")
        self.assertEqual(out.getpixel((1, 1)), 255)
        self.assertEqual(out.getpixel((6, 6)), 0)

    def test_opaque_black_white_read_by_luminance(self):
        im = Image.new("RGB", (8, 8), (0, 0, 0))
        im.putpixel((7, 7), (255, 255, 255))
        b = io.BytesIO()
        im.save(b, "PNG")
        out = Image.open(io.BytesIO(maskedit.from_openai(b.getvalue()))).convert("L")
        self.assertEqual(out.getpixel((7, 7)), 255)
        self.assertEqual(out.getpixel((0, 0)), 0)


WF = {"1": {"class_type": "LoadImage", "inputs": {"image": ""}},
      "2": {"class_type": "LoadImage", "inputs": {"image": ""}},
      "3": {"class_type": "LoadImage", "inputs": {"image": ""}},
      "5": {"class_type": "PrimitiveStringMultiline", "inputs": {"value": ""}}}
INPAINT = {"backend": "b", "workflow_json": WF, "mapping": {
    "prompt": {"node": "5", "field": "value"},
    "image": {"node": "1", "field": "image", "label": "reference image 1"},
    "image_2": {"node": "3", "field": "image", "label": "reference image 2"},
    "mask": {"node": "2", "field": "image", "label": "mask", "role": "mask", "mask_for": "image"}}}


class EditsMaskSlot(unittest.TestCase):
    def setUp(self):
        names = ("_gen_routes", "run_generation", "api_key", "users", "_users_by_key")
        self._saved = {n: getattr(main, n) for n in names}
        self.addCleanup(lambda: [setattr(main, n, v) for n, v in self._saved.items()])
        main.api_key, main.users, main._users_by_key = "", [], {}
        self.handed = None
        main._gen_routes = lambda alias, gated=None: ([({"name": "b"}, INPAINT)], [({"name": "b"}, INPAINT)])

        async def run(body, request, upload_images=None, upload_files=None):
            self.handed = upload_images
            raise HTTPException(418, "stop")
        main.run_generation = run

    def _post(self, files):
        from fastapi.testclient import TestClient
        return TestClient(main.app).post("/v1/images/edits", data={"model": "a", "prompt": "p"},
                                         files=files)

    def test_mask_goes_to_mask_slot_as_white(self):
        src = _png(color=(10, 20, 30))
        hole = Image.new("RGBA", (8, 8), (9, 9, 9, 255))
        hole.putpixel((0, 0), (0, 0, 0, 0))
        b = io.BytesIO()
        hole.save(b, "PNG")
        r = self._post([("image", ("i.png", src, "image/png")), ("mask", ("m.png", b.getvalue(), "image/png"))])
        self.assertEqual(r.status_code, 418)
        self.assertEqual(sorted(self.handed), ["image", "mask"])
        self.assertEqual(self.handed["image"], src)
        m = Image.open(io.BytesIO(self.handed["mask"])).convert("L")
        self.assertEqual((m.getpixel((0, 0)), m.getpixel((5, 5))), (255, 0))

    def test_second_image_still_a_reference(self):
        a, c = _png(color=(1, 1, 1)), _png(color=(2, 2, 2))
        r = self._post([("image", ("a.png", a, "image/png")), ("image", ("c.png", c, "image/png"))])
        self.assertEqual(r.status_code, 418)
        self.assertEqual(self.handed, {"image": a, "image_2": c})


if __name__ == "__main__":
    unittest.main()
