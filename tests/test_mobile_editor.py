"""The phone's full-screen mask editor: it lives OUTSIDE <main> (the live tick of a
running job morphs <main> and would wipe an open editor), its script is ES5, and the
mask it hands to generate() is the desktop contract — black/white PNG, white where
the user painted (alpha >= 128), so a half-transparent stroke edge is not lost or
inverted.
"""
import re
import unittest

import mobile
import store
from tests.test_mobile_fields import COMFY
from tests.test_picker_model_types import run_picker_js
from tests.test_ui_form_validation import _Fixture


class Editor(_Fixture):
    def test_overlay_after_main(self):
        store.upsert("Inp", [{**COMFY, "backend": "gpu", "task": "img2img"}])
        t = self.c.get("/ui/m?model=Inp").text
        self.assertGreater(t.find('id="m-editor"'), t.find("</main>"))
        self.assertIn("gwMEditor", t)

    def test_no_giant_scaled_layer(self):
        """A phone showed the editor BLACK: the photo was laid out at its full 2048 px
        and shrunk with transform:scale(), one composited layer of >6000 device px at
        DPR 3 — past what mobile Safari can back, so it paints nothing. The editor sizes
        the picture to what is on screen instead (the canvas keeps its full pixels)."""
        self.assertNotIn("scale(", mobile.EDITOR_JS)
        self.assertNotIn("transform", mobile.EDITOR_CSS)

    def test_es5(self):
        self.assertIsNone(re.search(r"=>|\blet |\bconst |`", mobile.EDITOR_JS))

    def test_mask_to_bw(self):
        page = "<script>" + mobile.EDITOR_JS.split("<script>", 1)[1]
        out = run_picker_js(self, page, "function mMaskToBW", "",
                            "var a=new Uint8ClampedArray([255,0,0,200, 255,0,0,100, 0,0,0,0]);"
                            "console.log(JSON.stringify(Array.prototype.slice.call(mMaskToBW(a))));")
        self.assertEqual(out, [255, 255, 255, 255, 0, 0, 0, 255, 0, 0, 0, 255])


if __name__ == "__main__":
    unittest.main()
