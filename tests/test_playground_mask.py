"""Media Playground: image cards, the mask brush, the edit mode and "continue editing".

Every failure here is SILENT in the HTML: a card that does not say which slot it is
sends a picture into the wrong field; a mask the live tick replaces is lost while
painting; a mask that slides into a reference slot is sent as a reference image; a
"continue" that keeps the old source edits the old picture again.

    venv/bin/python -m unittest tests.test_playground_mask -v
"""
import asyncio
import re
import unittest

import admin
from tests.test_playground_files import (FakeGenRequest, PNG_JOB, _GenerateHarness,
                                         _img_alias)


def _form(cand, kept=None, vals=None, aliases=None):
    vals = vals or {"model": "pair"}
    return admin._playground_form(aliases or [{"id": vals["model"], "name": vals["model"],
                                               "group": "Aliases"}],
                                  vals, cand, kept=kept)


class ImageCards(_GenerateHarness):
    def test_card_per_image_slot(self):
        html = _form(_img_alias("image1", "image2")[0])
        cards = re.findall(r'<div class="pg-card"[^>]*data-slot="([^"]+)"', html)
        self.assertEqual(cards, ["image1", "image2"])
        self.assertIn('<h3 class="pg-card-t">image1</h3>', html)
        self.assertIn('data-k="img-image2"', html)

    def test_kept_shows_preview(self):
        html = _form(_img_alias("image1")[0], kept={"image1": ("a.png", PNG_JOB)})
        card = html[html.index('data-slot="image1"'):]
        self.assertRegex(card, r'<img class="pg-card-prev" src="/ui/playground/kept/image1\?v=')

    def test_empty_card_has_hidden_preview(self):
        html = _form(_img_alias("image1")[0])
        self.assertIn('<img class="pg-card-prev" hidden', html)

    def test_remove_posts_clear(self):
        html = _form(_img_alias("image1")[0], kept={"image1": ("a.png", PNG_JOB)})
        self.assertIn('<input type="hidden" name="clear__image1" value="on" disabled>', html)
        self.assertNotIn('type="checkbox" name="clear__image1"', html)
        self.assertIn("data-pg-remove", html)

    def test_card_js_included_once(self):
        html = _form(_img_alias("image1", "image2")[0])
        self.assertEqual(html.count("window.gwPgCard=1"), 1)

    def test_controls_full_width(self):
        css = admin._page("x", "", "playground")
        rule = re.search(r"\.field>\.control\{[^}]*\}", css).group(0)
        self.assertNotIn("max-width:480px", rule)


def _mask_alias():
    wf = {"1": {"class_type": "LoadImage", "inputs": {"image": "x.png"}},
          "2": {"class_type": "LoadImage", "inputs": {"image": "x.png"}},
          "3": {"class_type": "LoadImage", "inputs": {"image": "x.png"}}}
    return [{"backend": "comfy-a", "task": "img2img", "workflow_json": wf,
             "mapping": {"image": {"node": "1", "field": "image", "label": "reference image 1"},
                         "image_2": {"node": "3", "field": "image", "label": "reference image 2"},
                         "mask": {"node": "2", "field": "image", "label": "mask",
                                  "role": "mask", "mask_for": "image"}}}]


def _png_bytes(w=4, h=4, color=(255, 255, 255)):
    import io
    from PIL import Image
    b = io.BytesIO()
    Image.new("RGB", (w, h), color).save(b, "PNG")
    return b.getvalue()


class MaskBrush(_GenerateHarness):
    def setUp(self):
        super().setUp()
        import store
        store.upsert("inpaint", _mask_alias())
        store.upsert("pair", _img_alias("image1", "image2"))

    def _html(self, model, kept=None):
        import store
        return _form(store.get(model)[0], kept=kept, vals={"model": model})

    def test_mask_button_only_for_mask_alias(self):
        html = self._html("inpaint")
        src = html[html.index('data-slot="image"'):html.index('data-slot="image_2"')]
        self.assertIn("data-pg-mask>✏ Mask</button>", src)
        self.assertIn('name="maskdata__mask"', src)
        self.assertIn('data-mask-slot="mask"', src)
        self.assertNotIn("data-pg-mask>", self._html("pair"))

    def test_mask_slot_has_no_card_of_its_own(self):
        self.assertNotIn('data-slot="mask"', self._html("inpaint"))

    def test_card_live_skip(self):
        html = self._html("inpaint")
        self.assertRegex(html, r'<div class="pg-card"[^>]*data-slot="image"[^>]*data-live-skip')

    def test_kept_mask_shown(self):
        html = self._html("inpaint", kept={"image": ("a.png", _png_bytes()),
                                           "mask": ("mask.png", _png_bytes())})
        self.assertIn('data-mask-src="/ui/playground/kept/mask?v=', html)
        self.assertIn("✓ mask", html)

    def test_maskdata_stashed(self):
        import base64
        m = _png_bytes()
        self._post([("model", "inpaint"), ("img__image", _png_bytes(8, 8, (9, 9, 9)), "s.png"),
                    ("maskdata__mask", "data:image/png;base64," + base64.b64encode(m).decode())])
        self.assertEqual(base64.b64decode(self.sent["images"]["mask"]), m)
        self.assertEqual(admin._pg_images["default"]["@mask"][1], m)
        self.assertNotIn("@mask", self.sent["images"])
        self.assertNotIn("@source", self.sent["images"])

    def test_maskdata_garbage_refused(self):
        r = self._post([("model", "inpaint"), ("img__image", _png_bytes(), "s.png"),
                        ("maskdata__mask", "data:image/png;base64,!!!!")])
        self.assertEqual(self.sent, {})                        # no API call
        self.assertIn("mask", r.body.decode())
        self.assertIn("Error 400", r.body.decode())

    def test_mask_js_included_once(self):
        self.assertEqual(self._html("inpaint").count("window.gwPgMask=1"), 1)

    def test_remove_on_source_also_clears_mask(self):
        html = self._html("inpaint", kept={"image": ("a.png", _png_bytes()),
                                           "mask": ("mask.png", _png_bytes())})
        src = html[html.index('data-slot="image"'):html.index('data-slot="image_2"')]
        self.assertIn('name="clear__mask"', src)


if __name__ == "__main__":
    unittest.main()
