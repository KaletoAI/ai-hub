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


if __name__ == "__main__":
    unittest.main()
