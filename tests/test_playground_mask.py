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
import jobs
from tests.test_playground_files import (FakeGenRequest, PNG_JOB, _GenerateHarness,  # noqa: F401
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


class EditMode(_GenerateHarness):
    """Edit mode: the model list narrowed to mask-capable models; a model switch puts
    source and mask by ROLE (a mask in a reference slot is sent as a picture); the
    price beside Generate."""

    def setUp(self):
        super().setUp()
        import store
        store.upsert("inpaint", _mask_alias())
        from tests.test_mask_edit import _wiro_cand
        self.g2 = _wiro_cand("openai/gpt-image-2")
        self.flare = _wiro_cand("openai/gpt-image-2-6-flare-custom")

    def test_edit_filter(self):
        rows = [{"id": "inpaint", "name": "inpaint", "group": "Aliases"},
                {"id": "wiro/g2", "name": "g2", "candidate": self.g2, "group": "wiro"},
                {"id": "wiro/flare", "name": "flare", "candidate": self.flare, "group": "wiro"},
                {"id": "pair", "name": "pair", "group": "Aliases"}]
        import store
        store.upsert("pair", _img_alias("image1", "image2"))
        self.assertEqual([r["id"] for r in admin._pg_edit_rows(rows)], ["inpaint", "wiro/g2"])

    def test_edit_checkbox_rendered(self):
        import store
        html = _form(store.get("inpaint")[0], vals={"model": "inpaint", "edit": "1"})
        self.assertRegex(html, r'<input type="checkbox" name="edit" value="1" checked')
        self.assertIn("f.elements.edit", html)

    def test_role_carry_local_to_cloud(self):
        src, msk = ("s.png", _png_bytes(8, 8, (1, 2, 3))), ("mask.png", _png_bytes())
        stash = {"image": src, "mask": msk, "@source": src, "@mask": msk}
        pairs = admin._pg_mask_pairs(self.g2)
        got = admin._pg_slot_sources(stash, ["input_image", "input_image_mask"], pairs)
        self.assertEqual(got, {"input_image": "@source", "input_image_mask": "@mask"})

    def test_mask_never_in_reference(self):
        msk = ("mask.png", _png_bytes())
        cand = _mask_alias()[0]
        pairs = admin._pg_mask_pairs(cand)
        got = admin._pg_slot_sources({"input_image_mask": msk, "@mask": msk},
                                     ["image", "image_2", "mask"], pairs)
        self.assertNotIn("image", got)
        self.assertNotIn("image_2", got)
        self.assertEqual(got.get("mask"), "@mask")

    def test_price_shown(self):
        rows = [{"id": "wiro/g2", "name": "g2", "candidate": self.g2, "group": "wiro",
                 "price": {"usd": 0.006}, "price_label": "from $0.006"}]
        html = _form(self.g2, vals={"model": "wiro/g2"}, aliases=rows)
        self.assertIn('<span class="pg-price">from $0.006</span>', html)
        rows[0].pop("price_label"); rows[0]["price"] = None
        html = _form(self.g2, vals={"model": "wiro/g2"}, aliases=rows)
        self.assertIn('<span class="pg-price muted">price unknown</span>', html)
        import store
        html = _form(store.get("inpaint")[0], vals={"model": "inpaint"})
        self.assertNotIn('class="pg-price', html)


class ContinueEditing(_GenerateHarness):
    """"↻ Continue editing": the result becomes the next source, and the mask is the one
    THIS result was made with (read from the job's stored inputs) — Kai 2026-12-19: going
    on with the same spot is the point of continuing. Not whatever mask happens to be
    kept: a job opened from the list would get another picture's mask. A job without a
    mask input leaves none."""

    def setUp(self):
        super().setUp()
        import store
        from tests.test_playground_files import Blob
        store.upsert("inpaint", _mask_alias())
        self.res = _png_bytes(8, 8, (40, 50, 60))
        self.jid = jobs.create("img2img", "inpaint", "comfy-a")
        jobs.complete(self.jid, [Blob(self.res, "image/png", "image")],
                      {"inputs": {"prompt": "a red hat", "params": {}}})
        admin._pg_images["default"] = {"image": ("s.png", _png_bytes()), "@source": ("s.png", _png_bytes()),
                                       "mask": ("mask.png", _png_bytes()), "@mask": ("mask.png", _png_bytes())}

    def _go(self, n=0):
        return asyncio.run(admin.pg_continue(self.jid, n, FakeGenRequest([])))

    def test_continue_keeps_the_jobs_own_mask(self):
        own = _png_bytes(8, 8, (255, 255, 255))
        jobs.set_inputs(self.jid, {"prompt": "a red hat"},
                        [("image", _png_bytes()), ("mask", own)])
        self._go()
        st = admin._pg_images["default"]
        self.assertEqual(st["mask"][1], own)          # not the kept (other) mask
        self.assertEqual(st["@mask"][1], own)
        self.assertEqual(st["image"][1], self.res)

    def test_continue_sets_source_clears_mask(self):
        r = self._go()
        st = admin._pg_images["default"]
        self.assertEqual(st["@source"][1], self.res)
        self.assertEqual(st["image"][1], self.res)
        self.assertNotIn("@mask", st)
        self.assertNotIn("mask", st)
        self.assertEqual(r.status_code, 303)
        loc = r.headers["location"]
        self.assertIn("edit=1", loc)
        self.assertIn("p__prompt=a+red+hat", loc)
        self.assertIn("model=inpaint", loc)

    def test_continue_missing_artifact(self):
        before = dict(admin._pg_images["default"])
        with self.assertRaises(admin.HTTPException) as cm:
            self._go(7)
        self.assertEqual(cm.exception.status_code, 404)
        self.assertEqual(admin._pg_images["default"], before)

    def test_continue_is_post_only(self):
        self.assertIn("/ui/playground/continue/{job_id}/{n}", admin._POST_ACTIONS)
        html, _ = admin._job_result_html(self.jid, jobs.get(self.jid))
        self.assertIn(f'formaction="/ui/playground/continue/{self.jid}/0" formmethod="post"', html)

    def test_button_only_for_images(self):
        from tests.test_playground_files import Blob
        jid = jobs.create("img2mesh", "inpaint", "comfy-a")
        jobs.complete(jid, [Blob(b"glTF-ish", "model/gltf-binary", "file", "hero.glb")], None)
        html, _ = admin._job_result_html(jid, jobs.get(jid))
        self.assertNotIn("/ui/playground/continue/", html)


class ReviewFixes(_GenerateHarness):
    """Final-review findings: each a silent wrong mask or an undone click."""

    def test_continue_catalog_model_drops_mask(self):
        from tests.test_playground_files import Blob
        from tests.test_mask_edit import _wiro_cand
        g2 = _wiro_cand("openai/gpt-image-2")
        res = _png_bytes(8, 8, (40, 50, 60))
        jid = jobs.create("img2img", "wiro/openai/gpt-image-2", "acc")
        jobs.complete(jid, [Blob(res, "image/png", "image")], {"inputs": {"prompt": "x"}})
        admin._pg_images["default"] = {"input_image": ("s.png", _png_bytes()),
                                       "input_image_mask": ("m.png", _png_bytes()),
                                       "@mask": ("m.png", _png_bytes())}
        real = admin._generation_candidate
        admin._generation_candidate = lambda m: g2 if m == "wiro/openai/gpt-image-2" else None
        self.addCleanup(lambda: setattr(admin, "_generation_candidate", real))
        asyncio.run(admin.pg_continue(jid, 0, FakeGenRequest([])))
        st = admin._pg_images["default"]
        self.assertNotIn("input_image_mask", st)
        self.assertEqual(st["input_image"][1], res)

    def test_every_card_live_skip(self):
        html = _form(_img_alias("image1")[0])
        self.assertRegex(html, r'<div class="pg-card"[^>]*data-slot="image1"[^>]*data-live-skip')

    def test_card_status_is_scriptable(self):
        html = _form(_img_alias("image1")[0])
        self.assertIn('<span class="pg-card-st"', html)


if __name__ == "__main__":
    unittest.main()
