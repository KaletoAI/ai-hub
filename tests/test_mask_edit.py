"""maskedit: the hub's mask contract (white = change) turned into each target's own
convention. An inverted or wrongly scaled mask makes the model change the OPPOSITE of
what was painted, or a shifted region — silently: the job succeeds."""
import io
import unittest

from PIL import Image

import maskedit


def _png(img):
    b = io.BytesIO()
    img.save(b, "PNG")
    return b.getvalue()


def _mask8():
    m = Image.new("L", (8, 8), 0)
    for x in range(2, 4):
        for y in range(2, 4):
            m.putpixel((x, y), 255)
    return _png(m)


class ToVendor(unittest.TestCase):
    def test_white_roundtrip(self):
        out = Image.open(io.BytesIO(maskedit.to_vendor(_mask8(), "white"))).convert("L")
        self.assertEqual(out.getpixel((2, 2)), 255)
        self.assertEqual(out.getpixel((0, 0)), 0)
        self.assertEqual(out.getpixel((5, 5)), 0)

    def test_alpha_for_gpt(self):
        out = Image.open(io.BytesIO(maskedit.to_vendor(_mask8(), "alpha")))
        self.assertEqual(out.mode, "RGBA")
        self.assertEqual(out.getpixel((3, 3))[3], 0)       # change → transparent
        self.assertEqual(out.getpixel((0, 0))[3], 255)     # keep → opaque

    def test_resize_to_source(self):
        out = Image.open(io.BytesIO(maskedit.to_vendor(_mask8(), "white", size=(16, 12)))).convert("L")
        self.assertEqual(out.size, (16, 12))
        self.assertEqual(out.getpixel((5, 4)), 255)        # block scaled along (x 4..7, y 3..5)
        self.assertEqual(out.getpixel((0, 0)), 0)

    def test_alpha_input_understood(self):
        a = Image.new("RGBA", (8, 8), (0, 0, 0, 255))
        for x in range(2, 4):
            for y in range(2, 4):
                a.putpixel((x, y), (0, 0, 0, 0))
        out = Image.open(io.BytesIO(maskedit.to_vendor(_png(a), "white"))).convert("L")
        self.assertEqual(out.getpixel((2, 2)), 255)
        self.assertEqual(out.getpixel((0, 0)), 0)

    def test_garbage_raises(self):
        with self.assertRaises(maskedit.MaskError):
            maskedit.to_vendor(b"nope", "white")


class Conventions(unittest.TestCase):
    def test_convention_table(self):
        self.assertEqual(maskedit.convention("wiro", "openai/gpt-image-2"), "alpha")
        self.assertEqual(maskedit.convention("wiro", "ideogram/v4-6-advanced"), "white")
        self.assertIsNone(maskedit.convention("wiro", "openai/gpt-image-2-6-flare-custom"))
        self.assertIsNone(maskedit.convention("lulabs", "qwen-image-edit"))


def _comfy_cand(mask_entry):
    wf = {"21": {"class_type": "LoadImage", "inputs": {"image": ""}},
          "70": {"class_type": "LoadImage", "inputs": {"image": ""}},
          "71": {"class_type": "LoadImageMask", "inputs": {"image": "", "channel": "alpha"}},
          "5": {"class_type": "PrimitiveStringMultiline", "inputs": {"value": ""}}}
    mapping = {"prompt": {"node": "5", "field": "value"},
               "image": {"node": "21", "field": "image", "label": "reference image 1"},
               "mask": mask_entry}
    return {"backend": "rtx", "workflow_json": wf, "mapping": mapping}


def _wiro_cand(model):
    import wiro
    items = [{"id": "inputImage", "type": "combinefileinput"},
             {"id": "inputImageMask", "type": "combinefileinput"},
             {"id": "prompt", "type": "textarea", "required": True}]
    meta = {"name": model, "parameters": [{"title": "", "items": items}], "dynamicprice": None}
    return wiro.candidate_for("acc", model, "image", meta)


class MaskRoleSchema(unittest.TestCase):
    """The schema's `role: mask` is what the playground and API clients bind a mask to.
    A role on the wrong slot (or a guessed one) sends the mask where an image belongs."""

    def test_comfy_mask_role(self):
        import adapters
        cand = _comfy_cand({"node": "70", "field": "image", "role": "mask", "mask_for": "image"})
        _, images, _ = adapters.public_fields(cand)
        m = next(i for i in images if i["name"] == "mask")
        self.assertEqual(m["role"], "mask")
        self.assertEqual(m["mask_for"], "reference image 1")
        self.assertEqual(adapters.mask_slots(cand), {"mask": "reference image 1"})

    def test_loadimagemask_not_auto(self):
        import adapters
        cand = _comfy_cand({"node": "71", "field": "image"})
        _, images, _ = adapters.public_fields(cand)
        self.assertNotIn("role", next(i for i in images if i["name"] == "mask"))
        self.assertEqual(adapters.mask_slots(cand), {})

    def test_mask_for_missing_target_ignored(self):
        import adapters
        cand = _comfy_cand({"node": "70", "field": "image", "role": "mask", "mask_for": "nope"})
        self.assertEqual(adapters.mask_slots(cand), {})

    def test_wiro_known_mask(self):
        import adapters
        cand = _wiro_cand("openai/gpt-image-2")
        _, images, _ = adapters.public_fields(cand)
        names = {i["name"]: i for i in images}
        self.assertIn("input_image_mask", names, names)
        self.assertEqual(names["input_image_mask"].get("role"), "mask")
        self.assertEqual(names["input_image_mask"].get("mask_for"), "input_image")

    def test_wiro_unknown_mask(self):
        import adapters
        cand = _wiro_cand("openai/gpt-image-2-6-flare-custom")
        _, images, _ = adapters.public_fields(cand)
        self.assertNotIn("role", next(i for i in images if i["name"] == "input_image_mask"))
        self.assertEqual(adapters.mask_slots(cand), {})


class MaskRoleEditor(unittest.TestCase):
    """The alias editor writes the role; a Save without the role field clears it
    (a form field not posted reads as CLEARED)."""

    def _save(self, extra):
        import admin
        cands = [_comfy_cand({"node": "70", "field": "image"})]
        f = {"node__image": "21", "field__image": "image", "label__image": "reference image 1",
             "node__mask": "70", "field__mask": "image", **extra}
        admin._apply_update_form(cands, f)
        return cands[0]["mapping"]["mask"]

    def test_editor_saves_role(self):
        m = self._save({"role__mask": "mask", "maskfor__mask": "image"})
        self.assertEqual((m.get("role"), m.get("mask_for")), ("mask", "image"))

    def test_editor_clears_role(self):
        m = self._save({})
        self.assertNotIn("role", m)
        self.assertNotIn("mask_for", m)

    def test_editor_refuses_bad_target(self):
        m = self._save({"role__mask": "mask", "maskfor__mask": "mask"})
        self.assertNotIn("role", m)

    def test_editor_renders_role_select(self):
        import admin
        c = _comfy_cand({"node": "70", "field": "image", "role": "mask", "mask_for": "image"})
        html = admin._req_fields_rows("a", c["workflow_json"], c["mapping"], {})
        self.assertIn('name="role__mask"', html)
        self.assertIn('name="maskfor__mask"', html)


class MaskDispatch(unittest.TestCase):
    """main._prepare_masks: the mask reaches each backend in ITS convention and at the
    source image's size; a mask without its image, or an unreadable one, is refused
    BEFORE a job (and a paid cloud task) exists."""

    @classmethod
    def setUpClass(cls):
        import tests.test_gen_inputs as gi       # imports main inside a temp cwd
        cls.main = gi.main

    def _src(self, w, h):
        return _png(Image.new("RGB", (w, h), (90, 90, 90)))

    def test_gpt_gets_alpha(self):
        out = self.main._prepare_masks(_wiro_cand("openai/gpt-image-2"),
                                       {"input_image": self._src(8, 8), "input_image_mask": _mask8()})
        m = Image.open(io.BytesIO(out["input_image_mask"]))
        self.assertEqual(m.mode, "RGBA")
        self.assertEqual(m.getpixel((2, 2))[3], 0)
        self.assertEqual(m.getpixel((0, 0))[3], 255)

    def test_comfy_mask_resized(self):
        cand = _comfy_cand({"node": "70", "field": "image", "role": "mask", "mask_for": "image"})
        out = self.main._prepare_masks(cand, {"image": self._src(32, 24), "mask": _mask8()})
        m = Image.open(io.BytesIO(out["mask"]))
        self.assertEqual(m.size, (32, 24))
        self.assertEqual(m.convert("L").getpixel((9, 7)), 255)

    def test_label_keys_work_too(self):
        cand = _comfy_cand({"node": "70", "field": "image", "role": "mask", "mask_for": "image"})
        out = self.main._prepare_masks(cand, {"reference image 1": self._src(16, 16), "mask": _mask8()})
        self.assertEqual(Image.open(io.BytesIO(out["mask"])).size, (16, 16))

    def test_mask_without_source_400(self):
        from fastapi import HTTPException
        cand = _comfy_cand({"node": "70", "field": "image", "role": "mask", "mask_for": "image"})
        with self.assertRaises(HTTPException) as cm:
            self.main._prepare_masks(cand, {"mask": _mask8()})
        self.assertEqual(cm.exception.status_code, 400)
        self.assertIn("reference image 1", cm.exception.detail)

    def test_bad_mask_400(self):
        from fastapi import HTTPException
        with self.assertRaises(HTTPException) as cm:
            self.main._prepare_masks(_wiro_cand("openai/gpt-image-2"),
                                     {"input_image": self._src(8, 8), "input_image_mask": b"junk"})
        self.assertEqual(cm.exception.status_code, 400)

    def test_no_mask_untouched(self):
        imgs = {"input_image": self._src(8, 8)}
        self.assertIs(self.main._prepare_masks(_wiro_cand("openai/gpt-image-2"), imgs), imgs)

    def test_refused_before_job(self):
        """run_generation: the 400 comes before jobs.create — no job row, no task."""
        import asyncio
        from fastapi import HTTPException
        main = self.main
        cand = _comfy_cand({"node": "70", "field": "image", "role": "mask", "mask_for": "image"})
        orig_pick, orig_create = main._gen_pick, main.jobs.create

        async def pick(alias, force, body):
            return [({"name": "rtx", "type": "comfyui"}, cand)], False, None
        created = []
        main._gen_pick = pick
        main.jobs.create = lambda *a, **k: created.append(a) or "x"
        try:
            class R:
                headers = {}
                state = type("S", (), {})()
            with self.assertRaises(HTTPException) as cm:
                asyncio.run(main.run_generation({"model": "a", "prompt": "p"}, R(),
                                                upload_images={"mask": _mask8()}))
            self.assertEqual(cm.exception.status_code, 400)
            self.assertEqual(created, [])
        finally:
            main._gen_pick, main.jobs.create = orig_pick, orig_create


class VerifiedGptVariants(unittest.TestCase):
    """gpt-image-2-5/-2-6 flare+sunburst: alpha, verified 2026-12-18 (cactus landed in
    the transparent bottom-right floor patch). Without the entry they are offered as
    plain image slots — with a WRONG one they edit the opposite area."""

    def test_variants_alpha(self):
        import maskedit
        for v in ("2-5-flare", "2-5-sunburst", "2-6-flare", "2-6-sunburst"):
            self.assertEqual(maskedit.MASK_CONVENTIONS.get(f"wiro:openai/gpt-image-{v}"), "alpha", v)
        self.assertNotIn("wiro:openai/gpt-image-2-custom", maskedit.MASK_CONVENTIONS)


class ExifSize(unittest.TestCase):
    """A portrait phone photo is stored landscape + EXIF orientation 6. Browsers and
    ComfyUI's LoadImage show it upright; the mask must be scaled to THAT size, or it is
    squashed and the edit lands in the wrong spot."""

    def test_exif_orientation_size(self):
        import io
        import maskedit
        from PIL import Image
        im = Image.new("RGB", (40, 30), (9, 9, 9))
        ex = Image.Exif()
        ex[0x0112] = 6
        b = io.BytesIO()
        im.save(b, "JPEG", exif=ex.tobytes())
        self.assertEqual(maskedit.image_size(b.getvalue()), (30, 40))


if __name__ == "__main__":
    unittest.main()
