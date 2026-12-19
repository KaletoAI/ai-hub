"""Which fields the phone view shows (mobile.fields) and its format buttons
(mobile.format_sizes). A model-bound field shown on the phone (steps, LoRA) is what
Kai asked to drop; a size field picked up wrongly sends a format no one chose, and a
mask slot listed as a plain slot would let the phone upload over the painted mask.
"""
import unittest

import mobile

WF = {"1": {"class_type": "LoadImage", "inputs": {"image": "x.png"}},
      "2": {"class_type": "LoadImage", "inputs": {"image": "m.png"}},
      "3": {"class_type": "LoadImage", "inputs": {"image": "r.png"}},
      "5": {"class_type": "P", "inputs": {"text": "", "neg": "", "seed": 1, "steps": 8, "cfg": 1.0,
                                           "lora": "None", "w": 1024, "h": 1024, "magic": False}}}
COMFY = {"backend": "b", "workflow_json": WF, "mapping": {
    "prompt": {"node": "5", "field": "text"},
    "negative_prompt": {"node": "5", "field": "neg"},
    "seed": {"node": "5", "field": "seed"},
    "steps": {"node": "5", "field": "steps"},
    "cfg": {"node": "5", "field": "cfg"},
    "lora_01": {"node": "5", "field": "lora"},
    "width": {"node": "5", "field": "w"},
    "height": {"node": "5", "field": "h"},
    "use_magic_prompt": {"node": "5", "field": "magic"},
    "image": {"node": "1", "field": "image"},
    "image_2": {"node": "3", "field": "image"},
    "mask": {"node": "2", "field": "image", "role": "mask", "mask_for": "image"}}}


class FormatSizes(unittest.TestCase):
    def test_same_area_multiples_of_16(self):
        got = mobile.format_sizes(1024, 1024)
        self.assertEqual(got[0], ("Original", 1024, 1024))
        self.assertIn(("1:1", 1024, 1024), got)
        self.assertIn(("16:9", 1360, 768), got)
        for _, w, h in got:
            self.assertEqual((w % 16, h % 16), (0, 0))
            self.assertLess(abs(w * h / 1024 ** 2 - 1), 0.03)


class Fields(unittest.TestCase):
    def test_comfy_inpaint_alias(self):
        f = mobile.fields(COMFY)
        self.assertEqual(f["prompt"], "prompt")
        self.assertEqual(f["negative"], "negative_prompt")
        self.assertEqual(f["seed"], "seed")
        self.assertEqual(f["magic"], "use_magic_prompt")
        self.assertEqual(f["size"], {"kind": "wh", "w": "width", "h": "height", "dw": 1024, "dh": 1024})
        self.assertEqual(f["slots"], ["image", "image_2"])
        self.assertEqual(f["pairs"], {"mask": "image"})
        shown = set(mobile.visible_params(COMFY))
        self.assertFalse(shown & {"steps", "cfg", "lora_01"})

    def test_cloud_choice_format(self):
        pf = [{"name": "prompt", "type": "string"},
              {"name": "aspect_ratio", "type": "string", "choices": ["1:1", "16:9"], "default": "1:1"}]
        with unittest.mock.patch("adapters.cloud_kind", lambda c: "wiro"), \
             unittest.mock.patch("adapters.public_fields", lambda c: (pf, [], [])), \
             unittest.mock.patch("adapters.mask_slots", lambda c: {}):
            f = mobile.fields({"backend": "w", "model": "x"})
        self.assertEqual(f["size"], {"kind": "choice", "name": "aspect_ratio",
                                     "choices": ["1:1", "16:9"], "default": "1:1"})

    def test_width_height_beat_choice(self):
        pf = [{"name": "width", "type": "int", "default": 1024}, {"name": "height", "type": "int", "default": 768},
              {"name": "size", "type": "string", "choices": ["a", "b"]}]
        with unittest.mock.patch("adapters.cloud_kind", lambda c: "wiro"), \
             unittest.mock.patch("adapters.public_fields", lambda c: (pf, [], [])), \
             unittest.mock.patch("adapters.mask_slots", lambda c: {}):
            f = mobile.fields({"backend": "w", "model": "x"})
        self.assertEqual(f["size"]["kind"], "wh")
        self.assertEqual((f["size"]["dw"], f["size"]["dh"]), (1024, 768))

    def test_no_size_fields(self):
        cand = {"backend": "b", "workflow_json": WF, "mapping": {"prompt": {"node": "5", "field": "text"}}}
        self.assertIsNone(mobile.fields(cand)["size"])


import unittest.mock  # noqa: E402

if __name__ == "__main__":
    unittest.main()
