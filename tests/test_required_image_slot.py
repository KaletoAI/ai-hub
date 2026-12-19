"""An image slot set to `required` (no 8×8 fallback) that the request leaves empty is
refused with a 400 — when the workflow has no file of its own in that loader.

Why this fails SILENTLY: an inpaint sent without its mask (the phone's editor could not
open a HEIC photo, 2026-12-19) was accepted as a job, queued, and failed later on the
GPU box with "node 70 LoadImage: [Errno 21] Is a directory: '.../ComfyUI/input'" — the
loader's baked-in value was empty, so ComfyUI opened its input DIRECTORY. The schema
already advertises `images[].required`; now run_generation keeps that promise before
any job row exists, with a message that says what to do (paint a mask).
"""
import os
import sys
import tempfile
import unittest

_here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_prev = os.getcwd()
_tmp = tempfile.TemporaryDirectory()
with open(os.path.join(_tmp.name, "config.yaml"), "w") as _f:
    _f.write('api_key: ""\nbackends: []\n')
os.chdir(_tmp.name)
sys.path.insert(0, _here)
try:
    import main
finally:
    os.chdir(_prev)
    _tmp.cleanup()
    del _tmp

WF = {"10": {"class_type": "LoadImage", "inputs": {"image": ""}},
      "70": {"class_type": "LoadImage", "inputs": {"image": ""}},
      "80": {"class_type": "LoadImage", "inputs": {"image": "baked.png"}},
      "3": {"class_type": "KSampler", "inputs": {"steps": 8}}}
MAP = {"image": {"node": "10", "field": "image", "on_empty": "required"},
       "mask": {"node": "70", "field": "image", "on_empty": "required", "role": "mask"},
       "style": {"node": "80", "field": "image", "on_empty": "required"},
       "steps": {"node": "3", "field": "steps"}}


def cand(mapping=MAP):
    return {"backend": "gpu", "workflow_json": WF, "mapping": mapping}


class RequiredImage(unittest.TestCase):
    def test_missing_mask_is_refused_with_a_hint(self):
        why = main._missing_required_image(cand(), {"image": b"png"})
        self.assertIn("images.mask", why)
        self.assertIn("paint", why)

    def test_missing_source_is_refused(self):
        why = main._missing_required_image(cand(), {"mask": b"png"})
        self.assertIn("images.image", why)

    def test_all_given_passes(self):
        self.assertIsNone(main._missing_required_image(cand(), {"image": b"a", "mask": b"b"}))

    def test_baked_file_in_the_workflow_satisfies(self):
        # "style" stays empty in every case above: its loader names its own file
        self.assertIsNone(main._missing_required_image(cand(), {"image": b"a", "mask": b"b"}))

    def test_placeholder_slot_is_never_refused(self):
        m = {**MAP, "mask": {**MAP["mask"], "on_empty": "placeholder"}}
        self.assertIsNone(main._missing_required_image(cand(m), {"image": b"a"}))

    def test_label_is_the_public_name(self):
        m = {**MAP, "mask": {**MAP["mask"], "label": "input_mask"}}
        self.assertIn("images.input_mask", main._missing_required_image(cand(m), {"image": b"a"}))

    def test_cloud_alias_is_not_judged(self):
        self.assertIsNone(main._missing_required_image(
            {"backend": "x", "cloud": "venice", "model": "m"}, {}))


if __name__ == "__main__":
    unittest.main()
