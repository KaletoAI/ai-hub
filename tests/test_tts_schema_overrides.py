"""Per-alias overrides of the `tts` schema block (candidate key `tts`).

Why this fails SILENTLY: the zero-shot heuristic marks every TTS alias without a preset
voice but with a transcript field as `clone.required`. OmniVoice also speaks without a
reference (auto voice, attribute voice design), so clients refused to run it without a
reference voice. And its `instruct` accepts only a fixed attribute vocabulary; free text
fails in the node, which a client can only avoid if the schema lists the values.

Run: venv/bin/python -m unittest tests.test_tts_schema_overrides -v
"""
import copy
import os
import sys
import unittest

_here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _here)

import adapters  # noqa: E402

PARAMS = ("text", "language", "seed", "instruct", "reference_audio", "reference_text")
WF = {
    "1": {"class_type": "OmniVoiceTTS", "inputs": {
        "text": "Hallo", "language": "German", "seed": 42, "instruct": "",
        "reference_audio": "", "reference_text": ""}},
    "2": {"class_type": "SaveAudioAdvanced", "inputs": {
        "audio": ["1", 0], "filename_prefix": "omnivoice/ai_hub", "format": "flac"}},
}
ATTRS = {"gender": ["male", "female"], "pitch": ["low pitch", "high pitch"], "style": ["whisper"]}


def _cand(tts=None):
    c = {"backend": "gpu", "task": "tts", "workflow_json": copy.deepcopy(WF),
         "mapping": {p: {"node": "1", "field": p, "label": p} for p in PARAMS},
         "output_node": "2", "output_ext": "flac"}
    if tts is not None:
        c["tts"] = tts
    return c


def _block(cand):
    params, _, files = adapters.public_fields(cand, alias="OmniVoice")
    return adapters.tts_schema("OmniVoice", cand, params, files, is_local=True)


class TtsSchemaOverrides(unittest.TestCase):
    def test_heuristic_unchanged_without_key(self):
        b = _block(_cand())
        self.assertTrue(b["clone"]["supported"])
        self.assertTrue(b["clone"]["required"])
        self.assertNotIn("instruct_attributes", b)
        self.assertNotIn("attributes", b["controls"]["style"])

    def test_clone_required_override(self):
        self.assertFalse(_block(_cand({"clone_required": False}))["clone"]["required"])
        self.assertTrue(_block(_cand({"clone_required": True}))["clone"]["required"])

    def test_wrong_types_ignored(self):
        b = _block(_cand({"clone_required": "no", "instruct_attributes": {"gender": "male"}}))
        self.assertTrue(b["clone"]["required"])
        self.assertNotIn("instruct_attributes", b)
        b = _block(_cand("not-a-dict"))
        self.assertTrue(b["clone"]["required"])

    def test_instruct_attributes_top_level_and_style_control(self):
        b = _block(_cand({"instruct_attributes": ATTRS}))
        self.assertEqual(b["instruct_attributes"], ATTRS)
        self.assertEqual(b["controls"]["style"], {"param": "instruct", "attributes": ATTRS})


if __name__ == "__main__":
    unittest.main()
