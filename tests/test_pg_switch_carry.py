"""Switching models in the Media Playground must not drag the old model's settings along.

pgSwitch sends every non-empty field to the next page, and a p__ value in the URL beats
the new alias's default. The fields are prefilled with the OLD alias's defaults, so an
untouched "steps 8" from a Turbo alias silently became the steps of the next model,
a Flux LoRA landed in a Qwen workflow, and use_magic_prompt=false switched Ideogram's
magic prompt off. The switch now names the model it came FROM; the page keeps only
values the user changed away from that model's default, and never keeps model-bound
fields (steps, cfg, LoRAs, magic prompt, ...). Without 'from' (Send to Playground,
the post-Generate redirect) every p__ value still lands as before.
"""
import unittest
from unittest.mock import patch

from tests.test_picker_model_types import run_picker_js
from tests.test_ui_form_validation import _Fixture
import admin


def _cand(defaults: dict) -> dict:
    wf, mapping = {}, {}
    for i, (p, v) in enumerate(defaults.items()):
        wf[str(i)] = {"class_type": "X", "inputs": {"f": v}}
        mapping[p] = {"node": str(i), "field": "f"}
    return {"backend": "gpu", "task": "text2img", "workflow_json": wf, "mapping": mapping}


class CarryRule(unittest.TestCase):
    def test_model_bound_fields_never_carry(self):
        for p in ("steps", "cfg", "guidance", "lora_01", "strength_02", "use_magic_prompt",
                  "edit_megapixels", "megapixels", "value_92", "image1_tokens", "sampler_name",
                  "scheduler", "denoise", "d3v3_steps", "num_step", "max_steps"):
            self.assertFalse(admin._pg_carries(p, "7", None), p)

    def test_untouched_default_does_not_carry(self):
        self.assertFalse(admin._pg_carries("width", "1024", 1024))
        self.assertFalse(admin._pg_carries("flag", "true", True))
        self.assertFalse(admin._pg_carries("prompt", "a cat", "a cat"))

    def test_changed_content_carries(self):
        self.assertTrue(admin._pg_carries("prompt", "a dog", "a cat"))
        self.assertTrue(admin._pg_carries("width", "768", 1024))
        self.assertTrue(admin._pg_carries("seed", "42", None))
        self.assertTrue(admin._pg_carries("negative_prompt", "blurry", ""))


class SwitchPage(unittest.TestCase):
    def setUp(self):
        self.cands = {
            "turbo": _cand({"prompt": "", "steps": 8, "width": 1024, "lora_01": "flux.safetensors"}),
            "full": _cand({"prompt": "", "steps": 30, "width": 1328, "lora_01": "None"}),
        }
        p = patch.object(admin, "_media_candidate",
                         lambda model, models=None: self.cands.get(model))
        p.start(); self.addCleanup(p.stop)

    def vals(self, qp):
        return admin._pg_switch_vals(qp, self.cands.get(qp.get("model")), list(self.cands["full"]["mapping"]))

    def test_switch_drops_old_defaults_and_model_bound_fields(self):
        v = self.vals({"model": "full", "from": "turbo", "p__prompt": "a fox",
                       "p__steps": "8", "p__width": "1024", "p__lora_01": "flux.safetensors"})
        self.assertEqual(v, {"prompt": "a fox", "steps": "30", "width": "1328", "lora_01": "None"})

    def test_switch_keeps_a_changed_size(self):
        v = self.vals({"model": "full", "from": "turbo", "p__width": "768", "p__steps": "12"})
        self.assertEqual(v["width"], "768")
        self.assertEqual(v["steps"], "30")

    def test_without_from_every_value_lands(self):
        v = self.vals({"model": "full", "p__steps": "8", "p__lora_01": "x.safetensors"})
        self.assertEqual(v["steps"], "8")
        self.assertEqual(v["lora_01"], "x.safetensors")

    def test_same_model_keeps_values(self):
        v = self.vals({"model": "full", "from": "full", "p__steps": "12"})
        self.assertEqual(v["steps"], "12")


class SwitchJs(_Fixture):
    def test_pgswitch_sends_the_model_it_came_from(self):
        markup = admin._playground_form([{"id": "turbo"}, {"id": "full"}], {"model": "turbo", "type": "media"}, None)
        self.assertRegex(markup, r'<select name="model" data-from="turbo"')
        url = run_picker_js(self, markup, "function pgSwitch", """
var location={href:''},form={elements:{type:{value:'media'},model:{value:'full',
 getAttribute:function(n){return n==='data-from'?'turbo':null;}}},
 querySelectorAll:function(){return [{name:'p__prompt',value:'a cat'}];}};
""", "pgSwitch({form:form,name:'model',value:'full'});console.log(JSON.stringify(location.href));")
        self.assertEqual(url, "/ui/playground?sub=media&type=media&model=full&from=turbo&p__prompt=a%20cat")


if __name__ == "__main__":
    unittest.main()
