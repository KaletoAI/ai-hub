"""The phone Create page (/ui/m): only the fields Kai wants on a phone, posting to
the desktop's own generate with ret=m, every kept upload visible and removable
(desktop and phone share one stash — an invisible kept picture would ride along
unseen), and the result readable below with Continue editing back to the phone.
"""
import re
import unittest

import admin
import jobs
import mobile
import store
from tests.test_mobile_fields import COMFY
from tests.test_ui_form_validation import _Fixture

PNG = (b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01\x08\x02\x00\x00\x00"
       b"\x90wS\xde\x00\x00\x00\x0cIDATx\x9cc\xf8\x0f\x00\x00\x01\x01\x00\x05\x18\xd8N\x00"
       b"\x00\x00\x00IEND\xaeB\x60\x82")


def init_jobs(case):
    """A throw-away job store for one test, the module state restored after it."""
    saved = (jobs._DB_PATH, jobs._BLOB_DIR, jobs._DEFAULT_TTL, jobs._active)
    case.addCleanup(lambda: setattr(jobs, "_active", saved[3]) or
                    [setattr(jobs, k, v) for k, v in zip(("_DB_PATH", "_BLOB_DIR", "_DEFAULT_TTL"), saved)])
    jobs.init(case.tmp.name + "/jobs.db", case.tmp.name + "/jobs", 86400)


class Create(_Fixture):
    def setUp(self):
        super().setUp()
        store.upsert("Inp", [{**COMFY, "backend": "gpu", "task": "img2img"}])
        self.addCleanup(admin._pg_images.clear)

    def page(self, q="model=Inp"):
        r = self.c.get("/ui/m?" + q)
        self.assertEqual(r.status_code, 200)
        return r.text

    def test_only_phone_fields(self):
        t = self.page()
        for name in ("p__prompt", "p__negative_prompt", "p__seed", "p__use_magic_prompt",
                     "img__image", "img__image_2", "maskdata__mask"):
            self.assertIn(f'name="{name}"', t)
        for name in ("p__steps", "p__cfg", "p__lora_01", 'name="backend"', "img__mask"):
            self.assertNotIn(name, t)
        self.assertIn('data-paint="mask"', t)
        self.assertRegex(t, r'<form method="post" action="/ui/playground/generate"[^>]*data-live-skip')
        self.assertIn('name="ret" value="m"', t)

    def test_kept_upload_is_shown_and_removable(self):
        admin._pg_images["default"] = {"image_2": ("ref.png", PNG)}
        t = self.page()
        card = re.search(r'<div class="m-card" data-slot="image_2".*?</div>\s*<input type="hidden" name="clear__image_2"', t, re.S)
        self.assertIsNotNone(card)
        self.assertIn("/ui/playground/kept/image_2?v=", card.group(0))

    def test_result_below_with_continue(self):
        class B:
            def __init__(s, d, m, k, n=None): s.data, s.mime, s.kind, s.name = d, m, k, n
        init_jobs(self)
        jid = jobs.create("img2img", "Inp", "gpu")
        jobs.complete(jid, [B(PNG, "image/png", "image"), B(b"a red fox", "text/plain", "file", "prompt.txt")], None)
        t = self.page(f"model=Inp&job={jid}")
        self.assertIn(f'/ui/playground/result/{jid}/', t)
        self.assertIn("txtres-body", t)
        self.assertIn("a red fox", t)
        self.assertRegex(t, rf'action="/ui/playground/continue/{jid}/\d+">\s*<input type="hidden" name="ret" value="m">')
        running = jobs.create("img2img", "Inp", "gpu")
        self.assertIn('data-live="2"', self.page(f"model=Inp&job={running}"))

    def test_empty_reference_slots_fold_away(self):
        """Nine empty reference cards buried the prompt on a phone (Qwen2.1-UC Inpaint):
        only the photo, filled slots and ONE empty reference card show; the rest
        open one by one with "+ Add reference image". Cards carry the mapping label."""
        cand = {**COMFY, "backend": "gpu", "task": "img2img"}
        wf = dict(cand["workflow_json"]); mp = dict(cand["mapping"])
        for i in range(3, 7):
            wf[f"r{i}"] = {"class_type": "LoadImage", "inputs": {"image": "x.png"}}
            mp[f"image_{i}"] = {"node": f"r{i}", "field": "image", "label": f"reference image {i}"}
        mp["image_2"] = {**mp["image_2"], "label": "reference image 2"}
        store.upsert("Many", [{**cand, "workflow_json": wf, "mapping": mp}])
        t = self.page("model=Many")
        shown = re.findall(r'<div class="m-card" data-slot="([^"]+)"(?![^>]*hidden)', t)
        folded = re.findall(r'<div class="m-card" data-slot="([^"]+)"[^>]*hidden', t)
        self.assertEqual(shown, ["image", "image_2"])
        self.assertEqual(folded, ["image_3", "image_4", "image_5", "image_6"])
        self.assertIn("data-addref", t)
        self.assertIn("reference image 2", t)
        admin._pg_images["default"] = {"image_4": ("ref.png", PNG)}
        t = self.page("model=Many")
        shown = re.findall(r'<div class="m-card" data-slot="([^"]+)"(?![^>]*hidden)', t)
        self.assertEqual(shown, ["image", "image_2", "image_4"])

    def test_kept_file_without_preview_is_still_shown(self):
        """Review 1: a kept BMP (no preview the server knows) said "empty" and folded
        away while generate() still sent it."""
        cand = {**COMFY, "backend": "gpu", "task": "img2img"}
        wf = dict(cand["workflow_json"]); mp = dict(cand["mapping"])
        for i in range(3, 5):
            wf[f"r{i}"] = {"class_type": "LoadImage", "inputs": {"image": "x.png"}}
            mp[f"image_{i}"] = {"node": f"r{i}", "field": "image"}
        store.upsert("Many", [{**cand, "workflow_json": wf, "mapping": mp}])
        admin._pg_images["default"] = {"image_4": ("old.bmp", b"BM" + b"\0" * 60)}
        t = self.page("model=Many")
        card = re.search(r'<div class="m-card" data-slot="image_4"[^>]*>.*?</div>', t, re.S).group(0)
        self.assertNotIn("hidden>", card.split("\n")[0][:80])
        self.assertIn("kept", card)

    def test_unmatched_carried_size_falls_back_to_original(self):
        """Review 3: a size carried from another model that matches no chip of this one
        was sent while no chip showed as chosen."""
        t = self.page("model=Inp&p__width=1360&p__height=768")
        self.assertRegex(t, r'value="1360x768" data-fmt checked')
        self.assertRegex(t, r'name="p__width" value="1360" data-fw>')
        t = self.page("model=Inp&p__width=1000&p__height=999")
        self.assertRegex(t, r'value="" data-fmt checked')
        self.assertRegex(t, r'name="p__width" value="[^"]*" data-fw disabled')

    def test_undo_is_capped_by_memory(self):
        """Review 2: 25 full-size snapshots of a 2048² canvas are ~400 MB on a phone."""
        self.assertIn("8e7/(W*H*4)", mobile.EDITOR_JS)

    def test_switch_posts_when_something_is_unsent(self):
        self.assertIn("switch_to", mobile.SHRINK_JS)

    def test_generate_shows_it_is_sending(self):
        """Generate uploads the photo and waits for the job: with no feedback a tap looked
        ignored (and a second tap would start a second job)."""
        self.assertIn("Sending", mobile.SHRINK_JS)
        self.assertIn("pageshow", mobile.SHRINK_JS)       # back button: usable again
        self.assertIn('class="btn" data-gen', self.page("model=Inp"))

    def test_result_has_its_anchor(self):
        import jobs as _jobs
        init_jobs(self)
        jid = _jobs.create("img2img", "Inp", "gpu")
        self.assertIn('id="m-result"', self.page(f"model=Inp&job={jid}"))

    def test_chip_inputs_cannot_widen_the_page(self):
        """The hidden radio of a format chip inherited the console's input{width:100%}
        and stretched a 390 px phone page to 725 px (measured in Chromium)."""
        self.assertRegex(mobile.CSS, r"\.m-chips input\{[^}]*width:1px")
        self.assertRegex(mobile.CSS, r"\.m-chips label\{[^}]*position:relative")

    def test_scripts_are_es5(self):
        for js in (mobile.SHRINK_JS,):
            self.assertIsNone(re.search(r"=>|\blet |\bconst |`", js))


if __name__ == "__main__":
    unittest.main()
