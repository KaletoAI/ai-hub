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

    def test_scripts_are_es5(self):
        for js in (mobile.SHRINK_JS,):
            self.assertIsNone(re.search(r"=>|\blet |\bconst |`", js))


if __name__ == "__main__":
    unittest.main()
