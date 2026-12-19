"""generate() and Continue editing with ret=m come back to the PHONE page (/ui/m),
carrying only the fields the phone shows; a refused submit re-renders the phone page
with what was typed (not the desktop form); an inpaint whose source photo is filled
sends no format (the photo decides the size) while text-to-image still does.
Without ret every path stays the desktop's.
"""
import json
import unittest
from unittest.mock import patch

import admin
import jobs
import store
from tests.test_mobile_create import PNG, init_jobs
from tests.test_mobile_fields import COMFY
from tests.test_ui_form_validation import _Fixture


class _R:
    def __init__(self, status, body):
        self.status_code, self._b = status, body
        self.text = json.dumps(body)

    def json(self):
        return self._b


class Return(_Fixture):
    def setUp(self):
        super().setUp()
        store.upsert("Inp", [{**COMFY, "backend": "gpu", "task": "img2img"}])
        self.addCleanup(admin._pg_images.clear)
        self.sent = []
        self.answer = _R(202, {"job_id": "j1"})

        async def api(request, method, path, json=None, **kw):
            self.sent.append(json)
            return self.answer
        p = patch.object(admin, "_self_api", api)
        p.start(); self.addCleanup(p.stop)

    def gen(self, data, files=None):
        base = {"model": "Inp", "type": "image", "p__prompt": "a fox", "p__steps": "8"}
        return self.c.post("/ui/playground/generate", data={**base, **data}, files=files or {},
                           follow_redirects=False)

    def test_success_returns_to_phone_with_visible_fields_only(self):
        r = self.gen({"ret": "m"})
        self.assertEqual(r.status_code, 303)
        loc = r.headers["location"]
        self.assertTrue(loc.startswith("/ui/m?"), loc)
        self.assertIn("job=j1", loc)
        self.assertIn("p__prompt=a+fox", loc)
        self.assertNotIn("p__steps", loc)

    def test_success_lands_on_the_result(self):
        """A full page load after Generate started at the TOP — the user had to scroll
        down to see the job. The redirect carries the result anchor."""
        loc = self.gen({"ret": "m"}).headers["location"]
        self.assertTrue(loc.endswith("#m-result"), loc)

    def test_model_switch_keeps_a_new_photo(self):
        """A photo picked (or a mask painted) and THEN another model chosen: the switch
        was a plain link, so the not-yet-sent photo was gone. Now the switch posts the
        form with `switch_to`; the photo and mask land in the kept uploads (same rules
        as Generate) and the page reopens on the new model — nothing is generated."""
        store.upsert("Other", [{**COMFY, "backend": "gpu", "task": "img2img"}])
        mask = "data:image/png;base64," + __import__("base64").b64encode(PNG).decode()
        r = self.gen({"ret": "m", "switch_to": "Other", "edit": "1", "maskdata__mask": mask},
                     files={"img__image": ("s.png", PNG, "image/png")})
        self.assertEqual(r.status_code, 303)
        loc = r.headers["location"]
        self.assertTrue(loc.startswith("/ui/m?model=Other&from=Inp"), loc)
        self.assertIn("edit=1", loc)
        self.assertIn("p__prompt=a+fox", loc)
        self.assertEqual(self.sent, [])                    # no job
        st = admin._pg_images["default"]
        self.assertEqual(st["image"][1], PNG)
        self.assertEqual(st["@mask"][1], PNG)

    def test_without_ret_stays_desktop(self):
        r = self.gen({})
        self.assertTrue(r.headers["location"].startswith("/ui/playground?"))

    def test_refused_rerenders_phone_with_prompt(self):
        self.answer = _R(400, {"detail": "nope"})
        r = self.gen({"ret": "m"})
        self.assertEqual(r.status_code, 400)
        self.assertIn('class="m-head"', r.text)
        self.assertIn("a fox", r.text)
        self.assertIn("nope", r.text)

    def test_inpaint_sends_no_format_text_to_image_does(self):
        self.gen({"ret": "m", "p__width": "768", "p__height": "1344"},
                 files={"img__image": ("s.png", PNG, "image/png")})
        self.assertNotIn("width", self.sent[-1]["params"])
        self.assertNotIn("height", self.sent[-1]["params"])
        admin._pg_images.clear()
        self.gen({"ret": "m", "p__width": "768", "p__height": "1344"})
        self.assertEqual(self.sent[-1]["params"]["width"], 768)

    def test_continue_returns_to_phone_edit_mode(self):
        class B:
            def __init__(s, d, m, k, n=None): s.data, s.mime, s.kind, s.name = d, m, k, n
        init_jobs(self)
        jid = jobs.create("img2img", "Inp", "gpu")
        jobs.complete(jid, [B(PNG, "image/png", "image")], None)
        r = self.c.post(f"/ui/playground/continue/{jid}/0", data={"ret": "m"}, follow_redirects=False)
        self.assertEqual(r.status_code, 303)
        self.assertTrue(r.headers["location"].startswith("/ui/m?"), r.headers["location"])
        self.assertIn("edit=1", r.headers["location"])
        r2 = self.c.post(f"/ui/playground/continue/{jid}/0", follow_redirects=False)
        self.assertTrue(r2.headers["location"].startswith("/ui/playground?"))


if __name__ == "__main__":
    unittest.main()
