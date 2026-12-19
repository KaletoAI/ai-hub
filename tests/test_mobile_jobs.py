"""The phone's job list (/ui/m/jobs) and job view (/ui/m/job/<id>): tiles keyed per
job (the live morph inserts one tile instead of rewriting all), the user filter and
paging of the desktop's Media Jobs, a thumbnail route that serves only images, and a
job view whose Continue editing returns to the phone.
"""
import unittest

import jobs
from tests.test_mobile_create import PNG, init_jobs
from tests.test_ui_form_validation import _Fixture


class B:
    def __init__(s, d, m, k, n=None): s.data, s.mime, s.kind, s.name = d, m, k, n


class MobileJobs(_Fixture):
    def setUp(self):
        super().setUp()
        init_jobs(self)
        self.a = jobs.create("text2img", "Qwen", "gpu", owner="kai")
        jobs.complete(self.a, [B(PNG, "image/png", "image")], None)
        self.b = jobs.create("text2img", "Flux", "gpu", owner="anima")

    def test_tiles(self):
        t = self.c.get("/ui/m/jobs").text
        for j in (self.a, self.b):
            self.assertIn(f'data-k="job-{j}"', t)
            self.assertIn(f'href="/ui/m/job/{j}"', t)
        self.assertIn(f"/ui/m/thumb/{self.a}", t)
        self.assertIn('data-live="5"', t)                 # a queued job → faster tick

    def test_user_filter_and_paging(self):
        t = self.c.get("/ui/m/jobs?user=kai").text
        self.assertIn(f"job-{self.a}", t)
        self.assertNotIn(f"job-{self.b}", t)
        t2 = self.c.get(f"/ui/m/jobs?before={self.b}").text
        self.assertIn(f"job-{self.a}", t2)
        self.assertNotIn(f"job-{self.b}", t2)

    def test_thumb(self):
        r = self.c.get(f"/ui/m/thumb/{self.a}")
        self.assertEqual(r.status_code, 200)
        self.assertTrue(r.headers["content-type"].startswith("image/"))
        self.assertEqual(self.c.get(f"/ui/m/thumb/{self.b}").status_code, 404)

    def test_cancel_returns_to_phone(self):
        """Review 4: Cancel on the phone job page landed on the desktop job page."""
        t = self.c.get(f"/ui/m/job/{self.b}").text
        self.assertRegex(t, rf'action="/ui/job/{self.b}/cancel"[^>]*><input type="hidden" name="ret" value="m">')
        r = self.c.post(f"/ui/job/{self.b}/cancel", data={"ret": "m"}, follow_redirects=False)
        self.assertEqual(r.headers["location"], f"/ui/m/job/{self.b}")
        r = self.c.post(f"/ui/job/{self.b}/cancel", follow_redirects=False)
        self.assertEqual(r.headers["location"], f"/ui/job/{self.b}")

    def test_job_view(self):
        t = self.c.get(f"/ui/m/job/{self.a}").text
        self.assertIn(f"/ui/playground/result/{self.a}/0", t)
        self.assertIn('name="ret" value="m"', t)
        t2 = self.c.get(f"/ui/m/job/{self.b}").text
        self.assertIn('data-live="2"', t2)
        self.assertEqual(self.c.get("/ui/m/job/nope").status_code, 404)


if __name__ == "__main__":
    unittest.main()
