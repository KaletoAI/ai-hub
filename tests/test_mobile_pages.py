"""The phone view /ui/m (mobile.py) — its pages exist, sit behind the same login as
/ui, and never write on GET. A page that 404s or skips the guard fails silently on
the phone: nothing on the desktop console shows it.
"""
import unittest

import admin
import main
from tests.test_ui_form_validation import _Fixture


class MobilePages(_Fixture):
    def test_routes_exist(self):
        for url, desk in (("/ui/m", "/ui/playground?sub=media"), ("/ui/m/jobs", "/ui/jobs?sub=media")):
            r = self.c.get(url)
            self.assertEqual(r.status_code, 200, url)
            self.assertIn('name="viewport"', r.text)
            self.assertIn('href="/ui/m"', r.text)
            self.assertIn('href="/ui/m/jobs"', r.text)
            self.assertIn(f'href="{desk}"', r.text)

    def test_desktop_pages_link_to_phone_view(self):
        """Only below 800 px (.m-only) — the desktop layout itself stays as it was."""
        from tests.test_mobile_create import init_jobs
        init_jobs(self)
        self.assertRegex(self.c.get("/ui/playground?sub=media").text, r'class="m-only"[^>]*href="/ui/m"')
        self.assertRegex(self.c.get("/ui/jobs?sub=media").text, r'class="m-only"[^>]*href="/ui/m/jobs"')
        self.assertIn(".m-only{display:none}", admin._CSS)

    def test_locked_redirects_to_login_with_next(self):
        main.api_key = "k"
        r = self.c.get("/ui/m", follow_redirects=False)
        self.assertEqual(r.status_code, 303)
        self.assertEqual(r.headers["location"], "/ui/login?next=/ui/m")


if __name__ == "__main__":
    unittest.main()
