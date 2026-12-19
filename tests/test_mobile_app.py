"""The phone view as an installable web app: a manifest, icons and a service worker.

Why this fails SILENTLY: a browser that cannot fetch the manifest or an icon just
offers no "Install app" — no error anywhere. The manifest and icons are fetched
WITHOUT the session cookie, so they live outside /ui (a locked gateway would answer
them with the login redirect); the service worker sits outside /ui too and widens its
scope with `Service-Worker-Allowed`. Scope is /ui/ so login, results and downloads
stay inside the app window; start_url is the phone view.
"""
import io
import json
import unittest

import main
from tests.test_ui_form_validation import _Fixture


class WebApp(_Fixture):
    def setUp(self):
        super().setUp()
        main.api_key = "k"                       # locked: nothing here may need a login

    def test_manifest_without_login(self):
        r = self.c.get("/m-app/manifest.webmanifest", follow_redirects=False)
        self.assertEqual(r.status_code, 200)
        self.assertIn("manifest+json", r.headers["content-type"])
        m = json.loads(r.text)
        self.assertEqual(m["start_url"], "/ui/m")
        self.assertEqual(m["scope"], "/ui/")
        self.assertEqual(m["display"], "standalone")
        sizes = {i["sizes"] for i in m["icons"]}
        self.assertTrue({"192x192", "512x512"} <= sizes)
        self.assertTrue(any("maskable" in i.get("purpose", "") for i in m["icons"]))

    def test_icons_are_real_pngs(self):
        from PIL import Image
        for s in (180, 192, 512):
            r = self.c.get(f"/m-app/icon-{s}.png", follow_redirects=False)
            self.assertEqual(r.status_code, 200, s)
            self.assertEqual(r.headers["content-type"], "image/png")
            self.assertEqual(Image.open(io.BytesIO(r.content)).size, (s, s))
        self.assertEqual(self.c.get("/m-app/icon-77.png").status_code, 404)

    def test_service_worker(self):
        r = self.c.get("/m-app/sw.js", follow_redirects=False)
        self.assertEqual(r.status_code, 200)
        self.assertIn("javascript", r.headers["content-type"])
        self.assertEqual(r.headers["service-worker-allowed"], "/ui/")
        self.assertIn("fetch", r.text)

    def test_phone_pages_link_it(self):
        main.api_key = ""
        t = self.c.get("/ui/m").text
        self.assertIn('<link rel="manifest" href="/m-app/manifest.webmanifest">', t)
        self.assertIn('name="theme-color"', t)
        self.assertIn('rel="apple-touch-icon" href="/m-app/icon-180.png"', t)
        self.assertIn('name="apple-mobile-web-app-capable" content="yes"', t)
        self.assertIn("serviceWorker.register('/m-app/sw.js',{scope:'/ui/'})", t)


if __name__ == "__main__":
    unittest.main()
