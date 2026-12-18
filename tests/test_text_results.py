"""A text result (the prompt a magic-prompt node used, a .txt sidecar) is READ in the
Media Playground's result column and on the job page — below the pictures, like they are
looked at — instead of a download card you must open to learn which prompt drew them.

Run: venv/bin/python -m unittest tests.test_text_results -v
"""
import unittest

import admin
import jobs
from tests.test_playground_files import Blob, PNG, _GenerateHarness


class TextResults(_GenerateHarness):
    def _job(self, text=b"a <b>fox</b>, cinematic\nline two"):
        jid = jobs.create("text2img", "sdxl", "comfy-a")
        jobs.complete(jid, [Blob(text, "text/plain", "file", "prompt.txt"),
                            Blob(PNG, "image/png", "image")], None)
        return jid

    def test_playground_shows_text_below_image(self):
        jid = self._job()
        html, _ = admin._job_result_html(jid, jobs.get(jid))
        self.assertIn('<pre class="txtres-body">a &lt;b&gt;fox&lt;/b&gt;, cinematic\nline two</pre>', html)
        self.assertLess(html.index("<img"), html.index("txtres-body"))
        self.assertIn("prompt.txt", html)

    def test_job_page_shows_text_below_image(self):
        jid = self._job()
        html = admin._job_thumbs(jid, "result", jobs.get(jid)["results"])
        self.assertIn('<pre class="txtres-body">a &lt;b&gt;fox&lt;/b&gt;', html)
        self.assertLess(html.index("<img"), html.index("txtres-body"))

    def test_big_text_is_cut_with_note(self):
        jid = self._job(b"x" * (admin._TXT_SHOW_MAX + 10))
        html, _ = admin._job_result_html(jid, jobs.get(jid))
        self.assertIn("first", html)
        self.assertNotIn("x" * (admin._TXT_SHOW_MAX + 1), html)

    def test_json_stays_a_download(self):
        jid = jobs.create("text2img", "sdxl", "comfy-a")
        jobs.complete(jid, [Blob(b'{"a":1}', "application/json", "file", "meta.json")], None)
        html, _ = admin._job_result_html(jid, jobs.get(jid))
        self.assertNotIn("txtres-body", html)


if __name__ == "__main__":
    unittest.main()
