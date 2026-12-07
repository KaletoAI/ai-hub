"""deploy.sh must not delete gitignored sample workflows that live only on prod.

Why this fails SILENTLY: deploy.sh syncs with `rsync --delete`. A sample workflow that
.gitignore keeps out of the repo (raw originals, the fasth3 i2v workflow) exists only on
the prod box — and a store alias may load it by path. Without a matching exclude in BOTH
transport lists (rsync and tar), the next full deploy removes the file, the deploy
succeeds, and the alias fails later with "workflow file not found". Found in a --delete
dry run on 2026-12-07.

Run: venv/bin/python -m unittest tests.test_deploy_excludes -v
"""
import os
import re
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _lists():
    with open(os.path.join(ROOT, "deploy.sh")) as fh:
        text = fh.read()
    out = {}
    for name in ("RSYNC_EXCLUDES", "TAR_EXCLUDES"):
        body = re.search(name + r"=\((.*?)\n\)", text, re.S).group(1)
        out[name] = set(re.findall(r"--exclude='([^']+)'", body))
    return out


class SampleWorkflowExcludes(unittest.TestCase):
    def test_every_gitignored_sample_pattern_is_excluded_by_both_transports(self):
        with open(os.path.join(ROOT, ".gitignore")) as fh:
            pats = [ln.strip().lstrip("/").rstrip("/") for ln in fh
                    if ln.strip().lstrip("/").startswith("sample_comfyui_workflows/")]
        self.assertIn("sample_comfyui_workflows/video_fastvideo_fasth3_i2v*.json", pats)
        lists = _lists()
        for p in pats:
            self.assertTrue({p, p + "/"} & lists["RSYNC_EXCLUDES"], f"rsync misses {p}")
            self.assertIn("./" + p, lists["TAR_EXCLUDES"], f"tar misses {p}")


if __name__ == "__main__":
    unittest.main()
