"""Phone photos come as HEIC. A browser that cannot decode HEIC showed nothing (no
preview, a black mask editor), and the gateway stored the bytes as "in_0.png" that
neither ComfyUI nor PIL could read — the job failed far away with a LoadImage error.
Now an uploaded HEIC/HEIF image becomes a JPEG (EXIF-upright, longest side 2048)
before it is kept, and the phone fetches a viewable JPEG for its preview + editor
from POST /ui/m/convert.
"""
import io
import unittest
from unittest.mock import patch

import admin
import mobile
import store
from tests.test_mobile_create import PNG
from tests.test_mobile_fields import COMFY
from tests.test_mobile_return import _R
from tests.test_ui_form_validation import _Fixture

try:
    import pillow_heif
    from PIL import Image
except ImportError:                                    # pragma: no cover
    pillow_heif = None


def heic(w=3000, h=2000) -> bytes:
    buf = io.BytesIO()
    pillow_heif.from_pillow(Image.new("RGB", (w, h), (200, 30, 30))).save(buf, quality=60)
    return buf.getvalue()


@unittest.skipIf(pillow_heif is None, "pillow-heif not installed")
class Heic(_Fixture):
    def setUp(self):
        super().setUp()
        store.upsert("Inp", [{**COMFY, "backend": "gpu", "task": "img2img"}])
        self.addCleanup(admin._pg_images.clear)

        async def api(request, method, path, json=None, **kw):
            return _R(202, {"job_id": "j1"})
        p = patch.object(admin, "_self_api", api)
        p.start(); self.addCleanup(p.stop)

    def test_heif_detected_by_magic(self):
        self.assertTrue(admin._is_heif(heic(64, 64)))
        self.assertFalse(admin._is_heif(PNG))
        self.assertFalse(admin._is_heif(b""))

    def test_generate_keeps_a_jpeg_not_the_heic(self):
        r = self.c.post("/ui/playground/generate",
                        data={"model": "Inp", "type": "image", "p__prompt": "x", "ret": "m"},
                        files={"img__image": ("IMG_1.HEIC", heic(), "image/heic")},
                        follow_redirects=False)
        self.assertEqual(r.status_code, 303, r.text[:300])
        name, data = admin._pg_images["default"]["image"]
        self.assertEqual(data[:2], b"\xff\xd8")
        self.assertTrue(name.endswith(".jpg"), name)
        self.assertEqual(max(Image.open(io.BytesIO(data)).size), 2048)

    def test_unreadable_heif_is_refused(self):
        bad = b"\0\0\0\x18ftypheic" + b"\0" * 40
        r = self.c.post("/ui/playground/generate",
                        data={"model": "Inp", "type": "image", "p__prompt": "x", "ret": "m"},
                        files={"img__image": ("a.heic", bad, "image/heic")}, follow_redirects=False)
        self.assertEqual(r.status_code, 400)
        self.assertIn("HEIC", r.text)

    def test_convert_endpoint(self):
        r = self.c.post("/ui/m/convert", files={"file": ("a.heic", heic(), "image/heic")})
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.headers["content-type"], "image/jpeg")
        self.assertEqual(r.content[:2], b"\xff\xd8")
        r = self.c.post("/ui/m/convert", files={"file": ("a.bin", b"nope", "application/x")})
        self.assertEqual(r.status_code, 415)

    def test_phone_asks_server_when_browser_cannot_decode(self):
        self.assertIn("/ui/m/convert", mobile.SHRINK_JS)


if __name__ == "__main__":
    unittest.main()
