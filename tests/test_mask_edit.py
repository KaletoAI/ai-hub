"""maskedit: the hub's mask contract (white = change) turned into each target's own
convention. An inverted or wrongly scaled mask makes the model change the OPPOSITE of
what was painted, or a shifted region — silently: the job succeeds."""
import io
import unittest

from PIL import Image

import maskedit


def _png(img):
    b = io.BytesIO()
    img.save(b, "PNG")
    return b.getvalue()


def _mask8():
    m = Image.new("L", (8, 8), 0)
    for x in range(2, 4):
        for y in range(2, 4):
            m.putpixel((x, y), 255)
    return _png(m)


class ToVendor(unittest.TestCase):
    def test_white_roundtrip(self):
        out = Image.open(io.BytesIO(maskedit.to_vendor(_mask8(), "white"))).convert("L")
        self.assertEqual(out.getpixel((2, 2)), 255)
        self.assertEqual(out.getpixel((0, 0)), 0)
        self.assertEqual(out.getpixel((5, 5)), 0)

    def test_alpha_for_gpt(self):
        out = Image.open(io.BytesIO(maskedit.to_vendor(_mask8(), "alpha")))
        self.assertEqual(out.mode, "RGBA")
        self.assertEqual(out.getpixel((3, 3))[3], 0)       # change → transparent
        self.assertEqual(out.getpixel((0, 0))[3], 255)     # keep → opaque

    def test_resize_to_source(self):
        out = Image.open(io.BytesIO(maskedit.to_vendor(_mask8(), "white", size=(16, 12)))).convert("L")
        self.assertEqual(out.size, (16, 12))
        self.assertEqual(out.getpixel((5, 4)), 255)        # block scaled along (x 4..7, y 3..5)
        self.assertEqual(out.getpixel((0, 0)), 0)

    def test_alpha_input_understood(self):
        a = Image.new("RGBA", (8, 8), (0, 0, 0, 255))
        for x in range(2, 4):
            for y in range(2, 4):
                a.putpixel((x, y), (0, 0, 0, 0))
        out = Image.open(io.BytesIO(maskedit.to_vendor(_png(a), "white"))).convert("L")
        self.assertEqual(out.getpixel((2, 2)), 255)
        self.assertEqual(out.getpixel((0, 0)), 0)

    def test_garbage_raises(self):
        with self.assertRaises(maskedit.MaskError):
            maskedit.to_vendor(b"nope", "white")


class Conventions(unittest.TestCase):
    def test_convention_table(self):
        self.assertEqual(maskedit.convention("wiro", "openai/gpt-image-2"), "alpha")
        self.assertEqual(maskedit.convention("wiro", "ideogram/v4-6-advanced"), "white")
        self.assertIsNone(maskedit.convention("wiro", "openai/gpt-image-2-6-flare"))
        self.assertIsNone(maskedit.convention("lulabs", "qwen-image-edit"))


if __name__ == "__main__":
    unittest.main()
