"""Mask edits: the hub's public mask contract and each target's own convention.

PURE (no I/O, imports neither `main` nor `adapters`). The hub's contract is ONE
format for every client and model: a PNG, **white = change, black = keep**. Each
target gets its own convention here — a ComfyUI inpaint workflow reads white via
`LoadImage` + `ImageToMask(red)`; a cloud model only where its convention is in
MASK_CONVENTIONS, each entry proven by the vendor's docs AND a real run with the
mask at an untypical spot (2026-12-18, see docs/architecture.md "Mask edits").
A model with a mask slot but no entry is NOT offered as mask-capable: a guessed
convention makes it change the opposite of what was painted, and the job still
succeeds. gpt-image-2 given an opaque black/white mask returned a black frame.

PIL work is CPU-bound: callers on the event loop run to_vendor in a worker thread."""
import io
from typing import Optional

from PIL import Image, UnidentifiedImageError

# Slot names a cloud catalog uses for a mask; the mask belongs to `input_image`.
MASK_SLOT_NAMES = ("input_image_mask", "mask_image")
MASK_SOURCE_SLOT = "input_image"

# "<kind>:<model>" → "white" (white = change, opaque) | "alpha" (transparent = change,
# the rest opaque). Add an entry only after a verifying run.
MASK_CONVENTIONS = {
    "wiro:ideogram/v4-6-advanced": "white",
    "wiro:google/nano-banana-3-advanced": "white",
    "wiro:openai/gpt-image-2": "alpha",
    "wiro:openai/gpt-image-2-5-flare": "alpha",
    "wiro:openai/gpt-image-2-5-sunburst": "alpha",
    "wiro:openai/gpt-image-2-6-flare": "alpha",
    "wiro:openai/gpt-image-2-6-sunburst": "alpha",
    "wiro:pruna/p-image-2-advanced": "white",
    "wiro:yijunwang2/moss-anypaint": "white",
}


class MaskError(ValueError):
    """The mask bytes are no readable image."""


def convention(kind: str, model: str) -> Optional[str]:
    """The mask convention of a cloud model, None = not mask-capable (unknown)."""
    return MASK_CONVENTIONS.get(f"{kind}:{model}")


def _change_map(img: Image.Image) -> Image.Image:
    """L image, 255 = change. Luminance >= 128 means change. An image whose painted
    information lives in its alpha alone (OpenAI style: transparent = change, the rest
    opaque and dark) is read by its alpha instead."""
    if img.mode in ("RGBA", "LA", "PA") or (img.mode == "P" and "transparency" in img.info):
        rgba = img.convert("RGBA")
        alpha = rgba.getchannel("A")
        lum = rgba.convert("L")
        opaque_white = Image.eval(lum, lambda v: 255 if v >= 128 else 0)
        opaque_white = Image.composite(opaque_white, Image.new("L", img.size, 0),
                                       Image.eval(alpha, lambda a: 255 if a >= 128 else 0))
        if alpha.getextrema()[0] < 128 and opaque_white.getextrema()[1] == 0:
            return Image.eval(alpha, lambda a: 255 if a < 128 else 0)
        return opaque_white
    return Image.eval(img.convert("L"), lambda v: 255 if v >= 128 else 0)


def image_size(data: bytes) -> tuple:
    """(w, h) of an image AS SHOWN — the size a mask is scaled to. MaskError when
    unreadable. An EXIF orientation 5–8 (a portrait phone photo stored landscape) swaps
    w/h: browsers paint the mask on the upright picture and ComfyUI's LoadImage
    transposes it too, so the stored size would squash the mask."""
    try:
        with Image.open(io.BytesIO(bytes(data or b""))) as im:
            w, h = im.size
            try:
                turned = im.getexif().get(0x0112) in (5, 6, 7, 8)
            except Exception:                 # a broken EXIF block is no orientation
                turned = False
            return (h, w) if turned else (w, h)
    except (UnidentifiedImageError, OSError, ValueError) as e:
        raise MaskError(f"not a readable image ({e})") from None


def from_openai(mask: bytes) -> bytes:
    """An OpenAI Images-API mask → the hub format (L PNG, white = change). OpenAI marks
    the area to edit TRANSPARENT; the rest is an opaque copy of the picture, which may
    well hold white — so as soon as the mask has any transparency, alpha alone decides.
    An opaque mask (a client that sends black/white) is read by luminance."""
    try:
        img = Image.open(io.BytesIO(bytes(mask or b"")))
        img.load()
    except (UnidentifiedImageError, OSError, ValueError) as e:
        raise MaskError(f"mask is not a readable image ({e})") from None
    if img.mode in ("RGBA", "LA", "PA") or (img.mode == "P" and "transparency" in img.info):
        a = img.convert("RGBA").getchannel("A")
        if a.getextrema()[0] < 128:
            out = a.point(lambda v: 255 if v < 128 else 0)
            return _png(out)
    out = img.convert("L").point(lambda v: 255 if v >= 128 else 0)
    return _png(out)


def _png(img) -> bytes:
    b = io.BytesIO()
    img.save(b, "PNG")
    return b.getvalue()


def to_vendor(mask: bytes, conv: str, size: Optional[tuple] = None) -> bytes:
    """The hub-format mask (or an alpha mask) as a PNG in convention `conv`, scaled to
    `size` (the source image's (w, h)) with NEAREST so it stays binary."""
    try:
        img = Image.open(io.BytesIO(bytes(mask or b"")))
        img.load()
    except (UnidentifiedImageError, OSError, ValueError) as e:
        raise MaskError(f"mask is not a readable image ({e})") from None
    change = _change_map(img)
    if size and tuple(size) != change.size:
        change = change.resize((int(size[0]), int(size[1])), Image.NEAREST)
    if conv == "alpha":
        out = Image.new("RGBA", change.size, (0, 0, 0, 255))
        out.putalpha(Image.eval(change, lambda v: 0 if v else 255))
    elif conv == "white":
        out = change
    else:
        raise ValueError(f"unknown mask convention {conv!r}")
    buf = io.BytesIO()
    out.save(buf, "PNG")
    return buf.getvalue()
