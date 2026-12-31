"""Decode uploads into normalized BGR arrays plus the metadata the geometry needs."""

from __future__ import annotations

import io
from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from accue.vision.errors import VisionError

try:  # HEIC/HEIF from iPhones
    from pillow_heif import register_heif_opener

    register_heif_opener()
except ImportError:  # pragma: no cover
    pass

WORK_LONG_EDGE = 2000
MIN_SHORT_EDGE = 240  # smaller still reads (balls ~4 px); below this a ball is a handful of pixels
_FOCAL_35MM_TAG = 0xA405
_EXIF_IFD = 0x8769
_MAKE_TAG = 0x010F


@dataclass(slots=True)
class LoadedImage:
    index: int
    bgr: np.ndarray  # working-resolution image
    scale: float  # working pixels per original pixel
    original_size: tuple[int, int]  # (w, h) after EXIF rotation
    focal_px: float | None  # focal length in working pixels, if EXIF tells us
    likely_screenshot: bool
    format: str


def load(data: bytes, index: int) -> LoadedImage:
    try:
        img = Image.open(io.BytesIO(data))
        img.load()
    except (UnidentifiedImageError, OSError, ValueError) as e:
        raise VisionError(
            "unreadable_image", f"Image {index + 1} couldn't be read. Use JPEG, PNG, WebP or HEIC.", index
        ) from e

    fmt = (img.format or "").upper()
    exif = img.getexif()
    img = ImageOps.exif_transpose(img)
    if img.mode not in ("RGB", "L"):
        img = img.convert("RGBA")
        bg = Image.new("RGB", img.size, (0, 0, 0))
        bg.paste(img, mask=img.split()[-1])
        img = bg
    img = img.convert("RGB")
    w, h = img.size
    if min(w, h) < MIN_SHORT_EDGE:
        raise VisionError(
            "image_too_small", f"Image {index + 1} is only {w}x{h}. Use at least {MIN_SHORT_EDGE}px.", index
        )

    scale = min(1.0, WORK_LONG_EDGE / max(w, h))
    rgb = np.asarray(img)
    if scale < 1.0:
        rgb = cv2.resize(rgb, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

    focal_px = None
    make = None
    try:
        sub = exif.get_ifd(_EXIF_IFD)
        f35 = sub.get(_FOCAL_35MM_TAG)
        make = exif.get(_MAKE_TAG)
        if f35:
            # 35mm-equivalent focal is defined against a 36mm-wide frame (long edge)
            focal_px = float(f35) / 36.0 * max(bgr.shape[:2])
    except Exception:  # malformed EXIF is common; it's optional
        pass

    likely_screenshot = make is None and fmt in ("PNG", "WEBP")
    return LoadedImage(
        index=index,
        bgr=bgr,
        scale=scale,
        original_size=(w, h),
        focal_px=focal_px,
        likely_screenshot=likely_screenshot,
        format=fmt,
    )
