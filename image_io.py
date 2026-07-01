"""Shared image loading -- registers HEIC/HEIF support (iPhone default format)."""

from __future__ import annotations

from PIL import Image

try:
    import pillow_heif

    pillow_heif.register_heif_opener()
except ImportError:
    pass


def load_rgb(image) -> Image.Image:
    if isinstance(image, Image.Image):
        img = image
    else:
        img = Image.open(image)
    return img.convert("RGB")
