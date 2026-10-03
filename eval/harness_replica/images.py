"""Image preprocessing as the organizer pipeline is believed to do it (paper-era MMBU-vlm-eval code)."""
from __future__ import annotations

from PIL import Image, ImageOps


def pad_to_512(img: Image.Image) -> Image.Image:
    """If either side < 512, pad right/bottom with black (fill 0) up to 512. No resize, so pixel coordinates
    of the original image are unchanged in the padded canvas. RGBA images get transparent padding (later
    flattened to white by qwen-vl-utils' to_rgb), which we reproduce."""
    w, h = img.size
    if w >= 512 and h >= 512:
        return img
    return ImageOps.expand(img, border=(0, 0, max(0, 512 - w), max(0, 512 - h)), fill=0)


def to_rgb_like_qwen_vl_utils(img: Image.Image) -> Image.Image:
    if img.mode == "RGBA":
        bg = Image.new("RGB", img.size, (255, 255, 255))
        bg.paste(img, mask=img.split()[3])
        return bg
    return img.convert("RGB")
