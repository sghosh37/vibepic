# Copyright (C) 2026 Suman Ghosh
# SPDX-License-Identifier: GPL-3.0-only

"""A text watermark drawn onto an exported picture (float RGB in [0, 1])."""
from __future__ import annotations

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

POSITIONS = ("bottom-right", "bottom-left", "top-right", "top-left", "center")
MAX_TEXT = 120

# The first of these the system has: Windows, macOS, then common Linux fonts.
_FONTS = ("arial.ttf", "Arial.ttf", "Helvetica.ttc", "DejaVuSans.ttf", "LiberationSans-Regular.ttf")


def _font(size: int):
    for name in _FONTS:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


def _clamp(value, low: float, high: float, default: float) -> float:
    try:
        return min(high, max(low, float(value)))
    except (TypeError, ValueError):
        return default


def apply_watermark(img: np.ndarray, options: dict | None) -> np.ndarray:
    """options: text, position, size (letter height as % of the shorter side)
    and opacity (%). Without text the picture is returned untouched."""
    text = " ".join(str((options or {}).get("text") or "").split())[:MAX_TEXT]
    if not text:
        return img
    position = options.get("position")
    if position not in POSITIONS:
        position = POSITIONS[0]
    opacity = _clamp(options.get("opacity"), 5, 100, 60) / 100.0

    height, width = img.shape[:2]
    short = min(height, width)
    margin = max(2, round(short * 0.025))
    size = max(8, round(short * _clamp(options.get("size"), 1, 15, 3.5) / 100.0))
    font = _font(size)
    left, top, right, bottom = font.getbbox(text)
    room = max(1, width - 2 * margin)
    if right - left > room:  # a long line on a narrow picture: shrink to fit
        size = max(6, int(size * room / (right - left)))
        font = _font(size)
        left, top, right, bottom = font.getbbox(text)

    pad = max(2, size // 4)  # room for the soft shadow
    mask = Image.new("L", (right - left + 2 * pad, bottom - top + 2 * pad), 0)
    ImageDraw.Draw(mask).text((pad - left, pad - top), text, fill=255, font=font)
    letters = np.asarray(mask, np.float32) / 255.0
    shadow = cv2.GaussianBlur(letters, (0, 0), max(0.8, size * 0.07))

    patch_h, patch_w = letters.shape
    vertical, _, horizontal = position.partition("-")
    x = (width - patch_w) // 2 if position == "center" else (margin - pad if horizontal == "left" else width - margin - patch_w + pad)
    y = (height - patch_h) // 2 if position == "center" else (margin - pad if vertical == "top" else height - margin - patch_h + pad)
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(width, x + patch_w), min(height, y + patch_h)
    letters = letters[y0 - y:y1 - y, x0 - x:x1 - x, None]
    shadow = shadow[y0 - y:y1 - y, x0 - x:x1 - x, None]

    out = img.copy()
    region = out[y0:y1, x0:x1]
    region *= 1.0 - np.clip(shadow * 1.4, 0, 1) * opacity * 0.6  # keeps white text readable on white
    region += (1.0 - region) * letters * opacity
    return out
