# Copyright (C) 2026 Suman Ghosh
# SPDX-License-Identifier: GPL-3.0-only

"""
Detect which of the 8 standard named hue bands are meaningfully present in a
photo, so the Color Mixer UI only offers sliders for colors actually worth
adjusting. Detection is deliberately a hard nearest-center partition (each
pixel's color-mass counted toward exactly one band), decoupled from the soft
falloff used by the actual edit (ops.hue_target_adjust's hue_width_deg) -
summing the soft, overlapping edit-width weights would double-count a single
real color across adjacent bands (e.g. an orange sunset scoring high for
Red, Orange, AND Yellow simultaneously).

Detection runs on the unedited source, which still carries the camera's
as-shot white balance - a strong, uncorrected color cast (e.g. a badly-off
as-shot WB under a blue sky) can shift a subject's true hue enough that it
misses its own band entirely, while the cast color dominates by sheer
brightness. A gray-world correction (see _gray_world_correct) is applied
before hue analysis ONLY, purely to make detection track perceived color
rather than raw sensor color - it never touches the actual editable image.
"""
from __future__ import annotations
import cv2
import numpy as np

COLOR_BANDS = [
    ("Red", 0), ("Orange", 30), ("Yellow", 60), ("Green", 120),
    ("Aqua", 180), ("Blue", 240), ("Purple", 270), ("Magenta", 300),
]
BAND_WIDTH_DEG = 40  # passed as hue_width_deg to the actual edit op - unrelated to detection
# Was 0.02 (2%) - too aggressive in practice: a real, visibly-present accent
# color (e.g. a thin strip of purple sky, a small colored object) can easily
# mass-weight below 2% of a mask's pixels, especially once darker/less-
# saturated tones get pushed down further by the sat*val weighting below -
# and would silently vanish from the Color Mixer entirely rather than just
# ranking low. 0.005 (0.5%) still filters genuine noise (a handful of stray/
# antialiased pixels at a mask's feathered edge) while surfacing real,
# visible-but-minor colors a user would reasonably want to adjust.
PRESENCE_THRESHOLD = 0.005


def _gray_world_correct(img: np.ndarray) -> np.ndarray:
    """Cheap per-channel gain correction under the gray-world assumption
    (average scene color should be roughly neutral) - neutralizes a strong
    overall color cast before hue analysis, so a warm subject shot under a
    cool cast (or vice versa) still registers as its true color rather than
    being swamped by the cast. Analysis-only; never applied to the actual
    editable image."""
    means = img.reshape(-1, 3).mean(axis=0)
    gray = means.mean()
    gains = gray / np.clip(means, 1e-6, None)
    return np.clip(img * gains[None, None, :], 0.0, 1.0)


def detect_present_colors(img: np.ndarray, max_analysis_dim: int = 300) -> list[dict]:
    """img: float32 RGB [0,1], the unedited decoded source. Downsampled for
    speed - this is a statistical question, not a pixel-perfect one."""
    h, w = img.shape[:2]
    scale = max_analysis_dim / max(h, w)
    if scale < 1.0:
        img = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)

    img = _gray_world_correct(img)

    hsv = cv2.cvtColor(img.astype(np.float32), cv2.COLOR_RGB2HSV)
    hue, sat, val = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    mass = sat * val  # near-gray (low sat) or near-black (low val) pixels have no meaningful color
    total = mass.sum()
    if total <= 0:
        return []

    centers = np.array([c for _, c in COLOR_BANDS], dtype=np.float32)
    diff = np.abs(((hue[..., None] - centers[None, None, :] + 180) % 360) - 180)  # (H, W, 8)
    nearest = diff.argmin(axis=-1)  # each pixel assigned to exactly one band

    results = []
    for i, (name, center) in enumerate(COLOR_BANDS):
        presence = float(mass[nearest == i].sum() / total)
        if presence >= PRESENCE_THRESHOLD:
            results.append({"name": name, "hue_deg": center, "presence": presence})
    return sorted(results, key=lambda r: -r["presence"])
