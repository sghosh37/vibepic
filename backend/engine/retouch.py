# Copyright (C) 2026 Suman Ghosh
# SPDX-License-Identifier: GPL-3.0-only

"""
Dehaze, spot removal and manual lens correction. Same contract as ops.py:
float32 RGB [0, 1] in and out, and the input is never changed. Sizes are
relative to the image, so the preview and the full-size export look alike.
"""
from __future__ import annotations
import cv2
import numpy as np


def guided_filter(guide: np.ndarray, src: np.ndarray, radius: int, eps: float) -> np.ndarray:
    """Smooth src, keeping the edges of guide (He et al.). The coefficients are
    worked out on a smaller copy, which is much faster and looks the same."""
    h, w = guide.shape
    step = max(1, radius // 8)
    size = (max(1, w // step), max(1, h // step))
    g = cv2.resize(guide, size, interpolation=cv2.INTER_AREA)
    s = g if src is guide else cv2.resize(src, size, interpolation=cv2.INTER_AREA)
    k = (2 * max(1, radius // step) + 1,) * 2
    mean_g, mean_s = cv2.boxFilter(g, -1, k), cv2.boxFilter(s, -1, k)
    a = (cv2.boxFilter(g * s, -1, k) - mean_g * mean_s) / (cv2.boxFilter(g * g, -1, k) - mean_g * mean_g + eps)
    b = mean_s - a * mean_g
    a = cv2.resize(cv2.boxFilter(a, -1, k), (w, h), interpolation=cv2.INTER_LINEAR)
    b = cv2.resize(cv2.boxFilter(b, -1, k), (w, h), interpolation=cv2.INTER_LINEAR)
    return a * guide + b


# ---- dehaze ----
def dehaze(img: np.ndarray, amount: float = 0.0) -> np.ndarray:
    """amount: -100..100. Positive removes haze using the dark channel prior
    (He et al.): in clear air most small patches have a near-black channel, so
    how far a patch is from black tells how much haze covers it. Negative adds
    a flat veil."""
    if amount == 0:
        return img
    img = img.astype(np.float32)
    patch = 2 * max(1, round(0.005 * max(img.shape[:2]))) + 1
    kernel = np.ones((patch, patch), np.uint8)
    dark = cv2.erode(img.min(axis=2), kernel)
    # The haze colour: what the haziest pixels look like.
    haziest = dark >= np.quantile(dark[::4, ::4], 0.999)
    air = np.clip(img[haziest].mean(axis=0), 0.2, 1.0).astype(np.float32)
    if amount < 0:
        return np.clip(img + (air - img) * (-amount / 100.0 * 0.6), 0.0, 1.0)
    transmission = 1.0 - 0.95 * cv2.erode((img / air).min(axis=2), kernel)
    lum = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    transmission = guided_filter(lum, transmission.astype(np.float32), patch * 3, 0.001)
    clear = (img - air) / np.clip(transmission, 0.25, 1.0)[..., None] + air
    return np.clip(img + (clear - img) * (amount / 100.0), 0.0, 1.0)


# ---- spot removal ----
_FEATHER, _RING = 1.3, 1.9  # multiples of the spot radius


def _patch(img: np.ndarray, cx: int, cy: int, half: int) -> np.ndarray:
    """Square around (cx, cy); edge pixels are repeated outside the image."""
    ys = np.clip(np.arange(cy - half, cy + half + 1), 0, img.shape[0] - 1)
    xs = np.clip(np.arange(cx - half, cx + half + 1), 0, img.shape[1] - 1)
    return img[np.ix_(ys, xs)]


def _geometry(radius: float):
    half = int(np.ceil(radius * _RING))
    v, u = np.mgrid[-half:half + 1, -half:half + 1].astype(np.float32)
    dist = np.hypot(u, v)
    ring = (dist > radius * _FEATHER) & (dist <= radius * _RING)
    return half, u, v, dist, ring


def _inside(shape, cx: int, cy: int, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Which pixels of the square are really in the photo, not repeated edges."""
    x, y = u + cx, v + cy
    return (x >= 0) & (x < shape[1]) & (y >= 0) & (y < shape[0])


def _plane_fit(diff: np.ndarray, u: np.ndarray, v: np.ndarray, ring: np.ndarray) -> np.ndarray:
    """Smoothly varying correction that matches the source patch to the
    surroundings of the spot (handles gradients in sky or backdrop)."""
    basis = np.stack([np.ones(ring.sum()), u[ring], v[ring]], axis=1)
    coef = np.linalg.lstsq(basis, diff[ring], rcond=None)[0]
    return coef[0] + u[..., None] * coef[1] + v[..., None] * coef[2]


def spot_pixels(spot: dict, shape) -> tuple[int, int, float]:
    h, w = shape[:2]
    return int(round(spot["x"] * w)), int(round(spot["y"] * h)), max(2.0, spot["r"] * max(h, w))


def choose_source(img: np.ndarray, x: float, y: float, r: float, others: list | None = None) -> tuple[float, float]:
    """Pick a nearby clean patch to heal from. All values are fractions: x of the
    width, y of the height, r of the longer side."""
    h, w = img.shape[:2]
    cx, cy, radius = spot_pixels({"x": x, "y": y, "r": r}, img.shape)
    half, u, v, dist, ring = _geometry(radius)
    target = _patch(img, cx, cy, half)
    ring = ring & _inside(img.shape, cx, cy, u, v)
    inner = dist <= radius * _FEATHER
    best, best_score = None, None
    for distance in (2.7, 3.6, 5.0):
        for angle in np.arange(16) * (2 * np.pi / 16):
            sx = int(round(cx + np.cos(angle) * radius * distance))
            sy = int(round(cy + np.sin(angle) * radius * distance))
            margin = radius * _FEATHER
            if not (margin <= sx < w - margin and margin <= sy < h - margin):
                continue
            if any(np.hypot(sx - ox, sy - oy) < radius * _FEATHER + orad
                   for ox, oy, orad in (spot_pixels(s, img.shape) for s in others or [])):
                continue
            source = _patch(img, sx, sy, half)
            residual = (target - source - _plane_fit(target - source, u, v, ring))[ring]
            busier = max(0.0, float(source[inner].std()) - float(target[ring].std()))
            score = float((residual ** 2).mean()) + busier ** 2
            if best_score is None or score < best_score:
                best, best_score = (sx / w, sy / h), score
    if best is None:
        raise ValueError("No room nearby to heal from - try a smaller size")
    return best


def spot_removal(img: np.ndarray, spots: list | None = None) -> np.ndarray:
    """Each spot: x, y (where), sx, sy (copy from), r. Fractions as above."""
    if not spots:
        return img
    out = img.astype(np.float32).copy()
    h, w = out.shape[:2]
    for spot in spots:
        cx, cy, radius = spot_pixels(spot, out.shape)
        half, u, v, dist, ring = _geometry(radius)
        target = _patch(out, cx, cy, half)
        source = _patch(out, int(round(spot["sx"] * w)), int(round(spot["sy"] * h)), half)
        healed = source + _plane_fit(target - source, u, v, ring & _inside(out.shape, cx, cy, u, v))
        alpha = np.clip((radius * _FEATHER - dist) / (radius * (_FEATHER - 1.0)), 0.0, 1.0)[..., None]
        blended = np.clip(target * (1.0 - alpha) + healed * alpha, 0.0, 1.0)
        top, left = cy - half, cx - half
        y0, y1 = max(0, top), min(h, cy + half + 1)
        x0, x1 = max(0, left), min(w, cx + half + 1)
        out[y0:y1, x0:x1] = blended[y0 - top:y1 - top, x0 - left:x1 - left]
    return out


# ---- lens correction ----
def lens_correction(img: np.ndarray, distortion: float = 0.0, vignetting: float = 0.0,
                    red_cyan: float = 0.0, blue_yellow: float = 0.0) -> np.ndarray:
    """All -100..100, set by eye (no lens profiles).
    distortion: positive straightens bulging (barrel) lines, negative pinched
      (pincushion) ones. The frame is kept filled.
    vignetting: positive brightens the corners, negative darkens them.
    red_cyan, blue_yellow: rescale that channel very slightly to close colour
      fringes towards the corners."""
    if not (distortion or vignetting or red_cyan or blue_yellow):
        return img
    img = img.astype(np.float32)
    h, w = img.shape[:2]
    cx, cy = (w - 1) / 2.0, (h - 1) / 2.0
    half_diagonal = np.hypot(cx, cy)
    x = (np.arange(w, dtype=np.float32) - cx)[None, :]
    y = (np.arange(h, dtype=np.float32) - cy)[:, None]

    if vignetting:  # light falloff belongs to the frame as shot, so before any warp
        r2 = (x * x + y * y) / half_diagonal ** 2
        img = np.clip(img * np.maximum(0.2, 1.0 + vignetting / 100.0 * 0.8 * r2)[..., None], 0.0, 1.0)
    if not (distortion or red_cyan or blue_yellow):
        return img

    k = distortion / 100.0 * 0.15
    scale = 1.0
    if k < 0:  # corners would sample outside the frame: zoom in until they just fit
        low, high = 0.5, 1.0
        for _ in range(40):
            scale = (low + high) / 2.0
            low, high = (scale, high) if scale * (1.0 - k * scale * scale) < 1.0 else (low, scale)
    r2 = (x * x + y * y) * (scale / half_diagonal) ** 2
    factor = (scale * (1.0 - k * r2)).astype(np.float32)

    out = np.empty_like(img)
    for c, fringe in enumerate((red_cyan, 0.0, blue_yellow)):
        f = factor * (1.0 + fringe / 100.0 * 0.004)
        out[..., c] = cv2.remap(img[..., c], (cx + x * f).astype(np.float32), (cy + y * f).astype(np.float32),
                                cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE if not distortion else cv2.BORDER_CONSTANT)
    return out
