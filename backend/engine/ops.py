# Copyright (C) 2026 Suman Ghosh
# SPDX-License-Identifier: GPL-3.0-only

"""
Core edit operations. Each op is a pure function: (image, params) -> image.
Images are float32 numpy arrays in RGB, range [0, 1], shape (H, W, 3).
Every op must be non-destructive: it never mutates the input array in place.

This is the vocabulary that both the GUI sliders AND the natural-language
command parser (Claude API) target. If you add a new adjustment, add it
here first, then expose it to the parser's tool schema.
"""
from __future__ import annotations
import numpy as np
import cv2

from .color_analysis import BAND_WIDTH_DEG


def exposure(img: np.ndarray, stops: float) -> np.ndarray:
    """Shift exposure in photographic stops. +1.0 = double the light."""
    return np.clip(img * (2.0 ** stops), 0.0, 1.0)


def white_balance(img: np.ndarray, temp_shift: float, tint_shift: float = 0.0) -> np.ndarray:
    """
    temp_shift: -100..100, negative = cooler/blue, positive = warmer/orange
    tint_shift: -100..100, negative = green, positive = magenta
    """
    out = img.copy()
    t = temp_shift / 100.0
    g = tint_shift / 100.0
    out[..., 0] = np.clip(out[..., 0] * (1.0 + 0.3 * t), 0.0, 1.0)          # R
    out[..., 2] = np.clip(out[..., 2] * (1.0 - 0.3 * t), 0.0, 1.0)          # B
    out[..., 1] = np.clip(out[..., 1] * (1.0 - 0.2 * g), 0.0, 1.0)          # G (tint)
    return out


def contrast(img: np.ndarray, amount: float) -> np.ndarray:
    """amount: -100..100. Pivots around mid-gray (0.5)."""
    factor = 1.0 + (amount / 100.0)
    return np.clip((img - 0.5) * factor + 0.5, 0.0, 1.0)


def saturation(img: np.ndarray, amount: float) -> np.ndarray:
    """amount: -100..100. Global saturation via HSV."""
    hsv = cv2.cvtColor(img.astype(np.float32), cv2.COLOR_RGB2HSV)
    hsv[..., 1] = np.clip(hsv[..., 1] * (1.0 + amount / 100.0), 0.0, 1.0)
    return np.clip(cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB), 0.0, 1.0)


def hue_target_adjust(img: np.ndarray, target_hue_deg: float, hue_width_deg: float,
                       saturation_delta: float = 0.0, luminance_delta: float = 0.0) -> np.ndarray:
    """
    Targeted color-range adjustment, e.g. "make yellow pop".
    target_hue_deg: center hue in degrees (0-360). Yellow ~60, Green ~120, Blue ~240 etc.
    hue_width_deg: how wide a band around the target hue to affect (soft falloff).
    This is the primary mechanism for color-name commands that DON'T need
    object segmentation (i.e. affects that color everywhere in the frame).
    """
    hsv = cv2.cvtColor(img.astype(np.float32), cv2.COLOR_RGB2HSV)
    hue = hsv[..., 0]  # for float32 images, OpenCV's H is already in degrees 0-360

    diff = np.abs(((hue - target_hue_deg + 180) % 360) - 180)
    weight = np.clip(1.0 - diff / hue_width_deg, 0.0, 1.0)  # 1 at center, 0 at edge

    hsv[..., 1] = np.clip(hsv[..., 1] + weight * (saturation_delta / 100.0), 0.0, 1.0)
    hsv[..., 2] = np.clip(hsv[..., 2] + weight * (luminance_delta / 100.0), 0.0, 1.0)
    return np.clip(cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB), 0.0, 1.0)


def recolor_masked(img: np.ndarray, mask: np.ndarray, target_hue_deg: float,
                    strength: float = 0.8) -> np.ndarray:
    """
    Recolor pixels within a binary mask to a target hue, preserving luminance.
    Used for object-aware commands like "make window glass green".
    mask: float32 array (H, W), values 0..1 (soft mask from segmentation).
    """
    hsv = cv2.cvtColor(img.astype(np.float32), cv2.COLOR_RGB2HSV)
    target_hue_cv = target_hue_deg  # float32 images use 0-360 degrees directly
    blend = mask * strength
    hsv[..., 0] = hsv[..., 0] * (1 - blend) + target_hue_cv * blend
    hsv[..., 1] = np.clip(hsv[..., 1] * (1 - blend) + max(hsv[..., 1].mean(), 0.4) * blend, 0, 1)
    return np.clip(cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB), 0.0, 1.0)


def _shadow_recovery_lift(img: np.ndarray, amount: float) -> np.ndarray:
    """Lift (amount > 0) or reduce (amount < 0) brightness by lerping toward a
    natural ceiling/floor rather than a flat additive offset - a flat offset
    can't meaningfully rescue a region crushed near-black by earlier edits
    (shadows/contrast/exposure), while lerping toward a target both gives
    near-black pixels a much stronger boost (they're further from the target)
    and can never blow out pixels already at or above the target."""
    if amount > 0:
        target = 0.72
        a = (amount / 100.0) * 0.85
        boost = np.maximum(0.0, (target - img) * a)
        return np.clip(img + boost, 0.0, 1.0)
    elif amount < 0:
        target = 0.12
        a = (-amount / 100.0) * 0.85
        reduction = np.maximum(0.0, (img - target) * a)
        return np.clip(img - reduction, 0.0, 1.0)
    return img


def skin_tone_adjust(img: np.ndarray, mask: np.ndarray, warmth: float = 0.0,
                     tint: float = 0.0, brightness: float = 0.0,
                     saturation_delta: float = 0.0, strength: float = 70.0) -> np.ndarray:
    """Portrait-region tone adjustment blended through a soft skin/lip mask.

    warmth/tint/brightness/saturation_delta/strength are UI-friendly -100..100
    ranges. strength is interpreted as 0..100, so users can keep a natural
    partial blend even when the region mask is confident.
    """
    if strength <= 0:
        return img

    adjusted = img.copy()
    w = warmth / 100.0
    t = tint / 100.0
    adjusted[..., 0] = np.clip(adjusted[..., 0] * (1.0 + 0.22 * w), 0.0, 1.0)
    adjusted[..., 2] = np.clip(adjusted[..., 2] * (1.0 - 0.18 * w), 0.0, 1.0)
    adjusted[..., 1] = np.clip(adjusted[..., 1] * (1.0 - 0.16 * t), 0.0, 1.0)

    if saturation_delta != 0:
        hsv = cv2.cvtColor(adjusted.astype(np.float32), cv2.COLOR_RGB2HSV)
        hsv[..., 1] = np.clip(hsv[..., 1] * (1.0 + saturation_delta / 100.0), 0.0, 1.0)
        adjusted = np.clip(cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB), 0.0, 1.0)

    adjusted = _shadow_recovery_lift(adjusted, brightness)

    blend = np.clip(mask.astype(np.float32) * (strength / 100.0), 0.0, 1.0)
    if blend.ndim == 2:
        blend = blend[..., None]
    return np.clip(img * (1.0 - blend) + adjusted * blend, 0.0, 1.0)


def shadows_highlights(img: np.ndarray, shadow_lift: float = 0.0, highlight_recovery: float = 0.0) -> np.ndarray:
    """
    shadow_lift: -100..100, positive brightens shadows
    highlight_recovery: -100..100, positive recovers/darkens highlights
    """
    luminance = img.mean(axis=-1, keepdims=True)
    shadow_mask = np.clip(1.0 - luminance * 2.0, 0.0, 1.0)      # strong in dark areas
    highlight_mask = np.clip((luminance - 0.5) * 2.0, 0.0, 1.0)  # strong in bright areas

    out = img + shadow_mask * (shadow_lift / 100.0) * 0.5
    out = out - highlight_mask * (highlight_recovery / 100.0) * 0.5
    return np.clip(out, 0.0, 1.0)


def sharpen(img: np.ndarray, amount: float) -> np.ndarray:
    """amount: 0..100. Unsharp mask."""
    if amount <= 0:
        return img
    blurred = cv2.GaussianBlur(img, (0, 0), sigmaX=2.0)
    return np.clip(img + (img - blurred) * (amount / 50.0), 0.0, 1.0)


_DENOISE_GAMMA = 2.2
_DENOISE_REF_PX = 6000.0   # long edge at which "Luminance 100" means full strength


def _smooth_keeping_edges(lum: np.ndarray, radius: int, eps: float) -> np.ndarray:
    """Guided filter (He et al.): smooths texture but keeps strong edges, so
    boosting the difference does not leave halos. The coefficients are worked
    out on a smaller copy, which is much faster and looks the same."""
    h, w = lum.shape
    step = max(1, radius // 8)
    small = cv2.resize(lum, (max(1, w // step), max(1, h // step)), interpolation=cv2.INTER_AREA)
    size = (2 * max(1, radius // step) + 1,) * 2
    mean = cv2.boxFilter(small, -1, size)
    variance = cv2.boxFilter(small * small, -1, size) - mean * mean
    a = variance / (variance + eps)
    b = mean - a * mean
    a = cv2.resize(cv2.boxFilter(a, -1, size), (w, h), interpolation=cv2.INTER_LINEAR)
    b = cv2.resize(cv2.boxFilter(b, -1, size), (w, h), interpolation=cv2.INTER_LINEAR)
    return a * lum + b


def clarity(img: np.ndarray, amount: float = 0.0) -> np.ndarray:
    """amount: -100..100. Local contrast, mostly in the mid-tones: positive gives
    texture more bite, negative softens it. The radius follows the image size,
    so the preview and the full-size export look alike."""
    if amount == 0:
        return img
    img = img.astype(np.float32)
    lum = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    radius = max(2, round(0.015 * max(lum.shape)))
    detail = lum - _smooth_keeping_edges(lum, radius, eps=0.005)
    strength = amount / 100.0 * (1.5 if amount > 0 else 0.8)
    # Leave black, white and especially dim areas alone: boosting there mostly boosts grain.
    shadows = np.clip((lum - 0.05) / 0.3, 0.0, 1.0)
    midtones = (1.0 - (2.0 * lum - 1.0) ** 4) * shadows * shadows * (3.0 - 2.0 * shadows)
    # The same shift on all three channels, so colours keep their hue.
    return np.clip(img + (strength * detail * midtones)[..., None], 0.0, 1.0)


def denoise(img: np.ndarray, luminance: float = 0.0, color: float = 0.0) -> np.ndarray:
    """Noise reduction. luminance / color: 0..100.

    Works in a gamma-encoded copy of the image (noise is roughly uniform there,
    unlike in linear light where it dominates the shadows), split into
    luminance (Y) and two colour-difference channels (Cb = B-Y, Cr = R-Y):
      - Luminance: non-local-means on Y. cv2's NLM only takes 8-bit, so we run it
        on a quantised copy and add back only the *correction*
        (denoised - quantised input) to the float Y - the image never gets
        posterised by the 8-bit round trip.
      - Color: Gaussian-smooths Cb/Cr, but only where luminance is flat - a strong
        luminance edge keeps its own colour, so colours don't bleed across edges.
    Strength is tied to resolution (a preview downscale averages noise away, so
    the same slider must act proportionally weaker on a smaller image) so the
    preview matches what the full-size export will look like. Runs first in the
    stack (see EditStack.render) so later exposure/contrast don't amplify noise."""
    luminance = float(luminance); color = float(color)
    if luminance <= 0 and color <= 0:
        return img
    h, w = img.shape[:2]
    long_side = float(max(h, w))
    res_scale = min(1.0, max(0.25, long_side / _DENOISE_REF_PX))

    g = np.power(np.clip(img.astype(np.float32), 0.0, 1.0), 1.0 / _DENOISE_GAMMA)
    r, gr, b = g[..., 0], g[..., 1], g[..., 2]
    y = 0.2126 * r + 0.7152 * gr + 0.0722 * b
    cb = b - y
    cr = r - y

    if luminance > 0:
        y8 = np.clip(np.rint(y * 255.0), 0, 255).astype(np.uint8)
        strength = (luminance / 100.0) * 30.0 * res_scale   # NLM "h", in 8-bit levels
        den = cv2.fastNlMeansDenoising(y8, None, max(0.5, strength), 5, 15)
        y = np.clip(y + (den.astype(np.float32) - y8.astype(np.float32)) / 255.0, 0.0, 1.0)

    if color > 0:
        sigma = (color / 100.0) * 0.004 * long_side + 0.5
        y_soft = cv2.GaussianBlur(y, (0, 0), max(1.0, sigma * 0.5))
        edge = np.abs(y - y_soft)
        keep_flat = np.clip(1.0 - edge / 0.06, 0.0, 1.0)     # 1 on flat areas, 0 on strong edges
        cb_s = cv2.GaussianBlur(cb, (0, 0), sigma)
        cr_s = cv2.GaussianBlur(cr, (0, 0), sigma)
        cb = keep_flat * cb_s + (1.0 - keep_flat) * cb
        cr = keep_flat * cr_s + (1.0 - keep_flat) * cr

    r2 = y + cr
    b2 = y + cb
    g2 = (y - 0.2126 * r2 - 0.0722 * b2) / 0.7152
    out = np.stack([r2, g2, b2], axis=-1)
    return np.power(np.clip(out, 0.0, 1.0), _DENOISE_GAMMA).astype(np.float32)



def _focus_mask(img: np.ndarray) -> np.ndarray:
    """Per-pixel estimate of local 'in-focus-ness', 0..1: high where the image
    already has fine, high-frequency detail (an in-focus subject), low where
    it's smooth (an out-of-focus/bokeh background or a flat surface). Uses
    local variance of a Laplacian response as the focus measure - a standard
    autofocus/focus-detection technique, since a sharp edge produces large,
    spatially-varying Laplacian values while a blurred region produces small,
    nearly-constant ones. Percentile-normalized (10th-90th) rather than
    min/max so a few extreme outlier pixels can't compress the whole mask."""
    gray = cv2.cvtColor(img.astype(np.float32), cv2.COLOR_RGB2GRAY)
    lap = cv2.Laplacian(gray, cv2.CV_32F, ksize=3)
    local_mean = cv2.blur(lap, (15, 15))
    local_sq_mean = cv2.blur(lap * lap, (15, 15))
    local_var = np.clip(local_sq_mean - local_mean * local_mean, 0.0, None)
    lo, hi = (float(x) for x in np.percentile(local_var, [10, 90]))
    mask = np.clip((local_var - lo) / max(hi - lo, 1e-6), 0.0, 1.0).astype(np.float32)
    return mask[..., None]  # broadcast over RGB channels


def focus_sharpen(img: np.ndarray, amount: float) -> np.ndarray:
    """amount: 0..100. Like sharpen(), but weighted by _focus_mask so it only
    strengthens detail that's already in focus - an out-of-focus background
    (shallow depth of field) is left alone instead of picking up sharpening
    haloes/noise it was never meant to have."""
    if amount <= 0:
        return img
    blurred = cv2.GaussianBlur(img, (0, 0), sigmaX=2.0)
    sharpened = img + (img - blurred) * (amount / 50.0)
    mask = _focus_mask(img)
    return np.clip(img + (sharpened - img) * mask, 0.0, 1.0)


def _vertical_keystone_matrix(w: float, h: float, vertical: float) -> np.ndarray:
    """Center-pivoted trapezoid correcting top/bottom convergence (e.g. a tall
    building leaning inward toward the top). Positive vertical widens the top
    edge and narrows the bottom edge, symmetrically around the canvas center."""
    v = max(-100.0, min(100.0, vertical)) / 100.0
    shift = v * w * 0.4
    half = shift / 2.0
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    dst = np.float32([[-half, 0], [w + half, 0], [w - half, h], [half, h]])
    return cv2.getPerspectiveTransform(src, dst)


def _horizontal_keystone_matrix(w: float, h: float, horizontal: float) -> np.ndarray:
    """Center-pivoted trapezoid correcting left/right convergence (e.g. a wall
    photographed at an angle). Positive horizontal widens the left edge and
    narrows the right edge, symmetrically around the canvas center - sign
    verified empirically to reduce convergence, matching _vertical_keystone_matrix's
    "positive = correction" convention (a raw derivation gave the opposite
    sign for this axis; negated here after confirming against a synthetic
    converging-lines test)."""
    hh = max(-100.0, min(100.0, horizontal)) / 100.0
    shift = -hh * h * 0.4
    half = shift / 2.0
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    dst = np.float32([[0, half], [w, -half], [w, h + half], [0, h - half]])
    return cv2.getPerspectiveTransform(src, dst)


def transform(img: np.ndarray, vertical: float = 0.0, horizontal: float = 0.0,
              rotate_deg: float = 0.0, aspect: float = 0.0, scale: float = 0.0,
              x_offset: float = 0.0, y_offset: float = 0.0) -> np.ndarray:
    """
    Combined geometric transform: keystone (perspective) correction, rotate,
    aspect stretch, scale, and pan - resampled in a single warp rather than
    chaining separate ones, to avoid compounding interpolation blur.

    vertical/horizontal: -100..100, keystone correction (see the two matrix
      helpers above) for converging verticals/horizontals from camera tilt.
    rotate_deg: rotation angle in degrees, pivoted on the canvas center.
    aspect: -90..90, stretches width vs height around the 100% baseline.
    scale: delta from neutral, matching this file's existing convention
      (0 = no change / 100%, e.g. contrast's `1.0 + amount/100.0`).
    x_offset/y_offset: -100..100, pan as a percentage of image dimension.

    Output canvas stays the same (h, w) as input - content moves/scales
    within it; exposed areas fill black. This is a live preview control, not
    a crop-to-fit.
    """
    h, w = img.shape[:2]
    cx, cy = w / 2.0, h / 2.0

    aspect_c = max(-90.0, min(90.0, aspect))
    ax = 1.0 + aspect_c / 200.0
    ay = 1.0 - aspect_c / 200.0
    s = 1.0 + scale / 100.0
    sx, sy = ax * s, ay * s
    theta = np.radians(rotate_deg)
    cos_t, sin_t = np.cos(theta), np.sin(theta)
    M_affine = np.array([
        [cos_t * sx, -sin_t * sy, 0.0],
        [sin_t * sx,  cos_t * sy, 0.0],
        [0.0, 0.0, 1.0],
    ], dtype=np.float32)
    M_affine[0, 2] = cx - M_affine[0, 0] * cx - M_affine[0, 1] * cy + (x_offset / 100.0) * w
    M_affine[1, 2] = cy - M_affine[1, 0] * cx - M_affine[1, 1] * cy + (y_offset / 100.0) * h

    M_v = _vertical_keystone_matrix(w, h, vertical)
    M_h = _horizontal_keystone_matrix(w, h, horizontal)
    # Keystone corrects the raw photo's converging lines first; rotate/aspect/
    # scale/offset reframes the corrected result afterward - keystone innermost.
    M = M_affine @ M_h @ M_v

    out = cv2.warpPerspective(img, M, (w, h), flags=cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
    return np.clip(out, 0.0, 1.0)


def crop(img: np.ndarray, left: float = 0.0, right: float = 0.0,
         top: float = 0.0, bottom: float = 0.0) -> np.ndarray:
    """Crop margins as percentages of image width/height."""
    h, w = img.shape[:2]
    left = max(0.0, min(90.0, left))
    right = max(0.0, min(90.0, right))
    top = max(0.0, min(90.0, top))
    bottom = max(0.0, min(90.0, bottom))

    if left + right >= 95.0:
        scale = 95.0 / max(left + right, 1e-6)
        left *= scale
        right *= scale
    if top + bottom >= 95.0:
        scale = 95.0 / max(top + bottom, 1e-6)
        top *= scale
        bottom *= scale

    x0 = int(round(w * left / 100.0))
    x1 = int(round(w * (1.0 - right / 100.0)))
    y0 = int(round(h * top / 100.0))
    y1 = int(round(h * (1.0 - bottom / 100.0)))
    if x1 <= x0 or y1 <= y0:
        return img
    return img[y0:y1, x0:x1].copy()


def _feathered_polygon_mask(h: int, w: int, points_pct: list, feather_pct: float) -> np.ndarray:
    """Soft freehand-lasso mask. points_pct: a list of [x_pct, y_pct] pairs
    (percentages of image width/height, same convention as crop()). cv2.fillPoly
    auto-closes the path (connects the last point back to the first), so callers
    don't need to duplicate the first point. Built as float32 and filled BEFORE
    blurring - blurring a uint8 mask truncates the soft edge back to a hard one.
    Feather scales with the polygon's own bounding-box size, not the whole
    image - otherwise a small selection on a large photo would get blurred
    almost entirely away, defeating the point of a "local" adjustment."""
    mask = np.zeros((h, w), dtype=np.float32)
    if len(points_pct) < 3:
        return mask
    pts = np.array([[px / 100.0 * w, py / 100.0 * h] for px, py in points_pct], dtype=np.float32)
    cv2.fillPoly(mask, [pts.astype(np.int32)], 1.0)

    x0, y0 = pts.min(axis=0)
    x1, y1 = pts.max(axis=0)
    sigma = max(1.0, (feather_pct / 100.0) * min(x1 - x0, y1 - y0))
    return np.clip(cv2.GaussianBlur(mask, (0, 0), sigmaX=sigma), 0.0, 1.0)


def _mask_bbox_px(mask: np.ndarray, pad: int = 20) -> tuple[int, int, int, int]:
    """Padded, clamped pixel bounding box (x0, y0, x1, y1) of a mask's nonzero
    footprint. Shared by local_adjust's own render-time crop and the local
    color-band detection in state.py, so the padding/clamping logic can't
    quietly drift apart between the two. Returns (0, 0, 0, 0) for an
    all-zero mask."""
    h, w = mask.shape[:2]
    ys, xs = np.where(mask > 1e-3)
    if ys.size == 0:
        return 0, 0, 0, 0
    y0, y1 = max(0, int(ys.min()) - pad), min(h, int(ys.max()) + 1 + pad)
    x0, x1 = max(0, int(xs.min()) - pad), min(w, int(xs.max()) + 1 + pad)
    return x0, y0, x1, y1


def _apply_masked_adjustments(img: np.ndarray, mask: np.ndarray, exposure_stops: float = 0.0,
                               contrast_amount: float = 0.0, saturation_amount: float = 0.0,
                               temp_shift: float = 0.0, tint_shift: float = 0.0,
                               shadow_lift: float = 0.0, highlight_recovery: float = 0.0,
                               sharpen_amount: float = 0.0, brightness: float = 0.0,
                               color_bands: list | None = None) -> np.ndarray:
    """Shared by every mask shape (local_adjust and friends): given an
    already-built mask, crop to its bbox, apply the same subset of the main
    panel's own adjustment functions (exposure, white balance, contrast,
    saturation, shadows/highlights, sharpen, the shadow-recovery brightness
    lift, and per-hue-band Color Mixer tweaks) used everywhere else in this
    file, and alpha-blend the result back using the mask as per-pixel
    opacity. Reuses those exact functions rather than reimplementing the
    math, so every mask shape's controls always match the main panel's
    behavior. color_bands: list of {"hue_deg", "saturation_delta",
    "luminance_delta"} dicts, same convention as the main Color Mixer's
    per-band adjustments."""
    color_bands = color_bands or []
    has_band_effect = any(b.get("saturation_delta", 0) or b.get("luminance_delta", 0) for b in color_bands)
    if (exposure_stops == 0 and contrast_amount == 0 and saturation_amount == 0 and
            temp_shift == 0 and tint_shift == 0 and shadow_lift == 0 and
            highlight_recovery == 0 and sharpen_amount == 0 and brightness == 0 and
            not has_band_effect):
        return img
    if float(mask.max(initial=0.0)) <= 0.0:
        return img

    x0, y0, x1, y1 = _mask_bbox_px(mask)
    crop_img = img[y0:y1, x0:x1]
    crop_mask = mask[y0:y1, x0:x1]

    adjusted = crop_img
    if exposure_stops != 0:
        adjusted = exposure(adjusted, exposure_stops)
    if temp_shift != 0 or tint_shift != 0:
        adjusted = white_balance(adjusted, temp_shift, tint_shift)
    if contrast_amount != 0:
        adjusted = contrast(adjusted, contrast_amount)
    if saturation_amount != 0:
        adjusted = saturation(adjusted, saturation_amount)
    for band in color_bands:
        sat_d = band.get("saturation_delta", 0)
        lum_d = band.get("luminance_delta", 0)
        if sat_d != 0 or lum_d != 0:
            adjusted = hue_target_adjust(adjusted, band["hue_deg"], BAND_WIDTH_DEG, sat_d, lum_d)
    if shadow_lift != 0 or highlight_recovery != 0:
        adjusted = shadows_highlights(adjusted, shadow_lift, highlight_recovery)
    if sharpen_amount != 0:
        adjusted = sharpen(adjusted, sharpen_amount)
    if brightness != 0:
        adjusted = _shadow_recovery_lift(adjusted, brightness)

    crop_mask3 = crop_mask[..., None]
    blended_crop = np.clip(crop_img * (1.0 - crop_mask3) + adjusted * crop_mask3, 0.0, 1.0)
    out = img.copy()
    out[y0:y1, x0:x1] = blended_crop
    return out


def local_adjust(img: np.ndarray, points: list | None = None, feather: float = 15.0,
                  **tone_kwargs) -> np.ndarray:
    """The Lasso mask shape: a user-drawn freehand region. Builds its own
    mask, then hands off to _apply_masked_adjustments for the shared math
    every mask shape reuses. points: list of [x_pct, y_pct] pairs,
    percentages of image width/height. See _apply_masked_adjustments for the
    remaining accepted kwargs (exposure_stops, contrast_amount, ...,
    color_bands)."""
    if not points or len(points) < 3:
        return img
    h, w = img.shape[:2]
    mask = _feathered_polygon_mask(h, w, points, feather)
    return _apply_masked_adjustments(img, mask, **tone_kwargs)


def _local_adjust_mask_builder(params: dict, h: int, w: int) -> np.ndarray:
    return _feathered_polygon_mask(h, w, params.get("points") or [], params.get("feather", 15.0))


def _linear_gradient_mask(h: int, w: int, point1_pct: list, point2_pct: list) -> np.ndarray | None:
    """Analytic linear-gradient mask: fades from 0 at point1 to 1 at
    point2, clipped beyond either endpoint (pixels "before" point1 stay 0,
    pixels "past" point2 stay 1). point1_pct/point2_pct: [x_pct, y_pct]
    pairs, percentages of image width/height, same convention as crop()/the
    polygon mask. Unlike the filled-shape-then-blurred masks elsewhere in
    this file, this is a true per-pixel analytic gradient - drag length IS
    the fade distance and drag direction fully encodes which side is
    adjusted, so there's no separate feather or invert parameter for this
    shape. Returns None for a degenerate (near-zero-length) drag, since the
    projection formula divides by the drag's squared length - callers MUST
    check for None before using the result, not just treat it as an
    all-zero mask (dividing by ~0 would produce NaN/Inf, not zero)."""
    p1 = np.array([point1_pct[0] / 100.0 * w, point1_pct[1] / 100.0 * h], dtype=np.float64)
    p2 = np.array([point2_pct[0] / 100.0 * w, point2_pct[1] / 100.0 * h], dtype=np.float64)
    d = p2 - p1
    len_sq = float(d[0] * d[0] + d[1] * d[1])
    if len_sq < 1.0:  # near-zero-length drag (a stray click/tap) - undefined direction, reject
        return None

    ys = np.arange(h, dtype=np.float64)[:, None]
    xs = np.arange(w, dtype=np.float64)[None, :]
    t = ((xs - p1[0]) * d[0] + (ys - p1[1]) * d[1]) / len_sq
    return np.clip(t, 0.0, 1.0).astype(np.float32)


def linear_gradient_adjust(img: np.ndarray, point1: list | None = None, point2: list | None = None,
                            **tone_kwargs) -> np.ndarray:
    """The Linear Gradient mask shape: fades an adjustment across the photo
    along a user-dragged line, from none at point1 to full strength at
    point2. Builds its own mask, then hands off to
    _apply_masked_adjustments for the shared math every mask shape reuses.
    point1/point2: [x_pct, y_pct] pairs, percentages of image width/height.
    See _apply_masked_adjustments for the remaining accepted kwargs
    (exposure_stops, contrast_amount, ..., color_bands)."""
    if not point1 or not point2:
        return img
    h, w = img.shape[:2]
    mask = _linear_gradient_mask(h, w, point1, point2)
    if mask is None:
        return img
    return _apply_masked_adjustments(img, mask, **tone_kwargs)


def _linear_gradient_mask_builder(params: dict, h: int, w: int) -> np.ndarray:
    point1, point2 = params.get("point1"), params.get("point2")
    if not point1 or not point2:
        return np.zeros((h, w), dtype=np.float32)
    mask = _linear_gradient_mask(h, w, point1, point2)
    return mask if mask is not None else np.zeros((h, w), dtype=np.float32)


def _feathered_radial_mask(h: int, w: int, center_x_pct: float, center_y_pct: float,
                            radius_x_pct: float, radius_y_pct: float, feather_pct: float,
                            invert: bool) -> np.ndarray:
    """Soft elliptical mask, axis-aligned (no rotation). center/radius are
    percentages of image width/height, same convention as the polygon and
    gradient masks. Filled hard then Gaussian-blurred with the SAME
    bbox-relative formula _feathered_polygon_mask uses (sigma scales with
    the ellipse's own diameter, `min(radius_x_px, radius_y_px) * 2`) so the
    feather knob feels consistent with the one users already learned from
    Lasso. `invert` (adjust OUTSIDE the ellipse instead of inside - a
    vignette use case that can't be achieved by just drawing differently,
    unlike Linear Gradient's direction-encodes-everything design) is
    applied AFTER blurring, so the feathered edge is symmetric either way.
    Degenerate (near-zero-radius) input must be rejected by the CALLER
    before this function ever runs - see radial_adjust - since inverting a
    degenerate all-zero mask here would produce an all-ONE mask instead of
    a harmless no-op."""
    mask = np.zeros((h, w), dtype=np.float32)
    cx, cy = int(round(center_x_pct / 100.0 * w)), int(round(center_y_pct / 100.0 * h))
    rx, ry = max(1, int(round(radius_x_pct / 100.0 * w))), max(1, int(round(radius_y_pct / 100.0 * h)))
    cv2.ellipse(mask, (cx, cy), (rx, ry), 0, 0, 360, 1.0, -1)

    sigma = max(1.0, (feather_pct / 100.0) * min(rx, ry) * 2)
    mask = np.clip(cv2.GaussianBlur(mask, (0, 0), sigmaX=sigma), 0.0, 1.0)
    if invert:
        mask = 1.0 - mask
    return mask


def radial_adjust(img: np.ndarray, center_x: float = 50.0, center_y: float = 50.0,
                   radius_x: float = 10.0, radius_y: float = 10.0, feather: float = 15.0,
                   invert: bool = False, **tone_kwargs) -> np.ndarray:
    """The Radial/Elliptical mask shape: a user-drawn axis-aligned oval,
    optionally inverted to adjust everything OUTSIDE it instead (a
    vignette). Builds its own mask, then hands off to
    _apply_masked_adjustments for the shared math every mask shape reuses.
    center_x/center_y/radius_x/radius_y: percentages of image width/height.
    See _apply_masked_adjustments for the remaining accepted kwargs
    (exposure_stops, contrast_amount, ..., color_bands).
    Degenerate (near-zero-radius) drags are rejected here, on the RAW pixel
    radius, before the mask is ever built or inverted - checking the final
    mask's max() afterward (like local_adjust does) would NOT be enough,
    because inverting an all-zero degenerate mask produces an all-ONE mask,
    silently turning a mis-click into "adjust the entire photo" instead of
    a harmless no-op."""
    h, w = img.shape[:2]
    radius_x_px = radius_x / 100.0 * w
    radius_y_px = radius_y / 100.0 * h
    if radius_x_px < 1 or radius_y_px < 1:
        return img
    mask = _feathered_radial_mask(h, w, center_x, center_y, radius_x, radius_y, feather, invert)
    return _apply_masked_adjustments(img, mask, **tone_kwargs)


def _radial_mask_builder(params: dict, h: int, w: int) -> np.ndarray:
    radius_x_px = params.get("radius_x", 10.0) / 100.0 * w
    radius_y_px = params.get("radius_y", 10.0) / 100.0 * h
    if radius_x_px < 1 or radius_y_px < 1:
        return np.zeros((h, w), dtype=np.float32)
    return _feathered_radial_mask(
        h, w, params.get("center_x", 50.0), params.get("center_y", 50.0),
        params.get("radius_x", 10.0), params.get("radius_y", 10.0),
        params.get("feather", 15.0), params.get("invert", False),
    )


def range_mask(img: np.ndarray, lum_min: float = 0.0, lum_max: float = 100.0,
               softness: float = 10.0, hue_deg: float | None = None,
               hue_width: float = 40.0, invert: bool = False) -> np.ndarray:
    """Mask chosen by the pixels themselves instead of by a drawn shape.

    Brightness: fully selected between lum_min and lum_max (0-100), fading out
    over `softness` points beyond each limit. A limit sitting at 0 or 100 has
    nothing beyond it. Colour (hue_deg not None): additionally limited to hues
    within hue_width/2 of hue_deg, fading to nothing at hue_width; greys have no
    meaningful hue and are left out. A slight blur, scaled to the image size so
    preview and export agree, stops noise from speckling the selection."""
    lum = (img[..., 0] * 0.2126 + img[..., 1] * 0.7152 + img[..., 2] * 0.0722) * 100.0
    soft = max(float(softness), 0.01)
    mask = np.clip((lum - (lum_min - soft)) / soft, 0.0, 1.0) * np.clip(((lum_max + soft) - lum) / soft, 0.0, 1.0)

    if hue_deg is not None:
        hsv = cv2.cvtColor(img.astype(np.float32), cv2.COLOR_RGB2HSV)
        distance = np.abs((hsv[..., 0] - hue_deg + 180.0) % 360.0 - 180.0)
        half = max(float(hue_width), 1.0) / 2.0
        mask *= np.clip((2.0 * half - distance) / half, 0.0, 1.0)
        mask *= np.clip((hsv[..., 1] - 0.08) / 0.12, 0.0, 1.0)
        # Saturation alone is meaningless near black (a faint tint in noise reads
        # as fully saturated), so also require a real channel difference.
        chroma = img.max(axis=-1) - img.min(axis=-1)
        mask *= np.clip((chroma - 0.03) / 0.05, 0.0, 1.0)

    mask = cv2.GaussianBlur(mask.astype(np.float32), (0, 0), sigmaX=max(0.5, max(img.shape[:2]) * 0.0008))
    mask = np.clip(mask, 0.0, 1.0)
    return 1.0 - mask if invert else mask


RANGE_MASK_KEYS = ("lum_min", "lum_max", "softness", "hue_deg", "hue_width", "invert")


def range_adjust(img: np.ndarray, lum_min: float = 0.0, lum_max: float = 100.0,
                 softness: float = 10.0, hue_deg: float | None = None,
                 hue_width: float = 40.0, invert: bool = False, **tone_kwargs) -> np.ndarray:
    """The Range mask: tone changes limited to a brightness and/or colour range.
    The selection is made from the image as it reaches this op, so it is not
    changed by this mask's own sliders."""
    mask = range_mask(img, lum_min, lum_max, softness, hue_deg, hue_width, invert)
    return _apply_masked_adjustments(img, mask, **tone_kwargs)


# Maps mask op type -> (params, h, w) -> mask, for callers that need JUST the
# mask, not a full render (e.g. state.py's per-mask Color Mixer color-band
# detection, which needs to know a mask's footprint without re-deriving the
# fill/blur logic a second time outside this file). Each mask op function
# above already builds its own mask internally too - this registry exists so
# external callers don't have to duplicate that per-shape logic themselves.
MASK_BUILDERS = {
    "local_adjust": _local_adjust_mask_builder,
    "linear_gradient_adjust": _linear_gradient_mask_builder,
    "radial_adjust": _radial_mask_builder,
}


# Registry: maps op "type" string (used in sidecar JSON + Claude tool schema) to function
CURVE_CHANNELS = ("red", "green", "blue")
_LUT_SIZE = 65536


def curve_points(points) -> list[tuple[float, float]]:
    """Clamp to [0, 1], sort by input, keep one point per input. Fewer than two
    usable points means "no curve"."""
    cleaned: dict[float, float] = {}
    for x, y in points or []:
        cleaned[round(min(1.0, max(0.0, float(x))), 4)] = min(1.0, max(0.0, float(y)))
    if len(cleaned) < 2:
        return [(0.0, 0.0), (1.0, 1.0)]
    return sorted(cleaned.items())


def curve_values(points, x: np.ndarray) -> np.ndarray:
    """Smooth curve through the points that never overshoots them (monotone
    cubic, Fritsch-Carlson). Flat before the first and after the last point.
    frontend/tabs/develop/tone-curve.js draws the same maths."""
    px, py = (np.array(v, dtype=np.float64) for v in zip(*curve_points(points)))
    h = np.diff(px)
    d = np.diff(py) / h
    m = np.concatenate([[d[0]], (d[:-1] + d[1:]) / 2.0, [d[-1]]])
    m[1:-1][d[:-1] * d[1:] <= 0] = 0.0
    for i in range(len(d)):
        if d[i] == 0:
            m[i] = m[i + 1] = 0.0
            continue
        a, b = m[i] / d[i], m[i + 1] / d[i]
        length = a * a + b * b
        if length > 9:
            m[i] = 3 * a * d[i] / np.sqrt(length)
            m[i + 1] = 3 * b * d[i] / np.sqrt(length)
    i = np.clip(np.searchsorted(px, x, side="right") - 1, 0, len(h) - 1)
    t = np.clip((x - px[i]) / h[i], 0.0, 1.0)
    t2, t3 = t * t, t * t * t
    y = ((2 * t3 - 3 * t2 + 1) * py[i] + (t3 - 2 * t2 + t) * h[i] * m[i]
         + (-2 * t3 + 3 * t2) * py[i + 1] + (t3 - t2) * h[i] * m[i + 1])
    return np.clip(y, 0.0, 1.0)


def tone_curve(img: np.ndarray, rgb=None, red=None, green=None, blue=None) -> np.ndarray:
    """Point curves. Each is a list of [input, output] pairs in [0, 1]; the rgb
    curve is applied first, then the channel's own curve."""
    identity = [(0.0, 0.0), (1.0, 1.0)]
    master = curve_points(rgb)
    channels = [curve_points(c) for c in (red, green, blue)]
    if master == identity and all(c == identity for c in channels):
        return img
    x = np.linspace(0.0, 1.0, _LUT_SIZE)
    base = x if master == identity else curve_values(master, x)
    index = (np.clip(img, 0.0, 1.0) * (_LUT_SIZE - 1) + 0.5).astype(np.uint16)
    out = np.empty_like(img)
    for c, points in enumerate(channels):
        lut = base if points == identity else curve_values(points, base)
        out[..., c] = np.take(lut.astype(np.float32), index[..., c])
    return out


OP_REGISTRY = {
    "tone_curve": tone_curve,
    "clarity": clarity,
    "exposure": exposure,
    "white_balance": white_balance,
    "contrast": contrast,
    "saturation": saturation,
    "hue_target_adjust": hue_target_adjust,
    "recolor_masked": recolor_masked,
    "skin_tone_adjust": skin_tone_adjust,
    "shadows_highlights": shadows_highlights,
    "sharpen": sharpen,
    "denoise": denoise,
    "focus_sharpen": focus_sharpen,
    "transform": transform,
    "crop": crop,
    "local_adjust": local_adjust,
    "linear_gradient_adjust": linear_gradient_adjust,
    "radial_adjust": radial_adjust,
    "range_adjust": range_adjust,
}
