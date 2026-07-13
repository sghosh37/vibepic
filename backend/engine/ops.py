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


# Registry: maps op "type" string (used in sidecar JSON + Claude tool schema) to function
OP_REGISTRY = {
    "exposure": exposure,
    "white_balance": white_balance,
    "contrast": contrast,
    "saturation": saturation,
    "hue_target_adjust": hue_target_adjust,
    "recolor_masked": recolor_masked,
    "shadows_highlights": shadows_highlights,
    "sharpen": sharpen,
}
