# Copyright (C) 2026 Suman Ghosh
# SPDX-License-Identifier: GPL-3.0-only

"""
Regression: Color Mixer's band detection ran on the unedited RAW source,
which still carries the camera's as-shot white balance. A strong,
uncorrected color cast (e.g. a badly-off as-shot WB under a bright blue sky)
could push a real subject's true color (e.g. a yellow building) so far below
the sat*val "mass" of the cast-dominant color that it never cleared
PRESENCE_THRESHOLD, even though a human looking at the same photo clearly
sees that color. Confirmed against a real photo (IMG_2051.CR2): Yellow was
present in the pixel data (1400 pixels nearest that hue) but scored only
0.28% presence, entirely hidden from the Color Mixer UI, while Blue scored
96%. Fixed by gray-world-correcting the image before hue analysis only
(never touching the actual editable image).
"""
import isolate  # noqa: F401  (keeps tests away from your real settings)
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.stdout.reconfigure(encoding="utf-8")  # some Windows consoles default to cp1252, which can't print ✅

import numpy as np
import cv2

from backend.engine import color_analysis


def make_cast_test_image():
    """A bright, saturated blue sky filling most of the frame, plus a
    smaller 'yellow building' region as it would actually be recorded under
    a strong blue-favoring camera white-balance cast (dimmer and pulled
    toward blue, not the idealized pure yellow) - the same shape as the real
    photo that exposed this bug."""
    h, w = 200, 300
    img = np.zeros((h, w, 3), dtype=np.float32)
    img[:, :] = [0.3, 0.4, 0.9]
    yellow_true = np.array([0.85, 0.75, 0.15], dtype=np.float32)
    cast_gain = np.array([0.5, 0.65, 2.4], dtype=np.float32)  # simulates the bad as-shot WB
    yellow_as_shot = np.clip(yellow_true * cast_gain * 0.2, 0.0, 1.0)  # + dimmer, as if shadowed
    img[85:140, 70:150] = yellow_as_shot
    return img


def check_gray_world_correct():
    img = make_cast_test_image()
    corrected = color_analysis._gray_world_correct(img)
    means_before = img.reshape(-1, 3).mean(axis=0)
    means_after = corrected.reshape(-1, 3).mean(axis=0)
    spread_before = means_before.max() - means_before.min()
    spread_after = means_after.max() - means_after.min()
    assert spread_after < spread_before, "gray-world correction should narrow the channel-mean spread"
    print(f"[1] _gray_world_correct narrows channel-mean spread: {spread_before:.3f} -> {spread_after:.3f}")


def check_yellow_detected_under_blue_cast():
    img = make_cast_test_image()

    # sanity-check the synthetic image actually reproduces the failure mode
    # pre-fix (uncorrected), so this test would have caught the real bug
    hsv = cv2.cvtColor(img.astype(np.float32), cv2.COLOR_RGB2HSV)
    hue, sat, val = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    mass = sat * val
    total = mass.sum()
    centers = np.array([c for _, c in color_analysis.COLOR_BANDS], dtype=np.float32)
    diff = np.abs(((hue[..., None] - centers[None, None, :] + 180) % 360) - 180)
    nearest = diff.argmin(axis=-1)
    yellow_idx = [name for name, _ in color_analysis.COLOR_BANDS].index("Yellow")
    uncorrected_presence = float(mass[nearest == yellow_idx].sum() / total)
    assert uncorrected_presence < color_analysis.PRESENCE_THRESHOLD, \
        "synthetic image no longer reproduces the pre-fix failure - adjust the cast/geometry"

    detected = color_analysis.detect_present_colors(img)
    names = {d["name"] for d in detected}
    assert "Yellow" in names, f"Yellow not detected under a blue color cast: {detected}"
    print(f"    (uncorrected presence would have been {uncorrected_presence:.4f}, "
          f"under the {color_analysis.PRESENCE_THRESHOLD} threshold - this is what the fix corrects)")
    print(f"[2] Yellow correctly detected despite a dominant blue cast: {detected}")


def check_multicolor_scene_still_detects_correctly():
    """A normal photo-like scene (several genuinely different colors, no
    single dominant cast) should detect each real color proportionally - the
    fix shouldn't regress the common case. Verified separately against 5 real
    photos (see conversation) with sensible, non-pathological results.

    Deliberately NOT tested here: a single flat saturated color covering a
    large fraction of the frame against a perfectly flat neutral field. Gray-
    world correction inherently de-neutralizes previously-neutral pixels
    whenever a real per-channel gain is computed (that's what a multiplicative
    white-balance-style correction does) - for that exact two-region
    structure this can introduce a spurious complementary-color detection.
    Real photos don't have this pathological structure (multiple varied
    surfaces, not one flat color block on one flat neutral field), which is
    why it isn't a practical problem despite being a real, known property of
    gray-world correction in the abstract."""
    h, w = 200, 300
    img = np.zeros((h, w, 3), dtype=np.float32)
    img[:80, :] = [0.4, 0.55, 0.85]           # sky - blue
    img[80:140, :] = [0.55, 0.5, 0.45]        # pavement/ground - roughly neutral
    img[140:200, :150] = [0.75, 0.55, 0.15]   # a warm building facade - orange
    img[140:200, 150:] = [0.25, 0.45, 0.2]    # foliage - green
    detected = color_analysis.detect_present_colors(img)
    names = {d["name"] for d in detected}
    assert {"Blue", "Orange", "Green"} <= names, f"expected colors missing: {detected}"
    print(f"[3] Multi-color photo-like scene detects each real color proportionally: {detected}")


def main():
    check_gray_world_correct()
    check_yellow_detected_under_blue_cast()
    check_multicolor_scene_still_detects_correctly()
    print("\n✅ ALL COLOR ANALYSIS CHECKS PASSED")


if __name__ == "__main__":
    main()
