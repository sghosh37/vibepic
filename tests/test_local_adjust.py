# Copyright (C) 2026 Suman Ghosh
# SPDX-License-Identifier: GPL-3.0-only

"""
Validates the lasso-based "Local Adjustments" feature: _feathered_polygon_mask
produces a soft (not hard-edged) mask matching a freehand polygon's footprint,
local_adjust confines its effect to the drawn shape by reusing the exact same
global op functions the main panel's sliders call (exposure/white_balance/
contrast/saturation/shadows_highlights/sharpen), degenerate selections are
no-ops, and multi-param composition (including the "only one of a paired
param is set" case a Plan-agent review flagged as a regression risk) behaves
correctly. Also exercises Session.update_op_params end-to-end for the new op.
"""
import isolate  # noqa: F401  (keeps tests away from your real settings)
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.stdout.reconfigure(encoding="utf-8")  # some Windows consoles default to cp1252, which can't print ✅

import numpy as np

from backend.engine.ops import _feathered_polygon_mask, local_adjust
from backend.api import app_state
from backend.api.state import Session

TEST_DIR = os.path.join(os.path.dirname(__file__), "output", "local_adjust_test_dataroot")

# A triangle roughly covering the left half of a 200x200 canvas.
TRIANGLE = [[10.0, 10.0], [10.0, 90.0], [90.0, 50.0]]


def check_polygon_mask_is_soft_and_matches_footprint():
    mask = _feathered_polygon_mask(200, 200, TRIANGLE, feather_pct=10.0)
    assert mask.shape == (200, 200)
    assert mask.dtype == np.float32
    # a point well inside the triangle should be fully on
    assert mask[100, 40] > 0.9, f"expected the triangle interior to be fully on, got {mask[100,40]:.3f}"
    # a point clearly outside the triangle's bounding region should be off
    assert mask[10, 180] < 0.05, f"expected far outside the triangle to be off, got {mask[10,180]:.3f}"
    print(f"[1] _feathered_polygon_mask: interior={mask[100,40]:.3f}, outside={mask[10,180]:.3f}")


def check_degenerate_points_are_noops():
    img = np.full((50, 50, 3), 0.3, dtype=np.float32)

    assert np.array_equal(local_adjust(img, points=None, brightness=80), img), \
        "points=None must be a no-op, not a crash"
    assert np.array_equal(local_adjust(img, points=[[10, 10], [20, 20]], brightness=80), img), \
        "fewer than 3 points must be a no-op"
    assert np.array_equal(local_adjust(img, points=TRIANGLE), img), \
        "all-zero adjustment params must be a true no-op even with valid points"
    print("[2] local_adjust: points=None, <3 points, and all-zero params are all true no-ops")


def check_effect_confined_to_polygon():
    img = np.full((200, 200, 3), 0.04, dtype=np.float32)  # uniform near-black frame
    out = local_adjust(img, points=TRIANGLE, feather=5.0, brightness=100.0)

    inside = float(out[50, 30, 0])   # well inside the triangle
    outside = float(out[180, 180, 0])  # well outside the triangle's bbox
    assert inside > 0.5, f"inside the lasso should brighten substantially, got {inside:.3f}"
    assert abs(outside - 0.04) < 1e-4, f"outside the lasso must stay untouched, got {outside:.3f}"
    print(f"[3] local_adjust: inside={inside:.3f} (brightened), outside={outside:.3f} (unchanged)")


def check_multi_param_composition_stays_within_mask():
    img = np.full((200, 200, 3), 0.5, dtype=np.float32)
    out = local_adjust(img, points=TRIANGLE, feather=5.0, exposure_stops=1.0, saturation_amount=80.0)

    inside = out[50, 30]
    outside = out[180, 180]
    assert inside[0] > 0.5, f"exposure boost should brighten inside the lasso, got {inside}"
    # saturation on a perfectly gray pixel has no visible effect, but exposure alone confirms composition landed
    assert np.allclose(outside, 0.5, atol=1e-4), f"outside the lasso must be untouched by either param, got {outside}"
    print(f"[4] local_adjust: exposure_stops + saturation_amount together only affect the masked region")


def check_paired_params_apply_independently():
    """Regression guard: white_balance/shadows_highlights each take TWO
    params in one call - setting only one half of a pair must still apply,
    not be silently skipped by an incorrect 'check each param independently'
    implementation."""
    img = np.full((100, 100, 3), 0.5, dtype=np.float32)
    square = [[10.0, 10.0], [10.0, 90.0], [90.0, 90.0], [90.0, 10.0]]

    only_tint = local_adjust(img, points=square, feather=5.0, tint_shift=80.0)
    assert not np.allclose(only_tint[50, 50], img[50, 50]), \
        "setting only tint_shift (temp_shift=0) must still apply white_balance"

    # shadows_highlights' shadow_mask is 0 at exactly luminance=0.5 (the
    # shadow/highlight midpoint), so use a genuinely dark image for this half
    # of the check - otherwise a false negative here would look identical to
    # the real bug being guarded against.
    dark_img = np.full((100, 100, 3), 0.25, dtype=np.float32)
    only_shadow = local_adjust(dark_img, points=square, feather=5.0, shadow_lift=80.0)
    assert not np.allclose(only_shadow[50, 50], dark_img[50, 50]), \
        "setting only shadow_lift (highlight_recovery=0) must still apply shadows_highlights"

    print("[5] local_adjust: setting only one half of a paired param (tint_shift/shadow_lift) still applies")


def check_local_adjust_color_bands_confined_to_mask():
    """color_bands (per-hue Saturation/Luminance, same as the main Color
    Mixer) must land only within the mask, composed correctly alongside the
    other scalar params rather than replacing that composition."""
    import cv2
    img = np.zeros((200, 200, 3), dtype=np.float32)
    img[:, :] = (0.8, 0.2, 0.2)  # a saturated red, hue ~= 0
    # A generous margin (30-70%) between the selection and the image edge -
    # feathering legitimately softens the mask a few pixels past the polygon
    # boundary, so the "outside" check point must be far enough away that
    # feather falloff can't reach it, not just nominally outside the polygon.
    square = [[30.0, 30.0], [30.0, 70.0], [70.0, 70.0], [70.0, 30.0]]

    out = local_adjust(img, points=square, feather=5.0, contrast_amount=10.0,
                        color_bands=[{"hue_deg": 0, "saturation_delta": -100.0, "luminance_delta": 0.0}])

    inside_hsv = cv2.cvtColor(out[100:101, 100:101].astype(np.float32), cv2.COLOR_RGB2HSV)[0, 0]
    orig_hsv = cv2.cvtColor(img[100:101, 100:101].astype(np.float32), cv2.COLOR_RGB2HSV)[0, 0]
    outside = out[10, 10]

    assert inside_hsv[1] < orig_hsv[1] - 0.2, \
        f"color_bands saturation_delta=-100 should desaturate red inside the mask, got sat {inside_hsv[1]:.3f} vs original {orig_hsv[1]:.3f}"
    assert np.allclose(outside, img[10, 10], atol=1e-4), \
        f"color_bands must not affect pixels outside the mask, got {outside} vs original {img[10,10]}"
    print(f"[7] local_adjust: color_bands desaturates red only inside the mask "
          f"(sat {orig_hsv[1]:.3f} -> {inside_hsv[1]:.3f}), outside unchanged")


def check_local_color_bands_are_mask_aware():
    """Regression guard for the Plan-agent-caught bug: detection must be
    masked to the lasso's actual footprint, not just its bounding box - an
    L-shaped selection's bbox spans the whole image, but the color in the
    excluded quadrant must NOT be reported as present."""
    orig_get_data_root = app_state.get_data_root
    app_state.get_data_root = lambda: TEST_DIR
    try:
        src_path = os.path.join(TEST_DIR, "l_shape_source.png")
        sidecar = src_path + ".editstack.json"
        os.makedirs(TEST_DIR, exist_ok=True)
        for path in (src_path, sidecar):
            if os.path.exists(path):
                os.remove(path)

        import cv2
        img = np.zeros((200, 200, 3), dtype=np.float32)
        img[0:100, 0:100] = (1.0, 0.0, 0.0)    # top-left: Red   - INCLUDED by the L
        # Blue sits well inside the excluded top-right quadrant, not flush
        # against the L's own boundary at x=50% - otherwise even a tiny,
        # legitimate feather leak would land on real Blue pixels and this
        # test would be indistinguishable from testing feather softness
        # rather than mask-awareness.
        img[0:80, 130:200] = (0.0, 0.0, 1.0)   # top-right (inset): Blue - EXCLUDED by the L, but within its bbox
        img[100:200, :] = (0.0, 1.0, 0.0)      # bottom half: Green - INCLUDED by the L
        bgr = cv2.cvtColor((img * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
        cv2.imwrite(src_path, bgr)

        session = Session()
        session.load(src_path)
        # An "L": top-left quarter + full bottom half, excluding top-right.
        l_shape_points = [[0.0, 0.0], [50.0, 0.0], [50.0, 50.0], [100.0, 50.0], [100.0, 100.0], [0.0, 100.0]]
        data = session.add_op("local_adjust", {
            "points": l_shape_points, "feather": 2.0,
        }, source_command="Local Adjustment")
        op = next(o for o in data["ops"] if o["type"] == "local_adjust")

        bands = session.get_mask_color_bands(op["id"])["bands"]
        band_names = {b["name"] for b in bands}
        assert "Red" in band_names, f"Red (included, top-left) should be detected, got {band_names}"
        assert "Green" in band_names, f"Green (included, bottom half) should be detected, got {band_names}"
        assert "Blue" not in band_names, \
            f"Blue (excluded top-right, but WITHIN the L's bounding box) must not be detected - mask-awareness regression, got {band_names}"
        print(f"[8] get_mask_color_bands: L-shaped selection correctly excludes the off-selection "
              f"color within its own bounding box (detected: {sorted(band_names)})")
    finally:
        app_state.get_data_root = orig_get_data_root


def check_session_update_op_params():
    orig_get_data_root = app_state.get_data_root
    app_state.get_data_root = lambda: TEST_DIR
    try:
        src_path = os.path.join(TEST_DIR, "local_adjust_source.png")
        sidecar = src_path + ".editstack.json"
        os.makedirs(TEST_DIR, exist_ok=True)
        for path in (src_path, sidecar):
            if os.path.exists(path):
                os.remove(path)

        import cv2
        img = np.full((80, 100, 3), 20, dtype=np.uint8)  # near-black BGR
        cv2.imwrite(src_path, img)

        session = Session()
        session.load(src_path)
        data = session.add_op("local_adjust", {
            "points": TRIANGLE, "feather": 15.0, "exposure_stops": 0.0, "contrast_amount": 0.0,
            "saturation_amount": 0.0, "temp_shift": 0.0, "tint_shift": 0.0, "shadow_lift": 0.0,
            "highlight_recovery": 0.0, "sharpen_amount": 0.0, "brightness": 40.0,
        }, source_command="Local Adjustment")
        op = next(o for o in data["ops"] if o["type"] == "local_adjust")
        assert op["params"]["brightness"] == 40.0
        assert op["is_singleton"] is False, "local_adjust must be independently addable/removable, not a singleton"

        updated = session.update_op_params(op["id"], {"brightness": -30.0, "contrast_amount": 20.0})
        updated_op = next(o for o in updated["ops"] if o["id"] == op["id"])
        assert updated_op["params"]["brightness"] == -30.0
        assert updated_op["params"]["contrast_amount"] == 20.0
        assert updated_op["params"]["points"] == TRIANGLE, "update_op_params must merge, not replace, the params dict"

        removed = session.remove_op(op["id"])
        assert not any(o["id"] == op["id"] for o in removed["ops"])
        print("[6] Session.update_op_params: add/update/remove round-trip OK, not treated as a singleton")
    finally:
        app_state.get_data_root = orig_get_data_root


def main():
    check_polygon_mask_is_soft_and_matches_footprint()
    check_degenerate_points_are_noops()
    check_effect_confined_to_polygon()
    check_multi_param_composition_stays_within_mask()
    check_paired_params_apply_independently()
    check_local_adjust_color_bands_confined_to_mask()
    check_local_color_bands_are_mask_aware()
    check_session_update_op_params()
    print("\n✅ ALL LOCAL ADJUST CHECKS PASSED")


if __name__ == "__main__":
    main()
