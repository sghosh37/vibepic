# Copyright (C) 2026 Suman Ghosh
# SPDX-License-Identifier: GPL-3.0-only

"""
Validates the Radial/Elliptical mask shape: _feathered_radial_mask produces
a soft (not hard-edged) ellipse matching the given center/radii, invert
flips inside/outside AFTER blurring (symmetric edge either way), and -
critically - radial_adjust rejects a degenerate (near-zero-radius) drag on
the RAW pixel radius before ever building or inverting the mask. This is a
regression guard for a real bug a Plan-agent design review caught: checking
the final mask's max() (like local_adjust does) is NOT sufficient here,
because inverting an all-zero degenerate mask produces an all-ONE mask,
silently turning a mis-click (with Invert already on) into "adjust the
entire photo" instead of a harmless no-op. Also exercises the Session-level
integration: add_op, history labeling (including the Invert-only-changed
case), and get_mask_color_bands generalized to this shape.
"""
import isolate  # noqa: F401  (keeps tests away from your real settings)
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.stdout.reconfigure(encoding="utf-8")  # some Windows consoles default to cp1252, which can't print ✅

import numpy as np
import cv2

from backend.engine.ops import _feathered_radial_mask, radial_adjust
from backend.api import app_state
from backend.api.state import Session

TEST_DIR = os.path.join(os.path.dirname(__file__), "output", "radial_mask_test_dataroot")


def check_ellipse_mask_is_soft_and_matches_footprint():
    mask = _feathered_radial_mask(200, 200, center_x_pct=50.0, center_y_pct=50.0,
                                   radius_x_pct=20.0, radius_y_pct=20.0, feather_pct=10.0, invert=False)
    assert mask.shape == (200, 200)
    assert mask.dtype == np.float32
    assert mask[100, 100] > 0.9, f"expected the ellipse center to be fully on, got {mask[100,100]:.3f}"
    assert mask[10, 10] < 0.05, f"expected far outside the ellipse to be off, got {mask[10,10]:.3f}"
    print(f"[1] _feathered_radial_mask: center={mask[100,100]:.3f}, far-outside={mask[10,10]:.3f}")


def check_invert_flips_inside_outside_after_blur():
    forward = _feathered_radial_mask(200, 200, 50.0, 50.0, 20.0, 20.0, 10.0, invert=False)
    inverted = _feathered_radial_mask(200, 200, 50.0, 50.0, 20.0, 20.0, 10.0, invert=True)
    assert np.allclose(forward, 1.0 - inverted, atol=1e-5), \
        "invert must produce the exact algebraic inverse of the non-inverted mask"
    assert inverted[100, 100] < 0.1, "inverted mask should be OFF at the ellipse center"
    assert inverted[10, 10] > 0.9, "inverted mask should be ON far outside the ellipse"
    print("[2] _feathered_radial_mask: invert=True produces the exact algebraic inverse, applied after blur")


def check_degenerate_radius_with_invert_is_still_a_noop():
    """The exact bug the design review caught: checking the final mask's
    max() after inverting is NOT sufficient - a degenerate all-zero mask,
    once inverted, is an all-ONE mask (max()==1.0, so a max()-based guard
    would wrongly treat it as valid). radial_adjust must reject this on the
    RAW radius, before ever building or inverting the mask."""
    img = np.full((100, 100, 3), 0.3, dtype=np.float32)
    out = radial_adjust(img, center_x=50.0, center_y=50.0, radius_x=0.0, radius_y=0.0,
                         invert=True, brightness=80, exposure_stops=2.0)
    assert np.array_equal(out, img), \
        "a zero-radius drag with Invert on must be a true no-op, not silently adjust the whole photo"
    print("[3] radial_adjust: zero-radius + invert=True correctly stays a no-op (the review-caught bug)")


def check_degenerate_radius_without_invert_is_noop():
    img = np.full((100, 100, 3), 0.3, dtype=np.float32)
    out = radial_adjust(img, center_x=50.0, center_y=50.0, radius_x=0.0, radius_y=0.0,
                         invert=False, brightness=80)
    assert np.array_equal(out, img), "a zero-radius drag must be a no-op regardless of invert"
    print("[4] radial_adjust: zero-radius without invert is also a true no-op")


def check_radial_confines_adjustment_correctly():
    img = np.full((100, 100, 3), 0.3, dtype=np.float32)
    out = radial_adjust(img, center_x=50.0, center_y=50.0, radius_x=15.0, radius_y=15.0,
                         feather=5.0, exposure_stops=2.0)
    assert out[50, 50, 0] > img[50, 50, 0] + 0.1, "the ellipse center should be clearly brightened"
    assert abs(out[5, 5, 0] - img[5, 5, 0]) < 0.02, "far outside the ellipse should be essentially unchanged"
    print(f"[5] radial_adjust: center={out[50,50,0]:.3f} (brightened) vs corner={out[5,5,0]:.3f} "
          f"(unchanged) from original {img[50,50,0]:.3f}")


def check_invert_confines_adjustment_to_outside():
    img = np.full((100, 100, 3), 0.3, dtype=np.float32)
    out = radial_adjust(img, center_x=50.0, center_y=50.0, radius_x=15.0, radius_y=15.0,
                         feather=5.0, invert=True, exposure_stops=2.0)
    assert abs(out[50, 50, 0] - img[50, 50, 0]) < 0.02, "with invert, the ellipse center should be unchanged"
    assert out[5, 5, 0] > img[5, 5, 0] + 0.1, "with invert, far outside the ellipse should be brightened"
    print(f"[6] radial_adjust with invert=True: center={out[50,50,0]:.3f} (unchanged), "
          f"corner={out[5,5,0]:.3f} (brightened) - vignette-style confinement working")


def _fresh_source(name: str) -> str:
    os.makedirs(TEST_DIR, exist_ok=True)
    src_path = os.path.join(TEST_DIR, name)
    sidecar = src_path + ".editstack.json"
    for path in (src_path, sidecar):
        if os.path.exists(path):
            os.remove(path)
    img = np.full((150, 150, 3), (140, 130, 120), dtype=np.uint8)
    cv2.imwrite(src_path, img)
    return src_path


def check_session_integration():
    orig_get_data_root = app_state.get_data_root
    app_state.get_data_root = lambda: TEST_DIR
    try:
        session = Session()
        session.load(_fresh_source("radial_session.png"))
        data = session.add_op("radial_adjust", {
            "center_x": 50.0, "center_y": 50.0, "radius_x": 20.0, "radius_y": 20.0,
            "feather": 15.0, "invert": False,
            "exposure_stops": 0.5, "contrast_amount": 0, "saturation_amount": 0,
            "temp_shift": 0, "tint_shift": 0, "shadow_lift": 0, "highlight_recovery": 0,
            "sharpen_amount": 0, "brightness": 40, "color_bands": [],
        }, source_command="Mask: Radial")
        op = next(o for o in data["ops"] if o["type"] == "radial_adjust")
        assert data["history"]["entries"][-1]["label"] == "Mask: Radial"

        bands = session.get_mask_color_bands(op["id"])
        assert "bands" in bands, f"expected a bands response for a radial mask, got {bands}"

        # Toggling ONLY invert (no tone slider change) should produce a
        # field-specific label, exercising the radial-only FIELD_LABELS entry.
        updated = session.update_op_params(op["id"], {"invert": True})
        assert updated["history"]["entries"][-1]["label"] == "Mask: Radial: Invert", \
            f"expected an Invert-specific update label, got {updated['history']['entries'][-1]['label']}"

        updated2 = session.update_op_params(op["id"], {"exposure_stops": 0.9})
        assert updated2["history"]["entries"][-1]["label"] == "Mask: Radial: Exposure"
        print("[7] Session integration: add_op/history label/get_mask_color_bands/update_op_params "
              "(including the Invert-only label) all work correctly for radial_adjust")
    finally:
        app_state.get_data_root = orig_get_data_root


def main():
    check_ellipse_mask_is_soft_and_matches_footprint()
    check_invert_flips_inside_outside_after_blur()
    check_degenerate_radius_with_invert_is_still_a_noop()
    check_degenerate_radius_without_invert_is_noop()
    check_radial_confines_adjustment_correctly()
    check_invert_confines_adjustment_to_outside()
    check_session_integration()
    print("\n✅ ALL RADIAL MASK CHECKS PASSED")


if __name__ == "__main__":
    main()
