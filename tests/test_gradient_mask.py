# Copyright (C) 2026 Suman Ghosh
# SPDX-License-Identifier: GPL-3.0-only

"""
Validates the Linear Gradient mask shape: _linear_gradient_mask fades
correctly from point1 (0) to point2 (1) with correct clipping beyond either
endpoint, a near-zero-length drag is rejected (None) rather than dividing by
zero, linear_gradient_adjust confines its effect using that mask via the
shared _apply_masked_adjustments/MASK_BUILDERS machinery every mask shape
reuses, and reversing point1/point2 produces the exact algebraic inverse
mask (why the shape needs no separate invert flag). Also exercises the
Session-level integration: add_op, history labeling, and get_mask_color_bands
generalized to a non-Lasso shape.
"""
import isolate  # noqa: F401  (keeps tests away from your real settings)
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.stdout.reconfigure(encoding="utf-8")  # some Windows consoles default to cp1252, which can't print ✅

import numpy as np
import cv2

from backend.engine.ops import _linear_gradient_mask, linear_gradient_adjust
from backend.api import app_state
from backend.api.state import Session

TEST_DIR = os.path.join(os.path.dirname(__file__), "output", "gradient_mask_test_dataroot")


def check_gradient_fades_correctly_with_clipping():
    # A horizontal drag across a 200x200 canvas, left to right.
    mask = _linear_gradient_mask(200, 200, [20.0, 50.0], [80.0, 50.0])
    assert mask.shape == (200, 200)
    assert mask.dtype == np.float32
    assert mask[100, 40] < 0.05, f"expected near point1 to be ~0, got {mask[100,40]:.3f}"
    assert mask[100, 160] > 0.95, f"expected near point2 to be ~1, got {mask[100,160]:.3f}"
    assert 0.45 < mask[100, 100] < 0.55, f"expected the midpoint to be ~0.5, got {mask[100,100]:.3f}"
    # beyond either endpoint, the value stays clipped rather than continuing
    # to extrapolate past 0/1.
    assert mask[100, 0] == 0.0, f"expected before point1 to clip at 0, got {mask[100,0]:.3f}"
    assert mask[100, 199] == 1.0, f"expected past point2 to clip at 1, got {mask[100,199]:.3f}"
    print(f"[1] _linear_gradient_mask: point1={mask[100,40]:.3f}, mid={mask[100,100]:.3f}, "
          f"point2={mask[100,160]:.3f}, correctly clipped beyond both ends")


def check_zero_length_drag_returns_none():
    mask = _linear_gradient_mask(200, 200, [50.0, 50.0], [50.0, 50.0])
    assert mask is None, "a zero-length drag must return None, not divide by zero into NaN/Inf"
    # a near-zero (sub-pixel) drag must also be rejected, not just exact equality
    mask2 = _linear_gradient_mask(200, 200, [50.0, 50.0], [50.05, 50.0])
    assert mask2 is None, "a near-zero-length drag must also be rejected"
    print("[2] _linear_gradient_mask: zero-length and near-zero-length drags both return None")


def check_reversed_drag_is_algebraic_inverse():
    forward = _linear_gradient_mask(200, 200, [20.0, 50.0], [80.0, 50.0])
    reversed_ = _linear_gradient_mask(200, 200, [80.0, 50.0], [20.0, 50.0])
    assert np.allclose(forward, 1.0 - reversed_, atol=1e-5), \
        "dragging the other direction must produce the exact algebraic inverse mask"
    print("[3] _linear_gradient_mask: reversing point1/point2 produces the exact inverse - no invert flag needed")


def check_degenerate_params_are_noops():
    img = np.full((50, 50, 3), 0.3, dtype=np.float32)
    assert np.array_equal(linear_gradient_adjust(img, point1=None, point2=[80, 50], brightness=80), img), \
        "point1=None must be a no-op, not a crash"
    assert np.array_equal(linear_gradient_adjust(img, point1=[20, 50], point2=None, brightness=80), img), \
        "point2=None must be a no-op, not a crash"
    assert np.array_equal(linear_gradient_adjust(img, point1=[50, 50], point2=[50, 50], brightness=80), img), \
        "a zero-length drag must be a no-op, not crash on the None mask"
    print("[4] linear_gradient_adjust: missing points and a zero-length drag are all true no-ops")


def check_gradient_confines_adjustment_correctly():
    img = np.full((100, 100, 3), 0.3, dtype=np.float32)
    out = linear_gradient_adjust(img, point1=[10.0, 50.0], point2=[90.0, 50.0], exposure_stops=2.0)
    assert out[50, 5, 0] < img[50, 5, 0] + 0.02, "near point1 (mask~0) should be essentially unchanged"
    assert out[50, 95, 0] > img[50, 95, 0] + 0.1, "near point2 (mask~1) should be clearly brightened"
    print(f"[5] linear_gradient_adjust: near point1={out[50,5,0]:.3f} (unchanged), "
          f"near point2={out[50,95,0]:.3f} (brightened) vs original {img[50,5,0]:.3f}")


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
        session.load(_fresh_source("gradient_session.png"))
        data = session.add_op("linear_gradient_adjust", {
            "point1": [10.0, 10.0], "point2": [90.0, 90.0],
            "exposure_stops": 0.5, "contrast_amount": 0, "saturation_amount": 0,
            "temp_shift": 0, "tint_shift": 0, "shadow_lift": 0, "highlight_recovery": 0,
            "sharpen_amount": 0, "brightness": 40, "color_bands": [],
        }, source_command="Mask: Gradient")
        op = next(o for o in data["ops"] if o["type"] == "linear_gradient_adjust")
        assert data["history"]["entries"][-1]["label"] == "Mask: Gradient"

        # get_mask_color_bands (renamed/generalized in Phase 1) must work for
        # this shape too, not just Lasso - it dispatches via MASK_BUILDERS.
        bands = session.get_mask_color_bands(op["id"])
        assert "bands" in bands, f"expected a bands response for a gradient mask, got {bands}"

        updated = session.update_op_params(op["id"], {"exposure_stops": 0.9})
        assert updated["history"]["entries"][-1]["label"] == "Mask: Gradient: Exposure", \
            f"expected a field-specific update label, got {updated['history']['entries'][-1]['label']}"
        print("[6] Session integration: add_op/history label/get_mask_color_bands/update_op_params "
              "all work correctly for linear_gradient_adjust")
    finally:
        app_state.get_data_root = orig_get_data_root


def main():
    check_gradient_fades_correctly_with_clipping()
    check_zero_length_drag_returns_none()
    check_reversed_drag_is_algebraic_inverse()
    check_degenerate_params_are_noops()
    check_gradient_confines_adjustment_correctly()
    check_session_integration()
    print("\n✅ ALL GRADIENT MASK CHECKS PASSED")


if __name__ == "__main__":
    main()
