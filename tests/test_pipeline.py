# Copyright (C) 2026 Suman Ghosh
# SPDX-License-Identifier: GPL-3.0-only

"""
Validates the engine end-to-end without needing a real RAW file:
generates a synthetic test image, runs it through the standard-format
decode path (same code path a .jpg/.png would take), builds an edit
stack, renders, saves the sidecar, reloads it, and re-renders to confirm
the non-destructive round-trip works.
"""
import isolate  # noqa: F401  (keeps tests away from your real settings)
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.stdout.reconfigure(encoding="utf-8")  # some Windows consoles default to cp1252, which can't print ✅

import numpy as np
import cv2

from backend.engine.decoder import load_image, save_image
from backend.engine.edit_stack import EditStack, EditOp

TEST_DIR = os.path.join(os.path.dirname(__file__), "output")
os.makedirs(TEST_DIR, exist_ok=True)


def make_synthetic_test_image(path: str):
    """A gradient + colored patches, standing in for a real photo.
    Patches use non-pure colors (all 3 channels > 0) so saturation has
    room to move in either direction - pure colors are already at max
    saturation and can't demonstrate an increase."""
    h, w = 480, 640
    img = np.zeros((h, w, 3), dtype=np.uint8)
    for y in range(h):
        img[y, :, :] = int(255 * y / h)  # vertical brightness gradient
    cv2.rectangle(img, (50, 50), (200, 200), (90, 210, 225), -1)    # muted yellow patch (BGR)
    cv2.rectangle(img, (250, 50), (400, 200), (225, 190, 110), -1)  # blue-ish "glass" patch
    cv2.rectangle(img, (450, 50), (600, 200), (90, 200, 100), -1)   # muted green patch
    cv2.imwrite(path, img)


def main():
    src_path = os.path.join(TEST_DIR, "synthetic_test.png")
    make_synthetic_test_image(src_path)
    print(f"[1] Created synthetic test image: {src_path}")

    # --- basic decode sanity check ---
    img = load_image(src_path)
    assert img.dtype == np.float32
    assert img.min() >= 0.0 and img.max() <= 1.0
    print(f"[2] Decoded OK: shape={img.shape}, dtype={img.dtype}, range=[{img.min():.3f}, {img.max():.3f}]")

    # --- build an edit stack: global exposure + targeted yellow pop ---
    stack = EditStack(src_path)
    stack.add(EditOp.new("exposure", {"stops": 0.3}, source_command="brighten a bit"))
    stack.add(EditOp.new("contrast", {"amount": 15}, source_command="add some punch"))
    stack.add(EditOp.new(
        "hue_target_adjust",
        {"target_hue_deg": 60, "hue_width_deg": 40, "saturation_delta": 40, "luminance_delta": 5},
        source_command="make yellow pop"
    ))
    print(f"[3] Built edit stack with {len(stack.ops)} ops")

    # --- render at preview res and full res ---
    preview = stack.render(max_dim=320)
    full = stack.render(max_dim=None)
    print(f"[4] Rendered preview={preview.shape}, full={full.shape}")

    out_path = os.path.join(TEST_DIR, "synthetic_test_edited.png")
    save_image(full, out_path)
    print(f"[5] Saved edited render: {out_path}")

    # --- persist + reload sidecar, confirm identical re-render (non-destructive round trip) ---
    stack.save()
    print(f"[6] Saved sidecar: {stack.sidecar_path()}")

    reloaded = EditStack.load(src_path)
    assert len(reloaded.ops) == len(stack.ops)
    re_rendered = reloaded.render(max_dim=None)
    assert np.allclose(full, re_rendered, atol=1e-5)
    print(f"[7] Reloaded sidecar and re-rendered: IDENTICAL to original render ✅")

    checks_passed = True

    # --- isolate the hue_target_adjust op alone (exclude exposure/contrast side-effects) ---
    from backend.engine.ops import hue_target_adjust
    isolated = hue_target_adjust(img, target_hue_deg=60, hue_width_deg=40,
                                  saturation_delta=40, luminance_delta=5)

    orig_yellow_sat = cv2.cvtColor(img[100:150, 100:150], cv2.COLOR_RGB2HSV)[..., 1].mean()
    edited_yellow_sat = cv2.cvtColor(isolated[100:150, 100:150], cv2.COLOR_RGB2HSV)[..., 1].mean()
    yellow_ok = edited_yellow_sat > orig_yellow_sat
    checks_passed &= yellow_ok
    print(f"[8] Yellow patch saturation (isolated op): {orig_yellow_sat:.3f} -> {edited_yellow_sat:.3f} "
          f"({'increased ✅' if yellow_ok else 'FAILED ❌'})")

    orig_blue_sat = cv2.cvtColor(img[100:150, 300:350], cv2.COLOR_RGB2HSV)[..., 1].mean()
    edited_blue_sat = cv2.cvtColor(isolated[100:150, 300:350], cv2.COLOR_RGB2HSV)[..., 1].mean()
    diff = abs(edited_blue_sat - orig_blue_sat)
    blue_ok = diff < 0.01
    checks_passed &= blue_ok
    print(f"[9] Blue patch saturation delta (isolated op): {diff:.5f} "
          f"({'correctly isolated ✅' if blue_ok else 'LEAKED into other hues ❌'})")

    # --- focus_sharpen: sharp region gets sharpened, an out-of-focus (bokeh-like)
    # region is left alone even where plain sharpen() would visibly amplify its noise ---
    from backend.engine.ops import focus_sharpen, sharpen as plain_sharpen
    fh, fw = 200, 400
    rng = np.random.default_rng(7)
    focus_img = np.zeros((fh, fw, 3), dtype=np.float32)
    checker = ((np.indices((fh, fw)).sum(axis=0) // 8) % 2).astype(np.float32)
    for c in range(3):
        focus_img[:, :, c] = checker
    focus_img = cv2.GaussianBlur(focus_img, (0, 0), sigmaX=0.6)
    focus_img[:, 250:] = cv2.GaussianBlur(focus_img[:, 250:].copy(), (0, 0), sigmaX=3.0)
    focus_img += rng.normal(0, 0.01, focus_img.shape).astype(np.float32)
    focus_img = np.clip(focus_img, 0.0, 1.0)

    plain_out = plain_sharpen(focus_img, amount=80)
    focus_out = focus_sharpen(focus_img, amount=80)
    assert focus_out.dtype == np.float32, f"focus_sharpen must preserve float32, got {focus_out.dtype}"

    plain_blur_change = float(np.abs(plain_out[:, 250:] - focus_img[:, 250:]).mean())
    focus_blur_change = float(np.abs(focus_out[:, 250:] - focus_img[:, 250:]).mean())
    focus_sharp_change = float(np.abs(focus_out[:, :150] - focus_img[:, :150]).mean())

    bokeh_protected = focus_blur_change < plain_blur_change / 5  # plain sharpen affects it far more
    subject_still_sharpened = focus_sharp_change > 0.02  # meaningfully changed, not a no-op
    checks_passed &= bokeh_protected and subject_still_sharpened
    print(f"[10] focus_sharpen: blurred bg change {focus_blur_change:.5f} vs plain sharpen's "
          f"{plain_blur_change:.5f} ({'protected ✅' if bokeh_protected else 'NOT protected ❌'}); "
          f"in-focus region change {focus_sharp_change:.5f} "
          f"({'sharpened ✅' if subject_still_sharpened else 'FAILED to sharpen ❌'})")

    if checks_passed:
        print("\n✅ ALL CHECKS PASSED — engine core is working correctly.")
    else:
        print("\n❌ SOME CHECKS FAILED — see above.")
        sys.exit(1)


if __name__ == "__main__":
    main()
