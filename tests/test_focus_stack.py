# Copyright (C) 2026 Suman Ghosh
# SPDX-License-Identifier: GPL-3.0-only

"""Focus stacking on synthetic frames. Uses a temp folder only - never app state."""
import isolate  # noqa: F401  (keeps tests away from your real settings)
import os
import sys
import tempfile
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import cv2
import numpy as np

from backend.api import stacking
from backend.engine.decoder import load_image, save_image
from backend.engine.focus_stack import stack_frames

rng = np.random.default_rng(7)
H, W = 600, 900
noise = rng.random((H // 3, W // 3, 3)).astype(np.float32)
sharp = np.clip(cv2.resize(noise, (W, H), interpolation=cv2.INTER_CUBIC), 0, 1)
blurred = cv2.GaussianBlur(sharp, (0, 0), 3)

left_sharp = blurred.copy()
left_sharp[:, :W // 2] = sharp[:, :W // 2]
right_sharp = blurred.copy()
right_sharp[:, W // 2:] = sharp[:, W // 2:]


def detail(img, x0, x1):
    gray = cv2.cvtColor(img[100:500, x0:x1], cv2.COLOR_RGB2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_32F).var())


def error(img, info):
    top, bottom, left, right = info["crop"]
    return float(np.abs(img - sharp[top:bottom, left:right])[20:-20, 20:-20].mean())


# 1. Merging keeps the sharp half of each frame.
out, info = stack_frames(lambda i: [left_sharp, right_sharp][i], 2, align=False)
assert out.shape == sharp.shape
for x0, x1 in ((50, 400), (500, 850)):
    assert detail(out, x0, x1) > 0.8 * detail(sharp, x0, x1), "lost sharpness"
assert error(out, info) < 0.02
print("1. merge keeps the sharp part of each frame: OK")

# 2. A shifted, slightly rescaled and rotated frame is registered.
m = cv2.getRotationMatrix2D((W / 2, H / 2), 0.4, 1.015)
m[:, 2] += (9, -6)
moved = cv2.warpAffine(right_sharp, m, (W, H), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
aligned, info_a = stack_frames(lambda i: [left_sharp, moved][i], 2, align=True)
unaligned, info_u = stack_frames(lambda i: [left_sharp, moved][i], 2, align=False)
assert not info_a["failed_alignment"], info_a
e_a, e_u = error(aligned, info_a), error(unaligned, info_u)
# Frame 1 is the reference here, so compare against the reference's geometry.
top, bottom, left, right = info_a["crop"]
ref = cv2.warpAffine(sharp, m, (W, H), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
e_a = float(np.abs(aligned - ref[top:bottom, left:right])[20:-20, 20:-20].mean())
e_u = float(np.abs(unaligned - ref)[20:-20, 20:-20].mean())
assert e_a < 0.03 and e_a < 0.6 * e_u, (e_a, e_u)
assert aligned.shape[0] < H and aligned.shape[1] < W, "uncovered edges should be cropped"
print(f"2. alignment: error {e_a:.4f} vs {e_u:.4f} unaligned: OK")

# 3. Bad input is rejected.
for bad in (lambda: stack_frames(lambda i: sharp, 1),
            lambda: stack_frames(lambda i: [sharp, sharp[:100]][i], 2)):
    try:
        bad()
        raise AssertionError("expected ValueError")
    except ValueError:
        pass
print("3. rejects one frame and mismatched sizes: OK")

with tempfile.TemporaryDirectory() as tmp:
    paths = [os.path.join(tmp, n) for n in ("b.png", "a.png")]
    save_image(left_sharp, paths[1])
    save_image(right_sharp, paths[0])

    # 4. The job writes a real 16-bit TIFF that loads back at full precision.
    out_path = os.path.join(tmp, "out.tif")
    assert stacking.start(paths, out_path, align=False)["frames"] == ["a.png", "b.png"]
    while stacking.progress()["status"] == "running":
        time.sleep(0.05)
    job = stacking.progress()
    assert job["status"] == "done", job
    assert job["preview_b64"] and job["single_b64"]
    assert cv2.imread(out_path, cv2.IMREAD_UNCHANGED).dtype == np.uint16
    loaded = load_image(out_path)
    levels = len(np.unique(loaded))
    assert loaded.dtype == np.float32 and loaded.max() <= 1.0 and levels > 1000, levels
    print(f"4. job saves 16-bit TIFF, reloaded with {levels} levels: OK")

    # 5. It refuses to overwrite a source frame.
    try:
        stacking.start(paths, paths[0])
        raise AssertionError("expected ValueError")
    except ValueError:
        pass
    print("5. never overwrites a source frame: OK")

print("All focus stack tests passed.")
