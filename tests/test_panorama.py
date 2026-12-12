# Copyright (C) 2026 Suman Ghosh
# SPDX-License-Identifier: GPL-3.0-only

"""Panorama stitching on synthetic views of one textured scene."""
import isolate  # noqa: F401  (keeps tests away from your real settings)

import os
import tempfile
import time

import cv2
import numpy as np

from backend.api import stacking
from backend.engine.panorama import stitch

rng = np.random.default_rng(3)


def scene(w, h):
    img = cv2.resize(rng.random((h // 16, w // 16, 3)).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
    img = np.clip(img, 0, 1).copy()
    for _ in range(900):
        p = (int(rng.integers(0, w)), int(rng.integers(0, h)))
        color = tuple(float(c) for c in rng.random(3))
        if rng.random() < 0.5:
            cv2.circle(img, p, int(rng.integers(4, 26)), color, -1)
        else:
            cv2.rectangle(img, p, (p[0] + int(rng.integers(8, 50)), p[1] + int(rng.integers(8, 50))), color, -1)
    return img


W, H, F = 800, 600, 900.0
world = scene(2400, 1200)
K_world = np.array([[F, 0, 1200], [0, F, 600], [0, 0, 1]])
K = np.array([[F, 0, W / 2], [0, F, H / 2], [0, 0, 1]])


def view(yaw_deg, gain=1.0):
    """What a camera turned by yaw_deg sees of the scene."""
    r = cv2.Rodrigues(np.array([0.0, np.radians(yaw_deg), 0.0]))[0]
    homography = K_world @ r @ np.linalg.inv(K)
    out = cv2.warpPerspective(world, homography, (W, H), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
    return np.clip(out * gain, 0, 1).astype(np.float32)


frames = [view(-22), view(0, gain=0.8), view(22)]
for projection in ("spherical", "cylindrical", "plane"):
    pano, info = stitch(lambda i: frames[i], 3, projection=projection)
    assert info["left_out"] == [], info
    assert pano.shape[1] > 1.8 * W and pano.shape[0] > 0.8 * H, (projection, pano.shape)
    assert (pano.sum(axis=2) == 0).mean() < 0.001, "cropped result should have no black gaps"
    print(f"1. {projection}: three views become {pano.shape[1]}x{pano.shape[0]}: OK")

# The darker middle frame should be evened out.
pano, _ = stitch(lambda i: frames[i], 3, projection="plane")
h, w = pano.shape[:2]
thirds = [pano[:, :w // 4].mean(), pano[:, 3 * w // 8:5 * w // 8].mean(), pano[:, -w // 4:].mean()]
assert max(thirds) / min(thirds) < 1.15, thirds
print("2. exposure differences are evened out: OK")

stranger = scene(W, H)
pano, info = stitch(lambda i: [frames[0], stranger, frames[1]][i], 3)
assert info["left_out"] == [1], info
print("3. an unrelated frame is left out and reported: OK")

for bad in (lambda: stitch(lambda i: frames[0], 1),
            lambda: stitch(lambda i: [frames[0], stranger][i], 2),
            lambda: stitch(lambda i: frames[i], 3, projection="cube")):
    try:
        bad()
        raise AssertionError("expected ValueError")
    except ValueError:
        pass
print("4. rejects one frame, no overlap, unknown projection: OK")

with tempfile.TemporaryDirectory() as tmp:
    paths = []
    for n, frame in enumerate(frames):
        paths.append(os.path.join(tmp, f"v{n}.png"))
        cv2.imwrite(paths[-1], cv2.cvtColor((frame * 255).astype(np.uint8), cv2.COLOR_RGB2BGR))
    out = os.path.join(tmp, "pano.tif")
    stacking.start(paths, out, mode="panorama")
    while stacking.progress()["status"] == "running":
        time.sleep(0.05)
    job = stacking.progress()
    assert job["status"] == "done" and job["left_out"] == [] and job["single_b64"] is None, job.get("message")
    saved = cv2.imread(out, cv2.IMREAD_UNCHANGED)
    assert saved.dtype == np.uint16 and len(np.unique(saved[..., 1])) > 2000
    print("5. job saves a 16-bit TIFF: OK")

print("All panorama tests passed.")
