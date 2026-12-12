# Copyright (C) 2026 Suman Ghosh
# SPDX-License-Identifier: GPL-3.0-only

"""
Panorama stitching, built on OpenCV's stitching components rather than the
one-call Stitcher, which only returns 8 bits.

Geometry, exposure gains and seams are worked out on small 8-bit copies. The
full-size frames are then warped one at a time and blended in 16-bit.
"""
from __future__ import annotations

import cv2
import numpy as np

PROJECTIONS = ("spherical", "cylindrical", "plane")
_WORK_PIXELS = 1.2e6   # for features and camera solving
_SEAM_PIXELS = 2.0e5   # for exposure gains and seam finding
_MATCH_CONFIDENCE = 1.0
MAX_OUTPUT_PIXELS = 150e6


def _shrink(img: np.ndarray, pixels: float) -> tuple[np.ndarray, float]:
    scale = min(1.0, float(np.sqrt(pixels / (img.shape[0] * img.shape[1]))))
    if scale < 1.0:
        img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return (np.clip(img, 0, 1) * 255).astype(np.uint8), scale


def _largest_group(count: int, matches) -> list[int]:
    """Indices of the biggest set of frames that connect to each other."""
    parent = list(range(count))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for m in matches:
        if m.src_img_idx >= 0 and m.dst_img_idx >= 0 and m.src_img_idx != m.dst_img_idx \
                and m.confidence > _MATCH_CONFIDENCE:
            parent[root(m.src_img_idx)] = root(m.dst_img_idx)
    groups: dict[int, list[int]] = {}
    for i in range(count):
        groups.setdefault(root(i), []).append(i)
    return max(groups.values(), key=len)


def _match(features):
    matcher = cv2.detail_BestOf2NearestMatcher(False, 0.3)
    matches = matcher.apply2(features)
    matcher.collectGarbage()
    return matches


def _solve_cameras(features):
    matches = _match(features)
    ok, cameras = cv2.detail_HomographyBasedEstimator().apply(features, matches, None)
    if not ok:
        raise ValueError("Could not work out how these frames overlap")
    for cam in cameras:
        cam.R = cam.R.astype(np.float32)
    adjuster = cv2.detail_BundleAdjusterRay()
    adjuster.setConfThresh(_MATCH_CONFIDENCE)
    ok, cameras = adjuster.apply(features, matches, cameras)
    if not ok:
        raise ValueError("Could not line the frames up - they may need more overlap")
    # Level the horizon (or, for a top-to-bottom sweep, the vertical axis).
    rotations = [np.copy(cam.R) for cam in cameras]
    views = np.array([r[:, 2] for r in rotations])
    spread = views.max(axis=0) - views.min(axis=0)
    kind = cv2.detail.WAVE_CORRECT_VERT if spread[1] > spread[0] else cv2.detail.WAVE_CORRECT_HORIZ
    if len(cameras) > 2:
        for cam, r in zip(cameras, cv2.detail.waveCorrect(rotations, kind)):
            cam.R = r
    return cameras


def _intrinsics(cam, scale: float) -> np.ndarray:
    k = cam.K().astype(np.float32)
    k[0, 0] *= scale
    k[1, 1] *= scale
    k[0, 2] *= scale
    k[1, 2] *= scale
    return k


def _largest_rectangle(mask: np.ndarray) -> tuple[int, int, int, int]:
    """(top, bottom, left, right) of the biggest all-true rectangle."""
    best, best_area = (0, mask.shape[0], 0, mask.shape[1]), 0
    heights = np.zeros(mask.shape[1], np.int32)
    for row in range(mask.shape[0]):
        heights = np.where(mask[row], heights + 1, 0)
        stack: list[int] = []
        column = heights.tolist() + [0]
        for col, h in enumerate(column):
            while stack and column[stack[-1]] >= h:
                height = column[stack.pop()]
                left = stack[-1] + 1 if stack else 0
                if height * (col - left) > best_area:
                    best_area = height * (col - left)
                    best = (row - height + 1, row + 1, left, col)
            stack.append(col)
    return best


def stitch(load_frame, count: int, projection: str = "spherical", crop: bool = True,
           progress_cb=None) -> tuple[np.ndarray, dict]:
    """load_frame(i) -> float32 RGB [0,1]; each frame is loaded twice, never all
    at once. Returns the panorama and {"left_out": [indices]}."""
    if count < 2:
        raise ValueError("A panorama needs at least two frames")
    if projection not in PROJECTIONS:
        raise ValueError(f"Unknown projection: {projection}")
    total = count * 2 + 2
    done = 0

    def report(stage):
        if progress_cb:
            progress_cb(done, total, stage)

    finder = cv2.SIFT_create(3000)
    features, seam_images, work_scales, seam_scales, shapes = [], [], [], [], []
    for i in range(count):
        report(f"Reading frame {i + 1} of {count}")
        img = load_frame(i)
        work, work_scale = _shrink(img, _WORK_PIXELS)
        features.append(cv2.detail.computeImageFeatures2(finder, work))
        seam, seam_scale = _shrink(img, _SEAM_PIXELS)
        seam_images.append(seam)
        work_scales.append(work_scale)
        seam_scales.append(seam_scale)
        shapes.append(img.shape[:2])
        done += 1

    report("Matching frames")
    used = _largest_group(count, _match(features))
    if len(used) < 2:
        raise ValueError("No overlapping frames found. Overlap neighbouring shots by about a third.")
    chosen = [features[i] for i in used]
    for index, f in enumerate(chosen):
        f.img_idx = index
    cameras = _solve_cameras(chosen)
    focal = float(np.median([cam.focal for cam in cameras]))
    work_scale, seam_ratio = work_scales[used[0]], seam_scales[used[0]] / work_scales[used[0]]

    # Seams and exposure gains, on small warped copies.
    warper = cv2.PyRotationWarper(projection, focal * seam_ratio)
    corners, images, masks = [], [], []
    for cam, i in zip(cameras, used):
        k, small = _intrinsics(cam, seam_ratio), seam_images[i]
        corner, warped = warper.warp(small, k, cam.R, cv2.INTER_LINEAR, cv2.BORDER_REFLECT)
        _, mask = warper.warp(np.full(small.shape[:2], 255, np.uint8), k, cam.R,
                              cv2.INTER_NEAREST, cv2.BORDER_CONSTANT)
        corners.append(corner)
        images.append(warped)
        masks.append(mask)
    compensator = cv2.detail_GainCompensator()
    compensator.feed(corners=corners, images=images, masks=masks)
    gains = [float(np.ravel(g)[0]) for g in compensator.getMatGains()]
    seams = cv2.detail_DpSeamFinder("COLOR").find([im.astype(np.float32) for im in images], corners, masks)
    seams = [s.get() if isinstance(s, cv2.UMat) else s for s in seams]

    # Full-size warp and blend.
    full_ratio = 1.0 / work_scale
    warper = cv2.PyRotationWarper(projection, focal * full_ratio)
    rois = []
    for cam, i in zip(cameras, used):
        h, w = shapes[i]
        rois.append(warper.warpRoi((w, h), _intrinsics(cam, full_ratio), cam.R))
    left = min(r[0] for r in rois)
    top = min(r[1] for r in rois)
    width = max(r[0] + r[2] for r in rois) - left
    height = max(r[1] + r[3] for r in rois) - top
    if width * height > MAX_OUTPUT_PIXELS:
        raise ValueError(f"The panorama would be {width}x{height}, too large for this computer's memory. "
                         "Try 'Half size', fewer frames, or the cylindrical projection.")

    blender = cv2.detail_MultiBandBlender()
    blender.setNumBands(int(np.clip(np.log2(max(1.0, np.sqrt(width * height) * 0.05)), 1, 7)))
    blender.prepare((left, top, width, height))
    for n, (cam, i) in enumerate(zip(cameras, used)):
        report(f"Blending frame {n + 1} of {len(used)}")
        img = load_frame(i)
        k = _intrinsics(cam, full_ratio)
        corner, warped = warper.warp(img, k, cam.R, cv2.INTER_LINEAR, cv2.BORDER_REFLECT)
        _, mask = warper.warp(np.full(img.shape[:2], 255, np.uint8), k, cam.R,
                              cv2.INTER_NEAREST, cv2.BORDER_CONSTANT)
        del img
        seam = cv2.dilate(seams[n], np.ones((3, 3), np.uint8))
        seam = cv2.resize(seam, (mask.shape[1], mask.shape[0]), interpolation=cv2.INTER_LINEAR)
        scaled = (np.clip(warped * gains[n], 0, 1) * 32767).astype(np.int16)
        blender.feed(scaled, cv2.bitwise_and(seam, mask), corner)
        del warped, scaled
        done += 1

    report("Finishing")
    blended, coverage = blender.blend(None, None)
    result = np.clip(blended.astype(np.float32) / 32767.0, 0.0, 1.0)
    del blended
    if crop:
        step = max(1, int(max(coverage.shape) / 800))
        small = cv2.resize(coverage, None, fx=1 / step, fy=1 / step, interpolation=cv2.INTER_AREA) >= 255
        t, b, l, r = _largest_rectangle(small)
        result = result[t * step:b * step, l * step:r * step]
    else:
        result[coverage == 0] = 0
    done += 2
    report("Finishing")
    return result, {"left_out": [i for i in range(count) if i not in used]}
