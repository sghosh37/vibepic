# Copyright (C) 2026 Suman Ghosh
# SPDX-License-Identifier: GPL-3.0-only

"""
Focus stacking: merge frames of one scene, each focused at a different depth,
into a single image with everything sharp.

Two stages:
1. Align. Changing focus shifts and slightly rescales the picture ("focus
   breathing"), and handheld frames move too. Each frame is registered to its
   neighbour (neighbours look most alike) with an affine ECC fit, and the fits
   are chained back to the middle frame.
2. Merge. Laplacian pyramid fusion: at every scale and position keep the detail
   from whichever frame has the most local contrast there; average the coarsest
   level. Frames are processed one at a time, so memory does not grow with the
   number of frames.
"""
from __future__ import annotations

import cv2
import numpy as np

_ALIGN_MAX_DIM = 1200
_BASE_MIN_DIM = 32
_MIN_CORRELATION = 0.3  # below this the fit is not believable
# Heavy pre-smoothing: frames differ in exactly the fine detail, which would
# otherwise bias the fit.
_ECC_SMOOTHING = 21


def _align_gray(img: np.ndarray, scale: float) -> np.ndarray:
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    if scale < 1.0:
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return gray


def _fit_affine(template: np.ndarray, moving: np.ndarray) -> np.ndarray | None:
    """3x3 matrix mapping template coordinates to moving coordinates, or None."""
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 100, 1e-6)
    # Two starting points: "barely moved" (tripod) and a phase-correlation
    # shift (handheld). Phase correlation can be wildly wrong when the frames
    # are sharp in different places, so it is only a candidate, never trusted.
    (dx, dy), _ = cv2.phaseCorrelate(template, moving)
    best_score, best = _MIN_CORRELATION, None
    for sx, sy in ((0.0, 0.0), (dx, dy)):
        warp = np.float32([[1, 0, sx], [0, 1, sy]])
        try:
            score, warp = cv2.findTransformECC(template, moving, warp, cv2.MOTION_AFFINE, criteria, None, _ECC_SMOOTHING)
        except cv2.error:
            continue
        if score > best_score:
            best_score, best = score, warp
    if best is None:
        return None
    return np.vstack([best, [0.0, 0.0, 1.0]]).astype(np.float64)


def estimate_alignment(grays: list[np.ndarray], reference: int) -> tuple[list[np.ndarray], list[int]]:
    """For each frame, the matrix mapping reference coordinates into that frame.
    Also returns the indices that could not be registered (left as their
    neighbour's transform) so the caller can warn about them."""
    matrices = [np.eye(3) for _ in grays]
    failed: list[int] = []
    order = list(range(reference + 1, len(grays))) + list(range(reference - 1, -1, -1))
    for i in order:
        neighbour = i - 1 if i > reference else i + 1
        step = _fit_affine(grays[neighbour], grays[i])
        if step is None:
            failed.append(i)
            step = np.eye(3)
        matrices[i] = step @ matrices[neighbour]
    return matrices, sorted(failed)


def _inner_rect(valid: np.ndarray) -> tuple[int, int, int, int]:
    """Shrink from the edges until no uncovered pixels remain on the border."""
    top, bottom, left, right = 0, valid.shape[0], 0, valid.shape[1]
    while bottom - top > 2 and right - left > 2:
        gaps = [
            1.0 - valid[top, left:right].mean(),
            1.0 - valid[bottom - 1, left:right].mean(),
            1.0 - valid[top:bottom, left].mean(),
            1.0 - valid[top:bottom, right - 1].mean(),
        ]
        worst = int(np.argmax(gaps))
        if gaps[worst] <= 0:
            break
        if worst == 0:
            top += 1
        elif worst == 1:
            bottom -= 1
        elif worst == 2:
            left += 1
        else:
            right -= 1
    return top, bottom, left, right


class PyramidFuser:
    """Feed aligned frames with add(); result() returns the merged image."""

    def __init__(self):
        self._details: list[np.ndarray] | None = None
        self._energy: list[np.ndarray] = []
        self._base_sum: np.ndarray | None = None
        self._count = 0

    def add(self, img: np.ndarray) -> None:
        levels = max(1, int(np.floor(np.log2(min(img.shape[:2]) / _BASE_MIN_DIM))))
        current = img
        details, energies = [], []
        for _ in range(levels):
            down = cv2.pyrDown(current)
            detail = current - cv2.pyrUp(down, dstsize=(current.shape[1], current.shape[0]))
            gray = cv2.cvtColor(detail, cv2.COLOR_RGB2GRAY)
            energies.append(cv2.GaussianBlur(gray * gray, (5, 5), 0))
            details.append(detail)
            current = down
        if self._details is None:
            self._details, self._energy, self._base_sum = details, energies, current
        else:
            for level, (detail, energy) in enumerate(zip(details, energies)):
                sharper = energy > self._energy[level]
                self._details[level][sharper] = detail[sharper]
                np.maximum(self._energy[level], energy, out=self._energy[level])
            self._base_sum += current
        self._count += 1

    def result(self) -> np.ndarray:
        if self._details is None:
            raise ValueError("No frames to merge")
        out = self._base_sum / self._count
        for detail in reversed(self._details):
            out = cv2.pyrUp(out, dstsize=(detail.shape[1], detail.shape[0])) + detail
        return np.clip(out, 0.0, 1.0).astype(np.float32)


def stack_frames(load_frame, count: int, align: bool = True, progress_cb=None) -> tuple[np.ndarray, dict]:
    """load_frame(i) -> float32 RGB [0,1]; called twice per frame when aligning
    (once small for registration, once to merge) so full-size frames are never
    all held in memory. progress_cb(done_steps, total_steps, stage)."""
    if count < 2:
        raise ValueError("Focus stacking needs at least two frames")
    total = count * (2 if align else 1) + 1
    done = 0

    def report(stage):
        if progress_cb:
            progress_cb(done, total, stage)

    shape = None
    scale = 1.0
    grays: list[np.ndarray] = []
    if align:
        for i in range(count):
            report(f"Reading frame {i + 1} of {count}")
            img = load_frame(i)
            if shape is None:
                shape = img.shape
                scale = min(1.0, _ALIGN_MAX_DIM / max(img.shape[:2]))
            elif img.shape != shape:
                raise ValueError("All frames must have the same pixel size and orientation")
            grays.append(_align_gray(img, scale))
            done += 1
        report("Aligning")
        matrices, failed = estimate_alignment(grays, count // 2)
        to_full = np.diag([1.0 / scale, 1.0 / scale, 1.0])
        matrices = [to_full @ m @ np.linalg.inv(to_full) for m in matrices]
    else:
        matrices, failed = [np.eye(3)] * count, []

    fuser = PyramidFuser()
    valid = None
    for i in range(count):
        report(f"Merging frame {i + 1} of {count}")
        img = load_frame(i)
        if shape is None:
            shape = img.shape
        elif img.shape != shape:
            raise ValueError("All frames must have the same pixel size and orientation")
        h, w = img.shape[:2]
        if valid is None:
            valid = np.ones((h, w), np.uint8)
        if align and not np.allclose(matrices[i], np.eye(3)):
            m = matrices[i][:2].astype(np.float32)
            img = cv2.warpAffine(img, m, (w, h), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP,
                                 borderMode=cv2.BORDER_REFLECT)
            covered = cv2.warpAffine(np.ones((h, w), np.uint8), m, (w, h),
                                     flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP, borderValue=0)
            valid &= covered
        fuser.add(img)
        done += 1

    report("Finishing")
    result = fuser.result()
    top, bottom, left, right = _inner_rect(valid)
    result = result[top:bottom, left:right]
    done += 1
    report("Finishing")
    return result, {"failed_alignment": failed, "crop": [top, bottom, left, right]}
