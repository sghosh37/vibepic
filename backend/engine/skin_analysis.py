# Copyright (C) 2026 Suman Ghosh
# SPDX-License-Identifier: GPL-3.0-only

"""
Lightweight portrait-region detection for local skin/lip tone controls.

This deliberately avoids heavyweight model dependencies. It uses analysis-only
gray-world correction, broad YCrCb/HSV skin thresholds, connected components,
and a lower-blob lip heuristic. Results are soft masks in the decoded image's
current resolution.
"""
from __future__ import annotations

import cv2
import numpy as np


MIN_COMPONENT_AREA_FRAC = 0.003
MAX_ANALYSIS_DIM = 900


def _gray_world_correct(img: np.ndarray) -> np.ndarray:
    means = img.reshape(-1, 3).mean(axis=0)
    gray = means.mean()
    gains = gray / np.clip(means, 1e-6, None)
    return np.clip(img * gains[None, None, :], 0.0, 1.0)


def _soften_mask(mask: np.ndarray, blur_sigma: float = 3.0) -> np.ndarray:
    mask_u8 = (mask.astype(np.uint8) * 255)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    mask_u8 = cv2.morphologyEx(mask_u8, cv2.MORPH_OPEN, kernel)
    mask_u8 = cv2.morphologyEx(mask_u8, cv2.MORPH_CLOSE, kernel)
    soft = cv2.GaussianBlur(mask_u8.astype(np.float32) / 255.0, (0, 0), blur_sigma)
    return np.clip(soft, 0.0, 1.0).astype(np.float32)


def _skin_candidate_mask(img: np.ndarray) -> np.ndarray:
    corrected = _gray_world_correct(img)
    rgb8 = np.clip(corrected * 255.0, 0, 255).astype(np.uint8)
    ycrcb = cv2.cvtColor(rgb8, cv2.COLOR_RGB2YCrCb)
    hsv = cv2.cvtColor(corrected.astype(np.float32), cv2.COLOR_RGB2HSV)

    y = ycrcb[..., 0]
    cr = ycrcb[..., 1]
    cb = ycrcb[..., 2]
    hue = hsv[..., 0]
    sat = hsv[..., 1]
    val = hsv[..., 2]

    # Broad, inclusive human-skin chroma gate, refined by moderate HSV color.
    ycrcb_mask = (y > 25) & (cr >= 130) & (cr <= 180) & (cb >= 75) & (cb <= 145)
    warm_hue = (hue <= 55) | (hue >= 340)
    hsv_mask = warm_hue & (sat >= 0.08) & (sat <= 0.78) & (val >= 0.12)
    return ycrcb_mask & hsv_mask


def _lip_mask_for_component(img: np.ndarray, component: np.ndarray) -> np.ndarray:
    ys, xs = np.where(component)
    if ys.size == 0:
        return np.zeros(component.shape, dtype=np.float32)

    y0, y1 = int(ys.min()), int(ys.max())
    x0, x1 = int(xs.min()), int(xs.max())
    h = max(1, y1 - y0 + 1)
    w = max(1, x1 - x0 + 1)

    lower = np.zeros(component.shape, dtype=bool)
    lower_start = y0 + int(h * 0.45)
    lower[lower_start:y1 + 1, x0:x1 + 1] = True

    corrected = _gray_world_correct(img)
    hsv = cv2.cvtColor(corrected.astype(np.float32), cv2.COLOR_RGB2HSV)
    hue = hsv[..., 0]
    sat = hsv[..., 1]
    val = hsv[..., 2]

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))
    face_roi = cv2.dilate(component.astype(np.uint8), kernel).astype(bool)
    red_pink = ((hue <= 22) | (hue >= 335)) & (sat >= 0.18) & (val >= 0.10)
    lip = face_roi & lower & red_pink

    min_lip_area = max(12, int(0.01 * h * w))
    if int(lip.sum()) < min_lip_area:
        return np.zeros(component.shape, dtype=np.float32)
    return _soften_mask(lip, blur_sigma=2.0)


def _resize_mask(mask: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    h, w = shape
    if mask.shape[:2] == (h, w):
        return mask.astype(np.float32)
    return cv2.resize(mask.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)


def detect_skin_regions(img: np.ndarray) -> tuple[list[dict], dict[str, np.ndarray]]:
    """Return region metadata and masks keyed by region id.

    Region ids are stable within one detection result: all_skin, all_lips,
    person_1_skin, person_1_lips, etc.
    """
    source_h, source_w = img.shape[:2]
    scale = min(1.0, MAX_ANALYSIS_DIM / max(source_h, source_w))
    analysis_img = img
    if scale < 1.0:
        analysis_img = cv2.resize(
            img, (max(1, int(source_w * scale)), max(1, int(source_h * scale))),
            interpolation=cv2.INTER_AREA,
        )

    raw_skin = _skin_candidate_mask(analysis_img)
    skin_soft = _soften_mask(raw_skin)
    binary = skin_soft >= 0.25

    # Group into "people" using a heavily dilated copy of the mask, not the
    # raw mask itself - strong directional lighting routinely splits ONE face
    # into several disconnected skin-colored islands (a shadowed cheek vs a
    # lit forehead, an ear cut off by hair, etc.), which connectedComponents
    # on the undilated mask would otherwise count as separate "people". The
    # dilation radius scales with the analysis image size so a tight
    # close-up portrait and a wide group shot both bridge real within-face
    # gaps without merging genuinely separate people standing apart. Each
    # region's actual mask (below) is intersected back with the real,
    # undilated mask - this dilation only affects grouping, never which
    # pixels get edited.
    ah, aw = binary.shape[:2]
    cluster_ksize = max(15, int(round(min(ah, aw) * 0.08))) | 1  # odd, floor 15px
    cluster_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (cluster_ksize, cluster_ksize))
    cluster_binary = cv2.dilate(binary.astype(np.uint8), cluster_kernel)

    num_labels, labels, _stats, _centroids = cv2.connectedComponentsWithStats(cluster_binary, 8)
    min_area = max(20, int(MIN_COMPONENT_AREA_FRAC * binary.shape[0] * binary.shape[1]))

    components = []
    for label in range(1, num_labels):
        real_area = int(((labels == label) & binary).sum())  # real skin pixels, not dilated area
        if real_area >= min_area:
            components.append((label, real_area))
    components.sort(key=lambda item: item[1], reverse=True)

    regions: list[dict] = []
    masks: dict[str, np.ndarray] = {}
    skin_parts = []
    lip_parts = []

    for index, (label, area) in enumerate(components, start=1):
        component_binary = (labels == label) & binary  # real skin pixels in this cluster only
        component_soft = skin_soft * component_binary.astype(np.float32)
        component_soft = _resize_mask(component_soft, (source_h, source_w))
        component_soft = np.clip(component_soft, 0.0, 1.0).astype(np.float32)

        skin_id = f"person_{index}_skin"
        masks[skin_id] = component_soft
        skin_parts.append(component_soft)
        regions.append({
            "id": skin_id,
            "label": f"Person {index} Skin",
            "kind": "skin",
            "group": "person",
            "coverage": float((component_soft > 0.2).sum() / (source_h * source_w)),
        })

        lip_soft = _lip_mask_for_component(analysis_img, component_binary)
        lip_soft = _resize_mask(lip_soft, (source_h, source_w))
        if float(lip_soft.max(initial=0.0)) > 0.0:
            lip_id = f"person_{index}_lips"
            masks[lip_id] = lip_soft
            lip_parts.append(lip_soft)
            regions.append({
                "id": lip_id,
                "label": f"Person {index} Lips",
                "kind": "lips",
                "group": "person",
                "coverage": float((lip_soft > 0.2).sum() / (source_h * source_w)),
            })

    if skin_parts:
        masks["all_skin"] = np.clip(np.maximum.reduce(skin_parts), 0.0, 1.0).astype(np.float32)
        regions.insert(0, {
            "id": "all_skin",
            "label": "All Skin",
            "kind": "skin",
            "group": "all",
            "coverage": float((masks["all_skin"] > 0.2).sum() / (source_h * source_w)),
        })
    if lip_parts:
        insert_at = 1 if regions and regions[0]["id"] == "all_skin" else 0
        masks["all_lips"] = np.clip(np.maximum.reduce(lip_parts), 0.0, 1.0).astype(np.float32)
        regions.insert(insert_at, {
            "id": "all_lips",
            "label": "All Lips",
            "kind": "lips",
            "group": "all",
            "coverage": float((masks["all_lips"] > 0.2).sum() / (source_h * source_w)),
        })

    return regions, masks
