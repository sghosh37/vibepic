# Copyright (C) 2026 Suman Ghosh
# SPDX-License-Identifier: GPL-3.0-only

"""
Object removal: paint over a prop, hand or stand and fill the gap.

The fills: AI (ai_fill.py), content-aware (PatchMatch), a smooth backdrop, a
copy from a picked spot, or the same place in a second shot. What is slow or
random (the model, the search for pixels to copy) is done once, when the object
is removed, and kept with the edit, so the preview and the full-size export look
alike.

Same contract as ops.py: float32 RGB [0, 1] in and out, input never changed.
"""
from __future__ import annotations
import base64
import hashlib
import json
import os
import uuid
import zlib
import cv2
import numpy as np

from . import ai_fill
from .decoder import load_image

METHODS = ("ai", "texture", "smooth", "clone", "shot")
_PLAN_DIM = 1400          # longest side of the copy that plans are made on
_PLAN_HOLE = 25_000       # painted pixels the content-aware search works on at most
_MAX_AREA = 0.4           # of the photo, per removal
# How much gets averaged: for the colour at the edge of the gap, and for telling
# grain and texture apart from that colour.
_SIGMA = {"ai": 0.002, "smooth": 0.002, "texture": 0.012, "clone": 0.012, "shot": 0.012}
_GRAIN_SIGMA = 0.003
_NO_ROOM = "Not enough clean background around it - paint a smaller area"

_cache: dict[str, tuple] = {}  # only the pixels that were filled
_shots: dict[tuple, np.ndarray] = {}


# ---- masks ----
def _is_loop(pts: np.ndarray) -> bool:
    """A stroke drawn round something: it comes back to where it began."""
    if len(pts) < 8:
        return False
    across = float(np.hypot(*(pts.max(axis=0) - pts.min(axis=0))))
    length = float(np.hypot(*np.diff(pts, axis=0).T).sum())
    return across > 0 and length > 2 * across and float(np.hypot(*(pts[0] - pts[-1]))) < 0.25 * across


def stroke_mask(strokes: list, height: int, width: int, fill_loops: bool = True) -> np.ndarray:
    """Each stroke: pts [[x, y], ...] as fractions of width and height, r as a
    fraction of the longer side. A loop takes in what it goes round."""
    mask = np.zeros((height, width), np.uint8)
    for stroke in strokes or []:
        radius = max(1, int(round(stroke["r"] * max(height, width))))
        pts = [(int(round(x * width)), int(round(y * height))) for x, y in stroke["pts"]]
        for a, b in zip(pts, pts[1:]):
            cv2.line(mask, a, b, 1, radius * 2)
        for p in pts:
            cv2.circle(mask, p, radius, 1, -1)
        if fill_loops and _is_loop(np.array(pts, np.float64)):
            cv2.fillPoly(mask, [np.array(pts, np.int32)], 1)
    return mask.astype(bool)


def _disc(radius: int) -> np.ndarray:
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1,) * 2)


def _masks(item: dict, height: int, width: int):
    """(alpha to blend the fill with, pixels to fill, pixels to leave out)."""
    keep = stroke_mask(item.get("keep"), height, width, fill_loops=False)
    hole = stroke_mask(item["strokes"], height, width) & ~keep
    feather = max(2, int(round(0.002 * max(height, width))))
    distance = cv2.distanceTransform((~hole).astype(np.uint8), cv2.DIST_L2, 3)
    alpha = np.clip(1.0 - distance / feather, 0.0, 1.0).astype(np.float32)
    alpha[keep] = 0.0
    return alpha, alpha > 0, keep


def _box(mask: np.ndarray, pad: int) -> tuple[int, int, int, int]:
    ys, xs = np.nonzero(mask)
    return (max(0, int(ys.min()) - pad), min(mask.shape[0], int(ys.max()) + pad + 1),
            max(0, int(xs.min()) - pad), min(mask.shape[1], int(xs.max()) + pad + 1))


# ---- light and colour across the gap ----
def _membrane(values: np.ndarray, unknown: np.ndarray, ignore: np.ndarray) -> np.ndarray:
    """Fill unknown pixels like a stretched sheet held at the known ones.
    Ignored pixels, and the frame edge, don't pull on it."""
    h, w = unknown.shape
    values = values.copy()
    if not unknown.any():
        return values
    known = ~unknown & ~ignore
    if min(h, w) > 24:
        size = (w // 2, h // 2)
        weight = cv2.resize(known.astype(np.float32), size, interpolation=cv2.INTER_AREA)
        total = cv2.resize(values * known[..., None].astype(np.float32), size, interpolation=cv2.INTER_AREA)
        small_ignore = cv2.resize(ignore.astype(np.float32), size, interpolation=cv2.INTER_AREA) > 0.75
        small_known = weight > 0.2
        small = total / np.maximum(weight, 1e-6)[..., None]
        coarse = _membrane(small, ~small_known & ~small_ignore, small_ignore)
        values[unknown] = cv2.resize(coarse, (w, h), interpolation=cv2.INTER_LINEAR)[unknown]
        rounds = 40
    else:
        values[unknown] = values[known].mean(axis=0) if known.any() else 0.0
        rounds = 300
    kernel = np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]], np.float32) / 4
    valid = (~ignore).astype(np.float32)
    norm = cv2.filter2D(valid, -1, kernel, borderType=cv2.BORDER_CONSTANT)
    update = unknown & (norm > 0)
    for _ in range(rounds):
        average = cv2.filter2D(values * valid[..., None], -1, kernel, borderType=cv2.BORDER_CONSTANT)
        values[update] = average[update] / norm[update][:, None]
    return values


def _local_plane(values: np.ndarray, known: np.ndarray, sigma: float):
    """Smoothed values of the known pixels, following slopes: at every pixel a
    tilted plane is fitted to what is known nearby. (values, how much was near)."""
    h, w = known.shape
    k = known.astype(np.float32)
    x = (np.arange(w, dtype=np.float32) / sigma)[None, :] * np.ones((h, 1), np.float32)
    y = (np.arange(h, dtype=np.float32) / sigma)[:, None] * np.ones((1, w), np.float32)

    def blur(a):
        return cv2.GaussianBlur(a.astype(np.float64), (0, 0), sigma, borderType=cv2.BORDER_CONSTANT)

    n = blur(k)
    safe = np.maximum(n, 1e-12)
    mx, my = blur(k * x) / safe, blur(k * y) / safe
    cxx = blur(k * x * x) / safe - mx * mx + 0.05
    cyy = blur(k * y * y) / safe - my * my + 0.05
    cxy = blur(k * x * y) / safe - mx * my
    det = cxx * cyy - cxy * cxy
    out = np.empty(values.shape, np.float32)
    for c in range(values.shape[2]):
        v = values[..., c] * k
        mv = blur(v) / safe
        cxv = blur(v * x) / safe - mx * mv
        cyv = blur(v * y) / safe - my * mv
        a = (cyy * cxv - cxy * cyv) / det
        b = (cxx * cyv - cxy * cxv) / det
        out[..., c] = mv + a * (x - mx) + b * (y - my)
    return out, n.astype(np.float32)


def _base(values: np.ndarray, unknown: np.ndarray, ignore: np.ndarray, sigma: float):
    """(low, filled): the smooth part of the known pixels, and the same carried
    across the gap. Worked out small, as both are smooth by nature."""
    h, w = unknown.shape
    scale = min(1.0, max(2.5 / sigma, 0.02), 480 / max(h, w))
    size = (max(8, int(round(w * scale))), max(8, int(round(h * scale))))
    known = (~unknown & ~ignore).astype(np.float32)
    if not known.any():
        raise ValueError(_NO_ROOM)
    weight = cv2.resize(known, size, interpolation=cv2.INTER_AREA)
    total = cv2.resize(values * known[..., None], size, interpolation=cv2.INTER_AREA)
    small_known = weight > 0.5
    if not small_known.any():
        small_known = weight > 0
    small = total / np.maximum(weight, 1e-6)[..., None]
    low, near = _local_plane(small, small_known, max(1.0, sigma * size[0] / w))
    usable = small_known & (near > 0.02)
    skip = cv2.resize(ignore.astype(np.float32), size, interpolation=cv2.INTER_AREA) > 0.75
    filled = _membrane(low, ~usable & ~skip, skip)
    low = np.where((near > 0.02)[..., None], low, filled)
    return (cv2.resize(low.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR),
            cv2.resize(filled.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR))


def _detail(img: np.ndarray, known: np.ndarray, sigma: float) -> np.ndarray:
    """Grain and texture: each pixel less the average of the known ones round
    it, so that copying it moves no brightness or colour with it."""
    k = known.astype(np.float32)
    weight = cv2.GaussianBlur(k, (0, 0), sigma)
    low = cv2.GaussianBlur(img * k[..., None], (0, 0), sigma) / np.maximum(weight, 1e-6)[..., None]
    return np.where(known[..., None], img - low, 0.0).astype(np.float32)


def _not_backdrop(img: np.ndarray, unknown: np.ndarray, ignore: np.ndarray) -> np.ndarray:
    """Known pixels unlike the rest of what surrounds the gap, such as a bit of
    the product beside it, so that they don't tint the fill. Only when they are
    few: a second colour that covers much of the surroundings is a pattern."""
    reach = max(3, int(round(0.008 * max(unknown.shape))))
    ring = cv2.dilate(unknown.astype(np.uint8), _disc(reach)).astype(bool) & ~unknown & ~ignore
    if not ring.any():
        return np.zeros_like(unknown)
    around = img[ring]
    middle = np.median(around, axis=0)
    spread = np.median(np.abs(around - middle), axis=0)
    odd = (~unknown) & (np.abs(img - middle) > 4 * spread + 0.08).any(axis=2)
    if odd[ring].mean() > 0.25:
        return np.zeros_like(unknown)
    return cv2.dilate(odd.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool) & ~unknown


# ---- where the detail comes from ----
def _grain_offsets(unknown: np.ndarray, ignore: np.ndarray, detail: np.ndarray, light: np.ndarray,
                   seed: int) -> np.ndarray:
    """For a plain backdrop: little blocks of grain from clean places nearby.
    light: brightness of the photo, with the gap already filled in."""
    h, w = unknown.shape
    block = max(8, int(round(0.012 * max(h, w))))
    known = ~unknown & ~ignore
    whole = cv2.erode(known.astype(np.uint8), np.ones((block, block), np.uint8),
                      anchor=(0, 0), borderType=cv2.BORDER_CONSTANT, borderValue=0).astype(bool)
    y0, y1, x0, x1 = _box(unknown, max(4 * block, int(0.2 * max(h, w))))
    window = np.zeros_like(whole)
    window[y0:y1, x0:x1] = True
    ys, xs = np.nonzero(whole & window)
    if not len(ys):
        ys, xs = np.nonzero(whole)
    if not len(ys):
        raise ValueError(_NO_ROOM)
    # Take grain about as strong as what lies just beside the gap: busier blocks
    # hold edges and specks, much flatter ones (glass, deep shade) would leave a
    # smooth patch.
    strength = (detail ** 2).sum(axis=2)
    ring = known & cv2.dilate(unknown.astype(np.uint8), _disc(2 * block)).astype(bool)
    usual = float(np.median(strength[ring] if ring.any() else strength[known]))
    energy = cv2.boxFilter(strength, -1, (block, block), anchor=(0, 0))[ys, xs]
    misfit = np.abs(np.log((energy + 1e-7) / (1.5 * usual + 1e-7)))
    alike = misfit <= np.quantile(misfit, 0.3)
    ys, xs = ys[alike], xs[alike]
    level = cv2.boxFilter(light, -1, (block, block), anchor=(0, 0))
    rng = np.random.default_rng(seed)
    offsets = np.zeros((h, w, 2), np.int16)
    by0, by1, bx0, bx1 = _box(unknown, 0)
    for top in range(by0, by1, block):
        for left in range(bx0, bx1, block):
            if not unknown[top:top + block, left:left + block].any():
                continue
            gy, gx = np.mgrid[top:min(h, top + block), left:min(w, left + block)]
            # Grain is weaker in shade, so of a few random blocks take the one
            # most nearly as bright as this place, and then the nearest.
            picks = rng.integers(0, len(ys), 48)
            wanted = level[min(top, h - 1), min(left, w - 1)]
            unlike = np.abs(level[ys[picks], xs[picks]] - wanted) / (wanted + 0.02)
            far = np.hypot(ys[picks] - top, xs[picks] - left) / max(h, w)
            best = picks[np.argmin(unlike + 3.0 * far)]
            offsets[gy, gx, 0] = ys[best] - top
            offsets[gy, gx, 1] = xs[best] - left
    return offsets


_HALF = 3                 # patches compared by the content-aware fill are 7 x 7
_ROUNDS = (6, 2)          # search-and-blend passes: on the small levels, on the last


def _patch_fill(img: np.ndarray, hole: np.ndarray, avoid: np.ndarray, seed: int) -> np.ndarray:
    """Content-aware fill: PatchMatch (Barnes et al. 2009) inside coarse-to-fine
    completion (Wexler et al. 2007). Every patch touching the gap finds the clean
    patch most like it, the overlapping ones are blended, and again. Returns, for
    every pixel on or right beside the gap, the (y, x) it is to be copied from."""
    rng = np.random.default_rng(seed)
    size = 2 * _HALF + 1
    kernel = np.ones((size, size), np.uint8)
    dy, dx = np.mgrid[-_HALF:_HALF + 1, -_HALF:_HALF + 1]
    dy, dx = dy.ravel(), dx.ravel()

    def clean_centres(avoid_here):
        valid = cv2.dilate(avoid_here.astype(np.uint8), kernel) == 0  # the whole patch is clean
        valid[:_HALF], valid[-_HALF:], valid[:, :_HALF], valid[:, -_HALF:] = False, False, False, False
        return valid

    levels = [(img, hole, avoid, clean_centres(avoid))]
    if levels[0][3].sum() < 20:
        raise ValueError(_NO_ROOM)
    while len(levels) < 5:
        i, h, a, _ = levels[-1]
        if cv2.distanceTransform(h.astype(np.uint8), cv2.DIST_L2, 3).max() <= _HALF or min(h.shape) < 16 * _HALF:
            break
        half_size = (i.shape[1] // 2, i.shape[0] // 2)
        small = cv2.resize(i, half_size, interpolation=cv2.INTER_AREA)
        small_hole = cv2.resize(h.astype(np.float32), half_size, interpolation=cv2.INTER_AREA) > 0.2
        small_avoid = cv2.resize(a.astype(np.float32), half_size, interpolation=cv2.INTER_AREA) > 0.2
        valid = clean_centres(small_avoid)
        if valid.sum() < 100:  # too little left to copy from at this size
            break
        levels.append((small, small_hole, small_avoid, valid))

    field = None
    for level in range(len(levels) - 1, -1, -1):
        image, hole, _, valid = levels[level]
        h, w = hole.shape
        sources = np.argwhere(valid)
        targets = cv2.dilate(hole.astype(np.uint8), kernel) > 0
        targets[:_HALF], targets[-_HALF:], targets[:, :_HALF], targets[:, -_HALF:] = False, False, False, False
        ty, tx = np.nonzero(targets)
        index = np.full((h, w), -1)
        index[ty, tx] = np.arange(len(ty))
        current = image.copy()
        nnf = sources[rng.integers(len(sources), size=len(ty))]  # where each patch looks
        if field is None:
            rough = cv2.inpaint((np.clip(image, 0, 1) * 255).astype(np.uint8), hole.astype(np.uint8),
                                3, cv2.INPAINT_NS)
            current[hole] = rough[hole].astype(np.float32) / 255
        else:  # start from what the smaller size found
            guess = field[np.minimum(ty // 2, field.shape[0] - 1), np.minimum(tx // 2, field.shape[1] - 1)] * 2
            guess += np.stack([ty % 2, tx % 2], 1)
            ok = (guess[:, 0] >= 0) & (guess[:, 0] < h) & (guess[:, 1] >= 0) & (guess[:, 1] < w)
            ok[ok] = valid[guess[ok, 0], guess[ok, 1]]
            nnf[ok] = guess[ok]
            inside = hole[ty, tx]
            current[ty[inside], tx[inside]] = image[nnf[inside, 0], nnf[inside, 1]]

        pixels = image.reshape(-1, 3)
        step_to = dy * w + dx
        over = ty[:, None] * w + tx[:, None] + step_to  # the pixels under each patch

        def cost(cand):
            diff = np.take(current.reshape(-1, 3), over, axis=0)
            diff -= np.take(pixels, (cand[:, 0] * w + cand[:, 1])[:, None] + step_to, axis=0)
            return np.einsum("ijk,ijk->i", diff, diff)

        for _round in range(_ROUNDS[0] if level else _ROUNDS[1]):
            best = cost(nnf)

            def consider(cand):
                ok = (cand[:, 0] >= 0) & (cand[:, 0] < h) & (cand[:, 1] >= 0) & (cand[:, 1] < w)
                ok[ok] = valid[cand[ok, 0], cand[ok, 1]]
                cand = np.where(ok[:, None], cand, nnf)
                new = cost(cand)
                better = new < best
                nnf[better], best[better] = cand[better], new[better]

            for jump in (8, 4, 2, 1):  # try what the neighbours found
                for oy, ox in ((0, 1), (0, -1), (1, 0), (-1, 0)):
                    n = index[np.clip(ty + oy * jump, 0, h - 1), np.clip(tx + ox * jump, 0, w - 1)]
                    consider(np.where(n[:, None] >= 0, nnf[n] - [oy * jump, ox * jump], nnf))
            radius = max(h, w)
            while radius >= 1:  # and random places, ever closer
                consider(nnf + rng.integers(-radius, radius + 1, size=(len(ty), 2)))
                radius //= 2
            # every patch over a pixel proposes a colour; close matches count most
            distance = best / len(dy)
            weight = np.exp(-distance / (2 * max(np.percentile(distance, 40), 1e-5)))
            into = over.ravel()
            votes = np.take(pixels, (nnf[:, 0] * w + nnf[:, 1])[:, None] + step_to, axis=0)
            votes *= weight[:, None, None].astype(np.float32)
            norm = np.bincount(into, np.repeat(weight, len(dy)), h * w).reshape(h, w)
            for c in range(3):
                total = np.bincount(into, votes[..., c].ravel(), h * w).reshape(h, w)
                current[..., c][hole] = total[hole] / np.maximum(norm[hole], 1e-9)
        field = np.zeros((h, w, 2), np.int64)
        field[ty, tx] = nnf

    # each pixel is copied from where the best-matching patch over it points
    best = cost(nnf)
    score = np.full((h, w), np.inf)
    source = np.stack(np.mgrid[0:h, 0:w], axis=2)
    for k in range(len(dy)):
        y, x = ty + dy[k], tx + dx[k]
        better = best < score[y, x]
        which = np.nonzero(better)[0]
        y, x = y[better], x[better]
        score[y, x] = best[which]
        source[y, x] = nnf[which] + [dy[k], dx[k]]
    return source


def _content_offsets(img: np.ndarray, unknown: np.ndarray, ignore: np.ndarray, seed: int) -> np.ndarray:
    h, w = unknown.shape
    offsets = np.zeros((h, w, 2), np.int16)
    y0, y1, x0, x1 = _box(unknown, max(60, int(0.12 * max(h, w))))
    part = (slice(y0, y1), slice(x0, x1))

    source = _patch_fill(img[part], unknown[part], unknown[part] | ignore[part], seed)
    offsets[part] = source - np.stack(np.mgrid[0:y1 - y0, 0:x1 - x0], axis=2)
    return offsets


def _seamless(img: np.ndarray, unknown: np.ndarray, ignore: np.ndarray, at_y: np.ndarray,
              at_x: np.ndarray) -> np.ndarray:
    """Gradient-domain (Poisson) blend of copied pixels: keep the differences
    between neighbours that each pixel's source has, and solve for values that
    meet the photo at the edge of the gap. Joins between the places copied from,
    and changes of light, disappear. at_y, at_x: the source of every pixel of the
    crop (itself where nothing is copied). Returns the crop with the gap filled."""
    h, w = unknown.shape
    donor = img[at_y, at_x]
    ys, xs = np.nonzero(unknown)
    count = len(ys)
    number = np.full((h, w), count)  # count: a spare slot that stays zero
    number[ys, xs] = np.arange(count)
    ring = cv2.dilate(unknown.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool) & ~unknown & ~ignore
    # an edge pixel whose copy looks nothing like it would smear into the fill
    ring &= ~(np.abs(img - donor) > 0.12).any(axis=2)
    degree = np.zeros(count, np.float32)
    total = np.zeros((count, 3), np.float32)
    links = []
    for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)):
        qy, qx = ys + dy, xs + dx
        inside = (qy >= 0) & (qy < h) & (qx >= 0) & (qx < w)
        qy, qx = np.clip(qy, 0, h - 1), np.clip(qx, 0, w - 1)
        link = np.where(inside & unknown[qy, qx], number[qy, qx], count)
        edge = inside & ring[qy, qx]
        used = (link < count) | edge
        # the step from the neighbour to here, as seen at either one's source
        mine_y, mine_x = at_y[ys, xs], at_x[ys, xs]
        theirs_y, theirs_x = at_y[qy, qx], at_x[qy, qx]
        here = donor[ys, xs] - img[np.clip(mine_y + dy, 0, h - 1), np.clip(mine_x + dx, 0, w - 1)]
        there = img[np.clip(theirs_y - dy, 0, h - 1), np.clip(theirs_x - dx, 0, w - 1)] - donor[qy, qx]
        step = 0.5 * (here + there)
        degree += used
        total += np.where(used[:, None], step, 0.0)
        total += np.where(edge[:, None], img[qy, qx], 0.0)
        links.append(link)
    degree = np.maximum(degree, 1e-3)[:, None]

    def times(v):  # conjugate gradient, started from the plain copy
        spare = np.vstack([v, np.zeros((1, 3), np.float32)])
        return degree * v - spare[links[0]] - spare[links[1]] - spare[links[2]] - spare[links[3]]

    value = donor[ys, xs].copy()
    if ring.any():  # begin at the right brightness, so little is left to solve
        value += np.median(img[ring] - donor[ring], axis=0)
    residual = total - times(value)
    scaled = residual / degree
    direction = scaled.copy()
    old = (residual * scaled).sum(axis=0)
    for _ in range(600):
        if float((residual / degree).max(initial=0)) < 5e-4 and float((residual / degree).min(initial=0)) > -5e-4:
            break
        applied = times(direction)
        length = old / np.maximum((direction * applied).sum(axis=0), 1e-12)
        value += length * direction
        residual -= length * applied
        scaled = residual / degree
        new = (residual * scaled).sum(axis=0)
        direction = scaled + (new / np.maximum(old, 1e-12)) * direction
        old = new
    out = img.copy()
    out[ys, xs] = value
    return out


def _plan_scale(item: dict, height: int, width: int) -> float:
    scale = min(1.0, _PLAN_DIM / max(height, width))
    if item["method"] == "texture":
        area = float(_masks(item, height, width)[1].sum()) * scale * scale
        scale *= min(1.0, (_PLAN_HOLE / max(area, 1.0)) ** 0.5)
    return scale


def _make_plan(img: np.ndarray, item: dict) -> dict:
    h, w = img.shape[:2]
    scale = _plan_scale(item, h, w)
    ph, pw = max(32, int(round(h * scale))), max(32, int(round(w * scale)))
    small = cv2.resize(img, (pw, ph), interpolation=cv2.INTER_AREA)
    _, unknown, ignore = _masks(item, ph, pw)
    unknown = cv2.dilate(unknown.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool) & ~ignore
    ignore = ignore | _not_backdrop(small, unknown, ignore)
    seed = int(hashlib.sha1(json.dumps(item["strokes"]).encode()).hexdigest()[:8], 16) + item.get("variant", 0)
    if item["method"] in ("smooth", "ai"):  # for the AI fill, only where grain comes from
        detail = _detail(small, ~unknown & ~ignore, _GRAIN_SIGMA * max(ph, pw))
        _, filled = _base(small, unknown, ignore, _SIGMA["smooth"] * max(ph, pw))
        light = np.where(unknown[..., None], filled, small).sum(axis=2).astype(np.float32)
        offsets = _grain_offsets(unknown, ignore, detail, light, seed)
    else:
        offsets = _content_offsets(small, unknown, ignore, seed)
    y0, y1, x0, x1 = _box(unknown, _HALF)
    data = base64.b64encode(zlib.compress(offsets[y0:y1, x0:x1].tobytes(), 9)).decode("ascii")
    return {"size": [ph, pw], "box": [y0, y1, x0, x1], "data": data}


def _plan_sources(plan: dict, ys: np.ndarray, xs: np.ndarray, height: int, width: int):
    """For pixels (ys, xs) of a photo this size: where to copy each one from."""
    ph, pw = plan["size"]
    y0, y1, x0, x1 = plan["box"]
    offsets = np.frombuffer(zlib.decompress(base64.b64decode(plan["data"])), np.int16)
    offsets = offsets.reshape(y1 - y0, x1 - x0, 2)
    row = np.clip((ys * ph // height) - y0, 0, y1 - y0 - 1)
    col = np.clip((xs * pw // width) - x0, 0, x1 - x0 - 1)
    step = offsets[row, col].astype(np.float64)
    return (np.clip(np.rint(ys + step[:, 0] * height / ph), 0, height - 1).astype(np.int64),
            np.clip(np.rint(xs + step[:, 1] * width / pw), 0, width - 1).astype(np.int64))


# ---- AI fill ----
def _ai_box(box: list, height: int, width: int) -> tuple[int, int, int, int]:
    """The piece the model looked at, kept as fractions, as pixels of this photo."""
    y0, y1, x0, x1 = box
    return (int(round(y0 * height)), int(round(y1 * height)),
            int(round(x0 * width)), int(round(x1 * width)))


def _make_ai_plan(img: np.ndarray, item: dict) -> dict:
    """Run the model once, on a square round the gap, and keep what it painted:
    preview and export then agree, and neither needs the model again."""
    h, w = img.shape[:2]
    _, unknown, ignore = _masks(item, h, w)
    ys, xs = np.nonzero(unknown)
    # enough around the gap for the model to see what belongs there
    side = int(max(3 * max(np.ptp(ys), np.ptp(xs)), 0.18 * max(h, w)))
    tall, wide = min(side, h), min(side, w)
    top = int(np.clip((int(ys.min()) + int(ys.max()) - tall) // 2, 0, h - tall))
    left = int(np.clip((int(xs.min()) + int(xs.max()) - wide) // 2, 0, w - wide))
    part = (slice(top, top + tall), slice(left, left + wide))
    square = (ai_fill.SIZE, ai_fill.SIZE)
    small = cv2.resize(img[part], square, interpolation=cv2.INTER_AREA)
    hole = cv2.resize(unknown[part].astype(np.float32), square, interpolation=cv2.INTER_LINEAR) > 0.01
    hole = cv2.dilate(hole.astype(np.uint8), _disc(2)).astype(bool)
    painted = ai_fill.fill(small, hole)
    # meet the photo exactly at the edge of the gap
    ring = cv2.dilate(hole.astype(np.uint8), _disc(3)).astype(bool) & ~hole
    if ring.any():
        mismatch = np.where(ring[..., None], small - painted, 0.0).astype(np.float32)
        mismatch[np.abs(mismatch).max(axis=2) > 0.12] = 0.0
        painted = np.clip(painted + _membrane(mismatch, hole, ~hole & ~ring), 0.0, 1.0)
    r0, r1, c0, c1 = _box(hole, 4)
    ok, data = cv2.imencode(".jpg", (painted[r0:r1, c0:c1, ::-1] * 255 + 0.5).astype(np.uint8),
                            [cv2.IMWRITE_JPEG_QUALITY, 95])
    if not ok:
        raise RuntimeError("Could not store the AI fill")
    return {"box": [top / h, (top + tall) / h, left / w, (left + wide) / w], "at": [r0, r1, c0, c1],
            "data": base64.b64encode(data.tobytes()).decode("ascii")}


def _ai_pixels(img: np.ndarray, plan: dict) -> tuple[np.ndarray, int, int]:
    """(the model's piece at this photo's size, its top, its left)."""
    h, w = img.shape[:2]
    top, bottom, left, right = _ai_box(plan["box"], h, w)
    square = cv2.resize(img[top:bottom, left:right], (ai_fill.SIZE, ai_fill.SIZE), interpolation=cv2.INTER_AREA)
    r0, r1, c0, c1 = plan["at"]
    patch = cv2.imdecode(np.frombuffer(base64.b64decode(plan["data"]), np.uint8), cv2.IMREAD_COLOR)
    square[r0:r1, c0:c1] = patch[..., ::-1].astype(np.float32) / 255.0
    return cv2.resize(square, (right - left, bottom - top), interpolation=cv2.INTER_CUBIC), top, left


# ---- copying from a picked spot ----
def _snap(img: np.ndarray, item: dict, offset: tuple) -> tuple[float, float]:
    """Nudge the picked place so that lines, tiles and grain meet up at the edge
    of the gap. Looks only a little way round the pick."""
    h, w = img.shape[:2]
    _, unknown, ignore = _masks(item, h, w)
    ignore = ignore | _not_backdrop(img, unknown, ignore)
    detail = _detail(img, ~unknown & ~ignore, 0.02 * max(h, w))
    band = max(4, int(round(0.008 * max(h, w))))
    ring = cv2.dilate(unknown.astype(np.uint8), _disc(band)).astype(bool) & ~unknown & ~ignore
    if ring.sum() < 50:
        return offset
    y0, y1, x0, x1 = _box(ring, 0)
    reach = max(8, int(round(0.03 * max(h, w))))
    dx, dy = int(round(offset[0] * w)), int(round(offset[1] * h))
    top, left = y0 + dy - reach, x0 + dx - reach
    bottom, right = y1 + dy + reach, x1 + dx + reach
    ys = np.clip(np.arange(top, bottom), 0, h - 1)
    xs = np.clip(np.arange(left, right), 0, w - 1)
    region = detail[np.ix_(ys, xs)]
    weight = ring[y0:y1, x0:x1].astype(np.float32)
    cost = cv2.matchTemplate(region, detail[y0:y1, x0:x1], cv2.TM_SQDIFF, mask=np.dstack([weight] * 3))
    cost = np.nan_to_num(cost, nan=np.inf, posinf=np.inf)
    # places that would copy from the gap itself, or from outside the photo, are out
    inside = np.zeros((h, w), np.float32)
    inside[~(unknown | ignore)] = 1.0
    padded = cv2.copyMakeBorder(inside, h, h, w, w, cv2.BORDER_CONSTANT, value=0)
    hole = unknown[y0:y1, x0:x1].astype(np.float32)
    clean = cv2.matchTemplate(padded[h + top:h + bottom, w + left:w + right], hole, cv2.TM_CCORR)
    cost[clean < 0.98 * hole.sum()] = np.inf
    gy, gx = np.mgrid[-reach:reach + 1, -reach:reach + 1]
    cost = cost * (1.0 + 0.15 * np.hypot(gy, gx) / reach)
    if not np.isfinite(cost).any():
        return offset
    by, bx = divmod(int(np.argmin(cost)), cost.shape[1])
    return (dx + bx - reach) / w, (dy + by - reach) / h


# ---- a second shot of the same setup ----
def _shot_pixels(path: str, height: int, width: int) -> np.ndarray:
    """The other photo, at this photo's size."""
    stamp = os.path.getmtime(path)
    key = (path, stamp, height, width)
    if key not in _shots:
        other = load_image(path, half_size=True)
        if max(other.shape[:2]) < 0.9 * max(height, width):
            other = load_image(path)
        oh, ow = other.shape[:2]
        if abs(ow / oh - width / height) > 0.02:
            raise ValueError("The other shot has a different shape - it must be from the same setup")
        if (oh, ow) != (height, width):
            other = cv2.resize(other, (width, height), interpolation=cv2.INTER_AREA)
        while len(_shots) >= 2:
            _shots.pop(next(iter(_shots)))
        _shots[key] = other
    return _shots[key]


def _align(img: np.ndarray, item: dict) -> list:
    """How the other shot sits against this one: a shift and slight turn, found
    from everything outside the painted area. Sizes relative to the longer side."""
    h, w = img.shape[:2]
    scale = min(1.0, 900 / max(h, w))
    size = (int(round(w * scale)), int(round(h * scale)))
    other = _shot_pixels(item["shot"], h, w)

    def gray(a):
        g = cv2.cvtColor(cv2.resize(a, size, interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY)
        return np.sqrt(np.clip(g, 0, 1))  # so dark studio backdrops still count

    _, unknown, _ignore = _masks(item, size[1], size[0])
    usable = (~cv2.dilate(unknown.astype(np.uint8), _disc(5)).astype(bool)).astype(np.uint8)
    warp = np.eye(2, 3, dtype=np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 100, 1e-6)
    try:
        score, warp = cv2.findTransformECC(gray(img), gray(other), warp, cv2.MOTION_EUCLIDEAN,
                                           criteria, usable, 5)
    except cv2.error:
        score = 0.0
    if score < 0.6:
        raise ValueError("Those two shots don't line up - use one taken from the same tripod position")
    warp[:, 2] /= max(size)
    return [[float(v) for v in row] for row in warp]


# ---- putting it together ----
def _apply_one(img: np.ndarray, item: dict) -> np.ndarray:
    h, w = img.shape[:2]
    alpha, unknown, ignore = _masks(item, h, w)
    if not unknown.any():
        return img
    method = item["method"]
    sigma = _SIGMA[method] * max(h, w)
    ys, xs = np.nonzero(unknown)

    if method == "ai":
        piece, top, left = _ai_pixels(img, item["ai"])
        result = piece[ys - top, xs - left]
        # The model paints at 512 px, so grain finer than that is put back from
        # clean parts of the photo.
        fine = max(0.7, max(piece.shape[:2]) / ai_fill.SIZE)
        source_y, source_x = _plan_sources(item["plan"], ys, xs, h, w)
        margin = int(4 * fine) + 2
        y0, y1 = max(0, int(source_y.min()) - margin), min(h, int(source_y.max()) + margin + 1)
        x0, x1 = max(0, int(source_x.min()) - margin), min(w, int(source_x.max()) + margin + 1)
        grain = _detail(img[y0:y1, x0:x1], ~unknown[y0:y1, x0:x1] & ~ignore[y0:y1, x0:x1], fine)
        result = result + np.clip(grain[source_y - y0, source_x - x0], -0.04, 0.04)
    elif method == "smooth":
        source_y, source_x = _plan_sources(item["plan"], ys, xs, h, w)
        reach = int(3 * sigma) + 8
        # Light and colour come from close around the gap, the detail from
        # wherever the plan says, so each is worked out on its own piece.
        top, bottom, left, right = _box(unknown, max(reach, int(0.04 * max(h, w))))
        near, hole, skip = img[top:bottom, left:right], unknown[top:bottom, left:right], ignore[top:bottom, left:right]
        skip = skip | _not_backdrop(near, hole, skip)
        _, filled = _base(near, hole, skip, sigma)
        y0, y1 = max(0, int(source_y.min()) - reach), min(h, int(source_y.max()) + reach)
        x0, x1 = max(0, int(source_x.min()) - reach), min(w, int(source_x.max()) + reach)
        detail = _detail(img[y0:y1, x0:x1], ~unknown[y0:y1, x0:x1] & ~ignore[y0:y1, x0:x1],
                         _GRAIN_SIGMA * max(h, w))
        result = filled[ys - top, xs - left] + detail[source_y - y0, source_x - x0]
    elif method == "texture":
        # Blend at the size the plan was made (the joins are decided there), then
        # add what that changed to the full-size copy, which keeps the detail.
        ph, pw = item["plan"]["size"]
        top, bottom, left, right = _box(unknown, max(8, int(0.03 * max(h, w))))
        source_y, source_x = _plan_sources(item["plan"], ys, xs, h, w)
        copied = img[source_y, source_x]
        small_h, small_w = max(1, round((bottom - top) * ph / h)), max(1, round((right - left) * pw / w))
        whole = (small_w, small_h)

        def shrink(a):
            return cv2.resize(a, whole, interpolation=cv2.INTER_AREA)

        flat = img.copy()  # the photo with the plain copy pasted in
        flat[ys, xs] = copied
        # where each small pixel copies from, as a place in the small crop
        gy, gx = np.mgrid[0:small_h, 0:small_w]
        full_y = np.minimum(top + ((gy + 0.5) * (bottom - top) / small_h).astype(np.int64), h - 1)
        full_x = np.minimum(left + ((gx + 0.5) * (right - left) / small_w).astype(np.int64), w - 1)
        hole = shrink(unknown[top:bottom, left:right].astype(np.float32)) > 0.01
        skip = (shrink(ignore[top:bottom, left:right].astype(np.float32)) > 0.5) & ~hole
        rim = cv2.dilate(hole.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool) & ~skip
        from_y, from_x = _plan_sources(item["plan"], full_y[rim], full_x[rim], h, w)
        # sources can lie outside the crop: put their pixels in a strip below it
        small = shrink(img[top:bottom, left:right])
        wide = cv2.resize(img, (round(w * small_w / (right - left)), round(h * small_h / (bottom - top))),
                          interpolation=cv2.INTER_AREA)
        stack_h = max(wide.shape[0], small_h)
        canvas = np.zeros((small_h + stack_h, max(small_w, wide.shape[1]), 3), np.float32)
        canvas[:small_h, :small_w] = small
        canvas[small_h:small_h + wide.shape[0], :wide.shape[1]] = wide
        at_y, at_x = np.mgrid[0:canvas.shape[0], 0:canvas.shape[1]]
        at_y[:small_h, :small_w][rim] = small_h + np.minimum(from_y * wide.shape[0] // h, wide.shape[0] - 1)
        at_x[:small_h, :small_w][rim] = np.minimum(from_x * wide.shape[1] // w, wide.shape[1] - 1)
        open_, shut = np.zeros(canvas.shape[:2], bool), np.zeros(canvas.shape[:2], bool)
        open_[:small_h, :small_w] = hole
        shut[:small_h, :small_w] = skip
        shut[small_h - 1:] = True
        shut[:, small_w:] = True
        blended = _seamless(canvas, open_, shut, at_y, at_x)[:small_h, :small_w]
        changed = blended - canvas[at_y[:small_h, :small_w], at_x[:small_h, :small_w]]
        changed[~hole] = 0.0
        spread = cv2.resize(hole.astype(np.float32), (right - left, bottom - top), interpolation=cv2.INTER_LINEAR)
        changed = cv2.resize(changed, (right - left, bottom - top), interpolation=cv2.INTER_LINEAR)
        changed /= np.maximum(spread, 1e-3)[..., None]
        result = copied + changed[ys - top, xs - left]
    else:
        if method == "clone":
            dx, dy = int(round(item["offset"][0] * w)), int(round(item["offset"][1] * h))
            move = np.float32([[1, 0, dx], [0, 1, dy]])
            donor_full = img
        else:
            move = np.float32(item["warp"])
            move[:, 2] *= max(h, w)
            donor_full = _shot_pixels(item["shot"], h, w)
        flags = cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
        if method == "clone":
            move[:, 2] = (dx, dy)
        y0, y1, x0, x1 = _box(unknown, max(int(3 * sigma) + 8, int(0.04 * max(h, w))))
        shifted = move.copy()
        shifted[:, 2] += move[:, :2] @ np.float32([x0, y0])
        donor = cv2.warpAffine(donor_full, shifted, (x1 - x0, y1 - y0), flags=flags,
                               borderMode=cv2.BORDER_REPLICATE)
        crop = img[y0:y1, x0:x1]
        hole = unknown[y0:y1, x0:x1]
        skip = ignore[y0:y1, x0:x1].copy()
        difference = crop - donor
        # Things that moved between the two places shouldn't tint the join.
        around = difference[~hole & ~skip]
        if len(around):
            middle = np.median(around, axis=0)
            spread = np.median(np.abs(around - middle), axis=0)
            skip |= (~hole) & (np.abs(difference - middle) > 4 * spread + 0.12).any(axis=2)
        _, filled = _base(difference, hole, skip, sigma)
        result = (donor + filled)[ys - y0, xs - x0]

    out = img.copy()
    blend = alpha[ys, xs][:, None]
    out[ys, xs] = np.clip(out[ys, xs] * (1.0 - blend) + result * blend, 0.0, 1.0)
    return out


def missing_shots(items: list) -> list[str]:
    return [i["shot"] for i in items or [] if i.get("method") == "shot" and not os.path.isfile(i["shot"])]


def object_removal(img: np.ndarray, items: list | None = None) -> np.ndarray:
    """A removal whose second shot has gone is skipped; see missing_shots."""
    if not items:
        return img
    img = img.astype(np.float32)
    digest = hashlib.sha1(json.dumps(items, sort_keys=True).encode())
    digest.update(str((img.shape, missing_shots(items))).encode())
    digest.update(img[::7, ::7].tobytes())
    key = digest.hexdigest()
    if key not in _cache:
        out = img
        for item in items:
            if item.get("method") == "shot" and not os.path.isfile(item["shot"]):
                continue
            out = _apply_one(out, item)
        changed = np.nonzero((out != img).any(axis=2))
        while len(_cache) >= 6:
            _cache.pop(next(iter(_cache)))
        _cache[key] = (changed, out[changed])
    changed, values = _cache[key]
    result = img.copy()
    result[changed] = values
    return result


def build_item(img: np.ndarray, strokes: list, keep: list | None = None, method: str = "smooth",
               offset: tuple | None = None, shot: str | None = None, variant: int = 0) -> dict:
    """A removal ready to keep in the edit. img is the photo with any earlier
    removals already made. offset (clone): where to copy from, as a shift in
    fractions of width and height. shot: path of the other photo."""
    if method not in METHODS:
        raise ValueError(f"Unknown fill: {method}")
    if not strokes:
        raise ValueError("Paint over the object first")
    item = {"id": uuid.uuid4().hex[:8], "method": method, "strokes": strokes, "keep": keep or []}
    img = img.astype(np.float32)
    h, w = img.shape[:2]
    _, unknown, _ignore = _masks(item, h, w)
    if not unknown.any():
        raise ValueError("Paint over the object first")
    if unknown.mean() > _MAX_AREA:
        raise ValueError("That is too much of the photo to fill - paint a smaller area")
    if method == "clone":
        if offset is None:
            raise ValueError("Pick where to copy from first")
        offset = _snap(img, item, (float(offset[0]), float(offset[1])))
        item["offset"] = [float(offset[0]), float(offset[1])]
        ys, xs = np.nonzero(unknown)
        sx = xs + int(round(offset[0] * w))
        sy = ys + int(round(offset[1] * h))
        outside = (sx < 0) | (sx >= w) | (sy < 0) | (sy >= h)
        painted = np.zeros_like(outside)
        painted[~outside] = unknown[sy[~outside], sx[~outside]]
        if (outside | painted).mean() > 0.02:
            raise ValueError("The place to copy from overlaps the painted area or leaves the photo "
                             "- pick one further away")
    elif method == "shot":
        if not shot or not os.path.isfile(shot):
            raise ValueError("Choose the other shot first")
        item["shot"] = os.path.abspath(shot)
        item["warp"] = _align(img, item)
    elif method == "ai":
        item["ai"] = _make_ai_plan(img, item)
        item["plan"] = _make_plan(img, item)
    else:
        item["variant"] = int(variant)
        item["plan"] = _make_plan(img, item)
    return item
