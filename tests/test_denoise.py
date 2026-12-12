# Copyright (C) 2026 Suman Ghosh
# SPDX-License-Identifier: GPL-3.0-only

"""
Validates the Noise Reduction op: it really lowers noise in flat areas, keeps
a hard edge sharp, is an exact no-op at 0, keeps colours across an edge while
removing colour speckle, always runs before other ops in the stack, and is
wired in as a slider-owned (singleton) op.
"""
import isolate  # noqa: F401  (keeps tests away from your real settings)
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.stdout.reconfigure(encoding="utf-8")

import numpy as np

from backend.engine.ops import denoise, exposure, OP_REGISTRY
from backend.engine.edit_stack import EditStack, EditOp
from backend.api.state import SINGLETON_OP_TYPES, OP_DISPLAY_NAMES, FIELD_LABELS

rng = np.random.default_rng(7)


def _scene(h=300, w=3000):   # long side 3000px -> strength scale 0.5, like a real working image
    """Left half dark grey, right half brighter green, with strong noise."""
    clean = np.zeros((h, w, 3), np.float32)
    clean[:, : w // 2] = (0.05, 0.05, 0.05)
    clean[:, w // 2:] = (0.10, 0.40, 0.12)
    noisy = np.clip(clean + rng.normal(0, 0.012, clean.shape).astype(np.float32), 0, 1)
    return clean, noisy


def check_noop_at_zero():
    _, noisy = _scene()
    assert denoise(noisy, 0, 0) is noisy or np.array_equal(denoise(noisy, 0, 0), noisy)
    print("[1] luminance=0, color=0 leaves the image untouched")


def _luma(a):
    """Perceptual luminance in gamma space (what the op actually smooths)."""
    return np.power(np.clip(a, 0, 1), 1 / 2.2) @ np.array([0.2126, 0.7152, 0.0722], np.float32)


def check_reduces_noise_in_flat_area():
    clean, noisy = _scene()
    out = denoise(noisy, luminance=70, color=0)
    area = (slice(20, 280), slice(100, 1400))     # flat dark half, away from the edge
    before = float(_luma(noisy)[area].std() * 255)
    after = float(_luma(out)[area].std() * 255)
    assert after < before * 0.3, f"luma noise {before:.2f} -> {after:.2f}"
    print(f"[2] luminance NR cuts flat-area luma noise {before:.2f} -> {after:.2f} (of 255)")


def check_preserves_edge():
    clean, noisy = _scene()
    out = denoise(noisy, luminance=70, color=70)
    w = clean.shape[1]
    row = out[150]
    left, right = row[w // 2 - 6].mean(), row[w // 2 + 6].mean()
    assert right - left > 0.7 * (clean[150, w // 2 + 6].mean() - clean[150, w // 2 - 6].mean()), \
        "the dark/bright edge got smeared"
    print("[3] a hard edge stays sharp after strong denoise")


def check_color_noise_removed_edges_keep_colour():
    clean, _ = _scene()
    speckle = clean + rng.normal(0, 0.03, clean.shape).astype(np.float32) * np.array([0.7152, -0.2126, 0.0], np.float32) * 1.4  # luminance-neutral (pure colour) noise
    speckle = np.clip(speckle, 0, 1)
    out = denoise(speckle, luminance=0, color=80)
    area = (slice(20, 280), slice(100, 1400))
    chroma = lambda a: float((a[..., 0] - a[..., 1]).std())
    assert chroma(out[area]) < chroma(speckle[area]) * 0.5
    w = clean.shape[1]
    g_right = out[150, w // 2 + 10:, :]
    assert g_right[..., 1].mean() > g_right[..., 0].mean() + 0.1, "green side lost its colour"
    print("[4] colour speckle removed while the green region stays green")


def check_output_range_and_dtype():
    _, noisy = _scene()
    out = denoise(noisy, 100, 100)
    assert out.dtype == np.float32 and out.shape == noisy.shape
    assert out.min() >= 0.0 and out.max() <= 1.0 and np.isfinite(out).all()
    print("[5] output stays float32, finite, within [0, 1]")


def check_runs_first_in_stack():
    _, noisy = _scene()
    stack = EditStack("unused")
    stack.add(EditOp.new("exposure", {"stops": 2.0}))
    stack.add(EditOp.new("denoise", {"luminance": 60, "color": 60}))
    got = stack.render(source_img=noisy)
    expect = exposure(denoise(noisy, 60, 60), 2.0)          # denoise THEN exposure
    wrong = denoise(exposure(noisy, 2.0), 60, 60)           # the order the ops were added in
    assert np.allclose(got, expect, atol=1e-6)
    assert not np.allclose(got, wrong, atol=1e-3)
    assert [o.type for o in stack.ops] == ["exposure", "denoise"], "stored order must not be rewritten"
    print("[6] denoise runs before exposure regardless of the order ops were added")


def check_registered():
    assert "denoise" in OP_REGISTRY and "denoise" in SINGLETON_OP_TYPES
    assert OP_DISPLAY_NAMES["denoise"] == "Noise Reduction"
    assert set(FIELD_LABELS["denoise"]) == {"luminance", "color"}
    print("[7] registered as a slider-owned op with display + field labels")


def main():
    check_noop_at_zero()
    check_reduces_noise_in_flat_area()
    check_preserves_edge()
    check_color_noise_removed_edges_keep_colour()
    check_output_range_and_dtype()
    check_runs_first_in_stack()
    check_registered()
    print("\n✅ ALL DENOISE CHECKS PASSED")


if __name__ == "__main__":
    main()
