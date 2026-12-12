# Copyright (C) 2026 Suman Ghosh
# SPDX-License-Identifier: GPL-3.0-only

"""Tone curve: the maths, the op and how it behaves in a session."""
import isolate  # noqa: F401  (keeps tests away from your real settings)

import os
import tempfile

import cv2
import numpy as np

from backend.api.state import Session
from backend.engine.ops import curve_values, tone_curve

rng = np.random.default_rng(1)
img = rng.random((40, 50, 3)).astype(np.float32)

assert tone_curve(img) is img
assert tone_curve(img, rgb=[[0, 0], [1, 1]], red=[]) is img
print("1. straight curves change nothing: OK")

points = [[0, 0], [0.25, 0.15], [0.5, 0.5], [0.75, 0.85], [1, 1]]
x = np.linspace(0, 1, 2001)
y = curve_values(points, x)
assert np.allclose(curve_values(points, np.array([p[0] for p in points])), [p[1] for p in points])
assert np.all(np.diff(y) >= -1e-12), "rising points must give a rising curve"
step = curve_values([[0, 0], [0.4, 0.05], [0.6, 0.95], [1, 1]], x)
assert step.min() >= 0 and step.max() <= 1 and np.all(np.diff(step) >= -1e-12)
print("2. passes through its points without overshoot: OK")

flat = curve_values([[0.2, 0.1], [0.8, 0.9]], np.array([0.0, 0.1, 0.9, 1.0]))
assert np.allclose(flat, [0.1, 0.1, 0.9, 0.9])
print("3. black and white points clip: OK")

brighter = tone_curve(img, rgb=[[0, 0], [0.5, 0.7], [1, 1]])
assert brighter.dtype == np.float32 and brighter.mean() > img.mean() + 0.05
expected = curve_values([[0, 0], [0.5, 0.7], [1, 1]], img.astype(np.float64))
assert np.abs(brighter - expected).max() < 1e-4
print("4. rgb curve matches the maths on every channel: OK")

red = tone_curve(img, red=[[0, 0], [0.5, 0.2], [1, 1]])
assert red[..., 0].mean() < img[..., 0].mean() - 0.05
assert np.abs(red[..., 1:] - img[..., 1:]).max() < 1e-4
inverted = tone_curve(img, rgb=[[0, 1], [1, 0]])
assert np.abs(inverted - (1 - img)).max() < 1e-4
print("5. channel curves only touch their channel; inversion works: OK")

with tempfile.TemporaryDirectory() as tmp:
    path = os.path.join(tmp, "g.png")
    cv2.imwrite(path, np.full((60, 80, 3), 100, np.uint8))
    session = Session()
    session.load(path)
    before = session.render_preview_b64()
    params = {"rgb": [[0, 0], [0.4, 0.6], [1, 1]], "red": [[0, 0], [1, 1]]}
    session.upsert_singleton_op("tone_curve", params)
    session.upsert_singleton_op("tone_curve", {**params, "red": [[0, 0.1], [1, 1]]})
    assert [o.type for o in session.stack.ops] == ["tone_curve"], "one curve op, updated in place"
    assert session.render_preview_b64() != before
    labels = [h["label"] for h in session.stack.history]
    assert labels[-2:] == ["Tone Curve", "Tone Curve: Red"], labels
    session.load(path)
    assert session.stack.ops[0].params["red"][0] == [0, 0.1]
    assert session.snapshot_settings()[0]["type"] == "tone_curve"
    print("6. one history-labelled op that persists and can be copied: OK")

print("All tone curve tests passed.")
