# Copyright (C) 2026 Suman Ghosh
# SPDX-License-Identifier: GPL-3.0-only

"""Clarity: local contrast without halos or colour shifts."""
import isolate  # noqa: F401  (keeps tests away from your real settings)

import os
import tempfile

import cv2
import numpy as np

from backend.api.state import Session
from backend.engine.ops import clarity

rng = np.random.default_rng(2)


def grey(plane):
    return np.repeat(plane[..., None], 3, axis=2).astype(np.float32)


# Mid-grey with fine texture.
texture = cv2.GaussianBlur(rng.normal(0, 1, (400, 600)).astype(np.float32), (0, 0), 2)
textured = grey(np.clip(0.5 + 0.03 * texture / texture.std(), 0, 1))
assert clarity(textured, 0) is textured
up, down = clarity(textured, 60), clarity(textured, -60)
assert up.std() > 1.4 * textured.std() and down.std() < 0.75 * textured.std(), (up.std(), down.std())
assert abs(up.mean() - textured.mean()) < 0.01
print("1. more texture one way, softer the other, same overall brightness: OK")

step = np.full((400, 600), 0.2, np.float32)
step[:, 300:] = 0.8
edge = clarity(grey(step), 100)[..., 0]
assert np.abs(edge - step).max() < 0.05, np.abs(edge - step).max()
print("2. a strong edge gets no halo: OK")

for level in (0.0, 1.0):
    dots = np.full((200, 200), level, np.float32)
    dots[::7, ::7] = abs(level - 0.01)
    assert np.abs(clarity(grey(dots), 100)[..., 0] - dots).max() < 0.002
print("3. pure black and white are left alone: OK")

coloured = np.clip(textured * np.array([1.0, 0.8, 0.6], np.float32), 0, 1)
out = clarity(coloured, 60)
assert np.abs((out[..., 0] - out[..., 2]) - (coloured[..., 0] - coloured[..., 2])).max() < 1e-5
assert out.dtype == np.float32 and out.min() >= 0 and out.max() <= 1
print("4. colour differences are unchanged: OK")

# Preview and export are different sizes; the effect should match.
big = cv2.resize(textured, (1800, 1200), interpolation=cv2.INTER_CUBIC)
shrunk_after = cv2.resize(clarity(big, 60), (600, 400), interpolation=cv2.INTER_AREA)
shrunk_first = clarity(cv2.resize(big, (600, 400), interpolation=cv2.INTER_AREA), 60)
effect = np.abs(shrunk_first - cv2.resize(big, (600, 400), interpolation=cv2.INTER_AREA)).mean()
assert np.abs(shrunk_after - shrunk_first).mean() < 0.3 * effect
print("5. looks alike at preview and full size: OK")

with tempfile.TemporaryDirectory() as tmp:
    path = os.path.join(tmp, "t.png")
    cv2.imwrite(path, (textured * 255).astype(np.uint8))
    session = Session()
    session.load(path)
    before = session.render_preview_b64()
    session.upsert_singleton_op("clarity", {"amount": 30})
    session.upsert_singleton_op("clarity", {"amount": 50})
    assert [(o.type, o.params) for o in session.stack.ops] == [("clarity", {"amount": 50})]
    assert session.render_preview_b64() != before
    assert session.stack.history[-1]["label"] == "Clarity"
    print("6. one slider edit with a history label: OK")

print("All clarity tests passed.")
