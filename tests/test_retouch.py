# Copyright (C) 2026 Suman Ghosh
# SPDX-License-Identifier: GPL-3.0-only

"""Dehaze, spot removal and lens correction."""
import isolate  # noqa: F401  (keeps tests away from your real settings)

import base64
import os
import tempfile

import cv2
import numpy as np

from backend.api.state import Session
from backend.engine.retouch import choose_source, dehaze, lens_correction, spot_removal

rng = np.random.default_rng(4)


def texture(h, w):
    img = cv2.resize(rng.random((h // 8, w // 8, 3)).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
    return np.clip(img, 0, 1)


# ---- dehaze: veil a contrasty scene, then clear it ----
clear = texture(400, 600) ** 2
clear[:60] = 0.85  # sky
air = np.array([0.85, 0.87, 0.9], np.float32)
hazy = (clear * 0.5 + air * 0.5).astype(np.float32)
assert dehaze(hazy, 0) is hazy
out = dehaze(hazy, 100)
before, after = np.abs(hazy - clear)[60:].mean(), np.abs(out - clear)[60:].mean()
assert after < 0.5 * before, (before, after)
assert dehaze(hazy, -60)[60:].std() < hazy[60:].std()
assert out.dtype == np.float32 and out.min() >= 0 and out.max() <= 1
print(f"1. haze removed (error {before:.3f} -> {after:.3f}), negative adds it: OK")

# ---- spot removal: dark dust on a graded, grainy sky ----
sky = np.repeat(np.linspace(0.3, 0.8, 600, dtype=np.float32)[None, :, None], 400, axis=0)
sky = np.clip(np.repeat(sky, 3, axis=2) + rng.normal(0, 0.01, (400, 600, 1)).astype(np.float32), 0, 1)
dusty = sky.copy()
cv2.circle(dusty, (200, 150), 8, (0.05, 0.05, 0.05), -1)
x, y, r = 200 / 600, 150 / 400, 12 / 600
sx, sy = choose_source(dusty, x, y, r)
assert np.hypot(sx * 600 - 200, sy * 400 - 150) > 12, "source must be away from the spot"
healed = spot_removal(dusty, [{"x": x, "y": y, "r": r, "sx": sx, "sy": sy}])
disc = np.zeros((400, 600), np.uint8)
cv2.circle(disc, (200, 150), 10, 1, -1)
error = np.abs(healed - sky)[disc == 1].mean()
assert error < 0.02, error
assert np.array_equal(healed[:, 300:], dusty[:, 300:]) and dusty[150, 200, 0] < 0.1
print(f"2. dust healed to within {error:.3f}, rest untouched, input unchanged: OK")

corner = sky.copy()
cv2.circle(corner, (2, 2), 6, (0, 0, 0), -1)
cs = choose_source(corner, 2 / 600, 2 / 400, 10 / 600)
assert spot_removal(corner, [{"x": 2 / 600, "y": 2 / 400, "r": 10 / 600, "sx": cs[0], "sy": cs[1]}])[2, 2, 0] > 0.25
print("3. a spot in the very corner heals too: OK")

# ---- lens ----
flat = np.full((400, 600, 3), 0.5, np.float32)
assert lens_correction(flat) is flat
bright, dark = lens_correction(flat, vignetting=60), lens_correction(flat, vignetting=-60)
assert bright[0, 0, 0] > 0.7 and dark[0, 0, 0] < 0.3 and abs(bright[200, 300, 0] - 0.5) < 0.01
print("4. vignetting changes corners, not the centre: OK")

for amount in (100, -100):
    warped = lens_correction(flat, distortion=amount)
    assert warped.min() > 0.49, (amount, warped.min())  # no black borders
lines = flat.copy()
lines[:, 100] = 1.0
moved = lens_correction(lines, distortion=100)
top, mid = int(moved[5, :300, 0].argmax()), int(moved[200, :300, 0].argmax())
assert top != mid, "a straight line near the edge should bend"
print("5. distortion bends lines and leaves no black edges: OK")

edge = np.zeros((400, 600, 3), np.float32)
edge[:, 550:] = 1.0
fringed = lens_correction(edge, red_cyan=100)
assert np.abs(fringed[..., 0] - edge[..., 0]).sum() > 100 and np.array_equal(fringed[..., 1], edge[..., 1])
print("6. fringe correction moves only its channel: OK")

# ---- in a session: clicks are mapped back through crop and lens ----
with tempfile.TemporaryDirectory() as tmp:
    path = os.path.join(tmp, "d.png")
    cv2.imwrite(path, (dusty * 255).astype(np.uint8))
    session = Session()
    session.load(path)
    session.upsert_singleton_op("crop", {"left": 20.0, "right": 0.0, "top": 10.0, "bottom": 0.0})
    # the dust at (200, 150) is now at (80, 110) of a 480x360 picture
    session.toggle_spot(80 / 480, 110 / 360, 0.02)
    (spot,) = next(o for o in session.stack.ops if o.type == "spot_removal").params["spots"]
    assert abs(spot["x"] * 600 - 200) < 2 and abs(spot["y"] * 400 - 150) < 2, spot
    rendered = session.stack.render(source_img=session._preview_source())
    assert rendered[110, 80, 0] > 0.3
    print("7. click lands on the right place in a cropped photo: OK")

    png = np.frombuffer(base64.b64decode(session.get_spot_overlay_b64()), np.uint8)
    ring = cv2.imdecode(png, cv2.IMREAD_UNCHANGED)
    assert ring.shape[:2] == (360, 480) and ring[..., 3].max() > 200
    ys, xs = np.nonzero(ring[..., 3] > 128)
    assert abs(xs.mean() - 80) < 3 and abs(ys.mean() - 110) < 3
    print("8. the ring overlay lines up: OK")

    assert session.snapshot_settings(include_geometry=True)[0]["type"] == "crop"
    assert all(o["type"] != "spot_removal" for o in session.snapshot_settings())  if session.snapshot_settings(include_geometry=True) else True
    session.toggle_spot(80 / 480, 110 / 360, 0.02)
    assert session._spots()[1] == []
    session.undo()
    assert len(session._spots()[1]) == 1
    session.clear_spots()
    assert session._spots()[1] == []
    print("9. second click removes, undo restores, clear empties, never copied: OK")

    session.upsert_singleton_op("lens_correction", {"distortion": 60.0, "vignetting": 0.0})
    session.toggle_spot(0.5, 0.5, 0.01)
    (spot,) = session._spots()[1]
    assert 0.3 < spot["x"] < 0.9 and 0.3 < spot["y"] < 0.8
    order = [o.type for o in __import__("backend.engine.edit_stack", fromlist=["render_order"]).render_order(session.stack.ops)]
    assert order == ["spot_removal", "lens_correction", "crop"], order
    print("10. spots are applied before lens correction and crop: OK")

print("All retouch tests passed.")
