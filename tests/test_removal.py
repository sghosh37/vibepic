# Copyright (C) 2026 Suman Ghosh
# SPDX-License-Identifier: GPL-3.0-only

"""Remove Object: the four fills, the keep brush, and the session around them."""
import isolate  # noqa: F401  (keeps tests away from your real settings)

import base64
import os
import tempfile

import cv2
import numpy as np

from backend.api.state import Session
from backend.engine import ai_fill, removal

H, W = 400, 600
rng = np.random.default_rng(7)


def backdrop():
    """A lit sweep with grain."""
    x = np.linspace(0, 1, W, dtype=np.float32)[None, :, None]
    img = np.float32([0.7, 0.3, 0.3]) - 0.3 * x * np.float32([1, 0.6, 0.6])
    return np.clip(np.repeat(img, H, axis=0) + rng.normal(0, 0.012, (H, W, 1)), 0, 1).astype(np.float32)


def weave():
    y, x = np.mgrid[0:H, 0:W].astype(np.float32)
    v = 0.45 + 0.2 * np.sin(x * 2 * np.pi / 12) * np.sin(y * 2 * np.pi / 12) + rng.normal(0, 0.01, (H, W))
    return np.dstack([v, v, v]).astype(np.float32)


def with_prop(img):
    """A black stick across the right half."""
    out = img.copy()
    cv2.line(out, (330, 200), (599, 260), (0, 0, 0), 18)
    return out


def stroke(points, r):
    return {"pts": [[x / W, y / H] for x, y in points], "r": r / W}


STICK = [stroke([(330, 200), (599, 260)], 16)]


def error(a, b, mask):
    return float(np.abs(a - b)[mask].mean())


hole = removal.stroke_mask(STICK, H, W)
far = cv2.dilate(hole.astype(np.uint8), np.ones((15, 15), np.uint8)) == 0

for name, truth, method, limit in (("sweep", backdrop(), "smooth", 0.02), ("sweep", backdrop(), "texture", 0.02),
                                   ("weave", weave(), "texture", 0.08), ("sweep", backdrop(), "clone", 0.02)):
    shot = with_prop(truth)
    before = shot.copy()
    item = removal.build_item(shot, STICK, method=method, offset=(0, -0.25) if method == "clone" else None)
    out = removal.object_removal(shot, [item])
    e = error(out, truth, hole)
    assert e < limit, (name, method, e)
    assert np.array_equal(out[far], shot[far]) and np.array_equal(shot, before)
    assert out.dtype == np.float32 and out.min() >= 0 and out.max() <= 1
    print(f"1. {method} fill on {name}: error {e:.3f}, rest untouched: OK")

# ---- keep brush ----
truth = backdrop()
shot = with_prop(truth)
cv2.rectangle(shot, (320, 160), (360, 250), (0.1, 0.2, 0.9), -1)  # the product, under the stick's end
keep = [stroke([(340, y), (340, y)], 24) for y in range(170, 245, 10)]
kept = removal.stroke_mask(keep, H, W)
for method in ("smooth", "texture"):
    out = removal.object_removal(shot, [removal.build_item(shot, STICK, keep, method)])
    assert np.array_equal(out[kept], shot[kept]), method
    clean = hole & ~cv2.dilate(kept.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    clean[:, :370] = False
    assert error(out, truth, clean) < 0.03, (method, error(out, truth, clean))
    assert out[clean][:, 2].mean() < 0.3, "the product's colour leaked into the backdrop"
print("2. what is under the keep brush neither changes nor spreads: OK")

# ---- preview and export agree ----
big_truth = cv2.resize(backdrop(), (W * 3, H * 3), interpolation=cv2.INTER_CUBIC)
big = cv2.resize(with_prop(truth), (W * 3, H * 3), interpolation=cv2.INTER_CUBIC)
for method in ("smooth", "texture", "clone"):
    small = cv2.resize(big, (W, H), interpolation=cv2.INTER_AREA)
    item = removal.build_item(small, STICK, method=method, offset=(0, -0.25) if method == "clone" else None)
    full = cv2.resize(removal.object_removal(big, [item]), (W, H), interpolation=cv2.INTER_AREA)
    difference = error(full, removal.object_removal(small, [item]), hole)
    assert difference < 0.015, (method, difference)
print("3. the full-size export matches the preview: OK")

# ---- copy from a spot lines itself up ----
truth = weave()
shot = with_prop(truth)
item = removal.build_item(shot, STICK, method="clone", offset=(5 / W, -87 / H))  # 3 px off each way
assert abs(item["offset"][0] * W) % 12 < 1.5 or abs(item["offset"][0] * W) % 12 > 10.5, item["offset"]
e = error(removal.object_removal(shot, [item]), truth, hole)
assert e < 0.05, e
try:
    removal.build_item(shot, STICK, method="clone", offset=(0.01, 0.0))
    raise AssertionError("copying from the gap itself must be refused")
except ValueError as exc:
    assert "overlaps" in str(exc)
print(f"4. a rough pick snaps into step with the weave (error {e:.3f}); picking the gap is refused: OK")

for bad, words in (([], "Paint"), ([stroke([(0, 200), (599, 200)], 180)], "too much")):
    try:
        removal.build_item(truth, bad)
        raise AssertionError(words)
    except ValueError as exc:
        assert words in str(exc), exc
print("5. nothing painted, or nearly everything, is refused: OK")

# ---- circling an object takes in its inside ----
angles = np.linspace(0, 2 * np.pi, 40)
ring = [stroke([(150 + 60 * np.cos(a), 200 + 50 * np.sin(a)) for a in angles], 4)]
assert removal.stroke_mask(ring, H, W)[200, 150]
assert not removal.stroke_mask(ring, H, W, fill_loops=False)[200, 150], "a Keep loop stays a line"
line = [stroke([(100 + 10 * i, 200) for i in range(20)], 4)]
assert np.array_equal(removal.stroke_mask(line, H, W), removal.stroke_mask(line, H, W, fill_loops=False))
truth = weave()
shot = truth.copy()
cv2.circle(shot, (150, 200), 35, (0, 0, 0), -1)
e = error(removal.object_removal(shot, [removal.build_item(shot, ring, method="texture")]), truth, shot != truth)
assert e < 0.05, e
print(f"6. a loop round an object removes what is inside it (error {e:.3f}): OK")

# ---- an object running off the frame goes completely ----
truth = backdrop()
shot = truth.copy()
cv2.rectangle(shot, (540, 150), (599, 210), (0, 0, 0), -1)
edge = [stroke([(540, y), (599, y)], 8) for y in range(150, 214, 8)]
out = removal.object_removal(shot, [removal.build_item(shot, edge, method="texture")])
assert error(out, truth, shot != truth) < 0.03 and out[150:210, 597:, 0].min() > 0.3
print("7. nothing is left behind at the edge of the frame: OK")

# ---- another shot, and the session ----
with tempfile.TemporaryDirectory() as tmp:
    # a scene with things to line up on
    scene = backdrop()
    for i in range(25):
        x, y = int(rng.integers(20, 300)), int(rng.integers(20, 380))
        cv2.circle(scene, (x, y), int(rng.integers(5, 16)), [float(v) for v in rng.random(3)], -1)
    cv2.rectangle(scene, (300, 180), (360, 240), (0.1, 0.2, 0.9), -1)
    photo = scene.copy()
    cv2.line(photo, (362, 205), (599, 260), (0, 0, 0), 18)
    # the second frame: no stick, camera nudged, a touch brighter
    nudge = np.float32([[1, 0, 4], [0, 1, -3]])
    other = np.clip(cv2.warpAffine(scene, nudge, (W, H), borderMode=cv2.BORDER_REFLECT) * 1.05, 0, 1)

    def save(name, img):
        path = os.path.join(tmp, name)
        cv2.imwrite(path, (cv2.cvtColor(img, cv2.COLOR_RGB2BGR) * 255 + 0.5).astype(np.uint8))
        return path

    path, second = save("with.png", photo), save("without.png", other)
    session = Session()
    session.load(path)
    stick = [stroke([(372, 208), (599, 260)], 16)]
    session.remove_object(stick, method="shot", shot=second)
    rendered = session.stack.render(source_img=session._preview_source())
    painted = removal.stroke_mask(stick, H, W)
    e = error(rendered, scene, painted)
    assert e < 0.025, e
    print(f"8. filled from a nudged, brighter second shot (error {e:.3f}): OK")

    try:
        session.remove_object(stick, method="shot", shot=save("different.png", weave()))
        raise AssertionError("an unrelated photo must be refused")
    except ValueError as exc:
        assert "line up" in str(exc), exc

    os.remove(second)
    assert session.get_removal_overlay()["missing"] == [session._removals()[1][0]["id"]]
    session.render_preview_b64()  # still opens
    try:
        session.export(os.path.join(tmp, "out.jpg"))
        raise AssertionError("export must not silently leave the object in")
    except ValueError as exc:
        assert "missing" in str(exc)
    assert not os.path.exists(os.path.join(tmp, "out.jpg"))
    print("9. unrelated shots are refused; a missing one blocks export, not editing: OK")

    item_id = session._removals()[1][0]["id"]
    session.delete_removal(item_id)
    assert session._removals()[1] == []
    session.undo()
    assert [i["id"] for i in session._removals()[1]] == [item_id]
    session.delete_removal(item_id)
    session.upsert_singleton_op("exposure", {"stops": 0.2})
    assert [o["type"] for o in session.snapshot_settings()] == ["exposure"]
    print("10. delete and undo work, and removals are never copied to other photos: OK")

    # paint on a straightened and cropped picture lands on the right pixels
    session.upsert_singleton_op("exposure", {"stops": 0.0})
    session.upsert_singleton_op("crop", {"left": 20.0, "right": 0.0, "top": 10.0, "bottom": 0.0})
    shown = [{"pts": [[(x - 120) / 480, (y - 40) / 360] for x, y in ((372, 208), (599, 260))], "r": 16 / 480}]
    session.remove_object(shown, method="smooth")
    (item,) = session._removals()[1]
    assert abs(item["strokes"][0]["pts"][0][0] * W - 372) < 2 and abs(item["strokes"][0]["pts"][0][1] * H - 208) < 2
    assert abs(item["strokes"][0]["r"] * W - 16) < 1.5, item["strokes"][0]["r"] * W
    png = np.frombuffer(base64.b64decode(session.get_removal_overlay()["png_b64"]), np.uint8)
    assert cv2.imdecode(png, cv2.IMREAD_UNCHANGED).shape[:2] == (360, 480)
    session.export(os.path.join(tmp, "out.png"))
    exported = cv2.cvtColor(cv2.imread(os.path.join(tmp, "out.png")), cv2.COLOR_BGR2RGB) / 255.0
    assert exported.shape[:2] == (360, 480) and exported[208 - 40 + 8, 500 - 120].max() > 0.2
    print("11. strokes on a cropped photo map back correctly, and export has them: OK")

with tempfile.TemporaryDirectory() as tmp:
    path = os.path.join(tmp, "w.png")
    cv2.imwrite(path, (with_prop(backdrop())[..., ::-1] * 255 + 0.5).astype(np.uint8))
    session = Session()
    session.load(path)
    session.remove_object(STICK, method="texture")
    (first,) = session._removals()[1]
    session.retry_removal(first["id"])
    (second,) = session._removals()[1]
    assert second["id"] == first["id"] and second["variant"] == 1 and second["plan"] != first["plan"]
    session.undo()
    assert session._removals()[1][0]["plan"] == first["plan"]
    session.remove_object(STICK, method="smooth")
    try:
        session.retry_removal(session._removals()[1][1]["id"])
        raise AssertionError("only content-aware fills have variations")
    except ValueError:
        pass
    print("12. Try Again gives a different fill in place, and undo returns the first: OK")

# ---- AI fill, with a stand-in for the model so tests need no download ----
calls = []


def stand_in(image, mask):
    calls.append(mask.sum())
    assert image.shape == (ai_fill.SIZE, ai_fill.SIZE, 3) and mask.shape == (ai_fill.SIZE, ai_fill.SIZE)
    out = image.copy()
    out[mask] = np.median(image[~mask], axis=0)
    return out


real_fill, ai_fill.fill = ai_fill.fill, stand_in
truth = np.full((H * 3, W * 3, 3), (0.5, 0.2, 0.2), np.float32) + rng.normal(0, 0.012, (H * 3, W * 3, 1))
truth = np.clip(truth, 0, 1).astype(np.float32)
big = truth.copy()
cv2.line(big, (990, 600), (1799, 780), (0, 0, 0), 54)
small = cv2.resize(big, (W, H), interpolation=cv2.INTER_AREA)
item = removal.build_item(small, STICK, method="ai")
for size, photo in (((W, H), small), ((W * 3, H * 3), big)):
    out = removal.object_removal(photo, [item])
    mask = removal.stroke_mask(STICK, size[1], size[0])
    assert error(out, cv2.resize(truth, size, interpolation=cv2.INTER_AREA), mask) < 0.02
assert len(calls) == 1, "rendering and exporting must not run the model again"
full = out[cv2.erode(mask.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0]
assert full[:, 0].std() > 0.006, "grain must be put back at full size"
ai_fill.fill = real_fill
path, ai_fill.MODEL_PATH = ai_fill.MODEL_PATH, path + ".missing"
assert ai_fill.status()["state"] in ("no_model", "no_runtime")
try:
    removal.build_item(small, STICK, method="ai")
    raise AssertionError("no model, no AI fill")
except ValueError as exc:
    assert "model" in str(exc) or "ONNX" in str(exc)
assert error(removal.object_removal(big, [item]), truth, mask) < 0.02  # saved fills still render
ai_fill.MODEL_PATH = path
print("13. AI fill: model run once, grain restored at full size, renders without the model: OK")

with tempfile.TemporaryDirectory() as tmp:
    import pathlib
    wrong = os.path.join(tmp, "wrong.bin")
    with open(wrong, "wb") as f:
        f.write(b"not the model")
    saved = ai_fill.MODEL_PATH, ai_fill.MODEL_URL
    ai_fill.MODEL_PATH, ai_fill.MODEL_URL = os.path.join(tmp, "m", "model.onnx"), pathlib.Path(wrong).as_uri()
    ai_fill._download.update(running=True, done=0, error=None)
    ai_fill._fetch()
    assert not os.path.exists(ai_fill.MODEL_PATH) and not os.path.exists(ai_fill.MODEL_PATH + ".part")
    assert "not the expected model" in ai_fill.status()["error"]
    ai_fill.MODEL_PATH, ai_fill.MODEL_URL = saved
    ai_fill._download.update(done=0, error=None)
    print("14. a download that isn't the expected model is thrown away: OK")

print("All removal tests passed.")
