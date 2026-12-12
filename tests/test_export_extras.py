# Copyright (C) 2026 Suman Ghosh
# SPDX-License-Identifier: GPL-3.0-only

"""Watermark, file-size limit and saved export presets."""
import isolate  # noqa: F401  (keeps tests away from your real settings)

import os
import tempfile

import numpy as np
from PIL import Image

from backend.api import export_presets
from backend.engine.decoder import save_image
from backend.engine.watermark import apply_watermark

grey = np.full((600, 900, 3), 0.5, np.float32)
assert apply_watermark(grey, None) is grey and apply_watermark(grey, {"text": "   "}) is grey

corners = {"bottom-right": (1, 1), "bottom-left": (1, 0), "top-right": (0, 1), "top-left": (0, 0)}
for position, (row, column) in corners.items():
    out = apply_watermark(grey, {"text": "© A Person", "position": position, "size": 5, "opacity": 100})
    ys, xs = np.nonzero(np.abs(out - grey).max(axis=2) > 0.2)
    assert len(ys) > 50, position
    assert (ys.mean() > 300) == bool(row) and (xs.mean() > 450) == bool(column), position
    assert out.min() >= 0 and out.max() <= 1
    assert np.array_equal(out[250:350, 400:500], grey[250:350, 400:500])
assert np.all(grey == 0.5), "the input must not be changed"
print("1. watermark lands in the chosen corner and leaves the rest alone: OK")

faint = apply_watermark(grey, {"text": "Name", "opacity": 20})
strong = apply_watermark(grey, {"text": "Name", "opacity": 100})
assert np.abs(faint - grey).max() < np.abs(strong - grey).max()
white = np.ones((600, 900, 3), np.float32)
assert (1 - apply_watermark(white, {"text": "Name", "opacity": 100}).min()) > 0.2, "invisible on white"
narrow = np.full((300, 100, 3), 0.5, np.float32)
apply_watermark(narrow, {"text": "A very long studio name and more " * 3, "size": 15})
print("2. opacity works, text shows on white, long text fits a narrow picture: OK")

noise = np.random.default_rng(3).random((600, 900, 3)).astype(np.float32)
with tempfile.TemporaryDirectory() as tmp:
    path = os.path.join(tmp, "a.jpg")
    assert save_image(noise, path) == 95
    full = os.path.getsize(path)
    limit = full // 2
    used = save_image(noise, path, max_bytes=limit, exif_overrides={"Artist": "A Person"})
    assert 30 <= used < 95 and os.path.getsize(path) <= limit, (used, os.path.getsize(path), limit)
    with Image.open(path) as opened:
        assert opened.getexif()[0x013B] == "A Person" and opened.info["icc_profile"]
    # one step better would not have fitted
    other = os.path.join(tmp, "b.jpg")
    save_image(noise, other, quality=used + 1, exif_overrides={"Artist": "A Person"})
    assert os.path.getsize(other) > limit
    assert save_image(noise, path, max_bytes=full * 2) == 95
    print(f"3. size limit: highest quality that fits (95 -> {used}), details included: OK")

    before = open(path, "rb").read()
    try:
        save_image(noise, path, max_bytes=2000)
        raise AssertionError("an impossible limit should fail")
    except ValueError as e:
        assert "Cannot fit" in str(e)
    assert open(path, "rb").read() == before and sorted(os.listdir(tmp)) == ["a.jpg", "b.jpg"]
    print("4. an impossible limit fails, leaving the old file and no leftovers: OK")

    png = os.path.join(tmp, "c.png")
    save_image(noise, png, max_bytes=2000)
    assert os.path.getsize(png) > 2000
    print("5. the limit is for JPG only: OK")

assert export_presets.list_presets() == []
export_presets.save_preset("  Web   small ", {"format": "jpg", "long_edge": "2048", "limit_on": True,
                                             "keep_location": True, "owner": "x", "quality": None})
assert export_presets.list_presets() == [
    {"name": "Web small", "settings": {"format": "jpg", "long_edge": "2048", "limit_on": True}}]
export_presets.save_preset("Web small", {"format": "png"})
assert export_presets.list_presets()[0]["settings"] == {"format": "png"}
export_presets.delete_preset("Web small")
assert export_presets.list_presets() == []
for bad in (lambda: export_presets.save_preset(" ", {"format": "jpg"}),
            lambda: export_presets.delete_preset("missing")):
    try:
        bad()
        raise AssertionError("should have failed")
    except ValueError:
        pass
print("6. export presets save, replace, delete; no GPS switch or owner stored: OK")

print("All export extras tests passed.")
