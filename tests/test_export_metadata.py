# Copyright (C) 2026 Suman Ghosh
# SPDX-License-Identifier: GPL-3.0-only

"""Exported files: sRGB profile, details and camera info, without touching pixels."""
import isolate  # noqa: F401  (keeps tests away from your real settings)

import os
import tempfile

import cv2
import exifread
import numpy as np
from PIL import Image
from PIL.TiffImagePlugin import IFDRational

from backend.engine.decoder import save_image, sharpen_output
from backend.engine.metadata import srgb_profile

img = np.random.default_rng(5).random((300, 400, 3)).astype(np.float32)
details = {"Artist": "A Person", "Copyright": "Copyright (c) A Person", "ImageDescription": "A plant"}


def tags_of(path):
    with open(path, "rb") as f:
        return {k: str(v) for k, v in exifread.process_file(f, details=False).items()}


with tempfile.TemporaryDirectory() as tmp:
    for ext, depth in ((".jpg", 8), (".png", 8), (".tif", 8), (".tiff", 16)):
        out = os.path.join(tmp, f"tagged{depth}{ext}")
        save_image(img, out, exif_overrides=details, bit_depth=depth)
        wanted = np.clip(img * (65535 if depth == 16 else 255), 0, 255 if depth == 8 else 65535)
        wanted = cv2.cvtColor(wanted.astype(np.uint16 if depth == 16 else np.uint8), cv2.COLOR_RGB2BGR)
        if ext == ".jpg":
            wanted = cv2.imdecode(cv2.imencode(ext, wanted, [cv2.IMWRITE_JPEG_QUALITY, 95])[1], cv2.IMREAD_UNCHANGED)
        got = cv2.imread(out, cv2.IMREAD_UNCHANGED)
        assert got.dtype == wanted.dtype and np.array_equal(got, wanted), f"{ext}/{depth}: pixels changed"
        with Image.open(out) as opened:
            opened.load()
            assert opened.info.get("icc_profile")[36:40] == b"acsp", f"{ext}: no colour profile"
            assert len(opened.info["icc_profile"]) == len(srgb_profile())
            exif = opened.getexif()
            assert (exif[0x013B], exif[0x8298], exif[0x010E]) == tuple(details.values()), dict(exif)
    print("1. JPEG, PNG, 8 and 16-bit TIFF: same pixels, sRGB profile, details: OK")

    # an original with camera, exposure, GPS, a serial number and a rotation flag
    source = os.path.join(tmp, "original.jpg")
    exif = Image.Exif()
    exif[0x010F], exif[0x0110], exif[0x0112] = "Canon", "EOS 80D", 6
    exif[0x8769] = {0x829A: IFDRational(1, 250), 0x829D: IFDRational(28, 10), 0x8827: 400,
                    0x9003: "2026:12:01 09:30:00", 0x9204: IFDRational(-2, 3),
                    0xA434: "EF100mm f/2.8L", 0xA431: "SERIAL123"}
    exif[0x8825] = {1: "N", 2: (IFDRational(12), IFDRational(58), IFDRational(30)),
                    3: "E", 4: (IFDRational(77), IFDRational(35), IFDRational(0))}
    Image.new("RGB", (40, 30)).save(source, exif=exif)

    for ext, depth in ((".jpg", 8), (".png", 8), (".tiff", 16)):
        out = os.path.join(tmp, "camera" + ext)
        save_image(img, out, source_path=source, bit_depth=depth, exif_overrides={"Artist": "Me"})
        tags = tags_of(out) if ext != ".png" else None
        with Image.open(out) as opened:
            opened.load()
            main = opened.getexif()
            sub, gps = main.get_ifd(0x8769), main.get_ifd(0x8825)
        assert (main[0x010F], main[0x0110], main[0x013B]) == ("Canon", "EOS 80D", "Me")
        assert float(sub[0x829A]) == 0.004 and sub[0x8827] == 400 and sub[0xA434] == "EF100mm f/2.8L"
        assert round(float(sub[0x9204]), 3) == -0.667 and sub[0x9003] == "2026:12:01 09:30:00"
        assert 0x0112 not in main and 0xA431 not in sub and not gps, "rotation, serial or location leaked"
        if tags:
            assert tags["EXIF FNumber"] == "14/5", tags
    print("2. camera details carried; no rotation flag, serial number or location: OK")

    out = os.path.join(tmp, "located.jpg")
    save_image(img, out, source_path=source, keep_location=True)
    with Image.open(out) as opened:
        gps = opened.getexif().get_ifd(0x8825)
    assert gps[1] == "N" and [float(v) for v in gps[2]] == [12, 58, 30]
    print("3. location is included only when asked for: OK")

    same = os.path.join(tmp, "over.jpg")
    Image.new("RGB", (40, 30)).save(same, exif=exif)
    save_image(img, same, source_path=same)
    assert tags_of(same)["Image Model"] == "EOS 80D"
    print("4. exporting over the original keeps its camera details: OK")

with tempfile.TemporaryDirectory() as tmp:
    for ext, depth in ((".jpg", 8), (".png", 8), (".tiff", 16)):
        out = os.path.join(tmp, "print" + ext)
        save_image(img, out, bit_depth=depth, dpi=240)
        with Image.open(out) as opened:
            opened.load()
            assert [round(float(v)) for v in opened.info["dpi"]] == [240, 240], (ext, opened.info.get("dpi"))
            assert opened.size == (400, 300)
        assert cv2.imread(out, cv2.IMREAD_UNCHANGED) is not None
print("5. the chosen DPI is recorded in JPEG, PNG and TIFF: OK")

edge = np.full((60, 60, 3), 0.3, np.float32)
edge[:, 30:] = 0.7
assert sharpen_output(edge, "off") is edge
steps = [float(np.ptp(sharpen_output(edge, level))) for level in ("low", "standard", "high")]
assert 0.4 < steps[0] < steps[1] < steps[2], steps
flat = np.full((60, 60, 3), 0.5, np.float32)
assert np.allclose(sharpen_output(flat, "high"), flat, atol=1e-6)
print("6. sharpening strengthens edges by level and leaves flat areas alone: OK")

print("All export metadata tests passed.")
