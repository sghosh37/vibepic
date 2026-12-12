# Copyright (C) 2026 Suman Ghosh
# SPDX-License-Identifier: GPL-3.0-only

"""Adding owner or copyright details must not re-compress the photo."""
import isolate  # noqa: F401  (keeps tests away from your real settings)

import os
import tempfile

import numpy as np
from PIL import Image

from backend.engine.decoder import save_image
from backend.engine.metadata import apply_overrides

img = np.random.default_rng(5).random((300, 400, 3)).astype(np.float32)
details = {"Artist": "A Person", "Copyright": "Copyright (c) A Person", "ImageDescription": "A plant"}

with tempfile.TemporaryDirectory() as tmp:
    for ext in (".jpg", ".png", ".tif"):
        plain, tagged = os.path.join(tmp, "plain" + ext), os.path.join(tmp, "tagged" + ext)
        save_image(img, plain)
        save_image(img, tagged, exif_overrides=details)
        with Image.open(plain) as a, Image.open(tagged) as b:
            assert np.array_equal(np.asarray(a), np.asarray(b)), f"{ext}: pixels changed"
            exif = b.getexif()
            assert (exif[0x013B], exif[0x8298], exif[0x010E]) == tuple(details.values()), dict(exif)
            if ext == ".jpg":
                assert a.quantization == b.quantization
    print("1. JPEG, PNG and TIFF keep identical pixels and carry the details: OK")

    path = os.path.join(tmp, "tagged.jpg")
    apply_overrides(path, {"Copyright": "Second notice"})
    with Image.open(path) as out:
        assert out.getexif()[0x8298] == "Second notice" and out.getexif()[0x013B] == "A Person"
    with open(path, "rb") as f:
        assert f.read().count(b"Exif\x00\x00") == 1
    print("2. writing again replaces the block and keeps the other fields: OK")

print("All export metadata tests passed.")
