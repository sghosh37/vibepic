# Copyright (C) 2026 Suman Ghosh
# SPDX-License-Identifier: GPL-3.0-only

"""
EXIF metadata: view all tags, edit a small allowed subset. Non-destructive like
everything else in this app - overrides are stored alongside a photo's other
edits and only written into the file at export time. RAW sources are read-only
(writing safely into proprietary RAW containers needs an external tool this
app doesn't depend on); JPEG/TIFF/PNG sources are read/write.
"""
from __future__ import annotations
import os

import exifread
from PIL import Image

from .library import SAVABLE_EXTENSIONS as SAVABLE_EXIF_EXTENSIONS

# The classic universally-supported user-writable EXIF (IFD0) tags. UserComment
# was deliberately left out: it lives in the Exif sub-IFD with an EXIF-spec
# charset-prefix requirement, and verified NOT to round-trip cleanly through
# Pillow's flat getexif() API - not worth shipping a silently-broken field.
EDITABLE_FIELDS: dict[str, int] = {
    "ImageDescription": 0x010E,
    "Artist": 0x013B,
    "Copyright": 0x8298,
}
EDITABLE_FIELD_READ_KEYS: dict[str, str] = {
    "ImageDescription": "Image ImageDescription",
    "Artist": "Image Artist",
    "Copyright": "Image Copyright",
}


def is_metadata_editable(path: str) -> bool:
    return os.path.splitext(path)[1].lower() in SAVABLE_EXIF_EXTENSIONS


def read_all_fields(abs_path: str) -> dict[str, str]:
    """All EXIF tags as printable strings. Some RAW containers (.cr3/.raf) aren't
    TIFF-based and may not parse at all - fail soft, never crash the caller."""
    try:
        with open(abs_path, "rb") as f:
            tags = exifread.process_file(f, details=False)
    except Exception:
        return {}
    return {
        k: str(v) for k, v in tags.items()
        if k not in ("JPEGThumbnail", "TIFFThumbnail")
    }


def apply_overrides(path: str, overrides: dict[str, str]) -> None:
    """Write the allowed editable fields into an already-saved JPEG/TIFF/PNG file."""
    tmp_path = path + ".metatmp"
    with Image.open(path) as img:
        img.load()
        fmt = img.format  # the temp path's extension doesn't tell Pillow the format
        exif = img.getexif()
        for name, value in overrides.items():
            tag_id = EDITABLE_FIELDS.get(name)
            if tag_id is not None:
                exif[tag_id] = value
        img.save(tmp_path, format=fmt, exif=exif)
    os.replace(tmp_path, path)
