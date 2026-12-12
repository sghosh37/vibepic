# Copyright (C) 2026 Suman Ghosh
# SPDX-License-Identifier: GPL-3.0-only

"""
EXIF metadata: view all tags, edit a small allowed subset. Non-destructive like
everything else in this app - overrides are stored alongside a photo's other
edits and only written into the exported file. RAW sources are read-only
(writing safely into proprietary RAW containers needs an external tool this
app doesn't depend on); JPEG/TIFF/PNG sources are read/write.
"""
from __future__ import annotations
import os
import struct
import zlib

import exifread
from PIL import ImageCms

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


def read_editable(abs_path: str) -> dict[str, str]:
    """The owner, copyright and description already in a file."""
    tags = read_all_fields(abs_path)
    found = {name: tags.get(key, "").strip() for name, key in EDITABLE_FIELD_READ_KEYS.items()}
    return {name: value for name, value in found.items() if value}


# ---- writing details into an exported file ----
#
# Everything here adds blocks to a finished JPEG, PNG or TIFF without decoding
# it, so it can never change a pixel.

# What is carried over from the original. A list of what to keep, not of what
# to drop: maker notes, serial numbers and orientation (already applied to the
# pixels) must never come along by accident.
_CAMERA_IFD0 = {0x010F, 0x0110, 0x0132}  # make, model, date
_CAMERA_EXIF = {
    0x829A, 0x829D, 0x8822, 0x8827, 0x9003, 0x9004, 0x9011,  # exposure, f-number, ISO, date taken
    0x9201, 0x9202, 0x9204, 0x9207, 0x9209, 0x920A,          # metering, bias, flash, focal length
    0xA402, 0xA403, 0xA405, 0xA432, 0xA433, 0xA434,          # modes and lens
}
_GPS = {0, 1, 2, 3, 4, 5, 6, 7, 16, 17, 18, 29}
_EXIF_POINTER, _GPS_POINTER, _ICC_TAG = 0x8769, 0x8825, 0x8773
_ASCII, _LONG, _UNDEFINED = 2, 4, 7


def srgb_profile() -> bytes:
    return ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()


def _pack(field_type: int, values) -> tuple[int, int, bytes]:
    """One EXIF value as (type, count, bytes)."""
    if field_type == _ASCII:
        data = str(values).encode("utf-8") + b"\x00"
        return field_type, len(data), data
    if field_type in (1, _UNDEFINED):
        data = bytes(values)
    elif field_type in (5, 10):
        code = "<II" if field_type == 5 else "<ii"
        data = b"".join(struct.pack(code, v.numerator, v.denominator) for v in values)
    else:
        code = {3: "<H", 4: "<I", 9: "<i"}[field_type]
        data = b"".join(struct.pack(code, v) for v in values)
    return field_type, len(values), data


def read_camera_details(source_path: str, keep_location: bool = False) -> tuple[dict, dict, dict]:
    """(main, exif, gps) entries to carry from the original photo. GPS stays
    empty unless the location was explicitly asked for."""
    try:
        with open(source_path, "rb") as f:
            tags = exifread.process_file(f, details=False)
    except Exception:
        return {}, {}, {}
    main, exif, gps = {}, {}, {}
    for key, tag in tags.items():
        group = key.split(" ", 1)[0]
        if group == "Image" and tag.tag in _CAMERA_IFD0:
            target = main
        elif group == "EXIF" and tag.tag in _CAMERA_EXIF:
            target = exif
        elif group == "GPS" and tag.tag in _GPS and keep_location:
            target = gps
        else:
            continue
        try:
            target[tag.tag] = _pack(int(tag.field_type), tag.values)
        except (KeyError, TypeError, ValueError, AttributeError, struct.error):
            continue  # a malformed value is left out rather than failing the export
    return main, exif, gps


def _ifd(entries: dict, offset: int, existing: dict | None = None) -> bytes:
    """One little-endian image file directory placed at `offset`, followed by
    the values too long to sit inside it. `existing` holds ready-made 12-byte
    entries of a file being extended."""
    rows = dict(existing or {})
    data_at = offset + 2 + 12 * len(set(rows) | set(entries)) + 4
    data = b""
    for tag, (field_type, count, value) in sorted(entries.items()):
        if len(value) <= 4:
            stored = value.ljust(4, b"\x00")
        else:
            stored = struct.pack("<I", data_at + len(data))
            data += value + b"\x00" * (len(value) % 2)
        rows[tag] = struct.pack("<HHI", tag, field_type, count) + stored
    body = b"".join(rows[tag] for tag in sorted(rows))
    return struct.pack("<H", len(rows)) + body + b"\x00\x00\x00\x00" + data


def _directories(main: dict, exif: dict, gps: dict, offset: int, existing: dict | None = None) -> bytes:
    """The main directory at `offset` with the camera and GPS ones after it."""
    main = dict(main)
    subs = [(pointer, entries) for pointer, entries in ((_EXIF_POINTER, exif), (_GPS_POINTER, gps)) if entries]
    for pointer, _ in subs:
        main[pointer] = (_LONG, 1, b"\x00" * 4)  # placeholder: the size is already final
    at = offset + len(_ifd(main, offset, existing))
    blocks = []
    for pointer, entries in subs:
        main[pointer] = (_LONG, 1, struct.pack("<I", at))
        blocks.append(_ifd(entries, at))
        at += len(blocks[-1])
    return b"".join([_ifd(main, offset, existing), *blocks])


def _into_jpeg(data: bytes, exif: bytes | None, icc: bytes, dpi: int | None) -> bytes:
    if data[:2] != b"\xff\xd8":
        raise ValueError("Not a JPEG file")
    at = 2
    if data[2:4] == b"\xff\xe0":  # keep the JFIF header first
        at += 2 + int.from_bytes(data[4:6], "big")
        if dpi and data[6:11] == b"JFIF\x00":  # its own resolution field: unit 1 is per inch
            data = data[:13] + struct.pack(">BHH", 1, dpi, dpi) + data[18:]
    blocks = b""
    for marker, payload in ((0xE1, b"Exif\x00\x00" + exif if exif else None),
                            (0xE2, b"ICC_PROFILE\x00\x01\x01" + icc)):
        if payload is None:
            continue
        if len(payload) + 2 > 0xFFFF:
            raise ValueError("Metadata is too long for a JPEG file")
        blocks += bytes([0xFF, marker]) + (len(payload) + 2).to_bytes(2, "big") + payload
    return data[:at] + blocks + data[at:]


def _into_png(data: bytes, exif: bytes | None, icc: bytes, dpi: int | None) -> bytes:
    def chunk(name: bytes, body: bytes) -> bytes:
        return len(body).to_bytes(4, "big") + name + body + zlib.crc32(name + body).to_bytes(4, "big")

    blocks = chunk(b"iCCP", b"sRGB\x00\x00" + zlib.compress(icc))
    if dpi:  # PNG counts pixels per metre
        blocks += chunk(b"pHYs", struct.pack(">IIB", round(dpi / 0.0254), round(dpi / 0.0254), 1))
    if exif:
        blocks += chunk(b"eXIf", exif)
    return data[:33] + blocks + data[33:]  # straight after the IHDR header


def _into_tiff(data: bytes, main: dict, exif: dict, gps: dict, icc: bytes) -> bytes:
    """Append a new main directory that keeps the picture's own entries and
    adds ours, then point the file header at it."""
    if data[:4] != b"II*\x00":
        raise ValueError("Unexpected TIFF layout")
    start = struct.unpack_from("<I", data, 4)[0]
    existing = {}
    for i in range(struct.unpack_from("<H", data, start)[0]):
        row = data[start + 2 + 12 * i:start + 14 + 12 * i]
        existing[struct.unpack_from("<H", row)[0]] = row
    data += b"\x00" * (len(data) % 2)
    main = {**main, _ICC_TAG: (_UNDEFINED, len(icc), icc)}
    return data[:4] + struct.pack("<I", len(data)) + data[8:] + _directories(main, exif, gps, len(data), existing)


def embed(path: str, fields: dict | None = None, camera: tuple[dict, dict, dict] | None = None,
          dpi: int | None = None) -> None:
    """Tag a just-written JPEG, PNG or TIFF as sRGB, and add the owner,
    copyright and description, any camera details from the original, and the
    print resolution (which tells a layout program how large to place it)."""
    ext = os.path.splitext(path)[1].lower()
    if ext not in SAVABLE_EXIF_EXTENSIONS:
        return
    main, exif, gps = camera or ({}, {}, {})
    main = dict(main)
    for name, value in (fields or {}).items():
        if name in EDITABLE_FIELDS and value:
            main[EDITABLE_FIELDS[name]] = _pack(_ASCII, value)

    if dpi:
        density = struct.pack("<II", dpi, 1)
        main.update({0x011A: (5, 1, density), 0x011B: (5, 1, density), 0x0128: (3, 1, struct.pack("<H", 2))})

    with open(path, "rb") as f:
        data = f.read()
    icc = srgb_profile()
    if ext in (".tif", ".tiff"):
        data = _into_tiff(data, main, exif, gps, icc)
    else:
        block = b"II*\x00" + struct.pack("<I", 8) + _directories(main, exif, gps, 8) if main or exif or gps else None
        data = (_into_png if ext == ".png" else _into_jpeg)(data, block, icc, dpi)
    tmp_path = path + ".metatmp"
    with open(tmp_path, "wb") as f:
        f.write(data)
    os.replace(tmp_path, path)
