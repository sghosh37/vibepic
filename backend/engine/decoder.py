# Copyright (C) 2026 Suman Ghosh
# SPDX-License-Identifier: GPL-3.0-only

"""
Image decoding. RAW formats (.ARW, .CR2, .CR3, .NEF, .DNG, ...) go through
rawpy/libraw. Standard formats (.jpg, .png, .tiff) go through OpenCV.
Always returns float32 RGB in [0, 1].
"""
from __future__ import annotations
import numpy as np
import cv2
import os

try:
    import rawpy
    RAWPY_AVAILABLE = True
except ImportError:
    RAWPY_AVAILABLE = False

MIN_LIMITED_QUALITY = 30  # below this a JPEG looks visibly broken

RAW_EXTENSIONS = {".arw", ".cr2", ".cr3", ".nef", ".dng", ".raf", ".orf", ".rw2"}


def is_raw(path: str) -> bool:
    return os.path.splitext(path)[1].lower() in RAW_EXTENSIONS


def _load_standard_image(path: str) -> np.ndarray:
    # ANYDEPTH keeps 16-bit TIFF/PNG at 16 bits instead of truncating to 8.
    bgr = cv2.imread(path, cv2.IMREAD_COLOR | cv2.IMREAD_ANYDEPTH)
    if bgr is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    if np.issubdtype(rgb.dtype, np.integer):
        return rgb.astype(np.float32) / float(np.iinfo(rgb.dtype).max)
    return np.clip(rgb.astype(np.float32), 0.0, 1.0)


def load_image(path: str, half_size: bool = False) -> np.ndarray:
    """Load any supported image into float32 RGB [0, 1].

    half_size: for RAW sources, skip the full per-pixel demosaic and bin each
    2x2 sensor block instead - a few hundred ms instead of multiple seconds on
    a modern RAW file, at roughly half the linear resolution. Intended for
    interactive editing/preview, which downsamples further anyway (see
    Session.render_preview_b64's PREVIEW_MAX_DIM). Export always re-decodes
    with half_size=False for full quality - never reuses a half_size decode.
    """
    if is_raw(path):
        if not RAWPY_AVAILABLE:
            raise RuntimeError(
                "rawpy is not installed. Run: pip install rawpy\n"
                "(This machine's sandbox has no internet access to install it; "
                "install it on your actual dev machine.)"
            )
        try:
            with rawpy.imread(path) as raw:
                # use_camera_wb: honor the camera's as-shot white balance as the starting point,
                # since our white_balance op then adjusts *relative* to that baseline
                rgb = raw.postprocess(
                    use_camera_wb=True,
                    half_size=half_size,
                    no_auto_bright=True,
                    output_bps=16,
                )
        except rawpy.LibRawFileUnsupportedError:
            # Some mobile apps/cameras write JPEG-backed files with a .dng
            # extension. LibRaw rejects them, but OpenCV can still open the
            # actual image payload.
            return _load_standard_image(path)
        return (rgb.astype(np.float32) / 65535.0)
    return _load_standard_image(path)


def save_image(img: np.ndarray, path: str, quality: int = 95,
               exif_overrides: dict | None = None, bit_depth: int = 8,
               source_path: str | None = None, keep_location: bool = False,
               dpi: int | None = None, max_bytes: int | None = None) -> int:
    """Save float32 RGB [0, 1] to a standard output format (jpg/png/tiff).

    bit_depth=16 is TIFF-only (Photoshop/Lightroom-compatible full-precision
    export) - the caller is responsible for pairing it with a .tif/.tiff path;
    this just asserts that pairing rather than silently writing a broken file.

    source_path: the original photo, to carry its camera details (and, only
    with keep_location, where it was taken) into the new file.

    max_bytes: JPEG only. Lower the quality as far as needed (never below
    MIN_LIMITED_QUALITY) to fit, or raise without writing anything.
    Returns the quality used.
    """
    from . import metadata  # deferred: avoids decoder<->metadata<->library import cycle
    ext = os.path.splitext(path)[1].lower()
    if bit_depth == 16:
        assert ext in (".tif", ".tiff"), f"bit_depth=16 requires a .tif/.tiff path, got {path}"
        out = np.clip(img * 65535.0, 0, 65535).astype(np.uint16)
    else:
        out = np.clip(img * 255.0, 0, 255).astype(np.uint8)
    bgr = cv2.cvtColor(out, cv2.COLOR_RGB2BGR)
    jpeg = ext in (".jpg", ".jpeg")
    # Read before writing, in case the export replaces the original.
    camera = metadata.read_camera_details(source_path, keep_location) if source_path else None

    def write(target: str, q: int) -> None:
        if not cv2.imwrite(target, bgr, [cv2.IMWRITE_JPEG_QUALITY, q] if jpeg else []):
            raise IOError(f"Failed to write image: {path}")
        metadata.embed(target, exif_overrides, camera, dpi)

    if not (jpeg and max_bytes):
        write(path, quality)
        return quality

    # The limit covers the finished file, details and all, so each try is a
    # whole write, to one side until the right quality is known.
    trial, best = path + ".part" + ext, path + ".best" + ext
    low, high, chosen = min(MIN_LIMITED_QUALITY, quality), quality, None
    try:
        q = quality  # most photos fit as asked; try that first
        while low <= high:
            write(trial, q)
            if os.path.getsize(trial) <= max_bytes:
                os.replace(trial, best)
                chosen, low = q, q + 1
            else:
                high = q - 1
            q = (low + high) // 2
        if chosen is None:
            h, w = img.shape[:2]
            raise ValueError(f"Cannot fit this photo in {max_bytes // 1000} KB at {w} x {h} px. "
                             "Choose a smaller size or a larger limit.")
        os.replace(best, path)
    finally:
        for leftover in (trial, best):
            if os.path.exists(leftover):
                os.remove(leftover)
    return chosen


_SHARPEN_AMOUNTS = {"low": 0.4, "standard": 0.7, "high": 1.1}


def sharpen_output(img: np.ndarray, level: str) -> np.ndarray:
    """Restore the crispness lost in downsizing. Applied to the finished,
    resized picture, on brightness only so edges don't pick up colour fringes."""
    amount = _SHARPEN_AMOUNTS.get(level)
    if not amount:
        return img
    lum = img @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
    detail = lum - cv2.GaussianBlur(lum, (0, 0), 0.7)
    detail *= np.clip(np.abs(detail) / 0.01, 0.0, 1.0)  # leave faint grain alone
    return np.clip(img + amount * detail[..., None], 0.0, 1.0)


def resize_to_fit(img: np.ndarray, target_w: int, target_h: int) -> np.ndarray:
    """Scale img to fit within target_w x target_h, preserving aspect ratio -
    the whole photo is always kept (no cropping). Never upscales beyond the
    source's native resolution."""
    h, w = img.shape[:2]
    scale = min(target_w / w, target_h / h)
    if scale >= 1.0:
        return img
    new_w, new_h = max(1, round(w * scale)), max(1, round(h * scale))
    return cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)


def resize_to_fill(img: np.ndarray, target_w: int, target_h: int) -> np.ndarray:
    """Scale and center-crop to exactly target_w x target_h.

    Used for social-media formats where the delivered pixel dimensions and
    aspect ratio are the point. Unlike resize_to_fit, this may crop edges and
    may upscale if the requested output is larger than the source.
    """
    h, w = img.shape[:2]
    scale = max(target_w / w, target_h / h)
    resized_w, resized_h = max(1, round(w * scale)), max(1, round(h * scale))
    interpolation = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
    resized = cv2.resize(img, (resized_w, resized_h), interpolation=interpolation)
    x0 = max(0, (resized_w - target_w) // 2)
    y0 = max(0, (resized_h - target_h) // 2)
    return resized[y0:y0 + target_h, x0:x0 + target_w]
