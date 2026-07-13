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

RAW_EXTENSIONS = {".arw", ".cr2", ".cr3", ".nef", ".dng", ".raf", ".orf", ".rw2"}


def is_raw(path: str) -> bool:
    return os.path.splitext(path)[1].lower() in RAW_EXTENSIONS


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
        with rawpy.imread(path) as raw:
            # use_camera_wb: honor the camera's as-shot white balance as the starting point,
            # since our white_balance op then adjusts *relative* to that baseline
            rgb = raw.postprocess(
                use_camera_wb=True,
                half_size=half_size,
                no_auto_bright=True,
                output_bps=16,
            )
        return (rgb.astype(np.float32) / 65535.0)
    else:
        bgr = cv2.imread(path, cv2.IMREAD_COLOR)
        if bgr is None:
            raise FileNotFoundError(f"Could not read image: {path}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        return (rgb.astype(np.float32) / 255.0)


def save_image(img: np.ndarray, path: str, quality: int = 95,
               exif_overrides: dict | None = None) -> None:
    """Save float32 RGB [0, 1] to a standard output format (jpg/png/tiff)."""
    out = np.clip(img * 255.0, 0, 255).astype(np.uint8)
    bgr = cv2.cvtColor(out, cv2.COLOR_RGB2BGR)
    ext = os.path.splitext(path)[1].lower()
    params = [cv2.IMWRITE_JPEG_QUALITY, quality] if ext in (".jpg", ".jpeg") else []
    ok = cv2.imwrite(path, bgr, params)
    if not ok:
        raise IOError(f"Failed to write image: {path}")

    if exif_overrides:
        from . import metadata  # deferred: avoids decoder<->metadata<->library import cycle
        if metadata.is_metadata_editable(path):
            metadata.apply_overrides(path, exif_overrides)
