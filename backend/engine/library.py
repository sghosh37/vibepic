# Copyright (C) 2026 Suman Ghosh
# SPDX-License-Identifier: GPL-3.0-only

"""
Library folder scanning, thumbnail generation (with an on-disk cache), and
bulk folder export. Pure functions taking explicit paths as arguments - no
hidden global state, same style as ops.py.
"""
from __future__ import annotations
import os
import hashlib
import time
import cv2
import numpy as np

from . import removal
from .decoder import RAW_EXTENSIONS, load_image, save_image
from .edit_stack import EditStack, EditOp

try:
    import rawpy
    RAWPY_AVAILABLE = True
except ImportError:
    RAWPY_AVAILABLE = False

IMAGE_EXTENSIONS = RAW_EXTENSIONS  # Library folders only show RAW shots - a JPEG
# sitting next to its own RAW is almost always the same shot twice, not a
# separate photo worth its own grid entry. Standalone Browse Photo (single-file
# picker) and export/metadata output formats are unaffected - they use
# SAVABLE_EXTENSIONS below, a different concern entirely.
SAVABLE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}

APP_CACHE_ROOT = os.path.join(os.path.expanduser("~"), ".vibepic", "cache")


def scan_folder(root: str) -> list[str]:
    """Recursively find images under root, returning paths relative to root."""
    found = []
    for dirpath, _dirnames, filenames in os.walk(root):
        for name in filenames:
            if os.path.splitext(name)[1].lower() in IMAGE_EXTENSIONS:
                abs_path = os.path.join(dirpath, name)
                found.append(os.path.relpath(abs_path, root))
    return sorted(found)


def prefer_raw_sibling(folder: str, filename: str, wait_s: float = 1.5) -> str:
    """When a camera captures RAW+JPEG together, a tethering tool's "last
    captured file" report can name either half of the pair - prefer the RAW
    file when its sibling exists, matching how the Library grid already
    treats RAW as the canonical file for a shot (see IMAGE_EXTENSIONS above:
    a JPEG next to its own RAW is the same shot twice, not a separate photo).
    A short bounded wait covers the RAW sibling still being mid-transfer
    when this is called."""
    base, ext = os.path.splitext(filename)
    if ext.lower() in RAW_EXTENSIONS:
        return filename
    deadline = time.monotonic() + wait_s
    while True:
        for raw_ext in RAW_EXTENSIONS:
            if os.path.exists(os.path.join(folder, base + raw_ext)):
                return base + raw_ext
        if time.monotonic() >= deadline:
            return filename
        time.sleep(0.15)


def _orient_embedded(bgr: np.ndarray, flip: int) -> np.ndarray:
    """Rotate a camera's embedded preview to match the RAW's orientation flag
    (LibRaw: 3 = 180, 5 = 90 counter-clockwise, 6 = 90 clockwise). A quarter
    turn is skipped if the preview is already portrait."""
    if flip == 3:
        return cv2.rotate(bgr, cv2.ROTATE_180)
    if flip in (5, 6) and bgr.shape[1] > bgr.shape[0]:
        return cv2.rotate(bgr, cv2.ROTATE_90_COUNTERCLOCKWISE if flip == 5 else cv2.ROTATE_90_CLOCKWISE)
    return bgr


def preview_bytes(abs_path: str, max_dim: int | None = 2000) -> bytes:
    """JPEG for culling: the preview the camera embedded in the RAW, so no
    demosaic is needed. max_dim=None returns it at its own size. It shows the
    camera's rendering, not vibePic edits."""
    if max_dim is None and RAWPY_AVAILABLE:
        try:
            with rawpy.imread(abs_path) as raw:
                thumb = raw.extract_thumb()
                if thumb.format == rawpy.ThumbFormat.JPEG and raw.sizes.flip == 0:
                    return bytes(thumb.data)  # already right: no re-encode
        except rawpy.LibRawError:
            pass
    return thumbnail_bytes(abs_path, max_dim=max_dim or 100000)


def thumbnail_bytes(abs_path: str, max_dim: int = 320) -> bytes:
    """Fast preview thumbnail as JPEG-encoded bytes."""
    ext = os.path.splitext(abs_path)[1].lower()

    if ext in RAW_EXTENSIONS:
        if not RAWPY_AVAILABLE:
            raise RuntimeError("rawpy is not installed")
        try:
            with rawpy.imread(abs_path) as raw:
                try:
                    thumb = raw.extract_thumb()
                    if thumb.format == rawpy.ThumbFormat.JPEG:
                        arr = np.frombuffer(thumb.data, dtype=np.uint8)
                        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                        bgr = _orient_embedded(bgr, raw.sizes.flip)
                    elif thumb.format == rawpy.ThumbFormat.BITMAP:
                        bgr = cv2.cvtColor(thumb.data, cv2.COLOR_RGB2BGR)
                    else:
                        bgr = None
                except (rawpy.LibRawNoThumbnailError, rawpy.LibRawUnsupportedThumbnailError):
                    bgr = None

                if bgr is None:
                    rgb = raw.postprocess(use_camera_wb=True, half_size=True, no_auto_bright=True)
                    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        except rawpy.LibRawFileUnsupportedError:
            # Some mobile "DNG" files are JPEG-backed; use the standard reader
            # when LibRaw rejects the container as non-RAW.
            bgr = cv2.imread(abs_path, cv2.IMREAD_COLOR)
            if bgr is None:
                raise
    else:
        bgr = cv2.imread(abs_path, cv2.IMREAD_COLOR)
        if bgr is None:
            raise FileNotFoundError(f"Could not read image: {abs_path}")

    h, w = bgr.shape[:2]
    scale = max_dim / max(h, w)
    if scale < 1.0:
        bgr = cv2.resize(bgr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)

    ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 85])
    if not ok:
        raise RuntimeError(f"Failed to encode thumbnail: {abs_path}")
    return buf.tobytes()


def _path_digest(path: str) -> str:
    key = os.path.normcase(os.path.normpath(os.path.abspath(path)))
    return hashlib.sha1(key.encode("utf-8")).hexdigest()[:16]


def _cache_root_for(library_root: str) -> str:
    return os.path.join(APP_CACHE_ROOT, _path_digest(library_root), "thumbs")


def get_cached_thumbnail_b64(library_root: str, rel_path: str, max_dim: int = 320) -> str:
    import base64

    abs_path = os.path.join(library_root, rel_path)
    cache_path = os.path.join(_cache_root_for(library_root), rel_path + ".jpg")

    needs_regen = True
    if os.path.exists(cache_path):
        try:
            needs_regen = os.path.getmtime(cache_path) < os.path.getmtime(abs_path)
        except OSError:
            needs_regen = True

    if needs_regen:
        data = thumbnail_bytes(abs_path, max_dim=max_dim)
        try:
            os.makedirs(os.path.dirname(cache_path), exist_ok=True)
            with open(cache_path, "wb") as f:
                f.write(data)
        except OSError:
            pass  # cache is disposable; serve the freshly-generated bytes regardless
    else:
        with open(cache_path, "rb") as f:
            data = f.read()

    return base64.b64encode(data).decode("ascii")


def _output_relpath(rel_path: str) -> str:
    """Savable formats keep their extension; everything else (RAW) gets .jpg
    APPENDED (not swapped) so a RAW+JPEG sibling pair never collides on export."""
    ext = os.path.splitext(rel_path)[1].lower()
    if ext in SAVABLE_EXTENSIONS:
        return rel_path
    return rel_path + ".jpg"


def export_library(library_root: str, out_root: str, catalog: dict | None = None,
                    progress_cb=None, rel_paths: list[str] | None = None) -> dict:
    """catalog: the library's combined edit catalog (see catalog.py), if loaded.
    Library-opened photos persist their edits there, not to a sidecar - without
    this, bulk export would silently render stale/unedited versions of any photo
    whose edits went through the Library tab rather than a standalone Browse.

    progress_cb(done, total, rel_path): optional, called after each photo
    (success or failure) - a full-resolution RAW decode+save per photo can take
    seconds, so a library of any size is worth reporting progress for. Kept as
    a plain callback rather than this function knowing anything about
    threads/sessions/HTTP - state.py owns turning this into pollable state."""
    exported = []
    failed = []
    if rel_paths is None:
        rel_paths = scan_folder(library_root)
    total = len(rel_paths)

    for i, rel_path in enumerate(rel_paths):
        abs_path = os.path.join(library_root, rel_path)
        try:
            from . import catalog as catalog_mod  # deferred: avoids library<->catalog import cycle
            if catalog is not None and catalog_mod.has_edits(catalog, rel_path):
                stack = EditStack(abs_path)
                stack.ops = [EditOp(**o) for o in catalog_mod.get_ops(catalog, rel_path)]
                stack.metadata_overrides = catalog_mod.get_metadata(catalog, rel_path)
            else:
                stack = EditStack.load(abs_path)  # fallback: no catalog, or not yet migrated
            for op in stack.ops:
                gone = removal.missing_shots(op.params.get("items")) if op.type == "object_removal" and op.enabled else []
                if gone:
                    raise ValueError(f"The other shot used to remove an object is missing: {gone[0]}")
            rendered = stack.render(max_dim=None)
            out_path = os.path.join(out_root, _output_relpath(rel_path))
            os.makedirs(os.path.dirname(out_path), exist_ok=True)
            from . import metadata  # deferred: avoids library<->metadata import cycle
            save_image(rendered, out_path, source_path=abs_path,
                       exif_overrides={**metadata.read_editable(abs_path), **stack.metadata_overrides})
            exported.append(rel_path)
        except Exception as e:
            failed.append({"path": rel_path, "error": str(e)})
        if progress_cb is not None:
            progress_cb(i + 1, total, rel_path)

    return {"exported": exported, "failed": failed, "total": total}
