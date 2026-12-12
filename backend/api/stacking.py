# Copyright (C) 2026 Suman Ghosh
# SPDX-License-Identifier: GPL-3.0-only

"""
Background job for the Edit tab (focus stacking or panorama). It reads the chosen
frames and writes one new file; it never touches the frames, the edit stack or
app state.
"""
from __future__ import annotations

import base64
import os
import threading
import time

import cv2
import numpy as np

from backend.engine.decoder import load_image, save_image
from backend.engine.focus_stack import stack_frames
from backend.engine.panorama import stitch

PREVIEW_MAX_DIM = 1400
_OUTPUT_EXTENSIONS = {".tif", ".tiff", ".jpg", ".jpeg", ".png"}

_lock = threading.Lock()
_job: dict | None = None


def _preview_b64(img: np.ndarray) -> str:
    scale = min(1.0, PREVIEW_MAX_DIM / max(img.shape[:2]))
    if scale < 1.0:
        img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    out = np.clip(img * 255.0, 0, 255).astype(np.uint8)
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(out, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not ok:
        raise RuntimeError("Failed to encode preview")
    return base64.b64encode(buf.tobytes()).decode("ascii")


def _same_file(a: str, b: str) -> bool:
    return os.path.normcase(os.path.abspath(a)) == os.path.normcase(os.path.abspath(b))


def start(paths: list[str], out_path: str, align: bool = True, half_size: bool = False,
          mode: str = "focus", projection: str = "spherical", crop: bool = True) -> dict:
    global _job
    if mode not in ("focus", "panorama"):
        raise ValueError(f"Unknown mode: {mode}")
    if len(paths) < 2:
        raise ValueError("Choose at least two frames")
    missing = [p for p in paths if not os.path.isfile(p)]
    if missing:
        raise ValueError(f"File not found: {missing[0]}")
    ext = os.path.splitext(out_path)[1].lower()
    if ext not in _OUTPUT_EXTENSIONS:
        raise ValueError("Save the result as .tif, .jpg or .png")
    if any(_same_file(out_path, p) for p in paths):
        raise ValueError("The result cannot overwrite one of the source frames")

    with _lock:
        if _job is not None and _job["status"] == "running":
            raise RuntimeError("Another stack or panorama is already running")
        _job = {"status": "running", "total": 1, "done": 0, "current": "Preparing", "remaining_s": None}

    # Capture order, which for camera files is focus order.
    ordered = sorted(paths, key=lambda p: os.path.basename(p).lower())

    def run():
        started = time.time()

        def progress(done, total, stage):
            remaining = (time.time() - started) / done * (total - done) if done else None
            with _lock:
                _job.update(done=done, total=total, current=stage, remaining_s=remaining)

        try:
            def load(i):
                return load_image(ordered[i], half_size=half_size)

            if mode == "panorama":
                result, info = stitch(load, len(ordered), projection=projection, crop=crop, progress_cb=progress)
            else:
                result, info = stack_frames(load, len(ordered), align=align, progress_cb=progress)
            with _lock:
                _job.update(current="Saving")
            save_image(result, out_path, bit_depth=16 if ext in (".tif", ".tiff") else 8)
            # Focus stacks: the middle frame, cropped like the result, for hold-to-compare.
            middle = None
            if mode == "focus":
                top, bottom, left, right = info["crop"]
                middle = load(len(ordered) // 2)[top:bottom, left:right]
            payload = {
                "status": "done",
                "current": None,
                "path": out_path,
                "width": int(result.shape[1]),
                "height": int(result.shape[0]),
                "seconds": round(time.time() - started, 1),
                "mode": mode,
                "failed_alignment": [os.path.basename(ordered[i]) for i in info.get("failed_alignment", [])],
                "left_out": [os.path.basename(ordered[i]) for i in info.get("left_out", [])],
                "preview_b64": _preview_b64(result),
                "single_b64": None if middle is None else _preview_b64(middle),
                "single_name": os.path.basename(ordered[len(ordered) // 2]),
            }
            with _lock:
                _job.update(payload)
        except Exception as e:
            with _lock:
                _job.update(status="error", message=str(e))

    threading.Thread(target=run, daemon=True).start()
    return {"status": "started", "frames": [os.path.basename(p) for p in ordered]}


def progress() -> dict | None:
    with _lock:
        return dict(_job) if _job is not None else None
