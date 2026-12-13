# Copyright (C) 2026 Suman Ghosh
# SPDX-License-Identifier: GPL-3.0-only

"""
The optional AI fill: LaMa (Suvorov et al., "Resolution-robust Large Mask
Inpainting with Fourier Convolutions") run on this computer with ONNX Runtime.
Nothing is uploaded.

Neither part comes with vibePic: ONNX Runtime is installed from
requirements-ai.txt, and the model (OpenCV Zoo's ONNX export, Apache-2.0,
93 MB) is fetched when the user asks for it.
"""
from __future__ import annotations
import hashlib
import importlib.util
import os
import threading
import urllib.request
import numpy as np

SIZE = 512  # the model works on a square this large
MODEL_URL = ("https://huggingface.co/opencv/inpainting_lama/resolve/main/"
             "inpainting_lama_2025jan.onnx")
MODEL_SHA256 = "7df918ac3921d3daf0aae1d219776cf0dc4e4935f035af81841b40adcf74fdf2"
MODEL_BYTES = 92_591_623
MODEL_PATH = os.path.join(os.path.expanduser("~"), ".vibepic", "models", "inpainting_lama_2025jan.onnx")

_lock = threading.Lock()
_session = None
_download = {"running": False, "done": 0, "error": None}


def status() -> dict:
    """state: ready, no_runtime, no_model or downloading."""
    if importlib.util.find_spec("onnxruntime") is None:
        state = "no_runtime"
    elif _download["running"]:
        state = "downloading"
    elif os.path.isfile(MODEL_PATH):
        state = "ready"
    else:
        state = "no_model"
    return {"state": state, "percent": int(100 * _download["done"] / MODEL_BYTES),
            "error": _download["error"]}


def start_download() -> dict:
    with _lock:
        if not _download["running"] and not os.path.isfile(MODEL_PATH):
            _download.update(running=True, done=0, error=None)
            threading.Thread(target=_fetch, daemon=True).start()
    return status()


def _fetch() -> None:
    part = MODEL_PATH + ".part"
    try:
        os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
        digest = hashlib.sha256()
        request = urllib.request.Request(MODEL_URL, headers={"User-Agent": "vibePic"})
        with urllib.request.urlopen(request, timeout=60) as response, open(part, "wb") as out:
            while block := response.read(1 << 20):
                out.write(block)
                digest.update(block)
                _download["done"] += len(block)
        if digest.hexdigest() != MODEL_SHA256:
            raise ValueError("The downloaded file is not the expected model")
        os.replace(part, MODEL_PATH)
    except Exception as exc:  # shown in the panel
        _download["error"] = f"Download failed: {exc}"
        if os.path.exists(part):
            os.remove(part)
    finally:
        _download["running"] = False


def _load():
    global _session
    state = status()["state"]
    if state == "no_runtime":
        raise ValueError("AI fill needs ONNX Runtime: pip install -r requirements-ai.txt")
    if state != "ready":
        raise ValueError("Download the AI model first")
    with _lock:
        if _session is None:
            import onnxruntime
            options = onnxruntime.SessionOptions()
            options.log_severity_level = 3
            _session = onnxruntime.InferenceSession(MODEL_PATH, options, providers=["CPUExecutionProvider"])
    return _session


def fill(image: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """image: SIZE x SIZE float32 RGB [0, 1]; mask: SIZE x SIZE bool, True
    where it is to be filled. Returns the whole square, filled."""
    session = _load()
    out = session.run(None, {
        "image": np.ascontiguousarray(image.transpose(2, 0, 1)[None], dtype=np.float32),
        "mask": mask[None, None].astype(np.float32),
    })[0]
    return np.clip(out[0].transpose(1, 2, 0) / 255.0, 0.0, 1.0).astype(np.float32)
