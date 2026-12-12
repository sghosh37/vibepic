# Copyright (C) 2026 Suman Ghosh
# SPDX-License-Identifier: GPL-3.0-only

"""
Recently opened photos, newest first, so a mis-click in the Library is one step
to undo. The list lives in app_state.json; small thumbnails of each photo as
last edited live in the (disposable) cache.
"""
from __future__ import annotations
import base64
import os

import cv2
import numpy as np

from backend.api import app_state
from backend.engine import library

MAX_RECENT_PHOTOS = 12
THUMB_DIM = 200


def _same(a: str, b: str) -> bool:
    return os.path.normcase(os.path.abspath(a)) == os.path.normcase(os.path.abspath(b))


def _thumb_path(path: str) -> str:
    return os.path.join(library.APP_CACHE_ROOT, "recent", library._path_digest(path) + ".jpg")


def _entries() -> list[dict]:
    return app_state.load_app_state().get("recent_photos", [])


def remember(path: str, library_root: str | None = None, rel_path: str | None = None) -> None:
    """Move path to the front. library_root/rel_path record that its edits live
    in that library's catalog, so it must be reopened through it."""
    entry = {"path": os.path.abspath(path), "library_root": library_root, "rel_path": rel_path}
    others = [e for e in _entries() if not _same(e["path"], path)]
    app_state.save_app_state(recent_photos=[entry, *others][:MAX_RECENT_PHOTOS])


def save_thumbnail(path: str, bgr: np.ndarray) -> None:
    scale = THUMB_DIM / max(bgr.shape[:2])
    if scale < 1.0:
        bgr = cv2.resize(bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 85])
    if not ok:
        return
    try:
        os.makedirs(os.path.dirname(_thumb_path(path)), exist_ok=True)
        with open(_thumb_path(path), "wb") as f:
            f.write(buf.tobytes())
    except OSError:
        pass  # only a convenience


def listing() -> list[dict]:
    """Entries whose file still exists, each with a thumbnail if there is one."""
    out = []
    for entry in _entries():
        if not os.path.isfile(entry["path"]):
            continue
        thumb = None
        try:
            with open(_thumb_path(entry["path"]), "rb") as f:
                thumb = base64.b64encode(f.read()).decode("ascii")
        except OSError:
            pass
        out.append({**entry, "name": os.path.basename(entry["path"]), "thumb_b64": thumb})
    return out
