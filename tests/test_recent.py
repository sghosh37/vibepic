# Copyright (C) 2026 Suman Ghosh
# SPDX-License-Identifier: GPL-3.0-only

"""Recently opened photos."""
import isolate  # noqa: F401  (must come before the backend is used)

import base64
import os
import tempfile

import cv2
import numpy as np

from backend.api import recent
from backend.api.state import Session

with tempfile.TemporaryDirectory() as tmp:
    paths = []
    for i in range(15):
        paths.append(os.path.join(tmp, f"p{i}.png"))
        cv2.imwrite(paths[-1], np.full((300, 400, 3), 60, np.uint8))

    session = Session()
    session.load(paths[0])
    session.upsert_singleton_op("exposure", {"stops": 1.5})
    session.load(paths[1])
    listed = session.recent_photos()
    assert [p["name"] for p in listed] == ["p1.png", "p0.png"], listed
    print("1. newest first, previous photo second: OK")

    def brightness(entry):
        data = np.frombuffer(base64.b64decode(entry["thumb_b64"]), np.uint8)
        return cv2.imdecode(data, 1).mean()

    assert brightness(listed[1]) > 140 > brightness(listed[0]), "thumbnail should show the edit"
    print("2. thumbnails show each photo as edited: OK")

    session.load(paths[0])
    assert [p["name"] for p in session.recent_photos()] == ["p0.png", "p1.png"]
    assert [o.type for o in session.stack.ops] == ["exposure"], "edits must come back"
    print("3. reopening restores edits and moves it to the front: OK")

    for path in paths:
        session.load(path)
    assert len(session.recent_photos()) == recent.MAX_RECENT_PHOTOS
    os.remove(paths[14])
    assert session.recent_photos()[0]["name"] == "p13.png"
    print("4. list is capped and skips deleted files: OK")

    # A library photo records which catalog holds its edits.
    lib = os.path.join(tmp, "lib")
    os.makedirs(lib)
    raw = os.path.join(lib, "a.cr2")
    with open(raw, "wb") as f:
        f.write(cv2.imencode(".jpg", np.full((300, 400, 3), 60, np.uint8))[1].tobytes())
    session.set_library_root(lib)
    session.open_from_library("a.cr2")
    entry = session.recent_photos()[0]
    assert entry["library_root"] == os.path.normpath(lib) and entry["rel_path"] == "a.cr2", entry
    print("5. library photos remember their library: OK")

print("All recent photo tests passed.")
