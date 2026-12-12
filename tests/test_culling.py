# Copyright (C) 2026 Suman Ghosh
# SPDX-License-Identifier: GPL-3.0-only

"""Culling: marks in the library catalog. Uses a temp folder only - app state is stubbed."""
import isolate  # noqa: F401  (keeps tests away from your real settings)
import json
import os
import sys
import tempfile
import threading
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import cv2
import numpy as np

from backend.api import app_state
from backend.api.state import Session
from backend.engine import catalog, library
from backend.engine.edit_stack import EditStack, EditOp

with tempfile.TemporaryDirectory() as tmp:
    photos, data = os.path.join(tmp, "photos"), os.path.join(tmp, "data")
    os.makedirs(photos)
    app_state.get_data_root = lambda: data
    app_state.add_recent_library = lambda path: None
    app_state.load_app_state = lambda: {}
    library.APP_CACHE_ROOT = os.path.join(tmp, "cache")

    # JPEG bytes named .cr2: the library's fallback reader opens them.
    names = [f"IMG_{i}.cr2" for i in range(6)]
    jpeg = cv2.imencode(".jpg", np.full((300, 2400, 3), 90, np.uint8))[1].tobytes()
    for name in names:
        with open(os.path.join(photos, name), "wb") as f:
            f.write(jpeg)

    session = Session()
    assert session.set_library_root(photos)["cull"] == {}
    assert session.set_cull(names[0], {"rating": 4}) == {"rating": 4, "flag": None}
    assert session.set_cull(names[0], {"flag": "pick"}) == {"rating": 4, "flag": "pick"}
    session.set_cull(names[1], {"flag": "reject"})
    again = Session().set_library_root(photos)["cull"]
    assert again == {names[0]: {"rating": 4, "flag": "pick"}, names[1]: {"rating": 0, "flag": "reject"}}, again
    print("1. ratings and flags persist: OK")

    for bad in (lambda: session.set_cull(names[0], {"rating": 9}),
                lambda: session.set_cull(names[0], {"flag": "maybe"}),
                lambda: session.set_cull("../data/x.cr2", {"rating": 1}),
                lambda: session.get_library_preview("../../secret")):
        try:
            bad()
            raise AssertionError("expected ValueError")
        except ValueError:
            pass
    print("2. rejects bad values and files outside the library: OK")

    fit = cv2.imdecode(np.frombuffer(session.get_library_preview(names[2]), np.uint8), 1)
    full = cv2.imdecode(np.frombuffer(session.get_library_preview(names[2], full=True), np.uint8), 1)
    assert max(fit.shape) == 2000 and max(full.shape) == 2400, (fit.shape, full.shape)
    assert library._orient_embedded(np.zeros((10, 20, 3), np.uint8), 6).shape[:2] == (20, 10)
    assert library._orient_embedded(np.zeros((20, 10, 3), np.uint8), 6).shape[:2] == (20, 10)
    print("3. preview sizes and portrait rotation: OK")

    threads = [threading.Thread(target=session.set_cull, args=(names[i % 6], {"rating": i % 6}))
               for i in range(60)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    path = catalog._catalog_path(data, os.path.normpath(photos))
    with open(path) as f:
        assert len(json.load(f)) == 6
    assert not [n for n in os.listdir(os.path.dirname(path)) if n.endswith(".tmp")]
    print("4. 60 simultaneous marks leave a valid catalog: OK")

    # A rating must not count as "edited": a sidecar made later still applies.
    stack = EditStack(os.path.join(photos, names[3]))
    stack.ops = [EditOp.new("exposure", {"stops": 1.0})]
    stack.save()
    out = os.path.join(tmp, "out")
    session.export_library_start(out, [names[3]])
    while session.export_library_progress()["status"] == "running":
        time.sleep(0.05)
    assert os.listdir(out) == [names[3] + ".jpg"], "only the shown photos are exported"
    assert cv2.imread(os.path.join(out, names[3] + ".jpg")).mean() > 150, "sidecar edit ignored"
    reopened = Session()
    reopened.set_library_root(photos)
    assert catalog.get_ops(reopened._catalog, names[3]) and catalog.get_cull(reopened._catalog, names[3])["rating"] == 3
    print("5. export subset honours sidecar edits, and import keeps the rating: OK")

print("All culling tests passed.")
