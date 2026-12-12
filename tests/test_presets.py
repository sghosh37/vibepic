# Copyright (C) 2026 Suman Ghosh
# SPDX-License-Identifier: GPL-3.0-only

"""
Validates copy/paste settings and named presets: what is (and isn't) copied,
that pasting is idempotent, that one paste is one history step (undoable),
that settings carry across photos, and that presets persist, overwrite by
name, and delete.
"""
import isolate  # noqa: F401  (keeps tests away from your real settings)
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.stdout.reconfigure(encoding="utf-8")

import numpy as np
import cv2

from backend.api import app_state
from backend.api.state import Session

TEST_DIR = os.path.join(os.path.dirname(__file__), "output", "presets_test_dataroot")
RADIAL = {"center_x": 50, "center_y": 50, "radius_x": 20, "radius_y": 20, "feather": 15,
          "invert": False, "exposure_stops": -0.5, "highlight_recovery": 40}


def _photo(name):
    os.makedirs(TEST_DIR, exist_ok=True)
    p = os.path.join(TEST_DIR, name)
    for f in (p, p + ".editstack.json"):
        if os.path.exists(f):
            os.remove(f)
    cv2.imwrite(p, np.full((80, 80, 3), (120, 140, 160), dtype=np.uint8))
    return p


def _types(session):
    return [o.type for o in session.stack.ops]


def _edited_session(name):
    s = Session()
    s.load(_photo(name))
    s.upsert_singleton_op("exposure", {"stops": 1.0})
    s.upsert_singleton_op("contrast", {"amount": 20})
    s.upsert_singleton_op("crop", {"left": 5, "right": 5, "top": 5, "bottom": 5})
    s.add_op("radial_adjust", dict(RADIAL))
    return s


def check_copy_excludes_geometry_by_default():
    s = _edited_session("copy_a.png")
    snap = s.snapshot_settings()
    types = [o["type"] for o in snap]
    assert "crop" not in types and "transform" not in types
    assert types.count("radial_adjust") == 1 and "exposure" in types and "contrast" in types
    assert "crop" in [o["type"] for o in s.snapshot_settings(include_geometry=True)]
    print("[1] copy skips crop/transform unless asked, keeps sliders and masks")


def check_paste_to_other_photo():
    src = _edited_session("copy_b.png")
    src.copy_settings()
    dst = Session()
    dst.load(_photo("paste_b.png"))
    dst.upsert_singleton_op("exposure", {"stops": -2.0})   # will be overwritten
    dst.upsert_singleton_op("saturation", {"amount": 30})   # untouched by paste
    dst.upsert_singleton_op("crop", {"left": 9, "right": 9, "top": 9, "bottom": 9})  # untouched
    dst.clipboard = None
    dst._settings_clipboard = src._settings_clipboard       # simulate the app-wide clipboard
    dst.paste_settings()
    exposures = [o for o in dst.stack.ops if o.type == "exposure"]
    assert len(exposures) == 1 and exposures[0].params["stops"] == 1.0
    sat = [o for o in dst.stack.ops if o.type == "saturation"]
    assert len(sat) == 1 and sat[0].params["amount"] == 30
    crop = [o for o in dst.stack.ops if o.type == "crop"]
    assert len(crop) == 1 and crop[0].params["left"] == 9, "destination's own crop must survive paste"
    assert _types(dst).count("radial_adjust") == 1
    print("[2] paste overwrites matching sliders, keeps everything else, adds masks")


def check_paste_is_idempotent_and_one_history_step():
    src = _edited_session("copy_c.png")
    src.copy_settings()
    dst = Session()
    dst.load(_photo("paste_c.png"))
    dst._settings_clipboard = src._settings_clipboard
    n0 = len(dst._history)
    dst.paste_settings()
    once = _types(dst)
    dst.paste_settings()
    assert _types(dst) == once, "pasting twice must not duplicate masks"
    # each paste is exactly one history entry (new op ids, so no de-dup)
    assert len(dst._history) == n0 + 2
    assert dst._history[-1]["label"] == "Pasted settings"
    dst.undo(); dst.undo()
    assert _types(dst) == []
    print("[3] paste is idempotent, one labelled history entry each, and undoable")


def check_paste_requires_clipboard():
    s = Session()
    s.load(_photo("empty_clip.png"))
    try:
        s.paste_settings()
        raise AssertionError("should have raised")
    except ValueError:
        pass
    s2 = Session()
    s2.load(_photo("no_edits.png"))
    try:
        s2.copy_settings()
        raise AssertionError("copying an unedited photo should raise")
    except ValueError:
        pass
    print("[4] pasting with nothing copied / copying with no edits is rejected cleanly")


def check_presets_roundtrip():
    s = _edited_session("preset_a.png")
    out = s.save_preset("  Moody   low key ")
    assert out["saved"] == "Moody low key", "whitespace is normalised"
    assert [p["name"] for p in out["presets"]] == ["Moody low key"]
    s.upsert_singleton_op("exposure", {"stops": 1.5})
    s.save_preset("Moody low key")                      # same name overwrites
    assert len(out := s.save_preset("Bright")["presets"]) == 2
    t = Session()
    t.load(_photo("preset_b.png"))
    t.apply_preset("Moody low key")
    exp = [o for o in t.stack.ops if o.type == "exposure"][0]
    assert exp.params["stops"] == 1.5, "overwritten preset must hold the newer value"
    assert t._history[-1]["label"] == "Preset: Moody low key"
    assert os.path.exists(os.path.join(TEST_DIR, "presets.json"))
    print("[5] presets save, overwrite by name, persist to disk, and apply to another photo")


def check_preset_delete_and_errors():
    from backend.api import presets
    presets.delete_preset("Bright")
    assert [p["name"] for p in presets.list_presets()] == ["Moody low key"]
    for bad in (lambda: presets.delete_preset("nope"), lambda: presets.get_preset_ops("nope"),
                lambda: presets.clean_name("   ")):
        try:
            bad()
            raise AssertionError("expected ValueError")
        except ValueError:
            pass
    s = Session()
    s.load(_photo("noedit_preset.png"))
    try:
        s.save_preset("Empty")
        raise AssertionError("saving an empty preset should raise")
    except ValueError:
        pass
    print("[6] delete works; unknown/empty names and empty presets are rejected")


def main():
    orig = app_state.get_data_root
    app_state.get_data_root = lambda: TEST_DIR
    pf = os.path.join(TEST_DIR, "presets.json")
    if os.path.exists(pf):
        os.remove(pf)
    try:
        check_copy_excludes_geometry_by_default()
        check_paste_to_other_photo()
        check_paste_is_idempotent_and_one_history_step()
        check_paste_requires_clipboard()
        check_presets_roundtrip()
        check_preset_delete_and_errors()
        print("\n✅ ALL PRESET/COPY-PASTE CHECKS PASSED")
    finally:
        app_state.get_data_root = orig


if __name__ == "__main__":
    main()
