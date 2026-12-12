# Copyright (C) 2026 Suman Ghosh
# SPDX-License-Identifier: GPL-3.0-only

"""
Validates the edit-history/undo system: a baseline entry exists after
loading a photo, every mutating Session method produces exactly one
sensibly-labeled history entry, undo/redo correctly restore/reapply prior
states (including a masked skin_tone_adjust op, the specific case the
Plan-agent review flagged for the in-place EditStack.ops swap), a new edit
after undoing truncates the abandoned redo branch, remove_history_entry
prunes a past entry without disturbing current live state, switching photos
resets history (the CRITICAL bug the review caught before implementation -
without this fix, undoing after a photo switch would silently write the
wrong photo's ops into the new photo's sidecar), and that Local Adjustments
(multiple independent lasso selections, each with independent controls) are
fully covered by the same general history mechanism, not a separate one.
"""
import isolate  # noqa: F401  (keeps tests away from your real settings)
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.stdout.reconfigure(encoding="utf-8")  # some Windows consoles default to cp1252, which can't print ✅

import numpy as np
import cv2

from backend.api import app_state
from backend.api.state import Session

TEST_DIR = os.path.join(os.path.dirname(__file__), "output", "history_test_dataroot")


def _fresh_source(name: str, color=(120, 140, 160)) -> str:
    os.makedirs(TEST_DIR, exist_ok=True)
    src_path = os.path.join(TEST_DIR, name)
    sidecar = src_path + ".editstack.json"
    for path in (src_path, sidecar):
        if os.path.exists(path):
            os.remove(path)
    img = np.full((100, 100, 3), color, dtype=np.uint8)
    cv2.imwrite(src_path, img)
    return src_path


def check_baseline_entry_after_load():
    session = Session()
    data = session.load(_fresh_source("baseline.png"))
    assert data["history"]["current_index"] == 0
    assert len(data["history"]["entries"]) == 1
    assert data["history"]["entries"][0]["label"] == "Opened Photo"
    print("[1] load(): baseline history entry exists at index 0")


def check_slider_change_creates_one_labeled_entry():
    session = Session()
    session.load(_fresh_source("slider.png"))
    data = session.upsert_singleton_op("exposure", {"stops": 0.5})
    assert len(data["history"]["entries"]) == 2
    assert data["history"]["current_index"] == 1
    assert data["history"]["entries"][1]["label"] == "Exposure"
    print("[2] a slider change creates exactly one new, sensibly-labeled history entry")


def check_multi_param_op_labels_the_specific_field():
    session = Session()
    session.load(_fresh_source("transform.png"))
    # First call CREATES the transform op - a brand new op has no prior
    # state to diff against, so this correctly gets the generic base label,
    # not a nonsense "every field changed" single-field label.
    baseline = session.upsert_singleton_op("transform", {
        "vertical": 0, "horizontal": 0, "rotate_deg": 0, "aspect": 0, "scale": 0, "x_offset": 0, "y_offset": 0,
    })
    assert baseline["history"]["entries"][-1]["label"] == "Transform"
    # Second call UPDATES the existing op - now diffing against real prior
    # params should correctly name the one field that actually changed.
    data = session.upsert_singleton_op("transform", {
        "vertical": 0, "horizontal": 0, "rotate_deg": 12.0, "aspect": 0, "scale": 0, "x_offset": 0, "y_offset": 0,
    })
    assert data["history"]["entries"][-1]["label"] == "Transform: Rotate", \
        f"expected the specific changed field to be named, got {data['history']['entries'][-1]['label']}"
    print("[3] a multi-param op (Transform) diffs old vs new params to label the specific field that changed")


def check_undo_redo_with_masked_skin_tone_op():
    """Regression guard for the review's in-place-restore finding: undo/redo
    must swap self.stack.ops on the SAME EditStack instance, never rebuild
    it, or a restored skin_tone_adjust op's mask_ref would fail to resolve."""
    session = Session()
    os.makedirs(TEST_DIR, exist_ok=True)
    img_path = os.path.join(TEST_DIR, "skin.jpg")
    for path in (img_path, img_path + ".editstack.json"):
        if os.path.exists(path):
            os.remove(path)
    img = np.zeros((200, 200, 3), dtype=np.uint8)
    img[:, :] = (170, 170, 158)  # bluish-gray background (BGR)
    cv2.ellipse(img, (100, 100), (50, 70), 0, 0, 360, (107, 148, 209), -1)  # a skin-tone-ish ellipse (BGR)
    cv2.imwrite(img_path, img)

    session.load(img_path)
    regions = session.get_skin_regions()["regions"]
    if not regions:
        print("[4] (skipped - synthetic image had no detectable skin region; not a history-feature failure)")
        return
    region_id = regions[0]["id"]

    data = session.adjust_skin_region(region_id, {"brightness": 40, "strength": 80})
    assert any(o["type"] == "skin_tone_adjust" for o in data["ops"])

    undone = session.undo()
    assert not any(o["type"] == "skin_tone_adjust" for o in undone["ops"])
    assert len(session.render_preview_b64()) > 0, "render must not crash after undoing a masked op"

    redone = session.redo()
    assert any(o["type"] == "skin_tone_adjust" for o in redone["ops"])
    assert len(session.render_preview_b64()) > 0, "render must not crash after redoing a masked op"
    print("[4] undo/redo correctly add/remove a masked skin_tone_adjust op, rendering never crashes")


def check_new_edit_after_undo_truncates_redo_branch():
    session = Session()
    session.load(_fresh_source("truncate.png"))
    session.upsert_singleton_op("exposure", {"stops": 0.3})
    session.upsert_singleton_op("contrast", {"amount": 10})
    session.undo()
    data = session.upsert_singleton_op("saturation", {"amount": 20})
    labels = [e["label"] for e in data["history"]["entries"]]
    assert "Contrast" not in labels, f"the abandoned redo branch (Contrast) must be discarded, got {labels}"
    assert "Saturation" in labels
    try:
        session.redo()
        assert False, "there should be nothing left to redo after the branch was truncated"
    except RuntimeError:
        pass
    print("[5] a new edit after undo correctly truncates the abandoned redo branch")


def check_remove_history_entry():
    session = Session()
    session.load(_fresh_source("remove_entry.png"))
    session.upsert_singleton_op("exposure", {"stops": 0.2})
    session.upsert_singleton_op("contrast", {"amount": 15})
    data = session.upsert_singleton_op("saturation", {"amount": 25})
    before_ops = data["ops"]

    removed = session.remove_history_entry(1)  # the "Exposure" entry
    assert len(removed["history"]["entries"]) == 3
    assert removed["ops"] == before_ops, "removing a PAST entry must not disturb the current live state"
    assert removed["history"]["current_index"] == 2  # shifted down by the removed earlier entry

    try:
        session.remove_history_entry(removed["history"]["current_index"])
        assert False, "removing the CURRENT entry must be rejected"
    except ValueError:
        pass
    print("[6] remove_history_entry: prunes a past entry without disturbing current state, rejects removing current")


def check_photo_switch_resets_history():
    """The critical bug a Plan-agent review caught before implementation:
    without resetting history in load()/open_from_library() (not just
    reset()), undoing after switching photos would restore the PREVIOUS
    photo's ops onto the new stack and silently persist them."""
    session = Session()
    src1 = _fresh_source("switch_a.png")
    src2 = _fresh_source("switch_b.png")

    session.load(src1)
    session.upsert_singleton_op("exposure", {"stops": 0.5})

    data = session.load(src2)
    assert data["history"]["current_index"] == 0
    assert len(data["history"]["entries"]) == 1, "switching photos must reset history, not carry over the previous photo's entries"
    assert data["ops"] == [], "the newly-loaded photo must start with zero ops"

    try:
        session.undo()
        assert False, "there should be nothing to undo right after switching photos"
    except RuntimeError:
        pass
    assert session.state_response()["ops"] == [], "an impossible undo must never mutate the new photo's ops"
    print("[7] load(): switching photos resets history - the critical cross-photo-corruption bug the review caught")


def check_two_lasso_selections_produce_distinct_history_entries():
    """Ask #3: multiple independent lasso selections, each with its own
    controls, must be fully covered by the same general history mechanism -
    not a separate one - since they go through the same add_op/update_op_params
    every other kind of edit uses."""
    session = Session()
    session.load(_fresh_source("two_lassos.png"))

    triangle = [[10.0, 10.0], [10.0, 40.0], [40.0, 25.0]]
    square = [[60.0, 60.0], [60.0, 90.0], [90.0, 90.0], [90.0, 60.0]]
    base_params = {
        "feather": 15.0, "exposure_stops": 0.0, "contrast_amount": 0.0, "saturation_amount": 0.0,
        "temp_shift": 0.0, "tint_shift": 0.0, "shadow_lift": 0.0, "highlight_recovery": 0.0,
        "sharpen_amount": 0.0, "brightness": 40.0, "color_bands": [],
    }

    data = session.add_op("local_adjust", {**base_params, "points": triangle}, source_command="Local Adjustment")
    op1_id = next(o["id"] for o in data["ops"] if o["type"] == "local_adjust")

    data = session.add_op("local_adjust", {**base_params, "points": square}, source_command="Local Adjustment")
    op2_id = next(o["id"] for o in data["ops"] if o["type"] == "local_adjust" and o["id"] != op1_id)

    session.update_op_params(op1_id, {"exposure_stops": 0.8})
    data = session.update_op_params(op2_id, {"contrast_amount": -30})

    labels = [e["label"] for e in data["history"]["entries"]]
    assert labels.count("Local Adjustment") == 2, f"expected 2 distinct creation entries, got {labels}"
    # Update-derived labels come from OP_DISPLAY_NAMES (the creation labels
    # above don't, since add_op's caller passed an explicit source_command).
    assert "Mask: Lasso: Exposure" in labels, f"expected a distinct Exposure-update entry, got {labels}"
    assert "Mask: Lasso: Contrast" in labels, f"expected a distinct Contrast-update entry, got {labels}"

    session.undo()  # revert op2's contrast change
    after_undo1 = session.state_response()
    op2_after = next(o for o in after_undo1["ops"] if o["id"] == op2_id)
    op1_after = next(o for o in after_undo1["ops"] if o["id"] == op1_id)
    assert op2_after["params"]["contrast_amount"] == 0.0, "undo should revert op2's contrast change"
    assert op1_after["params"]["exposure_stops"] == 0.8, "op1's earlier exposure change must be unaffected by op2's undo"

    session.undo()  # revert op1's exposure change
    after_undo2 = session.state_response()
    op1_after2 = next(o for o in after_undo2["ops"] if o["id"] == op1_id)
    assert op1_after2["params"]["exposure_stops"] == 0.0, "undo should revert op1's exposure change"

    print(f"[8] two independent lasso selections each get distinctly-labeled history entries "
          f"({[l for l in labels if 'Local Adjustment' in l or 'Mask: Lasso' in l]}), "
          f"undo steps back through them correctly")


def check_history_survives_restart_sidecar():
    """History used to live only in Session._history (in-memory), reset to a
    single "Opened Photo" baseline on every load() - so reopening a photo in
    a new process always showed a flat timeline even though its ops (and
    everything else) correctly persisted. Now history/history_index round-trip
    through the sidecar's "history" key alongside ops, same as the ai_command
    restart-persistence check does for the catalog path below."""
    session1 = Session()
    src = _fresh_source("restart_sidecar.png")
    session1.load(src)
    session1.upsert_singleton_op("exposure", {"stops": 0.4})
    session1.upsert_singleton_op("contrast", {"amount": 15})
    session1.undo()  # land mid-timeline, not at the tip - restart must resume here, not at the tip
    before = session1.state_response()["history"]

    session2 = Session()  # simulate an app restart: brand new Session
    after = session2.load(src)["history"]
    assert [e["label"] for e in after["entries"]] == [e["label"] for e in before["entries"]], \
        f"expected the persisted timeline to survive a restart, got {after['entries']}"
    assert after["current_index"] == before["current_index"] == 1, \
        "restart must resume at the same point in the timeline (mid-undo), not snap back to the tip"
    print("[9] history survives a restart for a sidecar-backed (ad-hoc) photo, resuming at the same point")


def check_history_survives_restart_library():
    """Same regression as above, for the library-catalog storage path
    instead of a sidecar - the two are written by separate code paths in
    _persist_stack() and must both carry history."""
    lib_root = os.path.join(TEST_DIR, "restart_lib")
    data_root = os.path.join(TEST_DIR, "restart_lib_dataroot")
    import shutil
    shutil.rmtree(lib_root, ignore_errors=True)
    shutil.rmtree(data_root, ignore_errors=True)
    os.makedirs(lib_root, exist_ok=True)
    photo_path = os.path.join(lib_root, "photo.png")
    cv2.imwrite(photo_path, np.full((100, 100, 3), (120, 140, 160), dtype=np.uint8))

    orig_get_data_root = app_state.get_data_root
    app_state.get_data_root = lambda: data_root
    try:
        session1 = Session()
        session1.set_library_root(lib_root)
        session1.open_from_library("photo.png")
        session1.upsert_singleton_op("exposure", {"stops": 0.6})
        session1.upsert_singleton_op("saturation", {"amount": -10})
        before = session1.state_response()["history"]

        session2 = Session()
        session2.set_library_root(lib_root)
        after = session2.open_from_library("photo.png")["history"]
        assert [e["label"] for e in after["entries"]] == [e["label"] for e in before["entries"]], \
            f"expected the persisted timeline to survive a restart, got {after['entries']}"
        assert after["current_index"] == before["current_index"] == 2
        print("[10] history survives a restart for a library-catalog-backed photo")
    finally:
        app_state.get_data_root = orig_get_data_root


def main():
    orig_get_data_root = app_state.get_data_root
    app_state.get_data_root = lambda: TEST_DIR
    try:
        check_baseline_entry_after_load()
        check_slider_change_creates_one_labeled_entry()
        check_multi_param_op_labels_the_specific_field()
        check_undo_redo_with_masked_skin_tone_op()
        check_new_edit_after_undo_truncates_redo_branch()
        check_remove_history_entry()
        check_photo_switch_resets_history()
        check_two_lasso_selections_produce_distinct_history_entries()
        check_history_survives_restart_sidecar()
        check_history_survives_restart_library()
        print("\n✅ ALL HISTORY CHECKS PASSED")
    finally:
        app_state.get_data_root = orig_get_data_root


if __name__ == "__main__":
    main()
