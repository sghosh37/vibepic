# Copyright (C) 2026 Suman Ghosh
# SPDX-License-Identifier: GPL-3.0-only

"""
Validates the new export-dialog backend pieces: resize_to_fit's fit-within/
never-upscale behavior, and that a 16-bit TIFF export actually writes real
16-bit data and safely skips (rather than corrupting via a Pillow round-trip)
metadata overrides. Also exercises Session.get_export_dimensions() and
Session.export() with a target_size end-to-end.
"""
import isolate  # noqa: F401  (keeps tests away from your real settings)
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.stdout.reconfigure(encoding="utf-8")  # some Windows consoles default to cp1252, which can't print ✅

import time
import threading

import numpy as np
import cv2
from PIL import Image

from backend.engine.decoder import save_image, resize_to_fit, resize_to_fill
from backend.engine import library
from backend.api.state import Session, _job_with_eta

TEST_DIR = os.path.join(os.path.dirname(__file__), "output")
os.makedirs(TEST_DIR, exist_ok=True)


def make_test_image(path: str, w: int = 400, h: int = 300):
    img = np.zeros((h, w, 3), dtype=np.uint8)
    img[:, :] = (60, 90, 120)
    cv2.rectangle(img, (50, 50), (150, 150), (90, 210, 225), -1)
    cv2.imwrite(path, img)


def check_resize_to_fit():
    img = np.zeros((300, 400, 3), dtype=np.float32)  # h=300, w=400

    # target box smaller than source - must downscale, preserving aspect ratio
    smaller = resize_to_fit(img, target_w=200, target_h=200)
    sh, sw = smaller.shape[:2]
    assert sw <= 200 and sh <= 200
    assert abs((sw / sh) - (400 / 300)) < 0.02, "aspect ratio should be preserved"
    print(f"[1] resize_to_fit downscales into a smaller box: {sw}x{sh}")

    # target box larger than source - must NOT upscale, returned unchanged
    larger = resize_to_fit(img, target_w=4000, target_h=4000)
    lh, lw = larger.shape[:2]
    assert (lw, lh) == (400, 300), f"should never upscale, got {lw}x{lh}"
    print(f"[2] resize_to_fit never upscales beyond native resolution: {lw}x{lh}")

    filled = resize_to_fill(img, target_w=1080, target_h=1350)
    fh, fw = filled.shape[:2]
    assert (fw, fh) == (1080, 1350), f"expected exact fill size, got {fw}x{fh}"
    print(f"[3] resize_to_fill center-crops/resizes to exact social size: {fw}x{fh}")


def check_16bit_tiff_export():
    out_path = os.path.join(TEST_DIR, "export_16bit_test.tiff")
    if os.path.exists(out_path):
        os.remove(out_path)

    img = np.zeros((100, 150, 3), dtype=np.float32)
    img[:, :] = (0.5, 0.25, 0.75)

    # details are added without re-saving the picture, so 16-bit data survives
    save_image(img, out_path, exif_overrides={"ImageDescription": "kept"}, bit_depth=16)

    assert os.path.exists(out_path)
    reread = cv2.imread(out_path, cv2.IMREAD_UNCHANGED)
    assert reread is not None, "16-bit TIFF failed to write a readable file"
    assert reread.dtype == np.uint16, f"expected uint16 data, got {reread.dtype}"
    print(f"[4] 16-bit TIFF export writes real 16-bit data: dtype={reread.dtype}, shape={reread.shape}")

    # and the same for an 8-bit export
    jpg_path = os.path.join(TEST_DIR, "export_8bit_test.jpg")
    save_image(img, jpg_path, exif_overrides={"ImageDescription": "applied normally"}, bit_depth=8)
    assert os.path.exists(jpg_path)
    print("[5] 8-bit export with details writes normally")


def check_bit_depth_extension_guard():
    bad_path = os.path.join(TEST_DIR, "export_bad_ext_test.jpg")
    img = np.zeros((50, 50, 3), dtype=np.float32)
    try:
        save_image(img, bad_path, bit_depth=16)
        raised = False
    except AssertionError:
        raised = True
    assert raised, "bit_depth=16 with a non-TIFF extension should raise, not silently write a broken file"
    print("[6] bit_depth=16 with a non-.tif/.tiff path correctly raises instead of writing garbage")


def check_print_size_follows_orientation():
    import tempfile
    from PIL import Image
    with tempfile.TemporaryDirectory() as tmp:
        for name, (w, h), wanted in (("wide", (3000, 2000), (1800, 1200)), ("tall", (2000, 3000), (1200, 1800))):
            source, out = os.path.join(tmp, name + ".jpg"), os.path.join(tmp, name + "_print.jpg")
            Image.new("RGB", (w, h), (90, 90, 90)).save(source)
            session = Session()
            session.load(source)
            session.export(out, target_size=(1200, 1800), target_mode="fit")  # the 4 x 6 preset
            with Image.open(out) as exported:
                assert exported.size == wanted, (name, exported.size)
    print("[7] a print size turns to match a landscape or portrait photo")


def check_session_export_dimensions_and_target_size():
    src_path = os.path.join(TEST_DIR, "export_session_test.png")
    make_test_image(src_path, w=400, h=300)
    sidecar = src_path + ".editstack.json"
    if os.path.exists(sidecar):
        os.remove(sidecar)

    session = Session()
    session.load(src_path)

    dims = session.get_export_dimensions()
    assert dims == {"width": 400, "height": 300}, f"expected native dims for a non-RAW source, got {dims}"
    print(f"[7] get_export_dimensions() reports true resolution for a non-RAW source: {dims}")

    out_path = os.path.join(TEST_DIR, "export_session_test_small.jpg")
    session.export(out_path, bit_depth=8, target_size=(200, 200))
    result = cv2.imread(out_path, cv2.IMREAD_COLOR)
    h, w = result.shape[:2]
    assert w <= 200 and h <= 200
    print(f"[8] Session.export() with target_size fits the output within the requested box: {w}x{h}")

    insta_path = os.path.join(TEST_DIR, "export_session_test_instagram.jpg")
    session.export(insta_path, bit_depth=8, target_size=(1080, 1350), target_mode="fill")
    insta = cv2.imread(insta_path, cv2.IMREAD_COLOR)
    ih, iw = insta.shape[:2]
    assert (iw, ih) == (1080, 1350), f"expected exact instagram portrait export, got {iw}x{ih}"
    print(f"[9] Session.export() supports exact fill exports for Instagram/custom sizes: {iw}x{ih}")


def check_crop_export_dimensions():
    src_path = os.path.join(TEST_DIR, "export_crop_source.png")
    make_test_image(src_path, w=400, h=300)
    sidecar = src_path + ".editstack.json"
    if os.path.exists(sidecar):
        os.remove(sidecar)

    session = Session()
    session.load(src_path)
    session.upsert_singleton_op("crop", {"left": 10, "right": 10, "top": 20, "bottom": 0})
    dims = session.get_export_dimensions()
    assert dims == {"width": 320, "height": 240}, f"expected cropped dims, got {dims}"
    out_path = os.path.join(TEST_DIR, "export_crop_result.jpg")
    session.export(out_path)
    result = cv2.imread(out_path, cv2.IMREAD_COLOR)
    h, w = result.shape[:2]
    assert (w, h) == (320, 240), f"expected cropped export, got {w}x{h}"
    print(f"[10] Crop op updates export dimensions and full render size: {w}x{h}")


def check_session_export_metadata_overrides():
    src_path = os.path.join(TEST_DIR, "export_metadata_source.png")
    make_test_image(src_path, w=320, h=240)
    out_path = os.path.join(TEST_DIR, "export_metadata_owner.jpg")
    for path in (src_path + ".editstack.json", out_path):
        if os.path.exists(path):
            os.remove(path)

    session = Session()
    session.load(src_path)
    session.export(out_path, metadata_overrides={
        "Artist": "Test Owner",
        "Copyright": "Copyright (c) 2026 Test Owner. All rights reserved.",
        "ImageDescription": "Copyright-safe export test",
        "IgnoredField": "must not be written",
    })

    exif = Image.open(out_path).getexif()
    assert exif.get(0x013B) == "Test Owner"
    assert exif.get(0x8298) == "Copyright (c) 2026 Test Owner. All rights reserved."
    assert exif.get(0x010E) == "Copyright-safe export test"
    assert "IgnoredField" not in exif.values()
    print("[11] Session.export() writes owner/copyright EXIF details on export")


def check_export_library_start_and_progress_mocked():
    # A full-resolution RAW decode+save per photo can take seconds, so
    # export_library_start() must return immediately and run the actual
    # work on a background thread - export_library_progress() is what a
    # polling frontend uses to show a live N-of-total progress bar.
    session = Session()
    session.library_root = TEST_DIR
    session._catalog = {}

    orig_scan_folder = library.scan_folder
    orig_export_library = library.export_library
    library.scan_folder = lambda root: ["a.cr2", "b.cr2", "c.cr2"]

    def fake_export_library(library_root, out_root, catalog=None, progress_cb=None, rel_paths=None):
        for i, name in enumerate(["a.cr2", "b.cr2", "c.cr2"]):
            time.sleep(0.05)  # simulated per-photo work - gives the poll a real chance to see "running"
            if progress_cb:
                progress_cb(i + 1, 3, name)
        return {"exported": ["a.cr2", "b.cr2"], "failed": [{"path": "c.cr2", "error": "boom"}], "total": 3}

    library.export_library = fake_export_library
    try:
        result = session.export_library_start("C:/out")
        assert result == {"status": "started", "total": 3}

        deadline = time.monotonic() + 3.0
        seen_running = False
        seen_remaining_s = None
        progress = None
        while time.monotonic() < deadline:
            progress = session.export_library_progress()
            assert progress is not None
            if progress["status"] == "running":
                seen_running = True
                if progress["remaining_s"] is not None:
                    seen_remaining_s = progress["remaining_s"]
            else:
                break
            time.sleep(0.02)

        assert seen_running, "progress must be observable as 'running' while the export is in flight"
        assert seen_remaining_s is not None and seen_remaining_s >= 0, \
            "an ETA must be reported once at least one photo has completed"
        assert progress["status"] == "done"
        assert progress["remaining_s"] is None, "a finished job has no remaining time"
        assert progress["total"] == 3
        assert progress["done"] == 3
        assert progress["exported"] == ["a.cr2", "b.cr2"]
        assert progress["failed"] == [{"path": "c.cr2", "error": "boom"}]
        print("[12] Session.export_library_start/_progress: background export reports live progress, "
              "then a final done state")
    finally:
        library.scan_folder = orig_scan_folder
        library.export_library = orig_export_library


def check_export_library_start_guards():
    session = Session()
    try:
        session.export_library_start("C:/out")
        assert False, "expected RuntimeError with no library loaded"
    except RuntimeError as e:
        assert "No library folder loaded" in str(e)

    session.library_root = TEST_DIR
    session._catalog = {}
    orig_scan_folder = library.scan_folder
    orig_export_library = library.export_library
    started = threading.Event()
    finish = threading.Event()
    library.scan_folder = lambda root: ["a.cr2"]

    def slow_export_library(library_root, out_root, catalog=None, progress_cb=None, rel_paths=None):
        started.set()
        finish.wait(timeout=3)
        return {"exported": ["a.cr2"], "failed": [], "total": 1}

    library.export_library = slow_export_library
    try:
        session.export_library_start("C:/out")
        assert started.wait(timeout=2), "export thread should have started"
        try:
            session.export_library_start("C:/out2")
            assert False, "expected RuntimeError - an export is already in progress"
        except RuntimeError as e:
            assert "already in progress" in str(e)
    finally:
        finish.set()
        library.scan_folder = orig_scan_folder
        library.export_library = orig_export_library
    print("[13] Session.export_library_start: guards against no-library and overlapping exports")


def check_job_with_eta():
    # Real ETA jobs (library export) track a per-item exponential moving
    # average (_avg_item_s), not a since-the-start average - the latter was
    # the original design and was replaced (see _job_with_eta's docstring)
    # because it visibly climbs for as long as `done` sits unchanged on one
    # long step, which is exactly what a single-photo export's dominant
    # Rendering stage does.
    running_job = {
        "status": "running", "total": 10, "done": 5,
        "started_at": time.monotonic() - 5.0, "_last_update_at": time.monotonic() - 1.0, "_avg_item_s": 1.2,
    }
    result = _job_with_eta(running_job)
    assert "started_at" not in result and "_last_update_at" not in result and "_avg_item_s" not in result, \
        "internal bookkeeping keys must never reach the frontend"
    assert result["remaining_s"] == round(1.2 * (10 - 5), 1), \
        f"expected avg_item_s * remaining items, got {result['remaining_s']}"

    # A job with no per-item average at all (e.g. the single-photo export -
    # too few, too uneven stages to average meaningfully) always gets None,
    # not a number extrapolated from something misleading.
    no_avg_job = {"status": "running", "total": 100, "done": 10, "started_at": time.monotonic()}
    assert _job_with_eta(no_avg_job)["remaining_s"] is None, \
        "no per-item average tracked - must not fabricate an ETA"

    done_job = {"status": "done", "total": 10, "done": 10, "_avg_item_s": 1.2}
    assert _job_with_eta(done_job)["remaining_s"] is None, "a finished job has no remaining time"

    print("[14] _job_with_eta: estimates remaining time from a per-item moving average when tracked, "
          "otherwise reports no ETA rather than a misleading one")


def check_export_start_and_progress():
    src_path = os.path.join(TEST_DIR, "export_job_source.png")
    make_test_image(src_path, w=400, h=300)
    out_path = os.path.join(TEST_DIR, "export_job_result.jpg")
    for p in (src_path + ".editstack.json", out_path):
        if os.path.exists(p):
            os.remove(p)

    session = Session()
    session.load(src_path)

    result = session.export_start(out_path)
    assert result == {"status": "started"}

    deadline = time.monotonic() + 5.0
    progress = None
    while time.monotonic() < deadline:
        progress = session.export_progress()
        assert progress is not None
        if progress["status"] != "running":
            break
        time.sleep(0.005)

    assert progress["status"] == "done"
    assert progress["done"] == 100 and progress["total"] == 100
    assert os.path.exists(out_path)
    print(f"[15] Session.export_start/_progress: background single-photo export completes and "
          f"writes {out_path}")


def check_export_start_guards():
    session = Session()
    try:
        session.export_start("C:/out.jpg")
        assert False, "expected RuntimeError with no photo loaded"
    except RuntimeError:
        pass
    print("[16] Session.export_start: guards against exporting with no photo loaded")


def main():
    check_resize_to_fit()
    check_print_size_follows_orientation()
    check_16bit_tiff_export()
    check_bit_depth_extension_guard()
    check_session_export_dimensions_and_target_size()
    check_crop_export_dimensions()
    check_session_export_metadata_overrides()
    check_export_library_start_and_progress_mocked()
    check_export_library_start_guards()
    check_job_with_eta()
    check_export_start_and_progress()
    check_export_start_guards()
    print("\n✅ ALL EXPORT CHECKS PASSED")


if __name__ == "__main__":
    main()
