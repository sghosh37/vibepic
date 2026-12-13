# Copyright (C) 2026 Suman Ghosh
# SPDX-License-Identifier: GPL-3.0-only

"""
Validates the digiCamControl tethering client (backend/engine/tether.py)
without any network calls or real hardware - same approach as
test_ai_command.py's Ollama coverage: the not_connected path relies on a
real connection-refused (no local digiCamControl in the test environment,
so no mocking needed), and everything else monkeypatches
urllib.request.urlopen with scripted plain-text responses matching
digiCamControl's slc wire format.
"""
import isolate  # noqa: F401  (keeps tests away from your real settings)
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.stdout.reconfigure(encoding="utf-8")  # some Windows consoles default to cp1252, which can't print ✅

import shutil
import urllib.parse

from backend.engine import tether, library
from backend.api.state import Session

TEST_DIR = os.path.join(os.path.dirname(__file__), "output", "tether_raw_sibling_test")


class _FakeResponse:
    def __init__(self, text: str):
        self._body = text.encode("utf-8")

    def read(self):
        return self._body

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def _query(req) -> dict:
    return {k: v[0] for k, v in urllib.parse.parse_qs(urllib.parse.urlparse(req.full_url).query).items()}


def check_parse_list():
    assert tether._parse_list("") == []
    assert tether._parse_list("   ") == []
    assert tether._parse_list("100;200;400;800") == ["100", "200", "400", "800"]
    assert tether._parse_list("100,200,400,800") == ["100", "200", "400", "800"]
    assert tether._parse_list("100\n200\n400") == ["100", "200", "400"]
    assert tether._parse_list("100|200|400") == ["100", "200", "400"]
    assert tether._parse_list(" 100 ; 200 ;  ; 800") == ["100", "200", "800"], "blank segments dropped"
    assert tether._parse_list("400") == ["400"], "single value, no separator"
    print("[1] _parse_list handles ;/,/\\n/| separators, blanks, and the no-separator case")


def check_not_connected():
    orig_host = tether.TETHER_HOST
    tether.TETHER_HOST = "http://127.0.0.1:1"  # nothing listens here - fast, deterministic refusal
    try:
        status = tether.get_status()
        assert status["status"] == "not_connected"
        assert status["connected"] is False
        assert "digiCamControl" in status["message"]
        print(f"    OK - get_status(): \"{status['message']}\"")

        result = tether.capture("C:/wherever")
        assert result["status"] == "not_connected"
        print(f"    OK - capture(): \"{result['message']}\"")
    finally:
        tether.TETHER_HOST = orig_host
    print("[2] not_connected path OK for both get_status and capture")


def check_set_property_rejects_unknown_name():
    try:
        tether.set_property("shutter_release_count", "1")  # not a real digiCamControl command name
        assert False, "expected a ValueError for an unrecognized property name"
    except ValueError:
        pass
    print("[3] set_property refuses to forward an unrecognized command name")


def check_prefer_raw_sibling():
    # Regression: shooting RAW+JPEG together (confirmed live via
    # slc=get&param1=compressionsetting reporting "RAW + Large Fine JPEG"),
    # digiCamControl's lastcaptured can name the JPEG half of the pair - the
    # RAW sibling on disk must be preferred, matching the Library grid's own
    # RAW-is-canonical treatment.
    shutil.rmtree(TEST_DIR, ignore_errors=True)
    os.makedirs(TEST_DIR)
    try:
        # 1. JPEG with a RAW sibling already on disk -> prefer the RAW
        open(os.path.join(TEST_DIR, "DSC_0012.cr2"), "wb").close()
        open(os.path.join(TEST_DIR, "DSC_0012.jpg"), "wb").close()
        assert library.prefer_raw_sibling(TEST_DIR, "DSC_0012.jpg") == "DSC_0012.cr2"

        # 2. lastcaptured already names the RAW file directly -> unchanged
        assert library.prefer_raw_sibling(TEST_DIR, "DSC_0012.cr2") == "DSC_0012.cr2"

        # 3. JPEG-only capture (no RAW sibling ever appears) -> falls back to
        # the JPEG rather than hanging forever; wait_s kept tiny for a fast test
        open(os.path.join(TEST_DIR, "DSC_0013.jpg"), "wb").close()
        assert library.prefer_raw_sibling(TEST_DIR, "DSC_0013.jpg", wait_s=0.2) == "DSC_0013.jpg"

        print("[3b] prefer_raw_sibling: prefers an existing RAW sibling, leaves RAW filenames alone, "
              "falls back cleanly when no RAW sibling ever appears")
    finally:
        shutil.rmtree(TEST_DIR, ignore_errors=True)


def check_get_status_mocked():
    responses = {
        "camera": "CANON1500D-SERIAL-001",
        "iso": {"get": "400", "list": "100;200;400;800;1600"},
        "aperture": {"get": "5.6", "list": _raise},  # camera doesn't expose this - must be omitted, not fatal
        "shutterspeed": {"get": "1/125", "list": "1/1000;1/500;1/250;1/125;1/60"},
        "whitebalance": {"get": "Auto", "list": "Auto;Daylight;Cloudy;Tungsten"},
        "exposurecompensation": {"get": "0", "list": "-2;-1;0;1;2"},
    }

    def fake_urlopen(req, timeout=None):
        q = _query(req)
        if q["slc"] == "get" and q["param1"] == "camera":
            return _FakeResponse(responses["camera"])
        prop = responses[q["param1"]]
        value = prop[q["slc"]]
        if callable(value):
            value()
        return _FakeResponse(value)

    orig_urlopen = tether.urllib.request.urlopen
    tether.urllib.request.urlopen = fake_urlopen
    try:
        status = tether.get_status()
        assert status["status"] == "ok"
        assert status["connected"] is True
        assert status["camera"] == "CANON1500D-SERIAL-001"
        assert "iso" in status["properties"]
        assert status["properties"]["iso"] == {"value": "400", "choices": ["100", "200", "400", "800", "1600"]}
        assert "aperture" not in status["properties"], "a property whose fetch raises must be omitted, not fatal"
        assert set(status["properties"]) == {"iso", "shutterspeed", "whitebalance", "exposurecompensation"}
        print(f"    OK - connected={status['connected']}, camera={status['camera']}, "
              f"properties={sorted(status['properties'])}")
    finally:
        tether.urllib.request.urlopen = orig_urlopen
    print("[4] get_status (mocked): per-property graceful degradation OK")


def _raise():
    raise RuntimeError("camera doesn't support this property")


def check_get_status_no_camera_mocked():
    # Confirmed live against a real digiCamControl instance with no camera
    # attached: `slc=get&param1=camera` / `slc=list&param1=cameras` return
    # a bare "OK" (digiCamControl's generic "ran fine, nothing to report"
    # response - not an empty string or an explicit error), and per-property
    # get/list calls return a raw .NET exception message
    # ("Object reference not set to an instance of an object.") since they
    # reach into a null camera device. Both must read as "not connected",
    # not as real data.
    def fake_urlopen(req, timeout=None):
        q = _query(req)
        if q["param1"] in ("camera", "cameras"):
            return _FakeResponse("OK")
        return _FakeResponse("Object reference not set to an instance of an object.")

    orig_urlopen = tether.urllib.request.urlopen
    tether.urllib.request.urlopen = fake_urlopen
    try:
        status = tether.get_status()
        assert status["status"] == "ok"
        assert status["connected"] is False, "a bare 'OK' for camera must not read as a real connection"
        assert status["camera"] is None
        assert status["properties"] == {}
        print("    OK - 'OK'/exception-text response correctly read as no camera connected")
    finally:
        tether.urllib.request.urlopen = orig_urlopen
    print("[4b] get_status (mocked): no-camera-attached response shape OK")


def check_capture_mocked():
    # First lastcaptured poll after the shutter fires still shows the OLD
    # filename (transfer in progress) - only the second poll shows the new
    # one. Exercises the actual poll-until-changed loop, not just a
    # single-shot mock.
    calls = {"lastcaptured": 0}

    def fake_urlopen(req, timeout=None):
        q = _query(req)
        if q["slc"] == "set" and q["param1"] == "session.folder":
            assert q["param2"] == "C:/shoot"
            return _FakeResponse("OK")
        if q["slc"] == "capture":
            return _FakeResponse("OK")
        if q["slc"] == "get" and q["param1"] == "lastcaptured":
            calls["lastcaptured"] += 1
            return _FakeResponse("IMG_0001.CR2" if calls["lastcaptured"] <= 2 else "IMG_0002.CR2")
        raise AssertionError(f"unexpected request: {q}")

    orig_urlopen = tether.urllib.request.urlopen
    tether.urllib.request.urlopen = fake_urlopen
    try:
        result = tether.capture("C:/shoot", timeout_s=5)
        assert result["status"] == "ok"
        assert result["filename"] == "IMG_0002.CR2"
        assert calls["lastcaptured"] >= 3, "expected at least one no-change poll before the change was seen"
        print(f"    OK - capture() polled {calls['lastcaptured']}x lastcaptured before detecting the new file")
    finally:
        tether.urllib.request.urlopen = orig_urlopen
    print("[5] capture (mocked): poll-until-lastcaptured-changes OK")


def check_capture_timeout_mocked():
    def fake_urlopen(req, timeout=None):
        q = _query(req)
        if q["slc"] == "set":
            return _FakeResponse("OK")
        if q["slc"] == "capture":
            return _FakeResponse("OK")
        if q["slc"] == "get" and q["param1"] == "lastcaptured":
            return _FakeResponse("IMG_0001.CR2")  # never changes - simulates a stuck/failed transfer
        raise AssertionError(f"unexpected request: {q}")

    orig_urlopen = tether.urllib.request.urlopen
    tether.urllib.request.urlopen = fake_urlopen
    try:
        result = tether.capture("C:/shoot", timeout_s=0.5)
        assert result["status"] == "timeout"
        assert result["filename"] is None
        print(f"    OK - \"{result['message']}\"")
    finally:
        tether.urllib.request.urlopen = orig_urlopen
    print("[6] capture (mocked): timeout path OK when lastcaptured never changes")


def check_tether_check_new_capture():
    # Session-level passive shutter-watch polling: notices a capture
    # vibePic didn't itself trigger (e.g. the camera's own physical
    # shutter button), without double-processing a capture that
    # tether_capture() already handled itself.
    session = Session()
    session.tether_destination_folder = TEST_DIR
    os.makedirs(TEST_DIR, exist_ok=True)

    responses = ["IMG_0001.CR2", "IMG_0001.CR2", "IMG_0002.CR2", "IMG_0002.CR2"]
    calls = {"n": 0}

    def fake_get_last_captured():
        value = responses[min(calls["n"], len(responses) - 1)]
        calls["n"] += 1
        return {"status": "ok", "filename": value}

    orig_get_last_captured = tether.get_last_captured
    orig_get_thumb = library.get_cached_thumbnail_b64
    tether.get_last_captured = fake_get_last_captured
    library.get_cached_thumbnail_b64 = lambda *a, **k: "fake_thumb_b64"
    try:
        assert session.tether_check_new_capture() is None, "first check must only baseline, not report a capture"
        assert session.tether_check_new_capture() is None, "unchanged value - nothing new to report"

        result = session.tether_check_new_capture()
        assert result is not None and result["filename"] == "IMG_0002.CR2"
        assert session._tether_captures == [result]

        assert session.tether_check_new_capture() is None, "same new value repeated - already handled"
        assert len(session._tether_captures) == 1, "must not double-add the same capture"

        session._tether_capture_in_progress = True
        assert session.tether_check_new_capture() is None, "must be skipped entirely while a capture is in flight"
        session._tether_capture_in_progress = False

        print("    OK - baselines on first check, detects genuine changes, ignores repeats, "
              "skips while a capture is in flight")
    finally:
        tether.get_last_captured = orig_get_last_captured
        library.get_cached_thumbnail_b64 = orig_get_thumb
        shutil.rmtree(TEST_DIR, ignore_errors=True)
    print("[7] Session.tether_check_new_capture: passive shutter-watch polling OK")


def check_tether_capture_no_duplicate_on_raw_settle():
    # Regression: a RAW+JPEG capture can have digiCamControl's lastcaptured
    # settle on the JPEG name first (tether.capture()'s return value), then
    # a moment later on the RAW file's own name once its larger transfer
    # finishes - simulated here by get_last_captured reporting the RAW name
    # on the very next passive poll. Must NOT show as a second capture.
    session = Session()
    session.tether_destination_folder = TEST_DIR
    os.makedirs(TEST_DIR, exist_ok=True)
    open(os.path.join(TEST_DIR, "IMG_0005.cr2"), "wb").close()  # RAW sibling already on disk

    orig_capture = tether.capture
    orig_get_last_captured = tether.get_last_captured
    orig_get_thumb = library.get_cached_thumbnail_b64
    tether.capture = lambda folder, timeout_s=None: {"status": "ok", "filename": "IMG_0005.JPG"}
    tether.get_last_captured = lambda: {"status": "ok", "filename": "IMG_0005.cr2"}
    library.get_cached_thumbnail_b64 = lambda *a, **k: "fake_thumb_b64"
    try:
        result = session.tether_capture()
        assert result["status"] == "ok"
        assert result["capture"]["filename"] == "IMG_0005.cr2"
        assert len(session._tether_captures) == 1

        assert session.tether_check_new_capture() is None, \
            "RAW file's own later-reported filename must not re-trigger a duplicate capture"
        assert len(session._tether_captures) == 1

        print("[8] Session.tether_capture: RAW+JPEG two-stage lastcaptured settle doesn't duplicate the strip entry")
    finally:
        tether.capture = orig_capture
        tether.get_last_captured = orig_get_last_captured
        library.get_cached_thumbnail_b64 = orig_get_thumb
        shutil.rmtree(TEST_DIR, ignore_errors=True)


def check_tether_capture_returns_none_when_raw_still_pending():
    # The shutter fired and the shot is genuinely saved, but its RAW sibling
    # isn't on disk yet - tether_capture() must never surface the JPEG,
    # returning capture=None instead and tracking the shot as pending for
    # the ongoing passive poll to pick up once the RAW lands.
    session = Session()
    session.tether_destination_folder = TEST_DIR

    orig_capture = tether.capture
    tether.capture = lambda folder, timeout_s=None: {"status": "ok", "filename": "IMG_0080.JPG"}
    try:
        result = session.tether_capture()
        assert result["status"] == "ok"
        assert result["capture"] is None, "must not surface the JPEG while its RAW sibling is still pending"
        assert session._tether_captures == []
        assert session._tether_pending_raw_filenames == ["IMG_0080.JPG"]
        print("[8b] Session.tether_capture: returns capture=None (never a JPEG) while the RAW is still pending")
    finally:
        tether.capture = orig_capture
        session._tether_pending_raw_filenames = []


def check_tether_check_new_capture_pending_raw_resolves_without_ever_showing_jpeg():
    # A physical-shutter-triggered RAW+JPEG capture can have the RAW sibling
    # not exist yet for many polls in a row (observed live: this can take
    # anywhere from under a minute to over ten minutes) - the JPEG must
    # never appear in the strip at all. The shot surfaces exactly once,
    # directly under its RAW filename, only once that file actually exists -
    # by re-checking the pending shot's OWN original filename each poll,
    # never by inferring "the same shot" from anything else like which
    # entry happens to be most recent.
    session = Session()
    session.tether_destination_folder = TEST_DIR
    os.makedirs(TEST_DIR, exist_ok=True)

    orig_get_last_captured = tether.get_last_captured
    orig_get_thumb = library.get_cached_thumbnail_b64
    library.get_cached_thumbnail_b64 = lambda *a, **k: "fake_thumb_b64"
    responses = iter(["IMG_0019.cr2", "IMG_0020.JPG"])
    tether.get_last_captured = lambda: {"status": "ok", "filename": next(responses, "IMG_0020.JPG")}
    try:
        assert session.tether_check_new_capture() is None  # baseline on IMG_0019.cr2

        assert session.tether_check_new_capture() is None, "RAW not on disk yet - nothing should show"
        assert session._tether_captures == []
        assert session._tether_pending_raw_filenames == ["IMG_0020.JPG"]

        # Still not ready on a later poll - lastcaptured never itself moves
        # past the JPEG's name, matching what's actually been observed live.
        assert session.tether_check_new_capture() is None
        assert session._tether_captures == []

        # RAW sibling finally lands on disk.
        open(os.path.join(TEST_DIR, "IMG_0020.cr2"), "wb").close()
        result = session.tether_check_new_capture()
        assert result is not None and result["filename"] == "IMG_0020.cr2"
        assert len(session._tether_captures) == 1, "must appear exactly once, directly as the RAW file"
        assert session._tether_pending_raw_filenames == []

        assert session.tether_check_new_capture() is None, "nothing left to do afterward"

        print("[9] Session.tether_check_new_capture: a pending RAW+JPEG shot never shows the JPEG - "
              "it appears exactly once, once the RAW file actually exists")
    finally:
        tether.get_last_captured = orig_get_last_captured
        library.get_cached_thumbnail_b64 = orig_get_thumb
        shutil.rmtree(TEST_DIR, ignore_errors=True)


def check_tether_check_new_capture_case_insensitive():
    # Windows filesystems are case-insensitive, but digiCamControl's own
    # reported casing for the SAME file isn't guaranteed consistent between
    # two separate lastcaptured reads - a naive case-sensitive comparison
    # would misread that as a brand-new capture and duplicate the strip
    # entry for a shot that never actually changed.
    session = Session()
    session.tether_destination_folder = TEST_DIR
    os.makedirs(TEST_DIR, exist_ok=True)
    responses = iter(["IMG_0030.CR2", "img_0030.cr2"])  # same file, different case reported

    orig_get_last_captured = tether.get_last_captured
    orig_get_thumb = library.get_cached_thumbnail_b64
    tether.get_last_captured = lambda: {"status": "ok", "filename": next(responses)}
    library.get_cached_thumbnail_b64 = lambda *a, **k: "fake_thumb_b64"
    try:
        assert session.tether_check_new_capture() is None  # baseline on IMG_0030.CR2
        assert session.tether_check_new_capture() is None, \
            "same file reported with different case must not look like a new capture"
        print("[10] Session.tether_check_new_capture: case differences in digiCamControl's reported "
              "filename don't cause duplicates")
    finally:
        tether.get_last_captured = orig_get_last_captured
        library.get_cached_thumbnail_b64 = orig_get_thumb
        shutil.rmtree(TEST_DIR, ignore_errors=True)


def check_tether_check_new_capture_multiple_pending_resolve_independently():
    # Two different shots can both be waiting on their RAW sibling at once
    # (RAW transfers observed taking minutes live, so a burst of shots
    # easily overlaps) - each must resolve to its OWN RAW file only, never
    # confused with another pending shot just because it's "the most
    # recent" one or similar - there's no guessing involved, each pending
    # filename is checked against its own, exact base name.
    session = Session()
    session.tether_destination_folder = TEST_DIR
    os.makedirs(TEST_DIR, exist_ok=True)

    orig_get_last_captured = tether.get_last_captured
    orig_get_thumb = library.get_cached_thumbnail_b64
    library.get_cached_thumbnail_b64 = lambda *a, **k: "fake_thumb_b64"
    responses = iter(["IMG_0049.cr2", "DSC_0050.JPG", "DSC_0051.JPG"])
    tether.get_last_captured = lambda: {"status": "ok", "filename": next(responses, "DSC_0051.JPG")}
    try:
        assert session.tether_check_new_capture() is None  # baseline
        assert session.tether_check_new_capture() is None  # DSC_0050.JPG detected, pending
        assert session.tether_check_new_capture() is None  # DSC_0051.JPG detected, pending
        assert sorted(session._tether_pending_raw_filenames) == ["DSC_0050.JPG", "DSC_0051.JPG"]

        # Only DSC_0051's RAW has landed so far - DSC_0050 must stay pending.
        open(os.path.join(TEST_DIR, "DSC_0051.cr2"), "wb").close()
        result = session.tether_check_new_capture()
        assert result is not None and result["filename"] == "DSC_0051.cr2"
        assert session._tether_pending_raw_filenames == ["DSC_0050.JPG"], \
            "resolving one pending shot must not affect the other"

        # Now DSC_0050's RAW lands too.
        open(os.path.join(TEST_DIR, "DSC_0050.cr2"), "wb").close()
        result = session.tether_check_new_capture()
        assert result is not None and result["filename"] == "DSC_0050.cr2"
        assert session._tether_pending_raw_filenames == []
        assert {c["filename"] for c in session._tether_captures} == {"DSC_0050.cr2", "DSC_0051.cr2"}

        print("[11] Session.tether_check_new_capture: multiple pending shots resolve to their own "
              "RAW sibling independently, never confused with each other")
    finally:
        tether.get_last_captured = orig_get_last_captured
        library.get_cached_thumbnail_b64 = orig_get_thumb
        shutil.rmtree(TEST_DIR, ignore_errors=True)


def check_tether_check_new_capture_no_duplicate_when_lastcaptured_later_names_raw_directly():
    # Regression (observed live): digiCamControl's lastcaptured can report
    # a shot's JPEG first (queued as pending, no RAW sibling on disk yet),
    # then on a LATER poll report that SAME shot's RAW filename directly -
    # this must not add a second strip entry once the now-redundant pending
    # JPEG entry would otherwise also resolve to the very same RAW file.
    session = Session()
    session.tether_destination_folder = TEST_DIR
    os.makedirs(TEST_DIR, exist_ok=True)

    orig_get_last_captured = tether.get_last_captured
    orig_get_thumb = library.get_cached_thumbnail_b64
    library.get_cached_thumbnail_b64 = lambda *a, **k: "fake_thumb_b64"
    responses = iter(["DSC_0071.cr2", "DSC_0072.JPG", "DSC_0072.cr2"])
    tether.get_last_captured = lambda: {"status": "ok", "filename": next(responses, "DSC_0072.cr2")}
    try:
        assert session.tether_check_new_capture() is None  # baseline on DSC_0071.cr2

        assert session.tether_check_new_capture() is None  # DSC_0072.JPG detected, RAW not on disk yet - pending
        assert session._tether_pending_raw_filenames == ["DSC_0072.JPG"]

        # RAW sibling lands on disk, AND lastcaptured itself moves on to
        # report it directly on the very next poll - before the pending
        # check for DSC_0072.JPG gets an independent chance to notice it.
        open(os.path.join(TEST_DIR, "DSC_0072.cr2"), "wb").close()
        result = session.tether_check_new_capture()
        assert result is not None and result["filename"] == "DSC_0072.cr2"
        assert len(session._tether_captures) == 1
        assert session._tether_pending_raw_filenames == [], \
            "the now-redundant pending JPEG entry for the same shot must be dropped immediately"

        # Further polls (lastcaptured staying on DSC_0072.cr2) must not add a second entry.
        assert session.tether_check_new_capture() is None
        assert len(session._tether_captures) == 1

        print("[12] Session.tether_check_new_capture: no duplicate when lastcaptured later names the RAW "
              "directly while its JPEG report is still pending")
    finally:
        tether.get_last_captured = orig_get_last_captured
        library.get_cached_thumbnail_b64 = orig_get_thumb
        shutil.rmtree(TEST_DIR, ignore_errors=True)


def main():
    check_parse_list()
    check_not_connected()
    check_set_property_rejects_unknown_name()
    check_prefer_raw_sibling()
    check_get_status_mocked()
    check_get_status_no_camera_mocked()
    check_capture_mocked()
    check_capture_timeout_mocked()
    check_tether_check_new_capture()
    check_tether_capture_no_duplicate_on_raw_settle()
    check_tether_capture_returns_none_when_raw_still_pending()
    check_tether_check_new_capture_pending_raw_resolves_without_ever_showing_jpeg()
    check_tether_check_new_capture_case_insensitive()
    check_tether_check_new_capture_multiple_pending_resolve_independently()
    check_tether_check_new_capture_no_duplicate_when_lastcaptured_later_names_raw_directly()
    print("\n✅ ALL TETHER CHECKS PASSED")


if __name__ == "__main__":
    main()
