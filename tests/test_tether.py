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
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.stdout.reconfigure(encoding="utf-8")  # some Windows consoles default to cp1252, which can't print ✅

import shutil
import urllib.parse

from backend.engine import tether, library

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


def main():
    check_parse_list()
    check_not_connected()
    check_set_property_rejects_unknown_name()
    check_prefer_raw_sibling()
    check_get_status_mocked()
    check_get_status_no_camera_mocked()
    check_capture_mocked()
    check_capture_timeout_mocked()
    print("\n✅ ALL TETHER CHECKS PASSED")


if __name__ == "__main__":
    main()
