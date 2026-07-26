# Copyright (C) 2026 Suman Ghosh
# SPDX-License-Identifier: GPL-3.0-only

"""
Lightroom-style tethered capture, via digiCamControl (https://digicamcontrol.com/)
running on the same machine with its camera and web server connected. vibepic
never talks to camera hardware/SDKs directly - digiCamControl (using Canon's
own EDSDK under the hood) owns that, and exposes a small HTTP remote-control
API on port 5513 (Settings -> Webserver in its GUI) that this module drives
over plain stdlib urllib (no extra pip dependency, matching this app's
existing Ollama integration in ai_command.py).

digiCamControl's web API runs every request through the exact same command
processor as its CameraControlCmd.exe CLI (confirmed by reading
CommandLineProcessor.cs in the digiCamControl source), so the CLI's
documented verbs apply directly here:
    GET /?slc=get&param1=iso            -> current ISO
    GET /?slc=list&param1=iso           -> camera-reported valid ISO choices
    GET /?slc=set&param1=iso&param2=400 -> set it
(same get/list/set triple for aperture/shutterspeed/whitebalance/
exposurecompensation), plus:
    GET /?slc=get&param1=camera                    -> connected camera's serial
    GET /?slc=set&param1=session.folder&param2=... -> save destination
    GET /?slc=capture                               -> trigger the shutter
    GET /?slc=get&param1=lastcaptured               -> most recent capture's filename

One thing the source doesn't pin down: the exact separator digiCamControl
uses when a `list` response has multiple values. _parse_list tries the
common ones rather than assuming - see the module's test coverage and the
real-hardware verification step for this project's tethering feature.
"""
from __future__ import annotations
import os
import time
import urllib.error
import urllib.parse
import urllib.request

TETHER_HOST = os.environ.get("VIBEPIC_TETHER_HOST", "http://127.0.0.1:5513")
REQUEST_TIMEOUT = 5  # local process, should answer near-instantly
CAPTURE_TIMEOUT = 10  # shutter + transfer of a single RAW frame

# The only properties we'll ever get/list/set - never forward an arbitrary
# caller-supplied command string into the digiCamControl request.
# "compressionsetting" is the RAW/JPEG capture-format control (confirmed live:
# reports e.g. "RAW + Large Fine JPEG" when the camera shoots both) - exposed
# so a vibepic user can confirm/set RAW capture directly rather than needing
# the camera's own menu.
KNOWN_PROPERTIES = ["iso", "aperture", "shutterspeed", "whitebalance", "exposurecompensation", "compressionsetting"]


def _slc(cmd: str, param1: str = "", param2: str = "") -> str:
    query = urllib.parse.urlencode({"slc": cmd, "param1": param1, "param2": param2})
    req = urllib.request.Request(f"{TETHER_HOST}/?{query}")
    with urllib.request.urlopen(req, timeout=REQUEST_TIMEOUT) as resp:
        return resp.read().decode("utf-8", errors="replace").strip()


def _parse_list(raw: str) -> list[str]:
    """digiCamControl's own source doesn't pin an exact separator for a
    multi-value `list` response - try the common ones rather than assume."""
    raw = (raw or "").strip()
    if not raw:
        return []
    for sep in (";", ",", "\n", "|"):
        if sep in raw:
            return [p.strip() for p in raw.split(sep) if p.strip()]
    return [raw]


def get_status() -> dict:
    """{"status": "ok"|"not_connected", "connected": bool, "camera": str|None,
    "properties": {name: {"value": str, "choices": [str]}}} - properties
    only includes names that answered successfully, so one camera not
    exposing e.g. white balance externally doesn't break the whole panel."""
    try:
        camera = _slc("get", "camera")
    except urllib.error.URLError:
        return {
            "status": "not_connected", "connected": False, "camera": None, "properties": {},
            "message": f"Couldn't reach digiCamControl at {TETHER_HOST} - is it running with "
                       f"Settings -> Webserver enabled?",
        }

    connected = not _looks_like_no_data(camera)
    properties = {}
    if connected:
        for name in KNOWN_PROPERTIES:
            try:
                value = _slc("get", name)
                if _looks_like_no_data(value):
                    continue
                choices = [c for c in _parse_list(_slc("list", name)) if not _looks_like_no_data(c)]
                if not choices:
                    continue
                properties[name] = {"value": value, "choices": choices}
            except urllib.error.URLError:
                break  # webserver dropped mid-poll - stop, don't report partial-garbage properties
            except Exception:
                continue  # this one property isn't supported/exposed - just omit it

    return {
        "status": "ok", "connected": connected,
        "camera": camera if connected else None,
        "properties": properties,
    }


def _looks_like_no_data(text: str) -> bool:
    """digiCamControl's own docs say a bare "OK" is the generic "ran fine,
    nothing to report" response for commands with no real answer (confirmed
    live: with no camera attached, `slc=get&param1=camera` and
    `slc=list&param1=cameras` both just return "OK", not an empty string or
    an explicit error) - so it has to be treated as "no data" here, not as
    a real value. Likewise a raw .NET exception message (seen live:
    "Object reference not set to an instance of an object." when a get/list
    reaches into a null camera device) is a failure, not a value, even
    though it comes back as a normal 200 OK HTTP response."""
    t = (text or "").strip().lower()
    return not t or t == "ok" or "exception" in t or "object reference" in t or "error" in t


def set_property(name: str, value: str) -> None:
    if name not in KNOWN_PROPERTIES:
        raise ValueError(f"Unknown tether property: {name}")
    _slc("set", name, str(value))


def capture(folder: str, timeout_s: float = CAPTURE_TIMEOUT) -> dict:
    """Triggers the shutter, then polls lastcaptured until it changes -
    that's how digiCamControl tells a remote client "the shot landed and
    here's its filename" (there's no push/event mechanism). The destination
    folder is pushed here, immediately before capturing, rather than at
    selection time - picking a folder has to work even before
    digiCamControl/the camera is connected, matching how Lightroom lets you
    set up a session before a camera is attached."""
    try:
        _slc("set", "session.folder", folder)
        try:
            previous = _slc("get", "lastcaptured")
        except Exception:
            previous = None

        _slc("capture")

        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            time.sleep(0.4)
            current = _slc("get", "lastcaptured")
            if current and current != previous:
                return {"status": "ok", "filename": current}
        return {"status": "timeout", "filename": None, "message": "Capture didn't complete in time."}
    except urllib.error.URLError:
        return {
            "status": "not_connected", "filename": None,
            "message": f"Couldn't reach digiCamControl at {TETHER_HOST} - is it running with "
                       f"Settings -> Webserver enabled?",
        }


def get_last_captured() -> dict:
    """One-shot lastcaptured fetch (no poll loop, unlike capture() above) -
    for passively noticing a capture vibepic didn't itself trigger (e.g.
    the camera's own physical shutter button)."""
    try:
        filename = _slc("get", "lastcaptured")
        return {"status": "ok", "filename": filename if filename else None}
    except urllib.error.URLError:
        return {
            "status": "not_connected", "filename": None,
            "message": f"Couldn't reach digiCamControl at {TETHER_HOST} - is it running with "
                       f"Settings -> Webserver enabled?",
        }
