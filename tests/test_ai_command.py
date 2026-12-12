# Copyright (C) 2026 Suman Ghosh
# SPDX-License-Identifier: GPL-3.0-only

"""
Validates AI command parsing without any network calls: the tool-schema
shape, the not_connected path (relies on no local Ollama server being
reachable in the test environment - a connection-refused is fast and
deterministic, no mocking needed), a mocked-response parse_command test
(monkeypatches urllib.request.urlopen so no real HTTP call is made), and the
Session propose/confirm/reject flow (bypassing parse_command entirely).
"""
import isolate  # noqa: F401  (keeps tests away from your real settings)
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.stdout.reconfigure(encoding="utf-8")  # some Windows consoles default to cp1252, which can't print ✅

import json
import shutil

import numpy as np
import cv2

from backend.engine import ai_command
from backend.engine.ops import OP_REGISTRY
from backend.api.state import Session
from backend.api import app_state

TEST_DIR = os.path.join(os.path.dirname(__file__), "output")
os.makedirs(TEST_DIR, exist_ok=True)


def make_test_image(path: str):
    h, w = 200, 300
    img = np.zeros((h, w, 3), dtype=np.uint8)
    img[:, :] = (60, 90, 120)
    cv2.imwrite(path, img)


def check_tool_schema():
    for tool in ai_command.TOOLS:
        assert tool["type"] == "function"
        fn = tool["function"]
        assert fn["name"] in ai_command.TOOL_TO_OP_TYPE, f"{fn['name']} not in TOOL_TO_OP_TYPE"
        assert "parameters" in fn and "properties" in fn["parameters"]
    for tool_name, op_type in ai_command.TOOL_TO_OP_TYPE.items():
        assert op_type in OP_REGISTRY, f"{tool_name} maps to unknown op type '{op_type}'"
    print(f"[1] {len(ai_command.TOOLS)} tool schemas well-formed, all map to real OP_REGISTRY keys")


def check_sanitize_tool_call():
    # Regression: a local model returned {"stops": 0.05, "object": "photo"} for
    # "expose the image by 5%" - the extra "object" key isn't in ops.py's
    # exposure() signature and crashed with TypeError before sanitization existed.
    assert ai_command._sanitize_tool_call("adjust_exposure", {"stops": 0.05, "object": "photo"}) == {"stops": 0.05}
    # some local models nest arguments under an extra wrapper key
    assert ai_command._sanitize_tool_call("adjust_exposure", {"object": {"stops": 0.05}}) == {"stops": 0.05}
    # missing the one required param, only garbage present -> unusable, not a crash
    assert ai_command._sanitize_tool_call("adjust_exposure", {"object": "photo"}) is None
    # stringly-typed number gets coerced
    assert ai_command._sanitize_tool_call("adjust_contrast", {"amount": "15"}) == {"amount": 15.0}
    # optional param omitted is fine - only required params are enforced
    assert ai_command._sanitize_tool_call("adjust_white_balance", {"temp_shift": 20}) == {"temp_shift": 20}
    print("[2] _sanitize_tool_call handles extra keys, nested wrappers, missing "
          "required params, and stringly-typed numbers without crashing")


def check_not_connected_without_ollama():
    # Point at a host with nothing listening (rather than relying on Ollama
    # being absent from this machine - it may well be installed and running,
    # as it is when developing this feature) so the connection genuinely
    # fails fast and parse_command must degrade to "not_connected", not crash.
    orig_host = ai_command.OLLAMA_HOST
    ai_command.OLLAMA_HOST = "http://127.0.0.1:1"
    try:
        result = ai_command.parse_command("make it brighter")
        assert result["status"] == "not_connected"
        print(f"    OK - \"{result['message']}\"")
    finally:
        ai_command.OLLAMA_HOST = orig_host
    print("[3] not_connected path OK")


class _FakeResponse:
    def __init__(self, payload: dict):
        self._body = json.dumps(payload).encode("utf-8")

    def read(self):
        return self._body

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def check_parse_command_mocked():
    def fake_urlopen_with_tools(req, timeout=None):
        return _FakeResponse({
            "message": {
                "role": "assistant",
                "content": "Brightened and warmed it up.",
                "tool_calls": [
                    {"function": {"name": "adjust_exposure", "arguments": {"stops": 0.5}}},
                    {"function": {"name": "adjust_white_balance",
                                  "arguments": {"temp_shift": 20, "tint_shift": 0}}},
                ],
            },
        })

    orig_urlopen = ai_command.urllib.request.urlopen
    ai_command.urllib.request.urlopen = fake_urlopen_with_tools
    try:
        result = ai_command.parse_command("brighter and warmer")
        assert result["status"] == "ok"
        assert len(result["ops"]) == 2
        types = {o["type"] for o in result["ops"]}
        assert types == {"exposure", "white_balance"}
        print(f"    OK - mapped to {[o['type'] for o in result['ops']]}, message: \"{result['message']}\"")

        def fake_urlopen_no_tools(req, timeout=None):
            return _FakeResponse({
                "message": {"role": "assistant", "content": "That's not something I can adjust."},
            })

        ai_command.urllib.request.urlopen = fake_urlopen_no_tools
        result2 = ai_command.parse_command("what's the weather")
        assert result2["status"] == "no_op"
        print(f"    OK - no-op path: \"{result2['message']}\"")

        def fake_urlopen_malformed(req, timeout=None):
            # reproduces the exact reported bug end-to-end: a real Ollama
            # response with a valid required param plus a bogus extra key
            return _FakeResponse({
                "message": {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {"function": {"name": "adjust_exposure",
                                      "arguments": {"stops": 0.05, "object": "photo"}}},
                    ],
                },
            })

        ai_command.urllib.request.urlopen = fake_urlopen_malformed
        result3 = ai_command.parse_command("expose the image by 5%")
        assert result3["status"] == "ok"
        assert result3["ops"] == [{"type": "exposure", "params": {"stops": 0.05}}]
        print(f"    OK - malformed tool call (extra 'object' key) sanitized cleanly, "
              f"no crash: {result3['ops']}")
    finally:
        ai_command.urllib.request.urlopen = orig_urlopen
    print("[4] parse_command (mocked Ollama response) OK")


def check_session_propose_confirm_reject():
    # Session.load() on a non-library photo calls app_state.save_app_state()
    # (records last_image) - isolate the data root so this never overwrites
    # the user's real ~/.vibepic-relocated app_state.json.
    orig_get_data_root = app_state.get_data_root
    app_state.get_data_root = lambda: os.path.join(TEST_DIR, "test_dataroot")
    try:
        src_path = os.path.join(TEST_DIR, "ai_command_test.png")
        make_test_image(src_path)
        sidecar_path = src_path + ".editstack.json"
        if os.path.exists(sidecar_path):
            os.remove(sidecar_path)  # discard any leftover sidecar from a previous run

        session = Session()
        session.load(src_path)
        assert session._pending_ai_ops is None

        # a manual slider edit first, matching real usage
        session.upsert_singleton_op("exposure", {"stops": 0.2})
        assert len(session.stack.ops) == 1

        proposal = session.propose_ai_ops(
            [{"type": "exposure", "params": {"stops": 0.6}},
             {"type": "contrast", "params": {"amount": 10}}],
            "make it punchier",
        )
        assert "preview_b64" in proposal and len(proposal["preview_b64"]) > 100
        assert len(proposal["ops_preview"]) == 2
        # proposing must not touch the real stack yet
        assert len(session.stack.ops) == 1
        print("[5] propose_ai_ops: preview rendered, real stack untouched")

        result = session.confirm_ai_ops()
        assert len(result["ops"]) == 3
        exposure_ops = [o for o in result["ops"] if o["type"] == "exposure"]
        assert len(exposure_ops) == 2, "manual exposure op and AI exposure op should coexist"
        manual_op = next(o for o in exposure_ops if o["source_command"] is None)
        ai_op = next(o for o in exposure_ops if o["source_command"] == "make it punchier")
        assert manual_op["is_singleton"] is True
        assert ai_op["is_singleton"] is False, "AI-sourced exposure op must NOT be flagged as singleton"
        assert session._pending_ai_ops is None
        print("[6] confirm_ai_ops: AI exposure op coexists with manual exposure op, "
              "correctly distinguished by is_singleton")

        # a manual slider edit after confirming must only touch the manual op
        session.upsert_singleton_op("exposure", {"stops": 0.9})
        exposure_ops2 = [o for o in session.state_response()["ops"] if o["type"] == "exposure"]
        assert len(exposure_ops2) == 2
        manual_op2 = next(o for o in exposure_ops2 if o["source_command"] is None)
        ai_op2 = next(o for o in exposure_ops2 if o["source_command"] == "make it punchier")
        assert manual_op2["params"]["stops"] == 0.9
        assert ai_op2["params"]["stops"] == 0.6, "slider edit must not clobber the AI-sourced op"
        print("[7] slider edit after confirm only mutates the manual op, AI op untouched")

        # reject path
        before = len(session.stack.ops)
        session.propose_ai_ops([{"type": "saturation", "params": {"amount": -20}}], "mute it")
        session.reject_ai_ops()
        assert session._pending_ai_ops is None
        assert len(session.stack.ops) == before
        print("[8] reject_ai_ops: nothing added to the real stack")
    finally:
        app_state.get_data_root = orig_get_data_root


def check_ai_edit_survives_restart():
    """Regression: Session.load() (the app-restart restore path) always used
    the legacy sidecar even for library-opened photos, whose real edits
    (including AI-command history) live in the per-library catalog instead -
    silently showing zero ops after a restart. Uses a monkeypatched,
    test-scoped data root so this never touches the user's real
    ~/.vibepic_config.json or app_state.json."""
    lib_root = os.path.join(TEST_DIR, "restart_test_lib")
    data_root = os.path.join(TEST_DIR, "restart_test_dataroot")
    shutil.rmtree(lib_root, ignore_errors=True)
    shutil.rmtree(data_root, ignore_errors=True)
    os.makedirs(lib_root, exist_ok=True)

    photo_path = os.path.join(lib_root, "photo.png")
    make_test_image(photo_path)

    orig_get_data_root = app_state.get_data_root
    app_state.get_data_root = lambda: data_root
    try:
        s1 = Session()
        s1.set_library_root(lib_root)
        s1.open_from_library("photo.png")
        s1.add_op("exposure", {"stops": 0.5}, source_command="expose the image by 5%")

        # simulate an app restart: brand new Session, same init order the
        # frontend uses (restore the library first, then reopen last_image)
        s2 = Session()
        s2.set_library_root(lib_root)
        result = s2.load(photo_path)
        assert len(result["ops"]) == 1
        assert result["ops"][0]["source_command"] == "expose the image by 5%"
        print("    OK - library-opened photo's AI edit survived a simulated restart")

        # a photo genuinely outside the library must still use the sidecar path
        standalone_path = os.path.join(TEST_DIR, "ai_command_test.png")
        make_test_image(standalone_path)
        sidecar = standalone_path + ".editstack.json"
        if os.path.exists(sidecar):
            os.remove(sidecar)
        s3 = Session()
        s3.set_library_root(lib_root)
        s3.load(standalone_path)
        assert s3._current_rel_path is None
        print("    OK - photo outside the library root still uses the sidecar path")
    finally:
        app_state.get_data_root = orig_get_data_root
    print("[9] restart-persistence regression check OK")


def main():
    check_tool_schema()
    check_sanitize_tool_call()
    check_not_connected_without_ollama()
    check_parse_command_mocked()
    check_session_propose_confirm_reject()
    check_ai_edit_survives_restart()
    print("\n✅ ALL AI COMMAND CHECKS PASSED")


if __name__ == "__main__":
    main()
