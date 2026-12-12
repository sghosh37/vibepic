# Copyright (C) 2026 Suman Ghosh
# SPDX-License-Identifier: GPL-3.0-only

import isolate  # noqa: F401  (keeps tests away from your real settings)
import sys, os, threading, time, json, urllib.request
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.stdout.reconfigure(encoding="utf-8")  # some Windows consoles default to cp1252, which can't print ✅

import numpy as np
import cv2

from backend.api.server import Handler, _normalize_save_path
from backend.engine import ai_command
from backend.api import app_state
from http.server import ThreadingHTTPServer

TEST_DIR = os.path.join(os.path.dirname(__file__), "output")
os.makedirs(TEST_DIR, exist_ok=True)
TEST_IMG = os.path.join(TEST_DIR, "server_test.png")
TEST_PORT = 8756

def make_test_image():
    h, w = 300, 400
    img = np.zeros((h, w, 3), dtype=np.uint8)
    img[:, :] = (60, 90, 120)
    cv2.rectangle(img, (50, 50), (150, 150), (90, 210, 225), -1)
    cv2.imwrite(TEST_IMG, img)
    sidecar_path = TEST_IMG + ".editstack.json"
    if os.path.exists(sidecar_path):
        os.remove(sidecar_path)  # discard any leftover sidecar from a previous run

def call(method, path, body=None):
    url = f"http://127.0.0.1:{TEST_PORT}{path}"
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, method=method,
                                  headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=10) as resp:
        return json.loads(resp.read())

def main():
    global TEST_PORT
    make_test_image()
    assert _normalize_save_path(None, ".jpg") is None
    assert _normalize_save_path("/tmp/photo", ".jpg") == "/tmp/photo.jpg"
    assert _normalize_save_path("/tmp/photo.png", ".jpg") == "/tmp/photo.png"

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    TEST_PORT = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    time.sleep(0.3)

    # /api/load records last_image via app_state.save_app_state() - isolate
    # the data root so this test never overwrites the user's real
    # ~/.vibepic-relocated app_state.json.
    orig_get_data_root = app_state.get_data_root
    app_state.get_data_root = lambda: os.path.join(TEST_DIR, "test_dataroot")

    try:
        print("[1] Loading test image via /api/load ...")
        r = call("POST", "/api/load", {"path": TEST_IMG})
        assert "preview_b64" in r and len(r["preview_b64"]) > 100
        assert r["width"] == 400 and r["height"] == 300
        print(f"    OK - {r['width']}x{r['height']}, {len(r['ops'])} existing ops, preview {len(r['preview_b64'])} b64 chars")

        print("[2] Adjusting exposure slider via /api/adjust ...")
        r = call("POST", "/api/adjust", {"type": "exposure", "params": {"stops": 0.5}})
        assert len(r["ops"]) == 1 and r["ops"][0]["type"] == "exposure"
        print(f"    OK - {len(r['ops'])} op(s) in stack")

        print("[3] Moving exposure again (should update, not duplicate) ...")
        r = call("POST", "/api/adjust", {"type": "exposure", "params": {"stops": 0.8}})
        assert len(r["ops"]) == 1, f"expected 1 op (singleton update), got {len(r['ops'])}"
        assert r["ops"][0]["params"]["stops"] == 0.8
        print(f"    OK - still {len(r['ops'])} op (singleton behavior confirmed)")

        print("[4] Adding contrast (different type, should add a 2nd op) ...")
        r = call("POST", "/api/adjust", {"type": "contrast", "params": {"amount": 20}})
        assert len(r["ops"]) == 2
        print(f"    OK - {len(r['ops'])} ops now")

        print("[5] Simulating an AI-command-derived op via /api/op/add ...")
        r = call("POST", "/api/op/add", {
            "type": "hue_target_adjust",
            "params": {"target_hue_deg": 60, "hue_width_deg": 40, "saturation_delta": 30, "luminance_delta": 0},
            "source_command": "make yellow pop",
        })
        assert len(r["ops"]) == 3
        non_singleton = [o for o in r["ops"] if not o["is_singleton"]]
        assert len(non_singleton) == 1 and non_singleton[0]["source_command"] == "make yellow pop"
        print(f"    OK - {len(r['ops'])} ops, 1 correctly flagged as AI-history (not a slider)")

        print("[6] Removing the AI op ...")
        op_id = non_singleton[0]["id"]
        r = call("POST", "/api/op/remove", {"id": op_id})
        assert len(r["ops"]) == 2
        print(f"    OK - back to {len(r['ops'])} ops")

        print("[7] Checking GET /api/ops reflects current state ...")
        r2 = call("GET", "/api/ops")
        assert len(r2["ops"]) == 2
        print("    OK")

        print("[8] Testing /api/ai_command not-connected path (Ollama unreachable) ...")
        # Point at a host with nothing listening rather than relying on Ollama
        # being absent from this machine - it may well be installed and running.
        orig_host = ai_command.OLLAMA_HOST
        ai_command.OLLAMA_HOST = "http://127.0.0.1:1"
        try:
            r = call("POST", "/api/ai_command", {"command": "make sky bluer"})
        finally:
            ai_command.OLLAMA_HOST = orig_host
        assert r["status"] == "not_connected"
        print(f"    OK - message: \"{r['message']}\"")

        def wait_for_export(start_body):
            r = call("POST", "/api/export/start", start_body)
            assert r["status"] == "started"
            deadline = time.monotonic() + 10
            job = None
            while time.monotonic() < deadline:
                job = call("POST", "/api/export/progress")["job"]
                assert job is not None
                if job["status"] != "running":
                    break
                time.sleep(0.05)
            return job

        print("[9] Exporting full-res render (async job + progress poll) ...")
        export_path = os.path.join(TEST_DIR, "server_test_exported.jpg")
        job = wait_for_export({"path": export_path})
        assert job["status"] == "done" and os.path.exists(export_path)
        assert job["done"] == 100 and job["total"] == 100
        print(f"    OK - exported to {export_path}, size={os.path.getsize(export_path)} bytes")

        print("[10] Checking GET /api/export/dimensions ...")
        r = call("GET", "/api/export/dimensions")
        assert r == {"width": 400, "height": 300}, f"expected native test-image dims, got {r}"
        print(f"    OK - {r}")

        print("[11] Exporting with bit_depth=16/target_size via /api/export/start ...")
        export_tiff_path = os.path.join(TEST_DIR, "server_test_exported.tiff")
        job = wait_for_export({"path": export_tiff_path, "bit_depth": 16, "target_size": [200, 200]})
        assert job["status"] == "done" and os.path.exists(export_tiff_path)
        print(f"    OK - exported to {export_tiff_path}, size={os.path.getsize(export_tiff_path)} bytes")

        print("\n✅ ALL SERVER CHECKS PASSED")
    finally:
        app_state.get_data_root = orig_get_data_root
        server.shutdown()

if __name__ == "__main__":
    main()
