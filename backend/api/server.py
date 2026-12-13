# Copyright (C) 2026 Suman Ghosh
# SPDX-License-Identifier: GPL-3.0-only

"""
Local web server for the editor GUI. Uses only the Python standard library
(http.server) - no FastAPI/Flask/uvicorn needed, keeping the tool lightweight
and dependency-free beyond the image libs you already installed.

Run: python run.py   (from the project root)
Then open http://127.0.0.1:8756 in your browser.
"""
from __future__ import annotations
import json
import mimetypes
import os
import subprocess
import sys
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlsplit

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from backend.engine import ai_fill
from backend.api.state import session
from backend.api import app_state, export_presets, presets, stacking
from backend.engine import ai_command

FRONTEND_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "frontend")
PORT = 8756
IS_MACOS = sys.platform == "darwin"
EXPLICIT_CONTENT_TYPES = {".js": "text/javascript", ".css": "text/css"}


def _escape_applescript_string(value: str) -> str:
    return value.replace("\\", "\\\\").replace('"', '\\"')


def _normalize_save_path(path: str | None, default_ext: str) -> str | None:
    """Keep export save behavior consistent across native dialog backends."""
    if not path:
        return None
    ext = os.path.splitext(path)[1]
    if ext:
        return path
    return path + default_ext


def _run_osascript(script: str) -> str | None:
    """Run a macOS native dialog in a separate process.

    Tk/AppKit windows created inside HTTP request threads crash on macOS. Using
    osascript keeps the native dialog out of Python's threaded request handler.
    """
    proc = subprocess.run(
        ["osascript", "-e", script],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        return None
    path = proc.stdout.strip()
    return path or None


def _fix_tcl_tk_env() -> None:
    """Some Windows Python installs ship Tcl/Tk under <prefix>/tcl/tclX.Y, but
    tkinter's default search looks under <prefix>/lib/tclX.Y and fails to find
    init.tcl ("Can't find a usable init.tcl"). Point TCL_LIBRARY/TK_LIBRARY at
    the real location if they're not already set."""
    if os.name != "nt" or os.environ.get("TCL_LIBRARY"):
        return
    base = os.path.join(sys.base_prefix, "tcl")
    if not os.path.isdir(base):
        return
    for name in os.listdir(base):
        if name.startswith("tcl8"):
            os.environ["TCL_LIBRARY"] = os.path.join(base, name)
        elif name.startswith("tk8"):
            os.environ["TK_LIBRARY"] = os.path.join(base, name)


def open_native_file_dialog() -> str | None:
    """Native OS file picker with runtime backend selection."""
    if IS_MACOS:
        return _run_osascript('POSIX path of (choose file with prompt "Choose a photo")')

    _fix_tcl_tk_env()
    import tkinter as tk
    from tkinter import filedialog
    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    path = filedialog.askopenfilename(
        title="Choose a photo",
        filetypes=[
            ("Photos", "*.arw *.cr2 *.cr3 *.nef *.dng *.raf *.orf *.rw2 *.jpg *.jpeg *.png *.tif *.tiff"),
            ("All files", "*.*"),
        ],
    )
    root.destroy()
    return path or None


def open_native_files_dialog() -> list[str]:
    """Native OS picker for several photos at once (focus stacking)."""
    if IS_MACOS:
        out = _run_osascript(
            'set chosen to choose file with prompt "Choose frames to stack" with multiple selections allowed\n'
            'set out to ""\n'
            'repeat with f in chosen\n'
            'set out to out & POSIX path of f & linefeed\n'
            'end repeat\n'
            'return out'
        )
        return [line for line in (out or "").splitlines() if line.strip()]

    _fix_tcl_tk_env()
    import tkinter as tk
    from tkinter import filedialog
    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    paths = filedialog.askopenfilenames(
        title="Choose frames to stack",
        filetypes=[
            ("Photos", "*.arw *.cr2 *.cr3 *.nef *.dng *.raf *.orf *.rw2 *.jpg *.jpeg *.png *.tif *.tiff"),
            ("All files", "*.*"),
        ],
    )
    root.destroy()
    return list(paths or [])


def open_native_folder_dialog() -> str | None:
    """Native OS folder picker with runtime backend selection."""
    if IS_MACOS:
        return _run_osascript('POSIX path of (choose folder with prompt "Choose a folder")')

    _fix_tcl_tk_env()
    import tkinter as tk
    from tkinter import filedialog
    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    path = filedialog.askdirectory(title="Choose a folder")
    root.destroy()
    return path or None


def open_native_save_dialog(default_ext: str, initial_filename: str) -> str | None:
    """Native OS save-file picker with identical export semantics on every OS."""
    if IS_MACOS:
        safe_name = _escape_applescript_string(initial_filename)
        path = _run_osascript(
            f'POSIX path of (choose file name with prompt "Export photo as" default name "{safe_name}")'
        )
        return _normalize_save_path(path, default_ext)

    _fix_tcl_tk_env()
    import tkinter as tk
    from tkinter import filedialog
    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    path = filedialog.asksaveasfilename(
        title="Export photo as",
        defaultextension=default_ext,
        initialfile=initial_filename,
        filetypes=[
            ("JPEG", "*.jpg *.jpeg"),
            ("PNG", "*.png"),
            ("TIFF", "*.tif *.tiff"),
            ("All files", "*.*"),
        ],
    )
    root.destroy()
    return _normalize_save_path(path, default_ext)


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass  # keep console quiet; comment out to debug

    def _send_json(self, payload: dict, status: int = 200):
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_json(self) -> dict:
        length = int(self.headers.get("Content-Length", 0))
        if length == 0:
            return {}
        return json.loads(self.rfile.read(length))

    def _serve_frontend(self):
        path = os.path.join(FRONTEND_DIR, "index.html")
        with open(path, "rb") as f:
            body = f.read()
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        # This file changes frequently during development; without an explicit
        # directive, browsers may serve a stale cached copy on reload and the
        # UI silently stops matching the actual code - always fetch fresh.
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _serve_static(self, url_path: str) -> bool:
        """Serve a file under FRONTEND_DIR for the frontend's ES module/CSS
        requests (main.js, core/api.js, styles/base.css, etc.) - the frontend
        used to be one file with no other assets to serve, so this didn't
        exist before. Returns False (caller should 404) if the path doesn't
        resolve to a real file inside FRONTEND_DIR, including on any path
        traversal attempt."""
        rel = urlsplit(url_path).path.lstrip("/")
        frontend_real = os.path.realpath(FRONTEND_DIR)
        abs_path = os.path.realpath(os.path.join(FRONTEND_DIR, rel))
        try:
            if os.path.commonpath([abs_path, frontend_real]) != frontend_real:
                return False
        except ValueError:
            return False  # e.g. different drive on Windows - definitely not inside
        if not os.path.isfile(abs_path):
            return False

        ext = os.path.splitext(abs_path)[1]
        # mimetypes' .js mapping is platform-dependent on some systems -
        # hardcode the two types that matter for ES modules/CSS to load at all.
        content_type = EXPLICIT_CONTENT_TYPES.get(ext) or mimetypes.guess_type(abs_path)[0] or "application/octet-stream"
        with open(abs_path, "rb") as f:
            body = f.read()
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        # Same reasoning as _serve_frontend's no-store, but matters more here:
        # with N files, a stale cached copy of just one module silently
        # mismatches the others instead of an all-or-nothing staleness.
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)
        return True

    def do_GET(self):
        try:
            if self.path == "/" or self.path == "/index.html":
                self._serve_frontend()
            elif self.path.startswith("/api/library/preview?"):
                query = parse_qs(urlsplit(self.path).query)
                body = session.get_library_preview(query["rel"][0], full=query.get("size") == ["full"])
                self.send_response(200)
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "private, max-age=600")
                self.end_headers()
                self.wfile.write(body)
            elif self.path == "/api/ops":
                self._send_json(session.state_response())
            elif self.path == "/api/app_state":
                self._send_json(app_state.load_app_state())
            elif self.path == "/api/settings":
                self._send_json({"data_root": app_state.get_data_root()})
            elif self.path == "/api/metadata":
                self._send_json(session.get_metadata_context())
            elif self.path == "/api/preview/original":
                self._send_json({"preview_b64": session.get_original_preview_b64()})
            elif self.path == "/api/recent_photos":
                self._send_json({"photos": session.recent_photos()})
            elif self.path == "/api/export/presets":
                self._send_json({"presets": export_presets.list_presets()})
            elif self.path == "/api/presets":
                self._send_json({"presets": presets.list_presets(), "has_clipboard": session.has_settings_clipboard()})
            elif self.path == "/api/color_bands":
                self._send_json(session.get_color_bands())
            elif self.path == "/api/skin_regions":
                self._send_json(session.get_skin_regions())
            elif self.path == "/api/export/dimensions":
                self._send_json(session.get_export_dimensions())
            elif self._serve_static(self.path):
                pass
            else:
                self._send_json({"error": "not found"}, 404)
        except Exception as e:
            traceback.print_exc()
            self._send_json({"error": str(e)}, 500)

    def do_POST(self):
        try:
            body = self._read_json()

            if self.path == "/api/browse":
                path = open_native_file_dialog()
                self._send_json({"path": path})

            elif self.path == "/api/load":
                result = session.load(body["path"])
                self._send_json(result)

            elif self.path == "/api/remove/apply":
                self._send_json(session.remove_object(
                    body["strokes"], body.get("keep"), body.get("method", "smooth"),
                    body.get("source"), body.get("shot")))

            elif self.path == "/api/remove/retry":
                self._send_json(session.retry_removal(body["id"]))

            elif self.path == "/api/remove/ai/status":
                self._send_json(ai_fill.status())

            elif self.path == "/api/remove/ai/download":
                self._send_json(ai_fill.start_download())

            elif self.path == "/api/remove/delete":
                self._send_json(session.delete_removal(body["id"]))

            elif self.path == "/api/remove/overlay":
                self._send_json(session.get_removal_overlay())

            elif self.path == "/api/spot/toggle":
                self._send_json(session.toggle_spot(body["x"], body["y"], body["size"]))

            elif self.path == "/api/spot/clear":
                self._send_json(session.clear_spots())

            elif self.path == "/api/spot/overlay":
                self._send_json({"png_b64": session.get_spot_overlay_b64()})

            elif self.path == "/api/adjust":
                result = session.upsert_singleton_op(body["type"], body["params"])
                self._send_json(result)

            elif self.path == "/api/op/add":
                result = session.add_op(body["type"], body["params"], body.get("source_command"))
                self._send_json(result)

            elif self.path == "/api/op/remove":
                result = session.remove_op(body["id"])
                self._send_json(result)

            elif self.path == "/api/op/update":
                result = session.update_op_params(body["id"], body["params"])
                self._send_json(result)

            elif self.path == "/api/mask/color_bands":
                result = session.get_mask_color_bands(body["id"])
                self._send_json(result)

            elif self.path == "/api/mask/overlay":
                self._send_json({"png_b64": session.get_mask_overlay_b64(body["id"])})

            elif self.path == "/api/op/toggle":
                result = session.toggle_op(body["id"], body["enabled"])
                self._send_json(result)

            elif self.path == "/api/undo":
                result = session.undo()
                self._send_json(result)

            elif self.path == "/api/redo":
                result = session.redo()
                self._send_json(result)

            elif self.path == "/api/history/jump":
                result = session.jump_to_history(body["index"])
                self._send_json(result)

            elif self.path == "/api/history/remove":
                result = session.remove_history_entry(body["index"])
                self._send_json(result)

            elif self.path == "/api/settings/copy":
                self._send_json(session.copy_settings(bool(body.get("include_geometry", False))))

            elif self.path == "/api/settings/paste":
                self._send_json(session.paste_settings())

            elif self.path == "/api/export/presets/save":
                saved = export_presets.save_preset(body["name"], body["settings"])
                self._send_json({"saved": saved, "presets": export_presets.list_presets()})

            elif self.path == "/api/export/presets/delete":
                export_presets.delete_preset(body["name"])
                self._send_json({"presets": export_presets.list_presets()})

            elif self.path == "/api/presets/save":
                self._send_json(session.save_preset(body["name"], bool(body.get("include_geometry", False))))

            elif self.path == "/api/presets/apply":
                self._send_json(session.apply_preset(body["name"]))

            elif self.path == "/api/presets/delete":
                presets.delete_preset(body["name"])
                self._send_json({"presets": presets.list_presets()})

            elif self.path == "/api/ai_command":
                result = ai_command.parse_command(body["command"])
                if result["status"] == "ok":
                    proposal = session.propose_ai_ops(result["ops"], body["command"])
                    self._send_json({"status": "proposed", "message": result["message"], **proposal})
                else:
                    self._send_json({"status": result["status"], "message": result["message"]})

            elif self.path == "/api/ai_command/confirm":
                self._send_json(session.confirm_ai_ops())

            elif self.path == "/api/ai_command/reject":
                session.reject_ai_ops()
                self._send_json({"status": "ok"})

            elif self.path == "/api/export/start":
                target_size = tuple(body["target_size"]) if body.get("target_size") else None
                result = session.export_start(
                    body["path"],
                    bit_depth=body.get("bit_depth", 8),
                    target_size=target_size,
                    target_mode=body.get("target_mode", "fit"),
                    metadata_overrides=body.get("metadata_overrides"),
                    quality=body.get("quality", 95),
                    sharpen=body.get("sharpen", "off"),
                    camera_details=body.get("camera_details", True) is not False,
                    keep_location=body.get("keep_location") is True,
                    dpi=body.get("dpi"),
                    watermark=body.get("watermark"),
                    max_kb=body.get("max_kb"),
                )
                self._send_json(result)

            elif self.path == "/api/export/progress":
                self._send_json({"job": session.export_progress()})

            elif self.path == "/api/browse_save":
                path = open_native_save_dialog(body["default_ext"], body["initial_filename"])
                self._send_json({"path": path})

            elif self.path == "/api/stack/browse":
                self._send_json({"paths": open_native_files_dialog()})

            elif self.path == "/api/stack/start":
                self._send_json(stacking.start(
                    body["paths"], body["out_path"],
                    align=bool(body.get("align", True)), half_size=bool(body.get("half_size", False)),
                    mode=body.get("mode", "focus"), projection=body.get("projection", "spherical"),
                    crop=bool(body.get("crop", True)),
                ))

            elif self.path == "/api/stack/progress":
                self._send_json({"job": stacking.progress()})

            elif self.path == "/api/browse_folder":
                self._send_json({"path": open_native_folder_dialog()})

            elif self.path == "/api/library/load":
                result = session.set_library_root(body["path"])
                self._send_json(result)

            elif self.path == "/api/library/recent/remove":
                self._send_json({"recent_libraries": app_state.remove_recent_library(body["path"])})

            elif self.path == "/api/library/thumbnail":
                thumb = session.get_thumbnail(body["rel_path"])
                self._send_json({"thumb_b64": thumb})

            elif self.path == "/api/library/cull":
                self._send_json({"cull": session.set_cull(body["rel_path"], body["changes"])})

            elif self.path == "/api/library/open":
                result = session.open_from_library(body["rel_path"])
                self._send_json(result)

            elif self.path == "/api/library/export/start":
                result = session.export_library_start(body["out_root"], body.get("rel_paths"))
                self._send_json(result)

            elif self.path == "/api/library/export/progress":
                self._send_json({"job": session.export_library_progress()})

            elif self.path == "/api/settings/data_root":
                app_state.set_data_root(body["path"])
                session.reset()
                self._send_json({"data_root": app_state.get_data_root()})

            elif self.path == "/api/tether/status":
                self._send_json(session.tether_status())

            elif self.path == "/api/tether/set_property":
                session.tether_set_property(body["name"], body["value"])
                self._send_json({"ok": True})

            elif self.path == "/api/tether/set_destination":
                result = session.tether_set_destination(body["path"])
                self._send_json(result)

            elif self.path == "/api/tether/capture":
                result = session.tether_capture()
                self._send_json(result)

            elif self.path == "/api/tether/check_new_capture":
                self._send_json({"capture": session.tether_check_new_capture()})

            elif self.path == "/api/metadata/update":
                result = session.update_metadata(body["overrides"])
                self._send_json(result)

            elif self.path == "/api/color_bands/adjust":
                result = session.adjust_color_band(
                    body["hue_deg"], body["band_name"],
                    body["saturation_delta"], body["luminance_delta"],
                )
                self._send_json(result)

            elif self.path == "/api/skin_regions/adjust":
                result = session.adjust_skin_region(body["region_id"], body.get("params", {}))
                self._send_json(result)

            else:
                self._send_json({"error": "not found"}, 404)

        except Exception as e:
            traceback.print_exc()
            self._send_json({"error": str(e)}, 500)


def _exit_now() -> None:
    """End the process once the server has stopped.

    A normal exit on Windows can hang while unloading the native libraries used
    for RAW decoding and file dialogs, so Ctrl+C never returns the prompt. All
    saves happen inside requests, so there is nothing left to flush but output.
    """
    sys.stdout.flush()
    sys.stderr.flush()
    if os.name == "nt":
        import ctypes
        kernel32 = ctypes.windll.kernel32
        kernel32.GetCurrentProcess.restype = ctypes.c_void_p
        kernel32.TerminateProcess.argtypes = [ctypes.c_void_p, ctypes.c_uint]
        kernel32.TerminateProcess(kernel32.GetCurrentProcess(), 0)


def main():
    server = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    url = f"http://127.0.0.1:{PORT}"
    print(f"Photo editor running at {url}")
    try:
        import webbrowser
        webbrowser.open(url)
    except Exception:
        pass
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down.")
        server.server_close()
        _exit_now()


if __name__ == "__main__":
    main()
