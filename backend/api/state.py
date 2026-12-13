# Copyright (C) 2026 Suman Ghosh
# SPDX-License-Identifier: GPL-3.0-only

"""
Single-image editing session, held in memory. This is a personal local tool,
not a multi-user server, so a module-level singleton is the right amount of
complexity - no database, no auth, no sessions-per-user.
"""
from __future__ import annotations
import base64
import copy
import sys
import os
import threading
import time
from dataclasses import asdict

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

import cv2
import numpy as np

from backend.engine.decoder import load_image, is_raw, resize_to_fit, resize_to_fill, save_image, sharpen_output
from backend.engine.edit_stack import EditStack, EditOp, render_order
from backend.engine import removal
from backend.engine.retouch import spot_removal
from backend.engine import library, catalog, tether
from backend.api import app_state, recent, presets
from backend.engine.watermark import apply_watermark

PREVIEW_MAX_DIM = 1400
SKIN_TONE_DEFAULTS = {
    "warmth": 0.0,
    "tint": 0.0,
    "brightness": 0.0,
    "saturation_delta": 0.0,
    "strength": 70.0,
}

# These "global slider" op types are singletons in the stack: moving a slider
# updates the existing op rather than appending a new one each drag event -
# 7 types today, producing 15 sliders total (transform alone accounts for 7:
# vertical/horizontal/rotate_deg/aspect/scale/x_offset/y_offset).
# Any of these types can ALSO arrive as an AI-command-produced op (same type,
# but with source_command set) - those are NOT singletons, each is its own
# reviewable, removable history entry, coexisting alongside the slider-driven
# one. See _is_singleton_op below for how the two are told apart.
SINGLETON_OP_TYPES = {
    "exposure", "white_balance", "contrast", "saturation",
    "shadows_highlights", "sharpen", "focus_sharpen", "denoise", "transform", "crop", "tone_curve", "clarity",
    "dehaze", "spot_removal", "lens_correction", "object_removal",
}


def _is_singleton_op(op: EditOp) -> bool:
    """An op is slider-owned (mutate-in-place) only if its type is singleton,
    it has no mask, AND it wasn't produced by an AI command - source_command
    is what distinguishes an AI-proposed exposure change from the regular
    Exposure slider's op, even though they share the same type."""
    return op.type in SINGLETON_OP_TYPES and op.mask_ref is None and op.source_command is None


# ---- edit history labeling ----
# Friendly display names for history entries. Multi-param op types also get
# a FIELD_LABELS entry so a history label can name the specific control that
# changed (e.g. "Transform: Rotate") rather than just the op type - single
# param ops are deliberately left out of FIELD_LABELS, since "Exposure:
# Exposure" would be redundant with the op's own display name.
OP_DISPLAY_NAMES = {
    "exposure": "Exposure",
    "white_balance": "White Balance",
    "contrast": "Contrast",
    "saturation": "Saturation",
    "shadows_highlights": "Shadows & Highlights",
    "sharpen": "Sharpen",
    "focus_sharpen": "Focus Sharpen",
    "denoise": "Noise Reduction",
    "tone_curve": "Tone Curve",
    "clarity": "Clarity",
    "dehaze": "Dehaze",
    "spot_removal": "Spot Removal",
    "object_removal": "Remove Object",
    "lens_correction": "Lens Correction",
    "transform": "Transform",
    "crop": "Crop",
    "local_adjust": "Mask: Lasso",
    "linear_gradient_adjust": "Mask: Gradient",
    "radial_adjust": "Mask: Radial",
    "range_adjust": "Mask: Range",
    "skin_tone_adjust": "Skin & Lips",
    "hue_target_adjust": "Color Mixer",
    "recolor_masked": "Recolor",
}
FIELD_LABELS = {
    "denoise": {"luminance": "Luminance", "color": "Color"},
    "lens_correction": {"distortion": "Distortion", "vignetting": "Vignetting",
                        "red_cyan": "Red/Cyan", "blue_yellow": "Blue/Yellow"},
    "tone_curve": {"rgb": "RGB", "red": "Red", "green": "Green", "blue": "Blue"},
    "white_balance": {"temp_shift": "Temp", "tint_shift": "Tint"},
    "shadows_highlights": {"shadow_lift": "Shadows", "highlight_recovery": "Highlights"},
    "transform": {
        "vertical": "Vertical", "horizontal": "Horizontal", "rotate_deg": "Rotate",
        "aspect": "Aspect", "scale": "Scale", "x_offset": "X Offset", "y_offset": "Y Offset",
    },
    "crop": {"left": "Crop Left", "right": "Crop Right", "top": "Crop Top", "bottom": "Crop Bottom"},
}
# Every mask shape (Lasso, Linear Gradient, and later Radial/Brush) exposes
# the exact same tone/color controls, so they all share one FIELD_LABELS
# entry rather than repeating this dict per shape.
_MASK_TONE_FIELD_LABELS = {
    "exposure_stops": "Exposure", "contrast_amount": "Contrast", "shadow_lift": "Shadows",
    "highlight_recovery": "Highlights", "temp_shift": "Temp", "tint_shift": "Tint",
    "saturation_amount": "Saturation", "sharpen_amount": "Sharpen", "brightness": "Recover Shadows",
    "color_bands": "Color Mixer",
}
FIELD_LABELS["local_adjust"] = _MASK_TONE_FIELD_LABELS
FIELD_LABELS["linear_gradient_adjust"] = _MASK_TONE_FIELD_LABELS
# Radial's Invert toggle isn't a tone field, so it's merged in separately
# rather than added to the shared dict every other shape also uses.
FIELD_LABELS["radial_adjust"] = {**_MASK_TONE_FIELD_LABELS, "invert": "Invert"}
FIELD_LABELS["range_adjust"] = {
    **_MASK_TONE_FIELD_LABELS, "invert": "Invert", "lum_min": "From", "lum_max": "To",
    "softness": "Softness", "hue_deg": "Hue", "hue_width": "Hue Width",
}
MAX_HISTORY_ENTRIES = 200


def _job_with_eta(job: dict) -> dict:
    """Adds an estimated remaining time (seconds) to a running progress job -
    strips the internal-only bookkeeping keys (never meaningful outside this
    process) regardless.

    Deliberately NOT "elapsed_since_start * (1-fraction)/fraction": that
    formula extrapolates from the AVERAGE rate since the job began, which
    grows without bound for as long as `done` sits unchanged on one
    long-running step (e.g. a single-photo export's Rendering stage can be
    the bulk of the total time, with only two checkpoints either side of
    it) - wall-clock time keeps advancing while the fraction stays fixed, so
    the "remaining time" figure visibly climbs even though nothing is wrong.
    Only jobs tracking a per-item exponential moving average (see
    export_library_start's progress_cb - many small, similarly-sized steps)
    get a real estimate; anything else (too few/too uneven steps to average
    meaningfully) gets remaining_s=None rather than a misleading number."""
    result = dict(job)
    result.pop("started_at", None)
    result.pop("_last_update_at", None)
    avg_item_s = result.pop("_avg_item_s", None)
    if result["status"] == "running" and avg_item_s is not None:
        result["remaining_s"] = round(avg_item_s * (result["total"] - result["done"]), 1)
    else:
        result["remaining_s"] = None
    return result


def _changed_field_label(old_params: dict, new_params: dict, field_map: dict, base_label: str) -> str:
    """Diffs old vs new params (restricted to field_map's keys) and names the
    single field that changed, e.g. "Transform: Rotate" - falls back to the
    bare base_label when zero or more than one field changed in this commit
    (the frontend's shared per-item debounce can bundle several)."""
    changed = [key for key in field_map if old_params.get(key) != new_params.get(key)]
    if len(changed) == 1:
        return f"{base_label}: {field_map[changed[0]]}"
    return base_label


class Session:
    def __init__(self):
        self.stack: EditStack | None = None
        # Interactive/preview-resolution decode (half_size for RAW - see decoder.load_image).
        # Never used for export; export always re-decodes fresh at full quality.
        self._decoded_full: np.ndarray | None = None
        self.library_root: str | None = None
        self._library_listing: list[str] = []
        self._catalog: dict | None = None
        self._current_rel_path: str | None = None  # set only for library-opened photos
        self._pending_ai_ops: list[EditOp] | None = None
        self._skin_regions: list[dict] | None = None
        self._skin_masks: dict[str, np.ndarray] = {}
        self._history: list[dict] = []
        self._history_index: int = -1
        self.tether_destination_folder: str | None = None
        self._tether_captures: list[dict] = []  # session-only, newest last
        self._tether_last_seen_captured: str | None = None
        self._tether_capture_in_progress: bool = False
        # digiCamControl's own lastcaptured report for a RAW+JPEG shot names
        # the JPEG half - the RAW sibling isn't necessarily on disk yet
        # (observed live: anywhere from under a minute to over ten minutes
        # later). Rather than ever showing the JPEG as a placeholder strip
        # entry, a not-yet-arrived shot's original reported filename is held
        # here until its RAW sibling actually exists - only then does it
        # become a real, single strip entry, named for the RAW file.
        self._tether_pending_raw_filenames: list[str] = []
        # A full-resolution RAW decode+save per photo can take seconds, so a
        # library export runs on a background thread; this is the pollable
        # progress state for it (see export_library_start/_progress below).
        self._library_export_job: dict | None = None
        self._last_render: tuple[str, np.ndarray] | None = None  # for the recent-photos thumbnail
        self._export_job: dict | None = None  # same idea, single-photo export (see export_start below)
        self._lock = threading.Lock()

    def reset(self) -> None:
        """Full clean slate - used when the data root is relocated mid-session,
        so a stale in-memory catalog never gets written under the new root."""
        self.stack = None
        self._decoded_full = None
        self.library_root = None
        self._library_listing = []
        self._catalog = None
        self._current_rel_path = None
        self._pending_ai_ops = None
        self._skin_regions = None
        self._skin_masks = {}
        self.tether_destination_folder = None
        self._tether_captures = []
        self._tether_last_seen_captured = None
        self._tether_capture_in_progress = False
        self._tether_pending_raw_filenames = []
        self._library_export_job = None
        self._export_job = None
        self._last_render = None
        self._reset_history()

    def _invalidate_skin_regions(self) -> None:
        self._skin_regions = None
        self._skin_masks = {}

    def _reset_history(self, seed_label: str = "Opened Photo") -> None:
        """Restores the timeline persisted alongside self.stack's ops (see
        _persist_stack), or if none exists (a sidecar/catalog entry written
        before history persistence existed, or a genuinely new photo), seeds
        a fresh baseline snapshot so undo always has a floor to land on.
        MUST be called from every place a new photo becomes the live
        self.stack (load(), open_from_library(), and reset() itself) - a
        photo switch that leaves the previous photo's history live would let
        undo restore the WRONG photo's ops onto the new stack and silently
        persist them."""
        if self.stack is not None and self.stack.history:
            self._history = self.stack.history
            self._history_index = min(max(self.stack.history_index, 0), len(self._history) - 1)
            return
        self._history = []
        self._history_index = -1
        if self.stack is not None:
            self._history.append({
                "label": seed_label,
                "timestamp": time.time(),
                "ops": [asdict(o) for o in self.stack.ops],
            })
            self._history_index = 0

    def load(self, path: str) -> dict:
        # If a library is loaded and this path falls inside it, its edits
        # (including AI-command history) live in the catalog, not a sidecar -
        # this matters most on app restart, where the frontend restores the
        # library first, then reopens the last photo via this method. Using
        # the sidecar path unconditionally here would silently show a
        # library-opened photo as if it had no edits at all.
        if self.library_root is not None:
            try:
                rel_path = os.path.relpath(os.path.normpath(path), os.path.normpath(self.library_root))
            except ValueError:
                rel_path = ".."  # different drive on Windows - definitely not inside
            if not rel_path.startswith("..") and not os.path.isabs(rel_path):
                return self.open_from_library(rel_path)

        self._remember_thumbnail()  # of the photo being left
        self._decoded_full = load_image(path, half_size=True)
        self.stack = EditStack.load(path)  # picks up existing sidecar if present
        self._current_rel_path = None  # ad-hoc browse never writes into a stale catalog
        self._pending_ai_ops = None  # switching photos discards any unresolved proposal
        self._invalidate_skin_regions()
        self._reset_history()
        app_state.save_app_state(last_image=path)
        recent.remember(path)
        return self.state_response()

    # ---- library ----
    def set_library_root(self, path: str) -> dict:
        if not os.path.isdir(path):
            raise ValueError(f"Not a folder: {path}")
        path = os.path.normpath(path)
        self.library_root = path
        self._library_listing = library.scan_folder(path)
        app_state.add_recent_library(path)

        data_root = app_state.get_data_root()
        self._catalog = catalog.load_catalog(data_root, path)
        migrated = False
        for rel_path in self._library_listing:
            abs_path = os.path.join(path, rel_path)
            if catalog.migrate_sidecar_if_present(abs_path, rel_path, self._catalog):
                migrated = True
        if migrated:
            catalog.save_catalog(data_root, path, self._catalog)

        return self.library_state_response()

    def library_state_response(self) -> dict:
        return {
            "library_root": self.library_root,
            "images": self._library_listing,
            "cull": {rel: catalog.get_cull(self._catalog, rel)
                     for rel in self._library_listing
                     if isinstance(self._catalog.get(rel), dict) and "cull" in self._catalog[rel]},
            "recent_libraries": app_state.load_app_state().get("recent_libraries", []),
        }

    def get_thumbnail(self, rel_path: str) -> str:
        if self.library_root is None:
            raise RuntimeError("No library folder loaded")
        return library.get_cached_thumbnail_b64(self.library_root, rel_path)

    def _require_listed(self, rel_paths: list[str]) -> None:
        """Only files found by the folder scan may be read or marked."""
        if self.library_root is None or self._catalog is None:
            raise RuntimeError("No library folder loaded")
        listed = set(self._library_listing)
        unknown = [r for r in rel_paths if r not in listed]
        if unknown:
            raise ValueError(f"Not in this library: {unknown[0]}")

    def get_library_preview(self, rel_path: str, full: bool = False) -> bytes:
        self._require_listed([rel_path])
        return library.preview_bytes(os.path.join(self.library_root, rel_path), None if full else 2000)

    def set_cull(self, rel_path: str, changes: dict) -> dict:
        """changes may hold "rating" (0-5) and/or "flag" ("pick", "reject", None)."""
        self._require_listed([rel_path])
        with self._lock:
            mark = catalog.get_cull(self._catalog, rel_path)
            if "rating" in changes:
                rating = changes["rating"]
                if not isinstance(rating, int) or not 0 <= rating <= 5:
                    raise ValueError("Rating must be 0 to 5")
                mark["rating"] = rating
            if "flag" in changes:
                if changes["flag"] not in ("pick", "reject", None):
                    raise ValueError("Flag must be pick, reject or empty")
                mark["flag"] = changes["flag"]
            catalog.set_cull(self._catalog, rel_path, mark["rating"], mark["flag"])
            catalog.save_catalog(app_state.get_data_root(), self.library_root, self._catalog)
        return mark

    def open_from_library(self, rel_path: str) -> dict:
        if self.library_root is None or self._catalog is None:
            raise RuntimeError("No library folder loaded")
        abs_path = os.path.join(self.library_root, rel_path)
        self._remember_thumbnail()
        self._decoded_full = load_image(abs_path, half_size=True)
        stack = EditStack(abs_path)
        stack.ops = [EditOp(**o) for o in catalog.get_ops(self._catalog, rel_path)]
        stack.metadata_overrides = catalog.get_metadata(self._catalog, rel_path)
        stack.history = catalog.get_history(self._catalog, rel_path)
        stack.history_index = catalog.get_history_index(self._catalog, rel_path)
        self.stack = stack
        self._current_rel_path = rel_path
        self._pending_ai_ops = None  # switching photos discards any unresolved proposal
        self._invalidate_skin_regions()
        self._reset_history()
        app_state.save_app_state(last_image=abs_path)
        recent.remember(abs_path, self.library_root, rel_path)
        return self.state_response()

    def export_library_start(self, out_root: str, only: list[str] | None = None) -> dict:
        """Kicks off a library export on a background thread and returns
        immediately - a full-resolution RAW decode+save per photo can take
        seconds, so blocking the request until every photo finishes (the old
        behavior) left the UI with no way to show real progress. Poll
        export_library_progress() for status."""
        if self.library_root is None:
            raise RuntimeError("No library folder loaded")
        if self._library_export_job is not None and self._library_export_job["status"] == "running":
            raise RuntimeError("A library export is already in progress")

        if only is None:
            rel_paths = library.scan_folder(self.library_root)
        else:
            self._require_listed(only)
            rel_paths = list(only)
        self._library_export_job = {
            "status": "running", "total": len(rel_paths), "done": 0, "current": None,
            "exported": [], "failed": [], "started_at": time.monotonic(),
        }
        library_root, out_dir, catalog_snapshot = self.library_root, out_root, self._catalog

        def progress_cb(done, total, rel_path):
            with self._lock:
                job = self._library_export_job
                now = time.monotonic()
                # Exponential moving average of per-photo duration, not a
                # cumulative since-the-start average - so one unusually slow
                # RAW doesn't drag the ETA around for the rest of the export,
                # and the estimate tracks recent (not historical) speed.
                prev_update_at = job.get("_last_update_at", job["started_at"])
                item_s = max(now - prev_update_at, 0.01)
                prev_avg = job.get("_avg_item_s")
                avg_item_s = item_s if prev_avg is None else (0.3 * item_s + 0.7 * prev_avg)
                job.update(done=done, current=rel_path, _last_update_at=now, _avg_item_s=avg_item_s)

        def run():
            try:
                result = library.export_library(library_root, out_dir, catalog=catalog_snapshot,
                                                  progress_cb=progress_cb, rel_paths=rel_paths)
                with self._lock:
                    self._library_export_job.update(status="done", current=None, **result)
            except Exception as e:
                with self._lock:
                    self._library_export_job.update(status="error", message=str(e))

        threading.Thread(target=run, daemon=True).start()
        return {"status": "started", "total": len(rel_paths)}

    def export_library_progress(self) -> dict | None:
        with self._lock:
            if self._library_export_job is None:
                return None
            return _job_with_eta(self._library_export_job)

    # ---- tether (Lightroom-style live capture via digiCamControl) ----
    def tether_status(self) -> dict:
        return tether.get_status()

    def tether_set_property(self, name: str, value: str) -> None:
        tether.set_property(name, value)

    def tether_set_destination(self, path: str) -> dict:
        # Purely local - has to work even before digiCamControl/the camera is
        # connected. The actual folder is pushed to digiCamControl at
        # capture time instead (see tether.capture).
        if not os.path.isdir(path):
            raise ValueError(f"Not a folder: {path}")
        self.tether_destination_folder = os.path.normpath(path)
        # Best-effort baseline so the passive shutter-watch poll (see
        # tether_check_new_capture) doesn't mistake whatever digiCamControl's
        # pre-existing lastcaptured value is (possibly from a previous
        # session entirely) for a brand-new capture on its very first check.
        try:
            result = tether.get_last_captured()
            if result["status"] == "ok":
                self._tether_last_seen_captured = result["filename"]
        except Exception:
            pass
        return {"tether_destination_folder": self.tether_destination_folder}

    def _add_capture_entry(self, filename: str) -> dict:
        """Appends a real strip entry - only ever called with a filename
        that's confirmed to exist on disk right now (either already a RAW
        file, or a RAW sibling _check_pending_raw_arrivals just found).

        A single shot's RAW file can end up resolved via two independent
        routes - digiCamControl's own lastcaptured eventually naming it
        directly, AND the pending-queue check finding it as the sibling of
        the earlier JPEG report - so this guards on exact filename identity
        (never inference/guessing) before adding: if that RAW file is
        already a strip entry, return the existing one instead of a
        duplicate. Also drops any pending entry for the same base name,
        since a camera guarantees a RAW+JPEG pair always shares one -
        without this, a JPEG report that arrives after its RAW was already
        added via the other route would sit in the pending queue forever."""
        base = os.path.splitext(filename)[0].lower()
        self._tether_pending_raw_filenames = [
            f for f in self._tether_pending_raw_filenames if os.path.splitext(f)[0].lower() != base
        ]

        existing = next((c for c in self._tether_captures if c["filename"].lower() == filename.lower()), None)
        if existing is not None:
            return existing

        abs_path = os.path.join(self.tether_destination_folder, filename)
        # A 25-30MB CR2 can pass the exists() check while still mid-transfer -
        # a single immediate thumbnail attempt can hit a truncated file and
        # fail, permanently showing no preview even though the file finishes
        # writing a moment later. Retry briefly instead of giving up at once.
        thumb_b64 = None
        deadline = time.monotonic() + 3.0
        while True:
            try:
                thumb_b64 = library.get_cached_thumbnail_b64(self.tether_destination_folder, filename, max_dim=1600)
                break
            except Exception:
                if time.monotonic() >= deadline:
                    break  # thumbnailing is a nicety - a capture that still can't be previewed is still real
                time.sleep(0.3)
        capture = {
            "filename": filename, "abs_path": abs_path,
            "thumb_b64": thumb_b64, "timestamp": time.time(),
        }
        self._tether_captures.append(capture)
        return capture

    def _process_new_capture(self, raw_filename: str) -> dict | None:
        """Shared by an active vibePic-triggered capture and the passive
        shutter-watch poll - both end up here once they've claimed a
        newly-seen lastcaptured filename. Returns a strip entry immediately
        only if the RAW file is already on disk (either raw_filename IS one,
        or its sibling already exists) - otherwise this shot is held as
        pending and None is returned. Never creates a strip entry from a
        JPEG: _check_pending_raw_arrivals (polled continuously) is what
        actually surfaces the entry, once, directly under the RAW's own
        name, whenever that file actually lands - observed live to take
        anywhere from under a minute to over ten minutes for a RAW+JPEG
        shot, so there's no useful fixed wait to pick here."""
        resolved = library.prefer_raw_sibling(self.tether_destination_folder, raw_filename, wait_s=0)
        if resolved != raw_filename:
            return self._add_capture_entry(resolved)
        if os.path.splitext(raw_filename)[1].lower() in library.RAW_EXTENSIONS:
            return self._add_capture_entry(raw_filename)
        if raw_filename not in self._tether_pending_raw_filenames:
            self._tether_pending_raw_filenames.append(raw_filename)
        return None

    def _check_pending_raw_arrivals(self) -> dict | None:
        """Called on every poll tick regardless of whether lastcaptured
        itself changed - re-checks each pending shot's own original
        filename for its RAW sibling (never inferring "the same shot" from
        anything else, like which entry happens to be most recent), and
        surfaces it the moment that RAW file actually exists. Cheap (an
        instant exists() check per pending item), so safe to call this
        often."""
        for raw_filename in list(self._tether_pending_raw_filenames):
            resolved = library.prefer_raw_sibling(self.tether_destination_folder, raw_filename, wait_s=0)
            if resolved != raw_filename:
                self._tether_pending_raw_filenames.remove(raw_filename)
                return self._add_capture_entry(resolved)
        return None

    def tether_capture(self) -> dict:
        if self.tether_destination_folder is None:
            raise RuntimeError("No tether destination folder set")
        self._tether_capture_in_progress = True
        try:
            result = tether.capture(self.tether_destination_folder)
            if result["status"] != "ok":
                return result
            # capture may be None here - the shutter fired and the shot is
            # saved, but its RAW sibling isn't on disk yet (already tracked
            # as pending by now). The passive poll below (which keeps
            # running on its own timer regardless of this request) is what
            # surfaces it in the strip once it's ready.
            capture = self._process_new_capture(result["filename"])
            # Claim whatever we actually ended up with: the RESOLVED RAW
            # filename if it was already on disk, or digiCamControl's own
            # raw report if it's still pending. Without this, an immediate
            # re-report of the exact same value (e.g. lastcaptured settling
            # on the RAW's own name right after we already resolved and
            # added it) would look like a brand-new capture to the passive
            # poll and add a second entry for the same shot.
            self._tether_last_seen_captured = capture["filename"] if capture is not None else result["filename"]
            return {"status": "ok", "capture": capture}
        finally:
            self._tether_capture_in_progress = False

    def tether_check_new_capture(self) -> dict | None:
        """Passively notices a capture vibePic didn't itself trigger (e.g.
        the camera's own physical shutter button) - polled from the
        frontend's existing status-poll cycle. Skips entirely while an
        active tether_capture() is in flight, since that path already
        claims and processes its own result; that's what stops the two
        paths from racing each other over the same new filename."""
        if self.tether_destination_folder is None or self._tether_capture_in_progress:
            return None
        result = tether.get_last_captured()
        if result["status"] == "ok" and result["filename"]:
            with self._lock:
                if self._tether_last_seen_captured is None:
                    self._tether_last_seen_captured = result["filename"]  # first check just baselines
                    is_new = False
                else:
                    # Compared case-insensitively - Windows filesystems are,
                    # and digiCamControl's own reported casing for the same
                    # file isn't guaranteed consistent between two reads.
                    is_new = result["filename"].lower() != self._tether_last_seen_captured.lower()
                    if is_new:
                        self._tether_last_seen_captured = result["filename"]
            if is_new:
                capture = self._process_new_capture(result["filename"])
                if capture is not None:
                    return capture
        return self._check_pending_raw_arrivals()

    def _require_loaded(self):
        if self.stack is None or self._decoded_full is None:
            raise RuntimeError("No image loaded yet")

    def _persist_stack(self) -> None:
        # Sync the in-memory timeline onto the stack object so it round-trips
        # through EditStack.save()/catalog.set_history() alongside ops and
        # metadata - callers that mutate self._history (_commit_history,
        # _restore_history_index, remove_history_entry) MUST do so before
        # calling this, or the persisted copy will lag by one change.
        self.stack.history = self._history
        self.stack.history_index = self._history_index
        if self._current_rel_path is not None:
            catalog.set_ops(self._catalog, self._current_rel_path, [asdict(o) for o in self.stack.ops])
            catalog.set_metadata(self._catalog, self._current_rel_path, self.stack.metadata_overrides)
            catalog.set_history(self._catalog, self._current_rel_path, self._history, self._history_index)
            catalog.save_catalog(app_state.get_data_root(), self.library_root, self._catalog)
        else:
            self.stack.save()

    def _commit_history(self, label: str) -> None:
        """Pushes the CURRENT ops state as a new history entry - call this
        BEFORE _persist_stack() from every method that mutates self.stack.ops
        (order matters now that _persist_stack writes self._history to disk
        too - calling it first would persist the previous, stale timeline).
        Skips pushing if nothing actually changed (e.g. a neutral
        skin-region edit that was already absent), so no-op commits don't
        clutter the timeline with duplicate entries."""
        with self._lock:
            new_ops = [asdict(o) for o in self.stack.ops]
            if self._history and self._history[self._history_index]["ops"] == new_ops:
                return
            self._history = self._history[: self._history_index + 1]
            self._history.append({"label": label, "timestamp": time.time(), "ops": new_ops})
            self._history_index = len(self._history) - 1
            if len(self._history) > MAX_HISTORY_ENTRIES:
                overflow = len(self._history) - MAX_HISTORY_ENTRIES
                self._history = self._history[overflow:]
                self._history_index -= overflow

    def _restore_history_index(self, index: int) -> dict:
        """Swaps self.stack.ops in place (never rebuilds self.stack itself,
        which would silently drop registered skin-region masks and metadata
        overrides living on the EditStack instance) to a past snapshot.
        Navigating history is not a new edit - never calls _commit_history."""
        with self._lock:
            entry = self._history[index]
            self.stack.ops = [EditOp(**o) for o in copy.deepcopy(entry["ops"])]
            self._history_index = index
            self._persist_stack()
        return self.state_response()

    def undo(self) -> dict:
        self._require_loaded()
        if self._history_index <= 0:
            raise RuntimeError("Nothing to undo")
        return self._restore_history_index(self._history_index - 1)

    def redo(self) -> dict:
        self._require_loaded()
        if self._history_index >= len(self._history) - 1:
            raise RuntimeError("Nothing to redo")
        return self._restore_history_index(self._history_index + 1)

    def jump_to_history(self, index: int) -> dict:
        self._require_loaded()
        if not (0 <= index < len(self._history)):
            raise ValueError("Invalid history index")
        return self._restore_history_index(index)

    def remove_history_entry(self, index: int) -> dict:
        self._require_loaded()
        if not (0 <= index < len(self._history)):
            raise ValueError("Invalid history index")
        if index == self._history_index:
            raise ValueError("Cannot remove the current history entry")
        with self._lock:
            del self._history[index]
            if index < self._history_index:
                self._history_index -= 1
        self._persist_stack()
        return self.state_response()

    def get_history(self) -> dict:
        return {
            "entries": [
                {"index": i, "label": e["label"], "timestamp": e["timestamp"]}
                for i, e in enumerate(self._history)
            ],
            "current_index": self._history_index,
        }

    def _ensure_skin_regions(self) -> None:
        self._require_loaded()
        if self._skin_regions is not None:
            return
        from backend.engine import skin_analysis
        self._skin_regions, self._skin_masks = skin_analysis.detect_skin_regions(self._decoded_full)
        self._register_skin_masks()

    def _register_skin_masks(self) -> None:
        if self.stack is None:
            return
        for mask_id, mask in self._skin_masks.items():
            self.stack.register_mask(mask_id, mask)

    def _has_skin_tone_ops(self) -> bool:
        return self.stack is not None and any(o.type == "skin_tone_adjust" for o in self.stack.ops)

    def _skin_tone_op_for(self, region_id: str) -> EditOp | None:
        if self.stack is None:
            return None
        return next((o for o in self.stack.ops if o.type == "skin_tone_adjust" and o.mask_ref == region_id), None)

    @staticmethod
    def _sanitize_skin_params(params: dict) -> dict:
        cleaned = dict(SKIN_TONE_DEFAULTS)
        for key in cleaned:
            if key in params:
                value = float(params[key])
                if key == "strength":
                    value = min(100.0, max(0.0, value))
                else:
                    value = min(100.0, max(-100.0, value))
                cleaned[key] = value
        return cleaned

    @staticmethod
    def _skin_params_are_neutral(params: dict) -> bool:
        return all(float(params.get(k, default)) == default for k, default in SKIN_TONE_DEFAULTS.items())

    def upsert_singleton_op(self, op_type: str, params: dict) -> dict:
        self._require_loaded()
        existing = next((o for o in self.stack.ops if o.type == op_type and _is_singleton_op(o)), None)
        base_label = OP_DISPLAY_NAMES.get(op_type, op_type)
        if existing:
            old_params = dict(existing.params)
            existing.params = params
            # Field-level diffing only makes sense against a PRIOR state - a
            # brand new op has no prior params, so every field would look
            # "changed" relative to an empty dict, producing a nonsense
            # single-field label instead of the correct generic one below.
            label = _changed_field_label(old_params, params, FIELD_LABELS.get(op_type, {}), base_label)
        else:
            self.stack.add(EditOp.new(op_type, params))
            label = base_label
        self._commit_history(label)
        self._persist_stack()
        return self.state_response()

    def add_op(self, op_type: str, params: dict, source_command: str | None = None) -> dict:
        self._require_loaded()
        self.stack.add(EditOp.new(op_type, params, source_command=source_command))
        label = source_command or f"Added {OP_DISPLAY_NAMES.get(op_type, op_type)}"
        self._commit_history(label)
        self._persist_stack()
        return self.state_response()

    # ---- copy/paste settings and presets ----
    GEOMETRY_OP_TYPES = {"crop", "transform"}

    def snapshot_settings(self, include_geometry: bool = False) -> list[dict]:
        """The current photo's edits as a portable list of plain dicts (no ids, no
        mask refs) for copy/paste and presets. Skin-tone ops are excluded because
        they reference per-photo detected skin regions; crop/straighten (geometry)
        is excluded unless asked for, since it rarely suits a different photo."""
        self._require_loaded()
        out = []
        for o in self.stack.ops:
            if o.mask_ref is not None:
                continue
            if o.type in ("spot_removal", "object_removal"):  # these belong to this one photo
                continue
            if not include_geometry and o.type in self.GEOMETRY_OP_TYPES:
                continue
            out.append({
                "type": o.type, "params": copy.deepcopy(o.params),
                "enabled": o.enabled, "source_command": o.source_command,
            })
        return out

    def apply_settings(self, ops: list[dict], label: str) -> dict:
        """Apply a settings snapshot to the current photo as ONE history step.
        Idempotent by design (pasting twice == pasting once):
          - slider ops (exposure, contrast, ...) replace the photo's own slider op
            of that type;
          - "layer" ops (masks, Color Mixer, AI edits) replace every existing
            layer op of the same type before the pasted ones are added.
        Anything the snapshot doesn't mention is left untouched."""
        self._require_loaded()
        if not ops:
            raise ValueError("Nothing to apply")
        incoming = [EditOp.new(o["type"], copy.deepcopy(o["params"]), source_command=o.get("source_command"))
                    for o in ops]
        for new_op, src in zip(incoming, ops):
            new_op.enabled = bool(src.get("enabled", True))
        slider_types = {o.type for o in incoming if _is_singleton_op(o)}
        layer_types = {o.type for o in incoming if not _is_singleton_op(o)}
        with self._lock:
            kept = []
            for existing in self.stack.ops:
                if existing.mask_ref is not None:
                    kept.append(existing)
                elif _is_singleton_op(existing):
                    if existing.type not in slider_types:
                        kept.append(existing)
                elif existing.type not in layer_types:
                    kept.append(existing)
            self.stack.ops = kept + incoming
        self._commit_history(label)
        self._persist_stack()
        return self.state_response()

    def copy_settings(self, include_geometry: bool = False) -> dict:
        ops = self.snapshot_settings(include_geometry)
        if not ops:
            raise ValueError("This photo has no copyable edits yet")
        self._settings_clipboard = ops
        return {"count": len(ops)}

    def has_settings_clipboard(self) -> bool:
        return bool(getattr(self, "_settings_clipboard", None))

    def paste_settings(self) -> dict:
        if not self.has_settings_clipboard():
            raise ValueError("Nothing copied yet")
        return self.apply_settings(self._settings_clipboard, "Pasted settings")

    def save_preset(self, name: str, include_geometry: bool = False) -> dict:
        saved = presets.save_preset(name, self.snapshot_settings(include_geometry))
        return {"saved": saved, "presets": presets.list_presets()}

    def apply_preset(self, name: str) -> dict:
        return self.apply_settings(presets.get_preset_ops(name), f"Preset: {name}")

    def remove_op(self, op_id: str) -> dict:
        self._require_loaded()
        op = next((o for o in self.stack.ops if o.id == op_id), None)
        label = f"Removed {OP_DISPLAY_NAMES.get(op.type, op.type)}" if op else "Removed edit"
        self.stack.remove(op_id)
        self._commit_history(label)
        self._persist_stack()
        return self.state_response()

    def update_op_params(self, op_id: str, params: dict) -> dict:
        self._require_loaded()
        op = next((o for o in self.stack.ops if o.id == op_id), None)
        if op is None:
            raise ValueError(f"No op with id {op_id}")
        old_params = dict(op.params)
        self.stack.update_params(op_id, params)
        # Diff against op.params AFTER the merge (not the raw incoming
        # `params`) - EditStack.update_params does a partial-safe dict
        # .update(), so a caller sending only the one changed field would
        # otherwise make every OTHER field look like it "changed" (real
        # value vs the dict.get() default of None for a missing key).
        label = _changed_field_label(old_params, op.params, FIELD_LABELS.get(op.type, {}),
                                      OP_DISPLAY_NAMES.get(op.type, op.type))
        self._commit_history(label)
        self._persist_stack()
        return self.state_response()

    def get_mask_color_bands(self, op_id: str) -> dict:
        """Colors present within a single mask's footprint (not the whole
        photo) - the analysis crop is masked to the mask's actual footprint
        first, not just its bounding box, so a concave/off-center mask never
        surfaces a color that isn't really inside it. Works for any mask
        shape (Lasso, and later Radial/Gradient/Brush) via MASK_BUILDERS,
        rather than hardcoding the polygon-specific mask builder."""
        self._require_loaded()
        from backend.engine import color_analysis
        from backend.engine.ops import MASK_BUILDERS, _mask_bbox_px
        op = next((o for o in self.stack.ops
                   if o.id == op_id and (o.type in MASK_BUILDERS or o.type == "range_adjust")), None)
        if op is None:
            raise ValueError(f"No mask op with id {op_id}")

        if op.type == "range_adjust":
            source, mask, _ = self._range_selection(op, self._preview_source())
        else:
            source = self._decoded_full
            h, w = source.shape[:2]
            mask = MASK_BUILDERS[op.type](op.params, h, w)
        empty = {"bands": [], "band_width_deg": color_analysis.BAND_WIDTH_DEG}
        if float(mask.max(initial=0.0)) <= 0.0:
            return empty

        x0, y0, x1, y1 = _mask_bbox_px(mask)
        crop_img = source[y0:y1, x0:x1]
        crop_mask = mask[y0:y1, x0:x1]
        masked_crop = crop_img * crop_mask[..., None]

        detected = color_analysis.detect_present_colors(masked_crop)
        existing_bands = {b["hue_deg"]: b for b in op.params.get("color_bands", [])}
        for band in detected:
            existing = existing_bands.get(band["hue_deg"])
            band["saturation_delta"] = existing.get("saturation_delta", 0) if existing else 0
            band["luminance_delta"] = existing.get("luminance_delta", 0) if existing else 0
        return {"bands": detected, "band_width_deg": color_analysis.BAND_WIDTH_DEG}

    def toggle_op(self, op_id: str, enabled: bool) -> dict:
        self._require_loaded()
        op = next((o for o in self.stack.ops if o.id == op_id), None)
        verb = "Enabled" if enabled else "Disabled"
        label = f"{verb} {OP_DISPLAY_NAMES.get(op.type, op.type)}" if op else f"{verb} edit"
        self.stack.set_enabled(op_id, enabled)
        self._commit_history(label)
        self._persist_stack()
        return self.state_response()

    def _preview_source(self) -> np.ndarray:
        h, w = self._decoded_full.shape[:2]
        scale = min(1.0, PREVIEW_MAX_DIM / max(h, w))
        if scale >= 1.0:
            return self._decoded_full
        return cv2.resize(self._decoded_full, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)

    def _range_selection(self, op: EditOp, src: np.ndarray) -> tuple[np.ndarray, np.ndarray, list[EditOp]]:
        """(image as it reaches this range mask, its selection, the ops after it)."""
        from backend.engine.ops import RANGE_MASK_KEYS, range_mask
        ordered = render_order(self.stack.ops)
        index = next(i for i, o in enumerate(ordered) if o.id == op.id)
        if self._has_skin_tone_ops():
            self._ensure_skin_regions()
        before = EditStack(self.stack.source_path)
        before.ops = ordered[:index]
        before._masks = self.stack._masks
        stage = before.render(source_img=src)
        mask = range_mask(stage, **{k: op.params[k] for k in RANGE_MASK_KEYS if k in op.params})
        return stage, mask, ordered[index + 1:]

    def get_mask_overlay_b64(self, op_id: str) -> str:
        """Transparent PNG tinting what a range mask selects, lined up with the
        preview (so any later straighten or crop is applied to the tint too)."""
        self._require_loaded()
        op = next((o for o in self.stack.ops if o.id == op_id and o.type == "range_adjust"), None)
        if op is None:
            raise ValueError(f"No range mask with id {op_id}")
        _, mask, later = self._range_selection(op, self._preview_source())
        geometry = EditStack(self.stack.source_path)
        geometry.ops = [o for o in later if o.type in ("transform", "crop")]
        mask = geometry.render(source_img=np.dstack([mask] * 3))[..., 0]
        rgba = np.zeros((*mask.shape, 4), np.uint8)
        rgba[..., 1] = 230  # BGRA: a green-cyan tint, distinct from the red/blue clipping colours
        rgba[..., 0] = 120
        rgba[..., 3] = np.clip(mask * 170.0, 0, 255).astype(np.uint8)
        ok, buf = cv2.imencode(".png", rgba)
        if not ok:
            raise RuntimeError("Failed to encode mask overlay")
        return base64.b64encode(buf.tobytes()).decode("ascii")

    # ---- spot removal ----
    def _through_geometry(self, plane: np.ndarray) -> np.ndarray:
        """Carry an image in source coordinates through lens distortion, crop and
        straighten, so it lines up with what is on screen."""
        ops = []
        for o in render_order(self.stack.ops):
            if not o.enabled:
                continue
            if o.type in ("transform", "crop"):
                ops.append(o)
            elif o.type == "lens_correction" and o.params.get("distortion"):
                ops.append(EditOp.new(o.type, {"distortion": o.params["distortion"]}))
        geometry = EditStack(self.stack.source_path)
        geometry.ops = ops
        return geometry.render(source_img=plane)

    def _spots(self) -> tuple[EditOp | None, list[dict]]:
        op = next((o for o in self.stack.ops if o.type == "spot_removal"), None)
        return op, list(op.params.get("spots", [])) if op else []

    def _source_points(self, points: list) -> list[tuple[float, float]]:
        """Points given as fractions of the shown preview, as fractions of the
        photo itself (before lens correction, crop and straighten). Points off
        the photo are dropped."""
        h, w = self._preview_source().shape[:2]
        coords = np.ones((h, w, 3), np.float32)  # each pixel knows where it came from
        coords[..., 0] = (np.arange(w, dtype=np.float32) + 0.5)[None, :] / w
        coords[..., 1] = (np.arange(h, dtype=np.float32) + 0.5)[:, None] / h
        shown = self._through_geometry(coords)
        sh, sw = shown.shape[:2]
        found = []
        for x, y in points:
            x, y = min(1.0, max(0.0, float(x))), min(1.0, max(0.0, float(y)))
            sx, sy, inside = (float(v) for v in shown[min(sh - 1, int(y * sh)), min(sw - 1, int(x * sw))])
            if inside >= 0.999:
                found.append((sx, sy))
        return found

    # ---- remove object ----
    def _removals(self) -> tuple[EditOp | None, list[dict]]:
        op = next((o for o in self.stack.ops if o.type == "object_removal"), None)
        return op, list(op.params.get("items", [])) if op else []

    def _source_strokes(self, strokes: list) -> list[dict]:
        """Brush strokes painted on the preview, moved onto the photo itself."""
        h, w = self._preview_source().shape[:2]
        shown = self._through_geometry(np.ones((h, w, 3), np.float32))
        sh, sw = shown.shape[:2]
        out = []
        for stroke in strokes or []:
            pts = stroke["pts"][:400]
            radius = min(0.2, max(0.001, float(stroke["r"])))  # of the shown longer side
            # how big the brush is on the photo: measure a short step from a point
            x, y = pts[len(pts) // 2]
            step_x = radius * max(sw, sh) / sw
            near = self._source_points([(x, y), (x + step_x if x < 0.5 else x - step_x, y)])
            moved = self._source_points(pts)
            if not moved:
                continue
            if len(near) == 2:
                radius = float(np.hypot((near[1][0] - near[0][0]) * w, (near[1][1] - near[0][1]) * h)) / max(w, h)
            out.append({"pts": [[round(a, 5), round(b, 5)] for a, b in moved], "r": round(radius, 5)})
        return out

    def remove_object(self, strokes: list, keep: list | None = None, method: str = "smooth",
                      source: list | None = None, shot: str | None = None) -> dict:
        """strokes/keep: brush strokes, and source: the place to copy from, all
        as fractions of the shown preview."""
        self._require_loaded()
        photo = self.stack.source_path
        painted = self._source_strokes(strokes)
        if not painted:
            raise ValueError("Paint over the object first")
        kept = self._source_strokes(keep)
        _, items = self._removals()
        image = removal.object_removal(self._preview_source(), items)
        offset = None
        if method == "clone":
            picked = self._source_points([source]) if source else []
            if not picked:
                raise ValueError("Click the photo to pick where to copy from")
            h, w = image.shape[:2]
            mask = removal.stroke_mask(painted, h, w)
            ys, xs = np.nonzero(mask)
            offset = (picked[0][0] - float(xs.mean()) / w, picked[0][1] - float(ys.mean()) / h)
        item = removal.build_item(image, painted, kept, method, offset=offset, shot=shot)
        if self.stack.source_path != photo:  # filling takes a while
            raise ValueError("The photo changed while the object was being removed")
        _, items = self._removals()
        return self._set_removals(items + [item], "Remove Object")

    def retry_removal(self, item_id: str) -> dict:
        """Fill the same painted area again, differently."""
        self._require_loaded()
        photo = self.stack.source_path
        _, items = self._removals()
        at = next((n for n, i in enumerate(items) if i["id"] == item_id), None)
        if at is None or items[at]["method"] != "texture":
            raise ValueError("Only a content-aware fill can be tried again")
        old = items[at]
        image = removal.object_removal(self._preview_source(), items[:at])
        item = removal.build_item(image, old["strokes"], old["keep"], "texture",
                                  variant=old.get("variant", 0) + 1)
        item["id"] = item_id
        if self.stack.source_path != photo:
            raise ValueError("The photo changed while the object was being removed")
        return self._set_removals(items[:at] + [item] + items[at + 1:], "Remove Object: Try Again")

    def delete_removal(self, item_id: str) -> dict:
        self._require_loaded()
        _, items = self._removals()
        return self._set_removals([i for i in items if i["id"] != item_id], "Restored Object")

    def _set_removals(self, items: list[dict], label: str) -> dict:
        op, _ = self._removals()
        if op is None:
            self.stack.add(EditOp.new("object_removal", {"items": items}))
        else:
            op.params = {"items": items}
        self._commit_history(label)
        self._persist_stack()
        return self.state_response()

    def get_removal_overlay(self) -> dict:
        """Outlines of what has been removed, and which removals can't be drawn
        because their second shot is gone."""
        self._require_loaded()
        h, w = self._preview_source().shape[:2]
        _, items = self._removals()
        lines = np.zeros((h, w), np.uint8)
        for item in items:
            mask = (removal.stroke_mask(item["strokes"], h, w)
                    & ~removal.stroke_mask(item.get("keep"), h, w, fill_loops=False))
            outlines, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(lines, outlines, -1, 255, 1, cv2.LINE_AA)
        lines = self._through_geometry(np.dstack([lines.astype(np.float32) / 255] * 3))[..., 0]
        rgba = np.zeros((*lines.shape, 4), np.uint8)
        rgba[..., :3] = 255
        rgba[..., 3] = np.clip(lines * 200.0, 0, 255).astype(np.uint8)
        ok, buf = cv2.imencode(".png", rgba)
        if not ok:
            raise RuntimeError("Failed to encode removal overlay")
        gone = removal.missing_shots(items)
        return {"png_b64": base64.b64encode(buf.tobytes()).decode("ascii"),
                "missing": [i["id"] for i in items if i.get("shot") in gone]}

    def toggle_spot(self, x: float, y: float, size: float) -> dict:
        """Click at (x, y), fractions of the shown preview: remove the spot under
        the pointer from the list, or add one there. size: radius as a fraction
        of the photo's longer side."""
        from backend.engine.retouch import choose_source, spot_pixels
        self._require_loaded()
        size = min(0.08, max(0.001, float(size)))
        src = self._preview_source()
        h, w = src.shape[:2]
        found = self._source_points([(x, y)])
        if not found:
            raise ValueError("That is outside the photo")
        sx, sy = found[0]

        op, spots = self._spots()
        px, py = sx * w, sy * h
        hit = next((i for i, s in enumerate(spots)
                    if np.hypot(px - spot_pixels(s, src.shape)[0], py - spot_pixels(s, src.shape)[1])
                    <= spot_pixels(s, src.shape)[2]), None)
        if hit is not None:
            del spots[hit]
        else:
            from_x, from_y = choose_source(spot_removal(src, spots), sx, sy, size, spots)
            spots.append({"x": sx, "y": sy, "r": size, "sx": from_x, "sy": from_y})
        return self._set_spots(spots)

    def clear_spots(self) -> dict:
        self._require_loaded()
        return self._set_spots([])

    def _set_spots(self, spots: list[dict]) -> dict:
        op, _ = self._spots()
        if op is None:
            self.stack.add(EditOp.new("spot_removal", {"spots": spots}))
        else:
            op.params = {"spots": spots}
        self._commit_history("Spot Removal")
        self._persist_stack()
        return self.state_response()

    def get_spot_overlay_b64(self) -> str:
        """Transparent PNG with a ring round each removed spot."""
        from backend.engine.retouch import spot_pixels
        self._require_loaded()
        src = self._preview_source()
        rings = np.zeros(src.shape[:2], np.float32)
        for spot in self._spots()[1]:
            cx, cy, radius = spot_pixels(spot, src.shape)
            cv2.circle(rings, (cx, cy), int(round(radius * 1.3)), 1.0, 2, cv2.LINE_AA)
        rings = self._through_geometry(np.dstack([rings] * 3))[..., 0]
        rgba = np.zeros((*rings.shape, 4), np.uint8)
        rgba[..., :3] = 255
        rgba[..., 3] = np.clip(rings * 255.0, 0, 255).astype(np.uint8)
        ok, buf = cv2.imencode(".png", rgba)
        if not ok:
            raise RuntimeError("Failed to encode spot overlay")
        return base64.b64encode(buf.tobytes()).decode("ascii")

    def render_preview_b64(self, ops_override: list[EditOp] | None = None) -> str:
        """ops_override: render this ops list instead of self.stack.ops, without ever
        mutating self.stack - used for previewing an unconfirmed AI proposal so a
        concurrent request (ThreadingHTTPServer) can never observe or persist it."""
        self._require_loaded()
        h, w = self._decoded_full.shape[:2]
        scale = min(1.0, PREVIEW_MAX_DIM / max(h, w))
        src = self._decoded_full
        if scale < 1.0:
            src = cv2.resize(src, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
        if self._has_skin_tone_ops():
            self._ensure_skin_regions()
        if ops_override is not None:
            temp_stack = EditStack(self.stack.source_path)
            temp_stack.ops = ops_override
            temp_stack._masks = self.stack._masks
            rendered = temp_stack.render(source_img=src)
        else:
            rendered = self.stack.render(source_img=src)
        out = np.clip(rendered * 255.0, 0, 255).astype(np.uint8)
        bgr = cv2.cvtColor(out, cv2.COLOR_RGB2BGR)
        if ops_override is None:  # not a "Before" view or an unconfirmed AI proposal
            self._last_render = (self.stack.source_path, bgr)
        ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 90])
        if not ok:
            raise RuntimeError("Failed to encode preview")
        return base64.b64encode(buf.tobytes()).decode("ascii")

    def _remember_thumbnail(self) -> None:
        if self._last_render is not None:
            recent.save_thumbnail(*self._last_render)

    def recent_photos(self) -> list[dict]:
        self._remember_thumbnail()  # so the open photo's thumbnail is current
        return recent.listing()

    def get_original_preview_b64(self) -> str:
        """The photo as decoded, with NO edits applied (every op skipped) - for the
        Develop tab's hold-to-compare "Before" view. Cached per decoded image,
        since it never changes until a different photo is loaded."""
        self._require_loaded()
        cache = getattr(self, "_original_preview_cache", None)
        key = id(self._decoded_full)
        if cache is not None and cache[0] == key:
            return cache[1]
        b64 = self.render_preview_b64(ops_override=[])
        self._original_preview_cache = (key, b64)
        return b64

    # ---- AI command proposals ----
    def propose_ai_ops(self, ops: list[dict], command: str) -> dict:
        self._require_loaded()
        pending = [EditOp.new(o["type"], o["params"], source_command=command) for o in ops]
        self._pending_ai_ops = pending
        preview_b64 = self.render_preview_b64(ops_override=self.stack.ops + pending)
        return {
            "preview_b64": preview_b64,
            "ops_preview": [{"type": o.type, "params": o.params} for o in pending],
        }

    def confirm_ai_ops(self) -> dict:
        self._require_loaded()
        if not self._pending_ai_ops:
            raise RuntimeError("No pending AI edit to confirm")
        label = self._pending_ai_ops[0].source_command or "AI Edit"
        for op in self._pending_ai_ops:
            self.stack.add(op)
        self._pending_ai_ops = None
        self._commit_history(label)
        self._persist_stack()
        return self.state_response()

    def reject_ai_ops(self) -> None:
        self._pending_ai_ops = None

    def get_export_dimensions(self) -> dict:
        """True export resolution, derived from the already-decoded
        _decoded_full (interactive preview) rather than a second decode:
        non-RAW sources are already full resolution there (half_size is
        ignored for non-RAW in decoder.load_image); RAW sources are exactly
        half_size, so doubled - both already correctly orientation-rotated,
        matching what a real export will produce. For RAW this is a display
        estimate (half-size sensor binning isn't always exactly half) - the
        real full decode at actual export time determines the exact count."""
        self._require_loaded()
        if self._has_skin_tone_ops():
            self._ensure_skin_regions()
        rendered = self.stack.render(source_img=self._decoded_full)
        h, w = rendered.shape[:2]
        if is_raw(self.stack.source_path):
            w, h = w * 2, h * 2
        return {"width": int(w), "height": int(h)}

    def export(self, out_path: str, bit_depth: int = 8,
               target_size: tuple[int, int] | None = None,
               target_mode: str = "fit",
               metadata_overrides: dict | None = None,
               progress_cb=None, quality: int = 95, sharpen: str = "off",
               camera_details: bool = True, keep_location: bool = False,
               dpi: int | None = None, watermark: dict | None = None,
               max_kb: int | None = None) -> int:
        """progress_cb(pct, stage): optional - export_start below is what
        turns this into pollable job state; kept as a plain callback here so
        this method stays directly callable/testable synchronously (as every
        existing caller does) without needing to know about jobs/threads."""
        self._require_loaded()
        # Fresh full-quality decode from disk - never reuse the fast/half_size
        # decode cached in _decoded_full, which is preview-resolution only.
        if self._has_skin_tone_ops():
            self._ensure_skin_regions()
        gone = removal.missing_shots(self._removals()[1])
        if gone:
            raise ValueError(f"The other shot used to remove an object is missing: {gone[0]}. "
                             "Put the file back, or delete that removal in Develop.")
        if progress_cb:
            progress_cb(10, "Rendering")
        rendered = self.stack.render()
        if progress_cb:
            progress_cb(70, "Resizing" if target_size else "Saving")
        if target_size is not None:
            if target_mode == "fill":
                rendered = resize_to_fill(rendered, *target_size)
            else:
                # A print size has no fixed way up: turn it to suit the photo,
                # so a landscape shot on 4 x 6 fills 6 x 4.
                box_w, box_h = target_size
                height, width = rendered.shape[:2]
                if (width > height) != (box_w > box_h):
                    box_w, box_h = box_h, box_w
                rendered = resize_to_fit(rendered, box_w, box_h)
            if progress_cb:
                progress_cb(90, "Saving")
        rendered = sharpen_output(rendered, sharpen)
        rendered = apply_watermark(rendered, watermark)  # last, so it is never resized or sharpened
        from backend.engine import metadata
        export_metadata = dict(self.stack.metadata_overrides)
        if metadata_overrides:
            export_metadata.update({
                k: v for k, v in metadata_overrides.items()
                if k in metadata.EDITABLE_FIELDS and isinstance(v, str)
            })
        return save_image(rendered, out_path, exif_overrides=export_metadata, bit_depth=bit_depth,
                   quality=min(100, max(1, int(quality))),
                   source_path=self.stack.source_path if camera_details else None,
                   keep_location=keep_location,
                   dpi=min(4800, max(1, int(dpi))) if dpi else None,
                   max_bytes=max(1, int(max_kb)) * 1000 if max_kb else None)

    def export_start(self, out_path: str, bit_depth: int = 8,
                      target_size: tuple[int, int] | None = None,
                      target_mode: str = "fit",
                      metadata_overrides: dict | None = None, **options) -> dict:
        """Kicks off a single-photo export on a background thread and
        returns immediately, mirroring export_library_start - a
        full-resolution RAW decode can take several seconds, and this
        reports real stage-by-stage progress instead of blocking with no
        feedback. Only 3-4 uneven-length stages exist (Rendering alone can
        be nearly the whole duration), too few/too uneven to average into a
        meaningful ETA - unlike the library export, no "started_at" is
        tracked here, so _job_with_eta always reports remaining_s=None
        rather than a number that would just be misleading. Poll
        export_progress() for status."""
        self._require_loaded()
        if self._export_job is not None and self._export_job["status"] == "running":
            raise RuntimeError("An export is already in progress")

        self._export_job = {"status": "running", "total": 100, "done": 0, "current": "Preparing"}

        def set_progress(pct, stage):
            with self._lock:
                self._export_job.update(done=pct, current=stage)

        def run():
            try:
                used = self.export(out_path, bit_depth=bit_depth, target_size=target_size,
                            target_mode=target_mode, metadata_overrides=metadata_overrides,
                            progress_cb=set_progress, **options)
                with self._lock:
                    self._export_job.update(status="done", done=100, current=None, path=out_path,
                                            quality_used=used)
            except Exception as e:
                with self._lock:
                    self._export_job.update(status="error", message=str(e))

        threading.Thread(target=run, daemon=True).start()
        return {"status": "started"}

    def export_progress(self) -> dict | None:
        with self._lock:
            if self._export_job is None:
                return None
            return _job_with_eta(self._export_job)

    # ---- skin/lip regions ----
    def get_skin_regions(self) -> dict:
        self._ensure_skin_regions()
        regions = []
        for region in self._skin_regions:
            op = self._skin_tone_op_for(region["id"])
            params = dict(SKIN_TONE_DEFAULTS)
            if op:
                params.update(op.params)
            regions.append({**region, "params": params, "active": op is not None})
        return {"regions": regions}

    def adjust_skin_region(self, region_id: str, params: dict) -> dict:
        self._ensure_skin_regions()
        if region_id not in self._skin_masks:
            raise ValueError(f"Unknown skin/lip region: {region_id}")

        cleaned = self._sanitize_skin_params(params)
        existing = self._skin_tone_op_for(region_id)
        region_label = next((r["label"] for r in self._skin_regions if r["id"] == region_id), region_id)
        if self._skin_params_are_neutral(cleaned):
            if existing:
                self.stack.remove(existing.id)
        elif existing:
            existing.params = cleaned
        else:
            self.stack.add(EditOp.new(
                "skin_tone_adjust",
                cleaned,
                mask_ref=region_id,
                source_command=f"Skin & Lips: {region_label}",
            ))
        self._register_skin_masks()
        self._commit_history(f"Skin & Lips: {region_label}")
        self._persist_stack()
        return self.state_response()

    # ---- metadata ----
    def get_metadata_context(self) -> dict:
        self._require_loaded()
        from backend.engine import metadata
        fields = metadata.read_all_fields(self.stack.source_path)
        overrides = self.stack.metadata_overrides
        editable_current = {
            name: overrides.get(name, fields.get(read_key, ""))
            for name, read_key in metadata.EDITABLE_FIELD_READ_KEYS.items()
        }
        return {
            "editable": metadata.is_metadata_editable(self.stack.source_path),
            "fields": fields,
            "overrides": overrides,
            "editable_field_names": list(metadata.EDITABLE_FIELDS),
            "editable_current": editable_current,
        }

    def update_metadata(self, overrides: dict) -> dict:
        self._require_loaded()
        from backend.engine import metadata
        filtered = {k: v for k, v in overrides.items() if k in metadata.EDITABLE_FIELDS}
        self.stack.metadata_overrides.update(filtered)
        self._persist_stack()
        return self.state_response()

    # ---- color mixer ----
    def get_color_bands(self) -> dict:
        self._require_loaded()
        from backend.engine import color_analysis
        detected = color_analysis.detect_present_colors(self._decoded_full)
        for band in detected:
            existing = next((o for o in self.stack.ops if o.type == "hue_target_adjust"
                              and o.params.get("target_hue_deg") == band["hue_deg"]), None)
            band["saturation_delta"] = existing.params.get("saturation_delta", 0) if existing else 0
            band["luminance_delta"] = existing.params.get("luminance_delta", 0) if existing else 0
        return {"bands": detected, "band_width_deg": color_analysis.BAND_WIDTH_DEG}

    def adjust_color_band(self, hue_deg: int, band_name: str,
                           saturation_delta: float, luminance_delta: float) -> dict:
        self._require_loaded()
        from backend.engine import color_analysis
        existing = next((o for o in self.stack.ops if o.type == "hue_target_adjust"
                          and o.params.get("target_hue_deg") == hue_deg), None)
        if saturation_delta == 0 and luminance_delta == 0:
            if existing:
                self.stack.remove(existing.id)
        else:
            params = {
                "target_hue_deg": hue_deg, "hue_width_deg": color_analysis.BAND_WIDTH_DEG,
                "saturation_delta": saturation_delta, "luminance_delta": luminance_delta,
            }
            if existing:
                self.stack.update_params(existing.id, params)
            else:
                self.stack.add(EditOp.new("hue_target_adjust", params, source_command=f"Color Mixer: {band_name}"))
        self._commit_history(f"Color Mixer: {band_name}")
        self._persist_stack()
        return self.state_response()

    def state_response(self) -> dict:
        self._require_loaded()
        h, w = self._decoded_full.shape[:2]
        return {
            "source_path": self.stack.source_path,
            "width": int(w),
            "height": int(h),
            "ops": [
                {
                    "id": o.id, "type": o.type, "params": o.params,
                    "enabled": o.enabled, "source_command": o.source_command,
                    "is_singleton": _is_singleton_op(o),
                }
                for o in self.stack.ops
            ],
            "preview_b64": self.render_preview_b64(),
            "history": self.get_history(),
        }


session = Session()
