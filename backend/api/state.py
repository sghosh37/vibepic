"""
Single-image editing session, held in memory. This is a personal local tool,
not a multi-user server, so a module-level singleton is the right amount of
complexity - no database, no auth, no sessions-per-user.
"""
from __future__ import annotations
import base64
import sys
import os
from dataclasses import asdict

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

import cv2
import numpy as np

from backend.engine.decoder import load_image, is_raw, resize_to_fit, resize_to_fill, save_image
from backend.engine.edit_stack import EditStack, EditOp
from backend.engine import library, catalog
from backend.api import app_state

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
    "shadows_highlights", "sharpen", "focus_sharpen", "transform", "crop",
}


def _is_singleton_op(op: EditOp) -> bool:
    """An op is slider-owned (mutate-in-place) only if its type is singleton,
    it has no mask, AND it wasn't produced by an AI command - source_command
    is what distinguishes an AI-proposed exposure change from the regular
    Exposure slider's op, even though they share the same type."""
    return op.type in SINGLETON_OP_TYPES and op.mask_ref is None and op.source_command is None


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

    def _invalidate_skin_regions(self) -> None:
        self._skin_regions = None
        self._skin_masks = {}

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

        self._decoded_full = load_image(path, half_size=True)
        self.stack = EditStack.load(path)  # picks up existing sidecar if present
        self._current_rel_path = None  # ad-hoc browse never writes into a stale catalog
        self._pending_ai_ops = None  # switching photos discards any unresolved proposal
        self._invalidate_skin_regions()
        app_state.save_app_state(last_image=path)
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
            "recent_libraries": app_state.load_app_state().get("recent_libraries", []),
        }

    def get_thumbnail(self, rel_path: str) -> str:
        if self.library_root is None:
            raise RuntimeError("No library folder loaded")
        return library.get_cached_thumbnail_b64(self.library_root, rel_path)

    def open_from_library(self, rel_path: str) -> dict:
        if self.library_root is None or self._catalog is None:
            raise RuntimeError("No library folder loaded")
        abs_path = os.path.join(self.library_root, rel_path)
        self._decoded_full = load_image(abs_path, half_size=True)
        stack = EditStack(abs_path)
        stack.ops = [EditOp(**o) for o in catalog.get_ops(self._catalog, rel_path)]
        stack.metadata_overrides = catalog.get_metadata(self._catalog, rel_path)
        self.stack = stack
        self._current_rel_path = rel_path
        self._pending_ai_ops = None  # switching photos discards any unresolved proposal
        self._invalidate_skin_regions()
        app_state.save_app_state(last_image=abs_path)
        return self.state_response()

    def export_library(self, out_root: str) -> dict:
        if self.library_root is None:
            raise RuntimeError("No library folder loaded")
        return library.export_library(self.library_root, out_root, catalog=self._catalog)

    def _require_loaded(self):
        if self.stack is None or self._decoded_full is None:
            raise RuntimeError("No image loaded yet")

    def _persist_stack(self) -> None:
        if self._current_rel_path is not None:
            catalog.set_ops(self._catalog, self._current_rel_path, [asdict(o) for o in self.stack.ops])
            catalog.set_metadata(self._catalog, self._current_rel_path, self.stack.metadata_overrides)
            catalog.save_catalog(app_state.get_data_root(), self.library_root, self._catalog)
        else:
            self.stack.save()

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
        if existing:
            existing.params = params
        else:
            self.stack.add(EditOp.new(op_type, params))
        self._persist_stack()
        return self.state_response()

    def add_op(self, op_type: str, params: dict, source_command: str | None = None) -> dict:
        self._require_loaded()
        self.stack.add(EditOp.new(op_type, params, source_command=source_command))
        self._persist_stack()
        return self.state_response()

    def remove_op(self, op_id: str) -> dict:
        self._require_loaded()
        self.stack.remove(op_id)
        self._persist_stack()
        return self.state_response()

    def toggle_op(self, op_id: str, enabled: bool) -> dict:
        self._require_loaded()
        self.stack.set_enabled(op_id, enabled)
        self._persist_stack()
        return self.state_response()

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
        ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 90])
        if not ok:
            raise RuntimeError("Failed to encode preview")
        return base64.b64encode(buf.tobytes()).decode("ascii")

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
        for op in self._pending_ai_ops:
            self.stack.add(op)
        self._pending_ai_ops = None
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
               metadata_overrides: dict | None = None) -> None:
        self._require_loaded()
        # Fresh full-quality decode from disk - never reuse the fast/half_size
        # decode cached in _decoded_full, which is preview-resolution only.
        if self._has_skin_tone_ops():
            self._ensure_skin_regions()
        rendered = self.stack.render()
        if target_size is not None:
            if target_mode == "fill":
                rendered = resize_to_fill(rendered, *target_size)
            else:
                rendered = resize_to_fit(rendered, *target_size)
        from backend.engine import metadata
        export_metadata = dict(self.stack.metadata_overrides)
        if metadata_overrides:
            export_metadata.update({
                k: v for k, v in metadata_overrides.items()
                if k in metadata.EDITABLE_FIELDS and isinstance(v, str)
            })
        save_image(rendered, out_path, exif_overrides=export_metadata, bit_depth=bit_depth)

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
        if self._skin_params_are_neutral(cleaned):
            if existing:
                self.stack.remove(existing.id)
        elif existing:
            existing.params = cleaned
        else:
            label = next((r["label"] for r in self._skin_regions if r["id"] == region_id), region_id)
            self.stack.add(EditOp.new(
                "skin_tone_adjust",
                cleaned,
                mask_ref=region_id,
                source_command=f"Skin & Lips: {label}",
            ))
        self._register_skin_masks()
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
        }


session = Session()
