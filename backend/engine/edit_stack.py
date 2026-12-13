# Copyright (C) 2026 Suman Ghosh
# SPDX-License-Identifier: GPL-3.0-only

"""
The EditStack is the heart of non-destructive editing: an ordered list of
operations that gets replayed on top of the original decoded image every
time you render a preview or export. Nothing is ever baked in except at
explicit export time, and even then the original RAW/source file is untouched.

Persisted as a JSON sidecar next to the source image, e.g.:
    IMG_0001.ARW
    IMG_0001.ARW.editstack.json
"""
from __future__ import annotations
import json
import os
import uuid
from dataclasses import dataclass, field, asdict
from typing import Any

import numpy as np

from .ops import OP_REGISTRY
from .decoder import load_image


@dataclass
class EditOp:
    id: str
    type: str                      # must match a key in OP_REGISTRY
    params: dict[str, Any]
    mask_ref: str | None = None    # optional: id of a cached mask (for object-aware ops)
    enabled: bool = True
    source_command: str | None = None  # the original NL command, for GUI display/audit

    @staticmethod
    def new(op_type: str, params: dict, mask_ref: str | None = None,
            source_command: str | None = None) -> "EditOp":
        return EditOp(
            id=uuid.uuid4().hex[:8],
            type=op_type,
            params=params,
            mask_ref=mask_ref,
            source_command=source_command,
        )


# These run first, in this order, whatever order they were added in. Everything
# else keeps the order it was added. Objects are removed from the untouched
# frame, noise is measured on it, spots are placed on it, then the lens is
# corrected and haze removed before tone, crop or straighten.
_RUNS_FIRST = {"object_removal": 0, "denoise": 1, "spot_removal": 2, "lens_correction": 3, "dehaze": 4}


def render_order(ops: list) -> list:
    return sorted(ops, key=lambda o: _RUNS_FIRST.get(o.type, len(_RUNS_FIRST)))  # stable


class EditStack:
    def __init__(self, source_path: str):
        self.source_path = source_path
        self.ops: list[EditOp] = []
        self._masks: dict[str, np.ndarray] = {}  # loaded lazily, id -> mask array
        self.metadata_overrides: dict[str, str] = {}
        # Session's undo/redo timeline (list of {label, timestamp, ops}
        # snapshots) - carried on the EditStack purely so it round-trips
        # through save()/load() the same way ops/metadata do. EditStack
        # itself never reads or writes these; Session owns all the logic.
        self.history: list[dict] = []
        self.history_index: int = -1

    # ---- mutation ----
    def add(self, op: EditOp) -> None:
        self.ops.append(op)

    def remove(self, op_id: str) -> bool:
        before = len(self.ops)
        self.ops = [o for o in self.ops if o.id != op_id]
        return len(self.ops) != before

    def update_params(self, op_id: str, params: dict) -> bool:
        for o in self.ops:
            if o.id == op_id:
                o.params.update(params)
                return True
        return False

    def set_enabled(self, op_id: str, enabled: bool) -> bool:
        for o in self.ops:
            if o.id == op_id:
                o.enabled = enabled
                return True
        return False

    def reorder(self, op_id: str, new_index: int) -> None:
        idx = next(i for i, o in enumerate(self.ops) if o.id == op_id)
        op = self.ops.pop(idx)
        self.ops.insert(new_index, op)

    def register_mask(self, mask_id: str, mask: np.ndarray) -> None:
        self._masks[mask_id] = mask

    # ---- rendering ----
    def render(self, max_dim: int | None = None, source_img: np.ndarray | None = None) -> np.ndarray:
        """
        Replay the full op stack on top of a source image.
        source_img: pass a pre-decoded image to skip disk decode (huge speedup for
                    interactive slider editing - RAW demosaic is the expensive part).
                    If None, decodes fresh from self.source_path.
        max_dim: if set, downscale for fast preview (e.g. 1600px longest edge).
        Full-res is used automatically when max_dim=None (export time).
        """
        img = source_img if source_img is not None else load_image(self.source_path)

        if max_dim is not None:
            h, w = img.shape[:2]
            scale = max_dim / max(h, w)
            if scale < 1.0:
                import cv2
                img = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)

        for op in render_order(self.ops):
            if not op.enabled:
                continue
            fn = OP_REGISTRY.get(op.type)
            if fn is None:
                raise ValueError(f"Unknown op type: {op.type}")

            kwargs = dict(op.params)
            if op.mask_ref is not None:
                mask = self._masks.get(op.mask_ref)
                if mask is None:
                    raise ValueError(f"Mask '{op.mask_ref}' referenced but not loaded/cached")
                if mask.shape[:2] != img.shape[:2]:
                    import cv2
                    mask = cv2.resize(mask, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_LINEAR)
                kwargs["mask"] = mask

            img = fn(img, **kwargs)

        return img

    # ---- persistence ----
    def sidecar_path(self) -> str:
        return self.source_path + ".editstack.json"

    def save(self) -> None:
        data = {
            "source_path": self.source_path,
            "ops": [asdict(o) for o in self.ops],
            "metadata": self.metadata_overrides,
            "history": self.history,
            "history_index": self.history_index,
        }
        with open(self.sidecar_path(), "w") as f:
            json.dump(data, f, indent=2)

    @staticmethod
    def load(source_path: str) -> "EditStack":
        stack = EditStack(source_path)
        sidecar = stack.sidecar_path()
        if os.path.exists(sidecar):
            with open(sidecar) as f:
                data = json.load(f)
            stack.ops = [EditOp(**o) for o in data.get("ops", [])]
            stack.metadata_overrides = data.get("metadata", {})
            stack.history = data.get("history", [])
            stack.history_index = data.get("history_index", -1)
        return stack
