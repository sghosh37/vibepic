# Copyright (C) 2026 Suman Ghosh
# SPDX-License-Identifier: GPL-3.0-only

"""
Combined per-library edit catalog: one JSON file holding every photo's edit
ops + metadata overrides for a given library root, keyed by path relative to
that root. Replaces scattered per-photo .editstack.json sidecars for
library-opened photos.

Each catalog entry is {"ops": [...], "metadata": {...}} - the same shapes
EditStack already writes to a sidecar, just nested one level deeper under the
photo's relative path. A bare list (this catalog's original shape, before
metadata support) is tolerated on read and normalized to the new shape the
first time an entry is written - no separate migration pass needed.
"""
from __future__ import annotations
import json
import os
import tempfile
import threading
from dataclasses import asdict

from .edit_stack import EditStack
from .library import _path_digest


_save_lock = threading.Lock()


def _catalog_path(data_root: str, library_root: str) -> str:
    return os.path.join(data_root, "catalogs", f"{_path_digest(library_root)}.json")


def load_catalog(data_root: str, library_root: str) -> dict:
    try:
        with open(_catalog_path(data_root, library_root)) as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def save_catalog(data_root: str, library_root: str, catalog: dict) -> None:
    path = _catalog_path(data_root, library_root)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    # This one file holds every edit and rating for the folder, and the server
    # is threaded: write a temporary file and swap it in, one writer at a time.
    with _save_lock:
        fd, tmp = tempfile.mkstemp(dir=os.path.dirname(path), suffix=".tmp")
        try:
            with os.fdopen(fd, "w") as f:
                json.dump(catalog, f, indent=2)
            os.replace(tmp, path)
        finally:
            if os.path.exists(tmp):
                os.remove(tmp)


def has_edits(catalog: dict, rel_path: str) -> bool:
    """False for a photo the catalog only knows a rating or flag about."""
    raw = catalog.get(rel_path)
    return isinstance(raw, list) or (raw is not None and "ops" in raw)


def get_cull(catalog: dict, rel_path: str) -> dict:
    cull = _entry(catalog, rel_path).get("cull", {})
    return {"rating": cull.get("rating", 0), "flag": cull.get("flag")}


def set_cull(catalog: dict, rel_path: str, rating: int, flag: str | None) -> None:
    catalog[rel_path] = {**_entry(catalog, rel_path), "cull": {"rating": rating, "flag": flag}}


def _entry(catalog: dict, rel_path: str) -> dict:
    raw = catalog.get(rel_path, {})
    if isinstance(raw, list):  # legacy bare-ops-list shape
        return {"ops": raw, "metadata": {}}
    return raw


def get_ops(catalog: dict, rel_path: str) -> list[dict]:
    return _entry(catalog, rel_path).get("ops", [])


def set_ops(catalog: dict, rel_path: str, ops: list[dict]) -> None:
    entry = _entry(catalog, rel_path)
    catalog[rel_path] = {**entry, "ops": ops}


def get_metadata(catalog: dict, rel_path: str) -> dict:
    return _entry(catalog, rel_path).get("metadata", {})


def set_metadata(catalog: dict, rel_path: str, metadata: dict) -> None:
    entry = _entry(catalog, rel_path)
    catalog[rel_path] = {**entry, "metadata": metadata}


def get_history(catalog: dict, rel_path: str) -> list[dict]:
    return _entry(catalog, rel_path).get("history", [])


def get_history_index(catalog: dict, rel_path: str) -> int:
    return _entry(catalog, rel_path).get("history_index", -1)


def set_history(catalog: dict, rel_path: str, history: list[dict], history_index: int) -> None:
    entry = _entry(catalog, rel_path)
    catalog[rel_path] = {**entry, "history": history, "history_index": history_index}


def migrate_sidecar_if_present(abs_path: str, rel_path: str, catalog: dict) -> bool:
    """One-time import of a legacy per-photo sidecar into the catalog, if the
    photo isn't already tracked there. The sidecar file itself is left alone."""
    if has_edits(catalog, rel_path):
        return False
    stack = EditStack(abs_path)
    if not os.path.exists(stack.sidecar_path()):
        return False
    stack = EditStack.load(abs_path)
    catalog[rel_path] = {
        **_entry(catalog, rel_path),  # keeps a rating given before the sidecar appeared
        "ops": [asdict(o) for o in stack.ops],
        "metadata": stack.metadata_overrides,
        "history": stack.history,
        "history_index": stack.history_index,
    }
    return True
