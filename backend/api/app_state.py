# Copyright (C) 2026 Suman Ghosh
# SPDX-License-Identifier: GPL-3.0-only

"""
Tiny persisted app-wide preferences (last library folder, last-opened image),
separate from Session (which is the single-*image* editing session).

Stored under a "data root" folder that itself is relocatable: a small fixed
pointer file (outside the data root, so it can survive the root moving) records
where the data root currently is. Nobody who never touches the data-root setting
is affected - the default matches the old hardcoded location exactly.
"""
from __future__ import annotations
import json
import os

CONFIG_POINTER_PATH = os.path.join(os.path.expanduser("~"), ".vibepic_config.json")
DEFAULT_DATA_ROOT = os.path.join(os.path.expanduser("~"), ".vibepic")


def get_data_root() -> str:
    try:
        with open(CONFIG_POINTER_PATH) as f:
            data = json.load(f)
        return data["data_root"]
    except (FileNotFoundError, json.JSONDecodeError, KeyError):
        return DEFAULT_DATA_ROOT


def set_data_root(path: str) -> None:
    path = os.path.normpath(path)
    with open(CONFIG_POINTER_PATH, "w") as f:
        json.dump({"data_root": path}, f, indent=2)


def _app_state_path() -> str:
    return os.path.join(get_data_root(), "app_state.json")


def load_app_state() -> dict:
    try:
        with open(_app_state_path()) as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def save_app_state(**fields) -> None:
    data = load_app_state()
    data.update(fields)
    path = _app_state_path()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(data, f, indent=2)


MAX_RECENT_LIBRARIES = 8


def add_recent_library(path: str) -> list[str]:
    """Push path to the front of the remembered library folders (deduped,
    capped), and set it as the current library_root - one save for both."""
    data = load_app_state()
    recents = [p for p in data.get("recent_libraries", []) if p != path]
    recents.insert(0, path)
    recents = recents[:MAX_RECENT_LIBRARIES]
    save_app_state(library_root=path, recent_libraries=recents)
    return recents


def remove_recent_library(path: str) -> list[str]:
    """Drop path from the remembered library folders list. Leaves the current
    library_root untouched even if it matches - this only affects what shows
    up in the Recent Folders sidebar, not what's currently loaded."""
    data = load_app_state()
    recents = [p for p in data.get("recent_libraries", []) if p != path]
    save_app_state(recent_libraries=recents)
    return recents
