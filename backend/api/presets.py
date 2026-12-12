# Copyright (C) 2026 Suman Ghosh
# SPDX-License-Identifier: GPL-3.0-only

"""
Named edit presets, stored as one small JSON file under the data root
(next to app_state.json) so they follow the data root if it's relocated and
are shared by every library. A preset is just a saved list of ops
({type, params, enabled, source_command}) - the same shape Session uses for
copy/paste settings, so both go through Session.apply_settings().
"""
from __future__ import annotations
import json
import os
import time

from backend.api import app_state

MAX_NAME_LEN = 60


def _path() -> str:
    return os.path.join(app_state.get_data_root(), "presets.json")


def _load() -> dict:
    try:
        with open(_path(), encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def _save(data: dict) -> None:
    path = _path()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    os.replace(tmp, path)  # atomic: a crash mid-write never corrupts the presets file


def clean_name(name) -> str:
    name = " ".join(str(name or "").split())
    if not name:
        raise ValueError("Preset name can't be empty")
    return name[:MAX_NAME_LEN]


def list_presets() -> list[dict]:
    data = _load()
    return sorted(
        ({"name": n, "op_count": len(p.get("ops", [])), "created": p.get("created", 0)} for n, p in data.items()),
        key=lambda p: p["name"].lower(),
    )


def get_preset_ops(name: str) -> list[dict]:
    preset = _load().get(name)
    if preset is None:
        raise ValueError(f"No preset named '{name}'")
    return preset["ops"]


def save_preset(name: str, ops: list[dict]) -> str:
    name = clean_name(name)
    if not ops:
        raise ValueError("Nothing to save - this photo has no copyable edits")
    data = _load()
    data[name] = {"ops": ops, "created": time.time()}  # same name overwrites: that's "update preset"
    _save(data)
    return name


def delete_preset(name: str) -> None:
    data = _load()
    if name not in data:
        raise ValueError(f"No preset named '{name}'")
    del data[name]
    _save(data)
