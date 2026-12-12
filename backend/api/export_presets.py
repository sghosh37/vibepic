# Copyright (C) 2026 Suman Ghosh
# SPDX-License-Identifier: GPL-3.0-only

"""
Named export settings (format, size, watermark and so on), stored in one small
JSON file under the data root. Owner, copyright and description are not part of
a preset (they belong to the photo), and neither is the GPS switch: applying a
preset must never start publishing where photos were taken.
"""
from __future__ import annotations
import json
import os

from backend.api import app_state
from backend.api.presets import clean_name

# Everything a preset may hold, so the file only ever contains known settings.
KEYS = (
    "format", "quality", "size", "custom_width", "custom_height", "long_edge", "dpi",
    "sharpen", "camera_details", "limit_on", "max_kb",
    "watermark_on", "watermark_text", "watermark_position", "watermark_size", "watermark_opacity",
)


def _path() -> str:
    return os.path.join(app_state.get_data_root(), "export_presets.json")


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
    os.replace(tmp, path)


def list_presets() -> list[dict]:
    return [{"name": name, "settings": settings}
            for name, settings in sorted(_load().items(), key=lambda item: item[0].lower())]


def save_preset(name: str, settings: dict) -> str:
    name = clean_name(name)
    kept = {key: settings[key] for key in KEYS
            if isinstance(settings.get(key), (str, int, float, bool))}
    if not kept:
        raise ValueError("Nothing to save")
    data = _load()
    data[name] = kept  # the same name overwrites: that is how a preset is updated
    _save(data)
    return name


def delete_preset(name: str) -> None:
    data = _load()
    if name not in data:
        raise ValueError(f"No export preset named '{name}'")
    del data[name]
    _save(data)
