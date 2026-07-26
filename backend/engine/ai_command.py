# Copyright (C) 2026 Suman Ghosh
# SPDX-License-Identifier: GPL-3.0-only

"""
Natural-language edit command parsing via a local Ollama LLM. Translates a
plain-English request (e.g. "make the yellow pop", "brighter and a bit
warmer") into calls against OP_REGISTRY ops, using Ollama's tool-calling as
structured extraction - we don't execute the tools and feed results back, so
this is a single request/response, not an agentic loop.

Runs entirely locally via Ollama (https://ollama.com) - no external API, no
API key, no per-request cost. Requires Ollama running locally with a
tool-calling-capable model pulled, e.g.:
    ollama pull qwen2.5:7b
Talks to Ollama's REST API over plain stdlib urllib (no extra pip dependency,
matching this app's existing "no dependencies beyond what's needed" approach).

Excludes recolor_masked: it requires a segmentation mask, and nothing in this
codebase can produce one.
"""
from __future__ import annotations
import json
import os
import urllib.error
import urllib.request

OLLAMA_HOST = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
OLLAMA_MODEL = os.environ.get("VIBEPIC_OLLAMA_MODEL", "qwen2.5:7b")
REQUEST_TIMEOUT = 120  # local inference on a cold-loaded model can be slow

# Ollama tool schemas are OpenAI-style: {"type": "function", "function": {...}}.
# One tool per adjustable op, excluding recolor_masked (needs a segmentation
# mask this app can't produce).
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "adjust_exposure",
            "description": "Change overall brightness in photographic stops. Use for "
                            "'brighter'/'darker'/'overexposed'/'underexposed'.",
            "parameters": {
                "type": "object",
                "properties": {
                    "stops": {
                        "type": "number",
                        "description": "-3..3. Positive = brighter, negative = darker. "
                                        "+1 doubles the light.",
                    },
                },
                "required": ["stops"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "adjust_white_balance",
            "description": "Shift color temperature (warm/cool) and tint (green/magenta). "
                            "Use for 'warmer'/'cooler'/'too blue'/'too green'.",
            "parameters": {
                "type": "object",
                "properties": {
                    "temp_shift": {
                        "type": "number",
                        "description": "-100..100. Negative = cooler/blue, positive = warmer/orange.",
                    },
                    "tint_shift": {
                        "type": "number",
                        "description": "-100..100. Negative = green, positive = magenta. Omit for no tint change.",
                    },
                },
                "required": ["temp_shift"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "adjust_contrast",
            "description": "Change contrast. Use for 'more punchy'/'flatter'/'more contrast'.",
            "parameters": {
                "type": "object",
                "properties": {
                    "amount": {"type": "number", "description": "-100..100."},
                },
                "required": ["amount"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "adjust_saturation",
            "description": "Change overall color saturation for the whole image. Use for "
                            "global 'more/less vivid', not a single color.",
            "parameters": {
                "type": "object",
                "properties": {
                    "amount": {"type": "number", "description": "-100..100."},
                },
                "required": ["amount"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "adjust_color",
            "description": "Adjust saturation/brightness of ONE named color range everywhere "
                            "it appears in the photo (no object detection needed). Use for "
                            "'make the yellow pop', 'mute the greens', 'boost the reds'.",
            "parameters": {
                "type": "object",
                "properties": {
                    "target_hue_deg": {
                        "type": "number",
                        "description": "Center hue in degrees, 0-360. Red~0/360, Orange~30, "
                                        "Yellow~60, Green~120, Cyan~180, Blue~240, Purple~270, "
                                        "Magenta~300.",
                    },
                    "hue_width_deg": {
                        "type": "number",
                        "description": "Width of the affected hue band in degrees. Use 40 unless "
                                        "the request implies a narrower or wider range.",
                    },
                    "saturation_delta": {
                        "type": "number",
                        "description": "-100..100. Positive = more saturated/'pop'. Omit for no change.",
                    },
                    "luminance_delta": {
                        "type": "number",
                        "description": "-100..100. Positive = brighter. Omit for no change.",
                    },
                },
                "required": ["target_hue_deg", "hue_width_deg"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "adjust_shadows_highlights",
            "description": "Recover detail in shadows or highlights independently. Use for "
                            "'lift the shadows'/'recover the highlights'/'too much contrast in the sky'.",
            "parameters": {
                "type": "object",
                "properties": {
                    "shadow_lift": {
                        "type": "number",
                        "description": "-100..100. Positive brightens shadows. Omit for no change.",
                    },
                    "highlight_recovery": {
                        "type": "number",
                        "description": "-100..100. Positive darkens/recovers highlights. Omit for no change.",
                    },
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "adjust_sharpen",
            "description": "Sharpen the whole image uniformly. Use for 'sharper'/'crisper'/'less soft' "
                            "when the request implies the whole frame, not just the subject.",
            "parameters": {
                "type": "object",
                "properties": {
                    "amount": {"type": "number", "description": "0..100."},
                },
                "required": ["amount"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "adjust_focus_sharpen",
            "description": "Sharpen only the part of the photo that's already in focus, leaving an "
                            "out-of-focus background untouched. Use for 'sharpen the subject', "
                            "'make the focused part crisper', 'sharpen without affecting the "
                            "background/bokeh'.",
            "parameters": {
                "type": "object",
                "properties": {
                    "amount": {"type": "number", "description": "0..100."},
                },
                "required": ["amount"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "adjust_transform",
            "description": "Geometric adjustments: rotate, perspective (keystone) correction, "
                            "aspect stretch, scale, pan. Use for 'rotate it', 'straighten the "
                            "verticals', 'zoom in a bit'.",
            "parameters": {
                "type": "object",
                "properties": {
                    "vertical": {
                        "type": "number",
                        "description": "-100..100. Perspective correction for converging verticals. Omit for no change.",
                    },
                    "horizontal": {
                        "type": "number",
                        "description": "-100..100. Perspective correction for converging horizontals. Omit for no change.",
                    },
                    "rotate_deg": {"type": "number", "description": "Rotation in degrees. Omit for no change."},
                    "aspect": {"type": "number", "description": "-90..90. Stretches width vs height. Omit for no change."},
                    "scale": {
                        "type": "number",
                        "description": "Delta from 100%; 0 = no change, positive = zoom in. Omit for no change.",
                    },
                    "x_offset": {"type": "number", "description": "-100..100. Pan as % of width. Omit for no change."},
                    "y_offset": {"type": "number", "description": "-100..100. Pan as % of height. Omit for no change."},
                },
                "required": [],
            },
        },
    },
]

# Maps each tool name above -> its OP_REGISTRY key (see ops.py).
TOOL_TO_OP_TYPE = {
    "adjust_exposure": "exposure",
    "adjust_white_balance": "white_balance",
    "adjust_contrast": "contrast",
    "adjust_saturation": "saturation",
    "adjust_color": "hue_target_adjust",
    "adjust_shadows_highlights": "shadows_highlights",
    "adjust_sharpen": "sharpen",
    "adjust_focus_sharpen": "focus_sharpen",
    "adjust_transform": "transform",
}

# Unlike Claude's strict tool-use mode, Ollama does not guarantee a tool call
# actually matches its declared schema - a local model can (and does) return
# extra/wrong keys or omit required ones. These are derived from TOOLS so
# there's one source of truth, and are used to sanitize whatever the model
# returns before it ever reaches an op function in ops.py.
TOOL_PARAM_NAMES = {
    tool["function"]["name"]: set(tool["function"]["parameters"]["properties"])
    for tool in TOOLS
}
TOOL_REQUIRED_PARAMS = {
    tool["function"]["name"]: set(tool["function"]["parameters"].get("required", []))
    for tool in TOOLS
}


def _coerce_number(value):
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return value
    if isinstance(value, str):
        try:
            return float(value)
        except ValueError:
            return None
    return None


def _sanitize_tool_call(name: str, raw_args) -> dict | None:
    """Extract a clean {param: number} dict for the given tool from whatever
    the model returned, or None if nothing usable could be extracted. Drops
    unknown keys and non-numeric values, and requires every genuinely-required
    parameter (per TOOL_REQUIRED_PARAMS) to be present - this is what stands
    between an unreliable local model and a crash deep in the render pipeline."""
    if isinstance(raw_args, str):  # some Ollama versions send a JSON string
        try:
            raw_args = json.loads(raw_args)
        except ValueError:
            raw_args = {}
    if not isinstance(raw_args, dict):
        raw_args = {}

    allowed = TOOL_PARAM_NAMES.get(name, set())

    def extract(source: dict) -> dict:
        out = {}
        for key, value in source.items():
            if key in allowed:
                num = _coerce_number(value)
                if num is not None:
                    out[key] = num
        return out

    params = extract(raw_args)
    if not params:
        # Some local models nest arguments inside an extra wrapper key
        # (e.g. {"object": {"stops": 0.05}}) instead of the flat shape the
        # system prompt asks for - best-effort: look one level into any
        # dict-valued field for the real params.
        for value in raw_args.values():
            if isinstance(value, dict):
                nested = extract(value)
                if nested:
                    params = nested
                    break

    if TOOL_REQUIRED_PARAMS.get(name, set()) - params.keys():
        return None  # missing something the op function has no default for

    return params

SYSTEM_PROMPT = (
    "You translate a photographer's plain-English edit request into calls to the "
    "provided photo-editing tools. Call one tool per distinct adjustment implied by "
    "the request - a single request can need multiple tools (e.g. \"brighter and "
    "warmer\" needs both adjust_exposure and adjust_white_balance). Only call a tool "
    "when the request clearly implies that kind of change. If the request is unclear, "
    "unrelated to photo editing, or asks for something no tool supports (e.g. removing "
    "an object, replacing the sky, recoloring one specific object), do not call any "
    "tool - just briefly explain why in your reply instead. Tool arguments must be a "
    "flat JSON object using exactly the parameter names given - no extra keys, and "
    "never nest the arguments inside another key."
)

_LABELS = {
    "exposure": "exposure", "white_balance": "white balance", "contrast": "contrast",
    "saturation": "saturation", "hue_target_adjust": "color", "shadows_highlights": "shadows/highlights",
    "sharpen": "sharpening", "focus_sharpen": "focus sharpening", "transform": "transform",
}


def _describe_ops(ops: list[dict]) -> str:
    names = [_LABELS.get(o["type"], o["type"]) for o in ops]
    return "Proposed change: " + ", ".join(names)


def parse_command(command: str) -> dict:
    """
    Calls a local Ollama model to translate `command` into zero or more
    OP_REGISTRY calls. Returns
    {"status": "ok"|"no_op"|"not_connected"|"error", "ops": [...], "message": str}
    where each "ops" entry is {"type": <OP_REGISTRY key>, "params": {...}}.
    """
    payload = {
        "model": OLLAMA_MODEL,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": command},
        ],
        "tools": TOOLS,
        "stream": False,
    }
    req = urllib.request.Request(
        f"{OLLAMA_HOST}/api/chat",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with urllib.request.urlopen(req, timeout=REQUEST_TIMEOUT) as resp:
            data = json.loads(resp.read())
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", errors="replace")
        if e.code == 404:
            return {
                "status": "not_connected", "ops": [],
                "message": f"Model '{OLLAMA_MODEL}' isn't pulled yet. Run: ollama pull {OLLAMA_MODEL}",
            }
        return {"status": "error", "ops": [], "message": f"Ollama error ({e.code}): {body}"}
    except urllib.error.URLError:
        return {
            "status": "not_connected", "ops": [],
            "message": f"Couldn't reach Ollama at {OLLAMA_HOST} - is it running? "
                       f"Install from https://ollama.com, then run: ollama pull {OLLAMA_MODEL}",
        }
    except (ValueError, KeyError):
        return {"status": "error", "ops": [], "message": "Ollama returned an unexpected response."}

    message = data.get("message", {})

    ops = []
    for call in (message.get("tool_calls") or []):
        fn = call.get("function", {})
        name = fn.get("name")
        if name not in TOOL_TO_OP_TYPE:
            continue
        params = _sanitize_tool_call(name, fn.get("arguments") or {})
        if params is None:
            continue  # malformed/incomplete tool call from the model - skip it, don't crash
        ops.append({"type": TOOL_TO_OP_TYPE[name], "params": params})

    text = (message.get("content") or "").strip()

    if not ops:
        return {"status": "no_op", "ops": [], "message": text or "Couldn't map that to an edit."}

    return {"status": "ok", "ops": ops, "message": text or _describe_ops(ops)}
