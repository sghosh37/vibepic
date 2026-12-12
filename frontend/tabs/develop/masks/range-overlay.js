// Copyright (C) 2026 Suman Ghosh
// SPDX-License-Identifier: GPL-3.0-only

// The tint showing what a Range mask selects. A shape mask has an outline; a
// range mask has no outline, so the server renders its coverage instead.
import { state, els } from "../state.js";
import { post } from "../../../core/api.js";

const overlay = document.getElementById("range-overlay");
let shownId = null;
let requestSeq = 0;

export function shownRangeOpId() { return shownId; }

// Copies the preview's layout box and CSS transform so the tint follows zoom and pan.
export function syncRangeOverlay() {
  if (!shownId) return;
  const img = els.previewImg;
  overlay.style.left = img.offsetLeft + "px";
  overlay.style.top = img.offsetTop + "px";
  overlay.style.width = img.offsetWidth + "px";
  overlay.style.height = img.offsetHeight + "px";
  overlay.style.transform = img.style.transform;
}

export async function refreshRangeOverlay() {
  const seq = ++requestSeq;
  if (!shownId || !state.ops.some(o => o.id === shownId)) {
    shownId = null;
    overlay.style.display = "none";
    return;
  }
  try {
    const { png_b64 } = await post("/api/mask/overlay", { id: shownId });
    if (seq !== requestSeq) return; // a newer request (or a hide) replaced this one
    overlay.src = "data:image/png;base64," + png_b64;
    overlay.style.display = "block";
    syncRangeOverlay();
  } catch (e) {
    if (seq === requestSeq) overlay.style.display = "none";
  }
}

export function showRangeOverlay(opId) {
  shownId = opId;
  refreshRangeOverlay();
}

els.previewImg.addEventListener("load", syncRangeOverlay);
window.addEventListener("resize", syncRangeOverlay);
