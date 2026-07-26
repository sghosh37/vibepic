// Copyright (C) 2026 Suman Ghosh
// SPDX-License-Identifier: GPL-3.0-only

// Radial/Elliptical: drag a corner-to-corner bounding box across the photo
// (like an OS file-selection marquee) - an ellipse is inscribed within it,
// axis-aligned, no rotation. Genuine press-drag-release painting, like
// Linear Gradient - see masks/tools.js for how mousedown/mousemove/mouseup
// arbitrate between this, Lasso, other drag-based shapes, and the pan-drag,
// all on the same #zoom-viewport. Optionally inverted (adjust OUTSIDE the
// ellipse instead) via a checkbox in the mask's own panel item (see
// panel.js's hasInvert config) - a vignette use case that can't be achieved
// by just drawing differently, unlike Linear Gradient's direction-encodes-
// everything design.
import { state, els } from "../state.js";
import { commitMaskOp } from "./commit.js";
import { hideMaskOverlay, showRadialEllipse, registerMaskBorderRenderer, reprojectActiveMaskBorder } from "./overlay.js";
import { registerDragTool, activateMaskTool, deactivateMaskTool, activeMaskTool } from "./tools.js";

let dragStart = null; // [clientX, clientY] | null - one corner of the bounding box, in screen pixels

function setRadialModeActive(active) {
  els.radialToolBtn.classList.toggle("active", active);
  els.zoomViewport.classList.toggle("selecting", active);
  els.maskHint.style.display = active ? "block" : "none";
  if (active) {
    els.maskHint.textContent = "Drag a box across the photo - an oval is fitted inside it";
  }
}

function boxToEllipse(p1, p2) {
  const center = [(p1[0] + p2[0]) / 2, (p1[1] + p2[1]) / 2];
  const radiusX = Math.abs(p2[0] - p1[0]) / 2;
  const radiusY = Math.abs(p2[1] - p1[1]) / 2;
  return { center, radiusX, radiusY };
}

function onDragStart(clientX, clientY) {
  dragStart = [clientX, clientY];
  const { center, radiusX, radiusY } = boxToEllipse(dragStart, [clientX, clientY]);
  showRadialEllipse(center, radiusX, radiusY);
}

function onDragMove(clientX, clientY) {
  if (!dragStart) return;
  const { center, radiusX, radiusY } = boxToEllipse(dragStart, [clientX, clientY]);
  showRadialEllipse(center, radiusX, radiusY);
}

async function onDragEnd(clientX, clientY) {
  const start = dragStart;
  dragStart = null;
  if (!start) return;

  const rect = els.previewImg.getBoundingClientRect();
  if (rect.width === 0 || rect.height === 0) {
    setRadialModeActive(false);
    deactivateMaskTool("radial");
    hideMaskOverlay();
    return;
  }
  const toPct = (clientVal, origin, size) => Math.min(100, Math.max(0, (clientVal - origin) / size * 100));
  const p1Pct = [toPct(start[0], rect.left, rect.width), toPct(start[1], rect.top, rect.height)];
  const p2Pct = [toPct(clientX, rect.left, rect.width), toPct(clientY, rect.top, rect.height)];
  const centerX = (p1Pct[0] + p2Pct[0]) / 2;
  const centerY = (p1Pct[1] + p2Pct[1]) / 2;
  const radiusX = Math.abs(p2Pct[0] - p1Pct[0]) / 2;
  const radiusY = Math.abs(p2Pct[1] - p1Pct[1]) / 2;

  // A near-zero-size box (a stray click/tap) shouldn't create an invisible
  // no-op mask - stay armed so the user can just try again, matching
  // Lasso's "too small, try again" convention.
  if (radiusX < 1 || radiusY < 1) {
    hideMaskOverlay();
    els.maskHint.textContent = "That box was too small - try dragging a bigger area";
    return;
  }

  setRadialModeActive(false);
  deactivateMaskTool("radial");
  try {
    await commitMaskOp("radial_adjust", {
      center_x: centerX, center_y: centerY, radius_x: radiusX, radius_y: radiusY,
      feather: 15, invert: false,
      exposure_stops: 0, contrast_amount: 0, saturation_amount: 0,
      temp_shift: 0, tint_shift: 0, shadow_lift: 0, highlight_recovery: 0,
      sharpen_amount: 0, brightness: 40, color_bands: [],
    }, "Mask: Radial");
  } catch (e) {
    alert("Couldn't add mask: " + e.message);
  }
}

function onCancel() {
  dragStart = null;
  setRadialModeActive(false);
  hideMaskOverlay();
}

registerMaskBorderRenderer("radial_adjust", (op, imgRect) => {
  const p = op.params;
  const screenCenter = [imgRect.left + (p.center_x / 100) * imgRect.width, imgRect.top + (p.center_y / 100) * imgRect.height];
  const radiusXPx = (p.radius_x / 100) * imgRect.width;
  const radiusYPx = (p.radius_y / 100) * imgRect.height;
  showRadialEllipse(screenCenter, radiusXPx, radiusYPx);
});
registerDragTool("radial", { onDragStart, onDragMove, onDragEnd, onCancel });

els.radialToolBtn.addEventListener("click", () => {
  if (!state.loaded) return;
  if (activeMaskTool === "radial") {
    deactivateMaskTool("radial");
    setRadialModeActive(false);
    reprojectActiveMaskBorder(); // restore whichever mask's border was showing before
  } else {
    hideMaskOverlay(); // clear any previously-shown border before drawing a new one
    activateMaskTool("radial");
    setRadialModeActive(true);
  }
});
