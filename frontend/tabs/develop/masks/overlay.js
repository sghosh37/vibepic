// Copyright (C) 2026 Suman Ghosh
// SPDX-License-Identifier: GPL-3.0-only

// Shared SVG mask-overlay management: the #mask-overlay's child elements
// (polygon, line+circles, ellipse, and later per-stroke polylines) show
// either (a) a live in-progress preview while a shape is being drawn, or
// (b) a committed mask's persistent border - never both at once, since you
// can't be mid-draw and looking at a different mask's border
// simultaneously. Each shape module (lasso.js, gradient.js, radial.js now;
// brush.js in a later phase) calls the raw show* primitives below directly
// while IT ITSELF is mid-gesture (only the active shape ever does this),
// and registers a border-renderer via registerMaskBorderRenderer so
// reprojectActiveMaskBorder() can redraw whichever op is active without
// importing from every shape module - mirrors state.js's
// registerPanelRefresh pub-sub pattern, for the same reason: avoids a
// cross-module import cycle (shape modules import FROM this file, never
// the other way around).
import { state, els } from "../state.js";
import { isDraggingMaskShape } from "./tools.js";

// Only one shape element is ever meant to be visible at a time (a mask is
// exactly one shape) - every show* primitive below clears the others
// first, so switching from e.g. a Lasso border to a Gradient line never
// leaves stale points/coordinates behind on a hidden-but-still-populated
// sibling element.
function clearAllShapes() {
  els.maskPolygon.setAttribute("points", "");
  els.maskLine.style.display = "none";
  els.maskLineStart.style.display = "none";
  els.maskLineEnd.style.display = "none";
  els.maskEllipse.style.display = "none";
}

export function hideMaskOverlay() {
  els.maskOverlay.style.display = "none";
  clearAllShapes();
}

export function showLassoPolygon(screenPoints) {
  clearAllShapes();
  const rect = els.zoomViewport.getBoundingClientRect();
  const pointsStr = screenPoints.map(([x, y]) => `${x - rect.left},${y - rect.top}`).join(" ");
  els.maskPolygon.setAttribute("points", pointsStr);
  els.maskOverlay.style.display = "block";
}

export function showGradientLine(screenP1, screenP2) {
  clearAllShapes();
  const rect = els.zoomViewport.getBoundingClientRect();
  const [x1, y1] = [screenP1[0] - rect.left, screenP1[1] - rect.top];
  const [x2, y2] = [screenP2[0] - rect.left, screenP2[1] - rect.top];
  els.maskLine.setAttribute("x1", x1);
  els.maskLine.setAttribute("y1", y1);
  els.maskLine.setAttribute("x2", x2);
  els.maskLine.setAttribute("y2", y2);
  els.maskLine.style.display = "block";
  els.maskLineStart.setAttribute("cx", x1);
  els.maskLineStart.setAttribute("cy", y1);
  els.maskLineStart.style.display = "block";
  els.maskLineEnd.setAttribute("cx", x2);
  els.maskLineEnd.setAttribute("cy", y2);
  els.maskLineEnd.style.display = "block";
  els.maskOverlay.style.display = "block";
}

export function showRadialEllipse(screenCenter, radiusXPx, radiusYPx) {
  clearAllShapes();
  const rect = els.zoomViewport.getBoundingClientRect();
  els.maskEllipse.setAttribute("cx", screenCenter[0] - rect.left);
  els.maskEllipse.setAttribute("cy", screenCenter[1] - rect.top);
  els.maskEllipse.setAttribute("rx", Math.max(0, radiusXPx));
  els.maskEllipse.setAttribute("ry", Math.max(0, radiusYPx));
  els.maskEllipse.style.display = "block";
  els.maskOverlay.style.display = "block";
}

// op type -> (op, imgRect) => void, one entry per mask shape.
const borderRenderers = {};
export function registerMaskBorderRenderer(opType, renderFn) {
  borderRenderers[opType] = renderFn;
}

// () => bool, OR'd together - true if ANY shape is currently mid-gesture.
const drawInProgressChecks = [];
export function registerDrawInProgressCheck(fn) {
  drawInProgressChecks.push(fn);
}

let activeMaskOpId = null;

export function setActiveMask(opId) {
  activeMaskOpId = opId;
  reprojectActiveMaskBorder();
}

export function reprojectActiveMaskBorder() {
  if (drawInProgressChecks.some(fn => fn())) return; // Lasso mid-trace owns the overlay right now
  if (isDraggingMaskShape) return; // a drag-based shape mid-drag owns the overlay right now
  if (!activeMaskOpId) { hideMaskOverlay(); return; }
  const op = state.ops.find(o => o.id === activeMaskOpId && o.type in borderRenderers);
  if (!op) { activeMaskOpId = null; hideMaskOverlay(); return; }
  const imgRect = els.previewImg.getBoundingClientRect();
  if (imgRect.width === 0 || imgRect.height === 0) { hideMaskOverlay(); return; }
  borderRenderers[op.type](op, imgRect);
}
