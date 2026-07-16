// Shared SVG mask-overlay management: the #mask-overlay/#mask-polygon
// elements show either (a) a live in-progress preview while a shape is
// being drawn, or (b) a committed mask's persistent border - never both at
// once, since you can't be mid-draw and looking at a different mask's
// border simultaneously. Each shape module (lasso.js now; radial/gradient/
// brush.js in later phases) calls the raw show* primitives below directly
// while IT ITSELF is mid-gesture (only the active shape ever does this),
// and registers a border-renderer via registerMaskBorderRenderer so
// reprojectActiveMaskBorder() can redraw whichever op is active without
// importing from every shape module - mirrors state.js's
// registerPanelRefresh pub-sub pattern, for the same reason: avoids a
// cross-module import cycle (shape modules import FROM this file, never
// the other way around).
import { state, els } from "../state.js";

export function hideMaskOverlay() {
  els.maskOverlay.style.display = "none";
  els.maskPolygon.setAttribute("points", "");
}

export function showLassoPolygon(screenPoints) {
  const rect = els.zoomViewport.getBoundingClientRect();
  const pointsStr = screenPoints.map(([x, y]) => `${x - rect.left},${y - rect.top}`).join(" ");
  els.maskPolygon.setAttribute("points", pointsStr);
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
  if (drawInProgressChecks.some(fn => fn())) return; // an in-progress draw owns the overlay right now
  if (!activeMaskOpId) { hideMaskOverlay(); return; }
  const op = state.ops.find(o => o.id === activeMaskOpId && o.type in borderRenderers);
  if (!op) { activeMaskOpId = null; hideMaskOverlay(); return; }
  const imgRect = els.previewImg.getBoundingClientRect();
  if (imgRect.width === 0 || imgRect.height === 0) { hideMaskOverlay(); return; }
  borderRenderers[op.type](op, imgRect);
}
