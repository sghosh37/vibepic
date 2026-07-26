// Copyright (C) 2026 Suman Ghosh
// SPDX-License-Identifier: GPL-3.0-only

// Lasso: freehand selection mode (like Photoshop's lasso tool). Click-to-
// start / click-to-end - no need to hold the mouse button down while
// tracing, you just move the mouse freely between the two clicks. This is
// a genuinely different gesture family from the other mask shapes (which
// are press-drag-release, arbitrated centrally in masks/tools.js) - Lasso
// arbitrates its own on/off state directly via activateMaskTool/
// deactivateMaskTool instead, since releasing the mouse mid-trace is a
// harmless no-op for Lasso (unlike a drag-based shape, where mouseup is
// the significant commit event). Coexists with the pan-drag and the other
// mask shapes' drag gestures in develop/index.js on the same
// #zoom-viewport - see there for how mousedown/mousemove/mouseup arbitrate
// between all of them. The live preview polygon is tracked in screen
// pixels relative to #zoom-viewport; the final shape is converted to
// image-fraction percentages once, on the closing click, via previewImg's
// getBoundingClientRect() - which already reflects the current CSS
// translate()/scale() transform, so a lasso drawn while zoomed in still
// maps to the correct percentage of the original image content.
//
// Once a mask exists, its outline stays visible on the canvas (not just
// during the drag) so you can see exactly what a control affects while
// adjusting it - "the active mask". Only one is shown at a time; it's
// whichever was most recently drawn, or whichever item's sliders you're
// currently hovering in the Masks panel below - see overlay.js.
import { state, els } from "../state.js";
import { commitMaskOp } from "./commit.js";
import {
  showLassoPolygon, hideMaskOverlay, registerMaskBorderRenderer,
  registerDrawInProgressCheck, reprojectActiveMaskBorder, setActiveMask,
} from "./overlay.js";
import {
  registerMaskTool, activateMaskTool, deactivateMaskTool, activeMaskTool,
  consumeJustCommittedDragShape,
} from "./tools.js";

export let isDraggingSelection = false; // mid-trace right now (between the first and second click)
let lassoPoints = [];
const LASSO_MIN_POINT_DIST = 4; // px, screen space - throttles recorded points

function setSelectionModeActive(active) {
  els.lassoToolBtn.classList.toggle("active", active);
  els.zoomViewport.classList.toggle("selecting", active);
  els.maskHint.style.display = active ? "block" : "none";
  if (active) els.maskHint.textContent = "Click on the photo to start tracing your selection";
}

function clearInProgressLasso() {
  isDraggingSelection = false;
  lassoPoints = [];
}

function cancelLassoDraw() {
  clearInProgressLasso();
  setSelectionModeActive(false);
  deactivateMaskTool("lasso");
}

async function finishLassoSelection(endClientX, endClientY) {
  const last = lassoPoints[lassoPoints.length - 1];
  if (!last || last[0] !== endClientX || last[1] !== endClientY) lassoPoints.push([endClientX, endClientY]);
  const rawPoints = lassoPoints.slice();
  clearInProgressLasso();

  const rect = els.previewImg.getBoundingClientRect();
  if (rect.width === 0 || rect.height === 0) { cancelLassoDraw(); hideMaskOverlay(); return; }
  const toPct = (clientVal, origin, size) => Math.min(100, Math.max(0, (clientVal - origin) / size * 100));
  const points = rawPoints.map(([x, y]) => [toPct(x, rect.left, rect.width), toPct(y, rect.top, rect.height)]);

  // A stray click/tap (too few points, or a near-zero-area path) shouldn't
  // create an invisible no-op mask - stay in draw mode so the user can just
  // try again.
  const xs = points.map(p => p[0]), ys = points.map(p => p[1]);
  const bboxW = points.length ? Math.max(...xs) - Math.min(...xs) : 0;
  const bboxH = points.length ? Math.max(...ys) - Math.min(...ys) : 0;
  if (points.length < 3 || bboxW < 1 || bboxH < 1) {
    hideMaskOverlay();
    els.maskHint.textContent = "That selection was too small - click on the photo to start again";
    return;
  }

  setSelectionModeActive(false);
  deactivateMaskTool("lasso");
  try {
    await commitMaskOp("local_adjust", {
      points, feather: 15,
      exposure_stops: 0, contrast_amount: 0, saturation_amount: 0,
      temp_shift: 0, tint_shift: 0, shadow_lift: 0, highlight_recovery: 0,
      sharpen_amount: 0, brightness: 40, color_bands: [],
    }, "Mask: Lasso");
  } catch (e) {
    alert("Couldn't add mask: " + e.message);
  }
}

// Called from develop/index.js's shared window "mousemove" handler while
// isDraggingSelection is true.
export function trackLassoMouseMove(clientX, clientY) {
  const last = lassoPoints[lassoPoints.length - 1];
  if (Math.hypot(clientX - last[0], clientY - last[1]) > LASSO_MIN_POINT_DIST) {
    lassoPoints.push([clientX, clientY]);
    showLassoPolygon(lassoPoints);
  }
}

registerMaskBorderRenderer("local_adjust", (op, imgRect) => {
  const screenPoints = op.params.points.map(([xPct, yPct]) => [
    imgRect.left + (xPct / 100) * imgRect.width,
    imgRect.top + (yPct / 100) * imgRect.height,
  ]);
  showLassoPolygon(screenPoints);
});
registerDrawInProgressCheck(() => isDraggingSelection);
registerMaskTool("lasso", { cancel: cancelLassoDraw });

els.lassoToolBtn.addEventListener("click", () => {
  if (!state.loaded) return;
  if (activeMaskTool === "lasso") {
    cancelLassoDraw();
    reprojectActiveMaskBorder(); // restore whichever mask's border was showing before
  } else {
    hideMaskOverlay(); // clear any previously-shown border before drawing a new one
    activateMaskTool("lasso");
    setSelectionModeActive(true);
  }
});

window.addEventListener("keydown", (e) => {
  if (e.key === "Escape" && activeMaskTool === "lasso") {
    cancelLassoDraw();
    reprojectActiveMaskBorder();
  }
});
window.addEventListener("blur", () => {
  if (isDraggingSelection) clearInProgressLasso();
  if (activeMaskTool === "lasso") { cancelLassoDraw(); reprojectActiveMaskBorder(); }
});

els.zoomViewport.addEventListener("click", (e) => {
  if (activeMaskTool !== "lasso" || !state.loaded) {
    // Not drawing - clicking the photo just deselects the active mask's
    // outline (the edit itself is untouched, only the visual boundary goes
    // away), same "click away to deselect" convention most editors use.
    // EXCEPT when this click is the native "click" event the browser fires
    // right after any mousedown+mouseup pair - including the one that just
    // ended a Gradient/Radial drag - which would otherwise immediately
    // hide the border commitMaskOp just showed for the mask that drag
    // created.
    if (!consumeJustCommittedDragShape()) setActiveMask(null);
    return;
  }
  if (!isDraggingSelection) {
    // first click: start tracing - no need to hold the button down
    isDraggingSelection = true;
    lassoPoints = [[e.clientX, e.clientY]];
    showLassoPolygon(lassoPoints);
    els.maskHint.textContent = "Move the mouse to trace the shape, then click again to finish";
  } else {
    // second click: close the shape
    finishLassoSelection(e.clientX, e.clientY);
  }
});
