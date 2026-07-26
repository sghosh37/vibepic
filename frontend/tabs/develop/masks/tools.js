// Copyright (C) 2026 Suman Ghosh
// SPDX-License-Identifier: GPL-3.0-only

// Shared mask-tool arbitration: which shape's toolbar button is currently
// armed (at most one at a time), and the drag-gesture dispatch for
// press-drag-release shapes (Linear Gradient, Radial now; Brush in a later
// phase - Lasso is click-click, handled entirely within lasso.js itself
// since its gesture family differs: releasing the mouse mid-trace is a
// harmless no-op for Lasso, but for a drag-based shape mouseup is the
// significant commit/end-stroke event, so the two families can't share one
// "mid-gesture" flag - see develop/index.js's mousedown/mousemove/mouseup
// handlers for where that distinction actually matters).
//
// Lives in its own file (not masks/index.js) so shape modules can import
// from it - masks/index.js is the one file allowed to import FROM shape
// modules (to trigger their registration side effects), so shape modules
// must never import back from it, or that becomes a real cycle.
const toolHandlers = {}; // tool name -> { cancel: () => void }
const dragTools = {};    // tool name -> { onDragStart, onDragMove, onDragEnd }

export let activeMaskTool = null; // null | "lasso" | "gradient" | "radial" | (later: "brush")
export let isDraggingMaskShape = false; // true mid-drag for a press-drag-release shape (not Lasso)

// Lasso and every drag-based shape each register themselves here so
// activateMaskTool can cleanly cancel whichever OTHER tool was active,
// without this file needing to import from any of them.
export function registerMaskTool(name, { cancel }) {
  toolHandlers[name] = { cancel };
}

export function registerDragTool(name, handlers) {
  dragTools[name] = handlers;
  registerMaskTool(name, {
    cancel: () => {
      isDraggingMaskShape = false;
      handlers.onCancel();
    },
  });
}

// Call from a tool's own button-click handler right before activating
// itself - cancels whichever other tool was active, so exactly one is ever
// armed at a time.
export function activateMaskTool(name) {
  if (activeMaskTool && activeMaskTool !== name) toolHandlers[activeMaskTool].cancel();
  activeMaskTool = name;
}

export function deactivateMaskTool(name) {
  if (activeMaskTool === name) activeMaskTool = null;
}

// develop/index.js's shared mousedown/mousemove/mouseup handlers call
// these for any drag-based shape - they stay agnostic about which shape is
// actually active, or what a given shape's "drag ended" means (a full
// op-commit for Gradient, vs. "end one stroke, stay armed" for a future
// multi-stroke Brush) - that distinction lives entirely inside each
// shape's own onDragEnd.
export function startMaskShapeDrag(clientX, clientY) {
  if (!activeMaskTool || !dragTools[activeMaskTool]) return;
  // Idempotent: a real physical drag over #preview-img can trigger the
  // browser's own native image-drag machinery mid-gesture (confirmed via a
  // real user's console log - draggable="false" on the img is the primary
  // fix, but this guard is a cheap, permanent backstop for any browser/
  // input-device quirk that still slips an extra mousedown in before the
  // real mouseup). Without it, a spurious second mousedown here would
  // silently reset every drag-based shape's anchor point to wherever the
  // cursor currently is - often right next to the real mouseup - making a
  // perfectly good drag look "too short" and get rejected.
  if (isDraggingMaskShape) return;
  isDraggingMaskShape = true;
  dragTools[activeMaskTool].onDragStart(clientX, clientY);
}

export function trackMaskShapeMouseMove(clientX, clientY) {
  if (activeMaskTool && dragTools[activeMaskTool]) dragTools[activeMaskTool].onDragMove(clientX, clientY);
}

// Set right before a drag-based shape's onDragEnd runs, so lasso.js's
// "click away to deselect" handler can tell a genuine standalone click
// apart from the native "click" event the browser fires immediately after
// ANY mousedown+mouseup pair on the same element - including the one that
// just ended a Gradient/Radial drag. Without this, that trailing click was
// calling setActiveMask(null) and hiding the newly-drawn mask's border a
// moment after commitMaskOp had just shown it (a real bug: the mask itself
// commits correctly - it's only the border-visibility feedback that broke).
let justCommittedDragShape = false;

export function consumeJustCommittedDragShape() {
  const was = justCommittedDragShape;
  justCommittedDragShape = false;
  return was;
}

export function finishMaskShapeDrag(clientX, clientY) {
  if (activeMaskTool && dragTools[activeMaskTool]) {
    justCommittedDragShape = true;
    dragTools[activeMaskTool].onDragEnd(clientX, clientY);
  }
  isDraggingMaskShape = false;
}
