// Copyright (C) 2026 Suman Ghosh
// SPDX-License-Identifier: GPL-3.0-only

// Linear Gradient: drag a line across the photo. The adjustment fades
// smoothly from none at the drag's start point to full strength at its end
// point - drag length is the fade distance (short drag = sharp edge, long
// drag = gradual), and drag direction fully encodes which side is
// adjusted, so there's no separate invert flag (see
// backend/engine/ops.py's linear_gradient_adjust - dragging the other way
// produces the exact algebraic inverse mask). Genuine press-drag-release
// painting, unlike Lasso's click-to-start/click-to-end - the expected,
// intuitive convention for a drag gesture. Registers itself as a drag tool
// with masks/tools.js, which owns the actual mousedown/mousemove/mouseup
// dispatch (shared with Lasso and Radial, and in a later phase Brush) - see
// develop/index.js for where that arbitration happens.
import { state, els } from "../state.js";
import { commitMaskOp } from "./commit.js";
import { hideMaskOverlay, showGradientLine, registerMaskBorderRenderer, reprojectActiveMaskBorder } from "./overlay.js";
import { registerDragTool, activateMaskTool, deactivateMaskTool, activeMaskTool } from "./tools.js";

let dragStart = null; // [clientX, clientY] | null - the drag's start point, in screen pixels

function setGradientModeActive(active) {
  els.gradientToolBtn.classList.toggle("active", active);
  els.zoomViewport.classList.toggle("selecting", active);
  els.maskHint.style.display = active ? "block" : "none";
  if (active) {
    els.maskHint.textContent = "Drag across the photo, from where the effect should be weakest to where it should be strongest";
  }
}

function onDragStart(clientX, clientY) {
  dragStart = [clientX, clientY];
  showGradientLine(dragStart, dragStart);
}

function onDragMove(clientX, clientY) {
  if (!dragStart) return;
  showGradientLine(dragStart, [clientX, clientY]);
}

async function onDragEnd(clientX, clientY) {
  const start = dragStart;
  dragStart = null;
  if (!start) return;

  const rect = els.previewImg.getBoundingClientRect();
  if (rect.width === 0 || rect.height === 0) {
    setGradientModeActive(false);
    deactivateMaskTool("gradient");
    hideMaskOverlay();
    return;
  }
  const toPct = (clientVal, origin, size) => Math.min(100, Math.max(0, (clientVal - origin) / size * 100));
  const point1 = [toPct(start[0], rect.left, rect.width), toPct(start[1], rect.top, rect.height)];
  const point2 = [toPct(clientX, rect.left, rect.width), toPct(clientY, rect.top, rect.height)];

  // A near-zero-length drag (a stray click/tap) has no defined direction -
  // stay armed so the user can just try again, matching Lasso's "too
  // small, try again" convention rather than silently discarding it.
  const dx = point2[0] - point1[0], dy = point2[1] - point1[1];
  if (Math.hypot(dx, dy) < 1) {
    hideMaskOverlay();
    els.maskHint.textContent = "That drag was too short - try dragging a longer line across the photo";
    return;
  }

  setGradientModeActive(false);
  deactivateMaskTool("gradient");
  try {
    await commitMaskOp("linear_gradient_adjust", {
      point1, point2,
      exposure_stops: 0, contrast_amount: 0, saturation_amount: 0,
      temp_shift: 0, tint_shift: 0, shadow_lift: 0, highlight_recovery: 0,
      sharpen_amount: 0, brightness: 40, color_bands: [],
    }, "Mask: Gradient");
  } catch (e) {
    alert("Couldn't add mask: " + e.message);
  }
}

function onCancel() {
  dragStart = null;
  setGradientModeActive(false);
  hideMaskOverlay();
}

registerMaskBorderRenderer("linear_gradient_adjust", (op, imgRect) => {
  const [p1Pct, p2Pct] = [op.params.point1, op.params.point2];
  const screenP1 = [imgRect.left + (p1Pct[0] / 100) * imgRect.width, imgRect.top + (p1Pct[1] / 100) * imgRect.height];
  const screenP2 = [imgRect.left + (p2Pct[0] / 100) * imgRect.width, imgRect.top + (p2Pct[1] / 100) * imgRect.height];
  showGradientLine(screenP1, screenP2);
});
registerDragTool("gradient", { onDragStart, onDragMove, onDragEnd, onCancel });

els.gradientToolBtn.addEventListener("click", () => {
  if (!state.loaded) return;
  if (activeMaskTool === "gradient") {
    deactivateMaskTool("gradient");
    setGradientModeActive(false);
    reprojectActiveMaskBorder(); // restore whichever mask's border was showing before
  } else {
    hideMaskOverlay(); // clear any previously-shown border before drawing a new one
    activateMaskTool("gradient");
    setGradientModeActive(true);
  }
});
