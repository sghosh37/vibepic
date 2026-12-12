// Copyright (C) 2026 Suman Ghosh
// SPDX-License-Identifier: GPL-3.0-only

// Range masks: select by brightness, or by a colour clicked on the photo,
// instead of drawing a shape. Both create the same op, "range_adjust".
import { state, els } from "../state.js";
import { commitMaskOp } from "./commit.js";
import { hideMaskOverlay } from "./overlay.js";
import { registerDragTool, activateMaskTool, deactivateMaskTool, activeMaskTool } from "./tools.js";
import { showRangeOverlay } from "./range-overlay.js";

const lumBtn = document.getElementById("range-lum-tool-btn");
const colorBtn = document.getElementById("range-color-tool-btn");

const NEUTRAL_TONE = {
  exposure_stops: 0, contrast_amount: 0, saturation_amount: 0,
  temp_shift: 0, tint_shift: 0, shadow_lift: 0, highlight_recovery: 0,
  sharpen_amount: 0, brightness: 0, color_bands: [],
};

async function addRangeMask(selection) {
  try {
    const data = await commitMaskOp("range_adjust", { ...selection, invert: false, ...NEUTRAL_TONE }, "Mask: Range");
    // A new mask changes nothing yet, so show what it selected.
    showRangeOverlay(data.ops[data.ops.length - 1].id);
    const box = els.masksBody.querySelector(".mask-item.open .show-selection-checkbox");
    if (box) box.checked = true;
  } catch (e) {
    alert("Couldn't add mask: " + e.message);
  }
}

function setColorModeActive(active) {
  colorBtn.classList.toggle("active", active);
  els.zoomViewport.classList.toggle("selecting", active);
  els.maskHint.style.display = active ? "block" : "none";
  if (active) els.maskHint.textContent = "Click the colour you want on the photo";
}

// Average a small patch of the on-screen preview and return [hue 0-360, saturation 0-1].
function sampleHue(clientX, clientY) {
  const img = els.previewImg;
  const rect = img.getBoundingClientRect();
  const x = (clientX - rect.left) / rect.width * img.naturalWidth;
  const y = (clientY - rect.top) / rect.height * img.naturalHeight;
  if (x < 0 || y < 0 || x >= img.naturalWidth || y >= img.naturalHeight) return null;
  const canvas = document.createElement("canvas");
  canvas.width = canvas.height = 5;
  const ctx = canvas.getContext("2d");
  ctx.drawImage(img, x - 2, y - 2, 5, 5, 0, 0, 5, 5);
  const data = ctx.getImageData(0, 0, 5, 5).data;
  let r = 0, g = 0, b = 0;
  for (let i = 0; i < data.length; i += 4) { r += data[i]; g += data[i + 1]; b += data[i + 2]; }
  const max = Math.max(r, g, b), min = Math.min(r, g, b), d = max - min;
  if (max === 0) return [0, 0];
  let hue = 0;
  if (d > 0) {
    if (max === r) hue = ((g - b) / d + 6) % 6;
    else if (max === g) hue = (b - r) / d + 2;
    else hue = (r - g) / d + 4;
  }
  return [Math.round(hue * 60) % 360, d / max];
}

async function onDragEnd(clientX, clientY) {
  const sample = sampleHue(clientX, clientY);
  if (!sample) return;
  if (sample[1] < 0.12) {
    els.maskHint.textContent = "That spot is nearly grey - click a more colourful one, or use Brightness";
    return;
  }
  setColorModeActive(false);
  deactivateMaskTool("range-color");
  await addRangeMask({ lum_min: 0, lum_max: 100, softness: 10, hue_deg: sample[0], hue_width: 40 });
}

registerDragTool("range-color", {
  onDragStart() {}, onDragMove() {}, onDragEnd,
  onCancel() { setColorModeActive(false); },
});

colorBtn.addEventListener("click", () => {
  if (!state.loaded) return;
  if (activeMaskTool === "range-color") {
    deactivateMaskTool("range-color");
    setColorModeActive(false);
  } else {
    hideMaskOverlay();
    activateMaskTool("range-color");
    setColorModeActive(true);
  }
});

// Starts on the bright end, the usual reason to reach for it (taming highlights).
lumBtn.addEventListener("click", () => {
  if (!state.loaded) return;
  addRangeMask({ lum_min: 70, lum_max: 100, softness: 10, hue_deg: null, hue_width: 40 });
});
