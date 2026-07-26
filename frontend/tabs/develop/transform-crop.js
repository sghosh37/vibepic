// Copyright (C) 2026 Suman Ghosh
// SPDX-License-Identifier: GPL-3.0-only

import { els, applyLightweightUpdate } from "./state.js";
import { post } from "../../core/api.js";
import { updateTrackFill } from "../../core/utils.js";

// --- transform: 7 co-dependent params gathered and sent together on every
// change, unlike the 2-param "partner" pattern above (mirrors how Color
// Mixer's renderColorBands also needs its own wiring for the same reason) ---
const transformSliderRows = els.sliders.filter(r => r.dataset.op === "transform");
let transformDebounceTimer = null;

function gatherTransformParams() {
  const params = {};
  transformSliderRows.forEach(row => {
    params[row.dataset.param] = parseFloat(row.querySelector('input[type=range]').value);
  });
  return params;
}

function commitTransform() {
  clearTimeout(transformDebounceTimer);
  transformDebounceTimer = setTimeout(async () => {
    const data = await post("/api/adjust", { type: "transform", params: gatherTransformParams() });
    applyLightweightUpdate(data);
  }, 120);
}

transformSliderRows.forEach(row => {
  const rangeInput = row.querySelector('input[type=range]');
  const valInput = row.querySelector('input[type=number]');

  function updateRowDisplay(value) {
    const min = parseFloat(rangeInput.min), max = parseFloat(rangeInput.max);
    const clamped = Math.min(max, Math.max(min, value));
    rangeInput.value = clamped;
    valInput.value = clamped.toFixed(row.dataset.param === "rotate_deg" ? 1 : 0);
    updateTrackFill(rangeInput);
    return clamped;
  }

  rangeInput.addEventListener("input", () => {
    updateRowDisplay(parseFloat(rangeInput.value));
    commitTransform();
  });
  valInput.addEventListener("change", () => {
    const parsed = parseFloat(valInput.value);
    if (Number.isNaN(parsed)) { valInput.value = rangeInput.value; return; }
    updateRowDisplay(parsed);
    commitTransform();
  });
  valInput.addEventListener("keydown", e => { if (e.key === "Enter") valInput.blur(); });

  // Scale: scroll to adjust, matching the image zoom's own scroll-up-to-increase convention.
  if (row.dataset.param === "scale") {
    const SCALE_WHEEL_STEP = 2;
    row.addEventListener("wheel", (e) => {
      e.preventDefault();
      const current = parseFloat(rangeInput.value);
      const delta = e.deltaY < 0 ? SCALE_WHEEL_STEP : -SCALE_WHEEL_STEP;
      updateRowDisplay(current + delta);
      commitTransform();
    }, { passive: false });
  }

  const label = row.querySelector("label");
  label.title = "Click to reset";
  label.addEventListener("click", () => { updateRowDisplay(0); commitTransform(); });
});

// --- crop: four margins gathered together so adjusting one side preserves the
// others already set on the same crop op ---
const cropSliderRows = els.sliders.filter(r => r.dataset.op === "crop");
let cropDebounceTimer = null;

function gatherCropParams() {
  const params = {};
  cropSliderRows.forEach(row => {
    params[row.dataset.param] = parseFloat(row.querySelector('input[type=range]').value);
  });
  return params;
}

function commitCrop() {
  clearTimeout(cropDebounceTimer);
  cropDebounceTimer = setTimeout(async () => {
    const data = await post("/api/adjust", { type: "crop", params: gatherCropParams() });
    applyLightweightUpdate(data);
  }, 120);
}

cropSliderRows.forEach(row => {
  const rangeInput = row.querySelector('input[type=range]');
  const valInput = row.querySelector('input[type=number]');

  function updateRowDisplay(value) {
    const min = parseFloat(rangeInput.min), max = parseFloat(rangeInput.max);
    const clamped = Math.min(max, Math.max(min, value));
    rangeInput.value = clamped;
    valInput.value = clamped.toFixed(0);
    updateTrackFill(rangeInput);
    return clamped;
  }

  rangeInput.addEventListener("input", () => {
    updateRowDisplay(parseFloat(rangeInput.value));
    commitCrop();
  });
  valInput.addEventListener("change", () => {
    const parsed = parseFloat(valInput.value);
    if (Number.isNaN(parsed)) { valInput.value = rangeInput.value; return; }
    updateRowDisplay(parsed);
    commitCrop();
  });
  valInput.addEventListener("keydown", e => { if (e.key === "Enter") valInput.blur(); });
  const label = row.querySelector("label");
  label.title = "Click to reset";
  label.addEventListener("click", () => { updateRowDisplay(0); commitCrop(); });
});
