// Copyright (C) 2026 Suman Ghosh
// SPDX-License-Identifier: GPL-3.0-only

// Skin & Lips: heuristic region masks detected once per opened photo (see
// the call sites of loadSkinRegions - library.js's open-photo handler,
// bootstrap.js's restore, and develop/index.js's Browse Photo handler).
import { els, applyLightweightUpdate } from "./state.js";
import { API, post } from "../../core/api.js";
import { updateTrackFill } from "../../core/utils.js";

const SKIN_PARAM_LABELS = {
  warmth: "Warmth",
  tint: "Tint",
  brightness: "Brightness",
  saturation_delta: "Saturation",
  strength: "Strength",
};
const SKIN_PARAM_DEFAULTS = {
  warmth: 0,
  tint: 0,
  brightness: 0,
  saturation_delta: 0,
  strength: 70,
};
let skinRegions = [];
let selectedSkinRegionId = null;
let skinDebounceTimer = null;

function renderSkinRegions(regions) {
  skinRegions = regions || [];
  els.skinRegionsBody.innerHTML = "";
  if (skinRegions.length === 0) {
    els.skinRegionsBody.innerHTML = '<div class="color-bands-empty">No skin or lips detected</div>';
    selectedSkinRegionId = null;
    return;
  }

  if (!selectedSkinRegionId || !skinRegions.some(r => r.id === selectedSkinRegionId)) {
    selectedSkinRegionId = skinRegions[0].id;
  }

  const summary = document.createElement("div");
  summary.className = "skin-region-summary";
  const personCount = skinRegions.filter(r => r.group === "person" && r.kind === "skin").length;
  const lipCount = skinRegions.filter(r => r.group === "person" && r.kind === "lips").length;
  summary.textContent = `${personCount} skin region${personCount === 1 ? "" : "s"}${lipCount ? `, ${lipCount} lip region${lipCount === 1 ? "" : "s"}` : ""}`;
  els.skinRegionsBody.appendChild(summary);

  const select = document.createElement("select");
  select.className = "skin-target-select";
  skinRegions.forEach(region => {
    const opt = document.createElement("option");
    opt.value = region.id;
    opt.textContent = region.label;
    select.appendChild(opt);
  });
  select.value = selectedSkinRegionId;
  select.addEventListener("change", () => {
    selectedSkinRegionId = select.value;
    renderSkinRegions(skinRegions);
  });
  els.skinRegionsBody.appendChild(select);

  const selected = skinRegions.find(r => r.id === selectedSkinRegionId);
  const params = { ...SKIN_PARAM_DEFAULTS, ...(selected ? selected.params : {}) };
  Object.keys(SKIN_PARAM_LABELS).forEach(key => {
    const row = document.createElement("div");
    row.className = "slider-row";
    row.dataset.field = key;
    const min = key === "strength" ? 0 : -100;
    const max = 100;
    const value = Number(params[key] ?? SKIN_PARAM_DEFAULTS[key]);
    row.innerHTML = `
      <label>${SKIN_PARAM_LABELS[key]}</label>
      <input type="range" min="${min}" max="${max}" step="1" value="${value}" />
      <input type="number" class="val-input" min="${min}" max="${max}" step="1" value="${value}" />`;
    els.skinRegionsBody.appendChild(row);

    const rangeInput = row.querySelector('input[type=range]');
    const valInput = row.querySelector('input[type=number]');
    const label = row.querySelector("label");
    updateTrackFill(rangeInput);

    const commit = (rawValue) => {
      const clamped = Math.min(max, Math.max(min, rawValue));
      rangeInput.value = clamped;
      valInput.value = clamped.toFixed(0);
      updateTrackFill(rangeInput);
      commitSkinRegion();
    };
    rangeInput.addEventListener("input", () => commit(parseFloat(rangeInput.value)));
    valInput.addEventListener("change", () => {
      const parsed = parseFloat(valInput.value);
      if (Number.isNaN(parsed)) { valInput.value = rangeInput.value; return; }
      commit(parsed);
    });
    valInput.addEventListener("keydown", e => { if (e.key === "Enter") valInput.blur(); });
    label.title = key === "strength" ? "Click to reset to 70" : "Click to reset";
    label.addEventListener("click", () => commit(SKIN_PARAM_DEFAULTS[key]));
  });

  const actions = document.createElement("div");
  actions.className = "skin-actions";
  actions.innerHTML = '<button type="button">Reset Target</button>';
  actions.querySelector("button").addEventListener("click", () => {
    els.skinRegionsBody.querySelectorAll(".slider-row").forEach(row => {
      const key = row.dataset.field;
      const value = SKIN_PARAM_DEFAULTS[key];
      const rangeInput = row.querySelector('input[type=range]');
      const valInput = row.querySelector('input[type=number]');
      rangeInput.value = value;
      valInput.value = value;
      updateTrackFill(rangeInput);
    });
    commitSkinRegion();
  });
  els.skinRegionsBody.appendChild(actions);
}

function gatherSkinParams() {
  const params = {};
  els.skinRegionsBody.querySelectorAll(".slider-row").forEach(row => {
    params[row.dataset.field] = parseFloat(row.querySelector('input[type=range]').value);
  });
  return params;
}

function commitSkinRegion() {
  if (!selectedSkinRegionId) return;
  clearTimeout(skinDebounceTimer);
  skinDebounceTimer = setTimeout(async () => {
    const data = await post("/api/skin_regions/adjust", {
      region_id: selectedSkinRegionId,
      params: gatherSkinParams(),
    });
    applyLightweightUpdate(data);
    await loadSkinRegions();
  }, 140);
}

export async function loadSkinRegions() {
  els.skinRegionsBody.innerHTML = '<div class="color-bands-empty">Detecting skin and lips...</div>';
  try {
    const data = await (await fetch(API + "/api/skin_regions")).json();
    renderSkinRegions(data.regions);
  } catch (e) {
    els.skinRegionsBody.innerHTML = '<div class="color-bands-empty">Couldn\'t detect skin or lips</div>';
  }
}

export function resetSkinState() {
  selectedSkinRegionId = null;
  skinRegions = [];
  els.skinRegionsBody.innerHTML = '<div class="color-bands-empty">Open a photo to detect skin and lips</div>';
}
