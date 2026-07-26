// Copyright (C) 2026 Suman Ghosh
// SPDX-License-Identifier: GPL-3.0-only

// Main-panel Color Mixer: detected once per photo (see the call sites of
// loadColorBands - library.js's open-photo handler, bootstrap.js's restore,
// and develop/index.js's Browse Photo handler), not re-run on every edit, so
// the set of available bands stays stable while you work on a photo instead
// of shifting around as you adjust saturation. Not registered via
// registerPanelRefresh - it's detected once, not refreshed on every mutation.
import { els, applyLightweightUpdate } from "./state.js";
import { API, post } from "../../core/api.js";
import { escapeHtml, updateTrackFill } from "../../core/utils.js";

let colorMixerDebounceTimer = null;

function renderColorBands(bands) {
  els.colorMixerBody.innerHTML = "";
  if (!bands || bands.length === 0) {
    els.colorMixerBody.innerHTML = '<div class="color-bands-empty">No distinct colors detected in this photo</div>';
    return;
  }
  bands.forEach(band => {
    const group = document.createElement("div");
    group.className = "color-band-group";
    group.innerHTML = `
      <div class="color-band-head">
        <div class="color-band-swatch" style="background: hsl(${band.hue_deg}, 70%, 50%)"></div>
        <div class="color-band-name">${escapeHtml(band.name)}</div>
      </div>
      <div class="slider-row" data-hue="${band.hue_deg}" data-band-name="${escapeHtml(band.name)}" data-field="saturation_delta">
        <label>Saturation</label>
        <input type="range" min="-100" max="100" step="1" value="${band.saturation_delta}" />
        <input type="number" class="val-input" min="-100" max="100" step="1" value="${band.saturation_delta}" />
      </div>
      <div class="slider-row" data-hue="${band.hue_deg}" data-band-name="${escapeHtml(band.name)}" data-field="luminance_delta">
        <label>Luminance</label>
        <input type="range" min="-100" max="100" step="1" value="${band.luminance_delta}" />
        <input type="number" class="val-input" min="-100" max="100" step="1" value="${band.luminance_delta}" />
      </div>`;
    els.colorMixerBody.appendChild(group);

    group.querySelectorAll(".slider-row").forEach(row => {
      const rangeInput = row.querySelector('input[type=range]');
      const valInput = row.querySelector('input[type=number]');
      const label = row.querySelector('label');
      updateTrackFill(rangeInput);

      const commit = (value) => {
        const min = parseFloat(rangeInput.min), max = parseFloat(rangeInput.max);
        const clamped = Math.min(max, Math.max(min, value));
        rangeInput.value = clamped;
        valInput.value = clamped.toFixed(0);
        updateTrackFill(rangeInput);

        clearTimeout(colorMixerDebounceTimer);
        colorMixerDebounceTimer = setTimeout(async () => {
          const partner = group.querySelector(`.slider-row[data-field="${row.dataset.field === "saturation_delta" ? "luminance_delta" : "saturation_delta"}"]`);
          const body = {
            hue_deg: parseInt(row.dataset.hue, 10),
            band_name: row.dataset.bandName,
            saturation_delta: 0, luminance_delta: 0,
          };
          body[row.dataset.field] = clamped;
          body[partner.dataset.field] = parseFloat(partner.querySelector('input[type=range]').value);
          const data = await post("/api/color_bands/adjust", body);
          applyLightweightUpdate(data);
        }, 120);
      };

      rangeInput.addEventListener("input", () => commit(parseFloat(rangeInput.value)));
      valInput.addEventListener("change", () => {
        const parsed = parseFloat(valInput.value);
        if (Number.isNaN(parsed)) { valInput.value = rangeInput.value; return; }
        commit(parsed);
      });
      valInput.addEventListener("keydown", e => { if (e.key === "Enter") valInput.blur(); });
      label.title = "Click to reset";
      label.addEventListener("click", () => commit(0));
    });
  });
}

export async function loadColorBands() {
  try {
    const data = await (await fetch(API + "/api/color_bands")).json();
    renderColorBands(data.bands);
  } catch (e) {
    els.colorMixerBody.innerHTML = '<div class="color-bands-empty">Couldn\'t analyze colors</div>';
  }
}
