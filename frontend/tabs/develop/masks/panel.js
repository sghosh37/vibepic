// Copyright (C) 2026 Suman Ghosh
// SPDX-License-Identifier: GPL-3.0-only

// Generalized per-op-id panel for every mask shape (Lasso, Linear Gradient,
// Radial now; Brush in a later phase). Each drawn mask is its own independent,
// removable op (not a singleton slider) - reuses /api/op/add (creation,
// from each shape's own draw module), /api/op/update (this panel's
// controls), and /api/op/remove (same as the History panel's "remove"
// button). Mirrors the main panel's own Exposure/Contrast/Shadows/
// Highlights/Temp/Tint/Saturation/Sharpen controls (same ranges/steps),
// plus an extra "Recover Shadows" control with no main-panel equivalent,
// confined to the mask.
import { state, els, applyState, applyLightweightUpdate, registerPanelRefresh } from "../state.js";
import { post } from "../../../core/api.js";
import { escapeHtml, updateTrackFill } from "../../../core/utils.js";
import { setActiveMask, reprojectActiveMaskBorder } from "./overlay.js";
import { shownRangeOpId, showRangeOverlay, refreshRangeOverlay } from "./range-overlay.js";

// Per-shape display config - a new shape needs an entry here, not new
// render code in this file. hasInvert (Radial) adds an "adjust outside
// instead" checkbox above the tone sliders.
export const SHAPE_CONFIG = {
  local_adjust: { itemLabel: "Selection" },
  linear_gradient_adjust: { itemLabel: "Gradient" },
  radial_adjust: { itemLabel: "Radial", hasInvert: true },
  range_adjust: { itemLabel: "Range", hasInvert: true, hasRange: true },
};

// The selection controls of a Range mask. `reset` is what clicking the label restores.
const RANGE_PARAM_DEFS = [
  { key: "lum_min", label: "From", min: 0, max: 100, step: 1, decimals: 0, reset: 0 },
  { key: "lum_max", label: "To", min: 0, max: 100, step: 1, decimals: 0, reset: 100 },
  { key: "softness", label: "Softness", min: 0, max: 50, step: 1, decimals: 0, reset: 10 },
];
const RANGE_COLOR_DEFS = [
  { key: "hue_deg", label: "Hue", min: 0, max: 359, step: 1, decimals: 0, reset: null },
  { key: "hue_width", label: "Hue Width", min: 5, max: 120, step: 1, decimals: 0, reset: 40 },
];

const MASK_PARAM_DEFS = [
  { key: "exposure_stops", label: "Exposure", min: -3, max: 3, step: 0.05, decimals: 2 },
  { key: "contrast_amount", label: "Contrast", min: -100, max: 100, step: 1, decimals: 0 },
  { key: "shadow_lift", label: "Shadows", min: -100, max: 100, step: 1, decimals: 0 },
  { key: "highlight_recovery", label: "Highlights", min: -100, max: 100, step: 1, decimals: 0 },
  { key: "temp_shift", label: "Temp", min: -100, max: 100, step: 1, decimals: 0 },
  { key: "tint_shift", label: "Tint", min: -100, max: 100, step: 1, decimals: 0 },
  { key: "saturation_amount", label: "Saturation", min: -100, max: 100, step: 1, decimals: 0 },
  { key: "sharpen_amount", label: "Sharpen", min: 0, max: 100, step: 1, decimals: 0 },
  { key: "brightness", label: "Recover Shadows", min: -100, max: 100, step: 1, decimals: 0 },
];

// Per-mask detected color bands, keyed by op id. renderMaskItems rebuilds
// every item from scratch on every applyState() call (op add/remove, photo
// load, metadata save...), so without this cache a 3rd drawn mask would
// silently re-fetch and re-render bands for the 1st and 2nd too.
const maskColorBandsCache = {};

// Which mask's controls are expanded - at most one at a time (mutual
// exclusivity, same convention as the top-level Light & Color/Skin & Lips/
// Masks/etc. collapsible sections, but scoped to just the items inside this
// panel so expanding one mask never collapses the whole Masks section
// itself). knownMaskOpIds is the id set from the PREVIOUS render, used to
// detect "a mask was just created" (renderMaskItems only runs on
// structural changes - op add/remove/photo load/undo/redo - never on a
// plain slider commit, since it's registered without {lightweight: true}),
// so the newest mask auto-expands on creation but an in-place re-render
// from the user manually toggling a different item open doesn't fight
// their choice.
let expandedMaskOpId = null;
let knownMaskOpIds = new Set();

function renderMaskItems() {
  const ops = state.ops.filter(o => o.type in SHAPE_CONFIG);
  refreshRangeOverlay(); // the selection tint follows undo, removal and photo changes
  els.masksBody.innerHTML = "";
  if (ops.length === 0) {
    els.masksBody.innerHTML = '<div class="color-bands-empty">No masks yet</div>';
    expandedMaskOpId = null;
    knownMaskOpIds = new Set();
    return;
  }

  const currentIds = new Set(ops.map(o => o.id));
  if (ops.some(o => !knownMaskOpIds.has(o.id))) {
    // A mask was just created (add_op always appends, so the true newest
    // is the last entry, not necessarily whichever new id was found first).
    expandedMaskOpId = ops[ops.length - 1].id;
  } else if (expandedMaskOpId !== null && !currentIds.has(expandedMaskOpId)) {
    // The previously-expanded mask was just removed - fall back to the
    // newest remaining one rather than leaving everything collapsed.
    expandedMaskOpId = ops.length ? ops[ops.length - 1].id : null;
  }
  knownMaskOpIds = currentIds;

  // Newest first (matches the History panel's own "newest first"
  // convention), but numbered by stable creation order rather than current
  // display position, so an existing mask's label never changes just
  // because a newer one was added on top of it.
  const numbered = ops.map((op, i) => ({ op, number: i + 1 }));
  numbered.slice().reverse().forEach(({ op, number }) => {
    const cfg = SHAPE_CONFIG[op.type];
    const isExpanded = op.id === expandedMaskOpId;
    const item = document.createElement("div");
    item.className = "mask-item" + (isExpanded ? " open" : "");
    item.innerHTML = `
      <div class="mask-item-head">
        <div class="name">${cfg.itemLabel} ${number}</div>
        <span class="chevron">▾</span>
        <button class="del" type="button">remove</button>
      </div>
      <div class="mask-item-body">
        ${cfg.hasInvert ? '<label class="mask-invert-toggle"><input type="checkbox" class="invert-checkbox" /> Invert (adjust outside instead)</label>' : ""}
        ${cfg.hasRange ? '<label class="mask-invert-toggle"><input type="checkbox" class="show-selection-checkbox" /> Show selection</label>' : ""}
        <div class="mask-item-sliders"></div>
        <div class="section-label" style="margin-top:8px">Color Mixer</div>
        <div class="mask-color-mixer-body"></div>
      </div>`;
    els.masksBody.appendChild(item);
    const slidersBody = item.querySelector(".mask-item-sliders");
    const colorMixerBody = item.querySelector(".mask-color-mixer-body");
    const invertCheckbox = cfg.hasInvert ? item.querySelector(".invert-checkbox") : null;
    // Hovering an item's controls shows its boundary on the photo, so you can
    // see exactly what area a slider affects while adjusting it - works
    // regardless of expanded/collapsed state.
    item.addEventListener("mouseenter", () => setActiveMask(op.id));

    // Clicking the head toggles this mask's controls open/closed, closing
    // whichever other one was open (mutual exclusivity) - a full re-render
    // is simplest here since expandedMaskOpId is the single source of truth
    // every item's open/closed class is derived from.
    item.querySelector(".mask-item-head").addEventListener("click", (e) => {
      if (e.target.closest(".del")) return;
      expandedMaskOpId = isExpanded ? null : op.id;
      renderMaskItems();
    });

    // One shared debounce timer + a gather-from-DOM read for ALL controls in
    // this item (not a per-slider `{...op.params, x: v}` spread) - with 9
    // scalar sliders plus a variable-length color_bands list, spreading a JS
    // object captured at render time would let a control committed within
    // the same debounce window get silently overwritten by another's stale
    // value. Shape params (points/center+radii/strokes/...) are deliberately
    // NOT included here - they're never update_op_params'd after creation
    // for any mask shape, and /api/op/update merges rather than replaces,
    // so omitting them leaves them untouched on the server.
    //
    // color_bands is included ONLY once this item's bands have actually
    // loaded (bandsLoaded below) - band rows don't exist in the DOM until an
    // async fetch resolves, and omitting the key here (rather than sending
    // `[]`) is what stops an early edit to e.g. Exposure from wiping out a
    // previously-saved color_bands value before this item's own fetch has
    // had a chance to complete.
    const rangeDefs = !cfg.hasRange ? []
      : [...RANGE_PARAM_DEFS, ...(op.params.hue_deg === null || op.params.hue_deg === undefined ? [] : RANGE_COLOR_DEFS)];
    const paramDefs = [...rangeDefs, ...MASK_PARAM_DEFS];

    let itemDebounceTimer = null;
    let bandsLoaded = false;
    function gatherParams() {
      const params = {};
      if (invertCheckbox) params.invert = invertCheckbox.checked;
      paramDefs.forEach(def => {
        const row = slidersBody.querySelector(`[data-field="${def.key}"]`);
        params[def.key] = parseFloat(row.querySelector('input[type=range]').value);
      });
      if (bandsLoaded) {
        const bands = Array.from(colorMixerBody.querySelectorAll(".color-band-group")).map(group => ({
          hue_deg: parseInt(group.dataset.hue, 10),
          saturation_delta: parseFloat(group.querySelector('[data-field="saturation_delta"] input[type=range]').value),
          luminance_delta: parseFloat(group.querySelector('[data-field="luminance_delta"] input[type=range]').value),
        }));
        // Normalize an all-neutral band list back to [] (the canonical
        // "no color adjustments" representation the op is created with) -
        // otherwise the first commit after the async band-detection fetch
        // resolves would see color_bands go from [] to a structurally
        // different (but semantically identical, all-zero) list, diluting
        // the server's history-label diff to a generic one even when only
        // an unrelated slider (e.g. Exposure) actually changed.
        params.color_bands = bands.some(b => b.saturation_delta !== 0 || b.luminance_delta !== 0) ? bands : [];
      }
      return params;
    }
    function commit() {
      clearTimeout(itemDebounceTimer);
      itemDebounceTimer = setTimeout(async () => {
        const data = await post("/api/op/update", { id: op.id, params: gatherParams() });
        applyLightweightUpdate(data);
        refreshRangeOverlay();
      }, 120);
    }

    if (invertCheckbox) {
      invertCheckbox.checked = !!op.params.invert;
      invertCheckbox.addEventListener("change", commit);
    }

    paramDefs.forEach(def => {
      const row = document.createElement("div");
      row.className = "slider-row";
      row.dataset.field = def.key;
      const value = Number(op.params[def.key] ?? 0);
      row.innerHTML = `
        <label>${def.label}</label>
        <input type="range" min="${def.min}" max="${def.max}" step="${def.step}" value="${value}" />
        <input type="number" class="val-input" min="${def.min}" max="${def.max}" step="${def.step}" value="${value.toFixed(def.decimals)}" />`;
      slidersBody.appendChild(row);

      const rangeInput = row.querySelector('input[type=range]');
      const valInput = row.querySelector('input[type=number]');
      const label = row.querySelector("label");
      updateTrackFill(rangeInput);

      function updateRowDisplay(v) {
        const clamped = Math.min(def.max, Math.max(def.min, v));
        rangeInput.value = clamped;
        valInput.value = clamped.toFixed(def.decimals);
        updateTrackFill(rangeInput);
      }
      rangeInput.addEventListener("input", () => { updateRowDisplay(parseFloat(rangeInput.value)); commit(); });
      valInput.addEventListener("change", () => {
        const parsed = parseFloat(valInput.value);
        if (Number.isNaN(parsed)) { valInput.value = rangeInput.value; return; }
        updateRowDisplay(parsed);
        commit();
      });
      valInput.addEventListener("keydown", e => { if (e.key === "Enter") valInput.blur(); });
      label.title = "Click to reset";
      label.addEventListener("click", () => {
        const reset = def.reset === undefined ? 0 : def.reset;
        if (reset === null) return; // a picked hue has no default to go back to
        updateRowDisplay(reset);
        commit();
      });
    });

    const showSelection = item.querySelector(".show-selection-checkbox");
    if (showSelection) {
      showSelection.checked = shownRangeOpId() === op.id;
      showSelection.addEventListener("change", () => showRangeOverlay(showSelection.checked ? op.id : null));
    }

    function renderMaskColorBandRows(bandsData) {
      bandsLoaded = true;
      colorMixerBody.innerHTML = "";
      if (!bandsData.bands || bandsData.bands.length === 0) {
        colorMixerBody.innerHTML = '<div class="color-bands-empty">No distinct colors detected in this mask</div>';
        return;
      }
      bandsData.bands.forEach(band => {
        const group = document.createElement("div");
        group.className = "color-band-group";
        group.dataset.hue = band.hue_deg;
        group.innerHTML = `
          <div class="color-band-head">
            <div class="color-band-swatch" style="background: hsl(${band.hue_deg}, 70%, 50%)"></div>
            <div class="color-band-name">${escapeHtml(band.name)}</div>
          </div>
          <div class="slider-row" data-field="saturation_delta">
            <label>Saturation</label>
            <input type="range" min="-100" max="100" step="1" value="${band.saturation_delta}" />
            <input type="number" class="val-input" min="-100" max="100" step="1" value="${band.saturation_delta}" />
          </div>
          <div class="slider-row" data-field="luminance_delta">
            <label>Luminance</label>
            <input type="range" min="-100" max="100" step="1" value="${band.luminance_delta}" />
            <input type="number" class="val-input" min="-100" max="100" step="1" value="${band.luminance_delta}" />
          </div>`;
        colorMixerBody.appendChild(group);

        group.querySelectorAll(".slider-row").forEach(row => {
          const rangeInput = row.querySelector('input[type=range]');
          const valInput = row.querySelector('input[type=number]');
          const label = row.querySelector('label');
          updateTrackFill(rangeInput);

          function updateRowDisplay(v) {
            const clamped = Math.min(100, Math.max(-100, v));
            rangeInput.value = clamped;
            valInput.value = clamped.toFixed(0);
            updateTrackFill(rangeInput);
          }
          rangeInput.addEventListener("input", () => { updateRowDisplay(parseFloat(rangeInput.value)); commit(); });
          valInput.addEventListener("change", () => {
            const parsed = parseFloat(valInput.value);
            if (Number.isNaN(parsed)) { valInput.value = rangeInput.value; return; }
            updateRowDisplay(parsed);
            commit();
          });
          valInput.addEventListener("keydown", e => { if (e.key === "Enter") valInput.blur(); });
          label.title = "Click to reset";
          label.addEventListener("click", () => { updateRowDisplay(0); commit(); });
        });
      });
    }

    // maskColorBandsCache stores which colors were DETECTED (name/hue -
    // stable for the lifetime of this mask, from a one-time analysis pass)
    // so re-opening this mask never re-runs that analysis. But the cached
    // response also carries a saturation/luminance SNAPSHOT from whenever
    // it was fetched, which goes stale the moment the user adjusts a band
    // slider - re-merging the cached band list with op.params.color_bands
    // (kept live-current by every applyLightweightUpdate) on every render
    // is what stops a value like Magenta's saturation from visually
    // reverting to 0 the next time this mask's panel re-renders (e.g.
    // collapsing and re-expanding it, or any other mask being added/removed).
    function withCurrentBandValues(detectedBands) {
      const currentByHue = {};
      (op.params.color_bands || []).forEach(b => { currentByHue[b.hue_deg] = b; });
      return detectedBands.map(band => ({
        ...band,
        saturation_delta: currentByHue[band.hue_deg]?.saturation_delta ?? 0,
        luminance_delta: currentByHue[band.hue_deg]?.luminance_delta ?? 0,
      }));
    }

    if (maskColorBandsCache[op.id]) {
      const cached = maskColorBandsCache[op.id];
      renderMaskColorBandRows({ ...cached, bands: withCurrentBandValues(cached.bands) });
    } else {
      colorMixerBody.innerHTML = '<div class="color-bands-empty">Detecting colors...</div>';
      post("/api/mask/color_bands", { id: op.id }).then(data => {
        if (!item.isConnected) return; // this item was torn down before the fetch resolved
        maskColorBandsCache[op.id] = data;
        renderMaskColorBandRows({ ...data, bands: withCurrentBandValues(data.bands) });
      }).catch(() => {
        if (!item.isConnected) return;
        colorMixerBody.innerHTML = '<div class="color-bands-empty">Couldn\'t analyze colors for this mask</div>';
      });
    }

    item.querySelector(".del").addEventListener("click", async () => {
      const data = await post("/api/op/remove", { id: op.id });
      delete maskColorBandsCache[op.id];
      applyState(data);
      reprojectActiveMaskBorder(); // self-heals the overlay if the deleted op was the active one
    });
  });
}

registerPanelRefresh(() => renderMaskItems());
