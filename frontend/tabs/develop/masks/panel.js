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

// Per-shape display config - a new shape needs an entry here, not new
// render code in this file. hasInvert (Radial) adds an "adjust outside
// instead" checkbox above the tone sliders.
export const SHAPE_CONFIG = {
  local_adjust: { itemLabel: "Selection" },
  linear_gradient_adjust: { itemLabel: "Gradient" },
  radial_adjust: { itemLabel: "Radial", hasInvert: true },
};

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

function renderMaskItems() {
  const ops = state.ops.filter(o => o.type in SHAPE_CONFIG);
  els.masksBody.innerHTML = "";
  if (ops.length === 0) {
    els.masksBody.innerHTML = '<div class="color-bands-empty">No masks yet</div>';
    return;
  }
  ops.forEach((op, index) => {
    const cfg = SHAPE_CONFIG[op.type];
    const item = document.createElement("div");
    item.className = "mask-item";
    item.innerHTML = `
      <div class="mask-item-head">
        <div class="name">${cfg.itemLabel} ${index + 1}</div>
        <button class="del" type="button">remove</button>
      </div>
      ${cfg.hasInvert ? '<label class="mask-invert-toggle"><input type="checkbox" class="invert-checkbox" /> Invert (adjust outside instead)</label>' : ""}
      <div class="mask-item-sliders"></div>
      <div class="section-label" style="margin-top:8px">Color Mixer</div>
      <div class="mask-color-mixer-body"></div>`;
    els.masksBody.appendChild(item);
    const slidersBody = item.querySelector(".mask-item-sliders");
    const colorMixerBody = item.querySelector(".mask-color-mixer-body");
    const invertCheckbox = cfg.hasInvert ? item.querySelector(".invert-checkbox") : null;
    // Hovering an item's controls shows its boundary on the photo, so you can
    // see exactly what area a slider affects while adjusting it.
    item.addEventListener("mouseenter", () => setActiveMask(op.id));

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
    let itemDebounceTimer = null;
    let bandsLoaded = false;
    function gatherParams() {
      const params = {};
      if (invertCheckbox) params.invert = invertCheckbox.checked;
      MASK_PARAM_DEFS.forEach(def => {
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
      }, 120);
    }

    if (invertCheckbox) {
      invertCheckbox.checked = !!op.params.invert;
      invertCheckbox.addEventListener("change", commit);
    }

    MASK_PARAM_DEFS.forEach(def => {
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
      label.addEventListener("click", () => { updateRowDisplay(0); commit(); });
    });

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

    if (maskColorBandsCache[op.id]) {
      renderMaskColorBandRows(maskColorBandsCache[op.id]);
    } else {
      colorMixerBody.innerHTML = '<div class="color-bands-empty">Detecting colors...</div>';
      post("/api/mask/color_bands", { id: op.id }).then(data => {
        if (!item.isConnected) return; // this item was torn down before the fetch resolved
        maskColorBandsCache[op.id] = data;
        renderMaskColorBandRows(data);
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
