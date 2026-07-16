// --- Local Adjustments: freehand lasso selection mode (like Photoshop's
// lasso tool). Click-to-start / click-to-end - no need to hold the mouse
// button down while tracing, you just move the mouse freely between the two
// clicks. Coexists with the pan-drag in develop/index.js on the same
// #zoom-viewport - while selecting, mousedown never starts a pan, and clicks
// drive the lasso instead (index.js reads isSelectingArea/isDraggingSelection
// as live bindings and calls trackLassoMouseMove() during a drag - see there
// for why the mousedown/mousemove/mouseup handlers themselves live in
// index.js rather than here: mousemove in particular has to decide on every
// event whether it's driving a lasso or a pan, so it can't cleanly belong to
// just one side). The live preview polygon is tracked in screen pixels
// relative to #zoom-viewport; the final shape is converted to image-fraction
// percentages once, on the closing click, via previewImg's
// getBoundingClientRect() - which already reflects the current CSS
// translate()/scale() transform, so a lasso drawn while zoomed in still maps
// to the correct percentage of the original image content.
//
// Once a selection exists, its outline stays visible on the canvas (not just
// during the drag) so you can see exactly what a control affects while
// adjusting it - "the active selection". Only one is shown at a time; it's
// whichever was most recently drawn, or whichever item's sliders you're
// currently hovering in the Local Adjustments panel below. It's reprojected
// from the op's stored percentage points on every zoom/pan change (see
// develop/index.js's applyZoomTransform) so it stays glued to the image. ---
import { state, els, applyState, applyLightweightUpdate, registerPanelRefresh } from "./state.js";
import { post } from "../../core/api.js";
import { escapeHtml, updateTrackFill } from "../../core/utils.js";

export let isSelectingArea = false;
export let isDraggingSelection = false;
let lassoPoints = [];
let activeLocalAdjustOpId = null;
const LASSO_MIN_POINT_DIST = 4; // px, screen space - throttles recorded points

function setSelectionModeActive(active) {
  isSelectingArea = active;
  els.drawSelectionBtn.classList.toggle("active", active);
  els.drawSelectionBtn.textContent = active ? "Cancel Selection (Esc)" : "Draw New Selection";
  els.zoomViewport.classList.toggle("selecting", active);
  els.lassoHint.style.display = active ? "block" : "none";
  if (active) els.lassoHint.textContent = "Click on the photo to start tracing your selection";
}

function clearInProgressLasso() {
  isDraggingSelection = false;
  lassoPoints = [];
}

function updateLassoOverlayFromScreenPoints(screenPoints) {
  const rect = els.zoomViewport.getBoundingClientRect();
  const pointsStr = screenPoints.map(([x, y]) => `${x - rect.left},${y - rect.top}`).join(" ");
  els.lassoPolygon.setAttribute("points", pointsStr);
  els.lassoOverlay.style.display = "block";
}

function hideLassoOverlay() {
  els.lassoOverlay.style.display = "none";
  els.lassoPolygon.setAttribute("points", "");
}

export function setActiveLocalAdjust(opId) {
  activeLocalAdjustOpId = opId;
  reprojectActiveSelectionBorder();
}

export function reprojectActiveSelectionBorder() {
  if (isDraggingSelection) return; // an in-progress draw owns the overlay right now
  if (!activeLocalAdjustOpId) { hideLassoOverlay(); return; }
  const op = state.ops.find(o => o.id === activeLocalAdjustOpId && o.type === "local_adjust");
  if (!op) { activeLocalAdjustOpId = null; hideLassoOverlay(); return; }
  const imgRect = els.previewImg.getBoundingClientRect();
  if (imgRect.width === 0 || imgRect.height === 0) { hideLassoOverlay(); return; }
  const screenPoints = op.params.points.map(([xPct, yPct]) => [
    imgRect.left + (xPct / 100) * imgRect.width,
    imgRect.top + (yPct / 100) * imgRect.height,
  ]);
  updateLassoOverlayFromScreenPoints(screenPoints);
}

async function finishLassoSelection(endClientX, endClientY) {
  const last = lassoPoints[lassoPoints.length - 1];
  if (!last || last[0] !== endClientX || last[1] !== endClientY) lassoPoints.push([endClientX, endClientY]);
  const rawPoints = lassoPoints.slice();
  clearInProgressLasso();

  const rect = els.previewImg.getBoundingClientRect();
  if (rect.width === 0 || rect.height === 0) { setSelectionModeActive(false); hideLassoOverlay(); return; }
  const toPct = (clientVal, origin, size) => Math.min(100, Math.max(0, (clientVal - origin) / size * 100));
  const points = rawPoints.map(([x, y]) => [toPct(x, rect.left, rect.width), toPct(y, rect.top, rect.height)]);

  // A stray click/tap (too few points, or a near-zero-area path) shouldn't
  // create an invisible no-op region - stay in selection mode so the user
  // can just try again.
  const xs = points.map(p => p[0]), ys = points.map(p => p[1]);
  const bboxW = points.length ? Math.max(...xs) - Math.min(...xs) : 0;
  const bboxH = points.length ? Math.max(...ys) - Math.min(...ys) : 0;
  if (points.length < 3 || bboxW < 1 || bboxH < 1) {
    hideLassoOverlay();
    els.lassoHint.textContent = "That selection was too small - click on the photo to start again";
    return;
  }

  setSelectionModeActive(false);
  try {
    const data = await post("/api/op/add", {
      type: "local_adjust",
      params: {
        points, feather: 15,
        exposure_stops: 0, contrast_amount: 0, saturation_amount: 0,
        temp_shift: 0, tint_shift: 0, shadow_lift: 0, highlight_recovery: 0,
        sharpen_amount: 0, brightness: 40, color_bands: [],
      },
      source_command: "Local Adjustment",
    });
    applyState(data);
    const newOp = data.ops[data.ops.length - 1]; // add_op always appends
    setActiveLocalAdjust(newOp && newOp.type === "local_adjust" ? newOp.id : null);
  } catch (e) {
    alert("Couldn't add local adjustment: " + e.message);
  }
}

// Called from develop/index.js's shared window "mousemove" handler while
// isDraggingSelection is true - see the module comment above for why that
// handler lives there instead of here.
export function trackLassoMouseMove(clientX, clientY) {
  const last = lassoPoints[lassoPoints.length - 1];
  if (Math.hypot(clientX - last[0], clientY - last[1]) > LASSO_MIN_POINT_DIST) {
    lassoPoints.push([clientX, clientY]);
    updateLassoOverlayFromScreenPoints(lassoPoints);
  }
}

els.drawSelectionBtn.addEventListener("click", () => {
  if (!state.loaded) return;
  if (isSelectingArea) {
    clearInProgressLasso();
    setSelectionModeActive(false);
    reprojectActiveSelectionBorder(); // restore whichever selection border was showing before
  } else {
    hideLassoOverlay(); // clear any previously-shown border before drawing a new one
    setSelectionModeActive(true);
  }
});

window.addEventListener("keydown", (e) => {
  if (e.key === "Escape" && isSelectingArea) {
    clearInProgressLasso();
    setSelectionModeActive(false);
    reprojectActiveSelectionBorder();
  }
});
window.addEventListener("blur", () => {
  if (isDraggingSelection) clearInProgressLasso();
  if (isSelectingArea) { setSelectionModeActive(false); reprojectActiveSelectionBorder(); }
});

els.zoomViewport.addEventListener("click", (e) => {
  if (!isSelectingArea || !state.loaded) {
    // Not drawing - clicking the photo just deselects the active selection's
    // outline (the edit itself is untouched, only the visual boundary goes
    // away), same "click away to deselect" convention most editors use.
    if (activeLocalAdjustOpId) { activeLocalAdjustOpId = null; hideLassoOverlay(); }
    return;
  }
  if (!isDraggingSelection) {
    // first click: start tracing - no need to hold the button down
    isDraggingSelection = true;
    lassoPoints = [[e.clientX, e.clientY]];
    updateLassoOverlayFromScreenPoints(lassoPoints);
    els.lassoHint.textContent = "Move the mouse to trace the shape, then click again to finish";
  } else {
    // second click: close the shape
    finishLassoSelection(e.clientX, e.clientY);
  }
});

// --- Local Adjustments panel: each drawn lasso is its own independent,
// removable op (not a singleton slider) - reuses /api/op/add (creation, from
// the drag handlers above), /api/op/update (this panel's controls), and
// /api/op/remove (same as the History panel's "remove" button). Mirrors the
// main panel's own Exposure/Contrast/Shadows/Highlights/Temp/Tint/
// Saturation/Sharpen controls (same ranges/steps), plus an extra "Recover
// Shadows" control with no main-panel equivalent, confined to the lasso. ---
const LOCAL_ADJUST_PARAM_DEFS = [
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

// Per-selection detected color bands, keyed by op id. renderLocalAdjustments
// rebuilds every item from scratch on every applyState() call (op add/remove,
// photo load, metadata save...), so without this cache a 3rd drawn selection
// would silently re-fetch and re-render bands for the 1st and 2nd too.
const localColorBandsCache = {};

function renderLocalAdjustments() {
  const ops = state.ops.filter(o => o.type === "local_adjust");
  els.localAdjustmentsBody.innerHTML = "";
  if (ops.length === 0) {
    els.localAdjustmentsBody.innerHTML = '<div class="color-bands-empty">No local adjustments yet</div>';
    return;
  }
  ops.forEach((op, index) => {
    const item = document.createElement("div");
    item.className = "local-adj-item";
    item.innerHTML = `
      <div class="local-adj-head">
        <div class="name">Selection ${index + 1}</div>
        <button class="del" type="button">remove</button>
      </div>
      <div class="local-adj-sliders"></div>
      <div class="section-label" style="margin-top:8px">Color Mixer</div>
      <div class="local-color-mixer-body"></div>`;
    els.localAdjustmentsBody.appendChild(item);
    const slidersBody = item.querySelector(".local-adj-sliders");
    const colorMixerBody = item.querySelector(".local-color-mixer-body");
    // Hovering an item's controls shows its boundary on the photo, so you can
    // see exactly what area a slider affects while adjusting it.
    item.addEventListener("mouseenter", () => setActiveLocalAdjust(op.id));

    // One shared debounce timer + a gather-from-DOM read for ALL controls in
    // this item (not a per-slider `{...op.params, x: v}` spread) - with 9
    // scalar sliders plus a variable-length color_bands list, spreading a JS
    // object captured at render time would let a control committed within
    // the same debounce window get silently overwritten by another's stale
    // value. Same pattern as gatherTransformParams/gatherSkinParams
    // elsewhere in this file.
    //
    // color_bands is included ONLY once this item's bands have actually
    // loaded (bandsLoaded below) - band rows don't exist in the DOM until an
    // async fetch resolves, and /api/op/update MERGES params rather than
    // replacing them, so omitting the key here (rather than sending `[]`)
    // is what stops an early edit to e.g. Exposure from wiping out a
    // previously-saved color_bands value before this item's own fetch has
    // had a chance to complete.
    let itemDebounceTimer = null;
    let bandsLoaded = false;
    function gatherParams() {
      const params = { points: op.params.points, feather: op.params.feather };
      LOCAL_ADJUST_PARAM_DEFS.forEach(def => {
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

    LOCAL_ADJUST_PARAM_DEFS.forEach(def => {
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

    function renderLocalColorBandRows(bandsData) {
      bandsLoaded = true;
      colorMixerBody.innerHTML = "";
      if (!bandsData.bands || bandsData.bands.length === 0) {
        colorMixerBody.innerHTML = '<div class="color-bands-empty">No distinct colors detected in this selection</div>';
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

    if (localColorBandsCache[op.id]) {
      renderLocalColorBandRows(localColorBandsCache[op.id]);
    } else {
      colorMixerBody.innerHTML = '<div class="color-bands-empty">Detecting colors...</div>';
      post("/api/local_adjust/color_bands", { id: op.id }).then(data => {
        if (!item.isConnected) return; // this item was torn down before the fetch resolved
        localColorBandsCache[op.id] = data;
        renderLocalColorBandRows(data);
      }).catch(() => {
        if (!item.isConnected) return;
        colorMixerBody.innerHTML = '<div class="color-bands-empty">Couldn\'t analyze colors for this selection</div>';
      });
    }

    item.querySelector(".del").addEventListener("click", async () => {
      const data = await post("/api/op/remove", { id: op.id });
      delete localColorBandsCache[op.id];
      if (activeLocalAdjustOpId === op.id) { activeLocalAdjustOpId = null; hideLassoOverlay(); }
      applyState(data);
    });
  });
}

registerPanelRefresh(() => renderLocalAdjustments());
