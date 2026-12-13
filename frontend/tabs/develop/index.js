// Copyright (C) 2026 Suman Ghosh
// SPDX-License-Identifier: GPL-3.0-only

import { state, els, applyState, applyLightweightUpdate, registerPanelRefresh } from "./state.js";
import { post } from "../../core/api.js";
import { updateTrackFill } from "../../core/utils.js";
import {
  isDraggingSelection, trackLassoMouseMove, reprojectActiveMaskBorder, setActiveMask,
  activeMaskTool, isDraggingMaskShape, startMaskShapeDrag, trackMaskShapeMouseMove, finishMaskShapeDrag,
} from "./masks/index.js";
import { loadColorBands } from "./color-mixer.js";
import { loadSkinRegions, resetSkinState } from "./skin.js";
import { registerGridTarget, reprojectAllGrids } from "../grid.js";

registerGridTarget({
  getImg: () => els.previewImg,
  getViewport: () => els.zoomViewport,
  getOverlay: () => els.gridOverlay,
  isReady: () => state.loaded,
});

// Side-effect imports: these panels have nothing develop/index.js calls
// directly, but importing them is what runs their own top-level
// registerPanelRefresh()/addEventListener() calls - without this import,
// their modules would simply never load.
import "./history.js";
import "./transform-crop.js";
import "./ai-command.js";
import "./metadata-modal.js";
import "./presets.js";
import "./tone-curve.js";
import "./spots.js";
import "./remove-object.js";
import { syncClipOverlay } from "./histogram.js";
import { syncBeforeOverlay } from "./compare.js";
import { syncRangeOverlay } from "./masks/range-overlay.js";

export function enableDevelopControls() {
  [els.aiInput, els.aiBtn, els.metadataBtn, els.lassoToolBtn, els.gradientToolBtn, els.radialToolBtn,
    document.getElementById("range-lum-tool-btn"), document.getElementById("range-color-tool-btn"),
    document.getElementById("spot-tool-btn"), document.getElementById("spot-clear-btn"),
    document.getElementById("remove-tool-btn"), document.getElementById("remove-keep-btn")].forEach(el => el.disabled = false);
  els.aiProposalModal.classList.remove("open");
  els.aiStatus.textContent = "";
  els.sliders.forEach(row => {
    row.querySelector('input[type=range]').disabled = false;
    row.querySelector('input[type=number]').disabled = false;
  });
  els.zoomControls.style.display = "flex";
  syncTopBar(true);
  resetZoom();
}

// --- zoom / pan on the develop canvas ---
// Pure CSS transform on the already-rendered preview image - no server round
// trip, so this stays instant regardless of how slow the underlying photo was
// to decode. Zooming never re-fetches or re-processes anything; it's exactly
// the same pixels (with all current edits already baked in) just rescaled.
const ZOOM_MIN = 0.25, ZOOM_MAX = 5, ZOOM_STEP = 0.15;
let zoomLevel = 1, panX = 0, panY = 0;

function applyZoomTransform() {
  els.previewImg.style.transform = `translate(${panX}px, ${panY}px) scale(${zoomLevel})`;
  els.zoomLevelLabel.textContent = Math.round(zoomLevel * 100) + "%";
  els.zoomViewport.classList.toggle("zoomed-in", zoomLevel > 1);
  reprojectActiveMaskBorder(); // keep the active mask border glued to the image through zoom/pan
  reprojectAllGrids(); // keep the composition-guide grid glued to the image through zoom/pan
  syncClipOverlay(); // ...and the clipping-warning overlay
  syncBeforeOverlay(); // ...and the hold-to-compare Before overlay
  syncRangeOverlay(); // ...and the range-mask selection tint
}

function resetZoom() {
  zoomLevel = 1; panX = 0; panY = 0;
  applyZoomTransform();
}

function setZoom(newZoom, clientX, clientY) {
  newZoom = Math.min(ZOOM_MAX, Math.max(ZOOM_MIN, newZoom));
  if (clientX !== undefined) {
    // zoom toward the cursor position, not just the image center
    const rect = els.previewImg.getBoundingClientRect();
    const imgCenterX = rect.left + rect.width / 2;
    const imgCenterY = rect.top + rect.height / 2;
    const offsetX = clientX - imgCenterX;
    const offsetY = clientY - imgCenterY;
    const scaleRatio = newZoom / zoomLevel;
    panX = panX - offsetX * (scaleRatio - 1);
    panY = panY - offsetY * (scaleRatio - 1);
  }
  zoomLevel = newZoom;
  applyZoomTransform();
}

// --- lower panel (AI bar, AI edits, Photo Info): hide it for a bigger photo ---
const developView = document.getElementById("develop-view");
const bottomBtn = document.getElementById("bottom-toggle-btn");
const BOTTOM_KEY = "vibepic.hideBottomPanel";

function setBottomHidden(hidden) {
  developView.classList.toggle("bottom-hidden", hidden);
  bottomBtn.textContent = hidden ? "Bottom ▴" : "Bottom ▾";
  bottomBtn.title = `${hidden ? "Show" : "Hide"} the lower panel (H)`;
  localStorage.setItem(BOTTOM_KEY, hidden ? "1" : "");
  // The photo changes size: move everything drawn over it along with it.
  requestAnimationFrame(() => { applyZoomTransform(); window.dispatchEvent(new Event("resize")); });
}
const toggleBottom = () => setBottomHidden(!developView.classList.contains("bottom-hidden"));
bottomBtn.addEventListener("click", () => { bottomBtn.blur(); toggleBottom(); });
window.addEventListener("keydown", e => {
  if (e.key.toLowerCase() !== "h" || e.ctrlKey || e.metaKey || e.altKey) return;
  const tag = document.activeElement ? document.activeElement.tagName : "";
  if (tag === "TEXTAREA" || (tag === "INPUT" && document.activeElement.type !== "range")) return;
  if (state.loaded && developView.classList.contains("active")) toggleBottom();
});
if (localStorage.getItem(BOTTOM_KEY)) setBottomHidden(true);

// --- top bar (Browse Photo, Previous, Recent): the same, on T ---
// Its button lives with the zoom controls, which only exist while a photo is
// open, so with no photo the bar always shows - otherwise there'd be no way
// to browse for one.
const TOP_KEY = "vibepic.hideTopBar";

function syncTopBar(photoShown) {
  const view = document.getElementById("develop-view");
  const btn = document.getElementById("top-toggle-btn");
  const hidden = photoShown && !!localStorage.getItem(TOP_KEY);
  view.classList.toggle("top-hidden", hidden);
  btn.textContent = hidden ? "Top ▾" : "Top ▴";
  btn.title = `${hidden ? "Show" : "Hide"} the top bar: Browse Photo, Previous, Recent (T)`;
  requestAnimationFrame(() => { applyZoomTransform(); window.dispatchEvent(new Event("resize")); });
}
function toggleTopBar() {
  localStorage.setItem(TOP_KEY, localStorage.getItem(TOP_KEY) ? "" : "1");
  syncTopBar(true);
}
const topBtn = document.getElementById("top-toggle-btn");
topBtn.addEventListener("click", () => { topBtn.blur(); toggleTopBar(); });
window.addEventListener("keydown", e => {
  if (e.key.toLowerCase() !== "t" || e.ctrlKey || e.metaKey || e.altKey) return;
  const tag = document.activeElement ? document.activeElement.tagName : "";
  if (tag === "TEXTAREA" || (tag === "INPUT" && document.activeElement.type !== "range")) return;
  if (state.loaded && developView.classList.contains("active")) toggleTopBar();
});

els.zoomInBtn.addEventListener("click", () => setZoom(zoomLevel + ZOOM_STEP));
els.zoomOutBtn.addEventListener("click", () => setZoom(zoomLevel - ZOOM_STEP));
els.zoomLevelLabel.addEventListener("click", resetZoom);

// "f" toggles the canvas area (photo + zoom controls, so you can still
// zoom/pan without exiting) in and out of the browser's native fullscreen.
// Reads document.fullscreenElement as the source of truth rather than
// tracking our own on/off flag, so exiting via Escape or the browser's own
// fullscreen UI (not just pressing "f" again) never desyncs.
window.addEventListener("keydown", (e) => {
  if (e.key.toLowerCase() !== "f" || e.ctrlKey || e.metaKey || e.altKey) return;
  const tag = document.activeElement ? document.activeElement.tagName : "";
  if (tag === "INPUT" || tag === "TEXTAREA") return; // don't hijack typing "f" into a text field
  if (!state.loaded) return;
  e.preventDefault();
  if (document.fullscreenElement) {
    document.exitFullscreen();
  } else {
    els.canvasArea.requestFullscreen().catch(() => {});
  }
});


els.zoomViewport.addEventListener("wheel", (e) => {
  if (els.previewImg.style.display === "none") return;
  e.preventDefault();
  const delta = e.deltaY < 0 ? ZOOM_STEP : -ZOOM_STEP;
  setZoom(zoomLevel + delta, e.clientX, e.clientY);
}, { passive: false });

// mousedown/mousemove/mouseup are shared between the pan-drag and every
// mask shape's drawing gesture - on every event they have to decide which
// one (if any) is in progress, so they can't cleanly belong to just one
// module. There are two distinct gesture families here, not one: Lasso is
// click-to-start/click-to-end (isDraggingSelection/trackLassoMouseMove,
// from masks/lasso.js - its own click listener owns starting/ending a
// trace, not these handlers), while Radial/Gradient/Brush are genuine
// press-drag-release (isDraggingMaskShape/startMaskShapeDrag/
// trackMaskShapeMouseMove/finishMaskShapeDrag, dispatched centrally by
// masks/tools.js to whichever shape's toolbar button is active). Collapsing
// these into one flag would be wrong, not just inelegant - releasing the
// mouse mid-Lasso-trace is a harmless no-op today, but for a drag-based
// shape mouseup is the significant commit/end-stroke event.
let isPanning = false, panStartX = 0, panStartY = 0, panOriginX = 0, panOriginY = 0;

els.zoomViewport.addEventListener("mousedown", (e) => {
  if (activeMaskTool === "lasso") return; // lasso owns start/end via its own click listener
  if (activeMaskTool) { startMaskShapeDrag(e.clientX, e.clientY); return; }
  if (zoomLevel <= 1) return;
  isPanning = true;
  els.zoomViewport.classList.add("panning");
  panStartX = e.clientX; panStartY = e.clientY;
  panOriginX = panX; panOriginY = panY;
});
window.addEventListener("mousemove", (e) => {
  if (isDraggingSelection) {
    trackLassoMouseMove(e.clientX, e.clientY);
    return;
  }
  if (isDraggingMaskShape) {
    trackMaskShapeMouseMove(e.clientX, e.clientY);
    return;
  }
  if (!isPanning) return;
  panX = panOriginX + (e.clientX - panStartX);
  panY = panOriginY + (e.clientY - panStartY);
  applyZoomTransform();
});
window.addEventListener("mouseup", (e) => {
  if (isDraggingMaskShape) {
    finishMaskShapeDrag(e.clientX, e.clientY);
    return;
  }
  isPanning = false;
  els.zoomViewport.classList.remove("panning");
});

function renderSlidersFromOps() {
  els.sliders.forEach(row => {
    const opType = row.dataset.op, param = row.dataset.param;
    const op = state.ops.find(o => o.type === opType && o.is_singleton);
    const input = row.querySelector('input[type=range]');
    const valInput = row.querySelector('input[type=number]');
    const v = op ? (op.params[param] ?? 0) : 0;
    input.value = v;
    valInput.value = Number(v).toFixed(param === "stops" ? 2 : param === "rotate_deg" ? 1 : 0);
    updateTrackFill(input);

    // AI-command edits of this type/param are separate, individually-removable
    // ops (see Applied Edits below) - they don't move this slider's own value,
    // but they DO still apply on render. Flag it so it's not read as "nothing
    // happened here" when the photo visibly changed but this slider didn't.
    const hasAiEdit = state.ops.some(o => o.type === opType && !o.is_singleton && param in o.params);
    row.classList.toggle("has-ai-edit", hasAiEdit);
    row.querySelector("label").title = hasAiEdit
      ? "Click to reset (also adjusted by an AI edit - see Applied Edits below)"
      : "Click to reset";
  });
}
registerPanelRefresh(() => renderSlidersFromOps());

// --- slider wiring, with debounce so we don't spam the server every pixel of drag ---
// Each row can be driven by either the range input (drag) or the number input
// (type an exact value) - both funnel through commitSliderValue.
let debounceTimer = null;

function commitSliderValue(row, value) {
  const rangeInput = row.querySelector('input[type=range]');
  const valInput = row.querySelector('input[type=number]');
  const opType = row.dataset.op, param = row.dataset.param;
  const min = parseFloat(rangeInput.min), max = parseFloat(rangeInput.max);
  const clamped = Math.min(max, Math.max(min, value));

  rangeInput.value = clamped;
  valInput.value = clamped.toFixed(param === "stops" ? 2 : param === "rotate_deg" ? 1 : 0);
  updateTrackFill(rangeInput);

  clearTimeout(debounceTimer);
  debounceTimer = setTimeout(async () => {
    // ops with several sliders (white balance, lens correction, ...) send them all together
    const params = { [param]: clamped };
    els.sliders.filter(r => r.dataset.op === opType && r !== row).forEach(r => {
      params[r.dataset.param] = parseFloat(r.querySelector('input[type=range]').value);
    });
    const data = await post("/api/adjust", { type: opType, params });
    applyLightweightUpdate(data);
  }, 120);
}

els.sliders.forEach(row => {
  if (row.dataset.op === "transform" || row.dataset.op === "crop") return; // multi-param ops are handled separately below

  const rangeInput = row.querySelector('input[type=range]');
  const valInput = row.querySelector('input[type=number]');

  rangeInput.addEventListener("input", () => {
    commitSliderValue(row, parseFloat(rangeInput.value));
  });

  function commitFromTextbox() {
    const parsed = parseFloat(valInput.value);
    if (Number.isNaN(parsed)) {
      valInput.value = rangeInput.value; // revert invalid input
      return;
    }
    commitSliderValue(row, parsed);
  }
  valInput.addEventListener("change", commitFromTextbox);
  valInput.addEventListener("keydown", e => { if (e.key === "Enter") valInput.blur(); });

  const label = row.querySelector("label");
  label.title = "Click to reset";
  label.addEventListener("click", () => commitSliderValue(row, 0));
});

// --- collapsible groups: simple 2-way accordion (open one, close the other) ---
document.querySelectorAll(".collapsible-header").forEach(header => {
  header.addEventListener("click", () => {
    const group = header.closest(".collapsible-group");
    const wasOpen = group.classList.contains("open");
    document.querySelectorAll(".collapsible-group").forEach(g => g.classList.remove("open"));
    if (!wasOpen) group.classList.add("open");
    // Leaving the Masks panel (by opening a different section, or
    // collapsing this one) hides the active mask's outline - it's only
    // useful while you're actually looking at that panel.
    const masksGroup = document.querySelector('.collapsible-group[data-group="masks"]');
    if (!masksGroup.classList.contains("open")) setActiveMask(null);
  });
});

// --- browse / load single photo ---
els.browseBtn.addEventListener("click", async () => {
  els.browseBtn.disabled = true;
  els.browseBtn.textContent = "Choosing...";
  try {
    const { path } = await post("/api/browse");
    if (path) {
      els.browseBtn.textContent = "Loading...";
      const data = await post("/api/load", { path });
      els.pathLabel.textContent = path;
      state.loaded = true;
      applyState(data);
      enableDevelopControls();
      loadColorBands();
      loadSkinRegions();
    }
  } catch (e) {
    alert("Couldn't load photo: " + e.message);
  } finally {
    els.browseBtn.disabled = false;
    els.browseBtn.textContent = "Browse Photo";
  }
});

export function resetDevelopState() {
  state.loaded = false;
  state.ops = [];
  els.previewImg.style.display = "none";
  els.emptyState.style.display = "block";
  els.pathLabel.textContent = "No photo loaded";
  resetSkinState();
  [els.aiInput, els.aiBtn, els.metadataBtn].forEach(el => el.disabled = true);
  els.aiProposalModal.classList.remove("open");
  els.aiStatus.textContent = "";
  els.sliders.forEach(row => {
    row.querySelector('input[type=range]').disabled = true;
    row.querySelector('input[type=number]').disabled = true;
  });
  els.zoomControls.style.display = "none";
  syncTopBar(false);
  resetZoom();
}
