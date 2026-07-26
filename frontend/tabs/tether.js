// Copyright (C) 2026 Suman Ghosh
// SPDX-License-Identifier: GPL-3.0-only

// Lightroom-style tethered capture: shows the connected camera's live
// settings (via digiCamControl's remote-control web API - see
// backend/engine/tether.py for the protocol details), lets you change them
// and trigger the shutter from here, shows the just-captured shot large
// (like Lightroom's tether bar preview, zoomable/pannable the same way the
// Develop canvas is), and opens a capture in Develop on explicit request.
import { post } from "../core/api.js";
import { escapeHtml } from "../core/utils.js";
import { registerOnTetherTabActivated, switchTab } from "../core/tabs.js";
import { state, els as developEls, applyState } from "./develop/state.js";
import { enableDevelopControls } from "./develop/index.js";
import { loadColorBands } from "./develop/color-mixer.js";
import { loadSkinRegions } from "./develop/skin.js";
import { registerGridTarget, reprojectAllGrids } from "./grid.js";

const els = {
  chooseDestBtn: document.getElementById("tether-choose-dest-btn"),
  destLabel: document.getElementById("tether-dest-label"),
  statusBanner: document.getElementById("tether-status-banner"),
  settingsBody: document.getElementById("tether-settings"),
  captureBtn: document.getElementById("tether-capture-btn"),
  capturesStrip: document.getElementById("tether-captures-strip"),
  previewViewport: document.getElementById("tether-preview-viewport"),
  lastCaptureWrap: document.getElementById("tether-last-capture-wrap"),
  zoomControls: document.getElementById("tether-zoom-controls"),
  zoomInBtn: document.getElementById("tether-zoom-in-btn"),
  zoomOutBtn: document.getElementById("tether-zoom-out-btn"),
  zoomLevelLabel: document.getElementById("tether-zoom-level"),
  openDevelopBtn: document.getElementById("tether-open-develop-btn"),
  gridOverlay: document.getElementById("tether-grid-overlay"),
};

const PROPERTY_LABELS = {
  iso: "ISO",
  aperture: "Aperture",
  shutterspeed: "Shutter Speed",
  whitebalance: "White Balance",
  exposurecompensation: "Exposure Comp",
  compressionsetting: "Image Quality",
};

const STATUS_POLL_MS = 2000;
let statusTimer = null;
let destinationFolder = null;
let cameraConnected = false;
let captureInFlight = false;
let currentCaptureAbsPath = null;

function updateCaptureButton() {
  els.captureBtn.disabled = captureInFlight || !cameraConnected || !destinationFolder;
}

// --- zoom / pan on the preview, same interaction model as the Develop
// canvas (see tabs/develop/index.js) - pure CSS transform on the already-
// rendered image, no server round trip. ---
const ZOOM_MIN = 0.25, ZOOM_MAX = 5, ZOOM_STEP = 0.15;
let zoomLevel = 1, panX = 0, panY = 0;

function currentImg() {
  return els.lastCaptureWrap.querySelector("img");
}

registerGridTarget({
  getImg: currentImg,
  getViewport: () => els.previewViewport,
  getOverlay: () => els.gridOverlay,
  isReady: () => !!currentImg(),
});

function applyZoomTransform() {
  const img = currentImg();
  if (img) img.style.transform = `translate(${panX}px, ${panY}px) scale(${zoomLevel})`;
  els.zoomLevelLabel.textContent = Math.round(zoomLevel * 100) + "%";
  els.previewViewport.classList.toggle("zoomed-in", zoomLevel > 1);
  reprojectAllGrids(); // keep the composition-guide grid glued to the image through zoom/pan
}

function resetZoom() {
  zoomLevel = 1; panX = 0; panY = 0;
  applyZoomTransform();
}

function setZoom(newZoom, clientX, clientY) {
  newZoom = Math.min(ZOOM_MAX, Math.max(ZOOM_MIN, newZoom));
  const img = currentImg();
  if (clientX !== undefined && img) {
    const rect = img.getBoundingClientRect();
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

els.zoomInBtn.addEventListener("click", () => setZoom(zoomLevel + ZOOM_STEP));
els.zoomOutBtn.addEventListener("click", () => setZoom(zoomLevel - ZOOM_STEP));
els.zoomLevelLabel.addEventListener("click", resetZoom);

els.previewViewport.addEventListener("wheel", (e) => {
  if (!currentImg()) return;
  e.preventDefault();
  const delta = e.deltaY < 0 ? ZOOM_STEP : -ZOOM_STEP;
  setZoom(zoomLevel + delta, e.clientX, e.clientY);
}, { passive: false });

let isPanning = false, panStartX = 0, panStartY = 0, panOriginX = 0, panOriginY = 0;

els.previewViewport.addEventListener("mousedown", (e) => {
  if (!currentImg() || zoomLevel <= 1) return;
  isPanning = true;
  els.previewViewport.classList.add("panning");
  panStartX = e.clientX; panStartY = e.clientY;
  panOriginX = panX; panOriginY = panY;
});
window.addEventListener("mousemove", (e) => {
  if (!isPanning) return;
  panX = panOriginX + (e.clientX - panStartX);
  panY = panOriginY + (e.clientY - panStartY);
  applyZoomTransform();
});
window.addEventListener("mouseup", () => {
  isPanning = false;
  els.previewViewport.classList.remove("panning");
});

// Keyed by property name, kept across polls - status is refreshed every
// couple seconds, and wiping/rebuilding the <select> DOM nodes on every poll
// (the naive approach) force-closes a dropdown's native popup the instant
// the user has it open, before they can click an option. Reuse the same
// <select> element as long as its choice list hasn't changed, and never
// touch its value while it's the focused element (i.e. the user is
// actively looking at/using it).
const settingSelects = {};

function renderSettings(properties) {
  const seen = new Set();
  Object.entries(properties).forEach(([name, prop]) => {
    if (!prop.choices || prop.choices.length === 0) return; // nothing to show - skip rather than render a broken control
    seen.add(name);
    const choicesKey = prop.choices.join(" ");
    let select = settingSelects[name];

    if (select && select.dataset.choicesKey === choicesKey) {
      if (document.activeElement !== select && select.value !== prop.value) {
        select.value = prop.value;
      }
      return;
    }

    if (!select) {
      const row = document.createElement("div");
      row.className = "tether-setting-row";
      row.innerHTML = `<label>${PROPERTY_LABELS[name] || name}</label>`;
      select = document.createElement("select");
      select.addEventListener("change", async (e) => {
        try {
          await post("/api/tether/set_property", { name, value: e.target.value });
        } catch (err) {
          alert(`Couldn't set ${PROPERTY_LABELS[name] || name}: ` + err.message);
        }
      });
      row.appendChild(select);
      els.settingsBody.appendChild(row);
      settingSelects[name] = select;
    }
    select.dataset.choicesKey = choicesKey;
    select.innerHTML = prop.choices
      .map(c => `<option value="${escapeHtml(c)}"${c === prop.value ? " selected" : ""}>${escapeHtml(c)}</option>`)
      .join("");
  });

  Object.keys(settingSelects).forEach(name => {
    if (seen.has(name)) return;
    settingSelects[name].closest(".tether-setting-row")?.remove();
    delete settingSelects[name];
  });
}

function renderStatus(data) {
  els.statusBanner.classList.remove("tether-status-unknown", "tether-status-ok", "tether-status-no-camera", "tether-status-error");
  if (data.status === "not_connected") {
    els.statusBanner.textContent = data.message || "Couldn't reach digiCamControl.";
    els.statusBanner.classList.add("tether-status-error");
    cameraConnected = false;
  } else if (!data.connected) {
    els.statusBanner.textContent = "digiCamControl is running, but no camera is connected.";
    els.statusBanner.classList.add("tether-status-no-camera");
    cameraConnected = false;
  } else {
    els.statusBanner.textContent = `Connected: ${data.camera}`;
    els.statusBanner.classList.add("tether-status-ok");
    cameraConnected = true;
  }
  renderSettings(cameraConnected ? data.properties : {});
  updateCaptureButton();
}

async function pollStatus() {
  try {
    renderStatus(await post("/api/tether/status"));
  } catch (e) {
    // transient - leave the last-known banner up rather than flashing errors every couple seconds
  }
  // Passively notice a capture vibepic didn't itself trigger (e.g. the
  // camera's own physical shutter button) - piggybacks on this same poll
  // cycle rather than running its own separate timer.
  try {
    const { capture } = await post("/api/tether/check_new_capture");
    if (capture) renderCapture(capture);
  } catch (e) {
    // transient - next tick will retry
  }
}

els.chooseDestBtn.addEventListener("click", async () => {
  try {
    const { path } = await post("/api/browse_folder");
    if (!path) return;
    const data = await post("/api/tether/set_destination", { path });
    destinationFolder = data.tether_destination_folder;
    els.destLabel.textContent = destinationFolder;
    updateCaptureButton();
  } catch (e) {
    alert("Couldn't set destination folder: " + e.message);
  }
});

function openInDevelop(absPath) {
  return post("/api/load", { path: absPath }).then(data => {
    developEls.pathLabel.textContent = data.source_path;
    state.loaded = true;
    applyState(data);
    enableDevelopControls();
    loadColorBands();
    loadSkinRegions();
    switchTab("develop");
  });
}

els.openDevelopBtn.addEventListener("click", () => {
  if (!currentCaptureAbsPath) return;
  openInDevelop(currentCaptureAbsPath).catch(e => alert("Couldn't open photo: " + e.message));
});

// Shows a capture in the big preview - used both right after a new capture
// and when clicking an older capture in the strip below. Never navigates
// away on its own; "Edit in Develop" is a separate, explicit action.
function renderLastCapture(capture) {
  currentCaptureAbsPath = capture.abs_path;
  els.lastCaptureWrap.innerHTML = capture.thumb_b64
    ? `<img src="data:image/jpeg;base64,${capture.thumb_b64}" />`
    : '<div id="tether-last-capture-placeholder">Captured, but couldn\'t generate a preview yet</div>';
  els.zoomControls.style.display = capture.thumb_b64 ? "flex" : "none";
  els.openDevelopBtn.style.display = "block";
  resetZoom();
}

// Keyed by capture.timestamp, which the backend keeps stable even when a
// RAW+JPEG shot's strip entry gets upgraded in place (JPEG fallback -> RAW
// sibling arriving late) - lets an "update" for an already-rendered capture
// refresh its existing cell instead of inserting a visually duplicate one.
const captureEntriesByTimestamp = new Map();

function renderCapture(capture) {
  renderLastCapture(capture);

  const existing = captureEntriesByTimestamp.get(capture.timestamp);
  if (existing) {
    existing.data = capture; // keep the click handler's closure pointed at the latest data
    existing.cell.querySelector(".thumb-img-wrap").innerHTML = capture.thumb_b64
      ? `<img src="data:image/jpeg;base64,${capture.thumb_b64}" />`
      : '<span class="tether-capture-pending">⚠</span>';
    existing.cell.querySelector(".name").textContent = capture.filename;
    return;
  }

  document.querySelector(".tether-captures-empty")?.remove();
  const cell = document.createElement("div");
  cell.className = "tether-capture-cell";
  cell.innerHTML = `
    <div class="thumb-img-wrap">${capture.thumb_b64
      ? `<img src="data:image/jpeg;base64,${capture.thumb_b64}" />`
      : '<span class="tether-capture-pending">⚠</span>'}</div>
    <div class="name">${escapeHtml(capture.filename)}</div>`;
  const entry = { cell, data: capture };
  cell.addEventListener("click", () => renderLastCapture(entry.data));
  els.capturesStrip.insertBefore(cell, els.capturesStrip.firstChild);
  captureEntriesByTimestamp.set(capture.timestamp, entry);
}

els.captureBtn.addEventListener("click", async () => {
  captureInFlight = true;
  els.captureBtn.disabled = true;
  els.captureBtn.textContent = "Capturing…";
  try {
    const data = await post("/api/tether/capture");
    if (data.status === "ok") {
      // data.capture can be null - shutter fired and the shot is saved, but
      // its RAW file isn't on disk yet (can take anywhere from seconds to
      // several minutes). The ongoing status poll's passive check will add
      // it to the strip, under its real RAW filename, once it's ready.
      if (data.capture) renderCapture(data.capture);
    } else {
      alert(data.message || `Capture didn't complete (${data.status}).`);
    }
  } catch (e) {
    alert("Capture failed: " + e.message);
  } finally {
    captureInFlight = false;
    els.captureBtn.textContent = "Capture";
    updateCaptureButton();
  }
});

registerOnTetherTabActivated(
  () => { pollStatus(); statusTimer = setInterval(pollStatus, STATUS_POLL_MS); },
  () => { clearInterval(statusTimer); statusTimer = null; },
);
