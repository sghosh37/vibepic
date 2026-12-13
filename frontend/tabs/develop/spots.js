// Copyright (C) 2026 Suman Ghosh
// SPDX-License-Identifier: GPL-3.0-only

// Spot removal: with the tool on, click a blemish to heal it, click its ring to
// bring it back. The server picks the patch to copy from and draws the rings.
import { state, els, applyLightweightUpdate, registerPanelRefresh } from "./state.js";
import { post } from "../../core/api.js";
import { activeMaskTool } from "./masks/index.js";

const toolBtn = document.getElementById("spot-tool-btn");
const clearBtn = document.getElementById("spot-clear-btn");
const sizeInput = document.getElementById("spot-size");
const countLabel = document.getElementById("spot-count");
const overlay = document.getElementById("spot-overlay");
const cursor = document.getElementById("spot-cursor");

let active = false, busy = false, seq = 0, downAt = null;

const spotCount = () => state.ops.find(o => o.type === "spot_removal")?.params.spots?.length || 0;

function syncOverlay() {
  if (!active) return;
  const img = els.previewImg;
  overlay.style.left = img.offsetLeft + "px";
  overlay.style.top = img.offsetTop + "px";
  overlay.style.width = img.offsetWidth + "px";
  overlay.style.height = img.offsetHeight + "px";
  overlay.style.transform = img.style.transform;
}

async function refreshOverlay() {
  const mine = ++seq;
  if (!active || !spotCount()) { overlay.style.display = "none"; return; }
  try {
    const { png_b64 } = await post("/api/spot/overlay", {});
    if (mine !== seq || !active) return;
    overlay.src = "data:image/png;base64," + png_b64;
    overlay.style.display = "block";
    syncOverlay();
  } catch (e) {
    if (mine === seq) overlay.style.display = "none";
  }
}

function setActive(on) {
  active = on && state.loaded;
  toolBtn.classList.toggle("active", active);
  els.zoomViewport.classList.toggle("spot-mode", active);
  els.zoomViewport.classList.toggle("spot-on", active);
  if (!active) cursor.style.display = "none";
  refreshOverlay();
}

toolBtn.addEventListener("click", () => setActive(!active));
clearBtn.addEventListener("click", async () => {
  if (spotCount()) applyLightweightUpdate(await post("/api/spot/clear", {}));
});
window.addEventListener("keydown", e => { if (e.key === "Escape" && active) setActive(false); });
// Another tool or another panel section ends spot mode.
["remove-tool-btn", "remove-keep-btn", "lasso-tool-btn", "gradient-tool-btn", "radial-tool-btn", "range-lum-tool-btn", "range-color-tool-btn"]
  .forEach(id => document.getElementById(id).addEventListener("click", () => setActive(false)));
document.querySelectorAll(".collapsible-header").forEach(header => header.addEventListener("click", () => {
  if (!toolBtn.closest(".collapsible-group").classList.contains("open")) setActive(false);
}));

function positionOnImage(e) {
  const rect = els.previewImg.getBoundingClientRect();
  const x = (e.clientX - rect.left) / rect.width, y = (e.clientY - rect.top) / rect.height;
  return x >= 0 && x <= 1 && y >= 0 && y <= 1 ? { x, y, rect } : null;
}

els.zoomViewport.addEventListener("mousedown", e => { downAt = [e.clientX, e.clientY]; });
els.zoomViewport.addEventListener("click", async e => {
  if (!active || busy || activeMaskTool) return;
  if (downAt && Math.hypot(e.clientX - downAt[0], e.clientY - downAt[1]) > 4) return; // that was a pan
  const at = positionOnImage(e);
  if (!at) return;
  busy = true;
  try {
    applyLightweightUpdate(await post("/api/spot/toggle", { x: at.x, y: at.y, size: sizeInput.value / 1000 }));
  } catch (err) {
    alert("Couldn't remove that spot: " + err.message);
  } finally {
    busy = false;
  }
});

// A circle showing the size (approximate if the photo is cropped or scaled).
els.zoomViewport.addEventListener("mousemove", e => {
  if (!active) return;
  const at = positionOnImage(e);
  if (!at) { cursor.style.display = "none"; return; }
  const radius = sizeInput.value / 1000 * Math.max(at.rect.width, at.rect.height);
  const box = els.zoomViewport.getBoundingClientRect();
  Object.assign(cursor.style, {
    display: "block", width: radius * 2 + "px", height: radius * 2 + "px",
    left: e.clientX - box.left - radius + "px", top: e.clientY - box.top - radius + "px",
  });
});
els.zoomViewport.addEventListener("mouseleave", () => { cursor.style.display = "none"; });
els.zoomViewport.addEventListener("wheel", () => requestAnimationFrame(syncOverlay));
window.addEventListener("mousemove", () => { if (downAt) syncOverlay(); });
window.addEventListener("mouseup", () => { downAt = null; });
["zoom-in-btn", "zoom-out-btn", "zoom-level"].forEach(id =>
  document.getElementById(id).addEventListener("click", () => requestAnimationFrame(syncOverlay)));
els.previewImg.addEventListener("load", syncOverlay);
window.addEventListener("resize", syncOverlay);

registerPanelRefresh(() => {
  const n = spotCount();
  countLabel.textContent = n ? `${n} spot${n === 1 ? "" : "s"}` : "";
  refreshOverlay();
}, { lightweight: true });
