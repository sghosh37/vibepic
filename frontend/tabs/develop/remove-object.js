// Copyright (C) 2026 Suman Ghosh
// SPDX-License-Identifier: GPL-3.0-only

// Remove Object: brush over a prop, hand or stand (and Keep anything beside it
// that mustn't change), choose how to fill, then Remove. Strokes are held here
// until then; the server does the filling and keeps the list of removals.
import { state, els, applyLightweightUpdate, registerPanelRefresh } from "./state.js";
import { post } from "../../core/api.js";
import { activeMaskTool } from "./masks/index.js";

const byId = id => document.getElementById(id);
const paintBtn = byId("remove-tool-btn"), keepBtn = byId("remove-keep-btn");
const undoBtn = byId("remove-undo-btn"), applyBtn = byId("remove-apply-btn");
const sizeInput = byId("remove-size"), methodSelect = byId("remove-method");
const pickBtn = byId("remove-pick-btn"), shotBtn = byId("remove-shot-btn");
const hint = byId("remove-hint"), list = byId("remove-list");
const downloadBtn = byId("remove-download-btn"), aiNotice = byId("remove-ai-notice");
const canvas = byId("remove-canvas"), outlines = byId("remove-outlines");
const cursor = byId("spot-cursor");

const HINTS = {
  ai: "Paints what belongs there, on this computer. Best for edges, glass and reflections. Paint generously: what is left unpainted suggests to it that something is there.",
  smooth: "For plain backdrops: carries the colour and light across and adds matching grain.",
  texture: "Best for most things: continues the edges and texture around the gap. Takes a few seconds; ↻ in the list tries again.",
  clone: "Press Pick Spot, then click a clean area to copy from. It lines itself up.",
  shot: "Choose a frame shot from the same tripod position without the prop.",
};

let tool = null;          // "remove" | "keep" while painting is on
let strokes = [], keep = [], order = [];  // order: which list each stroke went to
let stroke = null, spaceHeld = false, busy = false, picking = false;
let source = null, shot = null, seq = 0, photo = null;
let ai = { state: "no_model", percent: 0, error: null }, chosen = false;

async function refreshAi() {
  try { ai = await post("/api/remove/ai/status", {}); } catch (e) { return; }
  if (ai.state === "ready" && !chosen) methodSelect.value = "ai";  // the best fill, once it is there
  updateControls();
  if (ai.state === "downloading") setTimeout(refreshAi, 700);
}

const removals = () => state.ops.find(o => o.type === "object_removal")?.params.items || [];
const radius = () => sizeInput.value / 1000;  // of the photo's longer side

// A stroke that comes back to where it began (same test as the server's).
function isLoop(pts, w, h) {
  if (pts.length < 8) return false;
  const xs = pts.map(p => p[0] * w), ys = pts.map(p => p[1] * h);
  const across = Math.hypot(Math.max(...xs) - Math.min(...xs), Math.max(...ys) - Math.min(...ys));
  let length = 0;
  for (let i = 1; i < xs.length; i++) length += Math.hypot(xs[i] - xs[i - 1], ys[i] - ys[i - 1]);
  return across > 0 && length > 2 * across && Math.hypot(xs[0] - xs.at(-1), ys[0] - ys.at(-1)) < 0.25 * across;
}

// ---- drawing ----
function syncLayers() {
  const img = els.previewImg;
  [canvas, outlines].forEach(layer => Object.assign(layer.style, {
    left: img.offsetLeft + "px", top: img.offsetTop + "px",
    width: img.offsetWidth + "px", height: img.offsetHeight + "px",
    transform: img.style.transform,
  }));
}

function draw() {
  const w = els.previewImg.naturalWidth, h = els.previewImg.naturalHeight;
  if (!w) return;
  if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }
  const ctx = canvas.getContext("2d");
  ctx.clearRect(0, 0, w, h);
  const paint = (s, colour) => {
    ctx.strokeStyle = ctx.fillStyle = colour;
    ctx.lineWidth = s.r * Math.max(w, h) * 2;
    ctx.lineCap = ctx.lineJoin = "round";
    ctx.beginPath();
    s.pts.forEach(([x, y], i) => i ? ctx.lineTo(x * w, y * h) : ctx.moveTo(x * w, y * h));
    if (colour !== "#30d158" && isLoop(s.pts, w, h)) { ctx.stroke(); ctx.fill(); }  // circled: the inside goes too
    else if (s.pts.length === 1) { ctx.arc(s.pts[0][0] * w, s.pts[0][1] * h, ctx.lineWidth / 2, 0, 7); ctx.fill(); }
    else ctx.stroke();
  };
  strokes.forEach(s => paint(s, "#ff2d55"));
  keep.forEach(s => paint(s, "#30d158"));
  if (source && methodSelect.value === "clone") {
    ctx.strokeStyle = "#fff";
    ctx.lineWidth = Math.max(2, w / 500);
    const x = source[0] * w, y = source[1] * h, r = w / 80;
    ctx.beginPath(); ctx.arc(x, y, r, 0, 7);
    ctx.moveTo(x - r * 1.6, y); ctx.lineTo(x + r * 1.6, y);
    ctx.moveTo(x, y - r * 1.6); ctx.lineTo(x, y + r * 1.6); ctx.stroke();
  }
  canvas.style.display = strokes.length || keep.length || source ? "block" : "none";
  syncLayers();
}

async function refreshOutlines() {
  const mine = ++seq;
  outlines.style.display = "none";
  if (!removals().length) { renderList([]); return; }
  try {
    const { png_b64, missing } = await post("/api/remove/overlay", {});
    if (mine !== seq) return;
    renderList(missing);
    outlines.src = "data:image/png;base64," + png_b64;
    syncLayers();
  } catch (e) {
    if (mine === seq) outlines.style.display = "none";
  }
}

// ---- panel ----
const NAMES = { ai: "AI fill", smooth: "Smooth backdrop", texture: "Content-aware", clone: "Copied from a spot", shot: "From another shot" };

function renderList(missing = []) {
  list.replaceChildren(...removals().map((item, i) => {
    const row = document.createElement("div");
    row.className = "remove-item";
    const label = document.createElement("span");
    label.textContent = `${i + 1}. ${NAMES[item.method]}` + (missing.includes(item.id) ? " - other shot is missing" : "");
    if (item.shot) label.title = item.shot;
    const del = document.createElement("button");
    del.type = "button";
    del.textContent = "✕";
    del.title = "Put this object back";
    del.addEventListener("click", async () => {
      try { applyLightweightUpdate(await post("/api/remove/delete", { id: item.id })); }
      catch (e) { alert("Couldn't do that: " + e.message); }
    });
    row.append(label);
    if (item.method === "texture") {
      const again = document.createElement("button");
      again.type = "button";
      again.textContent = "↻";
      again.title = "Try a different fill";
      again.addEventListener("click", async () => {
        busy = again.disabled = true;
        updateControls();
        try { applyLightweightUpdate(await post("/api/remove/retry", { id: item.id })); }
        catch (e) { alert("Couldn't do that: " + e.message); }
        finally { busy = again.disabled = false; updateControls(); }
      });
      row.append(again);
    }
    row.append(del);
    // the outline of what was removed, only while pointing at the list
    row.addEventListener("mouseenter", () => { syncLayers(); outlines.style.display = "block"; });
    row.addEventListener("mouseleave", () => { outlines.style.display = "none"; });
    return row;
  }));
}

function updateControls() {
  const method = methodSelect.value;
  paintBtn.classList.toggle("active", tool === "remove");
  keepBtn.classList.toggle("active", tool === "keep");
  pickBtn.classList.toggle("active", picking);
  pickBtn.style.display = method === "clone" ? "" : "none";
  shotBtn.style.display = method === "shot" ? "" : "none";
  shotBtn.textContent = shot ? shot.split(/[\\/]/).pop() : "Choose Shot…";
  const unready = method === "ai" && ai.state !== "ready";
  hint.textContent = !unready ? HINTS[method]
    : ai.state === "no_runtime" ? "Not set up. Run: pip install -r requirements-ai.txt, then restart vibePic."
    : ai.state === "downloading" ? `Downloading the model… ${ai.percent}%`
    : (ai.error || "Needs a 93 MB model, downloaded once from Hugging Face. It then runs offline.");
  downloadBtn.style.display = method === "ai" && ai.state === "no_model" ? "" : "none";
  aiNotice.style.display = method === "ai" ? "" : "none";  // before the download and after it
  undoBtn.disabled = busy || !order.length;
  pickBtn.disabled = busy || !state.loaded;
  shotBtn.disabled = busy || !state.loaded;
  applyBtn.disabled = busy || unready || !strokes.length || (method === "clone" && !source) || (method === "shot" && !shot);
  applyBtn.textContent = busy ? "Removing…" : "Remove";
  els.zoomViewport.classList.toggle("spot-mode", !!tool || picking || els.zoomViewport.classList.contains("spot-on"));
}

function setTool(next) {
  tool = state.loaded ? next : null;
  picking = false;
  if (!tool) cursor.style.display = "none";
  updateControls();
  draw();
}

function clearPaint() {
  strokes = []; keep = []; order = []; source = null; picking = false; stroke = null;
  updateControls();
  draw();
}

paintBtn.addEventListener("click", () => setTool(tool === "remove" ? null : "remove"));
keepBtn.addEventListener("click", () => setTool(tool === "keep" ? null : "keep"));
undoBtn.addEventListener("click", () => {
  const which = order.pop();
  if (which) (which === "keep" ? keep : strokes).pop();
  updateControls();
  draw();
});
pickBtn.addEventListener("click", () => { picking = !picking; updateControls(); });
downloadBtn.addEventListener("click", async () => {
  try { ai = await post("/api/remove/ai/download", {}); } catch (e) { alert("Couldn't start the download: " + e.message); }
  updateControls();
  setTimeout(refreshAi, 700);
});
methodSelect.addEventListener("change", () => { chosen = true; picking = false; updateControls(); draw(); });
sizeInput.addEventListener("input", () => { if (cursor.style.display !== "none") cursor.style.display = "none"; });
shotBtn.addEventListener("click", async () => {
  const { path } = await post("/api/browse");
  if (path) shot = path;
  updateControls();
});

applyBtn.addEventListener("click", async () => {
  busy = true;
  updateControls();
  try {
    const data = await post("/api/remove/apply", {
      strokes, keep, method: methodSelect.value, source, shot,
    });
    busy = false;
    clearPaint();
    setTool(null);  // out of the way, to judge the result
    applyLightweightUpdate(data);
  } catch (e) {
    alert("Couldn't remove it: " + e.message);
  } finally {
    busy = false;
    updateControls();
  }
});

// ---- painting on the photo ----
function positionOnImage(e) {
  const rect = els.previewImg.getBoundingClientRect();
  const x = (e.clientX - rect.left) / rect.width, y = (e.clientY - rect.top) / rect.height;
  return x >= 0 && x <= 1 && y >= 0 && y <= 1 ? { x, y, rect } : null;
}

const painting = () => (tool || picking) && !activeMaskTool && !spaceHeld && !busy;

// Caught on the way down, so painting doesn't also drag the zoomed photo.
els.zoomViewport.addEventListener("mousedown", e => {
  if (!painting() || e.button !== 0) return;
  const at = positionOnImage(e);
  if (!at) return;
  e.stopImmediatePropagation();
  e.preventDefault();
  if (picking) {
    source = [at.x, at.y];
    picking = false;
  } else {
    stroke = { pts: [[at.x, at.y]], r: radius() };
    (tool === "keep" ? keep : strokes).push(stroke);
    order.push(tool);
  }
  updateControls();
  draw();
}, true);

window.addEventListener("mousemove", e => {
  if (!painting() && !stroke) return;
  const at = positionOnImage(e);
  if (stroke && at) {
    const [px, py] = stroke.pts[stroke.pts.length - 1];
    if (Math.hypot((at.x - px) * at.rect.width, (at.y - py) * at.rect.height) > 3) {
      stroke.pts.push([at.x, at.y]);
      draw();
    }
  }
  if (!tool || !at) { cursor.style.display = "none"; return; }
  const r = radius() * Math.max(at.rect.width, at.rect.height);
  const box = els.zoomViewport.getBoundingClientRect();
  Object.assign(cursor.style, {
    display: "block", width: r * 2 + "px", height: r * 2 + "px",
    left: e.clientX - box.left - r + "px", top: e.clientY - box.top - r + "px",
  });
});
window.addEventListener("mouseup", () => { stroke = null; });
els.zoomViewport.addEventListener("mouseleave", () => { if (tool) cursor.style.display = "none"; });

window.addEventListener("keydown", e => {
  const typing = document.activeElement?.tagName === "TEXTAREA"
    || (document.activeElement?.tagName === "INPUT" && document.activeElement.type !== "range");
  if (!tool && !picking) return;
  if (e.key === "Escape") setTool(null);
  else if (e.code === "Space" && !typing) { spaceHeld = true; e.preventDefault(); }  // Space + drag still pans
  else if (e.key === "[" || e.key === "]") sizeInput.value = +sizeInput.value + (e.key === "]" ? 3 : -3);
});
window.addEventListener("keyup", e => { if (e.code === "Space") spaceHeld = false; });

// Another tool or another panel section ends painting.
["spot-tool-btn", "lasso-tool-btn", "gradient-tool-btn", "radial-tool-btn", "range-lum-tool-btn", "range-color-tool-btn"]
  .forEach(id => byId(id).addEventListener("click", () => setTool(null)));
document.querySelectorAll(".collapsible-header").forEach(header => header.addEventListener("click", () => {
  if (!paintBtn.closest(".collapsible-group").classList.contains("open")) setTool(null);
}));

// keep the layers over the photo through zoom, pan and resizing
els.zoomViewport.addEventListener("wheel", () => requestAnimationFrame(syncLayers));
window.addEventListener("mousemove", e => { if (e.buttons) syncLayers(); });
["zoom-in-btn", "zoom-out-btn", "zoom-level"].forEach(id =>
  byId(id).addEventListener("click", () => requestAnimationFrame(syncLayers)));
window.addEventListener("resize", syncLayers);
els.previewImg.addEventListener("load", () => {
  // another photo, or a new crop or straighten: the paint no longer lines up
  const shape = `${els.pathLabel.textContent}|${els.previewImg.naturalWidth}x${els.previewImg.naturalHeight}`;
  if (photo !== shape) { photo = shape; shot = null; clearPaint(); }
  draw();
  syncLayers();
});

registerPanelRefresh(() => {
  updateControls();
  refreshOutlines();
}, { lightweight: true });
updateControls();
refreshAi();
