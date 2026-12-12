// Copyright (C) 2026 Suman Ghosh
// SPDX-License-Identifier: GPL-3.0-only

// Edit tab: tools that combine several photos into a new one. Today that is
// focus stacking; juxtaposition, cutting and opacity blending are not built.
// The result is an ordinary image file, which is then edited in Develop.
import { post } from "../core/api.js";
import { switchTab } from "../core/tabs.js";
import { pollJob, formatEta } from "../core/job-poll.js";
import { state, els as developEls, applyState } from "./develop/state.js";
import { enableDevelopControls } from "./develop/index.js";
import { loadColorBands } from "./develop/color-mixer.js";
import { loadSkinRegions } from "./develop/skin.js";

const $ = id => document.getElementById(id);
const els = {
  choose: $("stack-choose-btn"),
  run: $("stack-run-btn"),
  align: $("stack-align"),
  half: $("stack-half"),
  list: $("stack-frame-list"),
  count: $("stack-frame-count"),
  progress: $("stack-progress"),
  fill: $("stack-progress-fill"),
  label: $("stack-progress-label"),
  empty: $("stack-empty"),
  preview: $("stack-preview"),
  info: $("stack-info"),
  compare: $("stack-compare-btn"),
  open: $("stack-open-btn"),
};

let frames = [];
let result = null;
let running = false;

const baseName = p => p.split(/[\\/]/).pop();

function refresh() {
  els.run.disabled = running || frames.length < 2;
  els.choose.disabled = running;
  els.compare.disabled = !result;
  els.open.disabled = !result;
}

function renderFrames() {
  els.list.innerHTML = "";
  for (const path of frames) {
    const row = document.createElement("div");
    row.className = "stack-frame";
    const name = document.createElement("span");
    name.textContent = baseName(path);
    name.title = path;
    const remove = document.createElement("button");
    remove.textContent = "✕";
    remove.title = "Leave this frame out";
    remove.disabled = running;
    remove.addEventListener("click", () => {
      frames = frames.filter(p => p !== path);
      renderFrames();
    });
    row.append(name, remove);
    els.list.appendChild(row);
  }
  els.count.textContent = frames.length ? `${frames.length} frames` : "No frames chosen";
  refresh();
}

els.choose.addEventListener("click", async () => {
  try {
    const { paths } = await post("/api/stack/browse");
    if (!paths.length) return;
    frames = [...paths].sort((a, b) => baseName(a).localeCompare(baseName(b)));
    renderFrames();
  } catch (e) {
    alert("Couldn't choose frames: " + e.message);
  }
});

els.run.addEventListener("click", async () => {
  const stem = baseName(frames[0]).replace(/\.[^.]+$/, "");
  try {
    const { path } = await post("/api/browse_save", { default_ext: ".tif", initial_filename: `${stem}_stacked.tif` });
    if (!path) return;
    running = true;
    result = null;
    renderFrames();
    els.info.textContent = "";
    els.progress.style.display = "";
    els.fill.style.width = "0%";
    await post("/api/stack/start", { paths: frames, out_path: path, align: els.align.checked, half_size: els.half.checked });
    const job = await pollJob("/api/stack/progress", j => {
      els.fill.style.width = `${Math.round(100 * j.done / Math.max(1, j.total))}%`;
      els.label.textContent = [j.current, formatEta(j.remaining_s)].filter(Boolean).join(" · ");
    });
    result = job;
    els.preview.src = "data:image/jpeg;base64," + job.preview_b64;
    els.preview.style.display = "";
    els.empty.style.display = "none";
    let text = `Saved ${job.path} · ${job.width}×${job.height} · ${job.seconds}s`;
    if (job.failed_alignment.length) text += ` · Could not align: ${job.failed_alignment.join(", ")}`;
    els.info.textContent = text;
  } catch (e) {
    alert("Focus stack failed: " + e.message);
  } finally {
    running = false;
    els.progress.style.display = "none";
    renderFrames();
  }
});

function showSingle(on) {
  if (!result) return;
  els.preview.src = "data:image/jpeg;base64," + (on ? result.single_b64 : result.preview_b64);
}
els.compare.addEventListener("pointerdown", () => showSingle(true));
["pointerup", "pointerleave", "pointercancel"].forEach(ev => els.compare.addEventListener(ev, () => showSingle(false)));

els.open.addEventListener("click", async () => {
  if (!result) return;
  try {
    const data = await post("/api/load", { path: result.path });
    developEls.pathLabel.textContent = result.path;
    state.loaded = true;
    applyState(data);
    enableDevelopControls();
    loadColorBands();
    loadSkinRegions();
    switchTab("develop");
  } catch (e) {
    alert("Couldn't open the result: " + e.message);
  }
});

renderFrames();
