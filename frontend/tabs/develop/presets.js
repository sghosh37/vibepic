// Copyright (C) 2026 Suman Ghosh
// SPDX-License-Identifier: GPL-3.0-only

// Copy / paste settings between photos, and named presets.
//
// Copy puts the current photo's edits on an app-wide clipboard (kept by the
// server, so it survives switching photos). Paste applies them to whatever
// photo is open - as one undoable history step. Presets are the same thing
// saved under a name, persisted to disk and shared across every library.
// Crop and straighten are left out by default (they rarely suit another
// photo); tick the box to include them.

import { state, applyState, registerPanelRefresh } from "./state.js";
import { post } from "../../core/api.js";
import { escapeHtml } from "../../core/utils.js";

const copyBtn = document.getElementById("copy-settings-btn");
const pasteBtn = document.getElementById("paste-settings-btn");
const geometryChk = document.getElementById("preset-include-geometry");
const clipStatus = document.getElementById("clipboard-status");
const nameInput = document.getElementById("preset-name-input");
const saveBtn = document.getElementById("save-preset-btn");
const listEl = document.getElementById("preset-list");

let hasClipboard = false;
let presetList = [];

function setStatus(text) { clipStatus.textContent = text; }

function updateButtons() {
  copyBtn.disabled = !state.loaded;
  pasteBtn.disabled = !state.loaded || !hasClipboard;
  saveBtn.disabled = !state.loaded;
  nameInput.disabled = !state.loaded;
}

function renderPresets() {
  if (presetList.length === 0) {
    listEl.innerHTML = '<div class="color-bands-empty">No presets yet - save the current look to reuse it on any photo</div>';
    return;
  }
  listEl.innerHTML = "";
  presetList.forEach(p => {
    const row = document.createElement("div");
    row.className = "preset-row";
    row.innerHTML = `
      <span class="preset-name" title="${escapeHtml(p.name)}">${escapeHtml(p.name)}</span>
      <span class="preset-count">${p.op_count}</span>
      <button class="preset-apply" type="button">Apply</button>
      <button class="preset-del" type="button" title="Delete preset">✕</button>`;
    const applyBtn = row.querySelector(".preset-apply");
    applyBtn.disabled = !state.loaded;
    applyBtn.addEventListener("click", () => run(async () => {
      applyState(await post("/api/presets/apply", { name: p.name }));
      setStatus(`Applied preset "${p.name}"`);
    }));
    row.querySelector(".preset-del").addEventListener("click", () => {
      if (!confirm(`Delete preset "${p.name}"?`)) return;
      run(async () => {
        presetList = (await post("/api/presets/delete", { name: p.name })).presets;
        renderPresets();
        setStatus(`Deleted preset "${p.name}"`);
      });
    });
    listEl.appendChild(row);
  });
}

async function run(fn) {
  try { await fn(); } catch (e) { setStatus(e.message); }
  updateButtons();
}

async function refreshFromServer() {
  try {
    const res = await fetch("/api/presets");
    const data = await res.json();
    presetList = data.presets || [];
    hasClipboard = !!data.has_clipboard;
  } catch (e) { /* keep whatever we had */ }
  renderPresets();
  updateButtons();
}

function doCopy() {
  return run(async () => {
    const r = await post("/api/settings/copy", { include_geometry: geometryChk.checked });
    hasClipboard = true;
    setStatus(`Copied ${r.count} edit${r.count === 1 ? "" : "s"}`);
  });
}

function doPaste() {
  return run(async () => {
    applyState(await post("/api/settings/paste", {}));
    setStatus("Pasted settings");
  });
}

copyBtn.addEventListener("click", doCopy);
pasteBtn.addEventListener("click", doPaste);

saveBtn.addEventListener("click", () => run(async () => {
  const r = await post("/api/presets/save", { name: nameInput.value, include_geometry: geometryChk.checked });
  presetList = r.presets;
  nameInput.value = "";
  renderPresets();
  setStatus(`Saved preset "${r.saved}"`);
}));
nameInput.addEventListener("keydown", e => { if (e.key === "Enter") saveBtn.click(); });

// Ctrl+Shift+C / Ctrl+Shift+V, matching Lightroom.
window.addEventListener("keydown", (e) => {
  if (!(e.ctrlKey || e.metaKey) || !e.shiftKey || e.altKey) return;
  const k = e.key.toLowerCase();
  if (k !== "c" && k !== "v") return;
  const tag = document.activeElement ? document.activeElement.tagName : "";
  if (tag === "INPUT" || tag === "TEXTAREA") return;
  if (!state.loaded) return;
  e.preventDefault();
  k === "c" ? doCopy() : doPaste();
});

// Runs on every full state refresh (photo opened, paste/preset applied, undo...).
registerPanelRefresh(() => { renderPresets(); updateButtons(); });
refreshFromServer();
