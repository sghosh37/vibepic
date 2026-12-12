// Copyright (C) 2026 Suman Ghosh
// SPDX-License-Identifier: GPL-3.0-only

// Saved export settings. Reads and sets the form, firing the same events a
// person would, so the rest of the screen reacts without knowing about presets.
import { API, post } from "../../core/api.js";

const byId = (id) => document.getElementById(id);
const select = byId("export-preset-select");
const deleteBtn = byId("export-preset-delete");
let presets = [];

// setting name -> control id. Order matters: the size is set before the DPI.
const VALUES = {
  quality: "export-quality",
  custom_width: "export-custom-width",
  custom_height: "export-custom-height",
  long_edge: "export-long-edge",
  dpi: "export-dpi",
  sharpen: "export-sharpen",
  max_kb: "export-limit-kb",
  watermark_text: "export-watermark-text",
  watermark_position: "export-watermark-position",
  watermark_size: "export-watermark-size",
  watermark_opacity: "export-watermark-opacity",
};
const TICKS = {
  camera_details: "export-camera",
  limit_on: "export-limit",
  watermark_on: "export-watermark",
};

const fire = (el) => {
  el.dispatchEvent(new Event("input", { bubbles: true }));
  el.dispatchEvent(new Event("change", { bubbles: true }));
};

function currentSettings() {
  const size = byId("export-size-select");
  const settings = {
    format: document.querySelector('input[name="export-format"]:checked').value,
    size: size.options[size.selectedIndex].textContent, // by name: the list may grow
  };
  for (const [key, id] of Object.entries(VALUES)) settings[key] = byId(id).value;
  for (const [key, id] of Object.entries(TICKS)) settings[key] = byId(id).checked;
  return settings;
}

function applySettings(settings) {
  const radio = document.querySelector(`input[name="export-format"][value="${settings.format}"]`);
  if (radio) radio.click();

  const size = byId("export-size-select");
  const option = [...size.options].find(o => o.textContent === settings.size);
  if (option) { size.value = option.value; fire(size); }

  // Tick boxes first: ticking the watermark fills in default text.
  for (const [key, id] of Object.entries(TICKS)) {
    if (!(key in settings)) continue;
    byId(id).checked = settings[key];
    fire(byId(id));
  }
  for (const [key, id] of Object.entries(VALUES)) {
    const control = byId(id);
    if (!(key in settings) || (key === "dpi" && control.disabled)) continue; // print sizes fix the DPI
    control.value = settings[key];
    fire(control);
  }
  // Never switched on by a preset.
  byId("export-location").checked = false;
}

function show(list, chosen = "") {
  presets = list;
  select.replaceChildren(new Option(list.length ? "Choose a preset…" : "No saved presets yet", ""));
  list.forEach(p => select.add(new Option(p.name, p.name)));
  select.value = chosen;
  deleteBtn.disabled = !select.value;
}

select.addEventListener("change", () => {
  const preset = presets.find(p => p.name === select.value);
  deleteBtn.disabled = !preset;
  if (preset) applySettings(preset.settings);
});

byId("export-preset-save").addEventListener("click", async () => {
  const name = prompt("Name this export preset (an existing name is replaced):", select.value);
  if (!name || !name.trim()) return;
  try {
    const data = await post("/api/export/presets/save", { name, settings: currentSettings() });
    show(data.presets, data.saved);
  } catch (e) {
    alert("Could not save the preset: " + e.message);
  }
});

deleteBtn.addEventListener("click", async () => {
  const name = select.value;
  if (!name || !confirm(`Delete the export preset "${name}"?`)) return;
  try {
    show((await post("/api/export/presets/delete", { name })).presets);
  } catch (e) {
    alert("Could not delete the preset: " + e.message);
  }
});

(async () => {
  try {
    show((await (await fetch(API + "/api/export/presets")).json()).presets);
  } catch (e) {
    show([]);
  }
})();
