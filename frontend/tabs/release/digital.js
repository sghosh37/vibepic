// Copyright (C) 2026 Suman Ghosh
// SPDX-License-Identifier: GPL-3.0-only

// Release > Digital: export the photo that is open in Develop, with its edits.
import { state, els } from "../develop/state.js";
import { API, post } from "../../core/api.js";
import { pollJob } from "../../core/job-poll.js";
import { registerOnReleaseTabActivated } from "../../core/tabs.js";

const view = document.getElementById("release-digital");
const preview = document.getElementById("export-preview");
const sourceLabel = document.getElementById("export-source-name");

const EXPORT_SIZE_PRESETS = [
  { label: "Instagram Square — 1:1, 1080 × 1080 px", w: 1080, h: 1080, mode: "fill" },
  { label: "Instagram Portrait — 4:5, 1080 × 1350 px", w: 1080, h: 1350, mode: "fill" },
  { label: "Instagram Landscape — 1.91:1, 1080 × 566 px", w: 1080, h: 566, mode: "fill" },
  { label: "Instagram Story/Reel — 9:16, 1080 × 1920 px", w: 1080, h: 1920, mode: "fill" },
  { label: "4 × 6 in print — 2:3 at 300 DPI", w: 1200, h: 1800, mode: "fit" },
  { label: "5 × 7 in print — 5:7 at 300 DPI", w: 1500, h: 2100, mode: "fit" },
  { label: "8 × 10 in print — 4:5 at 300 DPI", w: 2400, h: 3000, mode: "fit" },
  { label: "11 × 14 in print — 11:14 at 300 DPI", w: 3300, h: 4200, mode: "fit" },
  { label: "16 × 20 in print — 4:5 at 300 DPI", w: 4800, h: 6000, mode: "fit" },
  { label: "A4 print — 1:1.41 at 300 DPI", w: 2481, h: 3507, mode: "fit" },
  { label: "A3 print — 1:1.41 at 300 DPI", w: 3507, h: 4962, mode: "fit" },
];
const EXPORT_FORMATS = {
  jpg: { ext: ".jpg", bitDepth: 8 },
  png: { ext: ".png", bitDepth: 8 },
  tiff16: { ext: ".tiff", bitDepth: 16 },
};
let currentExportDims = null;
let autoExportCopyright = "";

EXPORT_SIZE_PRESETS.forEach((size, i) => {
  const opt = document.createElement("option");
  opt.value = `preset:${i}`;
  opt.textContent = size.label;
  els.exportSizeSelect.appendChild(opt);
});
const customOpt = document.createElement("option");
customOpt.value = "custom";
customOpt.textContent = "Custom exact size...";
els.exportSizeSelect.appendChild(customOpt);

function selectedExportTarget() {
  const val = els.exportSizeSelect.value;
  if (val === "current") return { size: null, mode: "fit" };
  if (val === "custom") {
    const w = parseInt(els.exportCustomWidth.value, 10);
    const h = parseInt(els.exportCustomHeight.value, 10);
    if (!Number.isFinite(w) || !Number.isFinite(h) || w <= 0 || h <= 0) {
      throw new Error("Enter a valid custom width and height.");
    }
    return { size: [w, h], mode: "fill" };
  }
  const index = parseInt(val.split(":")[1], 10);
  const preset = EXPORT_SIZE_PRESETS[index];
  return { size: [preset.w, preset.h], mode: preset.mode };
}

function updateExportSizeNote() {
  const val = els.exportSizeSelect.value;
  els.exportCustomSize.style.display = val === "custom" ? "grid" : "none";
  if (val === "current" || !currentExportDims) {
    els.exportSizeNote.style.display = "none";
    return;
  }
  try {
    const target = selectedExportTarget();
    if (!target.size) return;
    const [w, h] = target.size;
    const modeText = target.mode === "fill" ? "Exact export; edges may be center-cropped to match this aspect ratio." : "Fits within this size and keeps the whole photo.";
    els.exportSizeNote.textContent = `${w} × ${h} px. ${modeText}`;
    els.exportSizeNote.style.display = "block";
  } catch (e) {
    els.exportSizeNote.style.display = "none";
  }
}
els.exportSizeSelect.addEventListener("change", updateExportSizeNote);
els.exportCustomWidth.addEventListener("input", updateExportSizeNote);
els.exportCustomHeight.addEventListener("input", updateExportSizeNote);

function defaultCopyrightNotice(owner) {
  const trimmed = owner.trim();
  return trimmed ? `Copyright (c) ${new Date().getFullYear()} ${trimmed}. All rights reserved.` : "";
}

function collectExportMetadata() {
  const owner = els.exportOwnerInput.value.trim();
  const copyright = els.exportCopyrightInput.value.trim();
  const description = els.exportDescriptionInput.value.trim();
  const metadata = {};
  if (owner) metadata.Artist = owner;
  if (copyright) metadata.Copyright = copyright;
  if (description) metadata.ImageDescription = description;
  return metadata;
}

async function prefillExportMetadata() {
  try {
    const res = await fetch(API + "/api/metadata");
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || "request failed");
    const current = data.editable_current || {};
    els.exportOwnerInput.value = current.Artist || "";
    els.exportCopyrightInput.value = current.Copyright || "";
    autoExportCopyright = "";
    els.exportDescriptionInput.value = current.ImageDescription || "";
  } catch (e) {
    els.exportOwnerInput.value = "";
    els.exportCopyrightInput.value = "";
    autoExportCopyright = "";
    els.exportDescriptionInput.value = "";
  }
}

els.exportOwnerInput.addEventListener("input", () => {
  const current = els.exportCopyrightInput.value;
  if (!current.trim() || current === autoExportCopyright) {
    autoExportCopyright = defaultCopyrightNotice(els.exportOwnerInput.value);
    els.exportCopyrightInput.value = autoExportCopyright;
  }
});

let preparedFor = null;

// Runs each time the tab is shown, so it follows the photo and its latest crop.
registerOnReleaseTabActivated(async () => {
  view.classList.toggle("empty", !state.loaded);
  if (!state.loaded) { preparedFor = null; return; }
  const path = els.pathLabel.textContent;
  preview.src = els.previewImg.src;
  sourceLabel.textContent = path.split(/[\\/]/).pop();
  if (path !== preparedFor) { // keep what was typed while it is the same photo
    preparedFor = path;
    prefillExportMetadata();
  }
  currentExportDims = null;
  els.exportCurrentSize.textContent = "Current size: loading...";
  try {
    currentExportDims = await (await fetch(API + "/api/export/dimensions")).json();
    els.exportCurrentSize.textContent = `Current size: ${currentExportDims.width} × ${currentExportDims.height} px`;
  } catch (e) {
    els.exportCurrentSize.textContent = "Current size: unavailable";
  }
  updateExportSizeNote();
});

els.exportConfirmBtn.addEventListener("click", async () => {
  const formatVal = document.querySelector('input[name="export-format"]:checked').value;
  const fmt = EXPORT_FORMATS[formatVal];

  let target;
  try {
    target = selectedExportTarget();
  } catch (e) {
    alert(e.message);
    return;
  }

  const sourceName = (els.pathLabel.textContent || "photo").split(/[\\/]/).pop();
  const baseName = sourceName.replace(/\.[^.]+$/, "") || "photo";
  const initialFilename = `${baseName}_edited${fmt.ext}`;

  els.exportConfirmBtn.disabled = true;
  try {
    const { path } = await post("/api/browse_save", { default_ext: fmt.ext, initial_filename: initialFilename });
    if (!path) return;
    els.exportProgressTrack.style.display = "block";
    els.exportProgressTrack.classList.remove("indeterminate");
    els.exportProgressFill.style.width = "0%";
    els.exportProgressLabel.textContent = "";

    await post("/api/export/start", {
      path,
      bit_depth: fmt.bitDepth,
      target_size: target.size,
      target_mode: target.mode,
      metadata_overrides: collectExportMetadata(),
    });
    await pollJob("/api/export/progress", (job) => {
      // Rendering alone can be nearly the whole export's duration with no
      // way to subdivide it further - a static bar sitting at 10% for many
      // seconds looks frozen, so show a sweeping animation instead of a
      // number for just that one stage. No ETA here at all: with only 3-4
      // uneven stages there's nothing meaningful to average (see
      // Session.export_start's docstring) - job.remaining_s is always null
      // for this job, so there's nothing to display regardless.
      const rendering = job.current === "Rendering";
      els.exportProgressTrack.classList.toggle("indeterminate", rendering);
      if (!rendering) els.exportProgressFill.style.width = job.done + "%";
      els.exportProgressLabel.textContent = job.current || "";
    });

    alert("Exported to " + path);
  } catch (e) {
    alert("Export failed: " + e.message);
  } finally {
    els.exportConfirmBtn.disabled = false;
    els.exportProgressTrack.style.display = "none";
  }
});
