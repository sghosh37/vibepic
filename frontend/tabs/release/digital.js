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
const qualityRow = document.getElementById("export-quality-row");
const qualityInput = document.getElementById("export-quality");
const qualityValue = document.getElementById("export-quality-value");
const longEdgeField = document.getElementById("export-long-edge-field");
const longEdgeInput = document.getElementById("export-long-edge");
const dpiInput = document.getElementById("export-dpi");
let chosenDpi = dpiInput.value; // what you typed, kept while a print preset holds 300
const limitRow = document.getElementById("export-limit-row");
const limitBox = document.getElementById("export-limit");
const limitInput = document.getElementById("export-limit-kb");
const watermarkBox = document.getElementById("export-watermark");
const watermarkFields = document.getElementById("export-watermark-fields");
const watermarkText = document.getElementById("export-watermark-text");
const sharpenSelect = document.getElementById("export-sharpen");
const cameraBox = document.getElementById("export-camera");
const locationBox = document.getElementById("export-location");

qualityInput.addEventListener("input", () => { qualityValue.textContent = qualityInput.value; });
document.querySelectorAll('input[name="export-format"]').forEach(radio =>
  radio.addEventListener("change", () => {
    // Quality and the size limit only mean something for JPG.
    qualityRow.style.display = limitRow.style.display = radio.value === "jpg" ? "flex" : "none";
  }));
limitBox.addEventListener("change", () => { limitInput.disabled = !limitBox.checked; });
watermarkBox.addEventListener("change", () => {
  watermarkFields.style.display = watermarkBox.checked ? "block" : "none";
  const owner = els.exportOwnerInput.value.trim();
  if (watermarkBox.checked && !watermarkText.value.trim() && owner) watermarkText.value = `© ${owner}`;
});
// Location is part of the camera details, so it goes when they do.
cameraBox.addEventListener("change", () => {
  locationBox.disabled = !cameraBox.checked;
  if (!cameraBox.checked) locationBox.checked = false;
});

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
const longEdgeOpt = document.createElement("option");
longEdgeOpt.value = "long";
longEdgeOpt.textContent = "Resize by longest side...";
els.exportSizeSelect.insertBefore(longEdgeOpt, els.exportSizeSelect.options[1]);
const customOpt = document.createElement("option");
customOpt.value = "custom";
customOpt.textContent = "Custom exact size...";
els.exportSizeSelect.appendChild(customOpt);

function selectedExportTarget() {
  const val = els.exportSizeSelect.value;
  if (val === "current") return { size: null, mode: "fit" };
  if (val === "long") {
    const edge = parseInt(longEdgeInput.value, 10);
    if (!Number.isFinite(edge) || edge <= 0) throw new Error("Enter a valid length for the longest side.");
    return { size: [edge, edge], mode: "fit" }; // fitting a square limits the longest side
  }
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

// The pixel size the export will really have (the server applies the same rules).
function outputSize(target) {
  const { width, height } = currentExportDims;
  if (!target.size) return [width, height];
  let [w, h] = target.size;
  if (target.mode === "fill") return [w, h];
  if ((width > height) !== (w > h)) [w, h] = [h, w]; // print sizes turn to suit the photo
  const scale = Math.min(1, w / width, h / height);
  return [Math.round(width * scale), Math.round(height * scale)];
}

function isPrintPreset() {
  const val = els.exportSizeSelect.value;
  return val.startsWith("preset:") && EXPORT_SIZE_PRESETS[Number(val.split(":")[1])].mode === "fit";
}

function selectedDpi() {
  const dpi = parseInt(dpiInput.value, 10);
  if (!Number.isFinite(dpi) || dpi < 1 || dpi > 4800) throw new Error("Enter a DPI between 1 and 4800.");
  return dpi;
}

function updateExportSizeNote() {
  const val = els.exportSizeSelect.value;
  els.exportCustomSize.style.display = val === "custom" ? "grid" : "none";
  longEdgeField.style.display = val === "long" ? "flex" : "none";
  // The print presets' pixel counts are worked out for 300 DPI.
  dpiInput.disabled = isPrintPreset();
  dpiInput.value = dpiInput.disabled ? "300" : chosenDpi;
  els.exportSizeNote.style.display = "none";
  if (!currentExportDims) return;
  try {
    const target = selectedExportTarget();
    const [w, h] = outputSize(target);
    const dpi = selectedDpi();
    const inches = n => (n / dpi).toFixed(1).replace(/\.0$/, "");
    const cm = n => (n / dpi * 2.54).toFixed(1).replace(/\.0$/, "");
    const shape = target.mode === "fill" ? "Edges may be center-cropped to match this shape." : "Keeps the whole photo and never enlarges it.";
    els.exportSizeNote.textContent = `${w} × ${h} px. ${target.size ? shape + " " : ""}Prints at ${inches(w)} × ${inches(h)} in (${cm(w)} × ${cm(h)} cm) at ${dpi} DPI.`;
    els.exportSizeNote.style.display = "block";
  } catch (e) {
    // a half-typed number: no note until it makes sense
  }
}
els.exportSizeSelect.addEventListener("change", updateExportSizeNote);
els.exportCustomWidth.addEventListener("input", updateExportSizeNote);
els.exportCustomHeight.addEventListener("input", updateExportSizeNote);
longEdgeInput.addEventListener("input", updateExportSizeNote);
dpiInput.addEventListener("input", () => { chosenDpi = dpiInput.value; updateExportSizeNote(); });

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

  let target, dpi, maxKb = null, watermark = null;
  try {
    target = selectedExportTarget();
    dpi = selectedDpi();
    if (formatVal === "jpg" && limitBox.checked) {
      maxKb = parseInt(limitInput.value, 10);
      if (!Number.isFinite(maxKb) || maxKb < 1) throw new Error("Enter a file size limit in KB.");
    }
    if (watermarkBox.checked) {
      if (!watermarkText.value.trim()) throw new Error("Enter the watermark text, or untick the watermark.");
      watermark = {
        text: watermarkText.value,
        position: document.getElementById("export-watermark-position").value,
        size: Number(document.getElementById("export-watermark-size").value),
        opacity: Number(document.getElementById("export-watermark-opacity").value),
      };
    }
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
      quality: parseInt(qualityInput.value, 10),
      sharpen: sharpenSelect.value,
      camera_details: cameraBox.checked,
      keep_location: locationBox.checked,
      dpi,
      max_kb: maxKb,
      watermark,
    });
    const job = await pollJob("/api/export/progress", (job) => {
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

    const lowered = job && job.quality_used < parseInt(qualityInput.value, 10) && maxKb;
    alert("Exported to " + path + (lowered ? `\nJPG quality was lowered to ${job.quality_used} to fit ${maxKb} KB.` : ""));
  } catch (e) {
    alert("Export failed: " + e.message);
  } finally {
    els.exportConfirmBtn.disabled = false;
    els.exportProgressTrack.style.display = "none";
  }
});
