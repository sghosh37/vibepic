// Copyright (C) 2026 Suman Ghosh
// SPDX-License-Identifier: GPL-3.0-only

// Live histogram + clipping warnings for the Develop tab.
//
// Everything here is computed client-side from the preview <img> the editor
// already shows (it has every edit baked in), so there is no extra server
// round trip and the histogram updates the instant a new preview loads. It
// reflects the 8-bit preview, i.e. what you will see on screen - not the raw
// sensor data.
//
//  - Histogram: R/G/B + luminance, drawn on a square-root vertical scale so
//    low-key photos (where nearly every pixel sits in the first few bins)
//    still show their shape instead of a single spike.
//  - Clipping overlay (toggle with the button or the "J" key): paints pixels
//    that are blown out (any channel near 255) red and crushed to black blue,
//    glued to the photo through zoom and pan.

import { els } from "./state.js";

const HIST_SAMPLE_MAX = 512;   // longest edge used for the histogram stats
const CLIP_SAMPLE_MAX = 1400;  // longest edge of the clipping overlay mask
const HIGH_CLIP = 250;         // any channel >= this counts as blown
const LOW_CLIP = 2;            // all channels <= this count as crushed

const box = document.getElementById("histogram-box");
const histCanvas = document.getElementById("histogram-canvas");
const clipBtn = document.getElementById("clipping-toggle-btn");
const readout = document.getElementById("histogram-readout");
const clipCanvas = document.getElementById("clip-overlay");

let clippingOn = false;
const scratch = document.createElement("canvas");
const scratchCtx = scratch.getContext("2d", { willReadFrequently: true });

function drawToScratch(img, maxDim) {
  const w0 = img.naturalWidth, h0 = img.naturalHeight;
  if (!w0 || !h0) return null;
  const scale = Math.min(1, maxDim / Math.max(w0, h0));
  const w = Math.max(1, Math.round(w0 * scale)), h = Math.max(1, Math.round(h0 * scale));
  scratch.width = w; scratch.height = h;
  scratchCtx.drawImage(img, 0, 0, w, h);
  return scratchCtx.getImageData(0, 0, w, h);
}

function computeAndDrawHistogram(img) {
  const data = drawToScratch(img, HIST_SAMPLE_MAX);
  if (!data) return;
  const px = data.data;
  const bins = [new Uint32Array(256), new Uint32Array(256), new Uint32Array(256), new Uint32Array(256)];
  let blown = 0, crushed = 0;
  const total = px.length / 4;
  for (let i = 0; i < px.length; i += 4) {
    const r = px[i], g = px[i + 1], b = px[i + 2];
    bins[0][r]++; bins[1][g]++; bins[2][b]++;
    bins[3][Math.round(0.2126 * r + 0.7152 * g + 0.0722 * b)]++;
    if (r >= HIGH_CLIP || g >= HIGH_CLIP || b >= HIGH_CLIP) blown++;
    if (r <= LOW_CLIP && g <= LOW_CLIP && b <= LOW_CLIP) crushed++;
  }

  const cw = histCanvas.width, ch = histCanvas.height;
  const ctx = histCanvas.getContext("2d");
  ctx.clearRect(0, 0, cw, ch);

  // Scale to the 99.5th-percentile-ish peak of the middle bins so a single
  // huge spike at pure black/white doesn't flatten everything else.
  let peak = 1;
  for (const arr of bins) for (let v = 1; v < 255; v++) peak = Math.max(peak, arr[v]);
  const norm = (n) => Math.min(1, Math.sqrt(n / peak));

  // faint quarter-lines
  ctx.strokeStyle = "rgba(128,128,128,0.18)";
  ctx.lineWidth = 1;
  for (let q = 1; q < 4; q++) {
    const x = Math.round((q / 4) * cw) + 0.5;
    ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, ch); ctx.stroke();
  }

  const channels = [
    { arr: bins[0], color: "rgba(224,60,60,0.55)" },
    { arr: bins[1], color: "rgba(50,190,80,0.55)" },
    { arr: bins[2], color: "rgba(70,110,235,0.55)" },
  ];
  ctx.globalCompositeOperation = "multiply";
  for (const { arr, color } of channels) {
    ctx.fillStyle = color;
    ctx.beginPath();
    ctx.moveTo(0, ch);
    for (let v = 0; v < 256; v++) ctx.lineTo((v / 255) * cw, ch - norm(arr[v]) * (ch - 2));
    ctx.lineTo(cw, ch);
    ctx.closePath();
    ctx.fill();
  }
  ctx.globalCompositeOperation = "source-over";
  // luminance outline on top
  ctx.strokeStyle = "rgba(40,40,40,0.85)";
  ctx.lineWidth = 1.2;
  ctx.beginPath();
  for (let v = 0; v < 256; v++) {
    const x = (v / 255) * cw, y = ch - norm(bins[3][v]) * (ch - 2);
    v === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y);
  }
  ctx.stroke();

  const pct = (n) => (n / total * 100);
  const fmt = (p) => p === 0 ? "0%" : p < 0.1 ? "<0.1%" : p.toFixed(p < 10 ? 1 : 0) + "%";
  readout.innerHTML =
    `<span class="hist-shadow" title="Pixels with every channel near 0">Crushed ${fmt(pct(crushed))}</span>` +
    `<span class="hist-highlight" title="Pixels with any channel near 255">Blown ${fmt(pct(blown))}</span>`;
}

// ---- clipping overlay ----

function renderClipOverlay(img) {
  const data = drawToScratch(img, CLIP_SAMPLE_MAX);
  if (!data) return;
  const { width: w, height: h } = data;
  const px = data.data;
  const out = new Uint8ClampedArray(px.length);
  for (let i = 0; i < px.length; i += 4) {
    const r = px[i], g = px[i + 1], b = px[i + 2];
    if (r >= HIGH_CLIP || g >= HIGH_CLIP || b >= HIGH_CLIP) {
      out[i] = 255; out[i + 1] = 30; out[i + 2] = 30; out[i + 3] = 215;
    } else if (r <= LOW_CLIP && g <= LOW_CLIP && b <= LOW_CLIP) {
      out[i] = 40; out[i + 1] = 90; out[i + 2] = 255; out[i + 3] = 140;
    }
  }
  clipCanvas.width = w; clipCanvas.height = h;
  clipCanvas.getContext("2d").putImageData(new ImageData(out, w, h), 0, 0);
}

// Pin the overlay canvas to the photo's on-screen box. The photo is centered
// by flexbox and then moved/zoomed with a CSS transform on the <img>, so we
// copy the layout box (offset*) and the same transform. Called from the
// zoom/pan code every time the transform changes.
export function syncClipOverlay() {
  const img = els.previewImg;
  if (!clippingOn || img.style.display === "none") {
    clipCanvas.style.display = "none";
    return;
  }
  clipCanvas.style.display = "block";
  clipCanvas.style.left = img.offsetLeft + "px";
  clipCanvas.style.top = img.offsetTop + "px";
  clipCanvas.style.width = img.offsetWidth + "px";
  clipCanvas.style.height = img.offsetHeight + "px";
  clipCanvas.style.transform = img.style.transform;
}

function setClipping(on) {
  clippingOn = on;
  clipBtn.classList.toggle("active", on);
  if (on && els.previewImg.complete) renderClipOverlay(els.previewImg);
  syncClipOverlay();
}

clipBtn.addEventListener("click", () => setClipping(!clippingOn));

window.addEventListener("keydown", (e) => {
  if (e.key.toLowerCase() !== "j" || e.ctrlKey || e.metaKey || e.altKey) return;
  const tag = document.activeElement ? document.activeElement.tagName : "";
  if (tag === "INPUT" || tag === "TEXTAREA") return;
  if (els.previewImg.style.display === "none") return;
  e.preventDefault();
  setClipping(!clippingOn);
});

window.addEventListener("resize", syncClipOverlay);

// A new preview arrives (every edit) -> refresh both. "load" fires after the
// data-URL src has decoded, so the pixels are ready.
els.previewImg.addEventListener("load", () => {
  box.style.display = "block";
  computeAndDrawHistogram(els.previewImg);
  if (clippingOn) renderClipOverlay(els.previewImg);
  syncClipOverlay();
});
