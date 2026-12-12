// Copyright (C) 2026 Suman Ghosh
// SPDX-License-Identifier: GPL-3.0-only

// Hold-to-compare "Before" view for the Develop tab.
//
// Holding the Before button (or the backslash key, as in Lightroom) shows the
// photo exactly as decoded, with every edit switched off. Releasing returns
// to the edited preview. The original is drawn on a separate overlay <img>
// pinned over the preview, so the edited preview, the histogram and any edit
// that finishes while you're holding are never touched or lost.

import { els } from "./state.js";

const beforeImg = document.getElementById("before-img");
const beforeBadge = document.getElementById("before-badge");
const beforeBtn = document.getElementById("before-btn");

let showing = false;
let requestSeq = 0;

// Same trick as the clipping overlay: copy the preview's layout box and CSS
// transform so the overlay follows zoom and pan. Called from the zoom code.
export function syncBeforeOverlay() {
  if (!showing) return;
  const img = els.previewImg;
  beforeImg.style.left = img.offsetLeft + "px";
  beforeImg.style.top = img.offsetTop + "px";
  beforeImg.style.width = img.offsetWidth + "px";
  beforeImg.style.height = img.offsetHeight + "px";
  beforeImg.style.transform = img.style.transform;
}

function hide() {
  showing = false;
  requestSeq++; // cancel any fetch still in flight
  beforeImg.style.display = "none";
  beforeBadge.style.display = "none";
  beforeBtn.classList.remove("active");
}

async function show() {
  if (showing || els.previewImg.style.display === "none") return;
  showing = true;
  beforeBtn.classList.add("active");
  const seq = ++requestSeq;
  try {
    const res = await fetch("/api/preview/original");
    const data = await res.json();
    // Released (or a newer press) while the request was in flight.
    if (!showing || seq !== requestSeq) return;
    if (!data.preview_b64) { hide(); return; }
    beforeImg.src = "data:image/jpeg;base64," + data.preview_b64;
    beforeImg.style.display = "block";
    beforeBadge.style.display = "block";
    syncBeforeOverlay();
  } catch (err) {
    hide();
  }
}

beforeBtn.addEventListener("mousedown", (e) => { e.preventDefault(); show(); });
window.addEventListener("mouseup", hide);
beforeBtn.addEventListener("mouseleave", hide);

window.addEventListener("keydown", (e) => {
  if (e.key !== "\\" || e.repeat || e.ctrlKey || e.metaKey || e.altKey) return;
  const tag = document.activeElement ? document.activeElement.tagName : "";
  if (tag === "INPUT" || tag === "TEXTAREA") return;
  e.preventDefault();
  show();
});
window.addEventListener("keyup", (e) => { if (e.key === "\\") hide(); });
window.addEventListener("blur", hide);
window.addEventListener("resize", syncBeforeOverlay);
