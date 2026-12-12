// Copyright (C) 2026 Suman Ghosh
// SPDX-License-Identifier: GPL-3.0-only

// "Previous" and "Recent" in the Develop toolbar: get back to the photo you
// were on after opening another by mistake.
import { post } from "../core/api.js";
import { switchTab } from "../core/tabs.js";
import { escapeHtml } from "../core/utils.js";
import { state, els as developEls, applyState } from "./develop/state.js";
import { enableDevelopControls } from "./develop/index.js";
import { loadColorBands } from "./develop/color-mixer.js";
import { loadSkinRegions } from "./develop/skin.js";
import { libraryRoot, loadLibraryFolder } from "./library.js";

const prevBtn = document.getElementById("prev-photo-btn");
const listBtn = document.getElementById("recent-photos-btn");
const popover = document.getElementById("recent-popover");

let photos = [];

const sameFile = (a, b) => a.replace(/\\/g, "/").toLowerCase() === b.replace(/\\/g, "/").toLowerCase();
const isCurrent = photo => sameFile(photo.path, developEls.pathLabel.textContent);

async function fetchPhotos() {
  try {
    ({ photos } = await (await fetch("/api/recent_photos")).json());
  } catch (e) {
    photos = [];
  }
  prevBtn.disabled = !photos.some(p => !isCurrent(p));
  listBtn.disabled = photos.length === 0;
}

async function open(photo) {
  popover.style.display = "none";
  try {
    let data;
    if (photo.library_root) {
      // Its edits live in that library's catalog, so go through the library.
      if (libraryRoot() !== photo.library_root) await loadLibraryFolder(photo.library_root);
      data = await post("/api/library/open", { rel_path: photo.rel_path });
    } else {
      data = await post("/api/load", { path: photo.path });
    }
    developEls.pathLabel.textContent = data.source_path;
    state.loaded = true;
    applyState(data);
    enableDevelopControls();
    loadColorBands();
    loadSkinRegions();
    switchTab("develop");
  } catch (e) {
    alert("Couldn't reopen photo: " + e.message);
  }
}

prevBtn.addEventListener("click", async () => {
  prevBtn.blur();
  await fetchPhotos();
  const previous = photos.find(p => !isCurrent(p)); // newest first, so pressing again toggles
  if (previous) open(previous);
});

listBtn.addEventListener("click", async e => {
  e.stopPropagation();
  listBtn.blur();
  if (popover.style.display !== "none") { popover.style.display = "none"; return; }
  await fetchPhotos(); // fresh, so thumbnails show the latest edits
  popover.innerHTML = "";
  photos.forEach(photo => {
    const item = document.createElement("button");
    item.type = "button";
    item.className = "recent-photo" + (isCurrent(photo) ? " current" : "");
    item.title = photo.path;
    item.innerHTML = `
      ${photo.thumb_b64 ? `<img src="data:image/jpeg;base64,${photo.thumb_b64}" alt="" />` : '<span class="no-thumb"></span>'}
      <span>${escapeHtml(photo.name)}${isCurrent(photo) ? " (open)" : ""}</span>`;
    item.addEventListener("click", () => { if (!isCurrent(photo)) open(photo); else popover.style.display = "none"; });
    popover.appendChild(item);
  });
  popover.style.display = "grid";
});

document.addEventListener("click", e => { if (!popover.contains(e.target)) popover.style.display = "none"; });
window.addEventListener("keydown", e => { if (e.key === "Escape") popover.style.display = "none"; });

// Every way of opening a photo sets the path label, so watch that.
new MutationObserver(fetchPhotos).observe(developEls.pathLabel, { childList: true });
