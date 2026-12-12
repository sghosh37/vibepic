// Copyright (C) 2026 Suman Ghosh
// SPDX-License-Identifier: GPL-3.0-only

import { post } from "../core/api.js";
import { pollJob, formatEta } from "../core/job-poll.js";
import { escapeHtml } from "../core/utils.js";
import { registerOnLibraryTabActivated, switchTab } from "../core/tabs.js";
import { state, els as developEls, applyState } from "./develop/state.js";
import { enableDevelopControls } from "./develop/index.js";
import { loadColorBands } from "./develop/color-mixer.js";
import { loadSkinRegions } from "./develop/skin.js";
import { openCullScreen, closeCullScreen, markLabel, matchesFilter } from "./cull.js";

const els = {
  chooseFolderBtn: document.getElementById("choose-folder-btn"),
  refreshLibraryBtn: document.getElementById("refresh-library-btn"),
  exportLibraryBtn: document.getElementById("export-library-btn"),
  exportProgress: document.getElementById("library-export-progress"),
  exportProgressFill: document.getElementById("library-export-progress-fill"),
  exportProgressLabel: document.getElementById("library-export-progress-label"),
  libraryPathLabel: document.getElementById("library-path-label"),
  libraryGrid: document.getElementById("library-grid"),
  recentLibrariesList: document.getElementById("recent-libraries-list"),
  folderTree: document.getElementById("folder-tree"),
  cullBtn: document.getElementById("cull-btn"),
  cullFilter: document.getElementById("cull-filter"),
};

let currentLibraryRoot = null;
let currentLibraryImages = [];
let currentFolderFilter = null; // null = "All Photos"; otherwise an array of path segments
let cullMarks = {}; // rel path -> { rating, flag }
let shownImages = []; // what the grid holds now: folder filter, then mark filter

let thumbObserver = null;

// Thumbnails vary wildly in cost - RAW files with a fast embedded preview are
// near-instant, but ones that fall back to a full half-size demosaic can take
// several hundred ms. Firing one request per visible cell with no cap meant a
// library of a few hundred photos could spawn dozens of concurrent heavy
// decodes at once, starving the rest of the app. Route everything through a
// small fixed-size worker queue instead.
const THUMBNAIL_CONCURRENCY = 4;
let thumbQueue = [];
let thumbWorkersRunning = 0;

function enqueueThumbnail(cell) {
  thumbQueue.push(cell);
  pumpThumbnailQueue();
}

function pumpThumbnailQueue() {
  while (thumbWorkersRunning < THUMBNAIL_CONCURRENCY && thumbQueue.length > 0) {
    const cell = thumbQueue.shift();
    thumbWorkersRunning++;
    loadThumbnail(cell).finally(() => {
      thumbWorkersRunning--;
      pumpThumbnailQueue();
    });
  }
}

function getThumbObserver() {
  if (!thumbObserver) {
    thumbObserver = new IntersectionObserver((entries) => {
      entries.forEach(entry => {
        if (entry.isIntersecting) {
          enqueueThumbnail(entry.target);
          thumbObserver.unobserve(entry.target);
        }
      });
    }, { root: els.libraryGrid, rootMargin: "200px" });
  }
  return thumbObserver;
}

async function loadThumbnail(cell) {
  const relPath = cell.dataset.rel;
  try {
    const { thumb_b64 } = await post("/api/library/thumbnail", { rel_path: relPath });
    const img = cell.querySelector("img");
    img.src = "data:image/jpeg;base64," + thumb_b64;
  } catch (e) {
    cell.querySelector(".thumb-img-wrap").textContent = "⚠";
  }
}

function paintMark(cell) {
  const mark = cullMarks[cell.dataset.rel];
  cell.classList.toggle("rejected", mark?.flag === "reject");
  cell.querySelector(".mark").textContent = markLabel(mark);
}

async function openInDevelop(relPath) {
  try {
    const data = await post("/api/library/open", { rel_path: relPath });
    developEls.pathLabel.textContent = data.source_path;
    state.loaded = true;
    applyState(data);
    enableDevelopControls();
    loadColorBands();
    loadSkinRegions();
    switchTab("develop");
  } catch (e) {
    alert("Couldn't open photo: " + e.message);
  }
}

export function libraryRoot() { return currentLibraryRoot; }

// Outline the photo that is open in Develop, so it is easy to find again.
function highlightOpenPhoto() {
  const norm = p => p.replace(/\\/g, "/").toLowerCase();
  const open = norm(developEls.pathLabel.textContent);
  let current = null;
  els.libraryGrid.querySelectorAll(".thumb-cell").forEach(cell => {
    const isOpen = !!currentLibraryRoot && norm(currentLibraryRoot + "/" + cell.dataset.rel) === open;
    cell.classList.toggle("current", isOpen);
    if (isOpen) current = cell;
  });
  current?.scrollIntoView({ block: "nearest" });
}

// Folder filter, then mark filter.
function showImages() {
  const inFolder = imagesUnderFolder(currentLibraryImages, currentFolderFilter);
  const images = inFolder.filter(rel => matchesFilter(cullMarks[rel], els.cullFilter.value));
  const filtered = els.cullFilter.value !== "all";
  renderLibraryGrid(images, inFolder.length ? "No photos match this filter" : "No photos found in this folder");
  els.cullBtn.disabled = images.length === 0;
  els.exportLibraryBtn.textContent = filtered ? `Export Shown (${images.length})` : "Export All";
  els.exportLibraryBtn.disabled = images.length === 0;
  highlightOpenPhoto();
}

function renderLibraryGrid(images, emptyText) {
  shownImages = images;
  els.libraryGrid.innerHTML = "";
  thumbQueue = []; // drop any still-pending requests for a folder/filter we've navigated away from
  if (!images || images.length === 0) {
    els.libraryGrid.innerHTML = `<div id="library-empty">${emptyText}</div>`;
    return;
  }
  const observer = getThumbObserver();
  images.forEach(relPath => {
    const cell = document.createElement("div");
    cell.className = "thumb-cell";
    cell.dataset.rel = relPath;
    const name = relPath.split(/[\\/]/).pop();
    cell.innerHTML = `<div class="thumb-img-wrap"><img loading="lazy" /></div><div class="mark"></div><div class="name">${escapeHtml(name)}</div>`;
    paintMark(cell);
    cell.addEventListener("click", () => openInDevelop(relPath));
    els.libraryGrid.appendChild(cell);
    observer.observe(cell);
  });
}

// --- folder tree (built client-side from the flat image list, no backend change needed) ---
function pathParts(relPath) {
  return relPath.split(/[\\/]/);
}

function arraysEqual(a, b) {
  return a && b && a.length === b.length && a.every((v, i) => v === b[i]);
}

function buildFolderTree(images) {
  const root = { children: {} };
  images.forEach(rel => {
    const parts = pathParts(rel);
    let node = root;
    for (let i = 0; i < parts.length - 1; i++) { // walk folders, excluding the filename
      const name = parts[i];
      if (!node.children[name]) node.children[name] = { children: {} };
      node = node.children[name];
    }
  });
  return root;
}

function imagesUnderFolder(images, folderParts) {
  if (!folderParts) return images;
  return images.filter(rel => {
    const parts = pathParts(rel);
    return folderParts.every((p, i) => parts[i] === p);
  });
}

function selectFolder(parts) {
  currentFolderFilter = parts;
  renderFolderTree(buildFolderTree(currentLibraryImages));
  showImages();
}

function renderFolderTree(root) {
  els.folderTree.innerHTML = "";

  const allItem = document.createElement("div");
  allItem.className = "tree-item" + (currentFolderFilter === null ? " active" : "");
  allItem.textContent = "All Photos";
  allItem.addEventListener("click", () => selectFolder(null));
  els.folderTree.appendChild(allItem);

  function renderNode(node, parentParts, depth) {
    Object.keys(node.children).sort().forEach(name => {
      const fullParts = [...parentParts, name];
      const row = document.createElement("div");
      row.className = "tree-item" + (arraysEqual(currentFolderFilter, fullParts) ? " active" : "");
      row.style.paddingLeft = (depth * 14 + 8) + "px";
      row.textContent = name;
      row.addEventListener("click", () => selectFolder(fullParts));
      els.folderTree.appendChild(row);
      renderNode(node.children[name], fullParts, depth + 1);
    });
  }
  renderNode(root, [], 0);
}

// --- recent library folders (persisted across restarts, click to jump back in) ---
export function renderRecentLibraries(recents) {
  els.recentLibrariesList.innerHTML = "";
  if (!recents || recents.length === 0) {
    els.recentLibrariesList.innerHTML = '<div class="tree-empty">No recent folders</div>';
    return;
  }
  recents.forEach(path => {
    const row = document.createElement("div");
    row.className = "tree-item recent-item" + (path === currentLibraryRoot ? " active" : "");
    row.innerHTML = `
      <span class="recent-item-label" title="${escapeHtml(path)}">${escapeHtml(path)}</span>
      <button class="recent-item-remove" title="Remove from recent folders">×</button>`;
    row.querySelector(".recent-item-label").addEventListener("click", () => loadLibraryFolder(path));
    row.querySelector(".recent-item-remove").addEventListener("click", async e => {
      e.stopPropagation();
      const data = await post("/api/library/recent/remove", { path });
      renderRecentLibraries(data.recent_libraries);
    });
    els.recentLibrariesList.appendChild(row);
  });
}

export async function loadLibraryFolder(path) {
  const data = await post("/api/library/load", { path });
  currentLibraryRoot = data.library_root;
  currentLibraryImages = data.images;
  currentFolderFilter = null;
  cullMarks = data.cull || {};
  els.cullFilter.value = "all";
  els.cullFilter.disabled = false;
  els.libraryPathLabel.textContent = currentLibraryRoot;
  els.refreshLibraryBtn.disabled = false;
  els.exportLibraryBtn.disabled = false;
  renderFolderTree(buildFolderTree(currentLibraryImages));
  renderRecentLibraries(data.recent_libraries);
  showImages();
}

els.cullFilter.addEventListener("change", () => { els.cullFilter.blur(); showImages(); });

els.cullBtn.addEventListener("click", () => {
  els.cullBtn.blur();
  openCullScreen({
    root: currentLibraryRoot, images: shownImages, marks: cullMarks,
    onClose: showImages, onDevelop: openInDevelop,
  });
});

els.chooseFolderBtn.addEventListener("click", async () => {
  els.chooseFolderBtn.disabled = true;
  els.chooseFolderBtn.textContent = "Choosing...";
  try {
    const { path } = await post("/api/browse_folder");
    if (path) await loadLibraryFolder(path);
  } catch (e) {
    alert("Couldn't load folder: " + e.message);
  } finally {
    els.chooseFolderBtn.disabled = false;
    els.chooseFolderBtn.textContent = "Choose Folder";
  }
});

els.refreshLibraryBtn.addEventListener("click", async () => {
  if (currentLibraryRoot) await loadLibraryFolder(currentLibraryRoot);
});

function renderExportProgress(job) {
  const pct = job.total > 0 ? Math.round((job.done / job.total) * 100) : 0;
  els.exportProgressFill.style.width = pct + "%";
  const eta = formatEta(job.remaining_s);
  els.exportProgressLabel.textContent =
    `${job.done} / ${job.total}` + (job.current ? ` — ${job.current}` : "") + (eta ? ` (${eta})` : "");
}

els.exportLibraryBtn.addEventListener("click", async () => {
  if (!currentLibraryRoot) return;
  try {
    const { path: outRoot } = await post("/api/browse_folder");
    if (!outRoot) return;
    els.exportLibraryBtn.disabled = true;
    els.exportLibraryBtn.textContent = "Exporting…";
    els.exportProgress.style.display = "flex";
    els.exportProgressFill.style.width = "0%";
    els.exportProgressLabel.textContent = "";

    const only = els.cullFilter.value === "all" ? null : shownImages;
    await post("/api/library/export/start", { out_root: outRoot, rel_paths: only });
    const job = await pollJob("/api/library/export/progress", renderExportProgress);

    if (job.failed && job.failed.length > 0) {
      console.log("Export failures:", job.failed);
    }
    alert(`Exported ${job.exported.length} of ${job.total} photos to ${outRoot}` +
          (job.failed.length ? `\n${job.failed.length} failed (see console for details)` : ""));
  } catch (e) {
    alert("Export failed: " + e.message);
  } finally {
    els.exportProgress.style.display = "none";
    showImages();
  }
});

// Cells rendered while this tab was display:none never got a valid
// intersection reading in some browsers - re-observe now that layout is real.
registerOnLibraryTabActivated(() => {
  highlightOpenPhoto();
  if (!thumbObserver) return;
  document.querySelectorAll(".thumb-cell").forEach(cell => {
    if (!cell.querySelector("img").getAttribute("src")) {
      thumbObserver.unobserve(cell);
      thumbObserver.observe(cell);
    }
  });
});

export function resetLibraryState() {
  currentLibraryRoot = null;
  currentLibraryImages = [];
  currentFolderFilter = null;
  cullMarks = {};
  shownImages = [];
  closeCullScreen();
  els.cullBtn.disabled = true;
  els.cullFilter.disabled = true;
  els.libraryPathLabel.textContent = "No library folder loaded";
  els.libraryGrid.innerHTML = "";
  els.folderTree.innerHTML = "";
  els.recentLibrariesList.innerHTML = "";
  els.refreshLibraryBtn.disabled = true;
  els.exportLibraryBtn.disabled = true;
}
