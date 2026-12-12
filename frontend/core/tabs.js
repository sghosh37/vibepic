// Copyright (C) 2026 Suman Ghosh
// SPDX-License-Identifier: GPL-3.0-only

// Generic 4-way tab switcher (Library / Develop / Edit / Release) - stays
// tab-agnostic on purpose so it never needs to import from tabs/*. The one
// tab-specific behavior (re-observing thumbnail cells when Library becomes
// active, since IntersectionObserver readings taken while display:none are
// invalid) is exposed as a registration hook instead of a direct import.
// Scoped to #tab-bar specifically, not a bare ".tab-btn" - Release's
// Digital/Physical sub-tabs reuse the same .tab-btn class for styling (see
// tabs/release.js) but must NOT be picked up here, or clicking one would
// call switchTab(undefined) and hide every view.
const tabButtons = Array.from(document.querySelectorAll("#tab-bar .tab-btn"));
const views = {
  library: document.getElementById("library-view"),
  develop: document.getElementById("develop-view"),
  edit: document.getElementById("edit-view"),
  release: document.getElementById("release-view"),
  tether: document.getElementById("tether-view"),
};

let onLibraryActivated = null;
let onReleaseActivated = null;
let onTetherActivated = null;
let onTetherDeactivated = null;

export function registerOnLibraryTabActivated(fn) {
  onLibraryActivated = fn;
}

export function registerOnReleaseTabActivated(fn) {
  onReleaseActivated = fn;
}

// Tether status polling only matters while the user's actually looking at
// the tab about to shoot - unlike Library, it doesn't need to run app-wide.
export function registerOnTetherTabActivated(activateFn, deactivateFn) {
  onTetherActivated = activateFn;
  onTetherDeactivated = deactivateFn;
}

export function switchTab(name) {
  const wasTether = document.querySelector('#tab-bar .tab-btn.active')?.dataset.tab === "tether";
  tabButtons.forEach(b => b.classList.toggle("active", b.dataset.tab === name));
  Object.entries(views).forEach(([key, view]) => view.classList.toggle("active", key === name));
  if (name === "library" && onLibraryActivated) onLibraryActivated();
  if (name === "release" && onReleaseActivated) onReleaseActivated();
  if (name === "tether" && onTetherActivated) onTetherActivated();
  if (wasTether && name !== "tether" && onTetherDeactivated) onTetherDeactivated();
}

tabButtons.forEach(btn => btn.addEventListener("click", () => switchTab(btn.dataset.tab)));
