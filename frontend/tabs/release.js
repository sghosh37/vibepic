// Copyright (C) 2026 Suman Ghosh
// SPDX-License-Identifier: GPL-3.0-only

// Release tab: Digital / Physical export sub-tabs. Both are placeholders for
// now (mostly a reorganization of already-existing export code, deferred) -
// this file just owns the sub-tab toggle. Split into release/digital.js and
// release/physical.js when those actually get real functionality.
const subTabButtons = Array.from(document.querySelectorAll("#release-subtabs .tab-btn"));
const subViews = {
  digital: document.getElementById("release-digital"),
  physical: document.getElementById("release-physical"),
};

function switchReleaseSubTab(name) {
  subTabButtons.forEach(b => b.classList.toggle("active", b.dataset.releaseTab === name));
  Object.entries(subViews).forEach(([key, view]) => {
    view.style.display = key === name ? "flex" : "none";
  });
}

subTabButtons.forEach(btn => btn.addEventListener("click", () => switchReleaseSubTab(btn.dataset.releaseTab)));
