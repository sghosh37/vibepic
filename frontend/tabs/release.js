// Copyright (C) 2026 Suman Ghosh
// SPDX-License-Identifier: GPL-3.0-only

// Release tab: this file owns the Digital / Physical sub-tab toggle. Digital
// export lives in release/digital.js; Physical is still a placeholder.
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
