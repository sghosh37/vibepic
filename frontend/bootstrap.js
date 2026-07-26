// Copyright (C) 2026 Suman Ghosh
// SPDX-License-Identifier: GPL-3.0-only

// App-level bootstrap: restoring the last photo/library on startup, and
// resetting everything after the metadata-location (data root) changes.
// Deliberately NOT under core/ - core/ stays tab-agnostic, but this module
// legitimately imports from both tabs/library.js and tabs/develop/* (opening
// the last photo has to hand off into Develop, same as a library grid click).
import { API, post } from "./core/api.js";
import { switchTab } from "./core/tabs.js";
import { state, els as developEls, applyState } from "./tabs/develop/state.js";
import { enableDevelopControls, resetDevelopState } from "./tabs/develop/index.js";
import { loadColorBands } from "./tabs/develop/color-mixer.js";
import { loadSkinRegions } from "./tabs/develop/skin.js";
import { loadLibraryFolder, renderRecentLibraries, resetLibraryState } from "./tabs/library.js";

const els = {
  dataRootLabel: document.getElementById("data-root-label"),
  changeDataRootBtn: document.getElementById("change-data-root-btn"),
};

export async function fetchAppState() {
  try {
    return await (await fetch(API + "/api/app_state")).json();
  } catch (e) {
    return {};
  }
}

export async function restoreFromAppState(appState) {
  if (appState.library_root) {
    try { await loadLibraryFolder(appState.library_root); } catch (e) { /* folder may have moved */ }
  } else if (appState.recent_libraries) {
    renderRecentLibraries(appState.recent_libraries);
  }

  if (appState.last_image) {
    try {
      const data = await post("/api/load", { path: appState.last_image });
      developEls.pathLabel.textContent = appState.last_image;
      state.loaded = true;
      applyState(data);
      enableDevelopControls();
      loadColorBands();
      loadSkinRegions();
    } catch (e) { /* file may have moved */ }
  }

  switchTab(appState.last_image ? "develop" : "library");
}

export async function refreshDataRootLabel() {
  try {
    const { data_root } = await (await fetch(API + "/api/settings")).json();
    els.dataRootLabel.textContent = data_root;
  } catch (e) { /* ignore */ }
}

function resetDevelopAndLibraryUI() {
  resetDevelopState();
  resetLibraryState();
}

// --- metadata location ---
els.changeDataRootBtn.addEventListener("click", async () => {
  try {
    const { path } = await post("/api/browse_folder");
    if (!path) return;
    if (!confirm(`Point vibepic's metadata at:\n${path}\n\nThis resets the current session (open photo, loaded library). Continue?`)) {
      return;
    }
    await post("/api/settings/data_root", { path });
    await refreshDataRootLabel();
    resetDevelopAndLibraryUI();
    await restoreFromAppState(await fetchAppState());
  } catch (e) {
    alert("Couldn't change metadata location: " + e.message);
  }
});
