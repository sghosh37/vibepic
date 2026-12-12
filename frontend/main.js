// Copyright (C) 2026 Suman Ghosh
// SPDX-License-Identifier: GPL-3.0-only

// Entry point - loaded via <script type="module" src="main.js"> in
// index.html's <head>. Module scripts defer until after HTML parsing
// regardless of placement, so the various top-level document.getElementById
// calls throughout these modules are safe.
import "./core/tabs.js";
import "./tabs/library.js";
import "./tabs/develop/index.js";
import "./tabs/edit.js";
import "./tabs/release.js";
import "./tabs/tether.js";
import "./tabs/recent.js";
import "./tabs/release/digital.js";
import "./tabs/release/export-presets.js";
import { fetchAppState, restoreFromAppState, refreshDataRootLabel } from "./bootstrap.js";

// --- startup ---
(async function init() {
  await refreshDataRootLabel();
  await restoreFromAppState(await fetchAppState());
})();
