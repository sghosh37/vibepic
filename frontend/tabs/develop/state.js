// Copyright (C) 2026 Suman Ghosh
// SPDX-License-Identifier: GPL-3.0-only

// The Develop tab's shared state, DOM-ref registry, and mutation-response
// handlers. Every Develop panel module imports ONLY from this file (never
// from another panel, never from index.js) - panels register their own
// refresh callback here instead of index.js importing every panel's render
// function, which is what breaks the cross-panel import cycle a Plan-agent
// review flagged during design (applyState/applyLightweightUpdate are
// called from nearly every panel's own commit handler, so a naive
// "index.js imports renderers, panels import applyState from index.js"
// layout is a real bidirectional cycle across almost every file).
export let state = { loaded: false, ops: [] };

export const els = {
  browseBtn: document.getElementById("browse-btn"),
  pathLabel: document.getElementById("path-label"),
  undoBtn: document.getElementById("undo-btn"),
  redoBtn: document.getElementById("redo-btn"),
  editHistoryBody: document.getElementById("edit-history-body"),
  previewImg: document.getElementById("preview-img"),
  emptyState: document.getElementById("empty-state"),
  canvasArea: document.getElementById("canvas-area"),
  zoomViewport: document.getElementById("zoom-viewport"),
  gridOverlay: document.getElementById("grid-overlay"),
  maskOverlay: document.getElementById("mask-overlay"),
  maskPolygon: document.getElementById("mask-polygon"),
  maskLine: document.getElementById("mask-line"),
  maskLineStart: document.getElementById("mask-line-start"),
  maskLineEnd: document.getElementById("mask-line-end"),
  maskEllipse: document.getElementById("mask-ellipse"),
  zoomControls: document.getElementById("zoom-controls"),
  zoomInBtn: document.getElementById("zoom-in-btn"),
  zoomOutBtn: document.getElementById("zoom-out-btn"),
  zoomLevelLabel: document.getElementById("zoom-level"),
  colorMixerBody: document.getElementById("color-mixer-body"),
  skinRegionsBody: document.getElementById("skin-regions-body"),
  lassoToolBtn: document.getElementById("lasso-tool-btn"),
  gradientToolBtn: document.getElementById("gradient-tool-btn"),
  radialToolBtn: document.getElementById("radial-tool-btn"),
  maskHint: document.getElementById("mask-hint"),
  masksBody: document.getElementById("masks-body"),
  aiInput: document.getElementById("ai-input"),
  aiBtn: document.getElementById("ai-btn"),
  aiStatus: document.getElementById("ai-status"),
  aiProposalModal: document.getElementById("ai-proposal-modal"),
  aiProposalMessage: document.getElementById("ai-proposal-message"),
  aiProposalDiffs: document.getElementById("ai-proposal-diffs"),
  aiApplyBtn: document.getElementById("ai-apply-btn"),
  aiDiscardBtn: document.getElementById("ai-discard-btn"),
  aiOpsLog: document.getElementById("ai-ops-log"),
  exportBtn: document.getElementById("export-btn"),
  sliders: Array.from(document.querySelectorAll(".slider-row")),

  metadataBtn: document.getElementById("metadata-btn"),
  metadataModal: document.getElementById("metadata-modal"),
  metadataBody: document.getElementById("metadata-body"),
  metadataRawNote: document.getElementById("metadata-raw-note"),
  metadataCloseBtn: document.getElementById("metadata-close-btn"),
  metadataSaveBtn: document.getElementById("metadata-save-btn"),

  exportModal: document.getElementById("export-modal"),
  exportCloseBtn: document.getElementById("export-close-btn"),
  exportConfirmBtn: document.getElementById("export-confirm-btn"),
  exportProgressTrack: document.getElementById("export-progress-track"),
  exportProgressFill: document.getElementById("export-progress-fill"),
  exportProgressLabel: document.getElementById("export-progress-label"),
  exportCurrentSize: document.getElementById("export-current-size"),
  exportSizeSelect: document.getElementById("export-size-select"),
  exportCustomSize: document.getElementById("export-custom-size"),
  exportCustomWidth: document.getElementById("export-custom-width"),
  exportCustomHeight: document.getElementById("export-custom-height"),
  exportSizeNote: document.getElementById("export-size-note"),
  exportOwnerInput: document.getElementById("export-owner-input"),
  exportCopyrightInput: document.getElementById("export-copyright-input"),
  exportDescriptionInput: document.getElementById("export-description-input"),
};

// Each panel calls registerPanelRefresh(fn) once at its own top level. `fn`
// receives the raw server response. Pass { lightweight: true } for panels
// that also need to stay live through the lighter applyLightweightUpdate
// path (used by every debounced slider commit, which deliberately skips the
// heavier panels - see applyLightweightUpdate below) - matches exactly
// which panels the original inline applyLightweightUpdate called.
const panelRefreshCallbacks = [];

export function registerPanelRefresh(fn, { lightweight = false } = {}) {
  panelRefreshCallbacks.push({ fn, lightweight });
}

function runPanelRefreshes(data, lightweightOnly) {
  panelRefreshCallbacks.forEach(({ fn, lightweight }) => {
    if (lightweightOnly && !lightweight) return;
    fn(data);
  });
}

export function applyState(data) {
  state.ops = data.ops || [];
  els.previewImg.src = "data:image/jpeg;base64," + data.preview_b64;
  els.previewImg.style.display = "block";
  els.emptyState.style.display = "none";
  runPanelRefreshes(data, false);
}

// Every debounced slider commit across the app (main panel, transform, crop,
// skin regions, main Color Mixer, Local Adjustments) updates just the ops
// list and preview image rather than calling the full applyState() above -
// re-rendering the entire slider/panel tree on every keystroke-level commit
// would be wasteful and would visibly stutter during a drag. But every
// mutating response now also carries fresh edit-history data (state_response()
// bundles it), so this lightweight path still needs to keep the History
// panel and AI-ops strip live - both are cheap small-list rebuilds, not a
// full panel reconstruction, so this stays fast.
export function applyLightweightUpdate(data) {
  state.ops = data.ops;
  els.previewImg.src = "data:image/jpeg;base64," + data.preview_b64;
  runPanelRefreshes(data, true);
}
