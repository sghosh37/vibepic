// Copyright (C) 2026 Suman Ghosh
// SPDX-License-Identifier: GPL-3.0-only

// AI ops log (a live, filtered list of currently-active AI-command and
// masked ops with permanent per-entry delete - NOT a time-travel history)
// and Edit History (a true undo/redo timeline). Kept in the same file since
// both got built together and both refresh on every mutating response.
import { state, els, applyState, registerPanelRefresh } from "./state.js";
import { post } from "../../core/api.js";
import { escapeHtml, formatRelativeTime } from "../../core/utils.js";

function renderAiOpsLog() {
  const aiOps = state.ops.filter(o => {
    const source = o.source_command || "";
    return !o.is_singleton && !source.startsWith("Color Mixer:") && !source.startsWith("Skin & Lips:") && !source.startsWith("Local Adjustment");
  });
  if (aiOps.length === 0) {
    els.aiOpsLog.innerHTML = '<div class="ai-ops-empty">No AI-generated edits yet</div>';
    return;
  }
  els.aiOpsLog.innerHTML = "";
  aiOps.forEach(op => {
    const row = document.createElement("div");
    row.className = "ai-ops-item";
    row.innerHTML = `
      <div>
        <div class="cmd">${op.source_command ? escapeHtml(op.source_command) : "(manual edit)"}</div>
        <div class="type">${op.type}</div>
      </div>
      <button class="del" data-id="${op.id}">remove</button>`;
    row.querySelector(".del").addEventListener("click", async () => {
      const data = await post("/api/op/remove", { id: op.id });
      applyState(data);
    });
    els.aiOpsLog.appendChild(row);
  });
}

// --- Edit History: a true undo/redo timeline (distinct from the AI-ops log
// above, which is a live filtered list of currently-active ops with
// permanent delete, not a time-travel history). Every mutating response
// already carries fresh history data (state_response() bundles it - see
// applyState/applyLightweightUpdate), so this just needs to render it and
// wire click-to-jump / remove. ---
function renderEditHistory(historyData) {
  if (!historyData) return;
  const { entries, current_index } = historyData;
  els.undoBtn.disabled = !state.loaded || current_index <= 0;
  els.redoBtn.disabled = !state.loaded || current_index >= (entries ? entries.length - 1 : 0);
  els.editHistoryBody.innerHTML = "";
  if (!entries || entries.length === 0) {
    els.editHistoryBody.innerHTML = '<div class="color-bands-empty">No history yet</div>';
    return;
  }
  // newest first, matching how you'd browse a timeline of recent changes
  entries.slice().reverse().forEach(entry => {
    const isCurrent = entry.index === current_index;
    const row = document.createElement("div");
    row.className = "edit-history-item" + (isCurrent ? " current" : "");
    row.innerHTML = `
      <div class="label">${escapeHtml(entry.label)}</div>
      <div class="time">${formatRelativeTime(entry.timestamp)}</div>
      ${isCurrent ? "" : '<button class="del" type="button">remove</button>'}`;
    if (!isCurrent) {
      row.addEventListener("click", async (e) => {
        if (e.target.closest(".del")) return;
        const data = await post("/api/history/jump", { index: entry.index });
        applyState(data);
      });
      row.querySelector(".del").addEventListener("click", async (e) => {
        e.stopPropagation();
        const data = await post("/api/history/remove", { index: entry.index });
        applyState(data);
      });
    }
    els.editHistoryBody.appendChild(row);
  });
}

async function triggerUndo() {
  if (!state.loaded) return;
  try {
    const data = await post("/api/undo", {});
    applyState(data);
  } catch (e) { /* nothing to undo - silently ignore */ }
}

async function triggerRedo() {
  if (!state.loaded) return;
  try {
    const data = await post("/api/redo", {});
    applyState(data);
  } catch (e) { /* nothing to redo - silently ignore */ }
}

els.undoBtn.addEventListener("click", triggerUndo);
els.redoBtn.addEventListener("click", triggerRedo);

window.addEventListener("keydown", (e) => {
  if (!(e.ctrlKey || e.metaKey) || e.key.toLowerCase() !== "z") return;
  // Don't hijack the browser's native per-field undo while editing text
  // (metadata modal, export dialog, AI command box, or any slider's
  // companion number input).
  const tag = document.activeElement ? document.activeElement.tagName : "";
  if (tag === "INPUT" || tag === "TEXTAREA") return;
  e.preventDefault();
  if (e.shiftKey) triggerRedo(); else triggerUndo();
});

registerPanelRefresh((data) => {
  renderEditHistory(data.history);
  renderAiOpsLog();
}, { lightweight: true });
