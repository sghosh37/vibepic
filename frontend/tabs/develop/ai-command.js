// Copyright (C) 2026 Suman Ghosh
// SPDX-License-Identifier: GPL-3.0-only

import { state, els, applyState } from "./state.js";
import { API, post } from "../../core/api.js";
import { escapeHtml } from "../../core/utils.js";

const HUE_PARAM_LABELS = {
  target_hue_deg: "Hue", hue_width_deg: "Hue Width",
  saturation_delta: "Saturation", luminance_delta: "Luminance",
};

function paramLabel(opType, param) {
  const row = els.sliders.find(r => r.dataset.op === opType && r.dataset.param === param);
  if (row) return row.querySelector("label").textContent;
  return HUE_PARAM_LABELS[param] || param;
}

function formatParamValue(param, value) {
  const decimals = param === "stops" ? 2 : (param === "rotate_deg" ? 1 : 0);
  return Number(value).toFixed(decimals);
}

function currentParamValue(opType, param) {
  const op = state.ops.find(o => o.type === opType && o.is_singleton);
  return op ? (op.params[param] ?? 0) : 0;
}

function renderAiProposalDiffs(opsPreview) {
  els.aiProposalDiffs.innerHTML = "";
  (opsPreview || []).forEach(entry => {
    Object.keys(entry.params).forEach(param => {
      const before = currentParamValue(entry.type, param);
      const after = entry.params[param];
      if (formatParamValue(param, before) === formatParamValue(param, after)) return;
      const row = document.createElement("div");
      row.className = "diff-row";
      row.innerHTML = `
        <div class="label">${escapeHtml(paramLabel(entry.type, param))}</div>
        <div class="values">${formatParamValue(param, before)}<span class="arrow">→</span><span class="to">${formatParamValue(param, after)}</span></div>`;
      els.aiProposalDiffs.appendChild(row);
    });
  });
}

function closeAiProposal() {
  els.aiProposalModal.classList.remove("open");
  els.aiInput.disabled = false;
}

async function submitAiCommand() {
  const cmd = els.aiInput.value.trim();
  if (!cmd) return;
  els.aiStatus.textContent = "thinking...";
  els.aiBtn.disabled = true;
  try {
    const data = await post("/api/ai_command", { command: cmd });
    els.aiStatus.textContent = data.message || "";
    if (data.status === "proposed") {
      els.previewImg.src = "data:image/jpeg;base64," + data.preview_b64;
      els.aiInput.disabled = true;
      els.aiProposalMessage.textContent = data.message || "";
      renderAiProposalDiffs(data.ops_preview);
      els.aiProposalModal.classList.add("open");
    }
  } catch (e) {
    els.aiStatus.textContent = "error: " + e.message;
  } finally {
    els.aiBtn.disabled = false;
  }
}
els.aiBtn.addEventListener("click", submitAiCommand);
els.aiInput.addEventListener("keydown", e => { if (e.key === "Enter") submitAiCommand(); });

els.aiApplyBtn.addEventListener("click", async () => {
  const data = await post("/api/ai_command/confirm", {});
  applyState(data);
  els.aiInput.value = "";
  els.aiStatus.textContent = "Applied.";
  closeAiProposal();
});

els.aiDiscardBtn.addEventListener("click", async () => {
  await post("/api/ai_command/reject", {});
  const data = await (await fetch(API + "/api/ops")).json();
  applyState(data);
  els.aiStatus.textContent = "Discarded.";
  closeAiProposal();
});

els.aiProposalModal.addEventListener("click", async e => {
  if (e.target === els.aiProposalModal) els.aiDiscardBtn.click();
});
