// Copyright (C) 2026 Suman Ghosh
// SPDX-License-Identifier: GPL-3.0-only

import { els, applyState } from "./state.js";
import { API, post } from "../../core/api.js";
import { escapeHtml } from "../../core/utils.js";

els.metadataBtn.addEventListener("click", async () => {
  try {
    const res = await fetch(API + "/api/metadata");
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || "request failed");
    renderMetadataModal(data);
    els.metadataModal.classList.add("open");
  } catch (e) {
    alert("Couldn't load metadata: " + e.message);
  }
});

function renderMetadataModal({ editable, fields, editable_field_names, editable_current }) {
  els.metadataRawNote.style.display = editable ? "none" : "block";
  els.metadataSaveBtn.style.display = editable ? "inline-block" : "none";
  els.metadataBody.innerHTML = "";

  const editableSet = new Set(editable_field_names);

  editable_field_names.forEach(name => {
    const row = document.createElement("div");
    row.className = "meta-row editable";
    if (editable) {
      row.innerHTML = `<div class="key">${escapeHtml(name)}</div>
        <input type="text" data-field="${escapeHtml(name)}" value="${escapeHtml(editable_current[name] || "")}" />`;
    } else {
      row.innerHTML = `<div class="key">${escapeHtml(name)}</div>
        <div class="value">${escapeHtml(editable_current[name] || "(none)")}</div>`;
    }
    els.metadataBody.appendChild(row);
  });

  Object.keys(fields).sort().forEach(key => {
    if (editableSet.has(key)) return; // already shown above as an editable field
    const row = document.createElement("div");
    row.className = "meta-row";
    row.innerHTML = `<div class="key">${escapeHtml(key)}</div><div class="value">${escapeHtml(fields[key])}</div>`;
    els.metadataBody.appendChild(row);
  });
}

els.metadataSaveBtn.addEventListener("click", async () => {
  const overrides = {};
  els.metadataBody.querySelectorAll("input[data-field]").forEach(input => {
    overrides[input.dataset.field] = input.value;
  });
  try {
    const data = await post("/api/metadata/update", { overrides });
    applyState(data);
    els.metadataModal.classList.remove("open");
  } catch (e) {
    alert("Couldn't save metadata: " + e.message);
  }
});

els.metadataCloseBtn.addEventListener("click", () => els.metadataModal.classList.remove("open"));
els.metadataModal.addEventListener("click", e => {
  if (e.target === els.metadataModal) els.metadataModal.classList.remove("open");
});
