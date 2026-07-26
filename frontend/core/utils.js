// Copyright (C) 2026 Suman Ghosh
// SPDX-License-Identifier: GPL-3.0-only

export function updateTrackFill(input) {
  const min = parseFloat(input.min), max = parseFloat(input.max), val = parseFloat(input.value);
  const zeroPct = (0 - min) / (max - min) * 100;
  const valPct = (val - min) / (max - min) * 100;
  const lo = Math.min(zeroPct, valPct), hi = Math.max(zeroPct, valPct);
  input.style.background =
    `linear-gradient(to right, var(--bg-elevated) 0%, var(--bg-elevated) ${lo}%, var(--accent-dim) ${lo}%, var(--accent-dim) ${hi}%, var(--bg-elevated) ${hi}%, var(--bg-elevated) 100%)`;
}

export function escapeHtml(s) {
  return s.replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

export function formatRelativeTime(ts) {
  const deltaSec = Math.max(0, (Date.now() / 1000) - ts);
  if (deltaSec < 5) return "just now";
  if (deltaSec < 60) return `${Math.floor(deltaSec)}s ago`;
  if (deltaSec < 3600) return `${Math.floor(deltaSec / 60)}m ago`;
  return `${Math.floor(deltaSec / 3600)}h ago`;
}
