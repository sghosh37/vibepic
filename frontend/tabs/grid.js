// Copyright (C) 2026 Suman Ghosh
// SPDX-License-Identifier: GPL-3.0-only

// Composition-guide grid overlay, shared across every tab with a photo
// preview (Develop's canvas, Tether's capture preview) - a single "g"
// keypress and a single on/off state drive whichever preview is currently
// visible, rather than each tab having its own separate toggle. Adding a
// new grid TYPE later (golden ratio, diagonal, ...) only means appending to
// GRID_TYPES; adding a new PREVIEW SURFACE later only means one
// registerGridTarget() call - neither touches this toggle/render core.
//
// Deliberately its own top-level tabs/grid.js, not inside tabs/develop/ -
// tether.js (a sibling tab, not a child of develop/) needs to register a
// target too, and this app's existing convention is that tabs never import
// from inside another tab's own folder (see core/tabs.js's header comment).

const GRID_TYPES = [
  {
    id: "thirds",
    label: "Rule of Thirds (3×3)",
    // Fractional (0..1) image-space line coordinates, so every type is
    // resolution-independent - renderInto() converts to actual on-screen
    // pixels against each target's own current image size.
    lines: () => [
      { x1: 1 / 3, y1: 0, x2: 1 / 3, y2: 1 },
      { x1: 2 / 3, y1: 0, x2: 2 / 3, y2: 1 },
      { x1: 0, y1: 1 / 3, x2: 1, y2: 1 / 3 },
      { x1: 0, y1: 2 / 3, x2: 1, y2: 2 / 3 },
    ],
  },
];

let activeGridIndex = 0;
let gridEnabled = false;

// { getImg, getViewport, getOverlay, isReady } - getImg/getOverlay are
// getters (not static elements) since a preview's <img> can be
// destroyed/recreated (Tether rebuilds it on every new capture/strip click).
const targets = [];

export function registerGridTarget(target) {
  targets.push(target);
}

export function toggleGrid() {
  gridEnabled = !gridEnabled;
  reprojectAllGrids();
}

export function reprojectAllGrids() {
  targets.forEach(renderInto);
}

function renderInto({ getImg, getViewport, getOverlay, isReady }) {
  const overlayEl = getOverlay();
  if (!gridEnabled || !isReady()) {
    overlayEl.style.display = "none";
    overlayEl.innerHTML = "";
    return;
  }
  const imgEl = getImg();
  const imgRect = imgEl ? imgEl.getBoundingClientRect() : null;
  if (!imgRect || imgRect.width === 0 || imgRect.height === 0) {
    overlayEl.style.display = "none";
    return;
  }
  const viewportRect = getViewport().getBoundingClientRect();
  const offsetX = imgRect.left - viewportRect.left;
  const offsetY = imgRect.top - viewportRect.top;

  const svgNs = "http://www.w3.org/2000/svg";
  overlayEl.innerHTML = "";
  GRID_TYPES[activeGridIndex].lines().forEach(({ x1, y1, x2, y2 }) => {
    const line = document.createElementNS(svgNs, "line");
    line.setAttribute("class", "grid-line");
    line.setAttribute("x1", offsetX + x1 * imgRect.width);
    line.setAttribute("y1", offsetY + y1 * imgRect.height);
    line.setAttribute("x2", offsetX + x2 * imgRect.width);
    line.setAttribute("y2", offsetY + y2 * imgRect.height);
    overlayEl.appendChild(line);
  });
  overlayEl.style.display = "block";
}

// Global, not scoped to any one tab - "g" works the same regardless of
// which preview surface is currently showing.
window.addEventListener("keydown", (e) => {
  if (e.key.toLowerCase() !== "g" || e.ctrlKey || e.metaKey || e.altKey) return;
  const tag = document.activeElement ? document.activeElement.tagName : "";
  if (tag === "INPUT" || tag === "TEXTAREA") return; // don't hijack typing "g" into a text field
  e.preventDefault();
  toggleGrid();
});

// Switching tabs by click (not "g") doesn't otherwise trigger a reproject -
// without this, a grid left on while leaving Develop wouldn't reappear on
// Tether's preview until the next zoom change or "g" press. Listens on the
// tab buttons directly rather than importing from core/tabs.js, which is
// deliberately kept tab-agnostic (see its own header comment). The
// setTimeout lets the .view.active class swap (and layout) happen first, so
// the newly-visible target's image actually has a real bounding rect.
document.querySelectorAll("#tab-bar .tab-btn").forEach(btn => {
  btn.addEventListener("click", () => setTimeout(reprojectAllGrids, 0));
});
