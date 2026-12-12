// Copyright (C) 2026 Suman Ghosh
// SPDX-License-Identifier: GPL-3.0-only

// Full-screen culling for the Library: rate, pick and reject from the camera's
// embedded previews, optionally two photos side by side. Marks are saved in the
// library catalog; no photo file is ever changed, moved or deleted.
import { post } from "../core/api.js";

const $ = id => document.getElementById(id);
const screen = $("cull-screen");
const stage = $("cull-stage");
const panes = Array.from(stage.querySelectorAll(".cull-pane"));

let session = null; // { root, images, marks, onClose, onDevelop }
let slots = [0, 1]; // image index shown in each pane
let focused = 0;
let comparing = false;
let zoomed = false;
let origin = [50, 50]; // zoom centre, percent
let saveChain = Promise.resolve(); // keeps marks arriving in keypress order

export function markLabel(mark) {
  if (!mark) return "";
  const flag = mark.flag === "pick" ? "✓" : mark.flag === "reject" ? "✕" : "";
  return [flag, "★".repeat(mark.rating || 0)].filter(Boolean).join(" ");
}

export function matchesFilter(mark, filter) {
  const rating = mark?.rating || 0;
  const flag = mark?.flag || null;
  if (filter === "all") return true;
  if (filter === "pick" || filter === "reject") return flag === filter;
  if (filter === "not-reject") return flag !== "reject";
  if (filter === "unmarked") return !flag && !rating;
  return rating >= Number(filter);
}

function previewUrl(index, full) {
  const q = new URLSearchParams({ rel: session.images[index], root: session.root });
  if (full) q.set("size", "full");
  return "/api/library/preview?" + q;
}

function applyZoom(img) {
  if (!zoomed || !img.naturalWidth) { img.style.transform = ""; return; }
  img.style.transformOrigin = `${origin[0]}% ${origin[1]}%`;
  img.style.transform = `scale(${Math.max(1, img.naturalWidth / img.offsetWidth)})`;
}

function render() {
  stage.classList.toggle("comparing", comparing);
  stage.classList.toggle("zoomed", zoomed);
  panes.forEach((pane, side) => {
    const visible = side === 0 || comparing;
    pane.style.display = visible ? "" : "none";
    pane.classList.toggle("focused", side === focused);
    if (!visible) return;
    const index = slots[side];
    const rel = session.images[index];
    const img = pane.querySelector("img");
    const url = previewUrl(index, zoomed);
    if (img.dataset.url !== url) {
      img.dataset.url = url;
      img.src = url;
    }
    applyZoom(img);
    pane.querySelector(".cull-caption").textContent =
      [rel.split(/[\\/]/).pop(), markLabel(session.marks[rel])].filter(Boolean).join("  ");
  });
  const mark = session.marks[session.images[slots[focused]]] || {};
  screen.querySelectorAll("[data-flag]").forEach(b => b.classList.toggle("active", !!b.dataset.flag && b.dataset.flag === mark.flag));
  screen.querySelectorAll("[data-rating]").forEach(b => b.classList.toggle("active", mark.rating > 0 && Number(b.dataset.rating) === mark.rating));
  const flags = session.images.map(rel => session.marks[rel]?.flag);
  $("cull-count").textContent = `${slots[focused] + 1} / ${session.images.length} · ` +
    `${flags.filter(f => f === "pick").length} picked · ${flags.filter(f => f === "reject").length} rejected`;
  $("cull-compare-btn").classList.toggle("active", comparing);
  $("cull-zoom-btn").classList.toggle("active", zoomed);
  // Fetch the neighbours ahead of time so moving feels instant.
  [1, 2, -1].forEach(step => {
    const i = slots[focused] + step;
    if (i >= 0 && i < session.images.length) new Image().src = previewUrl(i, false);
  });
}

function move(step) {
  const next = slots[focused] + step;
  if (next < 0 || next >= session.images.length) return;
  slots[focused] = next;
  render();
}

function mark(changes) {
  const rel = session.images[slots[focused]];
  const marks = session.marks;
  marks[rel] = { rating: 0, flag: null, ...marks[rel], ...changes };
  saveChain = saveChain
    .then(() => post("/api/library/cull", { rel_path: rel, changes }))
    .catch(e => alert(`Couldn't save the mark for ${rel}: ${e.message}`));
  // In compare view the marked photo stays put, so the pair doesn't change under you.
  if ($("cull-advance").checked && !comparing && slots[0] < session.images.length - 1) move(1);
  else render();
}

function toggleCompare() {
  if (session.images.length < 2) return;
  comparing = !comparing;
  if (comparing) {
    // Keep this photo on the left, put its neighbour on the right and move that one.
    const here = Math.min(slots[0], session.images.length - 2);
    slots = [here, here + 1];
    focused = 1;
  } else {
    slots[0] = slots[focused];
    focused = 0;
  }
  render();
}

function toggleZoom() {
  zoomed = !zoomed;
  origin = [50, 50];
  render();
}

function develop() {
  const { onDevelop, images } = session;
  const rel = images[slots[focused]];
  closeCullScreen();
  onDevelop(rel);
}

export function openCullScreen(options) {
  if (!options.images.length) return;
  // A copy of the list: marking must not make photos vanish from under the cursor.
  session = { ...options, images: [...options.images] };
  slots = [0, Math.min(1, session.images.length - 1)];
  focused = 0;
  comparing = zoomed = false;
  screen.style.display = "flex";
  render();
}

export function closeCullScreen() {
  if (!session) return;
  const { onClose } = session;
  screen.style.display = "none";
  panes.forEach(p => { const img = p.querySelector("img"); img.removeAttribute("src"); delete img.dataset.url; });
  session = null;
  onClose();
}

panes.forEach((pane, side) => {
  const img = pane.querySelector("img");
  img.addEventListener("load", () => applyZoom(img));
  pane.addEventListener("click", () => {
    if (comparing && focused !== side) { focused = side; render(); }
    else toggleZoom();
  });
});
stage.addEventListener("mousemove", e => {
  if (!zoomed) return;
  const pane = e.target.closest(".cull-pane");
  if (!pane) return;
  const r = pane.getBoundingClientRect();
  origin = [(e.clientX - r.left) / r.width * 100, (e.clientY - r.top) / r.height * 100];
  panes.forEach(p => applyZoom(p.querySelector("img"))); // both sides show the same spot
});

screen.querySelectorAll("[data-flag]").forEach(b => b.addEventListener("click", () => mark({ flag: b.dataset.flag || null })));
screen.querySelectorAll("[data-rating]").forEach(b => b.addEventListener("click", () => mark({ rating: Number(b.dataset.rating) })));
$("cull-prev-btn").addEventListener("click", () => move(-1));
$("cull-next-btn").addEventListener("click", () => move(1));
$("cull-compare-btn").addEventListener("click", toggleCompare);
$("cull-zoom-btn").addEventListener("click", toggleZoom);
$("cull-develop-btn").addEventListener("click", develop);
$("cull-close-btn").addEventListener("click", closeCullScreen);
screen.addEventListener("click", e => e.target.closest("button, input")?.blur());

// Capture phase, so Develop's own single-key shortcuts stay quiet while culling.
window.addEventListener("keydown", e => {
  if (!session) return;
  e.stopPropagation();
  if (e.ctrlKey || e.metaKey || e.altKey) return;
  const key = e.key.toLowerCase();
  const actions = {
    arrowleft: () => move(-1), arrowright: () => move(1), " ": () => move(1),
    p: () => mark({ flag: "pick" }), x: () => mark({ flag: "reject" }), u: () => mark({ flag: null }),
    z: toggleZoom, c: toggleCompare, enter: develop, escape: closeCullScreen,
    tab: () => { if (comparing) { focused = 1 - focused; render(); } },
  };
  const action = /^[0-5]$/.test(key) ? () => mark({ rating: Number(key) }) : actions[key];
  if (!action) return;
  e.preventDefault();
  if (!e.repeat || key.startsWith("arrow")) action();
}, true);
window.addEventListener("resize", () => { if (session) render(); });
