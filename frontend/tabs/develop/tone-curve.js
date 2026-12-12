// Copyright (C) 2026 Suman Ghosh
// SPDX-License-Identifier: GPL-3.0-only

// Point curve editor. The curve maths matches curve_values() in ops.py, so the
// line drawn here is the mapping applied to the photo.
import { state, applyLightweightUpdate, registerPanelRefresh } from "./state.js";
import { post } from "../../core/api.js";

const canvas = document.getElementById("curve-canvas");
const ctx = canvas.getContext("2d");
const tabs = Array.from(document.querySelectorAll("#curve-channels button[data-channel]"));

const CHANNELS = ["rgb", "red", "green", "blue"];
const COLORS = { rgb: "#555", red: "#d22", green: "#1a8f3c", blue: "#2457d6" };
const MAX_POINTS = 16, GRAB = 0.045, MIN_GAP = 0.01;
const identity = () => [[0, 0], [1, 1]];
const isIdentity = p => p.length === 2 && p[0][0] === 0 && p[0][1] === 0 && p[1][0] === 1 && p[1][1] === 1;

let curves = Object.fromEntries(CHANNELS.map(c => [c, identity()]));
let channel = "rgb";
let dragging = -1;
let timer = null;

const clamp01 = v => Math.min(1, Math.max(0, v));

function curveFunction(points) {
  const n = points.length;
  const h = [], d = [];
  for (let i = 0; i < n - 1; i++) {
    h.push(points[i + 1][0] - points[i][0]);
    d.push((points[i + 1][1] - points[i][1]) / h[i]);
  }
  const m = [d[0]];
  for (let i = 1; i < n - 1; i++) m.push(d[i - 1] * d[i] <= 0 ? 0 : (d[i - 1] + d[i]) / 2);
  m.push(d[n - 2]);
  for (let i = 0; i < n - 1; i++) {
    if (d[i] === 0) { m[i] = m[i + 1] = 0; continue; }
    const a = m[i] / d[i], b = m[i + 1] / d[i], len = a * a + b * b;
    if (len > 9) { m[i] = 3 * a * d[i] / Math.sqrt(len); m[i + 1] = 3 * b * d[i] / Math.sqrt(len); }
  }
  return x => {
    let i = 0;
    while (i < n - 2 && x >= points[i + 1][0]) i++;
    const t = clamp01((x - points[i][0]) / h[i]), t2 = t * t, t3 = t2 * t;
    return clamp01((2 * t3 - 3 * t2 + 1) * points[i][1] + (t3 - 2 * t2 + t) * h[i] * m[i]
      + (-2 * t3 + 3 * t2) * points[i + 1][1] + (t3 - t2) * h[i] * m[i + 1]);
  };
}

function draw() {
  const w = canvas.width, hgt = canvas.height;
  const X = x => x * w, Y = y => (1 - y) * hgt;
  ctx.clearRect(0, 0, w, hgt);
  ctx.globalAlpha = state.loaded ? 1 : 0.4;
  ctx.lineWidth = 1;
  ctx.strokeStyle = "rgba(128,128,128,0.25)";
  ctx.beginPath();
  for (let i = 1; i < 4; i++) {
    ctx.moveTo(X(i / 4), 0); ctx.lineTo(X(i / 4), hgt);
    ctx.moveTo(0, Y(i / 4)); ctx.lineTo(w, Y(i / 4));
  }
  ctx.moveTo(0, hgt); ctx.lineTo(w, 0);
  ctx.stroke();

  const line = (name, width, alpha) => {
    const f = curveFunction(curves[name]);
    ctx.globalAlpha = (state.loaded ? 1 : 0.4) * alpha;
    ctx.strokeStyle = COLORS[name];
    ctx.lineWidth = width;
    ctx.beginPath();
    for (let px = 0; px <= w; px += 2) ctx[px ? "lineTo" : "moveTo"](px, Y(f(px / w)));
    ctx.stroke();
  };
  CHANNELS.filter(c => c !== channel && !isIdentity(curves[c])).forEach(c => line(c, 2, 0.35));
  line(channel, 4, 1);
  ctx.fillStyle = COLORS[channel];
  curves[channel].forEach(([x, y]) => {
    ctx.beginPath(); ctx.arc(X(x), Y(y), 9, 0, Math.PI * 2); ctx.fill();
  });
  ctx.globalAlpha = 1;
}

function commit() {
  clearTimeout(timer);
  timer = setTimeout(async () => {
    const params = Object.fromEntries(CHANNELS.map(c => [c, curves[c].map(p => [...p])]));
    applyLightweightUpdate(await post("/api/adjust", { type: "tone_curve", params }));
  }, 150);
}

function position(e) {
  const r = canvas.getBoundingClientRect();
  return [clamp01((e.clientX - r.left) / r.width), clamp01(1 - (e.clientY - r.top) / r.height)];
}

const nearest = ([x, y]) => curves[channel].findIndex(p => Math.hypot(p[0] - x, p[1] - y) < GRAB);
const rounded = v => Math.round(v * 1000) / 1000;

canvas.addEventListener("pointerdown", e => {
  if (!state.loaded || e.button !== 0) return;
  const at = position(e), points = curves[channel];
  dragging = nearest(at);
  if (dragging < 0 && points.length < MAX_POINTS && !points.some(p => Math.abs(p[0] - at[0]) < MIN_GAP)) {
    points.push([rounded(at[0]), rounded(at[1])]);
    points.sort((a, b) => a[0] - b[0]);
    dragging = points.findIndex(p => p[0] === rounded(at[0]));
    draw();
    commit();
  }
  if (dragging >= 0) canvas.setPointerCapture(e.pointerId);
});

canvas.addEventListener("pointermove", e => {
  if (dragging < 0) return;
  const [x, y] = position(e), points = curves[channel];
  // A point cannot pass its neighbours.
  const low = dragging > 0 ? points[dragging - 1][0] + MIN_GAP : 0;
  const high = dragging < points.length - 1 ? points[dragging + 1][0] - MIN_GAP : 1;
  const next = [rounded(Math.min(high, Math.max(low, x))), rounded(y)];
  if (next[0] === points[dragging][0] && next[1] === points[dragging][1]) return;
  points[dragging] = next;
  draw();
  commit();
});

["pointerup", "pointercancel"].forEach(type => canvas.addEventListener(type, () => { dragging = -1; }));

canvas.addEventListener("dblclick", e => {
  if (!state.loaded) return;
  const i = nearest(position(e)), points = curves[channel];
  if (i <= 0 || i >= points.length - 1) return; // the two end points stay
  points.splice(i, 1);
  draw();
  commit();
});

tabs.forEach(button => button.addEventListener("click", () => {
  channel = button.dataset.channel;
  tabs.forEach(b => b.classList.toggle("active", b === button));
  draw();
}));

document.getElementById("curve-reset").addEventListener("click", () => {
  if (!state.loaded || isIdentity(curves[channel])) return;
  curves[channel] = identity();
  draw();
  commit();
});

registerPanelRefresh(() => {
  if (dragging >= 0) return; // don't fight the pointer
  const op = state.ops.find(o => o.type === "tone_curve" && o.is_singleton);
  curves = Object.fromEntries(CHANNELS.map(c => {
    const points = op?.params[c];
    return [c, points && points.length >= 2 ? points.map(p => [...p]) : identity()];
  }));
  draw();
}, { lightweight: true });

draw();
