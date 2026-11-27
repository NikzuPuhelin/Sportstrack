/* Canvas charts: a line chart with a playhead and a top-down track map.  No dependencies.
   Both redraw from CSS variables, so theme changes only need ``invalidate()``. */

import { h, render } from "./dom.js";
import { clock } from "./format.js";

const cssVar = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));

function niceStep(range, target) {
  const raw = range / Math.max(1, target);
  const pow = Math.pow(10, Math.floor(Math.log10(raw)));
  const f = raw / pow;
  return (f < 1.5 ? 1 : f < 3 ? 2 : f < 7 ? 5 : 10) * pow;
}

export function niceRange(min, max, ticks = 5) {
  if (!(max > min)) max = min + 1;
  const step = niceStep(max - min, ticks);
  return { lo: Math.floor(min / step) * step, hi: Math.ceil(max / step) * step, step };
}

const TIME_STEPS = [0.5, 1, 2, 5, 10, 15, 30, 60, 120, 300, 600, 900, 1800, 3600, 7200];
export function timeTicks(t0, t1, width) {
  const target = Math.max(2, Math.floor(width / 90));
  const step = TIME_STEPS.find((s) => (t1 - t0) / s <= target) || TIME_STEPS.at(-1);
  const out = [];
  for (let t = Math.ceil(t0 / step) * step; t <= t1 + 1e-9; t += step) out.push(t);
  return out;
}

export function nearestIndex(arr, t) {
  let lo = 0, hi = arr.length - 1;
  if (hi < 0) return -1;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (arr[mid] < t) lo = mid + 1; else hi = mid;
  }
  return lo > 0 && Math.abs(arr[lo - 1] - t) <= Math.abs(arr[lo] - t) ? lo - 1 : lo;
}

class Canvas2D {
  constructor(host) {
    this.host = host;
    this.canvas = h("canvas");
    host.append(this.canvas);
    this.ctx = this.canvas.getContext("2d");
    this.w = 0; this.h = 0; this.dpr = 1;
    this._ro = new ResizeObserver(() => this.resize());
    this._ro.observe(host);
    // Subclasses call this.resize() once their own fields exist.
  }
  resize() {
    const w = this.host.clientWidth, hgt = this.host.clientHeight;
    if (!w || !hgt) return;
    this.dpr = window.devicePixelRatio || 1;
    this.w = w; this.h = hgt;
    this.canvas.width = Math.round(w * this.dpr);
    this.canvas.height = Math.round(hgt * this.dpr);
    this.onResize();
  }
  onResize() {}
  destroy() { this._ro.disconnect(); this.canvas.remove(); }
}

/* ===================================================================== line chart */

export class LineChart extends Canvas2D {
  /**
   * data = { t: [...], series: [{id, label, color, values: [...|null], hidden?}],
   *          events: [{t, type}], unit, decimals, zeroBase }
   */
  constructor(host, { onSeek = null } = {}) {
    super(host);
    this.onSeek = onSeek;
    this.data = { t: [], series: [], events: [], unit: "", decimals: 1, zeroBase: false };
    this.cursor = null;
    this.hoverT = null;
    this.dragging = false;
    this.base = document.createElement("canvas");
    this.baseDirty = true;
    this.tip = h("div", { class: "chart-tip", hidden: true });
    host.append(this.tip);

    const c = this.canvas;
    c.style.touchAction = "none";
    c.addEventListener("pointermove", (e) => { this.hoverT = this._t(e.clientX); if (this.dragging) this._seek(); this.draw(); });
    c.addEventListener("pointerdown", (e) => { c.setPointerCapture(e.pointerId); this.dragging = true; this.hoverT = this._t(e.clientX); this._seek(); });
    c.addEventListener("pointerup", () => { this.dragging = false; });
    c.addEventListener("pointerleave", () => { this.hoverT = null; this.tip.hidden = true; this.draw(); });
    this.resize();
  }

  onResize() { this.baseDirty = true; this.draw(); }
  setData(data) { this.data = { ...this.data, ...data }; this.baseDirty = true; this.draw(); }
  setCursor(t) { this.cursor = t; this.draw(); }
  invalidate() { this.baseDirty = true; this.draw(); }

  get pad() { return { l: 48, r: 16, t: 14, b: 30 }; }
  get t0() { return this.data.t.length ? this.data.t[0] : 0; }
  get t1() { return this.data.t.length ? this.data.t.at(-1) : 1; }
  _x(t) { const p = this.pad; return p.l + ((t - this.t0) / Math.max(1e-9, this.t1 - this.t0)) * (this.w - p.l - p.r); }
  _y(v) { const p = this.pad; return p.t + (1 - (v - this.yLo) / Math.max(1e-9, this.yHi - this.yLo)) * (this.h - p.t - p.b); }
  _t(clientX) {
    const r = this.canvas.getBoundingClientRect(), p = this.pad;
    const f = clamp((clientX - r.left - p.l) / Math.max(1, this.w - p.l - p.r), 0, 1);
    return this.t0 + f * (this.t1 - this.t0);
  }
  _seek() { if (this.onSeek && this.hoverT !== null) this.onSeek(this.hoverT); }

  _renderBase() {
    const { w, h: hgt, dpr } = this;
    this.base.width = this.canvas.width; this.base.height = this.canvas.height;
    const c = this.base.getContext("2d");
    c.setTransform(dpr, 0, 0, dpr, 0, 0);
    c.clearRect(0, 0, w, hgt);
    const d = this.data, p = this.pad;
    const grid = cssVar("--line"), axis = cssVar("--text-3");
    const visible = d.series.filter((s) => !s.hidden);

    let min = Infinity, max = -Infinity;
    for (const s of visible) for (const v of s.values) if (v !== null && v !== undefined) { if (v < min) min = v; if (v > max) max = v; }
    if (!Number.isFinite(min)) { min = 0; max = 1; }
    if (d.zeroBase) min = Math.min(0, min);
    const { lo, hi, step } = niceRange(min, max);
    this.yLo = lo; this.yHi = hi;

    c.font = `500 11px ${cssVar("--font")}`;
    c.textBaseline = "middle"; c.textAlign = "right";
    c.lineWidth = 1;
    for (let v = lo; v <= hi + step * 1e-6; v += step) {
      const y = Math.round(this._y(v)) + 0.5;
      c.strokeStyle = grid; c.beginPath(); c.moveTo(p.l, y); c.lineTo(w - p.r, y); c.stroke();
      c.fillStyle = axis; c.fillText(Number(v.toFixed(2)).toString(), p.l - 8, y);
    }
    c.textAlign = "center"; c.textBaseline = "top";
    for (const t of timeTicks(this.t0, this.t1, w - p.l - p.r)) {
      const x = Math.round(this._x(t)) + 0.5;
      c.strokeStyle = grid; c.beginPath(); c.moveTo(x, hgt - p.b); c.lineTo(x, hgt - p.b + 4); c.stroke();
      c.fillStyle = axis; c.fillText(clock(t), x, hgt - p.b + 8);
    }
    c.textAlign = "left"; c.textBaseline = "alphabetic"; c.fillStyle = axis;
    if (d.unit) c.fillText(d.unit, p.l, p.t - 3);

    c.lineJoin = "round"; c.lineCap = "round";
    for (const s of visible) {
      c.strokeStyle = s.color; c.lineWidth = 1.8; c.beginPath();
      let pen = false;
      for (let i = 0; i < d.t.length; i++) {
        const v = s.values[i];
        if (v === null || v === undefined) { pen = false; continue; }
        const x = this._x(d.t[i]), y = this._y(v);
        if (pen) c.lineTo(x, y); else c.moveTo(x, y);
        pen = true;
      }
      c.stroke();
    }
    // event markers sit on the time axis
    for (const e of d.events || []) {
      if (e.t < this.t0 || e.t > this.t1) continue;
      const x = this._x(e.t), y = hgt - p.b;
      c.fillStyle = cssVar("--warn");
      c.beginPath(); c.moveTo(x, y - 7); c.lineTo(x + 4.5, y - 2.5); c.lineTo(x, y + 2); c.lineTo(x - 4.5, y - 2.5); c.closePath(); c.fill();
    }
    this.baseDirty = false;
  }

  draw() {
    if (!this.w) return;
    if (this.baseDirty) this._renderBase();
    const { ctx, w, h: hgt, dpr } = this;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, hgt);
    ctx.drawImage(this.base, 0, 0, w, hgt);
    const p = this.pad;
    if (this.hoverT !== null && this.data.t.length) {
      const x = Math.round(this._x(this.hoverT)) + 0.5;
      ctx.strokeStyle = cssVar("--text-3"); ctx.setLineDash([3, 3]); ctx.lineWidth = 1;
      ctx.beginPath(); ctx.moveTo(x, p.t); ctx.lineTo(x, hgt - p.b); ctx.stroke(); ctx.setLineDash([]);
      const i = nearestIndex(this.data.t, this.hoverT);
      for (const s of this.data.series) {
        const v = s.values[i];
        if (s.hidden || v === null || v === undefined) continue;
        ctx.fillStyle = s.color; ctx.strokeStyle = cssVar("--surface"); ctx.lineWidth = 2;
        ctx.beginPath(); ctx.arc(this._x(this.data.t[i]), this._y(v), 4, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
      }
      this._tip(i);
    }
    if (this.cursor !== null && this.cursor >= this.t0 && this.cursor <= this.t1) {
      const x = Math.round(this._x(this.cursor)) + 0.5, accent = cssVar("--accent");
      ctx.strokeStyle = accent; ctx.lineWidth = 1.5;
      ctx.beginPath(); ctx.moveTo(x, p.t); ctx.lineTo(x, hgt - p.b); ctx.stroke();
      ctx.fillStyle = accent; ctx.beginPath(); ctx.arc(x, p.t, 4, 0, Math.PI * 2); ctx.fill();
    }
  }

  _tip(i) {
    const d = this.data;
    const rows = d.series.filter((s) => !s.hidden && s.values[i] !== null && s.values[i] !== undefined);
    if (!rows.length) { this.tip.hidden = true; return; }
    const dec = d.decimals ?? 1;
    render(this.tip, 
      h("div", { class: "t" }, clock(d.t[i], 1)),
      ...rows.map((s) => h("div", { class: "r" },
        h("i", { class: "chip-dot", style: { background: s.color } }), h("span", {}, s.label),
        h("b", {}, `${s.values[i].toFixed(dec)}${d.unit ? ` ${d.unit}` : ""}`))),
    );
    this.tip.hidden = false;
    const x = this._x(d.t[i]);
    const tw = this.tip.offsetWidth || 140;
    this.tip.style.left = `${clamp(x + 14, 4, this.w - tw - 4)}px`;
    this.tip.style.top = "8px";
  }

  destroy() { super.destroy(); this.tip.remove(); }
}

/* ===================================================================== track map */

function textOn(hex) {
  const m = /^#?([0-9a-f]{6})$/i.exec(hex);
  if (!m) return "#fff";
  const n = parseInt(m[1], 16), r = (n >> 16) & 255, g = (n >> 8) & 255, b = n & 255;
  return (0.299 * r + 0.587 * g + 0.114 * b) / 255 > 0.62 ? "#1b212a" : "#ffffff";
}

export class PitchMap extends Canvas2D {
  /** data = { bounds:{x:[lo,hi], y:[lo,hi]}, t:[...], players:[{id,color,x,y}], objects:[{id,color,x,y}] } */
  constructor(host) {
    super(host);
    this.data = { bounds: null, t: [], players: [], objects: [] };
    this.cursor = 0;
    this.trailSeconds = 8;
    this.resize();
  }
  onResize() { this.draw(); }
  setData(d) { this.data = d; this.draw(); }
  setCursor(t) { this.cursor = t; this.draw(); }
  invalidate() { this.draw(); }

  draw() {
    if (!this.w) return;
    const { ctx, w, h: hgt, dpr } = this, d = this.data;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, hgt);
    if (!d.bounds || !d.t.length) {
      ctx.fillStyle = cssVar("--text-3"); ctx.font = `500 13px ${cssVar("--font")}`; ctx.textAlign = "center";
      ctx.fillText("No positions in this session", w / 2, hgt / 2);
      return;
    }
    const [x0, x1] = d.bounds.x, [y0, y1] = d.bounds.y, pad = 26;
    const scale = Math.min((w - 2 * pad) / (x1 - x0), (hgt - 2 * pad) / (y1 - y0));
    const ox = (w - (x1 - x0) * scale) / 2, oy = (hgt - (y1 - y0) * scale) / 2;
    const X = (x) => ox + (x - x0) * scale, Y = (y) => hgt - (oy + (y - y0) * scale);

    // field
    const rx = X(x0), ry = Y(y1), rw = (x1 - x0) * scale, rh = (y1 - y0) * scale;
    ctx.fillStyle = cssVar("--surface"); ctx.strokeStyle = cssVar("--line-strong"); ctx.lineWidth = 1;
    ctx.beginPath(); ctx.roundRect(rx, ry, rw, rh, 10); ctx.fill(); ctx.stroke();
    const gridM = [1, 2, 5, 10, 20, 50].find((g) => g * scale >= 34) || 50;
    ctx.save(); ctx.beginPath(); ctx.roundRect(rx, ry, rw, rh, 10); ctx.clip();
    ctx.strokeStyle = cssVar("--line"); ctx.beginPath();
    for (let gx = Math.ceil(x0 / gridM) * gridM; gx < x1; gx += gridM) { ctx.moveTo(Math.round(X(gx)) + 0.5, ry); ctx.lineTo(Math.round(X(gx)) + 0.5, ry + rh); }
    for (let gy = Math.ceil(y0 / gridM) * gridM; gy < y1; gy += gridM) { ctx.moveTo(rx, Math.round(Y(gy)) + 0.5); ctx.lineTo(rx + rw, Math.round(Y(gy)) + 0.5); }
    ctx.stroke(); ctx.restore();

    const iNow = nearestIndex(d.t, this.cursor);
    const iTrail = Math.max(0, nearestIndex(d.t, this.cursor - this.trailSeconds));
    const trail = (s, from, to, width, alpha) => {
      ctx.strokeStyle = s.color; ctx.lineWidth = width; ctx.globalAlpha = alpha; ctx.lineCap = "round"; ctx.lineJoin = "round";
      ctx.beginPath();
      let pen = false;
      for (let i = from; i <= to; i++) {
        const px = s.x[i], py = s.y[i];
        if (px === null || py === null || px === undefined || py === undefined) { pen = false; continue; }
        if (pen) ctx.lineTo(X(px), Y(py)); else ctx.moveTo(X(px), Y(py));
        pen = true;
      }
      ctx.stroke(); ctx.globalAlpha = 1;
    };
    for (const s of d.players) { trail(s, 0, d.t.length - 1, 2, 0.14); trail(s, iTrail, iNow, 3, 0.85); }
    for (const s of d.objects) { ctx.setLineDash([2, 5]); trail(s, Math.max(0, nearestIndex(d.t, this.cursor - 1.5)), iNow, 2, 0.8); ctx.setLineDash([]); }

    for (const s of d.objects) {
      const px = s.x[iNow], py = s.y[iNow];
      if (px === null || py === null || px === undefined) continue;
      ctx.fillStyle = s.color; ctx.strokeStyle = cssVar("--surface"); ctx.lineWidth = 2;
      ctx.beginPath(); ctx.arc(X(px), Y(py), 5.5, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
    }
    ctx.font = `600 10.5px ${cssVar("--font")}`; ctx.textAlign = "center"; ctx.textBaseline = "middle";
    for (const s of d.players) {
      const px = s.x[iNow], py = s.y[iNow];
      if (px === null || py === null || px === undefined) continue;
      ctx.fillStyle = s.color; ctx.strokeStyle = cssVar("--surface"); ctx.lineWidth = 2.5;
      ctx.beginPath(); ctx.arc(X(px), Y(py), 10, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
      ctx.fillStyle = textOn(s.color); ctx.fillText(String(s.id), X(px), Y(py) + 0.5);
    }

    // scale bar
    const bar = [1, 2, 5, 10, 20, 50].find((m) => m * scale >= 60) || 50;
    const bx = rx + 14, by = ry + rh - 16;
    ctx.strokeStyle = cssVar("--text-2"); ctx.lineWidth = 1.5;
    ctx.beginPath(); ctx.moveTo(bx, by); ctx.lineTo(bx + bar * scale, by); ctx.moveTo(bx, by - 4); ctx.lineTo(bx, by + 4); ctx.moveTo(bx + bar * scale, by - 4); ctx.lineTo(bx + bar * scale, by + 4); ctx.stroke();
    ctx.fillStyle = cssVar("--text-2"); ctx.font = `500 11px ${cssVar("--font")}`; ctx.textAlign = "left"; ctx.textBaseline = "alphabetic";
    ctx.fillText(`${bar} m`, bx + bar * scale + 8, by + 4);
  }
}
