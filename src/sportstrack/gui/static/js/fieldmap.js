/* A live top-down map of everybody being tracked: team-coloured dots with their ID number, fading
   trails, balls and which player a hidden ball is believed to be with.

   The server reports positions a couple of times a second; the map dead-reckons between reports
   with the tracker's own velocity estimate and eases towards each new fix, so motion looks
   continuous.  Colours come from CSS variables, so a theme change only needs ``invalidate()``. */

import { h } from "./dom.js";

const cssVar = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));
const finite = (v) => typeof v === "number" && Number.isFinite(v);
const BALL = "#ffc400";

function niceStep(range, target) {
  const raw = range / Math.max(1, target);
  const pow = Math.pow(10, Math.floor(Math.log10(raw)));
  const f = raw / pow;
  return (f < 1.5 ? 1 : f < 3.5 ? 2 : f < 7.5 ? 5 : 10) * pow;
}

export class FieldMap {
  constructor(host) {
    this.host = host;
    this.canvas = h("canvas", { role: "img", "aria-label": "Field map" });
    host.append(this.canvas);
    this.ctx = this.canvas.getContext("2d");
    this.w = 0; this.h = 0; this.dpr = 1;
    this.tracks = new Map();   // player id -> {tx, ty, vx, vy, t0, x, y, color, predicted, trail, seen}
    this.balls = new Map();
    this.view = null;          // {cx, cy, span} eased towards what is in play
    this.running = true;
    this._ro = new ResizeObserver(() => this.resize());
    this._ro.observe(host);
    this._raf = requestAnimationFrame((t) => this.frame(t));
    this.resize();
  }

  resize() {
    const w = this.host.clientWidth, hgt = this.host.clientHeight;
    if (!w || !hgt) return;
    this.dpr = window.devicePixelRatio || 1;
    this.w = w; this.h = hgt;
    this.canvas.width = Math.round(w * this.dpr);
    this.canvas.height = Math.round(hgt * this.dpr);
  }

  invalidate() {}  // everything is redrawn every frame from the CSS variables

  /** Feed the latest status lists (``players`` and ``objects`` of /api/session). */
  update(players, objects) {
    const now = performance.now();
    const ids = new Set();
    for (const p of players || []) {
      if (!finite(p.x) || !finite(p.y)) continue;
      ids.add(p.id);
      let t = this.tracks.get(p.id);
      if (!t) {
        t = { x: p.x, y: p.y, trail: [], lastTrail: 0 };
        this.tracks.set(p.id, t);
      }
      Object.assign(t, { tx: p.x, ty: p.y, vx: finite(p.vx) ? p.vx : 0, vy: finite(p.vy) ? p.vy : 0, t0: now,
        color: p.team_color || p.color, predicted: !!p.predicted, seen: now, id: p.id });
    }
    for (const [id, t] of this.tracks) if (!ids.has(id) && now - t.seen > 1200) this.tracks.delete(id);
    const bids = new Set();
    for (const o of objects || []) {
      if (!finite(o.x) || !finite(o.y)) continue;
      bids.add(o.id);
      let b = this.balls.get(o.id);
      if (!b) { b = { x: o.x, y: o.y }; this.balls.set(o.id, b); }
      Object.assign(b, { tx: o.x, ty: o.y, observed: !!o.observed, held_by: o.held_by, label: o.label, seen: now, id: o.id });
    }
    for (const [id, b] of this.balls) if (!bids.has(id) && now - b.seen > 1200) this.balls.delete(id);
    this.canvas.setAttribute("aria-label", `Field map: ${plural(this.tracks.size, "player")}, ${plural(this.balls.size, "object")}`);
  }

  frame(now) {
    if (!this.running) return;
    this._raf = requestAnimationFrame((t) => this.frame(t));
    if (!this.w) { this.resize(); return; }
    // ease towards the latest fix, dead-reckoning with the tracker's velocity in between
    for (const t of this.tracks.values()) {
      const dt = Math.min(0.8, (now - t.t0) / 1000);
      const gx = t.tx + t.vx * dt, gy = t.ty + t.vy * dt;
      t.x += (gx - t.x) * 0.3; t.y += (gy - t.y) * 0.3;
      if (now - t.lastTrail > 110) { t.trail.push([t.x, t.y]); if (t.trail.length > 16) t.trail.shift(); t.lastTrail = now; }
    }
    for (const b of this.balls.values()) { b.x += (b.tx - b.x) * 0.4; b.y += (b.ty - b.y) * 0.4; }
    this.draw();
  }

  fit() {
    const pts = [...this.tracks.values()];  // balls never decide the zoom (a spare one on the touchline)
    if (!pts.length) return;
    let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity;
    for (const p of pts) { x0 = Math.min(x0, p.x); x1 = Math.max(x1, p.x); y0 = Math.min(y0, p.y); y1 = Math.max(y1, p.y); }
    const aspect = this.w / this.h;
    const spanX = Math.max(14, x1 - x0 + 6), spanY = Math.max(14 / aspect, y1 - y0 + 6);
    const span = Math.max(spanX, spanY * aspect);  // metres across the canvas width
    const target = { cx: (x0 + x1) / 2, cy: (y0 + y1) / 2, span };
    if (!this.view) this.view = target;
    else for (const k of ["cx", "cy", "span"]) this.view[k] += (target[k] - this.view[k]) * 0.06;
  }

  draw() {
    const { ctx, w, h: H, dpr } = this;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, H);
    this.fit();
    const empty = !this.view;
    ctx.fillStyle = cssVar("--surface-2") || "#f6f8fb";
    ctx.fillRect(0, 0, w, H);
    if (empty) {
      ctx.fillStyle = cssVar("--text-3"); ctx.font = "13px Inter, system-ui, sans-serif"; ctx.textAlign = "center";
      ctx.fillText("Waiting for players…", w / 2, H / 2);
      return;
    }
    const scale = w / this.view.span;                       // px per metre
    const X = (x) => w / 2 + (x - this.view.cx) * scale;
    const Y = (y) => H / 2 - (y - this.view.cy) * scale;   // +y is up
    // metre grid
    const step = niceStep(this.view.span, w / 90);
    ctx.lineWidth = 1; ctx.strokeStyle = cssVar("--line"); ctx.fillStyle = cssVar("--text-3");
    ctx.font = "10px Inter, system-ui, sans-serif"; ctx.textAlign = "left";
    const xa = this.view.cx - w / 2 / scale, xb = this.view.cx + w / 2 / scale;
    const ya = this.view.cy - H / 2 / scale, yb = this.view.cy + H / 2 / scale;
    ctx.beginPath();
    for (let x = Math.ceil(xa / step) * step; x <= xb; x += step) { ctx.moveTo(Math.round(X(x)) + 0.5, 0); ctx.lineTo(Math.round(X(x)) + 0.5, H); }
    for (let y = Math.ceil(ya / step) * step; y <= yb; y += step) { ctx.moveTo(0, Math.round(Y(y)) + 0.5); ctx.lineTo(w, Math.round(Y(y)) + 0.5); }
    ctx.stroke();
    for (let x = Math.ceil(xa / step) * step; x <= xb; x += step) ctx.fillText(`${Math.round(x * 10) / 10} m`, X(x) + 3, H - 5);
    // trails
    for (const t of this.tracks.values()) {
      if (t.trail.length < 2) continue;
      ctx.strokeStyle = t.color; ctx.globalAlpha = 0.35; ctx.lineWidth = 2; ctx.lineJoin = "round";
      ctx.beginPath();
      t.trail.forEach(([x, y], i) => (i ? ctx.lineTo(X(x), Y(y)) : ctx.moveTo(X(x), Y(y))));
      ctx.stroke(); ctx.globalAlpha = 1;
    }
    // balls hidden with somebody: a thin tether to that player
    for (const b of this.balls.values()) {
      const holder = b.held_by != null ? this.tracks.get(b.held_by) : null;
      if (!b.observed && holder) {
        ctx.setLineDash([3, 3]); ctx.strokeStyle = BALL; ctx.lineWidth = 1.5;
        ctx.beginPath(); ctx.moveTo(X(b.x), Y(b.y)); ctx.lineTo(X(holder.x), Y(holder.y)); ctx.stroke(); ctx.setLineDash([]);
      }
    }
    // players
    const r = clamp(0.5 * scale, 8, 14);
    ctx.textAlign = "center"; ctx.textBaseline = "middle";
    for (const t of [...this.tracks.values()].sort((a, b) => b.y - a.y)) {
      const x = X(t.x), y = Y(t.y);
      ctx.beginPath(); ctx.arc(x, y, r, 0, Math.PI * 2);
      ctx.globalAlpha = t.predicted ? 0.45 : 1; ctx.fillStyle = t.color; ctx.fill(); ctx.globalAlpha = 1;
      ctx.lineWidth = 2; ctx.strokeStyle = "#fff";
      if (t.predicted) ctx.setLineDash([3, 3]);
      ctx.stroke(); ctx.setLineDash([]);
      ctx.fillStyle = "#fff"; ctx.font = `600 ${Math.round(r * 1.05)}px Inter, system-ui, sans-serif`;
      ctx.fillText(String(t.id), x, y + 0.5);
    }
    // balls on top
    for (const b of this.balls.values()) {
      const x = X(b.x), y = Y(b.y);
      ctx.beginPath(); ctx.arc(x, y, 6, 0, Math.PI * 2);
      ctx.fillStyle = b.observed ? BALL : "rgba(255, 196, 0, 0.35)"; ctx.fill();
      ctx.lineWidth = 2; ctx.strokeStyle = "#1c2430"; if (!b.observed) ctx.setLineDash([2, 2]);
      ctx.stroke(); ctx.setLineDash([]);
      ctx.fillStyle = cssVar("--text"); ctx.font = "600 11px Inter, system-ui, sans-serif"; ctx.textAlign = "left";
      ctx.fillText(`${/ball/i.test(b.label || "") ? "ball" : b.label} ${b.id}`, x + 9, y - 8);
      ctx.textAlign = "center";
    }
  }

  destroy() {
    this.running = false;
    cancelAnimationFrame(this._raf);
    this._ro.disconnect();
    this.canvas.remove();
  }
}

function plural(n, word) { return `${n} ${word}${n === 1 ? "" : "s"}`; }
