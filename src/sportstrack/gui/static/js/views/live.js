/* Live: the running session's picture, camera health, players and events. */

import { api } from "../api.js";
import { h, render } from "../dom.js";
import { EVENT_LABELS, clock, greeting, plural, speedText, speedUnit } from "../format.js";
import { FieldMap } from "../fieldmap.js";
import { icon } from "../icons.js";
import { onSession, onUi, refreshSession, ui } from "../state.js";
import { toast } from "../ui.js";
import { openStartDialog } from "./start-dialog.js";

const PITCH_ART = `
<svg width="176" height="116" viewBox="0 0 176 116" fill="none" stroke="currentColor" stroke-width="1.4" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
  <rect x="34" y="30" width="108" height="64" rx="9" opacity=".55"/>
  <path d="M88 30v64" opacity=".55"/><circle cx="88" cy="62" r="12" opacity=".55"/>
  <circle cx="62" cy="54" r="3.4" fill="currentColor" stroke="none"/><circle cx="110" cy="70" r="3.4" fill="currentColor" stroke="none"/>
  <path d="M110 70c6-10 14-14 22-14" stroke-dasharray="2 4" opacity=".8"/>
  <g opacity=".9"><rect x="6" y="8" width="20" height="13" rx="3.5"/><circle cx="16" cy="14.5" r="3.2"/>
  <rect x="150" y="8" width="20" height="13" rx="3.5"/><circle cx="160" cy="14.5" r="3.2"/>
  <rect x="6" y="97" width="20" height="13" rx="3.5"/><circle cx="16" cy="103.5" r="3.2"/>
  <rect x="150" y="97" width="20" height="13" rx="3.5"/><circle cx="160" cy="103.5" r="3.2"/></g>
  <path d="M24 22l14 10M152 22l-14 10M24 96l14-10M152 96l-14-10" stroke-dasharray="1 4" opacity=".6"/>
</svg>`;

function svgFrom(markup) {
  const holder = document.createElement("div");
  holder.innerHTML = markup.trim();
  return holder.firstElementChild;
}

function kpi(label, unit = "") {
  const value = h("span", { class: "num" }, "–");
  const u = h("span", { class: "k-unit" }, unit);
  const el = h("div", { class: "kpi" }, h("div", { class: "k-label" }, label), h("div", { class: "k-value" }, value, u));
  return { el, set(v, newUnit) { value.textContent = v; if (newUnit !== undefined) u.textContent = newUnit; } };
}

const STATE_LABEL = { idle: "Idle", starting: "Starting", live: "Live", stopping: "Stopping", error: "Needs attention" };

export function mount(root, ctx) {
  const pill = h("span", { class: "pill" });
  const actions = h("div", { class: "page-actions" });
  const subtitle = h("p", { class: "page-sub" });
  const banners = h("div", { class: "stack" });
  const stage = h("div", { class: "stage" });
  const camBar = h("div", { class: "segmented cam-bar", role: "group", "aria-label": "Camera view", hidden: true });
  const k = { fps: kpi("Tracking rate", "fps"), players: kpi("Players"), objects: kpi("Objects"), time: kpi("Elapsed") };
  const camsCard = h("section", { class: "card" });
  const availCard = h("section", { class: "card", hidden: true });
  const playersCard = h("section", { class: "card" });
  const eventsCard = h("section", { class: "card" });
  const mapHost = h("div", { class: "fieldmap" });
  const mapLegend = h("div", { class: "legend" });
  const mapCount = h("span", { class: "count" });
  const mapCard = h("section", { class: "card", hidden: true },
    h("div", { class: "card-head" }, h("h2", {}, "Field map"), mapCount), mapHost, mapLegend);
  let fieldMap = null;

  root.append(
    h("header", { class: "page-head" },
      h("div", {}, h("div", { class: "eyebrow" }, greeting()), h("h1", {}, "Live"), subtitle),
      h("div", { class: "page-actions" }, pill, actions)),
    banners,
    h("div", { class: "live-grid" },
      h("div", { class: "stack" }, camBar, stage, h("div", { class: "kpis" }, k.fps.el, k.players.el, k.objects.el, k.time.el), mapCard),
      h("aside", { class: "stack" }, camsCard, availCard, playersCard, eventsCard)));

  const keys = {};
  const changed = (name, value) => { const s = JSON.stringify(value); if (keys[name] === s) return false; keys[name] = s; return true; };
  let img = null;
  let shownStream = "/live.mjpg";
  let lastState = null;
  let retryTimer = null;

  const start = () => openStartDialog(ctx);
  const demo = () => openStartDialog(ctx, { source: "demo" });

  async function act(fn) {
    try { await fn(); await refreshSession(); } catch (e) { toast(e.message, { error: true }); }
  }

  function drawActions(s) {
    const mode = s.state + (s.recording ? ":rec" : "") + (s.record_available ? ":ra" : "");
    if (!changed("actions", mode)) return;
    const stop = (label) => h("button", { class: "btn btn-danger", onclick: () => act(() => api.post("/api/session/stop")) }, icon("stop", 16), label);
    if (s.state === "live") {
      render(actions, 
        h("button", { class: "btn btn-rec", "aria-pressed": String(s.recording), disabled: !s.record_available,
          onclick: () => act(() => api.post("/api/session/record", { on: !s.recording })) },
        h("span", { class: "rec-dot" }), s.recording ? "Recording" : "Record"),
        stop("Stop"));
    } else if (s.state === "starting") {
      render(actions, stop("Cancel"));
    } else if (s.state === "stopping") {
      render(actions, h("button", { class: "btn btn-secondary", disabled: true }, "Stopping…"));
    } else {
      render(actions, h("button", { class: "btn btn-primary", onclick: start }, icon("play", 16), "Start tracking"));
    }
  }

  function drawPill(s) {
    if (!changed("pill", [s.state, s.mode, s.recording])) return;
    const cls = { live: "pill-ok", starting: "pill-accent", stopping: "pill-accent", error: "pill-danger" }[s.state] || "";
    pill.className = `pill ${cls}`;
    const label = s.state === "live" && s.mode ? `Live · ${s.mode.toUpperCase()}` : STATE_LABEL[s.state] || s.state;
    render(pill, h("span", { class: `dot ${s.state === "live" ? "dot-ok" : s.state === "error" ? "dot-danger" : s.state === "idle" ? "" : "dot-accent"}` }), label);
  }

  function drawBanners(s) {
    if (!changed("banners", [s.state, s.error, s.last_session_id])) return;
    const items = [];
    if (s.error) {
      items.push(h("div", { class: "banner banner-danger", role: "alert" }, icon("alert", 20),
        h("div", { class: "grow" }, h("strong", {}, "Could not start tracking"), h("span", { class: "muted" }, s.error)),
        h("button", { class: "btn btn-secondary btn-sm", onclick: () => act(() => api.post("/api/session/dismiss")) }, "Dismiss")));
    } else if (s.state === "idle" && s.last_session_id) {
      items.push(h("div", { class: "banner banner-info" }, icon("check", 20),
        h("div", { class: "grow" }, h("strong", {}, "Last session saved"), h("span", { class: "muted mono" }, s.last_session_id)),
        h("a", { class: "btn btn-secondary btn-sm", href: `#/sessions/${encodeURIComponent(s.last_session_id)}` }, icon("history", 16), "Open replay")));
    }
    render(banners, ...items);
  }

  function drawStage(s) {
    const mode = s.state === "live" || s.state === "stopping" ? "picture" : s.state === "starting" ? "starting" : "empty";
    if (mode === "picture") {
      const want = s.focus ? "/live/focus.mjpg" : "/live.mjpg";  // one camera at full size, or the mosaic
      if (!img) {
        img = h("img", { alt: "Live tracking view", draggable: "false" });
        img.addEventListener("load", () => { if (img.naturalWidth) stage.style.aspectRatio = `${img.naturalWidth} / ${img.naturalHeight}`; });
        img.addEventListener("error", () => {
          clearTimeout(retryTimer);
          retryTimer = setTimeout(() => { if (img && ["live", "stopping"].includes(ctx.store.session?.state)) img.src = `${shownStream}?t=${Date.now()}`; }, 1000);
        });
        shownStream = want;
        img.src = `${want}?t=${Date.now()}`;
        render(stage, img);
        keys.stage = "picture";
      } else if (shownStream !== want) {
        shownStream = want;
        img.src = `${want}?t=${Date.now()}`;
      }
      return;
    }
    img = null;
    if (!changed("stage", [mode, mode === "starting" ? s.messages.at(-1) : ""])) return;
    stage.style.aspectRatio = "";
    if (mode === "starting") {
      render(stage, h("div", { class: "stage-empty" }, h("div", { class: "stage-spin" }), h("h2", {}, "Starting…"),
        h("p", {}, s.messages.at(-1) || "Opening cameras and loading models. The first start can take a moment.")));
    } else {
      render(stage, h("div", { class: "stage-empty" },
        h("div", { class: "art" }, svgFrom(PITCH_ART)),
        h("h2", { style: { fontSize: "20px" } }, "No session running"),
        h("p", {}, "Connect your cameras and start tracking, or try the built-in demo to see everything working."),
        h("div", { class: "row" },
          h("button", { class: "btn btn-primary", onclick: start }, icon("play", 16), "Start tracking"),
          h("button", { class: "btn btn-secondary", onclick: demo }, "Try the demo"))));
    }
  }

  function drawCamBar(s) {
    const ids = Object.keys(s.cameras || {});
    const show = s.state === "live" && ids.length > 1;
    camBar.hidden = !show;
    if (!show || !changed("cambar", [ids, s.focus])) return;
    const pick = (camera) => act(() => api.post("/api/session/focus", { camera }));
    if (ids.length > 6) {  // many cameras: a menu instead of a row of buttons
      camBar.className = "cam-select";
      camBar.removeAttribute("role");
      render(camBar, h("select", { class: "select", "aria-label": "Camera view", style: { width: "auto", minWidth: "220px" }, onchange: (e) => pick(e.target.value || null) },
        h("option", { value: "", selected: !s.focus }, `All ${ids.length} cameras tiled`),
        ...ids.map((id) => h("option", { value: id, selected: s.focus === id }, `${id} at full size`))));
      return;
    }
    camBar.className = "segmented cam-bar";
    camBar.setAttribute("role", "group");
    render(camBar,
      h("button", { type: "button", "aria-pressed": String(!s.focus), onclick: () => pick(null), title: "All cameras tiled" }, "All cameras"),
      ...ids.map((id) => h("button", { type: "button", "aria-pressed": String(s.focus === id), onclick: () => pick(id), title: `${id} at full size - every ID tag readable` }, id)));
  }

  function drawKpis(s) {
    const active = s.state === "live" || s.state === "stopping";
    k.fps.set(active ? s.fps.toFixed(1) : "–");
    const people = Math.max(0, ...Object.values(s.people || {}));
    k.players.set(active ? String(s.mode === "2d" ? people : s.players.length) : "–", s.mode === "2d" && active ? "in view" : "");
    k.objects.set(active ? String(s.objects.length) : "–");
    k.time.set(active ? clock(s.elapsed_s) : "–");
    subtitle.textContent = s.state === "live"
      ? `${plural(Object.keys(s.cameras).length, "camera")} · ${s.mode === "3d" ? "3D tracking with global player IDs" : "2D tracking per camera"}`
      : "Pictures from your cameras with the tracking drawn on top.";
  }

  function drawCameras(s) {
    const cams = Object.entries(s.cameras || {});
    const canChange = !!s.can_change_sources && s.state === "live";
    if (!changed("cams", [cams.map(([id, c]) => [id, c.status, Math.round(c.fps), c.size, c.reconnects, c.error]), canChange])) return;
    const row = ([id, c]) => h("div", { class: `cam-row${canChange ? " has-x" : ""}` },
      h("span", { class: `dot ${c.status === "online" ? "dot-ok" : c.status === "offline" ? "dot-danger" : "dot-warn"}`, title: c.status }),
      h("div", { class: "grow" }, h("div", { class: "name" }, id), h("div", { class: "sub mono", title: c.error || c.device }, c.error || c.device || "")),
      h("div", { class: "stats" }, h("b", {}, c.fps ? `${c.fps.toFixed(0)} fps` : c.status), c.size && c.size[0] ? `${c.size[0]}×${c.size[1]}` : ""),
      canChange ? h("button", { type: "button", class: "btn btn-ghost btn-sm btn-icon", title: `Take ${id} out of the session`, "aria-label": `Remove ${id}`,
        onclick: () => act(() => api.post("/api/session/sources", { remove: [id] })) }, icon("x", 16)) : null);
    render(camsCard,
      h("div", { class: "card-head" }, h("h2", {}, "Cameras"), cams.length ? h("span", { class: "count" }, `${cams.length} connected`) : null),
      cams.length ? h("div", { class: `list${cams.length > 8 ? " scroll" : ""}` }, cams.map(row))
        : h("p", { class: "empty-inline" }, s.state === "live" ? "Waiting for a source to connect…" : "Cameras appear here once a session is running."));
  }

  function drawAvailable(s) {
    const list = s.can_change_sources && s.state === "live" ? s.available || [] : [];
    availCard.hidden = !list.length;
    if (!list.length || !changed("avail", list)) return;
    const add = (ids) => act(() => api.post("/api/session/sources", { add: ids }));
    render(availCard,
      h("div", { class: "card-head" }, h("h2", {}, "Connected, not in this session"),
        list.length > 1 ? h("button", { type: "button", class: "btn btn-ghost btn-sm", onclick: () => add(list.map((a) => a.id)) }, `Add all ${list.length}`) : null),
      h("div", { class: `list${list.length > 8 ? " scroll" : ""}` }, list.map((a) => h("div", { class: "cam-row has-x avail-row" },
        h("span", { class: "dot dot-ok", title: "connected" }),
        h("div", { class: "grow" }, h("div", { class: "name" }, a.name), h("div", { class: "sub mono" }, a.detail || a.kind)),
        h("div", { class: "stats" }, h("b", {}, a.kind)),
        h("button", { type: "button", class: "btn btn-secondary btn-sm", onclick: () => add([a.id]) }, icon("plus", 16), "Add")))));
  }

  function drawPlayers(s) {
    const is2d = s.mode === "2d";
    const sig = is2d ? s.people : s.players.map((p) => [p.id, p.speed_mps, p.team_color || p.color, p.predicted]);
    if (!changed("players", [sig, ui.units, s.state])) return;
    let body;
    if (s.state !== "live") body = h("p", { class: "empty-inline" }, "Tracked players show up here.");
    else if (is2d) {
      const entries = Object.entries(s.people || {});
      body = entries.length ? h("div", { class: "list" }, entries.map(([cid, n]) => h("div", { class: "player-row" },
        h("span", { class: "chip", style: { background: "var(--accent)" } }), h("span", { class: "name" }, cid), h("span", { class: "val" }, plural(n, "person", "people")))))
        : h("p", { class: "empty-inline" }, "Waiting for detections…");
    } else {
      body = s.players.length ? h("div", { class: "list scroll" }, s.players.map((p) => h("div", { class: "player-row" },
        h("span", { class: "chip", style: { background: p.team_color || p.color } }),
        h("span", { class: "name" }, "Player ", h("b", {}, String(p.id)), p.predicted ? h("span", { class: "pill pill-warn tiny" }, "hidden") : null),
        h("span", { class: "val" }, speedText(p.speed_mps, ui.units), h("small", {}, speedUnit(ui.units))))))
        : h("p", { class: "empty-inline" }, "No players in view yet.");
    }
    render(playersCard, h("div", { class: "card-head" }, h("h2", {}, is2d ? "People in view" : "Players"), !is2d && s.state === "live" ? h("span", { class: "count" }, String(s.players.length)) : null), body);
  }

  function drawMap(s) {
    const show = s.mode === "3d" && (s.state === "live" || s.state === "stopping");
    mapCard.hidden = !show;
    if (!show) { if (fieldMap) { fieldMap.destroy(); fieldMap = null; } return; }
    if (!fieldMap) fieldMap = new FieldMap(mapHost);
    fieldMap.update(s.players, s.objects);
    const sig = s.players.map((p) => [p.team, p.team_color]);
    if (!changed("legend", [sig, s.objects.length])) return;
    const groups = new Map();
    for (const p of s.players) {
      const g = groups.get(p.team ?? "x") || { color: p.team_color || p.color, n: 0, team: p.team };
      g.n += 1; groups.set(p.team ?? "x", g);
    }
    const names = (t, i) => (t == null ? "Players" : t === 2 && groups.size >= 3 ? "Officials" : `Team ${t + 1}`);
    mapCount.textContent = `${plural(s.players.length, "player")} · ${plural(s.objects.length, "object")}`;
    render(mapLegend, ...[...groups.values()].sort((a, b) => (a.team ?? 9) - (b.team ?? 9)).map((g, i) =>
      h("span", { class: "legend-item" }, h("i", { class: "chip-dot", style: { background: g.color } }), `${names(g.team, i)} · ${g.n}`)),
      s.objects.length ? h("span", { class: "legend-item" }, h("i", { class: "chip-dot", style: { background: "#ffc400" } }), "Ball") : null,
      h("span", { class: "legend-item muted" }, "dashed = hidden, position predicted"));
  }

  function drawEvents(s) {
    if (!changed("events", [s.events, s.state])) return;
    render(eventsCard, 
      h("div", { class: "card-head" }, h("h2", {}, "Events"), s.events.length ? h("span", { class: "count" }, String(s.events.length)) : null),
      s.events.length ? h("div", { class: "list" }, s.events.slice(0, 8).map((e) => h("div", { class: "event-row" },
        h("span", { class: "when" }, clock(e.t, 1)), h("span", { class: "pill pill-warn" }, EVENT_LABELS[e.type] || e.type),
        h("span", { class: "what" }, `Player ${e.player} · ${(e.keypoint || "").replace("_", " ")}`))))
        : h("p", { class: "empty-inline" }, s.state === "live" ? "Strikes, releases and possession changes appear here." : "No events."));
  }

  function update(s) {
    if (!s) return;
    if (lastState && lastState !== s.state && lastState === "live" && s.state === "idle") toast("Session saved");
    lastState = s.state;
    drawPill(s); drawActions(s); drawBanners(s); drawCamBar(s); drawStage(s); drawKpis(s); drawCameras(s); drawAvailable(s); drawPlayers(s); drawMap(s); drawEvents(s);
  }

  const offSession = onSession(update);
  const offUi = onUi(() => { keys.players = null; if (ctx.store.session) drawPlayers(ctx.store.session); });
  return { unmount() { offSession(); offUi(); clearTimeout(retryTimer); if (fieldMap) fieldMap.destroy(); if (img) img.src = ""; } };
}
