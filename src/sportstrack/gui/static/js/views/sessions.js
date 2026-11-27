/* Sessions: everything recorded so far. */

import { api } from "../api.js";
import { h, render } from "../dom.js";
import { bytes, duration, plural, when } from "../format.js";
import { icon } from "../icons.js";

const EMPTY_ART = `<svg width="132" height="92" viewBox="0 0 132 92" fill="none" stroke="currentColor" stroke-width="1.4" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
  <rect x="14" y="14" width="104" height="64" rx="9" opacity=".5"/><path d="M14 30h104" opacity=".5"/>
  <circle cx="66" cy="54" r="12"/><path d="M62.5 49.5v9l8-4.5z" fill="currentColor"/></svg>`;

function svgFrom(markup) {
  const holder = document.createElement("div");
  holder.innerHTML = markup.trim();
  return holder.firstElementChild;
}

function row(s) {
  const w = when(s.created);
  const dur = s.duration_s;
  const players = typeof s.players === "number" ? s.players : null;
  const stat = (label, value, cls = "") => h("div", { class: `s-stat ${cls}` }, h("span", { class: "k-label" }, label), h("span", { class: "v" }, value));
  const thumb = h("div", { class: "thumb" }, icon("film", 24));
  if (s.videos.length) {
    const im = h("img", { alt: "", loading: "lazy", src: `/api/sessions/${encodeURIComponent(s.id)}/thumb.jpg` });
    im.addEventListener("error", () => im.remove());
    render(thumb, im);
  }
  const status = s.live ? h("span", { class: "pill pill-ok" }, h("span", { class: "dot dot-ok" }), "Live")
    : s.broken ? h("span", { class: "pill pill-danger" }, "Unreadable")
    : s.closed_cleanly ? h("span", { class: "pill" }, "Complete")
    : h("span", { class: "pill pill-warn" }, "Interrupted");
  return h("a", { class: "session-row", href: s.live ? "#/live" : `#/sessions/${encodeURIComponent(s.id)}` },
    thumb,
    h("div", {}, h("div", { class: "s-title" }, `${w.day}${w.time ? ` · ${w.time}` : ""}`), h("div", { class: "s-sub mono" }, s.id)),
    stat("Mode", h("span", { class: `pill ${s.mode === "3d" ? "pill-accent" : ""}` }, (s.mode || "?").toUpperCase())),
    stat("Duration", dur !== null && dur !== undefined ? duration(dur) : "–"),
    stat("Cameras", String(s.cameras.length || "–"), "hide-md"),
    stat("Players", players !== null && s.mode === "3d" ? String(players) : "–", "hide-md"),
    stat("Size", bytes(s.size_bytes), "hide-md"),
    h("div", { class: "s-end" }, status));
}

export function mount(root) {
  const list = h("div", { class: "session-list" });
  const folder = h("span", { class: "mono faint small" });
  let all = [];
  let filter = "all";
  let query = "";

  const search = h("input", { class: "input", type: "search", placeholder: "Search sessions", "aria-label": "Search sessions",
    oninput: (e) => { query = e.target.value.trim().toLowerCase(); draw(); } });
  const seg = h("div", { class: "segmented", role: "group", "aria-label": "Filter by mode" });
  const drawSeg = () => render(seg, ...[["all", "All"], ["3d", "3D"], ["2d", "2D"]].map(([v, label]) =>
    h("button", { type: "button", "aria-pressed": String(filter === v), onclick: () => { filter = v; drawSeg(); draw(); } }, label)));
  drawSeg();

  root.append(
    h("header", { class: "page-head" },
      h("div", {}, h("div", { class: "eyebrow" }, "Library"), h("h1", {}, "Sessions"),
        h("p", { class: "page-sub" }, "Every tracking session you have recorded. Open one to replay the video next to its speed, angle and position data.")),
      h("div", { class: "page-actions" }, h("button", { class: "btn btn-secondary", onclick: load }, icon("refresh", 16), "Refresh"))),
    h("div", { class: "toolbar" }, h("div", { class: "search" }, icon("search", 18), search), seg, h("span", { class: "grow" }), h("span", { class: "row faint small" }, icon("folder", 16), folder)),
    list);

  function draw() {
    const shown = all.filter((s) => (filter === "all" || s.mode === filter)
      && (!query || `${s.id} ${s.mode} ${when(s.created).day} ${when(s.created).full}`.toLowerCase().includes(query)));
    if (!all.length) {
      render(list, h("div", { class: "card sessions-empty" }, h("div", { class: "art" }, svgFrom(EMPTY_ART)),
        h("h2", { style: { fontSize: "18px" } }, "No sessions yet"),
        h("p", { class: "muted" }, "Start a tracking session and it will appear here, ready to replay."),
        h("a", { class: "btn btn-primary", href: "#/live" }, icon("play", 16), "Go to Live")));
    } else if (!shown.length) {
      render(list, h("p", { class: "muted", style: { padding: "20px 4px" } }, "No sessions match."));
    } else {
      render(list, ...shown.map(row));
    }
  }

  async function load() {
    try {
      const r = await api.get("/api/sessions");
      all = r.sessions;
      folder.textContent = r.folder;
      draw();
    } catch (e) {
      render(list, h("div", { class: "banner banner-danger" }, icon("alert", 20), h("div", { class: "grow" }, e.message)));
    }
  }
  render(list, ...[0, 1, 2].map(() => h("div", { class: "skeleton", style: { height: "92px", borderRadius: "18px" } })));
  load();
  return { unmount() {} };
}
