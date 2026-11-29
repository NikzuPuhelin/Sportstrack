/* App shell: navigation rail, router and shared polling. */

import { api } from "./api.js";
import { h, render } from "./dom.js";
import { icon } from "./icons.js";
import { applyUi, onSession, startPolling, store } from "./state.js";

const NAV = [
  { id: "live", label: "Live", icon: "live", hash: "#/live" },
  { id: "sessions", label: "Sessions", icon: "history", hash: "#/sessions" },
  { id: "sources", label: "Sources", icon: "camera", hash: "#/sources" },
  { id: "settings", label: "Settings", icon: "sliders", hash: "#/settings" },
];

const ROUTES = [
  { re: /^\/live$/, nav: "live", title: "Live", load: () => import("./views/live.js") },
  { re: /^\/sessions$/, nav: "sessions", title: "Sessions", load: () => import("./views/sessions.js") },
  { re: /^\/sessions\/([^/]+)$/, nav: "sessions", title: "Replay", load: () => import("./views/replay.js") },
  { re: /^\/sources$/, nav: "sources", title: "Sources", load: () => import("./views/sources.js") },
  { re: /^\/cameras$/, redirect: "#/sources" },  // the page used to be called Cameras
  { re: /^\/settings$/, nav: "settings", title: "Settings", load: () => import("./views/settings.js") },
];

applyUi();

const app = document.getElementById("app");
const view = h("main", { class: "view", id: "view", tabindex: "-1" });
const liveDot = h("span", { class: "dot dot-rec rail-live-dot", hidden: true, title: "Recording" });
const links = NAV.map((n) => h("a", { class: "rail-link", href: n.hash, "data-nav": n.id }, icon(n.icon, 22), n.label, n.id === "live" ? liveDot : null));
const rail = h("aside", { class: "rail" },
  h("a", { class: "brand", href: "#/live", "aria-label": "ReplayMaster", title: "ReplayMaster" }, icon("logo", 32)),
  h("nav", { "aria-label": "Main" }, ...links),
  h("div", { class: "rail-spacer" }),
  h("div", { class: "rail-foot" }, "v" + (document.documentElement.dataset.version || "")),
);
app.append(rail, view);
const offline = h("div", { class: "banner banner-warn", role: "alert", hidden: true, style: { position: "fixed", top: "16px", left: "50%", transform: "translateX(-50%)", zIndex: "50", boxShadow: "var(--shadow-3)" } },
  icon("wifi", 20), h("div", { class: "grow" }, h("strong", {}, "Connection lost"), h("span", { class: "muted" }, "Trying to reach ReplayMaster again…")));
document.body.append(offline);

let current = null;
let navToken = 0;

function parse() {
  const path = (location.hash || "#/live").slice(1) || "/live";
  for (const r of ROUTES) {
    const m = r.re.exec(path.split("?")[0]);
    if (m) return { route: r, params: m.slice(1).map(decodeURIComponent) };
  }
  return null;
}

async function navigate() {
  const hit = parse();
  if (!hit) { location.hash = "#/live"; return; }
  if (hit.route.redirect) { location.replace(hit.route.redirect); return; }
  const token = ++navToken;
  current?.unmount?.();
  current = null;
  render(view, );
  links.forEach((a) => a.toggleAttribute("aria-current", a.dataset.nav === hit.route.nav) || a.removeAttribute("aria-current"));
  links.forEach((a) => { if (a.dataset.nav === hit.route.nav) a.setAttribute("aria-current", "page"); else a.removeAttribute("aria-current"); });
  document.title = `${hit.route.title} · ReplayMaster`;
  try {
    const mod = await hit.route.load();
    if (token !== navToken) return;
    const ctx = { store, api, navigate: (hash) => { location.hash = hash; } };
    current = mod.mount(view, ctx, ...hit.params);
    window.scrollTo(0, 0);
  } catch (e) {
    console.error(e);
    render(view, h("div", { class: "banner banner-danger" }, icon("alert", 20), h("div", { class: "grow" }, `Something went wrong: ${e.message}`)));
  }
}

onSession((s) => {
  offline.hidden = !store.offline;
  liveDot.hidden = !(s && s.recording);
});

async function boot() {
  try {
    const info = await api.get("/api/info");
    store.info = info;
    document.documentElement.dataset.version = info.version;
    rail.querySelector(".rail-foot").textContent = `v${info.version}`;
  } catch (e) {
    if (e.status === 401) {
      render(app, h("main", { class: "view" }, h("div", { class: "banner banner-warn" }, icon("alert", 20),
        h("div", { class: "grow" }, h("strong", {}, "Access token required"), h("span", { class: "muted" }, "Open the full address printed in the terminal by `sportstrack gui` (it ends in ?token=…)."))))); 
      return;
    }
  }
  startPolling();
  window.addEventListener("hashchange", navigate);
  navigate();
}
boot();
