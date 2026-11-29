/* Personal look-and-feel preferences (kept in this browser) and the shared session status. */

import { api } from "./api.js";

export const ACCENTS = [
  { id: "fjord", name: "Fjord", light: "#4d709c", dark: "#88a9d1" },
  { id: "pine", name: "Pine", light: "#3f7a67", dark: "#79b8a2" },
  { id: "frost", name: "Frost", light: "#2f7f96", dark: "#74bfd4" },
  { id: "amber", name: "Amber", light: "#946a2f", dark: "#d9ad6a" },
  { id: "lingon", name: "Lingonberry", light: "#a94a55", dark: "#e08e98" },
];

const DEFAULT_UI = { theme: "auto", accent: "fjord", units: "ms", density: "comfortable" };
const listeners = { ui: new Set(), session: new Set() };

function load() {
  try { return { ...DEFAULT_UI, ...JSON.parse(localStorage.getItem("rm.ui") || "{}") }; }
  catch { return { ...DEFAULT_UI }; }
}

export const ui = load();
const media = window.matchMedia ? window.matchMedia("(prefers-color-scheme: dark)") : null;

export function resolvedTheme() {
  return ui.theme === "auto" ? (media && media.matches ? "dark" : "light") : ui.theme;
}

export function applyUi() {
  const root = document.documentElement;
  const theme = resolvedTheme();
  const accent = ACCENTS.find((a) => a.id === ui.accent) || ACCENTS[0];
  const color = theme === "dark" ? accent.dark : accent.light;
  root.setAttribute("data-theme", theme);
  root.setAttribute("data-density", ui.density);
  root.style.setProperty("--accent", color);
  try {
    localStorage.setItem("rm.ui", JSON.stringify(ui));
    localStorage.setItem("rm.boot", JSON.stringify({ theme, accent: color, density: ui.density }));
  } catch { /* storage unavailable: the choice just will not persist */ }
  listeners.ui.forEach((fn) => fn(ui));
}

export function setUi(patch) {
  Object.assign(ui, patch);
  applyUi();
}

export const onUi = (fn) => { listeners.ui.add(fn); return () => listeners.ui.delete(fn); };
if (media) media.addEventListener("change", () => { if (ui.theme === "auto") applyUi(); });

/* ---------------------------------------------------------------- session status */

export const store = { session: null, info: null };
let timer = null;
let polling = false;

export const onSession = (fn) => { listeners.session.add(fn); if (store.session) fn(store.session); return () => listeners.session.delete(fn); };

export async function refreshSession() {
  try {
    store.session = await api.get("/api/session");
    store.offline = false;
  } catch (e) {
    store.offline = true;
    store.offlineMessage = e.message;
  }
  listeners.session.forEach((fn) => fn(store.session));
  return store.session;
}

export function startPolling() {
  if (polling) return;
  polling = true;
  const tick = async () => {
    if (!polling) return;
    if (!document.hidden) await refreshSession();
    const s = store.session;
    const busy = s && ["starting", "live", "stopping"].includes(s.state);
    timer = setTimeout(tick, busy ? 600 : 2500);
  };
  tick();
  document.addEventListener("visibilitychange", () => { if (!document.hidden) refreshSession(); });
}

export function stopPolling() { polling = false; clearTimeout(timer); }


/* ---------------------------------------------------------------- sources (connected only) */

/* The sources that are connected right now: cameras, streams and files.  Polled only while
   somebody is looking (a page, the start dialog); listeners hear about it only when it changes. */
export const sourcesStore = { data: null };
const sourceListeners = new Set();
let sourceTimer = null;
let sourceKey = "";

export async function refreshSources() {
  let data;
  try { data = await api.get("/api/sources"); } catch { return sourcesStore.data; }
  const key = JSON.stringify([data.sources, data.session_active]);
  if (key !== sourceKey) {
    sourceKey = key;
    sourcesStore.data = data;
    sourceListeners.forEach((fn) => fn(data));
  }
  return sourcesStore.data;
}

async function tickSources() {
  if (!sourceListeners.size) { sourceTimer = null; return; }
  if (!document.hidden) await refreshSources();
  sourceTimer = setTimeout(tickSources, 2000);
}

/** ``fn(data)`` now and whenever the connected sources change; returns the function to stop. */
export function watchSources(fn) {
  sourceListeners.add(fn);
  if (sourcesStore.data) fn(sourcesStore.data);
  if (sourceTimer === null) { sourceTimer = setTimeout(tickSources, 0); }
  return () => {
    sourceListeners.delete(fn);
    if (!sourceListeners.size) { clearTimeout(sourceTimer); sourceTimer = null; }
  };
}
