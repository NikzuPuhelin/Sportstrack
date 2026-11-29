/* Settings: how it looks, how it tracks, where it stores things. */

import { api } from "../api.js";
import { h, render } from "../dom.js";
import { SPEED_UNITS } from "../format.js";
import { icon } from "../icons.js";
import { ACCENTS, resolvedTheme, setUi, ui } from "../state.js";
import { switchEl, toast } from "../ui.js";
import { openAddSourceDialog } from "./add-source-dialog.js";

function segmented(options, current, onPick, label) {
  const wrap = h("div", { class: "segmented", role: "group", "aria-label": label });
  const draw = () => render(wrap, ...options.map(([v, text, ic]) =>
    h("button", { type: "button", "aria-pressed": String(current() === v), onclick: () => { onPick(v); draw(); } }, ic ? h("span", { class: "row", style: { gap: "6px" } }, icon(ic, 16), text) : text)));
  draw();
  return wrap;
}

function setting(label, help, control, extra = null) {
  return h("div", { class: "setting" },
    h("div", {}, h("div", { class: "s-label" }, label, extra), help ? h("div", { class: "s-help" }, help) : null),
    h("div", { class: "ctl" }, control));
}

export function mount(root) {
  const saved = h("span", { class: "pill pill-ok", style: { opacity: "0", transition: "opacity 200ms" } }, icon("check", 14), "Saved");
  let savedTimer = 0;
  const flashSaved = () => { saved.style.opacity = "1"; clearTimeout(savedTimer); savedTimer = setTimeout(() => (saved.style.opacity = "0"), 1400); };

  /* ---- appearance */
  const swatches = h("div", { class: "swatches", role: "group", "aria-label": "Accent colour" });
  const drawSwatches = () => render(swatches, ...ACCENTS.map((a) => {
    const color = resolvedTheme() === "dark" ? a.dark : a.light;
    return h("button", { type: "button", class: "swatch", style: { "--swatch": color }, "aria-pressed": String(ui.accent === a.id), "aria-label": a.name, onclick: () => { setUi({ accent: a.id }); drawSwatches(); } },
      h("i", { style: { background: color } }, icon("check", 16)), a.name);
  }));
  drawSwatches();
  const appearance = h("section", { class: "card" },
    h("div", { class: "card-head" }, h("h2", {}, "Appearance")),
    setting("Theme", "Snow is light, Polar night is dark. Auto follows your system.",
      segmented([["light", "Snow", "sun"], ["dark", "Polar night", "moon"], ["auto", "Auto", "monitor"]], () => ui.theme, (v) => { setUi({ theme: v }); drawSwatches(); }, "Theme")),
    setting("Accent colour", "Used for buttons, links and the active page.", swatches),
    setting("Speed unit", "Shown everywhere speeds appear.",
      segmented(Object.entries(SPEED_UNITS).map(([k, u]) => [k, u.label]), () => ui.units, (v) => setUi({ units: v }), "Speed unit")),
    setting("Density", "Compact fits more on screen.",
      segmented([["comfortable", "Comfortable"], ["compact", "Compact"]], () => ui.density, (v) => setUi({ density: v }), "Density")));

  /* ---- storage */
  const storage = h("section", { class: "card" }, h("div", { class: "skeleton", style: { height: "60px" } }));
  async function loadStorage() {
    const p = await api.get("/api/prefs");
    const input = h("input", { class: "input mono", value: p.sessions_dir_saved || p.sessions_dir, "aria-label": "Sessions folder", style: { width: "min(420px, 60vw)" } });
    const save = h("button", { class: "btn btn-secondary", onclick: async () => {
      try { await api.put("/api/prefs", { sessions_dir: input.value }); toast("Sessions folder saved"); loadStorage(); } catch (e) { toast(e.message, { error: true }); }
    } }, "Save");
    render(storage, h("div", { class: "card-head" }, h("h2", {}, "Storage")),
      setting("Sessions folder", "Where recordings and tracking logs are written, one folder per session.", h("div", { class: "row" }, input, save)),
      p.sessions_dir_overridden ? h("div", { class: "banner banner-info", style: { marginTop: "8px" } }, icon("info", 18), h("div", { class: "grow" }, "This run uses ", h("span", { class: "mono" }, p.sessions_dir), " (set with --sessions). The saved folder applies next time.")) : null);
  }

  /* ---- tracking parameters */
  const tracking = h("section", { class: "card" }, h("div", { class: "skeleton", style: { height: "120px" } }));
  const pending = {};
  let timer = 0;
  async function flush() {
    const values = { ...pending };
    for (const k of Object.keys(pending)) delete pending[k];
    try {
      const r = await api.put("/api/tunables", { values });
      flashSaved();
      drawTracking(r.tunables, true);
    } catch (e) {
      toast(e.message, { error: true });
      loadTracking();
    }
  }
  const queue = (key, value) => { pending[key] = value; clearTimeout(timer); timer = setTimeout(flush, 450); };

  function control(t) {
    const onValue = (v) => queue(t.key, v);
    if (t.kind === "bool") {
      return h("label", { class: "switch" }, h("input", { type: "checkbox", checked: !!t.value, "aria-label": t.label, onchange: (e) => onValue(e.target.checked) }), h("span"));
    }
    if (t.kind === "select") {
      return h("select", { class: "select", style: { width: "auto" }, "aria-label": t.label, onchange: (e) => onValue(typeof t.options[0] === "number" ? Number(e.target.value) : e.target.value) },
        t.options.map((o) => h("option", { value: o, selected: o === t.value }, String(o))));
    }
    if (t.kind === "text") {
      const id = `dl-${t.key}`;
      return h("div", {}, h("input", { class: "input mono", style: { width: "220px" }, value: t.value, list: id, "aria-label": t.label, onchange: (e) => onValue(e.target.value) }),
        h("datalist", { id }, t.suggestions.map((s) => h("option", { value: s }))));
    }
    return h("input", { class: "input input-num", type: "number", value: t.value, min: t.min, max: t.max, step: t.step || "any", "aria-label": t.label,
      onchange: (e) => { if (e.target.value !== "") onValue(t.kind === "int" ? parseInt(e.target.value, 10) : parseFloat(e.target.value)); } });
  }

  function drawTracking(items) {
    const groups = [...new Set(items.map((t) => t.group))];
    const openState = new Set([...tracking.querySelectorAll("details[open]")].map((d) => d.dataset.group));
    const anyModified = items.some((t) => t.modified);
    render(tracking, 
      h("div", { class: "card-head" }, h("h2", {}, "Tracking parameters"), h("div", { class: "row" }, saved,
        h("button", { class: "btn btn-ghost btn-sm", disabled: !anyModified, onclick: async () => {
          try { const r = await api.put("/api/tunables", { values: Object.fromEntries(items.filter((t) => t.modified).map((t) => [t.key, null])) }); flashSaved(); drawTracking(r.tunables); } catch (e) { toast(e.message, { error: true }); }
        } }, icon("rotate", 16), "Reset all"))),
      h("p", { class: "card-note", style: { marginBottom: "10px" } }, "Applied to every session you start here. A change takes effect the next time you start tracking."),
      ...groups.map((g, i) => h("details", { class: "group", "data-group": g, open: openState.size ? openState.has(g) : i === 0 },
        h("summary", {}, g, icon("chevron-down", 18)),
        ...items.filter((t) => t.group === g).map((t) => setting(t.label, t.help,
          h("div", { class: "ctl" }, control(t), t.unit ? h("span", { class: "unit" }, t.unit) : h("span", { class: "unit" }),
            h("button", { class: "reset-btn", title: `Reset to ${t.default}`, "aria-label": `Reset ${t.label}`, style: { visibility: t.modified ? "visible" : "hidden" },
              onclick: () => queue(t.key, null) }, icon("rotate", 16))),
          t.modified ? h("i", { class: "mod-dot", title: "Changed from the default" }) : null)))));
  }
  async function loadTracking() {
    try { drawTracking((await api.get("/api/tunables")).tunables); } catch (e) { render(tracking, h("div", { class: "banner banner-danger" }, icon("alert", 20), h("div", { class: "grow" }, e.message))); }
  }

  /* ---- saved sources: streams and files that were added.  Only the connected ones are shown
     by default; the rest can be revealed here, for forgetting them. */
  const savedCard = h("section", { class: "card" }, h("div", { class: "skeleton", style: { height: "60px" } }));
  let showOffline = false;
  async function loadSaved() {
    let r;
    try { r = await api.get("/api/sources/saved"); } catch (e) { render(savedCard, h("div", { class: "banner banner-danger" }, icon("alert", 20), h("div", { class: "grow" }, e.message))); return; }
    const offline = r.sources.filter((x) => !x.connected).length;
    const list = r.sources.filter((x) => showOffline || x.connected);
    const forget = async (x) => {
      try { await api.post("/api/sources/remove", { id: x.id }); toast("Source removed"); loadSaved(); } catch (e) { toast(e.message, { error: true }); }
    };
    render(savedCard,
      h("div", { class: "card-head" }, h("h2", {}, "Saved streams and files"),
        h("button", { type: "button", class: "btn btn-secondary btn-sm", onclick: () => openAddSourceDialog({ onAdded: loadSaved }) }, icon("plus", 16), "Add")),
      h("p", { class: "card-note", style: { marginBottom: "10px" } }, "Cameras plugged in are found by themselves. Network streams and video files you add are remembered, and shown wherever sources are listed only while they are connected."),
      list.length ? h("div", { class: "list" }, list.map((x) => h("div", { class: "list-row" },
        h("span", { class: `dot ${x.connected ? "dot-ok" : ""}`, title: x.connected ? "connected" : x.error || "not connected" }),
        h("div", {}, h("div", { class: "name" }, x.name), h("div", { class: "sub mono" }, x.target, x.connected ? "" : ` · not connected${x.error ? ` (${x.error})` : ""}`)),
        h("button", { type: "button", class: "btn btn-ghost btn-sm", onclick: () => forget(x) }, icon("x", 16), "Remove"))))
        : h("p", { class: "empty-inline" }, "No saved source is connected."),
      offline ? h("div", { class: "row-between", style: { marginTop: "12px" } },
        h("div", { class: "hint" }, `${offline} saved ${offline === 1 ? "source is" : "sources are"} not connected right now`),
        h("div", { class: "row" }, h("span", { class: "hint" }, "Show"), switchEl(showOffline, (v) => { showOffline = v; loadSaved(); }, "Show saved sources that are not connected"))) : null);
  }

  /* ---- about */
  const about = h("section", { class: "card" }, h("div", { class: "skeleton", style: { height: "80px" } }));
  async function loadAbout() {
    const i = await api.get("/api/info");
    render(about, h("div", { class: "card-head" }, h("h2", {}, "About")),
      h("dl", { class: "kv" },
        h("dt", {}, "Version"), h("dd", {}, `${i.name} ${i.version}`),
        h("dt", {}, "Platform"), h("dd", {}, i.platform),
        h("dt", {}, "Python · OpenCV"), h("dd", {}, `${i.python} · ${i.opencv}`),
        h("dt", {}, "Detection models"), h("dd", {}, i.models_installed ? "Installed" : "Not installed (demo only)"),
        h("dt", {}, "Settings file"), h("dd", { class: "mono" }, i.settings_file)),
      h("div", { class: "divider" }),
      h("div", { class: "row-between small muted" }, h("span", {}, "Shortcuts in Replay"), h("span", { class: "row" }, h("kbd", {}, "Space"), "play", h("kbd", {}, "←"), h("kbd", {}, "→"), "step")),
      h("p", { class: "hint", style: { marginTop: "10px" } }, "Typeset in Inter (SIL Open Font License)."));
  }

  root.append(
    h("header", { class: "page-head" }, h("div", {}, h("div", { class: "eyebrow" }, "Preferences"), h("h1", {}, "Settings"),
      h("p", { class: "page-sub" }, "Make it yours. Look and feel is saved in this browser, tracking parameters on this computer."))),
    h("div", { class: "settings" }, appearance, tracking, savedCard, storage, about));
  loadTracking(); loadStorage(); loadAbout(); loadSaved();
  return { unmount() { clearTimeout(timer); clearTimeout(savedTimer); if (Object.keys(pending).length) flush(); } };
}
