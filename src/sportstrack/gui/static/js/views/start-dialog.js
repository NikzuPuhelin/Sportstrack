/* The "Start tracking" dialog: choose a source, the mode and what to record. */

import { api } from "../api.js";
import { h, render } from "../dom.js";
import { icon } from "../icons.js";
import { refreshSession, refreshSources, sourcesStore, watchSources } from "../state.js";
import { openDialog, switchEl, toast } from "../ui.js";
import { openAddSourceDialog } from "./add-source-dialog.js";

const SOURCES = [
  ["sources", "Connected"],
  ["demo", "Demo"],
  ["rig", "Rig file"],
];
const KIND_LABEL = { camera: "Camera", stream: "Stream", file: "Video file" };
const FILTER_FROM = 9;
const SCENES = [
  ["walk", "Walking players"],
  ["football", "Football play"],
];
const SCENE_HINT = {
  walk: "Two players walking back and forth with a bouncing ball.",
  football: "An NFL-style play: 22 players and 2 officials in contact, a ball that is snapped, thrown and lost in a pile. Plays once, then holds the last moment.",
};
const MODES = [
  ["auto", "Auto"],
  ["3d", "3D"],
  ["2d", "2D"],
];
const MODE_HINT = {
  auto: "3D when every camera has a calibration, otherwise 2D.",
  "3d": "Global player IDs, metres and velocities. Needs a calibrated rig.",
  "2d": "Detection and tracking per camera, in pixels. No calibration needed.",
};

function segmented(options, current, onPick, label) {
  const wrap = h("div", { class: "segmented", role: "group", "aria-label": label });
  const draw = () => {
    render(wrap, ...options.map(([value, text]) =>
      h("button", { type: "button", "aria-pressed": String(current() === value), onclick: () => { onPick(value); draw(); } }, text)));
  };
  draw();
  return wrap;
}

function stepper(value, min, max, onChange, label) {
  const out = h("output", { "aria-label": label }, String(value));
  let v = value;
  const set = (n) => { v = Math.min(max, Math.max(min, n)); out.textContent = String(v); onChange(v); };
  return h("div", { class: "stepper" },
    h("button", { type: "button", "aria-label": `Fewer ${label}`, onclick: () => set(v - 1) }, "−"), out,
    h("button", { type: "button", "aria-label": `More ${label}`, onclick: () => set(v + 1) }, "+"));
}

function toggleRow(title, help, checked, onChange) {
  return h("div", { class: "row-between" },
    h("div", {}, h("div", { class: "label" }, title), help ? h("div", { class: "hint" }, help) : null),
    switchEl(checked, onChange, title));
}

export async function openStartDialog(ctx, preset = {}) {
  let prefs, info;
  try {
    [prefs, info] = await Promise.all([api.get("/api/prefs"), api.get("/api/info"), refreshSources()]);
  } catch (e) {
    toast(e.message, { error: true });
    return;
  }
  const st = { ...prefs.start, ...preset };
  if (st.source === "devices" || st.source === "auto") st.source = "sources";  // older settings
  let connected = (sourcesStore.data?.sources || []).filter((x) => x.usable);
  // something is connected: that is what you most likely want to track (the demo is one click away)
  if (!preset.source && st.source === "demo" && connected.length) st.source = "sources";
  // what was chosen last time, if it is still there; otherwise everything that is connected
  const wanted = new Set((st.sources || []).filter((id) => connected.some((x) => x.id === id)));
  const chosen = new Set(wanted.size ? wanted : connected.map((x) => x.id));
  let touched = wanted.size > 0;  // until the user picks, sources that connect join the choice
  let rigResult = null;
  let query = "";
  let stopWatching = () => {};

  let sourcesRedraw = () => {};
  let listShown = false;  // the panel shows the list of sources (not the "nothing connected" note)
  const panel = h("div", { class: "stack" });
  const warning = h("div");
  const errorBox = h("div", { class: "hint", style: { color: "var(--danger)", flex: "1", alignSelf: "center" }, role: "alert" });
  const modeHint = h("div", { class: "hint" }, MODE_HINT[st.mode]);

  const drawWarning = () => {
    const needsModels = st.source !== "demo" && !info.models_installed;
    render(warning, needsModels ? h("div", { class: "banner banner-warn" }, icon("alert", 18),
      h("div", { class: "grow" }, h("strong", {}, "Detection models are not installed"),
        h("span", { class: "small muted" }, "Real cameras need them: pip install 'sportstrack[models]'. The demo works without."))) : null);
  };

  const drawPanel = () => {
    drawWarning();
    if (st.source === "demo") {
      const football = st.demo_scene === "football";
      render(panel,
        h("div", { class: "field" }, h("div", { class: "label" }, "Scene"),
          segmented(SCENES, () => st.demo_scene, (v) => {
            if (v !== st.demo_scene) st.demo_cameras = v === "football" ? 6 : 4;
            st.demo_scene = v; drawPanel();
          }, "Scene"), h("div", { class: "hint" }, SCENE_HINT[st.demo_scene])),
        h("div", { class: "row-between" }, h("div", {}, h("div", { class: "label" }, "Virtual cameras"), h("div", { class: "hint" }, football ? "Six give the ball a clear view from every side." : "Calibrated cameras around a synthetic pitch.")),
          stepper(st.demo_cameras, football ? 3 : 2, 8, (v) => (st.demo_cameras = v), "cameras")),
        football ? null : h("div", { class: "row-between" }, h("div", {}, h("div", { class: "label" }, "Players"), h("div", { class: "hint" }, "Walking back and forth, with a bouncing ball.")),
          stepper(st.demo_players, 1, 6, (v) => (st.demo_players = v), "players")));
    } else if (st.source === "sources") {
      const list = h("div", { class: "source-list", role: "group", "aria-label": "Connected sources" });
      const summary = h("span", { class: "hint" });
      const filterBox = h("input", { class: "input", type: "search", placeholder: "Filter by name or address", "aria-label": "Filter sources", value: query,
        oninput: (e) => { query = e.target.value.trim().toLowerCase(); drawList(); } });
      const drawList = () => {
        const shown = connected.filter((x) => !query || `${x.name} ${x.detail} ${x.kind}`.toLowerCase().includes(query));
        filterBox.hidden = connected.length < FILTER_FROM;
        summary.textContent = `${connected.length} connected · ${[...chosen].filter((id) => connected.some((x) => x.id === id)).length} chosen`;
        render(list, ...shown.map((x) => h("label", { class: "check source-row" },
          h("input", { type: "checkbox", checked: chosen.has(x.id), onchange: (e) => { touched = true; if (e.target.checked) chosen.add(x.id); else chosen.delete(x.id); drawList(); } }),
          h("span", { class: "grow" }, h("div", { class: "label" }, x.name), h("div", { class: "hint mono" }, x.detail)),
          x.in_session ? h("span", { class: "pill pill-accent" }, "In use") : null,
          h("span", { class: "pill" }, KIND_LABEL[x.kind] || x.kind))));
      };
      sourcesRedraw = (data) => {
        const before = new Set(connected.map((x) => x.id));
        connected = data.sources.filter((x) => x.usable);
        const now = new Set(connected.map((x) => x.id));
        for (const id of [...chosen]) if (!now.has(id)) chosen.delete(id);  // gone: not chosen any more
        if (!touched) for (const id of now) chosen.add(id);  // nothing picked yet: new ones join
        else for (const id of now) if (!before.has(id) && st.follow) chosen.add(id);
        if ((connected.length > 0) !== listShown) drawPanel();  // from nothing to something, or back
        else drawList();
      };
      listShown = connected.length > 0;
      if (connected.length) {
        render(panel,
          h("div", { class: "row-between" }, summary, h("div", { class: "row" },
            h("button", { type: "button", class: "btn btn-ghost btn-sm", onclick: () => { touched = true; connected.forEach((x) => chosen.add(x.id)); drawList(); } }, "All"),
            h("button", { type: "button", class: "btn btn-ghost btn-sm", onclick: () => { touched = true; chosen.clear(); drawList(); } }, "None"))),
          filterBox, list,
          toggleRow("Add sources that connect later", "A camera, stream or file that connects while tracking runs joins it by itself. Sources you leave unchecked now stay out.", st.follow, (v) => (st.follow = v)),
          h("div", {}, h("button", { type: "button", class: "btn btn-ghost btn-sm", onclick: () => openAddSourceDialog() }, icon("plus", 16), "Add stream or file")));
        drawList();
      } else {
        render(panel,
          h("div", { class: "banner banner-info" }, icon("camera", 18), h("div", { class: "grow" }, h("strong", {}, "No sources connected"),
            h("span", { class: "small muted" }, "Plug in a camera - it appears here by itself - or add a network stream or a video file. If Linux lists a camera but it cannot be opened, add your user to the video group."))),
          h("div", {}, h("button", { type: "button", class: "btn btn-secondary btn-sm", onclick: () => openAddSourceDialog() }, icon("plus", 16), "Add stream or file")));
      }
    } else {
      const result = h("div");
      const showResult = () => {
        if (!rigResult) return render(result, );
        if (!rigResult.ok) return render(result, h("div", { class: "banner banner-danger" }, icon("alert", 18), h("div", { class: "grow" }, rigResult.error)));
        render(result, h("div", { class: "stack" },
          h("div", { class: "row" }, h("span", { class: `pill ${rigResult.mode === "3d" ? "pill-ok" : "pill-accent"}` }, rigResult.mode.toUpperCase()),
            h("span", { class: "hint" }, `${rigResult.cameras.length} cameras`)),
          ...rigResult.cameras.map((c) => h("div", { class: "row-between small" },
            h("span", {}, h("b", {}, c.id), h("span", { class: "faint mono" }, `  ${c.device}`)),
            h("span", { class: c.calibrated && c.calibration_ok ? "faint" : "muted" }, c.calibrated ? (c.calibration_ok ? `${c.image_size.join("×")}` : "calibration error") : "no calibration")))));
      };
      const input = h("input", { class: "input mono", value: st.rig, placeholder: "/path/to/live_rig.yaml", "aria-label": "Rig file path", oninput: (e) => (st.rig = e.target.value) });
      const check = async () => {
        try { rigResult = await api.post("/api/rig/validate", { path: st.rig }); } catch (e) { rigResult = { ok: false, error: e.message }; }
        showResult();
      };
      render(panel, h("div", { class: "field" }, h("label", {}, "Rig file"),
        h("div", { class: "row" }, h("div", { class: "grow" }, input), h("button", { type: "button", class: "btn btn-secondary", onclick: check }, "Check")),
        h("div", { class: "hint" }, "A YAML file listing each camera's device and calibration.")), result);
      showResult();
    }
  };

  const dlg = openDialog(buildDialog, { onClose: () => stopWatching() });
  function buildDialog(close) {
    const submit = h("button", { type: "button", class: "btn btn-primary" }, icon("play", 16), "Start tracking");
    submit.addEventListener("click", async () => {
      errorBox.textContent = "";
      const body = { ...st, sources: st.source === "sources" ? [...chosen] : st.sources || [] };
      delete body.devices;
      if (st.source === "sources" && !body.sources.length) { errorBox.textContent = "Choose at least one source."; return; }
      submit.disabled = true;
      try {
        await api.put("/api/prefs", { start: body });
        await api.post("/api/session/start", body);
        await refreshSession();
        close("started");
        if (location.hash !== "#/live") location.hash = "#/live";
      } catch (e) {
        errorBox.textContent = e.message;
        submit.disabled = false;
      }
    });
    return h("form", { class: "dialog", onsubmit: (e) => e.preventDefault() },
      h("div", { class: "dialog-head" }, h("h2", { style: { fontSize: "20px" } }, "Start tracking"), h("p", {}, "Choose where the pictures come from.")),
      h("div", { class: "dialog-body" },
        h("div", { class: "field" }, h("div", { class: "label" }, "Source"),
          segmented(SOURCES, () => st.source, (v) => { st.source = v; drawPanel(); }, "Source")),
        warning, panel,
        h("div", { class: "field" }, h("div", { class: "label" }, "Tracking mode"),
          segmented(MODES, () => st.mode, (v) => { st.mode = v; modeHint.textContent = MODE_HINT[v]; }, "Mode"), modeHint),
        h("div", { class: "stack" },
          toggleRow("Record annotated video", "Saved with the session; plays back in Replay.", st.record_overlay, (v) => (st.record_overlay = v)),
          toggleRow("Record raw camera streams", "Untouched video per camera, for reprocessing later.", st.record_raw, (v) => (st.record_raw = v)),
          toggleRow("Detect equipment", "Ball, racket and other gear. Turn off for speed.", st.equipment, (v) => (st.equipment = v)))),
      h("div", { class: "dialog-foot" }, errorBox, h("button", { type: "button", class: "btn btn-ghost", onclick: () => close("cancel") }, "Cancel"), submit));
  }
  drawPanel();
  stopWatching = watchSources((data) => { if (st.source === "sources") sourcesRedraw(data); });  // sources come and go while it is open
  return dlg;
}
