/* The "Start tracking" dialog: choose a source, the mode and what to record. */

import { api } from "../api.js";
import { h, render } from "../dom.js";
import { icon } from "../icons.js";
import { refreshSession } from "../state.js";
import { openDialog, switchEl, toast } from "../ui.js";

const SOURCES = [
  ["demo", "Demo"],
  ["devices", "Cameras"],
  ["rig", "Rig file"],
];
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
  let prefs, devResp, info;
  try {
    [prefs, devResp, info] = await Promise.all([api.get("/api/prefs"), api.get("/api/devices"), api.get("/api/info")]);
  } catch (e) {
    toast(e.message, { error: true });
    return;
  }
  const st = { ...prefs.start, ...preset };
  let devices = devResp.devices.filter((d) => d.can_capture);
  const chosen = new Set(st.devices.length ? st.devices : devices.map((d) => d.path));
  let rigResult = null;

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
    } else if (st.source === "devices") {
      const rows = devices.map((d) => h("label", { class: "check" },
        h("input", { type: "checkbox", checked: chosen.has(d.path), onchange: (e) => (e.target.checked ? chosen.add(d.path) : chosen.delete(d.path)) }),
        h("span", { class: "grow" }, h("div", { class: "label" }, d.name || d.path), h("div", { class: "hint mono" }, `${d.path}${d.driver ? ` · ${d.driver}` : ""}`))));
      render(panel, 
        devices.length ? h("div", { class: "stack" }, rows)
          : h("div", { class: "banner banner-info" }, icon("camera", 18), h("div", { class: "grow" }, h("strong", {}, "No cameras found"),
            h("span", { class: "small muted" }, "Plug one in and rescan. If Linux lists it but it cannot be opened, add your user to the video group."))),
        h("div", {}, h("button", { type: "button", class: "btn btn-ghost btn-sm", onclick: async () => {
          const r = await api.get("/api/devices"); devices = r.devices.filter((d) => d.can_capture);
          devices.forEach((d) => chosen.add(d.path)); drawPanel();
        } }, icon("refresh", 16), "Rescan")));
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

  const dlg = openDialog((close) => {
    const submit = h("button", { type: "button", class: "btn btn-primary" }, icon("play", 16), "Start tracking");
    submit.addEventListener("click", async () => {
      errorBox.textContent = "";
      const body = { ...st, devices: st.source === "devices" ? [...chosen] : st.devices };
      if (st.source === "devices" && !body.devices.length) { errorBox.textContent = "Choose at least one camera."; return; }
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
  });
  drawPanel();
  return dlg;
}
