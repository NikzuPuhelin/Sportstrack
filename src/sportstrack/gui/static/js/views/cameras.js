/* Cameras: what Linux sees, a quick check of each device, and rig-file validation. */

import { api } from "../api.js";
import { h, render } from "../dom.js";
import { plural } from "../format.js";
import { icon } from "../icons.js";
import { onSession } from "../state.js";
import { toast } from "../ui.js";
import { openStartDialog } from "./start-dialog.js";

function deviceCard(d, busy) {
  const result = h("div", { class: "device-meta" });
  const preview = h("div", { class: "device-preview", hidden: true });
  const probeBtn = h("button", { class: "btn btn-secondary btn-sm", disabled: busy || !d.can_capture }, "Check");
  const snapBtn = h("button", { class: "btn btn-secondary btn-sm", disabled: busy || !d.can_capture }, icon("image", 16), "Preview");

  probeBtn.addEventListener("click", async () => {
    probeBtn.disabled = true; probeBtn.textContent = "Checking…";
    try {
      const r = await api.post("/api/devices/probe", { path: d.path });
      render(result, r.ok
        ? h("span", { class: "pill pill-ok" }, icon("check", 14), `${r.width}×${r.height}`, h("span", { class: "num" }, ` · ${r.fps} fps`))
        : h("span", { class: "pill pill-danger" }, r.error || "No picture"));
    } catch (e) { toast(e.message, { error: true }); }
    probeBtn.disabled = false; probeBtn.textContent = "Check";
  });
  snapBtn.addEventListener("click", async () => {
    snapBtn.disabled = true;
    preview.hidden = false;
    render(preview, h("div", { class: "stage-spin" }));
    try {
      const im = new Image();
      await new Promise((resolve, reject) => { im.onload = resolve; im.onerror = () => reject(new Error("The camera did not deliver a picture.")); im.src = `/api/devices/snapshot.jpg?path=${encodeURIComponent(d.path)}&t=${Date.now()}`; });
      render(preview, im);
    } catch (e) {
      render(preview, h("span", {}, e.message));
    }
    snapBtn.disabled = false;
  });

  return h("article", { class: "card device" },
    h("div", { class: "device-top" }, h("div", { class: "device-icon" }, icon("camera", 22)),
      h("div", { class: "grow" }, h("div", { class: "name" }, d.name || d.path), h("div", { class: "hint mono" }, d.path),
        h("div", { class: "device-meta" },
          d.driver ? h("span", { class: "pill" }, d.driver) : null,
          d.bus_info ? h("span", { class: "pill mono" }, d.bus_info) : null,
          d.error ? h("span", { class: "pill pill-danger", title: d.error }, "Cannot open") : null,
          !d.can_capture && !d.error ? h("span", { class: "pill" }, "Not a video node") : null))),
    d.error ? h("div", { class: "hint" }, d.error) : null,
    preview,
    h("div", { class: "device-actions" }, probeBtn, snapBtn, result));
}

export function mount(root, ctx) {
  const grid = h("div", { class: "device-grid" });
  const busyNote = h("div");
  const rigCard = h("section", { class: "card stack" });
  let busy = false;

  root.append(
    h("header", { class: "page-head" },
      h("div", {}, h("div", { class: "eyebrow" }, "Setup"), h("h1", {}, "Cameras"),
        h("p", { class: "page-sub" }, "The cameras connected to this computer. Check that each one delivers a picture before you start tracking.")),
      h("div", { class: "page-actions" }, h("button", { class: "btn btn-secondary", onclick: load }, icon("refresh", 16), "Rescan"))),
    busyNote, grid, rigCard);

  async function load() {
    render(grid, ...[0, 1].map(() => h("div", { class: "skeleton", style: { height: "168px", borderRadius: "18px" } })));
    try {
      const r = await api.get("/api/devices");
      const usable = r.devices.filter((d) => d.can_capture || d.error);
      render(grid, ...(usable.length ? usable.map((d) => deviceCard(d, busy)) : [
        h("div", { class: "card stack", style: { gridColumn: "1 / -1" } }, h("div", { class: "row" }, icon("camera", 22), h("h2", {}, "No cameras found")),
          h("p", { class: "muted" }, "Plug a webcam or capture card into this computer and rescan. Linux lists them as /dev/video0, /dev/video2, … If a device is listed but cannot be opened, add your user to the video group (sudo usermod -aG video $USER) and log in again."),
          h("p", { class: "muted" }, "You can still try everything with the built-in demo from the Live page."))]));
    } catch (e) {
      render(grid, h("div", { class: "banner banner-danger", style: { gridColumn: "1 / -1" } }, icon("alert", 20), h("div", { class: "grow" }, e.message)));
    }
  }

  function drawBusy(s) {
    const now = !!s && ["starting", "live", "stopping"].includes(s.state);
    if (now === busy) return;
    busy = now;
    render(busyNote, busy ? h("div", { class: "banner banner-info" }, icon("info", 20), h("div", { class: "grow" }, h("strong", {}, "A session is running"), h("span", { class: "muted" }, "The cameras are in use, so they cannot be checked until it stops."))) : null);
    load();
  }

  /* ---- rig validation */
  let rigPath = "";
  const out = h("div");
  const input = h("input", { class: "input mono", placeholder: "/path/to/live_rig.yaml", "aria-label": "Rig file path", oninput: (e) => (rigPath = e.target.value), onkeydown: (e) => { if (e.key === "Enter") check(); } });
  async function check() {
    if (!rigPath.trim()) return;
    let r;
    try { r = await api.post("/api/rig/validate", { path: rigPath.trim() }); } catch (e) { r = { ok: false, error: e.message }; }
    if (!r.ok) return render(out, h("div", { class: "banner banner-danger" }, icon("alert", 20), h("div", { class: "grow" }, r.error)));
    render(out, h("div", { class: "stack" },
      h("div", { class: "row" }, h("span", { class: `pill ${r.mode === "3d" ? "pill-ok" : "pill-accent"}` }, `${r.mode.toUpperCase()} tracking`), h("span", { class: "muted" }, plural(r.cameras.length, "camera"))),
      h("table", { class: "table" }, h("thead", {}, h("tr", {}, h("th", {}, "Camera"), h("th", {}, "Device"), h("th", {}, "Calibration"))),
        h("tbody", {}, r.cameras.map((c) => h("tr", {}, h("td", {}, h("b", {}, c.id)), h("td", { class: "mono" }, c.device),
          h("td", {}, c.calibrated ? (c.calibration_ok ? h("span", { class: "pill pill-ok" }, icon("check", 14), `${c.image_size.join("×")} · f ${c.focal_px}`) : h("span", { class: "pill pill-danger", title: c.error }, "Error")) : h("span", { class: "pill" }, "None")))))),
      h("div", {}, h("button", { class: "btn btn-primary", onclick: () => openStartDialog(ctx, { source: "rig", rig: rigPath.trim() }) }, icon("play", 16), "Track with this rig"))));
  }
  rigCard.append(
    h("div", {}, h("h2", {}, "Rig file"), h("p", { class: "muted", style: { marginTop: "4px" } }, "A rig lists each camera's device and calibration. With a calibration for every camera you get 3D tracking.")),
    h("div", { class: "row" }, h("div", { class: "grow" }, input), h("button", { class: "btn btn-secondary", onclick: check }, "Check rig")), out);

  const off = onSession(drawBusy);
  setTimeout(() => { if (grid.querySelector(".skeleton") === null && !grid.children.length) load(); }, 0);
  if (!ctx.store.session) load();
  return { unmount() { off(); } };
}
