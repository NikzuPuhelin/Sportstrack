/* Sources: the cameras, streams and video files that are connected right now. */

import { api } from "../api.js";
import { h, render } from "../dom.js";
import { plural } from "../format.js";
import { icon } from "../icons.js";
import { refreshSources, watchSources } from "../state.js";
import { toast } from "../ui.js";
import { openAddSourceDialog } from "./add-source-dialog.js";
import { openStartDialog } from "./start-dialog.js";

const KIND = { camera: ["camera", "Camera"], stream: ["wifi", "Stream"], file: ["file", "Video file"] };
const FILTER_FROM = 9;

/* One card per connected source.  A card keeps its preview and check result while the list around
   it changes (another camera is plugged in), and is removed when its source is no longer there. */
function makeCard(first) {
  const head = h("div", { class: "device-top" });
  const result = h("div", { class: "device-meta" });
  const preview = h("div", { class: "device-preview", hidden: true });
  const probeBtn = h("button", { type: "button", class: "btn btn-secondary btn-sm" }, "Check");
  const snapBtn = h("button", { type: "button", class: "btn btn-secondary btn-sm" }, icon("image", 16), "Preview");
  const removeBtn = h("button", { type: "button", class: "btn btn-ghost btn-sm", title: "Forget this saved source" }, icon("x", 16), "Remove");
  let src = first;
  let headKey = "";

  probeBtn.addEventListener("click", async () => {
    probeBtn.disabled = true; probeBtn.textContent = "Checking…";
    try {
      const r = await api.post("/api/sources/probe", { id: src.id });
      render(result, r.ok
        ? h("span", { class: "pill pill-ok" }, icon("check", 14), r.width ? `${r.width}×${r.height}` : "Delivers pictures", r.fps ? h("span", { class: "num" }, ` · ${r.fps} fps`) : null, r.in_use ? h("span", { class: "faint" }, " · in use") : null)
        : h("span", { class: "pill pill-danger" }, r.error || "No picture"));
    } catch (e) { toast(e.message, { error: true }); }
    probeBtn.disabled = !src.usable; probeBtn.textContent = "Check";
  });
  snapBtn.addEventListener("click", async () => {
    snapBtn.disabled = true;
    preview.hidden = false;
    render(preview, h("div", { class: "stage-spin" }));
    try {
      const im = new Image();
      await new Promise((resolve, reject) => { im.onload = resolve; im.onerror = () => reject(new Error("It did not deliver a picture.")); im.src = `/api/sources/snapshot.jpg?id=${encodeURIComponent(src.id)}&t=${Date.now()}`; });
      render(preview, im);
    } catch (e) {
      render(preview, h("span", {}, e.message));
    }
    snapBtn.disabled = !src.usable;
  });
  removeBtn.addEventListener("click", async () => {
    removeBtn.disabled = true;
    try { await api.post("/api/sources/remove", { id: src.id }); toast("Source removed"); await refreshSources(); }
    catch (e) { toast(e.message, { error: true }); removeBtn.disabled = false; }
  });

  const el = h("article", { class: "card device", "data-id": first.id }, head, preview,
    h("div", { class: "device-actions" }, probeBtn, snapBtn, removeBtn, result));

  function update(next) {
    src = next;
    const key = JSON.stringify([next.name, next.kind, next.detail, next.error, next.usable, next.in_session, next.saved]);
    if (key !== headKey) {
      headKey = key;
      const [ic, kindLabel] = KIND[next.kind] || KIND.camera;
      render(head, h("div", { class: "device-icon" }, icon(ic, 22)),
        h("div", { class: "grow" }, h("div", { class: "name" }, next.name), h("div", { class: "hint mono", title: next.detail }, next.detail),
          h("div", { class: "device-meta" },
            h("span", { class: "pill" }, kindLabel),
            next.in_session ? h("span", { class: "pill pill-accent" }, "In the running session") : null,
            !next.usable ? h("span", { class: "pill pill-danger", title: next.error || "" }, "Cannot open") : null)),
        );
      if (!next.usable && next.error) render(result, h("span", { class: "hint" }, next.error));
    }
    probeBtn.disabled = snapBtn.disabled = !next.usable;
    removeBtn.hidden = !next.saved;
    el.dataset.search = `${next.name} ${next.detail} ${next.kind}`.toLowerCase();
  }
  update(first);
  return { el, update };
}

export function mount(root, ctx) {
  const grid = h("div", { class: "device-grid" });
  const empty = h("div", { class: "card stack", hidden: true, style: { gridColumn: "1 / -1" } });
  const count = h("p", { class: "page-sub" }, "Looking for sources…");
  const filter = h("input", { class: "input", type: "search", placeholder: "Filter by name or address", "aria-label": "Filter sources", hidden: true, style: { maxWidth: "340px" },
    oninput: () => applyFilter() });
  const rigCard = h("section", { class: "card stack" });
  const cards = new Map();

  const addNew = () => openAddSourceDialog();
  root.append(
    h("header", { class: "page-head" },
      h("div", {}, h("div", { class: "eyebrow" }, "Setup"), h("h1", {}, "Sources"), count),
      h("div", { class: "page-actions" },
        h("button", { class: "btn btn-secondary", onclick: addNew }, icon("plus", 16), "Add stream or file"),
        h("button", { class: "btn btn-secondary", onclick: () => refreshSources() }, icon("refresh", 16), "Rescan"))),
    filter, empty, grid, rigCard);

  function applyFilter() {
    const q = filter.value.trim().toLowerCase();
    for (const c of cards.values()) c.el.hidden = !!q && !c.el.dataset.search.includes(q);
  }

  function draw(data) {
    const list = data.sources;
    const seen = new Set();
    list.forEach((s, i) => {
      seen.add(s.id);
      let c = cards.get(s.id);
      if (!c) { c = makeCard(s); cards.set(s.id, c); } else c.update(s);
      const at = grid.children[i];
      if (at !== c.el) grid.insertBefore(c.el, at || null);
    });
    for (const [id, c] of cards) if (!seen.has(id)) { c.el.remove(); cards.delete(id); }
    filter.hidden = list.length < FILTER_FROM;
    if (filter.hidden) filter.value = "";
    applyFilter();
    count.textContent = list.length
      ? `${plural(list.length, "source")} connected right now. Check that each one delivers a picture before you start tracking.`
      : "Nothing is connected right now.";
    empty.hidden = list.length > 0;
    if (!list.length) {
      render(empty, h("div", { class: "row" }, icon("camera", 22), h("h2", {}, "No sources connected")),
        h("p", { class: "muted" }, "Plug a webcam or capture card into this computer - it appears here by itself. Linux lists them as /dev/video0, /dev/video2, … If a device is listed but cannot be opened, add your user to the video group (sudo usermod -aG video $USER) and log in again."),
        h("p", { class: "muted" }, "Network cameras and video files can be added too; they are shown while they are reachable."),
        h("div", { class: "row" }, h("button", { class: "btn btn-primary", onclick: addNew }, icon("plus", 16), "Add stream or file"),
          h("button", { class: "btn btn-secondary", onclick: () => openStartDialog(ctx, { source: "demo" }) }, "Try the demo")));
    }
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

  const stop = watchSources(draw);
  return { unmount() { stop(); } };
}
