/* Replay: the recorded picture beside its speed, angle and position data. */

import { api } from "../api.js";
import { LineChart, PitchMap } from "../charts.js";
import { h, render } from "../dom.js";
import { EVENT_LABELS, JOINT_LABELS, bytes, clock, duration, meters, plural, speedText, speedUnit, speedValue, when } from "../format.js";
import { icon } from "../icons.js";
import { onUi, ui } from "../state.js";
import { menuButton } from "../ui.js";

const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

export function mount(root, ctx, sid) {
  const enc = encodeURIComponent(sid);
  const base = `/api/sessions/${enc}`;
  let disposed = false;
  const cleanups = [];

  const head = h("header", { class: "page-head" });
  const body = h("div", { class: "stack-lg" });
  root.append(head, body);

  head.append(h("div", {}, h("a", { class: "back", href: "#/sessions" }, icon("arrow-left", 18), "Sessions"),
    h("h1", {}, h("span", { class: "skeleton", style: { display: "inline-block", width: "260px", height: "30px" } }))));
  body.append(h("div", { class: "skeleton", style: { height: "460px", borderRadius: "18px" } }));

  load();
  return { unmount() { disposed = true; cleanups.forEach((fn) => fn()); } };

  /* ------------------------------------------------------------------ loading */
  async function load() {
    let detail;
    try {
      detail = await api.get(base);
    } catch (e) {
      return fail(e.message);
    }
    if (disposed) return;
    drawHead(detail);
    if (detail.broken) return fail(detail.error || "This session's log cannot be read.");

    const progress = h("i");
    render(body, h("div", { class: "card stack", style: { maxWidth: "520px" } },
      h("h2", {}, "Preparing replay"), h("p", { class: "muted" }, "Reading the tracking log. Large sessions take a moment the first time."),
      h("div", { class: "progress" }, progress)));
    let res;
    try {
      res = await api.get(`${base}/analysis?wait=3`);
      while (res.status === "running" && !disposed) {
        progress.style.width = `${Math.round((res.progress || 0) * 100)}%`;
        await sleep(400);
        res = await api.get(`${base}/analysis?wait=3`);
      }
    } catch (e) {
      return fail(e.message);
    }
    if (disposed) return;
    if (res.status !== "done") return fail(res.error || "The session could not be analysed.");
    build(detail, res.analysis);
  }

  function fail(message) {
    render(body, h("div", { class: "banner banner-danger", role: "alert" }, icon("alert", 20), h("div", { class: "grow" }, h("strong", {}, "Cannot open this session"), h("span", { class: "muted" }, message))));
  }

  function drawHead(detail) {
    const w = when(detail.created);
    const status = detail.closed_cleanly ? null : h("span", { class: "pill pill-warn" }, "Interrupted");
    render(head, 
      h("div", {},
        h("a", { class: "back", href: "#/sessions" }, icon("arrow-left", 18), "Sessions"),
        h("h1", {}, `${w.day}${w.time ? ` · ${w.time}` : ""}`),
        h("p", { class: "page-sub row", style: { flexWrap: "wrap" } },
          h("span", { class: `pill ${detail.mode === "3d" ? "pill-accent" : ""}` }, (detail.mode || "?").toUpperCase()),
          h("span", {}, [detail.duration_s != null ? duration(detail.duration_s) : null, plural(Object.keys(detail.cameras || {}).length, "camera")].filter(Boolean).join(" · ")),
          status, h("span", { class: "mono faint small" }, detail.id))),
      h("div", { class: "page-actions" }, downloadMenu(detail)));
  }

  function downloadMenu(detail) {
    const btn = h("button", { class: "btn btn-secondary" }, icon("download", 16), "Download", icon("chevron-down", 16));
    const label = { log: "Tracking log", summary: "Summary", config: "Parameters", overlay: "Annotated video", raw: "Raw video", timestamps: "Frame times", csv: "CSV table" };
    /* every source has a tracking file of its own: tracking_<source>.jsonl */
    const labelOf = (f) => (f.kind === "source_log" ? `Tracking · ${f.name.replace(/^tracking_/, "").replace(/\.jsonl$/, "")}` : label[f.kind] || f.name);
    return menuButton(btn, (close) => [
      ...detail.files.filter((f) => ["log", "summary", "config", "overlay", "source_log"].includes(f.kind)).map((f) =>
        h("a", { href: `${base}/files/${encodeURIComponent(f.name)}`, download: f.name, onclick: close }, icon("file", 18), labelOf(f), h("span", { class: "sub" }, bytes(f.size)))),
      h("a", { href: `${base}/export.zip`, download: `${sid}-tables.zip`, onclick: close }, icon("grid", 18), "Tables (CSV)", h("span", { class: "sub" }, ".zip")),
    ]);
  }

  /* ------------------------------------------------------------------ the page */
  function build(detail, an) {
    const is3d = an.mode === "3d";
    const t0 = an.t_start;
    const dur = Math.max(0.001, an.t_end - an.t_start);
    if (!an.frames) return fail("This session has no tracked frames.");
    /* A session can hold several overlay videos: cameras came or went (the picture changed size), or
       recording was switched off and on.  Each begins at a marker on the timeline. */
    const marked = (an.recordings || [])
      .filter((r) => (!r.kind || r.kind === "overlay") && detail.videos.includes(r.file))
      .sort((a, b) => a.start_s - b.start_s);
    const takes = marked.length ? marked : detail.videos.length ? [{ file: detail.videos[0], start_s: t0, fps: an.fps_est || 30 }] : [];
    const hasVideo = takes.length > 0;
    const fps = takes[0]?.fps || an.fps_est || 30;
    const takeAt = (abs) => takes.filter((r) => r.start_s <= abs + 0.001).pop() || takes[0];
    const ts = an.series.t.map((v) => v - t0);
    const events = (an.events || []).map((e) => ({ ...e, t: e.t - t0 }));
    const pids = Object.keys(an.players || {});
    const selected = new Set(pids);
    let tab = is3d ? "speed" : "people";
    let joint = "left_knee";
    let cur = 0, playing = false, speed = 1, raf = 0, last = 0;

    /* ---- stage */
    const stage = h("div", { class: `replay-stage${hasVideo ? "" : " is-map"}` });
    const note = h("div", { class: "stage-note" });
    let img = null, stageMap = null;
    if (hasVideo) {
      img = h("img", { alt: "Recorded tracking view", draggable: "false" });
      stage.append(img, note);
    } else if (is3d) {
      stageMap = new PitchMap(stage);
    } else {
      render(stage, h("div", { class: "stage-empty", style: { color: "var(--text-2)", background: "var(--surface-2)" } },
        icon("film", 32), h("h2", {}, "No video was recorded"), h("p", { class: "muted" }, "Turn on Record annotated video when starting a session to replay the picture here.")));
    }

    /* ---- transport */
    const playBtn = h("button", { class: "btn btn-primary btn-icon", "aria-label": "Play", title: "Play (space)", onclick: () => (playing ? pause() : play()) }, icon("play", 18));
    const stepBack = h("button", { class: "btn btn-ghost btn-icon btn-sm", "aria-label": "Previous frame", title: "Previous frame (←)", onclick: () => step(-1) }, icon("step-back", 18));
    const stepFwd = h("button", { class: "btn btn-ghost btn-icon btn-sm", "aria-label": "Next frame", title: "Next frame (→)", onclick: () => step(1) }, icon("step-fwd", 18));
    const slider = h("input", { type: "range", min: "0", max: String(dur), step: "0.001", value: "0", "aria-label": "Timeline", oninput: (e) => setTime(parseFloat(e.target.value)) });
    const ticks = h("div", { class: "ticks" }, events.map((e) => h("i", { style: { left: `${(e.t / dur) * 100}%` }, title: `${EVENT_LABELS[e.type] || e.type} · ${clock(e.t, 1)}` })));
    const timeNow = h("b", {}, clock(0, 1));
    const speedSel = h("select", { class: "select speed-select", "aria-label": "Playback speed", onchange: (e) => (speed = parseFloat(e.target.value)) },
      [0.25, 0.5, 1, 2].map((v) => h("option", { value: v, selected: v === 1 }, `${v}×`)));
    const transport = h("div", { class: "transport" },
      h("div", { class: "transport-row" }, stepBack, playBtn, stepFwd, h("div", { class: "time" }, timeNow, ` / ${clock(dur, 1)}`),
        h("div", { class: "scrub" }, ticks, slider), speedSel));

    /* ---- charts card */
    const chartHost = h("div", { class: "chart-box" });
    const tabsEl = h("div", { class: "segmented", role: "tablist", "aria-label": "Chart" });
    const controls = h("div", { class: "chart-controls" });
    let chart = null;
    const tabsList = () => {
      if (!is3d) return [["people", "People detected"]];
      const t = [["speed", "Speed"], ["angles", "Joint angles"]];
      if (Object.keys(an.objects || {}).length) t.push(["objects", "Objects"]);
      if (hasVideo) t.push(["map", "Track map"]);
      return t;
    };
    function drawTabs() {
      render(tabsEl, ...tabsList().map(([v, label]) => h("button", { type: "button", role: "tab", "aria-selected": String(tab === v), onclick: () => { tab = v; drawTabs(); buildChart(); } }, label)));
      render(controls, tab === "angles" ? h("select", { class: "select", "aria-label": "Joint", onchange: (e) => { joint = e.target.value; refreshChart(); } },
        Object.entries(JOINT_LABELS).map(([k, label]) => h("option", { value: k, selected: k === joint }, label))) : null);
    }
    function buildChart() {
      chart?.destroy();
      render(chartHost, );
      if (tab === "map") {
        chart = new PitchMap(chartHost);
      } else {
        chart = new LineChart(chartHost, { onSeek: (t) => { pause(); setTime(t); } });
      }
      refreshChart();
      chart.setCursor?.(cur);
    }
    function mapData() {
      const pick = (src, id, color) => ({ id, color, x: src.x, y: src.y });
      return {
        bounds: an.bounds, t: ts,
        players: pids.filter((p) => selected.has(p)).map((p) => pick(an.series.players[p], p, an.players[p].color)),
        objects: Object.keys(an.objects || {}).map((o) => pick(an.series.objects[o], o, an.objects[o].color)),
      };
    }
    function refreshChart() {
      if (!chart) return;
      if (chart instanceof PitchMap) return chart.setData(mapData());
      const sr = an.series;
      let series, unit = "", decimals = 1, zeroBase = true;
      if (tab === "speed") {
        series = pids.map((p) => ({ id: p, label: `Player ${p}`, color: an.players[p].color, hidden: !selected.has(p), values: sr.players[p].speed.map((v) => speedValue(v, ui.units)) }));
        unit = speedUnit(ui.units);
      } else if (tab === "angles") {
        series = pids.map((p) => ({ id: p, label: `Player ${p}`, color: an.players[p].color, hidden: !selected.has(p), values: sr.players[p].angles[joint] || [] }));
        unit = "°"; decimals = 0; zeroBase = false;
      } else if (tab === "objects") {
        series = Object.keys(an.objects).map((o) => ({ id: o, label: an.objects[o].label || `Object ${o}`, color: an.objects[o].color, values: sr.objects[o].speed.map((v) => speedValue(v, ui.units)) }));
        unit = speedUnit(ui.units);
      } else {
        const palette = ["var(--accent)", "#6e9f7a", "#c9953c", "#b4505a", "#8c6e9f", "#5aa0b4"];
        series = Object.keys(sr.cameras || {}).map((c, i) => ({ id: c, label: c, color: resolveColor(palette[i % palette.length]), values: sr.cameras[c].people }));
        unit = "people"; decimals = 1;
      }
      chart.setData({ t: ts, series, events, unit, decimals, zeroBase });
    }
    const resolveColor = (c) => (c.startsWith("var(") ? getComputedStyle(document.documentElement).getPropertyValue(c.slice(4, -1)).trim() : c);

    const chartsCard = h("section", { class: "card" },
      h("div", { class: "chart-tabs" }, tabsEl, controls), chartHost);

    /* ---- right column */
    const playersCard = h("section", { class: "card" });
    const inspector = h("section", { class: "card" });
    const eventsCard = h("section", { class: "card" });
    const detailsCard = h("section", { class: "card" });

    function drawPlayers() {
      if (!is3d) {
        const cams = Object.entries(an.cameras || {});
        render(playersCard, h("div", { class: "card-head" }, h("h2", {}, "Cameras"), h("span", { class: "count" }, String(cams.length))),
          h("table", { class: "stat-table" }, h("thead", {}, h("tr", {}, h("th", {}, "Camera"), h("th", {}, "Tracks"), h("th", {}, "Max people"), h("th", {}, "Mean"))),
            h("tbody", {}, cams.map(([cid, c]) => h("tr", {}, h("td", {}, cid), h("td", {}, String(c.tracks)), h("td", {}, String(c.max_people)), h("td", {}, c.mean_people.toFixed(1)))))));
        return;
      }
      render(playersCard, 
        h("div", { class: "card-head" }, h("h2", {}, "Players"), h("span", { class: "count" }, plural(pids.length, "player"))),
        pids.length ? h("table", { class: "stat-table" },
          h("thead", {}, h("tr", {}, h("th", {}, "Player"), h("th", {}, "Distance"), h("th", {}, `Top ${speedUnit(ui.units)}`), h("th", {}, "Average"))),
          h("tbody", {}, pids.map((p) => {
            const s = an.players[p];
            const on = selected.has(p);
            const toggle = () => { on ? selected.delete(p) : selected.add(p); drawPlayers(); refreshChart(); scheduleInspector(true); };
            return h("tr", { class: on ? "" : "off" },
              h("td", {}, h("label", {}, h("input", { type: "checkbox", checked: on, "aria-label": `Show player ${p}`, onchange: toggle, style: { accentColor: s.color } }), h("i", { class: "chip-dot", style: { background: s.color } }), `Player ${p}`)),
              h("td", {}, meters(s.distance_m)), h("td", {}, speedText(s.peak_speed_mps, ui.units)), h("td", {}, speedText(s.mean_speed_mps, ui.units)));
          }))) : h("p", { class: "empty-inline" }, "No players were tracked."));
    }

    function drawInspector(frame) {
      const title = h("div", { class: "card-head" }, h("h2", {}, "At this moment"), h("span", { class: "count mono" }, frame ? `frame ${frame.frame_index}` : ""));
      if (!frame) return render(inspector, title, h("div", { class: "skeleton", style: { height: "96px" } }));
      if (!is3d) {
        const cams = Object.entries(frame.cameras || {});
        return render(inspector, title, h("div", { class: "list" }, cams.map(([cid, o]) => h("div", { class: "player-row" },
          h("span", { class: "chip", style: { background: "var(--accent)" } }), h("span", { class: "name" }, cid), h("span", { class: "val" }, plural(o.people.length, "person", "people"))))));
      }
      const players = (frame.players || []).filter((p) => selected.has(String(p.global_id)));
      const angle = (p, k) => (p.joint_angles_deg?.[k] != null ? `${Math.round(p.joint_angles_deg[k])}°` : "–");
      render(inspector, title,
        players.length ? h("div", { class: "stack" }, players.map((p) => h("div", { class: "stack", style: { gap: "8px" } },
          h("div", { class: "row-between" }, h("span", { class: "row" }, h("i", { class: "chip-dot", style: { background: an.players[String(p.global_id)]?.color || "var(--accent)" } }), h("b", {}, `Player ${p.global_id}`)),
            h("span", { class: "num" }, `${speedText(p.root_speed_mps, ui.units)} `, h("span", { class: "faint small" }, speedUnit(ui.units)))),
          h("dl", { class: "kv" }, h("dt", {}, "Knees"), h("dd", {}, `${angle(p, "left_knee")}  ·  ${angle(p, "right_knee")}`),
            h("dt", {}, "Elbows"), h("dd", {}, `${angle(p, "left_elbow")}  ·  ${angle(p, "right_elbow")}`),
            h("dt", {}, "Seen by"), h("dd", {}, plural(Math.max(0, ...(p.n_views || [0])), "camera")))))) : h("p", { class: "empty-inline" }, "No selected player is visible right now."),
        (frame.equipment || []).length ? h("div", { class: "divider" }) : null,
        ...(frame.equipment || []).map((e) => h("div", { class: "row-between small" }, h("span", { class: "muted" }, `${e.label} #${e.track_id}${e.observed ? "" : " (predicted)"}`), h("span", { class: "num" }, `${speedText(e.speed_mps, ui.units)} ${speedUnit(ui.units)}`))));
    }

    function drawEvents() {
      eventsCard.hidden = !events.length;  // no events (every 2D session): no empty card
      if (!events.length) return;
      render(eventsCard, h("div", { class: "card-head" }, h("h2", {}, "Events"), h("span", { class: "count" }, String(events.length))),
        h("div", { class: "list" }, events.slice(0, 60).map((e) => h("button", { class: "event-row", type: "button", title: "Jump to this moment", onclick: () => { pause(); setTime(Math.max(0, e.t - 1)); } },
          h("span", { class: "when" }, clock(e.t, 1)), h("span", { class: "pill pill-warn" }, EVENT_LABELS[e.type] || e.type),
          h("span", { class: "what" }, `Player ${e.player} · ${(e.keypoint || "").replace("_", " ")}`)))));
    }

    function drawDetails() {
      const cams = Object.entries(detail.cameras || {});
      render(detailsCard, h("details", { class: "fold" },
        h("summary", {}, "Session details", icon("chevron-down", 18)),
        h("dl", { class: "kv" },
          h("dt", {}, "Started"), h("dd", {}, when(detail.created).full || "–"),
          h("dt", {}, "Duration"), h("dd", {}, duration(an.duration_s)),
          h("dt", {}, "Frames"), h("dd", {}, String(an.frames)),
          h("dt", {}, "Frame rate"), h("dd", {}, `${an.fps_est} fps`),
          h("dt", {}, "Cameras"), h("dd", {}, cams.map(([id, c]) => `${id}${c.image_size ? ` (${c.image_size.join("×")})` : ""}`).join(", ") || "–")),
        h("div", {}, h("h3", { style: { marginBottom: "6px" } }, "Files"),
          h("div", { class: "files" }, detail.files.map((f) => h("div", { class: "file-row" }, icon("file", 16),
            h("a", { class: "name", href: `${base}/files/${encodeURIComponent(f.name)}`, download: f.name }, f.name), h("span", { class: "size" }, bytes(f.size)))))),
        h("div", {}, h("h3", { style: { marginBottom: "6px" } }, "Tracking parameters"),
          h("pre", { class: "pre" }, JSON.stringify(detail.config || {}, null, 2)))));
    }

    /* ---- inspector fetching (throttled) */
    let inspTimer = 0, inspBusy = false;
    function scheduleInspector(now = false) {
      if (inspTimer || disposed) return;
      inspTimer = setTimeout(async () => {
        inspTimer = 0;
        if (inspBusy) return scheduleInspector();
        inspBusy = true;
        try {
          const r = await api.get(`${base}/frame?t=${(t0 + cur).toFixed(4)}`);
          if (!disposed) drawInspector(r.frame);
        } catch { /* no frame at this time */ }
        inspBusy = false;
      }, now ? 0 : playing ? 160 : 40);
    }

    /* ---- video */
    let loading = false, pending = null;
    function requestVideo(tn) {
      if (!hasVideo) return;
      const rec = takeAt(t0 + tn);
      const vt = t0 + tn - rec.start_s;
      if (vt < -0.05) { note.textContent = "Before the recording starts"; return; }
      const q = rec.start_s + Math.round(vt * (rec.fps || fps)) / (rec.fps || fps);
      const width = clamp(Math.round(stage.clientWidth * (window.devicePixelRatio || 1)), 320, 1600);
      const url = `${base}/video.jpg?t=${q.toFixed(4)}&w=${width}&file=${encodeURIComponent(rec.file)}`;
      if (loading) { pending = url; return; }
      loading = true;
      const im = new Image();
      const done = (ok) => {
        loading = false;
        note.textContent = ok ? "" : "No picture at this time";
        if (pending) { const p = pending; pending = null; loadUrl(p); }
      };
      im.onload = () => { if (!disposed) img.src = im.src; done(true); };
      im.onerror = () => done(false);
      im.src = url;
      function loadUrl(u) { loading = true; const i2 = new Image(); i2.onload = () => { if (!disposed) img.src = i2.src; done(true); }; i2.onerror = () => done(false); i2.src = u; }
    }

    /* ---- time + playback */
    function setTime(tn) {
      cur = clamp(tn, 0, dur);
      slider.value = String(cur);
      timeNow.textContent = clock(cur, 1);
      chart?.setCursor(cur);
      stageMap?.setCursor(cur);
      requestVideo(cur);
      scheduleInspector();
    }
    function play() {
      if (cur >= dur - 0.02) setTime(0);
      playing = true; last = performance.now();
      render(playBtn, icon("pause", 18)); playBtn.setAttribute("aria-label", "Pause");
      raf = requestAnimationFrame(tick);
    }
    function pause() {
      playing = false; cancelAnimationFrame(raf);
      render(playBtn, icon("play", 18)); playBtn.setAttribute("aria-label", "Play");
    }
    function tick(now) {
      if (!playing) return;
      const dt = Math.min(0.25, (now - last) / 1000);
      last = now;
      const next = cur + dt * speed;
      if (next >= dur) { setTime(dur); pause(); return; }
      setTime(next);
      raf = requestAnimationFrame(tick);
    }
    function step(n) { pause(); setTime(cur + n / fps); }

    const onKey = (e) => {
      if (e.target.closest("input, select, textarea, [contenteditable]") && e.key !== "Escape") return;
      if (e.key === " ") { e.preventDefault(); playing ? pause() : play(); }
      else if (e.key === "ArrowRight") { e.preventDefault(); step(e.shiftKey ? 10 : 1); }
      else if (e.key === "ArrowLeft") { e.preventDefault(); step(e.shiftKey ? -10 : -1); }
    };
    document.addEventListener("keydown", onKey);

    /* ---- assemble */
    render(body, h("div", { class: "replay-grid" },
      h("div", { class: "stack" }, h("div", { class: "card card-flush" }, stage, transport), chartsCard),
      h("aside", { class: "stack" }, playersCard, inspector, eventsCard, detailsCard)));
    drawTabs(); buildChart(); drawPlayers(); drawInspector(null); drawEvents(); drawDetails();
    if (stageMap) stageMap.setData(mapData());
    setTime(0);
    scheduleInspector(true);

    const offUi = onUi(() => { chart?.invalidate(); stageMap?.invalidate(); refreshChart(); drawPlayers(); scheduleInspector(true); });
    cleanups.push(() => { pause(); document.removeEventListener("keydown", onKey); offUi(); chart?.destroy(); stageMap?.destroy(); clearTimeout(inspTimer); });
  }
}
