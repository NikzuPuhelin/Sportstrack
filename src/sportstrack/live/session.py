"""A live tracking session: cameras in -> tracking drawn over the live picture -> recordings and a
text log out.

::

    LiveSession(cfg, LiveOptions(rig="rig.yaml", out_dir="out/live")).run()

What a session does
-------------------
1. **Cameras.**  From a rig file (devices + calibrations), an explicit device list, or - with
   neither - every V4L2 capture device found on the machine.  ``demo=True`` uses virtual cameras.
2. **Mode.**  All cameras calibrated -> *3D* tracking (Global IDs, metres, velocities, joint
   angles, player-equipment events).  Otherwise -> *2D* tracking per camera (pixels, per-camera
   track IDs).
3. **Live picture.**  The tracking is drawn over the camera frames and tiled into one picture
   shown in a desktop window and / or served as an MJPEG stream for a browser.
4. **Recording.**  The annotated picture (and optionally the raw camera streams) can be recorded,
   from the start or toggled while running.
5. **Text log.**  Every tracked frame is appended to ``tracking.jsonl`` as it is produced, next
   to ``config.yaml`` (the tracking parameters) and ``summary.json``.  Read it back later with
   ``sportstrack log ...`` or :class:`~sportstrack.export.TrackingLog`.
"""

from __future__ import annotations

import json
import logging
import signal
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from ..bench import RunSummary
from ..calibration import CameraModel
from ..config import Config, dump_config
from ..detection.base import EquipmentDetector, NullEquipmentDetector, PoseTracker
from ..export import (
    CsvExporter,
    Exporter,
    JsonlExporter,
    MultiExporter,
    build_metadata,
    to_jsonable,
)
from .capture import CameraStream, CaptureSettings, CvGrabber, FrameGrabber, LiveCapture
from .devices import SourceSpec, assign_camera_ids, list_capture_devices
from .display import DisplayUnavailable, MjpegServer, WindowSink
from .output import LiveOverlay, OutputHub
from .pipeline2d import Live2DPipeline
from .record import OverlayRecorder, RawRecorder, RecordingController
from .rig import load_live_rig
from .source import LiveFrameSource

logger = logging.getLogger(__name__)


class LiveStartError(RuntimeError):
    """The session cannot start (no cameras, bad rig, missing models...); the message says why."""


@dataclass
class LiveOptions:
    out_dir: str | Path = "out/live"
    timestamped: bool = True  # put each session in its own ``<out_dir>/<YYYYmmdd_HHMMSS>/``
    rig: str | Path | None = None
    devices: list[str] = field(default_factory=list)
    demo: bool = False
    demo_cameras: int = 4
    demo_players: int = 2
    demo_scene: str = "walk"  # walk | football (22 players, two officials, two balls)
    mode: str = "auto"  # auto | 3d | 2d
    duration_s: float | None = None
    max_frames: int | None = None
    equipment: bool = True  # False = pose-only (faster)
    csv: bool = False  # also write players.csv / joint_angles.csv / equipment.csv / events.csv
    install_signal_handlers: bool = True
    announce: Callable[[str], None] = logger.info
    # Hooks for a front-end (the GUI): extra consumers of each finished picture, and a callback
    # receiving every tracked FrameResult / FrameResult2D.
    frame_sinks: list[Callable[[Any], None]] = field(default_factory=list)
    focus_sinks: list[Callable[[Any], None]] = field(default_factory=list)  # one camera, full size
    on_result: Callable[[Any], None] | None = None


@dataclass
class _Plan:
    mode: str
    camera_ids: list[str]
    grabbers: dict[str, Callable[[], FrameGrabber]]
    settings: dict[str, CaptureSettings]
    latencies: dict[str, float]
    pose: dict[str, PoseTracker]
    equipment: dict[str, EquipmentDetector]
    devices: dict[str, str]
    cameras: dict[str, CameraModel] | None = None
    # False when the detectors already attach appearance features (the football demo's do, as a
    # real Re-ID model would); True computes a colour histogram from each detection's picture
    encode: bool = True


class LiveSession:
    def __init__(self, cfg: Config, opts: LiveOptions | None = None):
        self.cfg = cfg
        self.opts = opts or LiveOptions()
        self.stop_event = threading.Event()
        self.out_dir: Path | None = None
        self.mode: str | None = None
        self.url: str | None = None
        self.capture: LiveCapture | None = None
        self.controller: RecordingController | None = None
        self.hub: OutputHub | None = None
        self.devices: dict[str, str] = {}
        self.recordings: list[dict[str, Any]] = []  # markers of recorded takes (also in the log)
        self.summary: dict[str, Any] | None = None

    def stop(self) -> None:
        """Ask the session to finish (thread-safe; the recording and log are closed properly)."""
        self.stop_event.set()

    def set_recording(self, on: bool | None = None) -> bool:
        """Start / stop recording (``None`` toggles); returns the new state.  Thread-safe."""
        ctl = self.controller
        if ctl is None:
            return False
        state = ctl.toggle() if on is None else ctl.set_recording(on)
        self.opts.announce("recording " + ("STARTED" if state else "stopped"))
        return state

    def set_focus(self, camera: str | None) -> str | None:
        """Also stream one camera at full size to ``opts.focus_sinks`` (``None`` stops).  Raises
        ``ValueError`` for an unknown camera."""
        hub = self.hub
        if hub is None:
            return None
        return hub.set_focus(camera)

    # ------------------------------------------------------------------ planning
    def _settings_for(self, model: CameraModel | None) -> CaptureSettings:
        live = self.cfg.live
        width, height = (
            model.image_size if model is not None else (live.capture_width, live.capture_height)
        )
        return CaptureSettings(
            width=width, height=height, fps=live.capture_fps, fourcc=live.fourcc,
            buffer_frames=live.buffer_frames, reconnect_delay_s=live.reconnect_delay_s,
            loop_files=True,  # a file standing in for a camera should behave like a live source
        )  # fmt: skip

    def _real_detectors(self, ids: list[str]) -> tuple[dict, dict]:
        try:
            from ..detection import YoloEquipmentDetector, YoloPoseTracker

            pose = {cid: YoloPoseTracker(self.cfg.pose, cid) for cid in ids}
            equip: dict[str, Any] = {
                cid: YoloEquipmentDetector(self.cfg.equipment, cid)
                if self.opts.equipment
                else NullEquipmentDetector()
                for cid in ids
            }
        except ImportError as exc:
            raise LiveStartError(
                f"{exc}\nLive tracking needs the detection models: pip install 'sportstrack[models]'"
                " (or try --demo, which needs no models)"
            ) from exc
        return pose, equip

    def _plan(self) -> _Plan:
        o = self.opts
        if o.mode not in ("auto", "3d", "2d"):
            raise LiveStartError("mode must be auto, 3d or 2d")

        if o.demo:
            from .virtual import (
                DemoEquipmentDetector,
                DemoPoseTracker,
                FootballDemoEquipmentDetector,
                FootballDemoPoseTracker,
                FootballVirtualCamera,
                VirtualCamera,
                make_demo_scene,
                make_football_scene,
                prepare_football_frames,
            )

            if o.demo_scene not in ("walk", "football"):
                raise LiveStartError("demo scene must be walk or football")
            if o.demo_scene == "football":
                scene = make_football_scene(o.demo_cameras)
                if self.cfg.fusion.team_clusters == 0:  # offence / defence / officials
                    self.cfg.fusion.team_clusters = 3
                frames = prepare_football_frames(scene, o.announce)
                grabber, pose_cls, equip_cls = (
                    lambda sc, c: FootballVirtualCamera(sc, c, frames=frames),
                    FootballDemoPoseTracker,
                    FootballDemoEquipmentDetector,
                )
            else:
                scene = make_demo_scene(o.demo_players, o.demo_cameras)
                grabber, pose_cls, equip_cls = VirtualCamera, DemoPoseTracker, DemoEquipmentDetector
            ids = list(scene.cameras)
            return _Plan(
                mode="2d" if o.mode == "2d" else "3d",
                camera_ids=ids,
                grabbers={c: (lambda c=c: grabber(scene, c)) for c in ids},
                settings={c: self._settings_for(None) for c in ids},
                latencies={},
                pose={c: pose_cls(scene, c) for c in ids},
                equipment={
                    c: equip_cls(scene, c) if o.equipment else NullEquipmentDetector() for c in ids
                },
                devices={c: f"virtual camera ({c})" for c in ids},
                cameras=scene.cameras,
                encode=o.demo_scene != "football",
            )

        models: dict[str, CameraModel] | None = None
        latencies: dict[str, float] = {}
        if o.rig:
            try:
                rig = load_live_rig(o.rig)
                sources = rig.sources()
                latencies = rig.latencies()
                if rig.calibrated and o.mode != "2d":
                    models = rig.load_cameras()
                elif o.mode == "3d":
                    raise LiveStartError(
                        "mode 3d needs at least two cameras that all have a 'calibration' in the rig"
                    )
            except (ValueError, OSError) as exc:
                raise LiveStartError(f"rig file {o.rig}: {exc}") from exc
        elif o.devices:
            sources = assign_camera_ids(o.devices)
        else:
            found = list_capture_devices()
            if not found:
                hidden = list_capture_devices(include_unusable=True)
                hint = (
                    " The nodes "
                    + ", ".join(d.path for d in hidden if d.error)
                    + " exist but cannot be opened "
                    "- add your user to the 'video' group (sudo usermod -aG video $USER) and log in again."
                    if any(d.error for d in hidden)
                    else " Plug in a camera, or run `sportstrack devices` to see what Linux detects."
                )
                raise LiveStartError("no video capture devices found." + hint)
            sources = {d.camera_id: SourceSpec(d.path, True) for d in found}
        if o.mode == "3d" and models is None:
            raise LiveStartError("mode 3d needs a rig file with a calibration for every camera")

        ids = list(sources)
        settings = {c: self._settings_for(models[c] if models else None) for c in ids}
        pose, equip = self._real_detectors(ids)
        return _Plan(
            mode="3d" if models else "2d",
            camera_ids=ids,
            grabbers={c: (lambda c=c: CvGrabber(sources[c], settings[c])) for c in ids},
            settings=settings,
            latencies=latencies,
            pose=pose,
            equipment=equip,
            devices={c: sources[c].label for c in ids},
            cameras=models,
        )

    # ------------------------------------------------------------------ helpers
    def _make_out_dir(self) -> Path:
        base = Path(self.opts.out_dir)
        if not self.opts.timestamped:
            base.mkdir(parents=True, exist_ok=True)
            return base
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        path, n = base / stamp, 1
        while path.exists():
            n += 1
            path = base / f"{stamp}_{n}"
        path.mkdir(parents=True)
        return path

    def _make_display(
        self, hub_status: Callable[[], dict], set_recording
    ) -> tuple[WindowSink | None, MjpegServer | None]:
        live = self.cfg.live
        want = live.display
        window = server = None
        if want in ("auto", "window"):
            try:
                window = WindowSink(
                    "sportstrack live",
                    on_quit=self.stop,
                    on_toggle_record=(lambda: set_recording(None)) if set_recording else None,
                )
            except DisplayUnavailable as exc:
                if want == "window":
                    raise LiveStartError(str(exc)) from exc
                logger.info("no desktop window (%s); streaming to the browser instead", exc)
                want = "http"
        if want == "http":
            server = MjpegServer(
                live.http_host, live.http_port, status=hub_status,
                set_recording=(lambda on: set_recording(on)) if set_recording else None,
            )  # fmt: skip
            try:
                self.url = server.start()
            except OSError as exc:
                raise LiveStartError(
                    f"cannot listen on {live.http_host}:{live.http_port} ({exc}); try --port 0 or another port"
                ) from exc
        return window, server

    def _await_cameras(self, capture: LiveCapture, need: int) -> None:
        timeout = self.cfg.live.startup_timeout_s
        deadline = time.monotonic() + timeout
        total = len(capture.streams)

        def online() -> list[str]:
            return [c for c, s in capture.streams.items() if s.latest() is not None]

        while time.monotonic() < deadline and not self.stop_event.is_set():
            if len(online()) == total:
                return
            capture.wait(0.1)
        got = online()
        if len(got) >= need:
            missing = sorted(set(capture.streams) - set(got))
            if missing:
                logger.warning("continuing without %s (not delivering frames yet)", missing)
            return
        details = "; ".join(
            f"{cid}: {s.last_error or 'no frames received'}"
            for cid, s in capture.streams.items()
            if cid not in got
        )
        raise LiveStartError(
            f"only {len(got)} of {total} cameras delivered frames within {timeout:.0f}s "
            f"(need {need}). {details}"
        )

    def _verify_sizes(self, capture: LiveCapture, models: dict[str, CameraModel]) -> None:
        for cid, model in models.items():
            snap = capture.streams[cid].latest()
            if snap is None:
                continue
            h, w = snap.image.shape[:2]
            if (w, h) != tuple(model.image_size):
                raise LiveStartError(
                    f"{cid}: the camera delivers {w}x{h} but its calibration is for "
                    f"{model.image_size[0]}x{model.image_size[1]}; set the camera to that "
                    "resolution or recalibrate (a mismatch silently ruins the 3D)"
                )

    # ------------------------------------------------------------------ run
    def run(self) -> RunSummary:
        cfg, opts, live = self.cfg, self.opts, self.cfg.live
        plan = self._plan()
        self.mode = plan.mode
        out = self.out_dir = self._make_out_dir()
        (out / "config.yaml").write_text(dump_config(cfg), encoding="utf-8")
        say = opts.announce
        say(
            f"mode: {plan.mode.upper()}  cameras: "
            + ", ".join(f"{c} <- {plan.devices[c]}" for c in plan.camera_ids)
        )
        say(f"session folder: {out.resolve()}")

        epoch = time.monotonic()
        streams = {
            cid: CameraStream(
                cid, plan.grabbers[cid], plan.settings[cid], latency_s=plan.latencies.get(cid, 0.0)
            )
            for cid in plan.camera_ids
        }
        capture = self.capture = LiveCapture(streams)

        # recording: overlay video is always available (toggle at runtime); raw only if asked for
        overlay_rec = OverlayRecorder(out, live.target_fps, live.overlay_codec)
        raw = (
            {
                cid: RawRecorder(cid, out, live.capture_fps, live.raw_codec)
                for cid in plan.camera_ids
            }
            if live.record_raw
            else {}
        )
        for cid, rec in raw.items():
            streams[cid].add_listener(rec.on_frame)
        controller = self.controller = RecordingController(
            overlay_rec, raw, origin=epoch, fps_of=lambda cid: streams[cid].fps
        )

        set_recording = self.set_recording
        self.devices = dict(plan.devices)
        hub = self.hub = OutputHub(
            plan.camera_ids,
            tile_width=live.mosaic_tile_width,
            controller=controller,
            sinks=opts.frame_sinks,
            focus_sinks=opts.focus_sinks,
        )
        window, server = self._make_display(
            lambda: {**hub.status(), "cameras": capture.status(), "mode": plan.mode}, set_recording
        )
        hub.window, hub.server = window, server
        if self.url:
            say(f"watch live in a browser: {self.url}")

        source = LiveFrameSource(
            capture, target_fps=live.target_fps, max_skew_s=live.max_skew_s,
            stale_after_s=live.stale_after_s, min_cameras=1, stop=self.stop_event,
            max_duration_s=opts.duration_s, epoch=epoch,
        )  # fmt: skip

        meta = build_metadata(cfg, plan.camera_ids, live.target_fps)
        meta["live"] = {
            "mode": plan.mode,
            "devices": plan.devices,
            "timeline": "seconds since session start (shared by tracking.jsonl and raw recordings)",
            "capture": {c: to_jsonable(vars(s)) for c, s in plan.settings.items()},
        }
        cam_info = {
            c: {
                "device": plan.devices[c],
                **(
                    {"calibration": plan.cameras[c].to_dict()}
                    if plan.cameras and plan.mode == "3d"
                    else {}
                ),
            }
            for c in plan.camera_ids
        }
        log = JsonlExporter(out / "tracking.jsonl", meta, mode=plan.mode, cameras=cam_info)

        def on_segment(path: Path, start_s: float, fps: float) -> None:
            marker = {"kind": "overlay", "file": path.name, "start_s": start_s, "fps": fps}
            self.recordings.append(marker)
            log.write_marker(marker)

        overlay_rec.on_segment = on_segment
        exporters: list[Exporter] = [log]
        if opts.csv and plan.mode == "3d":
            exporters.append(CsvExporter(out))
        exporter = MultiExporter(exporters)

        if plan.mode == "3d":
            from ..detection import ColorHistogramEncoder
            from ..pipeline import TrackingPipeline
            from ..viz import make_viewer

            assert plan.cameras is not None
            pipeline: TrackingPipeline | Live2DPipeline = TrackingPipeline(
                cfg, plan.cameras, source, plan.pose, plan.equipment, exporter,
                encoder=ColorHistogramEncoder() if plan.encode else None,
                viewer=make_viewer(cfg.export, out, plan.cameras),
                overlay=LiveOverlay(plan.cameras, hub),
            )  # fmt: skip
        else:
            pipeline = Live2DPipeline(cfg, source, plan.pose, plan.equipment, exporter, hub)

        restore = self._install_signal_handlers() if opts.install_signal_handlers else None
        try:
            try:
                capture.start()
                self._await_cameras(capture, need=2 if plan.mode == "3d" else 1)
                if plan.mode == "3d" and plan.cameras:
                    self._verify_sizes(capture, plan.cameras)
                if live.record_overlay or live.record_raw:
                    set_recording(True)
                say(
                    "tracking started - press Ctrl+C"
                    + (" or q in the window" if window else "")
                    + " to stop"
                )
            except BaseException:
                pipeline.close()
                raise
            summary = pipeline.run(max_frames=opts.max_frames, on_frame=opts.on_result)
        finally:
            if restore:
                restore()
        self._write_summary(out, plan, summary, source, capture, controller)
        for path in controller.files():
            say(f"recorded: {path}")
        say(f"tracking log: {(out / 'tracking.jsonl').resolve()}")
        return summary

    # ------------------------------------------------------------------ plumbing
    def _install_signal_handlers(self) -> Callable[[], None] | None:
        if threading.current_thread() is not threading.main_thread():
            return None
        previous = {}

        def handler(signum, _frame):
            logger.info("signal %d received; finishing up", signum)
            self.stop_event.set()

        for sig in (signal.SIGINT, signal.SIGTERM):
            previous[sig] = signal.signal(sig, handler)

        def restore() -> None:
            for sig, old in previous.items():
                signal.signal(sig, old)

        return restore

    def _write_summary(self, out, plan, summary, source, capture, controller) -> None:
        data = {
            **summary.to_dict(),
            "mode": plan.mode,
            "cameras": capture.status(),
            "sets_emitted": source.sets_emitted,
            "frames_dropped_by_skew": source.frames_dropped_by_skew,
            "recorded_files": controller.files(),
            "recordings": self.recordings,
            "output_dir": str(out),
        }
        self.summary = to_jsonable(data)
        (out / "summary.json").write_text(json.dumps(self.summary, indent=2), encoding="utf-8")
