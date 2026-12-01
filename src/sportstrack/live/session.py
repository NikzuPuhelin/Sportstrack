"""A live tracking session: cameras in -> tracking drawn over the live picture -> recordings and a
text log out.

::

    LiveSession(cfg, LiveOptions(rig="rig.yaml", out_dir="out/live")).run()

What a session does
-------------------
1. **Sources.**  From a rig file (devices + calibrations), explicit sources (capture devices,
   network streams, video files), or - with neither - every capture device found on the machine.
   ``demo=True`` uses virtual cameras.  There is **no limit on the number of sources**, and in 2D
   they can join and leave while the session runs: with ``follow`` a source that connects is taken
   in, one that has gone for good is let go of, and :meth:`LiveSession.add_source` /
   :meth:`LiveSession.remove_source` do it by hand.  Only sources that are connected are shown.
2. **Mode.**  All cameras calibrated -> *3D* tracking (Global IDs, metres, velocities, joint
   angles, player-equipment events).  Otherwise -> *2D* tracking per camera (pixels, per-camera
   track IDs), each camera at its own pace.
3. **Live picture.**  The tracking is drawn over the camera frames and tiled into one picture
   shown in a desktop window and / or served as an MJPEG stream for a browser.
4. **Recording.**  The annotated picture (and optionally the raw camera streams) can be recorded,
   from the start or toggled while running; a camera that connects mid-recording is recorded from
   then on.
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
from collections.abc import Callable, Sequence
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
from ..system import stop_signals
from .capture import CameraStream, CaptureSettings, CvGrabber, FrameGrabber, LiveCapture
from .devices import assign_camera_ids, is_file_source, list_capture_devices, parse_source
from .display import DisplayUnavailable, MjpegServer, WindowSink
from .output import LiveOverlay, OutputHub
from .pipeline2d import Live2DPipeline
from .record import MemoryBudget, OverlayRecorder, RawRecorder, RecordingController
from .rig import load_live_rig
from .source import LiveFrameSource
from .sourcelogs import SourceLogs
from .sources import CAMERA, SourceInfo, mask_target

logger = logging.getLogger(__name__)


class LiveStartError(RuntimeError):
    """The session cannot start (no cameras, bad rig, missing models...); the message says why."""


@dataclass
class LiveOptions:
    out_dir: str | Path = "out/live"
    timestamped: bool = True  # put each session in its own ``<out_dir>/<YYYYmmdd_HHMMSS>/``
    rig: str | Path | None = None
    devices: list[str] = field(default_factory=list)
    # Sources chosen by id (the GUI does this): {camera id: capture device / stream URL / file}.
    sources: dict[str, str] = field(default_factory=dict)
    # Take in sources that connect while the session runs and let go of ones that are gone for
    # good.  None = yes when no source was chosen ("everything that is connected"), else no.
    follow: bool | None = None
    # What is connected right now (usable sources only); defaults to the V4L2 capture devices.
    discover: Callable[[], Sequence[SourceInfo]] | None = None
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
    follow: bool = False  # take in sources that connect later (2D sessions)
    declined: frozenset[str] = frozenset()  # connected at the start but not chosen: never added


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
        self.devices: dict[str, str] = {}  # camera id -> what it is (credentials hidden)
        self.recordings: list[dict[str, Any]] = []  # markers of recorded takes (also in the log)
        self.summary: dict[str, Any] | None = None
        self.pipeline: Any = None  # the TrackingPipeline / Live2DPipeline of the run
        self._src_lock = threading.RLock()  # cameras join / leave from several threads
        self._ever: dict[str, dict[str, Any]] = {}  # every camera that took part (for the log)
        self._declined: set[str] = set()  # ids a follower must not (re-)add
        self._gone_since: dict[str, float] = {}
        self._log: JsonlExporter | None = None
        self._source_logs: SourceLogs | None = None  # one tracking file per source
        self._rig = False
        self._budget: MemoryBudget | None = None
        self._epoch = 0.0
        self._follow = False
        self._supervisor: threading.Thread | None = None
        self._pose_group: Any = None  # one model for every camera (see detection.shared)
        self._equipment_group: Any = None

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
    def _every_frame(self, spec: Any) -> bool:
        """Whether this source is read frame by frame (a file in a 2D session, see ``files_every_frame``)."""
        return bool(self.cfg.live.files_every_frame and not self._rig and is_file_source(spec))

    def _settings_for(self, model: CameraModel | None, spec: Any = None) -> CaptureSettings:
        live = self.cfg.live
        width, height = (
            model.image_size if model is not None else (live.capture_width, live.capture_height)
        )
        every_frame = spec is not None and self._every_frame(spec)
        return CaptureSettings(
            width=width, height=height, fps=live.capture_fps, fourcc=live.fourcc,
            buffer_frames=live.buffer_frames, reconnect_delay_s=live.reconnect_delay_s,
            loop_files=not every_frame,  # a file standing in for a camera should behave like a live source
            realtime_files=not every_frame, lossless=every_frame,
        )  # fmt: skip

    def _inference_workers(self) -> int:
        """How many pictures are predicted at the same time: ``live.inference_workers`` (0 = automatic);
        a calibrated 3D rig works on one frame set at a time, its cameras on ``runtime.workers``
        threads."""
        if self._rig:
            return max(1, self.cfg.runtime.workers)
        n = self.cfg.live.inference_workers
        if n <= 0:
            from ..detection.device import resolve_device
            from ..detection.runtime import auto_workers

            n = auto_workers(resolve_device(self.cfg.pose.device))
        return n

    def _real_detectors(self, ids: list[str]) -> tuple[dict, dict]:
        """The trackers of ``ids``: views of one pose model and one equipment model shared by every
        camera (memory and start-up time do not grow with the number of cameras); a setup that
        cannot be shared gets one model per camera instead."""
        try:
            from ..detection import (
                EquipmentGroup,
                EquipmentView,
                GroupUnsupportedError,
                PoseGroup,
                PoseView,
                YoloEquipmentDetector,
                YoloPoseTracker,
            )

            cfg = self.cfg
            workers = self._inference_workers()
            if workers > 1 and self._pose_group is None:
                from ..detection.runtime import set_intra_op_threads

                set_intra_op_threads(
                    workers
                )  # the cores are shared between the pictures predicted at once
            try:
                if self._pose_group is None:
                    self._pose_group = PoseGroup(
                        cfg.pose, replicas=workers, precision=cfg.runtime.precision
                    )
                pose: dict[str, Any] = {c: PoseView(self._pose_group, c) for c in ids}
            except GroupUnsupportedError as exc:
                logger.warning("%s: using one pose model per camera", exc)
                pose = {c: YoloPoseTracker(cfg.pose, c) for c in ids}
            equip: dict[str, Any]
            if not self.opts.equipment:
                equip = {c: NullEquipmentDetector() for c in ids}
            else:
                try:
                    if self._equipment_group is None:
                        self._equipment_group = EquipmentGroup(
                            cfg.equipment, replicas=workers, precision=cfg.runtime.precision
                        )
                    equip = {c: EquipmentView(self._equipment_group, c) for c in ids}
                except GroupUnsupportedError as exc:
                    logger.warning("%s: using one equipment model per camera", exc)
                    equip = {c: YoloEquipmentDetector(cfg.equipment, c) for c in ids}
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
        labels: dict[str, str] | None = None
        follow = False
        declined: set[str] = set()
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
        elif o.sources:
            sources = {cid: parse_source(target) for cid, target in o.sources.items()}
            labels = {cid: mask_target(target) for cid, target in o.sources.items()}
            follow = bool(o.follow)
            if follow:  # what was connected but not chosen stays out; whatever comes later joins
                declined = {s.id for s in self._discover() if s.id not in o.sources}
        elif o.devices:
            sources = assign_camera_ids(o.devices)
            follow = bool(o.follow)
        else:
            found = [s for s in self._discover() if s.connected and s.usable]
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
            sources = {s.id: s.spec for s in found}
            labels = {s.id: mask_target(s.target) for s in found}
            follow = True if o.follow is None else bool(o.follow)  # "everything that is connected"
        if o.mode == "3d" and models is None:
            raise LiveStartError("mode 3d needs a rig file with a calibration for every camera")

        ids = list(sources)
        self._rig = bool(models)  # (a calibrated rig works on one frame set at a time)
        settings = {c: self._settings_for(models[c] if models else None, sources[c]) for c in ids}
        pose, equip = self._real_detectors(ids)
        return _Plan(
            mode="3d" if models else "2d",
            camera_ids=ids,
            grabbers={c: (lambda c=c: CvGrabber(sources[c], settings[c])) for c in ids},
            settings=settings,
            latencies=latencies,
            pose=pose,
            equipment=equip,
            devices=labels or {c: mask_target(sources[c].label) for c in ids},
            cameras=models,
            follow=follow and not models,
            declined=frozenset(declined),
        )

    def _discover(self) -> list[SourceInfo]:
        """The sources that are connected right now (see ``LiveOptions.discover``)."""
        if self.opts.discover is not None:
            return list(self.opts.discover())
        return [
            SourceInfo(d.camera_id, d.name or d.path, CAMERA, d.path)
            for d in list_capture_devices()
            if d.can_capture
        ]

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
        """Wait for the cameras to deliver their first frame.  Once ``need`` of them do, the rest
        get ``startup_grace_s`` more; whoever is late simply joins the picture when it arrives."""
        live = self.cfg.live
        deadline = time.monotonic() + live.startup_timeout_s
        total = len(capture.streams)
        enough_since: float | None = None

        def online() -> list[str]:
            return [c for c, s in capture.streams.items() if s.latest() is not None]

        while time.monotonic() < deadline and not self.stop_event.is_set():
            got = online()
            if len(got) == total:
                return
            if len(got) >= need:
                enough_since = enough_since or time.monotonic()
                if time.monotonic() - enough_since >= live.startup_grace_s:
                    break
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
            f"only {len(got)} of {total} cameras delivered frames within {live.startup_timeout_s:.0f}s "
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
        self._follow = plan.follow
        self._declined = set(plan.declined)
        out = self.out_dir = self._make_out_dir()
        (out / "config.yaml").write_text(dump_config(cfg), encoding="utf-8")
        say = opts.announce
        say(
            f"mode: {plan.mode.upper()}  cameras: "
            + ", ".join(f"{c} <- {plan.devices[c]}" for c in plan.camera_ids)
            + ("  (taking in sources that connect later)" if plan.follow else "")
        )
        say(f"session folder: {out.resolve()}")

        epoch = self._epoch = time.monotonic()
        streams = {
            cid: CameraStream(
                cid, plan.grabbers[cid], plan.settings[cid], latency_s=plan.latencies.get(cid, 0.0)
            )
            for cid in plan.camera_ids
        }
        capture = self.capture = LiveCapture(streams, allow_empty=plan.mode == "2d")

        def delivering(cid: str) -> bool:
            stream = capture.streams.get(cid)
            return stream is not None and self._delivering(stream)

        # recording: overlay video is always available (toggle at runtime); raw only if asked for
        overlay_rec = OverlayRecorder(out, live.target_fps, live.overlay_codec)
        self._budget = MemoryBudget(live.raw_buffer_mb << 20)
        controller = self.controller = RecordingController(
            overlay_rec,
            origin=epoch,
            fps_of=lambda cid: s.fps if (s := capture.streams.get(cid)) is not None else 0.0,
        )
        for cid in plan.camera_ids:
            self._attach_raw(cid, streams[cid])

        set_recording = self.set_recording
        self.devices = dict(plan.devices)
        self._ever = {cid: {"device": plan.devices[cid]} for cid in plan.camera_ids}
        hub = self.hub = OutputHub(
            plan.camera_ids,
            tile_width=live.mosaic_tile_width,
            max_width=live.mosaic_max_width,
            controller=controller,
            sinks=opts.frame_sinks,
            focus_sinks=opts.focus_sinks,
            visibility=lambda: [cid for cid in capture.streams if delivering(cid)],
        )
        window, server = self._make_display(
            lambda: {**hub.status(), "cameras": self.camera_status(), "mode": plan.mode},
            set_recording,
        )
        hub.window, hub.server = window, server
        if self.url:
            say(f"watch live in a browser: {self.url}")

        source = LiveFrameSource(
            capture, target_fps=live.target_fps, max_skew_s=live.max_skew_s,
            stale_after_s=live.stale_after_s, min_cameras=1, stop=self.stop_event,
            max_duration_s=opts.duration_s, epoch=epoch,
            aligned=plan.mode == "3d",  # 2D cameras are independent: each at its own pace
        )  # fmt: skip

        meta = build_metadata(cfg, plan.camera_ids, live.target_fps)
        meta["live"] = {
            "mode": plan.mode,
            "devices": plan.devices,
            "following_sources": plan.follow,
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
        log = self._log = JsonlExporter(
            out / "tracking.jsonl", meta, mode=plan.mode, cameras=cam_info
        )
        log.set_cameras(self._ever)

        def on_segment(path: Path, start_s: float, fps: float) -> None:
            marker = {"kind": "overlay", "file": path.name, "start_s": start_s, "fps": fps}
            self.recordings.append(marker)
            log.write_marker(marker)

        overlay_rec.on_segment = on_segment
        exporters: list[Exporter] = [log]
        if live.source_logs and plan.mode == "2d":
            # every source - those it started with and those that join later - gets a tracking file
            self._source_logs = SourceLogs(
                out, cfg, live.target_fps, device_of=lambda cid: self.devices.get(cid, "")
            )
            exporters.append(self._source_logs)
        if opts.csv and plan.mode == "3d":
            exporters.append(CsvExporter(out))
        exporter = MultiExporter(exporters)

        if plan.mode == "3d":
            from ..detection import ColorHistogramEncoder
            from ..pipeline import TrackingPipeline
            from ..viz import make_viewer

            assert plan.cameras is not None
            pipeline: Any = TrackingPipeline(
                cfg, plan.cameras, source, plan.pose, plan.equipment, exporter,
                encoder=ColorHistogramEncoder() if plan.encode else None,
                viewer=make_viewer(cfg.export, out, plan.cameras),
                overlay=LiveOverlay(plan.cameras, hub),
            )  # fmt: skip
        else:
            pipeline = Live2DPipeline(
                cfg, source, plan.pose, plan.equipment, exporter, hub,
                workers=self._inference_workers() if self._pose_group is not None else 1,
            )  # fmt: skip
        self.pipeline = pipeline

        restore = self._install_signal_handlers() if opts.install_signal_handlers else None
        try:
            try:
                capture.start()
                self._await_cameras(capture, need=2 if plan.mode == "3d" else 1)
                if plan.mode == "3d" and plan.cameras:
                    self._verify_sizes(capture, plan.cameras)
                if live.record_overlay or live.record_raw:
                    set_recording(True)
                if plan.follow:
                    self._supervisor = threading.Thread(
                        target=self._follow_loop, name="follow-sources", daemon=True
                    )
                    self._supervisor.start()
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
            self.stop_event.set()  # (also ends the thread that follows the sources)
            if self._supervisor is not None:
                self._supervisor.join(timeout=5)
            if restore:
                restore()
        self._write_summary(out, plan, summary, source, capture, controller)
        for path in controller.files():
            say(f"recorded: {path}")
        say(f"tracking log: {(out / 'tracking.jsonl').resolve()}")
        if self._source_logs is not None and self._source_logs.paths:
            n = sum(len(v) for v in self._source_logs.paths.values())
            say(f"tracking files: {n} (one per source) in {out.resolve()}")
        return summary

    # ------------------------------------------------------------------ sources joining and leaving
    def _delivering(self, stream: CameraStream) -> bool:
        snap = stream.latest()
        if stream.lossless:  # a file being tracked: there as long as it has frames to come
            return snap is not None and not stream.finished
        return snap is not None and time.monotonic() - snap.timestamp <= self.cfg.live.stale_after_s

    def camera_status(self) -> dict[str, dict[str, Any]]:
        """The cameras that are connected (delivering pictures) right now - and only those: one
        that has not delivered for a moment is not listed until it does again."""
        capture = self.capture
        if capture is None:
            return {}
        out: dict[str, dict[str, Any]] = {}
        for cid, stream in capture.streams.items():
            if self._delivering(stream):
                out[cid] = {
                    "status": stream.status,
                    "fps": round(stream.fps, 2),
                    "frames": stream.frames_captured,
                    "size": list(stream.size),
                    "reconnects": stream.reconnects,
                    "error": stream.last_error,
                    "device": self.devices.get(cid, ""),
                }
        return out

    @property
    def follow(self) -> bool:
        """Whether the session takes in sources that connect while it runs."""
        return self._follow

    def latest_frame(self, camera_id: str):
        """The newest picture of a camera of this session (a preview needs no second connection to
        the camera), or ``None``."""
        stream = self.capture.streams.get(camera_id) if self.capture is not None else None
        snap = stream.latest() if stream is not None else None
        return snap.image if snap is not None else None

    def source_ids(self) -> list[str]:
        """Every camera the session has (connected or not)."""
        return list(self.capture.streams) if self.capture is not None else []

    def available_sources(self) -> list[SourceInfo]:
        """Sources that are connected but not part of this session (and could be added)."""
        if self.capture is None or self.mode != "2d" or self.opts.demo:
            return []
        members = set(self.capture.streams)
        return [s for s in self._discover() if s.connected and s.usable and s.id not in members]

    def _can_change_sources(self) -> None:
        if self.capture is None or self.pipeline is None or self.hub is None:
            raise RuntimeError("the session is not running")
        if self.opts.demo:
            raise ValueError("the demo has a fixed set of cameras")
        if self.mode != "2d":
            raise ValueError("the cameras of a calibrated rig cannot be changed while it runs")

    def add_source(self, camera_id: str, target: str, label: str | None = None) -> None:
        """Take a source in while the session runs: a capture device, a stream URL or a video
        file.  Raises ``ValueError`` (id taken, 3D rig, demo) or ``RuntimeError`` (not running).
        The camera appears in the picture as soon as it delivers its first frame."""
        self._can_change_sources()
        spec = parse_source(target)
        with self._src_lock:
            assert self.capture is not None
            if camera_id in self.capture.streams:
                raise ValueError(f"{camera_id!r} is already part of the session")
            self._declined.discard(camera_id)
            self._join(camera_id, spec, label or mask_target(spec.label))

    def remove_source(self, camera_id: str) -> bool:
        """Let a source go (its recording is finished and kept).  A session that follows the
        sources will not take it back on its own.  ``False`` if it is not part of the session."""
        self._can_change_sources()
        with self._src_lock:
            assert self.capture is not None
            if camera_id not in self.capture.streams:
                return False
            self._declined.add(camera_id)
            self._leave(camera_id, "removed")
            return True

    def _join(self, cid: str, spec: Any, label: str) -> None:  # caller holds the lock
        capture, hub, pipeline = self.capture, self.hub, self.pipeline
        assert capture is not None and hub is not None and pipeline is not None
        pose, equipment = self._real_detectors([cid])  # one more camera's trackers
        pipeline.add_camera(cid, pose[cid], equipment[cid])
        settings = self._settings_for(None, spec)
        stream = CameraStream(cid, lambda: CvGrabber(spec, settings), settings)
        self._attach_raw(cid, stream)
        hub.add_camera(cid)
        if self._source_logs is not None:
            self._source_logs.begin(cid)
        self.devices[cid] = label
        self._ever[cid] = {"device": label}
        capture.add(stream)  # last: pictures flow only when everything is ready for them
        self._camera_event("added", cid, label)
        self.opts.announce(f"source connected: {cid} <- {label}")
        logger.info("source added: %s <- %s", cid, label)

    def _leave(self, cid: str, why: str) -> None:  # caller holds the lock
        capture, hub, pipeline, controller = self.capture, self.hub, self.pipeline, self.controller
        assert capture is not None and hub is not None and pipeline is not None
        capture.remove(cid, timeout=1.0)
        if controller is not None:
            controller.remove_raw(cid)
        pipeline.forget(cid)
        if self._source_logs is not None:
            self._source_logs.finish(cid)  # its tracking file is complete
        hub.remove_camera(cid)
        label = self.devices.pop(cid, "")
        self._gone_since.pop(cid, None)
        self._camera_event(why, cid, label)
        self.opts.announce(f"source {why}: {cid}")
        logger.info("source %s: %s", why, cid)

    def _attach_raw(self, cid: str, stream: CameraStream) -> None:
        """Record this camera's raw stream when raw recording is enabled."""
        live, controller = self.cfg.live, self.controller
        if not live.record_raw or controller is None or stream.lossless:
            return  # (a file read frame by frame is already a recording of itself)
        assert self.out_dir is not None
        rec = RawRecorder(cid, self.out_dir, live.capture_fps, live.raw_codec, budget=self._budget)
        stream.add_listener(rec.on_frame)
        controller.add_raw(cid, rec)

    def _camera_event(self, event: str, cid: str, label: str) -> None:
        log = self._log
        if log is None:
            return
        log.write_event(
            "camera",
            {"event": event, "id": cid, "device": label, "start_s": time.monotonic() - self._epoch},
        )
        log.set_cameras(self._ever)

    def _follow_loop(self) -> None:
        """Take in sources that connect; let go of ones that are gone for good."""
        poll = max(0.05, self.cfg.live.source_poll_s)
        while not self.stop_event.wait(poll):
            try:
                self._follow_once()
            except Exception:
                logger.exception("following the sources failed")

    def _follow_once(self) -> None:
        live = self.cfg.live
        wanted = {s.id: s for s in self._discover() if s.connected and s.usable}
        with self._src_lock:
            capture = self.capture
            if capture is None:
                return
            members = capture.streams
            for cid, info in wanted.items():
                if cid in members or cid in self._declined:
                    continue
                try:
                    self._join(cid, info.spec, mask_target(info.target))
                except Exception:
                    logger.exception("could not take in %s", cid)
                    self._declined.add(cid)  # do not retry every second
            now = time.monotonic()
            for cid, stream in members.items():
                if cid in wanted or self._delivering(stream):
                    self._gone_since.pop(cid, None)
                    continue
                since = self._gone_since.setdefault(cid, now)
                if now - since >= live.retire_after_s:
                    self._leave(cid, "gone")
                    self._declined.discard(cid)  # may come back, and then it is welcome

    # ------------------------------------------------------------------ plumbing
    def _install_signal_handlers(self) -> Callable[[], None] | None:
        if threading.current_thread() is not threading.main_thread():
            return None
        previous = {}

        def handler(signum, _frame):
            logger.info("signal %d received; finishing up", signum)
            self.stop_event.set()

        for sig in stop_signals():
            previous[sig] = signal.signal(sig, handler)

        def restore() -> None:
            for sig, old in previous.items():
                signal.signal(sig, old)

        return restore

    def _write_summary(self, out, plan, summary, source, capture, controller) -> None:
        data = {
            **summary.to_dict(),
            "mode": plan.mode,
            "cameras": {
                **{cid: {"status": "left", **info} for cid, info in self._ever.items()},
                **{
                    cid: {**st, "device": self.devices.get(cid, "")}
                    for cid, st in capture.status().items()
                },
            },
            "sets_emitted": source.sets_emitted,
            "frames_dropped_by_skew": source.frames_dropped_by_skew,
            "tracking_files": {
                cid: [path.name for path in paths]
                for cid, paths in (self._source_logs.paths if self._source_logs else {}).items()
            },
            "recorded_files": controller.files(),
            "recordings": self.recordings,
            "output_dir": str(out),
        }
        if self._source_logs is not None:
            for cid, info in data["cameras"].items():
                name = self._source_logs.file_of(cid)
                if name:
                    info["tracking_file"] = name
        self.summary = to_jsonable(data)
        (out / "summary.json").write_text(json.dumps(self.summary, indent=2), encoding="utf-8")
