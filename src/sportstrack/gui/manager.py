"""Runs a live tracking session on behalf of the GUI and reports on it.

The GUI process owns at most one :class:`~sportstrack.live.LiveSession` at a time.  The session
runs on a background thread; the manager feeds the finished picture into a
:class:`~sportstrack.live.FramePublisher` (the browser's live view) and keeps a small, always
up-to-date snapshot of what is happening - players, objects, recent events, camera health - for
the status endpoint.
"""

from __future__ import annotations

import contextlib
import logging
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any

from ..live import (
    FramePublisher,
    LiveOptions,
    LiveSession,
    LiveStartError,
    SourceRegistry,
    mask_target,
)
from ..types import FrameResult, FrameResult2D
from ..viz.palette import team_rgb, to_hex
from .library import hex_color
from .prefs import PrefsStore, StartDefaults, validate_start

logger = logging.getLogger(__name__)

ACTIVE = ("starting", "live", "stopping")


class SessionConflictError(RuntimeError):
    """A session is already running."""


class SessionManager:
    def __init__(
        self,
        prefs: PrefsStore,
        publisher: FramePublisher,
        *,
        focus_publisher: FramePublisher | None = None,
        session_cls: type[LiveSession] = LiveSession,
        sources: SourceRegistry | None = None,
    ):
        self.prefs, self.publisher, self._session_cls = prefs, publisher, session_cls
        self.sources = sources  # what is connected: the cameras, streams and files to choose from
        self.focus_publisher = focus_publisher or FramePublisher(quality=88)
        self._lock = threading.RLock()
        self._thread: threading.Thread | None = None
        self._session: LiveSession | None = None
        # counted over the manager's whole life (not reset per session): a backend that keeps itself running
        # tells "somebody stopped it" from "it ended" by them
        self.starts = 0
        self.stop_requests = 0
        self._reset()
        self.state = "idle"

    # ------------------------------------------------------------------ state
    def _reset(self) -> None:
        self.error: str | None = None
        self.last_session_id: str | None = None
        self._started = 0.0
        self._frames = 0
        self._elapsed = 0.0
        self._players: list[dict[str, Any]] = []
        self._objects: list[dict[str, Any]] = []
        self._people: dict[str, int] = {}
        self._events: deque[dict[str, Any]] = deque(maxlen=40)
        self._messages: deque[str] = deque(maxlen=60)
        self._summary: dict[str, Any] | None = None
        self.focus: str | None = None  # the camera shown at full size, if any

    @property
    def active(self) -> bool:
        return self.state in ACTIVE

    @property
    def current_session_id(self) -> str | None:
        """Folder name of the session being recorded right now (``None`` when idle)."""
        s = self._session
        if self.active and s is not None and s.out_dir is not None:
            return s.out_dir.name
        return None

    # ------------------------------------------------------------------ callbacks (session thread)
    def _on_picture(self, mosaic) -> None:
        self.publisher.publish(mosaic)
        if self.state == "starting":
            with self._lock:
                if self.state == "starting":
                    self.state = "live"

    def _on_focus_picture(self, image) -> None:
        self.focus_publisher.publish(image)

    def _on_result(self, result: FrameResult | FrameResult2D) -> None:
        with self._lock:
            self._frames += 1
            self._elapsed = float(result.timestamp)
            if isinstance(result, FrameResult):
                self._players = [_player_status(p) for p in result.players]
                self._objects = [
                    {
                        "id": e.track_id,
                        "label": e.label,
                        "speed_mps": _num(e.speed_mps),
                        "observed": bool(e.observed),
                        "x": _num(e.position[0]),
                        "y": _num(e.position[1]),
                        "z": _num(e.position[2]),
                        "held_by": e.held_by,
                    }
                    for e in result.equipment
                ]
                for ev in result.events:
                    self._events.appendleft(
                        {
                            "t": round(ev.timestamp, 2),
                            "type": ev.type.value,
                            "player": ev.player_id,
                            "object": ev.equipment_id,
                            "keypoint": ev.keypoint,
                        }
                    )
            else:
                self._people = {cid: len(o.people) for cid, o in result.cameras.items()}
                self._objects = [
                    {"id": i, "label": e.label, "speed_mps": None, "observed": True}
                    for o in result.cameras.values()
                    for i, e in enumerate(o.equipment, 1)
                ][:12]

    def _announce(self, message: str) -> None:
        with self._lock:
            self._messages.append(message)

    # ------------------------------------------------------------------ control
    def start(self, request: dict[str, Any]) -> dict[str, Any]:
        """Start a session.  Raises ``ValueError`` (bad request), :class:`SessionConflictError`."""
        start = validate_start(
            {**vars(StartDefaults()), **self.prefs.snapshot()["start"], **request}
        )
        cfg = self.prefs.build_config()  # saved tracking parameters
        cfg.live.display = "none"
        cfg.live.record_overlay = start.record_overlay
        cfg.live.record_raw = start.record_raw
        out_dir = self.prefs.sessions_dir
        if start.source == "rig" and not Path(start.rig).expanduser().is_file():
            raise ValueError(f"rig file not found: {start.rig}")
        chosen: dict[str, str] = {}
        discover = None
        follow: bool | None = None
        if start.source in ("sources", "auto"):
            if self.sources is None:
                raise ValueError("this server has no source registry")
            registry = self.sources
            discover = registry.connected  # what is connected, whenever the session asks
            follow = True if start.source == "auto" else start.follow
            if start.source == "sources":
                for sid in start.sources:
                    info = registry.get(sid)  # only what is connected right now can be tracked
                    if info is not None and info.usable:
                        chosen[info.id] = info.target
                if not chosen:
                    raise ValueError("none of the chosen sources is connected any more")
        opts = LiveOptions(
            out_dir=out_dir,
            rig=Path(start.rig).expanduser() if start.source == "rig" else None,
            devices=start.devices if start.source == "devices" else [],
            sources=chosen,
            follow=follow,
            discover=discover,
            demo=start.source == "demo",
            demo_cameras=start.demo_cameras,
            demo_players=start.demo_players,
            demo_scene=start.demo_scene,
            mode=start.mode,
            equipment=start.equipment,
            install_signal_handlers=False,
            announce=self._announce,
            frame_sinks=[self._on_picture],
            focus_sinks=[self._on_focus_picture],
            on_result=self._on_result,
        )
        with self._lock:
            if self.active:
                raise SessionConflictError("a session is already running")
            self._reset()
            self.state = "starting"
            self._started = time.monotonic()
            self.publisher.reset()
            self.focus_publisher.reset()
            self._session = self._session_cls(cfg, opts)
            self._thread = threading.Thread(target=self._run, name="gui-session", daemon=True)
            self.starts += 1
            self._thread.start()
        return self.status()

    def _run(self) -> None:
        session = self._session
        assert session is not None
        try:
            summary = session.run()
            with self._lock:
                self._summary = dict(session.summary or {}) or summary.to_dict()
        except LiveStartError as exc:
            self._fail(str(exc))
        except Exception as exc:  # unexpected: show it, keep the GUI alive
            logger.exception("session crashed")
            self._fail(f"{type(exc).__name__}: {exc}")
        finally:
            with self._lock:
                if session.out_dir is not None:
                    self.last_session_id = session.out_dir.name
                self._players, self._objects, self._people = [], [], {}  # the picture is gone,
                self._events.clear()  # and so is what it showed
                self.state = "error" if self.error else "idle"
            self.publisher.reset()
            self.focus_publisher.reset()
            self.focus = None

    def _fail(self, message: str) -> None:
        with self._lock:
            self.error = message

    def stop(self, timeout: float = 20.0) -> dict[str, Any]:
        with self._lock:
            session, thread = self._session, self._thread
            if not self.active or session is None:
                return self.status()
            self.state = "stopping"
            self.stop_requests += 1
        session.stop()
        if thread is not None:
            thread.join(timeout)
        return self.status()

    def set_recording(self, on: bool | None) -> dict[str, Any]:
        session = self._session
        if not self.active or session is None or session.controller is None:
            raise SessionConflictError("no session is running")
        session.set_recording(on)
        return self.status()

    def set_focus(self, camera: str | None) -> dict[str, Any]:
        """Show ``camera`` at full size (IDs readable); ``None`` goes back to the mosaic.
        Raises :class:`SessionConflictError` (nothing running) or ``ValueError`` (no such camera)."""
        session = self._session
        if not self.active or session is None or session.hub is None:
            raise SessionConflictError("no session is running")
        session.set_focus(camera)
        with self._lock:
            self.focus = camera
        if camera is None:
            self.focus_publisher.reset()
        return self.status()

    def source_ids(self) -> list[str]:
        """Every source of the running session (empty when idle)."""
        s = self._session
        return s.source_ids() if self.active and s is not None else []

    def source_frame(self, camera_id: str):
        """The newest picture of a camera of the running session (``None`` if it has none)."""
        s = self._session
        return s.latest_frame(camera_id) if self.active and s is not None else None

    def change_sources(self, add: list[str], remove: list[str]) -> dict[str, Any]:
        """Take connected sources into the running session and let others go.  Raises
        :class:`SessionConflictError` (nothing running) or ``ValueError`` (not connected ...)."""
        session = self._session
        if not self.active or session is None:
            raise SessionConflictError("no session is running")
        if self.sources is None and add:
            raise ValueError("this server has no source registry")
        try:
            for cid in remove:
                session.remove_source(cid)
            for sid in add:
                info = self.sources.get(sid) if self.sources is not None else None
                if info is None or not info.usable:
                    raise ValueError(f"{sid!r} is not connected")
                session.add_source(info.id, info.target, mask_target(info.target))
        except RuntimeError as exc:  # the session is not (yet) in a state to change
            raise SessionConflictError(str(exc)) from exc
        return self.status()

    def dismiss_error(self) -> None:
        with self._lock:
            if self.state == "error":
                self.error, self.state = None, "idle"

    def shutdown(self) -> None:
        self.stop(timeout=30.0)

    # ------------------------------------------------------------------ report
    def status(self) -> dict[str, Any]:
        s = self._session
        with self._lock:
            state = self.state
            out: dict[str, Any] = {
                "state": state,
                "error": self.error,
                "mode": None,
                "id": None,
                "last_session_id": self.last_session_id,
                "elapsed_s": 0.0,
                "frames": self._frames,
                "fps": 0.0,
                "recording": False,
                "record_available": False,
                "focus": None,
                "follow": False,
                "can_change_sources": False,
                "available": [],
                "cameras": {},
                "players": list(self._players),
                "people": dict(self._people),
                "objects": list(self._objects),
                "events": list(self._events),
                "messages": list(self._messages)[-8:],
                "files": [],
            }
        if s is not None and state in ACTIVE:  # nothing of a finished session lingers in the status
            out["mode"] = s.mode
            out["id"] = s.out_dir.name if s.out_dir is not None else None
            out["cameras"] = s.camera_status()  # only the cameras that are connected
            out["available"] = [
                {"id": a.id, "name": a.name, "kind": a.kind, "detail": a.detail}
                for a in s.available_sources()
            ]
            out["follow"] = bool(s.follow)
            out["can_change_sources"] = bool(s.mode == "2d" and not s.opts.demo)
            if s.hub is not None:
                hub = s.hub.status()
                out["fps"] = hub["fps"]
                out["recording"] = hub["recording"]
                out["record_available"] = hub["record_available"]
            if s.controller is not None:
                out["files"] = [Path(f).name for f in s.controller.files()]
            out["elapsed_s"] = round(self._elapsed, 2)
            if self.focus is not None and self.focus not in out["cameras"]:
                with contextlib.suppress(Exception):  # the camera is gone: show everybody again
                    s.set_focus(None)
                self.focus = None
                self.focus_publisher.reset()
            out["focus"] = self.focus
        return out


def _num(v: float) -> float | None:
    return None if v != v or v in (float("inf"), float("-inf")) else round(float(v), 3)


def _player_status(p) -> dict[str, Any]:
    """One tracked player as the browser needs it: identity, colours, where, how fast."""
    root, vel = p.root, p.root_velocity_mps
    return {
        "id": p.global_id,
        "color": hex_color(p.global_id),
        "team": p.team,
        "team_color": to_hex(team_rgb(p.team, p.global_id)),
        "predicted": bool(p.predicted),
        "speed_mps": _num(p.root_speed_mps),
        "views": int(p.n_views.max()) if len(p.n_views) else 0,
        "x": None if root is None else _num(root[0]),
        "y": None if root is None else _num(root[1]),
        "vx": None if vel is None else _num(vel[0]),
        "vy": None if vel is None else _num(vel[1]),
    }
