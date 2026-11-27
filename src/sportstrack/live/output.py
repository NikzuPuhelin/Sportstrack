"""Where the annotated picture goes: display sinks, the overlay recorder and the HUD."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np

from ..calibration import CameraModel
from ..types import CameraFrame, FrameResult, PersonDetection2D
from ..viz.overlay2d import render_overlay
from .display import MjpegServer, WindowSink, compose_mosaic, draw_hud
from .record import RecordingController

logger = logging.getLogger(__name__)

FOCUS_WIDTH = (
    1280  # width of the single-camera picture (full resolution when the camera is smaller)
)


class OutputHub:
    """Composes the per-camera annotated frames into one picture and fans it out.

    Call :meth:`submit` once per tracked frame set from the pipeline thread.  The hub tiles the
    cameras (cameras that dropped out show a "no signal" panel), draws the status bar, then hands
    the picture to the recorder, the browser stream and the desktop window - whichever exist.
    """

    def __init__(
        self,
        camera_ids: Sequence[str],
        *,
        tile_width: int = 640,
        window: WindowSink | None = None,
        server: MjpegServer | None = None,
        controller: RecordingController | None = None,
        sinks: Sequence[Callable[[np.ndarray], None]] = (),
        focus_sinks: Sequence[Callable[[np.ndarray], None]] = (),
    ):
        self.camera_ids = list(camera_ids)
        self.tile_width = tile_width
        self.window, self.server, self.controller = window, server, controller
        self.sinks = list(sinks)  # extra consumers of the finished picture (e.g. the GUI)
        # ... and of the one camera a viewer picked, at full resolution (IDs readable)
        self.focus_sinks = list(focus_sinks)
        self.focus: str | None = None
        self._fps: float | None = None
        self._last_wall: float | None = None
        self.summary_text = ""
        self.frames = 0

    @property
    def recording(self) -> bool:
        return bool(self.controller and self.controller.recording)

    @property
    def fps(self) -> float:
        return self._fps or 0.0

    def set_focus(self, camera: str | None) -> str | None:
        """Also publish ``camera`` at full resolution to the focus sinks (``None`` = stop)."""
        if camera is not None and camera not in self.camera_ids:
            raise ValueError(f"no camera {camera!r} (have {', '.join(self.camera_ids)})")
        self.focus = camera
        return camera

    def submit(
        self,
        tiles: Mapping[str, np.ndarray | None],
        timestamp: float,
        info: Sequence[str] = (),
        focus_tile: np.ndarray | None = None,
    ) -> None:
        now = time.perf_counter()
        if self._last_wall is not None and now > self._last_wall:
            inst = 1.0 / (now - self._last_wall)
            self._fps = inst if self._fps is None else 0.9 * self._fps + 0.1 * inst
        self._last_wall = now
        self.frames += 1

        online = sum(tiles.get(cid) is not None for cid in self.camera_ids)
        lines = [
            f"t={timestamp:7.2f}s",
            f"{self.fps:4.1f} fps",
            f"cams {online}/{len(self.camera_ids)}",
            *info,
        ]
        self.summary_text = "  ".join(lines)
        mosaic = compose_mosaic(
            {cid: tiles.get(cid) for cid in self.camera_ids}, tile_width=self.tile_width
        )
        draw_hud(mosaic, lines, self.recording)
        if self.controller is not None and self.controller.overlay is not None:
            self.controller.overlay.write(mosaic, timestamp)
        if self.server is not None:
            self.server.publish(mosaic)
        for sink in self.sinks:
            try:
                sink(mosaic)
            except Exception:  # a broken viewer must never stop the tracking
                logger.exception("frame sink failed")
        if self.window is not None:
            self.window.show(mosaic)
        if focus_tile is not None:
            for sink in self.focus_sinks:
                try:
                    sink(focus_tile)
                except Exception:
                    logger.exception("focus sink failed")

    def status(self) -> dict[str, Any]:
        return {
            "recording": self.recording,
            "record_available": bool(self.controller and self.controller.available),
            "summary": self.summary_text,
            "frames": self.frames,
            "fps": round(self.fps, 2),
        }

    def close(self) -> None:
        if self.controller is not None:
            self.controller.close()
        if self.window is not None:
            self.window.close()
        if self.server is not None:
            self.server.stop()


class LiveOverlay:
    """Plugs into :class:`~sportstrack.pipeline.TrackingPipeline` as its ``overlay``: draws the
    3D tracking (reprojected into each camera) over the live frames and submits it to the hub."""

    def __init__(self, cameras: Mapping[str, CameraModel], hub: OutputHub):
        self.cameras, self.hub = dict(cameras), hub

    def write(
        self,
        frames: Mapping[str, CameraFrame],
        result: FrameResult,
        people_by_cam: Mapping[str, Sequence[PersonDetection2D]],
    ) -> None:
        tiles: dict[str, np.ndarray | None] = dict.fromkeys(self.hub.camera_ids)
        for cid, frame in frames.items():
            tiles[cid] = render_overlay(
                frame.image, self.cameras[cid], result.players, result.equipment,
                people_by_cam.get(cid, ()), result.timestamp, out_width=self.hub.tile_width,
            )  # fmt: skip
        info = [f"players {len(result.players)}", f"objects {len(result.equipment)}"]
        if result.events:
            info.append("EVENT " + ",".join(e.type.value for e in result.events))
        focus = self.hub.focus
        focus_tile = None
        if focus in frames:  # the camera a viewer picked, big enough to read every ID tag
            focus_tile = render_overlay(
                frames[focus].image, self.cameras[focus], result.players, result.equipment,
                people_by_cam.get(focus, ()), result.timestamp, out_width=FOCUS_WIDTH,
            )  # fmt: skip
        self.hub.submit(tiles, result.timestamp, info, focus_tile=focus_tile)

    def close(self) -> None:
        self.hub.close()
