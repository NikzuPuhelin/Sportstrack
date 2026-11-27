"""Stage 5: interactive 3D viewport (Rerun).

Logs wireframes, equipment, trailing trajectories and live readouts (speed plots) on a time
line, so the recording can be scrubbed.  By default a ``session.rrd`` file is written (open it
with ``rerun session.rrd``); with ``spawn=True`` the viewer opens live instead.

Open3D is the spec's alternative: implement :class:`Viewer3D` with it if you prefer a
desktop-native viewport.  Nothing else in the pipeline needs to change.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Mapping
from pathlib import Path
from typing import Protocol

import numpy as np

from ..calibration import CameraModel
from ..config import ExportConfig
from ..skeleton import COCO_EDGES
from ..types import FrameResult
from .overlay2d import id_color


class Viewer3D(Protocol):
    def log_frame(self, result: FrameResult) -> None: ...

    def close(self) -> None: ...


class NullViewer:
    def log_frame(self, result: FrameResult) -> None:
        pass

    def close(self) -> None:
        pass


def _rgb(identifier: int) -> list[int]:
    b, g, r = id_color(identifier)
    return [r, g, b]


class RerunViewer:
    TRAIL_FRAMES = 90

    def __init__(
        self,
        out_dir: str | Path,
        cameras: Mapping[str, CameraModel],
        app_id: str = "sportstrack",
        spawn: bool = False,
    ):
        try:
            import rerun as rr
        except ImportError as e:
            raise ImportError(
                "rerun-sdk is required for the 3D viewer: pip install 'sportstrack[viz]'"
            ) from e
        self.rr = rr
        rr.init(app_id, spawn=spawn)
        self.rrd_path: Path | None = None
        if not spawn:
            self.rrd_path = Path(out_dir) / "session.rrd"
            rr.save(str(self.rrd_path))
        rr.log("world", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)
        centers = np.array([c.center for c in cameras.values()])
        rr.log(
            "world/cameras",
            rr.Points3D(centers, labels=list(cameras), radii=0.2, colors=[255, 255, 255]),
            static=True,
        )
        self._players: set[int] = set()
        self._equipment: set[int] = set()
        self._trails: dict[int, deque] = {}

    def log_frame(self, result: FrameResult) -> None:
        rr = self.rr
        rr.set_time("time", duration=result.timestamp)
        rr.set_time("frame", sequence=result.frame_index)

        live_players = {p.global_id for p in result.players}
        for gid in self._players - live_players:
            rr.log(f"world/players/{gid}", rr.Clear(recursive=True))
        self._players = live_players
        for p in result.players:
            kp, color = p.keypoints, _rgb(p.global_id)
            ok = np.isfinite(kp).all(axis=1)
            rr.log(
                f"world/players/{p.global_id}/joints", rr.Points3D(kp[ok], colors=color, radii=0.03)
            )
            bones = [[kp[a], kp[b]] for a, b in COCO_EDGES if ok[a] and ok[b]]
            rr.log(
                f"world/players/{p.global_id}/bones",
                rr.LineStrips3D(bones, colors=color, radii=0.012),
            )
            if np.isfinite(p.root_speed_mps):
                rr.log(f"plots/player_{p.global_id}/root_speed_mps", rr.Scalars(p.root_speed_mps))

        live_eq = {e.track_id for e in result.equipment}
        for tid in self._equipment - live_eq:
            rr.log(f"world/equipment/{tid}", rr.Clear(recursive=True))
            self._trails.pop(tid, None)
        self._equipment = live_eq
        for e in result.equipment:
            color = _rgb(1000 + e.track_id)
            trail = self._trails.setdefault(e.track_id, deque(maxlen=self.TRAIL_FRAMES))
            trail.append(e.position.copy())
            rr.log(
                f"world/equipment/{e.track_id}/position",
                rr.Points3D(
                    [e.position],
                    colors=color,
                    radii=0.07,
                    labels=[f"{e.label} {e.speed_mps:.1f} m/s"],
                ),
            )
            if len(trail) > 1:
                rr.log(
                    f"world/equipment/{e.track_id}/trajectory",
                    rr.LineStrips3D([np.array(trail)], colors=color, radii=0.01),
                )
            rr.log(f"plots/equipment_{e.track_id}/speed_mps", rr.Scalars(e.speed_mps))

    def close(self) -> None:
        self.rr.disconnect()


def make_viewer(
    cfg: ExportConfig, out_dir: str | Path, cameras: Mapping[str, CameraModel]
) -> Viewer3D:
    if cfg.viewer == "none":
        return NullViewer()
    if cfg.viewer == "rerun":
        return RerunViewer(out_dir, cameras, spawn=cfg.rerun_spawn)
    raise ValueError(f"unknown viewer {cfg.viewer!r}; expected 'none' or 'rerun'")
