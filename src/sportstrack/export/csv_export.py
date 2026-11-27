"""CSV exporter: tidy long-format tables, one row per (frame, entity, item).

players.csv       frame_index, timestamp_s, global_id, keypoint, x, y, z, confidence, n_views, speed_mps
joint_angles.csv  frame_index, timestamp_s, global_id, joint, angle_deg, angular_velocity_dps
equipment.csv     frame_index, timestamp_s, track_id, label, x, y, z, vx, vy, vz, speed_mps, observed
events.csv        frame_index, timestamp_s, type, player_id, equipment_id, keypoint, distance_m, equipment_speed_mps

Empty cells mean "not available".
"""

from __future__ import annotations

import csv
import math
from pathlib import Path

from ..skeleton import COCO_KEYPOINTS
from ..types import FrameResult

PLAYER_COLS = [
    "frame_index",
    "timestamp_s",
    "global_id",
    "keypoint",
    "x",
    "y",
    "z",
    "confidence",
    "n_views",
    "speed_mps",
]
ANGLE_COLS = [
    "frame_index",
    "timestamp_s",
    "global_id",
    "joint",
    "angle_deg",
    "angular_velocity_dps",
]
EQUIPMENT_COLS = [
    "frame_index",
    "timestamp_s",
    "track_id",
    "label",
    "x",
    "y",
    "z",
    "vx",
    "vy",
    "vz",
    "speed_mps",
    "observed",
]
EVENT_COLS = ["frame_index", "timestamp_s", "type", "player_id", "equipment_id", "keypoint", "distance_m", "equipment_speed_mps"]  # fmt: skip


def _f(v: float, nd: int = 5):
    v = float(v)
    return round(v, nd) if math.isfinite(v) else ""


class CsvExporter:
    def __init__(self, out_dir: str | Path):
        out = Path(out_dir)
        self._files = {}
        self._writers = {}
        for name, cols in (
            ("players", PLAYER_COLS),
            ("joint_angles", ANGLE_COLS),
            ("equipment", EQUIPMENT_COLS),
            ("events", EVENT_COLS),
        ):
            fh = open(out / f"{name}.csv", "w", newline="", encoding="utf-8")  # noqa: SIM115 - streamed, closed in close()
            w = csv.writer(fh)
            w.writerow(cols)
            self._files[name], self._writers[name] = fh, w

    def write(self, r: FrameResult) -> None:
        fi, ts = r.frame_index, _f(r.timestamp, 6)
        for p in r.players:
            speed = p.keypoint_speed_mps()
            for k, name in enumerate(COCO_KEYPOINTS):
                x, y, z = p.keypoints[k]
                if not math.isfinite(x):
                    continue  # skip unreconstructed keypoints entirely
                self._writers["players"].writerow(
                    [
                        fi,
                        ts,
                        p.global_id,
                        name,
                        _f(x),
                        _f(y),
                        _f(z),
                        _f(p.confidence[k], 3),
                        int(p.n_views[k]),
                        _f(speed[k]),
                    ]
                )
            for joint, angle in p.joint_angles_deg.items():
                if math.isfinite(angle):
                    self._writers["joint_angles"].writerow(
                        [
                            fi,
                            ts,
                            p.global_id,
                            joint,
                            _f(angle, 3),
                            _f(p.joint_angular_velocity_dps.get(joint, math.nan), 3),
                        ]
                    )
        for e in r.equipment:
            self._writers["equipment"].writerow(
                [
                    fi,
                    ts,
                    e.track_id,
                    e.label,
                    *(_f(c) for c in e.position),
                    *(_f(c) for c in e.velocity),
                    _f(e.speed_mps),
                    int(e.observed),
                ]
            )
        for ev in r.events:
            self._writers["events"].writerow(
                [
                    fi,
                    ts,
                    ev.type.value,
                    ev.player_id,
                    ev.equipment_id,
                    ev.keypoint,
                    _f(ev.distance_m),
                    _f(ev.equipment_speed_mps),
                ]
            )

    def close(self) -> None:
        for fh in self._files.values():
            if not fh.closed:
                fh.close()
