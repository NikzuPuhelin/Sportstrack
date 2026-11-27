"""Output schema shared by the JSON and CSV exporters.

JSON document layout (``tracking.json``)::

    {
      "schema_version": "0.2.0",
      "metadata": { units, keypoint_names, joint_angle_names, fps, cameras, config, ... },
      "frames": [
        { "frame_index": 0, "timestamp_s": 0.0,
          "players":   [ {global_id, root_xyz, keypoints_xyz[17][3], keypoint_confidence[17],
                          n_views[17], joint_angles_deg{}, joint_angular_velocity_dps{},
                          keypoint_speed_mps[17], root_speed_mps, source_tracks{},
                          predicted, team} ],
          "equipment": [ {track_id, label, xyz, velocity_mps, speed_mps, observed, held_by} ],
          "events":    [ {type, ...} ] } ],
      "events": [ ...all events, in order... ]
    }

Positions are metres in the calibration world frame, velocities m/s, angles degrees.
``null`` means "not available" (e.g. keypoint not reconstructed, no velocity on the first frame).
Bump ``SCHEMA_VERSION`` on any breaking change.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from datetime import datetime, timezone
from enum import Enum
from typing import Any

import numpy as np

from ..config import Config
from ..skeleton import COCO_KEYPOINTS, JOINT_ANGLES
from ..types import FrameResult, InteractionEvent

SCHEMA_VERSION = "0.2.0"  # 0.2: + predicted, team, held_by, filtered root / velocity

UNITS = {
    "position": "m",
    "velocity": "m/s",
    "angle": "deg",
    "angular_velocity": "deg/s",
    "time": "s",
}


def to_jsonable(x: Any, ndigits: int = 5) -> Any:
    """Recursively convert numpy / enum values to JSON types; NaN and inf become ``None``."""
    if isinstance(x, np.ndarray):
        return to_jsonable(x.tolist(), ndigits)
    if isinstance(x, (float, np.floating)):
        v = float(x)
        return round(v, ndigits) if math.isfinite(v) else None
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.bool_):
        return bool(x)
    if isinstance(x, Enum):
        return x.value
    if isinstance(x, Mapping):
        return {str(k): to_jsonable(v, ndigits) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [to_jsonable(v, ndigits) for v in x]
    return x


def event_to_dict(e: InteractionEvent) -> dict[str, Any]:
    return to_jsonable(
        {
            "type": e.type,
            "frame_index": e.frame_index,
            "timestamp_s": e.timestamp,
            "player_id": e.player_id,
            "equipment_id": e.equipment_id,
            "keypoint": e.keypoint,
            "distance_m": e.distance_m,
            "equipment_speed_mps": e.equipment_speed_mps,
        }
    )


def frame_to_dict(r: FrameResult, *, extended: bool = False) -> dict[str, Any]:
    """JSON-ready frame record.

    ``extended`` adds what is needed to rebuild a :class:`FrameResult` losslessly from a log
    (per-keypoint velocity vectors, reprojection errors, equipment scores).
    """
    players = [
        {
            "global_id": p.global_id,
            "root_xyz": p.root,
            "keypoints_xyz": p.keypoints,
            "keypoint_confidence": p.confidence,
            "n_views": p.n_views,
            "joint_angles_deg": p.joint_angles_deg,
            "joint_angular_velocity_dps": p.joint_angular_velocity_dps,
            "keypoint_speed_mps": p.keypoint_speed_mps(),
            "root_speed_mps": p.root_speed_mps,
            "source_tracks": p.source_tracks,
            # ``predicted``: nobody saw this player this frame, the position is the motion model's
            "predicted": p.predicted,
            "team": p.team,
            **(
                {
                    "keypoint_velocity_mps": p.keypoint_velocity_mps,
                    "reprojection_error_px": p.reproj_error_px,
                    "root_filtered_xyz": p.root_filtered,
                    "root_velocity_mps": p.root_velocity_mps,
                }
                if extended
                else {}
            ),
        }
        for p in r.players
    ]
    equipment = [
        {
            "track_id": e.track_id,
            "label": e.label,
            "xyz": e.position,
            "velocity_mps": e.velocity,
            "speed_mps": e.speed_mps,
            "observed": e.observed,
            "held_by": e.held_by,  # player it is assumed to travel with while unobserved
            **({"score": e.score} if extended else {}),
        }
        for e in r.equipment
    ]
    return to_jsonable(
        {
            "frame_index": r.frame_index,
            "timestamp_s": r.timestamp,
            "players": players,
            "equipment": equipment,
            "events": [event_to_dict(e) for e in r.events],
        }
    )


def build_metadata(cfg: Config, camera_ids: list[str], fps: float) -> dict[str, Any]:
    return {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "fps": fps,
        "cameras": camera_ids,
        "units": UNITS,
        "keypoint_names": list(COCO_KEYPOINTS),
        "joint_angle_names": list(JOINT_ANGLES),
        "world_frame": "metric frame defined by the extrinsic calibration landmarks",
        "config": to_jsonable(cfg.to_dict()),
    }
