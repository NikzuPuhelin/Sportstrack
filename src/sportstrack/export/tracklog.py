"""Tracking log: a crash-safe, human-readable text file of everything the tracker measured.

The log is **JSON Lines** (``tracking.jsonl``): one JSON object per line, so it can be tailed while
a live session runs, survives a crash or ``kill -9`` (every completed line is valid on its own),
and is read back later with :class:`TrackingLog` - or with ``jq``, ``pandas.read_json(lines=True)``
or a text editor.

Line 1 is the **header**: it records the *tracking parameters* of the session - the full pipeline
configuration, every camera (and its calibration, if any), units, keypoint / joint names and the
start time.  Every following line is one frame::

    {"type": "header", "format": "sportstrack-tracking-log", "log_version": 1, "mode": "3d", ...}
    {"type": "frame",   "frame_index": 0, "timestamp_s": 0.0, "players": [...], "equipment": [...], "events": [...]}
    {"type": "frame2d", "frame_index": 0, "timestamp_s": 0.0, "cameras": {"video0": {"people": [...], ...}}}
    {"type": "recording", "kind": "overlay", "file": "overlay_001.mp4", "start_s": 0.8, "fps": 30.0}
    {"type": "end", "frames": 1234, "duration_s": 41.1, "events": 7, "closed_cleanly": true}

``mode`` is ``"3d"`` for calibrated multi-camera tracking (positions in metres, Global IDs) or
``"2d"`` for uncalibrated / single-camera tracking (pixel coordinates, per-camera track IDs).  The
final ``end`` record exists only if the session was shut down normally.
"""

from __future__ import annotations

import contextlib
import json
import logging
import math
import os
import threading
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

import numpy as np

from ..kinematics.metrics import compute_joint_angles_2d
from ..skeleton import NUM_KEYPOINTS
from ..types import (
    Ball2D,
    CameraObservations2D,
    Equipment3D,
    EquipmentDetection2D,
    EventType,
    FrameResult,
    FrameResult2D,
    InteractionEvent,
    PersonDetection2D,
    Player3D,
)
from .schema import SCHEMA_VERSION, frame_to_dict, to_jsonable

logger = logging.getLogger(__name__)

LOG_FORMAT = "sportstrack-tracking-log"
LOG_VERSION = 1


class LogFormatError(ValueError):
    """The file is not a sportstrack tracking log (or its header is unreadable)."""


# ----------------------------------------------------------------------------- serialisation


def frame2d_to_dict(r: FrameResult2D) -> dict[str, Any]:
    cams: dict[str, Any] = {}
    for cid, obs in r.cameras.items():
        cams[cid] = {
            "people": [
                {
                    "local_track_id": p.local_track_id,
                    "score": p.score,
                    "bbox_xyxy": p.bbox_xyxy,
                    "keypoints_xy": p.keypoints[:, :2],
                    "keypoint_confidence": p.keypoints[:, 2],
                    "joint_angles_deg_2d": compute_joint_angles_2d(p.keypoints),
                }
                for p in obs.people
            ],
            **(
                {
                    "equipment": [
                        {
                            "label": e.label,
                            "score": e.score,
                            "bbox_xyxy": e.bbox_xyxy,
                            "center_xy": e.center,
                        }
                        for e in obs.equipment
                    ]
                }
                if obs.equipment_checked  # (no key: the detector was not run on this picture)
                else {}
            ),
            **(
                {
                    "ball_tracks": [
                        {
                            "track_id": b.track_id,
                            "primary": b.primary,
                            "observed": b.observed,
                            "score": b.score,
                            "center_xy": b.center,
                            "bbox_xyxy": b.bbox_xyxy,
                            "velocity_px_s": b.velocity,
                            "hits": b.hits,
                        }
                        for b in obs.ball_tracks
                    ]
                }
                if obs.ball_tracks
                else {}
            ),
        }
    head: dict[str, Any] = {"frame_index": r.frame_index, "timestamp_s": r.timestamp}
    if r.set_index is not None:
        head["set_index"] = r.set_index
    return to_jsonable({**head, "cameras": cams}, ndigits=3)


def _arr(x: Any, shape: tuple[int, ...], fill: float = math.nan) -> np.ndarray:
    """JSON list (``null`` for missing) -> float array of ``shape``."""
    if x is None:
        return np.full(shape, fill)
    a = np.array(
        [fill if v is None else v for v in np.asarray(x, dtype=object).ravel().tolist()],
        dtype=float,
    )
    return a.reshape(shape)


def frame_from_dict(d: Mapping[str, Any]) -> FrameResult:
    """Inverse of :func:`~sportstrack.export.schema.frame_to_dict` (for logs written with
    ``extended=True``; older / plain JSON frames load too, minus velocity vectors)."""
    players = []
    for p in d.get("players", []):
        vel = p.get("keypoint_velocity_mps")
        players.append(
            Player3D(
                global_id=int(p["global_id"]),
                keypoints=_arr(p["keypoints_xyz"], (NUM_KEYPOINTS, 3)),
                confidence=_arr(p.get("keypoint_confidence"), (NUM_KEYPOINTS,), 0.0),
                n_views=_arr(p.get("n_views"), (NUM_KEYPOINTS,), 0.0).astype(int),
                reproj_error_px=_arr(p.get("reprojection_error_px"), (NUM_KEYPOINTS,)),
                source_tracks={str(k): int(v) for k, v in (p.get("source_tracks") or {}).items()},
                joint_angles_deg={k: _f(v) for k, v in (p.get("joint_angles_deg") or {}).items()},
                joint_angular_velocity_dps={
                    k: _f(v) for k, v in (p.get("joint_angular_velocity_dps") or {}).items()
                },
                keypoint_velocity_mps=None if vel is None else _arr(vel, (NUM_KEYPOINTS, 3)),
                predicted=bool(p.get("predicted", False)),
                team=None if p.get("team") is None else int(p["team"]),
                root_filtered=None
                if p.get("root_filtered_xyz") is None
                else _arr(p["root_filtered_xyz"], (3,)),
                root_velocity_mps=None
                if p.get("root_velocity_mps") is None
                else _arr(p["root_velocity_mps"], (3,)),
            )
        )
    equipment = [
        Equipment3D(
            track_id=int(e["track_id"]),
            label=e["label"],
            position=_arr(e["xyz"], (3,)),
            velocity=_arr(e["velocity_mps"], (3,)),
            observed=bool(e["observed"]),
            score=_f(e.get("score"), 0.0),
            held_by=None if e.get("held_by") is None else int(e["held_by"]),
        )
        for e in d.get("equipment", [])
    ]
    events = [
        InteractionEvent(
            type=EventType(ev["type"]),
            frame_index=int(ev["frame_index"]),
            timestamp=float(ev["timestamp_s"]),
            player_id=int(ev["player_id"]),
            equipment_id=int(ev["equipment_id"]),
            keypoint=ev["keypoint"],
            distance_m=_f(ev["distance_m"]),
            equipment_speed_mps=_f(ev["equipment_speed_mps"]),
        )
        for ev in d.get("events", [])
    ]
    return FrameResult(int(d["frame_index"]), float(d["timestamp_s"]), players, equipment, events)


def _f(v: Any, default: float = math.nan) -> float:
    return default if v is None else float(v)


def frame2d_from_dict(d: Mapping[str, Any]) -> FrameResult2D:
    cams: dict[str, CameraObservations2D] = {}
    for cid, obs in d.get("cameras", {}).items():
        people = []
        for p in obs.get("people", []):
            xy = _arr(p["keypoints_xy"], (NUM_KEYPOINTS, 2))
            conf = _arr(p["keypoint_confidence"], (NUM_KEYPOINTS,), 0.0)
            people.append(
                PersonDetection2D(
                    camera_id=cid,
                    local_track_id=int(p["local_track_id"]),
                    bbox_xyxy=_arr(p["bbox_xyxy"], (4,)),
                    score=_f(p["score"], 0.0),
                    keypoints=np.column_stack([xy, conf]),
                )
            )
        equipment = [
            EquipmentDetection2D(cid, e["label"], _arr(e["bbox_xyxy"], (4,)), _f(e["score"], 0.0))
            for e in obs.get("equipment", [])
        ]
        balls = [
            Ball2D(
                track_id=int(b["track_id"]),
                center=_arr(b["center_xy"], (2,)),
                bbox_xyxy=_arr(b["bbox_xyxy"], (4,)),
                score=_f(b.get("score"), 0.0),
                observed=bool(b.get("observed", True)),
                velocity=_arr(b.get("velocity_px_s"), (2,), 0.0),
                hits=int(b.get("hits", 0)),
                primary=bool(b.get("primary", False)),
            )
            for b in obs.get("ball_tracks", [])
        ]
        cams[cid] = CameraObservations2D(people, equipment, balls, "equipment" in obs)
    return FrameResult2D(
        int(d["frame_index"]),
        float(d["timestamp_s"]),
        cams,
        None if d.get("set_index") is None else int(d["set_index"]),
    )


# ----------------------------------------------------------------------------- writer


class JsonlExporter:
    """Streams frames into a ``.jsonl`` tracking log.  Implements the pipeline's ``Exporter``."""

    def __init__(
        self,
        path: str | Path,
        metadata: Mapping[str, Any],
        *,
        mode: str = "3d",
        cameras: Mapping[str, Any] | None = None,
        flush_every: int = 1,
    ):
        if mode not in ("3d", "2d"):
            raise ValueError("mode must be '3d' or '2d'")
        self.path = Path(path)
        self.mode = mode
        self._flush_every = max(1, flush_every)
        self._fh = open(self.path, "w", encoding="utf-8")  # noqa: SIM115 - streamed, closed in close()
        self._frames = 0
        self._events = 0
        self._last_t = 0.0
        self._first_t: float | None = None
        self._cameras: dict[str, Any] | None = None  # every camera that ever took part
        self._write_lock = threading.Lock()
        header = {
            "type": "header",
            "format": LOG_FORMAT,
            "log_version": LOG_VERSION,
            "schema_version": SCHEMA_VERSION,
            "mode": mode,
            "metadata": to_jsonable(dict(metadata)),
            "cameras": to_jsonable(dict(cameras or {})),
        }
        self._emit(header)
        self._fh.flush()

    def _emit(self, record: dict[str, Any]) -> None:
        line = json.dumps(record, allow_nan=False, separators=(",", ":")) + "\n"
        with self._write_lock:  # frames, recording markers and camera events come from threads
            self._fh.write(line)

    def write(self, result: FrameResult | FrameResult2D) -> None:
        if self._fh.closed:
            return
        if isinstance(result, FrameResult2D):
            record = {"type": "frame2d", **frame2d_to_dict(result)}
        else:
            record = {"type": "frame", **frame_to_dict(result, extended=True)}
            self._events += len(result.events)
        self._emit(record)
        self._frames += 1
        if self._first_t is None:
            self._first_t = result.timestamp
        self._last_t = result.timestamp
        if self._frames % self._flush_every == 0:
            self._fh.flush()

    def set_cameras(self, cameras: Mapping[str, Any]) -> None:
        """Every camera that took part in the session (the end record lists them, so a reader
        learns about cameras that connected after the header was written)."""
        self._cameras = to_jsonable(dict(cameras))

    def write_event(self, kind: str, payload: Mapping[str, Any]) -> None:
        """Append a ``{"type": kind, ...}`` record (a camera joined or left, ...)."""
        if self._fh.closed:
            return
        self._emit({"type": kind, **to_jsonable(dict(payload))})
        self._fh.flush()

    def write_marker(self, marker: Mapping[str, Any]) -> None:
        """Append a ``{"type": "recording", ...}`` record (where a recording sits on the timeline)."""
        if self._fh.closed:
            return
        self._emit({"type": "recording", **to_jsonable(dict(marker))})
        self._fh.flush()

    def close(self) -> None:
        if self._fh.closed:
            return
        first = self._first_t or 0.0
        self._emit(
            {
                "type": "end",
                "frames": self._frames,
                "duration_s": round(self._last_t - first, 6),
                "events": self._events,
                "closed_cleanly": True,
                **({"cameras": self._cameras} if self._cameras is not None else {}),
            }
        )
        self._fh.flush()
        with contextlib.suppress(OSError):  # not all filesystems support it; already flushed
            os.fsync(self._fh.fileno())
        self._fh.close()


# ----------------------------------------------------------------------------- reader


class TrackingLog:
    """Read a ``tracking.jsonl`` written by :class:`JsonlExporter` (also while it is being written)."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        try:
            with open(self.path, encoding="utf-8") as fh:
                first = fh.readline()
        except OSError as e:
            raise LogFormatError(f"cannot read {self.path}: {e}") from e
        try:
            header = json.loads(first)
        except json.JSONDecodeError as e:
            raise LogFormatError(f"{self.path}: first line is not JSON ({e.msg})") from e
        if not isinstance(header, dict) or header.get("format") != LOG_FORMAT:
            raise LogFormatError(f"{self.path}: not a {LOG_FORMAT} file")
        if int(header.get("log_version", 0)) > LOG_VERSION:
            raise LogFormatError(
                f"{self.path}: log_version {header['log_version']} is newer than this reader "
                f"({LOG_VERSION}); upgrade sportstrack"
            )
        self.header: dict[str, Any] = header
        self.corrupt_lines = 0

    # ------------------------------------------------------------------ header conveniences
    @property
    def mode(self) -> str:
        return str(self.header.get("mode", "3d"))

    @property
    def metadata(self) -> dict[str, Any]:
        return self.header.get("metadata", {})

    @property
    def config(self) -> dict[str, Any]:
        """The full pipeline configuration (the tracking parameters) used for the session."""
        return self.metadata.get("config", {})

    @property
    def camera_ids(self) -> list[str]:
        """Every camera of the session: those of the header, then the ones that joined later."""
        ids = list(self.metadata.get("cameras", self.header.get("cameras", {})))
        ids += [c for c in self.cameras if c not in ids]
        return ids

    @property
    def cameras(self) -> dict[str, Any]:
        """``{camera_id: info}`` - the header's cameras plus any that joined while it ran (known
        from the end record of a session that closed cleanly)."""
        merged = dict(self.header.get("cameras", {}))
        end = self.end_record()
        for cid, info in ((end or {}).get("cameras") or {}).items():
            merged.setdefault(cid, info)
        return merged

    def camera_events(self) -> list[dict[str, Any]]:
        """Cameras joining and leaving, in order: ``{"event": "added" | "removed", "id", ...}``."""
        return [r for r in self.records() if r.get("type") == "camera"]

    # ------------------------------------------------------------------ iteration
    def records(self) -> Iterator[dict[str, Any]]:
        """Every record after the header, in file order.  Unparseable lines (a truncated final
        line after a crash) are skipped and counted in :attr:`corrupt_lines`."""
        self.corrupt_lines = 0
        with open(self.path, encoding="utf-8") as fh:
            fh.readline()  # header
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    self.corrupt_lines += 1
                    logger.warning("%s: skipping unreadable line", self.path.name)
                    continue
                if isinstance(rec, dict):
                    yield rec

    def recordings(self) -> list[dict[str, Any]]:
        """Recording markers: ``{"kind", "file", "start_s", "fps"}`` per recorded take."""
        return [r for r in self.records() if r.get("type") == "recording"]

    def raw_frames(self) -> Iterator[dict[str, Any]]:
        for rec in self.records():
            if rec.get("type") in ("frame", "frame2d"):
                yield rec

    def frames(self) -> Iterator[FrameResult]:
        """3D frames as :class:`FrameResult` objects (``mode == "3d"``)."""
        if self.mode != "3d":
            raise LogFormatError(f"{self.path.name} is a {self.mode} log; use frames2d()")
        for rec in self.records():
            if rec.get("type") == "frame":
                yield frame_from_dict(rec)

    def frames2d(self) -> Iterator[FrameResult2D]:
        """2D frames as :class:`FrameResult2D` objects (``mode == "2d"``)."""
        if self.mode != "2d":
            raise LogFormatError(f"{self.path.name} is a {self.mode} log; use frames()")
        for rec in self.records():
            if rec.get("type") == "frame2d":
                yield frame2d_from_dict(rec)

    def end_record(self) -> dict[str, Any] | None:
        """The closing ``end`` record, or ``None`` if the session did not shut down cleanly."""
        chunk, limit = 4096, 32 << 20
        try:
            with open(self.path, "rb") as fh:
                fh.seek(0, os.SEEK_END)
                size = fh.tell()
                while True:
                    fh.seek(max(0, size - chunk))
                    tail = fh.read().decode("utf-8", errors="replace").strip()
                    # the last line is whole once a line break precedes it (or the file starts)
                    if "\n" in tail or size <= chunk or chunk >= limit:
                        break
                    chunk *= 4
        except OSError:
            return None
        for line in reversed(tail.splitlines()):
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            return rec if isinstance(rec, dict) and rec.get("type") == "end" else None
        return None

    def summary(self) -> dict[str, Any]:
        """One pass over the file: counts and ranges, for ``sportstrack log info``."""
        n = 0
        first_t = last_t = None
        players: set[int] = set()
        tracks: set[int] = set()
        events: dict[str, int] = {}
        per_cam: dict[str, int] = {}
        for rec in self.raw_frames():
            n += 1
            t = rec.get("timestamp_s")
            first_t = t if first_t is None else first_t
            last_t = t
            for p in rec.get("players", []):
                players.add(int(p["global_id"]))
            for e in rec.get("equipment", []):
                tracks.add(int(e["track_id"]))
            for ev in rec.get("events", []):
                events[ev["type"]] = events.get(ev["type"], 0) + 1
            for cid, obs in rec.get("cameras", {}).items():
                per_cam[cid] = per_cam.get(cid, 0) + len(obs.get("people", []))
        end = self.end_record()
        out: dict[str, Any] = {
            "mode": self.mode,
            "frames": n,
            "first_timestamp_s": first_t,
            "last_timestamp_s": last_t,
            "duration_s": None if first_t is None else round(last_t - first_t, 3),
            "cameras": self.camera_ids,
            "closed_cleanly": end is not None,
            "corrupt_lines": self.corrupt_lines,
        }
        if self.mode == "3d":
            out.update(
                unique_player_ids=sorted(players),
                unique_equipment_tracks=sorted(tracks),
                events=events,
            )
        else:
            out["people_detections_per_camera"] = per_cam
        return out

    def to_csv(self, out_dir: str | Path) -> list[Path]:
        """Convert the log to CSV tables (see :mod:`sportstrack.export.csv_export` for 3D logs)."""
        import csv

        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        if self.mode == "3d":
            from .csv_export import CsvExporter

            exporter = CsvExporter(out)
            try:
                for frame in self.frames():
                    exporter.write(frame)
            finally:
                exporter.close()
            return [out / f"{n}.csv" for n in ("players", "joint_angles", "equipment", "events")]

        from ..skeleton import COCO_KEYPOINTS

        people_path, equip_path = out / "people2d.csv", out / "equipment2d.csv"
        with (
            open(people_path, "w", newline="", encoding="utf-8") as pf,
            open(equip_path, "w", newline="", encoding="utf-8") as ef,
        ):
            pw, ew = csv.writer(pf), csv.writer(ef)
            pw.writerow(
                [
                    "frame_index",
                    "timestamp_s",
                    "camera",
                    "local_track_id",
                    "keypoint",
                    "x_px",
                    "y_px",
                    "confidence",
                ]
            )
            ew.writerow(
                ["frame_index", "timestamp_s", "camera", "label", "score", "x1", "y1", "x2", "y2"]
            )
            for rec in self.raw_frames():
                fi, ts = rec["frame_index"], rec["timestamp_s"]
                for cid, obs in rec.get("cameras", {}).items():
                    for p in obs.get("people", []):
                        for k, name in enumerate(COCO_KEYPOINTS):
                            c = p["keypoint_confidence"][k]
                            if not c:
                                continue  # keypoint not detected
                            x, y = p["keypoints_xy"][k]
                            pw.writerow([fi, ts, cid, p["local_track_id"], name, x, y, c])
                    for e in obs.get("equipment", []):
                        ew.writerow([fi, ts, cid, e["label"], e["score"], *e["bbox_xyxy"]])
        return [people_path, equip_path]
