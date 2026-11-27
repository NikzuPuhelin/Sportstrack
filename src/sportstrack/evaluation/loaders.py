"""Reading and writing the formats real evaluations use.

* **MOTChallenge text** (``gt.txt`` / tracker output): ``frame,id,x,y,w,h,conf,...`` with 1-based
  frames - the de-facto standard for image-space tracking benchmarks, so ground truth annotated with
  any common tool can be scored directly.
* **ground-truth JSON** written by the simulators: metres, one entry per frame.
* **tracking logs** (``tracking.jsonl``) written by ``sportstrack live`` / ``run``.
"""

from __future__ import annotations

import csv
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

from .mot import TrackTable


def read_mot_txt(
    path: str | Path, *, min_conf: float = 0.0, as_box: bool = True, num_frames: int | None = None
) -> list[dict[int, np.ndarray]]:
    """MOTChallenge file -> track table of ``x1, y1, x2, y2`` boxes (or ``x, y, w, h``).

    The file cannot say how long the sequence is (trailing frames without rows are invisible), so pass
    ``num_frames`` - the video's frame count - to get a table that lines up with the other one.
    """
    rows: dict[int, dict[int, np.ndarray]] = {}
    last = 0
    with open(path, newline="", encoding="utf-8") as fh:
        for rec in csv.reader(fh):
            if not rec or rec[0].startswith("#"):
                continue
            f, i = int(float(rec[0])), int(float(rec[1]))
            x, y, w, h = (float(v) for v in rec[2:6])
            conf = float(rec[6]) if len(rec) > 6 and rec[6] != "" else 1.0
            if conf < min_conf or (len(rec) > 6 and conf == 0 and min_conf > 0):
                continue
            rows.setdefault(f, {})[i] = np.array([x, y, x + w, y + h] if as_box else [x, y, w, h])
            last = max(last, f)
    return [rows.get(f, {}) for f in range(1, (num_frames if num_frames is not None else last) + 1)]


def write_mot_txt(path: str | Path, table: TrackTable, *, conf: float = 1.0) -> None:
    """Track table of boxes -> MOTChallenge text (1-based frames)."""
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        for f, frame in enumerate(table, start=1):
            for i, box in sorted(frame.items()):
                x1, y1, x2, y2 = (float(v) for v in box)
                w.writerow(
                    [
                        f,
                        i,
                        f"{x1:.2f}",
                        f"{y1:.2f}",
                        f"{x2 - x1:.2f}",
                        f"{y2 - y1:.2f}",
                        conf,
                        -1,
                        -1,
                        -1,
                    ]
                )


def save_ground_truth(
    path: str | Path,
    classes: Mapping[str, TrackTable],
    *,
    fps: float,
    meta: Mapping[str, Any] | None = None,
) -> None:
    """Ground truth in metres -> JSON ``{"fps", "classes": {name: [ {id: [x, y, z]} per frame ]}}``."""
    payload = {
        "format": "sportstrack-ground-truth",
        "fps": fps,
        "meta": dict(meta or {}),
        "classes": {
            n: [{str(i): [round(float(v), 4) for v in p] for i, p in fr.items()} for fr in table]
            for n, table in classes.items()
        },
    }
    Path(path).write_text(json.dumps(payload), encoding="utf-8")


def load_ground_truth(
    path: str | Path,
) -> tuple[dict[str, list[dict[int, np.ndarray]]], float, dict[str, Any]]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if data.get("format") != "sportstrack-ground-truth":
        raise ValueError(f"{path}: not a sportstrack ground-truth file")
    classes = {
        n: [{int(i): np.asarray(p, dtype=float) for i, p in fr.items()} for fr in table]
        for n, table in data["classes"].items()
    }
    return classes, float(data["fps"]), data.get("meta", {})


def tables_from_log(
    path: str | Path,
) -> tuple[dict[str, list[dict[int, np.ndarray]]], dict[str, list[dict[int, float]]], list[float]]:
    """A 3D tracking log -> ``({"players": table, "equipment": table}, {"players": speeds}, timestamps)``.

    Players are located by their root (hip midpoint); equipment by its filtered position.  Tracks
    that the tracker only *predicted* (no detection behind them) are included - they are output.
    """
    from ..export import TrackingLog  # local import: keeps this module importable without cv2

    log = TrackingLog(path)
    if log.mode != "3d":
        raise ValueError(f"{path} is a {log.mode} log; only 3d logs have positions in metres")
    players: list[dict[int, np.ndarray]] = []
    equipment: list[dict[int, np.ndarray]] = []
    speeds: list[dict[int, float]] = []
    times: list[float] = []
    for rec in log.raw_frames():
        times.append(float(rec["timestamp_s"]))
        pl, sp = {}, {}
        for p in rec.get("players", []):
            root = p.get("root_xyz")
            if root is None or any(v is None for v in root):
                continue
            pl[int(p["global_id"])] = np.asarray(root, dtype=float)
            if p.get("root_speed_mps") is not None:
                sp[int(p["global_id"])] = float(p["root_speed_mps"])
        players.append(pl)
        speeds.append(sp)
        equipment.append(
            {
                int(e["track_id"]): np.asarray(e["xyz"], dtype=float)
                for e in rec.get("equipment", [])
                if e.get("xyz") and None not in e["xyz"]
            }
        )
    return {"players": players, "equipment": equipment}, {"players": speeds}, times
