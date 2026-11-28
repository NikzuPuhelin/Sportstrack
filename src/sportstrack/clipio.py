"""Plain-text and CSV files for a clip-tracking run, and a reader for the text file.

``tracking.txt`` is meant to be read by people *and* parsed by programs: a commented header that
lists every parameter the run used (video, detectors, trackers, thresholds, software versions),
then one table per kind of data::

    # [video]
    # fps = 29.97
    ...
    [players]
    frame time_s id x1 y1 x2 y2 score foot_x foot_y keypoints
    0 0.000 1 112.4 50.1 301.7 470.3 0.94 207.0 470.3 15

``read_clip_text`` returns the header sections and the tables as plain Python values, so the data
can be used later without this package's tracker.
"""

from __future__ import annotations

import csv
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from .skeleton import COCO_KEYPOINTS
from .types import Ball2D, EquipmentDetection2D, PersonDetection2D

CLIP_TEXT_FORMAT = "sportstrack-clip-text"
CLIP_TEXT_VERSION = 1

PLAYER_COLUMNS = [
    "frame",
    "time_s",
    "id",
    "x1",
    "y1",
    "x2",
    "y2",
    "score",
    "foot_x",
    "foot_y",
    "keypoints",
]  # keypoints = how many of the 17 were confident
BALL_COLUMNS = [
    "frame",
    "time_s",
    "track_id",
    "primary",
    "state",
    "cx",
    "cy",
    "x1",
    "y1",
    "x2",
    "y2",
    "score",
    "vx_px_s",
    "vy_px_s",
    "hits",
]
CANDIDATE_COLUMNS = ["frame", "time_s", "cx", "cy", "x1", "y1", "x2", "y2", "score", "label"]

COLUMN_HELP = {
    "players": "one row per tracked person per frame. id = the tracker's persistent ID within this "
    "clip. (x1, y1, x2, y2) = box in pixels; (foot_x, foot_y) = bottom centre of the box; "
    "keypoints = number of confident body keypoints (the keypoints themselves are in players.csv "
    "and tracking.jsonl)",
    "ball": "the ball tracker's output. primary = 1 for the most convincing ball of that frame; "
    "state = detected (a detector sighting supports this position) or predicted (the motion model "
    "bridging a gap); (cx, cy) = centre in pixels; v* = velocity in pixels per second",
    "ball_candidates": "every raw ball detection above the detector's threshold, before any "
    "tracking or filtering (most are false positives on broadcast footage)",
}


# ----------------------------------------------------------------------------- rows


def player_rows(frame: int, t: float, people: Sequence[PersonDetection2D]) -> list[dict[str, Any]]:
    rows = []
    for p in sorted(people, key=lambda d: (d.local_track_id, d.bbox_xyxy[0])):
        x1, y1, x2, y2 = (float(v) for v in p.bbox_xyxy)
        rows.append(
            {
                "frame": frame,
                "time_s": round(t, 4),
                "id": int(p.local_track_id),
                "x1": round(x1, 1),
                "y1": round(y1, 1),
                "x2": round(x2, 1),
                "y2": round(y2, 1),
                "score": round(float(p.score), 3),
                "foot_x": round((x1 + x2) / 2, 1),
                "foot_y": round(y2, 1),
                "keypoints": int((p.keypoints[:, 2] > 0).sum()),
                "_kp": np.asarray(p.keypoints, dtype=float),
            }
        )
    return rows


def ball_rows(frame: int, t: float, balls: Sequence[Ball2D]) -> list[dict[str, Any]]:
    rows = []
    for b in sorted(balls, key=lambda d: (not d.primary, d.track_id)):
        x1, y1, x2, y2 = (float(v) for v in b.bbox_xyxy)
        rows.append(
            {
                "frame": frame,
                "time_s": round(t, 4),
                "track_id": int(b.track_id),
                "primary": int(b.primary),
                "state": "detected" if b.observed else "predicted",
                "cx": round(float(b.center[0]), 1),
                "cy": round(float(b.center[1]), 1),
                "x1": round(x1, 1),
                "y1": round(y1, 1),
                "x2": round(x2, 1),
                "y2": round(y2, 1),
                "score": round(float(b.score), 3),
                "vx_px_s": round(float(b.velocity[0]), 1),
                "vy_px_s": round(float(b.velocity[1]), 1),
                "hits": int(b.hits),
            }
        )
    return rows


def candidate_rows(
    frame: int, t: float, equipment: Sequence[EquipmentDetection2D]
) -> list[dict[str, Any]]:
    rows = []
    for e in sorted(equipment, key=lambda d: -d.score):
        x1, y1, x2, y2 = (float(v) for v in e.bbox_xyxy)
        c = e.center
        rows.append(
            {
                "frame": frame,
                "time_s": round(t, 4),
                "cx": round(float(c[0]), 1),
                "cy": round(float(c[1]), 1),
                "x1": round(x1, 1),
                "y1": round(y1, 1),
                "x2": round(x2, 1),
                "y2": round(y2, 1),
                "score": round(float(e.score), 3),
                "label": e.label.replace(" ", "_"),
            }
        )
    return rows


# ----------------------------------------------------------------------------- text file


def _fmt(v: Any) -> str:
    if v is None:
        return "null"
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, float):
        return f"{v:.10g}"
    if isinstance(v, (list, tuple)):
        return ", ".join(_fmt(x) for x in v)
    if isinstance(v, Mapping):
        return json.dumps(v, sort_keys=True)
    return str(v)


def _cell(v: Any) -> str:
    return _fmt(v) if not isinstance(v, str) else (v or "-")


def write_clip_text(
    path: str | Path,
    header: Mapping[str, Mapping[str, Any]],
    tables: Mapping[str, tuple[Sequence[str], Sequence[Mapping[str, Any]]]],
) -> None:
    """``header[section][key] = value`` and ``tables[name] = (columns, rows)`` -> one text file."""
    lines = [
        f"# sportstrack clip tracking  |  format: {CLIP_TEXT_FORMAT} {CLIP_TEXT_VERSION}",
        "# Everything needed to interpret and re-use this file is below. Lines starting with '#' are",
        "# parameters and notes; tables start at a [name] line followed by a line of column names;",
        "# values are separated by single spaces. Read it back with sportstrack.clipio.read_clip_text.",
        "#",
    ]
    for section, items in header.items():
        lines.append(f"# [{section}]")
        for k, v in items.items():
            lines.append(f"# {k} = {_fmt(v)}")
        lines.append("#")
    for name in tables:
        if name in COLUMN_HELP:
            lines.append(f"# [{name}] {COLUMN_HELP[name]}")
    lines.append("#")
    for name, (cols, rows) in tables.items():
        lines.append(f"[{name}]")
        lines.append(" ".join(cols))
        for r in rows:
            lines.append(" ".join(_cell(r[c]) for c in cols))
        lines.append("")
    Path(path).write_text("\n".join(lines), encoding="utf-8")


def _parse_value(text: str) -> Any:
    t = text.strip()
    if t in ("null", "None"):
        return None
    if t in ("true", "false"):
        return t == "true"
    try:
        return int(t)
    except ValueError:
        pass
    try:
        return float(t)
    except ValueError:
        return t


def read_clip_text(path: str | Path) -> dict[str, Any]:
    """Read a ``tracking.txt``: ``{"header": {section: {key: value}}, "tables": {name: [row dicts]}}``."""
    header: dict[str, dict[str, Any]] = {}
    tables: dict[str, list[dict[str, Any]]] = {}
    section: str | None = None
    table: str | None = None
    cols: list[str] | None = None
    first = True
    for raw in Path(path).read_text(encoding="utf-8").splitlines():
        line = raw.rstrip()
        if first:
            first = False
            if CLIP_TEXT_FORMAT not in line:
                raise ValueError(f"{path}: not a {CLIP_TEXT_FORMAT} file")
            continue
        if line.startswith("#"):
            body = line[1:].strip()
            if body.startswith("[") and "]" in body:
                end = body.index("]")
                if not body[end + 1 :].strip():  # "# [section]"; "# [table] text" is a note
                    section = body[1:end]
                    header.setdefault(section, {})
                continue
            if section is not None and " = " in body:
                k, v = body.split(" = ", 1)
                header[section][k.strip()] = _parse_value(v) if ", " not in v else v.strip()
            continue
        if not line:
            table, cols = None, None
            continue
        if line.startswith("[") and line.endswith("]"):
            table, cols = line[1:-1], None
            tables[table] = []
            continue
        if table is None:
            continue
        if cols is None:
            cols = line.split()
            continue
        values = line.split()
        tables[table].append({c: _parse_value(v) for c, v in zip(cols, values, strict=False)})
    return {"header": header, "tables": tables}


# ----------------------------------------------------------------------------- CSV


def write_players_csv(path: str | Path, rows: Sequence[Mapping[str, Any]]) -> None:
    kp_cols = [f"{n}_{s}" for n in COCO_KEYPOINTS for s in ("x", "y", "conf")]
    cols = [*PLAYER_COLUMNS[:-1], "keypoints_confident", *kp_cols]
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(cols)
        for r in rows:
            kp = r["_kp"]
            flat = [
                (round(float(kp[i, j]), 1) if j < 2 else round(float(kp[i, j]), 3))
                for i in range(len(kp))
                for j in range(3)
            ]
            w.writerow([r[c] for c in PLAYER_COLUMNS] + flat)


def write_table_csv(
    path: str | Path, columns: Sequence[str], rows: Sequence[Mapping[str, Any]]
) -> None:
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(columns)
        for r in rows:
            w.writerow([r[c] for c in columns])
