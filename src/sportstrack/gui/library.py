"""Past sessions: listing, analysis, frame lookup, video frames and exports.

A *session* is a folder written by ``sportstrack live`` containing ``tracking.jsonl`` plus (usually)
``summary.json``, ``config.yaml`` and recordings.  This module only ever reads inside the sessions
folder and only by session id, so a request can never reach other files.

:func:`analyze_log` turns a tracking log into what the Replay page shows - per-player distance,
speed and joint-angle statistics, down-sampled chart series, the event list and a sparse
byte-offset index that makes "give me the frame at time *t*" instant even for very large logs.
"""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import logging
import math
import re
import tempfile
import threading
import time
import zipfile
from bisect import bisect_right
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from ..export import LogFormatError, TrackingLog
from ..skeleton import JOINT_ANGLES
from ..viz.overlay2d import id_color

logger = logging.getLogger(__name__)

LOG_NAME = "tracking.jsonl"
SESSION_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,100}$")
FILE_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.+-]{0,150}$")
ANALYSIS_VERSION = 3
ANGLE_NAMES = tuple(JOINT_ANGLES)

_MIME = {
    ".jsonl": "application/x-ndjson",
    ".json": "application/json",
    ".yaml": "text/yaml",
    ".txt": "text/plain",
    ".csv": "text/csv",
    ".mp4": "video/mp4",
    ".avi": "video/x-msvideo",
    ".zip": "application/zip",
}


class SessionNotFoundError(KeyError):
    """No such session (or file) in the sessions folder."""


def hex_color(identifier: int) -> str:
    b, g, r = id_color(identifier)
    return f"#{r:02x}{g:02x}{b:02x}"


# ----------------------------------------------------------------------------- numerics


def _dense(n: int, ks: list[int], values: list[float]) -> np.ndarray:
    out = np.full(n, np.nan)
    if ks:
        out[np.asarray(ks, dtype=int)] = np.asarray(values, dtype=float)
    return out


def _block_mean(a: np.ndarray, step: int) -> np.ndarray:
    """Mean of consecutive blocks of ``step`` samples, ignoring NaN (all-NaN block -> NaN)."""
    if step <= 1:
        return a.astype(float)
    m = -(-len(a) // step) * step
    padded = np.full(m, np.nan)
    padded[: len(a)] = a
    blocks = padded.reshape(-1, step)
    ok = ~np.isnan(blocks)
    cnt = ok.sum(axis=1)
    total = np.where(ok, blocks, 0.0).sum(axis=1)
    return np.where(cnt > 0, total / np.maximum(cnt, 1), np.nan)


def _moving_mean(a: np.ndarray, w: int) -> np.ndarray:
    """Centred moving mean over ``w`` samples ignoring NaN."""
    if w <= 1:
        return a.astype(float)
    ok = ~np.isnan(a)
    kernel = np.ones(w)
    num = np.convolve(np.where(ok, a, 0.0), kernel, mode="same")
    den = np.convolve(ok.astype(float), kernel, mode="same")
    return np.where(den > 0, num / np.maximum(den, 1e-9), np.nan)


def _nan_stat(fn, a: np.ndarray) -> float | None:
    a = a[np.isfinite(a)]
    return float(fn(a)) if len(a) else None


def _lst(a: np.ndarray, nd: int) -> list[float | None]:
    return [None if not math.isfinite(v) else round(float(v), nd) for v in a]


def _path_length(ts: np.ndarray, x: np.ndarray, y: np.ndarray, min_dt=0.2, max_step=4.0) -> float:
    """Ground-plane distance, sampled every ``min_dt`` s so keypoint jitter is not counted as
    movement; steps over ``max_step`` metres (an identity jump) are ignored."""
    total, last = 0.0, None
    for tt, xx, yy in zip(ts, x, y, strict=True):
        if not (math.isfinite(xx) and math.isfinite(yy)):
            continue
        if last is None:
            last = (tt, xx, yy)
        elif tt - last[0] >= min_dt:
            step = math.hypot(xx - last[1], yy - last[2])
            if step <= max_step:
                total += step
            last = (tt, xx, yy)
    return total


@dataclass
class _Track:
    ks: list[int] = field(default_factory=list)
    speed: list[float] = field(default_factory=list)
    x: list[float] = field(default_factory=list)
    y: list[float] = field(default_factory=list)
    z: list[float] = field(default_factory=list)
    angles: dict[str, list[float]] = field(default_factory=lambda: {a: [] for a in ANGLE_NAMES})
    label: str = ""
    observed: int = 0


def _f(v: Any) -> float:
    return math.nan if v is None else float(v)


def analyze_log(
    path: str | Path,
    *,
    max_points: int = 1200,
    index_every: int = 30,
    progress: Callable[[float], None] | None = None,
) -> dict[str, Any]:
    """Summarise a tracking log for the Replay page (see the module docstring)."""
    path = Path(path)
    log = TrackingLog(path)  # validates the header
    mode = log.mode
    st = path.stat()
    size = max(st.st_size, 1)

    ts: list[float] = []
    index: list[list[float]] = []
    players: dict[int, _Track] = {}
    objects: dict[int, _Track] = {}
    cams: dict[str, dict[str, list]] = {}
    events: list[dict[str, Any]] = []
    recordings: list[dict[str, Any]] = []
    corrupt = 0

    with open(path, "rb") as fh:
        fh.readline()  # header
        offset = fh.tell()
        for raw in fh:
            line_offset = offset
            offset += len(raw)
            line = raw.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                corrupt += 1
                continue
            kind = rec.get("type")
            if kind == "recording":
                recordings.append(
                    {k: rec[k] for k in ("kind", "file", "start_s", "fps") if k in rec}
                )
                continue
            if kind not in ("frame", "frame2d"):
                continue
            k = len(ts)
            t = float(rec["timestamp_s"])
            ts.append(t)
            if k % index_every == 0:
                index.append([int(rec["frame_index"]), t, line_offset])
            if kind == "frame":
                for p in rec.get("players", []):
                    tr = players.setdefault(int(p["global_id"]), _Track())
                    root = p.get("root_xyz") or (None, None, None)
                    tr.ks.append(k)
                    tr.x.append(_f(root[0]))
                    tr.y.append(_f(root[1]))
                    tr.z.append(_f(root[2]))
                    tr.speed.append(_f(p.get("root_speed_mps")))
                    ang = p.get("joint_angles_deg") or {}
                    for name in ANGLE_NAMES:
                        tr.angles[name].append(_f(ang.get(name)))
                for e in rec.get("equipment", []):
                    tr = objects.setdefault(int(e["track_id"]), _Track(label=e.get("label", "")))
                    xyz = e.get("xyz") or (None, None, None)
                    tr.ks.append(k)
                    tr.x.append(_f(xyz[0]))
                    tr.y.append(_f(xyz[1]))
                    tr.z.append(_f(xyz[2]))
                    tr.speed.append(_f(e.get("speed_mps")))
                    tr.observed += 1 if e.get("observed") else 0
                for ev in rec.get("events", []):
                    events.append(
                        {
                            "t": ev.get("timestamp_s", t),
                            "type": ev["type"],
                            "player": ev.get("player_id"),
                            "object": ev.get("equipment_id"),
                            "keypoint": ev.get("keypoint"),
                            "distance_m": ev.get("distance_m"),
                            "speed_mps": ev.get("equipment_speed_mps"),
                        }
                    )
            else:
                for cid, obs in rec.get("cameras", {}).items():
                    c = cams.setdefault(
                        cid, {"ks": [], "people": [], "objects": [], "tracks": set()}
                    )
                    c["ks"].append(k)
                    c["people"].append(len(obs.get("people", [])))
                    c["objects"].append(len(obs.get("equipment", [])))
                    c["tracks"].update(
                        p["local_track_id"]
                        for p in obs.get("people", [])
                        if p["local_track_id"] >= 0
                    )
            if progress is not None and k % 200 == 0:
                progress(min(offset / size, 0.999))

    n = len(ts)
    result: dict[str, Any] = {
        "version": ANALYSIS_VERSION,
        "mode": mode,
        "source": {"size": st.st_size, "mtime_ns": st.st_mtime_ns},
        "frames": n,
        "corrupt_lines": corrupt,
        "recordings": recordings,
        "events": sorted(events, key=lambda e: e["t"]),
        "index": {"every": index_every, "entries": index},
    }
    result["event_counts"] = {
        name: sum(1 for e in events if e["type"] == name)
        for name in sorted({e["type"] for e in events})
    }
    if n == 0:
        result.update(duration_s=0.0, t_start=0.0, t_end=0.0, fps_est=0.0, players={}, objects={}, series={"t": []}, bounds=None)  # fmt: skip
        return result

    t_arr = np.asarray(ts)
    dt = float(np.median(np.diff(t_arr))) if n > 1 else 1 / 30
    dt = dt if dt > 0 else 1 / 30
    step = max(1, -(-n // max_points))
    window = max(1, round(0.2 / dt))
    result.update(
        duration_s=round(float(t_arr[-1] - t_arr[0]), 3),
        t_start=round(float(t_arr[0]), 4),
        t_end=round(float(t_arr[-1]), 4),
        fps_est=round(1.0 / dt, 2),
    )
    series: dict[str, Any] = {"t": _lst(_block_mean(t_arr, step), 4)}

    if mode == "3d":
        pstats, pseries = {}, {}
        for pid, tr in sorted(players.items()):
            x, y = _dense(n, tr.ks, tr.x), _dense(n, tr.ks, tr.y)
            speed = _dense(n, tr.ks, tr.speed)
            smooth = _moving_mean(speed, window)
            kt = t_arr[tr.ks]
            angles = {a: _dense(n, tr.ks, v) for a, v in tr.angles.items()}
            pstats[str(pid)] = {
                "color": hex_color(pid),
                "visible_frames": len(tr.ks),
                "visible_s": round(len(tr.ks) * dt, 2),
                "first_t": round(float(kt[0]), 3),
                "last_t": round(float(kt[-1]), 3),
                "distance_m": round(_path_length(kt, x[tr.ks], y[tr.ks]), 2),
                "mean_speed_mps": _round(_nan_stat(np.mean, speed), 3),
                "peak_speed_mps": _round(_nan_stat(np.max, smooth), 3),
                "angles": {
                    a: [_round(_nan_stat(np.min, v), 1), _round(_nan_stat(np.max, v), 1)]
                    for a, v in angles.items()
                    if np.isfinite(v).any()
                },
            }
            pseries[str(pid)] = {
                "speed": _lst(_block_mean(smooth, step), 3),  # 0.2 s moving mean, as the stats use
                "x": _lst(_block_mean(x, step), 3),
                "y": _lst(_block_mean(y, step), 3),
                "angles": {a: _lst(_block_mean(v, step), 1) for a, v in angles.items()},
            }
        ostats, oseries = {}, {}
        for oid, tr in sorted(objects.items()):
            speed = _dense(n, tr.ks, tr.speed)
            kt = t_arr[tr.ks]
            ostats[str(oid)] = {
                "label": tr.label,
                "color": hex_color(1000 + oid),
                "first_t": round(float(kt[0]), 3),
                "last_t": round(float(kt[-1]), 3),
                "tracked_frames": len(tr.ks),
                "observed_fraction": round(tr.observed / max(len(tr.ks), 1), 3),
                "peak_speed_mps": _round(_nan_stat(np.max, _moving_mean(speed, window)), 3),
            }
            oseries[str(oid)] = {
                "x": _lst(_block_mean(_dense(n, tr.ks, tr.x), step), 3),
                "y": _lst(_block_mean(_dense(n, tr.ks, tr.y), step), 3),
                "z": _lst(_block_mean(_dense(n, tr.ks, tr.z), step), 3),
                "speed": _lst(_block_mean(_moving_mean(speed, window), step), 3),
            }
        series["players"], series["objects"] = pseries, oseries
        result["players"], result["objects"] = pstats, ostats
        result["bounds"] = _bounds(players)
    else:
        cstats, cseries = {}, {}
        for cid, c in sorted(cams.items()):
            people = _dense(n, c["ks"], c["people"])
            cseries[cid] = {
                "people": _lst(_block_mean(people, step), 2),
                "objects": _lst(_block_mean(_dense(n, c["ks"], c["objects"]), step), 2),
            }
            cstats[cid] = {
                "frames": len(c["ks"]),
                "tracks": len(c["tracks"]),
                "max_people": int(max(c["people"], default=0)),
                "mean_people": round(float(np.mean(c["people"])) if c["people"] else 0.0, 2),
            }
        series["cameras"] = cseries
        result.update(cameras=cstats, players={}, objects={}, bounds=None)
    result["series"] = series
    if progress is not None:
        progress(1.0)
    return result


def _round(v: float | None, nd: int) -> float | None:
    return None if v is None else round(v, nd)


def _bounds(players: dict[int, _Track]) -> dict[str, list[float]] | None:
    xs = np.asarray([v for tr in players.values() for v in tr.x if math.isfinite(v)])
    ys = np.asarray([v for tr in players.values() for v in tr.y if math.isfinite(v)])
    if not len(xs):
        return None
    (x0, x1), (y0, y1) = np.percentile(xs, [1, 99]), np.percentile(ys, [1, 99])
    px, py = max(1.0, 0.15 * (x1 - x0)), max(1.0, 0.15 * (y1 - y0))
    return {"x": [round(float(x0 - px), 2), round(float(x1 + px), 2)], "y": [round(float(y0 - py), 2), round(float(y1 + py), 2)]}  # fmt: skip


def read_frame_at(path: Path, entries: list[list[float]], t: float) -> dict[str, Any] | None:
    """The logged frame nearest to ``t`` seconds, found through the sparse offset index."""
    if not entries:
        return None
    i = max(0, bisect_right([e[1] for e in entries], t) - 1)
    prev: dict[str, Any] | None = None
    with open(path, "rb") as fh:
        fh.seek(int(entries[i][2]))
        for raw in fh:
            try:
                rec = json.loads(raw)
            except json.JSONDecodeError:
                continue
            if rec.get("type") not in ("frame", "frame2d"):
                continue
            if rec["timestamp_s"] >= t:
                if prev is not None and t - prev["timestamp_s"] < rec["timestamp_s"] - t:
                    return prev
                return rec
            prev = rec
    return prev


# ----------------------------------------------------------------------------- the library


@dataclass
class _Job:
    sig: tuple[int, int]
    done: threading.Event = field(default_factory=threading.Event)
    progress: float = 0.0
    result: dict[str, Any] | None = None
    error: str | None = None


class _Videos:
    """A few open ``cv2.VideoCapture`` objects, so playback reads frames sequentially."""

    def __init__(self, keep: int = 3):
        self.keep = keep
        self._lock = threading.Lock()
        self._caps: OrderedDict[str, dict[str, Any]] = OrderedDict()

    def frame(self, path: Path, video_t: float, fps_hint: float) -> np.ndarray | None:
        key = f"{path}:{path.stat().st_mtime_ns}"
        with self._lock:
            entry = self._caps.get(key)
            if entry is None:
                cap = cv2.VideoCapture(str(path))
                if not cap.isOpened():
                    return None
                entry = {"cap": cap, "last": -10, "fps": cap.get(cv2.CAP_PROP_FPS) or fps_hint or 30.0,
                         "n": int(cap.get(cv2.CAP_PROP_FRAME_COUNT))}  # fmt: skip
                self._caps[key] = entry
                while len(self._caps) > self.keep:
                    _, old = self._caps.popitem(last=False)
                    old["cap"].release()
            self._caps.move_to_end(key)
            rate = fps_hint or entry["fps"]
            idx = round(video_t * rate)
            if entry["n"] > 0 and entry["n"] <= idx < entry["n"] + max(1, round(0.5 * rate)):
                idx = (
                    entry["n"] - 1
                )  # just past the end (the log runs on a moment after the last picture)
            if idx < 0 or (entry["n"] > 0 and idx >= entry["n"]):
                return None
            cap = entry["cap"]
            if idx != entry["last"] + 1:
                cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, img = cap.read()
            entry["last"] = idx
            return img if ok else None

    def close(self) -> None:
        with self._lock:
            for e in self._caps.values():
                e["cap"].release()
            self._caps.clear()


class SessionLibrary:
    def __init__(self, root: Callable[[], Path] | Path, cache: Path | None = None):
        self._root = root if callable(root) else (lambda r=Path(root): r)
        self._cache = Path(cache) if cache else None
        self._lock = threading.Lock()
        self._infos: dict[str, tuple[tuple, dict[str, Any]]] = {}
        self._jobs: dict[str, _Job] = {}
        self._results: OrderedDict[str, dict[str, Any]] = OrderedDict()
        self._thumbs: dict[str, bytes] = {}
        self._gate = threading.Semaphore(1)  # one heavy analysis at a time
        self._videos = _Videos()

    @property
    def root(self) -> Path:
        return Path(self._root()).expanduser()

    # ------------------------------------------------------------------ paths
    def dir(self, sid: str) -> Path:
        if not isinstance(sid, str) or not SESSION_ID.match(sid):
            raise SessionNotFoundError(sid)
        root = self.root
        d = root / sid
        try:
            inside = d.resolve().is_relative_to(root.resolve())
        except OSError:
            inside = False
        if not inside or not d.is_dir() or not (d / LOG_NAME).is_file():
            raise SessionNotFoundError(sid)
        return d

    def file_path(self, sid: str, name: str) -> Path:
        d = self.dir(sid)
        if not FILE_NAME.match(name):
            raise SessionNotFoundError(name)
        p = d / name
        if not p.is_file() or not p.resolve().is_relative_to(d.resolve()):
            raise SessionNotFoundError(name)
        return p

    @staticmethod
    def mime(path: Path) -> str:
        return _MIME.get(path.suffix.lower(), "application/octet-stream")

    # ------------------------------------------------------------------ listing
    def list_sessions(self) -> list[dict[str, Any]]:
        root = self.root
        if not root.is_dir():
            return []
        items = []
        for d in root.iterdir():
            if d.is_dir() and SESSION_ID.match(d.name) and (d / LOG_NAME).is_file():
                try:
                    items.append(self.info(d.name))
                except SessionNotFoundError:
                    continue
        items.sort(key=lambda i: (i.get("created") or "", i["id"]), reverse=True)
        return items

    @staticmethod
    def _classify(name: str) -> str:
        if name == LOG_NAME:
            return "log"
        if name == "summary.json":
            return "summary"
        if name == "config.yaml":
            return "config"
        if name.startswith("tracking_") and name.endswith(".jsonl"):
            return "source_log"  # one source's own tracking file
        if name.startswith("overlay_") and name.endswith((".mp4", ".avi")):
            return "overlay"
        if name.startswith("raw_") and name.endswith((".mp4", ".avi")):
            return "raw"
        if name.endswith(".timestamps.txt"):
            return "timestamps"
        if name.endswith(".csv"):
            return "csv"
        return "other"

    def files(self, sid: str) -> list[dict[str, Any]]:
        out = []
        for p in sorted(self.dir(sid).iterdir()):
            if p.is_file() and FILE_NAME.match(p.name):
                out.append(
                    {"name": p.name, "size": p.stat().st_size, "kind": self._classify(p.name)}
                )
        return out

    def info(self, sid: str) -> dict[str, Any]:
        d = self.dir(sid)
        log_path, summary_path = d / LOG_NAME, d / "summary.json"
        sig = (
            log_path.stat().st_mtime_ns,
            log_path.stat().st_size,
            summary_path.stat().st_mtime_ns if summary_path.exists() else 0,
        )
        cached = self._infos.get(sid)
        if cached and cached[0] == sig:
            return dict(cached[1])
        files = self.files(sid)
        info: dict[str, Any] = {
            "id": sid,
            "created": None,
            "mode": None,
            "cameras": [],
            "frames": None,
            "duration_s": None,
            "players": None,
            "objects": None,
            "events": None,
            "closed_cleanly": False,
            "broken": False,
            "videos": [f["name"] for f in files if f["kind"] == "overlay"],
            "raw_files": sum(1 for f in files if f["kind"] == "raw"),
            "size_bytes": sum(f["size"] for f in files),
        }
        try:
            log = TrackingLog(log_path)
        except LogFormatError as exc:
            info.update(
                broken=True, error=str(exc).replace(str(log_path), LOG_NAME)
            )  # no local paths
            self._infos[sid] = (sig, info)
            return dict(info)
        info.update(
            created=log.metadata.get("created_utc"),
            mode=log.mode,
            cameras=log.camera_ids,
        )
        end = log.end_record()
        summary = _read_json(summary_path)
        if end:
            info.update(
                closed_cleanly=True, frames=end.get("frames"), duration_s=end.get("duration_s")
            )
        if summary:
            info["frames"] = summary.get("frames", info["frames"])
            for key, field_name in (
                ("players", "unique_player_ids"),
                ("objects", "unique_equipment_tracks"),
                ("events", "events"),
            ):
                value = summary.get(field_name)
                if isinstance(value, list):  # a log summary lists ids; the run summary counts them
                    value = len(value)
                if isinstance(value, int) and not isinstance(value, bool):
                    info[key] = value
        if info["mode"] == "2d":  # 2D logs track per camera: there are no global players to count
            info["players"] = info["objects"] = None
        if info["created"] is None:
            info["created"] = _iso(log_path.stat().st_mtime)
        self._infos[sid] = (sig, info)
        return dict(info)

    def detail(self, sid: str) -> dict[str, Any]:
        d = self.dir(sid)
        info = self.info(sid)
        if info.get("broken"):
            return {**info, "files": self.files(sid)}
        log = TrackingLog(d / LOG_NAME)
        summary = _read_json(d / "summary.json") or {}
        cameras = {}
        for cid, c in log.cameras.items():
            cal = c.get("calibration")
            cameras[cid] = {
                "device": c.get("device", ""),
                "calibrated": bool(cal),
                "image_size": cal.get("image_size") if cal else None,
                "focal_px": round(cal["K"][0][0], 1) if cal and cal.get("K") else None,
            }
        return {
            **info,
            "cameras": cameras,
            "files": self.files(sid),
            "config": log.config,
            "live": log.metadata.get("live", {}),
            "stage_ms_mean": summary.get("stage_ms_mean", {}),
            "fps": summary.get("fps"),
            "recordings": summary.get("recordings") or log.recordings(),
        }

    # ------------------------------------------------------------------ analysis
    def _cache_file(self, d: Path, sig: tuple[int, int]) -> Path | None:
        if self._cache is None:
            return None
        key = hashlib.sha1(str(d.resolve()).encode(), usedforsecurity=False).hexdigest()[:16]
        return self._cache / f"analysis-{key}-{sig[0]}-{sig[1]}-v{ANALYSIS_VERSION}.json"

    def analysis(self, sid: str, wait_s: float = 3.0) -> dict[str, Any]:
        """``{"status": "done", "result": ...}`` | ``{"status": "running", "progress": x}`` |
        ``{"status": "error", "error": msg}``.  Waits up to ``wait_s`` for a running job."""
        d = self.dir(sid)
        st = (d / LOG_NAME).stat()
        sig = (st.st_mtime_ns, st.st_size)
        key = f"{sid}:{sig}"
        with self._lock:
            hit = self._results.get(key)
            if hit is not None:
                self._results.move_to_end(key)
                return {"status": "done", "result": hit}
            job = self._jobs.get(sid)
            if job is None or job.sig != sig:
                job = self._jobs[sid] = _Job(sig)
                threading.Thread(
                    target=self._run_job,
                    args=(sid, d, job, key),
                    name=f"analyse-{sid}",
                    daemon=True,
                ).start()
        if wait_s:
            job.done.wait(wait_s)
        if job.done.is_set():
            if job.error:
                return {"status": "error", "error": job.error}
            return {"status": "done", "result": job.result}
        return {"status": "running", "progress": round(job.progress, 3)}

    def _run_job(self, sid: str, d: Path, job: _Job, key: str) -> None:
        try:
            cache_file = self._cache_file(d, job.sig)
            result = None
            if cache_file is not None and cache_file.exists():
                with contextlib.suppress(OSError, json.JSONDecodeError):
                    result = json.loads(cache_file.read_text(encoding="utf-8"))
            if result is None:
                with self._gate:
                    result = analyze_log(
                        d / LOG_NAME, progress=lambda p: setattr(job, "progress", p)
                    )
                if cache_file is not None:
                    with contextlib.suppress(OSError):
                        cache_file.parent.mkdir(parents=True, exist_ok=True)
                        tmp = cache_file.with_suffix(".tmp")
                        tmp.write_text(json.dumps(result), encoding="utf-8")
                        tmp.replace(cache_file)
            job.result = result
            with self._lock:
                self._results[key] = result
                while len(self._results) > 6:
                    self._results.popitem(last=False)
        except Exception as exc:
            logger.exception("analysis of %s failed", sid)
            job.error = f"{type(exc).__name__}: {exc}"
        finally:
            job.progress = 1.0
            job.done.set()

    @staticmethod
    def public(result: dict[str, Any]) -> dict[str, Any]:
        """The analysis without the internal byte-offset index."""
        return {k: v for k, v in result.items() if k != "index"}

    def frame_at(self, sid: str, t: float) -> dict[str, Any] | None:
        res = self.analysis(sid, wait_s=10.0)
        if res["status"] != "done":
            return None
        return read_frame_at(self.dir(sid) / LOG_NAME, res["result"]["index"]["entries"], t)

    # ------------------------------------------------------------------ video
    def _recording(
        self, sid: str, name: str | None, result: dict[str, Any], t: float | None = None
    ) -> dict[str, Any] | None:
        """The overlay video to take a picture from: ``name`` if it is one of the session's, else
        the one that is running at ``t`` (a session has several when cameras came and went, or
        when recording was switched off and on), else the first."""
        names = [f["name"] for f in self.files(sid) if f["kind"] == "overlay"]
        if not names:
            return None
        marks = sorted(
            (
                m
                for m in result.get("recordings", [])
                if m.get("file") in names and m.get("kind", "overlay") == "overlay"
            ),
            key=lambda m: m.get("start_s", 0.0),
        )
        chosen = name if name in names else None
        if chosen is None:
            began = [m for m in marks if t is not None and m.get("start_s", 0.0) <= t + 1e-3]
            chosen = (began[-1] if began else marks[0])["file"] if marks else names[0]
        marker = next((m for m in marks if m.get("file") == chosen), None)
        return {
            "file": chosen,
            "start_s": (marker or {}).get("start_s", result.get("t_start", 0.0)),
            "fps": (marker or {}).get("fps"),
        }

    def video_frame(
        self, sid: str, t: float, name: str | None = None, width: int = 0, quality: int = 80
    ) -> bytes | None:
        res = self.analysis(sid, wait_s=10.0)
        if res["status"] != "done":
            return None
        rec = self._recording(sid, name, res["result"], t)
        if rec is None:
            return None
        img = self._videos.frame(self.dir(sid) / rec["file"], t - rec["start_s"], rec["fps"] or 0.0)
        if img is None:
            return None
        if width and 0 < width < img.shape[1]:
            img = cv2.resize(
                img,
                (width, round(img.shape[0] * width / img.shape[1])),
                interpolation=cv2.INTER_AREA,
            )
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
        return buf.tobytes() if ok else None

    def thumbnail(self, sid: str, width: int = 320) -> bytes | None:
        """First picture of the session's overlay video, for the Sessions list."""
        d = self.dir(sid)
        videos = sorted(
            p for p in d.iterdir() if p.is_file() and self._classify(p.name) == "overlay"
        )
        if not videos:
            return None
        key = f"{videos[0]}:{videos[0].stat().st_mtime_ns}:{width}"
        with self._lock:
            hit = self._thumbs.get(key)
        if hit is not None:
            return hit
        cap = cv2.VideoCapture(str(videos[0]))
        try:
            ok, img = cap.read()
        finally:
            cap.release()
        if not ok or img is None:
            return None
        scale = width / img.shape[1]
        img = cv2.resize(
            img, (width, max(1, round(img.shape[0] * scale))), interpolation=cv2.INTER_AREA
        )
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])
        data = buf.tobytes() if ok else None
        if data is not None:
            with self._lock:
                self._thumbs[key] = data
                while len(self._thumbs) > 64:
                    self._thumbs.pop(next(iter(self._thumbs)))
        return data

    # ------------------------------------------------------------------ exports
    def csv_zip(self, sid: str) -> bytes:
        d = self.dir(sid)
        with tempfile.TemporaryDirectory() as tmp:
            paths = TrackingLog(d / LOG_NAME).to_csv(tmp)
            out = io.BytesIO()
            with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as zf:
                for p in paths:
                    if Path(p).exists():
                        zf.write(p, Path(p).name)
            return out.getvalue()

    def close(self) -> None:
        self._videos.close()


# ----------------------------------------------------------------------------- helpers


def _read_json(path: Path) -> dict[str, Any] | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) else None


def _iso(epoch: float) -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S+00:00", time.gmtime(epoch))
