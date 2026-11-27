"""Rig file for live capture: which camera device is which, and where its calibration lives.

::

    cameras:
      - id: cam1
        device: /dev/video0            # or 0, "video0", rtsp://..., clip.mp4
        calibration: calib/cam1.json   # intrinsics + extrinsics; omit for 2D-only tracking
        latency_s: 0.0                 # optional fixed camera -> software delay
      - id: cam2
        device: /dev/video2
        calibration: calib/cam2.json

Relative paths resolve against the rig file's directory.  With a calibration for **every** camera
(and at least two cameras) the session tracks in 3D; otherwise it falls back to 2D tracking.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from ..calibration import CameraModel
from .devices import SourceSpec, parse_source

_URL = re.compile(r"^[a-z][a-z0-9+.-]*://", re.I)
_KEYS = {"id", "device", "calibration", "latency_s"}


@dataclass
class LiveCameraSpec:
    id: str
    device: str
    calibration: str | None = None
    latency_s: float = 0.0

    @property
    def source(self) -> SourceSpec:
        return parse_source(self.device)


@dataclass
class LiveRig:
    cameras: list[LiveCameraSpec]
    root: Path = field(default_factory=Path)

    @property
    def calibrated(self) -> bool:
        return len(self.cameras) >= 2 and all(c.calibration for c in self.cameras)

    def sources(self) -> dict[str, SourceSpec]:
        return {c.id: c.source for c in self.cameras}

    def latencies(self) -> dict[str, float]:
        return {c.id: c.latency_s for c in self.cameras}

    def load_cameras(self) -> dict[str, CameraModel]:
        missing = [c.id for c in self.cameras if not c.calibration]
        if missing:
            raise ValueError(f"cameras without a calibration: {missing}")
        return {c.id: CameraModel.load(c.calibration, camera_id=c.id) for c in self.cameras}


def _resolve_device(device: str, base: Path) -> str:
    if (
        device.isdigit()
        or _URL.match(device)
        or device.startswith("/")
        or re.fullmatch(r"video\d+", device)
    ):
        return device
    return str((base / device).resolve())  # a relative file path: next to the rig file


def load_live_rig(path: str | Path) -> LiveRig:
    path = Path(path)
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    raw = data.get("cameras")
    if not raw:
        raise ValueError(f"{path}: no cameras listed")
    cams: list[LiveCameraSpec] = []
    for entry in raw:
        if not isinstance(entry, dict):
            raise ValueError(f"{path}: every camera must be a mapping, got {entry!r}")
        unknown = set(entry) - _KEYS
        if unknown:
            raise ValueError(
                f"{path}: unknown camera keys {sorted(unknown)}; valid: {sorted(_KEYS)}"
            )
        if "id" not in entry or "device" not in entry:
            raise ValueError(f"{path}: each camera needs 'id' and 'device': {entry}")
        spec = LiveCameraSpec(
            id=str(entry["id"]),
            device=str(entry["device"]),
            calibration=entry.get("calibration"),
            latency_s=float(entry.get("latency_s", 0.0)),
        )
        spec.device = _resolve_device(spec.device, path.parent)
        if spec.calibration:
            spec.calibration = os.path.normpath(str((path.parent / spec.calibration).resolve()))
        cams.append(spec)
    ids = [c.id for c in cams]
    if len(set(ids)) != len(ids):
        raise ValueError(f"{path}: duplicate camera ids {ids}")
    return LiveRig(cams, path.parent)
