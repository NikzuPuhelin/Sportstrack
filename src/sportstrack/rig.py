"""Camera rig description: which videos, which calibrations, which sync offsets."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml

from .calibration import CameraModel


@dataclass
class CameraSpec:
    id: str
    video: str
    calibration: str  # camera JSON with intrinsics + extrinsics
    sync_offset_s: float = 0.0  # camera_time = reference_time + sync_offset_s


@dataclass
class Rig:
    cameras: list[CameraSpec]
    root: Path = field(default_factory=Path)

    def load_cameras(self) -> dict[str, CameraModel]:
        return {c.id: CameraModel.load(c.calibration, camera_id=c.id) for c in self.cameras}


def load_rig(path: str | Path) -> Rig:
    """Load a rig YAML; relative paths resolve against the YAML's own directory."""
    path = Path(path)
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    raw = data.get("cameras")
    if not raw or len(raw) < 2:
        raise ValueError(f"{path}: a rig needs at least two cameras for triangulation")
    cams: list[CameraSpec] = []
    for entry in raw:
        unknown = set(entry) - {"id", "video", "calibration", "sync_offset_s"}
        if unknown:
            raise ValueError(f"{path}: unknown camera keys {sorted(unknown)}")
        spec = CameraSpec(**entry)
        spec.video = str((path.parent / spec.video).resolve())
        spec.calibration = str((path.parent / spec.calibration).resolve())
        cams.append(spec)
    ids = [c.id for c in cams]
    if len(set(ids)) != len(ids):
        raise ValueError(f"{path}: duplicate camera ids {ids}")
    return Rig(cameras=cams, root=path.parent)
