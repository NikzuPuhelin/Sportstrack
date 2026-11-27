"""Pinhole camera model with lens distortion, in the OpenCV convention.

World -> camera:  X_cam = R @ X_world + t      (x right, y down, z forward)
Camera centre in world coordinates:  C = -R.T @ t
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np


def _as_list(a: np.ndarray) -> list:
    return np.asarray(a, dtype=float).tolist()


@dataclass(eq=False)
class Intrinsics:
    image_size: tuple[int, int]  # (width, height)
    K: np.ndarray  # (3, 3)
    dist: np.ndarray  # (n,) OpenCV distortion coefficients (k1, k2, p1, p2, k3, ...)

    def to_dict(self) -> dict[str, Any]:
        return {
            "image_size": list(self.image_size),
            "K": _as_list(self.K),
            "dist": _as_list(self.dist),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Intrinsics:
        w, h = d["image_size"]
        return cls(
            image_size=(int(w), int(h)),
            K=np.asarray(d["K"], dtype=float).reshape(3, 3),
            dist=np.asarray(d.get("dist", [0, 0, 0, 0, 0]), dtype=float).reshape(-1),
        )

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> Intrinsics:
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


@dataclass(eq=False)
class CameraModel:
    camera_id: str
    image_size: tuple[int, int]
    K: np.ndarray
    dist: np.ndarray
    R: np.ndarray  # (3, 3) world -> camera rotation
    t: np.ndarray  # (3,)   world -> camera translation

    # ------------------------------------------------------------------ construction
    @classmethod
    def from_intrinsics(
        cls, camera_id: str, intr: Intrinsics, R: np.ndarray, t: np.ndarray
    ) -> CameraModel:
        return cls(
            camera_id=camera_id,
            image_size=intr.image_size,
            K=np.asarray(intr.K, dtype=float),
            dist=np.asarray(intr.dist, dtype=float).reshape(-1),
            R=np.asarray(R, dtype=float).reshape(3, 3),
            t=np.asarray(t, dtype=float).reshape(3),
        )

    @property
    def intrinsics(self) -> Intrinsics:
        return Intrinsics(self.image_size, self.K, self.dist)

    # ------------------------------------------------------------------ geometry
    @property
    def center(self) -> np.ndarray:
        """Camera position in world coordinates."""
        return -self.R.T @ self.t

    @property
    def P(self) -> np.ndarray:
        """3x4 projection matrix K [R | t] (acts on *undistorted* pixel coordinates)."""
        return self.K @ np.hstack([self.R, self.t.reshape(3, 1)])

    @property
    def focal(self) -> float:
        return float((self.K[0, 0] + self.K[1, 1]) / 2.0)

    def depth(self, xyz: np.ndarray) -> np.ndarray:
        """Depth along the optical axis for world points (N, 3); > 0 means in front."""
        xyz = np.asarray(xyz, dtype=float).reshape(-1, 3)
        return (xyz @ self.R.T + self.t)[:, 2]

    def project(self, xyz: np.ndarray) -> np.ndarray:
        """World points (N, 3) -> distorted pixel coordinates (N, 2)."""
        xyz = np.asarray(xyz, dtype=float).reshape(-1, 3)
        if len(xyz) == 0:
            return np.zeros((0, 2))
        rvec, _ = cv2.Rodrigues(self.R)
        uv, _ = cv2.projectPoints(xyz, rvec, self.t.reshape(3, 1), self.K, self.dist)
        return uv.reshape(-1, 2)

    def normalize(self, px: np.ndarray) -> np.ndarray:
        """Distorted pixels (N, 2) -> undistorted normalised image coordinates (N, 2)."""
        px = np.asarray(px, dtype=float).reshape(-1, 2)
        if len(px) == 0:
            return px.copy()
        out = cv2.undistortPoints(px.reshape(-1, 1, 2), self.K, self.dist)
        return out.reshape(-1, 2)

    def undistort_px(self, px: np.ndarray) -> np.ndarray:
        """Distorted pixels (N, 2) -> undistorted pixels (N, 2) in the same K."""
        px = np.asarray(px, dtype=float).reshape(-1, 2)
        if len(px) == 0:
            return px.copy()
        out = cv2.undistortPoints(px.reshape(-1, 1, 2), self.K, self.dist, P=self.K)
        return out.reshape(-1, 2)

    def rays(self, px: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Viewing rays through distorted pixels: (origin (3,), unit directions (N, 3))."""
        n = self.normalize(px)
        d_cam = np.hstack([n, np.ones((len(n), 1))])
        d_world = d_cam @ self.R  # == (R.T @ d_cam.T).T
        d_world /= np.linalg.norm(d_world, axis=1, keepdims=True)
        return self.center, d_world

    # ------------------------------------------------------------------ persistence
    def to_dict(self) -> dict[str, Any]:
        return {
            "camera_id": self.camera_id,
            **self.intrinsics.to_dict(),
            "R": _as_list(self.R),
            "t": _as_list(self.t),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any], camera_id: str | None = None) -> CameraModel:
        if "R" not in d or "t" not in d:
            raise ValueError(
                "camera file has no extrinsics (R, t); run `sportstrack calibrate-extrinsics`"
            )
        return cls.from_intrinsics(
            camera_id or d.get("camera_id", "cam"),
            Intrinsics.from_dict(d),
            np.asarray(d["R"], dtype=float),
            np.asarray(d["t"], dtype=float),
        )

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path, camera_id: str | None = None) -> CameraModel:
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(d, camera_id=camera_id or d.get("camera_id") or Path(path).stem)


def look_at(camera_center: np.ndarray, target: np.ndarray, up=(0.0, 0.0, 1.0)):
    """Rotation/translation (world -> camera) for a camera at ``camera_center`` aimed at ``target``."""
    c = np.asarray(camera_center, dtype=float)
    z = np.asarray(target, dtype=float) - c
    z /= np.linalg.norm(z)
    x = np.cross(z, np.asarray(up, dtype=float))
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    R = np.vstack([x, y, z])
    return R, -R @ c
