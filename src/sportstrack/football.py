"""An NFL-style multi-target scenario with exact ground truth.

Real broadcast footage cannot exercise a calibrated multi-camera tracker (it is one panning, zooming
camera) and cannot be scored without hand-made annotations.  This module builds the hardest thing a
tracker meets in American football, with the truth known to the centimetre:

* **22 players + 2 officials + 2 balls** on a 53 x 120 yd field, 6 calibrated cameras around the play;
* a scripted play - snap, drop-back, pass rush, **blocking pairs in contact at the line**, a **twist
  stunt** and a **crossing route** (targets passing within half a metre), a thrown pass, a catch,
  a **four-man pile-up** that lasts for seconds, the ball carried, thrown, then lost inside the pile;
* **geometric occlusion** - a body in front of another hides its joints (each player is a cylinder);
* detector behaviour a real YOLO + BoT-SORT pipeline shows: keypoint noise that grows with occlusion,
  keypoint dropout, outliers, missed detections of small / half-hidden people, ghost detections, and
  **local-tracker identity swaps and resets** whenever two boxes overlap or a person re-appears.

World frame: metres, Z up, origin on the line of scrimmage, +x downfield, +y to the left of the
offence.  Everything is deterministic for a given ``seed``.
"""

from __future__ import annotations

import math
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field

import cv2
import numpy as np
from scipy.interpolate import PchipInterpolator

from .calibration import CameraModel, Intrinsics, look_at
from .skeleton import COCO_EDGES, KP, NUM_KEYPOINTS, root_position
from .synthetic import BASE_POSE
from .types import (
    CameraFrame,
    EquipmentDetection2D,
    PersonDetection2D,
    SyncedFrameSet,
)

BALL_LABEL = "sports ball"
HALF_WIDTH = 26.67  # 53 1/3 yd / 2
YARD = 0.9144

TEAM_OFFENSE, TEAM_DEFENSE, TEAM_OFFICIAL = 0, 1, 2
TEAM_NAMES = {TEAM_OFFENSE: "offense", TEAM_DEFENSE: "defense", TEAM_OFFICIAL: "officials"}
TEAM_BGR = {TEAM_OFFENSE: (200, 120, 40), TEAM_DEFENSE: (60, 60, 210), TEAM_OFFICIAL: (40, 40, 40)}


@dataclass(frozen=True)
class Difficulty:
    """How badly the simulated detector behaves."""

    noise_px: float = 1.2  # keypoint noise (grows with occlusion)
    keypoint_dropout: float = 0.05
    outlier_prob: float = 0.004  # per keypoint: a wildly wrong location
    swap_prob: float = 0.10  # per overlapping pair per frame: local-tracker swaps the two IDs
    new_id_after_gap: float = 0.6  # a person missing > 0.4 s comes back under a new local ID
    ghost_prob: float = 0.01  # per camera per frame: a person-like false detection
    detect_prob: float = 0.985  # a clearly visible person


DIFFICULTIES = {
    "easy": Difficulty(0.8, 0.02, 0.0, 0.0, 0.0, 0.0, 0.995),
    "normal": Difficulty(),
    "hard": Difficulty(2.0, 0.12, 0.01, 0.25, 0.8, 0.03, 0.96),
}


@dataclass
class Actor:
    id: int
    role: str
    team: int
    waypoints: list[tuple[float, float, float]]  # (t, x, y)
    facing: float  # heading when standing still (radians)
    stance: list[tuple[float, float]] = field(
        default_factory=lambda: [(0.0, 1.0)]
    )  # (t, body height factor)
    number: int = 0


def _a(id, role, team, wp, facing, stance=None, number=0):
    return Actor(id, role, team, wp, facing, stance or [(0.0, 1.0)], number or id)


def default_play() -> list[Actor]:
    """The scripted play (see the module docstring); times in seconds, snap at t = 1.5 s.

    Waypoints keep every runner within what a person can do (top speed ~9.5 m/s, starts from rest).
    """
    off, dfn, ref = TEAM_OFFENSE, TEAM_DEFENSE, TEAM_OFFICIAL
    three_point = [(0.0, 0.62), (1.5, 0.62), (2.0, 0.85), (9.0, 0.85)]
    f_off, f_def = 0.0, math.pi
    tackled_wr = [(0.0, 1.0), (5.7, 1.0), (6.1, 0.25), (9.0, 0.25)]
    return [
        # ---------------------------------------------------------------- offence
        _a(
            1,
            "QB",
            off,
            [
                (0, -5.0, 0.0),
                (1.5, -5.0, 0.0),
                (2.0, -5.0, 0.0),
                (2.9, -7.4, 0.5),
                (3.3, -7.0, 0.3),
                (3.8, -7.1, 0.3),
                (5.2, -7.6, 0.6),
                (9.0, -7.8, 0.6),
            ],
            f_off,
        ),
        _a(
            2,
            "C",
            off,
            [
                (0, -0.1, 0.0),
                (1.5, -0.1, 0.0),
                (2.0, -0.5, 0.0),
                (4.0, -1.3, 0.1),
                (5.5, -1.5, 0.1),
                (9.0, -1.6, 0.1),
            ],
            f_off,
            three_point,
        ),
        _a(
            3,
            "LG",
            off,
            [
                (0, -0.1, 1.1),
                (1.5, -0.1, 1.1),
                (2.0, -0.5, 1.2),
                (4.0, -1.3, 1.3),
                (5.5, -1.6, 1.3),
                (9.0, -1.7, 1.3),
            ],
            f_off,
            three_point,
        ),
        _a(
            4,
            "RG",
            off,
            [
                (0, -0.1, -1.1),
                (1.5, -0.1, -1.1),
                (2.0, -0.5, -1.0),
                (4.0, -1.3, -1.1),
                (5.5, -1.6, -1.2),
                (9.0, -1.7, -1.2),
            ],
            f_off,
            three_point,
        ),
        _a(
            5,
            "LT",
            off,
            [
                (0, -0.1, 2.2),
                (1.5, -0.1, 2.2),
                (2.0, -0.6, 2.3),
                (4.0, -1.5, 2.6),
                (5.5, -1.8, 2.7),
                (9.0, -2.0, 2.7),
            ],
            f_off,
            three_point,
        ),
        _a(
            6,
            "RT",
            off,
            [
                (0, -0.1, -2.2),
                (1.5, -0.1, -2.2),
                (2.0, -0.7, -2.3),
                (3.0, -2.6, -2.9),
                (4.0, -4.6, -2.5),
                (5.5, -5.6, -1.6),
                (9.0, -6.0, -1.5),
            ],
            f_off,
            three_point,
        ),
        _a(
            7,
            "RB",
            off,
            [
                (0, -6.5, -1.5),
                (1.5, -6.5, -1.5),
                (2.4, -3.6, -1.8),
                (3.0, -2.4, -0.5),
                (3.6, -2.3, 1.7),
                (4.6, -2.3, 1.7),
                (6.0, -2.4, 1.9),
                (9.0, -2.4, 1.9),
            ],
            f_off,
        ),
        _a(
            8,
            "TE",
            off,
            [
                (0, 0.2, 3.7),
                (1.5, 0.2, 3.7),
                (3.0, 6.0, 5.2),
                (4.0, 8.0, 8.5),
                (6.0, 11.0, 12.0),
                (9.0, 13.0, 14.0),
            ],
            f_off,
        ),
        _a(
            9,
            "WR1",
            off,
            [
                (0, -0.5, 13.0),
                (1.5, -0.5, 13.0),
                (2.5, 4.2, 13.0),
                (3.0, 8.6, 12.8),
                (4.0, 14.0, 7.6),
                (4.6, 16.0, 4.0),
                (5.2, 18.6, 3.0),
                (5.9, 20.6, 2.5),
                (6.4, 20.8, 2.6),
                (9.0, 21.0, 2.6),
            ],
            f_off,
            tackled_wr,
        ),
        _a(
            10,
            "WR2",
            off,
            [
                (0, -0.5, -13.5),
                (1.5, -0.5, -13.5),
                (2.5, 3.0, -13.6),
                (3.5, 9.0, -13.6),
                (5.0, 17.0, -13.4),
                (7.0, 28.0, -13.0),
                (9.0, 36.0, -12.6),
            ],
            f_off,
        ),
        _a(
            11,
            "WR3",
            off,
            [
                (0, -1.0, -6.0),
                (1.5, -1.0, -6.0),
                (2.6, 4.5, -4.0),
                (3.5, 7.4, 1.5),
                (4.3, 9.8, 5.5),
                (6.0, 14.0, 9.0),
                (9.0, 17.0, 11.0),
            ],
            f_off,
        ),
        # ---------------------------------------------------------------- defence
        _a(
            12,
            "DE",
            dfn,
            [
                (0, 1.0, 3.3),
                (1.5, 1.0, 3.3),
                (1.9, 0.1, 2.8),
                (3.5, -0.95, 2.95),
                (5.5, -1.2, 3.0),
                (7.0, 6.0, 3.6),
                (9.0, 12.0, 4.5),
            ],
            f_def,
            three_point,
        ),
        _a(
            13,
            "DT",
            dfn,
            [
                (0, 1.0, 1.1),
                (1.5, 1.0, 1.1),
                (1.9, 0.55, 0.0),
                (2.2, 0.15, -1.0),
                (4.0, -0.75, -1.35),
                (5.5, -1.0, -1.4),
                (9.0, 1.0, -1.2),
            ],
            f_def,
            three_point,
        ),
        _a(
            14,
            "DT",
            dfn,
            [
                (0, 1.0, -1.1),
                (1.5, 1.0, -1.1),
                (1.9, 0.15, 0.0),
                (2.2, 0.15, 1.05),
                (4.0, -0.75, 1.5),
                (5.5, -1.0, 1.55),
                (9.0, 1.0, 1.3),
            ],
            f_def,
            three_point,
        ),
        _a(
            15,
            "DE",
            dfn,
            [
                (0, 1.0, -3.3),
                (1.5, 1.0, -3.3),
                (2.2, -0.2, -3.6),
                (3.0, -3.2, -2.4),
                (3.7, -6.2, -0.4),
                (5.2, -7.0, 0.2),
                (9.0, -7.3, 0.4),
            ],
            f_def,
            three_point,
        ),
        _a(
            16,
            "MLB",
            dfn,
            [
                (0, 4.5, 0.0),
                (1.5, 4.5, 0.0),
                (3.0, 7.0, 2.0),
                (4.0, 10.0, 4.5),
                (5.0, 15.0, 4.0),
                (6.0, 18.5, 3.4),
                (9.0, 19.6, 3.6),
            ],
            f_def,
        ),
        _a(
            17,
            "WLB",
            dfn,
            [
                (0, 4.5, 4.5),
                (1.5, 4.5, 4.5),
                (2.3, 1.5, 2.6),
                (3.0, -0.9, 1.9),
                (4.6, -1.2, 1.9),
                (5.5, -1.0, 2.0),
                (7.0, 5.0, 3.0),
                (9.0, 9.0, 3.5),
            ],
            f_def,
        ),
        _a(
            18,
            "SLB",
            dfn,
            [
                (0, 4.5, -4.5),
                (1.5, 4.5, -4.5),
                (3.0, 7.0, -5.0),
                (4.0, 9.0, -2.0),
                (5.5, 12.0, 2.0),
                (9.0, 15.0, 3.0),
            ],
            f_def,
        ),
        _a(
            19,
            "CB",
            dfn,
            [
                (0, 6.0, 14.5),
                (1.5, 6.0, 14.5),
                (3.0, 12.0, 13.2),
                (4.0, 15.5, 8.6),
                (4.8, 17.6, 5.4),
                (5.6, 19.6, 3.4),
                (6.2, 20.4, 3.0),
                (9.0, 20.5, 3.0),
            ],
            f_def,
            [(0.0, 1.0), (5.9, 1.0), (6.3, 0.35), (9.0, 0.35)],
        ),
        _a(
            20,
            "CB",
            dfn,
            [
                (0, 6.0, -14.5),
                (1.5, 6.0, -14.5),
                (2.5, 6.4, -14.4),
                (3.5, 10.5, -14.2),
                (5.0, 19.0, -13.8),
                (7.0, 29.0, -13.4),
                (9.0, 37.0, -13.0),
            ],
            f_def,
        ),
        _a(
            21,
            "FS",
            dfn,
            [
                (0, 13.0, 6.0),
                (1.5, 13.0, 6.0),
                (3.0, 15.5, 6.2),
                (4.0, 17.0, 6.0),
                (5.0, 19.4, 4.0),
                (5.9, 20.3, 2.2),
                (9.0, 20.6, 2.2),
            ],
            f_def,
            [(0.0, 1.0), (5.9, 1.0), (6.3, 0.4), (9.0, 0.4)],
        ),
        _a(
            22,
            "SS",
            dfn,
            [
                (0, 13.0, -5.0),
                (1.5, 13.0, -5.0),
                (3.0, 14.5, -3.0),
                (4.0, 15.4, -1.4),
                (5.0, 18.6, 0.4),
                (5.9, 20.7, 1.4),
                (9.0, 20.9, 1.6),
            ],
            f_def,
            [(0.0, 1.0), (6.0, 1.0), (6.4, 0.45), (9.0, 0.45)],
        ),
        # ---------------------------------------------------------------- officials
        _a(23, "REF", ref, [(0, -9.5, -3.5), (3.0, -9.6, -3.0), (9.0, -9.8, -2.4)], 0.0),
        _a(
            24,
            "UMP",
            ref,
            [(0, 6.0, -1.2), (3.0, 5.6, -1.0), (5.0, 6.5, 0.4), (7.0, 13.0, 1.5), (9.0, 17.0, 2.0)],
            math.pi,
        ),
    ]


# ----------------------------------------------------------------------------- the scene


class FootballScene:
    """Ground truth, cameras and a detector simulator for the scripted play."""

    def __init__(
        self,
        seed: int = 0,
        fps: float = 30.0,
        duration_s: float = 9.0,
        n_cameras: int = 6,
        image_size: tuple[int, int] = (1280, 720),
        difficulty: str | Difficulty = "normal",
        actors: list[Actor] | None = None,
        focal: float = 1100.0,
    ):
        self.seed, self.fps = seed, float(fps)
        self.n_frames = round(duration_s * fps)
        self.difficulty = DIFFICULTIES[difficulty] if isinstance(difficulty, str) else difficulty
        self.actors = actors if actors is not None else default_play()
        self.actor_ids = [a.id for a in self.actors]
        self.player_ids = [a.id for a in self.actors if a.team != TEAM_OFFICIAL]
        self.official_ids = [a.id for a in self.actors if a.team == TEAM_OFFICIAL]
        self.team_of = {a.id: a.team for a in self.actors}
        self.role_of = {a.id: a.role for a in self.actors}
        self.cameras = self._make_cameras(n_cameras, image_size, focal)
        rng = np.random.default_rng(seed)
        # appearance: teams are separable, individuals within a team nearly identical (same kit)
        base = {
            t: self._unit(np.abs(rng.normal(size=16)) + (np.arange(16) % 3 == t) * 1.5)
            for t in (0, 1, 2)
        }
        self._appearance = {
            a.id: self._unit(base[a.team] + np.abs(rng.normal(0, 0.04, 16))) for a in self.actors
        }
        self._build_motion()
        self._cache: dict[tuple[str, int], dict[str, np.ndarray]] = {}

    @staticmethod
    def _unit(v: np.ndarray) -> np.ndarray:
        return v / np.linalg.norm(v)

    # ------------------------------------------------------------------ cameras
    @staticmethod
    def _make_cameras(n: int, size: tuple[int, int], focal: float) -> dict[str, CameraModel]:
        positions = [
            (-28, 0, 13),
            (46, 0, 13),
            (4, -40, 15),
            (14, 40, 15),
            (-14, -32, 11),
            (32, 30, 11),
            (-14, 32, 11),
            (32, -30, 11),
        ]
        w, h = size
        K = np.array([[focal, 0, w / 2], [0, focal, h / 2], [0, 0, 1.0]])
        dist = np.array([-0.03, 0.005, 0.0, 0.0, 0.0])
        cams = {}
        for i, pos in enumerate(positions[:n]):
            R, t = look_at(np.array(pos, float), np.array([10.0, 0.0, 1.0]))
            cams[f"cam{i + 1}"] = CameraModel.from_intrinsics(
                f"cam{i + 1}", Intrinsics((w, h), K, dist), R, t
            )
        return cams

    # ------------------------------------------------------------------ motion
    def _build_motion(self) -> None:
        n, fps = self.n_frames, self.fps
        t = np.arange(n) / fps
        A = len(self.actors)
        xy = np.zeros((n, A, 2))
        crouch = np.ones((n, A))
        for k, a in enumerate(self.actors):
            wt = np.array([w[0] for w in a.waypoints])
            for d in (0, 1):
                xy[:, k, d] = PchipInterpolator(
                    wt, [w[1 + d] for w in a.waypoints], extrapolate=True
                )(np.clip(t, wt[0], wt[-1]))
            st = np.array(a.stance)
            crouch[:, k] = (
                PchipInterpolator(st[:, 0], st[:, 1], extrapolate=True)(
                    np.clip(t, st[0, 0], st[-1, 0])
                )
                if len(st) > 1
                else st[0, 1]
            )
        xy = self._separate(xy)
        vel = np.gradient(xy, 1.0 / fps, axis=0)
        speed = np.linalg.norm(vel, axis=2)
        # heading: follow the motion when moving, otherwise the stance direction; smoothed in angle space
        yaw = np.zeros((n, A))
        for k, a in enumerate(self.actors):
            cur = a.facing
            for i in range(n):
                target = math.atan2(vel[i, k, 1], vel[i, k, 0]) if speed[i, k] > 0.9 else a.facing
                cur += math.atan2(math.sin(target - cur), math.cos(target - cur)) * 0.25
                yaw[i, k] = cur
        phase = (
            np.cumsum(2 * math.pi * (0.9 + 0.32 * np.minimum(speed, 8.0)) / fps, axis=0)
            + np.arange(A) * 0.9
        )
        self._t, self._xy, self._vel, self._speed, self._yaw, self._crouch = (
            t,
            xy,
            vel,
            speed,
            yaw,
            crouch,
        )
        poses = np.zeros((n, A, NUM_KEYPOINTS, 3))
        for i in range(n):
            for k in range(A):
                poses[i, k] = self._pose(i, k, phase[i, k])
        self.poses = poses
        self.roots = np.stack(
            [[root_position(poses[i, k]) for k in range(A)] for i in range(n)]
        )  # (n, A, 3)
        self._build_ball()

    @staticmethod
    def _separate(xy: np.ndarray, d_min: float = 0.40, iters: int = 8) -> np.ndarray:
        """People cannot overlap: push any two actors closer than ``d_min`` apart, then smooth in time
        so the correction does not add jitter to the true trajectories."""
        xy = xy.copy()
        n, A = xy.shape[:2]
        for f in range(n):
            for _ in range(iters):
                moved = False
                for a in range(A):
                    for b in range(a + 1, A):
                        d = xy[f, b] - xy[f, a]
                        dist = float(np.linalg.norm(d))
                        if dist < d_min:
                            u = d / dist if dist > 1e-6 else np.array([0.0, 1.0])
                            push = 0.5 * (d_min - dist) * u
                            xy[f, a] -= push
                            xy[f, b] += push
                            moved = True
                if not moved:
                    break
        k = 7
        pad = np.pad(xy, ((k // 2, k // 2), (0, 0), (0, 0)), mode="edge")
        smooth = np.stack([pad[i : i + n] for i in range(k)]).mean(axis=0)
        for f in range(
            n
        ):  # smoothing can re-introduce a little overlap: one more pass, no smoothing
            for _ in range(iters):
                moved = False
                for a in range(A):
                    for b in range(a + 1, A):
                        d = smooth[f, b] - smooth[f, a]
                        dist = float(np.linalg.norm(d))
                        if dist < d_min * 0.95:
                            u = d / dist if dist > 1e-6 else np.array([0.0, 1.0])
                            push = 0.5 * (d_min * 0.95 - dist) * u
                            smooth[f, a] -= push
                            smooth[f, b] += push
                            moved = True
                if not moved:
                    break
        return smooth

    def _pose(self, i: int, k: int, phase: float) -> np.ndarray:
        pose = BASE_POSE.copy()
        amp = min(self._speed[i, k] / 6.0, 1.0)
        swing = math.sin(phase) * amp
        for side, sign in (("left", 1.0), ("right", -1.0)):
            pose[KP[f"{side}_wrist"], 0] += sign * 0.35 * swing
            pose[KP[f"{side}_elbow"], 0] += sign * 0.15 * swing
            pose[KP[f"{side}_ankle"], 0] -= sign * 0.25 * swing
            pose[KP[f"{side}_knee"], 0] -= sign * 0.12 * swing
        c = float(self._crouch[i, k])
        if c < 0.999:  # crouch / lie down: lower everything, lean the upper body forward
            lean = (1.0 - c) * 0.55 * np.clip((pose[:, 2] - 0.5) / 1.1, 0.0, 1.0)
            pose[:, 0] += lean
            pose[:, 2] *= c
        yaw = self._yaw[i, k]
        ca, sa = math.cos(yaw), math.sin(yaw)
        Rz = np.array([[ca, -sa, 0], [sa, ca, 0], [0, 0, 1.0]])
        out = pose @ Rz.T
        out[:, :2] += self._xy[i, k]
        out[:, 2] += 0.025 * abs(swing) * c
        return out

    def _build_ball(self) -> None:
        n, fps = self.n_frames, self.fps
        ids = {a.id: k for k, a in enumerate(self.actors)}
        qb, wr = ids[1], ids[9]
        ball = np.zeros((n, 3))
        carrier = np.full(n, -1)  # index of the actor holding the ball
        g = 9.81
        T_snap0, T_snap1, T_throw0, T_throw1, T_tackle = 1.5, 2.0, 3.3, 4.6, 5.95

        def at(t: float) -> int:  # frame of an event, clamped so short clips still build
            return min(int(t * fps), n - 1)

        for i in range(n):
            t = i / fps
            if t < T_snap0:
                ball[i] = [0.15, 0.0, 0.16]
            elif t < T_snap1:  # the snap: a low arc from the centre to the quarterback's hands
                u = (t - T_snap0) / (T_snap1 - T_snap0)
                p0, p1 = (
                    np.array([0.15, 0.0, 0.5]),
                    self.poses[at(T_snap1), qb, KP["left_wrist"]] * 0.5
                    + self.poses[at(T_snap1), qb, KP["right_wrist"]] * 0.5,
                )
                ball[i] = (
                    p0
                    + (p1 - p0) * u
                    + [0, 0, 0.5 * g * (T_snap1 - T_snap0) ** 2 / 2 * 4 * u * (1 - u) / 2]
                )
            elif t < T_throw0:
                ball[i] = self._hands(i, qb)
                carrier[i] = qb
            elif t < T_throw1:  # thrown: ballistic flight from the passer's hand to the catch point
                u = (t - T_throw0) / (T_throw1 - T_throw0)
                p0 = self._hands(at(T_throw0), qb) + np.array([0.0, 0.0, 0.5])
                p1 = self._hands(at(T_throw1), wr)
                T = T_throw1 - T_throw0
                vz = (p1[2] - p0[2] + 0.5 * g * T * T) / T
                tt = u * T
                ball[i] = [
                    p0[0] + (p1[0] - p0[0]) * u,
                    p0[1] + (p1[1] - p0[1]) * u,
                    p0[2] + vz * tt - 0.5 * g * tt * tt,
                ]
            elif t < T_tackle:
                ball[i] = self._hands(i, wr)
                carrier[i] = wr
            else:  # lost in the pile, then spotted on the ground
                h = self._hands(i, wr)
                ball[i] = [h[0], h[1], max(0.13, min(h[2], 0.45))]
                carrier[i] = wr if t < 7.2 else -1
                if t >= 7.2:
                    ball[i] = ball[max(at(7.2) - 1, 0)]
        self.ball = ball
        self.ball_carrier = carrier
        self.sideline_ball = np.array([-3.0, -27.5, 0.13])

    def _hands(self, i: int, k: int) -> np.ndarray:
        p = self.poses[i, k]
        return (
            0.5 * (p[KP["left_wrist"]] + p[KP["right_wrist"]])
            + np.array([0.0, 0.0, 0.18]) * self._crouch[i, k]
        )

    # ------------------------------------------------------------------ ground truth
    def player_pose(self, actor_id: int, frame: int) -> np.ndarray:
        return self.poses[frame, self.actor_ids.index(actor_id)]

    def ball_position(self, frame: int, which: int = 1) -> np.ndarray:
        return self.ball[frame].copy() if which == 1 else self.sideline_ball.copy()

    def ground_truth(self) -> dict[str, list[dict[int, np.ndarray]]]:
        """Track tables in metres: ``players``, ``officials`` (roots), ``ball`` (two balls)."""
        idx = {a: k for k, a in enumerate(self.actor_ids)}
        out: dict[str, list[dict[int, np.ndarray]]] = {"players": [], "officials": [], "ball": []}
        for i in range(self.n_frames):
            out["players"].append({a: self.roots[i, idx[a]].copy() for a in self.player_ids})
            out["officials"].append({a: self.roots[i, idx[a]].copy() for a in self.official_ids})
            out["ball"].append({1: self.ball[i].copy(), 2: self.sideline_ball.copy()})
        return out

    def true_speeds(self, window_s: float = 0.2) -> list[dict[int, float]]:
        """Smoothed true root speeds (m/s), for scoring reported speeds."""
        w = max(1, round(window_s * self.fps))
        sp = self._speed
        sm = np.stack(
            [
                np.convolve(
                    np.pad(sp[:, k], (w, w), mode="edge"),
                    np.ones(2 * w + 1) / (2 * w + 1),
                    mode="valid",
                )
                for k in range(sp.shape[1])
            ],
            axis=1,
        )
        return [
            {a: float(sm[i, k]) for k, a in enumerate(self.actor_ids)} for i in range(self.n_frames)
        ]

    def contact_pairs(
        self, dist: float = 1.0, frame: int | None = None
    ) -> list[tuple[int, int, int]]:
        """(frame, actor, actor) triples within ``dist`` metres (for describing the play)."""
        out = []
        frames = range(self.n_frames) if frame is None else [frame]
        for i in frames:
            xy = self._xy[i]
            d = np.linalg.norm(xy[:, None] - xy[None], axis=-1)
            for a in range(len(xy)):
                for b in range(a + 1, len(xy)):
                    if d[a, b] < dist:
                        out.append((i, self.actor_ids[a], self.actor_ids[b]))
        return out

    # ------------------------------------------------------------------ occlusion
    def _cylinders(self, frame: int) -> tuple[np.ndarray, np.ndarray]:
        xy = self._xy[frame]
        top = self.poses[frame, :, :, 2].max(axis=1) + 0.05
        return xy, top

    def view(self, cam_id: str, frame: int) -> dict[str, np.ndarray]:
        """Per camera and frame: projected keypoints, which are visible, and occlusion per actor."""
        key = (cam_id, frame)
        if key in self._cache:
            return self._cache[key]
        cam = self.cameras[cam_id]
        w, h = cam.image_size
        A = len(self.actors)
        pts = self.poses[frame].reshape(-1, 3)
        uv = cam.project(pts).reshape(A, NUM_KEYPOINTS, 2)
        depth = cam.depth(pts).reshape(A, NUM_KEYPOINTS)
        inside = (
            (depth > 0.5)
            & (uv[..., 0] >= 0)
            & (uv[..., 0] < w)
            & (uv[..., 1] >= 0)
            & (uv[..., 1] < h)
        )
        occluded = self._occluded(cam.center, self.poses[frame], frame)
        out = {"uv": uv, "depth": depth, "inside": inside, "occluded": occluded}
        if len(self._cache) > 4000:
            self._cache.clear()
        self._cache[key] = out
        return out

    def _occluded(
        self,
        centre: np.ndarray,
        pts: np.ndarray,
        frame: int,
        radius: float = 0.32,
        exclude: int | None = None,
    ) -> np.ndarray:
        """Is the segment camera -> point blocked by another actor's body cylinder?  pts: (A, K, 3)."""
        xy, top = self._cylinders(frame)
        A = pts.shape[0]
        d = pts - centre  # (A, K, 3)
        dxy = d[..., :2]
        denom = np.maximum((dxy**2).sum(-1), 1e-9)  # (A, K)
        rel = (
            xy[None, None, :, :] - centre[:2]
        )  # (1, 1, A, 2) cylinder centres relative to the camera
        s = np.clip((rel * dxy[:, :, None, :]).sum(-1) / denom[:, :, None], 0.0, 1.0)  # (A, K, A)
        closest = centre[:2] + s[..., None] * dxy[:, :, None, :]
        near = ((closest - xy[None, None]) ** 2).sum(-1) < radius**2
        z_at = centre[2] + s * d[:, :, None, 2]
        blocks = near & (z_at >= 0) & (z_at <= top[None, None, :]) & (s < 0.985)
        for k in range(A):
            blocks[k, :, k] = False  # nobody hides themselves
        if exclude is not None:
            blocks[:, :, exclude] = False
        return blocks.any(axis=2)

    # ------------------------------------------------------------------ rendering
    def render(self, cam_id: str, frame: int) -> np.ndarray:
        """A plausible picture: grass, yard lines, team-coloured stick figures, the ball."""
        cam = self.cameras[cam_id]
        img = self._background(cam_id).copy()
        order = np.argsort(-self.view(cam_id, frame)["depth"].mean(axis=1))
        v = self.view(cam_id, frame)
        for k in order:
            col = TEAM_BGR[self.actors[k].team]
            uv = v["uv"][k]
            ok = v["inside"][k] | (v["depth"][k] > 0.5)
            scale = max(
                2, int(2.6 * self.cameras[cam_id].K[0, 0] / max(v["depth"][k].mean(), 1.0) * 0.12)
            )
            for a, b in COCO_EDGES:
                if ok[a] and ok[b] and np.abs(uv[[a, b]]).max() < 1e4:
                    cv2.line(
                        img,
                        tuple(int(q) for q in uv[a]),
                        tuple(int(q) for q in uv[b]),
                        col,
                        scale,
                        cv2.LINE_AA,
                    )
            if ok[0] and np.abs(uv[0]).max() < 1e4:
                cv2.circle(
                    img,
                    tuple(int(q) for q in uv[0]),
                    int(scale * 1.5),
                    (235, 235, 235),
                    -1,
                    cv2.LINE_AA,
                )
        for pos in (self.ball[frame], self.sideline_ball):
            uvb = cam.project(pos[None])[0]
            if cam.depth(pos[None])[0] > 0.5 and np.abs(uvb).max() < 1e4:
                cv2.ellipse(
                    img,
                    (int(uvb[0]), int(uvb[1])),
                    (5, 3),
                    0,
                    0,
                    360,
                    (40, 80, 150),
                    -1,
                    cv2.LINE_AA,
                )
        return img

    def _background(self, cam_id: str) -> np.ndarray:
        """Grass and field markings as one camera sees them (the same in every frame: cached)."""
        cache = self.__dict__.setdefault("_bg_cache", {})
        if cam_id not in cache:
            cam = self.cameras[cam_id]
            w, h = cam.image_size
            img = np.full((h, w, 3), (52, 112, 58), np.uint8)
            img[: h // 5] = (50, 104, 54)
            for x in np.arange(-60, 80, 5 * YARD):
                self._line(img, cam, (x, -HALF_WIDTH, 0), (x, HALF_WIDTH, 0), (210, 220, 210), 1)
            for y in (-HALF_WIDTH, HALF_WIDTH):
                self._line(img, cam, (-60, y, 0), (80, y, 0), (235, 240, 235), 2)
            self._line(
                img, cam, (0, -HALF_WIDTH, 0), (0, HALF_WIDTH, 0), (60, 190, 235), 2
            )  # line of scrimmage
            cache[cam_id] = img
        return cache[cam_id]

    @staticmethod
    def _line(img, cam, a, b, color, thick):
        pts = np.linspace(a, b, 24)
        uv, front = cam.project(pts), cam.depth(pts) > 0.3
        for i in range(len(pts) - 1):
            if front[i] and front[i + 1] and np.abs(uv[[i, i + 1]]).max() < 1e4:
                cv2.line(
                    img,
                    tuple(int(q) for q in uv[i]),
                    tuple(int(q) for q in uv[i + 1]),
                    color,
                    thick,
                    cv2.LINE_AA,
                )


# ----------------------------------------------------------------------------- detector simulation


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    iw = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = iw * ih
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


class FootballPoseTracker:
    """``PoseTracker`` for one camera: simulated pose detections with a BoT-SORT-like local ID.

    Stateful (like the real thing) - feed frames in order.
    """

    def __init__(self, scene: FootballScene, camera_id: str):
        self.scene, self.camera_id = scene, camera_id
        self._cam_index = list(scene.cameras).index(camera_id)
        self._local: dict[int, int] = {}
        self._last_seen: dict[int, int] = {}
        self._counter = 0
        self.swaps = (
            0  # how many identity swaps / resets the simulated tracker made (for reporting)
        )

    def _new_id(self) -> int:
        self._counter += 1
        return 100 * (self._cam_index + 1) + self._counter

    def track(self, frame: CameraFrame) -> list[PersonDetection2D]:
        sc, d = self.scene, self.scene.difficulty
        cam = sc.cameras[self.camera_id]
        f = frame.index
        rng = np.random.default_rng([sc.seed, self._cam_index, f])
        v = sc.view(self.camera_id, f)
        uv, inside, occluded = v["uv"], v["inside"], v["occluded"]
        dets: dict[int, PersonDetection2D] = {}
        for k, a in enumerate(sc.actors):
            seen = inside[k]
            visible = seen & ~occluded[k] & (rng.random(NUM_KEYPOINTS) >= d.keypoint_dropout)
            n_seen = int(seen.sum())
            if visible.sum() < 5 or n_seen == 0:
                continue
            occ = float((seen & occluded[k]).sum()) / n_seen
            pts = uv[k][seen]
            height_px = float(pts[:, 1].max() - pts[:, 1].min()) if len(pts) > 1 else 0.0
            p = d.detect_prob * (0.45 + 0.55 * min(1.0, height_px / 40.0)) * (1.0 - 0.55 * occ)
            if rng.random() > p:
                continue
            sigma = d.noise_px * (1.0 + 1.5 * occ) + 0.3
            noisy = uv[k] + rng.normal(0.0, sigma, (NUM_KEYPOINTS, 2))
            bad = rng.random(NUM_KEYPOINTS) < d.outlier_prob
            noisy[bad] += rng.normal(0.0, 14.0, (int(bad.sum()), 2))
            kp = np.column_stack([noisy, np.where(visible, 0.9, 0.0)])
            vis = noisy[visible]
            m = 4.0 + 0.04 * height_px
            bbox = np.array(
                [vis[:, 0].min() - m, vis[:, 1].min() - m, vis[:, 0].max() + m, vis[:, 1].max() + m]
            )
            emb = sc._appearance[a.id] + rng.normal(0.0, 0.03, 16)
            if occ > 0.2:  # an occluder's colours leak into the crop
                other = sc._appearance[sc.actor_ids[int(rng.integers(len(sc.actors)))]]
                emb = (1.0 - 0.5 * occ) * emb + 0.5 * occ * other
            dets[a.id] = PersonDetection2D(
                self.camera_id,
                -1,
                bbox,
                float(0.9 - 0.3 * occ),
                kp,
                FootballScene._unit(np.abs(emb)),
            )

        # local tracker: new IDs after gaps, swaps when two boxes overlap
        for aid in dets:
            gap = f - self._last_seen.get(aid, -(10**9))
            if aid not in self._local or (gap > 12 and rng.random() < d.new_id_after_gap):
                if aid in self._local:
                    self.swaps += 1
                self._local[aid] = self._new_id()
            self._last_seen[aid] = f
        ids = list(dets)
        for i in range(len(ids)):
            for j in range(i + 1, len(ids)):
                if (
                    _iou(dets[ids[i]].bbox_xyxy, dets[ids[j]].bbox_xyxy) > 0.25
                    and rng.random() < d.swap_prob
                ):
                    self._local[ids[i]], self._local[ids[j]] = (
                        self._local[ids[j]],
                        self._local[ids[i]],
                    )
                    self.swaps += 1
        for aid, det in dets.items():
            det.local_track_id = self._local[aid]
            det.gt_actor = aid  # exact identity, for diagnostics only - no tracker may read it
        out = list(dets.values())

        if rng.random() < d.ghost_prob:  # a spurious person-like detection at a random place
            x, y = rng.uniform(-30, 55), rng.uniform(-34, 34)
            base = np.array(
                [
                    [x + dx, y + dy, z]
                    for dx, dy, z in [
                        (0.0, 0.0, 1.6),
                        (0.1, 0.2, 1.4),
                        (-0.1, 0.2, 1.4),
                        (0.0, 0.0, 1.0),
                        (0.1, 0.1, 0.5),
                        (0.1, -0.1, 0.1),
                    ]
                ]
            )
            guv = cam.project(base)
            if cam.depth(base).min() > 0.5 and np.abs(guv).max() < 1e4:
                kp = np.zeros((NUM_KEYPOINTS, 3))
                for ki, q in zip((0, 5, 6, 11, 13, 15), guv, strict=True):
                    kp[ki] = [q[0], q[1], 0.7]
                bb = np.array(
                    [
                        guv[:, 0].min() - 6,
                        guv[:, 1].min() - 6,
                        guv[:, 0].max() + 6,
                        guv[:, 1].max() + 6,
                    ]
                )
                out.append(
                    PersonDetection2D(
                        self.camera_id,
                        self._new_id(),
                        bb,
                        0.5,
                        kp,
                        FootballScene._unit(np.abs(rng.normal(size=16))),
                    )
                )
        return out


class FootballEquipmentDetector:
    """``EquipmentDetector`` for one camera: the game ball (when carried, half hidden) and a sideline ball."""

    def __init__(self, scene: FootballScene, camera_id: str):
        self.scene, self.camera_id = scene, camera_id
        self._cam_index = list(scene.cameras).index(camera_id)

    def detect(self, frame: CameraFrame) -> list[EquipmentDetection2D]:
        sc = self.scene
        cam = sc.cameras[self.camera_id]
        w, h = cam.image_size
        f = frame.index
        rng = np.random.default_rng([sc.seed, self._cam_index, f, 7])
        out: list[EquipmentDetection2D] = []
        for which, pos in ((1, sc.ball[f]), (2, sc.sideline_ball)):
            p = pos[None]
            uvb = cam.project(p)[0]
            z = float(cam.depth(p)[0])
            if z <= 0.5 or not (0 <= uvb[0] < w and 0 <= uvb[1] < h):
                continue
            carrier = int(sc.ball_carrier[f]) if which == 1 else -1
            blocked = bool(
                sc._occluded(cam.center, p[None], f, exclude=carrier if carrier >= 0 else None)[
                    0, 0
                ]
            )
            size = 0.23 * cam.K[0, 0] / z
            prob = 0.92 * min(1.0, size / 6.0)
            if blocked:
                prob *= 0.1
            if carrier >= 0:
                prob *= 0.55  # tucked against the body
            near_pile = (
                sum(
                    1 for k in range(len(sc.actors)) if np.linalg.norm(sc._xy[f, k] - pos[:2]) < 1.0
                )
                >= 3
            )
            if which == 1 and near_pile and f / sc.fps > 5.9:
                prob *= 0.25
            if rng.random() > prob:
                continue
            c = uvb + rng.normal(0.0, 1.1 + 0.06 * size, 2)
            out.append(
                EquipmentDetection2D(
                    self.camera_id,
                    BALL_LABEL,
                    np.array([c[0] - size / 2, c[1] - size / 2, c[0] + size / 2, c[1] + size / 2]),
                    0.8,
                )
            )
        if rng.random() < 0.01:  # a white yard marker mistaken for a ball
            c = np.array([rng.uniform(0, w), rng.uniform(h * 0.3, h)])
            out.append(
                EquipmentDetection2D(
                    self.camera_id,
                    BALL_LABEL,
                    np.array([c[0] - 3, c[1] - 3, c[0] + 3, c[1] + 3]),
                    0.3,
                )
            )
        return out


class FootballFrameSource:
    """``FrameSource`` for the scene.  ``render=False`` yields tiny blank images (fast, for scoring)."""

    def __init__(self, scene: FootballScene, render: bool = False):
        self.scene, self.fps, self.render = scene, scene.fps, render
        self._blank = np.zeros((9, 16, 3), np.uint8)

    def __len__(self) -> int:
        return self.scene.n_frames

    def __iter__(self) -> Iterator[SyncedFrameSet]:
        for i in range(self.scene.n_frames):
            t = i / self.fps
            frames = {
                cid: CameraFrame(
                    cid,
                    i,
                    t,
                    self.scene.render(cid, i) if self.render else self._blank,
                    source_index=i,
                )
                for cid in self.scene.cameras
            }
            yield SyncedFrameSet(i, t, frames)

    def close(self) -> None:
        pass


def team_of_embedding_hint(scene: FootballScene) -> Mapping[int, int]:
    """Which team each actor belongs to (ground truth, for scoring team assignment)."""
    return dict(scene.team_of)
