"""A play to try the replay tools on without any footage: the NFL-style scenario of :mod:`sportstrack.football`.

Its world is exact (22 players, 2 officials, the ball, six calibrated cameras), so the scene made from it is a
clean 3D tracking result - what a well-calibrated multi-camera rig gives - and the log written from it is a real
``tracking.jsonl`` that :func:`~sportstrack.aivideo.scene.load_scene` reads like any other.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..export import JsonlExporter
from ..football import BALL_LABEL, TEAM_OFFICIAL, FootballScene
from ..skeleton import COCO_KEYPOINTS, NUM_KEYPOINTS
from ..types import Equipment3D, FrameResult, Player3D
from .scene import Ball, Person, ReplayScene, _project_person

DEMO_CAMERA = "cam3"  # a sideline camera: the play side-on


def football_scene(
    seed: int = 0, duration_s: float = 8.0, fps: float = 30.0, camera: str = DEMO_CAMERA
) -> ReplayScene:
    """The simulated play as a :class:`ReplayScene` (3D, exact)."""
    fs = FootballScene(seed=seed, fps=fps, duration_s=duration_s, n_cameras=6)
    cam = fs.cameras[camera]
    n = fs.n_frames
    people = []
    for k, aid in enumerate(fs.actor_ids):
        xyz = fs.poses[:, k].astype(float).copy()
        conf = np.ones((n, NUM_KEYPOINTS))
        xy, box, conf = _project_person(cam, xyz, conf)
        team = fs.team_of[aid]
        people.append(Person(aid, xy, conf, box, team, None, xyz, np.zeros(n, bool)))
    ball_xyz = fs.ball.astype(float).copy()
    ball_xy = np.full((n, 2), np.nan)
    ok = np.isfinite(ball_xyz).all(axis=1)
    ball_xy[ok] = cam.project(ball_xyz[ok])
    times = np.arange(n) / fps
    scene = ReplayScene(
        "3d", fps, tuple(cam.image_size), times, np.arange(n), people, Ball(ball_xy, np.ones(n, bool), ball_xyz), [],
        dict(fs.cameras), camera, "football",
        {"log": f"football simulator, seed {seed}", "mode": "3d", "window_s": [0.0, float(times[-1])], "frames": n, "camera": camera, "cleaned": []},
    )  # fmt: skip
    return scene


def write_football_log(
    path: str | Path, seed: int = 0, duration_s: float = 8.0, fps: float = 30.0
) -> Path:
    """Write the simulated play as a 3D ``tracking.jsonl`` (cameras calibrated in the header)."""
    fs = FootballScene(seed=seed, fps=fps, duration_s=duration_s, n_cameras=6)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    log = JsonlExporter(
        path,
        {
            "fps": fps,
            "keypoint_names": list(COCO_KEYPOINTS),
            "config": {},
            "source": "football simulator",
        },
        mode="3d",
        cameras={cid: {"calibration": cam.to_dict()} for cid, cam in fs.cameras.items()},
    )
    try:
        for i in range(fs.n_frames):
            players = []
            for k, aid in enumerate(fs.actor_ids):
                kp = fs.poses[i, k].astype(float)
                players.append(
                    Player3D(
                        global_id=aid,
                        keypoints=kp,
                        confidence=np.ones(NUM_KEYPOINTS),
                        n_views=np.full(NUM_KEYPOINTS, 4),
                        reproj_error_px=np.full(NUM_KEYPOINTS, 0.5),
                        team=int(fs.team_of[aid]),
                        root_filtered=kp[[11, 12]].mean(axis=0),
                    )
                )
            ball = Equipment3D(
                track_id=1,
                label=BALL_LABEL,
                position=fs.ball[i].astype(float),
                velocity=np.zeros(3),
                observed=True,
                score=0.9,
            )
            log.write(FrameResult(i, i / fps, players, [ball], []))
    finally:
        log.close()
    return path


__all__ = ["DEMO_CAMERA", "TEAM_OFFICIAL", "football_scene", "write_football_log"]
