import numpy as np
import pytest

from sportstrack.skeleton import NUM_KEYPOINTS
from sportstrack.synthetic import SyntheticScene
from sportstrack.types import Equipment3D, Player3D


@pytest.fixture(scope="session")
def scene() -> SyntheticScene:
    return SyntheticScene(n_players=2, n_cameras=4, n_frames=60)


def make_player(gid: int = 1, keypoints: np.ndarray | None = None) -> Player3D:
    kp = np.full((NUM_KEYPOINTS, 3), np.nan) if keypoints is None else keypoints
    return Player3D(
        global_id=gid,
        keypoints=kp,
        confidence=np.ones(NUM_KEYPOINTS),
        n_views=np.full(NUM_KEYPOINTS, 3),
        reproj_error_px=np.zeros(NUM_KEYPOINTS),
    )


def make_equipment(
    pos, vel=(0.0, 0.0, 0.0), tid: int = 1, label: str = "sports ball"
) -> Equipment3D:
    return Equipment3D(tid, label, np.array(pos, dtype=float), np.array(vel, dtype=float), True)
