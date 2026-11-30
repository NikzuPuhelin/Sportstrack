"""The football demo renders its play once and keeps it on disk - as plain arrays, nothing to unpickle."""

import zipfile

import cv2
import numpy as np
import pytest

from sportstrack.football import FootballScene
from sportstrack.live.virtual import prepare_football_frames


@pytest.fixture
def scene():
    return FootballScene(seed=3, duration_s=0.4, n_cameras=2)


def test_the_second_preparation_reads_the_cache_and_gets_the_same_pictures(
    scene, tmp_path, monkeypatch
):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    first = prepare_football_frames(scene)
    files = list((tmp_path / "sportstrack").glob("football_*.npz"))
    assert len(files) == 1
    with zipfile.ZipFile(files[0]) as z:  # arrays only: np.load(..., allow_pickle=False) reads it
        assert all(name.endswith(".npy") for name in z.namelist())

    def no_rendering(*args, **kwargs):
        raise AssertionError("rendered again instead of reading the cache")

    monkeypatch.setattr(scene, "render", no_rendering)
    second = prepare_football_frames(scene)
    assert set(second) == set(first) == set(scene.cameras)
    for cid in first:
        assert len(second[cid]) == len(first[cid]) == scene.n_frames
        for a, b in zip(first[cid], second[cid], strict=True):
            assert np.array_equal(a.ravel(), b.ravel())
        img = cv2.imdecode(second[cid][0], cv2.IMREAD_COLOR)
        assert img.shape[:2] == scene.cameras[cid].image_size[::-1]


def test_a_damaged_cache_is_rendered_again(scene, tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    prepare_football_frames(scene)
    (cache,) = (tmp_path / "sportstrack").glob("football_*.npz")
    cache.write_bytes(b"not a zip file")
    frames = prepare_football_frames(scene)
    assert len(frames) == len(scene.cameras) and np.load(cache, allow_pickle=False) is not None
