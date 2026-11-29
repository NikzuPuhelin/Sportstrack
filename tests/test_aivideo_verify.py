"""Did the generated video follow the tracking?  (With a stand-in detector: no model is needed.)"""

import json

import cv2
import numpy as np
import pytest

from sportstrack.aivideo.demo import football_scene
from sportstrack.aivideo.pack import PackOptions, build_pack
from sportstrack.aivideo.verify import (
    MATCH_MAX,
    Detection,
    VerifyError,
    match_frame,
    summarize,
    verify_clip,
)

from .aivideo_helpers import skeleton, skeleton_detector


def control(cx, foot=300.0, h=150.0):
    kp = skeleton(cx, foot, h)
    return kp, np.full(17, 0.9), h


def detection(cx, foot=300.0, h=150.0, dx=0.0, dy=0.0, conf=0.9):
    kp = skeleton(cx + dx, foot + dy, h)
    box = np.array([kp[:, 0].min(), kp[:, 1].min(), kp[:, 0].max(), kp[:, 1].max()])
    return Detection(np.column_stack([kp, np.full(17, conf)]), box, 0.9)


# ------------------------------------------------------------------------------- matching


def test_the_right_people_in_the_right_places_all_match_with_exact_joints():
    r = match_frame(
        [control(100), control(300)], [detection(300), detection(100)]
    )  # (found in another order)
    assert (r["control"], r["detected"], r["matched"]) == (2, 2, 2)
    assert r["joints"] == 34 and r["within10"] == 34 and r["within20"] == 34


def test_joint_accuracy_is_measured_in_body_heights():
    near = match_frame(
        [control(100)], [detection(100, dx=0.05 * 150)]
    )  # 5 % of the body height off
    assert near["within10"] == near["joints"] == 17
    off = match_frame(
        [control(100)], [detection(100, dx=0.15 * 150)]
    )  # 15 %: inside 20 %, outside 10 %
    assert off["matched"] == 1 and off["within10"] == 0 and off["within20"] == off["joints"]
    far = match_frame(
        [control(100)], [detection(100, dx=0.4 * 150)]
    )  # the same person, badly placed: still matched
    assert far["matched"] == 1 and far["within20"] == 0
    gone = match_frame(
        [control(100)], [detection(100, dx=(MATCH_MAX + 0.2) * 150)]
    )  # another person altogether
    assert gone["matched"] == 0


def test_an_invented_person_and_a_missing_one_are_counted():
    invented = match_frame([control(100)], [detection(100), detection(400)])
    assert (invented["control"], invented["detected"], invented["matched"]) == (1, 2, 1)
    missing = match_frame([control(100), control(300)], [detection(100)])
    assert (missing["control"], missing["detected"], missing["matched"]) == (2, 1, 1)
    assert (
        match_frame([], [detection(1)])["matched"] == 0
        and match_frame([control(1)], [])["matched"] == 0
    )


def test_two_people_are_not_matched_to_the_same_detection():
    r = match_frame([control(100), control(110)], [detection(105)])
    assert r["matched"] == 1  # one detection, one match


def test_unsure_detected_joints_are_not_compared():
    d = detection(100)
    d.kp[:8, 2] = 0.0  # the detector is unsure of half the joints
    r = match_frame([control(100)], [d])
    assert r["matched"] == 1 and r["joints"] == 9


def test_the_summary_combines_recall_precision_and_joint_accuracy():
    perfect = summarize([match_frame([control(100)], [detection(100)])] * 3)
    assert (
        perfect["recall"] == perfect["precision"] == perfect["pck_0.1"] == 1.0
        and perfect["score"] == 1.0
    )
    sloppy = summarize([match_frame([control(100)], [detection(100, dx=0.15 * 150)])] * 3)
    assert (
        0.0 < sloppy["score"] < perfect["score"]
        and sloppy["pck_0.1"] == 0.0
        and sloppy["pck_0.2"] == 1.0
    )
    invented = summarize(
        [match_frame([control(100)], [detection(100), detection(400), detection(500)])]
    )
    assert (
        invented["recall"] == 1.0
        and invented["precision"] == pytest.approx(1 / 3, abs=1e-3)
        and invented["score"] < 0.6
    )
    nothing = summarize([match_frame([control(100)], [])])
    assert nothing["score"] == 0.0 and nothing["recall"] == 0.0 and nothing["precision"] is None


# ------------------------------------------------------------------------------- a clip against a video


@pytest.fixture(scope="module")
def clip(tmp_path_factory):
    out = tmp_path_factory.mktemp("pack")
    build_pack(
        "football simulator",
        out / "pack",
        PackOptions(
            model="generic",
            view="follow",
            sport="football",
            frames=9,
            fps=8.0,
            size=(320, 192),
            max_clips=1,
            controls=("pose",),
        ),
        scene=football_scene(duration_s=3.0),
    )
    return out / "pack" / "clips" / "clip_000"


def test_a_video_that_shows_exactly_the_tracked_people_scores_one(clip):
    res = verify_clip(clip, clip / "pose.mp4", detect=skeleton_detector(clip), min_px=10)
    assert (
        res["frames"] == 9
        and res["score"] > 0.97
        and res["recall"] == res["precision"] == 1.0
        and res["notes"] == []
    )
    assert len(res["per_frame"]) == 9 and res["tracked_people"] > 10


def test_a_shifted_a_thinned_and_a_padded_video_score_lower_in_their_own_way(clip):
    perfect = verify_clip(clip, clip / "pose.mp4", detect=skeleton_detector(clip), min_px=10)[
        "score"
    ]
    shifted = verify_clip(
        clip, clip / "pose.mp4", detect=skeleton_detector(clip, dx=6.0), min_px=10
    )  # people are 18-37 px tall
    elsewhere = verify_clip(
        clip, clip / "pose.mp4", detect=skeleton_detector(clip, dx=80.0), min_px=10
    )
    thinned = verify_clip(
        clip, clip / "pose.mp4", detect=skeleton_detector(clip, drop=8), min_px=10
    )
    padded = verify_clip(
        clip, clip / "pose.mp4", detect=skeleton_detector(clip, extra=4), min_px=10
    )
    assert shifted["recall"] > 0.8 and shifted["pck_0.1"] < 0.5 and shifted["score"] < 0.8 * perfect
    assert (
        elsewhere["recall"] < 0.1 and elsewhere["score"] < shifted["score"]
    )  # nobody is where the tracking says
    assert thinned["recall"] < 0.7 and thinned["precision"] == 1.0 and thinned["score"] < perfect
    assert padded["precision"] < 0.9 and padded["recall"] == 1.0 and padded["score"] < perfect
    blank = verify_clip(clip, clip / "pose.mp4", detect=lambda img: [], min_px=10)
    assert blank["score"] == 0.0 and blank["recall"] == 0.0


def test_every_nth_frame_can_be_looked_at(clip):
    calls = []

    def detect(img):
        calls.append(1)
        return []

    res = verify_clip(clip, clip / "pose.mp4", detect=detect, stride=3, min_px=10)
    assert len(calls) == 3 and res["frames"] == 3


def test_differences_in_size_and_length_are_noted_and_positions_scaled(clip, tmp_path):
    big = tmp_path / "big.mp4"
    cap = cv2.VideoCapture(str(clip / "pose.mp4"))
    vw = cv2.VideoWriter(str(big), cv2.VideoWriter_fourcc(*"mp4v"), 8.0, (640, 384))
    for _ in range(6):  # 6 frames of 9, at twice the size
        _, img = cap.read()
        vw.write(cv2.resize(img, (640, 384)))
    vw.release()
    cap.release()
    sk = json.loads((clip / "skeletons.json").read_text())
    scaled = []

    def detect(
        img,
    ):  # the detector finds people at twice the coordinates, as it would in the bigger video
        k = len(scaled)
        scaled.append(1)
        out = []
        for p in sk["frames"][k]["people"]:
            kp = np.array(
                [
                    [np.nan, np.nan, 0.0] if j is None else [j[0] * 2, j[1] * 2, j[2]]
                    for j in p["kp"]
                ]
            )
            ok = np.isfinite(kp[:, 0])
            out.append(
                Detection(
                    np.nan_to_num(kp),
                    np.array([kp[ok, 0].min(), kp[ok, 1].min(), kp[ok, 0].max(), kp[ok, 1].max()]),
                    0.9,
                )
            )
        return out

    res = verify_clip(clip, big, detect=detect, min_px=10)
    assert res["frames"] == 6 and res["score"] > 0.97
    assert any("6 frames" in n and "9" in n for n in res["notes"]) and not any(
        "shapes differ" in n for n in res["notes"]
    )
    tall = tmp_path / "tall.mp4"
    vw = cv2.VideoWriter(str(tall), cv2.VideoWriter_fourcc(*"mp4v"), 8.0, (160, 288))
    for _ in range(9):
        vw.write(np.zeros((288, 160, 3), np.uint8))
    vw.release()
    assert any(
        "shapes differ" in n
        for n in verify_clip(clip, tall, detect=lambda i: [], min_px=10)["notes"]
    )


def test_what_cannot_be_compared_is_an_error(clip, tmp_path):
    with pytest.raises(VerifyError, match=r"no skeletons\.json"):
        verify_clip(tmp_path, clip / "pose.mp4", detect=lambda i: [])
    with pytest.raises(VerifyError, match="cannot open"):
        verify_clip(clip, tmp_path / "missing.mp4", detect=lambda i: [])
    empty = tmp_path / "empty.mp4"
    empty.write_bytes(b"")
    with pytest.raises(VerifyError):
        verify_clip(clip, empty, detect=lambda i: [])
