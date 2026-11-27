"""The YOLO wrappers need weights, but their result parsing is plain numpy and testable.

These tests use stand-ins shaped like Ultralytics ``Results`` objects (attribute names follow the
Ultralytics API: ``boxes.xyxy/conf/cls/id`` and ``keypoints.xy/conf``).  They verify our parsing
logic, not the real library - see the README's "Verification status".
"""

from types import SimpleNamespace as NS

import numpy as np

from sportstrack.detection import (
    ColorHistogramEncoder,
    parse_detect_results,
    parse_pose_results,
    reid_distance,
)


def _pose_result(ids, kconf):
    n = len(kconf)
    return NS(
        boxes=NS(
            xyxy=np.tile([10.0, 20.0, 110.0, 220.0], (n, 1)),
            conf=np.full(n, 0.9),
            id=None if ids is None else np.array(ids, dtype=float),
        ),
        keypoints=NS(
            xy=np.tile(np.arange(34, dtype=float).reshape(17, 2), (n, 1, 1)),
            conf=np.array(kconf, dtype=float),
        ),
    )


def test_pose_parsing_zeroes_low_confidence_keypoints_and_keeps_ids():
    kconf = [np.linspace(0.0, 1.0, 17), np.full(17, 0.6)]
    dets = parse_pose_results(_pose_result([4, 9], kconf), "camX", keypoint_conf_min=0.5)
    assert [d.local_track_id for d in dets] == [4, 9]
    assert all(d.camera_id == "camX" and d.keypoints.shape == (17, 3) for d in dets)
    c = dets[0].keypoints[:, 2]
    assert (c[np.linspace(0, 1, 17) < 0.5] == 0).all() and (
        c[np.linspace(0, 1, 17) >= 0.5] > 0
    ).all()
    assert (dets[1].keypoints[:, 2] == 0.6).all()
    assert np.allclose(dets[0].keypoints[3, :2], [6.0, 7.0])  # coordinates are preserved


def test_pose_parsing_without_tracker_ids_or_detections():
    dets = parse_pose_results(_pose_result(None, [np.ones(17)]), "c")
    assert dets[0].local_track_id == -1
    assert parse_pose_results(NS(boxes=None, keypoints=None), "c") == []
    assert parse_pose_results(NS(boxes=NS(xyxy=np.zeros((0, 4))), keypoints=NS()), "c") == []


def test_equipment_parsing_filters_by_label_allowlist():
    names = {0: "person", 32: "sports ball", 38: "tennis racket", 56: "chair"}
    result = NS(
        boxes=NS(
            xyxy=np.array(
                [[0, 0, 10, 10], [5, 5, 9, 9], [1, 1, 50, 50], [2, 2, 3, 3]], dtype=float
            ),
            conf=np.array([0.9, 0.5, 0.7, 0.4]),
            cls=np.array([0, 32, 38, 56], dtype=float),
        )
    )
    dets = parse_detect_results(result, names, {"sports ball", "tennis racket"}, "cam1")
    assert [(d.label, round(d.score, 1)) for d in dets] == [
        ("sports ball", 0.5),
        ("tennis racket", 0.7),
    ]
    assert np.allclose(dets[0].center, [7.0, 7.0])


def _torso_image(bgr):
    img = np.full((200, 100, 3), 128, np.uint8)
    img[30:110, 20:80] = bgr
    return img


def test_color_histogram_encoder_discriminates_jerseys():
    enc = ColorHistogramEncoder()
    box = np.array([0, 0, 100, 200.0])
    red1, red2 = (
        enc.embed(_torso_image((0, 0, 220)), box),
        enc.embed(_torso_image((10, 5, 200)), box),
    )
    blue = enc.embed(_torso_image((220, 20, 0)), box)
    assert np.isclose(np.linalg.norm(red1), 1.0)
    # red1 and red2 are single-colour patches on opposite sides of the hue wrap-around (bins 0
    # and 15).  Unsmoothed, that is maximal distance (0.5); the sigma=1-bin blur makes two adjacent
    # bins ~0.11 apart (cosine = exp(-1/4)), still far below a genuinely different jersey.
    same, different = reid_distance(red1, red2), reid_distance(red1, blue)
    assert same < 0.15
    assert different > 0.4
    assert same < 0.35 * different


def test_color_histogram_encoder_rejects_tiny_boxes():
    assert (
        ColorHistogramEncoder().embed(np.zeros((50, 50, 3), np.uint8), np.array([0, 0, 5, 5.0]))
        is None
    )
