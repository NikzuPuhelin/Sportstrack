import numpy as np
import pytest

from sportstrack.calibration import CameraModel, Intrinsics, look_at
from sportstrack.skeleton import KP, NUM_KEYPOINTS
from sportstrack.types import Ball2D, Equipment3D, EquipmentDetection2D, Player3D
from sportstrack.viz.overlay2d import render_overlay, render_overlay_2d
from sportstrack.viz.palette import BALL_RGB, TEAM_RGB, team_rgb

W, H = 640, 360


@pytest.fixture(scope="module")
def cam():
    K = np.array([[600.0, 0.0, W / 2], [0.0, 600.0, H / 2], [0.0, 0.0, 1.0]])
    R, t = look_at(np.array([0.0, -12.0, 4.0]), np.array([0.0, 0.0, 1.0]))
    return CameraModel.from_intrinsics("cam", Intrinsics((W, H), K, np.zeros(5)), R, t)


def standing(pid, x, y, team=None, predicted=False) -> Player3D:
    kp = np.full((NUM_KEYPOINTS, 3), np.nan)
    for name, z in (("nose", 1.7), ("left_shoulder", 1.45), ("right_shoulder", 1.45),
                    ("left_hip", 0.95), ("right_hip", 0.95), ("left_ankle", 0.1), ("right_ankle", 0.1)):  # fmt: skip
        kp[KP[name]] = [
            x + (0.15 if name.startswith("right") else -0.15 if name.startswith("left") else 0.0),
            y,
            z,
        ]
    return Player3D(
        pid, kp, np.ones(NUM_KEYPOINTS), np.full(NUM_KEYPOINTS, 4), np.zeros(NUM_KEYPOINTS),
        predicted=predicted, team=team, root_filtered=np.array([x, y, 0.95]),
    )  # fmt: skip


def bgr(rgb):
    return np.array(rgb[::-1])


def count_color(img, rgb, tol=6):
    return int((np.abs(img.astype(int) - bgr(rgb)).max(axis=2) <= tol).sum())


def blank():
    return np.full((H, W, 3), 40, np.uint8)


def test_a_player_gets_a_team_coloured_id_tag_and_ring(cam):
    out = render_overlay(blank(), cam, [standing(23, 0.0, 0.0, team=1)], [])
    assert count_color(out, TEAM_RGB[1]) > 150  # tag + ground ring
    other = render_overlay(blank(), cam, [standing(23, 0.0, 0.0, team=0)], [])
    assert count_color(other, TEAM_RGB[1]) == 0 and count_color(other, TEAM_RGB[0]) > 150


def test_without_a_team_the_players_own_colour_is_used(cam):
    out = render_overlay(blank(), cam, [standing(5, 0.0, 0.0)], [])
    assert count_color(out, team_rgb(None, 5)) > 100


def test_a_player_nobody_sees_is_drawn_ghosted(cam):
    seen = render_overlay(blank(), cam, [standing(3, 0.0, 0.0, team=0)], [])
    ghost = render_overlay(blank(), cam, [standing(3, 0.0, 0.0, team=0, predicted=True)], [])
    assert count_color(ghost, TEAM_RGB[0], tol=4) < 0.5 * count_color(seen, TEAM_RGB[0], tol=4)
    assert (ghost != blank()).any()  # but still there


def test_tags_in_a_crowd_do_not_sit_on_top_of_each_other():
    from sportstrack.viz.overlay2d import _avoid, _badge_box

    placed: list[tuple[int, int, int, int]] = []
    boxes = [_badge_box((300 + 4 * i, 200), str(10 + i), 0.8, (H, W, 3)) for i in range(6)]
    for b in boxes:  # six people standing within a metre of each other
        _avoid(b, placed)
    rects = [(b["x0"], b["y0"], b["x0"] + b["w"], b["y0"] + b["h"]) for b in boxes]
    for i, p in enumerate(rects):
        for q in rects[i + 1 :]:
            assert p[2] <= q[0] or q[2] <= p[0] or p[3] <= q[1] or q[3] <= p[1], (p, q)
    assert sum(b["moved"] for b in boxes) == 5  # the first keeps its place, the rest are lifted


def test_a_crowd_renders(cam):
    crowd = [standing(i, 0.25 * (i - 4), 0.0, team=i % 2) for i in range(8)]
    out = render_overlay(blank(), cam, crowd, [])
    assert count_color(out, TEAM_RGB[0]) > 0 and count_color(out, TEAM_RGB[1]) > 0


def test_the_ball_is_tagged_and_says_whose_hands_it_is_in(cam):
    seen = Equipment3D(1, "sports ball", np.array([0.0, 0.0, 1.0]), np.zeros(3), True)
    hidden = Equipment3D(1, "sports ball", np.array([0.0, 0.0, 1.0]), np.zeros(3), False, held_by=9)
    a = render_overlay(blank(), cam, [], [seen])
    b = render_overlay(blank(), cam, [], [hidden])
    assert count_color(a, BALL_RGB, tol=30) > 20 and count_color(b, BALL_RGB, tol=30) > 20
    assert (a != b).any()  # a hidden ball looks different (dashed, "with #9")


def test_out_width_draws_at_the_size_a_mosaic_will_show(cam):
    full = render_overlay(blank(), cam, [standing(2, 0.0, 0.0, team=0)], [])
    small = render_overlay(blank(), cam, [standing(2, 0.0, 0.0, team=0)], [], out_width=W // 2)
    assert small.shape[:2] == (H // 2, W // 2) and full.shape[:2] == (H, W)
    ys, xs = np.nonzero(np.abs(small.astype(int) - bgr(TEAM_RGB[0])).max(axis=2) <= 6)
    fy, fx = np.nonzero(np.abs(full.astype(int) - bgr(TEAM_RGB[0])).max(axis=2) <= 6)
    assert abs(xs.mean() * 2 - fx.mean()) < 14 and abs(ys.mean() * 2 - fy.mean()) < 14  # same place


def test_the_plain_label_style_is_still_available(cam):
    out = render_overlay(blank(), cam, [standing(2, 0.0, 0.0, team=0)], [], badges=False)
    assert count_color(out, TEAM_RGB[0]) == 0  # no team colours in the old style


def ball2d(observed=True, primary=True, x=300.0, y=150.0):
    return Ball2D(1, np.array([x, y]), np.array([x - 5, y - 5, x + 5, y + 5.0]), 0.4, observed,
                  np.array([100.0, -50.0]), hits=5, primary=primary)  # fmt: skip


def changed(a, b):
    return (a != b).any(axis=2)


def test_the_tracked_ball_is_ringed_labelled_and_trailed_in_2d():
    base = blank()
    plain = render_overlay_2d(base, "cam", [])
    assert not changed(plain, base).any()  # nothing tracked, nothing drawn
    drawn = render_overlay_2d(
        base,
        "cam",
        [],
        balls=[ball2d()],
        ball_trail=[(250.0, 170.0), (280.0, 160.0), (300.0, 150.0)],
    )
    assert count_color(drawn, BALL_RGB) > 80  # ring, label and trail in the ball colour
    ring_row = drawn[150, 300 - 9 - 2 - 1 : 300 - 9 - 2 + 2]  # on the ring's left edge
    assert (np.abs(ring_row.astype(int) - bgr(BALL_RGB)).max(axis=1) <= 6).any()
    assert changed(drawn, base)[160:180, 240:260].any()  # the trail passes (250, 170)


def test_a_predicted_ball_is_dashed_and_says_so():
    base = blank()
    seen = render_overlay_2d(base, "cam", [], balls=[ball2d(observed=True, primary=False)])
    guess = render_overlay_2d(base, "cam", [], balls=[ball2d(observed=False, primary=False)])
    assert count_color(guess, BALL_RGB) < count_color(seen, BALL_RGB)  # gaps in the ring
    label_seen = render_overlay_2d(base, "cam", [], balls=[ball2d(observed=True)])
    label_guess = render_overlay_2d(base, "cam", [], balls=[ball2d(observed=False)])
    # "BALL (predicted)" is a longer label than "BALL"
    assert (
        changed(label_guess, base)[130:150, 330:420].sum()
        > changed(label_seen, base)[130:150, 330:420].sum()
    )


def test_only_the_primary_ball_gets_a_label():
    base = blank()
    primary = render_overlay_2d(base, "cam", [], balls=[ball2d(primary=True)])
    other = render_overlay_2d(base, "cam", [], balls=[ball2d(primary=False)])
    assert count_color(primary, BALL_RGB) > count_color(other, BALL_RGB)


def test_raw_ball_detections_are_shown_with_their_score():
    det = EquipmentDetection2D("cam", "sports ball", np.array([100.0, 100, 112, 112]), 0.31)
    out = render_overlay_2d(blank(), "cam", [], [det])
    assert changed(out, blank())[100:113, 100:113].any()
    assert changed(out, blank())[95:115, 114:140].any()  # the score text beside the box


def test_the_tracked_ball_can_be_called_something_else():
    base = blank()
    plain = render_overlay_2d(base, "cam", [], balls=[ball2d()])
    named = render_overlay_2d(base, "cam", [], balls=[ball2d()], ball_label="ball?")
    label = (slice(130, 150), slice(330, 420))
    assert changed(plain, base)[label].any() and changed(named, base)[label].any()
    assert (plain[label] != named[label]).any()  # another word...
    assert (plain[:, :314] == named[:, :314]).all()  # ...and the ring is the same
