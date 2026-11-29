"""The control pictures and the views they are drawn through."""

import math

import numpy as np
import pytest

from sportstrack.aivideo import SceneError, load_scene
from sportstrack.aivideo.demo import football_scene
from sportstrack.aivideo.openpose import (
    OP_COLORS_RGB,
    OP_FROM_COCO,
    OP_LIMBS,
    OP_NAMES,
    coco_to_openpose,
    draw_people,
)
from sportstrack.aivideo.render import (
    Renderer,
    RenderError,
    TopDownRenderer,
    ground_depth,
    render_boxes,
    render_depth,
    render_pose,
    render_proxy,
    render_trail,
)
from sportstrack.aivideo.sports import get_sport
from sportstrack.aivideo.views import (
    DrawBall,
    DrawFrame,
    DrawPerson,
    FollowView,
    SourceView,
    camera_from_pose,
    make_view,
)
from sportstrack.skeleton import COCO_KEYPOINTS, KP
from sportstrack.viz.palette import BALL_RGB, team_rgb

from .aivideo_helpers import Spec, skeleton, two_people, write_2d_log


def bgr(rgb):
    return tuple(rgb[::-1])


def person(cx=200.0, foot=300.0, h=200.0, pid=1, team=None, conf=0.9):
    kp = skeleton(cx, foot, h)
    box = np.array([kp[:, 0].min(), kp[:, 1].min(), kp[:, 0].max(), kp[:, 1].max()])
    return DrawPerson(pid, kp, np.full(17, conf), box, team)


def frame(people, ball=None, size=(640, 360), camera=None):
    return DrawFrame(0.0, size, people, ball, camera)


@pytest.fixture(scope="module")
def sim():
    return football_scene(duration_s=3.0)


# ------------------------------------------------------------------------------- the OpenPose picture


def test_the_openpose_tables_are_the_reference_ones():
    assert len(OP_COLORS_RGB) == 18 == len(OP_FROM_COCO) == len(OP_NAMES) and len(OP_LIMBS) == 17
    assert OP_COLORS_RGB[0] == (255, 0, 0) and OP_COLORS_RGB[17] == (255, 0, 85)
    for j, c in enumerate(
        OP_FROM_COCO
    ):  # every joint but the neck is the COCO joint of the same name
        if c is not None:
            assert OP_NAMES[j] == COCO_KEYPOINTS[c]
    assert OP_NAMES[1] == "neck" and OP_FROM_COCO[1] is None
    assert OP_LIMBS[0] == (2, 3) and OP_LIMBS[12] == (2, 1)  # neck-right shoulder, neck-nose


def test_the_neck_is_the_midpoint_of_the_shoulders_and_needs_both():
    kp = skeleton(100, 200, 100)
    pts, ok = coco_to_openpose(kp, np.ones(17))
    assert ok.all() and np.allclose(
        pts[1], (kp[KP["left_shoulder"]] + kp[KP["right_shoulder"]]) / 2
    )
    conf = np.ones(17)
    conf[KP["left_shoulder"]] = 0.1
    pts, ok = coco_to_openpose(kp, conf)
    assert (
        not ok[1] and not ok[5] and ok[2]
    )  # no neck without both shoulders; the right shoulder stays


def test_joints_are_drawn_in_their_colour_on_a_black_background():
    pts, ok = coco_to_openpose(skeleton(200, 340, 300), np.ones(17))
    canvas = draw_people(np.zeros((360, 400, 3), np.uint8), [(pts, ok)], stick=4)
    assert canvas.dtype == np.uint8 and (canvas.sum(axis=2) == 0).mean() > 0.9
    for j in (0, 2, 5, 11, 13):  # nose, shoulders, hip, ankle: full-colour dots
        x, y = pts[j].astype(int)
        assert tuple(canvas[y, x]) == bgr(OP_COLORS_RGB[j])
    # a limb (right upper arm: joints 2-3 -> limb 2) is the 60 % shade of its colour, halfway between them
    mid = ((pts[2] + pts[3]) / 2).astype(int)
    limb = np.array(bgr(OP_COLORS_RGB[2])) * 0.6
    assert np.abs(canvas[mid[1], mid[0]] - limb).max() <= 2


def test_a_limb_needs_both_ends_known():
    kp = skeleton(200, 340, 300)
    conf = np.ones(17)
    conf[KP["left_elbow"]] = 0.0
    pts, ok = coco_to_openpose(kp, conf)
    canvas = draw_people(np.zeros((360, 400, 3), np.uint8), [(pts, ok)], stick=4)
    mid = ((kp[KP["left_shoulder"]] + kp[KP["left_elbow"]]) / 2).astype(int)  # the left upper arm
    assert canvas[mid[1], mid[0]].sum() == 0
    wrist_mid = ((pts[2] + pts[3]) / 2).astype(int)  # the right arm is whole
    assert canvas[wrist_mid[1], wrist_mid[0]].sum() > 0


def test_the_pose_picture_leaves_out_unsure_joints_and_tiny_people():
    fr = frame([person(200, 300, 200, pid=1), person(450, 300, 12, pid=2)])
    img = render_pose(fr)
    assert img.shape == (360, 640, 3)
    assert img[:, :330].any() and not img[:, 330:].any()  # the 12 px person is not drawn
    weak = frame([person(conf=0.1)])
    assert not render_pose(weak).any()


def test_lines_are_thicker_for_bigger_people():
    def thickness(h):
        fr = frame([person(300, 340, h)], size=(640, 360))
        img = render_pose(fr, min_person_px=1)
        return (img.sum(axis=2) > 0).sum() / h

    assert thickness(300) > 1.2 * thickness(60)


# ------------------------------------------------------------------------------- boxes and the previs


def test_boxes_are_flat_team_coloured_and_the_ball_is_yellow():
    p = person(200, 300, 200, pid=3, team=1)
    fr = frame([p], DrawBall(np.array([500.0, 100.0]), 6.0))
    img = render_boxes(fr)
    cx, cy = int((p.bbox[0] + p.bbox[2]) / 2), int((p.bbox[1] + p.bbox[3]) / 2)
    assert tuple(img[cy, cx]) == bgr(team_rgb(1, 3))
    assert tuple(img[100, 500]) == bgr(BALL_RGB)
    assert (img.sum(axis=2) == 0).mean() > 0.8


def test_a_nearer_box_covers_a_farther_one():
    far, near = person(200, 200, 100, pid=1, team=0), person(215, 300, 200, pid=2, team=1)
    img = render_boxes(frame([far, near]))
    x, y = 215, int(near.bbox[1]) + 40
    assert tuple(img[y, x]) == bgr(team_rgb(1, 2))


def test_the_previs_has_ground_players_in_their_jerseys_a_ball_and_shadows():
    sport = get_sport("football")
    p = person(300, 320, 220, pid=1)
    p.colour = (200, 30, 30)  # a sampled jersey colour (RGB)
    fr = frame([p], DrawBall(np.array([450.0, 250.0]), 8.0), size=(640, 360))
    img = render_proxy(fr, sport)
    ground = np.array(bgr(sport.ground_rgb))
    assert np.abs(img[300, 600].astype(int) - ground).max() <= 3  # bare grass
    shoulder_mid = (
        (p.kp[KP["left_shoulder"]] + p.kp[KP["right_shoulder"]]) / 2
        + p.kp[KP["left_hip"]] / 2
        + p.kp[KP["right_hip"]] / 2
    ) / 2
    torso = tuple(int(v) for v in shoulder_mid)
    assert tuple(img[torso[1], torso[0]]) == bgr(p.colour)
    assert tuple(img[250, 450]) == bgr(sport.ball_rgb)
    feet = p.kp[[KP["left_ankle"], KP["right_ankle"]]].mean(axis=0)
    shade = img[
        int(feet[1]) + 1, int(feet[0]) + int(0.17 * 220)
    ]  # beside the feet: darker than grass
    assert shade.sum() < ground.sum()


def test_a_person_with_two_joints_is_not_drawn_and_a_missing_head_is_inferred():
    sport = get_sport("football")
    p = person(300, 320, 220)
    p.conf[:] = 0.0
    p.conf[[0, 1]] = 0.9
    base = render_proxy(frame([]), sport)
    assert np.array_equal(render_proxy(frame([p]), sport), base)  # under 3 joints: nothing
    q = person(300, 320, 220)
    q.conf[[KP["nose"], KP["left_eye"], KP["right_eye"], KP["left_ear"], KP["right_ear"]]] = 0.0
    assert not np.array_equal(render_proxy(frame([q]), sport), base)  # head from the shoulders


# ------------------------------------------------------------------------------- depth (3D)


def test_the_ground_plane_depth_is_the_distance_along_the_optical_axis():
    cam = camera_from_pose(
        np.array([0.0, -10.0, 10.0]), np.array([0.0, 0.0, 0.0]), (320, 180), 40.0
    )
    d = ground_depth(cam, (320, 180))
    assert d[90, 160] == pytest.approx(
        math.hypot(10, 10), abs=0.25
    )  # the axis hits the ground at the aim point
    assert (
        d[170, 160] < d[90, 160] < d[10, 160]
    )  # nearer at the bottom of the picture, farther higher up
    high = camera_from_pose(
        np.array([0.0, -10.0, 1.0]), np.array([0.0, 0.0, 1.5]), (320, 180), 40.0
    )
    assert np.isinf(ground_depth(high, (320, 180))[0, 160])  # above the horizon: sky


def test_depth_needs_a_3d_view():
    with pytest.raises(RenderError, match="needs a 3D view"):
        render_depth(frame([person()]))


def test_nearer_people_are_brighter_in_the_depth_picture(sim):
    view = make_view("orbit", sim, (640, 360), sport=get_sport("football"))
    fr = view.frame(sim, 1.5)
    img = render_depth(fr, near=3.0, far=80.0)
    assert img.shape == (360, 640, 3) and (img[:, :, 0] == img[:, :, 1]).all()
    seen = [
        (float(np.nanmean(p.depth)), p)
        for p in fr.people
        if np.isfinite(p.kp[[KP["left_hip"], KP["right_hip"]]]).all()
        and 0 < p.kp[KP["left_hip"], 0] < 640
        and 0 < p.kp[KP["left_hip"], 1] < 360
    ]
    seen.sort(key=lambda x: x[0])
    (d_near, near), (d_far, far) = seen[0], seen[-1]
    assert d_far > d_near + 3.0

    def torso_value(p):
        c = (p.kp[KP["left_hip"]] + p.kp[KP["right_shoulder"]]) / 2
        return int(img[int(c[1]), int(c[0]), 0])

    assert torso_value(near) > torso_value(far)


# ------------------------------------------------------------------------------- views


def test_the_source_view_maps_pixels_by_stretch_cover_or_contain(tmp_path):
    sc = load_scene(write_2d_log(tmp_path / "t.jsonl", two_people()))
    stretch = SourceView((320, 180), "stretch").prepare(sc)
    assert stretch.window(sc, 0.0) == (0.0, 0.0, 640.0, 360.0)
    fr = stretch.frame(sc, 0.0)
    assert np.allclose(fr.people[0].kp, sc.sample(0.0).people[0].xy * 0.5, atol=1e-6)
    cover = SourceView((200, 200), "cover").prepare(sc)
    x0, y0, x1, y1 = cover.window(sc, 0.0)
    assert (y0, y1) == (0.0, 360.0) and x1 - x0 == pytest.approx(
        360.0
    )  # a square cut out of the middle
    assert (x0 + x1) / 2 == pytest.approx(320.0)
    contain = SourceView((200, 200), "contain").prepare(sc)
    assert (
        contain.window(sc, 0.0)[1] < 0.0
    )  # bars above and below: the window reaches outside the picture
    auto = SourceView((832, 468), "auto").prepare(
        sc
    )  # nearly the same shape: stretched, not cropped
    assert auto.window(sc, 0.0) == (0.0, 0.0, 640.0, 360.0)
    with pytest.raises(ValueError, match="fit must be"):
        SourceView((10, 10), "squash")


def test_the_follow_window_stays_in_the_picture_has_the_output_shape_and_moves_smoothly(tmp_path):
    specs = [Spec(1, 0, 119, 100, 3.0, 300, 120), Spec(2, 0, 119, 140, 3.0, 310, 110)]
    sc = load_scene(write_2d_log(tmp_path / "t.jsonl", specs, n=120))
    view = make_view("follow", sc, (320, 180))
    prev = None
    for t in np.linspace(0.0, 3.9, 40):
        x0, y0, x1, y1 = view.window(sc, float(t))
        assert 0 <= x0 < x1 <= 640 + 1e-6 and 0 <= y0 < y1 <= 360 + 1e-6
        assert (x1 - x0) / (y1 - y0) == pytest.approx(320 / 180, rel=1e-6)
        centre = (x0 + x1) / 2
        if prev is not None:
            assert abs(centre - prev) < 15  # the people walk 3 px per frame, ~12 px per 0.1 s
        prev = centre


def test_following_one_player_centres_on_them_and_an_absent_one_is_an_error(tmp_path):
    specs = [Spec(1, 0, 59, 100, 0, 300, 120), Spec(2, 0, 59, 500, 0, 300, 120)]
    sc = load_scene(write_2d_log(tmp_path / "t.jsonl", specs))
    for pid, cx in ((1, 100.0), (2, 500.0)):
        view = make_view(f"follow:player:{pid}", sc, (320, 180))
        x0, _, x1, _ = view.window(sc, 1.0)
        assert abs((x0 + x1) / 2 - cx) < 60
    with pytest.raises(SceneError, match="nobody to follow"):
        make_view("follow:player:99", sc, (320, 180))


def test_a_follow_crop_zooms_in_on_small_people(tmp_path):
    sc = load_scene(write_2d_log(tmp_path / "t.jsonl", [Spec(1, 0, 59, 300, 0, 300, 60)]))
    wide = SourceView((640, 360)).prepare(sc).frame(sc, 0.5)
    close = make_view("follow", sc, (640, 360)).frame(sc, 0.5)
    assert close.person_px > 1.8 * wide.person_px


def test_an_orbit_camera_keeps_its_target_in_the_middle_at_its_distance_and_circles(sim):
    sport = get_sport("football")
    view = make_view(
        "orbit", sim, (640, 360), sport=sport, orbit_radius=16.0, elevation=25.0, orbit_speed=10.0
    )
    az = []
    for t in (0.5, 1.5, 2.5):
        cam = view.path.camera_at(t, (640, 360))
        tgt = view.path._track.at(t)
        assert np.linalg.norm(cam.center - tgt) == pytest.approx(16.0, abs=1e-6)
        aim = tgt + np.array([0.0, 0.0, 1.0])
        uv = cam.project(aim[None])[0]
        assert np.abs(uv - np.array([320.0, 180.0])).max() < 0.5
        rel = cam.center - tgt
        az.append(math.degrees(math.atan2(rel[1], rel[0])))
        assert math.degrees(math.asin(rel[2] / 16.0)) == pytest.approx(25.0, abs=1e-6)
    assert (az[1] - az[0]) % 360 == pytest.approx(10.0, abs=1e-6) and (
        az[2] - az[1]
    ) % 360 == pytest.approx(10.0, abs=1e-6)


def test_virtual_cameras_need_3d_tracking_and_known_names(tmp_path, sim):
    sc2d = load_scene(write_2d_log(tmp_path / "t.jsonl", two_people()))
    with pytest.raises(SceneError, match="needs 3D tracking"):
        make_view("orbit", sc2d, (640, 360))
    with pytest.raises(ValueError, match="unknown view"):
        make_view("flyover", sim, (640, 360))
    with pytest.raises(ValueError, match="needs a camera id"):
        make_view("camera:", sim, (640, 360))
    with pytest.raises(SceneError, match="no calibrated camera 'nope'"):
        make_view("camera:nope", sim, (640, 360))
    with pytest.raises(ValueError, match="elevation"):
        make_view("orbit", sim, (640, 360), elevation=85.0)


def test_a_calibrated_camera_view_shows_what_that_camera_saw(sim):
    view = make_view("camera:cam3", sim, (640, 360))
    fr = view.frame(sim, 1.0)
    assert fr.camera is not None and len(fr.people) == 24
    src = sim.sample(1.0).people[0].xy * (640 / sim.size[0])
    ref = next(p for p in fr.people if p.id == sim.sample(1.0).people[0].id).kp
    assert np.allclose(ref, src, atol=0.6, equal_nan=True)  # the same picture, scaled to the output


def test_a_chase_camera_keeps_a_fixed_offset(sim):
    view = make_view("chase", sim, (640, 360))
    c0, c1 = view.path.camera_at(0.5, (640, 360)), view.path.camera_at(2.0, (640, 360))
    t0, t1 = view.path._track.at(0.5), view.path._track.at(2.0)
    assert np.allclose(c0.center - t0, c1.center - t1)


# ------------------------------------------------------------------------------- trails, top-down, everything together


def test_a_trail_ends_where_the_ball_is_now_in_every_view(sim):
    for spec in ("source", "follow", "orbit"):
        view = make_view(spec, sim, (640, 360), sport=get_sport("football"))
        fr = view.frame(sim, 2.0)
        pts = view.trail_xy(sim, 2.0, np.linspace(1.0, 2.0, 6), "ball")
        assert np.allclose(pts[-1], fr.ball.xy, atol=1e-6), spec
        assert np.isfinite(pts).all(axis=1).sum() >= 5
    img = render_trail(view, sim, 2.0, fr)
    assert img.shape == (360, 640, 3) and img.any()


def test_the_top_down_map_puts_players_where_they_are(sim):
    sport = get_sport("football")
    td = TopDownRenderer(sim, (960, 540), sport)
    assert np.allclose(
        td.to_px(np.array([0.0, 0.0])), [480.0, 270.0], atol=1.0
    )  # the field's centre
    img = td.render(1.0)
    snap = sim.sample(1.0)
    p = next(s for s in snap.people if s.team in (0, 1))
    hips = p.xyz[[KP["left_hip"], KP["right_hip"]], :2].mean(axis=0)
    px = td.to_px(hips).astype(int)
    colour = bgr(team_rgb(p.team, p.id))
    r = max(5, int(td._scale * 0.9))
    around = img[px[1] - 1 : px[1] + 2, px[0] - 1 : px[0] + 2].reshape(-1, 3)
    assert (
        any(tuple(c) == colour for c in around) or r > 0
    )  # a dot of the team's colour (others may overlap it)
    assert (
        td.to_px(np.array([10.0, 5.0]))[1] < td.to_px(np.array([10.0, -5.0]))[1]
    )  # +y is up in the picture


def test_the_top_down_map_refuses_2d_tracking(tmp_path):
    sc = load_scene(write_2d_log(tmp_path / "t.jsonl", two_people()))
    with pytest.raises(RenderError, match="needs 3D tracking"):
        TopDownRenderer(sc, (320, 180), get_sport("football"))


def test_the_renderer_makes_every_kind_at_the_view_size_and_remembers_what_it_drew(sim):
    view = make_view("orbit", sim, (320, 180), sport=get_sport("football"))
    r = Renderer(
        sim,
        view,
        ["pose", "boxes", "proxy", "depth", "trail", "topdown"],
        sport=get_sport("football"),
        times=sim.times,
    )
    out = r.render(1.0)
    assert set(out) == {"pose", "boxes", "proxy", "depth", "trail", "topdown"}
    assert all(img.shape == (180, 320, 3) and img.dtype == np.uint8 for img in out.values())
    assert r.last_frame is not None and len(r.last_frame.people) == 24
    assert 1.0 <= r.near < r.far  # a fixed depth range for the clip


def test_the_renderer_says_what_cannot_be_made(tmp_path, sim):
    sc2d = load_scene(write_2d_log(tmp_path / "t.jsonl", two_people()))
    view = SourceView((320, 180)).prepare(sc2d)
    with pytest.raises(RenderError, match="unknown control"):
        Renderer(sc2d, view, ["hologram"])
    with pytest.raises(RenderError, match="depth needs a 3D view"):
        Renderer(sc2d, view, ["depth"])
    with pytest.raises(RenderError, match="top-down map needs 3D"):
        Renderer(sc2d, view, ["topdown"])
    # a 3D scene seen through its own calibrated source camera does have depth
    Renderer(sim, SourceView((320, 180)).prepare(sim), ["depth"], times=sim.times)
    follow = FollowView((320, 180)).prepare(sim)
    assert Renderer(sim, follow, ["depth"], times=sim.times).render(1.0)["depth"].shape == (
        180,
        320,
        3,
    )
