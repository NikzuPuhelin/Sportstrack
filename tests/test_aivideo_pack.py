"""Model profiles, captions, jersey colours and the pack that ties them together."""

import csv
import hashlib
import json
from itertools import pairwise

import cv2
import numpy as np
import pytest

from sportstrack.aivideo import load_scene
from sportstrack.aivideo.appearance import (
    apply_appearance,
    cluster_teams,
    colour_name,
    sample_jerseys,
    torso_pixels,
)
from sportstrack.aivideo.captions import NEGATIVE, STYLES, describe, shot_scale
from sportstrack.aivideo.demo import football_scene
from sportstrack.aivideo.pack import (
    PackError,
    PackOptions,
    available_controls,
    build_pack,
    choose_controls,
)
from sportstrack.aivideo.profiles import PROFILES, custom_profile, get_profile, plan_clips
from sportstrack.aivideo.sports import SPORTS, get_sport
from sportstrack.aivideo.views import make_view

from .aivideo_helpers import Spec, skeleton, two_people, write_2d_log, write_footage

SMALL = {"frames": 9, "fps": 8.0, "size": (160, 96)}  # a pack that is quick to make


@pytest.fixture(scope="module")
def sim():
    return football_scene(duration_s=4.0)


def frames_of(path):
    cap = cv2.VideoCapture(str(path))
    info = (
        int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
        round(cap.get(cv2.CAP_PROP_FPS), 2),
        int(cap.get(3)),
        int(cap.get(4)),
    )
    cap.release()
    return info


# ------------------------------------------------------------------------------- profiles


def test_every_profile_is_self_consistent():
    assert {
        "wan-vace",
        "cogvideox-fun-control",
        "ltx-video",
        "hunyuanvideo",
        "animatediff-sd15",
        "restyle",
        "generic",
    } <= set(PROFILES)
    for p in PROFILES.values():
        assert p.valid_frames(p.frames), p.name
        assert p.nearest_frames(p.frames) == p.frames
        for w, h in p.sizes:
            assert w % p.multiple == 0 and h % p.multiple == 0, p.name
        assert 0 <= p.overlap < p.frames and p.controls and p.fps > 0


def test_frame_rules():
    wan, ltx, ad = (
        get_profile("wan-vace"),
        get_profile("ltx-video"),
        get_profile("animatediff-sd15"),
    )
    assert [wan.valid_frames(n) for n in (1, 5, 80, 81, 82)] == [True, True, False, True, False]
    assert wan.nearest_frames(80) == 77 and wan.nearest_frames(3) == 1
    assert ltx.valid_frames(121) and not ltx.valid_frames(120) and ltx.nearest_frames(100) == 97
    assert (
        ad.valid_frames(16) and ad.valid_frames(17) and ad.nearest_frames(40) == 40
    )  # longer clips: overlapping windows
    assert custom_profile(wan, frames=49).frames == 49
    with pytest.raises(ValueError, match="not valid"):
        custom_profile(wan, frames=50)
    with pytest.raises(ValueError, match="shorter than the clip"):
        custom_profile(wan, overlap=81)


def test_the_size_nearest_the_source_in_shape_and_size_is_chosen():
    wan = get_profile("wan-vace")
    assert wan.fit_size((854, 480)) == (832, 480) and wan.fit_size((1920, 1080)) == (1280, 720)
    assert wan.fit_size((480, 854)) == (480, 832)  # portrait stays portrait
    g = get_profile("generic")
    assert g.fit_size((854, 480)) == (848, 480) and g.fit_size((3840, 2160)) == (1280, 720)
    assert g.check_size((848, 480)) == (848, 480)
    with pytest.raises(ValueError, match="multiples of 16"):
        wan.check_size((830, 480))


def test_a_span_is_cut_into_clips_that_overlap_and_the_last_one_is_full():
    wan = get_profile("wan-vace")
    clips = plan_clips(0.0, 12.0, wan)
    assert [c.index for c in clips] == [0, 1, 2] and all(
        c.frames == 81 and c.valid_frames == 81 for c in clips
    )
    assert clips[0].overlap == 0 and clips[1].overlap == 8
    assert clips[1].t0 == pytest.approx(clips[0].t0 + 73 / 16)  # 81 - 8 frames later
    assert clips[2].t1 == pytest.approx(12.0)  # moved back to end with the span ...
    assert clips[2].overlap == round(
        clips[1].t0 * 16 + 81 - clips[2].t0 * 16
    )  # ... so it shares more with the one before
    slow = plan_clips(0.0, 6.0, wan, speed=0.5)
    assert slow[0].t1 - slow[0].t0 == pytest.approx(81 / 16 * 0.5) and len(slow) == 3


def test_a_span_that_the_clips_cover_exactly_gets_no_extra_clip():
    nine = custom_profile(get_profile("generic"), frames=9, fps=8.0, overlap=2)
    clips = plan_clips(0.0, 2.0, nine)  # 16 frames: clips at frame 0 and 7 reach exactly the end
    assert len(clips) == 2 and clips[1].t0 == pytest.approx(7 / 8) and clips[1].overlap == 2
    assert (
        len(plan_clips(0.0, 2.0 + 0.2 / 8, nine)) == 2
    )  # a fifth of a frame too long: still no new clip
    assert len(plan_clips(0.0, 2.0 + 1.0 / 8, nine)) == 3  # a whole frame longer needs one
    # no clip starts less than a frame after the one before
    for span in (1.7, 2.0, 2.3, 3.9, 4.0, 4.01, 7.0):
        starts = [c.t0 * 8 for c in plan_clips(0.0, span, nine)]
        assert all(b - a >= 1.0 for a, b in pairwise(starts)), span


def test_a_span_shorter_than_one_clip_is_one_clip_with_a_held_tail():
    (c,) = plan_clips(1.5, 4.5, get_profile("wan-vace"))
    assert c.frames == 81 and c.valid_frames == 48 and c.t0 == 1.5
    with pytest.raises(ValueError, match="empty"):
        plan_clips(2.0, 2.0, get_profile("wan-vace"))
    with pytest.raises(ValueError, match="speed"):
        plan_clips(0.0, 2.0, get_profile("wan-vace"), speed=0)


# ------------------------------------------------------------------------------- sports


def test_sports_have_fields_balls_and_wording():
    assert set(SPORTS) >= {"football", "soccer", "basketball", "tennis", "generic"}
    for s in SPORTS.values():
        assert s.ball_m > 0 and len(s.ground_rgb) == 3
    foot = get_sport("football")
    lines = foot.lines()
    assert len(lines) > 10 and all(ln.shape[1] == 3 and (ln[:, 2] == 0).all() for ln in lines)
    assert get_sport("generic").lines() == []
    with pytest.raises(ValueError, match="unknown sport"):
        get_sport("curling")


# ------------------------------------------------------------------------------- captions


def test_the_shot_is_named_from_how_big_people_are():
    assert [shot_scale(x) for x in (0.8, 0.4, 0.2, 0.1, 0.03)] == [
        "tight close-up",
        "close-up",
        "medium shot",
        "wide shot",
        "very wide shot",
    ]


def test_a_caption_states_only_what_was_measured(sim):
    sport = get_sport("football")
    view = make_view("orbit", sim, (640, 360), sport=sport)
    cap = describe(sim, view, 0.5, 3.5, sport)
    f = cap.facts
    assert (
        f["sport"] == "football"
        and f["people_in_view"] >= 18
        and f["shot"] in ("wide shot", "medium shot", "very wide shot")
    )
    assert (
        "offense players" in cap.dense
        and "defense players" in cap.dense
        and "officials" in cap.dense
    )
    assert "American football play" in cap.dense and cap.dense.startswith("A ")
    assert f["ball_visible_fraction"] > 0.5
    assert (
        len(cap.timeline) == 3
        and cap.timeline[0]["t0"] == 0.0
        and cap.timeline[-1]["t1"] == pytest.approx(3.0)
    )
    assert cap.short.endswith(".") and len(cap.short) < len(cap.dense)


def test_a_caption_names_jerseys_from_the_footage_and_does_not_invent_a_ball(tmp_path):
    specs = two_people()
    log = write_2d_log(tmp_path / "t.jsonl", specs)
    video = write_footage(tmp_path / "v.mp4", specs)
    from sportstrack.aivideo.videoio import SourceVideo

    sc = load_scene(log, sport="football")
    apply_appearance(sc, SourceVideo.open(video))
    sport = get_sport("football")
    cap = describe(sc, make_view("source", sc, (640, 360), sport=sport), 0.0, 1.5, sport)
    assert "in white jerseys" in cap.dense and "blue jerseys" in cap.dense
    assert (
        "in view" not in cap.dense and cap.facts["ball_visible_fraction"] == 0.0
    )  # no ball was tracked: none is claimed
    assert cap.facts["shot"] in ("close-up", "tight close-up") and cap.facts["people_in_view"] == 2


def test_prompts_wear_a_style_and_the_negative_prompt_is_fixed(sim):
    sport = get_sport("football")
    cap = describe(sim, make_view("source", sim, (640, 360), sport=sport), 0.5, 2.5, sport)
    assert set(STYLES) >= {"broadcast", "cinematic", "documentary", "plain"}
    broadcast = cap.prompt("broadcast", sport)
    assert (
        broadcast.startswith("Photorealistic American football broadcast footage")
        and cap.dense in broadcast
    )
    assert (
        cap.prompt("plain", sport) == cap.dense
        and cap.prompt("plain", sport, dense=False) == cap.short
    )
    with pytest.raises(ValueError, match="unknown prompt style"):
        cap.prompt("noir", sport)
    assert "watermark" in NEGATIVE and "extra or missing limbs" in NEGATIVE


# ------------------------------------------------------------------------------- jersey colours


def test_colour_words():
    cases = {
        (10, 10, 10): "black",
        (240, 240, 240): "white",
        (200, 30, 30): "red",
        (30, 80, 200): "blue",
        (67, 70, 82): "navy blue",
        (245, 200, 60): "yellow",
        (120, 120, 120): "gray",
    }
    assert {rgb: colour_name(rgb) for rgb in cases} == cases


def test_a_torso_is_read_from_inside_the_shirt_only():
    img = np.full((200, 200, 3), (0, 200, 0), np.uint8)
    kp = skeleton(100, 190, 180)
    quad = kp[[5, 6, 12, 11]].astype(np.int32)
    cv2.fillConvexPoly(img, quad, (30, 30, 200))  # a red shirt (BGR)
    pix = torso_pixels(img, kp)
    assert pix is not None and (pix == np.array([30, 30, 200])).all()  # no grass leaks in
    kp2 = kp.copy()
    kp2[5] = np.nan
    assert torso_pixels(img, kp2) is None


def test_people_are_grouped_into_teams_by_jersey_colour():
    colours = {
        1: (240, 240, 240),
        2: (235, 235, 230),
        3: (30, 60, 130),
        4: (25, 55, 125),
        5: (35, 65, 135),
        6: (30, 60, 130),
    }
    team_of, centres = cluster_teams(colours, k=2)
    assert team_of[3] == team_of[4] == team_of[5] == team_of[6] == 0  # the bigger group is team 0
    assert team_of[1] == team_of[2] == 1
    assert colour_name(centres[0]) in ("blue", "navy blue") and colour_name(centres[1]) == "white"
    assert cluster_teams({}, 2) == ({}, [])
    assert cluster_teams({1: (1, 2, 3)}, 3)[0] == {1: 0}


def test_jerseys_are_sampled_from_the_footage_and_given_to_the_scene(tmp_path):
    from sportstrack.aivideo.videoio import SourceVideo

    specs = [
        Spec(1, 0, 59, 100, 0.5, 300, 180, (230, 230, 230)),
        Spec(2, 0, 59, 300, 0.5, 300, 180, (110, 50, 20)),
        Spec(3, 0, 59, 500, -0.5, 300, 180, (112, 52, 22)),
    ]
    log, video = write_2d_log(tmp_path / "t.jsonl", specs), write_footage(tmp_path / "v.mp4", specs)
    sc = load_scene(log)
    vid = SourceVideo.open(video)
    got = sample_jerseys(sc, vid)
    assert set(got) == {1, 2, 3}
    assert colour_name(got[1]) == "white" and colour_name(got[2]) in ("blue", "navy blue")
    info = apply_appearance(sc, vid, teams=2)
    assert info["sampled_tracks"] == 3 and [t["tracks"] for t in info["teams"]] == [2, 1]
    assert (
        sc.person(2).team == sc.person(3).team != sc.person(1).team
        and sc.person(2).colour == sc.person(3).colour
    )
    assert sc.source["appearance"]["teams"][0]["name"] in ("blue", "navy blue")


# ------------------------------------------------------------------------------- the pack


def test_the_pack_of_a_3d_play_has_every_control_at_the_models_measure(tmp_path, sim):
    res = build_pack(
        "football simulator",
        tmp_path / "pack",
        PackOptions(model="generic", view="orbit", sport="football", max_clips=1, **SMALL),
        scene=sim,
    )
    out = tmp_path / "pack"
    assert (
        (out / "manifest.json").is_file()
        and (out / "README.md").is_file()
        and (out / "RECIPE.md").is_file()
    )
    clip = out / "clips" / "clip_000"
    assert set(res.manifest["output"]["controls"]) == {
        "pose",
        "boxes",
        "proxy",
        "trail",
        "depth",
        "topdown",
    }
    for kind in res.manifest["output"]["controls"]:
        assert frames_of(clip / f"{kind}.mp4")[:1] == (9,) and frames_of(clip / f"{kind}.mp4")[
            2:
        ] == (160, 96), kind
        assert frames_of(clip / f"{kind}.mp4")[1] == 8.0
    for name in (
        "prompt.txt",
        "negative.txt",
        "caption.json",
        "clip.json",
        "trajectories.json",
        "skeletons.json",
    ):
        assert (clip / name).is_file(), name
    assert (
        "American football" in (clip / "prompt.txt").read_text()
        and (clip / "negative.txt").read_text().strip() == NEGATIVE
    )


def test_the_manifest_says_what_this_is_and_where_it_came_from(tmp_path, sim):
    res = build_pack(
        "football simulator",
        tmp_path / "pack",
        PackOptions(
            model="wan-vace",
            view="orbit",
            sport="football",
            max_clips=1,
            frames=9,
            fps=16.0,
            size=(160, 96),
            controls=("pose", "proxy"),
        ),
        scene=sim,
    )
    m = json.loads((tmp_path / "pack" / "manifest.json").read_text())
    assert m == json.loads(json.dumps(res.manifest))
    assert (
        m["format"] == "sportstrack-ai-pack"
        and m["version"] == 1
        and m["generator"].startswith("sportstrack ")
    )
    assert m["provenance"]["synthetic"] is True and "AI-generated" in m["provenance"]["note"]
    assert (
        m["model"]["name"] == "wan-vace"
        and m["output"]["size"] == [160, 96]
        and m["output"]["controls"] == ["pose", "proxy"]
    )
    c = m["clips"][0]
    assert (
        c["frames"] == 9
        and c["valid_frames"] == 9
        and c["seed"] == 1234
        and 0.0 <= c["suitability"]["score"] <= 1.0
    )
    assert set(c["files"]) >= {
        "pose",
        "proxy",
        "prompt",
        "negative",
        "caption",
        "trajectories",
        "skeletons",
    }
    assert (
        "pose.mp4" in (tmp_path / "pack" / "README.md").read_text()
        and "VACE" in (tmp_path / "pack" / "RECIPE.md").read_text()
    )


def test_the_ball_can_be_left_out_when_its_detections_cannot_be_trusted(tmp_path, sim):
    def make(name, ball):
        build_pack(
            "football simulator",
            tmp_path / name,
            PackOptions(
                model="generic",
                view="orbit",
                sport="football",
                max_clips=1,
                controls=("proxy", "trail"),
                ball=ball,
                **SMALL,
            ),
            scene=sim,
        )
        clip = tmp_path / name / "clips" / "clip_000"
        facts = json.loads((clip / "caption.json").read_text())["facts"]
        track = next(
            t
            for t in json.loads((clip / "trajectories.json").read_text())["tracks"]
            if t["id"] == "ball"
        )
        return (
            json.loads((tmp_path / name / "manifest.json").read_text()),
            facts,
            track,
            (clip / "prompt.txt").read_text(),
        )

    manifest, facts, track, prompt = make("with", True)
    assert (
        facts["ball_visible_fraction"] > 0.5
        and any(p[2] for p in track["points_px"])
        and "ball left out" not in manifest["scene"]["cleaned"]
    )
    manifest, facts, track, prompt = make("without", False)
    assert facts["ball_visible_fraction"] == 0 and not any(p[2] for p in track["points_px"])
    assert "ball left out" in manifest["scene"]["cleaned"] and "football is" not in prompt
    assert sim.ball is not None  # the scene the caller passed in is not changed by the pack


def test_the_skeletons_file_is_the_tracking_in_the_clips_own_pixels(tmp_path, sim):
    build_pack(
        "football simulator",
        tmp_path / "pack",
        PackOptions(
            model="generic",
            view="follow",
            sport="football",
            max_clips=1,
            controls=("pose",),
            frames=9,
            fps=8.0,
            size=(320, 192),
        ),
        scene=sim,
    )
    sk = json.loads((tmp_path / "pack/clips/clip_000/skeletons.json").read_text())
    assert (
        sk["format"] == "sportstrack-skeletons"
        and sk["size"] == [320, 192]
        and len(sk["frames"]) == 9
    )
    assert sk["keypoint_names"][0] == "nose" and len(sk["keypoint_names"]) == 17
    first = sk["frames"][0]
    assert first["t"] == 0.0 and first["people"] and len(first["people"][0]["kp"]) == 17
    p = first["people"][0]
    assert p["bbox"][2] > p["bbox"][0] and any(j is not None and len(j) == 3 for j in p["kp"])
    for pl in first[
        "people"
    ]:  # only people who are (mostly) in the picture: nobody could find the others there
        x1, y1, x2, y2 = pl["bbox"]
        share = (
            max(0, min(x2, 320) - max(x1, 0))
            * max(0, min(y2, 192) - max(y1, 0))
            / ((x2 - x1) * (y2 - y1))
        )
        assert share >= 0.5
    traj = json.loads((tmp_path / "pack/clips/clip_000/trajectories.json").read_text())
    assert (
        traj["frames"] == 9
        and traj["tracks"][0]["id"] == "ball"
        and len(traj["tracks"][0]["points_px"]) == 9
    )
    x, y, vis = traj["tracks"][0]["points_norm"][0]
    assert vis == 1 and x is not None and -0.5 <= x <= 1.5 and y is not None


def test_a_continuous_span_is_cut_into_overlapping_clips(tmp_path, sim):
    res = build_pack(
        "football simulator",
        tmp_path / "pack",
        PackOptions(
            model="generic",
            view="source",
            sport="football",
            frames=17,
            fps=8.0,
            size=(160, 96),
            overlap=4,
            controls=("pose",),
        ),
        scene=sim,
    )
    a, b, c = res.clips
    assert [x["overlap_frames"] for x in res.clips] == [
        0,
        4,
        15,
    ]  # the last one is moved back to end with the play
    assert c["tracking_time_s"][1] + 1 / 8 == pytest.approx(sim.t_end + 1 / sim.fps, abs=1 / 8)
    assert (a["name"], b["name"], c["name"]) == ("clip_000", "clip_001", "clip_002") and b[
        "seed"
    ] == a["seed"] + 1


def test_the_best_tracked_windows_can_be_picked_for_you(tmp_path, sim):
    res = build_pack(
        "football simulator",
        tmp_path / "pack",
        PackOptions(
            model="generic",
            view="source",
            sport="football",
            frames=9,
            fps=8.0,
            size=(160, 96),
            auto=2,
            controls=("pose",),
        ),
        scene=sim,
    )
    assert len(res.clips) == 2 and all(c["overlap_frames"] == 0 for c in res.clips)
    assert res.clips[0]["tracking_time_s"][1] < res.clips[1]["tracking_time_s"][0]


def test_slow_motion_stretches_the_clip_over_more_tracking_time(tmp_path, sim):
    res = build_pack(
        "football simulator",
        tmp_path / "pack",
        PackOptions(
            model="generic",
            view="source",
            sport="football",
            max_clips=1,
            speed=0.5,
            controls=("pose",),
            **SMALL,
        ),
        scene=sim,
    )
    a, b = res.clips[0]["tracking_time_s"]
    assert b - a == pytest.approx(8 * 0.5 / 8)  # 9 frames at 8 fps = 1 s of video = 0.5 s of play


def test_the_footage_gives_first_frames_references_source_clips_and_jerseys(tmp_path):
    specs = two_people()
    log, video = write_2d_log(tmp_path / "t.jsonl", specs), write_footage(tmp_path / "v.mp4", specs)
    res = build_pack(
        log,
        tmp_path / "pack",
        PackOptions(
            model="generic",
            view="source",
            sport="football",
            video=video,
            source_clips=True,
            max_clips=1,
            controls=("pose", "proxy"),
            **SMALL,
        ),
    )
    clip = tmp_path / "pack/clips/clip_000"
    assert cv2.imread(str(clip / "first_frame.png")).shape == (96, 160, 3)
    assert frames_of(clip / "source.mp4")[:1] == (9,) and frames_of(clip / "source.mp4")[2:] == (
        160,
        96,
    )
    assert sorted(p.name for p in (clip / "reference").iterdir()) == [
        "player_1.png",
        "player_2.png",
    ]
    assert res.manifest["scene"]["appearance"]["sampled_tracks"] == 2
    assert res.manifest["provenance"]["footage"]["file"] == "v.mp4"
    # the checksum is of the whole tracking log, so the pack can be traced to exactly the data it came from
    assert (
        res.manifest["provenance"]["tracking_log_sha256"]
        == hashlib.sha256(log.read_bytes()).hexdigest()
    )


@pytest.mark.parametrize("flavor", ["folder", "jsonl", "csv"])
def test_a_dataset_pairs_each_clip_with_its_caption_and_controls(tmp_path, flavor):
    specs = two_people()
    log, video = write_2d_log(tmp_path / "t.jsonl", specs), write_footage(tmp_path / "v.mp4", specs)
    build_pack(
        log,
        tmp_path / "pack",
        PackOptions(
            model="generic",
            view="source",
            sport="football",
            video=video,
            dataset=flavor,
            max_clips=1,
            controls=("pose", "boxes"),
            **SMALL,
        ),
    )
    root = tmp_path / "pack/dataset"
    stem = "pack_clip_000"
    assert (
        frames_of(root / f"{stem}.mp4")[0] == 9
        and (root / f"{stem}_pose.mp4").is_file()
        and (root / f"{stem}_boxes.mp4").is_file()
    )
    prompt = (root / f"{stem}.txt").read_text().strip()
    assert "American football" in prompt
    if flavor == "jsonl":
        row = json.loads((root / "metadata.jsonl").read_text().splitlines()[0])
        assert (
            row["file_name"] == f"{stem}.mp4"
            and row["prompt"] == prompt
            and row["control_pose"] == f"{stem}_pose.mp4"
        )
    if flavor == "csv":
        with open(root / "metadata.csv", encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        assert (
            rows[0]["file_name"] == f"{stem}.mp4"
            and rows[0]["control_boxes"] == f"{stem}_boxes.mp4"
            and list(rows[0])[:2] == ["file_name", "prompt"]
        )


def test_png_sequences_can_be_written_too(tmp_path, sim):
    build_pack(
        "football simulator",
        tmp_path / "pack",
        PackOptions(
            model="generic",
            view="source",
            sport="football",
            max_clips=1,
            png=True,
            controls=("pose",),
            **SMALL,
        ),
        scene=sim,
    )
    pngs = sorted((tmp_path / "pack/clips/clip_000/pose_png").glob("*.png"))
    assert (
        len(pngs) == 9
        and pngs[0].name == "pose_00000.png"
        and cv2.imread(str(pngs[0])).shape == (96, 160, 3)
    )


def test_what_cannot_be_made_is_said_before_anything_is_written(tmp_path, sim):
    sc2d = load_scene(write_2d_log(tmp_path / "t.jsonl", two_people()))
    base = dict(model="generic", sport="football", max_clips=1, **SMALL)
    with pytest.raises(PackError, match="depth needs a 3D view"):
        build_pack(
            "x", tmp_path / "a", PackOptions(view="source", controls=("depth",), **base), scene=sc2d
        )
    with pytest.raises(PackError, match="top-down map needs 3D"):
        build_pack(
            "x",
            tmp_path / "b",
            PackOptions(view="source", controls=("topdown",), **base),
            scene=sc2d,
        )
    with pytest.raises(PackError, match="needs 3D tracking"):
        build_pack("x", tmp_path / "c", PackOptions(view="orbit", **base), scene=sc2d)
    with pytest.raises(PackError, match="unknown control"):
        build_pack(
            "x",
            tmp_path / "d",
            PackOptions(view="source", controls=("hologram",), **base),
            scene=sc2d,
        )
    with pytest.raises(PackError, match="--dataset needs the real footage"):
        build_pack(
            "x", tmp_path / "e", PackOptions(view="source", dataset="folder", **base), scene=sc2d
        )
    with pytest.raises(PackError, match="multiples of 16"):
        build_pack(
            "x",
            tmp_path / "f",
            PackOptions(model="wan-vace", view="source", size=(830, 480)),
            scene=sc2d,
        )
    with pytest.raises(PackError, match="not valid"):
        build_pack("x", tmp_path / "g", PackOptions(model="wan-vace", frames=50), scene=sc2d)
    with pytest.raises(PackError, match="unknown model profile"):
        build_pack("x", tmp_path / "h", PackOptions(model="sora-9"), scene=sc2d)
    assert not (tmp_path / "a").exists()  # nothing was written for a refusal made up front


def test_a_long_log_must_be_cut_or_chosen_from(tmp_path):
    log = write_2d_log(
        tmp_path / "t.jsonl", [Spec(1, 0, 5399, 100, 0, 300, 150)], n=5400, fps=30.0
    )  # 3 minutes
    with pytest.raises(PackError, match="choose a stretch with --start/--end"):
        build_pack(log, tmp_path / "pack", PackOptions(model="generic", **SMALL))


def test_defaults_follow_the_model_and_the_data(sim, tmp_path):
    from sportstrack.aivideo.views import SourceView

    can = available_controls(sim, make_view("orbit", sim, (160, 96)))
    assert all(v is None for v in can.values())
    # a video-to-video model gets the previs, and the skeleton comes along because every pipeline can use it
    assert choose_controls(get_profile("hunyuanvideo"), None, can) == ["pose", "proxy"]
    assert choose_controls(get_profile("wan-vace"), None, can) == [
        "pose",
        "depth",
        "boxes",
        "proxy",
        "trail",
    ]
    # 3D tracking through its own calibrated camera has depth; 2D tracking has none and the pack says why
    assert available_controls(sim, SourceView((160, 96)).prepare(sim))["depth"] is None
    sc2d = load_scene(write_2d_log(tmp_path / "t.jsonl", two_people()))
    can2d = available_controls(sc2d, SourceView((160, 96)).prepare(sc2d))
    assert can2d["depth"] and can2d["topdown"] and can2d["pose"] is None
    assert choose_controls(get_profile("wan-vace"), None, can2d) == [
        "pose",
        "boxes",
        "proxy",
        "trail",
    ]
    with pytest.raises(PackError, match="depth: depth needs a 3D view"):
        choose_controls(get_profile("wan-vace"), ("depth",), can2d)
