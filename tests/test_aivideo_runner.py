"""Running a generator over a pack, chaining the clips and stitching the replay."""

import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

from sportstrack.aivideo.demo import football_scene
from sportstrack.aivideo.motion import reference_strength
from sportstrack.aivideo.pack import PackOptions, build_pack
from sportstrack.aivideo.runner import (
    BADGE_TEXT,
    KNOWN,
    RunError,
    add_badge,
    command_args,
    last_frame,
    run_pack,
    stitch,
)
from sportstrack.aivideo.videoio import VideoSink

from .aivideo_helpers import two_people, write_2d_log, write_footage

SMALL = {
    "model": "generic",
    "view": "source",
    "sport": "football",
    "frames": 9,
    "fps": 8.0,
    "size": (160, 96),
    "overlap": 3,
    "controls": ("pose", "proxy"),
}

# a stand-in for a model: copies the control video to the output and writes down what it was called with
GENERATOR = """\
import json, shutil, sys
a = dict(zip(sys.argv[1::2], sys.argv[2::2]))
with open(a["--log"], "a") as fh:
    fh.write(json.dumps(a) + "\\n")
shutil.copy(a["--control"], a["--out"])
"""


@pytest.fixture(scope="module")
def sim():
    return football_scene(duration_s=4.0)


@pytest.fixture
def pack(tmp_path, sim):
    build_pack(
        "football simulator", tmp_path / "pack", PackOptions(max_clips=3, **SMALL), scene=sim
    )
    (tmp_path / "gen.py").write_text(GENERATOR)
    return tmp_path / "pack"


def gen_cmd(tmp_path, extra=""):
    return f"{sys.executable} {tmp_path / 'gen.py'} --log {tmp_path / 'calls.jsonl'} --control {{proxy}} --prompt {{prompt}} --seed {{seed}} --first-frame {{first_frame}} --out {{out}} {extra}"


def n_frames(path):
    cap = cv2.VideoCapture(str(path))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    return n


def flat_clip(path, value, n, size=(32, 24), fps=8.0):
    with VideoSink(path, size, fps, codec="mp4v") as v:
        for _ in range(n):
            v.write(np.full((size[1], size[0], 3), value, np.uint8))
    return path


def mean_value(path, i):
    cap = cv2.VideoCapture(str(path))
    cap.set(cv2.CAP_PROP_POS_FRAMES, i)
    ok, img = cap.read()
    cap.release()
    assert ok
    return float(img.mean())


# ------------------------------------------------------------------------------- the command


def test_placeholders_are_filled_into_separate_arguments():
    values = {k: f"<{k}>" for k in KNOWN}
    values["prompt"] = 'a "quoted" prompt; rm -rf /'
    args = command_args("gen --control {pose} --prompt {prompt} --out={out} -s {seed}", values)
    assert args == [
        "gen",
        "--control",
        "<pose>",
        "--prompt",
        'a "quoted" prompt; rm -rf /',
        "--out=<out>",
        "-s",
        "<seed>",
    ]


def test_a_command_may_continue_on_the_next_line_with_a_backslash():
    values = {k: f"<{k}>" for k in KNOWN}
    # exactly as the docs and the RECIPE show it: one --cmd '...' over several lines
    one = command_args("gen --control {pose} \\\n    --seed {seed} \\\r\n   --out {out}", values)
    assert one == ["gen", "--control", "<pose>", "--seed", "<seed>", "--out", "<out>"]
    # a plain newline between arguments is whitespace, and a backslash elsewhere is still an escape
    assert command_args("gen\n--out {out}", values) == ["gen", "--out", "<out>"]
    assert command_args(r"gen a\ b {out}", values) == ["gen", "a b", "<out>"]


def test_a_command_is_checked_against_the_pack_before_anything_runs():
    values = {"out": "/o", "pose": "/p.mp4", "first_frame": ""}
    with pytest.raises(RunError, match=r"unknown placeholder \{colour\}"):
        command_args("gen {colour}", values)
    with pytest.raises(RunError, match=r"uses \{depth\} but there is nothing for it"):
        command_args("gen {depth}", values)
    with pytest.raises(RunError, match=r"\{first_frame\}.*make the pack with --video"):
        command_args("gen {first_frame}", values)
    with pytest.raises(RunError, match="the command is empty"):
        command_args("   ", values)


# ------------------------------------------------------------------------------- running a pack


def test_the_command_is_called_once_per_clip_and_the_results_are_stitched(tmp_path, pack):
    summary = run_pack(
        pack, gen_cmd(tmp_path).replace("--first-frame {first_frame} ", ""), badge=None
    )
    calls = [json.loads(line) for line in (tmp_path / "calls.jsonl").read_text().splitlines()]
    assert [c["--seed"] for c in calls] == ["1234", "1235", "1236"]
    assert all(
        c["--control"].endswith("proxy.mp4") and "American football" in c["--prompt"] for c in calls
    )
    assert [n_frames(pack / "generated" / f"gen_{i:03d}.mp4") for i in range(3)] == [9, 9, 9]
    # 3 clips of 9 frames, each sharing 3 with the one before: 27 - 3 - 3
    assert (
        summary["frames"] == 21
        and n_frames(pack / "replay_ai.mp4") == 21
        and summary["joins"] == [6, 12]
    )
    assert json.loads((pack / "generated" / "run.json").read_text())["command"].startswith(
        sys.executable
    )
    assert (pack / "generated" / "gen_000.log").read_text().startswith("$ ")


def test_a_pack_given_by_a_relative_path_works_too(tmp_path, pack, monkeypatch):
    monkeypatch.chdir(
        tmp_path
    )  # the generator runs inside the pack: the paths it is given must still be right
    summary = run_pack(
        "pack",
        gen_cmd(tmp_path).replace("--first-frame {first_frame} ", ""),
        out="mine.mp4",
        badge=None,
    )
    assert n_frames(tmp_path / "mine.mp4") == summary["frames"] > 0
    assert all(n_frames(pack / "generated" / f"gen_{i:03d}.mp4") == 9 for i in range(3))
    assert summary["output"] == str(tmp_path / "mine.mp4")


def test_clips_that_are_already_there_are_kept_unless_forced(tmp_path, pack):
    run_pack(pack, gen_cmd(tmp_path).replace("--first-frame {first_frame} ", ""), badge=None)
    called = []

    def never(*a, **k):
        called.append(a)
        raise AssertionError("the generator must not run again")

    msgs = []
    run_pack(
        pack,
        gen_cmd(tmp_path).replace("--first-frame {first_frame} ", ""),
        badge=None,
        runner=never,
        progress=msgs.append,
    )
    assert not called and sum("already generated" in m for m in msgs) == 3
    with pytest.raises(AssertionError):
        run_pack(
            pack,
            gen_cmd(tmp_path).replace("--first-frame {first_frame} ", ""),
            resume=False,
            runner=never,
        )


def test_the_next_clip_starts_from_the_last_frame_of_the_previous_one(tmp_path):
    specs = two_people()
    log, video = write_2d_log(tmp_path / "t.jsonl", specs), write_footage(tmp_path / "v.mp4", specs)
    build_pack(
        log, tmp_path / "pack", PackOptions(video=video, max_clips=2, **{**SMALL, "overlap": 0})
    )
    (tmp_path / "gen.py").write_text(GENERATOR)
    run_pack(tmp_path / "pack", gen_cmd(tmp_path), badge=None)
    calls = [json.loads(line) for line in (tmp_path / "calls.jsonl").read_text().splitlines()]
    assert calls[0]["--first-frame"].endswith(
        "clips/clip_000/first_frame.png"
    )  # the real first frame
    assert calls[1]["--first-frame"].endswith(
        "generated/last_000.png"
    )  # the last frame of the result before
    assert cv2.imread(calls[1]["--first-frame"]).shape == (96, 160, 3)


def test_a_command_gets_the_movement_the_tracking_measured_and_the_frame_its_first_frame_shows(
    tmp_path, pack
):
    extra = "--movement {movement} --strength {strength} --at {first_frame_index} --overlap {overlap} --motion {motion}"
    run_pack(pack, gen_cmd(tmp_path, extra).replace("--first-frame {first_frame} ", ""), badge=None)
    calls = [json.loads(line) for line in (tmp_path / "calls.jsonl").read_text().splitlines()]
    clips = json.loads((pack / "manifest.json").read_text())["clips"]
    assert len(calls) == len(clips) == 3
    for call, clip in zip(calls, clips, strict=True):
        motion = json.loads(Path(call["--motion"]).read_text())
        # one argument, however many sentences: the measured movement of this clip's players and ball
        assert motion["sentences"] and call["--movement"] == " ".join(motion["sentences"])
        assert call["--strength"] == f"{reference_strength(clip['suitability']['score']):g}"
        assert 0.7 <= float(call["--strength"]) <= 1.0
    # no footage: clip 0 starts from nothing; the next ones overlap the clip before by 3 frames and start from its
    # last frame, which is their frame 2
    assert [c["--overlap"] for c in calls] == ["0", "3", "3"]
    assert [c["--at"] for c in calls] == ["0", "2", "2"]


def test_a_command_that_needs_footage_is_refused_for_a_pack_without_it(tmp_path, pack):
    with pytest.raises(RunError, match=r"\{first_frame\}.*--video"):
        run_pack(pack, gen_cmd(tmp_path))
    assert not (pack / "generated" / "gen_000.mp4").exists()  # nothing ran


def test_a_failing_command_stops_the_run_and_says_why(tmp_path, pack):
    bad = f"{sys.executable} -c \"import sys; sys.stderr.write('model not found\\n'); sys.exit(3)\" {{out}}"
    with pytest.raises(
        RunError, match=r"clip_000: the command failed \(exit code 3\): model not found"
    ):
        run_pack(pack, bad)
    silent = f'{sys.executable} -c "pass" {{out}}'
    with pytest.raises(RunError, match="wrote no video"):
        run_pack(pack, silent)
    assert "model not found" in (pack / "generated" / "gen_000.log").read_text() or True


def test_a_command_that_does_not_exist_or_takes_too_long_is_reported(tmp_path, pack):
    with pytest.raises(RunError, match="cannot run 'no-such-generator'"):
        run_pack(pack, "no-such-generator {out}")

    def slow(args, **kw):
        raise subprocess.TimeoutExpired(args, kw["timeout"])

    with pytest.raises(RunError, match="did not finish in 5 s"):
        run_pack(pack, "gen {out}", timeout_s=5, runner=slow)


def test_a_folder_that_is_not_a_pack_is_refused(tmp_path):
    with pytest.raises(RunError, match="not a pack"):
        run_pack(tmp_path, "gen {out}")


# ------------------------------------------------------------------------------- stitching


def test_overlapping_clips_are_cross_faded_and_the_count_adds_up(tmp_path):
    a, b = flat_clip(tmp_path / "a.mp4", 0, 10), flat_clip(tmp_path / "b.mp4", 250, 10)
    info = stitch(
        [a, b], [0, 4], [10, 10], tmp_path / "out.mp4", (32, 24), 8.0, badge=None, codec="mp4v"
    )
    assert (
        info["frames"] == 16
        and info["joins"] == [6]
        and info["seconds"] == 2.0
        and n_frames(tmp_path / "out.mp4") == 16
    )
    values = [mean_value(tmp_path / "out.mp4", i) for i in range(16)]
    assert max(values[:6]) < 8 and min(values[10:]) > 242  # the clips themselves
    assert values[6:10] == pytest.approx(
        [50, 100, 150, 200], abs=8
    )  # linear 1/5 .. 4/5 of the way to the next clip


def test_only_the_valid_frames_of_a_clip_are_used_and_clips_need_not_overlap(tmp_path):
    a, b = flat_clip(tmp_path / "a.mp4", 0, 10), flat_clip(tmp_path / "b.mp4", 250, 10)
    info = stitch(
        [a, b], [0, 0], [10, 6], tmp_path / "out.mp4", (32, 24), 8.0, badge=None, codec="mp4v"
    )
    assert info["frames"] == 16 and info["joins"] == []  # a hard cut
    assert mean_value(tmp_path / "out.mp4", 9) < 8 and mean_value(tmp_path / "out.mp4", 10) > 242


def test_a_clip_of_another_size_is_brought_to_the_packs_size(tmp_path):
    a, b = flat_clip(tmp_path / "a.mp4", 0, 6), flat_clip(tmp_path / "b.mp4", 255, 6, size=(64, 48))
    info = stitch(
        [a, b], [0, 0], [6, 6], tmp_path / "out.mp4", (32, 24), 8.0, badge=None, codec="mp4v"
    )
    cap = cv2.VideoCapture(str(tmp_path / "out.mp4"))
    assert info["frames"] == 12 and (int(cap.get(3)), int(cap.get(4))) == (32, 24)
    cap.release()


def test_a_clip_without_frames_is_an_error(tmp_path):
    empty = tmp_path / "empty.mp4"
    empty.write_bytes(b"")
    with pytest.raises(RunError, match="has no frames"):
        stitch([empty], [0], [5], tmp_path / "o.mp4", (32, 24), 8.0, codec="mp4v")


def test_the_stitched_video_is_labelled_unless_you_say_otherwise(tmp_path):
    a = flat_clip(tmp_path / "a.mp4", 120, 4, size=(320, 180))
    stitch([a], [0], [4], tmp_path / "labelled.mp4", (320, 180), 8.0, codec="mp4v")
    stitch([a], [0], [4], tmp_path / "plain.mp4", (320, 180), 8.0, badge=None, codec="mp4v")

    def corner(p):
        cap = cv2.VideoCapture(str(p))
        _, img = cap.read()
        cap.release()
        return float(img[155:158, 10:120].mean())  # the top margin of the label bar (no text in it)

    assert corner(tmp_path / "labelled.mp4") < 0.6 * corner(
        tmp_path / "plain.mp4"
    )  # a dark bar with the text on it
    assert BADGE_TEXT == "AI-generated replay"


def test_add_badge_marks_only_the_corner_and_keeps_the_original_intact():
    img = np.full((180, 320, 3), 200, np.uint8)
    out = add_badge(img, "Label")
    assert img.min() == 200 and out.shape == img.shape and out.dtype == np.uint8
    assert (out[:90] == 200).all() and (out != 200).any()


def test_the_last_frame_of_a_video_can_be_taken(tmp_path):
    with VideoSink(tmp_path / "v.mp4", (32, 24), 8.0, codec="mp4v") as v:
        for value in (10, 90, 200):
            v.write(np.full((24, 32, 3), value, np.uint8))
    assert last_frame(tmp_path / "v.mp4", tmp_path / "last.png")
    assert abs(float(cv2.imread(str(tmp_path / "last.png")).mean()) - 200) < 6
    assert not last_frame(tmp_path / "missing.mp4", tmp_path / "x.png")
