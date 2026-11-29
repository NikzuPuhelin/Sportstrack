"""``sportstrack aivideo ...`` through the main command line."""

import json
import sys

import cv2
import pytest

from sportstrack.aivideo import verify as verify_module
from sportstrack.aivideo.profiles import PROFILES
from sportstrack.cli import main

from .aivideo_helpers import skeleton_detector, two_people, write_2d_log, write_footage

PACK = [
    "--model",
    "generic",
    "--frames",
    "9",
    "--fps",
    "8",
    "--size",
    "160x96",
    "--sport",
    "football",
]

GENERATOR = """\
import shutil, sys
a = dict(zip(sys.argv[1::2], sys.argv[2::2]))
shutil.copy(a["--control"], a["--out"])
"""


def n_frames(path):
    cap = cv2.VideoCapture(str(path))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    return n


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    d = tmp_path_factory.mktemp("aivideo_cli")
    specs = two_people()
    return {
        "dir": d,
        "log": write_2d_log(d / "t.jsonl", specs),
        "video": write_footage(d / "v.mp4", specs),
    }


@pytest.fixture(scope="module")
def pack(data):
    out = data["dir"] / "pack"
    rc = main(
        [
            "aivideo",
            "pack",
            str(data["log"]),
            "--out",
            str(out),
            *PACK,
            "--max-clips",
            "2",
            "--overlap",
            "0",
            "--video",
            str(data["video"]),
            "--controls",
            "pose,proxy",
        ]
    )
    assert rc == 0
    return out


# ------------------------------------------------------------------------------- models and scan


def test_models_lists_every_family_as_text_and_as_json(capsys):
    assert main(["aivideo", "models"]) == 0
    text = capsys.readouterr().out
    assert all(name in text for name in PROFILES) and "check the model card" in text
    assert main(["aivideo", "models", "--json"]) == 0
    listed = json.loads(capsys.readouterr().out)
    assert [m["name"] for m in listed] == list(PROFILES)
    wan = next(m for m in listed if m["name"] == "wan-vace")
    assert wan["frames"] == 81 and wan["fps"] == 16.0 and "pose" in wan["controls"]


def test_scan_reports_the_best_stretches_of_a_log(data, capsys):
    assert (
        main(
            [
                "aivideo",
                "scan",
                str(data["log"]),
                "--model",
                "generic",
                "--length",
                "1.0",
                "--top",
                "2",
            ]
        )
        == 0
    )
    text = capsys.readouterr().out
    assert "2D tracking" in text and "best 1.0 s windows" in text and "score is a heuristic" in text
    assert (
        main(
            ["aivideo", "scan", str(data["log"]), "--model", "generic", "--length", "1.0", "--json"]
        )
        == 0
    )
    info = json.loads(capsys.readouterr().out)
    assert info["mode"] == "2d" and info["people_tracks"] == 2 and info["picture"] == [640, 360]
    assert info["best"] and 0.0 <= info["best"][0]["score"] <= 1.0 and info["window_s"] == 1.0


def test_scan_of_something_that_is_not_a_log_is_a_clean_error(tmp_path, capsys):
    assert main(["aivideo", "scan", str(tmp_path / "missing.jsonl")]) == 2
    assert capsys.readouterr().err.startswith("error:")


# ------------------------------------------------------------------------------- pack


def test_pack_writes_clips_prompts_and_a_manifest(pack, capsys):
    manifest = json.loads((pack / "manifest.json").read_text())
    assert manifest["format"] == "sportstrack-ai-pack" and len(manifest["clips"]) == 2
    for name in ("README.md", "RECIPE.md"):
        assert (pack / name).stat().st_size > 200
    clip = pack / "clips" / "clip_000"
    for name in (
        "pose.mp4",
        "proxy.mp4",
        "prompt.txt",
        "negative.txt",
        "skeletons.json",
        "trajectories.json",
        "first_frame.png",
    ):
        assert (clip / name).is_file(), name
    assert not (clip / "depth.mp4").exists()  # only what was asked for
    assert (
        n_frames(clip / "pose.mp4") == 9
        and "American football" in (clip / "prompt.txt").read_text()
    )


def test_the_ball_can_be_left_out_from_the_command_line(data, tmp_path, capsys):
    out = tmp_path / "noball"
    assert (
        main(
            [
                "aivideo",
                "pack",
                str(data["log"]),
                "--out",
                str(out),
                *PACK,
                "--max-clips",
                "1",
                "--controls",
                "pose",
                "--no-ball",
            ]
        )
        == 0
    )
    assert "ball left out" in json.loads((out / "manifest.json").read_text())["scene"]["cleaned"]
    assert (
        main(
            [
                "aivideo",
                "preview",
                str(data["log"]),
                "--out",
                str(tmp_path / "nb.mp4"),
                "--size",
                "160x96",
                "--no-ball",
            ]
        )
        == 0
    )


def test_pack_arranges_a_training_set_when_asked(data, tmp_path, capsys):
    rc = main(
        [
            "aivideo",
            "pack",
            str(data["log"]),
            "--out",
            str(tmp_path / "p"),
            *PACK,
            "--max-clips",
            "1",
            "--video",
            str(data["video"]),
            "--controls",
            "pose",
            "--dataset",
            "jsonl",
        ]
    )
    assert rc == 0
    assert (
        tmp_path / "p" / "clips" / "clip_000" / "source.mp4"
    ).is_file()  # --dataset implies the real footage
    assert list((tmp_path / "p").glob("dataset/*.jsonl")), "no dataset file"


def test_pack_refuses_what_it_cannot_do_with_a_message_not_a_traceback(data, tmp_path, capsys):
    assert (
        main(["aivideo", "pack", str(tmp_path / "missing.jsonl"), "--out", str(tmp_path / "o")])
        == 2
    )
    assert capsys.readouterr().err.startswith("error:")
    # depth needs 3D tracking
    assert (
        main(
            [
                "aivideo",
                "pack",
                str(data["log"]),
                "--out",
                str(tmp_path / "o2"),
                *PACK,
                "--controls",
                "depth",
            ]
        )
        == 2
    )
    assert "depth" in capsys.readouterr().err
    for bad in (["--size", "wide"], ["--controls", "colour"], ["--model", "no-such-model"]):
        with pytest.raises(SystemExit) as stop:
            main(["aivideo", "pack", str(data["log"]), "--out", str(tmp_path / "o3"), *bad])
        assert stop.value.code == 2
    assert "expected WIDTHxHEIGHT" in capsys.readouterr().err


def test_inputs_that_cannot_work_are_refused_before_any_rendering(data, tmp_path, capsys):
    base = ["aivideo", "pack", str(data["log"]), "--out", str(tmp_path / "o"), "--model", "generic"]
    # a footage file that is not there, a camera the log does not have, a folder that cannot be written
    assert (
        main(
            [
                *base,
                "--frames",
                "9",
                "--fps",
                "8",
                "--size",
                "160x96",
                "--video",
                str(tmp_path / "no.mp4"),
            ]
        )
        == 2
    )
    assert "cannot open the video" in capsys.readouterr().err
    assert main([*base, "--frames", "9", "--fps", "8", "--size", "160x96", "--camera", "cam9"]) == 2
    assert "no camera 'cam9'" in capsys.readouterr().err
    assert (
        main(
            [
                "aivideo",
                "pack",
                str(data["log"]),
                "--out",
                "/proc/no/such/folder",
                "--model",
                "generic",
            ]
        )
        == 2
    )
    assert capsys.readouterr().err.startswith("error:")
    # numbers that make no sense are the command line's complaint (exit code 2), not a crash or a silent default
    for bad in (
        ["--size", "0x0"],
        ["--size", "8x8"],
        ["--frames", "0"],
        ["--fps", "0"],
        ["--fps", "nan"],
        ["--speed", "-1"],
        ["--max-clips", "0"],
    ):
        with pytest.raises(SystemExit) as stop:
            main([*base, *bad])
        assert stop.value.code == 2, bad
    capsys.readouterr()
    for command in (
        ["aivideo", "scan", str(data["log"]), "--length", "-1"],
        ["aivideo", "preview", str(data["log"]), "--out", str(tmp_path / "x.mp4"), "--fps", "0"],
    ):
        with pytest.raises(SystemExit) as stop:
            main(command)
        assert stop.value.code == 2
    assert "must be greater than 0" in capsys.readouterr().err
    assert not (tmp_path / "o").exists()  # nothing was started


def test_the_model_s_own_rules_are_explained(data, tmp_path, capsys):
    assert (
        main(
            [
                "aivideo",
                "pack",
                str(data["log"]),
                "--out",
                str(tmp_path / "o"),
                "--model",
                "wan-vace",
                "--frames",
                "10",
            ]
        )
        == 2
    )
    assert "10 frames is not valid (4n+1); try 9" in capsys.readouterr().err
    assert (
        main(
            [
                "aivideo",
                "pack",
                str(data["log"]),
                "--out",
                str(tmp_path / "o"),
                "--model",
                "wan-vace",
                "--size",
                "833x480",
            ]
        )
        == 2
    )
    assert "multiples of 16" in capsys.readouterr().err
    assert (
        main(["aivideo", "pack", str(data["log"]), "--out", str(tmp_path / "o"), "--view", "orbit"])
        == 2
    )
    assert "needs 3D tracking" in capsys.readouterr().err
    assert (
        main(
            [
                "aivideo",
                "pack",
                str(data["log"]),
                "--out",
                str(tmp_path / "o"),
                "--view",
                "sideways",
            ]
        )
        == 2
    )
    assert "unknown view" in capsys.readouterr().err


# ------------------------------------------------------------------------------- preview and demo


def test_preview_is_a_replay_without_any_ai(data, tmp_path, capsys):
    out = tmp_path / "replay.mp4"
    assert (
        main(
            [
                "aivideo",
                "preview",
                str(data["log"]),
                "--out",
                str(out),
                "--size",
                "160x96",
                "--fps",
                "10",
                "--video",
                str(data["video"]),
                "--sport",
                "football",
            ]
        )
        == 0
    )
    assert (
        "replay written" in capsys.readouterr().out and n_frames(out) == 20
    )  # 2 s of tracking at 10 fps
    assert (
        main(
            [
                "aivideo",
                "preview",
                str(data["log"]),
                "--out",
                str(tmp_path / "slow.mp4"),
                "--size",
                "160x96",
                "--fps",
                "10",
                "--speed",
                "0.5",
                "--kind",
                "pose",
                "--no-badge",
            ]
        )
        == 0
    )
    assert n_frames(tmp_path / "slow.mp4") == 40  # half speed: twice as many frames
    assert (
        main(
            [
                "aivideo",
                "preview",
                str(data["log"]),
                "--out",
                str(tmp_path / "x.mp4"),
                "--max-seconds",
                "0.5",
            ]
        )
        == 2
    )
    assert "error:" in capsys.readouterr().err


def test_demo_needs_no_tracking_and_can_leave_the_play_as_a_3d_log(tmp_path, capsys):
    out, log = tmp_path / "demo", tmp_path / "play.jsonl"
    assert (
        main(
            [
                "aivideo",
                "demo",
                "--out",
                str(out),
                "--model",
                "animatediff-sd15",
                "--duration",
                "3",
                "--log-out",
                str(log),
            ]
        )
        == 0
    )
    clip = out / "clips" / "clip_000"
    assert (
        n_frames(clip / "pose.mp4") == 16
        and (clip / "depth.mp4").is_file()
        and (clip / "skeletons.json").is_file()
    )
    assert json.loads((out / "manifest.json").read_text())["provenance"]["synthetic"] is True
    capsys.readouterr()
    # the log it wrote is an ordinary 3D tracking log
    assert main(["aivideo", "scan", str(log), "--model", "animatediff-sd15", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["mode"] == "3d"


# ------------------------------------------------------------------------------- run


def test_run_calls_the_generator_and_stitches_the_replay(pack, data, capsys):
    gen = data["dir"] / "gen.py"
    gen.write_text(GENERATOR)
    cmd = f"{sys.executable} {gen} --control {{pose}} --out {{out}}"
    assert main(["aivideo", "run", str(pack), "--cmd", cmd]) == 0
    assert (
        "replay:" in capsys.readouterr().out and n_frames(pack / "replay_ai.mp4") == 16
    )  # 2 s of tracking at 8 fps: two clips of 9, the last moved back to fit the data, so they share 2 frames
    assert (
        main(
            [
                "aivideo",
                "run",
                str(pack),
                "--cmd",
                cmd,
                "--out",
                str(data["dir"] / "mine.mp4"),
                "--no-badge",
            ]
        )
        == 0
    )
    assert n_frames(data["dir"] / "mine.mp4") == 16


def test_run_reports_a_failing_generator_with_exit_code_1(pack, capsys):
    cmd = f"{sys.executable} -c \"import sys; sys.stderr.write('out of memory\\n'); sys.exit(7)\" {{out}}"
    assert main(["aivideo", "run", str(pack), "--cmd", cmd, "--force"]) == 1
    err = capsys.readouterr().err
    assert err.startswith("error:") and "exit code 7" in err and "out of memory" in err
    assert main(["aivideo", "run", str(pack), "--cmd", "gen {colour}"]) == 1
    assert "unknown placeholder" in capsys.readouterr().err


def test_run_on_a_folder_that_is_not_a_pack_is_an_error(tmp_path, capsys):
    assert main(["aivideo", "run", str(tmp_path), "--cmd", "gen {out}"]) == 1
    assert "not a pack" in capsys.readouterr().err


# ------------------------------------------------------------------------------- verify


def test_verify_scores_a_generated_video_against_the_clips_tracking(pack, monkeypatch, capsys):
    clip = pack / "clips" / "clip_000"
    monkeypatch.setattr(
        verify_module, "yolo_detector", lambda weights=None, imgsz=None: skeleton_detector(clip)
    )
    assert main(["aivideo", "verify", str(clip), str(clip / "pose.mp4"), "--min-px", "8"]) == 0
    out = capsys.readouterr().out
    assert "followed the tracking?  score 1.00" in out and "recall" in out and "100%" in out
    monkeypatch.setattr(
        verify_module,
        "yolo_detector",
        lambda weights=None, imgsz=None: skeleton_detector(clip, drop=1),
    )
    assert (
        main(["aivideo", "verify", str(clip), str(clip / "pose.mp4"), "--min-px", "8", "--json"])
        == 0
    )
    res = json.loads(capsys.readouterr().out)  # nothing but the JSON on stdout
    assert (
        res["frames"] == 9
        and 0.0 < res["recall"] < 1.0
        and res["precision"] == 1.0
        and 0.0 < res["score"] < 1.0
    )


def test_verify_says_so_when_there_was_nobody_to_compare(pack, monkeypatch, capsys):
    clip = pack / "clips" / "clip_000"
    monkeypatch.setattr(
        verify_module, "yolo_detector", lambda weights=None, imgsz=None: lambda img: []
    )
    assert main(["aivideo", "verify", str(clip), str(clip / "pose.mp4"), "--min-px", "5000"]) == 0
    assert (
        "n/a" in capsys.readouterr().out
    )  # no people big enough: no percentages to print, and no crash


def test_verify_errors_are_exit_code_1(pack, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(
        verify_module, "yolo_detector", lambda weights=None, imgsz=None: lambda img: []
    )
    assert (
        main(["aivideo", "verify", str(tmp_path), str(pack / "clips" / "clip_000" / "pose.mp4")])
        == 1
    )
    assert "no skeletons.json" in capsys.readouterr().err


# ------------------------------------------------------------------------------- registration


def test_aivideo_is_part_of_the_main_command(capsys):
    with pytest.raises(SystemExit) as stop:
        main(["aivideo"])  # a sub-command is required
    assert stop.value.code == 2
    capsys.readouterr()
    with pytest.raises(SystemExit) as stop:
        main(["aivideo", "--help"])
    assert stop.value.code == 0
    text = capsys.readouterr().out
    assert all(
        word in text for word in ("models", "scan", "pack", "preview", "demo", "run", "verify")
    )
    with pytest.raises(SystemExit):
        main(["--help"])
    assert "aivideo" in capsys.readouterr().out
