import json

import cv2
import numpy as np
import pytest

from sportstrack.cli import main
from sportstrack.evaluation import write_mot_txt
from sportstrack.export import JsonlExporter
from sportstrack.types import CameraObservations2D, FrameResult2D, PersonDetection2D


@pytest.fixture(scope="module")
def benchmark_dir(tmp_path_factory):
    out = tmp_path_factory.mktemp("benchmark")
    assert (
        main(["benchmark", "--duration", "3", "--cameras", "4", "--out", str(out), "--brief"]) == 0
    )
    return out


def test_benchmark_writes_everything_needed_to_check_it_again(benchmark_dir, capsys):
    for name in ("report.json", "report.md", "ground_truth.json", "tracking.jsonl"):
        assert (benchmark_dir / name).stat().st_size > 100
    report = json.loads((benchmark_dir / "report.json").read_text())
    assert report["people"]["identities"] == 24 and report["people"]["id_switches"] == 0
    assert "Simulated NFL-style play" in (benchmark_dir / "report.md").read_text()


def test_evaluate_reproduces_the_benchmark_from_its_log(benchmark_dir, tmp_path, capsys):
    out_json = tmp_path / "again.json"
    rc = main([
        "evaluate", str(benchmark_dir / "tracking.jsonl"), "--gt", str(benchmark_dir / "ground_truth.json"),
        "--json", str(out_json), "--brief", "--max-id-switches", "0",
    ])  # fmt: skip
    assert rc == 0
    assert "PASS" in capsys.readouterr().out
    again = json.loads(out_json.read_text())
    first = json.loads((benchmark_dir / "report.json").read_text())
    assert again["people"]["IDF1"] == pytest.approx(first["people"]["IDF1"])
    assert again["people"]["id_switches"] == first["people"]["id_switches"] == 0
    assert again["equipment"]["identities"] == 2


def test_without_ground_truth_it_lists_suspects_instead(benchmark_dir, tmp_path, capsys):
    out_json = tmp_path / "diag.json"
    rc = main(
        [
            "evaluate",
            str(benchmark_dir / "tracking.jsonl"),
            "--json",
            str(out_json),
            "--max-swap-suspects",
            "0",
        ]
    )
    assert rc == 0
    text = capsys.readouterr().out
    assert "no ground truth" in text and "possible ID swaps 0" in text
    diag = json.loads(out_json.read_text())["people_diagnosis"]
    assert diag["summary"]["tracks"] == 24 and diag["summary"]["possible_id_swaps"] == 0


def test_failed_requirements_give_exit_code_1(benchmark_dir, capsys):
    rc = main([
        "evaluate", str(benchmark_dir / "tracking.jsonl"), "--gt", str(benchmark_dir / "ground_truth.json"),
        "--brief", "--min-idf1", "1.01",
    ])  # fmt: skip
    assert rc == 1
    assert "FAIL: IDF1" in capsys.readouterr().err


def test_a_legacy_tracker_style_result_is_flagged(tmp_path, capsys):
    """Two people cross and the tracker swaps their IDs: scored with truth, and spotted without."""
    n, fps = 90, 30.0
    t = np.arange(n)[:, None] / fps
    a = np.hstack([-3 + 3 * t, np.zeros((n, 1))])
    b = np.hstack([3 - 3 * t, np.full((n, 1), 0.4)])
    gt = [{1: a[i], 2: b[i]} for i in range(n)]
    hyp = [{1: a[i], 2: b[i]} if i < 32 else {1: b[i], 2: a[i]} for i in range(n)]
    gt_path = tmp_path / "ground_truth.json"
    from sportstrack.evaluation import save_ground_truth

    save_ground_truth(
        gt_path, {"players": [{k: np.append(v, 0.9) for k, v in f.items()} for f in gt]}, fps=fps
    )
    log = tmp_path / "tracking.jsonl"
    _write_3d_log(log, hyp, fps)
    assert (
        main(["evaluate", str(log), "--gt", str(gt_path), "--brief", "--max-id-switches", "0"]) == 1
    )
    out = capsys.readouterr()
    assert "ID switches 2" in out.out and "FAIL" in out.err
    assert main(["evaluate", str(log), "--max-swap-suspects", "0"]) == 1
    assert "swap" in capsys.readouterr().out


def _write_3d_log(path, table, fps):
    from sportstrack.skeleton import NUM_KEYPOINTS
    from sportstrack.types import FrameResult, Player3D

    w = JsonlExporter(path, {"fps": fps}, mode="3d", cameras={"cam1": {"device": "x"}})
    for i, row in enumerate(table):
        players = []
        for pid, xy in row.items():
            players.append(
                Player3D(
                    pid,
                    np.full((NUM_KEYPOINTS, 3), np.nan),
                    np.ones(NUM_KEYPOINTS),
                    np.full(NUM_KEYPOINTS, 3),
                    np.zeros(NUM_KEYPOINTS),
                    root_filtered=np.array([xy[0], xy[1], 0.9]),
                    root_velocity_mps=np.zeros(3),
                )
            )
        w.write(FrameResult(i, i / fps, players, [], []))
    w.close()


def test_motchallenge_files_are_scored_in_image_space(tmp_path, capsys):
    n = 40
    gt = [
        {
            1: np.array([10 + 5 * i, 100, 50 + 5 * i, 200.0]),
            2: np.array([300 - 5 * i, 100, 340 - 5 * i, 200.0]),
        }
        for i in range(n)
    ]
    hyp = [
        {1: g[1], 2: g[2]} if i < 20 else {1: g[2], 2: g[1]} for i, g in enumerate(gt)
    ]  # IDs exchanged
    write_mot_txt(tmp_path / "gt.txt", gt)
    write_mot_txt(tmp_path / "hyp.txt", hyp)
    out_json = tmp_path / "r.json"
    rc = main(
        [
            "evaluate",
            str(tmp_path / "hyp.txt"),
            "--gt",
            str(tmp_path / "gt.txt"),
            "--json",
            str(out_json),
            "--brief",
        ]
    )
    assert rc == 0
    people = json.loads(out_json.read_text())["people"]
    assert people["id_switches"] == 2 and people["unit"] == "IoU"
    assert (
        main(
            [
                "evaluate",
                str(tmp_path / "hyp.txt"),
                "--gt",
                str(tmp_path / "gt.txt"),
                "--brief",
                "--max-id-switches",
                "0",
            ]
        )
        == 1
    )


def test_a_2d_log_is_scored_by_camera_with_its_own_tracker_ids(tmp_path, capsys):
    n, fps = 30, 30.0
    gt = [{7: np.array([20 + 4 * i, 50, 60 + 4 * i, 150.0])} for i in range(n)]
    write_mot_txt(tmp_path / "gt.txt", gt)
    log = tmp_path / "tracking.jsonl"
    w = JsonlExporter(log, {"fps": fps}, mode="2d", cameras={"cam1": {"device": "clip.mp4"}})
    for i in range(n):
        box = gt[i][7]
        kp = np.zeros((17, 3))
        person = PersonDetection2D(
            "cam1", 3 if i < 15 else 9, box, 0.9, kp
        )  # the camera's tracker changed ID
        w.write(FrameResult2D(i, i / fps, {"cam1": CameraObservations2D([person], [])}))
    w.close()
    out_json = tmp_path / "r.json"
    assert (
        main(
            [
                "evaluate",
                str(log),
                "--gt",
                str(tmp_path / "gt.txt"),
                "--json",
                str(out_json),
                "--brief",
            ]
        )
        == 0
    )
    people = json.loads(out_json.read_text())["people"]
    assert people["id_switches"] == 1 and people["IDF1"] == pytest.approx(0.5, abs=0.05)
    assert main(["evaluate", str(log), "--camera", "nope"]) == 2


def test_bad_input_is_reported_not_raised(tmp_path, benchmark_dir, capsys):
    assert main(["evaluate", str(tmp_path / "missing.jsonl")]) == 2
    (tmp_path / "x.txt").write_text("1,1,0,0,10,10,1\n")
    assert (
        main(["evaluate", str(benchmark_dir / "tracking.jsonl"), "--gt", str(tmp_path / "x.txt")])
        == 2
    )
    assert main(["benchmark", "--duration", "1", "--out", str(tmp_path / "o")]) == 2
    err = capsys.readouterr().err
    assert "error:" in err


def test_the_benchmark_can_render_a_video_with_the_ids_drawn(tmp_path):
    out = tmp_path / "fb"
    assert (
        main(
            [
                "benchmark",
                "--duration",
                "2.5",
                "--cameras",
                "3",
                "--out",
                str(out),
                "--video",
                "--video-camera",
                "cam2",
                "--brief",
            ]
        )
        == 0
    )
    mosaic = cv2.VideoCapture(str(out / "football_mosaic.mp4"))
    assert mosaic.isOpened() and int(mosaic.get(cv2.CAP_PROP_FRAME_COUNT)) == 75
    ok, frame = mosaic.read()
    assert (
        ok and frame.shape[1] == 2 * 640
    )  # three cameras tile into a 2 x 2 mosaic of 640-px tiles
    big = cv2.VideoCapture(str(out / "football_ids.mp4"))
    ok, frame = big.read()
    assert ok and frame.shape[:2] == (720, 1280)  # the chosen camera at full resolution
    mosaic.release()
    big.release()
