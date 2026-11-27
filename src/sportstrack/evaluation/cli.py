"""``sportstrack evaluate`` and ``sportstrack benchmark``.

``evaluate`` scores any tracking result - a ``tracking.jsonl`` written by this package, or a
MOTChallenge ``.txt`` from another tracker - against ground truth, or, with no ground truth, lists
the places where its identities look suspicious.  ``benchmark`` runs the simulated NFL-style play
(22 players and 2 officials in contact, a thrown ball lost in a pile, detector noise) through the
whole pipeline and scores it against the exact truth.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

from .diagnostics import diagnose, format_diagnosis
from .jitter import jitter_stats
from .loaders import (
    boxes_from_log,
    load_ground_truth,
    predicted_from_log,
    read_mot_txt,
    save_ground_truth,
    tables_from_log,
)
from .mot import evaluate_tracks, iou_distance
from .report import class_report, format_class, save_json, to_markdown

PEOPLE_CLASSES = ("players", "officials", "people")
EQUIPMENT_CLASSES = ("ball", "balls", "equipment")


def add_parsers(sub: argparse._SubParsersAction) -> None:
    ev = sub.add_parser(
        "evaluate",
        help="score a tracking result against ground truth, or check it without any",
        description=__doc__,
    )
    ev.add_argument("log", help="tracking.jsonl (3D or 2D), or a MOTChallenge tracker .txt")
    ev.add_argument(
        "--gt",
        help="ground truth: ground_truth.json from `benchmark` (metres) or a MOTChallenge gt.txt "
        "(pixels). Without it, only checks that need none are run.",
    )
    ev.add_argument("--camera", help="which camera's tracks to use for a 2D log")
    ev.add_argument(
        "--frames",
        type=int,
        help="frame count of a MOT .txt result (to count trailing empty frames)",
    )
    ev.add_argument("--fps", type=float, help="frame rate (default: from the log)")
    ev.add_argument(
        "--threshold",
        type=float,
        default=0.75,
        help="people: metres within which a track is 'that person' (default 0.75)",
    )
    ev.add_argument(
        "--equipment-threshold", type=float, default=1.0, help="equipment: metres (default 1.0)"
    )
    ev.add_argument("--iou", type=float, default=0.5, help="boxes: minimum overlap (default 0.5)")
    ev.add_argument("--json", metavar="FILE", help="write the full report as JSON")
    ev.add_argument("--markdown", metavar="FILE", help="write a summary table as Markdown")
    ev.add_argument("--brief", action="store_true", help="no per-identity table")
    _gates(ev)
    ev.set_defaults(func=_cmd_evaluate)

    bm = sub.add_parser(
        "benchmark",
        help="run the simulated NFL-style play through the whole pipeline and score it",
        description=__doc__,
    )
    bm.add_argument(
        "--difficulty",
        choices=["easy", "normal", "hard"],
        default="normal",
        help="how badly the simulated detectors behave",
    )
    bm.add_argument("--seed", type=int, default=0)
    bm.add_argument("--cameras", type=int, default=6, help="cameras around the field (default 6)")
    bm.add_argument(
        "--duration",
        type=float,
        default=9.0,
        help="seconds of play (default 9; >= 7.5 includes the pile-up)",
    )
    bm.add_argument("--fps", type=float, default=30.0)
    bm.add_argument(
        "--fusion",
        choices=["tracks", "legacy"],
        default="tracks",
        help="tracker: the track-first fuser, or the original per-frame one",
    )
    bm.add_argument(
        "--teams", type=int, default=3, help="jersey-colour groups to cluster (0 = off, default 3)"
    )
    bm.add_argument("--config", help="pipeline YAML to start from")
    bm.add_argument(
        "--out", default="out/football", help="folder for the report, ground truth, log and video"
    )
    bm.add_argument(
        "--video",
        action="store_true",
        help="also render the play: football_mosaic.mp4 (all cameras) and football_ids.mp4 "
        "(one camera at full resolution, every ID readable)",
    )
    bm.add_argument(
        "--video-camera", default="cam1", help="camera for the full-resolution video (default cam1)"
    )
    bm.add_argument("--brief", action="store_true", help="no per-identity table")
    _gates(bm)
    bm.set_defaults(func=_cmd_benchmark)


def _gates(p: argparse.ArgumentParser) -> None:
    g = p.add_argument_group("pass / fail (exit code 1 when violated; for CI)")
    g.add_argument(
        "--min-idf1", type=float, metavar="X", help="people IDF1 must be at least X (0-1)"
    )
    g.add_argument("--min-mota", type=float, metavar="X")
    g.add_argument("--max-id-switches", type=int, metavar="N")
    g.add_argument("--max-fragmentations", type=int, metavar="N")
    g.add_argument(
        "--max-swap-suspects", type=int, metavar="N", help="ground-truth-free: possible ID swaps"
    )
    g.add_argument(
        "--max-id-churn",
        type=int,
        metavar="N",
        help="ground-truth-free: IDs handed out beyond the number present at once "
        "(0 in a scene where everyone stays in view)",
    )


# ------------------------------------------------------------------------------- evaluate


def _fps_from(times: list[float], given: float | None) -> float:
    if given:
        return float(given)
    d = np.diff(times)
    d = d[d > 0]
    return float(1.0 / np.median(d)) if len(d) else 30.0


def _merge(tables: list[list[dict[int, np.ndarray]]]) -> list[dict[int, np.ndarray]]:
    n = max(len(t) for t in tables)
    out: list[dict[int, np.ndarray]] = [{} for _ in range(n)]
    for t in tables:
        for f, row in enumerate(t):
            out[f].update(row)
    return out


def _cmd_evaluate(args: argparse.Namespace) -> int:
    path = Path(args.log)
    reports: list[dict[str, Any]] = []
    diagnoses: dict[str, Any] = {}
    texts: list[str] = []
    gt_classes: dict[str, list[dict[int, np.ndarray]]] = {}
    gt_boxes = None
    try:
        # ---- what the tracker produced
        hyp: dict[str, list[dict[int, np.ndarray]]]
        speeds: list[dict[int, float]] | None = None
        predicted = None
        kind = "positions"
        if path.suffix.lower() == ".txt":
            hyp, kind = {"people": read_mot_txt(path, num_frames=args.frames)}, "boxes"
            fps = args.fps or 30.0
        else:
            from ..export import TrackingLog

            mode = TrackingLog(path).mode
            if mode == "3d":
                tables, sp, times = tables_from_log(path)
                hyp, speeds = (
                    {"people": tables["players"], "equipment": tables["equipment"]},
                    sp["players"],
                )
                predicted = predicted_from_log(path)
                fps = _fps_from(times, args.fps)
            else:
                boxes, times, cam = boxes_from_log(path, args.camera)
                hyp, kind, fps = {"people": boxes}, "boxes", _fps_from(times, args.fps)
                texts.append(f"2D log, camera {cam}: identities are that camera's own tracker IDs")
        # ---- ground truth
        if args.gt:
            if str(args.gt).lower().endswith(".txt"):
                n = len(hyp["people"])
                gt_boxes = read_mot_txt(args.gt, num_frames=max(n, args.frames or 0))
            else:
                gt_classes, gt_fps, _ = load_ground_truth(args.gt)
                fps = args.fps or gt_fps
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:  # a log that is not ours
        if exc.__class__.__name__ == "LogFormatError":
            print(f"error: {exc}", file=sys.stderr)
            return 2
        raise

    # ---- score
    if args.gt and kind == "boxes":
        if gt_boxes is None:
            print("error: a 2D / MOT result needs a MOTChallenge --gt .txt", file=sys.stderr)
            return 2
        n = min(len(gt_boxes), len(hyp["people"]))
        res = evaluate_tracks(
            gt_boxes[:n], hyp["people"][:n], threshold=1.0 - args.iou, fps=fps,
            distance=iou_distance, contact_dist=0.8,
        )  # fmt: skip
        reports.append(class_report("people", res, None, unit="IoU"))
    elif args.gt:
        if gt_boxes is not None:
            print(
                "error: a 3D log needs a ground_truth.json in metres, not a MOT .txt",
                file=sys.stderr,
            )
            return 2
        people_gt = [c for n, c in gt_classes.items() if n in PEOPLE_CLASSES]
        equip_gt = [c for n, c in gt_classes.items() if n in EQUIPMENT_CLASSES]
        n = min(len(hyp["people"]), *(len(t) for t in people_gt)) if people_gt else 0
        if people_gt:
            gt = _merge(people_gt)[:n]
            res = evaluate_tracks(gt, hyp["people"][:n], threshold=args.threshold, fps=fps)
            jit = jitter_stats(res, fps=fps, max_speed=12.0, speed_hyp=(speeds or [])[:n] or None)
            reports.append(class_report("people", res, jit))
        if equip_gt and hyp.get("equipment"):
            m = min(len(hyp["equipment"]), *(len(t) for t in equip_gt))
            gt = _merge(equip_gt)[:m]
            res = evaluate_tracks(
                gt, hyp["equipment"][:m], threshold=args.equipment_threshold, fps=fps
            )
            reports.append(
                class_report("equipment", res, jitter_stats(res, fps=fps, max_speed=45.0))
            )
        if not reports:
            print("error: the ground truth has no people or equipment class", file=sys.stderr)
            return 2
    for r in reports:
        texts.append(format_class(r, per_identity=not args.brief))

    # ---- without ground truth: what looks suspicious?
    if not args.gt:
        if kind == "boxes":
            d = diagnose(
                hyp["people"],
                fps=fps,
                ndim=2,
                unit="px",
                max_speed=None,
                contact_dist=30.0,
                link_dist=60.0,
                jitter_window_s=0.5,
            )
            # image coordinates of a camera that may be panning: swaps / fragments are meaningful,
            # speeds and jitter in pixels are not
            diagnoses["people"] = d
            texts.append(format_diagnosis(d, title="people (image space)"))
        else:
            d = diagnose(hyp["people"], fps=fps, ndim=2, predicted=predicted)
            diagnoses["people"] = d
            texts.append(format_diagnosis(d, title="people"))
            if any(hyp.get("equipment", [])):
                e = diagnose(
                    hyp["equipment"],
                    fps=fps,
                    ndim=3,
                    max_speed=45.0,
                    contact_dist=1.0,
                    link_dist=3.0,
                )
                diagnoses["equipment"] = e
                texts.append(format_diagnosis(e, title="equipment"))
    print("\n\n".join(texts))

    if args.json:
        payload = {r["class"]: r for r in reports} | {
            f"{k}_diagnosis": v.to_dict() for k, v in diagnoses.items()
        }
        save_json(args.json, payload)
        print(f"\nwrote {args.json}")
    if args.markdown and reports:
        Path(args.markdown).write_text(
            to_markdown(f"Evaluation of {path.name}", reports), encoding="utf-8"
        )
        print(f"wrote {args.markdown}")
    return _check_gates(args, reports[0] if reports else None, diagnoses.get("people"))


def _check_gates(args: argparse.Namespace, people: dict[str, Any] | None, diag: Any) -> int:
    failures: list[str] = []
    if people is not None:
        for flag, key, op in (
            (args.min_idf1, "IDF1", ">="),
            (args.min_mota, "MOTA", ">="),
            (args.max_id_switches, "id_switches", "<="),
            (args.max_fragmentations, "fragmentations", "<="),
        ):
            if flag is None:
                continue
            value = people[key]
            if (op == ">=" and value < flag) or (op == "<=" and value > flag):
                failures.append(f"{key} {value:.4g} (required {op} {flag})")
    if diag is not None:
        for flag, key, label in (
            (args.max_swap_suspects, "possible_id_swaps", "possible ID swaps"),
            (args.max_id_churn, "identity_churn", "identity churn"),
        ):
            if flag is not None and diag.summary[key] > flag:
                failures.append(f"{label} {diag.summary[key]} (allowed {flag})")
    if failures:
        print("\nFAIL: " + "; ".join(failures), file=sys.stderr)
        return 1
    if any(
        v is not None
        for v in (
            args.min_idf1,
            args.min_mota,
            args.max_id_switches,
            args.max_fragmentations,
            args.max_swap_suspects,
        )
    ):
        print("\nPASS: every requirement is met")
    return 0


# ------------------------------------------------------------------------------- benchmark


def _cmd_benchmark(args: argparse.Namespace) -> int:
    from ..calibration import CameraModel  # noqa: F401  (documents what the log stores)
    from ..config import ConfigError, load_config, validate_config
    from ..export import JsonlExporter, build_metadata
    from ..football import FootballScene
    from .benchmark import MosaicVideoOverlay, run_football, score_football

    try:
        cfg = load_config(args.config)
        cfg.fusion.mode = args.fusion
        cfg.fusion.team_clusters = args.teams
        validate_config(cfg)
    except (ConfigError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if args.duration < 2.2:
        print("error: --duration must be at least 2.2 seconds", file=sys.stderr)
        return 2
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    scene = FootballScene(
        seed=args.seed,
        fps=args.fps,
        duration_s=args.duration,
        n_cameras=args.cameras,
        difficulty=args.difficulty,
    )
    ids = list(scene.cameras)
    print(
        f"simulated NFL-style play: {scene.n_frames} frames at {scene.fps:g} fps, {len(ids)} cameras, "
        f"{len(scene.actor_ids)} people + 2 balls, difficulty {args.difficulty}, tracker {args.fusion}"
    )
    log = JsonlExporter(
        out / "tracking.jsonl",
        build_metadata(cfg, ids, scene.fps),
        mode="3d",
        cameras={
            c: {"device": "simulated", "calibration": scene.cameras[c].to_dict()} for c in ids
        },
    )
    overlay = (
        MosaicVideoOverlay(
            out / "football_mosaic.mp4",
            scene.cameras,
            fps=scene.fps,
            camera_path=out / "football_ids.mp4",
            camera_id=args.video_camera,
        )
        if args.video
        else None
    )
    run = run_football(scene, cfg, render=args.video, overlay=overlay, extra_exporters=[log])
    report = score_football(run)

    gt = scene.ground_truth()
    save_ground_truth(
        out / "ground_truth.json", gt, fps=scene.fps,
        meta={"seed": args.seed, "difficulty": args.difficulty, "cameras": len(ids)},
    )  # fmt: skip
    save_json(out / "report.json", report)
    (out / "report.md").write_text(
        to_markdown(
            "Simulated NFL-style play",
            [report["people"], report["ball"]],
            {
                "difficulty": args.difficulty,
                "seed": args.seed,
                "cameras": len(ids),
                "tracker": args.fusion,
                "speed": f"{report['summary']['fps']} fps",
            },
        ),
        encoding="utf-8",
    )
    print()
    print(format_class(report["people"], per_identity=not args.brief))
    print()
    print(format_class(report["ball"], per_identity=not args.brief))
    s = report["summary"]
    print(
        f"\nprocessed {s['frames']} frames in {s['wall_s']} s ({s['fps']} fps); the simulated cameras' own trackers swapped or reset IDs {s['local_tracker_id_swaps_or_resets']} times"
    )
    print(
        f"wrote {out}/ report.json report.md ground_truth.json tracking.jsonl"
        + (" football_ids.mp4 football_mosaic.mp4" if args.video else "")
    )
    print(
        f"re-score the log any time:  sportstrack evaluate {out}/tracking.jsonl --gt {out}/ground_truth.json"
    )
    return _check_gates(args, report["people"], None)
