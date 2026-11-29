"""Did the generated video follow the tracking?

A video model treats a control video as a strong hint.  Whether it was *followed* - are the players where the
tracking says, is anybody there who should not be, are the limbs where the skeleton put them - is measurable: run
the same kind of pose detector the tracking was made with on the generated video and compare what it finds with
the clip's ``skeletons.json``.  Per frame the people are matched (Hungarian, by mean joint distance relative to
body height) and counted:

* **recall**     the share of tracked people that the video has at (about) the right place;
* **precision**  the share of people in the video that the tracking knows (the rest are invented);
* **pck**        of the joints of matched people, the share within 10 % (and 20 %) of the body height.

``score`` combines them (F1 of recall and precision, scaled by the joint accuracy: 0.2 + 0.4 * pck10 + 0.4 * pck20).  Use it to choose between
seeds - generate a clip several times and keep the one that follows the data best - not as an absolute grade.
The detector is injectable; the default is YOLOv8-Pose through the project's own model loader.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

MATCH_MAX = (
    0.6  # a pair further apart than this (mean joint distance / body height) is not the same person
)


@dataclass
class Detection:
    kp: np.ndarray  # (17, 3): x, y, confidence, in the pixels of the frame that was analysed
    bbox: np.ndarray  # (4,)
    score: float = 1.0


Detector = Callable[[np.ndarray], list[Detection]]


class VerifyError(RuntimeError):
    """The comparison cannot be made (the message says why)."""


def yolo_detector(
    weights: str | None = None,
    imgsz: int | None = None,
    conf: float = 0.25,
    device: str | None = None,
) -> Detector:
    """People and their 17 joints with YOLOv8-Pose (needs the ``models`` extra)."""
    try:
        from ultralytics import YOLO
    except ImportError as exc:  # pragma: no cover - environment
        raise VerifyError(
            "verifying needs the detection stack: pip install 'sportstrack[models]'"
        ) from exc
    from ..backend.weights import resolve_weights
    from ..config import PoseConfig
    from ..detection.device import resolve_device

    cfg = PoseConfig()
    model = YOLO(resolve_weights(weights or cfg.weights))
    dev = resolve_device(device or cfg.device)
    size = imgsz or cfg.imgsz

    def detect(img: np.ndarray) -> list[Detection]:
        res = model.predict(img, imgsz=size, conf=conf, device=dev, verbose=False)[0]
        if res.keypoints is None or res.boxes is None or len(res.boxes) == 0:
            return []
        kps = res.keypoints.data.cpu().numpy()
        boxes = res.boxes.xyxy.cpu().numpy()
        scores = res.boxes.conf.cpu().numpy()
        return [Detection(kps[i], boxes[i], float(scores[i])) for i in range(len(boxes))]

    return detect


def _control_people(
    frame: dict[str, Any], min_px: float
) -> list[tuple[np.ndarray, np.ndarray, float]]:
    """(kp (17, 2) with NaN, conf (17,), height) for the tracked people of one frame who are big enough."""
    out = []
    for p in frame["people"]:
        kp = np.full((17, 2), np.nan)
        conf = np.zeros(17)
        for j, v in enumerate(p["kp"]):
            if v is not None:
                kp[j] = v[:2]
                conf[j] = v[2] or 0.0
        box = np.array([np.nan if v is None else v for v in p["bbox"]], float)
        h = float(box[3] - box[1]) if np.isfinite(box).all() else float("nan")
        if not np.isfinite(h):
            ys = kp[:, 1][np.isfinite(kp[:, 1])]
            h = float(ys.max() - ys.min()) if len(ys) > 1 else float("nan")
        if np.isfinite(h) and h >= min_px:
            out.append((kp, conf, h))
    return out


def match_frame(
    control: list[tuple[np.ndarray, np.ndarray, float]],
    found: list[Detection],
    min_conf: float = 0.3,
) -> dict[str, Any]:
    """Match the tracked people to the detected ones; counts and joint accuracy for one frame."""
    n_c, n_d = len(control), len(found)
    if n_c == 0 or n_d == 0:
        return {
            "control": n_c,
            "detected": n_d,
            "matched": 0,
            "joints": 0,
            "within10": 0,
            "within20": 0,
        }
    cost = np.full((n_c, n_d), 1e6)
    for i, (ckp, cconf, ch) in enumerate(control):
        cvalid = np.isfinite(ckp[:, 0]) & (cconf >= min_conf)
        for j, d in enumerate(found):
            dvalid = d.kp[:, 2] >= min_conf
            both = cvalid & dvalid
            if both.sum() >= 4:
                dist = np.linalg.norm(ckp[both] - d.kp[both, :2], axis=1)
                c = float(dist.mean() / ch)
            else:  # too few joints in common: compare the centres
                cc = np.nanmean(ckp[cvalid], axis=0) if cvalid.any() else None
                dc = np.array([(d.bbox[0] + d.bbox[2]) / 2.0, (d.bbox[1] + d.bbox[3]) / 2.0])
                c = float(np.linalg.norm(cc - dc) / ch) + 0.4 if cc is not None else 1e6
            cost[i, j] = c
    rows, cols = linear_sum_assignment(cost)
    matched = joints = w10 = w20 = 0
    for i, j in zip(rows, cols, strict=True):
        if cost[i, j] > MATCH_MAX:
            continue
        matched += 1
        ckp, cconf, ch = control[i]
        both = np.isfinite(ckp[:, 0]) & (cconf >= min_conf) & (found[j].kp[:, 2] >= min_conf)
        dist = np.linalg.norm(ckp[both] - found[j].kp[both, :2], axis=1) / ch
        joints += int(both.sum())
        w10 += int((dist <= 0.1).sum())
        w20 += int((dist <= 0.2).sum())
    return {
        "control": n_c,
        "detected": n_d,
        "matched": matched,
        "joints": joints,
        "within10": w10,
        "within20": w20,
    }


def summarize(frames: list[dict[str, Any]]) -> dict[str, Any]:
    c = sum(f["control"] for f in frames)
    d = sum(f["detected"] for f in frames)
    m = sum(f["matched"] for f in frames)
    j = sum(f["joints"] for f in frames)
    recall = m / c if c else None
    precision = m / d if d else None
    pck10 = sum(f["within10"] for f in frames) / j if j else None
    pck20 = sum(f["within20"] for f in frames) / j if j else None
    score = 0.0
    if recall is not None and precision is not None and (recall + precision) > 0:
        f1 = 2 * recall * precision / (recall + precision)
        score = f1 * (0.2 + 0.4 * (pck10 or 0.0) + 0.4 * (pck20 or 0.0))
    return {
        "frames": len(frames),
        "tracked_people": c,
        "detected_people": d,
        "matched": m,
        "recall": None if recall is None else round(recall, 4),
        "precision": None if precision is None else round(precision, 4),
        "pck_0.1": None if pck10 is None else round(pck10, 4),
        "pck_0.2": None if pck20 is None else round(pck20, 4),
        "score": round(score, 4),
    }


def verify_clip(
    clip_dir: str | Path,
    generated: str | Path,
    *,
    detect: Detector | None = None,
    min_px: float = 24.0,
    stride: int = 1,
    progress: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Compare a generated video with a clip folder of a pack (its ``skeletons.json``)."""
    clip_dir = Path(clip_dir)
    sk_path = clip_dir / "skeletons.json"
    if not sk_path.is_file():
        raise VerifyError(
            f"{clip_dir} has no skeletons.json: make the pack again with this version of sportstrack"
        )
    sk = json.loads(sk_path.read_text(encoding="utf-8"))
    cw, ch = sk["size"]
    cap = cv2.VideoCapture(str(generated))
    if not cap.isOpened():
        raise VerifyError(f"cannot open {generated}")
    gw, gh = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    n_gen = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    detect = detect or yolo_detector()
    sx, sy = cw / gw, ch / gh
    results = []
    note = []
    if abs((gw / gh) / (cw / ch) - 1.0) > 0.05:
        note.append(
            f"the video is {gw}x{gh}, the clip {cw}x{ch}: the shapes differ, positions are scaled"
        )
    if n_gen != len(sk["frames"]):
        note.append(
            f"the video has {n_gen} frames, the clip {len(sk['frames'])}: the common ones are compared"
        )
    try:
        for k, frame in enumerate(sk["frames"]):
            ok, img = cap.read()
            if not ok:
                break
            if k % max(1, stride):
                continue
            found = detect(img)
            scaled = [
                Detection(
                    np.column_stack([d.kp[:, 0] * sx, d.kp[:, 1] * sy, d.kp[:, 2]]),
                    d.bbox * np.array([sx, sy, sx, sy]),
                    d.score,
                )
                for d in found
            ]
            results.append(
                {
                    "frame": k,
                    **match_frame(
                        _control_people(frame, min_px),
                        [d for d in scaled if (d.bbox[3] - d.bbox[1]) >= min_px],
                    ),
                }
            )
            if progress and k % 20 == 0:
                progress(f"frame {k}/{len(sk['frames'])}")
    finally:
        cap.release()
    if not results:
        raise VerifyError("no frame could be compared")
    out = {
        "clip": str(clip_dir),
        "generated": str(generated),
        "notes": note,
        **summarize(results),
        "per_frame": results,
    }
    return out


__all__ = ["Detection", "VerifyError", "match_frame", "summarize", "verify_clip", "yolo_detector"]
