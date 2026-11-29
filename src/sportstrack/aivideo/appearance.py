"""Jersey colours and teams from the footage.

Two-dimensional tracking says where people are, not who they play for - yet a replay in which "the team in white"
and "the team in green" are one rainbow of arbitrary colours is no replay.  This reads the torso of every tracked
person from the video (the polygon between the shoulders and the hips, shrunk to stay inside the shirt), takes
the median colour per person, and groups the people into teams by colour (k-means in Lab space, so lightness
counts).  The result gives the previs its jerseys and the prompt its colour words.
"""

from __future__ import annotations

import colorsys

import cv2
import numpy as np

from ..skeleton import KP
from .scene import ReplayScene
from .videoio import SourceVideo, read_frames

RGB = tuple[int, int, int]
TORSO = [KP["left_shoulder"], KP["right_shoulder"], KP["right_hip"], KP["left_hip"]]


def torso_pixels(img: np.ndarray, kp: np.ndarray, shrink: float = 0.55) -> np.ndarray | None:
    """BGR pixels inside the torso quadrilateral (shrunk by ``shrink`` toward its centre); ``None`` if too small."""
    quad = kp[TORSO]
    if not np.isfinite(quad).all():
        return None
    c = quad.mean(axis=0)
    quad = c + (quad - c) * shrink
    h, w = img.shape[:2]
    x0, y0 = np.floor(quad.min(axis=0)).astype(int)
    x1, y1 = np.ceil(quad.max(axis=0)).astype(int)
    x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, w), min(y1, h)
    if x1 - x0 < 3 or y1 - y0 < 3:
        return None
    mask = np.zeros((y1 - y0, x1 - x0), np.uint8)
    cv2.fillConvexPoly(mask, (quad - [x0, y0]).astype(np.int32), 255)
    pix = img[y0:y1, x0:x1][mask > 0]
    return pix if len(pix) >= 12 else None


def _median_rgb(pix_bgr: np.ndarray) -> RGB:
    lab = cv2.cvtColor(pix_bgr.reshape(1, -1, 3).astype(np.uint8), cv2.COLOR_BGR2LAB).reshape(-1, 3)
    med = np.median(lab, axis=0).astype(np.uint8).reshape(1, 1, 3)
    b, g, r = cv2.cvtColor(med, cv2.COLOR_LAB2BGR).reshape(3)
    return int(r), int(g), int(b)


def sample_jerseys(
    scene: ReplayScene,
    video: SourceVideo,
    per_track: int = 6,
    min_height_px: float = 40.0,
    min_conf: float = 0.5,
) -> dict[int, RGB]:
    """``{person id: RGB}`` - the median torso colour over up to ``per_track`` frames in which the person is
    tall enough and their shoulders and hips are sure."""
    plan: dict[int, list[int]] = {}
    for p in scene.people:
        ok = (p.conf[:, TORSO] >= min_conf).all(axis=1) & np.isfinite(p.xy[:, TORSO, 0]).all(axis=1)
        ok &= np.nan_to_num(p.height_px(), nan=0.0) >= min_height_px
        rows = np.flatnonzero(ok)
        if len(rows):
            pick = rows[
                np.unique(
                    np.linspace(0, len(rows) - 1, min(per_track, len(rows))).round().astype(int)
                )
            ]
            plan[p.id] = [int(r) for r in pick]
    needed = {video.index_at(float(scene.times[r])) for rows in plan.values() for r in rows}
    frames = read_frames(video.path, needed)
    by_id = {p.id: p for p in scene.people}
    out: dict[int, RGB] = {}
    for pid, rows in plan.items():
        cols = []
        for r in rows:
            img = frames.get(video.index_at(float(scene.times[r])))
            if img is None:
                continue
            # the tracking's picture may differ in size from the file's: scale the joints to the file
            sx, sy = img.shape[1] / scene.size[0], img.shape[0] / scene.size[1]
            pix = torso_pixels(img, by_id[pid].xy[r] * np.array([sx, sy]))
            if pix is not None:
                cols.append(_median_rgb(pix))
        if cols:
            out[pid] = tuple(int(v) for v in np.median(np.array(cols), axis=0))  # type: ignore[assignment]
    return out


def cluster_teams(
    colours: dict[int, RGB], k: int = 2, iters: int = 30
) -> tuple[dict[int, int], list[RGB]]:
    """Group the people into ``k`` teams by jersey colour (k-means in Lab, farthest-first start).  Team 0 is
    the largest.  Returns ``({id: team}, [team colour])``."""
    ids = list(colours)
    if not ids:
        return {}, []
    k = max(1, min(k, len(ids)))
    rgb = np.array([colours[i] for i in ids], np.uint8).reshape(-1, 1, 3)
    lab = cv2.cvtColor(rgb[:, :, ::-1].copy(), cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float32)
    centres = [lab[int(np.argmax(np.linalg.norm(lab - np.median(lab, axis=0), axis=1)))]]
    while len(centres) < k:
        d = np.min([np.linalg.norm(lab - c, axis=1) for c in centres], axis=0)
        centres.append(lab[int(np.argmax(d))])
    c = np.array(centres)
    for _ in range(iters):
        lab_d = np.linalg.norm(lab[:, None, :] - c[None, :, :], axis=2)
        assign = lab_d.argmin(axis=1)
        new = np.array(
            [lab[assign == j].mean(axis=0) if (assign == j).any() else c[j] for j in range(k)]
        )
        if np.allclose(new, c, atol=0.01):
            break
        c = new
    assign = np.linalg.norm(lab[:, None, :] - c[None, :, :], axis=2).argmin(axis=1)
    order = np.argsort(-np.bincount(assign, minlength=k))  # biggest team first
    rank = {int(old): new for new, old in enumerate(order)}
    team_of = {pid: rank[int(a)] for pid, a in zip(ids, assign, strict=True)}
    centres_rgb = []
    for old in order:
        members = [colours[ids[i]] for i in np.flatnonzero(assign == old)]
        centres_rgb.append(
            tuple(int(v) for v in np.median(np.array(members), axis=0))
            if members
            else (128, 128, 128)
        )
    return team_of, centres_rgb  # type: ignore[return-value]


def colour_name(rgb: RGB) -> str:
    """A word for a colour, good enough for a prompt: ``white``, ``navy blue``, ``green`` ..."""
    h, s, v = colorsys.rgb_to_hsv(rgb[0] / 255.0, rgb[1] / 255.0, rgb[2] / 255.0)
    hue = h * 360.0
    if v < 0.2:
        return "black"
    if s < 0.2 and v > 0.68:
        return "white"
    if s < 0.12:
        return "light gray" if v > 0.5 else ("gray" if v > 0.32 else "dark gray")
    if v < 0.45 and 195 <= hue < 265 and s >= 0.12:
        return "navy blue"
    if v < 0.34 and s < 0.35:
        return "dark gray"
    if hue < 14 or hue >= 346:
        name = "red"
    elif hue < 40:
        name = "orange"
    elif hue < 70:
        name = "yellow"
    elif hue < 165:
        name = "green"
    elif hue < 200:
        name = "teal"
    elif hue < 255:
        name = "blue"
    elif hue < 300:
        name = "purple"
    else:
        name = "pink"
    if v < 0.5 and name in ("blue", "green", "red"):
        return {"blue": "navy blue", "green": "dark green", "red": "maroon"}[name]
    return name


def apply_appearance(scene: ReplayScene, video: SourceVideo, teams: int = 2) -> dict:
    """Sample the jerseys, group them into teams and write ``colour`` and ``team`` into the scene's people
    (the team colour for everyone on the team).  Returns what was found, for the manifest."""
    jerseys = sample_jerseys(scene, video)
    team_of, centres = cluster_teams(jerseys, teams)
    for p in scene.people:
        if p.id in team_of:
            p.team = team_of[p.id]
            p.colour = centres[p.team]
        else:
            p.team = None
            p.colour = (128, 128, 128)
    info = {
        "sampled_tracks": len(jerseys),
        "teams": [
            {
                "team": t,
                "rgb": list(centres[t]),
                "name": colour_name(centres[t]),
                "tracks": sum(1 for v in team_of.values() if v == t),
            }
            for t in range(len(centres))
        ],
    }
    scene.source["appearance"] = info
    return info


__all__ = ["apply_appearance", "cluster_teams", "colour_name", "sample_jerseys", "torso_pixels"]
