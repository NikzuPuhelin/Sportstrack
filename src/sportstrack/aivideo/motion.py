"""How the players move, read from the tracking: one clip's YOLO pose tracks turned into movement parameters.

A pack's ``skeletons.json`` holds, frame by frame, every tracked person's 17 joints and box in the clip's own pixels -
the YOLO pose detections after tracking, cleaning and the camera view.  :func:`analyze` turns them into parameters a
video model can use:

* per player: how much of the clip they are in, how complete their skeleton is, their speed in body heights per
  second (the same number for a player far away and close up), whether they speed up or slow down, the gait that
  speed means, and the direction they go;
* the ball: how much of the clip it is seen in, how fast and where it goes;
* the clip: how complete the skeletons are overall (``coverage``).

:func:`describe` writes the movement as sentences in the order it happens, for a prompt (LTX-2.5 follows long,
literal, chronological prompts best); :func:`camera_sentence` says what the virtual camera does; and
:func:`reference_strength` turns how well the clip was tracked into how strongly a pose-controlled model should
follow the skeletons.  A pack keeps the parameters and sentences of each clip in ``motion.json``
(:func:`motion_record`); the runner hands them to every generator as ``{movement}`` and ``{strength}``
(:func:`movement_sentences`).  Pure functions on plain data: no model, no video.

Directions are as the picture shows them: "towards the camera" is down the picture, which is right for the elevated
cameras sports are filmed with and for the views this package renders.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .captions import gait_word

HIPS = (11, 12)  # COCO left and right hip
JOINTS = 17
MIN_SEEN_S = 0.3  # a player tracked for less than this is not described
STEP_S = 0.125  # speed is measured over steps of about this long (from one frame to the next it is mostly jitter)
TREND_RATIO = (
    1.4  # the last third's speed over the first's (or the reverse) for "speeds up" / "slows down"
)
TREND_MIN = 0.5  # ... and at least this much difference, in body heights per second
HEADING_MIN = 0.3  # net travel, in body heights, before a direction is named
BALL_HEADING_MIN = (
    0.15  # the ball's net travel, in picture widths or heights, before a direction is named
)

# the gait words of `captions.gait_word` as verbs: (one player, several players)
_VERBS = {
    "standing almost still": ("stands almost still", "stand almost still"),
    "walking": ("walks", "walk"),
    "jogging": ("jogs", "jog"),
    "running": ("runs", "run"),
    "sprinting": ("sprints", "sprint"),
}
_NUMBERS = (
    "no",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
    "eleven",
    "twelve",
)


@dataclass(frozen=True)
class PlayerMotion:
    id: int
    team: int | None
    seen: float  # share of the clip's frames the player is tracked in
    joints: float  # share of the 17 joints known, over the frames the player is tracked in
    height_px: float  # median box height
    speed: float  # median speed, body heights per second
    peak_speed: float  # 90th percentile of the speed
    dx: float  # net travel over the clip, body heights (x to the right of the picture, y down it)
    dy: float
    trend: str  # "speeds up", "slows down" or "steady"
    gait: str  # what the speed means: `captions.gait_word`
    heading: str | None  # "from left to right", ...; None: no clear direction


@dataclass(frozen=True)
class BallMotion:
    seen: float  # share of the clip's frames the ball is known in
    speed: float  # median speed, picture heights per second
    heading: str | None


@dataclass(frozen=True)
class ClipMotion:
    fps: float
    frames: int
    players: tuple[PlayerMotion, ...]  # the most seen first
    ball: BallMotion | None
    coverage: float  # share of the joints known, over every tracked person in every frame

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# ----------------------------------------------------------------------------- analysis


def load_skeletons(path: str | Path) -> dict[str, Any]:
    """A pack clip's ``skeletons.json`` (``{}`` if it is missing or unreadable: the movement is then unknown)."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) and data.get("format") == "sportstrack-skeletons" else {}


def analyze(skeletons: Mapping[str, Any], *, max_players: int = 8) -> ClipMotion:
    """The movement parameters of one clip, from its ``skeletons.json`` (see the module's docstring)."""
    fps = float(skeletons.get("fps") or 0.0) or 24.0
    frames: Sequence[Mapping[str, Any]] = skeletons.get("frames") or []
    n = len(frames)
    width, height = [*(skeletons.get("size") or []), 0, 0][:2]
    tracks: dict[
        int, list[tuple[int, float, float, float, int]]
    ] = {}  # id -> (frame, x, y, box height, joints)
    teams: dict[int, int | None] = {}
    known_joints = all_joints = 0
    ball: list[tuple[int, float, float]] = []
    for k, fr in enumerate(frames):
        for person in fr.get("people") or []:
            kp = person.get("kp") or []
            known = sum(1 for j in kp if j is not None)
            known_joints += known
            all_joints += JOINTS
            box = list(person.get("bbox") or [])
            if len(box) < 4 or any(v is None for v in box[:4]) or box[3] <= box[1]:
                continue
            x, y = _root(kp, box)
            tracks.setdefault(int(person["id"]), []).append(
                (k, x, y, float(box[3] - box[1]), known)
            )
            teams[int(person["id"])] = person.get("team")
        b = fr.get("ball") or {}
        xy = b.get("xy") or [None, None]
        if xy[0] is not None and xy[1] is not None:
            ball.append((k, float(xy[0]), float(xy[1])))
    players = [
        m
        for m in (_player(pid, obs, teams.get(pid), fps, n) for pid, obs in tracks.items())
        if m is not None
    ]
    players.sort(key=lambda m: (-m.seen, -m.height_px))
    return ClipMotion(
        fps=fps,
        frames=n,
        players=tuple(players[:max_players]),
        ball=_ball(ball, fps, n, float(width), float(height)),
        coverage=round(known_joints / all_joints, 3) if all_joints else 0.0,
    )


def _root(kp: Sequence[Any], box: Sequence[float]) -> tuple[float, float]:
    """The hips' centre, or the box's centre when no hip is known."""
    hips = [kp[j] for j in HIPS if j < len(kp) and kp[j] is not None]
    if hips:
        return float(np.mean([h[0] for h in hips])), float(np.mean([h[1] for h in hips]))
    return (box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0


def _velocity(frames: np.ndarray, xy: np.ndarray, fps: float, unit: float) -> np.ndarray:
    """Speeds over steps of about ``STEP_S`` (positions in between are interpolated across short gaps), in units of
    ``unit`` pixels per second."""
    step = max(1, round(STEP_S * fps))
    grid = np.arange(frames[0], frames[-1] + 1, step, dtype=float)
    if len(grid) < 3:
        grid = np.linspace(frames[0], frames[-1], 3)
    gx = np.interp(grid, frames, xy[:, 0])
    gy = np.interp(grid, frames, xy[:, 1])
    return np.hypot(np.diff(gx), np.diff(gy)) / unit / (np.diff(grid) / fps)


def _player(
    pid: int, obs: list[tuple[int, float, float, float, int]], team: int | None, fps: float, n: int
) -> PlayerMotion | None:
    if n == 0 or len(obs) < 3:
        return None
    frames = np.array([o[0] for o in obs], dtype=float)
    if (frames[-1] - frames[0]) / fps < MIN_SEEN_S:
        return None
    xy = np.array([[o[1], o[2]] for o in obs])
    body = float(np.median([o[3] for o in obs]))
    v = _velocity(frames, xy, fps, body)
    first, last = (
        float(np.median(part)) for part in (v[: max(1, len(v) // 3)], v[-max(1, len(v) // 3) :])
    )
    trend = "steady"
    if last > first * TREND_RATIO and last - first > TREND_MIN:
        trend = "speeds up"
    elif first > last * TREND_RATIO and first - last > TREND_MIN:
        trend = "slows down"
    dx, dy = (float(xy[-1, i] - xy[0, i]) / body for i in (0, 1))
    speed = float(np.median(v))
    return PlayerMotion(
        id=pid,
        team=team,
        seen=round(len(obs) / n, 3),
        joints=round(float(np.mean([o[4] for o in obs])) / JOINTS, 3),
        height_px=round(body, 1),
        speed=round(speed, 2),
        peak_speed=round(float(np.percentile(v, 90)), 2),
        dx=round(dx, 2),
        dy=round(dy, 2),
        trend=trend,
        gait=gait_word(speed),
        heading=_heading(dx, dy, HEADING_MIN),
    )


def _heading(dx: float, dy: float, minimum: float) -> str | None:
    if abs(dx) >= minimum and abs(dx) >= abs(dy):
        return "from left to right" if dx > 0 else "from right to left"
    if abs(dy) >= minimum:
        return "towards the camera" if dy > 0 else "away from the camera"
    return None


def _ball(
    pts: list[tuple[int, float, float]], fps: float, n: int, width: float, height: float
) -> BallMotion | None:
    if n == 0 or not pts:
        return None
    seen = round(len(pts) / n, 3)
    if len(pts) < 3 or width <= 0 or height <= 0:
        return BallMotion(seen, 0.0, None)
    frames = np.array([p[0] for p in pts], dtype=float)
    xy = np.array([[p[1], p[2]] for p in pts])
    speed = float(np.median(_velocity(frames, xy, fps, height)))
    net = (float(xy[-1, 0] - xy[0, 0]) / width, float(xy[-1, 1] - xy[0, 1]) / height)
    return BallMotion(seen, round(speed, 2), _heading(*net, BALL_HEADING_MIN))


# ----------------------------------------------------------------------------- words


def _count(n: int) -> str:
    return _NUMBERS[n] if n < len(_NUMBERS) else str(n)


def _who(colour: str | None, *, one: bool) -> str:
    if not colour:
        return "player" if one else "players"
    return (
        f"player in {_article(colour)} {colour} jersey" if one else f"players in {colour} jerseys"
    )


def _article(word: str) -> str:
    return "an" if word[:1].lower() in "aeiou" else "a"


# gaits that read as the same kind of movement when players are grouped
_GAIT_CLASS = {"standing almost still": 0, "walking": 1, "jogging": 2, "running": 3, "sprinting": 3}


def _one(p: PlayerMotion, colour: str | None, *, among_others: bool, peak: bool) -> str:
    """One player's movement: their usual gait, or their fastest (``peak``) when they are the one who stands out."""
    gait = gait_word(p.peak_speed) if peak else p.gait
    sentence = f"{'One' if among_others else 'A'} {_who(colour, one=True)} {_VERBS[gait][0]}"
    if p.heading and gait != "standing almost still":
        sentence += f" {p.heading}"
    if p.trend == "speeds up":
        sentence += ", speeding up towards the end"
    elif p.trend == "slows down":
        sentence += ", slowing down towards the end"
    return sentence + "."


def describe(
    motion: ClipMotion, team_names: Mapping[int, str] | None = None, *, max_groups: int = 2
) -> list[str]:
    """The movement as sentences, the most important first: the players who move alike (the same jerseys, direction
    and kind of gait) together and the others one by one, the biggest groups first; the fastest player when they
    stand out; and the ball.

    ``team_names`` maps a team to the colour its jerseys are described with (``caption.json``'s ``teams``); players
    whose colour is not known are just players."""
    names = dict(team_names or {})
    colour = lambda p: names.get(p.team) if p.team is not None else None  # noqa: E731
    tracked = [p for p in motion.players if p.seen >= 0.5]
    groups: dict[tuple[str | None, str | None, int], list[PlayerMotion]] = {}
    for p in tracked:
        heading = p.heading if p.gait != "standing almost still" else None
        groups.setdefault((colour(p), heading, _GAIT_CLASS[p.gait]), []).append(p)
    ranked = sorted(groups.items(), key=lambda kv: (-len(kv[1]), -max(p.speed for p in kv[1])))
    fastest = max(tracked, key=lambda p: p.peak_speed, default=None)
    standout = (
        fastest if fastest is not None and _GAIT_CLASS[gait_word(fastest.peak_speed)] == 3 else None
    )
    out: list[str] = []
    in_group: set[int] = set()
    alone: set[int] = set()
    for (name, heading, _), group in ranked[:max_groups]:
        if len(group) == 1:
            (p,) = group
            out.append(_one(p, name, among_others=len(tracked) > 1, peak=p is standout))
            alone.add(p.id)
            continue
        gait = gait_word(float(np.median([p.speed for p in group])))
        out.append(
            f"{_count(len(group)).capitalize()} {_who(name, one=False)} {_VERBS[gait][1]}"
            + (f" {heading}." if heading else ".")
        )
        in_group.update(p.id for p in group)
    # the fastest player on their own as well, unless that says nothing new
    if (
        standout is not None
        and standout.id not in alone
        and (standout.id not in in_group or standout.trend != "steady")
    ):
        out.append(_one(standout, colour(standout), among_others=len(tracked) > 1, peak=True))
    b = motion.ball
    if b is not None and b.seen >= 0.3:
        where = f" {b.heading}" if b.heading else ""
        if b.speed >= 0.8:
            out.append(f"The ball moves quickly{where}.")
        elif b.speed >= 0.2:
            out.append(f"The ball moves{where}.")
        else:
            out.append("The ball stays nearly in place.")
    return out


CAMERA_SENTENCES = {
    "follow": "The camera follows the action, keeping the players in the middle of the picture.",
    "orbit": "The camera slowly circles around the players.",
    "chase": "The camera travels behind the play, following it.",
    "camera": "The camera stands still.",
}


def camera_sentence(view_spec: str | None) -> str | None:
    """What the virtual camera does, from the pack's view (``None`` for the source view: the footage decides)."""
    kind = (view_spec or "").split(":", 1)[0].strip().lower()
    return CAMERA_SENTENCES.get(kind)


def team_names(caption: Mapping[str, Any]) -> dict[int, str]:
    """Team -> jersey colour, from a clip's ``caption.json`` (the colours the prompt already uses)."""
    teams = (caption.get("facts") or {}).get("teams") or []
    return {int(t["team"]): str(t["name"]) for t in teams if "team" in t and t.get("name")}


def motion_record(
    skeletons: Mapping[str, Any], caption: Mapping[str, Any], view_spec: str
) -> dict[str, Any]:
    """What a pack keeps of one clip's movement (``motion.json``): the parameters, the sentences and the camera."""
    motion = analyze(skeletons)
    return {
        "format": "sportstrack-motion",
        "version": 1,
        "parameters": motion.to_dict(),
        "sentences": describe(motion, team_names(caption)),
        "camera": camera_sentence(view_spec),
    }


def movement_sentences(
    *,
    motion_file: str | Path | None = None,
    skeletons_file: str | Path | None = None,
    caption_file: str | Path | None = None,
    view_spec: str = "",
) -> list[str]:
    """The movement the tracking measured in one clip and what the camera does, as sentences for a prompt - from the
    clip's ``motion.json``, or worked out from its ``skeletons.json`` (and ``caption.json`` for the colours) for packs
    made before there was one.  Empty when nothing was measured and the camera is the footage's own."""
    record: dict[str, Any] = {}
    if motion_file:
        try:
            record = json.loads(Path(motion_file).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            record = {}
    if record.get("format") != "sportstrack-motion" and skeletons_file:
        caption: dict[str, Any] = {}
        if caption_file:
            try:
                caption = json.loads(Path(caption_file).read_text(encoding="utf-8"))
            except (OSError, ValueError):
                caption = {}
        record = motion_record(load_skeletons(skeletons_file), caption, view_spec)
    extra = [*(record.get("sentences") or []), record.get("camera") or camera_sentence(view_spec)]
    return [s for s in extra if s]


def reference_strength(
    quality: float | None, explicit: float | None = None, *, low: float = 0.7, high: float = 1.0
) -> float:
    """How strongly a pose-controlled model should follow the skeletons: ``explicit`` if given; otherwise from the
    clip's tracking quality (``clip.json``'s suitability, 0..1) between ``low`` and ``high`` - a clip with complete,
    unbroken skeletons is followed fully, one with gaps leaves the model room to fill them instead of copying them."""
    if explicit is not None:
        return float(explicit)
    if quality is None or not math.isfinite(quality):
        return high
    return round(low + (high - low) * min(1.0, max(0.0, float(quality))), 3)


__all__ = [
    "BallMotion",
    "ClipMotion",
    "PlayerMotion",
    "analyze",
    "camera_sentence",
    "describe",
    "load_skeletons",
    "motion_record",
    "movement_sentences",
    "reference_strength",
    "team_names",
]
