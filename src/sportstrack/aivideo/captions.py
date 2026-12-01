"""Prompts written from the tracking data.

A video model that gets a skeleton video still needs to be told what it is looking at - the sport, the shot, who
wears what, what happens.  This writes that from what was *measured*: how many people are in the picture and how
big they are (the shot), their jersey colours, how fast and in which direction they move, whether the ball is
visible, which events the tracker detected.  Nothing is invented: a sentence is only written when the data
supports it, and the same numbers are returned as ``facts`` so that a language model can rephrase them without
guessing.

The wording is plain on purpose; ``style`` adds the look (broadcast, cinematic, ...) around it.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..skeleton import KP
from .scene import ReplayScene
from .sports import Sport
from .views import View

HIPS = [KP["left_hip"], KP["right_hip"]]

STYLES: dict[str, tuple[str, str]] = {
    "broadcast": ("Photorealistic {sport} broadcast footage, {place}, natural lighting, sharp focus, realistic motion. ", ""),
    "cinematic": ("Cinematic slow-motion {sport} replay, {place}, shallow depth of field, dramatic lighting, film grain. ", ""),
    "documentary": ("Handheld documentary footage of {sport}, {place}, natural light, realistic colours. ", ""),
    "plain": ("", ""),
}  # fmt: skip
NEGATIVE = (
    "blurry, low quality, distorted bodies, extra or missing limbs, merged people, flickering, "
    "unreadable text, watermark, logo, cartoon, deformed hands"
)


@dataclass
class Caption:
    """What one clip is about: a short and a dense description, a timeline, and the facts behind them."""

    short: str
    dense: str
    timeline: list[dict] = field(default_factory=list)
    facts: dict = field(default_factory=dict)

    def prompt(
        self, style: str = "broadcast", sport: Sport | None = None, dense: bool = True
    ) -> str:
        if style not in STYLES:
            raise ValueError(f"unknown prompt style {style!r}; known: {', '.join(STYLES)}")
        pre = STYLES[style][0].format(
            sport=sport.title if sport else "sports",
            place=sport.scene_words if sport else "a sports venue",
        )
        return (pre + (self.dense if dense else self.short)).strip()

    def to_dict(self) -> dict:
        return {
            "short": self.short,
            "dense": self.dense,
            "timeline": self.timeline,
            "facts": self.facts,
        }


def shot_scale(person_frac: float) -> str:
    """The kind of shot, from a typical person's height as a share of the picture's."""
    if person_frac > 0.6:
        return "tight close-up"
    if person_frac > 0.32:
        return "close-up"
    if person_frac > 0.16:
        return "medium shot"
    if person_frac > 0.07:
        return "wide shot"
    return "very wide shot"


def gait_word(bh_per_s: float) -> str:
    """Body heights per second -> a gait (1 body height ~ 1.8 m)."""
    if bh_per_s < 0.25:
        return "standing almost still"
    if bh_per_s < 0.9:
        return "walking"
    if bh_per_s < 2.2:
        return "jogging"
    if bh_per_s < 3.6:
        return "running"
    return "sprinting"


def _count_word(n: int) -> str:
    words = [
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
    ]
    return words[n] if n < len(words) else str(n)


def _root(xy: np.ndarray) -> np.ndarray | None:
    h = xy[HIPS]
    h = h[np.isfinite(h[:, 0])]
    return h.mean(axis=0) if len(h) else None


def _team_words(scene: ReplayScene, sport: Sport, counts: dict[int | None, int]) -> list[str]:
    """ "six players in navy blue jerseys", "eleven offense players", "two officials" - for the teams in view."""
    appearance = scene.source.get("appearance", {}).get("teams") or []
    names = {t["team"]: t["name"] for t in appearance}
    parts = []
    for team, n in sorted(counts.items(), key=lambda kv: -kv[1]):
        if n <= 0:
            continue
        noun = "player" if n == 1 else "players"
        if team is not None and team in names:
            parts.append(f"{_count_word(n)} {noun} in {names[team]} jerseys")
        elif team is not None and scene.mode == "3d" and team == 2:
            parts.append(f"{_count_word(n)} {'official' if n == 1 else 'officials'}")
        elif team is not None and scene.mode == "3d":
            label = sport.team_words[team] if team < 2 else f"team {team + 1}"
            parts.append(f"{_count_word(n)} {label} {noun}")
        elif appearance or scene.mode == "3d":
            parts.append(f"{_count_word(n)} other {noun}")
        else:
            parts.append(f"{_count_word(n)} {noun}")
    return parts


def _article(word: str) -> str:
    return "an" if word[:1].lower() in "aeiou" else "a"


def describe(
    scene: ReplayScene,
    view: View,
    t0: float,
    t1: float,
    sport: Sport,
    *,
    n_samples: int = 9,
    min_person_px: float = 20.0,
) -> Caption:
    """Describe what happens between ``t0`` and ``t1`` as the ``view`` shows it."""
    times = np.linspace(t0, max(t0, t1 - 1e-6), n_samples)
    frames = [view.frame(scene, float(t)) for t in times]
    W, H = view.size
    per_frame: list[dict[int | None, int]] = []
    heights = []
    for fr in frames:
        counts: dict[int | None, int] = {}
        for p in fr.people:
            h = p.height_px
            if not np.isfinite(h) or h < min_person_px:
                continue
            cx = (p.bbox[0] + p.bbox[2]) / 2.0
            if not (-0.1 * W <= cx <= 1.1 * W):
                continue
            heights.append(h)
            counts[p.team] = counts.get(p.team, 0) + 1
        per_frame.append(counts)
    median_h = float(np.median(heights)) if heights else 0.0
    team_counts = {
        team: round(float(np.median([c.get(team, 0) for c in per_frame])))
        for team in {k for c in per_frame for k in c}
    }  # how many of each team are in view at once (not how many were ever seen: IDs fragment)
    people_now = sum(team_counts.values())
    scale = shot_scale(median_h / H) if heights else "wide shot"

    # how the people move: hip centres first -> last time they are in view, in body heights per second
    track: dict[int, list[tuple[float, np.ndarray, float]]] = {}
    for t, fr in zip(times, frames, strict=True):
        for p in fr.people:
            r = _root(p.kp)
            if r is not None and np.isfinite(p.height_px) and p.height_px >= min_person_px:
                track.setdefault(p.id, []).append((float(t), r, p.height_px))
    speeds, dxs = [], []
    for obs in track.values():
        if len(obs) >= 3 and obs[-1][0] - obs[0][0] > 0.25:
            dt = obs[-1][0] - obs[0][0]
            d = obs[-1][1] - obs[0][1]
            h = float(np.median([o[2] for o in obs]))
            speeds.append(float(np.hypot(*d)) / h / dt)
            dxs.append(float(d[0]) / h)
    gait = gait_word(float(np.median(speeds))) if speeds else None
    direction = None
    if dxs and abs(float(np.median(dxs))) > 0.15:
        direction = "from left to right" if float(np.median(dxs)) > 0 else "from right to left"
    # how close together
    crowd = None
    last = [
        p
        for p in frames[len(frames) // 2].people
        if np.isfinite(p.height_px) and p.height_px >= min_person_px
    ]
    if len(last) >= 3:
        pts = np.array([r for r in (_root(p.kp) for p in last) if r is not None])
        if len(pts) >= 3:
            d = np.linalg.norm(pts[:, None] - pts[None], axis=2)
            np.fill_diagonal(d, np.inf)
            nn = float(np.median(d.min(axis=1))) / max(median_h, 1.0)
            crowd = (
                "tightly bunched" if nn < 0.5 else ("close together" if nn < 1.0 else "spread out")
            )

    ball_frac = float(np.mean([fr.ball is not None for fr in frames]))
    ball_flight = None
    if scene.ball is not None and scene.ball.xyz is not None:
        part = scene.slice(t0, t1)
        if part.ball is not None and part.ball.xyz is not None and np.isfinite(part.ball.xyz).any():
            z = part.ball.xyz[:, 2]
            xy = part.ball.xyz[:, :2]
            span = float(np.nanmax(np.linalg.norm(xy - xy[np.isfinite(xy[:, 0])][0], axis=1)))
            if np.nanmax(z) > 2.5 and span > 8.0:
                ball_flight = f"the ball travels about {span:.0f} metres through the air"
    events = [e for e in scene.events if t0 <= e.t < t1]
    ev_words = {
        "release": "the ball is thrown",
        "strike": "the ball is struck",
        "possession_start": "a player takes the ball",
        "possession_end": "a player lets go of the ball",
    }
    ev_text = [
        f"{ev_words.get(e.kind, e.kind.replace('_', ' '))} at {e.t - t0:.1f} s" for e in events[:4]
    ]

    # -- sentences
    teams = _team_words(scene, sport, team_counts)
    sport_phrase = (
        f"{_article(sport.title)} {sport.title} play"
        if sport.name != "generic"
        else "a sports play"
    )
    s1 = f"A {scale} of {sport_phrase}."
    s2 = None
    if people_now == 0:
        s2 = "No players are visible."
    elif teams:
        s2 = (
            f"{_count_word(people_now).capitalize()} player{'s' if people_now != 1 else ''} in frame: "
            + ", ".join(teams)
            + (f"; they are {crowd}" if crowd else "")
            + "."
        )
    s3 = None
    if gait:
        s3 = (
            f"The players are {gait}"
            + (
                f" {direction} across the picture"
                if direction and gait != "standing almost still"
                else ""
            )
            + "."
        )
    s4 = None
    if ball_flight:
        s4 = f"The ball is in play: {ball_flight}."
    elif ball_frac > 0.5:
        s4 = f"The {sport.ball_word} is in view."
    elif ball_frac > 0:
        s4 = f"The {sport.ball_word} is briefly in view."
    s5 = ("Events: " + "; ".join(ev_text) + ".") if ev_text else None
    dense = " ".join(s for s in (s1, s2, s3, s4, s5) if s)
    short = s1 if not gait else f"{s1[:-1]}: {gait}."

    # -- a timeline of thirds
    timeline = []
    edges = np.linspace(t0, t1, 4)
    for k in range(3):
        a, b = float(edges[k]), float(edges[k + 1])
        sub = [(tt, fr) for tt, fr in zip(times, frames, strict=True) if a <= tt <= b]
        n = (
            int(
                np.median(
                    [
                        sum(
                            1
                            for p in fr.people
                            if np.isfinite(p.height_px) and p.height_px >= min_person_px
                        )
                        for _, fr in sub
                    ]
                )
            )
            if sub
            else 0
        )
        bits = [f"{n} player{'s' if n != 1 else ''} in view"]
        if any(a <= e.t < b for e in events):
            bits += [ev_words.get(e.kind, e.kind) for e in events if a <= e.t < b]
        if sub and any(fr.ball is not None for _, fr in sub):
            bits.append("ball in view")
        timeline.append({"t0": round(a - t0, 2), "t1": round(b - t0, 2), "text": ", ".join(bits)})

    facts = {
        "sport": sport.name,
        "shot": scale,
        "people_in_view": people_now,
        "person_height_fraction": round(median_h / H, 3) if heights else None,
        "teams": list(scene.source.get("appearance", {}).get("teams") or []),
        "gait": gait,
        "direction": direction,
        "arrangement": crowd,
        "ball_visible_fraction": round(ball_frac, 2),
        "ball_flight": ball_flight,
        "events": [{"t": round(e.t - t0, 2), "kind": e.kind, "player": e.player} for e in events],
        "view": view.name,
    }
    return Caption(short, dense, timeline, facts)


__all__ = ["NEGATIVE", "STYLES", "Caption", "describe", "gait_word", "shot_scale"]
