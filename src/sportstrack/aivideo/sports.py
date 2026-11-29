"""What differs between sports for a replay: the ball, the field, the words.

Only what the renderers and the captions need - nothing here changes how anything is tracked.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

RGB = tuple[int, int, int]


@dataclass(frozen=True)
class Sport:
    name: str
    title: str  # "American football"
    ball_rgb: RGB
    ball_m: float  # ball diameter in metres (drawn size)
    field_m: tuple[float, float] | None  # (length, width) of the playing area, metres
    ground_rgb: RGB  # grass, court, ice ...
    ground_word: str
    ball_word: str
    team_words: tuple[str, str] = ("team A", "team B")
    scene_words: str = ""  # what a prompt says about the place

    def lines(self) -> list[np.ndarray]:
        """Field markings as 3D polylines (metres, z = 0) with the centre of the field at the origin."""
        return _LINES.get(self.name, lambda _s: [])(self)


def _rect(l: float, w: float) -> np.ndarray:  # noqa: E741
    return np.array(
        [
            [-l / 2, -w / 2, 0],
            [l / 2, -w / 2, 0],
            [l / 2, w / 2, 0],
            [-l / 2, w / 2, 0],
            [-l / 2, -w / 2, 0],
        ],
        float,
    )


def _circle(cx: float, cy: float, r: float, n: int = 48) -> np.ndarray:
    a = np.linspace(0, 2 * np.pi, n + 1)
    return np.stack([cx + r * np.cos(a), cy + r * np.sin(a), np.zeros_like(a)], axis=1)


def _football_lines(s: Sport) -> list[np.ndarray]:
    length, width = s.field_m or (
        109.7,
        48.8,
    )  # the field of play without the end zones' depth drawn twice
    out = [_rect(length, width)]
    yard = 0.9144
    for k in range(-10, 11):  # every 5 yards from the middle
        x = k * 5 * yard
        if abs(x) < length / 2:
            out.append(np.array([[x, -width / 2, 0], [x, width / 2, 0]], float))
    return out


def _soccer_lines(s: Sport) -> list[np.ndarray]:
    l, w = s.field_m or (105.0, 68.0)  # noqa: E741
    out = [_rect(l, w), np.array([[0, -w / 2, 0], [0, w / 2, 0]], float), _circle(0, 0, 9.15)]
    for sign in (-1, 1):
        x = sign * l / 2
        out.append(
            np.array(
                [
                    [x, -20.15, 0],
                    [x - sign * 16.5, -20.15, 0],
                    [x - sign * 16.5, 20.15, 0],
                    [x, 20.15, 0],
                ]
            )
        )
        out.append(
            np.array(
                [[x, -9.16, 0], [x - sign * 5.5, -9.16, 0], [x - sign * 5.5, 9.16, 0], [x, 9.16, 0]]
            )
        )
    return out


def _basketball_lines(s: Sport) -> list[np.ndarray]:
    l, w = s.field_m or (28.0, 15.0)  # noqa: E741
    out = [_rect(l, w), np.array([[0, -w / 2, 0], [0, w / 2, 0]], float), _circle(0, 0, 1.8)]
    for sign in (-1, 1):
        x = sign * l / 2
        out.append(
            np.array(
                [[x, -2.45, 0], [x - sign * 5.8, -2.45, 0], [x - sign * 5.8, 2.45, 0], [x, 2.45, 0]]
            )
        )
    return out


def _tennis_lines(s: Sport) -> list[np.ndarray]:
    l, w = s.field_m or (23.77, 10.97)  # noqa: E741
    inner = 8.23
    return [
        _rect(l, w),
        _rect(l, inner),
        np.array([[0, -w / 2, 0], [0, w / 2, 0]], float),
        np.array([[-6.4, -inner / 2, 0], [-6.4, inner / 2, 0]], float),
        np.array([[6.4, -inner / 2, 0], [6.4, inner / 2, 0]], float),
        np.array([[-6.4, 0, 0], [6.4, 0, 0]], float),
    ]


_LINES = {
    "football": _football_lines,
    "soccer": _soccer_lines,
    "basketball": _basketball_lines,
    "tennis": _tennis_lines,
}

SPORTS: dict[str, Sport] = {
    s.name: s
    for s in (
        Sport(
            "football", "American football", (116, 70, 36), 0.28, (109.7, 48.8), (52, 112, 58), "grass field",
            "football", ("offense", "defense"), "a large American football stadium at night under floodlights",
        ),
        Sport(
            "soccer", "soccer", (240, 240, 240), 0.22, (105.0, 68.0), (46, 125, 50), "grass pitch",
            "soccer ball", ("home", "away"), "a soccer stadium under floodlights",
        ),
        Sport(
            "basketball", "basketball", (222, 110, 40), 0.24, (28.0, 15.0), (176, 128, 80), "hardwood court",
            "basketball", ("home", "away"), "an indoor arena with a polished wooden court",
        ),
        Sport(
            "tennis", "tennis", (200, 230, 60), 0.067, (23.77, 10.97), (70, 110, 160), "hard court",
            "tennis ball", ("player A", "player B"), "a tennis stadium",
        ),
        Sport(
            "generic", "sports", (255, 196, 0), 0.22, None, (52, 112, 58), "playing surface",
            "ball", ("team A", "team B"), "a sports venue",
        ),
    )
}  # fmt: skip


def get_sport(name: str | None) -> Sport:
    key = (name or "generic").lower()
    if key not in SPORTS:
        raise ValueError(f"unknown sport {name!r}; known: {', '.join(SPORTS)}")
    return SPORTS[key]
