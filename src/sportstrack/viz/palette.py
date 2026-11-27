"""Colours shared by the overlays and the web interface, so a player looks the same everywhere."""

from __future__ import annotations

import colorsys

# Team colours (RGB): two teams, a neutral third group (officials), then spares.
TEAM_RGB: list[tuple[int, int, int]] = [
    (47, 128, 237),  # blue
    (235, 87, 87),  # red
    (107, 114, 128),  # slate: officials / neutral
    (242, 201, 76),  # amber
    (155, 89, 182),  # violet
    (26, 188, 156),  # teal
]
BALL_RGB = (255, 196, 0)


def id_rgb(identifier: int) -> tuple[int, int, int]:
    """Stable, well-separated colour per integer ID (golden-ratio hue stepping)."""
    r, g, b = colorsys.hsv_to_rgb((identifier * 0.61803398875) % 1.0, 0.85, 1.0)
    return int(r * 255), int(g * 255), int(b * 255)


def team_rgb(team: int | None, fallback_id: int = 0) -> tuple[int, int, int]:
    """The team's colour, or - when the team is not known - the player's own ID colour."""
    if team is None or team < 0:
        return id_rgb(fallback_id)
    return TEAM_RGB[team % len(TEAM_RGB)]


def to_hex(rgb: tuple[int, int, int]) -> str:
    return "#{:02x}{:02x}{:02x}".format(*rgb)
