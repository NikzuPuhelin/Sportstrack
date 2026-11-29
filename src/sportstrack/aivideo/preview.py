"""A replay straight from the tracking - no AI.

The same pictures that condition a video model, written as a watchable video at any frame rate and speed: the
previs of the play (``proxy``), the skeletons, depth, boxes, trails or the tactical map, from the broadcast view,
a follow crop or a virtual 3D camera.  Slow motion is free (the tracking is sampled between its frames), so this
is also a quick way to see what a pack will contain, and a replay in its own right.  The picture carries a label
that says what it is.
"""

from __future__ import annotations

import copy
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from .. import __version__
from .appearance import apply_appearance
from .pack import PROVENANCE, PackError
from .render import CONTROL_KINDS, Renderer, RenderError
from .runner import add_badge
from .scene import SceneError, clean_scene, load_scene
from .sports import get_sport
from .videoio import SourceVideo, VideoSink
from .views import make_view

PREVIEW_BADGE = "Replay from tracking data"
MAX_PREVIEW_S = 60.0


def make_preview(
    log: str | Path,
    out: str | Path,
    *,
    kind: str = "proxy",
    view: str = "source",
    size: tuple[int, int] | None = None,
    fps: float | None = None,
    speed: float = 1.0,
    start_s: float | None = None,
    end_s: float | None = None,
    sport: str = "generic",
    video: str | Path | None = None,
    video_start_s: float = 0.0,
    camera: str | None = None,
    rigs: dict | None = None,
    teams: int = 2,
    field_origin: tuple[float, float] = (0.0, 0.0),
    orbit_radius: float = 16.0,
    elevation: float = 25.0,
    orbit_speed: float = 10.0,
    fov: float = 38.0,
    badge: str | None = PREVIEW_BADGE,
    codec: str = "auto",
    clean: bool = True,
    ball: bool = True,
    max_seconds: float = MAX_PREVIEW_S,
    progress: Callable[[str], None] | None = None,
    scene=None,
) -> dict[str, Any]:
    """Render ``kind`` of the tracking in ``log`` through ``view`` into the video ``out``.  Returns what was made."""
    if kind not in CONTROL_KINDS:
        raise PackError(f"unknown picture {kind!r}; known: {', '.join(CONTROL_KINDS)}")
    if speed <= 0:
        raise PackError("speed must be positive")
    try:
        if scene is None:
            scene = load_scene(
                log, start_s=start_s, end_s=end_s, camera=camera, sport=sport, rigs=rigs
            )
        else:
            scene = copy.deepcopy(
                scene
            )  # cleaning, jerseys and the ball switch change the scene: not the caller's
        scene.sport = sport
        if clean:
            clean_scene(scene)
        if not ball:
            scene.ball = None
        if video is not None and scene.mode == "2d":
            apply_appearance(scene, SourceVideo.open(video, video_start_s), teams)
        sp = get_sport(sport)
        virtual = view.split(":", 1)[0] in ("orbit", "chase", "camera")
        if size is None:
            w, h = (1280, 720) if virtual else scene.size
            k = min(1.0, 1280.0 / max(w, h))
            size = (max(16, int(w * k) // 2 * 2), max(16, int(h * k) // 2 * 2))
        fps = fps or (min(scene.fps, 30.0) if scene.fps > 0 else 30.0)
        v = make_view(
            view,
            scene,
            size,
            sport=sp,
            orbit_radius=orbit_radius,
            elevation=elevation,
            orbit_speed=orbit_speed,
            fov=fov,
        )
        n = int(np.floor((scene.t_end - scene.t_start) / speed * fps)) + 1
        if n / fps > max_seconds:
            raise PackError(
                f"that is {n / fps:.0f} s of video; choose a shorter stretch (--start/--end), a higher --speed or --max-seconds"
            )
        times = scene.t_start + np.arange(n) * speed / fps
        renderer = Renderer(scene, v, [kind], sport=sp, times=times, field_origin=field_origin)
        comment = f"{PROVENANCE}; sportstrack {__version__}; {kind}"
        with VideoSink(out, size, fps, codec=codec, comment=comment) as sink:
            for k, t in enumerate(times):
                img = renderer.render(float(t))[kind]
                sink.write(add_badge(img, badge) if badge else img)
                if progress and k % 60 == 0:
                    progress(f"{k}/{n} frames")
    except (SceneError, RenderError, ValueError) as exc:
        raise PackError(str(exc)) from exc
    return {
        "output": str(out),
        "kind": kind,
        "view": view,
        "size": list(size),
        "fps": fps,
        "frames": n,
        "speed": speed,
        "seconds": n / fps,
    }


__all__ = ["MAX_PREVIEW_S", "PREVIEW_BADGE", "make_preview"]
