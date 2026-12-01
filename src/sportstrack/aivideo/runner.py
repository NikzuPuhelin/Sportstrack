"""Run any video generator over a pack, clip by clip, and stitch the replay.

The generator is *your command*: a local script around a model, a ComfyUI client, a hosted API's SDK.  It is
called once per clip with the clip's files filled into the command, writes the clip to ``{out}`` and exits.  The
runner takes care of what is the same for all of them: the order, the seed, the first frame (the real one for the
first clip, the last frame of the previous result for the next), a log per clip, resuming after a failure, and the
stitching of the results - cross-faded over the frames that clips share, labelled as AI-generated.

The command is split into arguments *before* the values are filled in and is never given to a shell, so a prompt
with quotes in it stays one argument and cannot run anything.  (Use ``bash -c '...'`` yourself if you need a
shell; pass it ``{prompt_file}`` rather than ``{prompt}``.)
"""

from __future__ import annotations

import json
import re
import shlex
import subprocess
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .. import __version__
from .engines.base import ClipJob, Engine, EngineError
from .motion import movement_sentences, reference_strength
from .pack import PROVENANCE
from .videoio import VideoSink

CONTROL_FILES = ("pose", "depth", "boxes", "proxy", "trail", "topdown", "source")
KNOWN = (
    "clip_dir", "index", "seed", "frames", "fps", "width", "height", "prompt", "prompt_file", "negative",
    "negative_file", "first_frame", "first_frame_index", "overlap", "out", "trajectories", "skeletons", "motion", "caption",
    "movement", "strength", "suitability", "view", *CONTROL_FILES,
)  # fmt: skip
OPTIONAL = ("negative", "movement")  # may be empty: no negative prompt, nothing measured
BADGE_TEXT = "AI-generated replay"


class RunError(RuntimeError):
    """The run cannot go on (the message says why)."""


def _values(
    pack: Path,
    clip: dict[str, Any],
    out: Path,
    first_frame: Path | None,
    *,
    chained: bool = False,
    view: str = "",
) -> dict[str, str]:
    """The placeholders of one clip.  ``chained``: ``first_frame`` is the previous clip's last frame, which shows this
    clip's frame ``overlap - 1`` (``first_frame_index``) - the footage's own first frame shows frame 0.  ``movement``
    is what the tracking measured (the players', the ball's and the camera's movement, in sentences) and ``strength``
    how strictly a controlled model should follow the skeletons, from how well the clip was tracked."""
    d = pack / "clips" / clip["name"]
    files = clip["files"]
    overlap = int(clip.get("overlap_frames") or 0)
    suitability = (clip.get("suitability") or {}).get("score")
    movement = movement_sentences(
        motion_file=d / files["motion"] if "motion" in files else None,
        skeletons_file=d / files["skeletons"] if "skeletons" in files else None,
        caption_file=d / files["caption"], view_spec=view,
    )  # fmt: skip
    v = {
        "clip_dir": str(d), "index": str(clip["index"]), "seed": str(clip["seed"]), "frames": str(clip["frames"]),
        "fps": f"{clip['fps']:g}", "width": str(clip["size"][0]), "height": str(clip["size"][1]),
        "prompt": clip["prompt"], "prompt_file": str(d / files["prompt"]),
        "negative": (d / files["negative"]).read_text(encoding="utf-8").strip(),
        "negative_file": str(d / files["negative"]), "out": str(out),
        "trajectories": str(d / files["trajectories"]), "caption": str(d / files["caption"]),
        "first_frame": str(first_frame) if first_frame else "",
        "first_frame_index": str(max(overlap - 1, 0) if chained and first_frame else 0), "overlap": str(overlap),
        "suitability": "" if suitability is None else f"{float(suitability):.3f}", "view": view,
        "movement": " ".join(movement), "strength": f"{reference_strength(suitability):g}",
    }  # fmt: skip
    for k in ("skeletons", "motion"):
        if k in files:
            v[k] = str(d / files[k])
    for k in CONTROL_FILES:
        if k in files:
            v[k] = str(d / files[k])
    return v


def command_args(template: str, values: dict[str, str]) -> list[str]:
    """Split ``template`` into arguments, then fill ``{name}`` in each one.  Unknown names and names that this
    pack has no file for are errors, before anything runs.  A backslash at the end of a line continues the command
    on the next one (as in a shell script, even inside the quotes of a ``--cmd '...'`` that spans lines)."""
    args = shlex.split(re.sub(r"\\\r?\n[ \t]*", " ", template))
    if not args:
        raise RunError("the command is empty")
    out = []
    for a in args:

        def sub(m: re.Match[str]) -> str:
            name = m.group(1)
            if name not in KNOWN:
                raise RunError(
                    f"unknown placeholder {{{name}}}; known: {', '.join('{' + k + '}' for k in KNOWN)}"
                )
            if name not in values or (values[name] == "" and name not in OPTIONAL):
                hint = (
                    " - make the pack with --video (the real footage)"
                    if name == "first_frame"
                    else ""
                )
                raise RunError(
                    f"the command uses {{{name}}} but there is nothing for it here (this pack has no {name}){hint}"
                )
            return values[name]

        out.append(re.sub(r"\{(\w+)\}", sub, a))
    return out


def last_frame(video: Path, dest: Path) -> bool:
    """Write the last frame of ``video`` to ``dest`` (PNG)."""
    cap = cv2.VideoCapture(str(video))
    try:
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if n > 0:
            cap.set(cv2.CAP_PROP_POS_FRAMES, n - 1)
        ok, img = cap.read()
        if not ok:  # some containers misreport the count: read through
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            img = None
            while True:
                ok, f = cap.read()
                if not ok:
                    break
                img = f
        if img is None:
            return False
        return bool(cv2.imwrite(str(dest), img))
    finally:
        cap.release()


def _read_clip(path: Path, size: tuple[int, int]) -> list[np.ndarray]:
    cap = cv2.VideoCapture(str(path))
    frames = []
    try:
        while True:
            ok, img = cap.read()
            if not ok:
                break
            if (img.shape[1], img.shape[0]) != size:
                img = cv2.resize(
                    img,
                    size,
                    interpolation=cv2.INTER_AREA if img.shape[1] > size[0] else cv2.INTER_CUBIC,
                )
            frames.append(img)
    finally:
        cap.release()
    return frames


def add_badge(img: np.ndarray, text: str) -> np.ndarray:
    """A small label in the lower left corner (on a translucent bar) - what the picture is."""
    h, w = img.shape[:2]
    scale = max(0.4, h / 900.0)
    (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    pad = int(8 * scale)
    x0, y1 = int(0.02 * w), h - int(0.03 * h)
    y0 = y1 - th - base - 2 * pad
    out = img.copy()
    roi = out[y0:y1, x0 : x0 + tw + 2 * pad]
    out[y0:y1, x0 : x0 + tw + 2 * pad] = (roi * 0.35).astype(np.uint8)
    cv2.putText(
        out,
        text,
        (x0 + pad, y1 - pad - base // 2),
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        (235, 235, 235),
        1,
        cv2.LINE_AA,
    )
    return out


def stitch(
    paths: list[Path],
    overlaps: list[int],
    valid: list[int],
    out: Path,
    size: tuple[int, int],
    fps: float,
    *,
    badge: str | None = BADGE_TEXT,
    codec: str = "auto",
    comment: str | None = None,
) -> dict[str, Any]:
    """Join the generated clips into one video.  Clip ``k`` shares ``overlaps[k]`` frames with the one before: they
    are cross-faded (linearly).  Only the first ``valid[k]`` frames of a clip are used (the rest holds the last
    picture of the tracking).  Returns the frame count and where the joins are."""
    joins = []
    total = 0
    with VideoSink(
        out, size, fps, codec=codec, comment=comment or f"{PROVENANCE}; sportstrack {__version__}"
    ) as sink:

        def emit(frame: np.ndarray) -> None:
            nonlocal total
            sink.write(add_badge(frame, badge) if badge else frame)
            total += 1

        held: list[
            np.ndarray
        ] = []  # frames of the clip so far that are not written yet (its overlap with the next)
        for k, p in enumerate(paths):
            frames = _read_clip(p, size)[: valid[k]]
            if not frames:
                raise RunError(f"{p.name} has no frames")
            ov = min(overlaps[k] if k else 0, len(frames), len(held))
            if ov > 0:
                joins.append(total)
                for j in range(ov):
                    a = (j + 1) / (ov + 1)
                    mixed = (
                        held[len(held) - ov + j].astype(np.float32) * (1 - a)
                        + frames[j].astype(np.float32) * a
                    )
                    emit(mixed.astype(np.uint8))
                frames = frames[ov:]
                held = held[: len(held) - ov]
            for f in held:
                emit(f)
            nxt = overlaps[k + 1] if k + 1 < len(paths) else 0
            keep = min(nxt, len(frames))
            for f in frames[: len(frames) - keep]:
                emit(f)
            held = frames[len(frames) - keep :]
        for f in held:
            emit(f)
    return {"frames": total, "joins": joins, "seconds": total / fps}


def run_pack(
    pack_dir: str | Path,
    template: str | None = None,
    *,
    engine: Engine | None = None,
    out: str | Path | None = None,
    resume: bool = True,
    badge: str | None = BADGE_TEXT,
    timeout_s: float | None = None,
    progress: Callable[[str], None] | None = None,
    runner: Callable[..., subprocess.CompletedProcess] = subprocess.run,
) -> dict[str, Any]:
    """Make every clip of the pack - by calling ``template`` (a command) once per clip, or with ``engine`` (a model on
    this machine's GPU, or a ComfyUI server) - and stitch the results into ``out`` (default
    ``<pack>/replay_ai.mp4``).  ``resume``: clips already generated are kept."""
    if (template is None) == (engine is None):
        raise RunError(
            "give either a command (--cmd) or an engine (--engine), not both and not neither"
        )
    pack = Path(
        pack_dir
    ).resolve()  # the command runs inside the pack: its paths must not depend on where we are
    mf = pack / "manifest.json"
    if not mf.is_file():
        raise RunError(f"{pack} is not a pack (no manifest.json)")
    manifest = json.loads(mf.read_text(encoding="utf-8"))
    say = progress or (lambda _m: None)
    gen = pack / "generated"
    gen.mkdir(exist_ok=True)
    size = tuple(manifest["output"]["size"])
    fps = float(manifest["output"]["fps"])
    clips = manifest["clips"]

    first_png = pack / "clips" / clips[0]["name"] / "first_frame.png"
    if template is not None:  # check the command against the pack before spending time on a model
        command_args(
            template,
            _values(
                pack,
                clips[0],
                gen / "gen_000.mp4",
                first_png if first_png.is_file() else None,
            ),
        )

    def by_command(clip: dict[str, Any], values: dict[str, str], target: Path, log: Path) -> None:
        assert template is not None
        args = command_args(template, values)
        say(f"{clip['name']}: running {shlex.join(args[:3])} ...")
        try:
            proc = runner(args, cwd=str(pack), capture_output=True, text=True, timeout=timeout_s)
        except FileNotFoundError as exc:
            raise RunError(f"cannot run {args[0]!r}: {exc}") from exc
        except subprocess.TimeoutExpired as exc:
            raise RunError(
                f"{clip['name']}: the command did not finish in {timeout_s:.0f} s"
            ) from exc
        log.write_text(
            f"$ {shlex.join(args)}\n--- stdout\n{proc.stdout}\n--- stderr\n{proc.stderr}\n",
            encoding="utf-8",
        )
        if not (proc.returncode == 0 and target.is_file() and target.stat().st_size > 0):
            lines = (proc.stderr or proc.stdout or "").strip().splitlines()[-3:]
            why = (
                f"failed (exit code {proc.returncode})"
                if proc.returncode
                else "ran but wrote no video to {out}"
            )
            raise RunError(
                f"{clip['name']}: the command {why}"
                + (f": {' | '.join(lines)}" if lines else "")
                + f"  (full log: {log})"
            )

    def by_engine(clip: dict[str, Any], values: dict[str, str], target: Path, log: Path) -> None:
        assert engine is not None
        say(f"{clip['name']}: generating ...")
        try:
            engine.generate(ClipJob.from_values(values))
        except EngineError as exc:
            raise RunError(f"{clip['name']}: {exc}") from exc
        log.write_text(f"engine: {engine.describe()}\n", encoding="utf-8")
        if not (target.is_file() and target.stat().st_size > 0):
            raise RunError(f"{clip['name']}: the engine wrote no video to {target}")

    results = []
    described = template
    if engine is not None:
        try:
            engine.start(manifest)
        except EngineError as exc:
            raise RunError(str(exc)) from exc
        described = engine.describe()
        say(described)
    try:
        prev_last: Path | None = first_png if first_png.is_file() else None
        chained = False  # from the second clip on, the first frame is the previous clip's last
        view = str((manifest.get("view") or {}).get("spec") or "")
        for clip in clips:
            i = clip["index"]
            target = gen / f"gen_{i:03d}.mp4"
            log = gen / f"gen_{i:03d}.log"
            if resume and target.is_file() and target.stat().st_size > 0:
                say(f"{clip['name']}: already generated, keeping it")
                ok = True
            else:
                values = _values(pack, clip, target, prev_last, chained=chained, view=view)
                t0 = time.time()
                (by_engine if engine is not None else by_command)(clip, values, target, log)
                ok = True
                say(f"{clip['name']}: done in {time.time() - t0:.0f} s")
            nxt = gen / f"last_{i:03d}.png"
            prev_last = nxt if last_frame(target, nxt) else None
            chained = True
            cap = cv2.VideoCapture(str(target))
            n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            cap.release()
            if n != clip["frames"]:
                say(f"warning: {target.name} has {n} frames, the clip is {clip['frames']}")
            results.append({"clip": clip["name"], "file": target.name, "frames": n, "ok": ok})
    finally:
        if engine is not None:
            engine.close()

    final = Path(out).resolve() if out else pack / "replay_ai.mp4"
    info = stitch(
        [gen / r["file"] for r in results],
        [c["overlap_frames"] for c in clips],
        [c["valid_frames"] for c in clips],
        final, size, fps, badge=badge,  # type: ignore[arg-type]
    )  # fmt: skip
    summary = {"output": str(final), **info, "clips": results, "command": described, "badge": badge}
    (gen / "run.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    say(f"replay: {info['frames']} frames ({info['seconds']:.1f} s) -> {final}")
    return summary


__all__ = [
    "BADGE_TEXT",
    "KNOWN",
    "RunError",
    "add_badge",
    "command_args",
    "last_frame",
    "run_pack",
    "stitch",
]
