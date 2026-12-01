"""The README and the recipe that come with a pack.

The recipes say *how a pack is meant to be used* with each family of video models.  They are written from the
models' public descriptions, not from running them: tools, nodes and flags change from release to release, so
every recipe says what goes in and where, and leaves the exact button to the current documentation of the tool.
"""

from __future__ import annotations

from typing import Any

CONTROL_TEXT = {
    "pose": "skeletons in the OpenPose palette on black - the input of pose-conditioned models",
    "depth": "synthetic depth, near = white - the input of depth-conditioned models (3D tracking only)",
    "boxes": "flat boxes: people in their team colour, the ball in yellow - for layout / box-conditioned models",
    "proxy": "a plain previs of the play (bodies in jersey colours, ball, shadows, field) - the input of a video-to-video restyle",
    "trail": "where the ball and the nearest players were a moment ago - motion a prompt cannot say",
    "topdown": "the tactical map seen from above (3D tracking only)",
}


def _fmt_s(x: float) -> str:
    return f"{x:.2f}"


def readme_text(m: dict[str, Any]) -> str:
    out = m["output"]
    model = m["model"]
    lines = [
        "# AI video pack",
        "",
        f"Made by {m['generator']} from tracking data. **{m['provenance']['note']}**",
        "",
        f"* model profile: **{model['title']}** (`{model['name']}`)",
        f"* every control video: {out['size'][0]}x{out['size'][1]}, {out['fps']:g} fps, {out['frames_per_clip']} frames "
        f"({out['frames_per_clip'] / out['fps']:.2f} s) - hand them to the model as they are",
        f"* view: `{m['view']['spec']}`, sport: `{m['view']['sport']}`, speed: {out['speed']:g}x",
        f"* clips: {len(m['clips'])}   controls: {', '.join(out['controls'])}",
        "",
        "## What is in a clip folder",
        "",
    ]
    for k in out["controls"]:
        lines.append(f"* `{k}.mp4` - {CONTROL_TEXT.get(k, k)}")
    lines += [
        "* `trajectories.json` - point tracks of the ball and the main players (pixels and 0..1), for trajectory-conditioned models",
        "* `motion.json` - the movement measured from the tracking (each player's speed, direction, gait, the ball) and the sentences it makes",
        "* `skeletons.json` - the tracking itself in this clip's frames and pixels: every person's 17 joints, box, team, id, and the ball",
        "* `prompt.txt`, `negative.txt`, `caption.json` - what the clip is about, written from the measured data (`caption.json` has the facts behind it)",
        "* `first_frame.png`, `reference/`, `source.mp4` - from the real footage, when `--video` was given",
        "* `clip.json` - timing, size, the seed, how well tracked the clip is",
        "",
        "## The clips",
        "",
        "| clip | tracking time (s) | valid frames | overlap | suitability | seed |",
        "|---|---|---|---|---|---|",
    ]
    for c in m["clips"]:
        a, b = c["tracking_time_s"]
        lines.append(
            f"| {c['name']} | {_fmt_s(a)} - {_fmt_s(b)} | {c['valid_frames']}/{c['frames']} | {c['overlap_frames']} | "
            f"{c['suitability']['score']:.2f} | {c['seed']} |"
        )
    lines += [
        "",
        "*Suitability* (0..1) is a heuristic of how well the tracking can condition a model in that clip: complete "
        "skeletons, how many, how big in the picture, the ball seen, unbroken tracks. Below ~0.4 expect the model to "
        "ignore or invent.",
        "",
        "See `RECIPE.md` for how to use this pack with your model, and `manifest.json` for everything above in one file.",
        "",
        "## Label what you make",
        "",
        "Video a model generates from this is AI-generated, not a recording of the event. Say so where it is shown; "
        "check the rights to the footage the tracking came from, to the models you use (licences differ) and to the "
        "likeness of the people in it before you publish.",
        "",
    ]
    return "\n".join(lines)


GENERAL = """\
## The same for every model

1. **Do not resize the control videos.** They already have the model's frame count, frame rate and picture size
   (see `manifest.json`). If you need another size or length, make the pack again: `sportstrack aivideo pack ... --size WxH --frames N`.
2. **The prompt** is `prompt.txt` (`negative.txt` where the tool has a negative prompt). It states only what was
   measured - the shot, how many people and in which jerseys, how they move, whether the ball is in view. Add what
   the data cannot know (the stadium, the weather, the look). Names of real players do not belong in it.
3. **Strength.** A control video is a strong hint, not a command. Start with the tool's default or about 0.8-1.0 for
   pose, 0.6-0.8 for depth, and (for a video-to-video restyle of `proxy.mp4`) a denoise of about 0.6-0.8; lower keeps
   more of the previs, higher gives the model more freedom. These are starting points to tune by eye.
4. **Seeds.** Each clip has a seed in `clip.json`. Try several and keep the clip that follows the data best:
   `sportstrack aivideo verify <clip folder> <generated.mp4>` measures it.
5. **Continuity between clips.** For the first clip use `first_frame.png` (when the footage was given) as the first-
   frame / reference image; for the next clips give the model the last frame of the previous result (or its
   video-extension input). The clips overlap, so the stitched replay can cross-fade. `sportstrack aivideo run`
   does the chaining and the stitching around any command that makes one clip.
6. **Many people at once is the hard case.** Models place small people badly. Prefer a follow view
   (`--view follow`) or a virtual camera that fills the picture with the few players that matter, and short clips.
7. **Label the result as AI-generated.**
"""

FAMILY = {
    "wan-vace": """\
## Wan 2.1 VACE

VACE takes a *source video* (the control), an optional *mask* and optional *reference images*, plus the prompt.

* source video: `pose.mp4` for the players' motion (or `depth.mp4`, or `proxy.mp4` for a restyle of the previs);
* mask: all "generate" (white) for a full re-render. To keep some regions of a real clip and change the rest, use `source.mp4` as the source video and mask the part to regenerate;
* reference images: `first_frame.png`, `reference/player_*.png` - they fix the look of the place and the jerseys;
* size and length: as in the manifest (832x480 or 1280x720, 81 frames at 16 fps);
* use the VACE inference script of the Wan / VACE repositories, ComfyUI (search the node list for "VACE"), or the VACE pipeline of `diffusers` - the exact names depend on the version you have.
""",
    "cogvideox-fun-control": """\
## CogVideoX-Fun control

The control variants of CogVideoX-Fun take a control video (pose or depth) next to the prompt, at the geometry of
CogVideoX-5B: 49 frames, 8 fps, 720x480. Feed `pose.mp4` (or `depth.mp4`) and `prompt.txt` to its video-to-video
control script or the matching ComfyUI nodes. Eight frames per second is a coarse step: expect a slow-motion look,
or interpolate the result afterwards.
""",
    "ltx-video": """\
## LTX-Video

LTX-Video is fast and runs at 24 fps with clip lengths of 8n+1 frames and sizes that are multiples of 32. Pose and
depth control are available as control LoRAs for it: load the LoRA of the control you want and give `pose.mp4` /
`depth.mp4` as the control video with `prompt.txt`. Without a control LoRA, use `proxy.mp4` as the input of its
video-to-video mode with a denoise of about 0.6-0.8.
""",
    "ltx-2.5": """\
## LTX-2.5 (distilled) + Union Control IC-LoRA

`sportstrack aivideo run PACK --engine local --family ltx-2.5` generates this pack on an NVIDIA GPU of this machine:
`pose.mp4` (the tracking drawn as skeletons) is the IC-LoRA's reference video, `first_frame.png` (and, for the clips
after the first, the last frame of the clip before, on the frame it shows) a frame condition, and the prompt is
`prompt.txt` followed by `motion.json`'s sentences - the movement measured from the tracking. How strictly the
skeletons are followed comes from the clip's suitability. The distilled model runs 8 steps without guidance.

The weights are gated (accept the licence of Lightricks/LTX-2.5-Diffusers on Hugging Face and log in) and large:
about 72 GB of main memory to load. In ComfyUI (quantised weights fit smaller machines), use LTX's IC-LoRA workflow
with the Union Control LoRA and the distilled checkpoint, run by `sportstrack aivideo run PACK --engine comfyui
--workflow wf.json`: `{pose}` as the control video, `{prompt} {movement}` as the prompt, `{strength}` as the LoRA's
strength and `{first_frame}` on frame `{first_frame_index}` of the guide node.
""",
    "hunyuanvideo": """\
## HunyuanVideo

The base model has no pose control. Use `proxy.mp4` as the input video of a video-to-video workflow (a denoise of
about 0.6-0.75 keeps the previs' motion and layout and lets the prompt paint it) with `prompt.txt`. Check the
licence for your region before using it.
""",
    "animatediff-sd15": """\
## AnimateDiff + ControlNet (Stable Diffusion 1.5)

Use the OpenPose ControlNet (and the depth one, for 3D packs) in an AnimateDiff workflow: load `pose.mp4` as the
control image sequence, `prompt.txt` as the prompt, and run it in 16-frame windows (the clips are 16 frames). Faces
and hands are at SD 1.5's resolution: use a follow view so few players fill the picture. Long replays: overlapping
windows, as in the context-sliding of the AnimateDiff wrappers.
""",
    "restyle": """\
## Hosted video-to-video (restyle) tools

These take a video and a prompt and return a restyled video. Upload `proxy.mp4` (the previs) and use `prompt.txt`
describing the real thing. They take no pose control, so keep the previs simple and the shot close; expect
the tool to keep the layout and the motion and invent everything else. Their limits on clip length, size and the
number of generations are theirs. To generate and stitch a whole replay, wrap the tool's own client in a small
script and let `sportstrack aivideo run` call it once per clip.
""",
    "generic": """\
## Any other model

Use the control that your model was trained for:

* pose-conditioned models (ControlNet-OpenPose, human-image-animation models, "pose" tasks): `pose.mp4`;
* depth-conditioned models: `depth.mp4` (3D packs);
* box / layout-conditioned models: `boxes.mp4` and `trajectories.json`;
* trajectory-conditioned models: `trajectories.json` (pixels and 0..1, per frame, with a visibility flag);
* models without control: `proxy.mp4` as a video-to-video input, or `first_frame.png` for image-to-video.
""",
}

RUN_HINT = """\
## Run it for every clip

`sportstrack aivideo run <pack> --cmd '<your command>'` calls your command once per clip, in order, and stitches
the results. The command can use `{pose}` `{depth}` `{boxes}` `{proxy}` `{trail}` `{topdown}` (the control videos),
`{prompt}` `{prompt_file}` `{negative}` `{negative_file}`, `{first_frame}` (the first frame - for the next clips
the last frame of the previous result), `{seed}`, `{frames}` `{fps}` `{width}` `{height}`, `{index}`, `{clip_dir}`
and must write the clip to `{out}`:

    sportstrack aivideo run <pack> --cmd 'python generate.py --control {pose} --prompt-file {prompt_file} \\
        --first-frame {first_frame} --seed {seed} --frames {frames} --width {width} --height {height} --out {out}'
"""


def recipe_text(profile_name: str) -> str:
    fam = FAMILY.get(profile_name, FAMILY["generic"])
    head = [f"# Recipe for the `{profile_name}` profile", "", GENERAL, fam, RUN_HINT]
    return "\n".join(head)


__all__ = ["CONTROL_TEXT", "readme_text", "recipe_text"]
