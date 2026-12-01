# AI replays from tracking data

A video-generating model can draw almost anything, but it does not know what happened in *your* play. The tracker
does: for every frame it has each player's 17 joints and the ball. `sportstrack aivideo` turns that tracking into
what video models take as input - skeleton videos, depth, layout boxes, a plain previs, trails, prompts, first frames,
and clips of exactly the length, frame rate and size each model wants - and runs any generator you have over the
result to make a replay.

```
tracking.jsonl ─► scene ─► view ─► control videos ─► your model ─► clips ─► replay_ai.mp4
(2D or 3D)        clean    camera   pose  depth        (once per   chain +   labelled
                  + score  choice   boxes proxy        clip, any   cross-    "AI-generated
                                    trail topdown      command)    fade      replay"
                                       │                              │
                                       └── prompt, references,        └─► verify: pose detector on the result
                                           trajectories                    vs. the tracking → score → best of N seeds
```

> **What this is not.** What a model makes from a pack is an AI-generated *illustration* of the event, not a
> recording of it. The tracking fixes where the bodies and the ball were; everything else (faces, the exact look of a
> jersey, the crowd, the grass) is invented. Label it as AI-generated where it is shown (the stitched replay carries a
> label by default), and read [rights and labelling](#rights-likeness-and-labelling) before you publish.
>
> **What was and was not checked.** The tracking → control video → clips → stitching → verification side is built and
> tested, and was run on a real broadcast clip and on a simulated play. **No video-generation model was run here** (no GPU,
> and the model hubs and hosted services are not reachable from where this was built), so the per-model recipes and
> default numbers below come from the models' public descriptions and may be out of date. They are starting points:
> check each against the model card you use. Details in [what was verified](#what-was-verified-here-and-what-was-not).
>
> **Making the clips yourself.** `sportstrack aivideo run PACK --engine local` runs a video model on an NVIDIA GPU of this
> machine, fitted to its memory (AnimateDiff + ControlNet, Wan 2.1 VACE, and **LTX-2.5** steered by the tracking: the pose
> skeletons, the measured movement of every player and the ball, the tracking quality), and `--engine comfyui` runs a
> workflow on a ComfyUI server: [NVIDIA GPUs](gpu.md). That bridge is built and tested but has not been run on a GPU either.

## Try it in two minutes (no footage, no GPU, no model)

```bash
sportstrack aivideo models                                     # the model families and their clip geometry
sportstrack aivideo demo --out out/ai_demo --model wan-vace --duration 6 --log-out out/play.jsonl
                                                               # a pack made from the built-in simulated play, and the
                                                               # play itself as a 3D tracking log to experiment with
sportstrack aivideo preview out/play.jsonl --out out/replay.mp4 --view orbit --sport football
```

The pack is a folder (`README.md` and `RECIPE.md` say how to use it); `replay.mp4` is a replay straight from the
tracking - a virtual camera circling the play, bodies in jersey colours - with no AI involved. To see the plumbing of
`run` without any model, let a copy command stand in for the generator:

```bash
sportstrack aivideo run out/ai_demo --cmd 'cp {pose} {out}'    # every "generated" clip is its own pose video (Linux, macOS)
```

## With your own footage

```bash
# 1. track the clip (every frame; people and ball) - see the README
sportstrack track-video play.mp4 --out out/play

# 2. which stretches are tracked well enough to condition a model on?
sportstrack aivideo scan out/play/tracking.jsonl --model wan-vace

# 3. cut the tracking into model-length clips: control videos, prompts, references, source clips
sportstrack aivideo pack out/play/tracking.jsonl --out out/play_pack --model wan-vace \
    --video play.mp4 --sport football --view follow

# 4. make each clip with your model, chain and stitch them (your command: see "Running a generator")
sportstrack aivideo run out/play_pack --cmd 'python generate.py --control {pose} --prompt-file {prompt_file} \
    --first-frame {first_frame} --seed {seed} --frames {frames} --width {width} --height {height} --out {out}'

# 5. did a clip follow the tracking? (needs the detection stack; use it to pick the best of several seeds)
sportstrack aivideo verify out/play_pack/clips/clip_000 out/play_pack/generated/gen_000.mp4
```

`pack` prints the clips it makes with a *suitability* score (0..1, a heuristic: complete skeletons, how many people,
how big they are in the picture, the ball seen, unbroken tracks). `--auto N` makes one clip of each of the N best
windows instead of a continuous span; `--start` / `--end` choose a span; `--speed 0.5` makes slow motion (tracking
seconds per video second).

## What goes in: the tracking

| log | where it comes from | what a replay can be made of |
|---|---|---|
| **2D**, pixels of one camera | `track-video` on a clip, `live` with 2D sources | the **source** picture, or a **follow** crop that keeps the action large - the camera of a broadcast pans and zooms, so there are no field coordinates |
| **3D**, metres, calibrated cameras | `run` / `live` with a rig, the football simulator | all of it, plus **virtual cameras** (orbit, chase, any calibrated camera) and **depth** and the **top-down** map |

Before anything is drawn the tracking is cleaned, because raw tracks are not fit to condition a model on:
low-confidence joints are dropped, short gaps are interpolated, joints are smoothed (zero phase, so nothing lags),
fragmented 2D tracks of the same person are stitched when it is unambiguous, a broadcast ball track - which jumps
wildly between a glove, a helmet and the real ball - is cleaned to the plausible runs, and jersey colours are
sampled from the footage (`--video`) so that the previs and the prompt can say *navy blue* and *white*. What was done
is recorded in `manifest.json` (`scene.cleaned`); `--no-clean` uses the tracking as it is.

## What comes out: control videos

All control videos of a pack have the model's frame count, frame rate and picture size and are written as H.264
(`yuv420p`; MPEG-4 part 2 if `ffmpeg` is missing) at high quality, because a thin coloured line must survive the
codec. The H.264 files carry a metadata comment saying that they are synthetic.

| control | what it shows | needs | for |
|---|---|---|---|
| `pose.mp4` | skeletons in the **OpenPose palette** on black: 18 points (COCO-17 plus a neck), coloured limbs as filled ellipses at 60 % brightness, full-colour joints | any | pose-conditioned models: ControlNet-OpenPose, AnimateDiff, VACE pose, human-image-animation models |
| `depth.mp4` | synthetic depth, near = white, one fixed range per clip so it does not flicker | 3D and a camera | depth-conditioned models |
| `boxes.mp4` | flat boxes: people in their team colour, the ball in yellow | any | layout / box-conditioned models |
| `proxy.mp4` | a plain **previs**: bodies in jersey colours, the ball, shadows, the field | any | video-to-video restyle (the whole layout survives, the model paints it) |
| `trail.mp4` | where the ball and the nearest players were a moment ago | any | motion that a prompt cannot say |
| `topdown.mp4` | the tactical map from above | 3D | tactics and overlays |
| `trajectories.json` | point tracks (pixels and 0..1, per frame, with a visibility flag) of the ball and the main players | any | trajectory-conditioned models (convert to the model's own format) |
| `skeletons.json` | the tracking itself in this clip's frames and pixels: 17 joints, box, team, id per person | any | the verifier; your own conditioning code |
| `motion.json` | the **movement parameters** measured from the YOLO pose tracks: per player the speed in body heights per second, direction, gait (standing ... sprinting), whether they speed up or slow down, how complete the skeleton is; the ball's speed and direction; and the sentences written from them, with what the camera does | any | the prompt of LTX-2.5 (and `{movement}` for any generator) |
| `prompt.txt` `negative.txt` `caption.json` | the prompt written from the measured facts (shot size, how many players, which jerseys, how they move, whether the ball is in view); `caption.json` holds the facts | any | every model |
| `first_frame.png` `reference/` `source.mp4` | from the real footage: the first picture, one crop per main player, the real clip | `--video` | image-to-video, reference images, training |

The pose control has the body only: the tracker does not produce hands or faces, so a model invents them. People
under 20 px tall are not drawn in it (a model cannot use a dot); `skeletons.json` lists the people at least 12 px tall
and at least half inside the picture.

`--controls pose,proxy` writes only those; by default a pack has what the model can use and the data allows, and says
why when a control cannot be made (`depth` from a 2D log). `--png` also writes every control as a PNG sequence.

## Where the camera is: views

| `--view` | |
|---|---|
| `source` | the picture the tracking was made on, scaled to the model's shape (stretched when the shapes are close, otherwise cropped to fill it) |
| `follow[:ball\|group\|auto\|player:ID]` | a smoothed crop that follows the action and zooms to it, so few people fill the picture - the way to get usable skeletons out of a wide broadcast shot |
| `orbit[:ball\|group\|action\|player:ID]` | a virtual camera circling a target (3D tracking); `--orbit-radius`, `--elevation`, `--orbit-speed`, `--fov` |
| `chase[:...]` | a virtual camera behind the target, looking where it goes (3D) |
| `camera:<id>` | one of the rig's calibrated cameras (3D) |

Trails and the ball are mapped through the current camera, so a follow crop or a virtual camera keeps them in step with
the bodies.

## Which video models can use it

The clip geometry of each family is what its public release was trained on; `sportstrack aivideo models` lists it and
`--frames`, `--fps`, `--size` override it. **These numbers are from the public model descriptions, not from running the
models here - check the model card of the checkpoint you use** (frame rules, sizes and control inputs differ between
checkpoints and between the tools that wrap them).

| profile | clip | picture | takes | how a pack goes in |
|---|---|---|---|---|
| `wan-vace` | 81 frames (4n+1) at 16 fps | 832x480 or 1280x720 | pose, depth, boxes, proxy, trail | the control video as VACE's *source video* (with a "generate everything" mask); `reference/*.png` and `first_frame.png` as reference images; to keep part of a real clip, `source.mp4` as the source and mask what changes |
| `cogvideox-fun-control` | 49 frames at 8 fps | 720x480 | pose, depth | the control video next to the prompt (8 fps is coarse: expect a slow-motion look, or interpolate afterwards) |
| `ltx-video` | 121 frames (8n+1) at 24 fps | 768x512 or 704x480 (multiples of 32) | pose, depth (control LoRAs), proxy | control LoRA of the control you pass; without one, `proxy.mp4` in the video-to-video mode |
| `hunyuanvideo` | 129 frames at 24 fps | 1280x720 or 960x544 | proxy | video-to-video: `proxy.mp4` with a denoise of about 0.6-0.75 (no pose control in the base model; check the licence for your region) |
| `animatediff-sd15` | 16 frames at 8 fps | 768x512 or 512x512 | pose, depth, boxes | the OpenPose / depth ControlNets in an AnimateDiff workflow; long replays by overlapping windows |
| `restyle` | up to the service | 1280x720 | proxy | hosted video-to-video tools: upload `proxy.mp4`, describe the real thing in the prompt |
| `generic` | 97 frames at 24 fps | the source's shape, a multiple of 16 | everything | set `--frames`, `--fps`, `--size` for your model |

The same pack idea covers other kinds of model:

* **Pose-conditioned people animation** (MimicMotion, UniAnimate, Animate-Anyone-style): a reference image per
  player (`reference/player_*.png`) plus `pose.mp4` - a follow view on one player (`--view follow:player:ID`), or one run
  per player and a composite. These models were not tried here either.
* **Trajectory-conditioned** models: `trajectories.json` carries the point tracks; each model has its own input format,
  so you convert from this neutral one.
* **Image-to-video** with no control: `first_frame.png` and the prompt; the model decides the motion, so the tracking
  only helps in what the prompt says.

### How the control strength is usually set

A control video is a strong hint, not a command. Starting points (to tune by eye, not measurements): the tool's
default or about 0.8-1.0 for pose, 0.6-0.8 for depth, and a denoise of about 0.6-0.8 for a video-to-video restyle of
`proxy.mp4` - lower keeps more of the previs, higher gives the model more freedom.

## Fitting a model: training sets

If you may train on the footage (see [rights](#rights-likeness-and-labelling)), `pack --video play.mp4 --dataset
folder|jsonl|csv` arranges every clip as a training sample: the **real** clip cut to the model's length / rate / size,
its caption written from the measured facts, and its control videos, aligned frame for frame.

```bash
sportstrack aivideo pack out/play/tracking.jsonl --out out/train --model wan-vace --video play.mp4 \
    --sport football --view source --controls pose --auto 20 --dataset jsonl
```

| flavour | layout | for |
|---|---|---|
| `folder` | `<stem>.mp4` + `<stem>.txt` (+ `<stem>_pose.mp4`, ...) | trainers that read video + caption pairs |
| `jsonl` | `metadata.jsonl` with `file_name`, `prompt`, `control_pose`, ... | Hugging Face `videofolder` |
| `csv` | the same as `metadata.csv` | spreadsheets, custom loaders |

Two uses: **a control adapter** (LoRA) that makes a model follow this skeleton style on this kind of footage, or a
fine-tune of the base model on the sport. Because the controls are computed from the same clips, the pairs (video,
control, caption) are consistent by construction - but only as good as the tracking is. Training was not done here.

Practical notes: choose clips by suitability (`scan`, `--auto`); keep the real footage's frame rate when you can; a
caption that states only what was measured (and no names) teaches the model what the control means.

## Running a generator over a pack

Three ways to make the clips, all followed by the same chaining and stitching:

* `--engine local` - a model of `diffusers` on this machine's NVIDIA GPU, planned to fit the card's memory, with a step-down on
  out-of-memory (`sportstrack aivideo plan` shows the plan; `pack --for-gpu` makes clips the card can generate);
  `--family ltx-2.5` is LTX-2.5 with the skeletons as its reference video and the measured movement in its prompt
  ([LTX-2.5, driven by the tracking](gpu.md#ltx-25-driven-by-the-tracking));
* `--engine comfyui --workflow wf.json` - your own ComfyUI workflow, filled in per clip;
* `--cmd '...'` - a command of your own, below.

All of it, with the PyTorch build each GPU generation needs, is in [NVIDIA GPUs](gpu.md).

`sportstrack aivideo run PACK --cmd '...'` calls your command once per clip, in order, and stitches the results.
The command is split into arguments first (with `shlex`) and **never run through a shell**, so a prompt cannot inject
anything; the placeholders are filled in afterwards:

| placeholder | value |
|---|---|
| `{pose}` `{depth}` `{boxes}` `{proxy}` `{trail}` `{topdown}` | the control videos of the clip (a command that asks for one the pack lacks is refused before anything runs) |
| `{prompt}` `{prompt_file}` `{negative}` `{negative_file}` `{caption}` | the text, or the file it is in |
| `{first_frame}` | the first frame of the real footage for clip 0; for the next clips **the last frame of the previous result**, so the clips are chained |
| `{first_frame_index}` `{overlap}` | the frame of the clip that `{first_frame}` shows - 0 for the footage's, `overlap - 1` for a chained one (a model that can put an image on any frame should put it there) - and how many frames the clip shares with the one before |
| `{movement}` | the movement the tracking measured, as sentences: the players' speed, direction and gait, the ball, what the camera does (from `motion.json`; may be empty) - put it after the prompt |
| `{strength}` | how strictly a controlled model should follow the skeletons: 0.7 for a poorly tracked clip up to 1.0 for a complete one (from `{suitability}`, the clip's tracking quality 0..1) |
| `{seed}` `{frames}` `{fps}` `{width}` `{height}` `{index}` | numbers of the clip |
| `{trajectories}` `{skeletons}` `{motion}` `{source}` `{clip_dir}` | files of the clip |
| `{view}` | the pack's view (`source`, `follow`, `orbit:30` ...) |
| `{out}` | where the command must write the clip |

It must write a video of the clip's frame count and size (a different size is scaled; a different length is used as
far as it goes, with a warning). A clip that is already in `generated/` is kept (`--force` makes all again, so an interrupted run
resumes); a command that fails stops the run with the last lines of its output; `--timeout` limits one clip. Stitching
cross-fades the frames that neighbouring clips share and writes `replay_ai.mp4` with the label *AI-generated replay*
(`--badge` changes the text, `--no-badge` removes it - label it where you show it).

A wrapper for your model is a short script. This one is a skeleton: it parses what `run` passes and stops until you
connect a model.

```python
#!/usr/bin/env python
"""generate.py: called once per clip by `sportstrack aivideo run`. Connect your model where marked."""
import argparse

ap = argparse.ArgumentParser()
ap.add_argument("--control", required=True)
ap.add_argument("--prompt-file", required=True)
ap.add_argument("--first-frame")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--frames", type=int, required=True)
ap.add_argument("--width", type=int, required=True)
ap.add_argument("--height", type=int, required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()

prompt = open(a.prompt_file, encoding="utf-8").read().strip()
# --- connect your model here: give it the control video, the prompt, the seed and the first frame, and write
# --- exactly a.frames frames of a.width x a.height to a.out (an .mp4 file).
raise SystemExit("connect your model in generate.py")
```

A hosted service works the same way: the wrapper uploads `--control`, waits, downloads the result to `--out`.

### Continuity between clips

A model makes a clip at a time, so a long replay is made of clips that share a few frames (the profile's overlap; the
last clip is moved back to end with the span). `run` starts each clip from the last frame of the one before and
cross-fades the shared frames. This keeps the camera and the field steady; it does **not** keep a player's face or
exact jersey identical across clips - give the model `reference/player_*.png` where it takes reference images, and keep
clips short where it matters.

## Checking the result

```bash
sportstrack aivideo verify out/play_pack/clips/clip_000 out/play_pack/generated/gen_000.mp4
```

The same kind of pose detector the tracking was made with (YOLOv8-Pose, needs the `models` extra) is run on the
generated video and compared with the clip's `skeletons.json`: per frame the people are matched (Hungarian, by mean
joint distance relative to body height), and

* **recall** - the share of tracked people that the video has at about the right place,
* **precision** - the share of people in the video that the tracking knows (the rest are invented),
* **pck** - of the joints of matched people, the share within 10 % and 20 % of the body height,
* **score** - F1 of recall and precision scaled by the joint accuracy.

Use it to **choose between seeds** - generate a clip several times and keep the one that follows the data best - and to
see which view or control works for a model. It is not an absolute grade: it says nothing about whether the result
*looks* real, whether the jerseys are right or whether it is the same person as in the previous clip. `--stride N` looks
at every Nth frame, `--min-px` ignores small people, `--json` prints everything.

Reading the score: on the real broadcast clip the footage itself scored about 0.76 against its own tracking (the
tracking is cleaned and smoothed, the detector is another pass), the same footage mirrored or shifted by a second about
0.28, and an empty picture 0 - so a generated clip near 0.7 follows the data about as closely as the real video does.

## Limits you will meet

* **Many small people are the hard case.** Models place people badly when each is a few dozen pixels tall; a wide
  22-player shot is beyond what a control video can enforce. Use `--view follow` (or a virtual camera) so the few who
  matter fill the picture, make short clips, and use `proxy` + a restyle when the whole layout matters more than the
  limbs. These are expectations from how the models are described, not measured here.
* **The tracking bounds the result.** A model can only be as right as the skeletons: a dropped player is a missing
  player, a fragmented track is a player that changes shirt. Look at `suitability`, `scan`, and the contact sheets of
  the control videos before you spend GPU hours.
* **Broadcast footage has no field coordinates and no depth.** From a 2D log there is no `depth` or `topdown`; a pan
  or zoom of the real camera is in the pixels, not in a map.
* **The ball.** The stock detector often does not find a football on broadcast footage (see the README), and what it
  reports can be a glove, a helmet or a penalty flag. The ball track is cleaned but may be absent - then the prompt says
  nothing about a ball - or wrong: then the prompt, the `trail` control and `trajectories.json` repeat the mistake.
  Look at `caption.json` (`ball_visible_fraction`) and the previs, and use `--no-ball` to leave the ball out of the
  pictures and the prompt altogether.
* **Hands, faces, jersey numbers, text on the field** are not in the tracking and are invented by the model.
* **Identity across clips** is not preserved by any of this (see *Continuity*); neither is physical correctness of
  contact: two players who touch in the tracking may merge or separate in the video.
* **Cost and licence.** Video models need a GPU with a lot of memory or a paid service; their licences differ (some
  restrict use by region or by purpose).

## Rights, likeness and labelling

* **Say that it is AI-generated.** The stitched replay is labelled by default; the control videos carry a metadata
  comment (H.264 files), and `manifest.json` has `provenance.synthetic: true` with a note. Keep the label when you share it; a
  generated replay must not be passed off as footage of the event, and is no evidence of what happened.
* **The footage and its tracking.** A tracking log made from a broadcast is derived from the broadcaster's picture, and
  the first frames, references and source clips are crops of it. Use footage you have the right to use for this, and
  check the terms before you publish anything derived from it or train a model on it.
* **The models.** Licences differ (research-only, commercial with conditions, regional limits); the model's terms apply to
  what it makes.
* **People.** Reference images of players make a model produce *their likeness*. Do not use them to depict real people
  in situations they were not in; prompts contain no names for that reason.

## What was verified here, and what was not

**Checked** (`tests/test_aivideo_*.py`, a full run of the suite, and by hand):

* loading, cleaning and scoring of 2D and 3D logs; the renderers and the OpenPose palette; every view, including the
  virtual cameras (projection checked against the calibration); the pack, its manifest and the dataset layouts; the
  runner (placeholders, chaining, resume, failures, cross-fade arithmetic); the verifier's arithmetic with a stand-in
  detector; the command line, including inputs that cannot work;
* every control video has exactly the model's frame count, frame rate and size, and an H.264 stream where `ffmpeg` is
  present;
* **on a real 10-second broadcast clip** (the 854x480 NFL clip of the README, tracked with the project's tracker): the
  pose control laid over the cut of the real footage lines up with the real players; the previs shows the sampled jersey
  colours; the erratic ball track was cleaned; the verifier, with YOLOv8-Pose, scored the footage against its own
  tracking at about 0.76, a mirrored copy and a copy shifted by a second at about 0.28, and an empty picture at 0;
* on the simulated NFL-style play (3D): orbit, chase and calibrated views, depth and top-down controls.

**Not checked:**

* **running any video-generation model** - local or hosted. No pack was fed to Wan, CogVideoX, LTX-Video, HunyuanVideo,
  AnimateDiff or a hosted tool, so whether a given model *follows* these controls, at what strength, and how good the
  result looks is untested. The clip geometry and control inputs of each family are from public descriptions;
* training a control adapter or fine-tuning on a dataset made by `--dataset`;
* the verifier on generated video (it was run on real footage and altered copies of it);
* GPU use of anything: the bridge to NVIDIA GPUs ([NVIDIA GPUs](gpu.md)) is built and tested with stand-ins, and no model
  was loaded on a GPU.

## Reference

```
sportstrack aivideo models  [--json]
sportstrack aivideo scan    LOG [--model M] [--length S] [--speed X] [--top N] [--start T] [--end T] [--camera ID] [--rig FILE] [--sport S] [--json]
sportstrack aivideo pack    LOG --out DIR [--model M] [--frames N] [--fps F] [--size WxH] [--overlap N]
                            [--view V] [--controls pose,depth,...] [--auto N] [--speed X] [--max-clips N]
                            [--start T] [--end T] [--camera ID] [--rig FILE] [--sport S] [--style broadcast|cinematic|documentary|plain]
                            [--video FILE [--video-start S]] [--source-clips] [--dataset folder|csv|jsonl] [--png]
                            [--teams N] [--field-origin X,Y] [--orbit-radius M] [--elevation DEG] [--orbit-speed DEG/S] [--fov DEG]
                            [--short-prompt] [--no-clean] [--no-ball] [--seed N] [--codec auto|h264|mp4v]
sportstrack aivideo preview LOG --out FILE.mp4 [--kind proxy|pose|...] [--view V] [--size WxH] [--fps F] [--speed X] [--max-seconds S] [--badge TEXT | --no-badge] ...
sportstrack aivideo demo    --out DIR [--model M] [--view V] [--duration S] [--clips N] [--log-out FILE]
sportstrack aivideo run     PACK (--cmd 'COMMAND' | --engine local | --engine comfyui --workflow FILE) [--out FILE] [--force]
                            [--timeout S] [--badge TEXT | --no-badge]          (engine options: docs/gpu.md)
sportstrack aivideo plan    [PACK] [--family F] [--frames N --size WxH] [--gpu N] [--vram-gb X --cc 8.6 --ram-gb Y] [--json]
sportstrack aivideo comfy-check WORKFLOW [--server URL] [--offline] [--json]
sportstrack aivideo pack    ... --for-gpu [--family F] [--vram-gb X --cc 8.6]       (clips of a size this GPU can generate)
sportstrack aivideo verify  CLIP_DIR GENERATED.mp4 [--weights W] [--imgsz N] [--min-px PX] [--stride N] [--json]
```

Exit codes: `0` done; `2` the input cannot be used (bad option, a log that is not a tracking log, a view the data cannot
make, a video that cannot be opened); `1` a generator or the verifier failed.

A pack:

```
my_pack/
  README.md  RECIPE.md  manifest.json        what is here, how to use it with the model, everything in one file
  clips/clip_000/
    pose.mp4  depth.mp4  boxes.mp4  proxy.mp4  trail.mp4  topdown.mp4     (the ones asked for and possible)
    trajectories.json  skeletons.json  motion.json  prompt.txt  negative.txt  caption.json  clip.json
    first_frame.png  reference/player_*.png  source.mp4                    (with --video)
  dataset/                                   (with --dataset)
  generated/  gen_000.mp4  gen_000.log  last_000.png  run.json            (after `run`)
  replay_ai.mp4                              (after `run`)
```

From Python:

```python
from sportstrack.aivideo import load_scene, clean_scene
from sportstrack.aivideo.pack import PackOptions, build_pack
from sportstrack.aivideo.runner import run_pack
from sportstrack.aivideo.verify import verify_clip

scene = clean_scene(load_scene("out/play/tracking.jsonl", sport="football"))     # people, ball, times, picture size
build_pack("out/play/tracking.jsonl", "out/pack",
           PackOptions(model="wan-vace", view="follow", sport="football", video="play.mp4"))
run_pack("out/pack", "python generate.py --control {pose} --prompt-file {prompt_file} --out {out}")
verify_clip("out/pack/clips/clip_000", "out/pack/generated/gen_000.mp4")          # a dict with the scores
```

`PackOptions` has every option of `pack`; `verify_clip` takes `detect=` (any function from a picture to a list of
`Detection`) to use another pose detector; `run_pack` takes `runner=` to replace `subprocess.run`.
