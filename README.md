# Sportstrack

Tracks players and equipment from several cameras or from a video file, and gives you per-athlete 3D skeletons with
persistent IDs, speeds, events and the ball - in a web interface, as files, and as input for AI video models.
The Python package and the command are called **`sportstrack`**. [What it does, and how well it works](#what-it-does).

## Install

**On Windows** (64-bit Windows 10 1809 or 11): download `Sportstrack-<version>-x64.msi` from the
[releases](https://github.com/NikzuPuhelin/Sportstrack/releases) and open it - it contains everything (the program, its
own Python, the packages, the model files) and puts *Sportstrack* in the Start menu: **[docs/windows.md](docs/windows.md)**.
**On Windows Server**: `Sportstrack-Server-<version>-x64.zip` from the releases - extract it and double-click
`Install-SportstrackServer.cmd`: the backend as a service the network uses, firewall and access token included
([Windows Server](docs/windows.md#windows-server)). The steps below are for Linux.

**You need:** Linux (the main platform; [macOS](#other-systems) below), **Python 3.10 or newer** (the tests run on
3.10 - 3.13), `git`, and an internet connection for the install. **Optional:** an NVIDIA GPU (much faster tracking; needed
to generate AI video on this machine), USB or network cameras, `ffmpeg`.

Other ways: [Docker](#docker) - [by hand with pip](#by-hand-with-pip).

### 1. Get the code

```bash
git clone https://github.com/NikzuPuhelin/Sportstrack.git
cd Sportstrack
```

If the repository is private, git asks for your GitHub user name and a
[personal access token](https://github.com/settings/tokens) as the password - or clone over SSH:
`git@github.com:NikzuPuhelin/Sportstrack.git`.

### 2. Run the installer

```bash
./packaging/install.sh            # for you only: no root needed, a service that starts when you log in
sudo ./packaging/install.sh       # or for every user: a service that starts at boot
```

It takes a few minutes (PyTorch is the big download) and sets up, in this order: a Python environment of its own
(nothing is installed into your system Python), Sportstrack with the detection stack, the `sportstrack` command on your
`PATH`, a systemd service, the model files (about 72 MB, each one checked against a checksum) and a readiness check. Then it
starts the service and prints the address to open. With an NVIDIA GPU it installs the CUDA build of PyTorch that has
kernels for that GPU ([details](#nvidia-gpu)), otherwise the small CPU build (a few hundred MB). **Running it again is
how you update**: it keeps your settings, and it takes over an installation from before the project was renamed
(ReplayMaster): [what moves](docs/backend.md#upgrading-from-replaymaster).

Python or its `venv` module missing? Debian / Ubuntu: `sudo apt-get install -y python3 python3-venv` - Fedora / RHEL:
`sudo dnf install -y python3` - macOS: `brew install python@3.12`.

### 3. Check it and open it

```bash
sportstrack doctor                 # is this machine ready? every problem comes with the command that fixes it
sportstrack demo --out out/demo    # the whole pipeline on a synthetic scene: no camera, video or models needed
```

Open **http://localhost:8765** in a browser: the interface (Live, Sessions, Replay, Sources, Settings). No camera yet?
*Start tracking -> Demo -> Football play* runs a simulated play.

* **On a server?** Reach it with `ssh -L 8765:localhost:8765 you@the-server` and open the same address on your computer -
  or install with `--listen 0.0.0.0` ([options](#installer-options)): it then needs an access token (the installer makes
  it and prints a link) and speaks plain HTTP, so keep it on a trusted network, never straight on the internet
  ([security](docs/backend.md#security)).
* **`sportstrack: command not found`?** A user install puts the command in `~/.local/bin`: log in again (Debian / Ubuntu
  add that folder to your `PATH` at login), or add `export PATH="$HOME/.local/bin:$PATH"` to your shell profile, or run
  `~/.local/share/sportstrack/venv/bin/sportstrack`.

### Installer options

Add them to the installer command (`./packaging/install.sh --help` lists all of them). The service options (`--listen`,
`--port`, `--sessions`, `--autostart`) are written to the settings file the first time and kept on later runs: to change
them afterwards edit that file (`~/.config/sportstrack/sportstrack.env`; system install:
`/etc/sportstrack/sportstrack.env`) and restart the service (`systemctl --user restart sportstrack`; system install:
`sudo systemctl restart sportstrack`).

| You want | Add |
|---|---|
| to see what it would do, changing nothing | `--dry-run` |
| the CUDA build of PyTorch for your NVIDIA GPU (the default when `nvidia-smi` works) | `--gpu` |
| the small CPU build of PyTorch (the default when there is no NVIDIA GPU) | `--cpu` |
| to generate AI video on your GPU | `--video-models` (adds `diffusers` and friends; the video models download on first use, 5 - 50 GB) |
| the interface reachable from other computers | `--listen 0.0.0.0` (needs a token: made for you), and `--port N` for another port than 8765 |
| every connected camera and stream tracked by itself | `--autostart` |
| the recordings and tracking files ("sessions") somewhere else | `--sessions /big/disk/sessions` (default: `~/.local/share/sportstrack/sessions`; system install: `/var/lib/sportstrack/sessions`) |
| the command only, no service | `--no-service` |
| no detection models (the demo and replaying recordings still work) | `--without-models` |
| the model files from a folder or a mirror (no direct download) | `--weights-from /folder-or-https-mirror` |

### Docker

On a machine with Docker; nothing is installed on the host.

```bash
docker compose up -d --build        # builds the image (CPU PyTorch, model files included) and starts it
docker compose ps                   # "healthy" = ready
docker compose exec sportstrack sportstrack token --url --link-host localhost    # the link to open
docker compose down                 # stop
```

Port, network access, USB cameras and an NVIDIA GPU are settings in a `.env` file next to `docker-compose.yml`:
[docs/backend.md](docs/backend.md#docker).

### By hand with pip

For your own Python environment, for development, or where the installer does not run:

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install .                      # Sportstrack and its core dependencies (to develop: pip install -e ".[dev]")
sportstrack gpu --install          # prints the pip command for the PyTorch build that suits this machine: run it
pip install ".[models]"            # the detection models (Ultralytics, SAHI): needed for real footage and live tracking
sportstrack models fetch           # the model files, about 72 MB, each one checked against a checksum
sportstrack doctor                 # what is still missing, with the fix
sportstrack gui                    # opens http://localhost:8765  (no browser: sportstrack serve)
```

Other extras: `[viz]` (Rerun 3D viewer), `[gpu]` (AI video models: [docs/gpu.md](docs/gpu.md)), `[dev]` (pytest, ruff).
Without `[models]` the demo and the replay of recordings work, tracking real footage does not.

### NVIDIA GPU

```bash
sportstrack gpu                    # your GPUs, their generation, and whether the installed PyTorch can use them
sportstrack gpu --install          # the pip command for the PyTorch build that has kernels for them
```

Install PyTorch with *that* command, not a plain `pip install torch`: the default PyPI wheel is built for CUDA 13 and has
no kernels for GTX 9xx / 10xx, Titan V or V100 cards, and RTX 50-series cards need CUDA 12.8 or newer - and the failure
comes only at the first GPU operation (`no kernel image is available`). The installer does this for you. To generate **AI
video** on your GPU add `--video-models` to the installer (or `pip install ".[gpu]"` after PyTorch), then follow
[docs/gpu.md](docs/gpu.md): which model fits which card, ComfyUI, Docker, WSL2.

### Cameras (Linux)

USB cameras need access to `/dev/video*`: `sudo usermod -aG video $USER`, then log in again (the system service already
runs in the `video` group). `sportstrack devices --probe` lists what Linux sees; `sportstrack doctor` names a camera that is
connected but cannot be opened, with the fix. Network cameras (`rtsp://` ...) and video files need nothing: add them in
the interface (Sources). `ffmpeg` is optional: without it the annotated clips of `track-video` stay MPEG-4.

### Other systems

* **macOS** - the installer sets up the command and the model files and stops there (no systemd): start the interface with
  `sportstrack gui`. Capture from USB cameras (V4L2) is Linux-only. Not tested here.
* **Windows** - native: the installer ([docs/windows.md](docs/windows.md)); cameras through DirectShow, the background
  service as a Windows service. With pip (`py -m pip install .[models]`) it runs as well, for development and GPU
  acceleration. Built and tested with stand-ins on Linux; CI builds, installs and uses it on Windows.

### Update and uninstall

Use `sudo` for each of these if you installed for every user:

```bash
git pull && ./packaging/install.sh            # update; your settings are kept
./packaging/install.sh --uninstall            # removes the service and the Python environment; your sessions are never deleted
./packaging/install.sh --uninstall --purge    # ... and the settings, the access token, the models and the cache
```

### If something goes wrong

`sportstrack doctor` checks the machine and gives the fix for every problem. Then:

| Symptom | What to do |
|---|---|
| `sportstrack: command not found` | add `~/.local/bin` to your `PATH` (step 3) |
| the interface does not open | `systemctl --user status sportstrack` and `journalctl --user -u sportstrack -n 50` (system install: the same without `--user`) |
| a user service is not running after a reboot | `loginctl enable-linger $USER` |
| "address already in use" | another program has port 8765: stop it, or set `SPORTSTRACK_PORT=8800` in the settings file and restart the service (on a first install `--port 8800` does it) |
| the model files cannot be downloaded | copy them from another machine: `sportstrack models fetch --from /folder/with/the/files` |
| `ImportError: libGL.so.1` | `pip uninstall -y opencv-python opencv-python-headless && pip install opencv-python-headless` (the installer does this itself) |
| no camera, or "permission denied" | the `video` group, above |

Settings, security, health checks (`/healthz` and `/readyz`, for service managers, Docker and Kubernetes), offline installs
and more: **[docs/backend.md](docs/backend.md)**.

**Next:** [the interface](#graphical-interface) - [track a video file](#tracking-a-video-file-people-and-the-ball-every-frame) -
[live cameras](#live-capture-linux) - [AI replays](#ai-replays-tracking-data-for-video-generating-models) -
[what was verified, and what was not](#verification-status--read-this-before-trusting-numbers).

## What it does

Multi-camera 3D motion and equipment tracking — a working skeleton of the
**Sports AI Motion & Equipment Tracking MVP Specification**.

Synchronised camera feeds go in. Per-athlete 3D skeletons with persistent **Global Player IDs**,
3D equipment trajectories, joint angles, velocities in m/s and player-to-equipment events come out,
as JSON/CSV plus 2D debug overlays and a 3D viewport. No custom model training: it uses
pretrained YOLOv8-Pose (+ BoT-SORT/ByteTrack) and a YOLOv8 equipment detector.

```
Multi-camera video (30-60 FPS)
  │
  ▼ Stage 1  ingest/        sync offsets (genlock / flash / clap), dual-resolution preprocessing
  ▼ Stage 2  calibration/   calibrateCamera intrinsics + solvePnP extrinsics -> one metric world frame
  ▼ Stage 3  detection/     Stream A: pose + tracker IDs (640)  |  Stream B: equipment (1280 / SAHI)
  ▼ Stage 4  fusion/        epipolar ray gate (<0.5 m) + Re-ID -> Global IDs -> weighted DLT triangulation
     filtering/             One-Euro on keypoints, 3D Kalman on equipment (bridges 2-5 frame gaps)
  ▼ Stage 5  kinematics/    joint angles, angular & linear velocity, possession / strike / release events
     export/  viz/          JSON + CSV, 2D reprojection overlays, Rerun 3D viewport
```

## Quickstart (development)

```bash
pip install -e ".[dev]"            # core: numpy, scipy, opencv, pyyaml
pip install -e ".[viz]"            # optional: Rerun 3D viewport
pip install -e ".[models]"         # optional: ultralytics + sahi (needed for real footage)

pytest
sportstrack demo --out out/demo --viewer rerun
```

`sportstrack demo` runs the **entire pipeline on a synthetic scene** (4 calibrated cameras, two
players who cross paths, a bouncing ball, pixel noise, keypoint dropout, missed ball detections and
a simulated tracker ID swap) — no videos or model weights required. Output in `out/demo/`:
`tracking.json`, `players.csv`, `joint_angles.csv`, `equipment.csv`, `events.csv`,
`overlay_cam*.mp4`, `session.rrd` (open with `rerun out/demo/session.rrd`), `summary.json`.

Reference result on the synthetic scene (4 cameras, 0.7 px detector noise; no neural nets involved,
so this validates the geometry and logic, **not** real-world accuracy):

| metric | value |
|---|---|
| 3D keypoint error (MPJPE) | ~3 cm |
| ID switches (crossover + injected tracker swap) | 0 |
| ball position error / frames tracked | ~2 cm / 99 % |
| reprojection error | ~0.7 px |

## Many players at once: IDs that survive collisions

Crowds are where trackers lose people: bodies overlap, a camera's own tracker swaps two IDs, rays
from different players nearly intersect, and players vanish behind each other for seconds. The
default fusion (`fusion.mode: tracks`) therefore treats every player as a **track** with a motion
model instead of re-clustering detections from scratch every frame:

* each player is a Kalman track on the hip centre; every frame it is reprojected into every camera and
  the detections are assigned by *pose agreement* (Hungarian), so neighbours a metre apart stay apart;
* a camera whose keypoints do not fit the fused pose is dropped for that frame (its own tracker swapped
  two people); a single camera still updates a track - trusted across its line of sight, loose along it;
* a player nobody sees **coasts** (output flagged `predicted`) and keeps his ID; lost tracks are re-identified;
* a new ID needs several cameras to agree, and *phantoms* - two collinear cameras agreeing on a point nobody
  stands on - are rejected by the cameras that should see that spot and do not;
* equipment gets per-observation covariance from the camera geometry, an IMM filter (rest / manoeuvre /
  flight) and a **carry hold**: a ball that vanishes in a tackle keeps its ID and follows the player it was with;
* jersey colours are clustered online into teams (`fusion.team_clusters`).

`fusion.mode: legacy` keeps the original per-frame fuser for comparison.

**Clear IDs.** Overlays draw a large number tag in the team colour above every player (tags in a scrum are
stacked so none hides another), a team-coloured ring on the ground, a ghosted skeleton with a dashed ring for a
player nobody can see, and a ball tag that says whose hands a hidden ball is believed to be in. The GUI's Live
page adds a top-down **field map** (team dots with ID numbers, trails, balls). Try it without any hardware:
`sportstrack live --demo --demo-scene football` (or *Start tracking -> Demo -> Football play* in `sportstrack gui`; the play runs once and holds its last moment). In the GUI a camera chooser above the picture shows any one camera at full size so every ID tag is readable.

<p align="center"><img src="docs/images/football-ids.png" alt="One camera of the simulated play: every player has a team-coloured number tag and ground ring, tags in the scrum are stacked, the ball is tagged" width="860"></p>

<p align="center"><img src="docs/images/gui-live-football.png" alt="The GUI's Live page running the football demo: one camera at full size with team-coloured ID tags, a top-down field map with all 24 players and the balls, team legend, player list" width="860"></p>

### What it was tested on - and what that does and does not show

**The multi-camera benchmark uses no real footage.** A broadcast clip is one panning camera, which cannot exercise a
calibrated multi-camera 3D pipeline, and NFL footage is copyrighted. Instead
`sportstrack.football` simulates a play whose ground truth is exact to the centimetre: 22 players and 2 officials with
bodies in contact (a twist in the line closes to 0.4 m, 16 pairs come within 0.8 m), a four-man pile-up, a snapped,
thrown, caught and buried ball plus a second ball, geometric occlusion, keypoint noise / dropout / outliers / ghost
detections, and the cameras' own trackers swapping and resetting IDs hundreds of times.

```bash
sportstrack benchmark                  # 6 cameras, normal difficulty -> out/football/report.md, ground_truth.json, tracking.jsonl
sportstrack benchmark --video          # + football_ids.mp4 (one camera, full resolution, every ID readable) and a mosaic
sportstrack benchmark --difficulty hard --seed 2 --min-idf1 0.99 --max-id-switches 0     # exit code 1 if violated (CI)
```

Results, 9 s play, 6 cameras, 24 people (22 players + 2 officials) and 2 balls. *Clean* = an identity followed
>= 98 % of the time with no ID switch. Jitter is the RMS of the error after removing the motion (a stationary
person reads 0). Every row was run on the final code; `pytest tests/test_football_regression.py` is the gate.

| scene | MOTA | IDF1 | ID switches (in contact) | clean | worst coverage | jitter typ. | speed spikes | ghost frames | balls: MOTA / ID sw. / error |
|---|---|---|---|---|---|---|---|---|---|
| easy s0 | 100.0 % | 100.0 % | 0 (0) | 24/24 | 99.3 % | 1.5 cm | 0 | 0 | 99.6 % / 0 / 6.7 cm |
| normal s0 | 99.9 % | 100.0 % | 0 (0) | 24/24 | 100.0 % | 2.0 cm | 0 | 6 | 99.6 % / 0 / 6.7 cm |
| normal s1 | 99.7 % | 99.8 % | 0 (0) | 24/24 | 99.6 % | 2.1 cm | 0 | 19 | 99.4 % / 0 / 7.2 cm |
| normal s2 | 99.9 % | 100.0 % | 0 (0) | 24/24 | 100.0 % | 2.0 cm | 0 | 7 | 99.6 % / 0 / 6.7 cm |
| normal s3 | 100.0 % | 100.0 % | 0 (0) | 24/24 | 99.6 % | 2.0 cm | 0 | 0 | 99.6 % / 0 / 6.5 cm |
| hard s0 | 99.4 % | 99.7 % | 0 (0) | 24/24 | 99.6 % | 2.9 cm | 4 | 38 | 99.6 % / 0 / 6.9 cm |
| hard s1 | 99.5 % | 99.8 % | 0 (0) | 24/24 | 98.5 % | 3.1 cm | 5 | 22 | 99.4 % / 0 / 7.5 cm |
| hard s2 | 99.7 % | 99.8 % | 1 (1) | 23/24 | 99.3 % | 3.2 cm | 6 | 19 | 99.6 % / 0 / 7.0 cm |

The legacy per-frame fuser on the *same* normal / seed 0 play: MOTA 84.9 %, IDF1 73.1 %, **83 ID switches (70 while in contact) and 437 fragmentations**, only 1/24 identities clean (worst coverage 73 %), 6.7 cm typical / 16 cm worst jitter, 95 impossible jumps, 347 speed spikes, ball MOTA 90.9 % - and 1.0 fps against 15-17 fps for the track-first fuser.

The same play simulated at lower frame rates (7.5 / 10 / 15 / 30 fps, as a slow pipeline that drops frames would see it): people stay at MOTA >= 99.8 % with no ID switches at every rate, the ball at 97 / 98 / 99.3 / 99.6 % (a throw moves 2-3 m between frames at 7.5-10 fps; track stitching re-joins it).

Fewer cameras degrade it, as they must: with **4** cameras people are still perfect (MOTA 100 %, 24/24 clean) and the
ball 97 % (the touchline ball is seen by two cameras); with **3** the ball is mostly lost (50 %: it needs two
cameras) and one player buried in the pile is covered 76 % of the time (people MOTA 97.8 %).

**What this does not show.** It is a simulation: detector errors are Gaussian-plus-outliers, jerseys differ only by
colour, calibration is exact, and the cameras never move. The benchmark runs no neural network, so real
detectors, lens distortion, motion blur, identical kits and imperfect calibration are untested by it (one real
single-camera clip *was* tracked in 2D, with no ground truth - see
[Tracking a video file](#tracking-a-video-file-people-and-the-ball-every-frame)). Treat the numbers as a regression
gate and an upper bound, then measure your own footage as below.

### Checking your own footage

* **Calibrated multi-camera rig** (the real equivalent of the benchmark): run `sportstrack run` / `sportstrack live
  --rig`, then score the log against ground truth in metres (motion capture, surveyed marks, hand-annotated ground
  positions) written with `sportstrack.evaluation.save_ground_truth`:
  `sportstrack evaluate out/live/<session>/tracking.jsonl --gt ground_truth.json --min-idf1 0.95 --max-id-switches 0`
* **One camera, e.g. a broadcast clip** (2D; the identities are the camera's own tracker's):
  `sportstrack live --devices clip.mp4 --mode 2d`, then `sportstrack evaluate <log> --gt gt.txt` with a MOTChallenge
  `gt.txt` from any labelling tool (or `sportstrack evaluate result.txt --gt gt.txt` to score another tracker's output).
* **No labels at all**: `sportstrack evaluate tracking.jsonl` lists *suspects* - possible ID swaps (two tracks touch,
  then each continues as the other was heading), possible fragmentation (a track ends and another begins nearby),
  *identity churn* (IDs handed out beyond the number present at once), short-lived flicker, gaps, impossible jumps and
  jitter - with timestamps to look up in the video. Suspects are places to look, not proof; on the legacy tracker's
  output for the play above it reports (on a 4-second, 4-camera cut) 41 IDs handed out for 24 people, 3 possible swaps, 11 flickers, 37 tracks with gaps and 34 impossible jumps, on the track-first output none.

## Tracking a video file: people and the ball, every frame

`sportstrack live --devices clip.mp4` treats a file like a camera - paced in real time, frames dropped when the
tracker is slow. To *analyse a clip* use `track-video`, which reads every frame in order:

```bash
pip install -e ".[models]"        # Ultralytics / PyTorch (CPU is fine for a short clip)
sportstrack track-video play.mp4 --out out/play \
    --pose-model yolov8m-pose.pt --ball-model yolov8x.pt --ball-conf 0.03
```

People are YOLOv8-Pose detections linked by BoT-SORT (with its camera-motion compensation) into persistent IDs; the
ball is a low-threshold detector whose sightings are linked by a constant-velocity Kalman tracker
(`filtering/ball_tracker2d.py`) that bridges short gaps (reported as `predicted`) and names the most convincing track the
*primary* ball. Everything is in **image pixels** (origin top-left): a panning broadcast camera has no field coordinates.
Shot cuts are detected and reset both trackers - IDs are never carried across a cut.

| file | contents |
|---|---|
| `tracking.txt` | **all parameters** in a commented header (run, software versions, video + SHA-256, detector weights + SHA-256 and thresholds, the tracker's resolved parameters, ball-tracker parameters, shot-cut threshold, coordinate conventions), then the `[players]`, `[ball]` and `[ball_candidates]` tables |
| `tracking.jsonl` | the full-fidelity log (keypoints, every detection, ball tracks); `sportstrack log show` / `evaluate` read it |
| `players.csv` `ball.csv` `ball_candidates.csv` | the same tables as CSV (`players.csv` adds the 17 keypoints) |
| `mot_players.txt` | players as MOTChallenge text, for `sportstrack evaluate` or any MOT tool |
| `parameters.yaml` `config.yaml` | the parameters as YAML; `config.yaml` is the pipeline part and can be passed back with `--config` |
| `summary.json` `report.txt` | what was found, ID-continuity diagnostics, ball coverage, timing |
| `overlay.mp4` | the video with ID tags, skeletons, raw ball detections, the ball track and its trail |

`tracking.txt` is meant to be read by people *and* programs: `#` lines are parameters and notes, a table starts at a
`[name]` line followed by its column names, values are separated by single spaces.

```python
from sportstrack.clipio import read_clip_text

data = read_clip_text("out/play/tracking.txt")
data["header"]["ball.tracker"]["gate_px"]        # 45
data["header"]["video"]["fps"]                    # 29.97
players = data["tables"]["players"]               # [{"frame": 0, "id": 1, "x1": 0.4, ..., "foot_x": 148.5}, ...]
ball = [r for r in data["tables"]["ball"] if r["primary"]]
```

`--note "..."` (repeatable) writes a remark into the header of `tracking.txt` and the report - use it to record what you
saw when you reviewed the result, so the data file carries its own caveats.

`--detections out/play/tracking.jsonl` re-uses the detections (and the player IDs) of an earlier run, so the ball tracker
(`--ball-min-score`, `--ball-gate`, `--ball-max-gap`, `--ball-confirm`) can be re-tuned and everything re-rendered in
seconds without running the networks again; the new header records that and carries over the original detector
parameters.

### What happened on a real NFL broadcast clip

One 10-second Seahawks-49ers clip (854 x 480, 29.97 fps, 300 frames, a panning and zooming camera with heavy motion
blur, no shot cuts), run on a 4-core CPU with `yolov8m-pose` at 960 px for people and `yolov8x` at 1280 px
(threshold 0.03) for the ball: 0.44 frames per second, 2.3 s per frame. There is **no ground truth**; what follows is
ground-truth-free diagnostics plus looking at the frames.

| | |
|---|---|
| people | 72 IDs for at most 18 people on screen. 16 tracks last 30 frames or more (66 % of the 1513 person detections), 28 last 15 or more (82 %); 44 are fragments under 15 frames (the same players after blur or a pile-up, spectators, officials). The diagnostics list 23 possible fragmentations, no possible ID swaps, no impossible jumps. The close-ups at the end (one to three people) hold one ID for up to 137 frames. |
| player-tracker settings tried | a 90-frame track memory instead of 30: 70 IDs, 20 fragmentations (a marginal gain); BoT-SORT's native re-identification: 81 IDs, 28 fragmentations (worse). The defaults stay. |
| ball | **the football is not tracked.** The stock COCO `sports ball` class gave 275 candidates in 168 frames; the ones checked by eye were gloves, helmets and shoes (close-ups), camera flashes and signs (stands), and a small white object that is thrown in from the bottom left, lands and lies still on the grass - most likely a **penalty flag**. The ball tracker follows that object from frame 101 to 149 (23 frames detected, the rest bridged or extrapolated). The football itself is plainly visible, large and blurred, at frames 173-174 at the left edge of the picture; the detector did not find it. |

So the pipeline runs end to end on real footage and produces the data, but the **ball needs a better detector**: a
YOLO fine-tuned on football (including blurred, held and in-flight balls) or a dedicated small-object model; the tracker
(`BallTracker2D`) is detector-agnostic. What the tracker adds today is housekeeping: duplicate boxes merged, sightings
on a person's box or keypoints counted for little (gloves, helmets, boots are the commonest false positives - at the
price that a *carried* ball is not reported), short tracks not extrapolated for long, tracks that leave the picture
dropped, and a primary ball with hysteresis. Output is honest about it: `state` says `detected` or `predicted`, the
raw candidates are kept in `ball_candidates`, and `--note` records the review.

## Using it on real footage

```bash
# 1. Intrinsics, per camera: photos of a checkerboard at varied poses/tilts
sportstrack calibrate-intrinsics --images "calib/cam1/*.jpg" --pattern 9x6 \
    --square-size 0.025 --out data/calibration/cam1_intrinsics.json

# 2. Extrinsics, per camera: >= 6 surveyed field landmarks (see configs/field_landmarks.tennis.example.json)
#    + their pixel positions in that camera.  Include some off-plane points (net post, goal post).
sportstrack calibrate-extrinsics --camera-id cam1 --intrinsics data/calibration/cam1_intrinsics.json \
    --landmarks data/field_landmarks.json --pixels data/cam1_pixels.json \
    --out data/calibration/cam1.json

# 3. Sync (skip if cameras are genlocked/PTP): film a flash or clap visible/audible to all cameras
sportstrack sync-offsets --videos data/cam1.mp4 data/cam2.mp4 --mode flash   # or --mode audio

# 4. Describe the rig (configs/rig.example.yaml), then run
sportstrack init-config --out configs/my.yaml
sportstrack run --rig configs/rig.yaml --config configs/my.yaml --out out/game1 -v
```

For a ChArUco board (tolerates partial occlusion) use
`calibrate-intrinsics --board charuco --pattern 7x5 --square-size 0.04 --marker-size 0.03 ...`
(`--pattern` counts *squares* for ChArUco, inner corners for a checkerboard).

Runtime behaviour is configured under `runtime:` - `workers` runs the cameras' detectors
concurrently, and a camera that errors on a frame contributes no detections for it rather than
killing the recording (it aborts only after `max_camera_failures` consecutive failures). The
inference device defaults to CUDA, then Apple MPS, then CPU.

`run` refuses to start if a video's resolution differs from its calibration's `image_size` — a
silent, very common source of garbage 3D.

## Live capture (Linux)

Track on cameras that are plugged in *right now*: the tracking is drawn over the live picture, the
picture can be recorded, and every tracked frame is written to a text file you can read later.

```bash
sportstrack devices --probe                     # which cameras does Linux see? (/dev/video*)
sportstrack sources                             # everything connected right now: cameras + the streams and files saved in the GUI
sportstrack live --demo                         # virtual cameras - no hardware, no models needed
sportstrack live --demo --demo-scene football   # 22 players + 2 officials in contact, a ball lost in a pile
sportstrack live                                # every connected camera, 2D tracking; cameras plugged in later join
sportstrack live --saved                        # ... plus the streams and files saved in the GUI
sportstrack live --devices /dev/video0 rtsp://10.0.0.5/live clip.mp4   # exactly these sources
sportstrack live --devices game.mp4             # a video file: every frame tracked once through, ends with the video
sportstrack live --rig configs/live_rig.yaml    # calibrated rig -> 3D tracking (Global IDs, m/s)
sportstrack live --record --record-raw          # also record the annotated view + raw streams
```

`live` with real cameras needs the detection models (`pip install -e ".[models]"`); `--demo` does not.
Stop with `Ctrl+C` (or `q` in the window): recordings and the log are finalised properly.

| You give | Mode | You get |
|---|---|---|
| nothing / `--devices /dev/video0 /dev/video2` | **2D** | per camera: pose + equipment boxes, camera-local track IDs, pixel coordinates, image-plane joint angles |
| `--rig rig.yaml` with a calibration for **every** camera (>= 2) | **3D** | Global player IDs, 3D skeletons in metres, velocities in m/s, joint angles, equipment tracks, strike / release / possession events |

A rig file (`configs/live_rig.example.yaml`) maps each camera id to a `device` (`/dev/videoN`, a
number, an `rtsp://` URL or a video file) and, for 3D, to its calibration JSON. For 3D the camera
is opened at the calibration's resolution, and a session refuses to start if a camera delivers
another size (a silent source of garbage 3D).

**Any number of sources - and only the connected ones.** A source is a V4L2 camera (`/dev/videoN`), a network
stream (`rtsp://`, `rtsps://`, `rtmp://`, `http://`, `https://`) or a video file. 2D tracking puts no limit on how
many you use at once, and only sources that are connected *right now* are listed, shown or tracked:

* **They come and go while tracking runs.** A source that connects - a camera plugged in, a stream that comes up, a
  file that appears - is taken into the running session; one that disappears loses its tile at once and is let go
  after `live.retire_after_s` (30 s). `--no-follow` keeps the sources the session started with. Whether a source is
  connected is checked cheaply (the file exists, a TCP connection is accepted), never by opening a stream that
  somebody else may be watching.
* **A network stream is live when it joins.** Opening a stream makes FFmpeg read ahead by about a second and hand
  that over in one burst; those stale frames are dropped, so the picture, the recorded timestamps and the measured
  frame rate describe what is happening now.
* **A video file is tracked frame by frame.** A file is not a camera: every frame of it is tracked, once through,
  as fast as the tracker takes them (never ahead of it, never dropping or repeating one), in the *video's own
  time* - the log, its `tracking_<source>.jsonl` and the annotated video all follow the video's clock - and the
  session ends by itself when the last frame of the last file has been tracked. A file next to cameras is tracked
  the same way while the cameras go on. `--files-like-cameras` (or *Track every frame of video files* off in
  Settings) gives the old behaviour: a file paced at its frame rate, frames dropped when tracking is slower,
  looped. Rig files (3D) keep their cameras paced and looped.
* **Cost grows slowly with the count.** The detection models are loaded once per weights file and shared by every
  camera - each camera still has its own tracker, so IDs never mix between cameras. Every source is read on its
  own thread and tracked as soon as its newest picture arrives, so a slow stream does not hold the others back
  (how the work is spread is under *Speed*, below). The picture keeps within
  `live.mosaic_max_width` (1920 px) by shrinking its tiles, and the raw recorders share one memory budget
  (`live.raw_buffer_mb`, 512 MB): past it a frame is left out of the *recording* - capture and tracking never wait.
* **Recording follows the set.** Every source gets its own raw file, with timestamps, from the moment it joins. The
  annotated video is one picture; when it changes size (a tile more or less) and stays that size for a second it
  continues in the next numbered file (`overlay_002.mp4`, ...) which begins exactly where the previous one ends, so the files
  together cover the whole session and Replay picks the right one for every moment. The log marks each source that
  joins or leaves (`{"type": "camera", "event": "added" | "removed" | "gone", ...}`).
* **3D stays a fixed rig.** Triangulation needs calibrated, synchronised cameras, so a `--rig` session keeps the
  cameras it was given.

**Speed.** Tracking people (YOLOv8m-pose + BoT-SORT) and objects (YOLOv8s at 1280 px) in every picture is a lot
of arithmetic, and `live` spends it so that as many pictures as possible are tracked:

* **bfloat16** (`runtime.precision`, default `auto`). On a CPU with AMX (recent Xeons) or AVX512-BF16 the detectors run
  in bfloat16, 3.0x faster for people and 3.3x for objects per picture, with no visible change in what they find
  (on 60 real frames 99.7 % of the people are found again, keypoints within about a pixel). `auto` uses it on AMX
  CPUs, measures once on AVX512-BF16-only ones and stays on float32 elsewhere; GPUs run in half precision.
* **One size per batch.** A batch of mixed picture sizes is padded to a square: two frames of different cameras
  cost 581 ms together and 391 ms one after the other (float32, this machine). Pictures are batched by size only.
* **Pictures in parallel** (`live.inference_workers`, default 0 = automatic: one per CPU core, one on a GPU). Several
  frame sets are predicted at the same time, each on a copy of the models and its share of the cores, while one
  thread takes the results in the order the frames were taken (trackers, log, picture). A worker takes the next set
  only when it is free, so it works on the newest pictures. The cores of a CPU scale far better across pictures
  than inside one.
* **Objects less often** (`equipment.every_n_frames`, `--equipment-every N`, default 1). The object detector costs
  more than the people tracking at its size; looking on every 2nd / 3rd picture only tracks 26 % / 42 % more
  frames. The pictures it skipped are logged without an `equipment` entry (not "nothing found") and the picture
  keeps showing what was found last.

Measured end to end, with the real weights, one 854x480 H.264 source per line, no display (tracked frames per
second; a 4-vCPU Intel Xeon with AMX - yours will differ):

| sources | 0.7.0 | now | |
|---|---|---|---|
| 1 | 1.9 | 10.0 | 5.6 from bfloat16 + one size per batch, the rest from running pictures in parallel |
| 2 | 2.1 (1.1 each) | 10.5 (5.3 each) | |
| 4 | 1.7 (0.4 each) | 9.4 (2.4 each) | the machine is the limit: all four cores are busy |
| 1, objects every 2nd / 3rd picture | | 11.7 / 13.2 | |

A whole 300-frame clip (every frame, one source): 300 of 300 frames tracked in 36 s. What a smaller input costs, on
that clip (people / objects found again relative to the default size - not against a ground truth): people at 512
px 1.8x faster but 79 % found again, at 448 px 2.1x / 84 %, at 320 px 2.5x / 71 %; objects at 960 px 1.7x faster but
21 % found again, at 640 px 2.7x / 18 %. The defaults stay where small people and small objects are still found;
`pose.imgsz`, `equipment.imgsz` and the model files are yours to trade.

**What you see.** All cameras are tiled into one picture with the tracking on top (in 3D mode the
reprojected skeletons coloured by Global ID, so an ID swap is a visible colour flip) and a status
bar (time, fps, cameras online, players, events). A camera that drops out leaves the picture (there is
no empty slot) and is re-opened automatically while the others keep running; it is back as soon as it delivers again.

* `--display window` - desktop window (`q`/`Esc` quit, `r` start/stop recording). Needs a desktop
  session and OpenCV with GUI support: replace `opencv-python-headless` by `opencv-python`.
* `--display http` - MJPEG stream plus a small control page, `http://localhost:8080/` (`--port`),
  so it also works headless / over SSH port-forwarding. It binds to localhost and has **no
  authentication**: use `--host 0.0.0.0` only on a network you trust.
* `--display auto` (default) - window if possible, otherwise the browser stream. `none` - neither.

**Recording.** `--record` records exactly what you see to `overlay_001.mp4` (a constant frame rate
written from the real capture timestamps, so the video's duration equals wall-clock time even when
the tracker only manages 12 fps). `--record-raw` additionally writes each camera's untouched stream
(`raw_<cam>_001.avi`) with `raw_<cam>_001.timestamps.txt`, one line per frame with its exact time
on the session timeline, for re-processing offline. Recording can be switched on and off while
running (window key `r`, or the **Record** button on the web page); each take is a new numbered file.

**The text log.** Each session gets its own folder, `out/live/<YYYYmmdd_HHMMSS>/`:

```
tracking.jsonl     every tracked frame, one JSON object per line, appended and flushed as it happens
tracking_<source>.jsonl   the same, for one source alone: every camera, stream and video file gets one
config.yaml        the tracking parameters (the complete pipeline configuration) in plain text
summary.json       frames, fps, per-stage timings, per-camera capture stats, recorded files
overlay_001.mp4    annotated recording (if recording)       players.csv ...   with --csv (3D)
```

**One tracking file per source.** By default every source - a camera, a stream or a video file, there from the
start or joined later - writes its tracking data to a tracking file of its own, `tracking_<source>.jsonl`, next to
the session's `tracking.jsonl` (which keeps holding all of them). It is a complete tracking log in the same format,
so everything below reads it too; its `frame_index` counts that source's own frames and `set_index` says which frame
of `tracking.jsonl` it is. The file is finished (with its `end` record) the moment the source leaves, and a source that
comes back continues in `tracking_<source>_2.jsonl`. Switch it off with `--no-source-logs` or in Settings
(*Tracking file per source*). Sessions with a calibrated rig (3D) write the session's `tracking.jsonl` only.

`tracking.jsonl` is plain text and crash-safe: line 1 is a header holding the tracking
parameters (configuration, cameras and their calibrations, units, keypoint / joint names), each
following line is a frame, and a final `end` line exists only if the session closed cleanly (a
killed session still leaves a fully readable file). Times are seconds since the session started,
the same timeline as the raw recordings' timestamp files. In 3D a frame holds, per player:
Global ID, 17 keypoints in metres, per-keypoint confidence / views / reprojection error / velocity,
joint angles and angular velocities, root speed; per equipment track: position, velocity, whether
it was observed or predicted; plus events. Read it later with the CLI:

```bash
sportstrack log info out/live/20261127_160742/tracking.jsonl --config   # summary + parameters
sportstrack log show out/live/.../tracking.jsonl --frame 120 --player 1  # readable dump
sportstrack log csv  out/live/.../tracking.jsonl --out tables/           # players.csv, ...
```

or from Python / the shell:

```python
from sportstrack.export import TrackingLog

log = TrackingLog("out/live/20261127_160742/tracking.jsonl")
print(log.config["fusion"]["epipolar_max_dist_m"])        # the parameters it ran with
for frame in log.frames():                                 # 3D logs -> FrameResult objects
    for p in frame.players:                                # (2D logs: log.frames2d())
        print(frame.timestamp, p.global_id, p.root, p.joint_angles_deg["left_knee"])
```

```bash
jq -c 'select(.type=="frame") | {t: .timestamp_s, players: [.players[] | {id: .global_id, v: .root_speed_mps}]}' tracking.jsonl
```

**Synchronisation.** Free-running USB cameras are not genlocked. For every output set the session
takes the newest instant that *every* online camera has already reached, picks each camera's
buffered frame nearest to it, and reports the leftover offset as the sub-frame residual, which the
pipeline uses to move each camera's 2D detections exactly onto that instant before triangulating
(the same code path as offline files). A tracker slower than the cameras always receives the newest
frames, so latency stays bounded instead of growing. Frames are timestamped when they arrive in
software, so there is up to one frame period of unknown capture latency per camera; if a camera is
known to deliver late, set `latency_s` for it in the rig. `--workers N` runs the cameras' detectors
concurrently, which usually matters with 3-4 cameras.

**Practical notes.**

* `sportstrack devices` shows nodes only if you may open them; if it reports permission errors, add
  yourself to the `video` group (`sudo usermod -aG video $USER`, then log in again).
* A network stream that does not answer or stalls is given up after `live.open_timeout_s` (8 s, for opening and for
  reading) and tried again; saved streams that are not reachable are not listed until they are. RTSP uses TCP.
* Several UVC webcams share USB bandwidth: use MJPG (the default), lower the resolution/fps, or
  spread cameras over different USB controllers. `--width/--height/--capture-fps/--fourcc` request
  a mode for uncalibrated cameras.
* For speed use a smaller model (`--pose-model yolov8n-pose.pt`) or `--no-equipment`.

**Verification status.** Tested with virtual cameras and with video files standing in for cameras
(they run through the *same* capture threads, synchronisation, overlay, recording and logging
code), including recording, the browser stream, restarts of dead cameras, crashes mid-log and
round-tripping the log. **Run end to end with real inputs and real YOLOv8 weights (CPU):** a video file, an HTTP MJPEG stream and an
`rtsp://` stream (H.264 over TCP, served by a small RTSP relay of FFmpeg's packets; its address carried a
password) that came up while the file was being tracked - started, recorded (annotated + raw), tracked and replayed
through the GUI. A stream's tile appeared when it connected, disappeared when it went away and came back when it
did, the recording continued in new files at each change, and the password appeared nowhere but the file of saved
sources. A 10-second clip was also tracked frame by frame through the GUI backend: 300 of 300 frames in 36 s, the session
ending by itself, its tracking file, annotated video and replay all on the video's clock. The speed figures are under
*Speed* above; tracking rate, not capture, is the limit. **Not verified here:** real V4L2 hardware (no
camera was available), a physical IP camera (the RTSP test server asked for no authentication, did not offer UDP and
is nobody's firmware), and the desktop window on a real display. Expect small fixes on first contact with your
particular cameras.

## Graphical interface

A calm, Nordic-styled interface for everything above: watch a live session, record it, replay it with
its data, manage your cameras, streams and video files and tune the tracking - without touching a terminal after the first command.

```bash
sportstrack gui                      # opens http://localhost:8765 in your browser
sportstrack gui --app                # as a standalone window (Chromium-based browsers)
sportstrack gui --install-launcher   # adds Sportstrack to your Linux application menu
```

<p align="center"><img src="docs/images/gui-live.png" alt="Live view: four cameras with the tracking drawn on top, camera health, players and events" width="860"></p>

| Page | What it is for |
|---|---|
| **Live** | The running session's picture with the tracking on top, tracking rate, health of every source (fps, resolution, reconnects), a top-down **field map** of every tracked player (team colours, ID numbers, trails, balls, hidden players dashed), players with live speeds and the event feed. Start (demo - walking players or a football play -, the sources that are connected or a rig file), record on / off, **add or let go of a source while it runs**, stop. |
| **Sessions** | Everything you have recorded, with thumbnails, search and a 2D / 3D filter. |
| **Replay** | The recorded picture beside its data: play / scrub / step, speed and joint-angle charts with a playhead, a top-down **track map**, per-player distance / top speed / average, the exact values *at this moment*, events you can jump to, and downloads (log, summary, parameters, video, CSV tables). A recording that went on in several files (sources came and went) plays through as one. |
| **Sources** | Every camera, network stream and video file that is connected right now - and nothing that is not: a one-click check (resolution, measured fps) and still preview per source, permission hints, **Add stream or file**, forget a saved source, and rig-file validation. Cameras appear and disappear here by themselves as they are plugged in and out. |
| **Settings** | Appearance, the tracking parameters, the sessions folder. |

<p align="center">
  <img src="docs/images/gui-replay.png" alt="Replay in the light theme" width="49%">
  <img src="docs/images/gui-replay-dark.png" alt="Replay in the dark theme" width="49%">
</p>

**Made personal.** *Snow* (light), *Polar night* (dark) or follow the system; accent colours *Fjord*, *Pine*,
*Frost*, *Amber* and *Lingonberry*; speeds in m/s, km/h or mph; comfortable or compact density. These are kept
in your browser. The 26 most useful **tracking parameters** (models, confidence, association gate, smoothing,
event thresholds, threads ...) are plain form controls, validated by the same rules as the CLI, saved on this
computer (`~/.config/sportstrack/gui.json`) and applied to every session you start from the GUI. Changed values
are marked and can be reset one by one.

<p align="center">
  <img src="docs/images/gui-start.png" alt="Start tracking dialog" width="32%">
  <img src="docs/images/gui-sessions.png" alt="Sessions page" width="32%">
  <img src="docs/images/gui-sources.png" alt="Sources page" width="32%">
</p>

**Sources.** There is no limit on how many sources a session can use, and the GUI only ever shows the ones that are
connected: the Sources page, the start dialog (*Connected* is its default whenever something is connected), the live
picture and the camera bar list exactly those, and a stream that goes away or a camera that is unplugged
disappears from all of them by itself and comes back when it does. A session that is running takes in a source that
connects later (*Connected, not in this session* offers it with one click - or it joins automatically when the session
started in follow mode) and lets one go with one click. Streams and files you add are saved on this computer
(`~/.config/sportstrack/gui.json`, readable by you only) and kept out of every page, log and message: a password or token in a
stream address (`user:password@host`, `?password=...`, `?token=...`) is masked everywhere, and the saved
addresses are never sent to the browser. Settings has a switch to
list saved sources that are *not* connected, so they can be managed or removed.

**How Replay works.** A recorded take is located on the session timeline by a marker in `tracking.jsonl`, so the
video, the charts and the data stay in step. The server decodes the video and sends the frame for the current
time; analysis of the log (statistics, down-sampled chart series, an offset index for exact frame lookup) runs in
the background the first time a session is opened and is cached in `~/.cache/sportstrack`. When the recording went on in
a new file (the picture changed size because a source joined or left, or recording was switched off and on) every
file has its own marker and Replay takes each picture from the file that covers that moment. Keyboard: `Space`
play / pause, `←` / `→` one frame (`Shift` = ten). *Top speed* is smoothed over 0.2 s so a single noisy frame
cannot set a record, and *distance* is measured on a 0.2 s grid, so keypoint jitter does not count as running.

**Remote and mobile.** It is a responsive web app, so it also works from a phone or tablet. Over SSH:
`ssh -L 8765:localhost:8765 user@the-computer`, then open `http://localhost:8765`. To serve your network
directly use `--host 0.0.0.0`: the server then generates an access token and prints a link containing it
(`--token` sets your own). By default it listens on `127.0.0.1` only. To keep it running as a service - no browser,
a token that survives restarts, health endpoints for a service manager - install the backend
([docs/backend.md](docs/backend.md): `sportstrack serve`).

**Safety.** The server uses only the standard library. Every request must name this machine in its `Host` header
(blocks DNS-rebinding), state-changing requests must be same-origin JSON (blocks other web pages in your browser
from starting sessions), only files inside the sessions folder are ever served - addressed by session id and plain file
name, never by path - and the page carries a strict Content-Security-Policy. The interface needs no internet access: the
typeface (Inter, SIL Open Font License, bundled with its licence) and every icon ship with it.

`--install-launcher` writes `~/.local/share/applications/sportstrack.desktop` and an icon (no root needed); the
launcher starts the window with `--app --quit-when-closed`, so closing the window also stops the server (unless
a session is still running).

**Verification status.** The back end is covered by unit and HTTP tests (settings, session library and analysis,
the session manager, request hardening, launcher), the front end by consistency checks, and the whole interface by
a Chromium end-to-end test (16 steps: personalisation, tracking parameters, plugging cameras in and out, adding a
stream, starting / recording / stopping a session, taking a source into a running session and letting it go, sessions
list, replay with video / charts / map / keyboard, replay across several video files, 2D replay, small screens,
accessibility basics). It was exercised with the built-in demo sessions and simulated devices, and by hand with a real
video file and an HTTP stream through real YOLOv8 weights (the Live page, the Sources page and Replay, in Chromium).
**Not verified here:** Firefox and Safari, real cameras, RTSP, `--app` mode on a real desktop and the generated
launcher in an actual application menu.

## AI replays: tracking data for video-generating models

A video model can draw a replay, but it does not know what happened in your play. The tracking does - so
`sportstrack aivideo` turns it into what those models take as input and runs any generator you have over it:

```bash
sportstrack aivideo models                                   # model families: clip length, frame rate, size, controls
sportstrack aivideo demo --out out/ai_demo --model wan-vace  # a pack from the simulated play (no footage, no GPU)
sportstrack aivideo scan out/play/tracking.jsonl             # which stretches are tracked well enough?
sportstrack aivideo pack out/play/tracking.jsonl --out out/pack --model wan-vace --video play.mp4 --view follow
sportstrack aivideo run out/pack --cmd 'python generate.py --control {pose} --prompt-file {prompt_file} --out {out}'
sportstrack aivideo verify out/pack/clips/clip_000 out/pack/generated/gen_000.mp4   # did it follow the data?
```

A pack has, per clip, skeleton videos in the OpenPose palette, depth, boxes, a plain previs for video-to-video, trails,
point tracks, a prompt written from the measured facts, first frames and references - at the length, frame rate and
size of the model family (Wan VACE, CogVideoX-Fun, LTX-Video, HunyuanVideo, AnimateDiff, hosted restyle tools) - and
`--dataset` arranges the real clips and their controls as a training set. `run` chains the clips and stitches a
replay labelled *AI-generated*; `preview` makes the same replay straight from the tracking, with no AI, through a
follow crop or (from 3D tracking) a virtual orbit camera. **Not verified: running any video-generation model** (there
was no GPU where this was built, and the model hubs and hosted services were unreachable), so the recipes and model
defaults are starting points. Everything - the
pipeline, which model takes which control, training sets, limits, rights and labelling - is in
**[docs/ai-replay.md](docs/ai-replay.md)**.

**On an NVIDIA GPU** (any generation PyTorch still supports, from Maxwell - GTX 9xx - to Blackwell): `sportstrack gpu` says which PyTorch build runs on the card
(the default wheel has no kernels for GTX 9xx / 10xx, Titan V and V100), `sportstrack aivideo plan` which video model fits it and how
(precision, offloading, picture size), `aivideo pack ... --for-gpu` makes clips of a size it can generate, and
`aivideo run PACK --engine local` makes them (or `--engine comfyui --workflow wf.json` on a ComfyUI server). It steps down to a more
frugal plan if the card runs out of memory. **Built and tested with stand-ins, not run on a GPU** - see
**[docs/gpu.md](docs/gpu.md)**.

**LTX-2.5, driven by the tracking.** On a machine that can hold it (a 32 GB card or larger and about 72 GB of main memory),
`aivideo run PACK --engine local --family ltx-2.5` makes the clips with Lightricks' LTX-2.5 (distilled, 8 steps) and the Union
Control IC-LoRA, and the YOLO tracking steers it: the players' pose skeletons are the motion it follows, each player's measured
speed, direction and gait - and the ball's - go into the prompt (and into the pack's `motion.json`), how well a clip was tracked
sets how strictly its skeletons are followed, and each clip starts on the last frames of the one before. The weights are gated:
accept the licence on Hugging Face and log in first. **Not run on a GPU either** - see
[LTX-2.5](docs/gpu.md#ltx-25-driven-by-the-tracking).

## Layout

```
src/sportstrack/
  config.py  rig.py  types.py  skeleton.py  pipeline.py  cli.py  synthetic.py  football.py (NFL-style test play)
  ingest/       video_source, sync (flash/clap/offsets), subframe (sub-frame correction), preprocess (letterbox, SAHI tiles), multi_camera
  calibration/  camera (model, rays, projection), intrinsics (checkerboard + ChArUco), extrinsics
  detection/    base (Protocols), pose (YOLOv8-Pose), equipment (YOLOv8 / SAHI), reid (appearance), device (auto GPU),
                shared (one model for any number of cameras: per-camera trackers, batched inference)
  fusion/       epipolar, association (Hungarian + GlobalIdManager), triangulation (batched weighted DLT), player_fusion (legacy),
                track_fusion (track-first, default), equipment_fusion
  filtering/    one_euro, kalman (3D const-velocity / ballistic), imm (rest / manoeuvre / flight), player_kalman,
                equipment_tracker (Kalman + Hungarian + gap bridging + carry hold), ball_tracker2d (image-space ball)
  kinematics/   metrics (angles, velocities), interactions (possession / strike / release)
  export/       schema, json_export (streaming), csv_export
  viz/          overlay2d (reprojection overlays, ID tags), palette (team colours), viewer3d (Rerun)
  evaluation/   mot (CLEAR-MOT, IDF1), jitter, diagnostics (no ground truth), loaders (MOTChallenge, GT json, logs), benchmark, cli
  bench/        timing (per-stage ms, FPS), metrics (MPJPE, ID switches)
  system.py     what the machine is, per operating system: memory, CPU, rights, stop signals, ports, folders, the bundle
  live/         devices (V4L2 / DirectShow discovery), sources (cameras + streams + files: what is connected), capture (threads,
                ring buffers, reconnect, sources joining and leaving), source (multi-camera sync / independent 2D scheduling),
                session (3D / 2D live pipelines, add / remove / follow sources), display (window, MJPEG),
                output (the connected-only picture), record (overlay + raw), rig, virtual (demo)
  export/tracklog.py   JSON Lines tracking log: writer + reader
  clip.py  clipio.py   track-video: offline every-frame clip tracking, its text / CSV tables and the text-file reader
  gui/          app (secure local server), manager (runs sessions), library (replay data), prefs (personal settings,
                saved sources),
                launch (CLI + launcher), static/ (the Nordic front end: no framework, bundled Inter font)
  backend/      paths (standard folders, SPORTSTRACK_* settings), weights (verified model downloads), doctor (readiness
                checks), serve (headless server, access token, autostart), service (systemd), winservice (the Windows
                service), cli (serve, doctor, health, models, service, token)
  gpu/          NVIDIA GPUs: inventory (nvidia-smi / PyTorch), architecture table, which PyTorch build runs on them, probe, cli
  aivideo/engines/  families + planner (fit a model to a GPU's memory), the local engine (diffusers adapters), ComfyUI bridge, cli
  aivideo/      scene (load, clean, score 2D / 3D tracking), views (source, follow crop, virtual 3D cameras), render (pose, depth,
                boxes, proxy, trail, top-down control videos), profiles (clip geometry per model family), captions, appearance
                (jersey colours), pack (clips, manifest, datasets), runner (a generator per clip, stitching), verify (did the
                video follow the data?), preview, cli
packaging/      install.sh (installer + uninstaller), uninstall.sh;  windows/ (the MSI: build_msi.py, wixgen.py, Sportstrack.wxs,
                smoke-test.ps1; Build-Installer.cmd + build-installer.ps1, the one-click build; make_kit.py, the build
                kit; Install-SportstrackServer.cmd + .ps1 and server_bundle.py, the Windows Server installer);
                Dockerfile, docker-compose.yml, Makefile (top level)
configs/        default.yaml (spec values), rig.example.yaml, live_rig.example.yaml, field_landmarks.tennis.example.json
tests/          unit + end-to-end + real-video-file integration tests
```

Every collaborator is behind a small Protocol (`PoseTracker`, `EquipmentDetector`,
`AppearanceEncoder`, `FrameSource`, `Viewer3D`, `Exporter`) and injected into `TrackingPipeline`.
Swapping YOLO for another model, a TensorRT engine or a different viewer touches one class.

## Spec traceability

| Spec item | Where | Status |
|---|---|---|
| Temporal sync (genlock, flash/clap offsets) | `ingest/sync.py`, `multi_camera.py` | Implemented + tested. Genlock needs no code. |
| 30-60 FPS integrity, mixed-fps sampling | `SyncedVideoReader` | Implemented + tested |
| Sub-frame timestamp interpolation | `ingest/subframe.py` (uses `sync.interpolate_pose2d`) | Implemented + tested; poses are interpolated per local track ID, equipment only when a label is unambiguous in both frames |
| Dual-resolution preprocessing (640 / 1280 / SAHI) | `ingest/preprocess.py`, detector wrappers | Geometry tested; Ultralytics/SAHI do the actual resize/tiling |
| Intrinsics (`calibrateCamera`) | `calibration/intrinsics.py` | Checkerboard and ChArUco (`--board charuco`) implemented + tested against a synthetic ground-truth camera |
| Extrinsics (`solvePnP`, 6+ landmarks) | `calibration/extrinsics.py` | Implemented + tested (planar and non-planar) |
| Stream A: yolov8m-pose + BoT-SORT/ByteTrack, conf >= 0.5 | `detection/pose.py` | Result parsing tested; **live model not run** |
| Stream B: equipment at 1280 / SAHI, COCO classes | `detection/equipment.py` | Result parsing tested; **live model / SAHI not run** |
| Fine-tune fallback for non-COCO gear | `EquipmentConfig.weights` + `labels` | Config-only; no training code (200-500 frames, per spec) |
| Epipolar gate < 0.5 m + Re-ID, Global IDs | `fusion/epipolar.py`, `association.py` | Implemented + tested incl. ID swaps; Re-ID is a colour-histogram baseline |
| Confidence-weighted DLT triangulation | `fusion/triangulation.py` | Implemented (multi-view, outlier rejection), cross-checked vs `cv2.triangulatePoints` |
| 3D Kalman on equipment, gap bridging | `filtering/` | Implemented + tested; balls use a ballistic (gravity) model, other gear constant velocity |
| One-Euro on keypoints | `filtering/one_euro.py` | Implemented + tested (see Tuning) |
| Joint angles, angular velocity, m/s velocity | `kinematics/metrics.py` | Implemented + tested |
| Player-to-equipment 3D association | `kinematics/interactions.py` | Implemented; thresholds are sport-specific and untuned |
| JSON / CSV export with 3D coords + Global IDs | `export/` | Implemented + tested (schema in `export/schema.py`) |
| Multi-view 2D debug overlays | `viz/overlay2d.py` | Implemented |
| Interactive 3D viewport | `viz/viewer3d.py` (Rerun) | Implemented; Open3D not implemented |
| Benchmarking (FPS, 3D accuracy, ID stability) | `bench/`, `summary.json`, `SyntheticScorer` | Hooks only; needs real ground truth |

Excluded from the MVP, as in the spec: custom model training, RTMP ingest, markerless
auto-calibration, cloud / web product / auth. (Live capture from locally connected cameras is
supported - see above; the browser stream is a local viewer with no authentication.)

## Verification status — read this before trusting numbers

* **Tested (full suite passes, lint-clean):** all geometry, fusion, ID persistence, filtering, kinematics,
  event logic, export, config/rig handling, and the real-file path (video decode -> sync ->
  calibration JSON -> rig -> pipeline -> export) with fake detectors.
* **Run once on real weights:** the Ultralytics wrappers (`YOLO.track`, `YOLO.predict`) ran on a real 10-second
  broadcast clip (CPU, Ultralytics 8.4.220, YOLOv8m-pose / YOLOv8x) without code changes. **Not run:** the SAHI
  wrapper and anything on a GPU. Parsing is also tested against stand-ins shaped like Ultralytics `Results`.
* **One real clip, no ground truth:** the single-camera results below say what happens on that clip (players mostly
  hold their IDs, the stock ball detector does not find the football) and nothing about accuracy in general.
  Synthetic noise is Gaussian; real YOLO errors are not. The multi-target numbers above come from a simulated
  NFL-style play with exact ground truth, not from a real game.
* **AI video** (`sportstrack aivideo`): the control videos, packs, runner and verifier are tested and were run on a real
  clip and on the simulated play; **no video-generation model was run**, so how well any model follows a pack is
  untested (`docs/ai-replay.md`). The **NVIDIA GPU bridge** (`sportstrack gpu`, `--engine local | comfyui`) is tested with
  stand-ins (a fake model, a fake ComfyUI server, `diffusers`' source for the call signatures) and has **not been run on a GPU**
  (`docs/gpu.md`). So for **LTX-2.5**: its adapter and the movement analysis are tested (a stand-in pipeline, synthetic tracks,
  the `diffusers` 0.43 source); its weights were not downloaded and it has not been run.
* **Windows** (`docs/windows.md`): the Windows code paths (folders, DirectShow camera list, the service, the browser
  window) are tested with stand-ins on Linux, and the installer's payload was assembled from the Windows wheels there; the
  MSI itself is built, installed, used and removed by CI on a Windows machine - **not here**.
* **Throughput** in the demo excludes neural-net inference. Real FPS will be dominated by two YOLO
  passes per camera per frame.

## Tuning

* **One-Euro** (`filtering.one_euro_*`): `beta` multiplies signal *speed*, so it depends on units.
  The original paper's pixel-space values (~0.007) cause ~25 cm of lag on metre-valued signals.
  Sweep on the synthetic scene (position error / velocity RMSE):

  | min_cutoff | beta | 0.7 px noise | 2.0 px noise |
  |---|---|---|---|
  | 1.5 | 10 | 1.9 cm / 0.43 m/s | 3.6 cm / 1.24 m/s |
  | 1.0 | 5 (default) | 3.2 cm / 0.40 m/s | 4.0 cm / 1.01 m/s |
  | 1.0 | 3 | 4.8 cm / 0.40 m/s | 5.1 cm / 0.88 m/s |
  | 0.8 | 2 | 6.8 cm / 0.43 m/s | 6.9 cm / 0.78 m/s |

  Cleaner detections or faster motion (kicks, swings) -> raise `beta`. Noisier detections or
  jittery velocities -> lower it. Re-tune on real footage.
* **Interactions** (`interactions.*`): radii and speed thresholds depend on the sport (a held ball
  vs. a racket strike). STRIKE and RELEASE can fire together for a kick.
* **Association** (`fusion.*`): `epipolar_max_dist_m` (0.5 per spec), `reid_weight`,
  `id_vote_dist_m` (rejects a local-tracker ID swap when the 3D jump is implausible).

## Known limitations / next steps

1. Sub-frame correction extrapolates one step forward when the ideal instant lies after the
   sampled frame (the pipeline never looks ahead); a one-frame look-ahead buffer would make it
   pure interpolation at the cost of one frame of latency.
2. A player seen by one camera is tracked monocularly (ground-plane lift): fine laterally, loose in
   depth.  Two cameras on the same line as a group of players (two end-zone cameras) cannot tell them
   apart by epipolar geometry alone; the tracker leans on the other cameras, motion and negative
   evidence there, and a 3-camera rig degrades noticeably (see the benchmark table).
3. Equipment position is the detection box centre — fine for balls, approximate for rackets /
   sticks / clubs (triangulate both ends of the box long-axis for orientation).
4. Ballistic gap-bridging assumes a Z-up world frame and free flight; a bounce inside a gap is
   not modelled. On the synthetic bouncing-ball scene it is neutral (2.5 -> 2.8 cm); its benefit
   is for real, mostly-airborne balls (`ballistic_labels: []` turns it off).
5. Replace the colour-histogram Re-ID with an OSNet/torchreid encoder for same-kit players.
6. Live 2D inference shares one model between the cameras (checked for equal results against one model per camera on
   real weights) and runs several pictures at once on a CPU. On a GPU it batches the cameras of a set and runs in half
   precision - not tried here, no GPU was available. TensorRT, ONNX and OpenVINO exports are untried (they might
   be faster again). The tracker each camera gets from the shared model does no appearance re-identification
   (BoT-SORT with `with_reid` on falls back to one model per camera). Parallel pictures need the shared pose model.
   About a quarter of the CPU stays idle while the pictures wait for each other's Python code (the GIL); separate
   processes would take it back at the cost of a much bigger design.
7. Sources can join and leave a running 2D session, not a 3D rig (it needs its calibrated cameras). A video file is
   tracked frame by frame and ends with its last frame; its raw stream is not recorded again, and for 3D rigs files
   are still paced and looped.
8. Open3D viewer, real-footage benchmark harness.

## Licensing note

Ultralytics YOLOv8 is released under AGPL-3.0 (commercial licences are sold separately). If this
becomes a product, review that before shipping. The detector wrappers sit behind Protocols, so a
differently licensed model can be substituted without touching the rest.
