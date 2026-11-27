# sportstrack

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

## Quickstart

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
sportstrack live --demo                         # virtual cameras - no hardware, no models needed
sportstrack live                                # every connected camera, 2D tracking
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

**What you see.** All cameras are tiled into one picture with the tracking on top (in 3D mode the
reprojected skeletons coloured by Global ID, so an ID swap is a visible colour flip) and a status
bar (time, fps, cameras online, players, events). A camera that drops out shows "no signal" and
is re-opened automatically while the others keep running.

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
config.yaml        the tracking parameters (the complete pipeline configuration) in plain text
summary.json       frames, fps, per-stage timings, per-camera capture stats, recorded files
overlay_001.mp4    annotated recording (if recording)       players.csv ...   with --csv (3D)
```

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
* Several UVC webcams share USB bandwidth: use MJPG (the default), lower the resolution/fps, or
  spread cameras over different USB controllers. `--width/--height/--capture-fps/--fourcc` request
  a mode for uncalibrated cameras.
* For speed use a smaller model (`--pose-model yolov8n-pose.pt`) or `--no-equipment`.

**Verification status.** Tested with virtual cameras and with video files standing in for cameras
(they run through the *same* capture threads, synchronisation, overlay, recording and logging
code), including recording, the browser stream, restarts of dead cameras, crashes mid-log and
round-tripping the log. **Not verified here:** real V4L2 hardware (no camera was available), the
desktop window on a real display, and the YOLO models on live frames. Expect small fixes on first
contact with your particular cameras.

## Graphical interface

A calm, Nordic-styled interface for everything above: watch a live session, record it, replay it with
its data, check your cameras and tune the tracking - without touching a terminal after the first command.

```bash
sportstrack gui                      # opens http://localhost:8765 in your browser
sportstrack gui --app                # as a standalone window (Chromium-based browsers)
sportstrack gui --install-launcher   # adds ReplayMaster to your Linux application menu
```

<p align="center"><img src="docs/images/gui-live.png" alt="Live view: four cameras with the tracking drawn on top, camera health, players and events" width="860"></p>

| Page | What it is for |
|---|---|
| **Live** | The running session's picture with the tracking on top, tracking rate, camera health (fps, resolution, reconnects), players with live speeds and the event feed. Start (demo, connected cameras or a rig file), record on / off, stop. |
| **Sessions** | Everything you have recorded, with thumbnails, search and a 2D / 3D filter. |
| **Replay** | The recorded picture beside its data: play / scrub / step, speed and joint-angle charts with a playhead, a top-down **track map**, per-player distance / top speed / average, the exact values *at this moment*, events you can jump to, and downloads (log, summary, parameters, video, CSV tables). |
| **Cameras** | What Linux detects, a one-click check (resolution, measured fps) and still preview per device, permission hints, and rig-file validation. |
| **Settings** | Appearance, the tracking parameters, the sessions folder. |

<p align="center">
  <img src="docs/images/gui-replay.png" alt="Replay in the light theme" width="49%">
  <img src="docs/images/gui-replay-dark.png" alt="Replay in the dark theme" width="49%">
</p>

**Made personal.** *Snow* (light), *Polar night* (dark) or follow the system; accent colours *Fjord*, *Pine*,
*Frost*, *Amber* and *Lingonberry*; speeds in m/s, km/h or mph; comfortable or compact density. These are kept
in your browser. The 21 most useful **tracking parameters** (models, confidence, association gate, smoothing,
event thresholds, threads ...) are plain form controls, validated by the same rules as the CLI, saved on this
computer (`~/.config/replaymaster/gui.json`) and applied to every session you start from the GUI. Changed values
are marked and can be reset one by one.

<p align="center">
  <img src="docs/images/gui-start.png" alt="Start tracking dialog" width="32%">
  <img src="docs/images/gui-sessions.png" alt="Sessions page" width="32%">
  <img src="docs/images/gui-cameras.png" alt="Cameras page" width="32%">
</p>

**How Replay works.** A recorded take is located on the session timeline by a marker in `tracking.jsonl`, so the
video, the charts and the data stay in step. The server decodes the video and sends the frame for the current
time; analysis of the log (statistics, down-sampled chart series, an offset index for exact frame lookup) runs in
the background the first time a session is opened and is cached in `~/.cache/replaymaster`. Keyboard: `Space`
play / pause, `←` / `→` one frame (`Shift` = ten). *Top speed* is smoothed over 0.2 s so a single noisy frame
cannot set a record, and *distance* is measured on a 0.2 s grid, so keypoint jitter does not count as running.

**Remote and mobile.** It is a responsive web app, so it also works from a phone or tablet. Over SSH:
`ssh -L 8765:localhost:8765 user@the-computer`, then open `http://localhost:8765`. To serve your network
directly use `--host 0.0.0.0`: the server then generates an access token and prints a link containing it
(`--token` sets your own). By default it listens on `127.0.0.1` only.

**Safety.** The server uses only the standard library. Every request must name this machine in its `Host` header
(blocks DNS-rebinding), state-changing requests must be same-origin JSON (blocks other web pages in your browser
from starting sessions), only files inside the sessions folder are ever served - addressed by session id and plain file
name, never by path - and the page carries a strict Content-Security-Policy. The interface needs no internet access: the
typeface (Inter, SIL Open Font License, bundled with its licence) and every icon ship with it.

`--install-launcher` writes `~/.local/share/applications/replaymaster.desktop` and an icon (no root needed); the
launcher starts the window with `--app --quit-when-closed`, so closing the window also stops the server (unless
a session is still running).

**Verification status.** The back end is covered by unit and HTTP tests (settings, session library and analysis,
the session manager, request hardening, launcher), the front end by consistency checks, and the whole interface by
a Chromium end-to-end test (12 flows: personalisation, tracking parameters, device check, starting / recording /
stopping a session, sessions list, replay with video / charts / map / keyboard, 2D replay, small screens,
accessibility basics). It was exercised with the built-in demo sessions and simulated devices. **Not verified here:**
Firefox and Safari, real cameras, the YOLO models, `--app` mode on a real desktop and the generated launcher in an
actual application menu.

## Layout

```
src/sportstrack/
  config.py  rig.py  types.py  skeleton.py  pipeline.py  cli.py  synthetic.py
  ingest/       video_source, sync (flash/clap/offsets), subframe (sub-frame correction), preprocess (letterbox, SAHI tiles), multi_camera
  calibration/  camera (model, rays, projection), intrinsics (checkerboard + ChArUco), extrinsics
  detection/    base (Protocols), pose (YOLOv8-Pose), equipment (YOLOv8 / SAHI), reid (appearance), device (auto GPU)
  fusion/       epipolar, association (Hungarian + GlobalIdManager), triangulation (weighted DLT), player_/equipment_fusion
  filtering/    one_euro, kalman (3D const-velocity / ballistic), equipment_tracker (Kalman + Hungarian + gap bridging)
  kinematics/   metrics (angles, velocities), interactions (possession / strike / release)
  export/       schema, json_export (streaming), csv_export
  viz/          overlay2d (reprojection overlays), viewer3d (Rerun)
  bench/        timing (per-stage ms, FPS), metrics (MPJPE, ID switches)
  live/         devices (V4L2 discovery), capture (threads, ring buffers, reconnect), source (multi-camera sync),
                session (3D / 2D live pipelines), display (window, MJPEG), record (overlay + raw), rig, virtual (demo)
  export/tracklog.py   JSON Lines tracking log: writer + reader
  gui/          app (secure local server), manager (runs sessions), library (replay data), prefs (personal settings),
                launch (CLI + launcher), static/ (the Nordic front end: no framework, bundled Inter font)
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
* **Not run:** the Ultralytics and SAHI wrappers against real weights (no PyTorch/GPU here).
  Their *parsing* is tested against stand-ins shaped like Ultralytics `Results`; the calls to
  `YOLO.track` / `YOLO.predict` / `sahi.get_sliced_prediction` follow those libraries' documented
  APIs but are unexecuted. Expect to fix small API mismatches on first run.
* **No real footage:** nothing here says how accurate it is on actual athletes, lenses or
  lighting. Synthetic noise is Gaussian; real YOLO errors are not.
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
2. Players seen by a single camera are dropped (cannot be triangulated); a monocular fallback
   would keep them tracked through heavy occlusion.
3. Equipment position is the detection box centre — fine for balls, approximate for rackets /
   sticks / clubs (triangulate both ends of the box long-axis for orientation).
4. Ballistic gap-bridging assumes a Z-up world frame and free flight; a bounce inside a gap is
   not modelled. On the synthetic bouncing-ball scene it is neutral (2.5 -> 2.8 cm); its benefit
   is for real, mostly-airborne balls (`ballistic_labels: []` turns it off).
5. Replace the colour-histogram Re-ID with an OSNet/torchreid encoder for same-kit players.
6. Per-camera inference can run on threads (`runtime.workers`), but is not batched on the GPU;
   consider batching and TensorRT export for throughput.
7. One YOLO model instance is created per camera (Ultralytics keeps tracker state in the model);
   memory grows with camera count.
8. Open3D viewer, real-footage benchmark harness.

## Licensing note

Ultralytics YOLOv8 is released under AGPL-3.0 (commercial licences are sold separately). If this
becomes a product, review that before shipping. The detector wrappers sit behind Protocols, so a
differently licensed model can be substituted without touching the rest.
