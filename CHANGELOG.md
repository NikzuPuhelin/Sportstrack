# Changelog

## 0.6.0

Track a video file - people and the ball - into plain text, and the first run on real footage.

- **`sportstrack track-video`** (`sportstrack.clip`): reads every frame of a clip in order (nothing dropped, unlike
  `live`, which paces a file like a camera), tracks people (pose + BoT-SORT IDs) and the ball, detects shot cuts and
  resets the trackers at them, and writes `tracking.txt` (every parameter in a commented header - run, software
  versions, video + SHA-256, detector weights + SHA-256 and thresholds, the tracker's resolved parameters, ball-tracker
  parameters - then `[players]`, `[ball]` and `[ball_candidates]` tables), `tracking.jsonl`, `players.csv` (with the 17
  keypoints), `ball.csv`, `ball_candidates.csv`, `mot_players.txt`, `parameters.yaml`, `config.yaml`, `summary.json`,
  `report.txt` and an annotated `overlay.mp4` (re-encoded as H.264 when `ffmpeg` is available).
- **`sportstrack.clipio`**: the text format (`sportstrack-clip-text 1`) and `read_clip_text`, which returns the header
  sections and the tables as plain Python values.
- `--detections tracking.jsonl` re-uses an earlier run's detections (and player IDs) so the ball tracker can be
  re-tuned and everything re-rendered in seconds without the networks; the new header records the replay and carries
  over the original detector parameters. `--note "..."` writes reviewer remarks into the header and the report.
- **`BallTracker2D`** (`filtering.ball_tracker2d`): an image-space Kalman + Hungarian ball tracker for a small, noisy,
  fast object - gated by speed and time since the last sighting, merges duplicate boxes, bridges gaps (reported as
  `predicted`) for as long as the sightings behind a track justify, drops tracks that leave the picture, counts a
  sighting on a person's box or keypoints (gloves, helmets, boots) for little, and picks the primary ball with
  hysteresis. `Ball2D` and an optional `ball_tracks` list per camera in 2D log frames (additive: `log_version` is
  unchanged and older readers ignore it).
- 2D overlay: large ID tags in the camera's own colours, thin skeletons, raw ball detections with their scores, the
  tracked ball (solid when detected, dashed when predicted) with a trail that follows one track only, and a
  configurable label. `YoloPoseTracker.reset()` forgets the tracker state at a cut.
- **First run of the Ultralytics wrappers on real weights** (a 10-second NFL broadcast clip, CPU): they ran without
  code changes. Findings, recorded in the README: players mostly hold their IDs (72 IDs for at most 18 people; 16
  tracks carry 66 % of the detections), and the stock COCO `sports ball` class does not find the football - its
  steadiest track on the clip follows what is most likely a penalty flag. A better ball detector is the next step.

## 0.5.0

Tracking many targets at once, and proof that it works.

- **Track-first player fusion** (`fusion.mode: tracks`, the new default; `legacy` keeps the old
  per-frame fuser).  Every player is a Kalman track that is reprojected into every camera and
  matched to detections by pose agreement; views that disagree with the fused pose are shed;
  single-camera sightings still update a track (anisotropic: tight across the line of sight, loose
  along it); unseen players coast, flagged `predicted`, and keep their ID; lost tracks are
  re-identified; phantoms from degenerate (collinear) camera pairs are rejected by negative evidence;
  duplicate tracks and split clusters are merged.  Online jersey-colour **team clustering**
  (`fusion.team_clusters`).
- **Equipment**: per-observation covariance from the camera geometry, an interacting-multiple-model
  filter (rest / manoeuvre / ballistic flight), a **carry hold** (a ball that vanishes next to a player
  keeps its ID and follows them), a hold for stationary equipment, and a gate that widens when
  frames were dropped.
- **Evaluation** (`sportstrack.evaluation`): CLEAR-MOT, IDF1, per-identity coverage / purity, ID
  switches while in contact, jitter, impossible jumps and speed spikes; MOTChallenge and ground-truth
  JSON loaders; ground-truth-free diagnostics (possible ID swaps, fragmentation, identity churn,
  flicker, gaps).
- **Simulated NFL-style play** (`sportstrack.football`): 22 players and 2 officials with bodies in
  contact, a four-man pile-up, geometric occlusion, a snapped / thrown / caught / lost ball, a second
  ball, detector noise, and the local trackers' ID swaps - with exact ground truth.
- `sportstrack benchmark` (runs it through the whole pipeline, writes report / ground truth / log /
  annotated video) and `sportstrack evaluate` (scores any `tracking.jsonl` or MOTChallenge file, or
  checks it without ground truth; `--min-idf1`, `--max-id-switches`, ... for CI).
- **Clear IDs**: large team-coloured number tags above every player (stacked in a scrum), team rings
  on the ground, ghosted drawing for players nobody sees, ball tags that say whose hands it is hidden
  in; a live top-down **field map** in the GUI; `sportstrack live --demo --demo-scene football` and a
  scene picker in the GUI start dialog.
- **Camera chooser** in the GUI's Live page: any one camera at full size (`POST /api/session/focus`, `/live/focus.mjpg`), so every ID tag is readable; `LiveSession.set_focus`.
- Equipment gates widen with the time since an item was last seen, and a confirmed track that continues a lost one is stitched back to it - a thrown ball that moves 2 m between frames (a slow pipeline) keeps its ID instead of being reborn while the old track sits frozen as a ghost.
- Football demo uses its detectors' own appearance features (not a histogram of the stick-figure picture), keeps team labels stable (the smallest group is always the last) and plays once instead of ping-ponging.
- Track log schema 0.2.0: `predicted`, `team`, filtered root and velocity, `held_by`.
- Fixes: crash in the sub-frame corrector when a detection shared no confident keypoint with its
  history; batched DLT triangulation (about 3x faster fusion).

## 0.4.0

- **Graphical interface** (`sportstrack gui`): a local, offline-capable web app in a Nordic design
  (light *Snow* and dark *Polar night* themes, accent colours, speed units, density) with Live,
  Sessions, Replay, Cameras and Settings pages; responsive down to phones.
- **Replay**: recorded video beside speed / joint-angle charts, a top-down track map, per-player
  distance, top speed and averages, exact values at the playhead, events, keyboard control and
  downloads (log, summary, parameters, video, CSV).
- Personal settings: 21 tracking parameters editable in the GUI (validated like the CLI, applied to
  GUI-started sessions) and a configurable sessions folder.
- `sportstrack gui --app` (standalone window), `--install-launcher` (application-menu entry),
  `--host` with automatic access token for network use.
- Recording markers in `tracking.jsonl` locate each recorded take on the session timeline.
- Live-session hooks for front ends (`LiveOptions.frame_sinks` / `on_result`,
  `LiveSession.set_recording`, `FramePublisher`).
- Request hardening: Host / Origin / content-type checks, token mode, strict CSP, id-only file access.

## 0.3.0

- **Live capture on Linux** (`sportstrack live`): connected V4L2 cameras (or RTSP / video files)
  tracked in real time, with the tracking drawn over the live picture - 3D for a calibrated rig,
  2D per camera otherwise.
- Live picture in a desktop window and / or as an MJPEG stream for a browser; recordable (annotated
  mosaic at a constant frame rate, optional raw per-camera streams with timestamp files), switchable
  while running.
- **Tracking text log**: crash-safe JSON Lines `tracking.jsonl` (header with the tracking
  parameters, one line per frame) next to `config.yaml` and `summary.json`; read it back with
  `sportstrack log info|show|csv` or `sportstrack.export.TrackingLog`.
- `sportstrack devices` lists connected capture devices (VIDIOC_QUERYCAP, optional probe).
- Timestamp-based multi-camera synchronisation of free-running cameras onto one reference instant,
  feeding the existing sub-frame correction; automatic re-open of dead cameras.
- `--demo` virtual cameras exercise the whole live stack without hardware or models.
- Shared per-camera fan-out (`fanout.py`) with fault isolation for both pipelines; `export.formats`
  accepts `jsonl`.

## 0.2.0

- **Sub-frame synchronisation**: every camera's 2D keypoints (and unambiguous equipment boxes) are
  moved to the ideal reference instant before fusion (`ingest/subframe.py`,
  `sync.subframe_interpolation`).
- **Ballistic equipment tracking**: free-flying labels (`filtering.ballistic_labels`, default
  `sports ball`) use a gravity-aware Kalman model for more accurate gap bridging.
- **Concurrent per-camera inference** (`runtime.workers`) and **fault isolation**: a single
  camera failing a frame no longer aborts the run; `runtime.max_camera_failures` consecutive
  failures do.
- **ChArUco intrinsic calibration** (`calibrate_from_charuco`, `calibrate-intrinsics --board charuco`).
- **Automatic device selection** (CUDA, then MPS, then CPU) when `device` is unset.
- Config validation (`validate_config`), `-v/-vv` logging in the CLI, progress logs.
- Restored `configs/` (`default.yaml`, `rig.example.yaml`, tennis landmark example).
- Packaging: `pyproject.toml`, ruff configuration, GitHub Actions CI, `py.typed`.

## 0.1.0

- Initial working skeleton of the five-stage multi-camera tracking pipeline.
