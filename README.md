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
configs/        default.yaml (spec values), rig.example.yaml, field_landmarks.tennis.example.json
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

Excluded from the MVP, as in the spec: custom model training, live RTMP/RTSP, markerless
auto-calibration, cloud/Web UI/auth.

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
