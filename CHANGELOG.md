# Changelog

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
