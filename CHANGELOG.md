# Changelog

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
