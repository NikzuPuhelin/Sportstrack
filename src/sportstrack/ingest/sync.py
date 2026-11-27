"""Stage 1: temporal synchronisation helpers.

Hardware genlock / PTP is the preferred way to synchronise cameras: it needs no code here
because the files arrive already aligned (use ``sync_offset_s: 0``).  Otherwise, a shared
physical event (flash or hand clap) recorded by every camera yields per-camera offsets.

Convention: ``camera_time = reference_time + offset`` so ``offset = event_cam - event_ref``.
"""

from __future__ import annotations

import subprocess
from collections.abc import Mapping
from pathlib import Path

import numpy as np

from .video_source import VideoSource


class SyncError(RuntimeError):
    pass


def offsets_from_event_times(
    event_times_s: Mapping[str, float], reference: str | None = None
) -> dict[str, float]:
    """Per-camera offsets from the time each camera saw the *same* sync event."""
    if not event_times_s:
        raise SyncError("no event times given")
    ref = reference or next(iter(event_times_s))
    if ref not in event_times_s:
        raise SyncError(f"reference camera {ref!r} has no event time")
    return {cam: float(t - event_times_s[ref]) for cam, t in event_times_s.items()}


# ----------------------------------------------------------------------------- flash (video)


def detect_flash_time(
    video_path: str | Path, search_seconds: float = 30.0, z_thresh: float = 6.0
) -> float:
    """Time (s) of the first large jump in mean luminance, e.g. a camera-flash sync marker."""
    with VideoSource(video_path) as src:
        n = min(src.frame_count, int(search_seconds * src.fps))
        lum = []
        for i in range(n):
            frame = src.read_at(i)
            if frame is None:
                break
            lum.append(float(frame.mean()))
        fps = src.fps
    if len(lum) < 3:
        raise SyncError(f"{video_path}: too few frames to look for a flash")
    d = np.diff(np.asarray(lum))
    med = np.median(d)
    mad = np.median(np.abs(d - med)) * 1.4826 + 1e-6
    z = (d - med) / mad
    idx = int(np.argmax(z))
    if z[idx] < z_thresh:
        raise SyncError(f"{video_path}: no flash found (peak z={z[idx]:.1f} < {z_thresh})")
    return (idx + 1) / fps  # diff[i] = lum[i+1] - lum[i]


# ----------------------------------------------------------------------------- clap (audio)


def find_audio_onset(
    samples: np.ndarray, sample_rate: int, window_ms: float = 2.0, rel_threshold: float = 0.3
) -> float:
    """Time (s) of the first energy burst reaching ``rel_threshold`` of the loudest burst."""
    x = np.asarray(samples, dtype=float)
    if x.ndim > 1:
        x = x.mean(axis=1)
    hop = max(1, int(sample_rate * window_ms / 1000.0))
    n = len(x) // hop
    if n < 2:
        raise SyncError("audio too short")
    env = np.sqrt((x[: n * hop].reshape(n, hop) ** 2).mean(axis=1))
    med = np.median(env)
    mad = np.median(np.abs(env - med)) * 1.4826
    thr = max(med + 8.0 * mad, rel_threshold * env.max())
    idx = int(np.argmax(env >= thr))
    if env[idx] < thr or env.max() <= 0:
        raise SyncError("no audio onset found")
    return idx * hop / sample_rate


def extract_audio(video_path: str | Path, seconds: float = 30.0, sample_rate: int = 48_000):
    """Mono float32 audio of the first ``seconds`` via the ``ffmpeg`` binary (must be on PATH)."""
    cmd = [
        "ffmpeg", "-v", "error", "-i", str(video_path), "-t", str(seconds),
        "-vn", "-ac", "1", "-ar", str(sample_rate), "-f", "s16le", "-",
    ]  # fmt: skip
    try:
        proc = subprocess.run(cmd, capture_output=True, check=True)
    except FileNotFoundError as e:
        raise SyncError("ffmpeg not found on PATH") from e
    except subprocess.CalledProcessError as e:
        raise SyncError(f"ffmpeg failed: {e.stderr.decode(errors='replace')[:300]}") from e
    pcm = np.frombuffer(proc.stdout, dtype=np.int16)
    if pcm.size == 0:
        raise SyncError(f"{video_path}: no audio track")
    return pcm.astype(np.float32) / 32768.0, sample_rate


def detect_clap_time(video_path: str | Path, search_seconds: float = 30.0) -> float:
    samples, sr = extract_audio(video_path, seconds=search_seconds)
    return find_audio_onset(samples, sr)


# ----------------------------------------------------------------------------- sub-frame


def interpolate_pose2d(kp_a: np.ndarray, kp_b: np.ndarray, alpha: float) -> np.ndarray:
    """Linear 2D keypoint interpolation between two consecutive frames (alpha in [0, 1]).

    Used to correct the sub-frame residual (``CameraFrame.sub_frame_residual``) so that all
    cameras describe the *same* instant before triangulation.  Confidence is the weaker of
    the two frames; a keypoint missing in either frame stays missing.
    """
    a = np.asarray(kp_a, dtype=float)
    b = np.asarray(kp_b, dtype=float)
    out = np.empty_like(a)
    out[:, :2] = (1.0 - alpha) * a[:, :2] + alpha * b[:, :2]
    both = (a[:, 2] > 0) & (b[:, 2] > 0)
    out[:, 2] = np.where(both, np.minimum(a[:, 2], b[:, 2]), 0.0)
    return out
