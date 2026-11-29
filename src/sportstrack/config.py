"""Typed pipeline configuration, loadable from YAML.

Every tunable called out in the MVP spec lives here with the spec's default, so
nothing is hard-coded inside the stages.  Unknown keys raise, so typos in a YAML
file fail loudly instead of silently using defaults.
"""

from __future__ import annotations

import dataclasses
import typing
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


class ConfigError(ValueError):
    pass


@dataclass
class PoseConfig:
    """Stage 3, Stream A: yolov8m-pose + BoT-SORT/ByteTrack."""

    weights: str = "yolov8m-pose.pt"
    tracker: str = "botsort.yaml"  # or "bytetrack.yaml"
    imgsz: int = 640
    person_conf_min: float = 0.25
    keypoint_conf_min: float = 0.5  # spec: purge keypoints below 0.5
    device: str | None = None  # None / "auto": CUDA, then Apple MPS, then CPU


@dataclass
class EquipmentConfig:
    """Stage 3, Stream B: dedicated high-resolution YOLOv8 (optionally SAHI-tiled)."""

    weights: str = "yolov8s.pt"  # swap for a fine-tuned checkpoint for non-COCO gear
    imgsz: int = 1280
    conf_min: float = 0.15  # small objects score low; tune per sport
    labels: list[str] = field(
        default_factory=lambda: [
            "sports ball",
            "tennis racket",
            "baseball bat",
            "skateboard",
            "surfboard",
            "skis",
        ]
    )
    # Look for objects on every Nth picture of a source (live 2D tracking).  The detector costs about as much as
    # the people tracking at its default size, so 2 gives roughly a third more tracked frames; the pictures it
    # skips are logged without an ``equipment`` entry (not "nothing found").
    every_n_frames: int = 1
    use_sahi: bool = False
    sahi_slice_size: int = 640
    sahi_overlap_ratio: float = 0.2
    device: str | None = None  # None / "auto": CUDA, then Apple MPS, then CPU


@dataclass
class SyncConfig:
    """Stage 1: temporal alignment onto one reference timeline."""

    target_fps: float | None = None  # None = use the first camera's fps
    # Correct each camera's 2D keypoints for its sub-frame sampling residual so every camera
    # describes the same instant before triangulation (needs >= 2 source frames of history).
    subframe_interpolation: bool = True
    subframe_max_alpha: float = 1.5  # clamp on the interpolation / extrapolation factor


@dataclass
class FusionConfig:
    """Stage 4: cross-camera association + triangulation."""

    epipolar_max_dist_m: float = 0.5  # spec: ray intersection distance < 0.5 m
    min_common_keypoints: int = 4
    min_views: int = 2
    kp_conf_min: float = 0.5
    reid_weight: float = 0.25  # weight of appearance distance vs. geometric distance
    reproj_outlier_px: float = 8.0  # drop a view whose reprojection error exceeds this
    equipment_epipolar_max_dist_m: float = 0.5
    equipment_pixel_noise_px: float = 2.0  # detector centre noise; sets each 3D point's covariance
    # Global-ID persistence
    id_vote_dist_m: float = 0.4  # a local-track-ID vote is rejected if the 3D jump exceeds this
    id_match_dist_m: float = 0.75  # base spatial gate for re-attaching an ID
    id_max_speed_mps: float = 8.0  # gate grows with time since the ID was last seen
    id_max_age_s: float = 2.0
    # --- track-first fusion (``mode: tracks``): follows each player with a motion model, so crowds,
    # contact and occlusion do not scramble identities.  ``legacy`` = per-frame clustering only.
    mode: str = "tracks"
    track_gate_bodies: float = 0.55  # max pose mismatch to accept a detection, in body heights
    track_appearance_weight: float = 0.5
    track_local_id_bonus: float = 0.12  # cost reduction when the camera's own tracker agrees
    track_accel_noise_mps2: float = 5.0  # horizontal manoeuvre noise of a player
    track_meas_noise_m: float = 0.07  # triangulated root accuracy
    # A single camera pins a player well across its line of sight (``track_mono_px`` pixels) and
    # poorly along it - the unknown body height decides - so a one-camera sighting is trusted
    # laterally and only loosely in depth (``track_mono_noise_m`` metres).
    track_mono_noise_m: float = 0.8
    track_mono_px: float = 4.0
    track_mono_penalty: float = 0.15  # cost added to a track that is only followed by one camera
    track_dup_dist_m: float = (
        0.3  # two tracks this close, never in one camera's view, are one person
    )
    track_dup_frames: int = 4
    track_confirm_hits: int = 2
    track_max_coast_s: float = 3.0  # keep predicting an unseen player this long
    track_reid_max_age_s: float = 12.0  # ... then remember it this long for re-identification
    track_max_speed_mps: float = 11.5  # no footballer is faster; used to reject impossible updates
    track_coast_tau_s: float = 1.0  # an unseen player's velocity decays with this time constant
    # A measurement further than this many sigma from the prediction (track + measurement
    # uncertainty, plus 15 cm) is a mis-association, not a manoeuvre ...
    track_gate_sigma: float = 4.0
    # ... and when the *prediction* was wrong (a coasting track re-acquired), a jump this large
    # (plus 3 sigma) restarts the filter instead of being smoothed into a bogus velocity.
    track_resync_m: float = 0.6
    # A new track is only accepted if its cameras agree: mean reprojection error of the seed cluster
    # must stay below max(track_seed_min_px, track_seed_reproj_frac * person height in pixels).
    track_seed_min_px: float = 3.0
    # Negative evidence: a player that cameras with a clear, unobstructed view keep not seeing is a
    # phantom (typically two collinear cameras agreeing on a point nobody is standing on).
    track_min_support: float = 0.3  # share of expected camera views that must find a track ...
    track_support_frames: int = 20  # ... measured over this many frames, else it is retired -
    track_phantom_life_ratio: float = (
        0.3  # ... unless it has earned trust: real players are seen by
    )
    # 70-90 % of the cameras that should see them over their life, phantoms by ~0-5 %
    # Teams: cluster the tracks' jersey-colour embeddings into this many groups (0 = off).  Use 2 for
    # two teams, 3 to give the officials a group of their own.
    team_clusters: int = 0
    track_mature_hits: int = 10  # a track needs this many updates before it may coast for long
    track_young_coast_s: float = 0.15  # ... until then it survives this long without a sighting
    track_view_outlier: float = 2.5  # a camera whose keypoints miss the fused pose by this many
    # times the limit above is looking at somebody else and is dropped
    track_seed_reproj_frac: float = 0.02


@dataclass
class FilterConfig:
    """Stage 4: jitter suppression."""

    # One-Euro on 3D skeleton keypoints. NOTE: ``beta`` is in 1/(signal units per second).
    # The paper's pixel-space values (~0.007) cause large lag on signals in *metres*, where
    # speeds are ~100x smaller.  These defaults are a starting point from a sweep on the
    # synthetic scene (see README "Tuning"): higher beta = less lag on clean detections, but
    # jitter leaks into velocities when detector noise is high.  Re-tune on real footage.
    one_euro_min_cutoff: float = 1.0
    one_euro_beta: float = 5.0
    one_euro_d_cutoff: float = 1.0
    one_euro_reset_s: float = 0.5
    # Kalman on equipment
    kalman_accel_noise_mps2: float = 30.0  # the "manoeuvring" model: carried, kicked, tackled
    kalman_meas_noise_m: float = 0.05  # used when an observation brings no covariance of its own
    # Interacting multiple models: a resting item is averaged hard, a manoeuvring one follows
    # closely, a ballistic one (``ballistic_labels``) flies under gravity.  ``imm: false`` = the
    # single model above.
    imm: bool = True
    kalman_accel_noise_rest_mps2: float = 1.0
    kalman_accel_noise_flight_mps2: float = 3.0
    imm_p_stay: float = 0.98
    # Ballistic gap-bridging: labels listed here are modelled as free-flying projectiles
    # (constant acceleration ``gravity_mps2`` along world -Z).  Rackets, bats and other gear
    # keep the plain constant-velocity model.  Set ``ballistic_labels: []`` to disable.
    ballistic_labels: list[str] = field(default_factory=lambda: ["sports ball"])
    gravity_mps2: float = 9.81
    tracker_gate_m: float = 1.5
    max_gap_frames: int = 5  # spec: bridge 2-5 frame detection gaps
    confirm_hits: int = 2
    # Carried equipment: a ball that vanishes right next to a player (tucked in an arm, buried in
    # a tackle) is assumed to travel with that player instead of being forgotten.
    carry_radius_m: float = 0.9  # how close to a player it must have been
    carry_rel_speed_mps: float = 5.0  # ... and moving with them (a thrown ball is not carried)
    carry_hold_s: float = 8.0  # how long a carried item is kept without a sighting
    carry_gate_m: float = 2.5  # re-acquisition radius grows to this while it is hidden
    # How fast equipment can move.  A gate tuned for 30 fps would lose a thrown ball at 10 fps
    # (2 m per frame), so every gate widens with the time since the item was last seen.
    equipment_max_speed_mps: float = 35.0
    # Resting equipment: a ball lying on the grass that stops being detected (too far, edge-on,
    # a shadow) is much more likely still there than gone, so a well-established stationary track
    # is kept for this long instead of ``max_gap_frames``.
    rest_speed_mps: float = 0.6
    rest_min_hits: int = 8
    rest_hold_s: float = 3.0


@dataclass
class KinematicsConfig:
    max_gap_s: float = 0.25  # no derivatives across longer gaps


@dataclass
class InteractionConfig:
    """Stage 5: player-to-equipment association (sport-specific; tune per sport)."""

    possession_radius_m: float = 0.30
    possession_min_frames: int = 3
    release_hysteresis: float = 1.5
    release_min_speed_mps: float = 3.0
    strike_radius_m: float = 1.0
    strike_delta_v_mps: float = 5.0
    strike_lookback_frames: int = 2
    strike_cooldown_s: float = 0.2


@dataclass
class ExportConfig:
    formats: list[str] = field(default_factory=lambda: ["json", "csv"])
    overlays: bool = True  # multi-view 2D debug videos
    viewer: str = "none"  # "none" | "rerun"
    rerun_spawn: bool = False  # open the viewer window (needs a display)


@dataclass
class RuntimeConfig:
    """Execution behaviour: concurrency, fault tolerance and progress reporting."""

    workers: int = 1  # per-camera inference threads (1 = sequential); torch releases the GIL
    # The precision the models run in: "auto" measures float32 against bfloat16 on this machine once and
    # keeps the faster (bfloat16 needs AMX / AVX512-BF16 and is 2-3x faster there), or force "fp32" / "bf16".
    precision: str = "auto"
    max_camera_failures: int = 30  # consecutive per-camera errors before the run aborts
    log_every_frames: int = 100  # progress log cadence (0 = never)


@dataclass
class LiveConfig:
    """Live capture sessions (``sportstrack live``)."""

    # Requested camera mode.  When a camera has a calibration its resolution is used instead.
    capture_width: int = 1280
    capture_height: int = 720
    capture_fps: float = 30.0
    fourcc: str = "MJPG"  # MJPG keeps several USB cameras within one bus's bandwidth
    buffer_frames: int = 8  # per-camera ring buffer used to find the frame nearest to a time
    # Synchronisation of free-running cameras onto one reference instant per output set.
    target_fps: float = 30.0  # cap on tracked sets per second
    max_skew_s: float = 0.040  # drop a camera from a set whose nearest frame is further away
    stale_after_s: float = 1.0  # camera silent for this long counts as offline
    reconnect_delay_s: float = 1.0
    startup_timeout_s: float = 15.0  # give up if too few cameras deliver frames within this
    startup_grace_s: float = 2.0  # once enough cameras deliver, wait this long for the others
    open_timeout_s: float = 8.0  # network streams: give up opening / reading after this
    # Sources that come and go: a session that follows the connected sources looks this often for
    # ones that connected, and lets go of one that has delivered nothing for ``retire_after_s``.
    source_poll_s: float = 1.0
    retire_after_s: float = 30.0
    # Display: "auto" = desktop window if possible, else the browser stream; or window/http/none.
    display: str = "auto"
    http_host: str = "127.0.0.1"  # set 0.0.0.0 to watch from another machine (no authentication!)
    http_port: int = 8080
    mosaic_tile_width: int = 640
    mosaic_max_width: int = 1920  # the picture is never wider: more cameras -> smaller tiles
    # Recording.
    record_overlay: bool = False  # annotated video of what is displayed
    record_raw: bool = False  # untouched per-camera video + timestamp files
    overlay_codec: str = "mp4v"
    raw_codec: str = "MJPG"
    raw_buffer_mb: int = 512  # memory all raw recorders together may hold for frames awaiting disk
    # A video file given as a source is tracked frame by frame - every frame, as fast as the tracker takes them,
    # in the video's own time, once through - and the session ends when the last file has been tracked.  Off:
    # a file stands in for a camera (paced at its frame rate, frames dropped when tracking is slower, looped).
    files_every_frame: bool = True
    # Pictures tracked at the same time in a 2D session: model copies that predict in parallel (what
    # keeps every core of a CPU busy).  0 = automatic: one per CPU core (at most 8), 1 on a GPU.
    inference_workers: int = 0
    # Every source writes its tracking data to a tracking file of its own (tracking_<source>.jsonl,
    # next to the session's tracking.jsonl which holds all of them).
    source_logs: bool = True


@dataclass
class Config:
    pose: PoseConfig = field(default_factory=PoseConfig)
    equipment: EquipmentConfig = field(default_factory=EquipmentConfig)
    sync: SyncConfig = field(default_factory=SyncConfig)
    fusion: FusionConfig = field(default_factory=FusionConfig)
    filtering: FilterConfig = field(default_factory=FilterConfig)
    kinematics: KinematicsConfig = field(default_factory=KinematicsConfig)
    interactions: InteractionConfig = field(default_factory=InteractionConfig)
    export: ExportConfig = field(default_factory=ExportConfig)
    runtime: RuntimeConfig = field(default_factory=RuntimeConfig)
    live: LiveConfig = field(default_factory=LiveConfig)

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


def _build(cls: type, data: Mapping[str, Any] | None, where: str) -> Any:
    data = {} if data is None else data
    if not isinstance(data, Mapping):
        raise ConfigError(f"{where}: expected a mapping, got {type(data).__name__}")
    known = {f.name for f in dataclasses.fields(cls)}
    unknown = sorted(set(data) - known)
    if unknown:
        raise ConfigError(f"{where}: unknown keys {unknown}; valid keys are {sorted(known)}")
    hints = typing.get_type_hints(cls)
    kwargs = {
        key: _build(hints[key], value, f"{where}.{key}")
        if dataclasses.is_dataclass(hints[key])
        else value
        for key, value in data.items()
    }
    return cls(**kwargs)


def validate_config(cfg: Config) -> Config:
    """Reject physically meaningless values early, with the offending key in the message."""
    checks = [
        (cfg.fusion.epipolar_max_dist_m > 0, "fusion.epipolar_max_dist_m must be > 0"),
        (cfg.fusion.min_views >= 2, "fusion.min_views must be >= 2 to triangulate"),
        (0.0 <= cfg.fusion.kp_conf_min <= 1.0, "fusion.kp_conf_min must be in [0, 1]"),
        (cfg.fusion.mode in {"tracks", "legacy"}, "fusion.mode must be tracks or legacy"),
        (cfg.fusion.track_gate_bodies > 0, "fusion.track_gate_bodies must be > 0"),
        (0 <= cfg.fusion.team_clusters <= 6, "fusion.team_clusters must be between 0 and 6"),
        (cfg.fusion.track_max_coast_s >= 0, "fusion.track_max_coast_s must be >= 0"),
        (cfg.fusion.reproj_outlier_px > 0, "fusion.reproj_outlier_px must be > 0"),
        (cfg.filtering.max_gap_frames >= 0, "filtering.max_gap_frames must be >= 0"),
        (cfg.filtering.confirm_hits >= 1, "filtering.confirm_hits must be >= 1"),
        (cfg.filtering.gravity_mps2 >= 0, "filtering.gravity_mps2 must be >= 0"),
        (cfg.kinematics.max_gap_s > 0, "kinematics.max_gap_s must be > 0"),
        (cfg.pose.imgsz > 0 and cfg.equipment.imgsz > 0, "imgsz values must be > 0"),
        (cfg.sync.subframe_max_alpha >= 1.0, "sync.subframe_max_alpha must be >= 1"),
        (cfg.live.target_fps > 0, "live.target_fps must be > 0"),
        (cfg.live.buffer_frames >= 2, "live.buffer_frames must be >= 2"),
        (cfg.live.max_skew_s > 0, "live.max_skew_s must be > 0"),
        (
            cfg.live.display in {"auto", "window", "http", "none"},
            "live.display must be auto / window / http / none",
        ),
        (0 <= cfg.live.http_port <= 65535, "live.http_port must be in 0..65535"),
        (cfg.live.mosaic_tile_width >= 64, "live.mosaic_tile_width must be >= 64"),
        (cfg.live.mosaic_max_width >= 320, "live.mosaic_max_width must be >= 320"),
        (cfg.live.raw_buffer_mb >= 16, "live.raw_buffer_mb must be >= 16"),
        (cfg.live.source_poll_s > 0, "live.source_poll_s must be > 0"),
        (cfg.runtime.workers >= 1, "runtime.workers must be >= 1"),
        (
            cfg.runtime.precision in {"auto", "fp32", "bf16"},
            "runtime.precision must be auto / fp32 / bf16",
        ),
        (cfg.live.inference_workers >= 0, "live.inference_workers must be >= 0 (0 = automatic)"),
        (cfg.equipment.every_n_frames >= 1, "equipment.every_n_frames must be >= 1"),
        (cfg.runtime.max_camera_failures >= 1, "runtime.max_camera_failures must be >= 1"),
        (
            set(cfg.export.formats) <= {"json", "csv", "jsonl"},
            "export.formats may only list json / csv / jsonl",
        ),
        (cfg.export.viewer in {"none", "rerun"}, "export.viewer must be 'none' or 'rerun'"),
    ]
    bad = [msg for ok, msg in checks if not ok]
    if bad:
        raise ConfigError("invalid configuration: " + "; ".join(bad))
    return cfg


def config_from_dict(data: Mapping[str, Any] | None) -> Config:
    return validate_config(_build(Config, data, "config"))


def load_config(path: str | Path | None = None) -> Config:
    """Load a YAML config; ``None`` returns the spec defaults."""
    if path is None:
        return Config()
    with open(path, encoding="utf-8") as fh:
        return config_from_dict(yaml.safe_load(fh))


def dump_config(cfg: Config) -> str:
    return yaml.safe_dump(cfg.to_dict(), sort_keys=False)
