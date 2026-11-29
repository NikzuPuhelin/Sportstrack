"""Personal settings of the GUI.

Two kinds of settings live here:

* **Session defaults** - what the *Start tracking* sheet pre-selects (source, cameras, rig file,
  recording options) and where sessions are stored.
* **Tracking parameters** - a curated set of pipeline settings (:data:`TUNABLES`) the Settings page
  edits as plain form controls.  They are stored as *overrides* of the defaults, validated through
  the same :func:`~sportstrack.config.validate_config` the CLI uses, and applied to every session
  started from the GUI.

Everything is saved as one small JSON file in the user's config directory
(``$XDG_CONFIG_HOME/replaymaster/gui.json``).  Look and feel (theme, accent colour, units) is a
per-browser preference and lives in the browser's local storage instead.
"""

from __future__ import annotations

import contextlib
import copy
import json
import logging
import math
import os
import threading
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..backend import paths
from ..config import Config, ConfigError, validate_config
from ..live.sources import SavedSource

logger = logging.getLogger(__name__)

APP_DIR = "replaymaster"


def config_dir() -> Path:
    """Saved settings: ``REPLAYMASTER_CONFIG_DIR``, else ``$XDG_CONFIG_HOME/replaymaster``."""
    return paths.config_dir()


def cache_dir() -> Path:
    """What can be rebuilt: ``REPLAYMASTER_CACHE_DIR``, else ``$XDG_CACHE_HOME/replaymaster``."""
    return paths.cache_dir()


# ----------------------------------------------------------------------------- tunables


@dataclass(frozen=True)
class Tunable:
    key: str  # dotted path into Config, e.g. "fusion.epipolar_max_dist_m"
    label: str
    group: str
    kind: str  # "number" | "int" | "bool" | "select" | "text"
    help: str = ""
    min: float | None = None
    max: float | None = None
    step: float | None = None
    options: tuple[Any, ...] = ()
    suggestions: tuple[str, ...] = ()  # for free-text fields (e.g. model weights)
    unit: str = ""


TUNABLES: tuple[Tunable, ...] = (
    # ------------------------------------------------------------------ cameras
    Tunable(
        "live.target_fps",
        "Tracking rate",
        "Cameras",
        "number",
        "Upper limit of tracked frame sets per second.",
        1,
        120,
        1,
        unit="fps",
    ),
    Tunable(
        "live.capture_width",
        "Capture width",
        "Cameras",
        "int",
        "Requested for uncalibrated cameras; calibrated cameras use their calibration size.",
        160,
        3840,
        16,
        unit="px",
    ),
    Tunable(
        "live.capture_height",
        "Capture height",
        "Cameras",
        "int",
        "See capture width.",
        120,
        2160,
        8,
        unit="px",
    ),
    Tunable(
        "live.capture_fps",
        "Camera frame rate",
        "Cameras",
        "number",
        "Frame rate requested from the camera.",
        5,
        120,
        1,
        unit="fps",
    ),
    Tunable(
        "live.fourcc",
        "Pixel format",
        "Cameras",
        "select",
        "MJPG keeps several USB cameras within one bus's bandwidth.",
        options=("MJPG", "YUYV"),
    ),
    Tunable(
        "live.files_every_frame",
        "Track every frame of video files",
        "Cameras",
        "bool",
        "A video file is tracked frame by frame - every frame, once through, in the video's own time - and "
        "the session ends when it is done. Off: it stands in for a camera (paced, frames dropped, looped).",
    ),
    Tunable(
        "live.source_logs",
        "Tracking file per source",
        "Cameras",
        "bool",
        "Every camera, stream and video file writes its tracking data to a file of its own "
        "(tracking_<source>.jsonl) next to the session's tracking.jsonl.",
    ),
    # ------------------------------------------------------------------ detection
    Tunable(
        "pose.weights",
        "Pose model",
        "Detection",
        "text",
        "Smaller models run faster; larger ones are more accurate.",
        suggestions=("yolov8n-pose.pt", "yolov8s-pose.pt", "yolov8m-pose.pt", "yolov8l-pose.pt"),
    ),
    Tunable(
        "pose.imgsz",
        "Pose input size",
        "Detection",
        "select",
        "Image size the pose model works at.",
        options=(320, 480, 640, 960, 1280),
        unit="px",
    ),
    Tunable(
        "pose.keypoint_conf_min",
        "Keypoint confidence",
        "Detection",
        "number",
        "Keypoints below this confidence are discarded.",
        0.05,
        0.95,
        0.05,
    ),
    Tunable(
        "equipment.weights",
        "Equipment model",
        "Detection",
        "text",
        "Detector for balls, rackets and other gear.",
        suggestions=("yolov8n.pt", "yolov8s.pt", "yolov8m.pt"),
    ),
    Tunable(
        "equipment.conf_min",
        "Equipment confidence",
        "Detection",
        "number",
        "Small, fast objects score low - lower this for balls.",
        0.02,
        0.9,
        0.01,
    ),
    Tunable(
        "equipment.every_n_frames",
        "Look for objects every",
        "Detection",
        "int",
        "Look for balls and rackets on every Nth picture of a source only: 2 tracks about a third more "
        "frames. The pictures skipped are logged without an object entry.",
        1,
        30,
        1,
        unit="pictures",
    ),
    Tunable(
        "equipment.use_sahi",
        "Tiled inference (SAHI)",
        "Detection",
        "bool",
        "Find small objects in wide shots; slower.",
    ),
    # ------------------------------------------------------------------ fusion & filtering
    Tunable(
        "fusion.epipolar_max_dist_m",
        "Association gate",
        "Fusion and filtering",
        "number",
        "Maximum distance between two cameras' rays for them to count as the same person.",
        0.05,
        2.0,
        0.05,
        unit="m",
    ),
    Tunable(
        "fusion.min_views",
        "Minimum views",
        "Fusion and filtering",
        "int",
        "Cameras needed to reconstruct a point in 3D.",
        2,
        6,
        1,
    ),
    Tunable(
        "filtering.one_euro_min_cutoff",
        "Smoothing",
        "Fusion and filtering",
        "number",
        "Lower = smoother skeletons, more lag.",
        0.1,
        5.0,
        0.1,
    ),
    Tunable(
        "filtering.one_euro_beta",
        "Smoothing speed response",
        "Fusion and filtering",
        "number",
        "Higher = less lag on fast movement, more jitter.",
        0.0,
        30.0,
        0.5,
    ),
    Tunable(
        "filtering.max_gap_frames",
        "Ball gap bridging",
        "Fusion and filtering",
        "int",
        "Frames a tracked object may go unseen before its track ends.",
        0,
        30,
        1,
        unit="frames",
    ),
    # ------------------------------------------------------------------ events
    Tunable(
        "interactions.possession_radius_m",
        "Possession radius",
        "Events",
        "number",
        "A player holds an object when a wrist or ankle is this close.",
        0.05,
        2.0,
        0.05,
        unit="m",
    ),
    Tunable(
        "interactions.strike_delta_v_mps",
        "Strike threshold",
        "Events",
        "number",
        "Speed change that counts as a strike.",
        0.5,
        30.0,
        0.5,
        unit="m/s",
    ),
    Tunable(
        "interactions.release_min_speed_mps",
        "Release speed",
        "Events",
        "number",
        "Minimum speed for a pass / throw / kick.",
        0.5,
        30.0,
        0.5,
        unit="m/s",
    ),
    # ------------------------------------------------------------------ performance
    Tunable(
        "live.inference_workers",
        "Pictures tracked at once",
        "Performance",
        "int",
        "How many pictures are processed at the same time (0 = automatic: one per CPU core, one on a GPU). "
        "This is what keeps every core busy.",
        0,
        16,
        1,
    ),
    Tunable(
        "runtime.precision",
        "Model precision",
        "Performance",
        "select",
        "Automatic measures float32 against bfloat16 once and keeps the faster; bfloat16 is 2-3x faster on "
        "CPUs with AMX / AVX512-BF16 and finds the same people.",
        options=("auto", "fp32", "bf16"),
    ),
    Tunable(
        "runtime.workers",
        "Detection threads (3D rigs)",
        "Performance",
        "int",
        "Cameras of a calibrated 3D rig processed in parallel. Usually worth raising with 3-4 cameras.",
        1,
        8,
        1,
    ),
    Tunable(
        "live.mosaic_tile_width",
        "Preview tile width",
        "Performance",
        "int",
        "Width of each camera in the live picture and recording.",
        160,
        1920,
        32,
        unit="px",
    ),
)
_BY_KEY = {t.key: t for t in TUNABLES}


def _get(cfg: Config, dotted: str) -> Any:
    obj: Any = cfg
    for part in dotted.split("."):
        obj = getattr(obj, part)
    return obj


def _set(cfg: Config, dotted: str, value: Any) -> None:
    *parents, leaf = dotted.split(".")
    obj: Any = cfg
    for part in parents:
        obj = getattr(obj, part)
    setattr(obj, leaf, value)


def coerce(t: Tunable, value: Any) -> Any:
    """Validate and convert a value from JSON for tunable ``t``; raises ``ValueError``."""
    if t.kind == "bool":
        if not isinstance(value, bool):
            raise ValueError(f"{t.label}: expected true or false")
        return value
    if t.kind in ("number", "int"):
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
        ):
            raise ValueError(f"{t.label}: expected a number")
        if t.kind == "int":
            if int(value) != value:
                raise ValueError(f"{t.label}: expected a whole number")
            value = int(value)
        else:
            value = float(value)
        if (t.min is not None and value < t.min) or (t.max is not None and value > t.max):
            raise ValueError(f"{t.label}: must be between {t.min:g} and {t.max:g}")
        return value
    if t.kind == "select":
        if value not in t.options:
            raise ValueError(f"{t.label}: choose one of {', '.join(map(str, t.options))}")
        return value
    if t.kind == "text":
        if not isinstance(value, str) or not value.strip() or len(value) > 300:
            raise ValueError(f"{t.label}: expected a non-empty text")
        return value.strip()
    raise ValueError(f"unknown kind {t.kind}")


def apply_overrides(cfg: Config, overrides: dict[str, Any]) -> Config:
    """Apply ``{dotted_key: value}`` overrides to ``cfg`` (in place) and validate the result."""
    for key, value in overrides.items():
        if key not in _BY_KEY:
            raise ValueError(f"unknown setting {key!r}")
        _set(cfg, key, coerce(_BY_KEY[key], value))
    try:
        validate_config(cfg)
    except ConfigError as exc:
        raise ValueError(str(exc)) from exc
    return cfg


def tunables_payload(overrides: dict[str, Any]) -> list[dict[str, Any]]:
    """Everything the Settings page needs to draw the tracking-parameter form."""
    defaults = Config()
    out = []
    for t in TUNABLES:
        default = _get(defaults, t.key)
        out.append(
            {
                "key": t.key, "label": t.label, "group": t.group, "kind": t.kind, "help": t.help,
                "min": t.min, "max": t.max, "step": t.step, "unit": t.unit,
                "options": list(t.options), "suggestions": list(t.suggestions),
                "default": default, "value": overrides.get(t.key, default),
                "modified": t.key in overrides and overrides[t.key] != default,
            }
        )  # fmt: skip
    return out


# ----------------------------------------------------------------------------- stored prefs


@dataclass
class StartDefaults:
    # demo | auto (everything connected, now and later) | sources (the ones chosen) | devices | rig
    source: str = "demo"
    devices: list[str] = field(default_factory=list)  # capture devices by path (older requests)
    sources: list[str] = field(default_factory=list)  # ids of the connected sources chosen
    follow: bool = True  # also take in sources that connect while the session runs
    rig: str = ""
    mode: str = "auto"  # auto | 3d | 2d
    record_overlay: bool = True
    record_raw: bool = False
    equipment: bool = True
    demo_cameras: int = 4
    demo_players: int = 2
    demo_scene: str = "walk"  # walk | football


_START_SOURCES = ("demo", "auto", "sources", "devices", "rig")
_MODES = ("auto", "3d", "2d")
_DEMO_SCENES = ("walk", "football")


def validate_start(data: dict[str, Any]) -> StartDefaults:
    """Check a session-start request / saved defaults; raises ``ValueError`` with a clear message."""
    d = StartDefaults()
    known = set(vars(d))
    unknown = sorted(set(data) - known)
    if unknown:
        raise ValueError(f"unknown start options {unknown}")
    for key, value in data.items():
        setattr(d, key, value)
    if d.source not in _START_SOURCES:
        raise ValueError(f"source must be one of {', '.join(_START_SOURCES)}")
    if d.mode not in _MODES:
        raise ValueError(f"mode must be one of {', '.join(_MODES)}")
    if d.demo_scene not in _DEMO_SCENES:
        raise ValueError(f"demo_scene must be one of {', '.join(_DEMO_SCENES)}")
    if not isinstance(d.devices, list) or not all(
        isinstance(x, str) and x.strip() for x in d.devices
    ):
        raise ValueError("devices must be a list of device names")
    if not isinstance(d.sources, list) or not all(
        isinstance(x, str) and x.strip() for x in d.sources
    ):
        raise ValueError("sources must be a list of source ids")
    if not isinstance(d.rig, str):
        raise ValueError("rig must be a path")
    for key in ("record_overlay", "record_raw", "equipment", "follow"):
        if not isinstance(getattr(d, key), bool):
            raise ValueError(f"{key} must be true or false")
    for key, lo, hi in (("demo_cameras", 2, 8), ("demo_players", 1, 6)):
        v = getattr(d, key)
        if isinstance(v, bool) or not isinstance(v, int) or not lo <= v <= hi:
            raise ValueError(f"{key} must be a whole number from {lo} to {hi}")
    if d.source == "devices" and not d.devices:
        raise ValueError("choose at least one camera")
    if d.source == "sources" and not d.sources:
        raise ValueError("choose at least one source")
    if d.source == "rig" and not d.rig.strip():
        raise ValueError("enter the path of a rig file")
    return d


class PrefsStore:
    """Thread-safe JSON-backed store of the GUI's personal settings."""

    VERSION = 1

    def __init__(self, path: Path | None = None, default_sessions_dir: Path | str | None = None):
        self.path = Path(path) if path else config_dir() / "gui.json"
        self._lock = threading.RLock()
        self._default_sessions = str(
            Path(default_sessions_dir or Path.cwd() / "out" / "live").resolve()
        )
        self._sessions_override: Path | None = None  # set by `sportstrack gui --sessions`
        self._data = self._defaults()
        self._load()

    def _defaults(self) -> dict[str, Any]:
        return {
            "version": self.VERSION,
            "sessions_dir": self._default_sessions,
            "start": vars(StartDefaults()).copy(),
            "tracking": {},
            "sources": [],  # saved streams / files; never sent to the browser (credentials)
        }

    def _load(self) -> None:
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return
        except (OSError, json.JSONDecodeError) as exc:
            logger.warning("settings file %s is unreadable (%s); using defaults", self.path, exc)
            with contextlib.suppress(OSError):
                self.path.replace(self.path.with_suffix(".json.bak"))
            return
        if not isinstance(raw, dict):
            return
        # Merge field by field so a half-valid file still keeps what is valid.
        if isinstance(raw.get("sessions_dir"), str) and raw["sessions_dir"].strip():
            self._data["sessions_dir"] = raw["sessions_dir"]
        if isinstance(raw.get("start"), dict):
            with contextlib.suppress(ValueError):
                self._data["start"] = vars(
                    validate_start({**self._data["start"], **raw["start"]})
                ).copy()
        if isinstance(raw.get("sources"), list):
            self._data["sources"] = [
                {"id": x["id"], "name": x["name"], "target": x["target"]}
                for x in raw["sources"]
                if isinstance(x, dict)
                and all(
                    isinstance(x.get(k), str) and x[k].strip() for k in ("id", "name", "target")
                )
            ]
        if isinstance(raw.get("tracking"), dict):
            good = {}
            for key, value in raw["tracking"].items():
                with contextlib.suppress(ValueError, KeyError):
                    good[key] = coerce(_BY_KEY[key], value)
            self._data["tracking"] = good

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".json.tmp")
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)  # may hold stream passwords
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(json.dumps(self._data, indent=2))
        os.replace(tmp, self.path)

    # ------------------------------------------------------------------ access
    def saved_sources(self) -> list[SavedSource]:
        """The streams and files that were added (see :class:`~sportstrack.live.SourceRegistry`)."""
        with self._lock:
            return [SavedSource(**x) for x in self._data["sources"]]

    def set_saved_sources(self, sources: Iterable[SavedSource]) -> None:
        with self._lock:
            self._data["sources"] = [x.to_dict() for x in sources]
            self._save()

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            data = copy.deepcopy(self._data)
            data.pop("sources", None)  # addresses may contain passwords: never leave the server
            data["sessions_dir_saved"] = data["sessions_dir"]
            data["sessions_dir"] = str(self.sessions_dir)
            data["sessions_dir_overridden"] = self._sessions_override is not None
            return data

    def override_sessions_dir(self, path: Path | str | None) -> None:
        """Use ``path`` as the sessions folder for this run only (not saved)."""
        with self._lock:
            self._sessions_override = Path(path).expanduser().resolve() if path else None

    @property
    def sessions_dir(self) -> Path:
        with self._lock:
            if self._sessions_override is not None:
                return self._sessions_override
            return Path(self._data["sessions_dir"]).expanduser()

    def update(self, patch: dict[str, Any]) -> dict[str, Any]:
        """Merge ``{"sessions_dir": ..., "start": {...}}``; raises ``ValueError`` if invalid."""
        with self._lock:
            unknown = sorted(set(patch) - {"sessions_dir", "start"})
            if unknown:
                raise ValueError(f"unknown settings {unknown}")
            new = copy.deepcopy(self._data)
            if "sessions_dir" in patch:
                value = patch["sessions_dir"]
                if not isinstance(value, str) or not value.strip():
                    raise ValueError("sessions_dir must be a folder path")
                new["sessions_dir"] = str(Path(value).expanduser())
            if "start" in patch:
                if not isinstance(patch["start"], dict):
                    raise ValueError("start must be an object")
                new["start"] = vars(validate_start({**new["start"], **patch["start"]})).copy()
            self._data = new
            self._save()
            return self.snapshot()

    def tracking_overrides(self) -> dict[str, Any]:
        with self._lock:
            return dict(self._data["tracking"])

    def set_tracking(self, values: dict[str, Any]) -> dict[str, Any]:
        """Set (or, with ``None``, reset) tracking parameters; the whole result is validated."""
        with self._lock:
            merged = dict(self._data["tracking"])
            for key, value in values.items():
                if key not in _BY_KEY:
                    raise ValueError(f"unknown setting {key!r}")
                if value is None:
                    merged.pop(key, None)
                else:
                    merged[key] = coerce(_BY_KEY[key], value)
            apply_overrides(Config(), merged)  # cross-field validation on a scratch config
            self._data["tracking"] = merged
            self._save()
            return dict(merged)

    def build_config(self, extra: dict[str, Any] | None = None) -> Config:
        """A fresh :class:`Config` = defaults + saved tracking overrides (+ one-off ``extra``)."""
        cfg = Config()
        cfg.export.overlays = False
        apply_overrides(cfg, {**self.tracking_overrides(), **(extra or {})})
        return cfg
