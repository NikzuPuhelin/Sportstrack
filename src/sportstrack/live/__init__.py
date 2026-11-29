"""Live capture: connected cameras -> tracking over the live picture -> recordings + text log."""

from .capture import (
    CameraStream,
    CaptureOpenError,
    CaptureSettings,
    CvGrabber,
    FrameGrabber,
    LiveCapture,
    ProbeResult,
    Snapshot,
    probe_source,
)
from .devices import (
    CaptureDevice,
    SourceSpec,
    assign_camera_ids,
    list_capture_devices,
    parse_querycap,
    parse_source,
)
from .display import (
    DisplayUnavailable,
    FramePublisher,
    MjpegServer,
    WindowSink,
    compose_mosaic,
    draw_hud,
    stream_mjpeg,
)
from .output import LiveOverlay, OutputHub
from .pipeline2d import Live2DPipeline
from .record import (
    CfrVideoWriter,
    MemoryBudget,
    OverlayRecorder,
    RawRecorder,
    RecorderError,
    RecordingController,
)
from .rig import LiveCameraSpec, LiveRig, load_live_rig
from .session import LiveOptions, LiveSession, LiveStartError
from .source import LiveFrameSource
from .sourcelogs import SourceLogs, source_log_name
from .sources import (
    SavedSource,
    SourceError,
    SourceInfo,
    SourceRegistry,
    check_reachable,
    classify_target,
    mask_target,
    scan_cameras,
)

__all__ = [
    "CameraStream",
    "CaptureDevice",
    "CaptureOpenError",
    "CaptureSettings",
    "CfrVideoWriter",
    "CvGrabber",
    "DisplayUnavailable",
    "FrameGrabber",
    "FramePublisher",
    "Live2DPipeline",
    "LiveCameraSpec",
    "LiveCapture",
    "LiveFrameSource",
    "LiveOptions",
    "LiveOverlay",
    "LiveRig",
    "LiveSession",
    "LiveStartError",
    "MemoryBudget",
    "MjpegServer",
    "OutputHub",
    "OverlayRecorder",
    "ProbeResult",
    "RawRecorder",
    "RecorderError",
    "RecordingController",
    "SavedSource",
    "Snapshot",
    "SourceError",
    "SourceInfo",
    "SourceLogs",
    "SourceRegistry",
    "SourceSpec",
    "WindowSink",
    "assign_camera_ids",
    "check_reachable",
    "classify_target",
    "compose_mosaic",
    "draw_hud",
    "list_capture_devices",
    "load_live_rig",
    "mask_target",
    "parse_querycap",
    "parse_source",
    "probe_source",
    "scan_cameras",
    "source_log_name",
    "stream_mjpeg",
]
