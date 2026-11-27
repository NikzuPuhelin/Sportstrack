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
    OverlayRecorder,
    RawRecorder,
    RecorderError,
    RecordingController,
)
from .rig import LiveCameraSpec, LiveRig, load_live_rig
from .session import LiveOptions, LiveSession, LiveStartError
from .source import LiveFrameSource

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
    "MjpegServer",
    "OutputHub",
    "OverlayRecorder",
    "ProbeResult",
    "RawRecorder",
    "RecorderError",
    "RecordingController",
    "Snapshot",
    "SourceSpec",
    "WindowSink",
    "assign_camera_ids",
    "compose_mosaic",
    "draw_hud",
    "list_capture_devices",
    "load_live_rig",
    "parse_querycap",
    "parse_source",
    "probe_source",
    "stream_mjpeg",
]
