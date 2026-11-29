"""Discovery of connected video-capture devices on Linux (Video4Linux2).

Every webcam, USB capture card and CSI camera shows up as one or more ``/dev/videoN`` nodes.
A single USB webcam usually exposes *two* nodes (video + metadata), so a plain ``glob`` would
double-count cameras.  Each node is therefore asked what it can do with ``VIDIOC_QUERYCAP``
(the same call ``v4l2-ctl --info`` makes) and only nodes that can capture video frames are kept.

No third-party dependency is needed - just ``fcntl`` and ``struct`` from the standard library.
"""

from __future__ import annotations

import errno
import fcntl
import glob
import os
import re
import struct
from collections.abc import Callable, Iterable, Sequence
from dataclasses import asdict, dataclass
from urllib.parse import urlsplit

# <linux/videodev2.h>
VIDIOC_QUERYCAP = 0x80685600  # _IOR('V', 0, struct v4l2_capability); 104-byte struct
V4L2_CAP_VIDEO_CAPTURE = 0x00000001
V4L2_CAP_VIDEO_CAPTURE_MPLANE = 0x00001000
V4L2_CAP_STREAMING = 0x04000000
V4L2_CAP_DEVICE_CAPS = 0x80000000

_QUERYCAP = struct.Struct("=16s32s32sIII12x")
assert _QUERYCAP.size == 104

_VIDEO_NODE = re.compile(r"^/dev/video(\d+)$")


@dataclass(frozen=True)
class CaptureDevice:
    """One ``/dev/videoN`` node and what the kernel driver says about it."""

    path: str
    name: str  # human readable "card" string, e.g. "HD Pro Webcam C920"
    driver: str  # e.g. "uvcvideo"
    bus_info: str  # e.g. "usb-0000:00:14.0-2"
    can_capture: bool  # True if the node delivers video frames (not metadata / output only)
    streaming: bool = True  # supports the streaming I/O OpenCV needs
    error: str | None = None  # set when the node could not be queried (e.g. permissions)

    @property
    def index(self) -> int:
        m = _VIDEO_NODE.match(self.path)
        return int(m.group(1)) if m else -1

    @property
    def camera_id(self) -> str:
        """Default camera id used when no rig file names the camera: ``video0``, ``video2``..."""
        return os.path.basename(self.path)

    def to_dict(self) -> dict:
        return asdict(self)


def _c_string(raw: bytes) -> str:
    return raw.split(b"\0", 1)[0].decode("utf-8", errors="replace")


def parse_querycap(path: str, buf: bytes) -> CaptureDevice:
    """Decode a ``struct v4l2_capability`` buffer."""
    driver, card, bus, _version, capabilities, device_caps = _QUERYCAP.unpack(buf[:104])
    # Drivers that set V4L2_CAP_DEVICE_CAPS report this *node's* abilities there; the plain
    # ``capabilities`` field describes the whole physical device (video + metadata nodes).
    caps = device_caps if capabilities & V4L2_CAP_DEVICE_CAPS else capabilities
    return CaptureDevice(
        path=path,
        name=_c_string(card),
        driver=_c_string(driver),
        bus_info=_c_string(bus),
        can_capture=bool(caps & (V4L2_CAP_VIDEO_CAPTURE | V4L2_CAP_VIDEO_CAPTURE_MPLANE)),
        streaming=bool(caps & V4L2_CAP_STREAMING),
    )


def query_capabilities(path: str) -> bytes | None:
    """Raw ``VIDIOC_QUERYCAP`` answer for ``path``; ``None`` if it is not a V4L2 device.

    Raises ``PermissionError`` / ``OSError`` for nodes that exist but cannot be opened.
    """
    fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK)
    try:
        buf = bytearray(_QUERYCAP.size)
        try:
            fcntl.ioctl(fd, VIDIOC_QUERYCAP, buf, True)
        except OSError as e:
            if e.errno in (errno.ENOTTY, errno.EINVAL, errno.ENODEV):
                return None  # not a V4L2 node
            raise
        return bytes(buf)
    finally:
        os.close(fd)


def _sort_key(path: str) -> tuple[int, str]:
    m = _VIDEO_NODE.match(path)
    return (int(m.group(1)) if m else 1 << 30, path)


def list_capture_devices(
    paths: Iterable[str] | None = None,
    *,
    query: Callable[[str], bytes | None] = query_capabilities,
    include_unusable: bool = False,
) -> list[CaptureDevice]:
    """All connected nodes that can capture video, ordered by device number.

    ``paths`` defaults to ``/dev/video*``.  Nodes that cannot be opened (typically: the user is
    not in the ``video`` group) are returned with ``error`` set when ``include_unusable`` is
    true, and silently skipped otherwise.  Metadata / output-only nodes are never returned
    unless ``include_unusable`` is true.
    """
    candidates = sorted(glob.glob("/dev/video*") if paths is None else paths, key=_sort_key)
    found: list[CaptureDevice] = []
    for path in candidates:
        try:
            buf = query(path)
        except PermissionError:
            if include_unusable:
                found.append(
                    CaptureDevice(
                        path, "", "", "", False, False,
                        error="permission denied (add your user to the 'video' group)",
                    )
                )  # fmt: skip
            continue
        except OSError as e:
            if include_unusable:
                found.append(CaptureDevice(path, "", "", "", False, False, error=os.strerror(e.errno or 0)))  # fmt: skip
            continue
        if buf is None:
            continue
        dev = parse_querycap(path, buf)
        if dev.can_capture or include_unusable:
            found.append(dev)
    return found


# ---------------------------------------------------------------------------- source specs


# A query parameter whose name says it holds a secret (``?password=...``, ``&token=...``).
_SECRET_PARAM = re.compile(r"pass|pwd|token|secret|key|auth|sig|cred|session|sid", re.IGNORECASE)


def mask_target(target: str) -> str:
    """The address with its secrets hidden: ``rtsp://user:secret@host/x?token=t`` ->
    ``rtsp://***@host/x?token=***`` (a file or a camera node is returned unchanged).

    Everything that is shown, logged or saved next to a result goes through this."""
    if "://" not in target:
        return target
    parts = urlsplit(target)
    netloc = parts.netloc
    if "@" in netloc:
        netloc = "***@" + netloc.rsplit("@", 1)[1]
    query = parts.query
    if query:
        query = "&".join(
            f"{item.split('=', 1)[0]}=***"
            if "=" in item and _SECRET_PARAM.search(item.split("=", 1)[0])
            else item
            for item in query.split("&")
        )
    return parts._replace(netloc=netloc, query=query).geturl()


@dataclass(frozen=True)
class SourceSpec:
    """How to open one camera: a V4L2 node, or any file / URL OpenCV's FFmpeg backend can read."""

    target: str | int
    v4l2: bool

    @property
    def label(self) -> str:
        """For messages and logs: the address without its secrets."""
        return mask_target(str(self.target))

    def __repr__(self) -> str:  # a spec in a log line or a traceback must not show a password
        return f"SourceSpec(target={self.label!r}, v4l2={self.v4l2!r})"


def is_file_source(spec: SourceSpec) -> bool:
    """A video file (not a camera node, not a network stream)."""
    return not spec.v4l2 and "://" not in str(spec.target)


def parse_source(spec: str | int) -> SourceSpec:
    """Interpret a user-supplied camera argument.

    ``2`` / ``"2"`` / ``"video2"`` / ``"/dev/video2"`` -> the V4L2 node ``/dev/video2``;
    anything else (``rtsp://...``, ``http://...``, ``clip.mp4``) is passed to OpenCV as-is, so a
    recorded file or a network stream can stand in for a camera (useful for testing and for
    IP cameras).
    """
    s = str(spec).strip()
    if not s:
        raise ValueError("empty camera specification")
    if s.isdigit():
        return SourceSpec(f"/dev/video{int(s)}", True)
    m = re.fullmatch(r"video(\d+)", s)
    if m:
        return SourceSpec(f"/dev/video{int(m.group(1))}", True)
    if _VIDEO_NODE.match(s):
        return SourceSpec(s, True)
    return SourceSpec(s, False)


def default_camera_id(spec: str | int, position: int) -> str:
    """Stable, filesystem-safe id for a camera given on the command line."""
    src = parse_source(spec)
    if src.v4l2:
        return os.path.basename(str(src.target))  # "video0"
    target = str(src.target)
    if (
        "://" in target
    ):  # a stream: name it by the last part of its path, else by its host - never by
        parts = urlsplit(target)  # its user name, password or query, which may hold secrets
        leaf = os.path.splitext(os.path.basename(parts.path.rstrip("/")))[0] or (
            parts.hostname or ""
        )
    else:
        leaf = os.path.splitext(os.path.basename(target))[0]
    stem = re.sub(r"[^A-Za-z0-9_-]+", "_", leaf)
    return stem.strip("_") or f"cam{position + 1}"


def assign_camera_ids(specs: Sequence[str | int]) -> dict[str, SourceSpec]:
    """``{camera_id: SourceSpec}`` for a list of command-line cameras; ids are made unique."""
    out: dict[str, SourceSpec] = {}
    for i, spec in enumerate(specs):
        cid = default_camera_id(spec, i)
        base, n = cid, 2
        while cid in out:
            cid, n = f"{base}_{n}", n + 1
        out[cid] = parse_source(spec)
    return out
