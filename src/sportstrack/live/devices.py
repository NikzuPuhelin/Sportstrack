"""Discovery of connected video-capture devices, and the addresses cameras are given by.

**Linux (Video4Linux2).**  Every webcam, USB capture card and CSI camera shows up as one or more ``/dev/videoN``
nodes.  A single USB webcam usually exposes *two* nodes (video + metadata), so a plain ``glob`` would
double-count cameras.  Each node is therefore asked what it can do with ``VIDIOC_QUERYCAP`` (the same call
``v4l2-ctl --info`` makes) and only nodes that can capture video frames are kept.

**Windows (DirectShow).**  The video input devices are listed through DirectShow's system device enumerator - the
list OpenCV numbers cameras by for ``cv2.CAP_DSHOW`` - with their names and device paths.  Nothing is opened, so a
camera another program (or a running session) is using is listed too.  A camera is ``videoN``: the N-th device.

Elsewhere (macOS) a camera is ``videoN`` as well and opened by its number; nothing is listed.

No third-party dependency is needed - ``fcntl`` and ``struct`` on Linux, ``ctypes`` on Windows.
"""

from __future__ import annotations

import errno
import glob
import logging
import os
import re
import struct
from collections.abc import Callable, Iterable, Sequence
from dataclasses import asdict, dataclass
from urllib.parse import urlsplit

from .. import system

logger = logging.getLogger(__name__)

V4L2 = system.IS_LINUX  # cameras are /dev/videoN nodes (a test may pretend otherwise)
WINDOWS = system.IS_WINDOWS

# <linux/videodev2.h>
VIDIOC_QUERYCAP = 0x80685600  # _IOR('V', 0, struct v4l2_capability); 104-byte struct
V4L2_CAP_VIDEO_CAPTURE = 0x00000001
V4L2_CAP_VIDEO_CAPTURE_MPLANE = 0x00001000
V4L2_CAP_STREAMING = 0x04000000
V4L2_CAP_DEVICE_CAPS = 0x80000000

_QUERYCAP = struct.Struct("=16s32s32sIII12x")
assert _QUERYCAP.size == 104

_VIDEO_NODE = re.compile(r"^/dev/video(\d+)$")
_DEVICE_ADDRESS = re.compile(r"^(?:/dev/)?video(\d+)$")


def device_target(index: int) -> str:
    """The address of the local camera with this number: ``/dev/videoN`` on Linux, ``videoN`` elsewhere."""
    return f"/dev/video{int(index)}" if V4L2 else f"video{int(index)}"


def device_index(target: str | int) -> int | None:
    """The number of a local camera address (``/dev/video2``, ``video2``, ``2``), else ``None``."""
    if isinstance(target, int):
        return target if target >= 0 else None
    s = str(target).strip()
    m = _DEVICE_ADDRESS.match(s)
    if m:
        return int(m.group(1))
    return int(s) if s.isdigit() else None


def is_device_target(target: str | int) -> bool:
    """A local camera's canonical address (what :func:`device_target` gives)."""
    index = device_index(target)
    return index is not None and str(target) == device_target(index)


@dataclass(frozen=True)
class CaptureDevice:
    """One capture device: a ``/dev/videoN`` node and what the kernel driver says about it, or (Windows) the
    N-th DirectShow video input, ``videoN``."""

    path: str
    name: str  # human readable "card" string, e.g. "HD Pro Webcam C920"
    driver: str  # e.g. "uvcvideo"; "DirectShow" on Windows
    bus_info: str  # e.g. "usb-0000:00:14.0-2"; on Windows the device path
    can_capture: bool  # True if the node delivers video frames (not metadata / output only)
    streaming: bool = True  # supports the streaming I/O OpenCV needs
    error: str | None = None  # set when the node could not be queried (e.g. permissions)

    @property
    def index(self) -> int:
        m = _DEVICE_ADDRESS.match(self.path)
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
    import fcntl  # (Linux only)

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
    windows_inputs: Callable[[], list[tuple[str, str]]] | None = None,
) -> list[CaptureDevice]:
    """All connected devices that can capture video, ordered by device number.

    On Linux ``paths`` defaults to ``/dev/video*``.  Nodes that cannot be opened (typically: the user is
    not in the ``video`` group) are returned with ``error`` set when ``include_unusable`` is
    true, and silently skipped otherwise.  Metadata / output-only nodes are never returned
    unless ``include_unusable`` is true.  On Windows the DirectShow video inputs are listed
    (``windows_inputs`` stands in for the system in a test); on other systems nothing is.
    """
    if paths is None and not V4L2:
        if not WINDOWS and windows_inputs is None:
            return []
        inputs = (windows_inputs or directshow_video_inputs)()
        return [
            CaptureDevice(device_target(i), name or f"Camera {i}", "DirectShow", path, True)
            for i, (name, path) in enumerate(inputs)
        ]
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


def directshow_video_inputs() -> list[tuple[str, str]]:
    """``(name, device path)`` of every DirectShow video input, in the order DirectShow lists them - the order
    OpenCV numbers cameras in for ``cv2.CAP_DSHOW``.  Nothing is opened.  Empty when there are none (and when the
    system cannot say: then the reason is logged)."""
    try:
        return _enumerate_directshow()
    except (
        Exception
    ) as exc:  # no COM, an old system, a broken driver: no cameras is the honest answer
        logger.warning("could not list the cameras (DirectShow): %s", exc)
        return []


def _enumerate_directshow() -> list[tuple[str, str]]:
    import ctypes
    import uuid
    from ctypes import wintypes

    ole32, oleaut32 = ctypes.windll.ole32, ctypes.windll.oleaut32  # type: ignore[attr-defined]
    hresult = ctypes.c_long

    class GUID(ctypes.Structure):
        _fields_ = [
            ("Data1", wintypes.DWORD),
            ("Data2", wintypes.WORD),
            ("Data3", wintypes.WORD),
            ("Data4", ctypes.c_ubyte * 8),
        ]

    class VARIANT(ctypes.Structure):  # vt, three reserved words, then the value (a BSTR here)
        _fields_ = [
            ("vt", ctypes.c_ushort),
            ("reserved1", ctypes.c_ushort),
            ("reserved2", ctypes.c_ushort),
            ("reserved3", ctypes.c_ushort),
            ("value", ctypes.c_void_p),
            ("extra", ctypes.c_void_p),
        ]

    def guid(text: str) -> GUID:
        return GUID.from_buffer_copy(uuid.UUID(text).bytes_le)

    clsid_system_device_enum = guid("62BE5D10-60EB-11D0-BD3B-00A0C911CE86")
    iid_icreatedevenum = guid("29840822-5B84-11D0-BD3B-00A0C911CE86")
    clsid_video_input_category = guid("860BB310-5D01-11D0-BD3B-00A0C911CE86")
    iid_ipropertybag = guid("55272A00-42CB-11CE-8135-00AA004BB851")
    vt_bstr = 8

    def method(obj: ctypes.c_void_p, index: int, *argtypes):
        """The ``index``-th function of a COM object's interface (``IUnknown`` takes 0-2)."""
        vtable = ctypes.cast(obj, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p))).contents
        return ctypes.WINFUNCTYPE(hresult, ctypes.c_void_p, *argtypes)(vtable[index])

    def release(obj: ctypes.c_void_p) -> None:
        if obj:
            method(obj, 2)(obj)

    def read(bag: ctypes.c_void_p, name: str) -> str:
        """``IPropertyBag::Read`` (the 4th function) of a string property."""
        var = VARIANT()
        oleaut32.VariantInit(ctypes.byref(var))
        try:
            hr = method(bag, 3, wintypes.LPCWSTR, ctypes.POINTER(VARIANT), ctypes.c_void_p)(
                bag, name, ctypes.byref(var), None
            )
            return (
                ctypes.wstring_at(var.value) if hr == 0 and var.vt == vt_bstr and var.value else ""
            )
        finally:
            oleaut32.VariantClear(ctypes.byref(var))

    initialised = ole32.CoInitializeEx(
        None, 0
    )  # COINIT_MULTITHREADED; S_FALSE: this thread already had it
    found: list[tuple[str, str]] = []
    try:
        dev_enum = ctypes.c_void_p()
        hr = ole32.CoCreateInstance(
            ctypes.byref(clsid_system_device_enum), None, 1,  # CLSCTX_INPROC_SERVER
            ctypes.byref(iid_icreatedevenum), ctypes.byref(dev_enum),
        )  # fmt: skip
        if hr != 0:
            raise OSError(
                f"the system device enumerator is not available (0x{hr & 0xFFFFFFFF:08X})"
            )
        try:
            monikers = ctypes.c_void_p()
            # ICreateDevEnum::CreateClassEnumerator; S_FALSE (1) means the category is empty
            hr = method(
                dev_enum, 3, ctypes.POINTER(GUID), ctypes.POINTER(ctypes.c_void_p), wintypes.DWORD
            )(dev_enum, ctypes.byref(clsid_video_input_category), ctypes.byref(monikers), 0)
            if hr != 0 or not monikers:
                return found
            try:
                while True:
                    moniker, fetched = ctypes.c_void_p(), wintypes.ULONG()
                    # IEnumMoniker::Next
                    hr = method(
                        monikers,
                        3,
                        wintypes.ULONG,
                        ctypes.POINTER(ctypes.c_void_p),
                        ctypes.POINTER(wintypes.ULONG),
                    )(monikers, 1, ctypes.byref(moniker), ctypes.byref(fetched))
                    if hr != 0 or not fetched.value:
                        break
                    try:
                        bag = ctypes.c_void_p()
                        # IMoniker::BindToStorage (after IUnknown 0-2, IPersist 3, IPersistStream 4-7, BindToObject 8)
                        hr = method(
                            moniker,
                            9,
                            ctypes.c_void_p,
                            ctypes.c_void_p,
                            ctypes.POINTER(GUID),
                            ctypes.POINTER(ctypes.c_void_p),
                        )(moniker, None, None, ctypes.byref(iid_ipropertybag), ctypes.byref(bag))
                        if hr != 0:
                            found.append(("", ""))
                            continue
                        try:
                            found.append((read(bag, "FriendlyName"), read(bag, "DevicePath")))
                        finally:
                            release(bag)
                    finally:
                        release(moniker)
            finally:
                release(monikers)
        finally:
            release(dev_enum)
    finally:
        if initialised in (
            0,
            1,
        ):  # (not when the thread was set up differently: RPC_E_CHANGED_MODE)
            ole32.CoUninitialize()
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
    """How to open one camera: a local capture device (a V4L2 node; on Windows a DirectShow device), or any
    file / URL OpenCV's FFmpeg backend can read."""

    target: str | int
    device: bool

    @property
    def v4l2(self) -> bool:
        """The name this flag had when cameras were Linux nodes only: a local capture device."""
        return self.device

    @property
    def label(self) -> str:
        """For messages and logs: the address without its secrets."""
        return mask_target(str(self.target))

    def __repr__(self) -> str:  # a spec in a log line or a traceback must not show a password
        return f"SourceSpec(target={self.label!r}, device={self.device!r})"


def capture_target(spec: SourceSpec) -> str | int:
    """What OpenCV opens for ``spec``: a Linux node by its path, a camera elsewhere by its number."""
    if spec.device and not V4L2:
        index = device_index(spec.target)
        if index is not None:
            return index
    return spec.target


def is_file_source(spec: SourceSpec) -> bool:
    """A video file (not a camera, not a network stream)."""
    return not spec.device and "://" not in str(spec.target)


def parse_source(spec: str | int) -> SourceSpec:
    """Interpret a user-supplied camera argument.

    ``2`` / ``"2"`` / ``"video2"`` / ``"/dev/video2"`` -> the local camera number 2 (on Linux the V4L2 node
    ``/dev/video2``, elsewhere ``video2``); anything else (``rtsp://...``, ``http://...``, ``clip.mp4``) is passed
    to OpenCV as-is, so a recorded file or a network stream can stand in for a camera (useful for testing and for
    IP cameras).
    """
    s = str(spec).strip()
    if not s:
        raise ValueError("empty camera specification")
    index = device_index(s)
    if index is not None and (V4L2 or not _VIDEO_NODE.match(s)):
        return SourceSpec(device_target(index), True)
    return SourceSpec(s, False)


def default_camera_id(spec: str | int, position: int) -> str:
    """Stable, filesystem-safe id for a camera given on the command line."""
    src = parse_source(spec)
    if src.device:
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
