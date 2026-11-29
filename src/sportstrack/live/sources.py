"""Sources: everything that can deliver video to a session - cameras, network streams, video files.

A **source** is what a person sees ("HD Pro Webcam C920", "Front door", "match.mp4"); a **camera** is
what a running session makes of it (a capture thread, a tracker, a tile in the picture, a recording).
The :class:`SourceRegistry` knows two kinds of source:

* *discovered* - every capture device Linux reports (``/dev/video0`` ...), found by itself;
* *saved* - network streams (``rtsp://``, ``rtmp://``, ``http(s)://``) and video files that somebody
  added; they are remembered, but only **connected** ones are ever listed.  A stream whose host does
  not answer, a file that was moved, a webcam that was unplugged simply is not there - it appears
  again by itself when it comes back.

There is no limit on how many sources there are.  A background monitor keeps the list current
without blocking anybody: capture devices are re-read every cycle (a few ``ioctl`` calls), network
sources are checked with a bare TCP connect on a thread pool (never a full RTSP session - many IP
cameras allow only a few), and :attr:`SourceRegistry.version` changes whenever what is connected
changes, so a viewer can poll cheaply.

Targets are validated: only ``rtsp``, ``rtsps``, ``rtmp``, ``http`` and ``https`` URLs and existing
regular files are accepted - not ``file://``, not FFmpeg pseudo-inputs - and credentials inside a URL
are never shown (:func:`mask_target`).
"""

from __future__ import annotations

import logging
import os
import re
import socket
import threading
import time
from collections.abc import Callable, Iterable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from urllib.parse import urlsplit

from .devices import SourceSpec, list_capture_devices, parse_source

logger = logging.getLogger(__name__)

CAMERA, STREAM, FILE = "camera", "stream", "file"
STREAM_SCHEMES = {"rtsp": 554, "rtsps": 322, "rtmp": 1935, "http": 80, "https": 443}
_VIDEO_NODE = re.compile(r"^(?:/dev/)?(?:video)?(\d+)$")


class SourceError(ValueError):
    """A source could not be added (the message says why and is fit to show to a person)."""


# ----------------------------------------------------------------------------- data


@dataclass(frozen=True)
class SavedSource:
    """A source somebody added: what the registry remembers between runs."""

    id: str
    name: str
    target: str  # a URL or a file path (never a /dev/video node: those are discovered)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class SourceInfo:
    """One source as it is right now."""

    id: str
    name: str
    kind: str  # camera | stream | file
    target: str  # exactly what is opened - may hold credentials, so see ``display_target``
    connected: bool = True
    usable: bool = True  # False: connected but cannot be opened (permissions, busy ...)
    saved: bool = False
    detail: str = ""  # driver / bus of a camera, host of a stream, folder of a file
    error: str | None = None

    @property
    def spec(self) -> SourceSpec:
        return parse_source(self.target)

    @property
    def display_target(self) -> str:
        return mask_target(self.target)

    def to_dict(self) -> dict:
        """For JSON: never contains a credential."""
        d = asdict(self)
        d["target"] = self.display_target
        return d


# ----------------------------------------------------------------------------- targets


def mask_target(target: str) -> str:
    """``rtsp://user:secret@host/x`` -> ``rtsp://***@host/x`` (anything else unchanged)."""
    if "://" not in target:
        return target
    parts = urlsplit(target)
    if "@" not in parts.netloc:
        return target
    host = parts.netloc.rsplit("@", 1)[1]
    return parts._replace(netloc=f"***@{host}").geturl()


def slugify(text: str, fallback: str = "source", limit: int = 40) -> str:
    """Filesystem- and URL-safe id: lowercase letters, digits, ``_`` and ``-``."""
    s = re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")
    return (s[:limit].strip("_")) or fallback


def classify_target(raw: str) -> tuple[str, str]:
    """``(kind, canonical target)`` for something a person typed, or :class:`SourceError`.

    ``2`` / ``video2`` / ``/dev/video2`` -> a camera; an allowed URL -> a stream; the path of an
    existing regular file -> a file.  Everything else is refused, so that nothing FFmpeg could
    interpret as a pseudo-input (``lavfi``, ``concat:``, ``file:``) ever reaches it.
    """
    s = (raw or "").strip()
    if not s:
        raise SourceError("enter a stream address or the path of a video file")
    m = _VIDEO_NODE.match(s)
    if m:
        return CAMERA, f"/dev/video{int(m.group(1))}"
    if "://" in s:
        parts = urlsplit(s)
        scheme = parts.scheme.lower()
        if scheme not in STREAM_SCHEMES:
            raise SourceError(
                f"{scheme}:// streams are not supported; use "
                + ", ".join(f"{k}://" for k in STREAM_SCHEMES)
            )
        if not parts.hostname:
            raise SourceError("the stream address has no host name")
        try:
            parts.port  # noqa: B018 - raises ValueError for a bad port
        except ValueError as exc:
            raise SourceError(f"bad port in the stream address ({exc})") from exc
        return STREAM, parts._replace(scheme=scheme).geturl()
    path = Path(s).expanduser()
    if not path.is_file():
        raise SourceError(f"{s!r} is not a stream address and no such video file exists")
    return FILE, str(path.resolve())


def kind_of(target: str) -> str:
    """The kind of an already canonical target."""
    if "://" in target:
        return STREAM
    return CAMERA if target.startswith("/dev/video") else FILE


def default_name(kind: str, target: str) -> str:
    if kind == FILE:
        return Path(target).stem or Path(target).name
    if kind == STREAM:
        parts = urlsplit(target)
        tail = parts.path.strip("/").split("/")[-1]
        host = parts.hostname or ""
        return f"{host} · {tail}" if tail else host
    return target


def target_detail(kind: str, target: str) -> str:
    if kind == FILE:
        return str(Path(target).parent)
    if kind == STREAM:
        parts = urlsplit(target)
        return f"{parts.scheme}://{parts.hostname}" + (f":{parts.port}" if parts.port else "")
    return target


# ----------------------------------------------------------------------------- reachability


def check_reachable(target: str, kind: str, timeout: float = 1.5) -> tuple[bool, str | None]:
    """Is ``target`` there right now?  Cheap by design: a file is stat-ed, a stream gets one TCP
    connect that is closed again at once (no RTSP / HTTP session is ever opened)."""
    if kind == FILE:
        ok = os.path.isfile(target)
        return ok, None if ok else "file not found"
    if kind == STREAM:
        parts = urlsplit(target)
        host = parts.hostname or ""
        try:
            port = parts.port or STREAM_SCHEMES.get(parts.scheme, 0)
        except ValueError:
            return False, "bad port"
        try:
            with socket.create_connection((host, port), timeout=timeout):
                return True, None
        except OSError as exc:
            return False, str(exc.strerror or exc)
    return True, None


# ----------------------------------------------------------------------------- scanning cameras


def scan_cameras() -> list[SourceInfo]:
    """Every capture device Linux reports right now (usable ones, and ones that cannot be opened)."""
    out = []
    for d in list_capture_devices(include_unusable=True):
        if not d.can_capture and not d.error:
            continue  # a metadata node of a webcam
        out.append(
            SourceInfo(
                id=d.camera_id,
                name=d.name or d.path,
                kind=CAMERA,
                target=d.path,
                connected=True,
                usable=d.can_capture and not d.error,
                detail=" · ".join(x for x in (d.driver, d.bus_info) if x),
                error=d.error,
            )
        )
    return out


# ----------------------------------------------------------------------------- registry


class SourceRegistry:
    """The sources that are connected right now, plus the saved ones that will come back.

    ``discover`` returns the cameras Linux reports (default: :func:`scan_cameras`), ``check`` says
    whether a saved source is there (default: :func:`check_reachable`); both are injectable.
    ``on_saved_change`` is called with the full list of saved sources after every add / remove, so
    the caller can persist them.
    """

    def __init__(
        self,
        saved: Iterable[SavedSource] = (),
        *,
        discover: Callable[[], list[SourceInfo]] = scan_cameras,
        check: Callable[[str, str], tuple[bool, str | None]] = check_reachable,
        on_saved_change: Callable[[list[SavedSource]], None] | None = None,
        connected_every_s: float = 4.0,
        disconnected_every_s: float = 2.0,
        workers: int = 8,
        clock: Callable[[], float] = time.monotonic,
    ):
        self._discover, self._check = discover, check
        self._on_saved_change = on_saved_change
        self._every = (connected_every_s, disconnected_every_s)
        self._clock = clock
        self._lock = threading.RLock()
        self._cond = threading.Condition(self._lock)
        self._saved: dict[str, SavedSource] = {}
        self._cameras: dict[str, SourceInfo] = {}
        # saved id -> (connected, error, next_check_time); unknown until the first check
        self._state: dict[str, tuple[bool, str | None, float]] = {}
        self._inflight: dict[str, Future] = {}
        self._pool = ThreadPoolExecutor(max_workers=max(1, workers), thread_name_prefix="source")
        self._version = 0
        self._refreshed_at = float("-inf")
        self._signature: tuple | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        for s in saved:
            self._saved[s.id] = s

    # ------------------------------------------------------------------ saved sources
    def saved(self) -> list[SavedSource]:
        """Every saved source, connected or not (for managing them - not for showing)."""
        with self._lock:
            return list(self._saved.values())

    def add(self, target: str, name: str | None = None) -> SourceInfo:
        """Remember a stream or a video file; returns it as it is now (``connected`` may be False).

        Raises :class:`SourceError` for a target that is not allowed or is already there."""
        kind, canonical = classify_target(target)
        if kind == CAMERA:
            raise SourceError("capture devices are found by themselves - nothing to add")
        label = (name or "").strip() or default_name(kind, canonical)
        with self._lock:
            for s in self._saved.values():
                if s.target == canonical:
                    raise SourceError(f"already added as {s.name!r}")
            taken = {s.id for s in self._saved.values()} | set(self._cameras)
            base, n = slugify(label, fallback=kind), 2
            sid = base
            while sid in taken or _VIDEO_NODE.match(sid):  # "video0" belongs to a camera
                sid, n = f"{base}_{n}", n + 1
            self._saved[sid] = SavedSource(sid, label, canonical)
            self._state.pop(sid, None)
        self._saved_changed()
        ok, err = self._check(canonical, kind)  # answer now, so the caller can tell the user
        with self._lock:
            self._state[sid] = (ok, err, self._clock() + self._every[0 if ok else 1])
            self._bump()
        return self._saved_info(self._saved[sid])

    def remove(self, source_id: str) -> bool:
        with self._lock:
            gone = self._saved.pop(source_id, None) is not None
            self._state.pop(source_id, None)
            self._inflight.pop(source_id, None)
            if gone:
                self._bump()
        if gone:
            self._saved_changed()
        return gone

    def _saved_changed(self) -> None:
        if self._on_saved_change is not None:
            try:
                self._on_saved_change(self.saved())
            except Exception:
                logger.exception("could not persist the saved sources")

    # ------------------------------------------------------------------ listing
    def connected(self) -> list[SourceInfo]:
        """The sources that are connected right now: cameras first (by device number), then saved
        streams and files in the order they were added.  Nothing else is ever listed."""
        with self._lock:
            return self._connected_locked()

    def get(self, source_id: str) -> SourceInfo | None:
        """A connected source by id (``None`` when unknown or not connected)."""
        with self._lock:
            return next((s for s in self._connected_locked() if s.id == source_id), None)

    def get_saved(self, source_id: str) -> SourceInfo | None:
        """A saved source by id, connected or not (for the person who manages them)."""
        with self._lock:
            s = self._saved.get(source_id)
            return self._saved_info(s) if s else None

    def _connected_locked(self) -> list[SourceInfo]:
        out = list(self._cameras.values())
        for s in self._saved.values():
            info = self._saved_info(s)
            if info.connected:
                out.append(info)
        return out

    def _saved_info(self, s: SavedSource) -> SourceInfo:
        kind = kind_of(s.target)
        ok, err, _ = self._state.get(s.id, (False, None, 0.0))
        return SourceInfo(
            id=s.id,
            name=s.name,
            kind=kind,
            target=s.target,
            connected=ok,
            usable=ok,
            saved=True,
            detail=target_detail(kind, s.target),
            error=None if ok else err,
        )

    # ------------------------------------------------------------------ change tracking
    @property
    def version(self) -> int:
        """Changes whenever what is connected (or how it is described) changes."""
        with self._lock:
            return self._version

    def wait_change(self, since: int, timeout: float) -> int:
        """Block until :attr:`version` differs from ``since`` (or ``timeout``); returns it."""
        with self._cond:
            if self._version == since:
                self._cond.wait(timeout)
            return self._version

    def _bump(self) -> None:  # caller holds the lock
        self._version += 1
        self._cond.notify_all()

    def _update_signature(self) -> None:  # caller holds the lock
        sig = tuple((s.id, s.name, s.target, s.usable, s.error) for s in self._connected_locked())
        if sig != self._signature:
            self._signature = sig
            self._bump()

    # ------------------------------------------------------------------ monitoring
    def refresh(self, *, wait: bool = False) -> None:
        """Re-read the capture devices now and start the checks of saved sources that are due.
        With ``wait`` the call returns only when those checks have finished (for tests)."""
        try:
            cams = {c.id: c for c in self._discover()}
        except Exception:
            logger.exception("scanning for capture devices failed")
            cams = {}
        now = self._clock()
        self._refreshed_at = now
        pending: list[Future] = []
        with self._lock:
            self._cameras = cams
            for s in list(self._saved.values()):
                _ok, _err, due = self._state.get(s.id, (False, None, 0.0))
                if due <= now and s.id not in self._inflight:
                    kind = kind_of(s.target)
                    fut = self._pool.submit(self._check_one, s.id, s.target, kind)
                    self._inflight[s.id] = fut
                    pending.append(fut)
            self._update_signature()
        if wait:
            for fut in pending:
                fut.result()

    def _check_one(self, sid: str, target: str, kind: str) -> None:
        try:
            ok, err = self._check(target, kind)
        except Exception as exc:  # a check must never kill the monitor
            ok, err = False, str(exc)
        with self._lock:
            self._inflight.pop(sid, None)
            if sid not in self._saved:
                return
            self._state[sid] = (ok, err, self._clock() + self._every[0 if ok else 1])
            self._update_signature()

    def refresh_if_stale(self, max_age_s: float = 3.0) -> None:
        """:meth:`refresh` unless that happened a moment ago (for a request that wants fresh data)."""
        if self._clock() - self._refreshed_at > max_age_s:
            self.refresh()

    def start(self, interval_s: float = 1.5, *, active: Callable[[], bool] | None = None) -> None:
        """Keep the list current in the background (idempotent).  With ``active`` the monitor
        rests while it returns False (nobody is looking), and catches up when it turns True."""
        if self._thread is not None:
            return
        self._stop.clear()

        def loop() -> None:
            while not self._stop.is_set():
                if active is None or active():
                    self.refresh()
                self._stop.wait(interval_s)

        self._thread = threading.Thread(target=loop, name="source-monitor", daemon=True)
        self._thread.start()

    def close(self) -> None:
        """Stop monitoring for good."""
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=3)
            self._thread = None
        self._pool.shutdown(wait=False, cancel_futures=True)
