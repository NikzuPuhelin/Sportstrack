"""The GUI's local web server: JSON API, live MJPEG view and the static single-page app.

Standard library only (``http.server``).  It binds to ``127.0.0.1`` by default.  Because a page in
your browser could otherwise talk to it, every request is checked:

* the ``Host`` header must name this machine (defeats DNS-rebinding),
* state-changing requests must carry ``Content-Type: application/json`` and, if the browser sends
  an ``Origin``, it must be this server's own (defeats cross-site requests),
* when bound to a non-loopback address an access token is required (``?token=...`` once, then a
  cookie),
* files are only ever served from the static folder or, by session id, from the sessions folder.
"""

from __future__ import annotations

import contextlib
import hmac
import importlib.util
import ipaddress
import json
import logging
import math
import mimetypes
import os
import platform
import re
import socket
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

import cv2

from .. import __version__, system
from ..calibration import CameraModel
from ..live import (
    CaptureSettings,
    FramePublisher,
    ProbeResult,
    SourceError,
    SourceInfo,
    SourceRegistry,
    SourceSpec,
    list_capture_devices,
    load_live_rig,
    mask_target,
    probe_source,
    stream_mjpeg,
)
from ..live.capture import CvGrabber
from .library import SessionLibrary, SessionNotFoundError
from .manager import SessionConflictError, SessionManager
from .prefs import PrefsStore, cache_dir, tunables_payload

logger = logging.getLogger(__name__)

APP_NAME = "Sportstrack"
STATIC_DIR = Path(__file__).resolve().parent / "static"
MAX_BODY = 1_000_000
CSP = (
    "default-src 'self'; img-src 'self' data: blob:; style-src 'self' 'unsafe-inline'; "
    "font-src 'self'; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'"
)
TOKEN_COOKIE = "rm_token"
PUBLIC_PATHS = (
    "/healthz",
    "/readyz",
)  # answered without a Host name or token: they reveal (almost) nothing


class HttpError(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status, self.message = status, message


@dataclass
class Request:
    method: str
    path: str
    query: dict[str, str]
    headers: Any
    body: bytes
    args: tuple[str, ...] = ()

    def json(self) -> dict[str, Any]:
        if not self.body:
            return {}
        try:
            data = json.loads(self.body)
        except json.JSONDecodeError as exc:
            raise HttpError(400, f"invalid JSON: {exc.msg}") from exc
        if not isinstance(data, dict):
            raise HttpError(400, "expected a JSON object")
        return data

    def number(self, name: str, default: float | None = None) -> float:
        raw = self.query.get(name)
        if raw is None:
            if default is None:
                raise HttpError(400, f"missing query parameter {name!r}")
            return default
        try:
            value = float(raw)
        except ValueError as exc:
            raise HttpError(400, f"{name} must be a number") from exc
        if not math.isfinite(value):
            raise HttpError(400, f"{name} must be finite")
        return value


@dataclass
class Response:
    status: int = 200
    body: bytes = b""
    content_type: str = "application/json"
    headers: dict[str, str] = field(default_factory=dict)
    stream: Callable[[BaseHTTPRequestHandler], None] | None = None
    file: Path | None = (
        None  # sent from disk in pieces instead of ``body``: a recording can be gigabytes
    )


def json_response(obj: Any, status: int = 200) -> Response:
    return Response(status, json.dumps(obj, allow_nan=False).encode(), "application/json")


def _jpeg_response(img: Any) -> Response:
    _, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return Response(200, buf.tobytes(), "image/jpeg", {"Cache-Control": "no-store"})


def _probe_payload(res: ProbeResult, **extra: Any) -> dict[str, Any]:
    return {
        "ok": res.ok,
        "width": res.size[0],
        "height": res.size[1],
        "fps": round(res.fps_measured, 1),
        "error": res.error,
        **extra,
    }


def _grab_still(spec: SourceSpec, label: str) -> Any:
    """A picture from a source nobody is reading (``None`` if it delivered none); 503 if it cannot be opened."""
    grabber = CvGrabber(spec, CaptureSettings.as_delivered())
    img = None
    try:
        grabber.open()
        for _ in range(8):  # the first frames of a webcam are often dark
            img = grabber.read()
            if img is None:
                break
    except Exception as exc:
        raise HttpError(503, f"cannot open {label}: {exc}") from exc
    finally:
        grabber.close()
    return img


def _host_name(host_header: str) -> str:
    h = host_header.strip().lower()
    if h.startswith("["):  # [::1]:8765
        return h[: h.find("]") + 1]
    return h.rsplit(":", 1)[0] if ":" in h else h


def _is_loopback(host: str) -> bool:
    if host in ("localhost", ""):
        return host == "localhost"
    with contextlib.suppress(ValueError):
        return ipaddress.ip_address(host.strip("[]")).is_loopback
    return False


def _is_ip(host: str) -> bool:
    try:
        ipaddress.ip_address(host.strip("[]"))
        return True
    except ValueError:
        return False


# ----------------------------------------------------------------------------- the application


class GuiApp:
    def __init__(
        self,
        *,
        prefs: PrefsStore | None = None,
        token: str | None = None,
        bind_host: str = "127.0.0.1",
        extra_hosts: tuple[str, ...] = (),
        session_cls=None,
        sources: SourceRegistry | None = None,
    ):
        self.prefs = prefs or PrefsStore()
        self.publisher = FramePublisher(quality=82)
        kwargs = {"session_cls": session_cls} if session_cls else {}
        self.focus_publisher = FramePublisher(quality=88)
        # what is connected: discovered cameras + saved streams / files; only these are ever shown
        self._owns_sources = sources is None
        self.sources = sources or SourceRegistry(
            self.prefs.saved_sources(), on_saved_change=self.prefs.set_saved_sources
        )
        self.manager = SessionManager(
            self.prefs,
            self.publisher,
            focus_publisher=self.focus_publisher,
            sources=self.sources,
            **kwargs,
        )
        self.library = SessionLibrary(lambda: self.prefs.sessions_dir, cache_dir() / "analysis")
        self.token = token
        self.bind_host = bind_host
        self.last_seen: float | None = None  # monotonic time of the last browser request
        self.backend_settings = (
            None  # what `sportstrack serve` runs with (the readiness checks use it)
        )
        self._started_at = time.time()
        self._reports: dict[str, tuple[float, Any]] = {}
        self._reports_lock = threading.Lock()
        hostname = socket.gethostname().lower()
        self._hosts = {
            "localhost",
            "127.0.0.1",
            "[::1]",
            hostname,
            f"{hostname}.local",
            *map(str.lower, extra_hosts),
        }
        self._allow_ips = not _is_loopback(bind_host)  # LAN access is by IP address
        self.routes: list[tuple[str, re.Pattern[str], Callable[[Request], Response]]] = []
        self._register()

    # ------------------------------------------------------------------ security
    def host_ok(self, host_header: str | None) -> bool:
        if not host_header:
            return False
        name = _host_name(host_header)
        return name in self._hosts or (self._allow_ips and _is_ip(name))

    def token_ok(
        self,
        cookie_header: str | None,
        query_token: str | None,
        authorization: str | None = None,
    ) -> bool:
        if not self.token:
            return True
        candidates = [query_token or ""]
        scheme, _, bearer = (authorization or "").strip().partition(" ")
        if scheme.lower() == "bearer":
            candidates.append(
                bearer.strip()
            )  # scripts and monitors: `Authorization: Bearer <token>`
        for part in (cookie_header or "").split(";"):
            k, _, v = part.strip().partition("=")
            if k == TOKEN_COOKIE:
                candidates.append(v)
        return any(hmac.compare_digest(c.encode(), self.token.encode()) for c in candidates if c)

    # ------------------------------------------------------------------ readiness
    def readiness(self, *, everything: bool = False, max_age_s: float = 5.0):
        """The readiness report - the checks that say whether the backend can do its job (``everything``:
        all of them) - kept for a few seconds, so a probe that asks every second costs nothing."""
        from ..backend.doctor import CHECKS, READINESS, run_checks

        key = "all" if everything else "ready"
        with self._reports_lock:
            hit = self._reports.get(key)
            if hit and time.monotonic() - hit[0] < max_age_s:
                return hit[1]
            only = [n for n in CHECKS if n != "network"] if everything else READINESS
            report = run_checks(self.backend_settings, only=only, deep=False, serving=True)
            self._reports[key] = (time.monotonic(), report)
            return report

    # ------------------------------------------------------------------ routing
    def _route(self, method: str, pattern: str):
        rx = re.compile("^" + pattern + "$")

        def deco(fn):
            self.routes.append((method, rx, fn))
            return fn

        return deco

    def dispatch(self, req: Request) -> Response:
        verb = "GET" if req.method == "HEAD" else req.method  # HEAD = GET without the body
        allowed = False
        for method, rx, fn in self.routes:
            m = rx.match(req.path)
            if m:
                allowed = True
                if method == verb:
                    req.args = m.groups()
                    return fn(req)
        if allowed:
            raise HttpError(405, "method not allowed")
        if verb == "GET" and not req.path.startswith("/api/"):
            return self.static(req)
        raise HttpError(404, "not found")

    def static(self, req: Request) -> Response:
        path = req.path
        rel = "index.html" if path in ("/", "") else path.lstrip("/")
        target = (STATIC_DIR / rel).resolve()
        if not target.is_relative_to(STATIC_DIR.resolve()) or not target.is_file():
            raise HttpError(404, "not found")
        ctype = mimetypes.guess_type(target.name)[0] or "application/octet-stream"
        if target.suffix == ".js":
            ctype = "text/javascript"
        if target.suffix == ".woff2":
            ctype = "font/woff2"
        if target.suffix == ".svg":
            ctype = "image/svg+xml"
        st = target.stat()
        etag = f'"{st.st_mtime_ns:x}-{st.st_size:x}"'
        headers = {"ETag": etag, "Cache-Control": "no-cache"}
        if req.headers.get("If-None-Match") == etag:
            return Response(304, b"", ctype, headers)
        text = ctype.startswith("text/") or ctype.endswith("javascript")
        return Response(
            200, target.read_bytes(), ctype + ("; charset=utf-8" if text else ""), headers
        )

    # ------------------------------------------------------------------ endpoints
    def _register(self) -> None:
        r = self._route

        @r("GET", r"/api/info")
        def info(req):
            return json_response(
                {
                    "name": APP_NAME,
                    "version": __version__,
                    "python": platform.python_version(),
                    "platform": platform.platform(terse=True),
                    "opencv": cv2.__version__,
                    "models_installed": importlib.util.find_spec("ultralytics") is not None,
                    "settings_file": str(self.prefs.path),
                    "secured": bool(self.token),
                }
            )

        # ---- backend health: what a service manager, Docker or Kubernetes asks
        def uncached(body: dict, status: int = 200) -> Response:
            resp = json_response(body, status)
            resp.headers["Cache-Control"] = "no-store"  # (a proxy in front must not answer for us)
            return resp

        @r("GET", r"/healthz")
        def healthz(req):
            """Alive: the process answers.  Needs no token and no Host name, and tells nothing."""
            return uncached({"status": "ok", "version": __version__})

        @r("GET", r"/readyz")
        def readyz(req):
            """Ready: the backend can do its job (models and folders in place).  200 or 503, and only the
            names and states of the checks - the details are behind the token at /api/backend."""
            report = self.readiness()
            body = {"ready": report.ok, "checks": {c.id: c.status for c in report.checks}}
            return uncached(body, 200 if report.ok else 503)

        @r("GET", r"/api/backend")
        def backend(req):
            report = self.readiness(everything=True, max_age_s=30.0)
            session = self.manager.status()
            return json_response(
                {
                    "name": APP_NAME,
                    "version": __version__,
                    "pid": os.getpid(),
                    "uptime_s": round(time.time() - self._started_at, 1),
                    "sessions_dir": str(self.prefs.sessions_dir),
                    "session": {
                        k: session.get(k) for k in ("state", "mode", "error", "last_session_id")
                    },
                    "report": report.to_dict(),
                }
            )

        @r("GET", r"/api/prefs")
        def get_prefs(req):
            return json_response(self.prefs.snapshot())

        @r("PUT", r"/api/prefs")
        def put_prefs(req):
            return json_response(self.prefs.update(req.json()))

        @r("GET", r"/api/tunables")
        def get_tunables(req):
            return json_response({"tunables": tunables_payload(self.prefs.tracking_overrides())})

        @r("PUT", r"/api/tunables")
        def put_tunables(req):
            values = req.json().get("values")
            if not isinstance(values, dict):
                raise HttpError(400, 'expected {"values": {...}}')
            self.prefs.set_tracking(values)
            return json_response({"tunables": tunables_payload(self.prefs.tracking_overrides())})

        # ---- cameras
        @r("GET", r"/api/devices")
        def devices(req):
            devs = [d.to_dict() for d in list_capture_devices(include_unusable=True)]
            return json_response({"devices": devs, "busy": self.manager.active})

        def capture_device(path: str) -> str:
            known = {d.path for d in list_capture_devices() if d.can_capture}
            if path not in known:
                raise HttpError(404, f"{path} is not a connected capture device")
            if self.manager.active:
                raise HttpError(409, "cameras are in use by the running session")
            return path

        @r("POST", r"/api/devices/probe")
        def probe(req):
            path = capture_device(str(req.json().get("path", "")))
            res = probe_source(SourceSpec(path, True), CaptureSettings.as_delivered())
            return json_response(_probe_payload(res))

        @r("GET", r"/api/devices/snapshot\.jpg")
        def snapshot(req):
            path = capture_device(req.query.get("path", ""))
            img = _grab_still(SourceSpec(path, True), path)
            if img is None:
                raise HttpError(503, "the camera delivered no picture")
            return _jpeg_response(img)

        # ---- sources: cameras, streams and files; only the connected ones are ever listed
        def source_json(info: SourceInfo, in_session: set[str]) -> dict[str, Any]:
            return {**info.to_dict(), "in_session": info.id in in_session}

        def connected_source(sid: str) -> SourceInfo:
            info = self.sources.get(sid)
            if info is None:
                raise HttpError(404, f"{sid or 'this source'} is not connected")
            if not info.usable:
                raise HttpError(409, info.error or "this source cannot be opened")
            return info

        @r("GET", r"/api/sources")
        def list_sources(req):
            self.sources.refresh_if_stale(3.0)
            in_session = set(self.manager.source_ids())
            return json_response(
                {
                    "version": self.sources.version,
                    "sources": [source_json(s, in_session) for s in self.sources.connected()],
                    "session_active": self.manager.active,
                }
            )

        @r("GET", r"/api/sources/saved")
        def saved_sources(req):
            """Every source that was added, connected or not - for managing them, not for choosing."""
            out = []
            for saved in self.sources.saved():
                info = self.sources.get_saved(saved.id)
                out.append(
                    {
                        "id": saved.id,
                        "name": saved.name,
                        "target": mask_target(saved.target),
                        "connected": bool(info and info.connected),
                        "error": None if info is None or info.connected else info.error,
                    }
                )
            return json_response({"sources": out})

        @r("POST", r"/api/sources")
        def add_source(req):
            body = req.json()
            name = body.get("name")
            if name is not None and not isinstance(name, str):
                raise HttpError(400, "name must be text")
            try:
                info = self.sources.add(str(body.get("target", "")), name)
            except SourceError as exc:
                raise HttpError(400, str(exc)) from exc
            message = (
                "Added. It is connected."
                if info.connected
                else "Saved, but nothing answers there right now. It will show up here as soon as it does."
            )
            return json_response(
                {"source": info.to_dict(), "connected": info.connected, "message": message}, 201
            )

        @r("POST", r"/api/sources/remove")
        def remove_source(req):
            sid = str(req.json().get("id", ""))
            if not self.sources.remove(sid):
                raise HttpError(404, f"no saved source {sid!r}")
            return json_response({"removed": True})

        @r("POST", r"/api/sources/probe")
        def probe_connected(req):
            info = connected_source(str(req.json().get("id", "")))
            live = self.manager.status()["cameras"].get(info.id) if self.manager.active else None
            if live is not None:  # in use: say what it delivers, open no second connection
                w, h = live["size"] if live["size"] else (0, 0)
                return json_response(
                    {
                        "ok": True,
                        "width": w,
                        "height": h,
                        "fps": live["fps"],
                        "error": None,
                        "in_use": True,
                    }
                )
            res = probe_source(info.spec, CaptureSettings.as_delivered())
            return json_response(_probe_payload(res, in_use=False))

        @r("GET", r"/api/sources/snapshot\.jpg")
        def source_snapshot(req):
            info = connected_source(req.query.get("id", ""))
            img = self.manager.source_frame(info.id)  # a source in use: its newest picture
            if img is None:
                img = _grab_still(info.spec, info.name)
            if img is None:
                raise HttpError(503, "the source delivered no picture")
            if img.shape[1] > 960:
                img = cv2.resize(img, (960, round(img.shape[0] * 960 / img.shape[1])))
            return _jpeg_response(img)

        @r("POST", r"/api/rig/validate")
        def rig_validate(req):
            raw = str(req.json().get("path", "")).strip()
            if Path(raw).suffix.lower() not in (".yaml", ".yml"):
                return json_response({"ok": False, "error": "A rig file is a .yaml file."})
            try:
                rig = load_live_rig(Path(raw).expanduser())
            except (ValueError, OSError) as exc:
                return json_response({"ok": False, "error": str(exc)})
            cams, all_ok = [], True
            for c in rig.cameras:
                entry: dict[str, Any] = {
                    "id": c.id,
                    "device": c.device,
                    "latency_s": c.latency_s,
                    "calibrated": bool(c.calibration),
                }
                if c.calibration:
                    try:
                        m = CameraModel.load(c.calibration, camera_id=c.id)
                        entry.update(
                            calibration_ok=True,
                            image_size=list(m.image_size),
                            focal_px=round(float(m.K[0, 0]), 1),
                        )
                    except Exception as exc:
                        entry.update(calibration_ok=False, error=str(exc))
                        all_ok = False
                else:
                    all_ok = False
                cams.append(entry)
            return json_response(
                {"ok": True, "mode": "3d" if rig.calibrated and all_ok else "2d", "cameras": cams}
            )

        # ---- live session
        @r("GET", r"/api/session")
        def session_status(req):
            return json_response(self.manager.status())

        @r("POST", r"/api/session/start")
        def session_start(req):
            return json_response(self.manager.start(req.json()), 202)

        @r("POST", r"/api/session/stop")
        def session_stop(req):
            return json_response(self.manager.stop())

        @r("POST", r"/api/session/record")
        def session_record(req):
            on = req.json().get("on")
            if on is not None and not isinstance(on, bool):
                raise HttpError(400, "on must be true, false or null")
            return json_response(self.manager.set_recording(on))

        @r("POST", r"/api/session/focus")
        def session_focus(req):
            camera = req.json().get("camera")
            if camera is not None and not isinstance(camera, str):
                raise HttpError(400, "camera must be a camera id or null")
            try:
                return json_response(self.manager.set_focus(camera))
            except SessionConflictError as exc:
                raise HttpError(409, str(exc)) from exc
            except ValueError as exc:
                raise HttpError(400, str(exc)) from exc

        @r("POST", r"/api/session/sources")
        def session_sources(req):
            body = req.json()
            lists = []
            for key in ("add", "remove"):
                value = body.get(key, [])
                if not isinstance(value, list) or not all(isinstance(x, str) for x in value):
                    raise HttpError(400, f"{key} must be a list of source ids")
                lists.append(value)
            return json_response(self.manager.change_sources(*lists))

        @r("POST", r"/api/session/dismiss")
        def session_dismiss(req):
            self.manager.dismiss_error()
            return json_response(self.manager.status())

        @r("GET", r"/live\.mjpg")
        def live_stream(req):
            return Response(stream=lambda h: stream_mjpeg(h, self.publisher, idle_s=10.0))

        @r("GET", r"/live/focus\.mjpg")
        def focus_stream(req):
            return Response(stream=lambda h: stream_mjpeg(h, self.focus_publisher, idle_s=10.0))

        @r("GET", r"/live\.jpg")
        def live_still(req):
            seq, img = self.publisher.wait_frame(-1, timeout=1.0)
            if img is None:
                raise HttpError(503, "no live picture")
            return Response(
                200, self.publisher.jpeg(seq, img), "image/jpeg", {"Cache-Control": "no-store"}
            )

        # ---- sessions
        @r("GET", r"/api/sessions")
        def sessions(req):
            live_id = self.manager.current_session_id
            items = [{**i, "live": i["id"] == live_id} for i in self.library.list_sessions()]
            return json_response({"sessions": items, "folder": str(self.library.root)})

        @r("GET", r"/api/sessions/([^/]+)")
        def session_detail(req):
            return json_response(
                {
                    **self.library.detail(req.args[0]),
                    "live": req.args[0] == self.manager.current_session_id,
                }
            )

        @r("GET", r"/api/sessions/([^/]+)/analysis")
        def session_analysis(req):
            sid = req.args[0]
            if sid == self.manager.current_session_id:
                return json_response(
                    {"status": "error", "error": "this session is still recording"}
                )
            res = self.library.analysis(sid, wait_s=min(20.0, max(0.0, req.number("wait", 3.0))))
            if res["status"] == "done":
                return json_response(
                    {"status": "done", "analysis": self.library.public(res["result"])}
                )
            return json_response(res, 202 if res["status"] == "running" else 200)

        @r("GET", r"/api/sessions/([^/]+)/frame")
        def session_frame(req):
            rec = self.library.frame_at(req.args[0], req.number("t"))
            if rec is None:
                raise HttpError(404, "no frame")
            return json_response({"frame": rec})

        @r("GET", r"/api/sessions/([^/]+)/video\.jpg")
        def session_video(req):
            data = self.library.video_frame(
                req.args[0],
                req.number("t"),
                req.query.get("file"),
                min(3840, max(0, int(req.number("w", 0)))),
                min(95, max(30, int(req.number("q", 80)))),
            )
            if data is None:
                raise HttpError(404, "no picture at this time")
            return Response(200, data, "image/jpeg", {"Cache-Control": "private, max-age=60"})

        @r("GET", r"/api/sessions/([^/]+)/thumb\.jpg")
        def session_thumb(req):
            data = self.library.thumbnail(req.args[0])
            if data is None:
                raise HttpError(404, "no video in this session")
            return Response(200, data, "image/jpeg", {"Cache-Control": "private, max-age=300"})

        @r("GET", r"/api/sessions/([^/]+)/files/([^/]+)")
        def session_file(req):
            path = self.library.file_path(req.args[0], req.args[1])
            return Response(
                200, content_type=self.library.mime(path), file=path,
                headers={"Content-Disposition": f'attachment; filename="{path.name}"'},
            )  # fmt: skip

        @r("GET", r"/api/sessions/([^/]+)/export\.zip")
        def session_zip(req):
            sid = req.args[0]
            return Response(
                200, self.library.csv_zip(sid), "application/zip",
                {"Content-Disposition": f'attachment; filename="{sid}-tables.zip"'},
            )  # fmt: skip

    def start(self) -> None:
        """Begin watching for sources that connect and disconnect (while somebody is looking)."""
        if self._owns_sources:
            self.sources.start(
                active=lambda: (
                    self.manager.active
                    or (self.last_seen is not None and time.monotonic() - self.last_seen < 90)
                )
            )

    def close(self) -> None:
        if self._owns_sources:
            self.sources.close()
        self.manager.shutdown()
        self.publisher.close()
        self.focus_publisher.close()
        self.library.close()


# ----------------------------------------------------------------------------- the server


def _copy_exactly(src: Any, dst: Any, length: int, chunk: int = 1 << 20) -> None:
    """Copy ``length`` bytes (no more, even if the file grew meanwhile: the header promised that many)."""
    while length > 0:
        data = src.read(min(chunk, length))
        if not data:
            break
        dst.write(data)
        length -= len(data)


def _make_handler(app: GuiApp):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        server_version = "Sportstrack"

        def log_message(self, fmt: str, *args: Any) -> None:
            logger.debug("%s - %s", self.address_string(), fmt % args)

        # ------------------------------------------------------------- plumbing
        def _send(self, resp: Response) -> None:
            if resp.stream is not None:
                resp.stream(self)
                return
            if resp.file is not None:
                with resp.file.open("rb") as fh:
                    size = os.fstat(
                        fh.fileno()
                    ).st_size  # as opened: a file still growing is sent as it was
                    self._send_headers(resp, size)
                    if self.command != "HEAD":
                        _copy_exactly(fh, self.wfile, size)
                return
            self._send_headers(resp, len(resp.body))
            if self.command != "HEAD":
                self.wfile.write(resp.body)

        def _send_headers(self, resp: Response, length: int) -> None:
            self.send_response(resp.status)
            self.send_header("Content-Type", resp.content_type)
            self.send_header("Content-Length", str(length))
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("Content-Security-Policy", CSP)
            for k, v in resp.headers.items():
                self.send_header(k, v)
            self.end_headers()

        def _error(self, status: int, message: str) -> None:
            try:
                self._send(json_response({"error": message}, status))
            except (BrokenPipeError, ConnectionResetError):
                self.close_connection = True  # the browser went away before reading the answer

        def _handle(self) -> None:
            url = urlparse(self.path)
            query = {k: v[0] for k, v in parse_qs(url.query).items()}
            try:
                if url.path in PUBLIC_PATHS and self.command in ("GET", "HEAD"):
                    self._send(
                        app.dispatch(Request(self.command, url.path, query, self.headers, b""))
                    )
                    return  # (a probe is not a browser: it does not keep the window "open" either)
                app.last_seen = time.monotonic()
                if not app.host_ok(self.headers.get("Host")):
                    raise HttpError(403, "unexpected Host header")
                # token handshake: /?token=... sets the cookie and redirects to a clean URL
                if app.token and query.get("token") and not app.token_ok(None, query["token"]):
                    raise HttpError(401, "invalid access token")
                if app.token and query.get("token") and url.path == "/":
                    self.send_response(HTTPStatus.FOUND)
                    self.send_header("Location", "/")
                    self.send_header(
                        "Set-Cookie",
                        f"{TOKEN_COOKIE}={app.token}; Path=/; HttpOnly; SameSite=Strict",
                    )
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                if not app.token_ok(
                    self.headers.get("Cookie"), None, self.headers.get("Authorization")
                ):
                    raise HttpError(
                        401, "access token required: open the URL printed by `sportstrack gui`"
                    )
                body = b""
                if self.command in ("POST", "PUT"):
                    self.close_connection = True  # refusals below leave the body unread
                    origin = self.headers.get("Origin")
                    if origin and origin.split("://", 1)[-1] != self.headers.get("Host"):
                        raise HttpError(403, "cross-origin request refused")
                    try:
                        length = int(self.headers.get("Content-Length") or 0)
                    except ValueError:
                        raise HttpError(400, "bad Content-Length") from None
                    if length < 0 or length > MAX_BODY:
                        raise HttpError(413, "request too large")
                    body = self.rfile.read(length) if length else b""
                    if body and not (self.headers.get("Content-Type") or "").startswith(
                        "application/json"
                    ):
                        raise HttpError(415, "send application/json")
                    self.close_connection = False  # fully read: the connection can be reused
                request = Request(self.command, url.path, query, self.headers, body)
                if body:
                    request.json()  # reject malformed bodies up front, whatever the endpoint
                resp = app.dispatch(request)
                self._send(resp)
            except HttpError as exc:
                self._error(exc.status, exc.message)
            except SessionNotFoundError as exc:
                self._error(404, f"not found: {exc.args[0]}")
            except SessionConflictError as exc:
                self._error(409, str(exc))
            except ValueError as exc:
                self._error(400, str(exc))
            except (BrokenPipeError, ConnectionResetError):
                pass
            except Exception as exc:
                logger.exception("request failed: %s %s", self.command, self.path)
                with contextlib.suppress(Exception):
                    self._error(500, f"{type(exc).__name__}: {exc}")

        do_GET = do_POST = do_PUT = do_HEAD = _handle

    return Handler


class _HttpServer(ThreadingHTTPServer):
    """The HTTP server, with its port to itself: Python asks for ``SO_REUSEADDR``, which on Windows would let
    another program bind the same port and receive this one's requests (see :func:`~sportstrack.system.claim_port`)."""

    allow_reuse_address = not system.IS_WINDOWS

    def server_bind(self) -> None:
        if system.IS_WINDOWS:
            system.claim_port(self.socket)
        super().server_bind()


class GuiServer:
    """Owns the HTTP server and the :class:`GuiApp`; ``start()`` runs it on a thread."""

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 8765,
        *,
        token: str | None = None,
        prefs: PrefsStore | None = None,
        extra_hosts: tuple[str, ...] = (),
        session_cls=None,
        sources: SourceRegistry | None = None,
    ):
        self.host, self.port, self.token = host, port, token
        self.app = GuiApp(
            prefs=prefs,
            token=token,
            bind_host=host,
            extra_hosts=extra_hosts,
            session_cls=session_cls,
            sources=sources,
        )
        self._httpd = _HttpServer((host, port), _make_handler(self.app))
        self._httpd.daemon_threads = True
        self.port = self._httpd.server_address[1]
        self._thread: threading.Thread | None = None

    @property
    def url(self) -> str:
        host = "localhost" if self.host in ("127.0.0.1", "0.0.0.0", "", "::") else self.host
        base = f"http://{host}:{self.port}/"
        return f"{base}?token={self.token}" if self.token else base

    def start(self) -> str:
        self.app.start()
        self._thread = threading.Thread(
            target=self._httpd.serve_forever, name="gui-http", daemon=True
        )
        self._thread.start()
        return self.url

    def serve_forever(self) -> None:
        self.app.start()
        self._httpd.serve_forever()

    def stop(self) -> None:
        self.app.close()
        self._httpd.shutdown()
        self._httpd.server_close()
        if self._thread is not None:
            self._thread.join(timeout=5)
