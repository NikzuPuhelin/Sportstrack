"""Live display of the annotated cameras: a desktop window and / or a browser stream.

* :class:`WindowSink` - an OpenCV window (needs a desktop session and OpenCV built with GUI
  support).  Keys: ``q`` / ``Esc`` quit, ``r`` start / stop recording.
* :class:`MjpegServer` - serves the same picture as an MJPEG stream over HTTP, so it works on a
  headless box, over SSH port-forwarding or on a phone.  Binds to localhost unless told
  otherwise.  ``GET /`` page, ``/stream.mjpg``, ``/snapshot.jpg``, ``/status.json``;
  ``POST /record?on=1`` / ``on=0`` toggles recording.
* :func:`compose_mosaic` / :func:`draw_hud` build the picture both of them show.

No dependency beyond OpenCV and the standard library.
"""

from __future__ import annotations

import contextlib
import json
import logging
import math
import os
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np

logger = logging.getLogger(__name__)


class DisplayUnavailable(RuntimeError):
    """The requested display (window) cannot be used in this environment."""


# ----------------------------------------------------------------------------- picture


def grid_shape(n: int) -> tuple[int, int]:
    """(rows, cols) for ``n`` tiles, wider than tall: 1->1x1, 2->1x2, 3/4->2x2, 5/6->2x3 ..."""
    if n <= 0:
        raise ValueError("need at least one tile")
    cols = math.ceil(math.sqrt(n))
    return math.ceil(n / cols), cols


def _placeholder(size: tuple[int, int], text: str) -> np.ndarray:
    w, h = size
    img = np.zeros((h, w, 3), np.uint8)
    cv2.putText(
        img, text, (12, h // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (80, 80, 255), 2, cv2.LINE_AA
    )
    return img


MIN_TILE_WIDTH = 96


def tile_width_for(n: int, tile_width: int, max_width: int | None) -> int:
    """The tile width at which ``n`` tiles in a grid stay within ``max_width`` (never below a
    readable minimum): 4 cameras at 640 px are 1280 px wide, 100 cameras squeezed into 1920 px
    get 192 px tiles - the picture grows with the cameras only up to a limit."""
    if max_width is None or n <= 0:
        return tile_width
    _rows, cols = grid_shape(n)
    return max(MIN_TILE_WIDTH, min(tile_width, max_width // cols))


def waiting_panel(width: int, text: str = "Waiting for a source to connect…") -> np.ndarray:
    """What the picture shows while there is nothing to show."""
    h = round(width * 9 / 16)
    img = np.full((h, width, 3), 24, np.uint8)
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
    cv2.putText(
        img, text, (max(8, (width - tw) // 2), (h + th) // 2),
        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (200, 200, 200), 2, cv2.LINE_AA,
    )  # fmt: skip
    return img


def compose_mosaic(
    tiles: Mapping[str, np.ndarray | None],
    *,
    tile_width: int = 640,
    tile_size: tuple[int, int] | None = None,
    max_width: int | None = None,
) -> np.ndarray:
    """Tile the cameras into one picture, in the order of ``tiles``.

    A ``None`` tile (camera offline for this frame) becomes a black "no signal" panel.  The tile
    size is taken from the first real frame (or ``tile_size`` = (w, h)), keeping its aspect ratio;
    with ``max_width`` the tiles shrink so that the whole picture is no wider than that.
    """
    ids = list(tiles)
    tile_width = tile_width_for(len(ids), tile_width, max_width)
    first = next((t for t in tiles.values() if t is not None), None)
    if tile_size is None:
        if first is None:
            tile_size = (tile_width, round(tile_width * 9 / 16))
        else:
            h0, w0 = first.shape[:2]
            tile_size = (tile_width, max(1, round(tile_width * h0 / w0)))
    rows, cols = grid_shape(len(ids))
    tw, th = tile_size
    canvas = np.zeros((rows * th, cols * tw, 3), np.uint8)
    for k, cid in enumerate(ids):
        r, c = divmod(k, cols)
        tile = tiles[cid]
        if tile is None:
            tile = _placeholder(tile_size, f"{cid}: no signal")
        elif (tile.shape[1], tile.shape[0]) != tile_size:
            tile = cv2.resize(tile, tile_size, interpolation=cv2.INTER_AREA)
        canvas[r * th : (r + 1) * th, c * tw : (c + 1) * tw] = tile
    return canvas


def draw_hud(img: np.ndarray, lines: Sequence[str], recording: bool = False) -> np.ndarray:
    """Draw a translucent status bar along the bottom edge (in place) and return ``img``."""
    h, w = img.shape[:2]
    bar_h = 26 if lines else 0
    if bar_h:
        roi = img[h - bar_h : h]
        roi[:] = (roi * 0.35).astype(np.uint8)
        cv2.putText(
            img,
            "   ".join(lines),
            (10, h - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
    if recording:
        cv2.circle(img, (w - 70, 18), 8, (0, 0, 255), -1, cv2.LINE_AA)
        cv2.putText(
            img, "REC", (w - 55, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2, cv2.LINE_AA
        )
    return img


# ----------------------------------------------------------------------------- window


class WindowSink:
    """Desktop window.  Call :meth:`show` from the thread that runs the pipeline."""

    def __init__(
        self,
        title: str,
        on_quit: Callable[[], None],
        on_toggle_record: Callable[[], None] | None = None,
    ):
        if not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
            raise DisplayUnavailable(
                "no desktop session found (DISPLAY / WAYLAND_DISPLAY unset); "
                "use --display http and open the printed URL in a browser"
            )
        self.title = title
        self._on_quit, self._on_toggle = on_quit, on_toggle_record
        try:
            cv2.namedWindow(title, cv2.WINDOW_NORMAL)
        except cv2.error as e:
            raise DisplayUnavailable(
                "this OpenCV build has no GUI support (the 'opencv-python-headless' wheel); "
                "install 'opencv-python' instead, or use --display http"
            ) from e

    def show(self, image: np.ndarray) -> None:
        cv2.imshow(self.title, image)
        key = cv2.waitKey(1) & 0xFF
        if key in (27, ord("q")):
            self._on_quit()
        elif key == ord("r") and self._on_toggle is not None:
            self._on_toggle()

    def close(self) -> None:
        with contextlib.suppress(cv2.error):
            cv2.destroyWindow(self.title)


# ----------------------------------------------------------------------------- HTTP stream


class FramePublisher:
    """Latest-frame mailbox shared by any number of HTTP viewers.

    ``publish`` is cheap (stores a reference); JPEG encoding happens on the viewers' threads,
    once per frame and only while someone is actually watching.
    """

    def __init__(self, quality: int = 80):
        self.quality = quality
        self._cond = threading.Condition()
        self._image: np.ndarray | None = None
        self._seq = 0
        self._jpeg: tuple[int, bytes] | None = None
        self._closed = False
        self.clients = 0

    def publish(self, image: np.ndarray) -> None:
        with self._cond:
            self._image = image
            self._seq += 1
            self._cond.notify_all()

    def reset(self) -> None:
        """Forget the current picture (e.g. the session ended); waiting viewers are woken."""
        with self._cond:
            self._image = None
            self._seq += 1
            self._jpeg = None
            self._cond.notify_all()

    def close(self) -> None:
        with self._cond:
            self._closed = True
            self._cond.notify_all()

    def wait_frame(self, last_seq: int, timeout: float = 1.0) -> tuple[int, np.ndarray | None]:
        with self._cond:
            if self._seq == last_seq and not self._closed:
                self._cond.wait(timeout)
            return self._seq, self._image

    def jpeg(self, seq: int, image: np.ndarray) -> bytes:
        cached = self._jpeg
        if cached is not None and cached[0] == seq:
            return cached[1]
        ok, buf = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, self.quality])
        data = buf.tobytes() if ok else b""
        self._jpeg = (seq, data)
        return data

    @property
    def closed(self) -> bool:
        return self._closed


def stream_mjpeg(
    handler: BaseHTTPRequestHandler, publisher: FramePublisher, idle_s: float = 0.0
) -> None:
    """Answer the current request with a ``multipart/x-mixed-replace`` JPEG stream.

    Runs until the viewer disconnects or the publisher is closed - or, if ``idle_s`` is set, until
    no new picture arrived for that long (so streams of a finished session do not linger).
    """
    handler.send_response(HTTPStatus.OK)
    handler.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
    handler.send_header("Cache-Control", "no-store")
    handler.send_header("Connection", "close")
    handler.end_headers()
    publisher.clients += 1
    last, silent_since = -1, time.monotonic()
    try:
        while not publisher.closed:
            seq, img = publisher.wait_frame(last, timeout=1.0)
            if img is None or seq == last:
                if idle_s and time.monotonic() - silent_since > idle_s:
                    return
                continue
            last, silent_since = seq, time.monotonic()
            data = publisher.jpeg(seq, img)
            handler.wfile.write(
                b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                + str(len(data)).encode()
                + b"\r\n\r\n"
                + data
                + b"\r\n"
            )
    except (BrokenPipeError, ConnectionResetError, OSError):
        pass  # viewer closed the tab
    finally:
        publisher.clients -= 1
        handler.close_connection = True


_PAGE = """<!doctype html><meta charset="utf-8"><title>sportstrack live</title>
<meta name="viewport" content="width=device-width,initial-scale=1">
<style>body{margin:0;background:#111;color:#ddd;font:14px system-ui,sans-serif}
header{display:flex;gap:12px;align-items:center;padding:8px 12px;background:#1b1b1b}
img{display:block;max-width:100%;height:auto;margin:0 auto}
button{font:inherit;padding:4px 12px;cursor:pointer}#s{opacity:.8;font-family:monospace}</style>
<header><b>sportstrack live</b><button id="rec">Record</button><span id="s"></span></header>
<img src="/stream.mjpg" alt="live tracking stream">
<script>
const b=document.getElementById('rec'),s=document.getElementById('s');let on=false;
b.onclick=()=>fetch('/record?on='+(on?0:1),{method:'POST'}).then(r=>r.json()).then(j=>{on=j.recording});
async function tick(){try{const j=await (await fetch('/status.json')).json();on=!!j.recording;
b.textContent=on?'Stop recording':'Record';b.style.display=j.record_available?'':'none';
s.textContent=j.summary||''}catch(e){s.textContent='disconnected'}setTimeout(tick,1000)}tick();
</script>"""


class MjpegServer(FramePublisher):
    """Minimal threaded MJPEG-over-HTTP server for the plain ``live --display http`` viewer."""

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 8080,
        *,
        quality: int = 80,
        status: Callable[[], dict[str, Any]] | None = None,
        set_recording: Callable[[bool], bool] | None = None,
    ):
        super().__init__(quality)
        self.host, self.port = host, port
        self._status = status or (lambda: {})
        self._set_recording = set_recording
        self._httpd: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    # ------------------------------------------------------------------ lifecycle
    def start(self) -> str:
        server = self

        class Handler(_Handler):
            owner = server

        self._httpd = ThreadingHTTPServer((self.host, self.port), Handler)
        self._httpd.daemon_threads = True
        self.port = self._httpd.server_address[1]  # resolves port 0
        self._thread = threading.Thread(target=self._httpd.serve_forever, name="mjpeg", daemon=True)
        self._thread.start()
        return self.url

    @property
    def url(self) -> str:
        host = "localhost" if self.host in ("127.0.0.1", "0.0.0.0", "") else self.host
        return f"http://{host}:{self.port}/"

    def stop(self) -> None:
        self.close()
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()
        if self._thread is not None:
            self._thread.join(timeout=3)


class _Handler(BaseHTTPRequestHandler):
    owner: MjpegServer  # set on the subclass
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt: str, *args: Any) -> None:  # keep stderr quiet
        logger.debug("http %s - %s", self.address_string(), fmt % args)

    # ------------------------------------------------------------------ helpers
    def _send(
        self, code: int, body: bytes, ctype: str, extra: Mapping[str, str] | None = None
    ) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    # ------------------------------------------------------------------ routes
    def do_GET(self) -> None:
        path = urlparse(self.path).path
        srv = self.owner
        if path == "/":
            self._send(HTTPStatus.OK, _PAGE.encode(), "text/html; charset=utf-8")
        elif path == "/status.json":
            self._send(HTTPStatus.OK, json.dumps(srv._status()).encode(), "application/json")
        elif path == "/snapshot.jpg":
            seq, img = srv.wait_frame(-1, timeout=2.0)
            if img is None:
                self._send(HTTPStatus.SERVICE_UNAVAILABLE, b"no frame yet", "text/plain")
            else:
                self._send(HTTPStatus.OK, srv.jpeg(seq, img), "image/jpeg")
        elif path == "/stream.mjpg":
            self._stream()
        else:
            self._send(HTTPStatus.NOT_FOUND, b"not found", "text/plain")

    def _stream(self) -> None:
        stream_mjpeg(self, self.owner)

    def do_POST(self) -> None:
        url = urlparse(self.path)
        if url.path != "/record" or self.owner._set_recording is None:
            self._send(HTTPStatus.NOT_FOUND, b"not found", "text/plain")
            return
        origin = self.headers.get("Origin")  # block cross-site requests from other web pages
        if origin and origin.split("://", 1)[-1] != self.headers.get("Host"):
            self._send(HTTPStatus.FORBIDDEN, b"cross-origin request refused", "text/plain")
            return
        on = parse_qs(url.query).get("on", ["1"])[0] not in ("0", "false", "off")
        state = self.owner._set_recording(on)
        self._send(HTTPStatus.OK, json.dumps({"recording": state}).encode(), "application/json")
