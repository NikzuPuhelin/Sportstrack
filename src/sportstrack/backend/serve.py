"""The headless backend: ``sportstrack serve``.

The same server as ``sportstrack gui`` - the API, the live picture, the web interface - run the way a service is
run: no browser, settings from ``SPORTSTRACK_*`` variables (flags win), log lines on stdout, an access token that
is made once and kept in a file (so a link keeps working across restarts), a readiness check at start, a clean
stop on SIGTERM (a running session is finished properly: its tracking files get their end records), and
optionally tracking that starts by itself on every camera and stream that is connected.
"""

from __future__ import annotations

import logging
import os
import secrets
import socket
import sys
import threading
import time
from collections.abc import Callable, Mapping
from pathlib import Path

from ..gui.launch import is_loopback, run_gui
from . import paths
from .doctor import FAIL, WARN, Report, run_checks
from .paths import BackendSettings

logger = logging.getLogger(__name__)

START_CHECKS = (
    "python",
    "packages",
    "models",
    "weights",
    "storage",
    "settings",
    "security",
    "port",
)


def configure_logging(level: str = "info", stream=None) -> None:
    """Log lines with a time stamp on stdout (or ``stream``): what a service manager collects."""
    handler = logging.StreamHandler(stream or sys.stdout)
    handler.setFormatter(
        logging.Formatter("%(asctime)s %(levelname)-7s %(name)s: %(message)s", "%Y-%m-%d %H:%M:%S")
    )
    root = logging.getLogger()
    for old in root.handlers[:]:
        # ours from an earlier call, and the plain stderr handler `sportstrack` itself installs at start-up
        if getattr(old, "_sportstrack", False) or type(old) is logging.StreamHandler:
            root.removeHandler(old)
    handler._sportstrack = True  # type: ignore[attr-defined]
    root.addHandler(handler)
    root.setLevel(getattr(logging, level.upper(), logging.INFO))


# ----------------------------------------------------------------------------- the access token


def _read_token(tfile: Path) -> str:
    try:
        return tfile.read_text(encoding="utf-8").strip()
    except FileNotFoundError:
        return ""
    except OSError as exc:
        raise OSError(f"cannot read the token file {tfile}: {exc}") from exc


def resolve_token(
    settings: BackendSettings, environ: Mapping[str, str] | None = None
) -> tuple[str | None, str]:
    """``(token, where it came from)`` for the server.

    A token given outright wins.  A server that is only for this machine needs none.  Otherwise the token is
    read from the token file - and made, once, if there is none yet (readable by the owner only) - so that the
    link stays the same across restarts."""
    if settings.token:
        return settings.token, "given"
    if is_loopback(settings.host):
        return None, "none (this machine only)"
    tfile = settings.token_file or paths.token_file(environ)
    token = _read_token(tfile)
    if token:
        return token, f"file {tfile}"
    token = secrets.token_urlsafe(24)
    tfile.parent.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(tfile, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError:  # blank - or another process made it a moment ago, and its token stands
        other = _read_token(tfile)
        if other:
            return other, f"file {tfile}"
        fd = os.open(tfile, os.O_WRONLY | os.O_TRUNC)
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        fh.write(token + "\n")
    os.chmod(tfile, 0o600)
    return token, f"new file {tfile}"


def existing_token(
    settings: BackendSettings, environ: Mapping[str, str] | None = None
) -> tuple[str | None, str]:
    """The token a running (or starting) backend with these settings uses - without making one:
    ``(token or None, where it is / why there is none)``."""
    if settings.token:
        return settings.token, "given"
    if is_loopback(settings.host):
        return None, f"{settings.host} is this machine only: no token is needed"
    tfile = settings.token_file or paths.token_file(environ)
    try:
        token = _read_token(tfile)
    except OSError as exc:
        return None, str(exc)
    if token:
        return token, f"file {tfile}"
    return None, f"no token yet ({tfile} is not there): it is made when the backend starts"


def access_link(settings: BackendSettings, token: str | None, host: str | None = None) -> str:
    """The address to open in a browser (it carries the token, which signs the browser in).  ``host`` is the
    name this machine is reached by, when it is not the one it knows itself by (a container, a name in DNS)."""
    host = host or settings.host
    if host in ("", "0.0.0.0", "::", "[::]"):
        host = socket.gethostname() or "localhost"
    elif is_loopback(host):
        host = "localhost"
    elif ":" in host and not host.startswith("["):
        host = f"[{host}]"
    base = f"http://{host}:{settings.port}/"
    return f"{base}?token={token}" if token else base


def parse_env_file(path: str | Path) -> dict[str, str]:
    """``KEY=value`` lines of a service's environment file (what systemd's ``EnvironmentFile=`` reads)."""
    out: dict[str, str] = {}
    # (utf-8-sig: a byte-order mark - Notepad, PowerShell 5.1 - is not part of the first line)
    for raw in Path(path).read_text(encoding="utf-8-sig").splitlines():
        line = raw.strip()
        if not line or line.startswith(("#", ";")) or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key, value = key.strip().removeprefix("export ").strip(), value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        out[key] = value
    return out


def scrubbed(announce: Callable[[str], None], secret: str | None) -> Callable[[str], None]:
    """``announce`` that never says the access token: logs end up in files, journals and other people's eyes.
    (``sportstrack token`` shows it to whoever may read the token file.)"""
    if not secret:
        return announce
    return lambda line: announce(line.replace(secret, "<token>"))


# ----------------------------------------------------------------------------- tracking that starts by itself


class Autostart(threading.Thread):
    """Keeps the backend tracking: whenever nothing is running and a camera or stream is connected, a session
    starts on the connected ones (and takes in the ones that connect later).

    Video files are not started: a file is tracked once and the session ends, which would start it again.  A
    session that is stopped by hand stays stopped until somebody starts one by hand again; one that fails is
    retried with a growing pause (``cooldown_s``, doubled at each failure up to ``max_backoff_s``; a session
    that ran for ``healthy_after_s`` before it failed starts the pause over)."""

    def __init__(
        self,
        app,
        *,
        record: bool = True,
        poll_s: float = 5.0,
        cooldown_s: float = 10.0,
        max_backoff_s: float = 300.0,
        healthy_after_s: float = 60.0,
        stop: threading.Event | None = None,
        announce: Callable[[str], None] = print,
    ):
        super().__init__(name="autostart", daemon=True)
        self.app, self.record = app, record
        self.poll_s, self.cooldown_s, self.max_backoff_s = poll_s, cooldown_s, max_backoff_s
        self.healthy_after_s = (
            healthy_after_s  # a session that ran this long before failing was not "failing"
        )
        self.stop_event = stop or threading.Event()
        self.announce = announce
        self._not_before = 0.0
        self._backoff = cooldown_s
        self._paused = False
        self._was_active = False
        self._seen_stops = 0
        self._seen_starts = 0
        self._started_at = 0.0
        self.started_sessions = 0

    def run(self) -> None:
        while not self.stop_event.wait(self.poll_s):
            try:
                self.tick()
            except Exception:
                logger.exception("autostart failed")

    def tick(self, now: float | None = None) -> bool:
        """One look; returns whether a session was started."""
        now = time.monotonic() if now is None else now
        manager = self.app.manager
        if manager.stop_requests != self._seen_stops:
            self._seen_stops = manager.stop_requests
            self._paused = True  # somebody stopped it: leave it stopped
        if manager.starts != self._seen_starts:
            self._seen_starts = manager.starts
            self._started_at = now
            self._paused = False  # somebody started one (we note ours): the next stop is news again
        if manager.active:
            self._was_active = True
            return False
        if self._was_active:  # it just ended
            self._was_active = False
            ran = now - self._started_at
            if manager.error and ran < self.healthy_after_s:
                self._backoff = min(
                    self._backoff * 2, self.max_backoff_s
                )  # failing again and again
                self.announce(
                    f"autostart: the session ended with an error ({manager.error}); "
                    f"trying again in {self._backoff:.0f} s"
                )
            else:
                if manager.error:
                    self.announce(
                        f"autostart: the session ended with an error ({manager.error}) after {ran:.0f} s; "
                        f"starting again in {self.cooldown_s:.0f} s"
                    )
                self._backoff = (
                    self.cooldown_s
                )  # it worked for a while: start from the short pause again
            self._not_before = now + self._backoff
        if self._paused or now < self._not_before:
            return False
        live = [
            s for s in self.app.sources.connected() if s.kind in ("camera", "stream") and s.usable
        ]
        if not live:
            return False
        try:
            manager.start(
                {
                    "source": "sources",
                    "sources": [s.id for s in live],
                    "follow": True,
                    "record_overlay": self.record,
                    "record_raw": False,
                }
            )
        except Exception as exc:
            self._backoff = min(self._backoff * 2, self.max_backoff_s)
            self._not_before = now + self._backoff
            self.announce(
                f"autostart: could not start tracking ({exc}); trying again in {self._backoff:.0f} s"
            )
            return False
        self._seen_starts = manager.starts  # (ours)
        self._was_active = True  # (it may be over before the next look: the end is still news then)
        self._started_at = now
        self.started_sessions += 1
        self.announce(
            f"autostart: tracking {len(live)} source{'s' * (len(live) != 1)}: {', '.join(s.id for s in live)}"
        )
        return True


# ----------------------------------------------------------------------------- serve


def run_backend(
    settings: BackendSettings,
    *,
    announce: Callable[[str], None] = print,
    stop_event: threading.Event | None = None,
    strict_start: bool = False,
    on_ready: Callable | None = None,
    report: Report | None = None,
) -> int:
    """Serve until SIGTERM / SIGINT.  Returns the exit code: 0 stopped cleanly, 2 cannot start (settings,
    port ...), 3 a readiness check fails and ``strict_start`` was asked for."""
    configure_logging(settings.log_level)
    report = report or run_checks(settings, only=START_CHECKS, deep=False)
    for check in report.checks:
        if check.status == FAIL:
            logger.error("%s: %s (fix: %s)", check.id, check.summary, check.fix or "-")
        elif check.status == WARN:
            logger.warning("%s: %s", check.id, check.summary)
    if strict_start and not report.ok:
        announce(
            "not starting: a readiness check fails (see above); `sportstrack doctor` explains each"
        )
        return 3
    try:
        token, where = resolve_token(settings)
    except OSError as exc:
        announce(f"error: {exc}")
        return 2
    say = scrubbed(announce, token)
    say(
        f"access token: {where} (`sportstrack token --url` shows the link)"
        if token
        else "access: this machine only (no token needed)"
    )
    stop = stop_event or threading.Event()
    autostart: Autostart | None = None

    def ready(server) -> None:
        nonlocal autostart
        server.app.backend_settings = settings
        say(f"listening on {settings.host}:{server.port}  (health: /healthz, /readyz)")
        if settings.autostart:
            autostart = Autostart(
                server.app, record=settings.autostart_record, stop=stop, announce=say
            )
            autostart.start()
        if on_ready is not None:
            on_ready(server)

    code = run_gui(
        settings.host,
        settings.port,
        sessions_dir=settings.sessions_dir,
        open_browser=False,
        token=token,
        extra_hosts=settings.allow_hosts,
        announce=say,
        stop_event=stop,
        on_ready=ready,
    )
    stop.set()
    if autostart is not None:
        autostart.join(timeout=5)
    return code


def settings_from(args, environ=None) -> BackendSettings:
    """The environment's settings with the command-line flags laid over them."""
    s = BackendSettings.from_env(environ)
    if getattr(args, "host", None):
        s.host = args.host
    if getattr(args, "port", None) is not None:
        s.port = args.port
    if getattr(args, "token", None):
        s.token = args.token
    if getattr(args, "token_file", None):
        s.token_file = Path(args.token_file).expanduser()
    if getattr(args, "sessions", None):
        s.sessions_dir = Path(args.sessions).expanduser()
    if getattr(args, "allow_host", None):
        s.allow_hosts = (*s.allow_hosts, *args.allow_host)
    if getattr(args, "log_level", None):
        s.log_level = args.log_level
    if getattr(args, "autostart", None) is not None:
        s.autostart = args.autostart
    if getattr(args, "no_record", False):
        s.autostart_record = False
    if getattr(args, "no_require_models", False):
        s.require_models = False
    return s
