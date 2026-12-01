"""Starting the GUI from the command line, and installing a desktop launcher."""

from __future__ import annotations

import contextlib
import ipaddress
import os
import secrets
import shutil
import signal
import subprocess
import sys
import threading
import time
import webbrowser
from collections.abc import Callable
from pathlib import Path

from .app import APP_NAME, STATIC_DIR, GuiServer
from .prefs import PrefsStore

CHROMIUM_BROWSERS = (
    "chromium", "chromium-browser", "google-chrome", "google-chrome-stable", "chrome",
    "brave-browser", "microsoft-edge", "vivaldi",
)  # fmt: skip


def is_loopback(host: str) -> bool:
    if host == "localhost":
        return True
    with contextlib.suppress(ValueError):
        return ipaddress.ip_address(host.strip("[]")).is_loopback
    return False


def open_in_browser(url: str, app_mode: bool = False) -> str:
    """Open ``url``; returns how (``"app window"``, ``"browser"`` or ``"none"``)."""
    if app_mode:
        for name in CHROMIUM_BROWSERS:
            exe = shutil.which(name)
            if exe:
                subprocess.Popen(
                    [exe, f"--app={url}", "--class=Sportstrack", "--window-size=1440,900"],
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True,
                )  # fmt: skip
                return "app window"
    try:
        return "browser" if webbrowser.open(url) else "none"
    except webbrowser.Error:
        return "none"


def run_gui(
    host: str = "127.0.0.1",
    port: int = 8765,
    *,
    sessions_dir: str | Path | None = None,
    open_browser: bool = True,
    app_mode: bool = False,
    quit_when_closed: bool = False,
    token: str | None = None,
    extra_hosts: tuple[str, ...] = (),
    announce: Callable[[str], None] = print,
    stop_event: threading.Event | None = None,
    idle_grace_s: float = 45.0,
    on_ready: Callable[[GuiServer], None] | None = None,
) -> int:
    """Serve the GUI until interrupted.  Returns a process exit code."""
    prefs = PrefsStore()
    if sessions_dir:
        prefs.override_sessions_dir(sessions_dir)
    if token is None and not is_loopback(host):
        token = secrets.token_urlsafe(16)  # reachable from the network: require a token
    try:
        server = GuiServer(host, port, token=token, prefs=prefs, extra_hosts=extra_hosts)
    except OSError as exc:
        announce(f"error: cannot listen on {host}:{port} ({exc}); try --port 0 for any free port")
        return 2
    url = server.start()
    announce(f"{APP_NAME} is running at {url}")
    announce(f"sessions folder: {prefs.sessions_dir}")
    if token:
        announce(
            "This address is reachable from the network and protected by the access token in the link."
        )
    if open_browser:
        how = open_in_browser(url, app_mode)
        if how == "none":
            announce("(no browser could be opened; open the address above yourself)")
    announce("Press Ctrl+C to quit.")

    if on_ready is not None:
        on_ready(server)
    stop = stop_event or threading.Event()
    previous = {}
    if threading.current_thread() is threading.main_thread():
        for sig in (signal.SIGINT, signal.SIGTERM):
            previous[sig] = signal.signal(sig, lambda *_: stop.set())
    try:
        while not stop.wait(1.0):
            app = server.app
            if (
                quit_when_closed
                and app.last_seen is not None
                and time.monotonic() - app.last_seen > idle_grace_s
                and not app.manager.active
            ):
                announce("the window was closed; shutting down")
                break
    finally:
        for sig, old in previous.items():
            signal.signal(sig, old)
        server.stop()
    return 0


# ----------------------------------------------------------------------------- launcher


def _quote(arg: str) -> str:
    return f'"{arg}"' if any(c in arg for c in " \t\"'\\$`") else arg


def install_launcher(
    data_home: str | Path | None = None, command: list[str] | None = None
) -> list[Path]:
    """Install a ``.desktop`` entry and icon so Sportstrack shows up in the application menu.

    Everything goes under ``$XDG_DATA_HOME`` (``~/.local/share``); nothing needs root.
    """
    base = Path(data_home or os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share")
    exe = shutil.which("sportstrack")
    cmd = command or ([exe] if exe else [sys.executable, "-m", "sportstrack"])
    entry = base / "applications" / "sportstrack.desktop"
    icon = base / "icons" / "hicolor" / "scalable" / "apps" / "sportstrack.svg"
    # the entry and icon of the old name (ReplayMaster, before 0.12): one entry in the menu, not two
    for old in (entry.with_name("replaymaster.desktop"), icon.with_name("replaymaster.svg")):
        old.unlink(missing_ok=True)
    entry.parent.mkdir(parents=True, exist_ok=True)
    icon.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(STATIC_DIR / "favicon.svg", icon)
    entry.write_text(
        "[Desktop Entry]\n"
        "Type=Application\n"
        f"Name={APP_NAME}\n"
        "GenericName=Sports tracking\n"
        "Comment=Multi-camera sports tracking, live and replay\n"
        f"Exec={' '.join(_quote(c) for c in [*cmd, 'gui', '--app', '--quit-when-closed'])}\n"
        "Icon=sportstrack\n"
        "Terminal=false\n"
        "Categories=AudioVideo;Video;Sports;\n"
        f"StartupWMClass={APP_NAME}\n",
        encoding="utf-8",
    )
    return [entry, icon]
