"""Starting the GUI from the command line, and installing a desktop launcher."""

from __future__ import annotations

import contextlib
import ipaddress
import json
import os
import secrets
import shutil
import signal
import subprocess
import sys
import threading
import time
import urllib.request
import webbrowser
from collections.abc import Callable, Mapping
from pathlib import Path

from .. import system
from .app import APP_NAME, STATIC_DIR, GuiServer
from .prefs import PrefsStore

CHROMIUM_BROWSERS = (
    "chromium", "chromium-browser", "google-chrome", "google-chrome-stable", "chrome",
    "brave-browser", "microsoft-edge", "vivaldi",
)  # fmt: skip
# Windows: (the executable 'App Paths' registers, its folder under Program Files or the user's LocalAppData)
WINDOWS_BROWSERS = (
    ("msedge.exe", ("Microsoft", "Edge", "Application")),  # (part of Windows 10 and 11)
    ("chrome.exe", ("Google", "Chrome", "Application")),
    ("brave.exe", ("BraveSoftware", "Brave-Browser", "Application")),
)
ICON = STATIC_DIR / "sportstrack.ico"


def is_loopback(host: str) -> bool:
    if host == "localhost":
        return True
    with contextlib.suppress(ValueError):
        return ipaddress.ip_address(host.strip("[]")).is_loopback
    return False


def _app_path(exe: str) -> str | None:
    """Where Windows' 'App Paths' says an installed program is (for the user, then for the machine)."""
    try:
        import winreg
    except ImportError:
        return None
    for root in (winreg.HKEY_CURRENT_USER, winreg.HKEY_LOCAL_MACHINE):
        key = rf"SOFTWARE\Microsoft\Windows\CurrentVersion\App Paths\{exe}"
        try:
            with winreg.OpenKey(root, key) as k:
                value = winreg.QueryValue(k, None)
        except OSError:
            continue
        if value:
            return value.strip('"')
    return None


def _windows_browsers(environ: Mapping[str, str] | None = None) -> list[str]:
    env = os.environ if environ is None else environ
    found: list[str] = []
    for exe, folder in WINDOWS_BROWSERS:
        candidates = [_app_path(exe)] + [
            str(Path(env[var]).joinpath(*folder, exe))
            for var in ("ProgramFiles", "ProgramFiles(x86)", "LOCALAPPDATA")
            if env.get(var)
        ]
        hit = next((c for c in candidates if c and Path(c).is_file()), None)
        if hit and hit not in found:
            found.append(hit)
    return found


def app_window_browsers() -> list[str]:
    """Browsers that can show the GUI as a window of its own (Chromium's ``--app`` mode), the best first: on
    Windows Edge, Chrome, Brave (found where Windows registers them - they are not on the PATH), elsewhere
    whichever Chromium browser is on the PATH."""
    if system.IS_WINDOWS:
        return _windows_browsers()
    return [exe for name in CHROMIUM_BROWSERS if (exe := shutil.which(name))]


def open_in_browser(url: str, app_mode: bool = False) -> str:
    """Open ``url``; returns how (``"app window"``, ``"browser"`` or ``"none"``)."""
    if app_mode:
        for exe in app_window_browsers():
            args = [exe, f"--app={url}", "--window-size=1440,900"]
            if system.IS_LINUX:
                args.append(
                    f"--class={APP_NAME}"
                )  # (the window's class, for the desktop's launcher)
            detach: dict = (
                {"creationflags": getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0x200)}
                if system.IS_WINDOWS
                else {"start_new_session": True}
            )
            try:
                subprocess.Popen(
                    args, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, **detach
                )
            except OSError:
                continue
            return "app window"
    try:
        return "browser" if webbrowser.open(url) else "none"
    except webbrowser.Error:
        return "none"


def running_backend(host: str, port: int, timeout: float = 2.0) -> str | None:
    """The address of a Sportstrack that already answers on this machine's ``port`` (the service, or the GUI
    started a moment ago), else ``None``."""
    if not port or not (is_loopback(host) or host in ("", "0.0.0.0", "::")):
        return None
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/healthz", timeout=timeout) as reply:
            body = json.loads(reply.read(4096).decode("utf-8"))
    except (OSError, ValueError):
        return None
    if isinstance(body, dict) and body.get("status") == "ok" and "version" in body:
        return f"http://localhost:{port}/"
    return None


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
        running = running_backend(host, port) if open_browser else None
        if running:  # the port is taken by Sportstrack itself: show that one rather than fail
            announce(f"{APP_NAME} is already running at {running}; opening it")
            if open_in_browser(running, app_mode) == "none":
                announce("(no browser could be opened; open the address above yourself)")
            return 0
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
        for sig in system.stop_signals():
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


def install_windows_shortcut(
    programs: str | Path | None = None,
    run: Callable[..., subprocess.CompletedProcess] = subprocess.run,
) -> Path:
    """A Start menu shortcut (for you, no administrator needed) that opens the GUI in a window of its own, through
    ``pythonw.exe`` - without a console.  Made by Windows itself (PowerShell's ``WScript.Shell``); the values
    travel in the environment, so nothing in them has to be quoted."""
    base = Path(programs) if programs else (
        Path(os.environ.get("APPDATA") or Path.home() / "AppData" / "Roaming")
        / "Microsoft" / "Windows" / "Start Menu" / "Programs"
    )  # fmt: skip
    link = base / f"{APP_NAME}.lnk"
    pythonw = Path(sys.executable).with_name("pythonw.exe")
    script = (
        "$s = (New-Object -ComObject WScript.Shell).CreateShortcut($env:ST_LINK); "
        "$s.TargetPath = $env:ST_TARGET; $s.Arguments = $env:ST_ARGS; $s.IconLocation = $env:ST_ICON; "
        "$s.WorkingDirectory = $env:ST_DIR; $s.Description = 'Multi-camera sports tracking'; $s.Save()"
    )
    env = {
        **os.environ,
        "ST_LINK": str(link),
        "ST_TARGET": str(pythonw if pythonw.is_file() else sys.executable),
        "ST_ARGS": "-m sportstrack gui --app --quit-when-closed",
        "ST_ICON": str(ICON),
        "ST_DIR": str(Path.home()),
    }
    base.mkdir(parents=True, exist_ok=True)
    run(
        ["powershell", "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-Command", script],
        env=env, check=True, capture_output=True, text=True,
    )  # fmt: skip
    return link


def install_launcher(
    data_home: str | Path | None = None, command: list[str] | None = None
) -> list[Path]:
    """Install a ``.desktop`` entry and icon so Sportstrack shows up in the application menu (on Windows: a Start
    menu shortcut, :func:`install_windows_shortcut`).

    Everything goes under ``$XDG_DATA_HOME`` (``~/.local/share``); nothing needs root.
    """
    if system.IS_WINDOWS:
        return [install_windows_shortcut()]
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
