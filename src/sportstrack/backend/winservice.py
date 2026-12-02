"""The backend as a Windows service, without a wrapper.

The installer's *Background service* feature registers ``sportstrack-service.exe -I -X utf8 -m sportstrack service
run`` with Windows' service control manager - ``sportstrack-service.exe`` is a copy of the installation's own
``python.exe`` (signed by the Python Software Foundation), named so that the service is recognisable in the Task
Manager.  This module speaks the service protocol to Windows through ``ctypes``: it reports *starting*, *running*
and *stopped*, and a *stop* - or the machine shutting down - finishes the backend the way Ctrl+C does, so a running
session gets its end records.

The service runs as ``LocalService`` with its files in ``%ProgramData%\\Sportstrack`` (the installer gives that
account the right to write there): ``sportstrack.env`` (its settings: made with the defaults on the first start,
kept from then on), ``config`` (the access token), ``models`` (files it downloads), ``sessions``, ``cache`` and
``logs\\sportstrack.log``.
"""

from __future__ import annotations

import logging
import os
import sys
import threading
from collections.abc import Callable, MutableMapping
from pathlib import Path

from .service import WINDOWS_SERVICE, windows_settings_file

logger = logging.getLogger(__name__)

# winsvc.h / winerror.h
SERVICE_WIN32_OWN_PROCESS = 0x10
SERVICE_STOPPED, SERVICE_START_PENDING, SERVICE_STOP_PENDING, SERVICE_RUNNING = 1, 2, 3, 4
SERVICE_ACCEPT_STOP, SERVICE_ACCEPT_SHUTDOWN = 0x1, 0x4
SERVICE_CONTROL_STOP, SERVICE_CONTROL_INTERROGATE, SERVICE_CONTROL_SHUTDOWN = 1, 4, 5
NO_ERROR, ERROR_CALL_NOT_IMPLEMENTED, ERROR_SERVICE_SPECIFIC_ERROR = 0, 120, 1066
ERROR_FAILED_SERVICE_CONTROLLER_CONNECT = 1063
START_WAIT_HINT_MS = 60_000  # importing OpenCV and NumPy on a slow disk takes a while
STOP_WAIT_HINT_MS = 50_000  # a running session is finished properly first (45 s, as on Linux)

DEFAULT_SETTINGS = """\
# Sportstrack service settings - read when the service starts.
# Change a value, then restart the service as administrator:  Restart-Service Sportstrack
# Every setting is described in docs/backend.md.  The service keeps its files in this folder.

SPORTSTRACK_HOST=127.0.0.1
SPORTSTRACK_PORT=8765
SPORTSTRACK_LOG_LEVEL=info

# Reachable from the network? Set SPORTSTRACK_HOST=0.0.0.0 and allow the port in Windows Firewall: an access
# token is then required; it is made once and kept in config\\token here.  The link that signs a browser in:
#   sportstrack token --url --env-file "%ProgramData%\\Sportstrack\\sportstrack.env"
# SPORTSTRACK_ALLOW_HOSTS=replay.example.com
# Start tracking by itself on every camera and stream that is connected:
# SPORTSTRACK_AUTOSTART=1
# Somewhere else for the sessions (the service account must be allowed to write there):
# SPORTSTRACK_SESSIONS_DIR=D:\\Sportstrack\\sessions
"""


def service_home(environ: MutableMapping[str, str] | None = None) -> Path:
    """``%ProgramData%\\Sportstrack``: where the service keeps everything."""
    return windows_settings_file(dict(os.environ if environ is None else environ)).parent


def service_folders(environ: MutableMapping[str, str] | None = None) -> Path:
    """Point the backend at the service's folders - its settings file names none: the access token, the cache and
    the sessions are in ``%ProgramData%\\Sportstrack`` - unless something says otherwise.  Returns that folder."""
    env = os.environ if environ is None else environ
    home = service_home(env)
    for key, value in (
        ("SPORTSTRACK_CONFIG_DIR", home / "config"),
        ("SPORTSTRACK_DATA_DIR", home),
        ("SPORTSTRACK_CACHE_DIR", home / "cache"),
        ("SPORTSTRACK_SESSIONS_DIR", home / "sessions"),
    ):
        env.setdefault(key, str(value))
    return home


def prepare(environ: MutableMapping[str, str] | None = None) -> Path:
    """Point the backend at the service's folders, make sure they exist, and return its settings file - written
    with the defaults when there is none yet."""
    home = service_folders(environ)
    home.mkdir(parents=True, exist_ok=True)
    settings = home / "sportstrack.env"
    if not settings.exists():
        settings.write_text(DEFAULT_SETTINGS, encoding="utf-8")
    return settings


def serve(stop: threading.Event, on_ready: Callable[..., object]) -> int:
    """The backend, as the service runs it: its settings file, then :func:`~sportstrack.backend.serve.run_backend`
    until ``stop`` is set.  Returns the backend's exit code."""
    from .paths import BackendSettings
    from .serve import parse_env_file, run_backend

    settings_file = prepare()
    os.environ.update(parse_env_file(settings_file))
    try:
        settings = BackendSettings.from_env()
    except ValueError as exc:
        logger.error("%s (in %s)", exc, settings_file)
        return 2
    return run_backend(settings, stop_event=stop, on_ready=on_ready)


def run(serve_fn: Callable[[threading.Event, Callable[..., object]], int] = serve) -> int:
    """Run as the Windows service; returns when it has stopped.  Started any other way it says so and returns 2."""
    import ctypes
    from ctypes import wintypes

    advapi32 = ctypes.WinDLL("advapi32", use_last_error=True)  # type: ignore[attr-defined]

    class ServiceStatus(ctypes.Structure):
        _fields_ = [
            (name, wintypes.DWORD)
            for name in (
                "dwServiceType", "dwCurrentState", "dwControlsAccepted", "dwWin32ExitCode",
                "dwServiceSpecificExitCode", "dwCheckPoint", "dwWaitHint",
            )
        ]  # fmt: skip

    handler_ex = ctypes.WINFUNCTYPE(  # type: ignore[attr-defined]
        wintypes.DWORD, wintypes.DWORD, wintypes.DWORD, wintypes.LPVOID, wintypes.LPVOID
    )
    service_main_fn = ctypes.WINFUNCTYPE(None, wintypes.DWORD, ctypes.POINTER(wintypes.LPWSTR))  # type: ignore[attr-defined]

    class ServiceTableEntry(ctypes.Structure):
        _fields_ = [("lpServiceName", wintypes.LPWSTR), ("lpServiceProc", service_main_fn)]

    advapi32.RegisterServiceCtrlHandlerExW.argtypes = [
        wintypes.LPCWSTR,
        handler_ex,
        wintypes.LPVOID,
    ]
    advapi32.RegisterServiceCtrlHandlerExW.restype = wintypes.HANDLE
    advapi32.SetServiceStatus.argtypes = [wintypes.HANDLE, ctypes.POINTER(ServiceStatus)]
    advapi32.SetServiceStatus.restype = wintypes.BOOL
    advapi32.StartServiceCtrlDispatcherW.argtypes = [ctypes.POINTER(ServiceTableEntry)]
    advapi32.StartServiceCtrlDispatcherW.restype = wintypes.BOOL

    stop = threading.Event()
    status = ServiceStatus(
        SERVICE_WIN32_OWN_PROCESS, SERVICE_START_PENDING, 0, 0, 0, 0, START_WAIT_HINT_MS
    )
    lock = threading.Lock()
    outcome = {"handle": None, "code": 0}

    def report(state: int, wait_hint_ms: int = 0, exit_code: int = 0) -> None:
        with lock:
            status.dwCurrentState = state
            status.dwControlsAccepted = (
                0
                if state == SERVICE_START_PENDING
                else SERVICE_ACCEPT_STOP | SERVICE_ACCEPT_SHUTDOWN
            )
            status.dwCheckPoint = (
                0 if state in (SERVICE_RUNNING, SERVICE_STOPPED) else status.dwCheckPoint + 1
            )
            status.dwWaitHint = wait_hint_ms
            status.dwWin32ExitCode = ERROR_SERVICE_SPECIFIC_ERROR if exit_code else NO_ERROR
            status.dwServiceSpecificExitCode = exit_code
            if outcome["handle"]:
                advapi32.SetServiceStatus(outcome["handle"], ctypes.byref(status))

    @handler_ex
    def handler(control, _event_type, _event_data, _context):
        if control in (SERVICE_CONTROL_STOP, SERVICE_CONTROL_SHUTDOWN):
            logger.info("Windows asks the service to stop")
            report(SERVICE_STOP_PENDING, STOP_WAIT_HINT_MS)
            stop.set()
            return NO_ERROR
        return NO_ERROR if control == SERVICE_CONTROL_INTERROGATE else ERROR_CALL_NOT_IMPLEMENTED

    @service_main_fn
    def service_main(_argc, _argv):
        outcome["handle"] = advapi32.RegisterServiceCtrlHandlerExW(WINDOWS_SERVICE, handler, None)
        if not outcome["handle"]:
            return
        # running from here on: readiness is what /readyz says.  (The installer waits for this state, and on a first
        # start - every new file scanned by the antivirus - importing the packages can outlast its patience.)
        report(SERVICE_RUNNING)
        try:
            code = serve_fn(stop, lambda *_: logger.info("the service is ready"))
        except Exception:
            logger.exception("the service stopped with an error")
            code = 1
        outcome["code"] = code
        report(SERVICE_STOPPED, exit_code=code)

    table = (ServiceTableEntry * 2)(
        ServiceTableEntry(WINDOWS_SERVICE, service_main), ServiceTableEntry(None, service_main_fn())
    )
    if not advapi32.StartServiceCtrlDispatcherW(table):
        error = ctypes.get_last_error()  # type: ignore[attr-defined]
        if error == ERROR_FAILED_SERVICE_CONTROLLER_CONNECT:
            print(
                f"This is what the Windows service runs; Windows starts it: Start-Service {WINDOWS_SERVICE}\n"
                "(to run the backend in this window: sportstrack serve)",
                file=sys.stderr,
            )
            return 2
        raise OSError(error, "StartServiceCtrlDispatcherW failed")
    return int(outcome["code"])


__all__ = ["DEFAULT_SETTINGS", "prepare", "run", "serve", "service_folders", "service_home"]
