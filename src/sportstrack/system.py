"""What this machine is, asked the way each operating system answers it: memory, the CPU, administrator rights,
the signals that ask a program to stop, a port no other program can share, the user's folders, and whether this
is the Windows installation (the bundle the MSI installs).

Linux answers from ``/proc``; Windows through its documented APIs (``GlobalMemoryStatusEx``, the registry,
``IsUserAnAdmin``, ``SHGetKnownFolderPath``, ``MessageBoxW``) via ``ctypes``.  Only the standard library is used,
so this works before anything else is installed, and an answer that cannot be had is ``None`` - never an error.
"""

from __future__ import annotations

import contextlib
import json
import os
import platform
import signal
import socket
import sys
from pathlib import Path
from typing import Any, TextIO

IS_WINDOWS = sys.platform == "win32"
IS_MACOS = sys.platform == "darwin"
IS_LINUX = sys.platform.startswith("linux")

# Written next to python.exe by the Windows installer's build (packaging/windows): what the bundle holds.
BUNDLE_MARKER = "sportstrack-bundle.json"
FOLDERID_VIDEOS = "18989B1D-99B5-455B-841C-AB7C74E4DDFC"  # the user's Videos library
LOG_LIMIT = 5 * 1024 * 1024  # a windowless program's log is started afresh beyond this


# ----------------------------------------------------------------------------- memory and the CPU


def _proc(field: str, path: str = "/proc/meminfo") -> str | None:
    try:
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                if line.startswith(field):
                    return line.partition(":")[2].strip()
    except OSError:
        pass
    return None


def _meminfo_bytes(field: str) -> int | None:
    value = _proc(field + ":")
    try:
        return int(value.split()[0]) * 1024 if value else None
    except (ValueError, IndexError):
        return None


def _memory_status() -> Any | None:
    """Windows' ``MEMORYSTATUSEX``, or ``None``."""
    import ctypes
    from ctypes import wintypes

    class MEMORYSTATUSEX(ctypes.Structure):
        _fields_ = [
            ("dwLength", wintypes.DWORD),
            ("dwMemoryLoad", wintypes.DWORD),
            ("ullTotalPhys", ctypes.c_ulonglong),
            ("ullAvailPhys", ctypes.c_ulonglong),
            ("ullTotalPageFile", ctypes.c_ulonglong),
            ("ullAvailPageFile", ctypes.c_ulonglong),
            ("ullTotalVirtual", ctypes.c_ulonglong),
            ("ullAvailVirtual", ctypes.c_ulonglong),
            ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
        ]

    status = MEMORYSTATUSEX()
    status.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
    return status if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)) else None


def total_memory() -> int | None:
    """Physical memory in bytes."""
    if IS_WINDOWS:
        with contextlib.suppress(Exception):
            status = _memory_status()
            return int(status.ullTotalPhys) if status else None
        return None
    found = _meminfo_bytes("MemTotal")
    if found is None:  # macOS and the other POSIX systems
        with contextlib.suppress(ValueError, OSError, AttributeError):
            return int(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES"))
    return found


def available_memory() -> int | None:
    """Memory a program can have now without swapping, in bytes (``None`` where the system does not say)."""
    if IS_WINDOWS:
        with contextlib.suppress(Exception):
            status = _memory_status()
            return int(status.ullAvailPhys) if status else None
        return None
    return _meminfo_bytes("MemAvailable")


def cpu_model() -> str:
    """The processor's name, e.g. ``Intel(R) Core(TM) i7-12700H``."""
    if IS_WINDOWS:
        with contextlib.suppress(OSError, ImportError):
            import winreg

            key = r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, key) as k:
                name = str(winreg.QueryValueEx(k, "ProcessorNameString")[0]).strip()
                if name:
                    return name
    else:
        name = _proc("model name", "/proc/cpuinfo")
        if name:
            return name
    return platform.processor() or platform.machine()


def cpu_flags() -> frozenset[str]:
    """The CPU feature flags Linux lists in ``/proc/cpuinfo`` (empty where they are not listed)."""
    flags = _proc("flags", "/proc/cpuinfo")
    return frozenset(flags.split()) if flags else frozenset()


# ----------------------------------------------------------------------------- rights, signals, ports


def is_admin() -> bool:
    """Root on POSIX; an elevated administrator on Windows."""
    if IS_WINDOWS:
        with contextlib.suppress(Exception):
            import ctypes

            return bool(ctypes.windll.shell32.IsUserAnAdmin())
        return False
    return hasattr(os, "geteuid") and os.geteuid() == 0


def stop_signals() -> tuple[signal.Signals, ...]:
    """The signals that ask this program to finish what it is doing and stop: Ctrl+C and ``SIGTERM``, and on
    Windows also Ctrl+Break (a service wrapper or a console may send either)."""
    extra = (signal.SIGBREAK,) if IS_WINDOWS and hasattr(signal, "SIGBREAK") else ()
    return (signal.SIGINT, signal.SIGTERM, *extra)


def claim_port(sock: socket.socket) -> None:
    """Set a listening socket up before ``bind``: on Windows ``SO_REUSEADDR`` would let another program bind the
    same port and take connections meant for this one, so the port is asked for exclusively
    (``SO_EXCLUSIVEADDRUSE``); elsewhere ``SO_REUSEADDR`` only allows a quick restart, which is what is wanted."""
    if IS_WINDOWS:
        with contextlib.suppress(AttributeError, OSError):
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)  # type: ignore[attr-defined]
    else:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)


# ----------------------------------------------------------------------------- the user's folders


def known_folder(folder_id: str) -> Path | None:
    """A Windows known folder (``FOLDERID_*``, as it is configured - it may have been moved, e.g. to OneDrive)."""
    if not IS_WINDOWS:
        return None
    try:
        import ctypes
        import uuid
        from ctypes import wintypes

        class GUID(ctypes.Structure):
            _fields_ = [
                ("Data1", wintypes.DWORD),
                ("Data2", wintypes.WORD),
                ("Data3", wintypes.WORD),
                ("Data4", ctypes.c_ubyte * 8),
            ]

        guid = GUID.from_buffer_copy(uuid.UUID(folder_id).bytes_le)
        found = ctypes.c_wchar_p()
        shell32, ole32 = ctypes.windll.shell32, ctypes.windll.ole32
        shell32.SHGetKnownFolderPath.argtypes = [
            ctypes.POINTER(GUID), wintypes.DWORD, wintypes.HANDLE, ctypes.POINTER(ctypes.c_wchar_p),
        ]  # fmt: skip
        shell32.SHGetKnownFolderPath.restype = ctypes.c_long
        try:
            if shell32.SHGetKnownFolderPath(ctypes.byref(guid), 0, None, ctypes.byref(found)) != 0:
                return None
            return Path(found.value) if found.value else None
        finally:
            ole32.CoTaskMemFree(found)
    except Exception:
        return None


def videos_folder() -> Path:
    """The user's Videos folder."""
    return known_folder(FOLDERID_VIDEOS) or Path.home() / "Videos"


# ----------------------------------------------------------------------------- the Windows installation


def bundle_info(prefix: str | Path | None = None) -> dict[str, Any] | None:
    """What the Windows installer's bundle says about itself (``sportstrack-bundle.json`` next to its
    ``python.exe``), or ``None`` when this is not that installation."""
    marker = Path(sys.prefix if prefix is None else prefix) / BUNDLE_MARKER
    try:
        info = json.loads(marker.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(info, dict):
        return None
    info["_root"] = str(marker.parent)
    return info


def bundle_path(key: str, prefix: str | Path | None = None) -> Path | None:
    """A folder the bundle names (``"models"`` ...), resolved against the bundle's ``python`` folder."""
    info = bundle_info(prefix)
    value = info.get(key) if info else None
    return (Path(info["_root"]) / str(value)).resolve() if info and isinstance(value, str) else None


# ----------------------------------------------------------------------------- without a console


def redirect_windowless_output(log_file: str | Path) -> Path | None:
    """A program started without a console (``pythonw.exe``, from a Start menu shortcut) has no ``stdout`` and no
    ``stderr``: anything written to them would fail.  Send both to ``log_file`` instead (started afresh when it
    has grown beyond a few MB).  Returns the log file, or ``None`` when there is a console."""
    if sys.stdout is not None and sys.stderr is not None:
        return None
    path = Path(log_file)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists() and path.stat().st_size > LOG_LIMIT:
            # (Windows cannot rename a log another running Sportstrack holds open: then it is appended to)
            with contextlib.suppress(OSError):
                path.replace(path.with_suffix(path.suffix + ".1"))
        stream: TextIO = open(path, "a", encoding="utf-8", buffering=1)  # noqa: SIM115 (lives as long as the program)
    except OSError:
        stream = open(os.devnull, "w", encoding="utf-8")  # noqa: SIM115
        path = Path(os.devnull)
    if sys.stdout is None:
        sys.stdout = stream
    if sys.stderr is None:
        sys.stderr = stream
    return path


def show_error(title: str, text: str) -> None:
    """Tell the user in a message box (Windows; a program without a console has no other way to say it)."""
    if IS_WINDOWS:
        with contextlib.suppress(Exception):
            import ctypes

            ctypes.windll.user32.MessageBoxW(None, text, title, 0x10)  # MB_ICONERROR


__all__ = [
    "BUNDLE_MARKER",
    "IS_LINUX",
    "IS_MACOS",
    "IS_WINDOWS",
    "available_memory",
    "bundle_info",
    "bundle_path",
    "claim_port",
    "cpu_flags",
    "cpu_model",
    "is_admin",
    "known_folder",
    "redirect_windowless_output",
    "show_error",
    "stop_signals",
    "total_memory",
    "videos_folder",
]
