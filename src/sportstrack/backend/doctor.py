"""Readiness checks: is this machine ready to run the backend, and if not, what exactly is missing?

``sportstrack doctor`` runs them all and says, for every problem, what to do about it.  The server runs a
quick subset of the same checks behind ``/readyz``, so an orchestrator (systemd, Docker, Kubernetes) knows
whether the backend can do its job - not just whether the process is alive.

Every check returns one of

* ``ok``    ready
* ``warn``  works, but something is worth fixing (a camera that cannot be opened, little free disk ...)
* ``fail``  the backend cannot do its job (a missing model, a folder it cannot write to ...)
* ``skip``  does not apply here (cameras on a machine without any, the network check offline ...)

and a ``fix`` - a command to run or a thing to change.  The checks read the system through a
:class:`Context`, so tests can give them any kind of machine.
"""

from __future__ import annotations

import importlib
import importlib.metadata
import importlib.util
import os
import platform
import shutil
import socket
import sys
import time
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .. import __version__, system
from . import paths, weights
from .paths import BackendSettings

OK, WARN, FAIL, SKIP = "ok", "warn", "fail", "skip"

MIB = 1 << 20
GIB = 1 << 30
MIN_FREE_FAIL = 200 * MIB  # below this a recording cannot even start
MIN_FREE_WARN = 5 * GIB  # video fills a disk quickly
MIN_RAM_WARN = 4 * GIB  # the models and their copies need about 1-2 GiB


@dataclass
class Check:
    id: str
    title: str
    status: str
    summary: str
    detail: str = ""
    fix: str = ""
    data: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "title": self.title,
            "status": self.status,
            "summary": self.summary,
            **({"detail": self.detail} if self.detail else {}),
            **({"fix": self.fix} if self.fix else {}),
            **({"data": self.data} if self.data else {}),
        }


@dataclass
class Report:
    checks: list[Check]
    created: float = field(default_factory=time.time)

    def count(self, status: str) -> int:
        return sum(1 for c in self.checks if c.status == status)

    @property
    def ok(self) -> bool:
        """Nothing that stops the backend doing its job."""
        return self.count(FAIL) == 0

    def exit_code(self, strict: bool = False) -> int:
        """0 ready, 2 something fails; with ``strict`` 1 when there are only warnings."""
        if self.count(FAIL):
            return 2
        return 1 if strict and self.count(WARN) else 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "ready": self.ok,
            "version": __version__,
            "counts": {s: self.count(s) for s in (OK, WARN, FAIL, SKIP)},
            "checks": [c.to_dict() for c in self.checks],
        }

    def render(self, unicode: bool | None = None) -> str:
        """The report as text, with the fix under every problem."""
        if unicode is None:
            unicode = (getattr(sys.stdout, "encoding", None) or "").lower().startswith("utf")
        marks = (
            {OK: "✓", WARN: "!", FAIL: "✗", SKIP: "-"}
            if unicode
            else {OK: "ok", WARN: "!!", FAIL: "XX", SKIP: "--"}
        )
        width = max((len(c.id) for c in self.checks), default=0)
        lines = [
            f"Sportstrack backend check - sportstrack {__version__}, Python {platform.python_version()}, "
            f"{platform.system()} {platform.machine()}",
            "",
        ]
        for c in self.checks:
            lines.append(f"  {marks[c.status]:<2} {c.id:<{width}}  {c.summary}")
            pad = " " * (width + 7)
            for text in c.detail.splitlines():
                lines.append(f"{pad}{text}")
            if c.fix and c.status in (WARN, FAIL):
                lines.append(f"{pad}fix: {c.fix}")
        problems, warnings = self.count(FAIL), self.count(WARN)
        lines.append("")
        if problems:
            lines.append(
                f"Not ready: {problems} problem{'s' * (problems != 1)}"
                + (f", {warnings} warning{'s' * (warnings != 1)}" if warnings else "")
                + "."
            )
        elif warnings:
            lines.append(f"Ready, with {warnings} warning{'s' * (warnings != 1)}.")
        else:
            lines.append("Ready.")
        return "\n".join(lines)


# ----------------------------------------------------------------------------- what the checks look at


def _port_is_free(host: str, port: int) -> bool:
    if port == 0:
        return True
    try:
        with socket.socket(socket.AF_INET6 if ":" in host else socket.AF_INET) as s:
            system.claim_port(
                s
            )  # (on Windows exclusively: a shared bind would say a busy port is free)
            s.bind((host or "0.0.0.0", port))
        return True
    except OSError:
        return False


def _reachable(host: str, port: int = 443, timeout: float = 3.0) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def _installed_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _gpu_report() -> Any:
    from ..gpu import detect_gpus

    return detect_gpus(ram_bytes=system.total_memory())


def _list_cameras() -> list[Any]:
    from ..live.devices import list_capture_devices

    return list(list_capture_devices(include_unusable=True))


@dataclass
class Context:
    """The machine as the checks see it.  Everything is replaceable, so a test can describe any machine."""

    settings: BackendSettings = field(default_factory=BackendSettings)
    environ: Mapping[str, str] = field(default_factory=lambda: os.environ)
    online: bool = False  # also try the network (the model download host)
    deep: bool = True  # compare model files byte by byte (reads them); off for a quick answer
    serving: bool = False  # the server is already running (its port is, of course, taken)
    import_module: Callable[[str], Any] = importlib.import_module
    find_spec: Callable[[str], Any] = importlib.util.find_spec
    installed: Callable[[str], str | None] = (
        _installed_version  # version of an installed distribution
    )
    which: Callable[[str], str | None] = shutil.which
    disk_usage: Callable[[Path], Any] = shutil.disk_usage
    cameras: Callable[[], list[Any]] = _list_cameras
    gpus: Callable[[], Any] = _gpu_report  # the NVIDIA GPUs (a sportstrack.gpu.GpuReport)
    memory: Callable[[], int | None] = system.total_memory
    cpu_count: Callable[[], int | None] = os.cpu_count
    cpu_model: Callable[[], str] = system.cpu_model
    system: Callable[[], str] = platform.system
    port_free: Callable[[str, int], bool] = _port_is_free
    reachable: Callable[[str], bool] = _reachable
    python_version: tuple[int, ...] = tuple(sys.version_info[:3])

    # ---- derived
    def sessions_dir(self) -> Path:
        if self.settings.sessions_dir:
            return Path(self.settings.sessions_dir)
        try:
            from ..gui.prefs import PrefsStore

            return (
                PrefsStore().sessions_dir
            )  # (what the saved settings say; reading changes nothing)
        except Exception:
            return paths.default_sessions_dir()

    def config(self) -> Any:
        """The tracking configuration a session would run with (defaults + saved settings)."""
        from ..config import Config

        try:
            from ..gui.prefs import PrefsStore

            return PrefsStore().build_config()
        except Exception:
            return Config()


def _nearest_existing(path: Path) -> Path:
    path = path.expanduser()
    for candidate in (path, *path.parents):
        if candidate.exists():
            return candidate
    return Path(".")


def _writable(path: Path) -> tuple[bool, str]:
    """Can files be created in ``path`` (or, if it is not there yet, in the folder it would be made in)?"""
    target = _nearest_existing(path)
    if not target.is_dir():
        return False, f"{target} is not a folder"
    if not os.access(target, os.W_OK | os.X_OK):
        return False, f"{target} is not writable by this user"
    return True, str(target)


# ----------------------------------------------------------------------------- the checks


def check_python(ctx: Context) -> Check:
    version = ".".join(map(str, ctx.python_version))
    if ctx.python_version < (3, 10):
        return Check(
            "python", "Python", FAIL, f"Python {version} is too old (3.10 or newer is needed)",
            fix="install Python 3.10+ (3.12 recommended) and reinstall sportstrack with it",
        )  # fmt: skip
    return Check("python", "Python", OK, f"Python {version}", data={"executable": sys.executable})


def check_platform(ctx: Context) -> Check:
    name, machine = ctx.system(), platform.machine()
    if name == "Linux":
        return Check("platform", "Platform", OK, f"Linux {machine}", data={"system": name})
    if name == "Windows":
        bundle = system.bundle_info()
        how = (
            f"installed by the Windows installer in {Path(bundle['_root']).parent}"
            if bundle
            else ""
        )
        return Check("platform", "Platform", OK, f"Windows {platform.release()} {machine}", detail=how,
                     data={"system": name, "bundle": bool(bundle)})  # fmt: skip
    return Check(
        "platform", "Platform", WARN, f"{name} {machine}: cameras are not listed here",
        detail="A camera is opened by its number (0, 1 ...); video files and network streams work everywhere.",
        data={"system": name},
    )  # fmt: skip


# Ultralytics asks for `opencv-python` next to our `opencv-python-headless`: both write the same `cv2` files over
# each other, and the full build needs libGL, which a server does not have.  Keeping only the headless one fixes it.
OPENCV_FIX = (
    "pip uninstall -y opencv-python opencv-python-headless && pip install opencv-python-headless"
)


def check_packages(ctx: Context) -> Check:
    versions: dict[str, str] = {}
    missing: list[str] = []
    reasons: dict[str, str] = {}
    for module, label in (
        ("numpy", "numpy"),
        ("scipy", "scipy"),
        ("cv2", "OpenCV"),
        ("yaml", "PyYAML"),
    ):
        try:
            mod = ctx.import_module(module)
            versions[label] = str(getattr(mod, "__version__", "?"))
        except Exception as exc:
            missing.append(label)
            reasons[label] = str(exc)
    if missing:
        if "libGL" in reasons.get("OpenCV", "") or "libgthread" in reasons.get("OpenCV", ""):
            return Check(
                "packages", "Core packages", FAIL, "OpenCV is installed but needs a graphics library this machine lacks",
                detail=reasons["OpenCV"],
                fix=OPENCV_FIX + "   (or: apt-get install -y libgl1 libglib2.0-0)",
            )  # fmt: skip
        return Check(
            "packages", "Core packages", FAIL, f"missing: {', '.join(missing)}",
            detail="; ".join(f"{k}: {v}" for k, v in reasons.items()) or "",
            fix="pip install --upgrade sportstrack   (or run the installer again)",
        )  # fmt: skip
    from ..gui.app import STATIC_DIR

    if not (Path(STATIC_DIR) / "index.html").is_file():
        return Check(
            "packages", "Core packages", FAIL, "the web interface files are missing from the installation",
            detail=f"expected {STATIC_DIR}/index.html",
            fix="reinstall sportstrack (a source checkout needs `pip install -e .`)",
        )  # fmt: skip
    return Check(
        "packages",
        "Core packages",
        OK,
        ", ".join(f"{k} {v}" for k, v in versions.items()),
        data=versions,
    )


def check_opencv(ctx: Context) -> Check:
    try:
        info = ctx.import_module("cv2").getBuildInformation()
    except Exception:
        return Check("opencv", "OpenCV video support", SKIP, "OpenCV is not available")

    def yes(label: str) -> bool:
        for line in info.splitlines():
            if line.strip().startswith(label):
                return "YES" in line
        return False

    ffmpeg = yes("FFMPEG:")
    v4l = yes("v4l/v4l2:") or yes("V4L/V4L2:")
    windows = ctx.system() == "Windows"
    dshow = yes("DirectShow:")
    data: dict[str, Any] = {"ffmpeg": ffmpeg, "v4l2": v4l}
    if windows:
        data["directshow"] = dshow
    if ctx.installed("opencv-python") and ctx.installed("opencv-python-headless"):
        return Check(
            "opencv", "OpenCV video support", WARN,
            "opencv-python and opencv-python-headless are both installed: they overwrite each other's files"
            + ("" if windows else ", and the full build needs a graphics library (libGL) that servers do not have"),
            fix=OPENCV_FIX, data={**data, "double_install": True},
        )  # fmt: skip
    problems = []
    if not ffmpeg:
        problems.append("no FFmpeg: video files and network streams cannot be read")
    if ctx.system() == "Linux" and not v4l:
        problems.append("no V4L2: cameras cannot be read")
    if windows and not dshow:
        problems.append("no DirectShow: cameras cannot be read")
    if problems:
        return Check(
            "opencv", "OpenCV video support", WARN, "; ".join(problems),
            fix="pip install --force-reinstall opencv-python-headless   (the distribution's OpenCV may lack them)",
            data=data,
        )  # fmt: skip
    cameras = " and DirectShow" if windows and dshow else (" and V4L2" if v4l else "")
    return Check("opencv", "OpenCV video support", OK, "FFmpeg" + cameras, data=data)


def _models_status(ctx: Context) -> str:
    return FAIL if ctx.settings.require_models else WARN


def check_models(ctx: Context) -> Check:
    missing = [m for m in ("ultralytics", "torch") if ctx.find_spec(m) is None]
    if missing:
        return Check(
            "models", "Detection models", _models_status(ctx),
            f"not installed: {', '.join(missing)} (real tracking needs them; the demo does not)",
            fix="pip install 'sportstrack[models]'   (CPU only: add --extra-index-url https://download.pytorch.org/whl/cpu)",
        )  # fmt: skip
    data: dict[str, Any] = {}
    try:
        torch = ctx.import_module("torch")
        data["torch"] = str(torch.__version__)
        from ..detection.device import resolve_device

        device = resolve_device(None)
        data["device"] = device
        if device.startswith("cuda"):
            data["gpu"] = torch.cuda.get_device_name(0)
    except Exception as exc:
        return Check("models", "Detection models", _models_status(ctx), f"torch does not load: {exc}", data=data,
                     fix="reinstall torch for this machine: https://pytorch.org/get-started/locally/")  # fmt: skip
    where = f"on {data['gpu']}" if "gpu" in data else f"on the {data['device']}"
    return Check(
        "models", "Detection models", OK, f"ultralytics + torch {data['torch']} {where}", data=data
    )


def check_weights(ctx: Context) -> Check:
    cfg = ctx.config()
    wanted = [(cfg.pose.weights, "people"), (cfg.equipment.weights, "objects")]
    problems: list[str] = []
    notes: list[str] = []
    search = paths.models_search_path(ctx.environ)
    data: dict[str, Any] = {
        "models_dir": str(search[0]),
        "models_search_path": [str(d) for d in search],
    }
    for name, role in wanted:
        found = weights.find(name, search)
        if found is None:
            problems.append(f"{name} ({role}) is missing")
            continue
        info = weights.MANIFEST.get(Path(name).name)
        if info is None:
            notes.append(f"{found.name} is a custom file (not checked)")
            continue
        if not ctx.deep:
            notes.append(f"{found.name} is there")
        else:
            state = weights.status([found.name], found.parent)[0]
            if state.ok is False:
                return Check(
                    "weights", "Model files", FAIL, f"{found.name} is damaged ({state.problem})",
                    detail=str(found), fix=f"sportstrack models fetch --force {found.name}", data=data,
                )  # fmt: skip
            notes.append(f"{found.name} verified")
    if problems:
        status = _models_status(ctx)
        return Check(
            "weights", "Model files", status, "; ".join(problems),
            detail=f"looked in {' and '.join(data['models_search_path'])}",
            fix="sportstrack models fetch   (downloads and verifies them)", data=data,
        )  # fmt: skip
    return Check("weights", "Model files", OK, "; ".join(notes), data=data)


def check_hardware(ctx: Context) -> Check:
    cores = ctx.cpu_count() or 1
    ram = ctx.memory()
    from ..detection.runtime import cpu_bf16

    bf16 = cpu_bf16()
    data: dict[str, Any] = {"cpu_cores": cores, "cpu": ctx.cpu_model(), "bf16": bf16}
    parts = [f"{cores} CPU core{'s' * (cores != 1)}"]
    if ram:
        data["ram_gib"] = round(ram / GIB, 1)
        parts.append(f"{ram / GIB:.1f} GiB RAM")
    note = {
        "amx": "bfloat16 matrix units (AMX): the models run about 3x faster",
        "avx512": "AVX512-BF16: bfloat16 is measured at the first session and used if faster",
    }.get(bf16 or "", "")
    if ram is not None and ram < MIN_RAM_WARN:
        return Check(
            "hardware", "Hardware", WARN, ", ".join(parts) + " - little memory",
            detail=f"The models and their copies want about 1-2 GiB; with {ram / GIB:.1f} GiB use "
            "live.inference_workers: 1 or a smaller model (yolov8n-pose.pt).",
            fix="sportstrack models fetch yolov8n-pose.pt, then set pose.weights in the settings", data=data,
        )  # fmt: skip
    return Check("hardware", "Hardware", OK, ", ".join(parts), detail=note, data=data)


def check_gpu(ctx: Context) -> Check:
    """NVIDIA GPUs: are there any, and does the installed PyTorch have kernels for them?"""
    from ..gpu import advise, check_installed

    report = ctx.gpus()
    if not report.gpus:
        return Check(
            "gpu", "GPU", SKIP, "no NVIDIA GPU: tracking and video generation run on the CPU",
            detail=report.problem, data={"gpus": []},
        )  # fmt: skip
    system = ctx.system()
    names = (
        "; ".join(
            f"{g.name} ({'?' if g.memory_gb is None else f'{g.memory_gb:.0f}'} GB"
            + (f", {g.arch.name} {g.arch.sm}" if g.arch else "")
            + ")"
            for g in report.visible
        )
        or "all hidden by CUDA_VISIBLE_DEVICES"
    )
    advice = advise(report, system=system)
    try:
        torch = ctx.import_module("torch")
    except Exception:
        torch = None
    findings = check_installed(report, torch, system=system)
    data: dict[str, Any] = {
        "gpus": [g.to_dict() for g in report.gpus],
        "driver": report.driver,
        "torch_build": advice.tag,
        "findings": [f.to_dict() for f in findings],
    }
    problems = [f for f in findings if f.level in ("error", "warn")]
    if problems:
        worst = next((f for f in problems if f.level == "error"), problems[0])
        return Check(
            "gpu", "GPU", WARN, f"{names}: {worst.message}",
            detail="; ".join(f.message for f in problems[1:]), fix=worst.fix or (advice.pip if advice.ok else ""), data=data,
        )  # fmt: skip
    ver = getattr(torch, "__version__", "?")
    return Check("gpu", "GPU", OK, f"{names}: PyTorch {ver} has kernels for it", data=data)


def check_cameras(ctx: Context) -> Check:
    if ctx.system() not in ("Linux", "Windows"):
        return Check(
            "cameras",
            "Cameras",
            SKIP,
            "cameras are listed on Linux (V4L2) and Windows (DirectShow)",
        )
    try:
        found = ctx.cameras()
    except Exception as exc:
        return Check("cameras", "Cameras", WARN, f"could not list the cameras: {exc}")
    usable = [d for d in found if not getattr(d, "error", None)]
    blocked = [d for d in found if getattr(d, "error", None)]
    if blocked:
        detail = "\n".join(f"{d.path}: {d.error}" for d in blocked)
        return Check(
            "cameras", "Cameras", WARN,
            f"{len(blocked)} camera{'s' * (len(blocked) != 1)} found but cannot be opened",
            detail=detail,
            fix="sudo usermod -aG video $USER   (then log in again; a service needs SupplementaryGroups=video)",
            data={"usable": len(usable), "blocked": len(blocked)},
        )  # fmt: skip
    if not found:
        return Check(
            "cameras", "Cameras", OK, "no camera connected (video files and network streams still work)",
            data={"usable": 0, "blocked": 0},
        )  # fmt: skip
    names = ", ".join(f"{d.path} ({d.name})" if getattr(d, "name", "") else d.path for d in usable)
    return Check("cameras", "Cameras", OK, f"{len(usable)} camera{'s' * (len(usable) != 1)}: {names}",
                 data={"usable": len(usable), "blocked": 0})  # fmt: skip


def check_ffmpeg(ctx: Context) -> Check:
    exe = ctx.which("ffmpeg")
    if exe:
        return Check("ffmpeg", "ffmpeg", OK, exe)
    return Check(
        "ffmpeg", "ffmpeg", WARN, "not installed (optional: annotated clips from `track-video` stay MPEG-4)",
        fix="sudo apt install ffmpeg",
    )  # fmt: skip


def check_storage(ctx: Context) -> Check:
    sessions = ctx.sessions_dir()
    data: dict[str, Any] = {"sessions_dir": str(sessions)}
    ok, where = _writable(sessions)
    if not ok:
        return Check(
            "storage", "Storage", FAIL, f"cannot write sessions to {sessions}", detail=where,
            fix=f"make it writable (sudo install -d -o $USER {sessions}) or choose another with --sessions / SPORTSTRACK_SESSIONS_DIR",
            data=data,
        )  # fmt: skip
    try:
        free = ctx.disk_usage(_nearest_existing(sessions)).free
    except OSError as exc:
        return Check(
            "storage",
            "Storage",
            WARN,
            f"cannot tell how much room {sessions} has: {exc}",
            data=data,
        )
    data["free_gib"] = round(free / GIB, 1)
    others = [
        ("models", paths.models_dir(ctx.environ)),
        ("settings", paths.config_dir(ctx.environ)),
    ]
    for label, folder in others:
        good, why = _writable(folder)
        if not good:
            return Check(
                "storage", "Storage", FAIL, f"cannot write the {label} folder {folder}", detail=why,
                fix=f"make it writable, or move it with SPORTSTRACK_{'MODELS' if label == 'models' else 'CONFIG'}_DIR",
                data=data,
            )  # fmt: skip
    if free < MIN_FREE_FAIL:
        return Check("storage", "Storage", FAIL, f"only {free / MIB:.0f} MiB free for {sessions}",
                     fix="free some disk space or choose another sessions folder", data=data)  # fmt: skip
    if free < MIN_FREE_WARN:
        return Check(
            "storage", "Storage", WARN, f"{free / GIB:.1f} GiB free for {sessions} (video fills a disk quickly)",
            fix="free some disk space or choose another sessions folder", data=data,
        )  # fmt: skip
    return Check("storage", "Storage", OK, f"{sessions}: {free / GIB:.0f} GiB free", data=data)


def check_settings(ctx: Context) -> Check:
    problems: list[str] = []
    try:
        BackendSettings.from_env(ctx.environ)
    except ValueError as exc:
        problems.append(str(exc))
    prefs_file = paths.config_dir(ctx.environ) / "gui.json"
    if prefs_file.is_file():
        import json

        try:
            json.loads(prefs_file.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            return Check(
                "settings", "Settings", WARN, f"{prefs_file} cannot be read ({exc}); the defaults are used",
                fix=f"fix or delete {prefs_file}",
            )  # fmt: skip
    if problems:
        return Check("settings", "Settings", FAIL, "; ".join(problems),
                     fix="correct the SPORTSTRACK_* variable (see docs/backend.md)")  # fmt: skip
    # the project's old name (ReplayMaster, before 0.12): still read, but say what to rename
    old_vars, old_dirs = paths.legacy_variables(ctx.environ), paths.legacy_folders(ctx.environ)
    if old_vars or old_dirs:
        fixes = [f"rename {v} to {paths.PREFIX}{v[len(paths.LEGACY_PREFIX) :]}" for v in old_vars]
        fixes += [
            f"move what is in {old} into {new}" if new.exists() else f"mv {old} {new}"
            for old, new in old_dirs
        ]
        found = [*old_vars, *(str(old) for old, _ in old_dirs)]
        return Check(
            "settings", "Settings", WARN,
            f"valid, but under the project's old name (ReplayMaster), which is still read: {', '.join(found)}",
            fix="; ".join(fixes),
            data={"legacy_variables": old_vars, "legacy_folders": [[str(o), str(n)] for o, n in old_dirs]},
        )  # fmt: skip
    return Check("settings", "Settings", OK, "SPORTSTRACK_* variables and saved settings are valid")


def _token_state(ctx: Context) -> tuple[str, Path | None]:
    s = ctx.settings
    if s.token:
        return "given", None
    tfile = s.token_file or paths.token_file(ctx.environ)
    return ("file" if tfile.is_file() else "none"), tfile


def check_security(ctx: Context) -> Check:
    from ..gui.launch import is_loopback

    s = ctx.settings
    if is_loopback(s.host):
        return Check("security", "Access", OK, f"listening on {s.host}: this machine only")
    state, tfile = _token_state(ctx)
    if tfile is not None and tfile.is_file() and os.name == "posix":
        mode = tfile.stat().st_mode & 0o777
        if mode & 0o077:
            return Check(
                "security", "Access", WARN, f"the token file {tfile} can be read by others ({mode:o})",
                fix=f"chmod 600 {tfile}",
            )  # fmt: skip
    if state == "none":  # (`serve` makes the token once and keeps it: the link stays the same)
        return Check(
            "security", "Access", OK,
            f"listening on {s.host} (the network): an access token is made at the first start and kept in {tfile}",
        )  # fmt: skip
    return Check(
        "security", "Access", OK, f"listening on {s.host}, protected by an access token ({state})"
    )


def check_port(ctx: Context) -> Check:
    s = ctx.settings
    if ctx.serving:
        return Check("port", "Port", OK, f"serving on {s.host}:{s.port}")
    if ctx.port_free(s.host, s.port):
        return Check("port", "Port", OK, f"{s.host}:{s.port} is free")
    return Check(
        "port", "Port", FAIL, f"{s.host}:{s.port} is already in use",
        fix=f"stop what uses it (ss -ltnp | grep :{s.port}) or choose another port: --port / SPORTSTRACK_PORT",
    )  # fmt: skip


def check_network(ctx: Context) -> Check:
    if not ctx.online:
        return Check("network", "Network", SKIP, "not checked (use --online)")
    from urllib.parse import urlparse

    base = paths.env("MODELS_URL", ctx.environ) or weights.RELEASE_URL
    host = urlparse(base).hostname or "github.com"
    if ctx.reachable(host):
        return Check("network", "Network", OK, f"{host} is reachable (model downloads work)")
    return Check(
        "network", "Network", WARN, f"{host} cannot be reached: models cannot be downloaded",
        fix="copy the models by hand (sportstrack models fetch --from FOLDER) or set SPORTSTRACK_MODELS_URL to a mirror",
    )  # fmt: skip


CHECKS: dict[str, Callable[[Context], Check]] = {
    "python": check_python,
    "platform": check_platform,
    "packages": check_packages,
    "opencv": check_opencv,
    "models": check_models,
    "weights": check_weights,
    "hardware": check_hardware,
    "gpu": check_gpu,
    "cameras": check_cameras,
    "ffmpeg": check_ffmpeg,
    "storage": check_storage,
    "settings": check_settings,
    "security": check_security,
    "port": check_port,
    "network": check_network,
}

# What `/readyz` asks: can the running backend do its job (cheap, and nothing about things it cannot change)?
READINESS = ("packages", "models", "weights", "storage", "settings")


def run_checks(
    settings: BackendSettings | None = None,
    *,
    only: Iterable[str] | None = None,
    online: bool = False,
    deep: bool = True,
    serving: bool = False,
    context: Context | None = None,
) -> Report:
    """Run the checks (all, or the ``only`` ones) and collect what they found."""
    if context is None:
        try:
            settings = settings or BackendSettings.from_env()
        except ValueError:  # the `settings` check reports what is wrong with the environment
            settings = BackendSettings()
        context = Context(settings=settings, online=online, deep=deep, serving=serving)
    ctx = context
    names = list(only) if only is not None else list(CHECKS)
    unknown = [n for n in names if n not in CHECKS]
    if unknown:
        raise ValueError(f"no such check: {', '.join(unknown)} (known: {', '.join(CHECKS)})")
    results = []
    for name in names:
        try:
            results.append(CHECKS[name](ctx))
        except Exception as exc:  # a check that breaks is a finding, not a crash
            results.append(
                Check(name, name, WARN, f"the check itself failed: {type(exc).__name__}: {exc}")
            )
    return Report(results)
