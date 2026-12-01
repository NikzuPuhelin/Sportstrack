"""The backend as a systemd service: ``sportstrack service install | uninstall | status | print``.

Two flavours, both made from the same text:

* ``--system`` (needs root): ``/etc/systemd/system/sportstrack.service`` running as its own user
  ``sportstrack`` (member of ``video``, so it may open cameras), its files under ``/var/lib/sportstrack``,
  its settings in ``/etc/sportstrack/sportstrack.env``.  Started at boot.
* ``--user`` (no root): ``~/.config/systemd/user/sportstrack.service`` running as you, with its settings in
  ``~/.config/sportstrack/sportstrack.env``.  Started when you log in (``loginctl enable-linger`` makes it
  start at boot).

The unit is hardened where that cannot get in the way of cameras, models or recordings, waits up to 45 s on stop
so that a running session is finished properly (its tracking files get their end records), and restarts on
failure - but not when the backend itself says that restarting would not help (a wrong setting, a port in use).

The project was called ReplayMaster before 0.12, and so was its service (``replaymaster``).  ``install`` replaces
such a service: it is stopped and removed, its settings file is carried over to the new name (the variables
renamed, your values kept) with its ``systemctl edit`` drop-ins, and its files are moved to the new folders -
so that one service runs, not two that want the same port.
"""

from __future__ import annotations

import contextlib
import os
import re
import shlex
import shutil
import subprocess
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from .paths import LEGACY_APP_DIR, LEGACY_PREFIX, PREFIX

SERVICE_NAME = "sportstrack"
SYSTEM_USER = "sportstrack"
SYSTEM_STATE = Path("/var/lib/sportstrack")
SYSTEM_CACHE = Path("/var/cache/sportstrack")
SYSTEM_ENV = Path("/etc/sportstrack/sportstrack.env")
SYSTEM_UNIT = Path("/etc/systemd/system/sportstrack.service")
SERVICE_URL = "https://github.com/NikzuPuhelin/Sportstrack"

# the service of the old name (ReplayMaster, before 0.12), which `install` replaces
LEGACY_NAME = LEGACY_APP_DIR
LEGACY_SYSTEM_STATE = Path("/var/lib/replaymaster")
LEGACY_SYSTEM_CACHE = Path("/var/cache/replaymaster")
LEGACY_SYSTEM_ENV = Path("/etc/replaymaster/replaymaster.env")
LEGACY_SYSTEM_UNIT = Path("/etc/systemd/system/replaymaster.service")
KEEP_BEHIND = (
    "venv",
)  # in the old folders and not moved: the old installation's Python environment


class ServiceError(RuntimeError):
    pass


def executable() -> list[str]:
    """The command that starts the backend from this installation."""
    for candidate in (Path(sys.prefix) / "bin" / "sportstrack", shutil.which("sportstrack")):
        if candidate and Path(candidate).is_file() and os.access(candidate, os.X_OK):
            return [str(candidate)]
    return [sys.executable, "-m", "sportstrack"]


@dataclass
class ServiceSpec:
    scope: str = "user"  # "system" | "user"
    command: Sequence[str] = field(default_factory=executable)
    host: str = "127.0.0.1"
    port: int = 8765
    sessions_dir: Path | None = None
    autostart: bool = False
    home: Path = field(default_factory=Path.home)
    harden: bool = True
    extra_env: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.scope not in ("system", "user"):
            raise ValueError("scope must be system or user")

    @property
    def system(self) -> bool:
        return self.scope == "system"

    # ---- where things go
    @property
    def unit_path(self) -> Path:
        return (
            SYSTEM_UNIT
            if self.system
            else self.home / ".config" / "systemd" / "user" / f"{SERVICE_NAME}.service"
        )

    @property
    def env_path(self) -> Path:
        return (
            SYSTEM_ENV
            if self.system
            else self.home / ".config" / SERVICE_NAME / f"{SERVICE_NAME}.env"
        )

    @property
    def state_dir(self) -> Path:
        return SYSTEM_STATE if self.system else self.home / ".local" / "share" / SERVICE_NAME

    @property
    def config_dir(self) -> Path:
        return SYSTEM_STATE / "config" if self.system else self.home / ".config" / SERVICE_NAME

    @property
    def cache_dir(self) -> Path:
        return SYSTEM_CACHE if self.system else self.home / ".cache" / SERVICE_NAME

    @property
    def sessions(self) -> Path:
        return self.sessions_dir or self.state_dir / "sessions"

    # ---- where the service of the old name had them
    @property
    def legacy_unit_path(self) -> Path:
        return (
            LEGACY_SYSTEM_UNIT
            if self.system
            else self.home / ".config" / "systemd" / "user" / f"{LEGACY_NAME}.service"
        )

    @property
    def legacy_env_path(self) -> Path:
        return (
            LEGACY_SYSTEM_ENV
            if self.system
            else self.home / ".config" / LEGACY_NAME / f"{LEGACY_NAME}.env"
        )

    def legacy_folders(self) -> list[tuple[Path, Path]]:
        """``(old folder, new folder)`` for each folder whose files move over."""
        if self.system:
            return [(LEGACY_SYSTEM_STATE, self.state_dir), (LEGACY_SYSTEM_CACHE, self.cache_dir)]
        return [
            (self.home / ".local" / "share" / LEGACY_NAME, self.state_dir),
            (self.home / ".config" / LEGACY_NAME, self.config_dir),
            (self.home / ".cache" / LEGACY_NAME, self.cache_dir),
        ]


# ----------------------------------------------------------------------------- the files


def build_env(spec: ServiceSpec) -> str:
    """The settings file: the values the service runs with, and every other setting as a comment."""
    p = PREFIX
    values = {
        f"{p}HOST": spec.host,
        f"{p}PORT": str(spec.port),
        f"{p}CONFIG_DIR": str(spec.config_dir),
        f"{p}DATA_DIR": str(spec.state_dir),
        f"{p}MODELS_DIR": str(spec.state_dir / "models"),
        f"{p}CACHE_DIR": str(spec.cache_dir),
        f"{p}SESSIONS_DIR": str(spec.sessions),
        f"{p}LOG_LEVEL": "info",
        **spec.extra_env,
    }
    if spec.autostart:
        values[f"{p}AUTOSTART"] = "1"
    ctl = "sudo systemctl" if spec.system else "systemctl --user"
    lines = [
        "# Sportstrack backend settings - read by systemd when the service starts.",
        f"# Change a value, then: {ctl} restart {SERVICE_NAME}",
        "# Every setting is described in docs/backend.md.",
        "# The service may write to its state folders and to the sessions folder named in the unit; a sessions",
        f"# folder somewhere else also needs ReadWritePaths= (systemctl edit {SERVICE_NAME}).",
        "",
    ]
    lines += [f"{key}={value}" for key, value in values.items()]
    lines += [
        "",
        f"# Reachable from the network? Set {p}HOST=0.0.0.0: an access token is then required; it is made",
        f"# once and kept in the token file ({p}TOKEN_FILE, default <config dir>/token).  The link that",
        f"# signs a browser in: sportstrack token --url --env-file {spec.env_path}",
        f"# {p}TOKEN_FILE=",
        f"# {p}TOKEN=",
        f"# {p}ALLOW_HOSTS=replay.example.com",
        "# Start tracking by itself on every camera and stream that is connected:",
        f"# {p}AUTOSTART=1",
        f"# {p}AUTOSTART_RECORD=1",
        "# Be ready (/readyz) even without the models (a demo-only backend):",
        f"# {p}REQUIRE_MODELS=0",
        "# A mirror inside your network for the model files (they are checked against their checksums):",
        f"# {p}MODELS_URL=",
        "",
    ]
    return "\n".join(lines)


def build_unit(spec: ServiceSpec) -> str:
    """The systemd unit text."""
    exec_start = " ".join(shlex.quote(part) for part in (*spec.command, "serve"))
    sessions = spec.sessions
    lines = [
        "[Unit]",
        "Description=Sportstrack tracking backend",
        f"Documentation={SERVICE_URL}",
        "After=network-online.target",
        "Wants=network-online.target",
        "",
        "[Service]",
        "Type=simple",
    ]
    if spec.system:
        lines += [f"User={SYSTEM_USER}", f"Group={SYSTEM_USER}", "SupplementaryGroups=video"]
    lines += [
        f"EnvironmentFile=-{spec.env_path}",
        f"ExecStart={exec_start}",
        "Restart=on-failure",
        "RestartSec=5",
        "# exit 2: a setting, the port or the token file is wrong; 3: refused by --strict-start - starting again would not help",
        "RestartPreventExitStatus=2 3",
        "# a running session is finished properly (tracking files get their end records) before the stop",
        "TimeoutStopSec=45",
        "KillSignal=SIGTERM",
        "# health: /healthz (alive) and /readyz (ready) on the port the backend listens on",
    ]
    if spec.system:
        lines += [
            f"StateDirectory={SYSTEM_STATE.name}",
            f"CacheDirectory={SYSTEM_CACHE.name}",
            f"WorkingDirectory={SYSTEM_STATE}",
            "UMask=0027",
        ]
    if spec.harden:
        lines += ["", "# hardening that does not get in the way of cameras, models or recordings"]
        lines += [
            "NoNewPrivileges=yes",
            "PrivateTmp=yes",
            "ProtectKernelTunables=yes",
            "ProtectKernelModules=yes",
            "ProtectControlGroups=yes",
            "RestrictAddressFamilies=AF_UNIX AF_INET AF_INET6 AF_NETLINK",
            "RestrictNamespaces=yes",
            "LockPersonality=yes",
            "RestrictRealtime=yes",
            "RestrictSUIDSGID=yes",
        ]
        if spec.system:
            lines += [
                "ProtectSystem=strict",
                "ProtectHome=yes"
                if not str(sessions).startswith("/home/")
                else "ProtectHome=read-only",
                f"ReadWritePaths=-{sessions}",
                "DevicePolicy=closed",
                "DeviceAllow=char-video4linux rw",
                "# a GPU: also DeviceAllow=char-nvidia* rw  and  DeviceAllow=/dev/dri rw",
            ]
    lines += [
        "",
        "[Install]",
        f"WantedBy={'multi-user.target' if spec.system else 'default.target'}",
        "",
    ]
    return "\n".join(lines)


# ----------------------------------------------------------------------------- doing it

Runner = Callable[..., subprocess.CompletedProcess]


def _ctl(spec: ServiceSpec) -> list[str]:
    return ["systemctl"] if spec.system else ["systemctl", "--user"]


def _run(run: Runner, cmd: list[str], *, check: bool = True) -> subprocess.CompletedProcess:
    try:
        return run(cmd, check=check, capture_output=True, text=True)
    except FileNotFoundError as exc:
        raise ServiceError(f"{cmd[0]} is not available: this machine does not run systemd") from exc
    except subprocess.CalledProcessError as exc:
        raise ServiceError(
            f"{' '.join(cmd)} failed: {(exc.stderr or exc.stdout or '').strip()}"
        ) from exc


def _create_user(run: Runner) -> str | None:
    """The service user (and its ``video`` membership); returns a note when it had to be made."""
    if (
        shutil.which("getent")
        and _run(run, ["getent", "passwd", SYSTEM_USER], check=False).returncode == 0
    ):
        return None
    cmd = [
        "useradd", "--system", "--home-dir", str(SYSTEM_STATE), "--no-create-home",
        "--shell", "/usr/sbin/nologin", SYSTEM_USER,
    ]  # fmt: skip
    if (
        shutil.which("getent")
        and _run(run, ["getent", "group", "video"], check=False).returncode == 0
    ):
        cmd[2:2] = ["--groups", "video"]
    _run(run, cmd)
    return f"created the user {SYSTEM_USER}"


# ----------------------------------------------------------------------------- the service of the old name


def _carry_settings(text: str, renames: Sequence[tuple[Path, Path]]) -> str:
    """A settings file (or a drop-in) of the old name, for the new one: the variables renamed
    (``REPLAYMASTER_`` -> ``SPORTSTRACK_``), the files and folders that moved changed to where they are now and the
    old name gone from the comments - every value of yours kept (a folder of your own keeps its name)."""
    out = []
    for line in text.splitlines(keepends=True):
        for old, new in renames:
            line = re.sub(re.escape(str(old)) + r"(?=[/\s\"']|$)", lambda _m, to=str(new): to, line)
        line = re.sub(r"\b" + LEGACY_PREFIX + r"(?=[A-Z])", PREFIX, line)
        if line.lstrip().startswith("#"):
            line = line.replace("ReplayMaster", "Sportstrack")
            line = re.sub(
                r"(systemctl(?: --user)? [a-z-]+) " + LEGACY_NAME + r"\b",
                r"\1 " + SERVICE_NAME,
                line,
            )
        out.append(line)
    return "".join(out)


def _move_into(old: Path, new: Path, skip: Sequence[str] = ()) -> tuple[list[str], list[str]]:
    """Move what is in ``old`` into ``new``; ``old`` goes when it is empty.  Returns the names moved and the
    names left behind because ``new`` has them already (nothing is overwritten)."""
    moved: list[str] = []
    kept: list[str] = []
    new.mkdir(parents=True, exist_ok=True)
    for child in sorted(old.iterdir()):
        if child.name in skip:
            continue
        target = new / child.name
        if target.exists() or target.is_symlink():
            kept.append(child.name)
            continue
        shutil.move(str(child), str(target))
        moved.append(child.name)
    with contextlib.suppress(OSError):
        old.rmdir()
    return moved, kept


def _chown_tree(path: Path, user: str) -> None:
    """Give ``path`` and all in it to ``user`` - links themselves, never what they point to (this runs as root over
    folders another user could write to)."""
    import grp
    import pwd

    uid, gid = pwd.getpwnam(user).pw_uid, grp.getgrnam(user).gr_gid
    os.chown(path, uid, gid, follow_symlinks=False)
    for root, dirs, files in os.walk(path):
        for name in (*dirs, *files):
            os.chown(os.path.join(root, name), uid, gid, follow_symlinks=False)


def _owner(path: Path) -> str | None:
    try:
        import pwd

        return pwd.getpwuid(path.stat().st_uid).pw_name
    except (ImportError, KeyError, OSError):
        return None


def _setting(env_file: Path, name: str) -> str | None:
    """A value of a settings file (``SPORTSTRACK_<name>=...``), unquoted."""
    try:
        text = env_file.read_text(encoding="utf-8")
    except OSError:
        return None
    for line in text.splitlines():
        key, sep, value = line.strip().partition("=")
        if sep and key == PREFIX + name:
            return value.strip().strip("'\"") or None
    return None


def replace_legacy(
    spec: ServiceSpec,
    *,
    run: Runner = subprocess.run,
    is_root: Callable[[], bool] = lambda: os.geteuid() == 0,
) -> list[str]:
    """Replace the service of the old name (ReplayMaster), if there is one in this scope: stop and remove it,
    carry its settings file and drop-ins over and move its files into the new folders (for the system service:
    owned by the new service user).  Returns what was done, one line each; nothing when there was nothing."""
    unit, env_file = spec.legacy_unit_path, spec.legacy_env_path
    pairs = spec.legacy_folders()
    folders = [(old, new) for old, new in pairs if old.is_dir()]
    dropins, new_dropins = Path(f"{unit}.d"), Path(f"{spec.unit_path}.d")
    if not (unit.exists() or env_file.exists() or folders or dropins.is_dir()):
        return []
    done: list[str] = []
    had_service = unit.exists()
    if had_service:
        _run(run, [*_ctl(spec), "disable", "--now", LEGACY_NAME], check=False)
        unit.unlink()
        done.append(f"stopped and removed the service of the old name ({unit})")
    renames = [(env_file, spec.env_path), *pairs]
    if env_file.exists():
        if spec.env_path.exists():
            done.append(
                f"kept your settings in {spec.env_path}; the old ones are still in {env_file}"
            )
        else:
            spec.env_path.parent.mkdir(parents=True, exist_ok=True)
            spec.env_path.write_text(
                _carry_settings(env_file.read_text(encoding="utf-8"), renames), encoding="utf-8"
            )
            os.chmod(spec.env_path, 0o640 if spec.system else 0o600)
            if spec.system and is_root():
                shutil.chown(spec.env_path, group=SYSTEM_USER)
            env_file.unlink()
            with contextlib.suppress(OSError):
                env_file.parent.rmdir()  # its folder, when that is now empty
            done.append(
                f"carried your settings over to {spec.env_path} ({LEGACY_PREFIX}* is now {PREFIX}*)"
            )
    if dropins.is_dir() and not new_dropins.exists():
        new_dropins.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(dropins), str(new_dropins))
        for conf in sorted(new_dropins.glob("*.conf")):
            conf.write_text(
                _carry_settings(conf.read_text(encoding="utf-8"), renames), encoding="utf-8"
            )
        done.append(f"carried your drop-ins over to {new_dropins}")
    for old, new in folders:
        moved, kept = _move_into(old, new, skip=(*KEEP_BEHIND, env_file.name))
        if moved:
            done.append(f"moved {', '.join(moved)} from {old} to {new}")
        if kept:
            done.append(f"left {', '.join(kept)} in {old}: {new} has them already")
        if spec.system and is_root() and moved:
            _chown_tree(new, SYSTEM_USER)
    if spec.system and is_root():
        # a sessions folder of your own that the old service user owned: the new one has to write in it
        sessions = _setting(spec.env_path, "SESSIONS_DIR")
        folder = Path(sessions) if sessions else None
        if folder is not None and folder.is_dir() and _owner(folder) == LEGACY_NAME:
            _chown_tree(folder, SYSTEM_USER)
            done.append(f"gave {folder} to the service user {SYSTEM_USER}")
    if spec.system and had_service:
        done.append(f"the old service user is not used any more: sudo userdel {LEGACY_NAME}")
    return done


def install(
    spec: ServiceSpec,
    *,
    enable: bool = True,
    start: bool = False,
    create_user: bool = True,
    run: Runner = subprocess.run,
    is_root: Callable[[], bool] = lambda: os.geteuid() == 0,
) -> list[str]:
    """Write the unit and the settings file (an existing settings file is kept), and enable / start the
    service.  Returns what was done, one line each."""
    done: list[str] = []
    if spec.system and not is_root():
        raise ServiceError(
            "installing the system service needs root: run it with sudo (or use --user)"
        )
    if spec.system and create_user:
        note = _create_user(run)
        if note:
            done.append(note)
    done += replace_legacy(spec, run=run, is_root=is_root)
    for folder in (spec.unit_path.parent, spec.env_path.parent):
        folder.mkdir(parents=True, exist_ok=True)
    spec.unit_path.write_text(build_unit(spec), encoding="utf-8")
    done.append(f"wrote {spec.unit_path}")
    if spec.env_path.exists():
        done.append(f"kept your settings in {spec.env_path}")
    else:
        spec.env_path.write_text(build_env(spec), encoding="utf-8")
        os.chmod(spec.env_path, 0o640 if spec.system else 0o600)
        if spec.system and is_root():
            shutil.chown(
                spec.env_path, group=SYSTEM_USER
            )  # (the service user may read its own settings)
        done.append(f"wrote {spec.env_path}")
    if spec.system:
        for folder in (spec.state_dir, spec.sessions, spec.config_dir, spec.cache_dir):
            folder.mkdir(parents=True, exist_ok=True)
            if is_root():
                shutil.chown(folder, SYSTEM_USER, SYSTEM_USER)
    _run(run, [*_ctl(spec), "daemon-reload"])
    if enable:
        _run(run, [*_ctl(spec), "enable", SERVICE_NAME])
        done.append("enabled: it starts " + ("at boot" if spec.system else "when you log in"))
    if start:
        _run(run, [*_ctl(spec), "restart", SERVICE_NAME])
        done.append("started")
    return done


def uninstall(spec: ServiceSpec, *, purge: bool = False, run: Runner = subprocess.run) -> list[str]:
    """Stop and remove the service.  Its settings file and its data stay unless ``purge``."""
    done: list[str] = []
    _run(run, [*_ctl(spec), "disable", "--now", SERVICE_NAME], check=False)
    for path in (spec.unit_path, *((spec.env_path,) if purge else ())):
        if path.exists():
            path.unlink()
            done.append(f"removed {path}")
    if spec.legacy_unit_path.exists():  # the service of the old name, never replaced
        _run(run, [*_ctl(spec), "disable", "--now", LEGACY_NAME], check=False)
        for path in (spec.legacy_unit_path, *((spec.legacy_env_path,) if purge else ())):
            if path.exists():
                path.unlink()
                done.append(f"removed {path} (the old name)")
    _run(run, [*_ctl(spec), "daemon-reload"], check=False)
    if purge and spec.system and SYSTEM_STATE.exists():
        done.append(
            f"left {SYSTEM_STATE} (your sessions and models): delete it yourself if you want it gone"
        )
    return done or ["no service was installed"]


# ----------------------------------------------------------------------------- Windows

# On Windows the service is a feature of the installer (packaging/windows): the Windows Service Wrapper runs
# `python -m sportstrack serve` as LocalService, with its files in %ProgramData%\Sportstrack.
WINDOWS_SERVICE = "Sportstrack"
WINDOWS_START_TYPES = {
    "Automatic": "yes (at boot)",
    "Manual": "no (started by hand)",
    "Disabled": "disabled",
}


def windows_settings_file(environ: dict[str, str] | None = None) -> Path:
    """The Windows service's settings file (kept when the program is updated)."""
    env = os.environ if environ is None else environ
    return Path(env.get("ProgramData") or r"C:\ProgramData") / WINDOWS_SERVICE / "sportstrack.env"


def windows_status(*, run: Runner = subprocess.run) -> dict[str, str | bool]:
    """Whether the Windows service is installed, starts at boot and runs - as Windows' service manager says
    (``Get-Service``: its answers are not translated, unlike ``sc.exe``'s)."""
    out: dict[str, str | bool] = {"installed": False, "service": WINDOWS_SERVICE}
    script = (
        f"$s = Get-Service -Name '{WINDOWS_SERVICE}' -ErrorAction SilentlyContinue; "
        "if ($s) { '{0} {1}' -f $s.Status, $s.StartType }"
    )
    try:
        reply = run(
            ["powershell", "-NoProfile", "-NonInteractive", "-Command", script],
            check=False, capture_output=True, text=True,
        )  # fmt: skip
    except FileNotFoundError:
        return {**out, "active": "unavailable"}
    words = (reply.stdout or "").split()
    if len(words) < 2:
        return out
    return {
        **out,
        "installed": True,
        "active": words[0].lower(),  # running, stopped, startpending ...
        "enabled": WINDOWS_START_TYPES.get(words[1], words[1].lower()),
        "settings": str(windows_settings_file()),
    }


def status(spec: ServiceSpec, *, run: Runner = subprocess.run) -> dict[str, str | bool]:
    """Whether the service is installed, enabled and active."""
    out: dict[str, str | bool] = {"installed": spec.unit_path.exists(), "unit": str(spec.unit_path)}
    for key, verb in (("enabled", "is-enabled"), ("active", "is-active")):
        try:
            r = _run(run, [*_ctl(spec), verb, SERVICE_NAME], check=False)
            out[key] = r.stdout.strip() or ("unknown" if r.returncode else "yes")
        except ServiceError:
            out[key] = "unavailable"
    return out
