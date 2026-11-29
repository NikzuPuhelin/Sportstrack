"""The backend as a systemd service: ``sportstrack service install | uninstall | status | print``.

Two flavours, both made from the same text:

* ``--system`` (needs root): ``/etc/systemd/system/replaymaster.service`` running as its own user
  ``replaymaster`` (member of ``video``, so it may open cameras), its files under ``/var/lib/replaymaster``,
  its settings in ``/etc/replaymaster/replaymaster.env``.  Started at boot.
* ``--user`` (no root): ``~/.config/systemd/user/replaymaster.service`` running as you, with its settings in
  ``~/.config/replaymaster/replaymaster.env``.  Started when you log in (``loginctl enable-linger`` makes it
  start at boot).

The unit is hardened where that cannot get in the way of cameras, models or recordings, waits up to 45 s on stop
so that a running session is finished properly (its tracking files get their end records), and restarts on
failure - but not when the backend itself says that restarting would not help (a wrong setting, a port in use).
"""

from __future__ import annotations

import os
import shlex
import shutil
import subprocess
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

SERVICE_NAME = "replaymaster"
SYSTEM_USER = "replaymaster"
SYSTEM_STATE = Path("/var/lib/replaymaster")
SYSTEM_CACHE = Path("/var/cache/replaymaster")
SYSTEM_ENV = Path("/etc/replaymaster/replaymaster.env")
SYSTEM_UNIT = Path("/etc/systemd/system/replaymaster.service")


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
            else self.home / ".config" / "replaymaster" / "replaymaster.env"
        )

    @property
    def state_dir(self) -> Path:
        return SYSTEM_STATE if self.system else self.home / ".local" / "share" / "replaymaster"

    @property
    def config_dir(self) -> Path:
        return SYSTEM_STATE / "config" if self.system else self.home / ".config" / "replaymaster"

    @property
    def cache_dir(self) -> Path:
        return SYSTEM_CACHE if self.system else self.home / ".cache" / "replaymaster"

    @property
    def sessions(self) -> Path:
        return self.sessions_dir or self.state_dir / "sessions"


# ----------------------------------------------------------------------------- the files


def build_env(spec: ServiceSpec) -> str:
    """The settings file: the values the service runs with, and every other setting as a comment."""
    values = {
        "REPLAYMASTER_HOST": spec.host,
        "REPLAYMASTER_PORT": str(spec.port),
        "REPLAYMASTER_CONFIG_DIR": str(spec.config_dir),
        "REPLAYMASTER_DATA_DIR": str(spec.state_dir),
        "REPLAYMASTER_MODELS_DIR": str(spec.state_dir / "models"),
        "REPLAYMASTER_CACHE_DIR": str(spec.cache_dir),
        "REPLAYMASTER_SESSIONS_DIR": str(spec.sessions),
        "REPLAYMASTER_LOG_LEVEL": "info",
        **spec.extra_env,
    }
    if spec.autostart:
        values["REPLAYMASTER_AUTOSTART"] = "1"
    lines = [
        "# ReplayMaster backend settings - read by systemd when the service starts.",
        "# Change a value, then: "
        + (
            "sudo systemctl restart replaymaster"
            if spec.system
            else "systemctl --user restart replaymaster"
        ),
        "# Every setting is described in docs/backend.md.",
        "# The service may write to its state folders and to the sessions folder named in the unit; a sessions",
        "# folder somewhere else also needs ReadWritePaths= (systemctl edit replaymaster).",
        "",
    ]
    lines += [f"{key}={value}" for key, value in values.items()]
    lines += [
        "",
        "# Reachable from the network? Set REPLAYMASTER_HOST=0.0.0.0: an access token is then required; it is made",
        "# once and kept in the token file (REPLAYMASTER_TOKEN_FILE, default <config dir>/token).  The link that",
        f"# signs a browser in: sportstrack token --url --env-file {spec.env_path}",
        "# REPLAYMASTER_TOKEN_FILE=",
        "# REPLAYMASTER_TOKEN=",
        "# REPLAYMASTER_ALLOW_HOSTS=replay.example.com",
        "# Start tracking by itself on every camera and stream that is connected:",
        "# REPLAYMASTER_AUTOSTART=1",
        "# REPLAYMASTER_AUTOSTART_RECORD=1",
        "# Be ready (/readyz) even without the models (a demo-only backend):",
        "# REPLAYMASTER_REQUIRE_MODELS=0",
        "# A mirror inside your network for the model files (they are checked against their checksums):",
        "# REPLAYMASTER_MODELS_URL=",
        "",
    ]
    return "\n".join(lines)


def build_unit(spec: ServiceSpec) -> str:
    """The systemd unit text."""
    exec_start = " ".join(shlex.quote(part) for part in (*spec.command, "serve"))
    sessions = spec.sessions
    lines = [
        "[Unit]",
        "Description=ReplayMaster tracking backend",
        "Documentation=https://github.com/NikzuPuhelin/ReplayMaster",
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
            "WorkingDirectory=/var/lib/replaymaster",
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
    _run(run, [*_ctl(spec), "daemon-reload"], check=False)
    if purge and spec.system and SYSTEM_STATE.exists():
        done.append(
            f"left {SYSTEM_STATE} (your sessions and models): delete it yourself if you want it gone"
        )
    return done or ["no service was installed"]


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
