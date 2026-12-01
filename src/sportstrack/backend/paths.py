r"""Where the backend keeps things, and the settings it reads from the environment.

Everything has a standard place - under the XDG folders (``~/.config``, ``~/.local/share``, ``~/.cache``), on
Windows under ``%APPDATA%\Sportstrack`` (settings) and ``%LOCALAPPDATA%\Sportstrack`` (data, ``Cache``) - and
every place can be moved with an environment variable - which is how a service, a container or an
installer says where things live:

==============================  ==========================================================  ===================
variable                        meaning                                                     default
==============================  ==========================================================  ===================
``SPORTSTRACK_CONFIG_DIR``      saved settings (``gui.json``), the access token             ``~/.config/sportstrack``
``SPORTSTRACK_DATA_DIR``        what the backend produces and downloads                      ``~/.local/share/sportstrack``
``SPORTSTRACK_MODELS_DIR``      model weights                                                ``<data dir>/models``
``SPORTSTRACK_CACHE_DIR``       what can be rebuilt (replay analysis)                        ``~/.cache/sportstrack``
``SPORTSTRACK_SESSIONS_DIR``    where sessions (tracking files, recordings) are written       saved setting, else ``./out/live``
``SPORTSTRACK_HOST``            address ``serve`` listens on                                 ``127.0.0.1``
``SPORTSTRACK_PORT``            port                                                         ``8765``
``SPORTSTRACK_TOKEN``           access token                                                 generated, kept in a file
``SPORTSTRACK_TOKEN_FILE``      file the token is read from / written to                     ``<config dir>/token``
``SPORTSTRACK_ALLOW_HOSTS``     more Host names to accept (comma separated)                  none
``SPORTSTRACK_LOG_LEVEL``       debug / info / warning / error                               ``info``
``SPORTSTRACK_AUTOSTART``       start tracking on every connected source when ``serve`` starts   off
``SPORTSTRACK_AUTOSTART_RECORD``  ... and record the annotated video                         on
``SPORTSTRACK_REQUIRE_MODELS``    not ready (``/readyz``) while the models are missing       on
==============================  ==========================================================  ===================

The project was called ReplayMaster before 0.12.  So that an installation made then keeps working, its
``REPLAYMASTER_*`` variables are still read (a ``SPORTSTRACK_*`` one wins) and its ``replaymaster`` folders are
still used while there is no ``sportstrack`` one; ``sportstrack doctor`` says what to rename.

The Windows installation (the MSI) also brings model files of its own, read-only next to the program: they are
looked for after the models folder (:func:`models_search_path`), and its sessions go to the Videos folder.

Only the standard library is used here, so this works before anything else is installed.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from .. import system

WINDOWS = system.IS_WINDOWS  # (a test may pretend)
APP_DIR = "sportstrack"
WINDOWS_APP_DIR = "Sportstrack"  # Windows names a program's folders the way the program is named
PREFIX = "SPORTSTRACK_"
# the project's name before 0.12: still read, never written
LEGACY_APP_DIR = "replaymaster"
LEGACY_PREFIX = "REPLAYMASTER_"

TRUE = {"1", "true", "yes", "on", "y"}
FALSE = {"0", "false", "no", "off", "n", ""}


def env(name: str, environ: Mapping[str, str] | None = None) -> str | None:
    """``SPORTSTRACK_<name>`` from the environment, else the old ``REPLAYMASTER_<name>`` (``None`` if unset or
    empty)."""
    e = os.environ if environ is None else environ
    return e.get(PREFIX + name) or e.get(LEGACY_PREFIX + name) or None


def env_name(name: str, environ: Mapping[str, str] | None = None) -> str:
    """The variable a setting comes from - for messages: the old name if that is the one that was set."""
    e = os.environ if environ is None else environ
    return (
        LEGACY_PREFIX + name
        if not e.get(PREFIX + name) and e.get(LEGACY_PREFIX + name)
        else PREFIX + name
    )


def legacy_variables(environ: Mapping[str, str] | None = None) -> list[str]:
    """The ``REPLAYMASTER_*`` variables that are set, sorted."""
    e = os.environ if environ is None else environ
    return sorted(k for k, v in e.items() if k.startswith(LEGACY_PREFIX) and v)


def _truthy(value: str | None, default: bool) -> bool:
    if value is None:
        return default
    v = value.strip().lower()
    if v in TRUE:
        return True
    if v in FALSE:
        return False
    raise ValueError(f"expected on / off (1, true, yes ... or 0, false, no ...), got {value!r}")


_STANDARD = {  # setting -> (XDG variable, its default under the home folder)
    "CONFIG_DIR": ("XDG_CONFIG_HOME", (".config",)),
    "DATA_DIR": ("XDG_DATA_HOME", (".local", "share")),
    "CACHE_DIR": ("XDG_CACHE_HOME", (".cache",)),
}
_WINDOWS_STANDARD = {  # setting -> (Windows variable, its default under the home folder, below the program's folder)
    "CONFIG_DIR": ("APPDATA", ("AppData", "Roaming"), ()),
    "DATA_DIR": ("LOCALAPPDATA", ("AppData", "Local"), ()),
    "CACHE_DIR": ("LOCALAPPDATA", ("AppData", "Local"), ("Cache",)),
}


def _standard(setting: str, environ: Mapping[str, str] | None = None) -> tuple[Path, Path]:
    """The standard folder of a setting and the one the old name used: ``(sportstrack, replaymaster)``."""
    e = os.environ if environ is None else environ
    if WINDOWS:
        var, parts, below = _WINDOWS_STANDARD[setting]
        base = Path(e[var]) if e.get(var) else Path.home().joinpath(*parts)
        return base.joinpath(WINDOWS_APP_DIR, *below), base.joinpath(LEGACY_APP_DIR, *below)
    var, parts = _STANDARD[setting]
    given = e.get(var)
    base = Path(given) if given else Path.home().joinpath(*parts)
    return base / APP_DIR, base / LEGACY_APP_DIR


def _prefer(new: Path, old: Path) -> Path:
    """``new``, unless only the old (pre-rename) place exists: then that one, so that nothing is lost."""
    return old if not new.exists() and old.exists() else new


def _folder(setting: str, environ: Mapping[str, str] | None = None) -> Path:
    given = env(setting, environ)
    return Path(given).expanduser() if given else _prefer(*_standard(setting, environ))


def config_dir(environ: Mapping[str, str] | None = None) -> Path:
    return _folder("CONFIG_DIR", environ)


def data_dir(environ: Mapping[str, str] | None = None) -> Path:
    return _folder("DATA_DIR", environ)


def cache_dir(environ: Mapping[str, str] | None = None) -> Path:
    return _folder("CACHE_DIR", environ)


def models_dir(environ: Mapping[str, str] | None = None) -> Path:
    given = env("MODELS_DIR", environ)
    if given:
        return Path(given).expanduser()
    if env("DATA_DIR", environ):
        return data_dir(environ) / "models"
    # looked for on their own: in a user installation the new data folder exists from the start (the installer's
    # Python environment is in it) while the models may still be in the old one
    new, old = _standard("DATA_DIR", environ)
    return _prefer(new / "models", old / "models")


def bundled_models_dir() -> Path | None:
    """The model files the Windows installation came with (read-only, next to the program), or ``None``."""
    return system.bundle_path("models")


def models_search_path(environ: Mapping[str, str] | None = None) -> list[Path]:
    """Where model files are looked for, in order: the models folder (where downloads go), then the ones the
    installation came with."""
    found = [models_dir(environ)]
    shipped = bundled_models_dir()
    if shipped is not None and shipped not in found:
        found.append(shipped)
    return found


def default_sessions_dir() -> Path:
    """Where sessions go when nothing says otherwise: for the Windows installation the Videos folder (started from
    the Start menu, its working folder is Program Files, which a user cannot write to), else ``out/live`` in the
    working folder."""
    if system.bundle_info() is not None:
        return system.videos_folder() / WINDOWS_APP_DIR
    return Path.cwd() / "out" / "live"


def token_file(environ: Mapping[str, str] | None = None) -> Path:
    given = env("TOKEN_FILE", environ)
    return Path(given).expanduser() if given else config_dir(environ) / "token"


def legacy_folders(environ: Mapping[str, str] | None = None) -> list[tuple[Path, Path]]:
    """The standard folders of the old name that are still there, each with the folder it belongs in now:
    ``[(~/.config/replaymaster, ~/.config/sportstrack), ...]`` (folders a variable names are not looked at)."""
    out = []
    for setting in _STANDARD:
        if env(setting, environ):
            continue
        new, old = _standard(setting, environ)
        if old.is_dir():
            out.append((old, new))
    return out


@dataclass
class BackendSettings:
    """What ``sportstrack serve`` (and the readiness checks) run with; flags override the environment."""

    host: str = "127.0.0.1"
    port: int = 8765
    token: str | None = None
    token_file: Path | None = None
    sessions_dir: Path | None = None
    allow_hosts: tuple[str, ...] = ()
    log_level: str = "info"
    autostart: bool = False
    autostart_record: bool = True
    require_models: bool = True

    @classmethod
    def from_env(cls, environ: Mapping[str, str] | None = None) -> BackendSettings:
        """The settings the environment asks for; a malformed value is a ``ValueError`` that names it."""

        def get(name: str) -> str | None:
            return env(name, environ)

        def var(name: str) -> str:
            return env_name(name, environ)

        def boolean(name: str, default: bool) -> bool:
            try:
                return _truthy(get(name), default)
            except ValueError as exc:
                raise ValueError(f"{var(name)}: {exc}") from None

        port = get("PORT")
        try:
            port_n = int(port) if port is not None else 8765
        except ValueError:
            raise ValueError(f"{var('PORT')}: expected a number, got {port!r}") from None
        if not 0 <= port_n <= 65535:
            raise ValueError(f"{var('PORT')}: {port_n} is not a port (0-65535)")
        level = (get("LOG_LEVEL") or "info").lower()
        if level not in ("debug", "info", "warning", "error"):
            raise ValueError(
                f"{var('LOG_LEVEL')}: expected debug, info, warning or error, got {level!r}"
            )
        hosts = tuple(h.strip() for h in (get("ALLOW_HOSTS") or "").split(",") if h.strip())
        sessions = get("SESSIONS_DIR")
        tfile = get("TOKEN_FILE")
        return cls(
            host=get("HOST") or "127.0.0.1",
            port=port_n,
            token=get("TOKEN"),
            token_file=Path(tfile).expanduser() if tfile else None,
            sessions_dir=Path(sessions).expanduser() if sessions else None,
            allow_hosts=hosts,
            log_level=level,
            autostart=boolean("AUTOSTART", False),
            autostart_record=boolean("AUTOSTART_RECORD", True),
            require_models=boolean("REQUIRE_MODELS", True),
        )
