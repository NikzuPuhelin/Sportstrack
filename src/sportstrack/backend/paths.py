"""Where the backend keeps things, and the settings it reads from the environment.

Everything has a standard place under the XDG folders (``~/.config``, ``~/.local/share``, ``~/.cache``) and
every place can be moved with an environment variable - which is how a service, a container or an
installer says where things live:

=============================  ==========================================================  ===================
variable                       meaning                                                     default
=============================  ==========================================================  ===================
``REPLAYMASTER_CONFIG_DIR``    saved settings (``gui.json``), the access token             ``~/.config/replaymaster``
``REPLAYMASTER_DATA_DIR``      what the backend produces and downloads                      ``~/.local/share/replaymaster``
``REPLAYMASTER_MODELS_DIR``    model weights                                                ``<data dir>/models``
``REPLAYMASTER_CACHE_DIR``     what can be rebuilt (replay analysis)                        ``~/.cache/replaymaster``
``REPLAYMASTER_SESSIONS_DIR``  where sessions (tracking files, recordings) are written       saved setting, else ``./out/live``
``REPLAYMASTER_HOST``          address ``serve`` listens on                                 ``127.0.0.1``
``REPLAYMASTER_PORT``          port                                                         ``8765``
``REPLAYMASTER_TOKEN``         access token                                                 generated, kept in a file
``REPLAYMASTER_TOKEN_FILE``    file the token is read from / written to                     ``<config dir>/token``
``REPLAYMASTER_ALLOW_HOSTS``   more Host names to accept (comma separated)                  none
``REPLAYMASTER_LOG_LEVEL``     debug / info / warning / error                               ``info``
``REPLAYMASTER_AUTOSTART``     start tracking on every connected source when ``serve`` starts   off
``REPLAYMASTER_AUTOSTART_RECORD``  ... and record the annotated video                        on
``REPLAYMASTER_REQUIRE_MODELS``    not ready (``/readyz``) while the models are missing      on
=============================  ==========================================================  ===================

Only the standard library is used here, so this works before anything else is installed.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

APP_DIR = "replaymaster"
PREFIX = "REPLAYMASTER_"

TRUE = {"1", "true", "yes", "on", "y"}
FALSE = {"0", "false", "no", "off", "n", ""}


def env(name: str, environ: Mapping[str, str] | None = None) -> str | None:
    """``REPLAYMASTER_<name>`` from the environment (``None`` if unset or empty)."""
    value = (os.environ if environ is None else environ).get(PREFIX + name)
    return value if value else None


def _truthy(value: str | None, default: bool) -> bool:
    if value is None:
        return default
    v = value.strip().lower()
    if v in TRUE:
        return True
    if v in FALSE:
        return False
    raise ValueError(f"expected on / off (1, true, yes ... or 0, false, no ...), got {value!r}")


def _xdg(var: str, fallback: Path, environ: Mapping[str, str] | None = None) -> Path:
    base = (os.environ if environ is None else environ).get(var)
    return Path(base) / APP_DIR if base else fallback / APP_DIR


def config_dir(environ: Mapping[str, str] | None = None) -> Path:
    given = env("CONFIG_DIR", environ)
    return (
        Path(given).expanduser()
        if given
        else _xdg("XDG_CONFIG_HOME", Path.home() / ".config", environ)
    )


def data_dir(environ: Mapping[str, str] | None = None) -> Path:
    given = env("DATA_DIR", environ)
    return (
        Path(given).expanduser()
        if given
        else _xdg("XDG_DATA_HOME", Path.home() / ".local" / "share", environ)
    )


def cache_dir(environ: Mapping[str, str] | None = None) -> Path:
    given = env("CACHE_DIR", environ)
    return (
        Path(given).expanduser()
        if given
        else _xdg("XDG_CACHE_HOME", Path.home() / ".cache", environ)
    )


def models_dir(environ: Mapping[str, str] | None = None) -> Path:
    given = env("MODELS_DIR", environ)
    return Path(given).expanduser() if given else data_dir(environ) / "models"


def token_file(environ: Mapping[str, str] | None = None) -> Path:
    given = env("TOKEN_FILE", environ)
    return Path(given).expanduser() if given else config_dir(environ) / "token"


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

        def boolean(name: str, default: bool) -> bool:
            try:
                return _truthy(get(name), default)
            except ValueError as exc:
                raise ValueError(f"{PREFIX}{name}: {exc}") from None

        port = get("PORT")
        try:
            port_n = int(port) if port is not None else 8765
        except ValueError:
            raise ValueError(f"{PREFIX}PORT: expected a number, got {port!r}") from None
        if not 0 <= port_n <= 65535:
            raise ValueError(f"{PREFIX}PORT: {port_n} is not a port (0-65535)")
        level = (get("LOG_LEVEL") or "info").lower()
        if level not in ("debug", "info", "warning", "error"):
            raise ValueError(
                f"{PREFIX}LOG_LEVEL: expected debug, info, warning or error, got {level!r}"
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
