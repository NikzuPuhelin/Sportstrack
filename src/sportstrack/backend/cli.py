"""The backend's commands: ``serve``, ``doctor``, ``health``, ``models``, ``service`` and ``token``."""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

from . import paths, weights
from .doctor import CHECKS, run_checks
from .paths import BackendSettings


def _load_env_file(args: argparse.Namespace) -> bool:
    """Lay the settings of ``--env-file`` (a service's environment file) over the environment, so that a command
    run by hand sees what the service sees.  ``False`` (after saying why) when the file cannot be read."""
    path = getattr(args, "env_file", None)
    if not path:
        return True
    from .serve import parse_env_file

    try:
        os.environ.update(parse_env_file(path))
    except OSError as exc:
        print(f"error: cannot read {path}: {exc}", file=sys.stderr)
        return False
    _windows_service_folders(path)
    return True


def _windows_service_folders(path: str) -> None:
    """The Windows service's settings file names no folders (the service puts its token, cache and sessions in
    ``%ProgramData%\\Sportstrack``): a command run by an administrator with that file looks there too, not in the
    administrator's own folders."""
    from . import service, winservice

    with contextlib.suppress(OSError):
        if Path(path).resolve() == service.windows_settings_file().resolve():
            winservice.service_folders(os.environ)


def _settings(args: argparse.Namespace) -> BackendSettings | None:
    from .serve import settings_from

    if not _load_env_file(args):
        return None
    try:
        return settings_from(args)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return None


# ----------------------------------------------------------------------------- serve


def _cmd_serve(args: argparse.Namespace) -> int:
    from .serve import run_backend

    settings = _settings(args)
    if settings is None:
        return 2
    return run_backend(settings, strict_start=args.strict_start)


# ----------------------------------------------------------------------------- token


def _cmd_token(args: argparse.Namespace) -> int:
    from ..gui.launch import is_loopback
    from .serve import access_link, existing_token

    settings = _settings(args)
    if settings is None:
        return 2
    token, why = existing_token(settings)
    if token is None:
        if is_loopback(settings.host):  # nothing to sign in with, and nothing wrong
            if args.url:
                print(access_link(settings, None, args.link_host))
            else:
                print(why, file=sys.stderr)
            return 0
        print(why, file=sys.stderr)
        return 1
    print(access_link(settings, token, args.link_host) if args.url else token)
    return 0


# ----------------------------------------------------------------------------- doctor


def _cmd_doctor(args: argparse.Namespace) -> int:
    settings = _settings(args)
    if settings is None:
        return 2
    try:
        report = run_checks(
            settings, only=args.check or None, online=args.online, deep=not args.quick
        )
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(report.to_dict(), indent=2))
    else:
        print(report.render())
    return report.exit_code(strict=args.strict)


# ----------------------------------------------------------------------------- health


def _health_url(args: argparse.Namespace, settings: BackendSettings) -> str:
    if args.url:
        return args.url.rstrip("/")
    host = settings.host
    if host in ("", "0.0.0.0"):
        host = "127.0.0.1"
    elif host in ("::", "[::]"):
        host = "[::1]"
    elif ":" in host and not host.startswith("["):
        host = f"[{host}]"
    return f"http://{host}:{settings.port}"


def _ask(url: str, timeout: float) -> tuple[int | None, dict | None, str]:
    """``(status, json body, problem)`` of one GET: status ``None`` when nothing answered."""
    direct = urllib.request.build_opener(urllib.request.ProxyHandler({}))  # (never through a proxy)
    try:
        with direct.open(url, timeout=timeout) as resp:
            status, raw = resp.status, resp.read()
    except urllib.error.HTTPError as exc:  # 503 is an answer
        status, raw = exc.code, exc.read()
    except (urllib.error.URLError, OSError, TimeoutError) as exc:
        return None, None, str(getattr(exc, "reason", exc))
    try:
        body = json.loads(raw)
    except ValueError:
        body = None
    return status, body if isinstance(body, dict) else None, ""


def _cmd_health(args: argparse.Namespace) -> int:
    """Ask a running backend whether it is alive (``/healthz``) or, with ``--ready``, ready (``/readyz``)."""
    settings = _settings(args)
    if settings is None:
        return 2
    base = _health_url(args, settings)
    path = "/readyz" if args.ready else "/healthz"
    deadline = time.monotonic() + max(args.wait, 0.0)
    while True:
        status, body, problem = _ask(base + path, timeout=min(5.0, max(args.wait, 1.0)))
        if status == 200:
            if args.ready:
                print(
                    f"ready: {base} - "
                    + ", ".join(f"{k} {v}" for k, v in (body or {}).get("checks", {}).items())
                )
            else:
                print(f"alive: Sportstrack {(body or {}).get('version', '?')} at {base}")
            return 0
        if status is not None and not args.ready:
            print(f"unexpected answer {status} from {base}{path}", file=sys.stderr)
            return 1
        if time.monotonic() >= deadline:
            break
        time.sleep(1.0)
    if status is None:
        print(f"no answer from {base}{path}: {problem}", file=sys.stderr)
    else:  # alive, not ready: say what is missing
        checks = (body or {}).get("checks", {})
        bad = ", ".join(f"{k} {v}" for k, v in checks.items() if v == "fail") or "see the report"
        print(f"not ready: {bad} - `sportstrack doctor` says how to fix it", file=sys.stderr)
    return 1


# ----------------------------------------------------------------------------- models


def _mib(n: int) -> str:
    return f"{n / (1 << 20):.1f} MiB"


def _progress(name: str):
    """A progress callback: a line that updates on a terminal, one line per file otherwise."""
    tty = sys.stderr.isatty()
    last = [-1]

    def show(done: int, total: int) -> None:
        pct = int(100 * done / total) if total else 100
        if tty:
            print(
                f"\r  {name}: {pct:3d} %  ({_mib(done)} of {_mib(total)})",
                end="",
                file=sys.stderr,
                flush=True,
            )
            if done >= total:
                print(file=sys.stderr)
        elif pct // 25 != last[0] and pct >= 100:
            last[0] = pct // 25
            print(f"  {name}: {_mib(done)} done", file=sys.stderr)

    return show


def _cmd_models(args: argparse.Namespace) -> int:
    if not _load_env_file(args):
        return 2
    folder = Path(args.dir).expanduser() if getattr(args, "dir", None) else paths.models_dir()
    if args.action == "path":
        print(folder)
        return 0
    if args.action == "list":
        rows = weights.status(directory=folder)
        if args.json:
            print(
                json.dumps(
                    [
                        {
                            "name": r.name,
                            "role": r.role,
                            "present": r.present,
                            "ok": r.ok,
                            "path": str(r.path) if r.path else None,
                            "default": r.name in weights.DEFAULTS,
                            "size": weights.MANIFEST[r.name].size,
                            "sha256": weights.MANIFEST[r.name].sha256,
                        }
                        for r in rows
                    ],
                    indent=2,
                )
            )
            return 0
        print(f"models folder: {folder}\n")
        print(f"  {'name':<18} {'role':<8} {'size':>10}  state")
        for r in rows:
            info = weights.MANIFEST[r.name]
            state = "missing" if not r.present else ("ok" if r.ok else f"DAMAGED ({r.problem})")
            note = "  <- default" if r.name in weights.DEFAULTS else ""
            print(f"  {r.name:<18} {r.role:<8} {_mib(info.size):>10}  {state}{note}")
        print(
            "\n`sportstrack models fetch` downloads the defaults; `fetch --all` everything; or name the files."
        )
        return 0
    if args.action == "verify":
        rows = [r for r in weights.status(args.names or None, folder) if r.present or args.names]
        if not rows:
            print(f"no model files in {folder}")
            return 1
        bad = 0
        for r in rows:
            if not r.present:
                print(f"  {r.name}: missing")
                bad += 1
            elif r.ok is False:
                print(
                    f"  {r.name}: DAMAGED ({r.problem}) - sportstrack models fetch --force {r.name}"
                )
                bad += 1
            else:
                print(f"  {r.name}: ok" + ("" if r.ok else f" ({r.problem})"))
        return 1 if bad else 0
    # fetch
    names = list(weights.MANIFEST) if args.all else (args.names or list(weights.DEFAULTS))
    failed = 0
    for name in names:
        try:
            path = weights.fetch(
                name, folder, source=args.source, force=args.force, progress=_progress(name)
            )
        except weights.WeightsError as exc:
            print(f"  {name}: FAILED - {exc}", file=sys.stderr)
            failed += 1
            continue
        print(f"  {name}: ok ({path})")
    return 1 if failed else 0


# ----------------------------------------------------------------------------- service


def _windows_service(args: argparse.Namespace) -> int:
    from . import service

    if args.action == "status":
        for key, value in service.windows_status().items():
            print(f"  {key}: {value}")
        return 0
    if args.action == "run":
        from .winservice import run

        return run()
    settings_file = service.windows_settings_file()
    if args.action == "print":
        print(
            f"# the Windows service's settings (change them, then: Restart-Service {service.WINDOWS_SERVICE})"
        )
        print(f"# {settings_file}")
        with contextlib.suppress(OSError):
            print(settings_file.read_text(encoding="utf-8"))
        return 0
    print(
        "On Windows the background service is a feature of the installer:\n"
        "  Settings > Apps > Installed apps > Sportstrack > Modify > Background service, or as administrator:\n"
        "  msiexec /i Sportstrack-<version>-x64.msi ADDLOCAL=Service      (REMOVE=Service takes it away)\n"
        f"Its settings: {settings_file}",
        file=sys.stderr,
    )
    return 2


def _cmd_service(args: argparse.Namespace) -> int:
    from .. import system
    from . import service

    if system.IS_WINDOWS:
        return _windows_service(args)
    if args.action == "run":
        print("`service run` is what the Windows service runs; on Linux systemd runs `sportstrack serve`",
              file=sys.stderr)  # fmt: skip
        return 2
    settings = _settings(args)
    if settings is None:
        return 2
    scope = "system" if args.system or (not args.user and system.is_admin()) else "user"
    spec = service.ServiceSpec(
        scope=scope,
        host=args.listen or settings.host,
        port=settings.port,
        sessions_dir=settings.sessions_dir,
        autostart=settings.autostart,
        harden=not args.no_harden,
        extra_env={} if settings.require_models else {"SPORTSTRACK_REQUIRE_MODELS": "0"},
    )
    try:
        if args.action == "print":
            print(
                f"# {spec.unit_path}\n{service.build_unit(spec)}\n# {spec.env_path}\n{service.build_env(spec)}"
            )
        elif args.action == "install":
            for line in service.install(spec, enable=not args.no_enable, start=args.start):
                print(f"  {line}")
            print(
                f"\nThe {scope} service is installed. "
                + (
                    "Start it with: "
                    + (
                        "sudo systemctl start sportstrack"
                        if spec.system
                        else "systemctl --user start sportstrack"
                    )
                )
            )
        elif args.action == "uninstall":
            for line in service.uninstall(spec, purge=args.purge):
                print(f"  {line}")
        else:
            for key, value in service.status(spec).items():
                print(f"  {key}: {value}")
    except service.ServiceError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


# ----------------------------------------------------------------------------- parsers


def add_parsers(sub) -> None:
    """Add the commands to the main parser's sub-parsers."""
    sv = sub.add_parser(
        "serve",
        help="run the backend headless: the server, no browser (settings from SPORTSTRACK_* variables)",
        description="Run the backend as a service: the API and web interface without opening a browser. "
        "Settings come from SPORTSTRACK_* environment variables (see docs/backend.md); flags win. "
        "Health: /healthz (alive) and /readyz (ready: models and folders in place).",
    )
    sv.add_argument(
        "--env-file",
        help="read SPORTSTRACK_* settings from this file first (a service's environment file)",
    )
    sv.add_argument("--host", help="address to listen on (SPORTSTRACK_HOST; default 127.0.0.1)")
    sv.add_argument("--port", type=int, help="port (SPORTSTRACK_PORT; default 8765)")
    sv.add_argument("--token", help="access token (SPORTSTRACK_TOKEN)")
    sv.add_argument(
        "--token-file", help="file the token is read from / made in (SPORTSTRACK_TOKEN_FILE)"
    )
    sv.add_argument("--sessions", help="where sessions are written (SPORTSTRACK_SESSIONS_DIR)")
    sv.add_argument(
        "--allow-host", action="append", help="more Host names to accept (SPORTSTRACK_ALLOW_HOSTS)"
    )
    sv.add_argument(
        "--log-level",
        choices=("debug", "info", "warning", "error"),
        help="(SPORTSTRACK_LOG_LEVEL)",
    )
    sv.add_argument("--autostart", action=argparse.BooleanOptionalAction, default=None,
                    help="start tracking on every connected camera and stream (SPORTSTRACK_AUTOSTART)")  # fmt: skip
    sv.add_argument(
        "--no-record",
        action="store_true",
        help="with --autostart: do not record the annotated video",
    )
    sv.add_argument(
        "--no-require-models",
        action="store_true",
        help="be ready without the models (a demo-only backend)",
    )
    sv.add_argument(
        "--strict-start", action="store_true", help="do not start while a readiness check fails"
    )
    sv.set_defaults(func=_cmd_serve)

    tk = sub.add_parser(
        "token",
        help="show the access token (or the link that signs a browser in) of a backend that listens on the network",
        description="Prints the token the backend uses - read from its token file; nothing is made. The token is a "
        "secret: whoever has the link can use the backend. For a systemd service, point --env-file at its "
        "settings: sportstrack token --url --env-file /etc/sportstrack/sportstrack.env",
    )
    tk.add_argument("--url", action="store_true", help="print the link to open (carries the token)")
    tk.add_argument(
        "--env-file",
        help="read SPORTSTRACK_* settings from this file first (a service's environment file)",
    )
    tk.add_argument(
        "--link-host",
        help="the name the backend is reached by, for --url (default: this machine's name)",
    )
    tk.add_argument("--host", help="the address the backend listens on")
    tk.add_argument("--port", type=int, help="its port")
    tk.add_argument("--token-file", help="the token file")
    tk.set_defaults(func=_cmd_token)

    dr = sub.add_parser(
        "doctor",
        help="check that this machine is ready to run the backend, and say how to fix what is not",
        description="Readiness checks: Python, packages, models, hardware, cameras, storage, settings, security, port. "
        "Exit code 0 ready, 2 something fails (1 with --strict when there are warnings).",
    )
    dr.add_argument("--json", action="store_true", help="machine-readable report")
    dr.add_argument("--strict", action="store_true", help="warnings also give a non-zero exit code")
    dr.add_argument(
        "--online",
        action="store_true",
        help="also check that the model download host can be reached",
    )
    dr.add_argument(
        "--quick", action="store_true", help="do not read the model files to verify them"
    )
    dr.add_argument(
        "--check", action="append", choices=sorted(CHECKS), help="only this check (repeatable)"
    )
    dr.add_argument(
        "--env-file",
        help="read SPORTSTRACK_* settings from this file first (a service's environment file)",
    )
    dr.add_argument("--host", help="check for serving on this address")
    dr.add_argument("--port", type=int, help="... and port")
    dr.add_argument("--sessions", help="... with this sessions folder")
    dr.add_argument(
        "--no-require-models",
        action="store_true",
        help="missing models are a warning, not a problem",
    )
    dr.set_defaults(func=_cmd_doctor)

    hl = sub.add_parser(
        "health",
        help="ask a running backend whether it is alive (or, with --ready, ready); exit code 0 = yes",
        description="GET /healthz (or /readyz) of the backend that these settings describe - SPORTSTRACK_HOST / "
        "PORT or the flags below - or of --url. Made for installers, Docker and monitoring: "
        "`sportstrack health --wait 60 --ready` returns when the backend can do its job.",
    )
    hl.add_argument(
        "--ready", action="store_true", help="ask /readyz (models and folders in place)"
    )
    hl.add_argument("--wait", type=float, default=0.0, help="keep trying for this many seconds")
    hl.add_argument("--url", help="base address of the backend (default: from the settings)")
    hl.add_argument(
        "--env-file",
        help="read SPORTSTRACK_* settings from this file first (a service's environment file)",
    )
    hl.add_argument("--host", help="the address the backend listens on")
    hl.add_argument("--port", type=int, help="its port")
    hl.set_defaults(func=_cmd_health)

    md = sub.add_parser(
        "models", help="the model weights: list, fetch (checked against checksums), verify, path"
    )
    ms = md.add_subparsers(dest="action", required=True)
    ml = ms.add_parser("list", help="what is there and what is missing")
    ml.add_argument("--json", action="store_true")
    ml.add_argument(
        "--dir", help="models folder (default SPORTSTRACK_MODELS_DIR or the data folder)"
    )
    mf = ms.add_parser(
        "fetch", help="download (the defaults, --all, or the names given); every file is checked"
    )
    mf.add_argument("names", nargs="*")
    mf.add_argument("--all", action="store_true")
    mf.add_argument(
        "--force", action="store_true", help="fetch again even if a correct file is there"
    )
    mf.add_argument(
        "--from",
        dest="source",
        help="a folder or http(s) mirror to get the files from (offline installs)",
    )
    mf.add_argument("--dir", help="models folder")
    mv = ms.add_parser(
        "verify", help="check the files in the models folder against their checksums"
    )
    mv.add_argument("names", nargs="*")
    mv.add_argument("--dir", help="models folder")
    mp = ms.add_parser("path", help="print the models folder")
    mp.add_argument("--dir", help="models folder")
    for p in (ml, mf, mv, mp):
        p.add_argument(
            "--env-file",
            help="read SPORTSTRACK_* settings from this file first (a service's environment file)",
        )
        p.set_defaults(func=_cmd_models)

    se = sub.add_parser(
        "service",
        help="install the backend as a systemd service (install | uninstall | status | print)",
        description="--system (root): /etc/systemd/system, its own user, started at boot. "
        "--user: ~/.config/systemd/user, runs as you. `print` shows the files without writing anything.",
    )
    se.add_argument(
        "action",
        choices=("install", "uninstall", "status", "print", "run"),
        help="run: what the Windows service runs (Windows starts it)",
    )
    scope = se.add_mutually_exclusive_group()
    scope.add_argument(
        "--system", action="store_true", help="a system service (default when run as root)"
    )
    scope.add_argument("--user", action="store_true", help="a user service (default otherwise)")
    se.add_argument(
        "--listen",
        help="address to listen on (default 127.0.0.1; 0.0.0.0 = the network, with a token)",
    )
    se.add_argument("--port", type=int, help="port")
    se.add_argument("--sessions", help="where sessions are written")
    se.add_argument(
        "--autostart",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="start tracking by itself",
    )
    se.add_argument(
        "--no-enable", action="store_true", help="do not enable it (start at boot / login)"
    )
    se.add_argument("--start", action="store_true", help="start it now")
    se.add_argument("--no-harden", action="store_true", help="leave out the sandboxing options")
    se.add_argument(
        "--no-require-models",
        action="store_true",
        help="be ready (/readyz) without the models: a backend for the demo and for replay only",
    )
    se.add_argument("--purge", action="store_true", help="uninstall: also remove the settings file")
    se.set_defaults(func=_cmd_service)
