"""The systemd service: what the unit and the settings file say, and install / uninstall / status with a fake
``systemctl`` (nothing here touches this machine's services)."""

import shutil
import stat
import subprocess
import sys
from pathlib import Path

import pytest

from sportstrack import cli
from sportstrack.backend import service
from sportstrack.backend.paths import BackendSettings
from sportstrack.backend.serve import parse_env_file
from sportstrack.backend.service import ServiceError, ServiceSpec

COMMAND = ["/opt/replaymaster/bin/sportstrack"]


def spec(tmp_path, scope="user", **kw):
    kw.setdefault("command", COMMAND)
    return ServiceSpec(scope=scope, home=tmp_path / "home", **kw)


@pytest.fixture
def system_root(tmp_path, monkeypatch):
    """The system service's folders moved into ``tmp_path`` (and chown made harmless)."""
    root = tmp_path / "root"
    monkeypatch.setattr(service, "SYSTEM_UNIT", root / "etc/systemd/system/replaymaster.service")
    monkeypatch.setattr(service, "SYSTEM_ENV", root / "etc/replaymaster/replaymaster.env")
    monkeypatch.setattr(service, "SYSTEM_STATE", root / "var/lib/replaymaster")
    monkeypatch.setattr(service, "SYSTEM_CACHE", root / "var/cache/replaymaster")
    chowned = []
    monkeypatch.setattr(
        shutil, "chown", lambda path, user=None, group=None: chowned.append((path, user, group))
    )
    return root, chowned


class Runner:
    """A stand-in for ``subprocess.run`` that records the commands and answers as scripted."""

    def __init__(self, answers=None, missing=False):
        self.calls, self.answers, self.missing = [], answers or {}, missing

    def __call__(self, cmd, check=True, capture_output=True, text=True):
        self.calls.append(list(cmd))
        if self.missing and cmd[0] == "systemctl":
            raise FileNotFoundError(cmd[0])
        code, out, err = 0, "", ""
        for prefix, answer in self.answers.items():
            if " ".join(cmd).startswith(prefix):
                code, out, err = answer
        if check and code:
            raise subprocess.CalledProcessError(code, cmd, out, err)
        return subprocess.CompletedProcess(cmd, code, out, err)

    def ran(self, text):
        return any(text in " ".join(call) for call in self.calls)


# ------------------------------------------------------------------------------- the unit


def test_the_system_unit(tmp_path):
    text = service.build_unit(
        spec(tmp_path, "system", sessions_dir=Path("/srv/replay/sessions"), port=9000)
    )
    lines = text.splitlines()
    for expected in (
        "ExecStart=/opt/replaymaster/bin/sportstrack serve",
        "User=replaymaster",
        "SupplementaryGroups=video",  # (cameras)
        "EnvironmentFile=-/etc/replaymaster/replaymaster.env",
        "StateDirectory=replaymaster",
        "TimeoutStopSec=45",  # (a running session is finished properly)
        "KillSignal=SIGTERM",
        "Restart=on-failure",
        "RestartPreventExitStatus=2 3",  # (a wrong setting is not retried every 5 s for ever)
        "ProtectSystem=strict",
        "ProtectHome=yes",
        "ReadWritePaths=-/srv/replay/sessions",
        "DevicePolicy=closed",
        "DeviceAllow=char-video4linux rw",
        "NoNewPrivileges=yes",
        "WantedBy=multi-user.target",
    ):
        assert expected in lines, expected
    assert lines[0] == "[Unit]" and text.endswith("\n")


def test_the_user_unit_runs_as_the_user_and_is_not_sandboxed_into_trouble(tmp_path):
    text = service.build_unit(spec(tmp_path, "user"))
    lines = text.splitlines()
    assert f"EnvironmentFile=-{tmp_path}/home/.config/replaymaster/replaymaster.env" in lines
    assert "WantedBy=default.target" in lines and "NoNewPrivileges=yes" in lines
    for absent in (
        "User=replaymaster",
        "ProtectSystem=strict",
        "DevicePolicy=closed",
        "StateDirectory",
    ):
        assert not any(line.startswith(absent) for line in lines), absent


def test_a_command_with_spaces_is_quoted_and_hardening_can_be_left_out(tmp_path):
    text = service.build_unit(
        spec(tmp_path, command=["/opt/my dir/python", "-m", "sportstrack"], harden=False)
    )
    assert "ExecStart='/opt/my dir/python' -m sportstrack serve" in text
    assert "NoNewPrivileges" not in text and "[Install]" in text


def test_a_sessions_folder_under_home_stays_writable(tmp_path):
    text = service.build_unit(spec(tmp_path, "system", sessions_dir=Path("/home/coach/sessions")))
    assert "ProtectHome=read-only" in text and "ReadWritePaths=-/home/coach/sessions" in text


# ------------------------------------------------------------------------------- the settings file


def test_the_settings_file_is_what_the_backend_reads(tmp_path):
    s = spec(tmp_path, "system", host="0.0.0.0", port=9000, autostart=True)
    env_file = tmp_path / "service.env"
    env_file.write_text(service.build_env(s))
    values = parse_env_file(env_file)
    settings = BackendSettings.from_env(values)  # (no setting is misspelled or malformed)
    assert (settings.host, settings.port, settings.autostart) == ("0.0.0.0", 9000, True)
    assert settings.sessions_dir == s.state_dir / "sessions"
    assert values["REPLAYMASTER_DATA_DIR"] == str(s.state_dir)
    assert values["REPLAYMASTER_MODELS_DIR"] == str(s.state_dir / "models")
    assert values["REPLAYMASTER_CONFIG_DIR"] == str(s.config_dir)
    assert "sportstrack token --url --env-file" in env_file.read_text()  # how to get the link


def test_the_defaults_are_this_machine_only_and_not_autostarting(tmp_path):
    values = parse_env_file_from_text(tmp_path, service.build_env(spec(tmp_path)))
    settings = BackendSettings.from_env(values)
    assert (settings.host, settings.port, settings.autostart) == ("127.0.0.1", 8765, False)
    assert "REPLAYMASTER_AUTOSTART" not in values  # (only as a comment)


def test_extra_settings_are_added(tmp_path):
    values = parse_env_file_from_text(
        tmp_path,
        service.build_env(
            spec(tmp_path, extra_env={"REPLAYMASTER_MODELS_URL": "http://mirror/m/"})
        ),
    )
    assert values["REPLAYMASTER_MODELS_URL"] == "http://mirror/m/"


def parse_env_file_from_text(tmp_path, text):
    f = tmp_path / "e.env"
    f.write_text(text)
    return parse_env_file(f)


def test_a_wrong_scope_is_refused(tmp_path):
    with pytest.raises(ValueError, match="system or user"):
        ServiceSpec(scope="global")


# ------------------------------------------------------------------------------- install


def test_install_for_the_user(tmp_path):
    run = Runner()
    s = spec(tmp_path)
    done = service.install(s, run=run)
    assert s.unit_path.read_text() == service.build_unit(s)
    assert stat.S_IMODE(s.env_path.stat().st_mode) == 0o600
    assert "REPLAYMASTER_PORT=8765" in s.env_path.read_text()
    assert run.calls == [
        ["systemctl", "--user", "daemon-reload"],
        ["systemctl", "--user", "enable", "replaymaster"],
    ]
    assert any("starts when you log in" in line for line in done)


def test_install_and_start_now(tmp_path):
    run = Runner()
    service.install(spec(tmp_path), start=True, run=run)
    assert run.calls[-1] == ["systemctl", "--user", "restart", "replaymaster"]
    run = Runner()
    service.install(spec(tmp_path), enable=False, run=run)
    assert not run.ran("enable") and not run.ran("restart")


def test_installing_again_updates_the_unit_and_keeps_your_settings(tmp_path):
    s = spec(tmp_path)
    service.install(s, run=Runner())
    s.env_path.write_text("REPLAYMASTER_PORT=1234\n")  # edited by hand
    s.unit_path.write_text("old")
    done = service.install(s, run=Runner())
    assert s.env_path.read_text() == "REPLAYMASTER_PORT=1234\n"
    assert s.unit_path.read_text() == service.build_unit(s)
    assert any("kept your settings" in line for line in done)


def test_the_system_service_needs_root(tmp_path, system_root):
    with pytest.raises(ServiceError, match="needs root"):
        service.install(spec(tmp_path, "system"), run=Runner(), is_root=lambda: False)
    assert not service.SYSTEM_UNIT.exists()


def test_install_the_system_service(tmp_path, system_root):
    _, chowned = system_root
    run = Runner({"getent passwd": (2, "", ""), "getent group video": (0, "video:x:44:", "")})
    s = spec(tmp_path, "system")
    done = service.install(s, start=True, run=run, is_root=lambda: True)
    assert service.SYSTEM_UNIT.read_text() == service.build_unit(s)
    assert (
        stat.S_IMODE(service.SYSTEM_ENV.stat().st_mode) == 0o640
    )  # (the group may read it, not others)
    useradd = next(call for call in run.calls if call[0] == "useradd")
    assert "--system" in useradd and useradd[-1] == "replaymaster"
    assert useradd[useradd.index("--groups") + 1] == "video"  # (so it may open the cameras)
    assert "/usr/sbin/nologin" in useradd
    assert run.calls[-3:] == [
        ["systemctl", "daemon-reload"],
        ["systemctl", "enable", "replaymaster"],
        ["systemctl", "restart", "replaymaster"],
    ]
    for folder in (s.state_dir, s.sessions, s.config_dir, s.cache_dir):
        assert folder.is_dir() and (folder, "replaymaster", "replaymaster") in chowned
    assert (
        service.SYSTEM_ENV,
        None,
        "replaymaster",
    ) in chowned  # (readable by the service user's group)
    assert "created the user replaymaster" in done and any("starts at boot" in d for d in done)


def test_an_existing_service_user_is_left_alone(tmp_path, system_root):
    run = Runner({"getent passwd": (0, "replaymaster:x:999:", "")})
    service.install(spec(tmp_path, "system"), run=run, is_root=lambda: True)
    assert not run.ran("useradd")
    run = Runner()
    service.install(spec(tmp_path, "system"), create_user=False, run=run, is_root=lambda: True)
    assert not run.ran("getent") and not run.ran("useradd")


def test_no_systemd_is_said_plainly(tmp_path):
    with pytest.raises(ServiceError, match="does not run systemd"):
        service.install(spec(tmp_path), run=Runner(missing=True))
    assert service.status(spec(tmp_path), run=Runner(missing=True))["active"] == "unavailable"


def test_a_failing_systemctl_says_why(tmp_path):
    run = Runner({"systemctl --user enable": (1, "", "Failed to enable unit: no such file")})
    with pytest.raises(ServiceError, match="Failed to enable unit"):
        service.install(spec(tmp_path), run=run)


# ------------------------------------------------------------------------------- uninstall, status


def test_uninstall_removes_the_unit_and_keeps_the_settings(tmp_path):
    s = spec(tmp_path)
    service.install(s, run=Runner())
    run = Runner()
    done = service.uninstall(s, run=run)
    assert not s.unit_path.exists() and s.env_path.exists()
    assert ["systemctl", "--user", "disable", "--now", "replaymaster"] in run.calls
    assert done == [f"removed {s.unit_path}"]


def test_uninstall_purge_also_removes_the_settings(tmp_path):
    s = spec(tmp_path)
    service.install(s, run=Runner())
    done = service.uninstall(s, purge=True, run=Runner())
    assert not s.unit_path.exists() and not s.env_path.exists() and len(done) == 2


def test_uninstall_of_the_system_service_never_deletes_the_data(tmp_path, system_root):
    s = spec(tmp_path, "system")
    service.install(s, run=Runner(), is_root=lambda: True)
    (s.sessions / "keep.txt").write_text("my sessions")
    done = service.uninstall(s, purge=True, run=Runner())
    assert (s.sessions / "keep.txt").exists()
    assert any("delete it yourself" in line for line in done)


def test_uninstall_when_nothing_is_installed(tmp_path):
    assert service.uninstall(spec(tmp_path), run=Runner()) == ["no service was installed"]


def test_status(tmp_path):
    s = spec(tmp_path)
    assert service.status(s, run=Runner())["installed"] is False
    service.install(s, run=Runner())
    run = Runner(
        {
            "systemctl --user is-enabled": (0, "enabled\n", ""),
            "systemctl --user is-active": (3, "inactive\n", ""),
        }
    )
    assert service.status(s, run=run) == {
        "installed": True,
        "unit": str(s.unit_path),
        "enabled": "enabled",
        "active": "inactive",
    }


# ------------------------------------------------------------------------------- the command line


def test_service_print_shows_both_files_and_writes_nothing(tmp_path, capsys, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    for var in ("REPLAYMASTER_PORT", "REPLAYMASTER_HOST", "REPLAYMASTER_AUTOSTART"):
        monkeypatch.delenv(var, raising=False)
    code = cli.main(
        [
            "service", "print", "--system", "--listen", "0.0.0.0", "--port", "9000",
            "--sessions", "/srv/replay/sessions", "--autostart",
        ]
    )  # fmt: skip
    out = capsys.readouterr().out
    assert code == 0
    for expected in (
        "# /etc/systemd/system/replaymaster.service",
        "ExecStart=",
        "ReadWritePaths=-/srv/replay/sessions",
        "# /etc/replaymaster/replaymaster.env",
        "REPLAYMASTER_HOST=0.0.0.0",
        "REPLAYMASTER_PORT=9000",
        "REPLAYMASTER_AUTOSTART=1",
        "REPLAYMASTER_SESSIONS_DIR=/srv/replay/sessions",
    ):
        assert expected in out, expected
    assert list(tmp_path.iterdir()) == []  # nothing written


def test_service_install_and_uninstall_commands(tmp_path, capsys, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    calls = []

    def fake_install(spec, **kw):
        calls.append(("install", spec, kw))
        return ["wrote it"]

    def fake_uninstall(spec, **kw):
        calls.append(("uninstall", spec, kw))
        return ["removed it"]

    monkeypatch.setattr(service, "install", fake_install)
    monkeypatch.setattr(service, "uninstall", fake_uninstall)
    assert (
        cli.main(["service", "install", "--user", "--port", "9100", "--start", "--no-harden"]) == 0
    )
    assert "wrote it" in capsys.readouterr().out
    _, s, kw = calls[-1]
    assert (s.scope, s.port, s.harden, s.home) == ("user", 9100, False, tmp_path)
    assert kw == {"enable": True, "start": True}
    assert cli.main(["service", "install", "--user", "--no-enable"]) == 0
    assert calls[-1][2] == {"enable": False, "start": False}
    assert cli.main(["service", "uninstall", "--system", "--purge"]) == 0
    assert calls[-1][0] == "uninstall" and calls[-1][1].scope == "system"
    assert calls[-1][2] == {"purge": True}


def test_service_command_reports_errors(tmp_path, capsys, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))

    def refuse(spec, **kw):
        raise ServiceError("installing the system service needs root")

    monkeypatch.setattr(service, "install", refuse)
    assert cli.main(["service", "install", "--system"]) == 1
    assert "error: installing the system service needs root" in capsys.readouterr().err
    monkeypatch.setenv("REPLAYMASTER_PORT", "eighty")
    assert cli.main(["service", "print", "--user"]) == 2


# ------------------------------------------------------------------------------- systemd's own opinion


@pytest.mark.skipif(
    shutil.which("systemd-analyze") is None, reason="systemd-analyze is not installed"
)
@pytest.mark.parametrize("scope", ["system", "user"])
def test_systemd_accepts_the_unit(tmp_path, scope):
    unit = tmp_path / "replaymaster.service"
    unit.write_text(
        service.build_unit(spec(tmp_path, scope, command=[sys.executable, "-m", "sportstrack"]))
    )
    result = subprocess.run(
        ["systemd-analyze", *(["--user"] if scope == "user" else []), "verify", str(unit)],
        capture_output=True,
        text=True,
        cwd=tmp_path,
        timeout=60,
    )
    problems = [
        line
        for line in (result.stdout + result.stderr).splitlines()
        if any(
            w in line for w in ("Unknown", "Invalid", "invalid", "not a valid", "Failed to parse")
        )
    ]
    assert not problems, problems


# ------------------------------------------------------------------------------- python -m sportstrack


def test_python_dash_m_sportstrack_runs_the_same_cli(tmp_path):
    from sportstrack import __version__

    result = subprocess.run(
        [sys.executable, "-m", "sportstrack", "--version"],
        capture_output=True,
        text=True,
        cwd=tmp_path,
        timeout=60,
    )
    assert result.returncode == 0 and __version__ in result.stdout
    result = subprocess.run(
        [sys.executable, "-m", "sportstrack", "models", "path"],
        capture_output=True,
        text=True,
        cwd=tmp_path,
        timeout=60,
        env={"PATH": "/usr/bin:/bin", "REPLAYMASTER_MODELS_DIR": str(tmp_path / "m")},
    )
    assert result.stdout.strip() == str(tmp_path / "m")
