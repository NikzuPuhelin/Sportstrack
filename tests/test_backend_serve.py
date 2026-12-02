"""The headless backend: an access token that lasts, tracking that starts by itself, the health endpoints,
and a start / stop that leaves everything finished."""

import io
import json
import logging
import os
import re
import socket
import stat
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from sportstrack import __version__, cli
from sportstrack.backend import doctor
from sportstrack.backend.doctor import READINESS, Check, Report
from sportstrack.backend.paths import BackendSettings
from sportstrack.backend.serve import (
    Autostart,
    access_link,
    configure_logging,
    existing_token,
    parse_env_file,
    resolve_token,
    run_backend,
    scrubbed,
    settings_from,
)
from sportstrack.gui import GuiServer, PrefsStore
from sportstrack.live import SourceRegistry

from .live_helpers import make_clip
from .test_gui_manager import FakeSession
from .test_gui_server import Client, wait_for
from .test_gui_sources_api import World, cam


@pytest.fixture
def hermetic(tmp_path, monkeypatch):
    """Settings, models and the current folder all inside ``tmp_path``: nothing of this machine leaks in.
    (``--env-file`` puts settings into the environment: it is put back after the test.)"""
    saved = dict(os.environ)
    monkeypatch.setenv("SPORTSTRACK_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("SPORTSTRACK_CONFIG_DIR", str(tmp_path / "config"))
    for var in ("SPORTSTRACK_MODELS_DIR", "SPORTSTRACK_TOKEN", "SPORTSTRACK_TOKEN_FILE"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.chdir(tmp_path)  # (a bare weights name is looked for in the current folder too)
    yield tmp_path
    os.environ.clear()
    os.environ.update(saved)


@pytest.fixture
def clean_logging():
    root = logging.getLogger()
    handlers, level = root.handlers[:], root.level
    yield
    for h in root.handlers[:]:
        if h not in handlers:
            root.removeHandler(h)
    for h in handlers:
        if h not in root.handlers:
            root.addHandler(h)
    root.setLevel(level)


def net_settings(tmp_path, **kw):
    kw.setdefault("token_file", tmp_path / "config" / "token")
    return BackendSettings(host="0.0.0.0", port=0, sessions_dir=tmp_path / "sessions", **kw)


# ------------------------------------------------------------------------------- the access token


def test_a_given_token_wins(tmp_path):
    s = net_settings(tmp_path, token="abc")
    assert resolve_token(s) == ("abc", "given")
    assert not s.token_file.exists()  # (nothing is written)


def test_this_machine_only_needs_no_token(tmp_path):
    for host in ("127.0.0.1", "localhost", "::1"):
        token, where = resolve_token(BackendSettings(host=host, token_file=tmp_path / "t"))
        assert token is None and "this machine only" in where
    assert not (tmp_path / "t").exists()


def test_the_token_for_the_network_is_made_once_and_kept(tmp_path):
    s = net_settings(tmp_path)
    token, where = resolve_token(s)
    assert len(token) >= 30 and where == f"new file {s.token_file}"
    assert stat.S_IMODE(s.token_file.stat().st_mode) == 0o600  # the owner only
    assert resolve_token(s) == (token, f"file {s.token_file}")  # the same link after a restart
    assert s.token_file.read_text().strip() == token


def test_a_blank_token_file_is_filled(tmp_path):
    s = net_settings(tmp_path)
    s.token_file.parent.mkdir(parents=True)
    s.token_file.write_text("  \n")
    token, where = resolve_token(s)
    assert token and where.startswith("new file")
    assert s.token_file.read_text().strip() == token


def test_a_token_made_by_another_process_at_the_same_moment_stands(tmp_path, monkeypatch):
    s = net_settings(tmp_path)
    s.token_file.parent.mkdir(parents=True)
    real_open = os.open

    def racing_open(path, flags, mode=0o777):
        if flags & os.O_EXCL:
            Path(path).write_text("theirs\n")  # the other process was first
        return real_open(path, flags, mode)

    monkeypatch.setattr(os, "open", racing_open)
    assert resolve_token(s) == ("theirs", f"file {s.token_file}")
    assert s.token_file.read_text() == "theirs\n"  # (not overwritten)


def test_an_unreadable_token_file_is_an_error(tmp_path):
    with pytest.raises(OSError, match="cannot read the token file"):
        resolve_token(net_settings(tmp_path, token_file=tmp_path))  # (a folder)


def test_the_default_token_file_follows_the_config_folder(tmp_path, hermetic):
    token, where = resolve_token(BackendSettings(host="0.0.0.0"))
    assert (hermetic / "config" / "token").read_text().strip() == token
    assert where.endswith(str(hermetic / "config" / "token"))


def test_existing_token_never_makes_one(tmp_path):
    s = net_settings(tmp_path)
    token, why = existing_token(s)
    assert token is None and "no token yet" in why and not s.token_file.exists()
    s.token_file.parent.mkdir(parents=True)
    s.token_file.write_text("abc\n")
    assert existing_token(s) == ("abc", f"file {s.token_file}")
    assert existing_token(net_settings(tmp_path, token="given")) == ("given", "given")
    assert existing_token(BackendSettings(host="::1"))[0] is None
    token, why = existing_token(net_settings(tmp_path, token_file=tmp_path))
    assert token is None and "cannot read" in why


def test_the_link_to_open(monkeypatch):
    host = socket.gethostname() or "localhost"
    assert access_link(BackendSettings(host="0.0.0.0", port=9000), "tok") == (
        f"http://{host}:9000/?token=tok"
    )
    assert access_link(BackendSettings(host="127.0.0.1"), None) == "http://localhost:8765/"
    assert access_link(BackendSettings(host="192.168.1.5", port=1), "t") == (
        "http://192.168.1.5:1/?token=t"
    )
    assert (
        access_link(BackendSettings(host="fe80::1", port=1), "t") == "http://[fe80::1]:1/?token=t"
    )


def test_a_service_environment_file_is_read(tmp_path):
    f = tmp_path / "env"
    f.write_text(
        '# the backend\n\nSPORTSTRACK_HOST=0.0.0.0\nexport SPORTSTRACK_PORT="9000"\n'
        "  SPORTSTRACK_TOKEN_FILE = '/srv/a b/token'\n; another comment\nnot a setting\n"
        "SPORTSTRACK_LOG_LEVEL=debug\n"
    )
    assert parse_env_file(f) == {
        "SPORTSTRACK_HOST": "0.0.0.0",
        "SPORTSTRACK_PORT": "9000",
        "SPORTSTRACK_TOKEN_FILE": "/srv/a b/token",
        "SPORTSTRACK_LOG_LEVEL": "debug",
    }


def test_the_token_is_never_said(tmp_path):
    said = []
    say = scrubbed(said.append, "s3cr3t-token")
    say("Sportstrack is running at http://localhost:8765/?token=s3cr3t-token")
    assert said == ["Sportstrack is running at http://localhost:8765/?token=<token>"]
    assert scrubbed(said.append, None) == said.append  # (nothing to hide: as it was)


def test_token_command(tmp_path, capsys, hermetic):
    tfile = tmp_path / "tok"
    tfile.write_text("abc123\n")
    base = ["token", "--host", "0.0.0.0", "--token-file", str(tfile)]
    assert cli.main(base) == 0
    assert capsys.readouterr().out.strip() == "abc123"
    assert cli.main([*base, "--url", "--port", "9000"]) == 0
    assert capsys.readouterr().out.strip() == (
        f"http://{socket.gethostname() or 'localhost'}:9000/?token=abc123"
    )
    # a service's settings come from its environment file
    envfile = tmp_path / "service.env"
    envfile.write_text(f"SPORTSTRACK_HOST=0.0.0.0\nSPORTSTRACK_TOKEN_FILE={tfile}\n")
    assert cli.main(["token", "--env-file", str(envfile)]) == 0
    assert capsys.readouterr().out.strip() == "abc123"
    assert cli.main(["token", "--env-file", str(tmp_path / "nope.env")]) == 2
    assert "cannot read" in capsys.readouterr().err


def test_with_the_windows_services_settings_file_the_services_token_is_found(
    tmp_path, capsys, hermetic, monkeypatch
):
    # an administrator's command with C:\ProgramData\Sportstrack\sportstrack.env looks in the service's folders
    # (that file names none), not in the administrator's own
    folders = ("SPORTSTRACK_CONFIG_DIR", "SPORTSTRACK_DATA_DIR", "SPORTSTRACK_CACHE_DIR")
    for var in (*folders, "SPORTSTRACK_SESSIONS_DIR"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "admin-config"))
    monkeypatch.setenv("ProgramData", str(tmp_path / "ProgramData"))
    home = tmp_path / "ProgramData" / "Sportstrack"
    (home / "config").mkdir(parents=True)
    (home / "config" / "token").write_text("svc-token\n")
    settings = home / "sportstrack.env"
    bom = b"\xef\xbb\xbf"  # (as Notepad or PowerShell 5.1 may save it)
    settings.write_bytes(bom + b"SPORTSTRACK_HOST=0.0.0.0\r\nSPORTSTRACK_PORT=9100\r\n")
    args = ["token", "--url", "--env-file", str(settings), "--link-host", "srv01.corp.example"]
    assert cli.main(args) == 0
    assert capsys.readouterr().out.strip() == "http://srv01.corp.example:9100/?token=svc-token"
    assert os.environ["SPORTSTRACK_SESSIONS_DIR"] == str(home / "sessions")
    # any other settings file is only what it says
    for var in (*folders, "SPORTSTRACK_SESSIONS_DIR"):
        os.environ.pop(var, None)
    other = tmp_path / "other.env"
    other.write_text("SPORTSTRACK_HOST=0.0.0.0\n")
    assert cli.main(["token", "--env-file", str(other)]) == 1
    assert "no token yet" in capsys.readouterr().err
    assert "SPORTSTRACK_CONFIG_DIR" not in os.environ


def test_token_link_for_a_name_in_dns(tmp_path, capsys, hermetic):
    tfile = tmp_path / "tok"
    tfile.write_text("abc123\n")
    args = ["token", "--url", "--host", "0.0.0.0", "--token-file", str(tfile)]
    assert cli.main([*args, "--link-host", "replay.example.com"]) == 0
    assert capsys.readouterr().out.strip() == "http://replay.example.com:8765/?token=abc123"


def test_the_env_file_of_a_service_is_seen_by_doctor_and_models(tmp_path, capsys, hermetic):
    envfile = tmp_path / "service.env"
    envfile.write_text(
        f"SPORTSTRACK_MODELS_DIR={tmp_path / 'm'}\nSPORTSTRACK_SESSIONS_DIR={tmp_path / 's'}\n"
        "SPORTSTRACK_REQUIRE_MODELS=0\n"
    )
    assert cli.main(["models", "path", "--env-file", str(envfile)]) == 0
    assert capsys.readouterr().out.strip() == str(tmp_path / "m")
    cli.main(["doctor", "--json", "--quick", "--env-file", str(envfile), "--check", "storage"])
    (storage,) = json.loads(capsys.readouterr().out)["checks"]
    assert str(tmp_path / "s") in storage["summary"]
    assert cli.main(["doctor", "--env-file", str(tmp_path / "missing.env")]) == 2
    assert "cannot read" in capsys.readouterr().err


def test_token_command_when_there_is_none(tmp_path, capsys, hermetic):
    # on the network, and nothing made yet: say so (and make nothing)
    code = cli.main(["token", "--host", "0.0.0.0", "--token-file", str(tmp_path / "x" / "tok")])
    assert code == 1 and "no token yet" in capsys.readouterr().err
    assert not (tmp_path / "x").exists()
    # this machine only: nothing is wrong, and the plain link is the answer
    assert cli.main(["token"]) == 0
    assert "no token is needed" in capsys.readouterr().err
    assert cli.main(["token", "--url"]) == 0
    assert capsys.readouterr().out.strip() == "http://localhost:8765/"


# ------------------------------------------------------------------------------- settings and logging


def test_flags_win_over_the_environment(tmp_path):
    env = {
        "SPORTSTRACK_HOST": "0.0.0.0",
        "SPORTSTRACK_PORT": "9000",
        "SPORTSTRACK_AUTOSTART": "1",
        "SPORTSTRACK_ALLOW_HOSTS": "a.example",
    }
    args = SimpleNamespace(
        host="10.0.0.2",
        port=None,
        token="t",
        token_file=str(tmp_path / "tok"),
        sessions=str(tmp_path / "s"),
        allow_host=["b.example"],
        log_level="debug",
        autostart=False,
        no_record=True,
        no_require_models=True,
    )
    s = settings_from(args, env)
    assert (s.host, s.port, s.token) == ("10.0.0.2", 9000, "t")
    assert s.allow_hosts == ("a.example", "b.example")
    assert (s.autostart, s.autostart_record, s.require_models) == (False, False, False)
    assert s.log_level == "debug" and s.sessions_dir == tmp_path / "s"
    assert s.token_file == tmp_path / "tok"


def test_a_bad_setting_names_the_variable():
    with pytest.raises(ValueError, match="SPORTSTRACK_PORT"):
        settings_from(SimpleNamespace(), {"SPORTSTRACK_PORT": "eighty"})


def test_logging_is_timestamped_lines_and_can_be_configured_twice(clean_logging):
    buf = io.StringIO()
    plain = logging.StreamHandler(io.StringIO())  # what `sportstrack` itself installs at start-up
    logging.getLogger().addHandler(plain)
    configure_logging("warning", buf)
    configure_logging("warning", buf)
    logging.getLogger("x").info("not at this level")
    logging.getLogger("x").warning("something")
    lines = buf.getvalue().splitlines()
    assert len(lines) == 1  # (one handler, not two)
    assert re.fullmatch(r"\d{4}-\d\d-\d\d \d\d:\d\d:\d\d WARNING x: something", lines[0])
    assert plain not in logging.getLogger().handlers


# ------------------------------------------------------------------------------- tracking that starts itself


class FakeManager:
    """What the autostart uses of the session manager."""

    def __init__(self):
        self.active = False
        self.error = None
        self.starts = 0
        self.stop_requests = 0
        self.requests = []
        self.refuse = None

    def start(self, request):
        if self.refuse:
            raise self.refuse
        self.requests.append(request)
        self.starts += 1
        self.error = None
        self.active = True

    def stop(self):  # somebody stops it by hand
        self.stop_requests += 1
        self.active = False

    def end(self, error=None):  # it ends by itself
        self.active, self.error = False, error


class FakeSources:
    def __init__(self, *items):
        self.items = list(items)

    def connected(self):
        return list(self.items)


def source(sid, kind="camera", usable=True):
    return SimpleNamespace(id=sid, kind=kind, usable=usable)


@pytest.fixture
def auto():
    lines = []
    app = SimpleNamespace(manager=FakeManager(), sources=FakeSources(source("video0")))
    a = Autostart(app, cooldown_s=10, max_backoff_s=80, healthy_after_s=60, announce=lines.append)
    a.lines, a.manager = lines, app.manager
    return a


def test_nothing_connected_nothing_starts(auto):
    auto.app.sources.items = []
    assert auto.tick(0) is False and auto.manager.requests == []


def test_cameras_and_streams_start_files_do_not(auto):
    auto.app.sources.items = [
        source("video0"),
        source("door", "stream"),
        source("clip", "file"),
        source("video2", usable=False),
    ]
    assert auto.tick(0) is True
    assert auto.manager.requests == [
        {
            "source": "sources",
            "sources": ["video0", "door"],
            "follow": True,
            "record_overlay": True,
            "record_raw": False,
        }
    ]
    assert auto.started_sessions == 1 and "tracking 2 sources: video0, door" in auto.lines[-1]


def test_the_recording_can_be_left_off(auto):
    auto.record = False
    auto.tick(0)
    assert auto.manager.requests[0]["record_overlay"] is False


def test_a_running_session_is_left_alone(auto):
    assert auto.tick(0)
    assert not auto.tick(1) and not auto.tick(1000)
    assert len(auto.manager.requests) == 1


def test_a_session_that_ends_is_started_again_after_a_short_pause(auto):
    auto.tick(0)
    auto.manager.end()
    assert not auto.tick(100)  # sees the end: the pause starts
    assert not auto.tick(109)
    assert auto.tick(110)
    assert len(auto.manager.requests) == 2


def test_a_session_that_ends_between_two_looks_is_still_seen(auto):
    auto.tick(0)
    auto.manager.end("cannot open the camera")  # over before the next look
    assert not auto.tick(5)  # (not started again at once)
    assert "cannot open the camera" in auto.lines[-1]


def test_failures_back_off_up_to_a_limit(auto):
    t, pauses = 0, []
    for _ in range(6):
        assert auto.tick(t) is True
        auto.manager.end("camera lost")
        auto.tick(t + 1)  # sees the end
        pauses.append(auto._not_before - (t + 1))
        t = auto._not_before
    assert pauses == [20, 40, 80, 80, 80, 80]
    assert "ended with an error (camera lost); trying again in 20 s" in auto.lines[1]


def test_a_session_that_ran_well_starts_the_pauses_over(auto):
    auto._backoff = 80
    auto.tick(0)
    auto.manager.end("the camera was unplugged")
    assert not auto.tick(3600)  # an hour later
    assert auto._not_before == 3610  # the short pause, not the long one
    assert "after 3600 s" in auto.lines[-1]


def test_a_clean_end_resets_the_pause(auto):
    auto.tick(0)
    auto.manager.end("x")
    auto.tick(1)  # pause: 20
    assert auto.tick(21)
    auto.manager.end()
    auto.tick(22)
    assert auto._not_before == 32  # back to the cooldown


def test_a_start_that_is_refused_is_retried_later(auto):
    auto.manager.refuse = RuntimeError("the models are missing")
    assert auto.tick(0) is False
    assert (
        "could not start tracking (the models are missing); trying again in 20 s"
        in (auto.lines[-1])
    )
    assert not auto.tick(19)
    assert auto.tick(20) is False  # refused again: now 40
    assert auto._not_before == 60
    auto.manager.refuse = None
    assert not auto.tick(59)
    assert auto.tick(60)


def test_a_session_stopped_by_hand_stays_stopped(auto):
    auto.tick(0)
    auto.manager.stop()
    for t in (5, 50, 500, 5000):
        assert not auto.tick(t)
    assert len(auto.manager.requests) == 1


def test_it_takes_over_again_after_somebody_starts_one_by_hand(auto):
    auto.tick(0)
    auto.manager.stop()
    assert not auto.tick(100)  # stopped by hand: leave it
    auto.manager.start({"source": "demo"})  # ... until somebody starts one
    assert not auto.tick(101)
    auto.manager.end()  # and it ends
    assert not auto.tick(102)
    assert auto.tick(112)


def test_the_thread_starts_tracking_survives_a_failing_look_and_stops(caplog):
    sources = FakeSources(source("video0"))
    real, calls = sources.connected, []

    def flaky():
        calls.append(1)
        if len(calls) == 1:
            raise RuntimeError("udev hiccup")
        return real()

    sources.connected = flaky
    app = SimpleNamespace(manager=FakeManager(), sources=sources)
    stop = threading.Event()
    thread = Autostart(app, poll_s=0.01, cooldown_s=0.0, stop=stop, announce=lambda line: None)
    with caplog.at_level(logging.ERROR):
        thread.start()
        wait_for(lambda: thread.started_sessions == 1, 5)
        stop.set()
        thread.join(5)
    assert not thread.is_alive() and "autostart failed" in caplog.text


@pytest.fixture
def live(tmp_path):
    """A real server with a fake session behind it and sources that can come and go."""
    world = World()
    prefs = PrefsStore(tmp_path / "gui.json", tmp_path / "sessions")
    registry = SourceRegistry(
        prefs.saved_sources(),
        discover=world.discover,
        check=world.check,
        on_saved_change=prefs.set_saved_sources,
        connected_every_s=0.0,
        disconnected_every_s=0.0,
    )
    server = GuiServer(port=0, prefs=prefs, session_cls=FakeSession, sources=registry)
    server.start()
    FakeSession.instances, FakeSession.available, FakeSession.results = [], [], []
    yield SimpleNamespace(server=server, registry=registry, world=world, tmp=tmp_path)
    server.stop()
    registry.close()


def test_autostart_on_a_real_server(live):
    live.world.cameras = [cam(0, "Logitech")]
    live.world.up = {"rtsp://door.local/s1"}
    door = live.registry.add("rtsp://door.local/s1", "Front door")
    live.registry.add(str(make_clip(live.tmp / "clip.mp4")), "A clip")
    live.registry.refresh(wait=True)
    assert {s.kind for s in live.registry.connected()} == {"camera", "stream", "file"}
    auto = Autostart(live.server.app, announce=lambda line: None)

    assert auto.tick(0.0)
    wait_for(lambda: FakeSession.instances and FakeSession.instances[0].out_dir is not None, 10)
    session = FakeSession.instances[0]
    assert session.opts.sources == {"video0": "/dev/video0", door.id: door.target}  # (not the clip)
    assert session.opts.follow is True and session.cfg.live.record_overlay is True
    assert not auto.tick(1.0)  # running

    status, _ = Client(live.server).json("POST", "/api/session/stop")
    assert status == 200
    wait_for(lambda: not live.server.app.manager.active, 10)
    assert not auto.tick(1000.0) and not auto.tick(2000.0)  # stopped by hand: stays stopped
    assert len(FakeSession.instances) == 1


# ------------------------------------------------------------------------------- the health endpoints


@pytest.fixture
def backend(hermetic):
    started = []

    def make(token=None, **settings):
        prefs = PrefsStore(hermetic / "config" / "gui.json", hermetic / "sessions")
        server = GuiServer(port=0, prefs=prefs, token=token)
        server.app.backend_settings = BackendSettings(
            sessions_dir=hermetic / "sessions", token=token, **settings
        )
        server.start()
        started.append(server)
        return server

    yield make
    for server in started:
        server.stop()


def canned(**states):
    return Report(
        [Check(name, name, state, f"{name} is {state}") for name, state in states.items()]
    )


ALL_OK = dict.fromkeys(READINESS, "ok")


def test_healthz_answers_without_a_token_or_a_known_host(backend):
    server = backend(token="s3cret")
    client = Client(server)
    status, body = client.get("/healthz")
    assert status == 200 and body == {"status": "ok", "version": __version__}
    assert client.call("GET", "/healthz")[1]["cache-control"] == "no-store"
    balancer = {"Host": "balancer.internal"}  # (a probe by whatever name it knows the backend)
    assert client.call("GET", "/healthz", headers=balancer)[0] == 200
    assert client.call("GET", "/readyz", headers=balancer)[0] in (200, 503)
    # nothing else is opened up
    assert client.call("GET", "/api/prefs", headers=balancer)[0] == 403
    assert client.call("GET", "/api/prefs")[0] == 401
    assert client.call("GET", "/api/backend")[0] == 401


def test_the_probes_can_be_asked_with_head_and_only_read(backend):
    client = Client(backend())
    for path in ("/healthz", "/readyz"):
        status, headers, payload = client.call("HEAD", path)
        assert status in (200, 503) and payload == b"" and int(headers["content-length"]) > 0
        assert client.call("POST", path, body={})[0] == 405


def test_readyz_is_503_until_the_models_are_in_place(backend, hermetic):
    server = backend()  # (models are required unless said otherwise)
    status, headers, payload = Client(server).call("GET", "/readyz")
    body = json.loads(payload)
    assert status == 503 and body["ready"] is False
    assert set(body["checks"]) == set(READINESS)
    assert body["checks"]["weights"] == "fail" and body["checks"]["packages"] == "ok"
    assert "no-store" in headers.get("cache-control", "")
    assert str(hermetic) not in payload.decode()  # only names and states: no paths, no fixes


def test_readyz_without_models_when_they_are_not_required(backend):
    server = backend(require_models=False)  # a demo-only backend
    status, _, payload = Client(server).call("GET", "/readyz")
    body = json.loads(payload)
    assert status == 200 and body["ready"] is True
    assert body["checks"]["weights"] == "warn" and body["checks"]["packages"] == "ok"


def test_readyz_follows_the_checks_and_is_not_recomputed_at_every_probe(backend, monkeypatch):
    server = backend()
    answer, calls = {"report": canned(**ALL_OK)}, []

    def fake_checks(settings=None, **kw):
        calls.append(kw)
        return answer["report"]

    monkeypatch.setattr(doctor, "run_checks", fake_checks)
    client = Client(server)
    status, body = client.get("/readyz")
    assert status == 200 and body == {"ready": True, "checks": ALL_OK}
    assert (
        calls[0]["serving"] is True and calls[0]["deep"] is False
    )  # cheap: no hashing of the models
    assert list(calls[0]["only"]) == list(READINESS)
    for _ in range(5):
        client.get("/readyz")
    assert len(calls) == 1  # (kept for a few seconds)
    answer["report"] = canned(**{**ALL_OK, "weights": "fail"})
    server.app._reports.clear()
    status, body = client.get("/readyz")
    assert status == 503 and body["ready"] is False and body["checks"]["weights"] == "fail"
    assert len(calls) == 2


def test_api_backend_is_behind_the_token_and_says_everything(backend, hermetic):
    server = backend(token="s3cret", require_models=False)
    assert Client(server).call("GET", "/api/backend")[0] == 401
    signed_in = (
        {"Cookie": "rm_token=s3cret"},  # a browser
        {"Authorization": "Bearer s3cret"},  # a script or a monitor
        {"Authorization": "bearer  s3cret "},
    )
    for headers in signed_in:
        status, _, payload = Client(server, headers).call("GET", "/api/backend")
        body = json.loads(payload)
        assert status == 200
        assert body["version"] == __version__ and body["pid"] == os.getpid()
        assert body["uptime_s"] >= 0 and body["session"]["state"] == "idle"
        assert body["sessions_dir"] == str(hermetic / "sessions")
        ids = [c["id"] for c in body["report"]["checks"]]
        assert "hardware" in ids and "storage" in ids and "network" not in ids
        assert body["report"]["ready"] is True
        assert "s3cret" not in payload.decode()  # (never the token)
    for headers in (
        {"Authorization": "Bearer wrong"},
        {"Authorization": "s3cret"},  # no scheme
        {"Authorization": "Basic czNjcjN0"},
        {"Cookie": "rm_token=wrong"},
    ):
        assert Client(server, headers).call("GET", "/api/backend")[0] == 401, headers


def test_a_wrong_bearer_token_does_not_open_the_gui_either(backend):
    server = backend(token="s3cret")
    assert Client(server, {"Authorization": "Bearer s3cret"}).call("GET", "/api/prefs")[0] == 200
    assert Client(server, {"Authorization": "Bearer nope"}).call("GET", "/api/prefs")[0] == 401
    assert server.app.token_ok(None, None, "Bearer s3cret")
    assert not server.app.token_ok(None, None, "Bearer")
    assert not server.app.token_ok(None, None, None)


# ------------------------------------------------------------------------------- running it


class Running:
    """``run_backend`` in a thread: started, asked something, stopped."""

    def __init__(self, settings, **kw):
        self.lines, self.server, self.code = [], None, None
        self.stop = threading.Event()
        self._up = threading.Event()

        def on_ready(server):
            self.server = server
            self._up.set()

        def target():
            self.code = run_backend(
                settings, announce=self.lines.append, stop_event=self.stop, on_ready=on_ready, **kw
            )
            self._up.set()  # (it may end without ever being ready)

        self.thread = threading.Thread(target=target, daemon=True)
        self.thread.start()
        assert self._up.wait(30), self.lines

    def finish(self):
        self.stop.set()
        self.thread.join(40)
        assert not self.thread.is_alive()
        return self.code


def test_serve_starts_answers_and_stops_cleanly(hermetic, clean_logging):
    run = Running(BackendSettings(port=0, sessions_dir=hermetic / "sessions", require_models=False))
    client = Client(run.server)
    assert client.get("/healthz")[0] == 200 and client.get("/readyz")[0] == 200
    assert run.server.app.backend_settings is not None
    text = "\n".join(run.lines)
    assert "access: this machine only" in text and "/healthz, /readyz" in text
    port = run.server.port
    assert run.finish() == 0
    with pytest.raises(OSError):  # (the port is closed again)
        socket.create_connection(("127.0.0.1", port), timeout=2).close()


def test_serve_on_the_network_keeps_one_token_and_never_logs_it(hermetic, clean_logging):
    settings = net_settings(hermetic, require_models=False)
    first = Running(settings)
    token = first.server.token
    assert token == settings.token_file.read_text().strip()
    assert Client(first.server).call("GET", "/api/prefs")[0] == 401  # (no token, no GUI)
    assert Client(first.server, {"Authorization": f"Bearer {token}"}).get("/api/prefs")[0] == 200
    assert Client(first.server).get("/healthz")[0] == 200  # (the probes need none)
    assert first.finish() == 0
    second = Running(settings)  # a restart: the same link
    assert second.server.token == token
    assert second.finish() == 0
    for run in (first, second):
        assert token not in "\n".join(run.lines)
        assert "access token: " in "\n".join(run.lines)


def test_serve_cannot_start_on_a_port_in_use(hermetic, clean_logging):
    with socket.socket() as taken:
        taken.bind(("127.0.0.1", 0))
        taken.listen()
        lines = []
        code = run_backend(
            BackendSettings(
                port=taken.getsockname()[1], sessions_dir=hermetic / "s", require_models=False
            ),
            announce=lines.append,
            stop_event=threading.Event(),
        )
    assert code == 2 and any("cannot listen" in line for line in lines)


def test_serve_stops_when_the_token_cannot_be_read(hermetic, clean_logging):
    lines = []
    code = run_backend(
        net_settings(hermetic, token_file=hermetic),
        announce=lines.append,
        stop_event=threading.Event(),
    )
    assert code == 2 and any("cannot read the token file" in line for line in lines)


def test_strict_start_refuses_a_backend_that_is_not_ready(hermetic, clean_logging):
    lines = []
    code = run_backend(  # (the models are required and not there)
        BackendSettings(port=0, sessions_dir=hermetic / "sessions"),
        announce=lines.append,
        stop_event=threading.Event(),
        strict_start=True,
    )
    assert code == 3 and any("not starting" in line for line in lines)
    assert not any("listening on" in line for line in lines)  # (no server was started)


def test_serve_logs_what_is_wrong_and_goes_on(hermetic, clean_logging, caplog):
    with caplog.at_level(logging.WARNING):
        run = Running(
            BackendSettings(port=0, sessions_dir=hermetic / "sessions")
        )  # models required
        assert Client(run.server).call("GET", "/readyz")[0] == 503  # up, and not ready
        assert run.finish() == 0
    assert "weights" in caplog.text and "sportstrack models fetch" in caplog.text  # with the fix


def test_serve_with_autostart_tracks_what_is_connected(hermetic, clean_logging, monkeypatch):
    from sportstrack.backend import serve as serve_module

    created = []

    class Spy(Autostart):
        def __init__(self, app, **kw):
            super().__init__(app, poll_s=0.02, cooldown_s=0.0, **kw)
            created.append(self)

    monkeypatch.setattr(serve_module, "Autostart", Spy)
    run = Running(
        BackendSettings(
            port=0, sessions_dir=hermetic / "sessions", require_models=False, autostart=True
        )
    )
    (autostart,) = created
    assert autostart.record is True and autostart.is_alive()
    assert run.finish() == 0
    autostart.join(10)
    assert not autostart.is_alive()  # (stopped with the server)


def test_the_serve_command_reads_its_settings_from_the_environment(
    hermetic, clean_logging, monkeypatch, capsys
):
    monkeypatch.setenv("SPORTSTRACK_PORT", "eighty")
    assert cli.main(["serve"]) == 2
    assert "SPORTSTRACK_PORT" in capsys.readouterr().err
    monkeypatch.setenv("SPORTSTRACK_PORT", "0")
    assert cli.main(["serve", "--strict-start"]) == 3  # (models required, none there)


# ------------------------------------------------------------------------------- sportstrack health


def test_health_command_asks_a_running_backend(backend, capsys, monkeypatch):
    server = backend(require_models=False)
    url = f"http://127.0.0.1:{server.port}"
    assert cli.main(["health", "--url", url]) == 0
    assert f"alive: Sportstrack {__version__} at {url}" in capsys.readouterr().out
    assert cli.main(["health", "--url", url, "--ready"]) == 0
    out = capsys.readouterr().out
    assert out.startswith("ready: ") and "packages ok" in out
    # the settings say where the backend is, as they do for the service
    assert cli.main(["health", "--host", "127.0.0.1", "--port", str(server.port)]) == 0
    capsys.readouterr()
    monkeypatch.setenv("SPORTSTRACK_PORT", str(server.port))
    assert cli.main(["health"]) == 0


def test_health_command_says_what_is_not_ready(backend, capsys):
    server = backend()  # (the models are required and not there)
    url = f"http://127.0.0.1:{server.port}"
    assert cli.main(["health", "--url", url]) == 0  # alive ...
    assert cli.main(["health", "--url", url, "--ready"]) == 1  # ... and not ready
    err = capsys.readouterr().err
    assert err.startswith("not ready: ") and "weights fail" in err and "sportstrack doctor" in err


def test_health_command_when_nothing_answers(capsys):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]  # (free again once closed)
    assert cli.main(["health", "--host", "127.0.0.1", "--port", str(port)]) == 1
    assert "no answer from" in capsys.readouterr().err


def test_health_command_waits_for_the_backend(hermetic, capsys):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    servers = []

    def start_later():  # a backend that comes up while `health --wait` is waiting for it
        time.sleep(1.2)
        prefs = PrefsStore(hermetic / "gui.json", hermetic / "sessions")
        server = GuiServer("127.0.0.1", port, prefs=prefs)
        server.start()
        servers.append(server)

    thread = threading.Thread(target=start_later)
    thread.start()
    try:
        code = cli.main(["health", "--host", "127.0.0.1", "--port", str(port), "--wait", "30"])
    finally:
        thread.join()
        for server in servers:
            server.stop()
    assert code == 0 and "alive:" in capsys.readouterr().out
