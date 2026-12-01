import configparser
import contextlib
import socket
import threading
import time

import pytest

from sportstrack.cli import main
from sportstrack.gui import launch
from sportstrack.gui.launch import install_launcher, is_loopback, open_in_browser, run_gui


@pytest.fixture(autouse=True)
def isolated_config(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))


@pytest.mark.parametrize(
    "host, expected",
    [
        ("127.0.0.1", True),
        ("localhost", True),
        ("::1", True),
        ("[::1]", True),
        ("127.0.0.5", True),
        ("0.0.0.0", False),
        ("192.168.1.4", False),
        ("sports-pc", False),
        ("", False),
    ],
)
def test_loopback_detection(host, expected):
    assert is_loopback(host) is expected


# ------------------------------------------------------------------------------- application-menu launcher


def test_launcher_files(tmp_path):
    entry, icon = install_launcher(tmp_path / "share", command=["/usr/bin/sportstrack"])
    assert entry == tmp_path / "share" / "applications" / "sportstrack.desktop"
    assert (
        icon == tmp_path / "share" / "icons" / "hicolor" / "scalable" / "apps" / "sportstrack.svg"
    )
    assert icon.read_text().lstrip().startswith("<svg")
    cp = configparser.ConfigParser(interpolation=None)
    cp.optionxform = str  # desktop entries are case-sensitive
    cp.read(entry)
    d = cp["Desktop Entry"]
    assert (
        d["Type"] == "Application"
        and d["Name"] == "Sportstrack"
        and d["Icon"] == "sportstrack"
        and d["Terminal"] == "false"
    )
    assert d["Exec"] == "/usr/bin/sportstrack gui --app --quit-when-closed"
    assert d["StartupWMClass"] == "Sportstrack" and d["Categories"].endswith(";")
    install_launcher(
        tmp_path / "share", command=["/usr/bin/sportstrack"]
    )  # re-running just overwrites


def test_launcher_quotes_paths_with_spaces(tmp_path):
    entry, _ = install_launcher(tmp_path, command=["/opt/my apps/python3", "-m", "sportstrack"])
    exec_line = next(ln for ln in entry.read_text().splitlines() if ln.startswith("Exec="))
    assert exec_line == 'Exec="/opt/my apps/python3" -m sportstrack gui --app --quit-when-closed'


def test_launcher_defaults_to_xdg_data_home(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    assert main(["gui", "--install-launcher"]) == 0
    out = capsys.readouterr().out
    assert "sportstrack.desktop" in out and "application menu" in out
    assert (tmp_path / "data" / "applications" / "sportstrack.desktop").exists()


# ------------------------------------------------------------------------------- opening a window


def test_app_mode_prefers_a_chromium_browser(monkeypatch):
    calls = []
    monkeypatch.setattr(
        launch.shutil, "which", lambda name: "/usr/bin/chromium" if name == "chromium" else None
    )
    monkeypatch.setattr(launch.subprocess, "Popen", lambda argv, **kw: calls.append((argv, kw)))
    assert open_in_browser("http://localhost:8765/", app_mode=True) == "app window"
    argv, kw = calls[0]
    assert (
        argv[0] == "/usr/bin/chromium"
        and "--app=http://localhost:8765/" in argv
        and kw["start_new_session"] is True
    )


def test_falls_back_to_the_default_browser(monkeypatch):
    opened = []
    monkeypatch.setattr(launch.shutil, "which", lambda name: None)
    monkeypatch.setattr(launch.webbrowser, "open", lambda url: opened.append(url) or True)
    assert open_in_browser("http://x/", app_mode=True) == "browser" and opened == ["http://x/"]
    monkeypatch.setattr(launch.webbrowser, "open", lambda url: False)
    assert open_in_browser("http://x/") == "none"


# ------------------------------------------------------------------------------- run_gui


def run_in_thread(**kw):
    messages, ready = [], threading.Event()
    stop = threading.Event()
    box = {}

    def on_ready(server):
        box["server"] = server
        ready.set()

    t = threading.Thread(
        target=lambda: box.setdefault(
            "rc",
            run_gui(
                announce=messages.append,
                stop_event=stop,
                on_ready=on_ready,
                open_browser=False,
                **kw,
            ),
        ),
        daemon=True,
    )
    t.start()
    return t, stop, ready, messages, box


def test_run_gui_serves_until_told_to_stop(tmp_path):
    t, stop, ready, messages, box = run_in_thread(port=0, sessions_dir=tmp_path / "sessions")
    assert ready.wait(10)
    server = box["server"]
    import urllib.request

    assert (
        urllib.request.urlopen(f"http://127.0.0.1:{server.port}/api/info", timeout=5).status == 200
    )
    assert (
        server.app.prefs.sessions_dir == (tmp_path / "sessions").resolve()
    )  # a launch-time override
    text = "\n".join(messages)
    assert (
        f"http://localhost:{server.port}/" in text
        and "sessions folder:" in text
        and "Ctrl+C" in text
        and "token" not in text
    )
    stop.set()
    t.join(10)
    assert not t.is_alive() and box["rc"] == 0
    with pytest.raises(OSError):
        socket.create_connection(("127.0.0.1", server.port), timeout=1)  # the port is closed again


def test_port_in_use_is_reported_not_raised():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    s.listen()
    messages = []
    rc = run_gui(port=s.getsockname()[1], open_browser=False, announce=messages.append)
    s.close()
    assert rc == 2 and "cannot listen" in messages[0] and "--port 0" in messages[0]


def test_network_facing_servers_get_a_token_automatically():
    t, stop, ready, messages, box = run_in_thread(host="0.0.0.0", port=0)
    assert ready.wait(10)
    try:
        token = box["server"].token
        assert token and len(token) >= 16 and f"?token={token}" in "\n".join(messages)
        assert "protected by the access token" in "\n".join(messages)
    finally:
        stop.set()
        t.join(10)


def test_quit_when_closed_waits_for_a_visit_then_for_silence(monkeypatch):
    t, stop, ready, messages, box = run_in_thread(port=0, quit_when_closed=True, idle_grace_s=0.8)
    assert ready.wait(10)
    try:
        time.sleep(1.5)
        assert t.is_alive()  # nobody has opened the page yet: keep waiting
        import urllib.request

        urllib.request.urlopen(f"http://127.0.0.1:{box['server'].port}/api/info", timeout=5).read()
        t.join(8)  # ... and once the page goes quiet, shut down by itself
        assert not t.is_alive() and any("window was closed" in m for m in messages)
    finally:
        stop.set()
        t.join(5)


def test_a_running_session_keeps_the_server_alive(monkeypatch):
    t, stop, ready, _messages, box = run_in_thread(port=0, quit_when_closed=True, idle_grace_s=0.5)
    assert ready.wait(10)
    try:
        server = box["server"]
        import urllib.request

        urllib.request.urlopen(f"http://127.0.0.1:{server.port}/api/info", timeout=5).read()
        monkeypatch.setattr(type(server.app.manager), "active", property(lambda self: True))
        time.sleep(2.0)
        assert t.is_alive()
    finally:
        monkeypatch.undo()
        stop.set()
        t.join(5)


def test_the_menu_entry_of_the_old_name_is_replaced_not_doubled(tmp_path):
    apps = tmp_path / "applications"
    icons = tmp_path / "icons/hicolor/scalable/apps"
    apps.mkdir()
    icons.mkdir(parents=True)
    (apps / "replaymaster.desktop").write_text("[Desktop Entry]\nName=ReplayMaster\n")
    (icons / "replaymaster.svg").write_text("<svg/>")
    entry, icon = install_launcher(tmp_path, command=["sportstrack"])
    assert (entry.name, icon.name) == ("sportstrack.desktop", "sportstrack.svg")
    assert sorted(p.name for p in apps.iterdir()) == ["sportstrack.desktop"]
    assert sorted(p.name for p in icons.iterdir()) == ["sportstrack.svg"]
    text = entry.read_text()
    assert "Name=Sportstrack" in text and "Icon=sportstrack" in text


# ------------------------------------------------------------------------------- Windows: browsers, one instance, shortcut


@contextlib.contextmanager
def mock_browser(opened):
    """No browser is started: the address that would have been opened is noted."""
    real = launch.open_in_browser
    launch.open_in_browser = lambda url, app_mode=False: opened.append(url) or "browser"
    try:
        yield
    finally:
        launch.open_in_browser = real


def test_on_windows_edge_and_chrome_are_found_where_windows_puts_them(monkeypatch, tmp_path):
    monkeypatch.setattr(
        launch, "_app_path", lambda exe: None
    )  # (nothing registered under App Paths)
    edge = tmp_path / "x86" / "Microsoft" / "Edge" / "Application" / "msedge.exe"
    chrome = tmp_path / "local" / "Google" / "Chrome" / "Application" / "chrome.exe"
    for exe in (edge, chrome):
        exe.parent.mkdir(parents=True)
        exe.write_text("")
    env = {
        "ProgramFiles": str(tmp_path / "pf"),
        "ProgramFiles(x86)": str(tmp_path / "x86"),
        "LOCALAPPDATA": str(tmp_path / "local"),
    }
    assert launch._windows_browsers(env) == [
        str(edge),
        str(chrome),
    ]  # Edge first: every Windows has it
    registered = tmp_path / "elsewhere" / "msedge.exe"
    registered.parent.mkdir()
    registered.write_text("")
    monkeypatch.setattr(
        launch, "_app_path", lambda exe: str(registered) if exe == "msedge.exe" else None
    )
    assert launch._windows_browsers(env)[0] == str(registered)  # what App Paths says wins


def test_the_app_window_opens_detached_with_each_systems_flags(monkeypatch):
    calls = []
    monkeypatch.setattr(launch.subprocess, "Popen", lambda args, **kw: calls.append((args, kw)))
    monkeypatch.setattr(launch, "app_window_browsers", lambda: ["/usr/bin/chromium"])
    monkeypatch.setattr(launch.system, "IS_WINDOWS", True)
    monkeypatch.setattr(launch.system, "IS_LINUX", False)
    assert launch.open_in_browser("http://localhost:8765/", app_mode=True) == "app window"
    args, kw = calls[-1]
    assert "--app=http://localhost:8765/" in args and not any(a.startswith("--class") for a in args)
    assert kw["creationflags"] == getattr(launch.subprocess, "CREATE_NEW_PROCESS_GROUP", 0x200)


def test_a_second_start_opens_the_sportstrack_that_already_runs(tmp_path):
    first = launch.GuiServer("127.0.0.1", 0, prefs=launch.PrefsStore(tmp_path / "gui.json"))
    first.start()
    try:
        port = first.port
        assert launch.running_backend("127.0.0.1", port) == f"http://localhost:{port}/"
        opened, said = [], []
        with mock_browser(opened):
            code = run_gui("127.0.0.1", port, announce=said.append, open_browser=True)
        assert code == 0 and opened == [f"http://localhost:{port}/"]
        assert any("already running" in line for line in said)
    finally:
        first.stop()
    # a port held by something else is still an error
    with socket.socket() as other:
        other.bind(("127.0.0.1", 0))
        other.listen()
        said = []
        assert (
            run_gui("127.0.0.1", other.getsockname()[1], announce=said.append, open_browser=True)
            == 2
        )
        assert launch.running_backend("127.0.0.1", other.getsockname()[1], timeout=0.5) is None
    assert (
        launch.running_backend("192.0.2.1", 8765) is None
    )  # (only this machine's own port is asked)


def test_a_windows_start_menu_shortcut_is_made_by_windows_itself(tmp_path):
    seen = {}

    def run(cmd, env=None, **kw):
        seen.update(cmd=cmd, env=env)

    link = launch.install_windows_shortcut(tmp_path / "Programs", run=run)
    assert link == tmp_path / "Programs" / "Sportstrack.lnk"
    assert seen["cmd"][0] == "powershell" and "WScript.Shell" in seen["cmd"][-1]
    env = seen["env"]
    assert (
        env["ST_LINK"] == str(link)
        and env["ST_ARGS"] == "-m sportstrack gui --app --quit-when-closed"
    )
    assert env["ST_ICON"].endswith("sportstrack.ico") and launch.ICON.is_file()
