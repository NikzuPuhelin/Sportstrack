import configparser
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
