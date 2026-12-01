"""What the machine is, asked per operating system: memory, the CPU, rights, the stop signals, an exclusive
port, the user's folders, the Windows bundle and a program without a console.  The Windows answers come from
its APIs and are checked on Windows (CI runs these tests there too)."""

import json
import signal
import socket
import sys

import pytest

from sportstrack import system

windows_only = pytest.mark.skipif(sys.platform != "win32", reason="Windows APIs")
posix_only = pytest.mark.skipif(sys.platform == "win32", reason="POSIX behaviour")


def test_memory_and_the_cpu_are_known_or_honestly_unknown():
    total, free = system.total_memory(), system.available_memory()
    assert total is None or total > 0
    assert free is None or total is None or 0 < free <= total
    assert isinstance(system.cpu_model(), str) and system.cpu_model()
    assert isinstance(system.cpu_flags(), frozenset)


@posix_only
def test_linux_memory_comes_from_proc_meminfo(monkeypatch):
    fields = {"MemTotal:": "16384000 kB", "MemAvailable:": "8192000 kB"}
    monkeypatch.setattr(system, "_proc", lambda field, path="/proc/meminfo": fields.get(field))
    assert system.total_memory() == 16384000 * 1024
    assert system.available_memory() == 8192000 * 1024
    monkeypatch.setattr(system, "_proc", lambda field, path="/proc/meminfo": "garbage")
    assert system.available_memory() is None  # a value that is not a number: unknown, not an error


@posix_only
def test_on_posix_the_stop_signals_are_ctrl_c_and_sigterm_and_a_port_can_be_reused_at_once():
    assert system.stop_signals() == (signal.SIGINT, signal.SIGTERM)
    with socket.socket() as s:
        system.claim_port(s)
        assert s.getsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR)


@windows_only
def test_windows_answers_from_its_apis():
    assert system.total_memory() > 2**28 and 0 < system.available_memory() <= system.total_memory()
    assert system.cpu_model().strip()
    assert signal.SIGBREAK in system.stop_signals()
    assert system.videos_folder().is_absolute()
    assert isinstance(system.is_admin(), bool)


@windows_only
def test_on_windows_a_claimed_port_cannot_be_shared():
    with socket.socket() as first:
        system.claim_port(first)
        first.bind(("127.0.0.1", 0))
        first.listen()
        port = first.getsockname()[1]
        with socket.socket() as second:
            second.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)  # what would take it over
            with pytest.raises(OSError):
                second.bind(("127.0.0.1", port))


def test_the_known_folders_fall_back_to_the_home_folder_elsewhere(monkeypatch, tmp_path):
    monkeypatch.setattr(system, "known_folder", lambda folder_id: None)
    monkeypatch.setattr(system.Path, "home", classmethod(lambda cls: tmp_path))
    assert system.videos_folder() == tmp_path / "Videos"
    if sys.platform != "win32":
        monkeypatch.undo()
        assert system.known_folder(system.FOLDERID_VIDEOS) is None


def test_the_bundle_describes_itself_next_to_its_python(tmp_path):
    python = tmp_path / "Sportstrack" / "python"
    python.mkdir(parents=True)
    assert system.bundle_info(python) is None and system.bundle_path("models", python) is None
    (python / system.BUNDLE_MARKER).write_text(
        json.dumps({"kind": "windows-msi", "models": "..\\models"})
    )
    info = system.bundle_info(python)
    assert info["kind"] == "windows-msi" and info["_root"] == str(python)
    models = system.bundle_path("models", python)
    assert models == (tmp_path / "Sportstrack" / "models").resolve() or str(models).endswith(
        "models"
    )
    assert system.bundle_path("missing", python) is None
    (python / system.BUNDLE_MARKER).write_text("{not json")
    assert system.bundle_info(python) is None
    (python / system.BUNDLE_MARKER).write_text("[1, 2]")
    assert system.bundle_info(python) is None


def test_a_program_without_a_console_writes_to_a_log_instead(monkeypatch, tmp_path):
    log = tmp_path / "logs" / "sportstrack.log"
    assert (
        system.redirect_windowless_output(log) is None and not log.exists()
    )  # (pytest gives a console)
    monkeypatch.setattr(sys, "stdout", None)
    monkeypatch.setattr(sys, "stderr", None)
    assert system.redirect_windowless_output(log) == log
    print("hello from pythonw")
    sys.stderr.write("an error, kept\n")
    sys.stdout.flush()
    assert log.read_text(encoding="utf-8") == "hello from pythonw\nan error, kept\n"
    # a log that has grown too big is started afresh, the old one kept beside it
    sys.stdout.close()  # (the program that wrote it has ended: Windows renames no open file)
    monkeypatch.setattr(system, "LOG_LIMIT", 10)
    monkeypatch.setattr(sys, "stdout", None)
    monkeypatch.setattr(sys, "stderr", None)
    system.redirect_windowless_output(log)
    print("new")
    sys.stdout.flush()
    assert log.read_text(encoding="utf-8") == "new\n"
    assert (tmp_path / "logs" / "sportstrack.log.1").read_text(encoding="utf-8").startswith("hello")
    # one that another running Sportstrack holds open (Windows cannot rename it) is appended to instead
    sys.stdout.close()
    log.write_text("x" * 20, encoding="utf-8")

    def in_use(self, target):
        raise PermissionError(13, "in use by another process")

    monkeypatch.setattr(system.Path, "replace", in_use)
    monkeypatch.setattr(sys, "stdout", None)
    monkeypatch.setattr(sys, "stderr", None)
    assert system.redirect_windowless_output(log) == log
    print("still logged")
    sys.stdout.flush()
    assert log.read_text(encoding="utf-8") == "x" * 20 + "still logged\n"
    sys.stdout.close()


def test_a_message_box_is_only_shown_on_windows():
    if sys.platform != "win32":
        system.show_error("Sportstrack", "nothing to see")  # no window, no error
