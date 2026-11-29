"""Model weights: a checked list, verified downloads (from the release, a mirror or a folder), lookup."""

import hashlib
import http.server
import threading
from pathlib import Path

import pytest

from sportstrack.backend import paths, weights
from sportstrack.backend.weights import Weights, WeightsError

DATA = b"not really a model" * 1000


def entry(name="tiny.pt", data=DATA, role="pose"):
    return Weights(name, hashlib.sha256(data).hexdigest(), len(data), role, "test file")


@pytest.fixture
def manifest(monkeypatch):
    m = {"tiny.pt": entry(), "other.pt": entry("other.pt", b"other" * 500, "objects")}
    monkeypatch.setattr(weights, "MANIFEST", m)
    return m


@pytest.fixture
def folder(tmp_path):
    """A folder to fetch from (an offline mirror)."""
    src = tmp_path / "mirror"
    src.mkdir()
    (src / "tiny.pt").write_bytes(DATA)
    (src / "other.pt").write_bytes(b"other" * 500)
    return src


@pytest.fixture
def models(tmp_path, monkeypatch):
    d = tmp_path / "models"
    monkeypatch.setenv("REPLAYMASTER_MODELS_DIR", str(d))
    monkeypatch.delenv("REPLAYMASTER_MODELS_URL", raising=False)
    return d


@pytest.fixture
def mirror(folder):
    """The same folder served over http (a mirror inside the network)."""

    class Handler(http.server.SimpleHTTPRequestHandler):
        def __init__(self, *a, **kw):
            super().__init__(*a, directory=str(folder), **kw)

        def log_message(self, *a):
            pass

    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}/"
    httpd.shutdown()


# ------------------------------------------------------------------------------- the list


def test_the_list_holds_the_models_the_tracking_was_built_on():
    names = set(weights.MANIFEST)
    assert set(weights.DEFAULTS) <= names
    assert {w.role for w in weights.MANIFEST.values()} == {"pose", "objects"}
    for w in weights.MANIFEST.values():
        assert len(w.sha256) == 64 and int(w.sha256, 16) >= 0 and w.size > 1_000_000
    pose, objects = weights.DEFAULTS
    assert weights.MANIFEST[pose].role == "pose" and weights.MANIFEST[objects].role == "objects"


# ------------------------------------------------------------------------------- fetching


def test_a_file_is_fetched_from_a_folder_checked_and_put_in_the_models_folder(
    manifest, models, folder
):
    seen = []
    path = weights.fetch(
        "tiny.pt", source=str(folder), progress=lambda done, total: seen.append((done, total))
    )
    assert path == models / "tiny.pt" and path.read_bytes() == DATA
    assert seen[-1] == (len(DATA), len(DATA))
    assert not list(models.glob(".*.part"))  # nothing left over
    assert (path.stat().st_mode & 0o777) == 0o644


def test_a_file_is_fetched_from_a_mirror_over_http(manifest, models, mirror, monkeypatch):
    monkeypatch.setenv(
        "REPLAYMASTER_MODELS_URL", mirror
    )  # how a company points it at its own server
    assert weights.fetch("tiny.pt").read_bytes() == DATA


def test_a_file_that_is_already_there_and_right_is_not_fetched_again(manifest, models, folder):
    weights.fetch("tiny.pt", source=str(folder))
    (folder / "tiny.pt").unlink()  # the source is gone: nothing needs it
    assert weights.fetch("tiny.pt", source=str(folder)).read_bytes() == DATA


def test_a_file_that_was_changed_is_never_accepted(manifest, models, folder):
    (folder / "tiny.pt").write_bytes(b"x" * len(DATA))  # same size, other bytes
    with pytest.raises(WeightsError, match="does not match its checksum"):
        weights.fetch("tiny.pt", source=str(folder))
    assert not (models / "tiny.pt").exists() and not list(models.glob(".*.part"))


def test_a_download_that_stops_early_is_refused(manifest, models, folder):
    (folder / "tiny.pt").write_bytes(DATA[:100])
    with pytest.raises(WeightsError, match="incomplete"):
        weights.fetch("tiny.pt", source=str(folder))
    assert not (models / "tiny.pt").exists()


def test_a_damaged_file_in_the_models_folder_is_replaced(manifest, models, folder):
    models.mkdir()
    (models / "tiny.pt").write_bytes(b"broken")
    assert weights.fetch("tiny.pt", source=str(folder)).read_bytes() == DATA


def test_a_name_that_is_not_on_the_list_is_not_downloaded(manifest, models):
    with pytest.raises(WeightsError, match="not one of the models"):
        weights.fetch("../../etc/passwd")
    with pytest.raises(WeightsError, match="not one of the models"):
        weights.fetch("mystery.pt")


def test_a_missing_source_and_an_unreachable_mirror_are_clear_errors(manifest, models, tmp_path):
    with pytest.raises(WeightsError, match="not in"):
        weights.fetch("tiny.pt", source=str(tmp_path / "empty"))
    with pytest.raises(WeightsError, match="could not download"):
        weights.fetch("tiny.pt", source="http://127.0.0.1:9/", timeout=2)


def test_there_must_be_room_for_the_file(manifest, models, folder, monkeypatch):
    import shutil

    monkeypatch.setattr(shutil, "disk_usage", lambda p: shutil._ntuple_diskusage(100, 99, 1))
    with pytest.raises(WeightsError, match="not enough room"):
        weights.fetch("tiny.pt", source=str(folder))


# ------------------------------------------------------------------------------- lookup


def test_a_path_that_exists_is_used_as_it_is(manifest, models, tmp_path):
    mine = tmp_path / "custom.pt"
    mine.write_bytes(b"x")
    assert weights.resolve_weights(str(mine)) == str(mine)


def test_a_bare_name_is_found_in_the_models_folder(manifest, models):
    models.mkdir()
    (models / "tiny.pt").write_bytes(DATA)
    assert weights.resolve_weights("tiny.pt") == str(models / "tiny.pt")
    assert weights.find("tiny.pt") == models / "tiny.pt"
    assert weights.find("nope.pt") is None and weights.find("sub/nope.pt") is None


def test_a_missing_listed_model_is_fetched_on_first_use(manifest, models, folder, monkeypatch):
    monkeypatch.setenv("REPLAYMASTER_MODELS_URL", str(folder))
    assert weights.resolve_weights("tiny.pt") == str(models / "tiny.pt")
    assert (models / "tiny.pt").read_bytes() == DATA


def test_without_a_connection_the_name_comes_back_for_the_loader_to_report(
    manifest, models, monkeypatch, caplog
):
    monkeypatch.setenv("REPLAYMASTER_MODELS_URL", "http://127.0.0.1:9/")
    monkeypatch.setattr(
        weights, "fetch", lambda *a, **k: (_ for _ in ()).throw(WeightsError("offline"))
    )
    assert weights.resolve_weights("tiny.pt") == "tiny.pt"
    assert "offline" in caplog.text
    assert weights.resolve_weights("tiny.pt", fetch_missing=False) == "tiny.pt"
    assert (
        weights.resolve_weights("elsewhere/x.pt") == "elsewhere/x.pt"
    )  # a path: not ours to guess


def test_status_says_what_is_there_and_whether_it_is_right(manifest, models):
    models.mkdir()
    (models / "tiny.pt").write_bytes(DATA)
    (models / "other.pt").write_bytes(b"short")
    by = {s.name: s for s in weights.status()}
    assert by["tiny.pt"].ok is True and by["tiny.pt"].present
    assert by["other.pt"].ok is False and by["other.pt"].problem == "wrong size"
    (models / "other.pt").write_bytes(b"x" * len(b"other" * 500))
    assert {s.name: s.problem for s in weights.status()}["other.pt"] == "checksum differs"
    (models / "tiny.pt").unlink()
    assert {s.name: (s.present, s.ok) for s in weights.status(["tiny.pt"])} == {
        "tiny.pt": (False, None)
    }
    unknown = weights.status(["custom.pt"])[0]
    assert not unknown.present and unknown.role == "?"


def test_the_detectors_look_in_the_models_folder(models, monkeypatch):
    """The loaders get the resolved path (here a fake ultralytics records what it is given)."""
    import sys
    import types

    models.mkdir()
    real = models / "yolov8m-pose.pt"
    real.write_bytes(b"x")
    seen = []
    fake = types.ModuleType("ultralytics")
    fake.YOLO = lambda w: (
        seen.append(w) or types.SimpleNamespace(predictor=None, names={0: "person"})
    )
    monkeypatch.setitem(sys.modules, "ultralytics", fake)
    from sportstrack.config import PoseConfig
    from sportstrack.detection.pose import YoloPoseTracker

    YoloPoseTracker(PoseConfig(device="cpu"), "cam")
    assert seen == [str(real)]


def test_paths_follow_the_environment(tmp_path, monkeypatch):
    env = {
        "REPLAYMASTER_CONFIG_DIR": str(tmp_path / "c"),
        "REPLAYMASTER_DATA_DIR": str(tmp_path / "d"),
        "REPLAYMASTER_CACHE_DIR": str(tmp_path / "k"),
    }
    assert paths.config_dir(env) == tmp_path / "c" and paths.cache_dir(env) == tmp_path / "k"
    assert paths.models_dir(env) == tmp_path / "d" / "models"
    assert (
        paths.models_dir({**env, "REPLAYMASTER_MODELS_DIR": str(tmp_path / "m")}) == tmp_path / "m"
    )
    assert paths.token_file(env) == tmp_path / "c" / "token"
    xdg = {"XDG_CONFIG_HOME": str(tmp_path / "x"), "XDG_DATA_HOME": str(tmp_path / "y")}
    assert paths.config_dir(xdg) == tmp_path / "x" / "replaymaster"
    assert paths.data_dir(xdg) == tmp_path / "y" / "replaymaster"
    # the GUI keeps its settings where the backend says
    monkeypatch.setenv("REPLAYMASTER_CONFIG_DIR", str(tmp_path / "gui"))
    from sportstrack.gui.prefs import PrefsStore, config_dir

    assert config_dir() == tmp_path / "gui" and PrefsStore().path == Path(
        tmp_path / "gui" / "gui.json"
    )


@pytest.mark.parametrize(
    ("env", "message"),
    [
        ({"REPLAYMASTER_PORT": "eighty"}, "REPLAYMASTER_PORT"),
        ({"REPLAYMASTER_PORT": "70000"}, "not a port"),
        ({"REPLAYMASTER_LOG_LEVEL": "loud"}, "REPLAYMASTER_LOG_LEVEL"),
        ({"REPLAYMASTER_AUTOSTART": "maybe"}, "REPLAYMASTER_AUTOSTART"),
    ],
)
def test_a_malformed_setting_names_the_variable(env, message):
    with pytest.raises(ValueError, match=message):
        paths.BackendSettings.from_env(env)


def test_settings_come_from_the_environment():
    s = paths.BackendSettings.from_env(
        {
            "REPLAYMASTER_HOST": "0.0.0.0",
            "REPLAYMASTER_PORT": "9001",
            "REPLAYMASTER_TOKEN": "secret",
            "REPLAYMASTER_SESSIONS_DIR": "/data/s",
            "REPLAYMASTER_ALLOW_HOSTS": "a.lan, b.lan,,",
            "REPLAYMASTER_LOG_LEVEL": "DEBUG",
            "REPLAYMASTER_AUTOSTART": "yes",
            "REPLAYMASTER_AUTOSTART_RECORD": "off",
            "REPLAYMASTER_REQUIRE_MODELS": "0",
        }
    )
    assert (s.host, s.port, s.token, s.log_level) == ("0.0.0.0", 9001, "secret", "debug")
    assert s.sessions_dir == Path("/data/s") and s.allow_hosts == ("a.lan", "b.lan")
    assert s.autostart and not s.autostart_record and not s.require_models
    d = paths.BackendSettings.from_env({})
    assert (d.host, d.port, d.token, d.autostart, d.require_models) == (
        "127.0.0.1",
        8765,
        None,
        False,
        True,
    )
