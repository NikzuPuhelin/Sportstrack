"""Where things live and the settings read from the environment - and that what the project's old name
(ReplayMaster, before 0.12) left behind keeps working: its variables and folders are still read, the new ones win."""

import json

import pytest

from sportstrack.backend import paths
from sportstrack.backend.paths import BackendSettings


@pytest.fixture
def xdg(tmp_path, monkeypatch):
    """An environment whose XDG folders are in ``tmp_path`` (nothing of this machine's home is looked at), as
    Linux and macOS use them - on Windows too, where the program's own folders are under AppData instead."""
    monkeypatch.setattr(paths, "WINDOWS", False)
    return {
        "XDG_CONFIG_HOME": str(tmp_path / "config"),
        "XDG_DATA_HOME": str(tmp_path / "share"),
        "XDG_CACHE_HOME": str(tmp_path / "cache"),
    }


def test_the_standard_folders_have_the_new_name(tmp_path, xdg):
    assert paths.config_dir(xdg) == tmp_path / "config/sportstrack"
    assert paths.data_dir(xdg) == tmp_path / "share/sportstrack"
    assert paths.cache_dir(xdg) == tmp_path / "cache/sportstrack"
    assert paths.models_dir(xdg) == tmp_path / "share/sportstrack/models"
    assert paths.token_file(xdg) == tmp_path / "config/sportstrack/token"
    assert paths.legacy_folders(xdg) == [] and paths.legacy_variables(xdg) == []


def test_the_new_variables_win_and_the_old_ones_still_work():
    settings = BackendSettings.from_env(
        {"REPLAYMASTER_PORT": "9000", "REPLAYMASTER_AUTOSTART": "1"}
    )
    assert settings.port == 9000 and settings.autostart is True
    both = {"REPLAYMASTER_PORT": "9000", "SPORTSTRACK_PORT": "9100", "REPLAYMASTER_HOST": "0.0.0.0"}
    settings = BackendSettings.from_env(both)
    assert settings.port == 9100 and settings.host == "0.0.0.0"
    assert paths.env("PORT", both) == "9100" and paths.env("HOST", both) == "0.0.0.0"
    assert paths.legacy_variables(both) == ["REPLAYMASTER_HOST", "REPLAYMASTER_PORT"]
    # an empty variable is no value, whichever name it has
    assert paths.env("PORT", {"SPORTSTRACK_PORT": "", "REPLAYMASTER_PORT": "9000"}) == "9000"


def test_a_bad_value_is_reported_under_the_name_it_was_given():
    with pytest.raises(ValueError, match=r"^REPLAYMASTER_PORT: expected a number, got 'abc'"):
        BackendSettings.from_env({"REPLAYMASTER_PORT": "abc"})
    with pytest.raises(ValueError, match=r"^SPORTSTRACK_LOG_LEVEL: expected debug"):
        BackendSettings.from_env({"SPORTSTRACK_LOG_LEVEL": "loud"})
    with pytest.raises(ValueError, match=r"^REPLAYMASTER_AUTOSTART: expected on / off"):
        BackendSettings.from_env({"REPLAYMASTER_AUTOSTART": "maybe"})


def test_the_old_folders_are_used_until_there_are_new_ones(tmp_path, xdg):
    old_config = tmp_path / "config/replaymaster"
    old_cache = tmp_path / "cache/replaymaster"
    old_config.mkdir(parents=True)
    old_cache.mkdir(parents=True)
    (old_config / "token").write_text("secret")
    assert paths.config_dir(xdg) == old_config and paths.token_file(xdg) == old_config / "token"
    assert paths.cache_dir(xdg) == old_cache
    assert paths.legacy_folders(xdg) == [
        (old_config, tmp_path / "config/sportstrack"),
        (old_cache, tmp_path / "cache/sportstrack"),
    ]
    # once there is a new folder, it is the one
    (tmp_path / "config/sportstrack").mkdir()
    assert paths.config_dir(xdg) == tmp_path / "config/sportstrack"
    # a folder a variable names is that folder, whatever else is there
    given = {**xdg, "SPORTSTRACK_CACHE_DIR": str(tmp_path / "elsewhere")}
    assert paths.cache_dir(given) == tmp_path / "elsewhere"
    assert [old for old, _ in paths.legacy_folders(given)] == [old_config]


def test_models_left_in_the_old_data_folder_are_found_by_a_new_user_install(tmp_path, xdg):
    # the installer's new Python environment is in the new data folder, the models are still in the old one
    (tmp_path / "share/sportstrack/venv").mkdir(parents=True)
    (tmp_path / "share/replaymaster/models").mkdir(parents=True)
    assert paths.data_dir(xdg) == tmp_path / "share/sportstrack"
    assert paths.models_dir(xdg) == tmp_path / "share/replaymaster/models"
    # once they are moved (or downloaded again), the new place is used
    (tmp_path / "share/sportstrack/models").mkdir()
    assert paths.models_dir(xdg) == tmp_path / "share/sportstrack/models"
    # a data folder named by a variable holds its own models
    named = {**xdg, "REPLAYMASTER_DATA_DIR": str(tmp_path / "srv")}
    assert paths.models_dir(named) == tmp_path / "srv/models"


# ------------------------------------------------------------------------------- Windows and its installation


def test_on_windows_the_folders_are_under_appdata_and_localappdata(monkeypatch, tmp_path):
    monkeypatch.setattr(paths, "WINDOWS", True)
    env = {"APPDATA": str(tmp_path / "Roaming"), "LOCALAPPDATA": str(tmp_path / "Local")}
    assert paths.config_dir(env) == tmp_path / "Roaming" / "Sportstrack"
    assert paths.data_dir(env) == tmp_path / "Local" / "Sportstrack"
    assert paths.cache_dir(env) == tmp_path / "Local" / "Sportstrack" / "Cache"
    assert paths.models_dir(env) == tmp_path / "Local" / "Sportstrack" / "models"
    assert paths.token_file(env) == tmp_path / "Roaming" / "Sportstrack" / "token"
    # XDG variables (a Git Bash, MSYS2) do not move a Windows program's folders; ours still do
    env |= {"XDG_CONFIG_HOME": str(tmp_path / "xdg"), "SPORTSTRACK_CACHE_DIR": str(tmp_path / "c")}
    assert paths.config_dir(env) == tmp_path / "Roaming" / "Sportstrack"
    assert paths.cache_dir(env) == tmp_path / "c"
    # without the variables: the profile's own AppData folders
    monkeypatch.setattr(paths.Path, "home", classmethod(lambda cls: tmp_path / "me"))
    assert paths.config_dir({}) == tmp_path / "me" / "AppData" / "Roaming" / "Sportstrack"
    assert paths.data_dir({}) == tmp_path / "me" / "AppData" / "Local" / "Sportstrack"


def bundle(tmp_path, monkeypatch):
    """A Windows installation in ``tmp_path``: its python folder (with the marker) and its model files."""
    root = tmp_path / "Program Files" / "Sportstrack"
    (root / "python").mkdir(parents=True)
    (root / "models").mkdir()
    (root / "python" / "sportstrack-bundle.json").write_text(
        json.dumps({"kind": "windows-msi", "version": "1.0", "models": "../models"})
    )
    monkeypatch.setattr(paths.system.sys, "prefix", str(root / "python"))
    return root


def test_the_installations_model_files_are_found_after_your_own(monkeypatch, tmp_path, xdg):
    from sportstrack.backend import weights

    root = bundle(tmp_path, monkeypatch)
    (root / "models" / "yolov8s.pt").write_bytes(b"shipped")
    mine = paths.models_dir(xdg)
    assert paths.models_search_path(xdg) == [mine, (root / "models").resolve()]
    monkeypatch.setenv("XDG_DATA_HOME", xdg["XDG_DATA_HOME"])
    assert weights.find("yolov8s.pt") == (root / "models" / "yolov8s.pt").resolve()
    # one you downloaded (or put there) wins over the one that came with the program
    mine.mkdir(parents=True)
    (mine / "yolov8s.pt").write_bytes(b"mine")
    assert weights.find("yolov8s.pt") == mine / "yolov8s.pt"
    # a path is a path, with either slash
    assert weights.find("models/yolov8s.pt") is None and weights.find("./yolov8s.pt") is None


def test_the_installation_keeps_its_sessions_in_the_videos_folder(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    assert paths.default_sessions_dir() == tmp_path / "out" / "live"  # pip / a checkout: as always
    bundle(tmp_path, monkeypatch)
    monkeypatch.setattr(paths.system, "videos_folder", lambda: tmp_path / "Videos")
    assert paths.default_sessions_dir() == tmp_path / "Videos" / "Sportstrack"
