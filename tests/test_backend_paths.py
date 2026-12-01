"""Where things live and the settings read from the environment - and that what the project's old name
(ReplayMaster, before 0.12) left behind keeps working: its variables and folders are still read, the new ones win."""

import pytest

from sportstrack.backend import paths
from sportstrack.backend.paths import BackendSettings


@pytest.fixture
def xdg(tmp_path):
    """An environment whose XDG folders are in ``tmp_path`` (nothing of this machine's home is looked at)."""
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
