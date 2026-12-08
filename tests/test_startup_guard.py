"""The startup guard: a launch after one that died before it finished starting resets the
settings (keeping the game and mod folders, with a backup) and clears the caches."""

import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path

import pytest
from PySide6.QtCore import QSettings

from tededit.ui import startup_guard

# Holds the lock, then ends the process without running any cleanup, as a native crash does.
DIE_WHILE_STARTING: str = ("import os; from tededit.ui import startup_guard as guard; "
                           "guard.hold_startup_lock(); os._exit(0)")
SUBPROCESS_TIMEOUT_SECONDS = 60
GAME_FOLDER = "C:/Games/EaW"
SAVED_RENDERER = "Direct3D9"
SAVED_CAMERA_MODE = "orbit"


@pytest.fixture
def settings(tmp_path: Path) -> QSettings:
    settings = QSettings(str(tmp_path / "tededit.ini"), QSettings.Format.IniFormat)
    settings.setValue("gameFolder", GAME_FOLDER)
    settings.setValue("terrainRenderer", SAVED_RENDERER)
    settings.setValue("view/camera_mode", SAVED_CAMERA_MODE)
    return settings


@pytest.fixture(autouse=True)
def released_lock() -> Iterator[None]:
    yield
    startup_guard.release_startup_lock()


def _die_while_starting() -> None:
    subprocess.run([sys.executable, "-c", DIE_WHILE_STARTING], check=True, timeout=SUBPROCESS_TIMEOUT_SECONDS,
                   cwd=Path(startup_guard.__file__).parents[2])


def test_a_failed_start_resets_settings_but_keeps_the_game_folder(settings: QSettings) -> None:
    _die_while_starting()

    notice: str = startup_guard.reset_after_failed_start(settings)

    assert notice.startswith(startup_guard.RESET_NOTICE)
    assert settings.value("gameFolder") == GAME_FOLDER
    assert settings.value("terrainRenderer") is None
    assert settings.value("view/camera_mode") is None
    # The launch after that one finds nothing left to recover from.
    assert startup_guard.reset_after_failed_start(settings) == ""


def test_the_old_settings_are_kept_in_a_backup(settings: QSettings) -> None:
    _die_while_starting()

    startup_guard.reset_after_failed_start(settings)

    backups: list[Path] = sorted(startup_guard.app_data_directory().glob("settings-backup-*.ini"))
    assert len(backups) == 1
    backup = QSettings(str(backups[0]), QSettings.Format.IniFormat)
    assert backup.value("terrainRenderer") == SAVED_RENDERER
    assert backup.value("view/camera_mode") == SAVED_CAMERA_MODE


def test_a_failed_start_clears_the_caches_but_not_the_autosaves(settings: QSettings) -> None:
    for folder in (*startup_guard.CACHE_FOLDERS, "autosave"):
        (startup_guard.app_data_directory() / folder).mkdir(parents=True)
        (startup_guard.app_data_directory() / folder / "entry").write_text("x", encoding="utf-8")
    _die_while_starting()

    startup_guard.reset_after_failed_start(settings)

    for folder in startup_guard.CACHE_FOLDERS:
        assert not (startup_guard.app_data_directory() / folder).exists()
    assert (startup_guard.app_data_directory() / "autosave" / "entry").exists()


def test_a_finished_start_changes_nothing(settings: QSettings) -> None:
    startup_guard.hold_startup_lock()
    startup_guard.release_startup_lock()

    assert startup_guard.reset_after_failed_start(settings) == ""
    assert settings.value("terrainRenderer") == SAVED_RENDERER


def test_another_session_still_starting_is_not_mistaken_for_a_failure(settings: QSettings) -> None:
    startup_guard.hold_startup_lock()

    assert startup_guard.reset_after_failed_start(settings) == ""
    assert settings.value("terrainRenderer") == SAVED_RENDERER
