"""The Direct3D 9 crash guard: a launch after a session died with Direct3D 9 running starts on
OpenGL; a clean exit, another live session, or the OpenGL choice leaves the renderer alone."""

import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path

import pytest
from PySide6.QtCore import QSettings

from tededit.ui import renderer_crash_guard

# Holds the lock, then ends the process without running any cleanup, as a native crash does.
DIE_HOLDING_LOCK: str = ("import os; from tededit.ui import renderer_crash_guard as guard; "
                         "guard.hold_direct3d9_lock(); os._exit(0)")
SUBPROCESS_TIMEOUT_SECONDS = 60


@pytest.fixture
def settings(tmp_path: Path) -> QSettings:
    settings = QSettings(str(tmp_path / "tededit.ini"), QSettings.Format.IniFormat)
    settings.setValue(renderer_crash_guard.RENDERER_KEY, renderer_crash_guard.DIRECT3D9)
    return settings


@pytest.fixture(autouse=True)
def released_lock() -> Iterator[None]:
    yield
    renderer_crash_guard.release_direct3d9_lock()


def _die_holding_lock() -> None:
    subprocess.run([sys.executable, "-c", DIE_HOLDING_LOCK], check=True, timeout=SUBPROCESS_TIMEOUT_SECONDS,
                   cwd=Path(renderer_crash_guard.__file__).parents[2])


def test_a_session_that_died_running_direct3d9_switches_the_next_launch_to_opengl(settings: QSettings) -> None:
    _die_holding_lock()

    notice: str = renderer_crash_guard.fall_back_if_direct3d9_crashed(settings)

    assert notice == renderer_crash_guard.FALLBACK_NOTICE
    assert settings.value(renderer_crash_guard.RENDERER_KEY) == renderer_crash_guard.OPENGL
    # The launch after that one finds nothing left to recover from.
    assert renderer_crash_guard.fall_back_if_direct3d9_crashed(settings) == ""


def test_a_clean_exit_keeps_direct3d9(settings: QSettings) -> None:
    renderer_crash_guard.hold_direct3d9_lock()
    renderer_crash_guard.release_direct3d9_lock()

    assert renderer_crash_guard.fall_back_if_direct3d9_crashed(settings) == ""
    assert settings.value(renderer_crash_guard.RENDERER_KEY) == renderer_crash_guard.DIRECT3D9


def test_another_running_session_is_not_mistaken_for_a_crash(settings: QSettings) -> None:
    renderer_crash_guard.hold_direct3d9_lock()

    assert renderer_crash_guard.fall_back_if_direct3d9_crashed(settings) == ""
    assert settings.value(renderer_crash_guard.RENDERER_KEY) == renderer_crash_guard.DIRECT3D9


def test_an_opengl_choice_is_left_alone(settings: QSettings) -> None:
    _die_holding_lock()
    settings.setValue(renderer_crash_guard.RENDERER_KEY, renderer_crash_guard.OPENGL)

    assert renderer_crash_guard.fall_back_if_direct3d9_crashed(settings) == ""
