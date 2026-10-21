import dataclasses
import os
import sys

import pytest

# Read before isolated_session_state replaces it: the golden references live
# in the real profile, and the comparison only reads them.
_PROFILE = os.environ.get("LOCALAPPDATA")


@pytest.fixture
def space_object_fields(monkeypatch):
    """Simulate a kernel whose object.position/rotation apply to space maps.

    The shipped kernel labels both fields land-only until the space evidence
    wave widens them; tests of the space move/rotate path opt in explicitly.
    """
    from tededit import kernel
    registry = kernel.import_kernel_module("ted_fields").REGISTRY
    for name in ("object.position", "object.rotation"):
        monkeypatch.setitem(registry, name, dataclasses.replace(registry[name], applicability="both"))


@pytest.fixture(autouse=True)
def isolated_session_state(monkeypatch, tmp_path_factory):
    """Keep autosave copies and window settings out of the user's profile.

    Tests that need their own QSettings still patch main_window.QSettings
    themselves; that patch replaces this default.
    """
    root = tmp_path_factory.mktemp("session")
    if _PROFILE and not os.environ.get("TEDEDIT_GOLDEN_DIR"):
        monkeypatch.setenv("TEDEDIT_GOLDEN_DIR", os.path.join(_PROFILE, "TED-Edit", "golden"))
    monkeypatch.setenv("LOCALAPPDATA", str(root / "user"))
    monkeypatch.setenv("TEDEDIT_AUTOSAVE_DIR", str(root / "autosave"))
    try:
        from PySide6.QtCore import QSettings
        from tededit.ui import main_window
    except ImportError:
        return
    path = str(root / "tededit.ini")
    monkeypatch.setattr(main_window, "QSettings",
                        lambda *args: QSettings(path, QSettings.Format.IniFormat))


def pytest_configure(config):
    config.addinivalue_line(
        "markers",
        "native_windows: needs Qt's windows platform with real D3D9/OpenGL presentation; "
        "run without QT_QPA_PLATFORM and collect only the native test files")


def _offscreen_platform():
    platform = os.environ.get("QT_QPA_PLATFORM", "").lower().split(":", 1)[0]
    return platform in ("offscreen", "minimal")


def pytest_collection_modifyitems(config, items):
    # Checked after collection: importing any tests/test_ui_*.py module sets
    # QT_QPA_PLATFORM=offscreen, so a mixed collection always skips these.
    if sys.platform == "win32" and not _offscreen_platform():
        return
    # Frozen objects are invisible to gc.get_objects(), which the offscreen
    # leak counts read; native runs keep the editor's settled-heap freeze.
    from tededit import collector
    collector.freezing = False
    skip = pytest.mark.skip(reason="native Windows test: run on Windows without QT_QPA_PLATFORM, "
                                   "collecting only tests/test_native_*.py")
    for item in items:
        if "native_windows" in item.keywords:
            item.add_marker(skip)
