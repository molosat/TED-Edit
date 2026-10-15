import dataclasses

import pytest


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
    monkeypatch.setenv("TEDEDIT_AUTOSAVE_DIR", str(root / "autosave"))
    try:
        from PySide6.QtCore import QSettings
        from tededit.ui import main_window
    except ImportError:
        return
    path = str(root / "tededit.ini")
    monkeypatch.setattr(main_window, "QSettings",
                        lambda *args: QSettings(path, QSettings.Format.IniFormat))
