"""Legacy Classic M1: 3D View first at startup, workspace ids instead of tab
indexes, and the Legacy title (the recorded test results, LC-D7, LC-D9, LC-D13, LC-K7)."""

import os
import re
from pathlib import Path

os.environ["QT_QPA_PLATFORM"] = "offscreen"

import pytest

pytest.importorskip("PySide6")

from PySide6.QtWidgets import QApplication

from tededit.ui import main_window
from tededit.ui.view_host import WORKSPACE_2D, WORKSPACE_3D, index_of
from test_ui_interface_switch import switch
from test_ui_recovery import edited, no_gpu, settle
from test_ui_shells import FakeTerrainView, app, fake_3d, make_window, make_map, map_window  # noqa: F401
from test_ui_tactical import land_map, open_window

SOURCE = Path(__file__).resolve().parents[1] / "tededit"
# A literal index given to, or compared with, the view host's workspace API or
# its tab widget. Other tab widgets (the Settings dock's, the Tools dock's) are
# out of scope: main_window's self.tabs is the only self.tabs that is the view host's.
LITERAL_INDEX = re.compile(r"current_workspace\(\)\s*[!=]=\s*\d|show_workspace\(\s*\d|workspace=\d"
                           r"|(?:window|view_host)\.tabs\.(?:widget|setCurrentIndex)\(\s*\d")
WINDOW_TABS_INDEX = re.compile(r"self\.tabs\.(?:widget|setCurrentIndex)\(\s*\d")


def at(window):
    """The selected workspace and its tab index."""
    return window.view_host.current_workspace(), window.tabs.currentIndex()


def test_legacy_opens_on_3d_first_tab(make_window, app):
    window = make_window()
    assert [window.tabs.tabText(i) for i in range(window.tabs.count())] == ["3D View", "2D Map"]
    assert at(window) == (WORKSPACE_2D, 1)               # built on the 2D Map; the 3D view is lazy
    window.settings.setValue("interface", "legacy")
    assert window.apply_saved_interface()
    app.processEvents()
    assert window.shell.name == "legacy" and at(window) == (WORKSPACE_3D, 0)
    assert isinstance(window.terrain_view, FakeTerrainView) and not window.renderer_failure


def test_modern_start_remembers_3d_for_legacy(make_window, app):
    window = make_window()
    window.settings.setValue("interface", "modern")
    window.apply_saved_interface()
    settle(window, app)
    assert window.shell.name == "modern"
    assert switch(window, app, "legacy") == (True, "")
    assert at(window) == (WORKSPACE_3D, 0)


def start_as_main_does(saved_interface: str) -> main_window.MainWindow:
    """tededit/__main__.py's order: build (in Legacy), show, then enter the
    saved interface, with no event-loop turn in between."""
    window = main_window.MainWindow()
    window.settings.setValue("interface", saved_interface)
    window.resize(1280, 800)
    window.show()
    window.apply_saved_interface()
    return window


def close_started_window(window: main_window.MainWindow, app: QApplication) -> None:
    window.idle_verifier.detach()
    window._detach_document()
    window.autosave.close()
    window.deleteLater()
    app.processEvents()


@pytest.mark.usefixtures("make_window")   # its patches and isolated settings; the test builds its own window
def test_a_modern_start_builds_no_legacy_tool_page(app: QApplication) -> None:
    """The Legacy shell built at startup only to hand over to Modern never
    builds its tool pane's page (a third of a second nobody sees)."""
    window = start_as_main_does("modern")
    try:
        settle(window, app)
        assert window.shell.name == "modern"
        assert window.interface_switcher.parked["legacy"].tool_pane.pages == {}
    finally:
        close_started_window(window, app)


@pytest.mark.usefixtures("make_window")
def test_a_legacy_start_builds_its_tool_page_once_shown(app: QApplication) -> None:
    window = start_as_main_does("legacy")
    try:
        settle(window, app)
        pane = window.shell.tool_pane
        assert window.shell.name == "legacy"
        assert pane.current_page_id in pane.pages
    finally:
        close_started_window(window, app)


def test_no_renderer_opens_on_2d(make_window, app, monkeypatch):
    window = make_window()
    monkeypatch.setattr(main_window, "create_terrain_view", no_gpu)
    window.settings.setValue("interface", "legacy")
    window.apply_saved_interface()
    settle(window, app)
    assert window.shell.name == "legacy" and at(window) == (WORKSPACE_2D, 1)
    assert "no GPU here" in window.renderer_failure
    assert window.settings.value("interface") == "legacy"


def test_workspace_ids_not_indexes(map_window, app, monkeypatch):
    window = map_window
    assert (index_of(WORKSPACE_3D), index_of(WORKSPACE_2D)) == (0, 1)
    # Map camera.
    window._reset_map_camera()
    assert at(window) == (WORKSPACE_3D, 0)
    # Renderer replacement keeps the selected workspace.
    for workspace in (WORKSPACE_2D, WORKSPACE_3D):
        window.view_host.show_workspace(workspace)
        app.processEvents()
        window.set_terrain_renderer("OpenGL")
        app.processEvents()
        assert window.view_host.current_workspace() == workspace
    assert window.view_host.page(WORKSPACE_3D) is window.view_host.shortcut_owner()
    assert window.view_host.page(WORKSPACE_2D) is window.view
    # Explicit swap destinations and rollback.
    assert switch(window, app, "modern") == (True, "")
    assert at(window) == (WORKSPACE_3D, 0)
    assert switch(window, app, "legacy", workspace=WORKSPACE_2D) == (True, "")
    assert at(window) == (WORKSPACE_2D, 1) and not window.shell.wants_3d()
    window.interface_switcher.faults["layout"] = "forced rollback"
    assert not switch(window, app, "modern")[0]
    assert window.shell.name == "legacy" and at(window) == (WORKSPACE_2D, 1)
    assert switch(window, app, "modern") == (True, "")
    assert switch(window, app, "legacy", workspace=WORKSPACE_3D) == (True, "")
    assert at(window) == (WORKSPACE_3D, 0) and window.shell.wants_3d()
    # Recovery opens 2D (the second tab); Retry 3D returns to the first.
    window._terrain_failed("device lost")
    settle(window, app)
    assert at(window) == (WORKSPACE_2D, 1) and window.renderer_failure == "device lost"
    assert window.renderer_recovery.retry()
    settle(window, app)
    assert at(window) == (WORKSPACE_3D, 0)
    # The source: no literal index reaches the view host's workspaces outside view_host.py.
    offenders = [f"{path.relative_to(SOURCE)}:{number}: {line.strip()}"
                 for path in SOURCE.rglob("*.py") if path.name != "view_host.py" and path.parent.name != "tools"
                 for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1)
                 if LITERAL_INDEX.search(line) or path.name == "main_window.py" and WINDOW_TABS_INDEX.search(line)]
    assert offenders == []


def test_tactical_preview_selects_3d(make_window, app):
    window, hub = open_window(make_window, app, land_map())
    window.view_host.show_workspace(WORKSPACE_2D)
    app.processEvents()
    assert hub.tactical.set_preview(True)
    assert at(window) == (WORKSPACE_3D, 0)
    assert hub.tactical.set_preview(False) is not None


def test_title_hyphen_in_legacy_em_dash_in_modern(map_window, app):
    window = map_window
    name = window.document.path.name
    assert window.windowTitle() == f"{name} - TED-Edit"
    edited(window)
    window._sync_actions()
    assert window.document.dirty
    dirty = " *"
    assert window.windowTitle() == f"{name}{dirty} - TED-Edit"
    assert switch(window, app, "modern") == (True, "")
    assert window.windowTitle() == f"{name}{dirty} — TED-Edit"
    assert switch(window, app, "legacy") == (True, "")
    assert window.windowTitle() == f"{name}{dirty} - TED-Edit"
    assert "—" not in window.windowTitle() and "Terrain Editor" not in window.windowTitle()
