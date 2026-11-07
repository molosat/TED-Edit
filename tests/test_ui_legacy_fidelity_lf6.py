"""LF6 regressions for Legacy captions, focus, playback cost and deferred preview work.
Synthetic documents and the shared isolated settings fixtures keep the real profile untouched.
"""

from collections.abc import Callable
from unittest.mock import Mock

import pytest
from PySide6.QtCore import QPoint, QRect, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QWidget, QTabBar

from tededit.d3d.camera import EditorCamera
from tededit.document import MapDocument
from tededit.ui.classic.cinematic import CinematicTracks
from tededit.ui.classic.field_row import ClassicField
from tededit.ui.classic.height_preview import HeightPreview
from tededit.ui.classic.pane import ClassicPage, PageRow, ToolPane
from tededit.ui.cinematics import CinematicsEditor
from tededit.ui.main_window import MainWindow
from test_environments import environment_map  # noqa: F401
from test_ui_classic_cinematic import cinematic_window  # noqa: F401
from test_ui_interface_switch import switch
from test_ui_shells import app, fake_3d, make_window, settings_map  # noqa: F401

FOCUS_TRAVERSAL_STEPS = 20
LARGE_WINDOW_WIDTH_PX = 1400
LARGE_WINDOW_HEIGHT_PX = 1200
OUT_OF_RANGE_COLOUR = (2.0, 0.0, 0.0)
PLAYBACK_FRAME = 61


@pytest.mark.parametrize("page_id, tool", [("texture", "Paint texture"), ("height", "Raise")])
def test_radius_caption_follows_tool_binding(
    make_window: Callable[[], MainWindow], settings_map: tuple[MapDocument, bytes],
    app: QApplication, page_id: str, tool: str,
) -> None:
    window: MainWindow = make_window()
    window.show_document(settings_map[0])
    pane: ToolPane = window.shell.tool_pane
    pane.select_page(page_id)
    page: ClassicPage = pane.pages[page_id]
    for selected_tool in ("Paint passability", tool, "Paint passability"):
        window.controllers.session_controller.set("tool", selected_tool)
        app.processEvents()
        page.refresh()
        rows: list[PageRow] = [row for row in page.rows if row.key.endswith(".radius")
                              and not row.control.isHidden()]
        assert rows
        for row in rows:
            assert row.label is not None and row.label.isVisibleTo(page)
            assert row.label.text().rstrip(": ").endswith("Radius")
            assert row.label.buddy() is row.control


def test_hidden_workspace_bar_never_enters_tab_focus(
    make_window: Callable[[], MainWindow], app: QApplication,
) -> None:
    window: MainWindow = make_window()
    window.show()
    for shell_name in ("legacy", "modern", "legacy", "modern"):
        if window.shell.name != shell_name:
            switch(window, app, shell_name)
        bar: QTabBar = window.view_host.tabs.tabBar()
        assert bar.isHidden() and bar.focusPolicy() == Qt.FocusPolicy.NoFocus
        window.setFocus()
        for _step in range(FOCUS_TRAVERSAL_STEPS):
            QTest.keyClick(window, Qt.Key.Key_Tab)
            assert QApplication.focusWidget() is not bar


def test_playback_frame_skips_editor_descendant_walk(
    cinematic_window: MainWindow, app: QApplication, monkeypatch: pytest.MonkeyPatch,
) -> None:
    page: ClassicPage = cinematic_window.shell.tool_pane.pages["cinematics"]
    host: CinematicTracks = page.controls["cinematics.slot"][0]
    page.refresh()
    editor: CinematicsEditor = cinematic_window.cinematics_dock.editor
    walker: Mock = Mock(side_effect=AssertionError("unchanged playback walked descendants"))
    monkeypatch.setattr(editor, "findChildren", walker)
    cinematic_window.session.set_playback("cinematic", PLAYBACK_FRAME)
    app.processEvents()
    page.refresh()
    walker.assert_not_called()
    assert host.template_page.homes


@pytest.mark.parametrize("blocked_by", ("parked", "switching"))
def test_deferred_preview_does_not_submit_blocked_work(
    make_window: Callable[[], MainWindow], settings_map: tuple[MapDocument, bytes],
    app: QApplication, monkeypatch: pytest.MonkeyPatch, blocked_by: str,
) -> None:
    window: MainWindow = make_window()
    window.show_document(settings_map[0])
    window.shell.tool_pane.select_page("height")
    preview: HeightPreview = window.shell.tool_pane.pages["height"].controls["height_preview"][0]
    preview._key = None
    job: Mock = Mock(side_effect=AssertionError("blocked preview copied heights/submitted work"))
    monkeypatch.setattr("tededit.ui.classic.height_preview.HeightPreviewJob", job)
    preview.refresh()
    if blocked_by == "parked":
        monkeypatch.setattr(window.shell, "_parked", True)
    else:
        monkeypatch.setattr(window.interface_switcher, "pending", "modern")
    app.processEvents()
    assert not preview._scheduled
    job.assert_not_called()
    assert preview._key is None


def test_parked_preview_pauses_camera_delivery_and_resumes(
    make_window: Callable[[], MainWindow], app: QApplication, monkeypatch: pytest.MonkeyPatch,
) -> None:
    window: MainWindow = make_window()
    window.shell.tool_pane.select_page("height")
    preview: HeightPreview = window.shell.tool_pane.pages["height"].controls["height_preview"][0]
    switch(window, app, "modern")
    repaint: Mock = Mock()
    monkeypatch.setattr(preview, "update", repaint)
    camera: EditorCamera = EditorCamera((0., 0., 0.), 0., 0., 1.)
    window.view_host.camera_changed.emit(camera)
    repaint.assert_not_called()
    switch(window, app, "legacy")
    repaint.reset_mock()
    window.view_host.camera_changed.emit(camera)
    repaint.assert_called_once()
    assert preview._camera is camera


@pytest.mark.parametrize("field_name", ("terrain.layer_specular", "terrain.layer_diffuse"))
def test_out_of_range_colour_numeric_fallback_is_fully_visible(
    make_window: Callable[[], MainWindow], environment_map: tuple[MapDocument, bytes],
    app: QApplication, field_name: str,
) -> None:
    window: MainWindow = make_window()
    window.resize(LARGE_WINDOW_WIDTH_PX, LARGE_WINDOW_HEIGHT_PX)
    document: MapDocument = environment_map[0]
    document.set_field(field_name, {"slot": 0}, OUT_OF_RANGE_COLOUR)
    window.show_document(document)
    window.show()
    window.shell.tool_pane.select_page("texture")
    page: ClassicPage = window.shell.tool_pane.pages["texture"]
    field: ClassicField = next(field for field in page.findChildren(ClassicField)
                               if field.name == field_name)
    assert field.swatch.is_out_of_range()
    field.swatch.click()
    app.processEvents()
    page.refresh()
    app.processEvents()
    page.ensureWidgetVisible(field.editor)
    app.processEvents()
    editor: QWidget = field.editor
    assert editor.isVisibleTo(page)
    assert editor.visibleRegion().contains(editor.rect())
    assert field.rect().contains(editor.geometry())
    visible_rectangle: QRect = QRect(editor.mapTo(page.viewport(), QPoint()), editor.size())
    assert page.viewport().rect().contains(visible_rectangle)
    for spin in editor.spins:
        assert editor.rect().contains(QRect(spin.mapTo(editor, QPoint()), spin.size()))
