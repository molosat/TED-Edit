"""Pin shell cursor selection and device-ratio rasterisation without native views."""

from collections.abc import Callable
from typing import Any

import pytest

from PySide6.QtCore import QEvent, QPoint, QPointF, Qt
from PySide6.QtGui import QCursor, QMouseEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from tededit.ui.d3d_view import D3DView
from tededit.ui import viewport_input

from tededit.ui.classic.cursors import CURSOR_SIZE_PX, rasterise_legacy_cursors
from tededit.ui.main_window import MainWindow
from tededit.ui.map_view import MapView
from tededit.ui.viewport_input import ViewportInput, eyedropper_cursor
from test_ui_interface_switch import switch
from test_ui_shells import FakeTerrainView, app, fake_3d, make_window, make_map  # noqa: F401

DEVICE_RATIOS = (1., 1.25, 1.5)


def test_legacy_cursor_set_and_modern_unchanged(
    make_window: Callable[[], MainWindow], make_map: Callable[..., Any], app: QApplication,
) -> None:
    window: MainWindow = make_window()
    window.show_document(make_map()[0])
    view: MapView = window.view
    interaction: ViewportInput = view.object_input
    for ratio in DEVICE_RATIOS:
        cursors: dict[str, QCursor] = rasterise_legacy_cursors(ratio)
        assert rasterise_legacy_cursors(ratio) is cursors
        assert len({cursor.pixmap().toImage().cacheKey() for cursor in cursors.values()}) == len(cursors)
        for cursor in cursors.values():
            assert cursor.pixmap().width() == round(CURSOR_SIZE_PX * ratio)
            assert cursor.pixmap().devicePixelRatio() == ratio
    cases: tuple[tuple[str, str, str], ...] = (("Raise", "Draw", "raise"), ("Lower", "Draw", "lower"),
             ("Paint texture", "Draw", "brush"), ("Paint texture", "Fill", "bucket"))
    for tool, mode, name in cases:
        window.controllers.session_controller.set("tool", tool)
        window.controllers.texture.set("mode", mode)
        interaction.refresh_cursor()
        assert view.viewport().cursor().pixmap().cacheKey() == rasterise_legacy_cursors(view.devicePixelRatioF())[name].pixmap().cacheKey()
    for default in (Qt.CrossCursor, Qt.PointingHandCursor, Qt.ClosedHandCursor, eyedropper_cursor(empty=False)):
        assert window.shell.tool_cursor("Select", "", 1., default) == default
    hotspots: dict[str, tuple[int, int]] = {"raise": (14, 3), "lower": (14, 29), "brush": (4, 27), "bucket": (5, 16)}
    for ratio in DEVICE_RATIOS:
        for name, point in hotspots.items():
            assert rasterise_legacy_cursors(ratio)[name].hotSpot() == QPoint(*point)
    assert switch(window, app, "modern") == (True, "")
    assert view.viewport().cursor().shape() == Qt.CrossCursor
    for tool, mode, _name in cases:
        assert window.shell.tool_cursor(tool, mode, 1., Qt.CrossCursor) == Qt.CrossCursor
        window.controllers.session_controller.set("tool", tool)
        interaction.refresh_cursor()
        assert view.viewport().cursor().shape() == Qt.CrossCursor
    assert switch(window, app, "legacy") == (True, "")
    assert view.viewport().cursor().pixmap().cacheKey() == rasterise_legacy_cursors(view.devicePixelRatioF())["bucket"].pixmap().cacheKey()


@pytest.mark.parametrize("shell_name", ("legacy", "modern"))
@pytest.mark.parametrize("space_held", (False, True))
@pytest.mark.parametrize("tool", ("Raise", "Select"))
def test_2d_pan_owns_the_cursor(
    make_window: Callable[[], MainWindow], make_map: Callable[..., Any], app: QApplication,
    shell_name: str, space_held: bool, tool: str,
) -> None:
    window: MainWindow = make_window()
    window.show_document(make_map()[0])
    if shell_name == "modern":
        assert switch(window, app, shell_name) == (True, "")
    view: MapView = window.view
    window.controllers.session_controller.set("tool", tool)
    expected: QCursor = view.viewport().cursor()
    if space_held:
        QTest.keyPress(view, Qt.Key.Key_Space)
    QTest.mousePress(view.viewport(), Qt.MouseButton.MiddleButton)
    assert view._pan_position is not None
    assert view.viewport().cursor().shape() == Qt.CursorShape.ClosedHandCursor
    QApplication.sendEvent(view, QEvent(QEvent.Type.DevicePixelRatioChange))
    app.processEvents()
    assert view.viewport().cursor().shape() == Qt.CursorShape.ClosedHandCursor
    QTest.mouseRelease(view.viewport(), Qt.MouseButton.MiddleButton)
    if space_held:
        QTest.keyRelease(view, Qt.Key.Key_Space)
    assert view.viewport().cursor().shape() == expected.shape()
    assert view.viewport().cursor().pixmap().cacheKey() == expected.pixmap().cacheKey()


@pytest.mark.parametrize("view_kind", ("2d", "3d"))
@pytest.mark.parametrize("event_type", (QEvent.Type.DevicePixelRatioChange, QEvent.Type.ScreenChangeInternal))
def test_display_change_refreshes_cursor_raster(
    make_window: Callable[[], MainWindow], make_map: Callable[..., Any], app: QApplication,
    monkeypatch: pytest.MonkeyPatch, view_kind: str, event_type: QEvent.Type,
) -> None:
    window: MainWindow = make_window()
    window.show_document(make_map()[0])
    view: MapView | D3DView = window.view if view_kind == "2d" else D3DView(window)
    interaction: ViewportInput = view.object_input if view_kind == "2d" else view.input
    if view_kind == "3d":
        interaction.bind_controllers(window.controllers)
    interaction.set_effective_tool("Raise")
    ratio: float = DEVICE_RATIOS[0]
    monkeypatch.setattr(view, "devicePixelRatioF", lambda: ratio)
    interaction.refresh_cursor()
    assert view.cursor().pixmap().devicePixelRatio() == ratio
    ratio = DEVICE_RATIOS[-1]
    QApplication.sendEvent(view, QEvent(event_type))
    app.processEvents()
    assert view.cursor().pixmap().devicePixelRatio() == ratio
    if view_kind == "3d":
        view.cleanup()
        view.deleteLater()


def test_pre_pending_cancellation_does_not_rasterise(
    make_window: Callable[[], MainWindow], make_map: Callable[..., Any], app: QApplication,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    window: MainWindow = make_window()
    window.show_document(make_map()[0])
    window.controllers.session_controller.set("tool", "Raise")
    rasterise_legacy_cursors.cache_clear()
    observed: list[bool] = []
    original: Callable[[], None] = window.controllers.close_transients

    def cancel_before_pending() -> None:
        assert window.interface_switcher.pending is None
        assert window.interface_switcher.is_cursor_rasterisation_blocked
        window.view.object_input.refresh_cursor()
        assert rasterise_legacy_cursors.cache_info().misses == 0
        observed.append(True)
        original()

    monkeypatch.setattr(window.controllers, "close_transients", cancel_before_pending)
    assert switch(window, app, "modern") == (True, "")
    assert observed == [True]
    assert not window.interface_switcher.is_cursor_rasterisation_blocked
    monkeypatch.setattr(window.controllers, "close_transients", original)
    assert switch(window, app, "legacy") == (True, "")
    assert window.view.cursor().pixmap().cacheKey() == rasterise_legacy_cursors(
        window.view.devicePixelRatioF())["raise"].pixmap().cacheKey()


def test_refused_request_keeps_active_swap_cursor_guard(
    make_window: Callable[[], MainWindow], fake_3d: type[FakeTerrainView], monkeypatch: pytest.MonkeyPatch,
) -> None:
    window: MainWindow = make_window()
    monkeypatch.setattr(fake_3d, "present_after_ms", None)
    assert window.interface_switcher.request("modern")
    assert window.interface_switcher.pending is not None
    assert not window.interface_switcher.request("legacy")
    assert window.interface_switcher.is_cursor_rasterisation_blocked
    window.interface_switcher.abort("Regression cleanup")
    assert not window.interface_switcher.is_cursor_rasterisation_blocked


@pytest.mark.parametrize("shell_name", ("legacy", "modern"))
@pytest.mark.parametrize("empty", (False, True))
def test_eyedropper_cancellation_defers_rasterisation_until_swap_finished(
    make_window: Callable[[], MainWindow], make_map: Callable[..., Any], app: QApplication,
    monkeypatch: pytest.MonkeyPatch, shell_name: str, empty: bool,
) -> None:
    window: MainWindow = make_window()
    window.show_document(make_map()[0])
    if shell_name == "modern":
        assert switch(window, app, shell_name) == (True, "")
    window.controllers.session_controller.set("tool", "Select")
    window.controllers.objects.set("mode", "Eyedropper")
    interaction: ViewportInput = window.view.object_input
    interaction._hover_hit = None if empty else 1
    monkeypatch.setattr(viewport_input, "_CURSORS", {})
    rasterised: list[bool] = []
    original: Callable[..., QCursor] = eyedropper_cursor

    def checked_eyedropper_cursor(*, empty: bool) -> QCursor:
        assert not window.interface_switcher.is_cursor_rasterisation_blocked
        rasterised.append(empty)
        return original(empty=empty)

    monkeypatch.setattr(viewport_input, "eyedropper_cursor", checked_eyedropper_cursor)
    destination: str = "modern" if shell_name == "legacy" else "legacy"
    assert switch(window, app, destination) == (True, "")
    assert rasterised
    assert window.view.viewport().cursor().shape() == Qt.CursorShape.BitmapCursor


@pytest.mark.parametrize("shell_name", ("legacy", "modern"))
@pytest.mark.parametrize("event_type", (QEvent.Type.DevicePixelRatioChange, QEvent.Type.ScreenChangeInternal))
def test_display_change_preserves_active_3d_pan_cursor(
    make_window: Callable[[], MainWindow], make_map: Callable[..., Any], app: QApplication,
    shell_name: str, event_type: QEvent.Type, monkeypatch: pytest.MonkeyPatch,
) -> None:
    window: MainWindow = make_window()
    window.show_document(make_map()[0])
    if shell_name == "modern":
        assert switch(window, app, shell_name) == (True, "")
    view: D3DView = D3DView(window)
    interaction: ViewportInput = view.input
    interaction.bind_controllers(window.controllers)
    interaction.set_effective_tool("Raise")
    monkeypatch.setattr(interaction, "_focused", lambda: True)
    position: QPointF = QPointF()
    event: QMouseEvent = QMouseEvent(QEvent.Type.MouseButtonPress, position, position,
                                    Qt.RightButton, Qt.RightButton, Qt.NoModifier)
    try:
        interaction.press(event)
        assert view.cursor().shape() == Qt.CursorShape.SizeAllCursor
        QApplication.sendEvent(view, QEvent(event_type))
        app.processEvents()
        assert view.cursor().shape() == Qt.CursorShape.SizeAllCursor
    finally:
        interaction.cancel()
        view.cleanup()
        view.deleteLater()
