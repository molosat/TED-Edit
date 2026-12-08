"""Polygon fill in the 2D map, the 3D view and both shells (X2)."""

import os

os.environ["QT_QPA_PLATFORM"] = "offscreen"

import numpy as np
import pytest

pytest.importorskip("PySide6")
from PySide6.QtCore import QEvent, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QPushButton

from tededit.controllers.terrain import POLYGON_TIP
from tededit.d3d import overlays
from editing_helpers import (app, fake_3d, make_window, make_map, flat_map, read_only_map,  # noqa: F401
                             selected_document)
from test_ui_shaping import shape_window, shell, click, key, pixel, send_2d  # noqa: F401
from test_viewport_input import mouse_move

CORNERS = ((200, 200), (440, 200), (440, 440))
FAMILY = {"Paint texture": "texture", "Paint passability": "passability"}


def polygon(window, tool):
    hub = window.controllers
    assert hub.session_controller.set("tool", tool)
    assert hub.by_id(FAMILY[tool]).set("mode", "Polygon")
    fill = {"Paint texture": "Fill texture", "Paint passability": "Fill passability"}[tool]
    assert window.terrain_view.input.effective_tool == fill
    return fill


def colours(rows):
    return rows[:, 3].view(np.uint32)


def test_3d_corners_then_enter_fill_texture(shape_window, flat_map):
    window, doc = shape_window, flat_map
    polygon(window, "Paint texture")
    assert window.controllers.texture.set("slot", 3)
    for x, y in CORNERS:
        click(window, x, y)
    rows = overlays.feature_overlay_lines(window.terrain_view._feature_overlays)
    assert (colours(rows) == overlays.CYAN).any()
    assert doc.history.labels == ()
    key(window, Qt.Key_Enter)
    assert doc.history.labels == ("Fill texture",)
    assert doc.layers[14, 18] == 3 and doc.layers[0, 0] == 0
    assert not window.controllers.shape.pending()


@pytest.mark.parametrize("shell", ["legacy", "modern"])
def test_2d_corners_and_double_click_fill_passability(shape_window, flat_map, app):
    window, doc = shape_window, flat_map
    polygon(window, "Paint passability")
    assert window.controllers.passability.set("code", 0x80)
    window.view_host.show_workspace("2d")
    app.processEvents()
    view = window.view
    assert view.object_tool == "Fill passability"
    assert view._brush is None
    for x, y in CORNERS[:2]:
        QTest.mouseClick(view.viewport(), Qt.LeftButton, pos=view.mapFromScene(view.grid_to_scene(x / 20, y / 20)))
    last = view.mapFromScene(view.grid_to_scene(CORNERS[2][0] / 20, CORNERS[2][1] / 20))
    QTest.mouseClick(view.viewport(), Qt.LeftButton, pos=last)
    QTest.mouseDClick(view.viewport(), Qt.LeftButton, pos=last)
    assert doc.history.labels == ("Fill passability",)
    assert doc.passability[14, 18] == 0x80 and doc.passability[0, 0] == 1


def test_shift_lasso_and_esc(shape_window, flat_map):
    window, doc = shape_window, flat_map
    view = window.terrain_view
    polygon(window, "Paint texture")
    assert window.controllers.texture.set("slot", 2)
    for x, y in CORNERS:
        click(window, x, y)
    key(window, Qt.Key_Escape)
    assert doc.history.labels == () and not doc.dirty and not window.controllers.shape.pending()
    QTest.mousePress(view, Qt.LeftButton, Qt.ShiftModifier, pixel(window, 200, 200))
    for x, y in ((440, 200), (440, 440), (200, 440), (200, 210)):
        point = pixel(window, x, y)
        view.input.move(mouse_move(point.x(), point.y(), Qt.LeftButton, Qt.ShiftModifier))
    QTest.mouseRelease(view, Qt.LeftButton, Qt.ShiftModifier, pixel(window, 200, 210))
    assert len(window.controllers.shape.points) > 60
    key(window, Qt.Key_Return)
    assert doc.history.labels == ("Fill texture",)
    assert doc.layers[16, 16] == 2


@pytest.mark.parametrize("shell", ["legacy"])
@pytest.mark.parametrize("surface", ["2d", "3d"])
def test_draw_mode_still_paints(shape_window, flat_map, app, surface):
    window, doc = shape_window, flat_map
    hub = window.controllers
    polygon(window, "Paint texture")
    assert hub.texture.set("mode", "Draw")
    assert window.terrain_view.input.effective_tool == "Paint texture"
    assert hub.texture.set("slot", 3)
    if surface == "2d":
        window.view_host.show_workspace("2d")
        app.processEvents()
        view = window.view
        assert view.object_tool == "Paint texture" and view._brush is not None
        send_2d(view, QEvent.MouseButtonPress, 300, 300, Qt.LeftButton, Qt.LeftButton)
        send_2d(view, QEvent.MouseMove, 340, 300, Qt.NoButton, Qt.LeftButton)
        send_2d(view, QEvent.MouseButtonRelease, 340, 300, Qt.LeftButton, Qt.NoButton)
    else:
        view = window.terrain_view
        QTest.mousePress(view, Qt.LeftButton, Qt.NoModifier, pixel(window, 300, 300))
        point = pixel(window, 340, 300)
        view.input.move(mouse_move(point.x(), point.y(), Qt.LeftButton))
        QTest.mouseRelease(view, Qt.LeftButton, Qt.NoModifier, point)
    assert doc.history.labels == ("Paint texture",)
    assert doc.layers[15, 15] == 3


@pytest.mark.parametrize("shell", ["legacy"])
def test_legacy_mode_rows_and_buttons(shape_window, flat_map):
    window = shape_window
    hub, dock = window.controllers, window.tools_dock
    hub.session_controller.set("tool", "Paint texture")
    assert dock.passability_mode.isHidden() and not dock.texture_mode.isHidden()
    hub.session_controller.set("tool", "Paint passability")
    assert not dock.passability_mode.isHidden() and dock.texture_mode.isHidden()
    assert dock.shape_box.isHidden()
    assert hub.passability.set("mode", "Polygon")
    assert not dock.shape_box.isHidden()
    assert all(control.isHidden() for control in dock.shape_controls.values())
    assert not any(button.isHidden() for button in dock.shape_buttons.values())
    assert hub.passability.set("mode", "Draw")
    assert dock.shape_box.isHidden()


@pytest.mark.parametrize("shell", ["modern"])
def test_modern_pages_offer_apply_and_cancel(shape_window, flat_map):
    window = shape_window
    hub, right = window.controllers, window.shell.right_panel
    for tool, family in FAMILY.items():
        hub.session_controller.set("tool", tool)
        right.show_controller(family, force=True)
        page, _controls = right.pages[family]
        names = {button.objectName() for button in page.findChildren(QPushButton)}
        assert {"shape.apply", "shape.cancel"} <= names, names
        bar = window.shell.context_bar
        bar.show_controller(family)
        assert "Polygon" in [button.text() for button in bar.controls[f"{family}.mode"].buttons]


def test_fill_reachable_in_both_shells(shape_window, flat_map):
    keys = {"texture.mode", "passability.mode", "shape.apply", "shape.cancel"}
    assert keys <= shape_window.shell.reachable(), keys - shape_window.shell.reachable()


@pytest.mark.parametrize("shell", ["legacy"])
def test_passability_overlay_shows_while_filling_passability(shape_window, flat_map):
    window = shape_window
    view = window.terrain_view
    assert not view.terrain_overlay_active
    polygon(window, "Paint passability")
    assert view.terrain_overlay_active
    window.controllers.passability.set("mode", "Draw")
    assert view.terrain_overlay_active
    window.controllers.session_controller.set("tool", "Raise")
    assert not view.terrain_overlay_active


@pytest.mark.parametrize("shell", ["modern"])
@pytest.mark.parametrize("tool", FAMILY)
def test_pending_fill_uses_shape_hint_and_bar_commands(shape_window, flat_map, app, tool):
    window = shape_window
    polygon(window, tool)
    shell = window.shell
    bar = shell.context_bar
    assert bar.controller_id == FAMILY[tool]
    for x, y in CORNERS:
        click(window, x, y)
    app.processEvents()
    assert shell.hint_pill.isVisible() and shell.hint_pill.text.text() == POLYGON_TIP
    for command_id in ("shape.apply", "shape.cancel"):
        button = bar.pages[bar.controller_id][0].findChild(QPushButton, command_id)
        assert button is not None and button.isVisible() and button.isEnabled()
    button.click()
    app.processEvents()
    assert not window.controllers.shape.pending()
    assert not button.isVisible()
