"""The cursor readout in both shells (W2): every tool in 3D, never during a camera drag."""

import os

os.environ["QT_QPA_PLATFORM"] = "offscreen"

import math

import numpy as np
import pytest

pytest.importorskip("PySide6")
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QLabel

from tededit import measure
from tededit.raster import PASSABILITY_NAMES, grid_to_world
from editing_helpers import (app, fake_3d, make_window, make_map, flat_map, bumpy_map,  # noqa: F401
                             seated_map, make_editable_map, land_map, settings_map)
from test_ui_shaping import shape_window, shell, pixel  # noqa: F401
from test_viewport_input import mouse_move


def message(window):
    """The readout as the mounted shell shows it: Modern's message segment,
    Legacy's context pane (the recorded test results; its full text is the tooltip)."""
    if window.shell.name == "modern":
        return window.shell.status.segment("message")
    return context(window)


def context(window):
    """Where the window puts the readout: Legacy's context pane, else the
    status message (which Modern mirrors into its strip)."""
    if window.shell.name == "legacy":
        return window.statusBar().findChild(QLabel, "classicContextPane").toolTip()
    return window.statusBar().currentMessage()


def hover(window, x, y, buttons=Qt.NoButton):
    point = pixel(window, x, y)
    window.terrain_view.input.move(mouse_move(point.x(), point.y(), buttons))


def todays_text(window, gx, gy):
    """The readout text before W2 (MainWindow.update_readout as it was)."""
    model = window.model
    ix, iy = math.floor(gx + 0.5), math.floor(gy + 0.5)
    x, y = grid_to_world(gx, gy)
    parts = [f"grid {ix} {iy}", f"world {x:.1f} {y:.1f}"]
    if 0 <= ix < model.width and 0 <= iy < model.height:
        parts.append(f"height {model.heights[iy, ix]:.3f}")
        slot = int(model.layers[iy, ix])
        name = model.layer_names[slot] if slot < len(model.layer_names) else "unknown"
        parts.append(f"layer {slot} {name or '(unnamed)'}")
        code = int(model.passability[iy, ix])
        parts.append(f"passability 0x{code:X} {PASSABILITY_NAMES.get(code, 'Unknown')}")
    else:
        parts.append("No terrain sample")
    return " | ".join(parts)


def placeable(window, monkeypatch):
    from tededit.templates import TemplateChoice
    choice = TemplateChoice("A", "index", 0)
    monkeypatch.setattr(window.template_provider, "choices", lambda: (choice,))
    monkeypatch.setattr(window.template_provider, "enabled", lambda value: True)
    window.controllers.objects.set("placement_type", choice)


def test_3d_readout_under_select_place_and_measure(shape_window, seated_map, monkeypatch):
    window = shape_window
    placeable(window, monkeypatch)
    for tool in ("Select", "Place", "Ramp", "Measure", "Raise"):
        assert window.controllers.session_controller.set("tool", tool), tool
        window.statusBar().showMessage("")
        hover(window, 320, 320)
        assert message(window).startswith("grid 16 16 | world 3"), (tool, message(window))
        assert " | surface 0.00 | slope 0.0°" in message(window), tool


def test_no_readout_during_camera_drag(shape_window, flat_map):
    window = shape_window
    view = window.terrain_view
    moved = []
    view.cursor_moved.connect(lambda *args: moved.append(args))
    for tool in ("Select", "Ramp", "Raise"):
        window.controllers.session_controller.set("tool", tool)
        moved.clear()
        start = pixel(window, 320, 320)
        QTest.mousePress(view, Qt.RightButton, Qt.NoModifier, start)
        hover(window, 300, 300, Qt.RightButton)
        hover(window, 280, 300, Qt.RightButton)
        QTest.mouseRelease(view, Qt.RightButton, Qt.NoModifier, start)
        assert moved == [], tool
        hover(window, 300, 300)
        assert len(moved) == 1, tool


def test_drag_readout_refreshes_on_the_interval_and_at_release(shape_window, flat_map, monkeypatch):
    """While a mouse button is held the readout text waits up to
    READOUT_DRAG_INTERVAL_MS and then shows the drag's latest point; a
    stroke's release shows the last point at once; a hover shows at once.
    The brush preview's protected vertices follow every move."""
    from PySide6.QtWidgets import QApplication
    from tededit.ui import main_window
    window = shape_window
    assert window.controllers.session_controller.set("tool", "Raise")
    hovered: list[tuple[float, float]] = []
    monkeypatch.setattr(window.controllers.protect, "hover", lambda x, y: hovered.append((x, y)))
    window.statusBar().showMessage("")
    monkeypatch.setattr(QApplication, "mouseButtons", staticmethod(lambda: Qt.LeftButton))
    window.update_readout(5.0, 5.0)
    window.update_readout(7.0, 6.0)
    assert context(window) == "" and len(hovered) == 2
    QTest.qWait(2 * main_window.READOUT_DRAG_INTERVAL_MS)
    assert context(window).startswith("grid 7 6 | ")
    window.update_readout(9.0, 6.0)
    assert context(window).startswith("grid 7 6 | ")
    window._end_stroke()
    assert context(window).startswith("grid 9 6 | ")
    monkeypatch.setattr(QApplication, "mouseButtons", staticmethod(lambda: Qt.NoButton))
    window.update_readout(3.0, 4.0)
    assert context(window).startswith("grid 3 4 | ") and len(hovered) == 4


def send_2d(view, kind, x, y, button, buttons, mods=Qt.NoModifier):
    from PySide6.QtCore import QPointF
    from PySide6.QtGui import QMouseEvent
    from PySide6.QtWidgets import QApplication
    pos = QPointF(view.mapFromScene(view.grid_to_scene(x / 20, y / 20)))
    QApplication.sendEvent(view.viewport(), QMouseEvent(kind, pos, view.viewport().mapToGlobal(pos),
                                                        button, buttons, mods))


def test_no_readout_during_2d_navigation(shape_window, flat_map, app):
    """W2: the 2D map's pan (right or middle drag) and the Alt-click centre
    drag emit no readout either; a plain move after them does."""
    from PySide6.QtCore import QEvent
    window = shape_window
    window.view_host.show_workspace("2d")
    app.processEvents()
    view = window.view
    moved = []
    view.cursor_moved.connect(lambda *args: moved.append(args))
    for tool in ("Select", "Ramp", "Raise", "Measure"):
        assert window.controllers.session_controller.set("tool", tool)
        for button in (Qt.RightButton, Qt.MiddleButton):
            moved.clear()
            send_2d(view, QEvent.MouseButtonPress, 320, 320, button, button)
            send_2d(view, QEvent.MouseMove, 300, 300, Qt.NoButton, button)
            send_2d(view, QEvent.MouseMove, 280, 300, Qt.NoButton, button)
            send_2d(view, QEvent.MouseButtonRelease, 280, 300, button, Qt.NoButton)
            assert moved == [], (tool, button)
        moved.clear()
        # The Alt centre: Alt+middle-click under the height family (P8-D10 a).
        centre = Qt.MiddleButton if tool == "Raise" else Qt.LeftButton
        send_2d(view, QEvent.MouseButtonPress, 320, 320, centre, centre, Qt.AltModifier)
        send_2d(view, QEvent.MouseMove, 300, 300, Qt.NoButton, centre, Qt.AltModifier)
        send_2d(view, QEvent.MouseButtonRelease, 300, 300, centre, Qt.NoButton, Qt.AltModifier)
        assert moved == [], tool
        send_2d(view, QEvent.MouseMove, 300, 300, Qt.NoButton, Qt.NoButton)
        assert len(moved) == 1, tool
        window.controllers.measure.clear()


@pytest.mark.parametrize("shell", ["legacy", "modern"])
def test_legacy_message_and_modern_segment_show_it(shape_window, bumpy_map):
    window = shape_window
    window.controllers.session_controller.set("tool", "Select")
    hover(window, 200, 200)
    text = message(window)
    assert text.startswith("grid 10 10") and " | slope " in text and " | surface " in text
    if window.shell.name == "modern":
        assert window.statusBar().currentMessage() == text


def test_existing_readout_fields_keep_their_place_order_and_wording(shape_window, tmp_path, app, monkeypatch):
    window = shape_window
    heights = np.zeros((33, 33), dtype=np.int16)
    heights[10:20, 10:20] = 900
    heights[16, 16] = 3000
    layers = np.zeros((33, 33), dtype=np.uint8)
    layers[16, 17] = 1
    doc = make_editable_map(tmp_path, heights, layers=layers)
    window.show_document(doc)
    app.processEvents()
    water = window.controllers.water
    monkeypatch.setattr(water, "record_value", lambda name: 100.0 if name == "table_height" else None)
    for gx, gy in ((16.2, 15.9), (17.0, 16.0), (5.4, 3.3), (0.0, 0.0), (-3.0, 4.0)):
        window.update_readout(gx, gy)
        text = context(window)
        old = todays_text(window, gx, gy)
        assert text.startswith(old), (text, old)
        result = measure.readout(doc.heights, doc.height_scale, doc.layers, doc.layer_names, doc.passability,
                                 100.0, *grid_to_world(gx, gy))
        assert text[len(old):] == ("" if result is None else measure.format_readout(result))
    window.update_readout(16.0, 15.0)   # beside the spike (the stencil skips the centre)
    assert "Steep by rule" in context(window)
    window.update_readout(2.0, 2.0)
    assert context(window).endswith(" | water 100.00")


@pytest.mark.parametrize("shell", ["legacy"])
def test_readout_reads_the_map_water_table(shape_window, land_map, app):
    window = shape_window
    window.show_document(land_map)
    app.processEvents()
    land_map.set_field("terrain.water_table_height", None, 10000.0)
    app.processEvents()
    gx, gy = land_map.width // 2, land_map.height // 2
    window.update_readout(gx, gy)
    surface = float(land_map.heights[gy, gx]) * land_map.height_scale
    assert context(window).endswith(f" | water {10000.0 - surface:.2f}")


def test_slope_rule_table_is_built_at_idle_after_a_map_is_shown(make_window, bumpy_map, app, monkeypatch):
    """The kernel normal table (about 24 ms natively) is built at idle after
    show_document, so the first readout inside a gesture does not pay it."""
    from tededit import kernel, slope_rule
    from test_ui_shells import FakeTerrainView  # noqa: F401  (make_window's 3D view)
    slope_rule._constants.cache_clear()
    window = make_window()
    window.show_document(bumpy_map)
    assert slope_rule._constants.cache_info().currsize == 0     # not paid inside show_document
    app.processEvents()
    assert slope_rule._constants.cache_info().currsize == 1
    rotate = kernel.import_kernel_module("ted_rotate")
    monkeypatch.setattr(rotate, "normal_table", lambda: pytest.fail("normal table rebuilt in a readout"))
    model = window.model
    fields = measure.readout(bumpy_map.heights, bumpy_map.height_scale, model.layers, model.layer_names,
                             model.passability, None, 200.0, 200.0)
    assert fields is not None and fields.slope_deg >= 0
