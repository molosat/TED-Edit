"""The Measure tool in both shells (W2): clicks, keys, the draped 3D line, never a write."""

import os

os.environ["QT_QPA_PLATFORM"] = "offscreen"

import numpy as np
import pytest

pytest.importorskip("PySide6")
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QLabel

from tededit.ui.feature_editors import MeasureSegments
from tededit.ui.main_window import MainWindow

from tededit import terrain_surface
from tededit.d3d import overlays
from tededit.terrain import HeightfieldGeometry
from editing_helpers import (app, fake_3d, make_window, make_map, flat_map, bumpy_map,  # noqa: F401
                             object_map, fake_provider, read_only_map)
from test_ui_shaping import shape_window, shell, click, key, pixel  # noqa: F401
# The Objects Ruler mode keeps its behaviour: its tests run again here.
from test_object_scatter_ruler import objects  # noqa: F401
from test_object_scatter_ruler import test_ruler_click_cycle, test_ruler_never_dirties  # noqa: F401


def message(window: MainWindow) -> str:
    if window.shell.name == "modern":
        return window.shell.status.segment("measure")
    # Legacy shows the measure readout in its context pane (the recorded test results).
    return window.statusBar().findChild(QLabel, "classicContextPane").toolTip()


def test_backspace_after_leaving_brings_no_stale_hit(shape_window, flat_map):
    """Legacy's 3D Hit pane: a Measure Backspace with the pointer outside the
    view re-sends the readout, and the window's last hit must not return."""
    window = shape_window
    if window.shell.name != "legacy":
        pytest.skip("the 3D Hit pane is Legacy's")
    from PySide6.QtCore import QEvent
    from PySide6.QtWidgets import QApplication
    from test_viewport_input import mouse_move
    hit_pane = window.statusBar().findChild(QLabel, "classicHitPane")
    assert window.controllers.session_controller.set("tool", "Measure")
    click(window, 100, 100)
    click(window, 300, 100)
    point = pixel(window, 200, 200)
    QApplication.sendEvent(window.terrain_view, mouse_move(point.x(), point.y(), Qt.NoButton))
    window.terrain_view.input.move(mouse_move(point.x(), point.y(), Qt.NoButton))
    assert hit_pane.text().startswith("3D Hit X: ")
    QApplication.sendEvent(window.terrain_view, QEvent(QEvent.Type.Leave))
    assert hit_pane.text() == ""
    key(window, Qt.Key_Backspace)                    # removes the second point; the readout is re-sent
    assert len(window.controllers.measure.points) == 1
    assert message(window).startswith("Measure: ")   # the measure text came back, without a hit
    assert hit_pane.text() == ""
    QApplication.sendEvent(window.terrain_view, mouse_move(point.x(), point.y(), Qt.NoButton))
    window.terrain_view.input.move(mouse_move(point.x(), point.y(), Qt.NoButton))
    assert hit_pane.text().startswith("3D Hit X: ")   # back over the view: hits show again


def test_clicks_build_polyline_and_text(shape_window: MainWindow, flat_map: object) -> None:
    window, measure = shape_window, shape_window.controllers.measure
    assert window.controllers.session_controller.set("tool", "Measure")
    assert window.terrain_view.input.effective_tool == "Measure"
    click(window, 100, 100)
    assert "click the next point" in message(window)
    click(window, 300, 100)
    click(window, 300, 400)
    assert len(measure.points) == 3
    assert window.terrain_view._feature_overlays.measure == tuple(measure.points)
    text = message(window)
    assert text.startswith("Measure: ") and "cells" in text and "| last segment" in text
    point = pixel(window, 200, 200)
    from test_viewport_input import mouse_move
    window.terrain_view.input.move(mouse_move(point.x(), point.y(), Qt.NoButton))
    text = message(window)
    if window.shell.name == "modern":
        assert text.startswith("Measure: ")
        assert window.shell.status.segment("cursor_details").startswith("grid 10 10")
    else:
        assert text.startswith("grid 10 10") and "|| Measure: " in text


def segment_table(window: MainWindow) -> MeasureSegments:
    if window.shell.name == "modern":
        window.shell.right_panel.focus_details("measure")
        return window.shell.right_panel.controls["measure.segments"]
    window.tools_dock.show()
    QApplication.processEvents()
    return window.tools_dock.measure_segments


def table_rows(table):
    return tuple(tuple(table.item(r, c).text() for c in range(table.columnCount())) for r in range(table.rowCount()))


def test_segment_table_lists_every_segment_in_both_shells(shape_window, bumpy_map):
    from tededit import measure as measure_module
    window, measure = shape_window, shape_window.controllers.measure
    window.controllers.session_controller.set("tool", "Measure")
    table = segment_table(window)
    assert table.isVisibleTo(table.window()) and table.rowCount() == 0
    assert [table.horizontalHeaderItem(c).text() for c in range(table.columnCount())] ==         list(measure_module.TABLE_COLUMNS)
    for x, y in ((100, 100), (300, 100), (300, 400)):
        click(window, x, y)
    rows = table_rows(table)
    assert rows == measure_module.segment_table(measure.measurement())
    assert [row[0] for row in rows] == ["1", "2", "Total"]
    assert table.editTriggers() == table.EditTrigger.NoEditTriggers
    key(window, Qt.Key_Backspace)
    assert [row[0] for row in table_rows(table)] == ["1", "Total"]
    key(window, Qt.Key_Escape)
    assert table.rowCount() == 0
    assert "measure.segments" in window.shell.reachable()


def test_backspace_removes_last_esc_clears(shape_window, flat_map):
    window, measure = shape_window, shape_window.controllers.measure
    window.controllers.session_controller.set("tool", "Measure")
    for x, y in ((100, 100), (300, 100), (300, 300)):
        click(window, x, y)
    key(window, Qt.Key_Backspace)
    assert len(measure.points) == 2
    key(window, Qt.Key_Escape)
    assert measure.points == [] and window.terrain_view._feature_overlays.measure == ()
    # With nothing measured Esc and Backspace fall through.
    assert not window.controllers.registry.state("measure.clear").enabled


def test_measure_never_dirties(shape_window, flat_map):
    window, doc = shape_window, flat_map
    window.controllers.session_controller.set("tool", "Measure")
    before = doc.preview_bytes, doc.heights.tobytes()
    for x, y in ((100, 100), (300, 100), (300, 300)):
        click(window, x, y)
    key(window, Qt.Key_Backspace)
    window.controllers.registry.run("measure.clear")
    assert not doc.dirty and doc.history.labels == ()
    assert (doc.preview_bytes, doc.heights.tobytes()) == before


def test_m_selects_measure_and_rail_entry_exists(shape_window, flat_map, app):
    window = shape_window
    hub = window.controllers
    assert hub.registry.conflicts() == []
    assert ("measure.tool", "viewport") in hub.registry.bindings()["M"]
    hub.session_controller.set("tool", "Raise")
    click(window, 320, 320)          # focus the 3D view
    window.undo()
    key(window, Qt.Key_M)
    assert hub.tool() == "Measure"
    if window.shell.name == "legacy":
        window.tools_dock.show()
        app.processEvents()
        names = list(window.tools_dock.buttons)
        assert names[names.index("AI Zones") + 1] == "Measure"
        assert window.tools_dock.measure_clear.isVisibleTo(window.tools_dock)
    else:
        shell = window.shell
        assert shell.RAIL[shell.RAIL.index("Animation") + 1] == "Measure"
        assert shell.rail_buttons["Measure"].toolTip() == "Measure (M)"
        hub.session_controller.set("tool", "Select")
        shell.rail_buttons["Measure"].click()
        assert hub.tool() == "Measure" and shell.entry == "Measure"
        assert shell.context_bar.controller_id == "measure" and shell.right_panel.controller_id == "measure"
    assert {"measure.tool", "measure.clear"} <= window.shell.reachable()


def test_space_map_disables_measure_with_reason(make_window, read_only_map, app):
    from tededit.document import MapDocument
    from test_ui_shaping import object_map_space
    from test_ui_shells import FakeTerrainView  # noqa: F401  (make_window's 3D view)
    window = make_window()
    window.show_document(read_only_map)        # read-only land: measuring never writes
    assert window.controllers.session_controller.set("tool", "Measure")
    window.show_document(MapDocument.from_bytes(object_map_space()))
    app.processEvents()
    session = window.controllers.session_controller
    choice = next(c for c in session.choices("tool") if c.value == "Measure")
    assert not choice.enabled and "space maps" in choice.reason
    button = window.tools_dock.buttons["Measure"]
    assert not button.isEnabled() and button.toolTip() == choice.reason


def test_objects_ruler_mode_unchanged(objects):
    test_ruler_click_cycle(objects)
    test_ruler_never_dirties(objects)


def test_3d_measure_line_is_draped(bumpy_map):
    from tededit.ui.viewport_input import FeatureOverlays
    heights = bumpy_map.to_model().heights
    points = ((200.0, 320.0), (400.0, 330.0), (420.0, 200.0))
    rows = overlays.feature_overlay_lines(FeatureOverlays(measure=points), HeightfieldGeometry(heights))
    line = rows[:-12]                          # three crosses of four vertices end the rows
    # Split at every row, column and diagonal crossed, not corner to corner,
    # on the Direct3D terrain's triangles.
    xy = np.asarray(points)
    assert len(line) == 2 * len(terrain_surface.D3D.pieces(heights, xy[:-1], xy[1:])) > 2 * 30
    ground = terrain_surface.D3D.heights_at(heights, line[:, 0], line[:, 1])
    np.testing.assert_allclose(line[:, 2], ground + overlays.FEATURE_LIFT, atol=1e-3)
    assert line[:, 2].max() > 100          # it climbs over the bump rather than cutting through
