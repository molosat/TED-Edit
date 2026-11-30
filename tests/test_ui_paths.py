"""The Path tool (X4) in the 2D map, the D3D and GL views and both shells:
real events through the shared router."""

import os

os.environ["QT_QPA_PLATFORM"] = "offscreen"

import numpy as np
import pytest

pytest.importorskip("PySide6")
from PySide6.QtCore import QEvent, QPoint, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QPushButton, QWidget

from tededit.ui.main_window import MainWindow

from tededit.controllers.session_controller import SHAPE_UNAVAILABLE
from tededit.d3d import overlays
from tededit.d3d.camera import EditorCamera
from tededit.document import MapDocument
from editing_helpers import (app, fake_3d, make_window, make_map, path_map, read_only_map,  # noqa: F401
                             selected_document, event_pixel)
from test_ui_shaping import shape_window, shell, click, key, pixel, use, send_2d, object_map_space  # noqa: F401
from test_ui_interface_switch import switch
from test_viewport_input import mouse_move

POINTS = ((200.0, 300.0), (320.0, 340.0), (440.0, 300.0))


@pytest.fixture
def flat_map(tmp_path):
    """shape_window shows ``flat_map``: here a 65-square path map with a track."""
    return path_map(tmp_path)


def colours(rows):
    return rows[:, 3].view(np.uint32)


def carve(window):
    assert window.controllers.paths.set("preset", "Path carve")


def test_path_reachable_in_both_shells(shape_window, flat_map, shell):
    window = shape_window
    hub = window.controllers
    keys = {f"paths.{s.name}" for s in hub.paths.SETTINGS} | {c.id for c in hub.paths.COMMANDS}
    assert keys <= window.shell.reachable(), keys - window.shell.reachable()
    assert [c.value for c in hub.height.choices("operation")][-1] == "Path"
    if shell == "legacy":
        names = list(window.tools_dock.buttons)
        assert names[names.index("Protect") + 1] == "Path"


@pytest.mark.parametrize("shell", ["legacy"])
def test_3d_clicks_then_enter_apply(shape_window, flat_map):
    window, doc = shape_window, flat_map
    use(window, "Path")
    carve(window)
    for x, y in POINTS:
        click(window, x, y)
    rows = overlays.feature_overlay_lines(window.terrain_view._feature_overlays)
    assert (colours(rows) == overlays.PATH_CURVE).any()
    assert (colours(rows) == overlays.PATH_EDGE).any()
    assert doc.history.labels == ()
    key(window, Qt.Key_Return)
    assert doc.history.labels == ("Apply path",)
    assert doc.sidecar.paths[0].record is not None


def view_point(view, x, y):
    return view.mapFromScene(view.grid_to_scene(x / 20, y / 20))


@pytest.mark.parametrize("shell", ["legacy"])
def test_2d_clicks_handle_drag_and_esc(shape_window, flat_map, app):
    window, doc, paths = shape_window, flat_map, shape_window.controllers.paths
    use(window, "Path")
    carve(window)
    window.view_host.show_workspace("2d")
    app.processEvents()
    view = window.view
    assert view.object_tool == "Path" and view._brush is None
    for x, y in POINTS:
        QTest.mouseClick(view.viewport(), Qt.LeftButton, Qt.NoModifier, view_point(view, x, y))
    assert len(paths.pending) == 3
    assert window.view._feature_overlays.path is paths.overlay()
    QTest.keyClick(view, Qt.Key_Return)
    assert doc.history.labels == ("Apply path",)
    x, y = doc.sidecar.paths[0].points[1]
    send_2d(view, QEvent.MouseMove, x, y, Qt.NoButton, Qt.NoButton)
    assert paths.hover_handle == 1
    send_2d(view, QEvent.MouseButtonPress, x, y, Qt.LeftButton, Qt.LeftButton)
    send_2d(view, QEvent.MouseMove, x, y + 60, Qt.NoButton, Qt.LeftButton)
    assert doc.history.labels == ("Apply path",)
    send_2d(view, QEvent.MouseButtonRelease, x, y + 60, Qt.LeftButton, Qt.NoButton)
    assert doc.history.labels == ("Apply path", "Edit path")
    assert doc.sidecar.paths[0].points[1][1] == pytest.approx(y + 60, abs=3)
    assert paths.new_path()
    QTest.mouseClick(view.viewport(), Qt.LeftButton, Qt.NoModifier, view_point(view, 600, 600))
    assert paths.pending
    QTest.keyClick(view, Qt.Key_Escape)
    assert paths.pending == [] and doc.history.labels == ("Apply path", "Edit path")


@pytest.mark.parametrize("shell", ["modern"])
def test_path_release_over_sky_clears_handle_hover(shape_window: MainWindow, flat_map: MapDocument) -> None:
    window: MainWindow = shape_window
    view = window.terrain_view
    paths = window.controllers.paths
    use(window, "Path")
    view.camera = EditorCamera((320, 320, 0), 10, 0, 650)
    for point in POINTS:
        assert paths.add_point(*point)
    start: QPoint = pixel(window, *POINTS[1])
    sky: QPoint = QPoint(start.x(), 0)
    assert view.input._gesture_xy(sky) is None
    view.input.move(mouse_move(start.x(), start.y(), Qt.NoButton))
    assert paths.hover_handle == 1
    QTest.mousePress(view, Qt.LeftButton, pos=start)
    assert paths.dragging == 1
    QTest.mouseRelease(view, Qt.LeftButton, pos=sky)
    assert paths.dragging is None
    assert paths.pending[1] == pytest.approx(POINTS[1], abs=3)
    assert paths.hover_handle is None
    assert view._feature_overlays.path_active_index is None
    assert flat_map.history.labels == ()


@pytest.fixture
def gl_window(make_window, monkeypatch, flat_map, app):
    from tededit.ui import main_window
    from test_ui_d3d_wiring import CpuGL
    monkeypatch.setattr(main_window, "create_terrain_view", CpuGL)
    window = make_window()
    monkeypatch.setattr(window, "_check_terrain_context", lambda: None)
    window.show_document(flat_map)
    window.view_host.show_workspace("3d")
    app.processEvents()
    assert window.terrain_view is not None, window.renderer_failure
    window.terrain_view.camera = EditorCamera((320, 320, 0), 80, 0, 900)
    yield window
    window._retire_terrain_input()
    if window.terrain_view is not None:
        window.terrain_view.cleanup()


def test_gl_view_gets_the_overlay(gl_window):
    window = gl_window
    paths = window.controllers.paths
    use(window, "Path")
    for x, y in POINTS[:2]:
        QTest.mouseClick(window.terrain_view, Qt.LeftButton, Qt.NoModifier, pixel(window, x, y))
    assert len(paths.pending) == 2
    assert window.terrain_view._feature_overlays.path is paths.overlay() is not None
    rows = window.terrain_view.feature_overlay_vertices()
    # The GL view's rows carry the colour as RGB floats.
    rgb = np.array([(overlays.PATH_CURVE >> s & 0xFF) / 255 for s in (16, 8, 0)], dtype=np.float32)
    assert np.isclose(rows[:, 3:6], rgb, atol=1e-3).all(axis=1).any()


@pytest.mark.parametrize("shell", ["legacy"])
def test_focus_loss_mid_drag_reverts(shape_window, flat_map):
    window, doc, paths = shape_window, flat_map, shape_window.controllers.paths
    use(window, "Path")
    carve(window)
    for x, y in POINTS:
        click(window, x, y)
    key(window, Qt.Key_Return)
    stored = doc.sidecar.paths[0].points
    view = window.terrain_view
    handle = pixel(window, *stored[1])
    view.input.move(mouse_move(handle.x(), handle.y(), Qt.NoButton))
    assert paths.hover_handle == 1
    QTest.mousePress(view, Qt.LeftButton, Qt.NoModifier, handle)
    moved = pixel(window, stored[1][0], stored[1][1] + 80)
    view.input.move(mouse_move(moved.x(), moved.y(), Qt.LeftButton))
    assert paths.dragging == 1
    view.input.focus_out()
    assert doc.sidecar.paths[0].points == stored and doc.history.labels == ("Apply path",)
    assert view.input._path_action is None and paths.dragging is None
    assert paths.overlay().points == stored


@pytest.mark.parametrize("shell", ["legacy"])
def test_legacy_path_group_follows_the_kind(
    shape_window: MainWindow, flat_map: MapDocument, app: QApplication,
) -> None:
    window = shape_window
    dock, paths = window.tools_dock, window.controllers.paths
    dock.show()
    app.processEvents()
    group = dock.findChild(QWidget, "pathGroup")
    assert group is dock.path_box
    use(window, "Raise")
    assert not group.isVisibleTo(dock)
    dock.buttons["Path"].click()
    assert window.controllers.tool() == "Path" and group.isVisibleTo(dock)
    assert dock.path_list.isVisibleTo(dock)
    corridor = ("paths.width", "paths.grade", "paths.carve", "paths.texture", "paths.passability")
    cliff = ("paths.height", "paths.face_width", "paths.side", "paths.impassable")
    assert all(dock.path_controls[k].isVisibleTo(dock) for k in corridor)
    assert not any(dock.path_controls[k].isVisibleTo(dock) for k in cliff)
    assert paths.set("kind", "Cliff")
    assert not any(dock.path_controls[k].isVisibleTo(dock) for k in corridor)
    assert all(dock.path_controls[k].isVisibleTo(dock) for k in cliff)
    assert paths.set("kind", "Corridor")
    assert all(dock.path_controls[k].isVisibleTo(dock) for k in corridor)
    assert {"paths.apply", "paths.cancel"} <= set(dock.path_buttons)


@pytest.mark.parametrize("shell", ["modern"])
def test_modern_page_has_the_list_and_commands(shape_window, flat_map, app):
    window = shape_window
    hub, shell = window.controllers, window.shell
    assert hub.height.set("operation", "Path") and hub.tool() == "Path"
    app.processEvents()
    assert shell.right_panel.controller_id == "paths"
    from tededit.ui.path_list import PathList
    lists = shell.right_panel.findChildren(PathList)
    assert len(lists) == 1
    buttons = {b.objectName(): b for b in lists[0].findChildren(QPushButton)}
    assert {"paths.new", "paths.store", "paths.delete"} <= set(buttons)
    for x, y in POINTS[:2]:
        assert hub.paths.add_point(x, y)
    app.processEvents()
    assert buttons["paths.store"].isEnabled()
    buttons["paths.store"].click()
    assert window.document.sidecar.paths[0].name == "Path 1"
    applies = [b for b in shell.right_panel.findChildren(QPushButton, "paths.apply")]
    assert applies
    app.processEvents()
    assert buttons["paths.delete"].isEnabled()
    buttons["paths.delete"].click()
    assert window.document.sidecar.paths == ()
    buttons["paths.new"].click()


@pytest.mark.parametrize("shell", ["legacy"])
def test_list_edit_renames(shape_window, flat_map, app):
    window, doc, paths = shape_window, flat_map, shape_window.controllers.paths
    use(window, "Path")
    for x, y in POINTS[:2]:
        assert paths.add_point(x, y)
    assert paths.store()
    app.processEvents()
    rows = window.tools_dock.path_list.rows
    assert rows.count() == 1 and rows.item(0).text().startswith("Path 1: 2 points")
    rows.item(0).setText("River A")
    assert doc.history.labels[-1] == "Rename path" and doc.sidecar.paths[0].name == "River A"
    app.processEvents()
    assert rows.item(0).text().startswith("River A: ")
    rows.item(0).setText("")
    assert doc.history.labels[-1] == "Rename path" and doc.sidecar.paths[0].name == "River A"
    assert rows.item(0).text().startswith("River A: ")


@pytest.mark.parametrize("shell", ["legacy"])
def test_read_only_and_space_maps_disable_path_with_reason(make_window, read_only_map, app, shell):
    from test_ui_shells import FakeTerrainView  # noqa: F401
    window = make_window()
    for doc in (read_only_map, MapDocument.from_bytes(object_map_space())):
        window.show_document(doc)
        app.processEvents()
        session = window.controllers.session_controller
        choice = next(c for c in session.choices("tool") if c.value == "Path")
        assert not choice.enabled and choice.reason == SHAPE_UNAVAILABLE
        assert not session.set("tool", "Path")
        button = window.tools_dock.buttons["Path"]
        assert not button.isEnabled() and button.toolTip() == SHAPE_UNAVAILABLE
        assert window.controllers.registry.state("paths.apply").enabled is False
