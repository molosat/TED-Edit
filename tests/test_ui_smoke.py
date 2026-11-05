import os
from pathlib import Path
from types import SimpleNamespace

os.environ["QT_QPA_PLATFORM"] = "offscreen"

import numpy as np
import pytest

pytest.importorskip("PySide6", reason="PySide6 is unavailable; offscreen UI tests require Qt")
from PySide6.QtCore import QMimeData, QPoint, QPointF, QSettings, Qt, QUrl
from PySide6.QtGui import QDragEnterEvent, QDropEvent, QMouseEvent, QWheelEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QLabel, QMessageBox

from tededit.model import MapModel, ObjectInfo
from tededit.ui import main_window
from tededit.ui.main_window import MainWindow


@pytest.fixture
def app():
    return QApplication.instance() or QApplication([])


@pytest.mark.parametrize("frozen", [False, True])
def test_help_about_action(app, monkeypatch, tmp_path, frozen):
    import sys
    from PySide6.QtCore import QTimer

    monkeypatch.setattr(sys, "frozen", frozen, raising=False)
    monkeypatch.setattr(sys, "_MEIPASS", str(tmp_path), raising=False)
    monkeypatch.setattr(main_window, "version", lambda name: "0.1.0")
    monkeypatch.setattr(main_window.kernel, "locate_kernel", lambda: tmp_path)
    (tmp_path / "kernel").mkdir()
    (tmp_path / "kernel" / "KERNEL_VERSION").write_text("test-commit\n", encoding="utf-8")
    window = MainWindow()
    messages = []

    def dismiss():
        dialog = QApplication.activeModalWidget()
        if isinstance(dialog, QMessageBox):
            messages.append(dialog.text())
            dialog.accept()

    timer = QTimer()
    timer.timeout.connect(dismiss)
    timer.start(10)
    try:
        help_menu = next(action.menu() for action in window.menuBar().actions()
                         if action.text() == "&Help")
        assert window.about_action in help_menu.actions()
        window.about_action.trigger()
        assert "TED-Edit 0.1.0" in messages[0]
        assert ("Bundled kernel version: test-commit" if frozen else
                f"Kernel path: {tmp_path}") in messages[0]
    finally:
        timer.stop()
        window.close()


@pytest.fixture(autouse=True)
def isolated_settings(monkeypatch, tmp_path):
    settings = QSettings(str(tmp_path / "ui.ini"), QSettings.Format.IniFormat)
    monkeypatch.setattr(main_window, "QSettings", lambda *args: settings)
    monkeypatch.setattr(main_window, "find_game_roots", lambda: [])


def synthetic_model():
    shape = (12, 16)
    return MapModel(
        Path("synthetic.ted"), 16, 12,
        np.arange(192, dtype=np.float32).reshape(shape),
        np.ones(shape, dtype=np.uint8), np.full(shape, 128, dtype=np.uint8),
        np.full(shape, 0x20, dtype=np.uint16), tuple(f"texture{i}" for i in range(16)),
        (ObjectInfo(7, 0xABCD, (40, 60, 5), (0, 0, 90), True),
         ObjectInfo(8, 0x1234, (80, 20, 0), (0, 0, 0), False)),
    )


def test_viewer_layers_readout_and_selection(app):
    window = MainWindow()
    window.show()
    window.show_model(synthetic_model())
    app.processEvents()
    assert "synthetic.ted" in window.windowTitle()
    assert len(window.view.markers) == 2
    assert window.view._raster.pixmap().size().width() == 16
    assert window.view._raster.pixmap().size().height() == 12
    for key, check in window.layers_dock.checkboxes.items():
        if key in ("decals", "tracks", "zones"):
            assert not check.isEnabled()  # absent in this viewer-only fixture
            continue
        if key == "symmetry":
            assert not check.isEnabled()  # M6: needs a live mirror mode; the mirror is Off here
            continue
        if key == "arrival":
            assert not check.isEnabled()  # M9: the arrival lines are for space maps only
            continue
        assert check.isEnabled()
        check.setChecked(False)
        assert not window.layers_dock.state(key)[0]
        window.layers_dock.sliders[key].setValue(45)
        check.setChecked(True)
        assert window.layers_dock.state(key) == (True, 0.45)
    window.layers_dock.elevation.setChecked(True)
    position = window.view.mapFromScene(window.view.grid_to_scene(2, 3))
    event = QMouseEvent(QMouseEvent.Type.MouseMove, QPointF(position), QPointF(position),
                        Qt.MouseButton.NoButton, Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier)
    QApplication.sendEvent(window.view.viewport(), event)
    readout = window.statusBar().findChild(QLabel, "classicContextPane").toolTip()          # Legacy's context pane (the recorded test results)
    assert "grid 2 3" in readout
    assert "height 50.000" in readout
    assert "layer 1 texture1" in readout
    assert "passability 0x20 Water" in readout
    window.objects_dock.table.selectRow(0)
    app.processEvents()
    assert window.view.markers[0].isSelected()
    assert window.objects_dock.table.item(0, 1).text() == "0x0000ABCD"
    assert window.objects_dock.table.item(0, 5).text() == "Yes"
    center = window.view.mapToScene(window.view.viewport().rect().center())
    assert abs(center.x() - 2) < 0.2 and abs(center.y() + 3) < 0.2
    window.view.markers[1].setSelected(True)
    window.view.markers[0].setSelected(False)
    assert window.objects_dock.table.currentRow() == 1
    window.close()


def test_space_canvas_and_failed_layers(app):
    error = "structure-ambiguous: No heightfield"
    model = MapModel(Path("space.ted"), 0, 0, None, None, None, None,
                     objects=(ObjectInfo(3, 0x123, (-400, 800, 0), (0, 0, 0), False),),
                     errors={key: error for key in ("height", "texture", "light", "passability")},
                     kind="space-or-flat")
    window = MainWindow()
    window.show_model(model)
    for key in model.errors:
        assert not window.layers_dock.checkboxes[key].isEnabled()
        assert error in window.layers_dock.checkboxes[key].toolTip()
    assert window.layers_dock.checkboxes["objects"].isEnabled()
    assert window.view.sceneRect().contains(window.view.markers[0].pos())
    assert "neutral canvas" in window.layers_dock.notice.text()
    window.update_readout(-20, 40)
    assert "world -400.0 800.0" in window.statusBar().findChild(QLabel, "classicContextPane").toolTip()
    window.close()


def test_load_failure_dialog(app, monkeypatch, tmp_path):
    messages = []
    monkeypatch.setattr(QMessageBox, "critical", lambda *args: messages.append(args[2]))
    monkeypatch.setenv("TEDEDIT_FORMAT_DIR", str(tmp_path))
    window = MainWindow()
    assert not window.open_map(tmp_path / "missing.ted")
    assert "KernelNotFound" in messages[0]
    assert window.model is None
    window.close()


def test_cursor_zoom_and_drag_pan(app):
    window = MainWindow()
    window.show()
    window.show_model(synthetic_model())
    app.processEvents()
    view = window.view
    point = view.viewport().rect().center() + QPoint(50, 30)
    before = view.mapToScene(point)
    scale = view.transform().m11()
    wheel = QWheelEvent(QPointF(point), QPointF(point), QPoint(), QPoint(0, 120),
                        Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier,
                        Qt.ScrollPhase.NoScrollPhase, False)
    QApplication.sendEvent(view.viewport(), wheel)
    assert view.transform().m11() > scale
    after = view.mapToScene(point)
    assert abs(after.x() - before.x()) < 0.1 and abs(after.y() - before.y()) < 0.1
    for button in (Qt.MouseButton.MiddleButton, Qt.MouseButton.RightButton):
        old = view.mapToScene(point)
        QTest.mousePress(view.viewport(), button, pos=point)
        QTest.mouseMove(view.viewport(), point + QPoint(30, 20))
        QTest.mouseRelease(view.viewport(), button, pos=point + QPoint(30, 20))
        moved = view.mapToScene(point)
        assert moved.x() < old.x() and moved.y() < old.y()
    zoomed_scale = view.transform().m11()
    QTest.keyClick(view, Qt.Key.Key_F)
    assert view.transform().m11() < zoomed_scale
    window.close()


def test_open_recent_files_partial_errors_and_drop(app, monkeypatch, tmp_path):
    from editing_helpers import make_editable_map
    settings = QSettings(str(tmp_path / "settings.ini"), QSettings.Format.IniFormat)
    monkeypatch.setattr(main_window, "QSettings", lambda *args: settings)
    calls = []
    model = synthetic_model()
    model.errors["passability"] = "structure-ambiguous: synthetic failure"
    document = SimpleNamespace(to_model=lambda: model, callbacks=[], lighting_stale=False, settings_editable=False,
                               editable=False, heights=model.heights, layer_names=model.layer_names,
                               decals=model.decals, tracks=model.tracks, zones=model.zones,
                               preview_bytes=make_editable_map(tmp_path, np.zeros((12, 16), np.int16)).preview_bytes,
                               path=model.path, dirty=False, can_undo=False, can_redo=False,
                               history=SimpleNamespace(stroke=None, undo_label=None, redo_label=None))
    monkeypatch.setattr(main_window.MapDocument, "open", lambda path: calls.append(Path(path)) or document)
    monkeypatch.setattr(main_window.kernel, "known_passability_codes", lambda: {})
    monkeypatch.setattr(QMessageBox, "warning", lambda *args: pytest.fail("partial load must not block"))
    window = MainWindow()
    path = tmp_path / "opened.ted"
    assert window.open_map(path)
    assert "structure-ambiguous" in window.statusBar().currentMessage()
    assert not window.layers_dock.checkboxes["passability"].isEnabled()
    assert window.layers_dock.checkboxes["height"].isEnabled()
    assert window._recent_paths() == [str(path.resolve())]
    window.recent_menu.actions()[0].trigger()
    assert len(calls) == 2 and window._recent_paths() == [str(path.resolve())]
    mime = QMimeData()
    drop_path = tmp_path / "dropped.TED"
    mime.setUrls([QUrl.fromLocalFile(str(drop_path))])
    drag = QDragEnterEvent(QPointF(10, 10), Qt.DropAction.CopyAction, mime,
                           Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier)
    window.dragEnterEvent(drag)
    assert drag.isAccepted()
    drop = QDropEvent(QPointF(10, 10), Qt.DropAction.CopyAction, mime,
                      Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier)
    window.dropEvent(drop)
    assert drop.isAccepted() and calls[-1] == drop_path
    assert window._recent_paths()[0] == str(drop_path.resolve())
    mime.setUrls([QUrl.fromLocalFile(str(tmp_path / "other.txt"))])
    rejected = QDragEnterEvent(QPointF(10, 10), Qt.DropAction.CopyAction, mime,
                               Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier)
    window.dragEnterEvent(rejected)
    assert not rejected.isAccepted()
    window.close()


def test_default_visibility_and_type_name_filter(app):
    window = MainWindow()
    window.show_model(synthetic_model())
    # Water and Shadows follow the editor's View Water and View Shadows, on in
    # every traced frame (pass42, pass46); Soft Shadows is off (pass46).
    # Heat is on and Bloom off, the editor's View defaults (pass47). Fog is
    # View Fog, on until toggled (pass49). Particles are always drawn by the
    # editor, which has no switch (pass53). Protect regions (TED-Edit's own,
    # Phase 8 X1) are drawn until hidden, and so is a reference image (X8).
    assert {key for key in window.layers_dock.checkboxes if window.layers_dock.state(key)[0]} == {
        "height", "texture", "objects", "water", "shadows", "heat", "fog", "particles", "protect", "reference"}
    window.set_type_names({0xABCD: "Stormtrooper"})
    assert window.objects_dock.table.horizontalHeaderItem(1).text() == "Type"
    assert window.objects_dock.table.item(0, 1).text() == "Stormtrooper"
    assert window.objects_dock.table.item(0, 1).toolTip() == "0x0000ABCD"
    assert window.objects_dock.table.item(1, 1).text() == "0x00001234"
    assert "Stormtrooper" in window.view.markers[0].toolTip()
    window.objects_dock.filter.setText("STORM")
    assert not window.objects_dock.table.isRowHidden(0)
    assert window.objects_dock.table.isRowHidden(1)
    window.close()


def test_3d_context_failure_is_a_message(app, monkeypatch):
    def unavailable(parent):
        raise RuntimeError("simulated OpenGL 3.3 failure")
    monkeypatch.setattr(main_window, "create_terrain_view", unavailable)
    window = MainWindow()
    window.show_model(synthetic_model())
    assert window.tabs.tabText(0) == "3D View" and window.tabs.tabText(1) == "2D Map"   # 3D first (LC-D13)
    window.view_host.show_workspace("3d")
    assert window.terrain_view is None
    assert "simulated OpenGL 3.3 failure" in window.view_host.page("3d").text()
    assert window.view._raster.pixmap().width() == 16
    window.close()


def test_object_heading_ticks_follow_world_directions(app):
    from dataclasses import replace
    from tededit.ui.map_view import MapView
    model = synthetic_model()
    view = MapView()
    # Heading 0 faces +y, counter-clockwise (Phase 7 verification criteria; scene y is -y).
    for heading, expected in ((0, (0, -11)), (90, (-11, 0)),
                              (180, (0, 11)), (270, (11, 0))):
        obj = replace(model.objects[0], rotation=(0, 0, heading))
        view.show_model(replace(model, objects=(obj,)))
        marker = view.markers[0]
        assert marker.pos() == QPointF(2, -3)
        path = marker.path()
        tip = path.elementAt(path.elementCount() - 1)
        assert (tip.x, tip.y) == pytest.approx(expected)
    view.close()
