"""Offscreen cinematic dock, selections, overlay and 3D camera wiring."""

import os
from types import SimpleNamespace

os.environ["QT_QPA_PLATFORM"] = "offscreen"

import pytest

pytest.importorskip("PySide6")
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QComboBox, QDoubleSpinBox, QFileDialog

from tededit.cinematic import CinematicDocument, codec
from tededit.cinematic_eval import evaluate
from tededit.ui.cinematics import CinematicsDock
from test_ui_editor import app, window
from test_objects import object_map


def load(window, object_map):
    doc, _ = object_map
    window.show_document(doc)
    dock = window.cinematics_dock
    dock.new_cinematic()
    return dock, doc


def test_dock_builds_add_edit_undo_redo_and_overlay(window, app, object_map):
    dock, _ = load(window, object_map)
    assert isinstance(dock, CinematicsDock)
    assert not dock.link_button.isEnabled()
    QTest.mouseClick(dock.add_button, Qt.MouseButton.LeftButton)
    assert len(dock.document.slot(0).records) == dock.table.rowCount() == 1
    column = dock.columns.index(("position", 0))
    field = dock.table.cellWidget(0, column)
    assert isinstance(field, QDoubleSpinBox)
    field.setValue(40.)
    field.editingFinished.emit()
    assert dock.document.key(0, 0).position[0] == 40.
    transition = dock.table.cellWidget(0, dock.columns.index(("transition", None)))
    assert isinstance(transition, QComboBox)
    transition.setCurrentIndex(0)
    assert dock.document.key(0, 0).transition == 0
    dock.timeline.setValue(100)
    dock.add_key()
    assert len(window.view.cinematic_key_markers) == 2
    dock.undo()
    assert len(window.view.cinematic_key_markers) == 1
    dock.redo()
    assert len(window.view.cinematic_key_markers) == 2
    dock.tracks.setCurrentIndex(dock.tracks.findData(1))
    dock.add_key()
    assert len(window.view.cinematic_key_markers) == 3
    # Camera path + target path + 3 keys + current eye + sight line.
    assert len(window.view.cinematic_items) == 7
    dock.delete_key()
    assert len(window.view.cinematic_key_markers) == 2
    dock.set_document(None)
    assert not window.view.cinematic_items


def test_link_only_with_one_selected_map_object_and_unlink(window, app, object_map):
    dock, doc = load(window, object_map)
    dock.add_key()
    dock.edit_field(0, "position", (40., 30., 80.))
    assert not dock.link_button.isEnabled()
    window._set_selection({11})
    assert dock.link_button.isEnabled()
    QTest.mouseClick(dock.link_button, Qt.MouseButton.LeftButton)
    assert dock.document.key(0, 0).index == 11
    assert dock.resolver(11) == (doc.object(11).position, doc.object(11).rotation[2])
    assert dock.unlink_button.isEnabled()
    window._set_selection({11, 12})
    assert not dock.link_button.isEnabled()
    QTest.mouseClick(dock.unlink_button, Qt.MouseButton.LeftButton)
    assert dock.document.key(0, 0).index == -1
    assert dock.document.key(0, 0).position == (40., 30., 80.)
    dock.set_document(None)


def test_selected_link_re_evaluates_after_object_move(window, app, object_map):
    dock, doc = load(window, object_map)
    dock.add_key()
    dock.edit_field(0, "position", (40., 30., 80.))
    window._set_selection({11})
    dock.link_key()
    before = window.view.cinematic_key_markers[0].pos()
    doc.move_object(11, 40., 20., keep_z=True)
    after = window.view.cinematic_key_markers[0].pos()
    assert after.x()-before.x() == pytest.approx(1.)  # 20 world units per grid cell.
    dock.set_document(None)


def test_file_actions_last_folder_fields_and_opaque_rows(window, app, object_map, tmp_path, monkeypatch):
    dock, doc = load(window, object_map)
    assert dock.folder() == str(doc.path.parent)
    dock.add_key()
    path = tmp_path / "movie.tec"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *args: (str(path), ""))
    assert dock.save_as()
    assert path.is_file() and not dock.document.dirty
    dock.new_cinematic()
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *args: (str(path), ""))
    dock.choose_open()
    assert len(dock.document.slot(0).records) == 1
    assert window.settings.value("cinematicFolder") == str(tmp_path)
    k = codec()
    tec = k.new_tec(shake=[k.ShakeKey()], fog=[k.PositionKey()], camera=[k.RawRecord(9, b"opaque")])
    tec.slots.append(k.Slot(99, True, [k.RawRecord(9, b"unknown")]))
    dock.set_document(CinematicDocument(tec))
    assert dock.table.cellWidget(0, 0) is None and not dock.delete_button.isEnabled()
    dock.tracks.setCurrentIndex(dock.tracks.findData(6))
    assert set(dock.columns) == {(field, None) for field in ("frame", "duration", "frequency", "up_down", "left_right", "ease_out", "ease_in")}
    dock.tracks.setCurrentIndex(dock.tracks.findData(8))
    assert ("vector3", 0) in dock.columns and ("flag", None) in dock.columns
    dock.tracks.setCurrentIndex(dock.tracks.findData(99))
    assert not dock.add_button.isEnabled() and not dock.delete_button.isEnabled()
    dock.set_document(None)


def test_timeline_updates_3d_camera_fov_roll_and_restores_orbit(window, app, object_map):
    dock, _ = load(window, object_map)
    k = codec()
    dock.set_document(CinematicDocument(k.new_tec(
        camera=[k.PositionKey(position=(0., -10., 10.)), k.PositionKey(frame=100, position=(40., -10., 10.))],
        target=[k.PositionKey()], fov=[k.ScalarKey(value=40.), k.ScalarKey(frame=100, value=80.)],
        roll=[k.ScalarKey(value=0.), k.ScalarKey(frame=100, value=90.)])))
    samples = []
    window.terrain_view = SimpleNamespace(set_cinematic_camera=samples.append)
    dock.look_through.setChecked(True)
    assert samples[-1] == evaluate(dock.document, 0)
    dock.timeline.setValue(50)
    assert samples[-1].camera == (20., -10., 10.)
    assert samples[-1].fov == 60. and samples[-1].roll == 45.
    dock.look_through.setChecked(False)
    assert samples[-1] is None
    window.terrain_view = None
    dock.set_document(None)


def test_projection_uses_position_target_fov_roll_without_gl():
    import numpy as np
    from tededit.ui.terrain3d import Terrain3DView
    from tededit.cinematic_eval import CinematicSample
    sample = CinematicSample((0., -10., 0.), (0., 0., 0.), 90., 0.)
    view = SimpleNamespace(_cinematic_camera=sample, _target=np.zeros(3), _radius=20.,
                           _distance=100., width=lambda: 100, height=lambda: 100,
                           _camera_basis=lambda: (np.array([0., -1., 0.]), np.array([1., 0., 0.]), np.array([0., 0., 1.])))
    mvp = Terrain3DView._mvp(view).T
    center = mvp @ np.array([0., 0., 0., 1.])
    assert center[0] == 0 and center[1] == 0 and center[3] == 10.
    right = mvp @ np.array([10., 0., 0., 1.])
    assert right[0]/right[3] == pytest.approx(1.)  # 90-degree FOV.
    view._cinematic_camera = CinematicSample(sample.camera, sample.target, 90., 90.)
    rolled = Terrain3DView._mvp(view).T @ np.array([10., 0., 0., 1.])
    assert rolled[0] == pytest.approx(0., abs=1e-6)
    assert rolled[1]/rolled[3] == pytest.approx(-1.)
