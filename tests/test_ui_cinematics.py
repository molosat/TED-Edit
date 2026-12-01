"""Offscreen cinematic dock, selections, overlay and 3D camera wiring."""

import os
from collections.abc import Callable
from types import SimpleNamespace

os.environ["QT_QPA_PLATFORM"] = "offscreen"

import pytest

pytest.importorskip("PySide6")
from PySide6.QtCore import QPoint, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QComboBox, QDoubleSpinBox, QFileDialog, QPushButton, QSpinBox

from tededit.cinematic import CinematicDocument, codec
from tededit.document import MapDocument
from tededit.cinematic_eval import evaluate
from tededit.ui.cinematics import CinematicsDock, CinematicsEditor
from tededit.ui.events_dock import EventsEditor
from tededit.ui.classic.cinematic import CinematicTracks
from tededit.ui.main_window import MainWindow
from test_ui_editor import app, window
from test_objects import object_map
from test_cinematic_actors import actor_data
from tededit.cinematic_eval import resolve_position
from tededit.cinematic_actors import CinematicActors
from tededit.replay import ReplayDocument
from tededit.ui.theme import apply_theme, unthemed_widgets
from test_ui_interface_switch import switch
from test_ui_shells import fake_3d, make_window  # noqa: F401

MINIMUM_SEQUENCE_WINDOW_PX = (1024, 768)


@pytest.mark.parametrize("kind", ["cinematic", "replay"])
@pytest.mark.parametrize("variant", ["dark", "light"])
def test_sequence_list_edit_follows_document(
    make_window: Callable[[], MainWindow], app: QApplication, kind: str, variant: str,
    object_map: tuple[MapDocument, bytes], monkeypatch: pytest.MonkeyPatch,
) -> None:
    window = make_window()
    window.show_document(object_map[0])
    assert switch(window, app, "modern")[0]
    window.resize(*MINIMUM_SEQUENCE_WINDOW_PX)
    panel = window.shell.right_panel
    is_cinematic = kind == "cinematic"
    family = "cinematics" if is_cinematic else "events"
    panel.focus_details(family, f"{family}.{'keys' if is_cinematic else 'entries'}")
    editor = panel.findChild(CinematicsEditor if is_cinematic else EventsEditor)
    assert editor.empty_state.isVisible() and not editor.table.isVisible()
    actions = {button.text(): button for button in editor.empty_state.findChildren(QPushButton)}
    invoked: list[str] = []

    def dispatch(command_id: str, **options: object) -> bool:
        invoked.append(command_id)
        return True

    with monkeypatch.context() as patched:
        patched.setattr(window.controllers.registry, "run", dispatch)
        actions[f"Open {kind}"].click()
    assert invoked == [f"{kind}.open"]
    actions[f"Create {kind}"].click()
    document = editor.document
    assert document is window.session.document(kind)
    if is_cinematic:
        document.add_key(editor.slot_id, 1)
        document.add_key(editor.slot_id, 10)
    else:
        document.add_entry("Move", 1, 0, [])
        document.add_entry("Move", 10, 0, [])
    editor.table.selectRow(1)
    apply_theme(panel, variant)
    app.processEvents()
    assert panel.scroll.horizontalScrollBar().maximum() == 0
    assert [editor.table.horizontalHeaderItem(column).text() for column in range(editor.table.columnCount())] == ["Frame", "Summary"]
    spin = editor.findChild(QSpinBox, "selectedKeyFrame") if is_cinematic else editor.current_frame
    assert spin.value() == 10 and not unthemed_widgets(editor)
    assert editor.add_button.mapTo(editor, QPoint()).y() < spin.mapTo(editor, QPoint()).y()
    spin.setFocus()
    spin.selectAll()
    QTest.keyClicks(spin, "12")
    QTest.keyClick(spin, Qt.Key.Key_Return)
    assert editor.table.item(1, 0).text() == "12"
    window.shell.activate_entry("Height")
    panel.focus_details(family)
    assert editor.table.currentRow() == 1 and spin.value() == 12
    editor.undo_button.click()
    assert editor.table.item(1, 0).text() == "10"
    replacement = CinematicDocument(codec().new_tec(camera=[codec().PositionKey(frame=1)])) if is_cinematic else ReplayDocument.new("other.ted")
    editor.set_document(replacement)
    assert editor.document is replacement and editor.table.rowCount() == (1 if is_cinematic else 0)
    if is_cinematic:
        assert document.key(editor.slot_id, 1).frame == 10
    else:
        assert document.entry(1).frame == 10


def load(window, object_map):
    doc, _ = object_map
    window.show_document(doc)
    dock = window.cinematics_dock
    dock.show()
    QApplication.processEvents()
    dock.new_cinematic()
    return dock, doc


@pytest.mark.parametrize("bone", ["MuzzleA_00", "MuzzleA_01", "OtherBone"])
def test_actor_replay_state_offset_latest_start_end_and_checkbox(app, bone):
    dock = CinematicsDock()
    obj = SimpleNamespace(position=(10., 20., 30.), rotation=(0., 0., 90.), type_crc=123)
    dock.set_map_document(SimpleNamespace(object=lambda oid: obj, kind="land", selection=set()))
    replay = ReplayDocument.new("synthetic.ted")
    provider = CinematicActors(actor_data(bone))
    dock.set_actor_context(replay_document=replay, actor_provider=provider, names={123: "ACTOR"})
    key = codec().PositionKey(index=11, frame=200, vector3=(4., 5., 6.))
    dock.set_document(CinematicDocument(codec().new_tec(camera=[key])))
    dock.current_frame.setValue(11)
    assert dock.sample().camera == pytest.approx((5., 24., 36.))  # no Animation
    replay.add_entry("Animation", 5, 0, [99])  # another object does not start this actor
    replay.add_entry("Animation", 12, 0, [11])  # future entry is ignored
    assert dock.sample().camera == pytest.approx((5., 24., 36.))
    replay.add_entry("Animation", 10, 0, [11])
    expected = (14., 25., 36.) if bone == "OtherBone" else (14., 30., 36.)
    assert dock.sample().camera == pytest.approx(expected)
    # Even a key stored at frame 200 resolves against the current frame 11.
    assert resolve_position(key, dock.resolver) == pytest.approx(expected)
    assert (bone in dock.actor_note.text() and "LAND_CINEMATIC_00.ALA" in dock.actor_note.text()
            if bone != "OtherBone" else "using object position" in dock.actor_note.text())
    assert dock.preview_actor_animations.isChecked()
    dock.preview_actor_animations.setChecked(False)
    assert dock.sample().camera == pytest.approx((5., 24., 36.))
    assert dock.actor_note.text() == ""
    dock.preview_actor_animations.setChecked(True)
    # The entry at 12 supersedes the earlier clip, even though that clip has ended.
    dock.current_frame.setValue(14)
    assert dock.sample().camera == pytest.approx((14., 25., 36.) if bone == "OtherBone" else (14., 32., 36.))
    dock.current_frame.setValue(16)
    assert dock.sample().camera == pytest.approx((14., 25., 36.) if bone == "OtherBone" else (14., 32., 36.))
    assert dock.actor_note.text()
    dock.set_document(None)
    dock.close()


def test_main_window_actor_context_replay_changes_frame_and_missing_data(window, app, object_map, monkeypatch):
    dock, doc = load(window, object_map)
    window.game_data = actor_data()
    window.set_type_names({doc.object(11).type_crc: "ACTOR"})
    dock.set_document(CinematicDocument(codec().new_tec(camera=[codec().PositionKey(index=11, vector3=(4., 5., 6.))])))
    window.events_dock.new_replay()
    replay = window.events_dock.document
    assert dock.actor_provider is not None and dock.replay_document is replay
    dock.current_frame.setValue(11)
    before = dock.sample().camera
    replay.add_entry("Animation", 10, 0, [11])
    assert dock.sample().camera != before
    assert "MuzzleA_00" in dock.actor_note.text()
    marker = window.view.cinematic_key_markers[0].pos()
    from tededit.raster import world_to_grid
    assert marker == window.view.grid_to_scene(*world_to_grid(*dock.sample().camera[:2]))
    calls = []
    original = window._update_cinematic
    def refresh(*args):
        calls.append(True)
        original(*args)
    monkeypatch.setattr(window, "_update_cinematic", refresh)
    window.events_dock.current_frame.setValue(22)
    assert calls  # replay-frame changes also refresh the cinematic view
    replay.set_entry_field(0, "frame", 20)
    assert dock.sample().camera == pytest.approx(before)
    replay.set_entry_field(0, "frame", 10)
    del window.game_data.files["DATA/ART/MODELS/LAND.ALO"]
    # A new data object invalidates the parsed asset cache.
    from test_cinematic_actors import FakeGameData
    window.game_data = FakeGameData(window.game_data.files)
    window._update_cinematic()
    assert "LAND.ALO" in dock.actor_note.text() and "Cannot load" in dock.actor_note.text()
    assert dock.sample().camera == pytest.approx(before)
    window.set_game_folder(None)
    assert dock.actor_provider is None
    assert "no game data" in dock.actor_note.text()
    dock.set_document(None)
    window.events_dock.set_document(None)


def test_dock_builds_add_edit_undo_redo_and_overlay(window, app, object_map):
    dock, _ = load(window, object_map)
    assert isinstance(dock.ensure_built(), CinematicsDock)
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


def test_map_overlay_keeps_its_path_items_while_the_frame_moves(window, app, object_map):
    """Playback redraws every tick: the paths and key markers stay the same
    items and only the current eye moves; an edit rebuilds them."""
    from tededit.raster import world_to_grid
    dock, _ = load(window, object_map)
    dock.timeline.setValue(0)
    dock.add_key()
    dock.edit_field(0, "position", (40., 30., 80.))
    dock.timeline.setValue(200)
    dock.add_key()
    dock.edit_field(1, "position", (400., 300., 80.))
    view = window.view
    paths = [item for item in view.cinematic_items if item not in view.cinematic_key_markers]
    statics = view.cinematic_items[:3]          # camera path, then its two keys
    assert statics[1:] == view.cinematic_key_markers and len(view.cinematic_items) == 5   # + eye, sight
    eye = view.cinematic_items[3:]
    for frame in (50, 100, 150):
        dock.timeline.setValue(frame)
        assert view.cinematic_items[:3] == statics and view.cinematic_items[3:] == eye
        camera = evaluate(dock.document, frame, dock.resolver).camera
        assert eye[0].pos() == view.grid_to_scene(*world_to_grid(*camera[:2]))
    dock.edit_field(1, "position", (500., 300., 80.))     # an edit resamples the path at once
    assert view.cinematic_items[0] is not paths[0] and len(view.cinematic_items) == 5
    key = view.cinematic_key_markers[1].pos()
    assert key == view.grid_to_scene(*world_to_grid(500., 300.))
    dock.set_document(None)
    assert not view.cinematic_items


def test_link_only_with_one_selected_map_object_and_unlink(window, app, object_map):
    dock, doc = load(window, object_map)
    dock.add_key()
    dock.edit_field(0, "position", (40., 30., 80.))
    assert not dock.link_button.isEnabled()
    window._set_selection({11})
    window.flush_chrome()
    assert dock.link_button.isEnabled()
    QTest.mouseClick(dock.link_button, Qt.MouseButton.LeftButton)
    assert dock.document.key(0, 0).index == 11
    assert dock.resolver(11) == (doc.object(11).position, doc.object(11).rotation[2])
    assert dock.unlink_button.isEnabled()
    window._set_selection({11, 12})
    window.flush_chrome()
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
    window.flush_chrome()
    dock.link_key()
    before = window.view.cinematic_key_markers[0].pos()
    doc.move_object(11, 40., 20., keep_z=True)
    window.flush_chrome()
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


@pytest.mark.parametrize("camera", [(0., -10., 10.), (0., 0., 0.)])
def test_camera_only_look_through_reaches_terrain_view(window, app, object_map, camera):
    from tededit.ui.terrain3d import Terrain3DView
    dock, _ = load(window, object_map)
    dock.set_document(CinematicDocument(codec().new_tec(
        camera=[codec().PositionKey(position=camera)])))
    view = Terrain3DView()
    window.terrain_view = view
    assert dock.look_through.isEnabled()
    dock.look_through.setChecked(True)
    if camera == (0., 0., 0.):
        assert view._cinematic_camera is None  # degenerate look-through keeps the orbit
    else:
        assert view._cinematic_camera.camera == camera
        assert view._cinematic_camera.target == (0., 0., 0.)
    dock.look_through.setChecked(False)
    assert view._cinematic_camera is None
    window.terrain_view = None
    dock.set_document(None)


def test_projection_uses_position_target_fov_roll_without_gl():
    import numpy as np
    from tededit.ui.terrain3d import Terrain3DView
    from tededit.cinematic_eval import CinematicSample
    sample = CinematicSample((0., -10., 0.), (0., 0., 0.), 90., 0.)
    from tededit.d3d.camera import LookThroughCamera
    view = SimpleNamespace(effective_camera=LookThroughCamera(sample.camera, sample.target, sample.fov, sample.roll),
                           view_size=lambda: (100, 100))
    mvp = Terrain3DView._mvp(view).T
    center = mvp @ np.array([0., 0., 0., 1.])
    assert center[0] == 0 and center[1] == 0 and center[3] == 10.
    right = mvp @ np.array([10., 0., 0., 1.])
    assert right[0]/right[3] == pytest.approx(1.)  # 90-degree FOV.
    view.effective_camera = LookThroughCamera(sample.camera, sample.target, 90., 90.)
    rolled = Terrain3DView._mvp(view).T @ np.array([10., 0., 0., 1.])
    assert rolled[0] == pytest.approx(0., abs=1e-6)
    assert rolled[1]/rolled[3] == pytest.approx(-1.)


def test_legacy_edit_undo_follows_the_last_edited_document(window, app, object_map):
    """Named change (Phase 4 Decision 11): Edit > Undo and Ctrl+Z act on the
    last edited document, so a cinematic dock edit is undone before the map;
    the dock's own Undo keeps its meaning."""
    dock, doc = load(window, object_map)
    session = window.controllers.session
    window.controllers.session_controller.set("tool", "Raise")
    assert window.controllers.strokes.begin(4, 4)
    window.controllers.end_stroke()
    labels = doc.history.labels
    assert labels and session.target == "map"
    dock.add_key()
    field = dock.table.cellWidget(0, dock.columns.index(("position", 0)))
    field.setValue(40.)
    field.editingFinished.emit()
    app.processEvents()
    assert session.target == "cinematic" and window.undo_action.isEnabled()
    window.undo_action.trigger()
    assert dock.document.key(0, 0).position[0] != 40. and doc.history.labels == labels
    window.undo_action.trigger()                                    # then the key itself
    assert not dock.document.slot(0).records and doc.history.labels == labels


def test_legacy_replay_events_command_selects_the_cinematic_page(
    window: MainWindow, app: QApplication, object_map: tuple[MapDocument, bytes],
) -> None:
    doc, _ = object_map
    window.show_document(doc)
    window.events_dock.hide()
    assert window.command_dispatcher.dispatch("tool.events")
    assert window.controllers.tool() == "Cinematics"
    assert window.shell.tool_pane.current_page_id == "cinematics"
    assert window.shell.tool_pane.isVisibleTo(window)
    # LC-D19 keeps the default replay body on the Events tab, with its panel hidden.
    assert window.events_dock.isHidden()
    host: CinematicTracks = window.shell.tool_pane.pages["cinematics"].controls["cinematics.slot"][0]
    assert host.tabs.tabText(host.tabs.currentIndex()) == "Events"
    assert window.events_dock.editor.parentWidget() is host.homes["events"]
