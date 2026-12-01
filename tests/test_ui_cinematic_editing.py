"""The cinematic editing chrome in both shells (Phase 5 M1 verification criteria and 4:
I2 key strip, I17 frames and options, I6/I7 V, C and T)."""

import os

os.environ["QT_QPA_PLATFORM"] = "offscreen"

from time import perf_counter

import pytest

pytest.importorskip("PySide6")
from PySide6.QtCore import QPoint, QPointF, Qt
from PySide6.QtGui import QColor, QImage, QMouseEvent, QPainter
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QLineEdit, QScrollArea

from tededit.controllers import Controllers
from tededit.controllers.base import Prompts
from tededit.session import Session
from tededit.ui.cinematics import CinematicsDock
from tededit.ui.key_strip import TRACK_COLOURS, KeyStrip
from editing_helpers import app, fake_3d, flat_map, make_window, object_map  # noqa: F401
from test_ui_interface_switch import switch
from test_ui_modern_scaling import FocusableTerrainView
from test_ui_tool_details import cinematics_page


@pytest.fixture
def dock(app):
    hub = Controllers(Session(), prompts=Prompts())
    hub.cinematics.new()
    dock = CinematicsDock(controllers=hub)
    dock.resize(640, 480)
    dock.show()
    yield dock, hub
    dock.set_document(None)
    dock.release()
    dock.deleteLater()
    app.processEvents()


def strip_pixels(strip):
    image = QImage(strip.size(), QImage.Format.Format_RGB32)
    strip.render(image)
    return image


def test_key_strip_ticks_colours_and_click_jumps(dock, app):
    editor, hub = dock
    c, tec = hub.cinematics, hub.session.cinematic_document
    strip = editor.key_strip
    assert isinstance(strip, KeyStrip) and strip.height() == 14
    strip.resize(601, 14)
    for frame in (0, 100, 300):
        tec.add_key(0, frame)
    assert strip.range == (0, 600) and strip.keys == (0, 100, 300)
    assert [strip.tick_x(f) for f in strip.keys] == [0, 100, 300]
    assert strip.colour == QColor(TRACK_COLOURS[0])
    image = strip_pixels(strip)
    assert image.pixelColor(100, 7) == QColor(TRACK_COLOURS[0]) and image.pixelColor(200, 7) == QColor("black")
    editor.tracks.setCurrentIndex(editor.tracks.findData(1))
    assert strip.keys == () and strip.colour == QColor(TRACK_COLOURS[1])
    tec.add_key(1, 50)
    assert strip.keys == (50,) and strip_pixels(strip).pixelColor(50, 7) == QColor(TRACK_COLOURS[1])
    strip.mousePressEvent(QMouseEvent(QMouseEvent.Type.MouseButtonPress, QPointF(300., 7.), QPointF(300., 7.),
                                      Qt.LeftButton, Qt.LeftButton, Qt.NoModifier))
    assert hub.session.playback["cinematic"] == 300 and editor.current_frame.value() == 300
    assert strip_pixels(strip).pixelColor(300, 7) == QColor("#00FF00")   # the current-frame line draws last
    c.set("frame", 700)
    assert strip.range == (0, 700) and editor.timeline.maximum() == 700


def test_camera_to_target_distance(dock, app):
    editor, hub = dock
    tec = hub.session.cinematic_document
    assert editor.distance.text() == "Camera to target: 0.00" and not editor.distance.isEnabled()
    tec.add_key(0, 0)
    tec.add_key(1, 0)
    tec.set_key_field(1, 0, "position", (3., 4., 0.))
    assert editor.distance.text() == "Camera to target: 5.00" and editor.distance.isEnabled()
    editor.tracks.setCurrentIndex(editor.tracks.findData(2))
    assert editor.distance.text() == "Camera to target: 0.00" and not editor.distance.isEnabled()


def test_strip_repaint_budget(dock, app):
    editor, hub = dock
    strip = editor.key_strip
    strip.resize(800, 14)
    strip.set_keys(tuple(range(0, 600, 3)), TRACK_COLOURS[0])
    image = QImage(strip.size(), QImage.Format.Format_RGB32)
    painter = QPainter(image)
    start = perf_counter()
    strip.render(painter, QPoint())
    elapsed = (perf_counter() - start) * 1000
    painter.end()
    assert elapsed < 20, elapsed   # offscreen is a loose bound; M5 measures natively against 2 ms


def test_frames_and_options_in_both_shells(make_window, app, flat_map):
    window = make_window()
    window.show_document(flat_map)
    hub = window.controllers
    hub.registry.run("cinematic.new")
    window.cinematics_dock.show()
    app.processEvents()
    legacy = window.cinematics_dock.editor
    for name in ("total_frames", "start_frame", "end_frame", "auto_key", "preserve_z", "key_strip"):
        assert getattr(legacy, name) is not None, name
    assert (legacy.total_frames.value(), legacy.start_frame.value(), legacy.end_frame.value()) == (600, 0, 600)
    assert legacy.preserve_z.isChecked() and not legacy.auto_key.isChecked()
    legacy.end_frame.setValue(400)
    legacy.end_frame.editingFinished.emit()
    app.processEvents()
    assert hub.cinematics.get("end_frame") == 400
    legacy.auto_key.setChecked(True)
    assert hub.cinematics.get("auto_key")
    for key in ("cinematics.total_frames", "cinematics.start_frame", "cinematics.end_frame", "cinematics.auto_key",
                "cinematics.preserve_z"):
        assert key in window.shell.reachable(), key
    assert switch(window, app, "modern")[0]
    window.resize(1024, 768)
    shell = window.shell
    panel, editor = cinematics_page(window)
    shell.hint.close_hint()
    app.processEvents()
    bar = shell.context_bar
    assert {"cinematics.auto_key", "cinematics.preserve_z"} <= set(bar.controls)
    assert bar.controls["cinematics.auto_key"].isChecked() if hasattr(bar.controls["cinematics.auto_key"], "isChecked") \
        else hub.cinematics.get("auto_key")
    assert editor.end_frame.value() == 400 and editor.key_strip.isVisibleTo(panel)
    editor.total_frames.setValue(900)
    editor.total_frames.editingFinished.emit()
    app.processEvents()
    assert hub.cinematics.get("total_frames") == 900
    bar._fit_to_width()
    assert not bar.findChildren(QScrollArea)
    page = bar.pages["cinematics"][0]
    assert all(bar.rect().contains(holder.geometry().translated(page.pos()))
               for _, holder in bar.pages["cinematics"][2] if holder.isVisible())
    assert switch(window, app, "legacy")[0]
    app.processEvents()
    window.cinematics_dock.show()
    app.processEvents()
    legacy = window.cinematics_dock.editor
    assert legacy.total_frames.value() == 900 and legacy.end_frame.value() == 400


def test_total_frames_survive_tool_entry_and_follow_a_replay_open(make_window, app, flat_map):
    """Decision 17: a tool entry never resets the frames; a replay open sets
    Total Frames from the replay's frame count."""
    window = make_window()
    window.show_document(flat_map)
    hub = window.controllers
    hub.registry.run("cinematic.new")
    assert hub.cinematics.set("total_frames", 900) and hub.cinematics.set("end_frame", 800)
    for shell_name in ("legacy", "modern"):
        if shell_name == "modern":
            assert switch(window, app, "modern")[0]
        assert hub.session_controller.set("tool", "Raise")
        assert hub.session_controller.set("tool", "Cinematics")
        app.processEvents()
        assert (hub.cinematics.get("total_frames"), hub.cinematics.get("end_frame")) == (900, 800), shell_name
    from tededit.replay import ReplayDocument
    hub.events.set_sidecar(flat_map)
    hub.events.set_document(ReplayDocument.new(str(flat_map.path), frame_count=1200))
    assert (hub.cinematics.get("total_frames"), hub.cinematics.get("end_frame")) == (1200, 800)
    hub.events.set_document(ReplayDocument.new(str(flat_map.path), frame_count=300))
    assert (hub.cinematics.get("total_frames"), hub.cinematics.get("end_frame")) == (300, 300)
    hub.events.set_document(None)
    assert hub.cinematics.get("total_frames") == 300


class RecordingTerrainView(FocusableTerrainView):
    """A focusable substitute that records the look-through camera it is given."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.cinematic_camera = None
        self.camera_pushes = 0

    def set_cinematic_camera(self, sample=None):
        self.cinematic_camera = sample
        self.camera_pushes += 1


@pytest.fixture
def cinematic_window(make_window, app, monkeypatch, flat_map):
    """Modern, Cinematics tool active, a new cinematic open, a focusable view."""
    from tededit.ui import main_window
    monkeypatch.setattr(main_window, "create_terrain_view", RecordingTerrainView)
    window = make_window()
    window.show_document(flat_map)
    window.controllers.registry.run("cinematic.new")
    assert switch(window, app, "modern")[0]
    assert window.shell.activate_entry("Cinematics")
    window.shell.hint.close_hint()
    app.processEvents()
    return window


def test_v_c_t_keep_viewport_focus(cinematic_window, app):
    """Decision 6 (I6, I7): V toggles look-through, C and T pick the Camera and
    Target tracks, only with viewport focus, and focus stays on the view."""
    window = cinematic_window
    hub, view = window.controllers, window.terrain_view
    window.activateWindow()
    view.setFocus()
    app.processEvents()
    assert QApplication.focusWidget() is view
    assert not hub.cinematics.get("look_through")
    QTest.keyClick(view, Qt.Key_V)
    app.processEvents()
    assert hub.cinematics.get("look_through") and QApplication.focusWidget() is view
    _, editor = cinematics_page(window)
    view.setFocus()
    app.processEvents()
    for key, slot in ((Qt.Key_T, 1), (Qt.Key_C, 0)):
        QTest.keyClick(view, key)
        app.processEvents()
        assert hub.cinematics.get("slot") == slot and QApplication.focusWidget() is view, key
        assert editor.tracks.currentData() == slot
    assert switch(window, app, "legacy")[0]
    app.processEvents()
    assert window.cinematics_dock.look_through.isChecked()
    assert hub.registry.run("cinematic.toggle_look_through")
    assert not window.cinematics_dock.look_through.isChecked() and not hub.cinematics.get("look_through")
    # The key-hint strip names the keys for the Cinematics tool only.
    from tededit.ui.shells.chips import KeyHintStrip
    strip = KeyHintStrip(hub)
    hub.session_controller._values["tool"] = "Cinematics"
    strip.refresh()
    text = strip.label.text()
    assert all(label in text for label in ("LMB drag marker", "Ctrl+click Link object", "V look-through", "C/T track")), text
    hub.session_controller._values["tool"] = "Height"
    strip.refresh()
    assert "look-through" not in strip.label.text() and "C/T" not in strip.label.text()
    strip.deleteLater()


def test_letters_typed_in_a_field_never_reach_v_c_t(cinematic_window, app):
    window = cinematic_window
    hub, shell = window.controllers, window.shell
    assert hub.cinematics.set("slot", 1)
    # The Cinematics tool stays active, so V, C and T are live for the viewport;
    # the right panel's Outliner search field is a Modern text field outside it.
    panel = shell.right_panel
    panel.tabs.setCurrentWidget(panel.outliner)
    field = panel.outliner.search
    assert isinstance(field, QLineEdit)
    field.setFocus()
    app.processEvents()
    assert QApplication.focusWidget() is field
    QTest.keyClicks(field, "vct")
    app.processEvents()
    assert field.text() == "vct"
    assert hub.cinematics.get("slot") == 1 and not hub.cinematics.get("look_through")
    assert hub.registry.state("cinematic.toggle_look_through").enabled   # available, just not reached


def test_look_through_at_frame_zero_renders_the_scene(cinematic_window, app):
    window = cinematic_window
    hub, view = window.controllers, window.terrain_view
    c = hub.cinematics
    c.set("frame", 0)
    assert c.seed_at(100., 100., 0.)
    pushes = view.camera_pushes
    assert c.set("look_through", True)
    app.processEvents()
    sample = view.cinematic_camera
    assert view.camera_pushes > pushes and sample is not None
    assert sample.camera == pytest.approx((100., 100., 50.)) and sample.target == pytest.approx((100., 150., 0.))
    # The pose the 3D views build from that sample is valid: nothing blanks.
    from tededit.ui.viewport_input import LookThroughCamera, for_document
    pose = for_document(LookThroughCamera(sample.camera, sample.target, sample.fov, sample.roll), window.document)
    assert pose is not None
    assert c.set("look_through", False)
    app.processEvents()
    assert view.cinematic_camera is None


def test_keys_table_keeps_its_widgets_across_edits_and_adds(make_window, app, flat_map):
    """A document change that keeps the columns rebuilds no cell widget: an
    edit writes the value into the row's spin box, an added key builds only
    its own row (the rows before it keep their widgets), undo drops the row,
    and a slot change rebuilds the table. The camera-marker drop with Auto
    Key Frame adds a key between two others: its cost is one row, not every
    spin box of the track (Decision 3, the native drop budget)."""
    from PySide6.QtWidgets import QDoubleSpinBox
    window = make_window()
    window.show_document(flat_map)
    assert switch(window, app, "modern") == (True, "")
    hub = window.controllers
    assert hub.session_controller.set("tool", "Cinematics")
    hub.cinematics.new()
    c = hub.cinematics
    tec = hub.session.cinematic_document
    assert c.seed_at(100., 100., 0.)
    _panel, editor = cinematics_page(window)
    app.processEvents()
    table = editor.table
    assert table.rowCount() == 1 and editor.columns
    column = editor.columns.index(("position", 0))

    def widgets():
        return [[table.cellWidget(row, col) for col in range(table.columnCount())] for row in range(table.rowCount())]
    before = widgets()
    assert all(w is not None for row in before for w in row)
    tec.set_key_field(0, 0, "position", (150., 100., 50.))               # an edit: the value lands in place
    app.processEvents()
    assert widgets() == before and isinstance(before[0][column], QDoubleSpinBox)
    assert before[0][column].value() == 150.
    with tec.transaction():                                               # a key after: one new row
        tec.add_key(0, 200)
        tec.set_key_field(0, 1, "position", (400., 400., 50.))
    app.processEvents()
    after = widgets()
    assert len(after) == 2 and after[0] == before[0] and all(w is not None for w in after[1])
    assert after[1][column].value() == 400.
    assert c.set("auto_key", True) and c.set("frame", 100)
    marker = next(m for m in c.markers() if m.kind == "camera" and m.slot == 0)
    assert marker.row is None and c.begin_marker_drag(marker)
    c.drag_marker_to(marker.position[0] + 30., marker.position[1], marker.position[2])
    started = perf_counter()
    assert c.end_marker_drag()                                            # the drop: a key at frame 100, row 1
    elapsed = (perf_counter() - started) * 1000
    app.processEvents()
    dropped = widgets()
    assert len(dropped) == 3 and dropped[0] == before[0] and dropped[1] == after[1]   # rows kept by position
    assert [tec.key(0, i).frame for i in range(3)] == [-1, 100, 200]
    assert dropped[1][column].value() == pytest.approx(tec.key(0, 1).position[0])
    assert dropped[2][column].value() == 400. and all(w is not None for w in dropped[2])
    print(f"camera drop with auto key: {elapsed:.1f} ms offscreen (informational)")
    assert tec.undo()                                                     # undo: the row goes, the rest stay
    app.processEvents()
    assert widgets() == after
    assert c.set("slot", 1)                                               # another track with the same columns: the
    app.processEvents()                                                   # row's widgets show its key (callbacks read slot_id)
    assert editor.slot_id == 1 and table.rowCount() == 1
    assert table.cellWidget(0, column).value() == pytest.approx(tec.key(1, 0).position[0])
    assert c.set("slot", 2)                                               # a scalar track: other columns, a rebuild
    app.processEvents()
    assert editor.columns != after and table.cellWidget(0, 0) not in {w for row in after for w in row}


def test_an_in_place_edit_never_needs_a_wider_column(make_window, app, flat_map):
    """The kept-widget refresh resizes columns only when rows are added or
    rebuilt, which is safe because a spin box's size hint comes from its
    range, not its value: after edits to much wider values every column is
    as wide as a full rebuild makes it and every field still fits."""
    window = make_window()
    window.show_document(flat_map)
    assert switch(window, app, "modern") == (True, "")
    hub = window.controllers
    assert hub.session_controller.set("tool", "Cinematics")
    hub.cinematics.new()
    tec = hub.session.cinematic_document
    assert hub.cinematics.seed_at(100., 100., 0.)
    _panel, editor = cinematics_page(window)
    app.processEvents()
    table = editor.table
    widgets = [table.cellWidget(0, col) for col in range(table.columnCount())]
    tec.set_key_field(0, 0, "position", (1e15, -1e15, 123456789.123456))
    tec.set_key_field(0, 0, "frame", 2000000000)
    app.processEvents()
    assert [table.cellWidget(0, col) for col in range(table.columnCount())] == widgets   # kept, not rebuilt
    kept = [table.columnWidth(col) for col in range(table.columnCount())]
    assert all(w.sizeHint().width() <= table.columnWidth(col) for col, w in enumerate(widgets))
    editor.columns = []                                                   # force the full rebuild
    editor._refresh_table()
    app.processEvents()
    assert [table.columnWidth(col) for col in range(table.columnCount())] == kept
