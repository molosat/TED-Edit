"""Offscreen regressions for the Modern specialist and sequence pages."""

from collections.abc import Callable

import pytest
from PySide6.QtCore import QPoint, QRect, QSignalBlocker, Qt
from PySide6.QtGui import QColor, QImage
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QLineEdit, QSpinBox, QWidget

from tededit import fields, kernel
from tededit.cinematic import POSITION_TRACK_IDS, CinematicDocument
from tededit.document import MapDocument
from tededit.replay import ReplayDocument
from tededit.ui import controls
from tededit.ui.cinematics import CinematicsEditor
from tededit.ui.events_dock import EventsEditor
from tededit.ui.main_window import MainWindow
from tededit.ui.settings_dock import EnvironmentEditor, FieldEditor
from tededit.ui.shells.modern import ModernShell
from tededit.ui.shells.right_panel import RightPanel
from test_environments import environment_map  # noqa: F401
from test_features import feature_map, settings_map  # noqa: F401
from test_objects import object_map  # noqa: F401
from test_ui_interface_switch import switch
from test_ui_modern_tools import modern_features  # noqa: F401
from test_ui_shells import app, fake_3d, make_window  # noqa: F401

FIRST_ROW = 0
SECOND_ROW = 1
CAMERA_FRAME = 10
TARGET_FRAME = 60
SELECTED_FRAME = 20
EARLIER_FRAME = 5
COORDINATE = 12.345
SMALL_COORDINATE = 1.25e-20
WINDOW_SIZE_PX = (1024, 768)
RGB_CHANNEL_MAX = 255
FRACTIONAL_RGB = (100.125, 32.75, 16.5)


def test_switching_cinematic_track_resyncs_the_parked_form(
    make_window: Callable[[], MainWindow], app: QApplication, object_map: tuple[MapDocument, bytes],
) -> None:
    window: MainWindow = make_window()
    window.show_document(object_map[0])
    assert switch(window, app, "modern")[0]
    panel: RightPanel = window.shell.right_panel
    panel.focus_details("cinematics")
    editor: CinematicsEditor = panel.findChild(CinematicsEditor)
    editor.new_cinematic()
    document: CinematicDocument = editor.document
    camera_slot, target_slot = POSITION_TRACK_IDS
    document.add_key(camera_slot, CAMERA_FRAME)
    document.add_key(target_slot, TARGET_FRAME)
    document.set_key_field(target_slot, FIRST_ROW, "position", (COORDINATE, 0.0, 0.0))
    before: tuple[float, ...] = document.key(target_slot, FIRST_ROW).position
    assert switch(window, app, "legacy")[0]
    legacy: CinematicsEditor = window.cinematics_dock.ensure_built()
    legacy.tracks.setCurrentIndex(legacy.tracks.findData(target_slot))
    legacy.table.selectRow(FIRST_ROW)
    assert switch(window, app, "modern")[0]
    assert editor.slot_id == target_slot
    assert editor.prepare_pending() == []
    assert editor.selected_key_fields["frame", None].value() == TARGET_FRAME
    # Simulate a selector update whose signals were blocked before the form could reload.
    with QSignalBlocker(editor.tracks):
        editor.tracks.setCurrentIndex(editor.tracks.findData(camera_slot))
        assert editor.prepare_pending() == []
        editor.tracks.setCurrentIndex(editor.tracks.findData(target_slot))
    assert switch(window, app, "legacy")[0]
    assert document.key(target_slot, FIRST_ROW).frame == TARGET_FRAME
    assert document.key(target_slot, FIRST_ROW).position == before


@pytest.mark.parametrize("accept", [True, False])
def test_environment_swatch_preserves_fractions_and_repaints(
    app: QApplication, environment_map: tuple[MapDocument, bytes], accept: bool,
) -> None:
    editor: EnvironmentEditor = EnvironmentEditor(compact=True)
    document, _ = environment_map
    target: dict[str, int] = {"env": 0}
    field: str = "env.fog_color"
    document.set_field(field, target, tuple(channel / RGB_CHANNEL_MAX for channel in FRACTIONAL_RGB))
    try:
        editor.configure(document)
        colour: FieldEditor = editor.editors[field]
        before: tuple[float, ...] = fields.read_value(document, field, target)
        history: tuple[str, ...] = document.history.labels
        colour.colour.click()
        if accept:
            colour.colour_dialog.accept()
            assert fields.read_value(document, field, target) == before
            assert document.history.labels == history
        else:
            colour.colour_dialog.setCurrentColor(QColor("blue"))
            colour.colour_dialog.reject()
            colour.spins[0].setValue(COORDINATE)
            colour.spins[0].editingFinished.emit()
            current: tuple[float, ...] = fields.read_value(document, field, target)
            assert current[0] == pytest.approx(COORDINATE / RGB_CHANNEL_MAX)
            assert not colour.colour.styleSheet()
            swatch: QImage = colour.colour.icon().pixmap(colour.colour.iconSize()).toImage()
            assert swatch.pixelColor(0, 0).name() == QColor.fromRgbF(*current).name()
    finally:
        editor.release()
        editor.deleteLater()


@pytest.mark.parametrize("family", ["cinematics", "events"])
@pytest.mark.parametrize("external_reorder", [False, True])
def test_sequence_selection_follows_record_through_reorder(
    make_window: Callable[[], MainWindow], app: QApplication, object_map: tuple[MapDocument, bytes],
    family: str, external_reorder: bool,
) -> None:
    window: MainWindow = make_window()
    window.show_document(object_map[0])
    assert switch(window, app, "modern")[0]
    panel: RightPanel = window.shell.right_panel
    panel.focus_details(family)
    editor: CinematicsEditor | EventsEditor
    frame: QSpinBox
    draft: QLineEdit
    if family == "cinematics":
        editor = panel.findChild(CinematicsEditor)
        editor.new_cinematic()
        cinematic: CinematicDocument = editor.document
        slot: int = editor.slot_id
        cinematic.add_key(slot, CAMERA_FRAME)
        cinematic.add_key(slot, SELECTED_FRAME)
        editor.table.selectRow(SECOND_ROW)
        frame = editor.selected_key_fields["frame", None]
        draft = editor.selected_key_fields["position", 0].lineEdit()
    else:
        editor = panel.findChild(EventsEditor)
        editor.new_replay()
        replay: ReplayDocument = editor.document
        replay.add_entry("Move", CAMERA_FRAME, 0, [])
        replay.add_entry("Move", SELECTED_FRAME, 0, [])
        editor.table.selectRow(SECOND_ROW)
        frame = editor.current_frame
        draft = editor.object_ids

    if external_reorder:
        draft_text: str = "12"
        draft.selectAll()
        QTest.keyClicks(draft, draft_text)
        if family == "cinematics":
            cinematic.set_key_field(slot, SECOND_ROW, "frame", EARLIER_FRAME)
        else:
            replay.set_entry_field(SECOND_ROW, "frame", EARLIER_FRAME)
        assert editor.table.currentRow() == FIRST_ROW
        assert frame.value() == EARLIER_FRAME
        assert draft.text() == draft_text and draft.isModified()
        assert editor.document.undo()
        assert editor.table.currentRow() == SECOND_ROW
        assert frame.value() == SELECTED_FRAME
        assert draft.text() == draft_text and draft.isModified()
    else:
        frame.selectAll()
        QTest.keyClicks(frame, str(EARLIER_FRAME))
        QTest.keyClick(frame, Qt.Key.Key_Return)
        assert editor.table.currentRow() == FIRST_ROW
        assert frame.value() == EARLIER_FRAME
        editor.undo_button.click()
        assert editor.table.currentRow() == SECOND_ROW
        assert frame.value() == SELECTED_FRAME


@pytest.mark.parametrize("coordinate", [COORDINATE, SMALL_COORDINATE])
def test_move_coordinate_accepts_fractional_keyboard_input(
    make_window: Callable[[], MainWindow], app: QApplication, object_map: tuple[MapDocument, bytes],
    coordinate: float,
) -> None:
    window: MainWindow = make_window()
    window.show_document(object_map[0])
    assert switch(window, app, "modern")[0]
    panel: RightPanel = window.shell.right_panel
    panel.focus_details("events")
    editor: EventsEditor = panel.findChild(EventsEditor)
    editor.new_replay()
    editor.document.add_entry("Move", CAMERA_FRAME, 0, [])
    editor.x.selectAll()
    QTest.keyClicks(editor.x, str(coordinate))
    QTest.keyClick(editor.x, Qt.Key.Key_Return)
    assert editor.document.entry(FIRST_ROW).position[0] == pytest.approx(coordinate, abs=0.0)


@pytest.mark.parametrize(("entry", "family", "setting"), [
    ("Height", "height", "height.radius"),
    ("Decals", "decals", "decals.angle"),
])
def test_priority_control_fits_above_fold(
    modern_features: MainWindow, app: QApplication, entry: str, family: str, setting: str,
) -> None:
    window: MainWindow = modern_features
    window.resize(*WINDOW_SIZE_PX)
    assert window.shell.activate_entry(entry)
    panel: RightPanel = window.shell.right_panel
    panel.focus_details(family)
    app.processEvents()
    panel.scroll.verticalScrollBar().setValue(0)
    viewport: QWidget = panel.scroll.viewport()
    control: QWidget = panel.controls[setting]
    bounds: QRect = QRect(control.mapTo(viewport, QPoint()), control.size())
    assert control.isVisible() and viewport.rect().contains(bounds), (viewport.size(), bounds)


def test_ai_zones_opens_without_optional_codec(
    make_window: Callable[[], MainWindow], app: QApplication, monkeypatch: pytest.MonkeyPatch,
    feature_map: tuple[MapDocument, bytes],
) -> None:
    def missing_connection_types() -> dict[int, str]:
        raise kernel.KernelNotFound("Zone codec is unavailable")

    monkeypatch.setattr(controls, "connection_types", missing_connection_types)
    window: MainWindow = make_window()
    assert switch(window, app, "modern")[0]
    panel: RightPanel = window.shell.right_panel
    panel.focus_details("zones")
    app.processEvents()
    readout: controls.ZoneReadout = panel.controls["zones.connections"]
    assert readout.isVisible() and readout.placeholderText() == "Unavailable"
    window.show_document(feature_map[0])
    panel.focus_details("zones")
    window.controllers.zones.select_record(0)
    app.processEvents()
    assert readout.text() == "Unavailable"


def test_zone_connections_skip_hidden_and_unchanged_work(
    modern_features: MainWindow, app: QApplication, monkeypatch: pytest.MonkeyPatch,
) -> None:
    window: MainWindow = modern_features
    shell: ModernShell = window.shell
    panel: RightPanel = shell.right_panel
    assert shell.activate_entry("AI Zones")
    panel.focus_details("zones")
    readout: controls.ZoneReadout = panel.controls["zones.connections"]
    writes: list[str] = []
    set_text: Callable[[str], None] = readout.setText

    def count_write(value: str) -> None:
        writes.append(value)
        set_text(value)

    monkeypatch.setattr(readout, "setText", count_write)
    assert shell.activate_entry("Tracks")
    app.processEvents()
    assert not readout.isVisible()
    assert window.document.move_control_point(0, 0, COORDINATE, COORDINATE)
    assert writes == []
    assert shell.activate_entry("AI Zones")
    panel.focus_details("zones")
    app.processEvents()
    assert readout.isVisible() and writes == []
    assert shell.activate_entry("Tracks")
    assert window.document.reset_zone_connections()
    assert writes == []
    assert shell.activate_entry("AI Zones")
    panel.focus_details("zones")
    app.processEvents()
    assert writes == ["No connections"]


def test_empty_events_do_not_build_hidden_preview(
    make_window: Callable[[], MainWindow], app: QApplication, object_map: tuple[MapDocument, bytes],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    window: MainWindow = make_window()
    window.show_document(object_map[0])
    assert switch(window, app, "modern")[0]
    builds: list[EventsEditor] = []
    rebuild: Callable[[EventsEditor], None] = EventsEditor._rebuild_preview_table

    def count_build(editor: EventsEditor) -> None:
        builds.append(editor)
        rebuild(editor)

    monkeypatch.setattr(EventsEditor, "_rebuild_preview_table", count_build)
    panel: RightPanel = window.shell.right_panel
    panel.focus_details("events")
    app.processEvents()
    editor: EventsEditor = panel.findChild(EventsEditor)
    assert editor.empty_state.isVisible() and not editor.preview_table.isVisible()
    window.session.set_playback("replay", CAMERA_FRAME)
    app.processEvents()
    assert builds == []

    editor.new_replay()
    app.processEvents()
    assert builds == [editor] and editor.preview_table.isVisible()
    editor.preview_table.hide()
    window.session.set_playback("replay", TARGET_FRAME)
    app.processEvents()
    assert builds == [editor]
    editor.preview_table.show()
    app.processEvents()
    assert builds == [editor, editor]
    editor.preview_table.hide()
    editor.preview_table.show()
    app.processEvents()
    assert builds == [editor, editor]
