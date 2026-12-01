"""Drive wave-two cinematic, zone and track controls in both shells.
Sidecar and map saves are checked against independently encoded expectations.
"""
from collections.abc import Callable
from copy import deepcopy
from pathlib import Path
from types import ModuleType

import pytest
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QComboBox, QDialogButtonBox, QPushButton, QSpinBox

from tededit import kernel
from tededit.cinematic import CinematicDocument, codec
from tededit.document import MapDocument
from tededit.features import HINT_TOKENS
from tededit.gamedata import GameData
from tededit.replay import ReplayDocument, hard_point_crc
from tededit.ui.cinematics import CinematicsEditor
from tededit.ui.events_dock import EventsEditor
from tededit.ui.main_window import MainWindow
from test_ui_interface_switch import switch
from test_ui_shells import app, fake_3d, make_window, object_map  # noqa: F401
from test_features import feature_map, settings_map, zone_geometry_map, auto_connect_map  # noqa: F401
from test_ui_tool_details import cinematics_page
from test_viewport_cinematics import CinematicSurface
from test_viewport_features import gesture
from tededit.ui.viewport_input import ViewportInput

SHELLS = ("legacy", "modern")
EDITED_TOTAL_FRAMES = 1200
ADD_FRAME = 40
SEED_POINT_WORLD = (100., 200., 10.)
CHOSEN_RGB = (0.2, 0.4, 0.6)


def show_cinematic(window: MainWindow, app: QApplication, shell: str, slot: int) -> tuple[CinematicsEditor, object]:
    if shell == "modern":
        assert switch(window, app, "modern")[0]
        editor: CinematicsEditor = cinematics_page(window)[1]
        window.controllers.cinematics.set("slot", slot)
        app.processEvents()
        return editor, editor
    window.shell.tool_pane.select_page("cinematics")
    host = window.shell.tool_pane.pages["cinematics"].controls["cinematics.slot"][0]
    host.tabs.setCurrentIndex({0: 0, 1: 1, 8: 6}[slot])
    app.processEvents()
    return window.cinematics_dock.editor, host.template_page


def show_features(window: MainWindow, app: QApplication, shell: str, family: str) -> object:
    if shell == "modern":
        assert switch(window, app, "modern")[0]
        assert window.shell.activate_entry({"zones": "AI Zones", "tracks": "Tracks"}[family])
        window.shell.right_panel.focus_details(family)
        app.processEvents()
        return window.shell.right_panel
    window.shell.tool_pane.select_page(family)
    app.processEvents()
    return window.shell.tool_pane.pages[family]


def command_button(panel: object, command: str) -> QPushButton:
    button = panel.findChild(QPushButton, command)
    assert button is not None and button.isEnabled(), command
    return button


@pytest.mark.parametrize("shell", SHELLS)
def test_fog_picker_preview_cancel_ok_bytes(make_window: Callable[[], MainWindow], app: QApplication,
    object_map: tuple[MapDocument, bytes], tmp_path: Path, shell: str) -> None:
    window: MainWindow = make_window()
    window.show_document(object_map[0])
    cinematic_codec: ModuleType = codec()
    document: CinematicDocument = CinematicDocument(cinematic_codec.new_tec(fog=[cinematic_codec.PositionKey(
        position=(0.25, 0.5, 0.75), vector3=(1000., 2000., 0.), transition=2)]))
    window.session.set_document("cinematic", document)
    editor, panel = show_cinematic(window, app, shell, 8)
    button = panel.controls[1057] if shell == "legacy" else editor.fog_colour
    before: bytes = document.tec.to_bytes()
    for accept in (False, True):
        QTest.mouseClick(button, Qt.MouseButton.LeftButton)
        dialog = editor.fog_colour.dialog
        assert dialog is not None
        dialog.setCurrentColor(QColor.fromRgbF(*CHOSEN_RGB))
        app.processEvents()
        rgb = (dialog.currentColor().redF(), dialog.currentColor().greenF(), dialog.currentColor().blueF())
        assert window.controllers.cinematics.sample().fog.colour == pytest.approx(rgb)
        assert document.tec.to_bytes() == before and not document.can_undo
        buttons: QDialogButtonBox = dialog.findChild(QDialogButtonBox)
        QTest.mouseClick(buttons.button(QDialogButtonBox.StandardButton.Ok if accept else QDialogButtonBox.StandardButton.Cancel),
            Qt.MouseButton.LeftButton)
        app.processEvents()
        assert not object_map[0].colour_overrides
        if not accept:
            assert document.tec.to_bytes() == before and not document.can_undo
    expected = cinematic_codec.parse(before)
    next(slot for slot in expected.slots if slot.slot_id == 8).records[0].position = rgb
    path: Path = tmp_path / "fog.tec"
    assert window.controllers.cinematics.save_as(path)
    assert path.read_bytes() == expected.to_bytes()
    assert CinematicDocument.open(path).key(8, 0).vector3 == (1000., 2000., 0.)
    assert len(document._undo) == 1


@pytest.mark.parametrize("shell", SHELLS)
@pytest.mark.parametrize("slot", (0, 1))
def test_add_captures_marker_and_original_defaults(make_window: Callable[[], MainWindow], app: QApplication,
    tmp_path: Path, shell: str, slot: int) -> None:
    window: MainWindow = make_window()
    cinematic_codec: ModuleType = codec()
    document: CinematicDocument = CinematicDocument(cinematic_codec.new_tec(
        camera=[cinematic_codec.PositionKey(frame=0, position=(100., 200., 300.))],
        target=[cinematic_codec.PositionKey(frame=0, position=(400., 500., 600.))]))
    window.session.set_document("cinematic", document)
    editor, panel = show_cinematic(window, app, shell, slot)
    window.controllers.cinematics.set("frame", ADD_FRAME)
    app.processEvents()
    before = deepcopy(document.tec)
    position = document.key(slot, 0).position
    button = panel.controls[1241 if slot == 0 else 1245] if shell == "legacy" else editor.add_button
    QTest.mouseClick(button, Qt.MouseButton.LeftButton)
    app.processEvents()
    key = document.key(slot, 1)
    assert key.frame == ADD_FRAME and key.position == position
    assert key.transition == 0 and key.tension == 0.5 and key.ease_in == key.ease_out == 0.
    next(track for track in before.slots if track.slot_id == slot).records.append(
        cinematic_codec.PositionKey(frame=ADD_FRAME, position=position, transition=0))
    path: Path = tmp_path / "added.tec"
    assert window.controllers.cinematics.save_as(path)
    assert path.read_bytes() == before.to_bytes() == CinematicDocument.open(path).tec.to_bytes()
    assert len(document._undo) == 1


@pytest.mark.parametrize("shell", SHELLS)
def test_seed_frames_through_view_control(make_window: Callable[[], MainWindow], app: QApplication,
    object_map: tuple[MapDocument, bytes], tmp_path: Path, shell: str) -> None:
    window: MainWindow = make_window()
    window.show_document(object_map[0])
    window.session.set_document("cinematic", CinematicDocument.new())
    show_cinematic(window, app, shell, 0)
    window.controllers.cinematics.set("frame", ADD_FRAME)
    surface: CinematicSurface = CinematicSurface(object_map[0])
    router: ViewportInput = ViewportInput(surface, window.controllers)
    window.controllers.session_controller.set("tool", "Cinematics", force=True)
    router.set_effective_tool("Cinematics")
    gesture(router, Qt.MouseButton.LeftButton, [(100., 200.)])
    router.focus_out()
    document: CinematicDocument = window.session.cinematic_document
    assert document.key(0, 0).frame == -1 and document.key(1, 0).frame == 0
    expected = codec().new_tec(camera=[codec().PositionKey(frame=-1, position=(100., 200., 50.), transition=0)],
        target=[codec().PositionKey(frame=0, position=(100., 250., 0.), transition=0)])
    path: Path = tmp_path / "seed.tec"
    assert window.controllers.cinematics.save_as(path)
    assert path.read_bytes() == expected.to_bytes()


@pytest.mark.parametrize("shell", SHELLS)
def test_total_frames_save_reopen(make_window: Callable[[], MainWindow], app: QApplication,
    object_map: tuple[MapDocument, bytes], tmp_path: Path, monkeypatch: pytest.MonkeyPatch, shell: str) -> None:
    window: MainWindow = make_window()
    window.show_document(object_map[0])
    window.session.set_document("cinematic", CinematicDocument.new())
    replay: ReplayDocument = ReplayDocument.new(str(object_map[0].path.resolve()))
    window.session.set_document("replay", replay)
    editor, _panel = show_cinematic(window, app, shell, 0)
    field: QSpinBox = (window.shell.tool_pane.pages["cinematics"].controls["cinematics.total_frames"][0]
        if shell == "legacy" else editor.total_frames)
    field.lineEdit().selectAll()
    QTest.keyClicks(field.lineEdit(), str(EDITED_TOTAL_FRAMES))
    QTest.keyClick(field.lineEdit(), Qt.Key.Key_Return)
    app.processEvents()
    assert replay.frame_count == EDITED_TOTAL_FRAMES
    expected: ReplayDocument = ReplayDocument.new(str(object_map[0].path.resolve()), frame_count=EDITED_TOTAL_FRAMES)
    path: Path = tmp_path / "total.rec"
    monkeypatch.setattr(window.controllers.events.prompts, "choose_save", lambda title, directory, pattern: str(path))
    if shell == "legacy":
        save_button = window.shell.tool_pane.pages["cinematics"].controls["replay.save"][0]
    else:
        save_button = show_events(window, app, shell)[0].save_button
    QTest.mouseClick(save_button, Qt.MouseButton.LeftButton)
    app.processEvents()
    assert path.read_bytes() == expected.to_bytes()
    monkeypatch.setattr(window.controllers.events.prompts, "choose_open", lambda title, directory, pattern: str(path))
    if shell == "legacy":
        window.shell.tool_pane.pages["cinematics"].controls["replay.open"][0].click()
    else:
        next(button for button in show_events(window, app, shell)[0].findChildren(QPushButton) if button.text() == "Open").click()
    app.processEvents()
    assert window.session.replay_document.frame_count == EDITED_TOTAL_FRAMES
    assert window.controllers.cinematics.get("total_frames") == EDITED_TOTAL_FRAMES


@pytest.mark.parametrize("shell", SHELLS)
def test_hint_defaults_exhaustion_statistics_and_colour_gate(make_window: Callable[[], MainWindow], app: QApplication,
    feature_map: tuple[MapDocument, bytes], tmp_path: Path, shell: str) -> None:
    window: MainWindow = make_window()
    document: MapDocument = feature_map[0]
    window.show_document(document)
    panel = show_features(window, app, shell, "zones")
    controller = window.controllers.zones
    controller.set("token", "Retreat")
    controller.set("value", 49.)
    expected_tokens: list[str] = [token for token in HINT_TOKENS if token not in ("Base", "Retreat")]
    for token in expected_tokens:
        command_button(panel, "zones.add_hint").click()
        app.processEvents()
        assert (token, 0.) in document.zones[0].hints
    button: QPushButton = panel.findChild(QPushButton, "zones.add_hint")
    assert not button.isEnabled()
    for name, expected in (("total_count", "1"), ("minimum_size", "2"), ("maximum_size", "2"), ("average_size", "2.0")):
        widget = panel.controls["zones." + name]
        if isinstance(widget, list):
            widget = widget[0]
        assert widget.text() == expected
    colour = panel.controls["zones.colour"]
    if isinstance(colour, list):
        colour = colour[0]
    assert colour.isEnabled()
    path: Path = tmp_path / "hints.ted"
    assert document.save_copy(path).written
    reopened: MapDocument = MapDocument(path)
    assert reopened.zones[0].hints == document.zones[0].hints
    assert path.read_bytes() == document.preview_bytes


@pytest.mark.parametrize("shell", SHELLS)
@pytest.mark.parametrize("extension", ("tga", "bmp"))
def test_track_texture_browse_bytes(make_window: Callable[[], MainWindow], app: QApplication,
    feature_map: tuple[MapDocument, bytes], monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
    shell: str, extension: str) -> None:
    window: MainWindow = make_window()
    document: MapDocument = feature_map[0]
    window.show_document(document)
    panel = show_features(window, app, shell, "tracks")
    selected: Path = tmp_path / ("custom." + extension)
    patterns: list[str] = []

    def choose_open(title: str, directory: str, pattern: str) -> str:
        patterns.append(pattern)
        return str(selected)

    monkeypatch.setattr(window.controllers.tracks.prompts, "choose_open", choose_open)
    expected: MapDocument = MapDocument(document.path)
    expected.set_track_texture(0, selected.name)
    button = (panel.controls["tracks.texture"][0] if shell == "legacy"
        else command_button(panel, "tracks.browse_texture"))
    assert button.isEnabled()
    QTest.mouseClick(button, Qt.MouseButton.LeftButton)
    app.processEvents()
    assert "*.tga" in patterns[0] and "*.bmp" in patterns[0]
    assert document.tracks[0].texture == selected.name
    path: Path = tmp_path / "track.ted"
    assert document.save_copy(path).written
    assert path.read_bytes() == expected.preview_bytes
    assert MapDocument(path).tracks[0].texture == selected.name


def show_events(window: MainWindow, app: QApplication, shell: str) -> tuple[EventsEditor, object]:
    if shell == "modern":
        assert switch(window, app, "modern")[0]
        window.command_dispatcher.dispatch("tool.events")
        app.processEvents()
        editor: EventsEditor = window.shell.right_panel.controls["events.entries"]
        return editor, editor
    window.shell.tool_pane.select_page("cinematics")
    host = window.shell.tool_pane.pages["cinematics"].controls["cinematics.slot"][0]
    host.select_events()
    app.processEvents()
    return window.events_dock.editor, host.template_page


@pytest.mark.parametrize("shell", SHELLS)
def test_move_add_selection_centroid_bytes(make_window: Callable[[], MainWindow], app: QApplication,
    object_map: tuple[MapDocument, bytes], tmp_path: Path, shell: str) -> None:
    window: MainWindow = make_window()
    window.show_document(object_map[0])
    replay: ReplayDocument = ReplayDocument.new(str(object_map[0].path.resolve()))
    window.session.set_document("replay", replay)
    editor, panel = show_events(window, app, shell)
    window._set_selection({11, 12})
    window.flush_chrome()
    button = panel.controls[1225] if shell == "legacy" else editor.add_button
    QTest.mouseClick(button, Qt.MouseButton.LeftButton)
    app.processEvents()
    assert replay.entry(0).position == (50., 50., 187.5)
    expected: ReplayDocument = ReplayDocument.new(str(object_map[0].path.resolve()))
    expected.add_entry("Move", 0, 0, [11, 12], position=(50., 50., 187.5))
    path: Path = tmp_path / "move.rec"
    assert window.controllers.events.save_as(path)
    assert path.read_bytes() == expected.to_bytes()
    replay_codec: ModuleType = kernel.import_kernel_module("rec_format")
    encoded_centroid: tuple[float, ...] = tuple(replay_codec.dequantize_axis(replay_codec.quantize_axis(axis))
        for axis in (50., 50., 187.5))
    assert ReplayDocument.open(path).entry(0).position == encoded_centroid
    assert len(replay._undo) == 1


@pytest.mark.parametrize("shell", SHELLS)
@pytest.mark.parametrize("command", ("reset", "generate"))
def test_mark_all_and_preserve_only_marked_zones(make_window: Callable[[], MainWindow], app: QApplication,
    auto_connect_map: tuple[MapDocument, bytes], tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    shell: str, command: str) -> None:
    window: MainWindow = make_window()
    document: MapDocument = auto_connect_map[0]
    window.show_document(document)
    panel = show_features(window, app, shell, "zones")
    monkeypatch.setattr(window.controllers.zones.prompts, "warn", lambda title, message: None)
    before: bytes = document.preview_bytes
    command_button(panel, "zones.mark_all_user_defined").click()
    assert document.user_defined_zone_ids == {1234, 5678}
    assert document.preview_bytes == before and not document.dirty
    command_button(panel, "zones." + command).click()
    app.processEvents()
    assert any(zone.zone_id == 1234 for zone in document.zones)
    # A reopened map has fresh session flags. A manual Add marks only the new zone.
    reopened: MapDocument = MapDocument(document.path)
    window.show_document(reopened)
    app.processEvents()
    assert not reopened.user_defined_zone_ids
    command_button(panel, "zones.add").click()
    app.processEvents()
    marked: set[int] = set(reopened.user_defined_zone_ids)
    assert len(marked) == 1 and 1234 not in marked
    expected: MapDocument = MapDocument(document.path)
    expected.add_zone(None, reopened.zones[-1].centre)
    if command == "generate":
        reopened.paint_zone_cells(len(reopened.zones) - 1, ((2, 1),))
        expected.paint_zone_cells(len(expected.zones) - 1, ((2, 1),))
    expected.delete_zone(1)
    expected.delete_zone(0)
    if command == "generate":
        expected.generate_zones(preserve=True)
    else:
        expected.reset_zone_connections()
    command_button(panel, "zones." + command).click()
    app.processEvents()
    assert marked <= {zone.zone_id for zone in reopened.zones}
    assert 1234 not in {zone.zone_id for zone in reopened.zones}
    path: Path = tmp_path / "zones.ted"
    assert reopened.save_copy(path).written
    assert path.read_bytes() == expected.preview_bytes
    assert MapDocument(path).zones == reopened.zones


@pytest.mark.parametrize("shell", SHELLS)
def test_attack_targetable_hardpoint_choices_and_numeric_crc(make_window: Callable[[], MainWindow], app: QApplication,
    object_map: tuple[MapDocument, bytes], tmp_path: Path, shell: str) -> None:
    window: MainWindow = make_window()
    window.show_document(object_map[0])
    xml: Path = tmp_path / "Data" / "XML"
    xml.mkdir(parents=True)
    (xml / "GameObjectFiles.xml").write_text("<Files><File>Units.xml</File></Files>")
    (xml / "Units.xml").write_text('<Objects><SpaceUnit Name="BASE"><HardPoints>HP_GOOD, HP_HIDDEN</HardPoints></SpaceUnit>'
        '<SpaceUnit Name="PROP_A"><Variant_Of_Existing_Type>BASE</Variant_Of_Existing_Type></SpaceUnit></Objects>')
    (xml / "HardPointDataFiles.xml").write_text("<Files><File>HardPoints.xml</File></Files>")
    (xml / "HardPoints.xml").write_text('<HardPoints><HardPoint Name="HP_GOOD"><Is_Targetable>Yes</Is_Targetable></HardPoint>'
        '<HardPoint Name="HP_HIDDEN"><Is_Targetable>No</Is_Targetable></HardPoint></HardPoints>')
    window.game_data = GameData(tmp_path)
    window.type_names = {object_map[0].object(11).type_crc: "PROP_A"}
    replay: ReplayDocument = ReplayDocument.new(str(object_map[0].path.resolve()))
    row: int = replay.add_entry("Attack", 0, 0, [12])
    replay.set_entry_field(row, "target", 11)
    window.session.set_document("replay", replay)
    window._update_cinematic()
    editor, panel = show_events(window, app, shell)
    choices: QComboBox = panel.controls[1209] if shell == "legacy" else editor.hard_point_choices
    assert choices.isEnabled() and [choices.itemText(index) for index in range(choices.count())] == ["HP_GOOD"]
    choices.setCurrentIndex(0)
    choices.activated.emit(0)
    assert replay.entry(0).hard_point == hard_point_crc("HP_GOOD")
    path: Path = tmp_path / "attack.rec"
    assert window.controllers.events.save_as(path)
    expected = ReplayDocument.new(str(object_map[0].path.resolve()))
    expected.add_entry("Attack", 0, 0, [12])
    expected.set_entry_field(0, "target", 11)
    expected.set_entry_field(0, "hard_point", hard_point_crc("HP_GOOD"))
    assert path.read_bytes() == expected.to_bytes()
    editor.hard_point.setValue(123456)
    editor.hard_point.editingFinished.emit()
    assert replay.entry(0).hard_point == 123456
    assert window.controllers.events.save_as(path)
    assert ReplayDocument.open(path).entry(0).hard_point == 123456
    editor.type_combo.setCurrentText("Move")
    assert not choices.isEnabled() and choices.count() == 0


@pytest.mark.parametrize("shell", SHELLS)
def test_fog_out_of_range_keeps_numeric_editor(make_window: Callable[[], MainWindow], app: QApplication,
    shell: str) -> None:
    window: MainWindow = make_window()
    document: CinematicDocument = CinematicDocument(codec().new_tec(fog=[codec().PositionKey(position=(2., -1., 0.))]))
    window.session.set_document("cinematic", document)
    editor, panel = show_cinematic(window, app, shell, 8)
    before: bytes = document.tec.to_bytes()
    button = panel.controls[1057] if shell == "legacy" else editor.fog_colour
    button.click()
    app.processEvents()
    assert editor.fog_colour.dialog is None and document.tec.to_bytes() == before
    field = (editor.table.cellWidget(0, editor.columns.index(("position", 0))) if shell == "legacy"
             else editor.selected_key_fields["position", 0])
    assert field.isEnabled()


@pytest.mark.parametrize("shell", SHELLS)
def test_zone_statistics_multiple_and_empty(make_window: Callable[[], MainWindow], app: QApplication,
    zone_geometry_map: tuple[MapDocument, bytes], shell: str) -> None:
    window: MainWindow = make_window()
    document: MapDocument = zone_geometry_map[0]
    window.show_document(document)
    panel = show_features(window, app, shell, "zones")
    for name, expected in (("total_count", "2"), ("minimum_size", "1"), ("maximum_size", "2"), ("average_size", "1.5")):
        widget = panel.controls["zones." + name]
        if isinstance(widget, list):
            widget = widget[0]
        assert widget.text() == expected
    preserve = panel.controls["zones.preserve"]
    if isinstance(preserve, list):
        preserve = preserve[0]
    if shell == "legacy":
        preserve.setChecked(False)
    else:
        window.controllers.zones.set("preserve", False)
    command_button(panel, "zones.reset").click()
    app.processEvents()
    assert not document.zones
    for name in ("total_count", "minimum_size", "maximum_size", "average_size"):
        widget = panel.controls["zones." + name]
        if isinstance(widget, list):
            widget = widget[0]
        assert float(widget.text()) == 0.


@pytest.mark.parametrize("shell", SHELLS)
@pytest.mark.parametrize("preserve", (True, False))
def test_generate_preserves_empty_user_zones(make_window: Callable[[], MainWindow], app: QApplication,
    feature_map: tuple[MapDocument, bytes], tmp_path: Path,
    shell: str, preserve: bool) -> None:
    from tededit.controllers.base import Prompts

    window: MainWindow = make_window()
    window.controllers.prompts = Prompts()
    document: MapDocument = feature_map[0]
    window.show_document(document)
    panel = show_features(window, app, shell, "zones")
    command_button(panel, "zones.add").click()
    app.processEvents()
    zone = document.zones[-1]
    assert not zone.cells
    before: bytes = document.preview_bytes
    labels: tuple[str, ...] = document.history.labels
    checkbox = panel.controls["zones.preserve"]
    if isinstance(checkbox, list):
        checkbox = checkbox[0]
    if window.controllers.zones.get("preserve") != preserve:
        if shell == "modern":
            QTest.mouseClick(checkbox, Qt.MouseButton.LeftButton)
        else:
            checkbox.click()
    assert window.controllers.zones.get("preserve") == preserve
    expected: MapDocument = MapDocument.from_bytes(before)
    for index in reversed(range(len(expected.zones))):
        if not preserve or expected.zones[index].zone_id != zone.zone_id:
            expected.delete_zone(index)
    expected.generate_zones(preserve=preserve)
    command_button(panel, "zones.generate").click()
    app.processEvents()
    assert document.preview_bytes == expected.preview_bytes
    assert len(document.history.labels) == len(labels) + 1
    if preserve:
        retained = next(record for record in document.zones if record.zone_id == zone.zone_id)
        assert retained.centre == zone.centre and retained.name == zone.name and not retained.cells
    else:
        assert zone.zone_id not in {record.zone_id for record in document.zones}
    path: Path = tmp_path / "generated.ted"
    assert document.save_copy(path).written and path.read_bytes() == expected.preview_bytes
    assert document.undo() and document.preview_bytes == before
    assert document.redo() and document.preview_bytes == expected.preview_bytes
