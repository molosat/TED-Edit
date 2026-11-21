"""Drive new kernel parity APIs through both shells; verify bytes and undo transactions.
Profiles and prompts are isolated by the repository fixtures.
"""

from collections.abc import Callable
from pathlib import Path
import struct
from typing import Any

import pytest
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QDialog, QDialogButtonBox, QFileDialog

from tededit import fields, kernel
from tededit.document import MapDocument
from tededit.ui.main_window import MainWindow
from tededit.ui.map_properties_dialog import MapPropertiesDialog
from tededit.ui.transform_dialogs import ResizeMapDialog
from test_ui_parity_wave2 import wave_window, drive_dialog, click_button  # noqa: F401
from test_parity_wave2_sequences_ai_tracks import show_features
from test_ui_nature_parity import open_nature
from test_features import feature_map, settings_map  # noqa: F401
from editing_helpers import app, fake_3d, make_window  # noqa: F401

SHELLS = ("legacy", "modern")
CHOSEN_RGB = (0.125, 0.5, 0.75)
STORED_ALPHA_RATIO = 0.375
CHUNK_HEADER_BYTES = 8
LAND_PATCH_COUNTS = (13, 20)
SPACE_EXTENT_WORLD_UNITS = (12000., 8000.)
RESIZED_SPACE_WORLD_UNITS = (15000., 10000.)


@pytest.mark.parametrize("shell", SHELLS)
def test_zone_colour_picker_bytes_and_cancel(make_window: Callable[[], MainWindow], app: QApplication,
    feature_map: tuple[MapDocument, bytes], tmp_path: Path, shell: str) -> None:
    source: MapDocument = feature_map[0]
    original_colour: bytes = struct.pack("<4f", *source.zones[0].colour)
    initial_colour: bytes = struct.pack("<4f", 0., 0., 0., STORED_ALPHA_RATIO)
    before: bytes = source.preview_bytes.replace(original_colour, initial_colour, 1)
    document: MapDocument = MapDocument.from_bytes(before)
    window: MainWindow = make_window()
    window.show_document(document)
    panel: Any = show_features(window, app, shell, "zones")
    control: Any = panel.controls["zones.colour"]
    if isinstance(control, list):
        control = control[0]
    button: Any = control if shell == "legacy" else control.button
    assert button.isEnabled()
    QTest.mouseClick(button, Qt.MouseButton.LeftButton)
    app.processEvents()
    assert control.dialog is not None and not control.dialog.isModal()
    control.dialog.setCurrentColor(QColor.fromRgbF(*CHOSEN_RGB))
    app.processEvents()
    assert document.preview_bytes == before and not document.dirty
    control.dialog.reject()
    app.processEvents()
    assert document.preview_bytes == before and not document.can_undo
    QTest.mouseClick(button, Qt.MouseButton.LeftButton)
    app.processEvents()
    control.dialog.setCurrentColor(QColor.fromRgbF(*CHOSEN_RGB))
    chosen: tuple[float, float, float] = tuple(
        getattr(control.dialog.currentColor(), channel)() for channel in ("redF", "greenF", "blueF"))
    control.dialog.accept()
    app.processEvents()
    expected: bytes = before.replace(initial_colour, struct.pack("<4f", *chosen, STORED_ALPHA_RATIO), 1)
    assert document.preview_bytes == expected and document.dirty
    assert len(document.history.labels) == 1
    assert document.zones[0].colour[-1] == STORED_ALPHA_RATIO
    path: Path = tmp_path / "colour.ted"
    assert document.save_copy(path).written and path.read_bytes() == expected
    assert document.undo() and document.preview_bytes == before
    assert document.redo() and document.preview_bytes == expected


@pytest.mark.parametrize("patches", LAND_PATCH_COUNTS)
def test_properties_large_land_resize_bytes(wave_window: MainWindow, monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path, patches: int) -> None:
    window: MainWindow = wave_window
    document: MapDocument = window.document
    before: bytes = document.preview_bytes
    expected: bytes = kernel.import_kernel_module("ted_canvas").resize_land(before, (patches, 1))
    edit: Any = kernel.import_kernel_module("ted_edit")
    expected, _ = edit.apply_edits(expected, [edit.SetField("map.name", None, "Resized")], "land")

    def choose(dialog: MapPropertiesDialog) -> None:
        assert dialog.width_patches.maximum() == kernel.LAND_PATCH_LIMIT
        dialog.width_patches.setValue(patches)
        dialog.editors["map.name"].line.setText("Resized")
        assert document.preview_bytes == before
        click_button(dialog, QDialogButtonBox.StandardButton.Ok)
        assert dialog.result() == QDialog.DialogCode.Accepted, dialog.refusal.text()

    drive_dialog(monkeypatch, MapPropertiesDialog, window.command_actions["map.properties"].trigger, choose)
    assert document.preview_bytes == expected and document.history.labels == ("Map Properties",)
    path: Path = tmp_path / "large.ted"
    assert document.save_copy(path).written and path.read_bytes() == expected
    assert document.undo() and document.preview_bytes == before
    assert document.redo() and document.preview_bytes == expected


def test_properties_space_resize_bytes(wave_window: MainWindow, monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path) -> None:
    window: MainWindow = wave_window
    document: MapDocument = MapDocument.new("space", extent="12000x8000")
    window.show_document(document)
    before: bytes = document.preview_bytes
    expected: bytes = kernel.import_kernel_module("ted_canvas").resize_space(before, RESIZED_SPACE_WORLD_UNITS)

    def choose(dialog: MapPropertiesDialog) -> None:
        assert dialog.width_patches.value() == SPACE_EXTENT_WORLD_UNITS[0]
        dialog.width_patches.setValue(int(RESIZED_SPACE_WORLD_UNITS[0]))
        dialog.height_patches.setValue(int(RESIZED_SPACE_WORLD_UNITS[1]))
        click_button(dialog, QDialogButtonBox.StandardButton.Ok)
        assert dialog.result() == QDialog.DialogCode.Accepted, dialog.refusal.text()

    drive_dialog(monkeypatch, MapPropertiesDialog, window.command_actions["map.properties"].trigger, choose)
    assert document.preview_bytes == expected and document.history.labels == ("Map Properties",)
    assert document.to_model().space_extent == RESIZED_SPACE_WORLD_UNITS
    path: Path = tmp_path / "space.ted"
    assert document.save_copy(path).written and path.read_bytes() == expected
    assert document.undo() and document.preview_bytes == before
    assert document.to_model().space_extent == SPACE_EXTENT_WORLD_UNITS
    assert document.redo() and document.preview_bytes == expected


@pytest.mark.parametrize("carrier", ("teams", "insets"))
@pytest.mark.parametrize("dialog_class", (ResizeMapDialog, MapPropertiesDialog))
def test_space_resize_refusal_keeps_history(wave_window: MainWindow, monkeypatch: pytest.MonkeyPatch,
    carrier: str, dialog_class: type[QDialog]) -> None:
    window: MainWindow = wave_window
    document: MapDocument = MapDocument.new("space", extent="12000x8000")
    if carrier == "teams":
        # An empty root team table still needs the kernel's normalized-position evidence.
        raw: bytes = document.preview_bytes + struct.pack("<II", 2, 0x80000000)
        document = MapDocument.from_bytes(raw)
    else:
        document.apply_map_properties((("map.space_playable_min", (-500., -500., 0.)),
                                       ("map.space_playable_max", (500., 500., 0.))))
    window.show_document(document)
    before: bytes = document.preview_bytes
    labels: tuple[str, ...] = document.history.labels
    canvas: Any = kernel.import_kernel_module("ted_canvas")
    with pytest.raises(canvas.CanvasRefusal) as error:
        canvas.resize_space(before, (1000., 1000.))
    message: str = kernel.error_message(error.value)

    def choose(dialog: Any) -> None:
        dialog.width_patches.setValue(kernel.SPACE_MIN_EXTENT_WORLD_UNITS)
        dialog.height_patches.setValue(kernel.SPACE_MIN_EXTENT_WORLD_UNITS)
        click_button(dialog, QDialogButtonBox.StandardButton.Ok)
        if dialog_class is MapPropertiesDialog:
            assert message in dialog.refusal.text()
            click_button(dialog, QDialogButtonBox.StandardButton.Cancel)

    action: Any = window.resize_map_action if dialog_class is ResizeMapDialog else window.command_actions["map.properties"]
    drive_dialog(monkeypatch, dialog_class, action.trigger, choose)
    assert message in window.statusBar().currentMessage()
    assert document.preview_bytes == before and document.history.labels == labels
    assert document.history.stroke is None


@pytest.mark.parametrize("shell", SHELLS)
def test_space_nature_export_import_bytes(make_window: Callable[[], MainWindow], app: QApplication,
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, shell: str) -> None:
    window: MainWindow = make_window()
    document: MapDocument = MapDocument.new("space")
    window.show_document(document)
    controls: Any = open_nature(window, app, shell)
    before: bytes = document.preview_bytes
    listing: Any = kernel.import_kernel_module("ted_format").parse(before).find_all(
        (("c", 1), ("c", 0x100), ("c", 4)))[0]
    expected_tee: bytes = before[listing.src_span.offset + CHUNK_HEADER_BYTES:
                                 listing.src_span.offset + listing.src_span.length]
    path: Path = tmp_path / "space.tee"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *args: (str(path), ""))
    assert controls.save.isEnabled()
    controls.save.click()
    assert path.read_bytes() == expected_tee and not document.dirty and not document.can_undo
    source: MapDocument = MapDocument.new("space")
    source.set_field("env.sun_intensity", {"env": 0}, 0.375)
    incoming: bytes = source.export_environment_set()
    path.write_bytes(incoming)
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *args: (str(path), ""))
    load: Any = (window.shell.tool_pane.pages["environment"].controls["environment.load"][0]
        if shell == "legacy" else window.shell.right_panel.controls["environment.fields"].environment_buttons["load"])
    assert load.isEnabled()
    load.click()
    app.processEvents()
    expected: bytes = kernel.import_kernel_module("ted_envsets").load_tee(before, incoming)
    assert document.preview_bytes == expected and document.dirty and len(document.history.labels) == 1
    output: Path = tmp_path / "nature-space.ted"
    assert document.save_copy(output).written and output.read_bytes() == expected
    assert MapDocument(output).export_environment_set() == incoming
    assert document.undo() and document.preview_bytes == before
    assert document.redo() and document.preview_bytes == expected


@pytest.mark.parametrize("shell", SHELLS)
def test_zone_colour_outside_picker_range_is_disabled(make_window: Callable[[], MainWindow], app: QApplication,
    feature_map: tuple[MapDocument, bytes], shell: str) -> None:
    source: MapDocument = feature_map[0]
    original: bytes = struct.pack("<4f", *source.zones[0].colour)
    outside_picker: bytes = struct.pack("<4f", 2., 0., 0., STORED_ALPHA_RATIO)
    before: bytes = source.preview_bytes.replace(original, outside_picker, 1)
    window: MainWindow = make_window()
    document: MapDocument = MapDocument.from_bytes(before)
    window.show_document(document)
    panel: Any = show_features(window, app, shell, "zones")
    control: Any = panel.controls["zones.colour"]
    if isinstance(control, list):
        control = control[0]
    assert not control.isEnabled()
    assert "0..1" in control.toolTip() or "0..1" in control.statusTip()
    assert document.preview_bytes == before and not document.can_undo


def test_properties_resize_insets_and_rollback(wave_window: MainWindow, monkeypatch: pytest.MonkeyPatch) -> None:
    window: MainWindow = wave_window
    document: MapDocument = window.document
    # New's original 640-unit insets overlap on a one-patch canvas; use a valid edited rectangle.
    document.apply_map_properties((("map.playable_min", (0., 0., 0.)),
                                   ("map.playable_max", (600., 600., 0.))))
    document = MapDocument.from_bytes(document.preview_bytes, document.path)
    window.show_document(document)
    before: bytes = document.preview_bytes
    original_maximum: Any = fields.read_value(document, "map.playable_max")
    grown_patches = 2
    patch_width_world_units: int = kernel.LAND_PATCH_CELLS * kernel.TERRAIN_CELL_WORLD_UNITS

    def keep_corner(dialog: MapPropertiesDialog) -> None:
        dialog.width_patches.setValue(grown_patches)
        dialog.edges["Right"].setValue(dialog.initial_edges["Right"] + patch_width_world_units)
        click_button(dialog, QDialogButtonBox.StandardButton.Ok)
        assert dialog.result() == QDialog.DialogCode.Accepted, dialog.refusal.text()

    drive_dialog(monkeypatch, MapPropertiesDialog, window.command_actions["map.properties"].trigger, keep_corner)
    assert fields.read_value(document, "map.playable_max") == original_maximum
    assert len(document.history.labels) == 1
    assert document.undo() and document.preview_bytes == before
    labels: tuple[str, ...] = document.history.labels
    assert document.can_redo

    def invalid_after_resize(dialog: MapPropertiesDialog) -> None:
        dialog.width_patches.setValue(kernel.LAND_PATCH_LIMIT)
        inset_world_units = 1000.
        dialog.edges["Left"].setValue(inset_world_units)
        assert dialog.edges["Left"].value() == inset_world_units
        dialog.editors["map.name"].line.setText("Rolled back")
        dialog.advanced.setChecked(True)
        for spin in dialog.editors["map.playable_min"].spins:
            spin.setValue(inset_world_units)
        for spin in dialog.editors["map.playable_max"].spins:
            spin.setValue(0.)
        click_button(dialog, QDialogButtonBox.StandardButton.Ok)
        assert "inverted" in dialog.refusal.text()
        click_button(dialog, QDialogButtonBox.StandardButton.Cancel)

    drive_dialog(monkeypatch, MapPropertiesDialog, window.command_actions["map.properties"].trigger, invalid_after_resize)
    assert document.preview_bytes == before and document.history.labels == labels and document.can_redo
    assert document.width == kernel.LAND_PATCH_CELLS + 1
    assert document.history.stroke is None
