"""Drive Wave 2 controls in both shells using isolated profiles and verify saved file bytes."""

from collections.abc import Callable
from pathlib import Path
import struct
from typing import Any

import numpy as np
import pytest
from PySide6.QtCore import QTimer, Qt
from PySide6.QtTest import QTest
from PySide6.QtGui import QAction
from PySide6.QtWidgets import QApplication, QDialog, QDialogButtonBox, QLineEdit, QPushButton

from tededit import fields, kernel
from tededit.d3d.camera import EditorCamera
from tededit.ui.classic.pane import ClassicPage
from tededit.ui.classic.field_row import ClassicField
from tededit.ui.shells.right_panel import RightPanel
from tededit.dds import decode_tga
from tededit.document import MapDocument
from tededit.map_preview import MAP_PREVIEW_SIZE_PX, render_map_preview
from tededit.tga import HEADER
from tededit.ui import main_window
from tededit.ui.main_window import MainWindow
from tededit.ui.map_properties_dialog import MapPropertiesDialog
from tededit.ui.new_map_dialog import NewMapDialog
from tededit.ui.preview_dialog import PreviewDialog
from tededit.ui.resource_dialog import AvailableResourcesDialog
from tededit.ui.transform_dialogs import ResizeMapDialog
from editing_helpers import app, fake_3d, make_window  # noqa: F401
from test_ui_interface_switch import switch

SHELLS: tuple[str, ...] = ("legacy", "modern")
MAX_TEST_PLAYERS = 128
MAX_TEST_LEVELS = 5
LARGE_PATCH_COUNTS: tuple[int, ...] = (13, 20)
TEST_PATCH_CELLS = 31
PIXEL_CHANNEL_COUNT = 4


@pytest.fixture(params=SHELLS)
def wave_window(request: pytest.FixtureRequest, make_window: Callable[[], MainWindow],
                app: QApplication, tmp_path: Path) -> MainWindow:
    window: MainWindow = make_window()
    document: MapDocument = MapDocument.new("land", patches="1x1")
    assert document.save(tmp_path / "wave-map.ted").written
    window.show_document(document)
    assert switch(window, app, request.param) == (True, "")
    window.activateWindow()
    app.processEvents()
    return window


def drive_dialog(monkeypatch: pytest.MonkeyPatch, dialog_class: type[QDialog],
                 trigger: Callable[[], object], interact: Callable[[Any], None]) -> None:
    original_exec: Callable[[QDialog], int] = dialog_class.exec
    visited: list[QDialog] = []
    errors: list[BaseException] = []

    def execute(dialog: QDialog) -> int:
        visited.append(dialog)

        def drive() -> None:
            try:
                interact(dialog)
            except BaseException as exc:
                errors.append(exc)
                dialog.reject()

        QTimer.singleShot(0, drive)
        return original_exec(dialog)

    with monkeypatch.context() as patcher:
        patcher.setattr(dialog_class, "exec", execute)
        trigger()
    assert len(visited) == 1
    if errors:
        raise errors[0]


def click_button(dialog: QDialog, role: QDialogButtonBox.StandardButton) -> None:
    button: QPushButton = dialog.findChild(QDialogButtonBox).button(role)
    assert button.isEnabled()
    QTest.mouseClick(button, Qt.MouseButton.LeftButton)


def material_browse_button(window: MainWindow, app: QApplication) -> QPushButton:
    if window.shell.name == "legacy":
        assert window.shell.tool_pane.select_page("texture")
        page: ClassicPage = window.shell.tool_pane.pages["texture"]
        page.refresh()
        field: ClassicField = next(control for control in page.controls["texture.layer_material"]
                     if control.name == "terrain.layer_color")
        return field.resource.choose
    assert window.shell.activate_entry("Texture")
    panel: RightPanel = window.shell.right_panel
    panel.focus_details("texture", "texture.layer_material")
    app.processEvents()
    return panel.controls["texture.layer_material"].editors["terrain.layer_color"].resource


@pytest.mark.parametrize("initialize", (False, True))
def test_resource_picker_both_shells(wave_window: MainWindow, app: QApplication,
                                    monkeypatch: pytest.MonkeyPatch, initialize: bool) -> None:
    window: MainWindow = wave_window
    document: MapDocument = window.document
    target: dict[str, int] = {"slot": 0}
    document.set_field("terrain.layer_normal", target, "preserved_normal")
    window._set_texture_catalog(frozenset(("parity_rock", "parity_rock_b", "plain")))
    before: bytes = document.preview_bytes
    button: QPushButton = material_browse_button(window, app)

    def choose(dialog: AvailableResourcesDialog) -> None:
        QTest.keyClicks(dialog.filter, "ROCK")
        shown: list[str] = [dialog.resources.item(index).text() for index in range(dialog.resources.count())
                           if not dialog.resources.item(index).isHidden()]
        assert shown == ["parity_rock"]
        dialog.resources.setCurrentRow(dialog.names.index("parity_rock"))
        assert dialog.matching_bump.isEnabled() and dialog.matching_bump.isChecked()
        if not initialize:
            QTest.mouseClick(dialog.matching_bump, Qt.MouseButton.LeftButton)
        assert document.preview_bytes == before
        click_button(dialog, QDialogButtonBox.StandardButton.Ok)

    drive_dialog(monkeypatch, AvailableResourcesDialog, button.click, choose)
    expected_normal: str = "parity_rock_b" if initialize else "preserved_normal"
    assert fields.read_value(document, "terrain.layer_color", target) == "parity_rock"
    assert fields.read_value(document, "terrain.layer_normal", target) == expected_normal
    assert document.save().written
    written: bytes = document.path.read_bytes()
    assert b"parity_rock\x00" in written and expected_normal.encode("ascii") + b"\x00" in written
    reopened: MapDocument = MapDocument(document.path)
    assert fields.read_value(reopened, "terrain.layer_normal", target) == expected_normal
    assert document.undo() and document.preview_bytes == before


def test_resource_cancel_and_missing_companion(wave_window: MainWindow, app: QApplication,
                                               monkeypatch: pytest.MonkeyPatch) -> None:
    window: MainWindow = wave_window
    document: MapDocument = window.document
    window._set_texture_catalog(frozenset(("plain",)))
    before: tuple[bytes, object] = (document.preview_bytes, document.history.labels)
    button: QPushButton = material_browse_button(window, app)

    def cancel(dialog: AvailableResourcesDialog) -> None:
        dialog.name.setText("plain")
        assert not dialog.matching_bump.isEnabled() and not dialog.matching_bump.isChecked()
        click_button(dialog, QDialogButtonBox.StandardButton.Cancel)

    drive_dialog(monkeypatch, AvailableResourcesDialog, button.click, cancel)
    assert (document.preview_bytes, document.history.labels) == before


def test_properties_transaction_and_output(wave_window: MainWindow, monkeypatch: pytest.MonkeyPatch) -> None:
    window: MainWindow = wave_window
    document: MapDocument = window.document
    before: bytes = document.preview_bytes
    lower: tuple[float, float, float] | None
    upper: tuple[float, float, float] | None
    lower, upper = document.playable_corners()
    assert lower is not None and upper is not None

    def edit(dialog: MapPropertiesDialog) -> None:
        dialog.editors["map.name"].line.setText("Parity Map")
        dialog.player_mode.setCurrentIndex(1)
        dialog.player_mode.activated.emit(1)
        assert dialog.players.isEnabled() and dialog.players.value() >= 2
        assert dialog.players.maximum() == MAX_TEST_PLAYERS
        dialog.players.setValue(1)
        assert dialog.player_mode.currentIndex() == 0 and not dialog.players.isEnabled()
        dialog.player_mode.setCurrentIndex(1)
        dialog.player_mode.activated.emit(1)
        dialog.players.setValue(MAX_TEST_PLAYERS)
        assert (dialog.levels.minimum(), dialog.levels.maximum()) == (0, MAX_TEST_LEVELS)
        dialog.levels.setValue(MAX_TEST_LEVELS)
        dialog.edges["Left"].setValue(10)
        dialog.edges["Bottom"].setValue(15)
        dialog.edges["Right"].setValue(25)
        dialog.edges["Top"].setValue(30)
        assert dialog.vertices_per_patch.text() == "32"
        assert document.preview_bytes == before
        click_button(dialog, QDialogButtonBox.StandardButton.Ok)
        assert dialog.result() == QDialog.DialogCode.Accepted, dialog.refusal.text()

    drive_dialog(monkeypatch, MapPropertiesDialog, window.command_actions["map.properties"].trigger, edit)
    assert document.history.labels[-1] == "Map Properties"
    assert fields.read_value(document, "map.num_players") == MAX_TEST_PLAYERS
    assert fields.read_value(document, "map.levels") == MAX_TEST_LEVELS
    assert fields.read_value(document, "map.playable_min") == pytest.approx((10, 15, lower[2]))
    assert fields.read_value(document, "map.playable_max") == pytest.approx((615, 610, upper[2]))
    assert document.save().written
    written: bytes = document.path.read_bytes()
    reopened: MapDocument = MapDocument(document.path)
    assert fields.read_value(reopened, "map.num_players") == MAX_TEST_PLAYERS
    assert fields.read_value(reopened, "map.levels") == MAX_TEST_LEVELS
    assert "Parity Map".encode("utf-16-le") in written
    assert struct.pack("<3f", 10, 15, lower[2]) in written
    assert struct.pack("<3f", 615, 610, upper[2]) in written
    assert document.undo() and document.preview_bytes == before
    assert document.redo()
    assert fields.read_value(document, "map.name") == "Parity Map"


def test_properties_cancel_noop_and_invalid(wave_window: MainWindow, monkeypatch: pytest.MonkeyPatch) -> None:
    window: MainWindow = wave_window
    document: MapDocument = window.document
    before: tuple[bytes, object, bool] = (document.preview_bytes, document.history.labels, document.dirty)

    def cancel(dialog: MapPropertiesDialog) -> None:
        dialog.editors["map.name"].line.setText("Cancelled")
        click_button(dialog, QDialogButtonBox.StandardButton.Cancel)

    drive_dialog(monkeypatch, MapPropertiesDialog, window.command_actions["map.properties"].trigger, cancel)
    assert (document.preview_bytes, document.history.labels, document.dirty) == before
    drive_dialog(monkeypatch, MapPropertiesDialog, window.command_actions["map.properties"].trigger,
                 lambda dialog: click_button(dialog, QDialogButtonBox.StandardButton.Ok))
    assert (document.preview_bytes, document.history.labels, document.dirty) == before

    def invalid(dialog: MapPropertiesDialog) -> None:
        dialog.editors["map.name"].line.setText("Must roll back")
        dialog.edges["Left"].setValue(639)
        dialog.edges["Right"].setValue(640)
        click_button(dialog, QDialogButtonBox.StandardButton.Ok)
        assert "inverted" in dialog.refusal.text()
        assert document.preview_bytes == before[0]
        click_button(dialog, QDialogButtonBox.StandardButton.Cancel)

    drive_dialog(monkeypatch, MapPropertiesDialog, window.command_actions["map.properties"].trigger, invalid)
    assert (document.preview_bytes, document.history.labels, document.dirty) == before


@pytest.mark.parametrize("patches", LARGE_PATCH_COUNTS)
def test_new_large_land_controls_and_bytes(wave_window: MainWindow, monkeypatch: pytest.MonkeyPatch,
                                           tmp_path: Path, patches: int) -> None:
    window: MainWindow = wave_window
    height_patches: int = LARGE_PATCH_COUNTS[0] if patches == LARGE_PATCH_COUNTS[1] else LARGE_PATCH_COUNTS[1]

    def choose(dialog: NewMapDialog) -> None:
        dialog.width_patches.setValue(patches)
        dialog.height_patches.setValue(height_patches)
        assert dialog.width_patches.maximum() == 20
        click_button(dialog, QDialogButtonBox.StandardButton.Ok)

    drive_dialog(monkeypatch, NewMapDialog, window.new_land_action.trigger, choose)
    document: MapDocument = window.document
    assert (document.width, document.height) == (TEST_PATCH_CELLS * patches + 1, TEST_PATCH_CELLS * height_patches + 1)
    path: Path = tmp_path / f"new-{patches}.ted"
    assert document.save(path).written
    assert path.read_bytes() == document.preview_bytes
    reopened: MapDocument = MapDocument(path)
    assert (reopened.width, reopened.height) == (document.width, document.height)


def test_resize_land_controls_and_bytes(wave_window: MainWindow, monkeypatch: pytest.MonkeyPatch) -> None:
    window: MainWindow = wave_window
    document: MapDocument = window.document
    before: bytes = document.preview_bytes

    def choose(dialog: ResizeMapDialog) -> None:
        dialog.width_patches.setValue(2)
        dialog.height_patches.setValue(1)
        click_button(dialog, QDialogButtonBox.StandardButton.Ok)

    drive_dialog(monkeypatch, ResizeMapDialog, window.resize_map_action.trigger, choose)
    assert (document.width, document.height) == (63, 32)
    assert document.save().written
    assert document.path.read_bytes() == document.preview_bytes
    assert document.undo() and document.preview_bytes == before

    def large(dialog: ResizeMapDialog) -> None:
        assert dialog.width_patches.maximum() == 20
        dialog.width_patches.setValue(20)
        click_button(dialog, QDialogButtonBox.StandardButton.Ok)

    drive_dialog(monkeypatch, ResizeMapDialog, window.resize_map_action.trigger, large)
    assert document.width == TEST_PATCH_CELLS * 20 + 1
    assert document.save().written and document.path.read_bytes() == document.preview_bytes
    assert document.undo() and document.preview_bytes == before


def test_space_resize_controls_and_bytes(wave_window: MainWindow, tmp_path: Path,
                                                  monkeypatch: pytest.MonkeyPatch) -> None:
    window: MainWindow = wave_window
    document: MapDocument = MapDocument.new("space", extent="12000x8000")
    window.show_document(document)
    before: bytes = document.preview_bytes

    def choose(dialog: ResizeMapDialog) -> None:
        assert dialog.space
        assert (dialog.width_patches.value(), dialog.height_patches.value()) == (12000, 8000)
        assert (dialog.width_patches.minimum(), dialog.width_patches.maximum()) == (1000, 100000)
        dialog.width_patches.setValue(15000)
        dialog.height_patches.setValue(4000)
        click_button(dialog, QDialogButtonBox.StandardButton.Ok)

    drive_dialog(monkeypatch, ResizeMapDialog, window.resize_map_action.trigger, choose)
    expected: bytes = kernel.import_kernel_module("ted_canvas").resize_space(before, (15000., 4000.))
    assert document.preview_bytes == expected and document.space_extent == (15000., 4000.)
    assert document.dirty and document.can_undo
    assert document.undo() and document.preview_bytes == before
    assert document.space_extent == (12000., 8000.)
    assert document.redo() and document.preview_bytes == expected
    path: Path = tmp_path / "resized-space.ted"
    assert document.save(path).written and path.read_bytes() == expected



def test_original_preview_tga_controls_and_bytes(wave_window: MainWindow, monkeypatch: pytest.MonkeyPatch,
                                                 tmp_path: Path) -> None:
    window: MainWindow = wave_window
    document: MapDocument = window.document
    document.compute_shadows()
    clean_image: np.ndarray = render_map_preview(document)
    document.heights[0, 0] += 20
    expected: np.ndarray = render_map_preview(document)
    assert np.any(expected != clean_image)
    before: tuple[bytes, object, bool] = (document.preview_bytes, document.history.labels, document.dirty)
    root: Path = tmp_path / "mod"
    monkeypatch.setattr(window, "choose_mod_folder", lambda: str(root))

    def export(dialog: PreviewDialog) -> None:
        click_button(dialog, QDialogButtonBox.StandardButton.Save)

    drive_dialog(monkeypatch, PreviewDialog, window.map_preview_action.trigger, export)
    path: Path = root / "Data/Art/Textures/MapPreview/wave-map.tga"
    written: bytes = path.read_bytes()
    assert HEADER.unpack(written[:HEADER.size])[-4:] == (MAP_PREVIEW_SIZE_PX, MAP_PREVIEW_SIZE_PX, 32, 8)
    assert len(written) == HEADER.size + MAP_PREVIEW_SIZE_PX ** 2 * PIXEL_CHANNEL_COUNT
    np.testing.assert_array_equal(decode_tga(written), expected)
    assert written[HEADER.size:HEADER.size + PIXEL_CHANNEL_COUNT] == expected[-1, 0, [2, 1, 0, 3]].tobytes()
    assert (document.preview_bytes, document.history.labels, document.dirty) == before
    assert window.export_preview_action.data() == "file.export_preview"

    def cancel(dialog: PreviewDialog) -> None:
        assert not dialog.findChild(QDialogButtonBox).button(QDialogButtonBox.StandardButton.Save).isEnabled()
        click_button(dialog, QDialogButtonBox.StandardButton.Cancel)

    drive_dialog(monkeypatch, PreviewDialog, window.map_preview_action.trigger, cancel)
    assert path.read_bytes() == written


def test_camera_toggle_and_shortcut_context(wave_window: MainWindow, app: QApplication,
                                            monkeypatch: pytest.MonkeyPatch) -> None:
    window: MainWindow = wave_window
    document: MapDocument = window.document
    pose: EditorCamera = window.controllers.camera.current()
    before: bytes = document.preview_bytes
    action: QAction = (window.shell.classic_menus.proxies["camera.game"] if window.shell.name == "legacy"
              else window.command_actions["camera.game"])
    action.trigger()
    assert window.controllers.camera.get("mode") == "Game camera"
    action.trigger()
    assert window.controllers.camera.get("mode") == "Perspective"
    from tededit.camera_math import same_pose
    assert same_pose(window.controllers.camera.current(), pose)
    assert document.preview_bytes == before and not document.dirty
    assert "Ctrl+N" in [key.toString() for key in window.new_land_action.shortcuts()]
    assert "Alt+Backspace" in [key.toString() for key in window.undo_action.shortcuts()]
    assert "Ctrl+A" in [key.toString() for key in window.save_as_action.shortcuts()]
    document.set_field("map.name", None, "Undo Me")
    window.view.setFocus()
    app.processEvents()
    QTest.keyClick(window.view, Qt.Key.Key_Backspace, Qt.KeyboardModifier.AltModifier)
    app.processEvents()
    assert document.preview_bytes == before

    def cancel_new(dialog: NewMapDialog) -> None:
        click_button(dialog, QDialogButtonBox.StandardButton.Cancel)

    drive_dialog(monkeypatch, NewMapDialog,
                 lambda: QTest.keyClick(window.view, Qt.Key.Key_N, Qt.KeyboardModifier.ControlModifier), cancel_new)
    window.activateWindow()
    saved: list[str] = []
    monkeypatch.setattr(window, "save_as", lambda: saved.append("save-as"))
    window.view.setFocus()
    app.processEvents()
    QTest.keyClick(window.view, Qt.Key.Key_A, Qt.KeyboardModifier.ControlModifier)
    app.processEvents()
    assert saved == ["save-as"]
    text: QLineEdit = QLineEdit("Keep text selection", window)
    text.show()
    text.setFocus()
    app.processEvents()
    QTest.keyClick(text, Qt.Key.Key_A, Qt.KeyboardModifier.ControlModifier)
    assert text.selectedText() == text.text() and saved == ["save-as"]
    text.deleteLater()


def test_properties_advanced_and_mid_commit_rollback(wave_window: MainWindow,
                                                     monkeypatch: pytest.MonkeyPatch) -> None:
    window: MainWindow = wave_window
    document: MapDocument = window.document
    before: bytes = document.preview_bytes

    def edit(dialog: MapPropertiesDialog) -> None:
        dialog.advanced.setChecked(True)
        for name, coordinates in (("map.playable_min", (25, 35, 7)),
                                  ("map.playable_max", (500, 510, 9))):
            for spin, value in zip(dialog.editors[name].spins, coordinates):
                spin.setValue(value)
        dialog.levels.setValue(0)
        click_button(dialog, QDialogButtonBox.StandardButton.Ok)
        assert dialog.result() == QDialog.DialogCode.Accepted, dialog.refusal.text()

    drive_dialog(monkeypatch, MapPropertiesDialog, window.command_actions["map.properties"].trigger, edit)
    assert fields.read_value(document, "map.playable_min") == (25, 35, 7)
    assert fields.read_value(document, "map.playable_max") == (500, 510, 9)
    assert document.save().written
    assert struct.pack("<3f", 25, 35, 7) in document.path.read_bytes()
    assert document.undo() and document.preview_bytes == before
    labels: tuple[str, ...] = document.history.labels
    stage_field: Callable[[object, str], bool] = document._stage_field
    calls: list[str] = []

    def fail_second(operation: object, label: str) -> bool:
        calls.append(label)
        if len(calls) > 1:
            raise kernel.WriteRefusal("test-second-field", "Synthetic second-field refusal")
        return stage_field(operation, label)

    monkeypatch.setattr(document, "_stage_field", fail_second)

    def refuse(dialog: MapPropertiesDialog) -> None:
        dialog.editors["map.name"].line.setText("Must roll back")
        dialog.players.setValue(3)
        click_button(dialog, QDialogButtonBox.StandardButton.Ok)
        assert "test-second-field" in dialog.refusal.text()
        assert document.preview_bytes == before and document.history.labels == labels
        click_button(dialog, QDialogButtonBox.StandardButton.Cancel)

    drive_dialog(monkeypatch, MapPropertiesDialog, window.command_actions["map.properties"].trigger, refuse)
    assert document.preview_bytes == before and document.history.labels == labels
