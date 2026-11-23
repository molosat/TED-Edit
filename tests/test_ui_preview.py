"""Offscreen File/Settings actions and reviewed-image export/cancel behavior."""

import sys
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("PySide6")
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor
from PySide6.QtWidgets import QApplication, QDialog, QDialogButtonBox, QFileDialog, QLabel, QMessageBox

from tededit import kernel
from tededit.dds import decode_dds
from tededit.document import MapDocument
from tededit.rendered_preview import RenderedPreviewUnavailable
from tededit.ui import main_window
from tededit.ui.main_window import FLAT_NEEDS_HEIGHTFIELD_REASON, MainWindow
from tededit.ui.preview_dialog import PreviewDialog
from test_ui_smoke import app, isolated_settings, synthetic_model

sys.path.insert(0, str(kernel.locate_kernel() / "tests"))
import ted_fixtures as fx  # noqa: E402

PREVIEW_SIZE_PX = 512
RED_RGBA = [255, 0, 0, 255]
BLUE_RGBA = [0, 0, 255, 255]
# DXT5 quantises colour to 5:6:5 endpoints, so a decoded channel may drift a little.
DXT_TOLERANCE = 8


def solid_preview(rgba: list[int]) -> np.ndarray:
    return np.full((PREVIEW_SIZE_PX, PREVIEW_SIZE_PX, 4), rgba, np.uint8)


def test_export_action_wiring_and_remembered_mod_folder(app, monkeypatch, tmp_path):
    root = tmp_path / "mod"
    calls = []
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *args: calls.append(args) or str(root))
    reviewed = np.full((512, 512, 4), [255, 0, 0, 255], np.uint8)
    monkeypatch.setattr(main_window, "render_preview", lambda *args: reviewed)
    dialogs = []
    def dialog(image: np.ndarray, path: Path, parent: MainWindow, **switch: object) -> SimpleNamespace:
        dialogs.append((image, path, parent))
        return SimpleNamespace(exec=lambda: QDialog.DialogCode.Accepted, overwrite=False, image=image)
    monkeypatch.setattr(main_window, "PreviewDialog", dialog)
    monkeypatch.setattr(QMessageBox, "critical", lambda *args: pytest.fail(str(args)))
    window = MainWindow()
    assert not window.export_preview_action.isEnabled()
    window.mod_folder_action.trigger()
    assert window.settings.value("modFolder") == str(root)
    window.show_model(synthetic_model())
    assert window.export_preview_action.isEnabled()
    window.export_preview_action.trigger()
    expected = root / "Data/Art/Textures/synthetic.DDS"
    assert dialogs == [(reviewed, expected, window)]
    assert calls[-1][2] == str(root)
    np.testing.assert_array_equal(decode_dds(expected.read_bytes()), reviewed)
    assert str(expected) in window.statusBar().currentMessage()
    assert "Map preview written" in window.statusBar().currentMessage()
    window.show_model(replace(synthetic_model(), heights=None))
    assert not window.export_preview_action.isEnabled()
    window.close()


def rejecting_dialog(image: np.ndarray, path: Path, parent: MainWindow, **switch: object) -> SimpleNamespace:
    return SimpleNamespace(exec=lambda: QDialog.DialogCode.Rejected, overwrite=False)


@pytest.mark.parametrize("cancel_folder", [False, True])
def test_cancel_does_not_write(app, monkeypatch, tmp_path, cancel_folder):
    root = tmp_path / "mod"
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *args: "" if cancel_folder else str(root))
    monkeypatch.setattr(main_window, "render_preview", lambda *args: np.zeros((512, 512, 4), np.uint8))
    monkeypatch.setattr(main_window, "PreviewDialog", rejecting_dialog)
    window = MainWindow()
    window.show_model(synthetic_model())
    assert not window.export_lobby_preview()
    assert not root.exists()
    window.close()


def test_export_keeps_loaded_data_while_mod_picker_reindexes(app, monkeypatch, tmp_path):
    window = MainWindow()
    window.show_model(synthetic_model())
    loaded = object()
    window.game_data = loaded
    def choose():
        window.game_data = None  # The background index has not delivered yet.
        return str(tmp_path / "mod")
    monkeypatch.setattr(window, "choose_mod_folder", choose)
    inputs = []
    monkeypatch.setattr(main_window, "render_preview", lambda source, data:
                        inputs.append(data) or np.zeros((512, 512, 4), np.uint8))
    monkeypatch.setattr(main_window, "PreviewDialog", rejecting_dialog)
    assert not window.export_lobby_preview()
    assert inputs == [loaded]
    window.close()


def test_dialog_requires_explicit_replace_for_existing_file(app, tmp_path):
    path = tmp_path / "preview.DDS"
    image = np.full((512, 512, 4), [255, 0, 0, 255], np.uint8)
    dialog = PreviewDialog(image, path)
    buttons = dialog.findChild(QDialogButtonBox)
    assert buttons.button(QDialogButtonBox.StandardButton.Save).text() == "Export"
    assert buttons.button(QDialogButtonBox.StandardButton.Save).isEnabled()
    dialog.close()
    path.write_bytes(b"previous")
    dialog = PreviewDialog(image, path)
    button = dialog.findChild(QDialogButtonBox).button(QDialogButtonBox.StandardButton.Save)
    assert not button.isEnabled() and not dialog.overwrite
    dialog.replace.setChecked(True)
    assert button.isEnabled() and dialog.overwrite
    dialog.close()


def test_dialog_defaults_to_rendered_when_available(app, tmp_path) -> None:
    flat: np.ndarray = solid_preview(RED_RGBA)
    rendered: np.ndarray = solid_preview(BLUE_RGBA)
    dialog = PreviewDialog(flat, tmp_path / "preview.DDS", rendered_rgba=rendered)
    assert dialog.windowTitle() == "Export map preview"
    assert dialog.replace.text() == "Replace the existing map preview"
    assert dialog.rendered_choice.text() == "Rendered" and dialog.flat_choice.text() == "Flat"
    assert dialog.rendered_choice.isEnabled() and dialog.rendered_choice.isChecked()
    assert dialog.image is rendered
    dialog.flat_choice.setChecked(True)
    assert dialog.image is flat
    dialog.close()


def test_dialog_greys_out_rendered_with_the_reason(app, tmp_path) -> None:
    flat: np.ndarray = solid_preview(RED_RGBA)
    reason: str = "The 3D view is not using Direct3D"
    dialog = PreviewDialog(flat, tmp_path / "preview.DDS", rendered_unavailable=reason)
    assert not dialog.rendered_choice.isEnabled()
    assert dialog.rendered_choice.toolTip() == reason
    assert dialog.flat_choice.isChecked()
    assert dialog.image is flat
    dialog.close()


def test_plain_dialog_has_no_switch(app, tmp_path) -> None:
    from PySide6.QtWidgets import QRadioButton
    dialog = PreviewDialog(solid_preview(RED_RGBA), tmp_path / "preview.tga")
    dialog.show()
    assert not [button for button in dialog.findChildren(QRadioButton) if button.isVisible()]
    dialog.close()


def export_with_default_choice(monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
                               rendered_preview: Callable[[object, object], np.ndarray]
                               ) -> tuple[np.ndarray, list[dict]]:
    """Run File > Export map preview, accepting the dialog as it opens; the
    decoded DDS and the switch keywords the dialog was given."""
    root = tmp_path / "mod"
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *args: str(root))
    monkeypatch.setattr(main_window, "render_preview", lambda *args: solid_preview(RED_RGBA))
    monkeypatch.setattr(main_window, "render_rendered_preview", rendered_preview)
    monkeypatch.setattr(QMessageBox, "critical", lambda *args: pytest.fail(str(args)))
    switches: list[dict] = []

    def accepting_dialog(image: np.ndarray, path: Path, parent: MainWindow, **switch: object) -> PreviewDialog:
        switches.append(switch)
        dialog = PreviewDialog(image, path, parent, **switch)
        dialog.exec = lambda: QDialog.DialogCode.Accepted
        return dialog
    monkeypatch.setattr(main_window, "PreviewDialog", accepting_dialog)
    window = MainWindow()
    window.show_model(synthetic_model())
    assert window.export_lobby_preview()
    written: np.ndarray = decode_dds((root / "Data/Art/Textures/synthetic.DDS").read_bytes())
    window.close()
    return written, switches


def test_export_writes_the_chosen_source(app, monkeypatch, tmp_path) -> None:
    written, switches = export_with_default_choice(
        monkeypatch, tmp_path, lambda view, source: solid_preview(BLUE_RGBA))
    assert switches[0]["rendered_unavailable"] == ""
    np.testing.assert_allclose(written[0, 0].astype(int), BLUE_RGBA, atol=DXT_TOLERANCE)


def test_rendered_failure_falls_back_to_flat(app, monkeypatch, tmp_path) -> None:
    def lost_device(view: object, source: object) -> np.ndarray:
        raise RenderedPreviewUnavailable("lost")
    written, switches = export_with_default_choice(monkeypatch, tmp_path, lost_device)
    assert switches[0] == {"rendered_rgba": None, "rendered_unavailable": "lost", "flat_unavailable": ""}
    np.testing.assert_allclose(written[0, 0].astype(int), RED_RGBA, atol=DXT_TOLERANCE)


def thumbnail_corner(dialog: PreviewDialog) -> QColor:
    [thumbnail] = [label for label in dialog.findChildren(QLabel) if not label.pixmap().isNull()]
    return thumbnail.pixmap().toImage().pixelColor(0, 0)


def test_dialog_thumbnail_follows_the_choice(app, tmp_path) -> None:
    dialog = PreviewDialog(solid_preview(RED_RGBA), tmp_path / "preview.DDS",
                           rendered_rgba=solid_preview(BLUE_RGBA))
    assert thumbnail_corner(dialog) == QColor(*BLUE_RGBA)
    dialog.flat_choice.setChecked(True)
    assert thumbnail_corner(dialog) == QColor(*RED_RGBA)
    dialog.close()


def test_dialog_without_flat_offers_rendered_only(app, tmp_path) -> None:
    rendered: np.ndarray = solid_preview(BLUE_RGBA)
    dialog = PreviewDialog(None, tmp_path / "preview.DDS", rendered_rgba=rendered,
                           flat_unavailable=FLAT_NEEDS_HEIGHTFIELD_REASON)
    dialog.show()
    assert dialog.flat_choice.isVisible() and not dialog.flat_choice.isEnabled()
    assert dialog.flat_choice.toolTip() == FLAT_NEEDS_HEIGHTFIELD_REASON
    assert dialog.rendered_choice.isEnabled() and dialog.rendered_choice.isChecked()
    assert dialog.image is rendered
    dialog.close()


def test_rendered_crash_still_exports_flat(app, monkeypatch, tmp_path) -> None:
    def crashing_render(view: object, source: object) -> np.ndarray:
        raise RuntimeError("shader blew up")
    written, switches = export_with_default_choice(monkeypatch, tmp_path, crashing_render)
    assert switches[0] == {"rendered_rgba": None, "rendered_unavailable": "Rendered failed: shader blew up",
                           "flat_unavailable": ""}
    np.testing.assert_allclose(written[0, 0].astype(int), RED_RGBA, atol=DXT_TOLERANCE)


def test_both_renders_run_under_a_wait_cursor(app, monkeypatch, tmp_path) -> None:
    cursors: list[Qt.CursorShape | None] = []

    def current_cursor() -> Qt.CursorShape | None:
        cursor = QApplication.overrideCursor()
        return None if cursor is None else cursor.shape()

    def recording_render(view: object, source: object) -> np.ndarray:
        cursors.append(current_cursor())
        return solid_preview(BLUE_RGBA)
    export_with_default_choice(monkeypatch, tmp_path, recording_render)
    assert cursors == [Qt.CursorShape.WaitCursor]
    assert QApplication.overrideCursor() is None


def open_saved_space_map(tmp_path: Path) -> MainWindow:
    path: Path = tmp_path / "space.ted"
    path.write_bytes(fx.space_map())
    window = MainWindow()
    window.show_document(MapDocument(path))
    return window


def test_space_map_exports_rendered_only(app, monkeypatch, tmp_path) -> None:
    root = tmp_path / "mod"
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *args: str(root))
    monkeypatch.setattr(main_window, "render_preview", lambda *args: pytest.fail("Flat needs a heightfield"))
    monkeypatch.setattr(main_window, "render_rendered_preview", lambda view, source: solid_preview(BLUE_RGBA))
    monkeypatch.setattr(QMessageBox, "critical", lambda *args: pytest.fail(str(args)))
    switches: list[dict] = []

    def accepting_dialog(image: np.ndarray | None, path: Path, parent: MainWindow, **switch: object) -> PreviewDialog:
        switches.append({"image": image, **switch})
        dialog = PreviewDialog(image, path, parent, **switch)
        dialog.exec = lambda: QDialog.DialogCode.Accepted
        return dialog
    monkeypatch.setattr(main_window, "PreviewDialog", accepting_dialog)
    window: MainWindow = open_saved_space_map(tmp_path)
    assert window.export_preview_action.isEnabled()
    assert window.export_lobby_preview()
    assert switches[0]["image"] is None
    assert switches[0]["flat_unavailable"] == FLAT_NEEDS_HEIGHTFIELD_REASON
    written: np.ndarray = decode_dds((root / "Data/Art/Textures/space.DDS").read_bytes())
    np.testing.assert_allclose(written[0, 0].astype(int), BLUE_RGBA, atol=DXT_TOLERANCE)
    window.close()


def test_space_map_without_rendered_explains_and_opens_no_dialog(app, monkeypatch, tmp_path) -> None:
    root = tmp_path / "mod"
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *args: str(root))

    def unavailable(view: object, source: object) -> np.ndarray:
        raise RenderedPreviewUnavailable("Open the 3D view once to enable Rendered")
    monkeypatch.setattr(main_window, "render_rendered_preview", unavailable)
    monkeypatch.setattr(main_window, "PreviewDialog", lambda *args, **kwargs: pytest.fail("no dialog"))
    messages: list[str] = []
    monkeypatch.setattr(QMessageBox, "information", lambda parent, title, text: messages.append(text))
    window: MainWindow = open_saved_space_map(tmp_path)
    assert not window.export_lobby_preview()
    assert messages == ["Open the 3D view once to enable Rendered"]
    assert not root.exists()
    window.close()


def test_unsaved_space_map_cannot_export(app) -> None:
    window = MainWindow()
    window.show_document(MapDocument.new("space", persist_cache=False))
    assert not window.export_preview_action.isEnabled()
    window.close()
