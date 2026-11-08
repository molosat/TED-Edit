"""Tools passability enablement, confirmation and status feedback offscreen."""

import numpy as np
import pytest

pytest.importorskip("PySide6")
from PySide6.QtWidgets import QMessageBox

from tededit import kernel
from tededit.document import MapDocument
from tededit.ui import main_window
from test_ui_editor import app, window
from test_map_transform import transform_map, make_map, fx, snapshot
from test_passreset import passreset_map


def test_enablement(window: main_window.MainWindow, transform_map: tuple[MapDocument, bytes]) -> None:
    actions = (window.reset_passability_action, window.convert_water_action)
    assert all(not action.isEnabled() for action in actions)
    doc, _ = transform_map
    window.show_document(doc)
    # Legacy lists them in Edit, where the original has them (the recorded test results, C8, C9).
    edit = next(a.menu() for a in window.menuBar().actions() if a.text() == "&Edit")
    texts = [a.text() for a in edit.actions()]
    # The original pair stays adjacent; the slope reset belongs to TED-Edit.
    reset_index: int = texts.index("Reset Passability")
    assert texts[reset_index + 1] == "Convert Water"
    assert window.reset_slopes_action in window.shell.classic_menus.ted_edit_menus["edit"].actions()
    assert all(action.isEnabled() for action in actions)
    doc.begin_stroke("Paint")
    window._update_actions()
    assert all(not action.isEnabled() for action in actions)
    doc.end_stroke()
    window._update_actions()
    assert all(action.isEnabled() for action in actions)
    window.show_model(doc.to_model())
    assert all(not action.isEnabled() for action in actions)
    window.show_document(MapDocument.from_bytes(fx.space_map(), "space.ted"))
    assert all(not action.isEnabled() for action in actions)
    doc.heights = None
    window.show_document(doc)
    assert all(not action.isEnabled() for action in actions)


def test_confirmation_cancel(window, transform_map, monkeypatch):
    doc, _ = transform_map
    window.show_document(doc)
    before = snapshot(doc)
    prompts = []
    def cancel(*args):
        prompts.append(args)
        return QMessageBox.StandardButton.No
    monkeypatch.setattr(main_window.QMessageBox, "question", cancel)
    window.reset_passability_action.trigger()
    assert len(prompts) == 1 and "painted codes" in prompts[0][2]
    assert prompts[0][-1] == QMessageBox.StandardButton.No
    assert snapshot(doc) == before and not window.undo_action.isEnabled()


@pytest.mark.parametrize("kind,label", [("reset_passability", "Reset Passability"),
                                      ("convert_water", "Convert Water")])
def test_refresh_count_and_refusal(window, passreset_map, monkeypatch, kind, label):
    doc, raw = passreset_map
    window.show_document(doc)
    monkeypatch.setattr(main_window.QMessageBox, "question", lambda *args: QMessageBox.StandardButton.Yes)
    before = doc.passability.copy()
    getattr(window, kind + "_action").trigger()
    window.flush_chrome()
    count = int(np.count_nonzero(before != doc.passability))
    assert count > 0
    assert window.statusBar().currentMessage() == f"{label}: {count} cells changed"
    np.testing.assert_array_equal(window.model.passability, doc.passability)
    assert window.undo_action.isEnabled()
    window.undo_action.trigger()
    assert doc.preview_bytes == raw
    window.redo_action.trigger()
    np.testing.assert_array_equal(window.model.passability, doc.passability)
    before = snapshot(doc)
    def refuse(**kwargs):
        raise kernel.WriteRefusal("passability-refused", "Synthetic refusal")
    monkeypatch.setattr(doc, kind, refuse)
    getattr(window, kind + "_action").trigger()
    assert "passability-refused: Synthetic refusal" in window.statusBar().currentMessage()
    assert snapshot(doc) == before and window._pending_window is None


def test_reset_slopes_menu_place(window, transform_map):
    action = window.reset_slopes_action
    assert not action.isEnabled()
    doc, _ = transform_map
    window.show_document(doc)
    edit = next(a.menu() for a in window.menuBar().actions() if a.text() == "&Edit")
    texts = [a.text() for a in edit.actions()]
    assert {"Reset Passability", "Convert Water"} <= set(texts)
    assert action in window.shell.classic_menus.ted_edit_menus["edit"].actions()
    assert action.isEnabled()
    doc.begin_stroke("Paint")
    window._update_actions()
    assert not action.isEnabled()
    doc.end_stroke()
    window._update_actions()
    assert action.isEnabled()
    window.show_document(MapDocument.from_bytes(fx.space_map(), "space.ted"))
    assert not action.isEnabled()
