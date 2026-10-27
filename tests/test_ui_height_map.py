"""Offscreen Height Map controls and QImage PNG import/export."""

import os

os.environ["QT_QPA_PLATFORM"] = "offscreen"

import numpy as np
import pytest

pytest.importorskip("PySide6")
from PySide6.QtGui import QColor, QImage, qAlpha, qBlue, qGreen, qRed
from PySide6.QtWidgets import QFileDialog

from tededit import brushes, kernel
from tededit.brushes import Brush
from test_height_map import canvas_map, height_map, make_map, state
from test_ui_editor import app, window


def png(tmp_path, rows, *, alpha=255, image_format=QImage.Format.Format_ARGB32):
    image = QImage(len(rows[0]), len(rows), image_format)
    for y, row in enumerate(rows):
        for x, red in enumerate(row):
            image.setPixelColor(x, y, QColor(int(red), 37, 91, alpha if (x, y) == (0, 0) else 255))
    path = tmp_path / "height.png"
    assert image.save(str(path), "PNG")
    return path


def controls(panel):
    return (panel.minimum, panel.maximum, panel.load_button, panel.recompute_button, panel.export_button)


def test_spins_population_updates_and_enabled_state(window, height_map):
    panel = window.tools_dock.height_map
    assert all(not control.isEnabled() for control in controls(panel))
    doc, _ = height_map
    window.show_document(doc)
    assert (panel.minimum.value(), panel.maximum.value()) == (-25, 100)
    assert all(control.isEnabled() for control in controls(panel))
    assert panel.minimum.decimals() == panel.maximum.decimals() == 3
    assert panel.minimum.minimum() == round(-32768 * doc.height_scale, 3)
    assert panel.maximum.maximum() == round(32767 * doc.height_scale, 3)
    panel.minimum.setValue(25)
    panel.maximum.setValue(150)
    panel.recompute_button.click()
    window.flush_chrome()
    assert (panel.minimum.value(), panel.maximum.value()) == (25, 150)
    assert doc.history.labels == ("Recompute height map",)
    window.undo_action.trigger()
    assert (panel.minimum.value(), panel.maximum.value()) == (-25, 100)
    window.flush_chrome()
    window.redo_action.trigger()
    assert (panel.minimum.value(), panel.maximum.value()) == (25, 150)
    doc.begin_stroke("Active")
    window._update_actions()
    assert all(not control.isEnabled() for control in controls(panel))
    before = state(doc)
    panel.recompute_button.click()
    assert state(doc) == before
    window._end_stroke()
    window.flush_chrome()
    assert all(control.isEnabled() for control in controls(panel))
    doc.kind = "space"
    panel.refresh()
    assert all(not control.isEnabled() for control in controls(panel))
    window.show_model(doc.to_model())
    assert panel.document is None and not panel.load_button.isEnabled()


def test_load_red_channel_and_history(window, height_map, monkeypatch, tmp_path):
    doc, raw = height_map
    window.show_document(doc)
    rows = [[0, 255, 85], [170, 0, 255]]
    path = png(tmp_path, rows)
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *args: (str(path), ""))
    panel = window.tools_dock.height_map
    panel.minimum.setValue(100)
    panel.maximum.setValue(400)
    panel.load_button.click()
    expected = kernel.import_kernel_module("ted_heightmap").import_heights(raw, rows, 100, 400)
    assert doc.preview_bytes == expected and doc.history.labels == ("Load height map",)
    assert window.model.objects == doc.objects
    assert window.statusBar().currentMessage() == "Height map loaded"
    assert (panel.minimum.value(), panel.maximum.value()) == (100, 400)
    window.flush_chrome()
    window.undo_action.trigger()
    assert doc.preview_bytes == raw
    assert (panel.minimum.value(), panel.maximum.value()) == (-25, 100)


def test_load_resized_grid_status_and_undo(window, canvas_map, monkeypatch, tmp_path):
    from PySide6.QtWidgets import QMessageBox
    monkeypatch.setattr(QMessageBox, "question", lambda *args: QMessageBox.StandardButton.Yes)
    doc, raw = canvas_map()
    window.show_document(doc)
    rows = [[0, 255], [255, 0]]
    path = png(tmp_path, rows)
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *args: (str(path), ""))
    window.tools_dock.height_map.load_button.click()
    assert (doc.width, doc.height) == (32, 32)
    assert (window.model.width, window.model.height) == (32, 32)
    assert window.model.objects == doc.objects and np.all(doc.passability == 2)
    assert window.statusBar().currentMessage() == (
        "Height map loaded; map resized to 32 x 32 vertices to fit the image; "
        "passability reset to Steep")
    window.flush_chrome()
    window.undo_action.trigger()
    assert doc.preview_bytes == raw and (doc.width, doc.height) == (63, 63)
    assert (window.model.width, window.model.height) == (63, 63)
    window.flush_chrome()
    window.redo_action.trigger()
    assert (window.model.width, window.model.height) == (32, 32)


@pytest.mark.parametrize("refusal", ["alpha", "16-bit", "size", "decode"])
def test_load_refusal_has_status_and_preserves_redo(window, height_map, monkeypatch, tmp_path, refusal):
    doc, _ = height_map
    window.show_document(doc)
    doc.recompute_height_map(25, 150)
    doc.undo()
    rows = [[0, 255, 85], [170, 0, 255]]
    if refusal == "alpha":
        path = png(tmp_path, rows, alpha=254)
        message = "non-opaque alpha"
    elif refusal == "16-bit":
        path = png(tmp_path, rows, image_format=QImage.Format.Format_RGBA64)
        assert path.read_bytes()[24] == 16
        message = "16-bit images are unsupported"
    elif refusal == "size":
        path = png(tmp_path, [[0, 255]])
        message = "at least 2 rows and columns"
    else:
        path = tmp_path / "invalid.png"
        path.write_bytes(b"invalid PNG")
        message = "Could not decode"
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *args: (str(path), ""))
    before = state(doc)
    window.tools_dock.height_map.load_button.click()
    assert message in window.statusBar().currentMessage()
    assert state(doc) == before


def test_recompute_refusal_status_without_history(window, height_map, monkeypatch):
    doc, _ = height_map
    window.show_document(doc)
    def refuse(*args, **kwargs):
        raise kernel.WriteRefusal("heightmap-refused", "synthetic kernel refusal")
    monkeypatch.setattr(doc, "recompute_height_map", refuse)
    before = state(doc)
    window.tools_dock.height_map.recompute_button.click()
    assert "heightmap-refused: synthetic kernel refusal" == window.statusBar().currentMessage()
    assert state(doc) == before


def test_export_rgb_png_matches_current_kernel_rows(window, height_map, monkeypatch, tmp_path):
    doc, raw = height_map
    window.show_document(doc)
    # Deferred brush heights must be exported, not the saved/transform preview.
    brushes.raise_height(doc, Brush(radius=25, strength=25), (20, 20))
    current = kernel.stage_operations(raw, doc.pending_operations)
    rows = kernel.export_heights(current)
    path = tmp_path / "export.png"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *args: (str(path), ""))
    before = state(doc)
    window.tools_dock.height_map.export_button.click()
    assert state(doc) == before
    header = path.read_bytes()
    assert header[24:26] == bytes([8, 2])  # 8-bit truecolor RGB, no alpha
    image = QImage(str(path))
    assert not image.isNull() and (image.height(), image.width()) == (doc.height, doc.width)
    for y, row in enumerate(rows):
        for x, value in enumerate(row):
            pixel = image.pixel(x, y)
            assert (qRed(pixel), qGreen(pixel), qBlue(pixel), qAlpha(pixel)) == (value, value, value, 255)


def test_cancel_leaves_state_unchanged(window, height_map, monkeypatch):
    doc, _ = height_map
    window.show_document(doc)
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *args: ("", ""))
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *args: ("", ""))
    before = state(doc)
    window.tools_dock.height_map.load_button.click()
    window.tools_dock.height_map.export_button.click()
    assert state(doc) == before
