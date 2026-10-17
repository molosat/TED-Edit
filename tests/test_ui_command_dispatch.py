"""Real Legacy triggers use one dispatcher and retain document/path guards."""
import numpy as np
import pytest
from PySide6.QtGui import QImage
from PySide6.QtWidgets import QFileDialog, QMessageBox
from tededit import fields, kernel
from tededit.controllers.base import Prompts
from editing_helpers import (app, fake_3d, make_window, flat_map, legacy_window, settings_map,
    material_map, map_with_locked_slot, tem_file, LOCKED, land_map)  # noqa: F401
from test_document_save import make_map
from test_height_map import height_map
from test_ui_height_map import png


def spy(w, monkeypatch):
    calls = []; dispatch = w.command_dispatcher.dispatch; run = w.controllers.registry.run
    def dispatched(cid, **kw):
        calls.append(("dispatch", cid)); return dispatch(cid, **kw)
    def ran(cid, **kw):
        calls.append(("run", cid)); return run(cid, **kw)
    monkeypatch.setattr(w.command_dispatcher, "dispatch", dispatched)
    monkeypatch.setattr(w.controllers.registry, "run", ran)
    return calls


def test_legacy_png_load_export_dispatches_once(make_window, height_map, monkeypatch, tmp_path):
    w = make_window(); doc = height_map[0]; w.show_document(doc)
    panel = w.tools_dock.height_map
    panel.minimum.setValue(0); panel.maximum.setValue(100)
    path = png(tmp_path, [[0, 255, 85], [170, 0, 255]])
    before = doc.heights.copy(); calls = spy(w, monkeypatch)
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a: (str(path), ""))
    panel.load_button.click()
    assert calls == [("dispatch", "height.load_png"), ("run", "height.load_png")]
    assert not np.array_equal(doc.heights, before) and doc.history.labels == ("Load height map",)
    output = tmp_path / "export.png"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a: (str(output), ""))
    calls.clear(); panel.export_button.click()
    assert calls == [("dispatch", "height.export_png"), ("run", "height.export_png")]
    image = QImage(str(output)); assert (image.width(), image.height()) == (doc.width, doc.height)


def test_legacy_material_load_save_and_undo(legacy_window, land_map, tem_file, monkeypatch, tmp_path):
    w = legacy_window; doc = land_map; before = doc.preview_bytes; calls = spy(w, monkeypatch)
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a: (str(tem_file), ""))
    w.settings_dock.material_set_buttons["load"].click()
    assert calls == [("dispatch", "materials.load"), ("run", "materials.load")]
    expected = kernel.import_kernel_module("ted_materialsets").load_tem(before, tem_file.read_bytes())
    assert doc.preview_bytes == expected and len(doc.history.labels) == 1
    output = tmp_path / "saved.tem"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a: (str(output), ""))
    w.settings_dock.material_set_buttons["save"].click()
    module = kernel.import_kernel_module("ted_materialsets")
    assert module.load_tem(before, output.read_bytes()) == expected
    assert doc.undo() and doc.preview_bytes == before


@pytest.mark.parametrize("cid", ["height.load_png", "height.export_png", "materials.load", "materials.save"])
def test_cancel_dispatch_never_calls_handler_or_writes(legacy_window, land_map, monkeypatch, tmp_path, cid):
    w = legacy_window; calls = spy(w, monkeypatch)
    before = land_map.preview_bytes, land_map.history.labels, land_map.dirty
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a: ("", ""))
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a: ("", ""))
    assert w.command_dispatcher.dispatch(cid) is False
    assert calls == [("dispatch", cid)]
    assert (land_map.preview_bytes, land_map.history.labels, land_map.dirty) == before


@pytest.mark.parametrize("cid", ["height.load_png", "materials.load"])
def test_invalid_input_reports_shared_status_and_is_atomic(legacy_window, land_map, monkeypatch, tmp_path, cid):
    w = legacy_window; path = tmp_path / "invalid.dat"; path.write_bytes(b"invalid content")
    reports = []; controller = w.controllers.registry.command(cid)[0]
    controller.status.connect(lambda level, text: reports.append((level, text)))
    before = land_map.preview_bytes, land_map.history.labels, land_map.dirty
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a: (str(path), ""))
    assert w.command_dispatcher.dispatch(cid) is False
    assert any(level in ("warning", "error") and text for level, text in reports)
    assert (land_map.preview_bytes, land_map.history.labels, land_map.dirty) == before


def test_disabled_and_replaced_documents_open_no_or_single_dialog(make_window, land_map, monkeypatch):
    w = make_window(); calls = []
    def dialog(*args):
        calls.append(args); w._detach_document(); return "obsolete.png", ""
    monkeypatch.setattr(QFileDialog, "getOpenFileName", dialog)
    assert not w.command_dispatcher.dispatch("height.load_png") and not calls
    w.show_document(land_map)
    assert not w.command_dispatcher.dispatch("height.load_png") and len(calls) == 1
    assert calls[0][0] is w and land_map.history.labels == ()


def test_dispatch_locked_material_and_denied_resize_are_noops(legacy_window, map_with_locked_slot, tem_file, monkeypatch, tmp_path):
    w = legacy_window; doc = map_with_locked_slot; before = doc.preview_bytes, doc.history.labels
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a: (str(tem_file), ""))
    assert not w.command_dispatcher.dispatch("materials.load")
    assert f"Layer {LOCKED} is locked" in w.statusBar().currentMessage()
    path = png(tmp_path, [[0, 255], [255, 0]])
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a: (str(path), ""))
    monkeypatch.setattr(QMessageBox, "question", lambda *a: QMessageBox.StandardButton.No)
    assert not w.command_dispatcher.dispatch("height.load_png")
    assert (doc.preview_bytes, doc.history.labels) == before
