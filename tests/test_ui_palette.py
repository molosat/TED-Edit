"""Palette search, keyboard dispatch and real file-command outcomes."""
import numpy as np
import pytest
from PySide6.QtCore import Qt
from PySide6.QtGui import QImage
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QFileDialog, QMessageBox

from tededit import kernel
from tededit.controllers.search import fuzzy_score
from tededit.ui.palette import CommandPalette
from editing_helpers import (app, fake_3d, make_window, flat_map, two_layer_map,
    legacy_window, settings_map, material_map, map_with_locked_slot, tem_file,
    LOCKED, land_map, make_map)  # noqa: F401
from test_height_map import height_map  # noqa: F401
from test_features import feature_map  # noqa: F401
from test_ui_height_map import png


def open_palette(window):
    window.controllers.registry.run("palette.open")
    palette = window.command_palette
    assert palette.isVisible()
    return palette


def run_query(window, text):
    palette = open_palette(window)
    QTest.keyClicks(palette.query, text)
    QTest.keyClick(palette.query, Qt.Key_Return)
    return palette


def test_alias_finds_new_command(legacy_window):
    registry = legacy_window.controllers.registry
    assert registry.search("generate map preview")[0].id == "file.export_preview"
    assert registry.search("reset camera")[0].id == "camera.home"


def test_fuzzy_ranks_word_starts(legacy_window):
    assert legacy_window.controllers.registry.search("ovh")[0].id == "camera.overhead"
    assert fuzzy_score("abc", "a big cat") > fuzzy_score("abc", "axbyc")
    assert fuzzy_score("ABC", "abc") == fuzzy_score("abc", "ABC")
    assert fuzzy_score("zz", "Overhead") is None


def test_palette_runs_and_refuses_with_reason(make_window, app, flat_map, monkeypatch):
    window = make_window(); window.show_document(flat_map); app.processEvents()
    ran = []; original = window.controllers.registry.run
    def run(cid, **kwargs):
        if cid == "camera.overhead":
            ran.append(cid); return True
        return original(cid, **kwargs)
    monkeypatch.setattr(window.controllers.registry, "run", run)
    palette = run_query(window, "overhead")
    assert ran == ["camera.overhead"] and not palette.isVisible()
    window._detach_document(); window.controllers.configure_tools(None, {}); app.processEvents()
    palette = run_query(window, "recompute")
    assert palette.isVisible() and palette.reason_text()


def test_texture_entry_selects_slot_and_tool(legacy_window, two_layer_map):
    window = legacy_window
    entry = next(e for e in window.controllers.registry.search("L02") if e.kind == "texture")
    palette = open_palette(window)
    assert palette.run_entry(entry)
    assert window.controllers.texture.get("slot") == int(entry.id)
    assert window.controllers.tool() == "Paint texture"


def test_palette_keyboard_navigation_escape_alias_and_theme(legacy_window, app):
    from tededit.ui.theme import unthemed_widgets
    palette = open_palette(legacy_window)
    palette.query.setText("generate map preview")
    assert "Generate Map Preview" in palette.results.item(0).text()
    palette.query.clear()
    QTest.keyClick(palette.query, Qt.Key_Down)
    assert palette.results.currentRow() == 1
    QTest.keyClick(palette.query, Qt.Key_Up)
    assert palette.results.currentRow() == 0
    assert not unthemed_widgets(palette)
    QTest.keyClick(palette.query, Qt.Key_Escape)
    assert not palette.isVisible()


def test_palette_png_load_export(make_window, app, height_map, monkeypatch, tmp_path):
    window = make_window(); doc = height_map[0]; window.show_document(doc)
    window.controllers.height.set("height_min", 0)
    window.controllers.height.set("height_max", 100)
    path = png(tmp_path, [[0, 255, 85], [170, 0, 255]])
    before = doc.heights.copy()
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a: (str(path), ""))
    palette = run_query(window, "load height map")
    assert not palette.isVisible()
    assert not np.array_equal(doc.heights, before) and doc.history.labels == ("Load height map",)
    output = tmp_path / "export.png"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a: (str(output), ""))
    assert not run_query(window, "export height map").isVisible()
    image = QImage(str(output))
    assert (image.width(), image.height()) == (doc.width, doc.height)


def test_palette_material_load_save_undo(legacy_window, land_map, tem_file, monkeypatch, tmp_path):
    window = legacy_window; before = land_map.preview_bytes
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a: (str(tem_file), ""))
    assert not run_query(window, "load material set").isVisible()
    module = kernel.import_kernel_module("ted_materialsets")
    expected = module.load_tem(before, tem_file.read_bytes())
    assert land_map.preview_bytes == expected and len(land_map.history.labels) == 1
    output = tmp_path / "saved.tem"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a: (str(output), ""))
    assert not run_query(window, "save material set").isVisible()
    assert module.load_tem(before, output.read_bytes()) == expected
    assert land_map.undo() and land_map.preview_bytes == before


@pytest.mark.parametrize("query", ["load height map", "export height map", "load material set", "save material set"])
def test_palette_cancel_keeps_query_usable_and_document_unchanged(legacy_window, land_map, monkeypatch, query):
    before = land_map.preview_bytes, land_map.history.labels, land_map.dirty
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a: ("", ""))
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a: ("", ""))
    palette = run_query(legacy_window, query)
    assert palette.isVisible() and palette.query.text() == query
    assert (land_map.preview_bytes, land_map.history.labels, land_map.dirty) == before


def test_native_dialog_cancellation_restores_hidden_popup(legacy_window, monkeypatch):
    palette = open_palette(legacy_window)
    def cancel(*args):
        palette.hide()
        return "", ""
    monkeypatch.setattr(QFileDialog, "getOpenFileName", cancel)
    palette.query.setText("load height map")
    QTest.keyClick(palette.query, Qt.Key_Return)
    assert palette.isVisible() and palette.query.text() == "load height map"


@pytest.mark.parametrize("shell", ["legacy", "modern"])
def test_palette_query_keeps_viewport_keys_after_renderer_replacement(legacy_window, app, monkeypatch, shell):
    from PySide6.QtWidgets import QLabel
    from test_ui_interface_switch import switch
    window = legacy_window
    if shell == "modern":
        switch(window, app, shell)
    replacement = QLabel("replacement")
    previous = window.view_host.set_3d_widget(replacement)
    try:
        palette = open_palette(window)
        calls = []
        original = window.controllers.registry.run
        def run(cid, **kwargs):
            calls.append(cid)
            return original(cid, **kwargs)
        monkeypatch.setattr(window.controllers.registry, "run", run)
        QTest.keyClicks(palette.query, "12[] ")
        QTest.keyClick(palette.query, Qt.Key_Home)
        QTest.keyClick(palette.query, Qt.Key_Right)
        QTest.keyClick(palette.query, Qt.Key_Space)
        assert palette.query.text() == "1 2[] "
        assert not any(cid.startswith(("rail.", "brush.", "camera.")) for cid in calls)
    finally:
        window.view_host.set_3d_widget(previous)


@pytest.mark.parametrize("query", ["load height map", "load material set"])
def test_palette_invalid_file_keeps_inline_reason_and_document(legacy_window, land_map, monkeypatch, tmp_path, query):
    path = tmp_path / "invalid.dat"; path.write_bytes(b"invalid content")
    before = land_map.preview_bytes, land_map.history.labels, land_map.dirty
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a: (str(path), ""))
    palette = run_query(legacy_window, query)
    assert palette.isVisible() and palette.reason_text()
    assert (land_map.preview_bytes, land_map.history.labels, land_map.dirty) == before


def test_palette_locked_target_and_denied_resize(legacy_window, map_with_locked_slot, tem_file, monkeypatch, tmp_path):
    doc = map_with_locked_slot; before = doc.preview_bytes, doc.history.labels
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a: (str(tem_file), ""))
    palette = run_query(legacy_window, "load material set")
    assert palette.isVisible() and f"Layer {LOCKED} is locked" in palette.reason_text()
    path = png(tmp_path, [[0, 255], [255, 0]])
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a: (str(path), ""))
    monkeypatch.setattr(QMessageBox, "question", lambda *a: QMessageBox.StandardButton.No)
    palette = run_query(legacy_window, "load height map")
    assert palette.isVisible() and palette.reason_text()
    assert (doc.preview_bytes, doc.history.labels) == before


def test_palette_filter_never_parses_encodes_reads_environment_or_stages(legacy_window, land_map, monkeypatch):
    from tededit.document import MapDocument
    format_module = kernel.import_kernel_module("ted_format")
    counts = {"parse": 0, "encode": 0, "preview": 0, "environment": 0, "staging": 0}
    def forbidden(name):
        def call(*args, **kwargs):
            counts[name] += 1
            raise AssertionError(name)
        return call
    monkeypatch.setattr(format_module, "parse", forbidden("parse"))
    monkeypatch.setattr(type(land_map.tree), "to_bytes", forbidden("encode"))
    monkeypatch.setattr(MapDocument, "preview_bytes", property(forbidden("preview")))
    monkeypatch.setattr(kernel, "env_count", forbidden("environment"))
    monkeypatch.setattr(kernel, "current_env", forbidden("environment"))
    monkeypatch.setattr(kernel, "stage_document", forbidden("staging"))
    monkeypatch.setattr(kernel, "stage_object_operations", forbidden("staging"))
    palette = open_palette(legacy_window)
    for text in ("ovh", "L02", "generate", "height", ""):
        palette.query.setText(text)
    assert counts == dict.fromkeys(counts, 0)


def test_palette_ai_data_alias_and_assets(make_window, app, feature_map):
    from test_ui_interface_switch import switch
    window = make_window()
    window.show_document(feature_map[0])
    registry = window.controllers.registry
    assert registry.search("AI Data")[0].id == "rail.8"
    assert registry.search("Events")[0].id == "tool.events"
    assert registry.search("Automatically Generate AI Hint Zones")[0].id == "zones.generate"
    assert switch(window, app, "modern")[0]
    palette = open_palette(window)
    QTest.keyClicks(palette.query, "Decal 2,3")
    entry = palette.results.item(0).data(Qt.ItemDataRole.UserRole)
    assert (entry.kind, entry.id) == ("decal", "Decal 2,3")
    QTest.keyClick(palette.query, Qt.Key_Return)
    hub = window.controllers
    assert (hub.decals.get("column"), hub.decals.get("row")) == (2, 3) and hub.tool() == "Decals"
    assert not palette.isVisible()
    name = hub.tracks.texture_names()[0]
    palette = open_palette(window)
    QTest.keyClicks(palette.query, name)
    entries = [palette.results.item(i).data(Qt.ItemDataRole.UserRole) for i in range(palette.results.count())]
    track = next(e for e in entries if e.kind == "track_texture")
    assert palette.run_entry(track) and hub.tracks.get("texture") == name and hub.tool() == "Tracks"
