"""Concrete preserved E/F contracts from the Phase 2 cumulative matrix."""
from copy import deepcopy

import numpy as np
import pytest
from PySide6.QtCore import QPoint, QPointF, Qt, QTimer
from PySide6.QtGui import QContextMenuEvent, QWheelEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QMenu

from tededit import brushes, fields
from tededit.document import MapDocument
from editing_helpers import (app, fake_3d, make_window, make_map, settings_map, land_map,
    flat_map, bumpy_map, make_editable_map, changed_cells)  # noqa: F401
from test_ui_interface_switch import switch
from test_features import feature_map  # noqa: F401
from test_river_passability import river_track


@pytest.fixture(params=("legacy", "modern"))
def editing_window(request, make_window, app):
    window = make_window()
    def load(doc, tool="Raise"):
        window.show_document(doc)
        window.controllers.session_controller.set("tool", tool, force=True)
        if window.shell.name != request.param:
            assert switch(window, app, request.param) == (True, "")
        app.processEvents()
        return window
    return load


def stroke(window, tool, *, point=(16, 16), mode="primary"):
    hub = window.controllers
    assert hub.session_controller.set("tool", tool, force=True)
    assert hub.strokes.begin(*point, mode=mode)
    hub.end_stroke()


def material_editor(window, name):
    if window.shell.name == "legacy":
        selector = window.settings_dock.selectors["Layer materials"]
        selector.setCurrentIndex(selector.findData({"slot": 2}))
        window.settings_dock.show(); window.settings_dock.raise_()
        return window.settings_dock.editors[name]
    window.controllers.texture.set("slot", 2)
    window.shell.activate_entry("Texture")
    return window.shell.right_panel.controls["texture.layer_material"].editors[name]


def enter_field(editor, value):
    assert editor.isEnabled(), editor.objectName()
    if editor.combo is not None:
        index = editor.combo.findData(value)
        assert index >= 0
        editor.combo.setCurrentIndex(index)
        editor.combo.activated.emit(index)
    elif editor.spins:
        values = value if isinstance(value, tuple) else (value,)
        for spin, number in zip(editor.spins, values):
            spin.lineEdit().selectAll()
            QTest.keyClicks(spin.lineEdit(), str(number))
        QTest.keyClick(editor.spins[-1], Qt.Key_Return)
    else:
        editor.line.selectAll()
        QTest.keyClicks(editor.line, value)
        QTest.keyClick(editor.line, Qt.Key_Return)


@pytest.mark.parametrize("adapter", ("Direct3D9", "OpenGL"))
def test_open_uses_saved_camera(settings_map, app, adapter, tmp_path):
    from tededit.ui.d3d_view import D3DTerrainView
    from tededit.ui.terrain3d import Terrain3DView
    doc = settings_map[0]
    doc.set_field("camera.pitch", None, 56.5)
    doc.set_field("camera.distance", None, 1750)
    doc.save(tmp_path / "saved-camera.ted")
    reopened = MapDocument(doc.path)
    assert fields.read_value(reopened, "camera.pitch") == 56.5
    view = (D3DTerrainView if adapter == "Direct3D9" else Terrain3DView)()
    try:
        view.set_document(reopened)
        assert view.camera.pitch_deg == 56.5 and view.camera.distance == 1750
        assert not reopened.dirty and reopened.history.labels == ()
    finally:
        view.cleanup()
        view.deleteLater()


@pytest.mark.parametrize("button", (Qt.MiddleButton, Qt.RightButton))
def test_legacy_2d_navigation(make_window, flat_map, app, button):
    window = make_window(); window.show_document(flat_map)
    window.view_host.show_workspace("3d"); app.processEvents(); window.view_host.show_workspace("2d")
    view = window.view; view.resize(600, 500)
    view.resetTransform(); view.scale(4, 4)
    pose = deepcopy(window.terrain_view.camera)
    before = view.transform().m11()
    pos = QPointF(view.viewport().rect().center())
    event = QWheelEvent(pos, pos, QPoint(), QPoint(0, 120), Qt.NoButton, Qt.NoModifier,
                        Qt.NoScrollPhase, False)
    app.sendEvent(view.viewport(), event)
    assert view.transform().m11() == pytest.approx(before * 1.2)
    centre = view.mapToScene(view.viewport().rect().center())
    QTest.mousePress(view.viewport(), button, pos=pos.toPoint())
    QTest.mouseMove(view.viewport(), pos.toPoint()+QPoint(40, 25))
    QTest.mouseRelease(view.viewport(), button, pos=pos.toPoint()+QPoint(40, 25))
    assert view.mapToScene(view.viewport().rect().center()) != centre
    assert vars(window.terrain_view.camera) == vars(pose)
    QTest.keyClick(view, Qt.Key_F)
    assert view.transform().m11() != before * 1.2
    assert flat_map.history.labels == () and not flat_map.dirty
    assert switch(window, app, "modern")[0]
    assert window.tabs.tabBar().isHidden()


def test_numeric_context_menu_does_not_zero(editing_window, land_map, app):
    window = editing_window(land_map)
    editor = material_editor(window, "terrain.layer_shininess").spins[0]
    if window.shell.name == "modern":
        window.shell.right_panel.scroll.ensureWidgetVisible(editor)
    app.processEvents()
    before = land_map.preview_bytes, land_map.history.labels, editor.value()
    seen = []
    def close_menu():
        popup = QApplication.activePopupWidget()
        if isinstance(popup, QMenu):
            seen.append(popup); popup.close()
    QTimer.singleShot(0, close_menu)
    line = editor.lineEdit()
    app.sendEvent(line, QContextMenuEvent(QContextMenuEvent.Mouse, line.rect().center(),
                                        line.mapToGlobal(line.rect().center())))
    assert seen
    assert (land_map.preview_bytes, land_map.history.labels, editor.value()) == before


@pytest.mark.parametrize("mode", ("primary", "invert"))
def test_set_height_never_overshoots(editing_window, bumpy_map, mode):
    window = editing_window(bumpy_map, "Set height")
    hub = window.controllers
    hub.height.set("target", 50); hub.height.set("strength", .5)
    before = bumpy_map.heights.copy(); scale = bumpy_map.height_scale
    stroke(window, "Set height", mode=mode)
    old, new = before * scale, bumpy_map.heights * scale
    assert np.all(new >= np.minimum(old, 50)-scale)
    assert np.all(new <= np.maximum(old, 50)+scale)
    assert not np.array_equal(before, bumpy_map.heights)
    assert len(bumpy_map.history.labels) == 1
    assert bumpy_map.undo(); np.testing.assert_array_equal(bumpy_map.heights, before)


def test_brush_ranges_and_memory(editing_window, flat_map):
    window = editing_window(flat_map); hub = window.controllers
    assert hub.height.get("radius") == 100
    expected = {"radius": (1, 100000), "strength": (0, 1000000),
                "target": (-100000, 100000), "seed": (-2147483647, 2147483647)}
    for name, bounds in expected.items():
        setting = hub.registry.setting("height."+name)[1]
        assert setting.bounds(hub.height) == bounds
        for value in bounds:
            assert hub.height.set(name, value) and hub.height.get(name) == value
    hub.height.set("radius", 1)
    hub.registry.run("brush.smaller")
    assert hub.height.get("radius") == 1
    hub.height.set("radius", 100000)
    hub.registry.run("brush.larger")
    assert hub.height.get("radius") == 100000
    hub.height.set("radius", 50); hub.texture.set("radius", 10)
    for tool, radius in (("Paint texture", 10), ("Raise", 50)):
        hub.session_controller.set("tool", tool)
        assert hub.brush_for(tool).radius == radius
    assert flat_map.history.labels == ()


def test_noise_seed_in_both_shells(editing_window, flat_map):
    window = editing_window(flat_map, "Noise")
    window.controllers.height.set("seed", 123)
    before = flat_map.heights.copy(); outcomes = []
    for _ in range(2):
        stroke(window, "Noise")
        outcomes.append(flat_map.heights.copy())
        assert len(flat_map.history.labels) == 1
        assert flat_map.undo(); np.testing.assert_array_equal(flat_map.heights, before)
    assert not np.array_equal(outcomes[0], before)
    np.testing.assert_array_equal(*outcomes)


def test_texture_constant_circle(editing_window, flat_map):
    window = editing_window(flat_map, "Paint texture"); hub = window.controllers
    hub.texture.set("slot", 2); hub.texture.set("radius", 60)
    hub.texture.set("shape", "circle"); hub.texture.set("falloff", "constant")
    before = flat_map.layers.copy()
    rows, cols, weights = brushes.weights(hub.texture.brush(), (320, 320), 33, 33)
    expected = {(y+rows.start, x+cols.start) for y, x in zip(*np.where(weights > .5))}
    stroke(window, "Paint texture")
    assert changed_cells(flat_map, before) == expected and expected
    assert len(flat_map.history.labels) == 1
    assert flat_map.undo(); np.testing.assert_array_equal(flat_map.layers, before)


@pytest.mark.parametrize("name,value", (("color", "RETAINED.TGA"), ("texture_scale", 2), ("z_angle", 30),
    ("tilt_angle", 15), ("diffuse", (.75, .5, .25)), ("specular", (.5, .75, 1)),
    ("normal", "NORMAL.TGA"), ("surface_type", "Grass"), ("hard_edge", 1), ("hole", 1)))
def test_material_fields_target_slot(editing_window, land_map, name, value):
    window = editing_window(land_map, "Paint texture")
    key = "terrain.layer_"+name
    editor = material_editor(window, key)
    if editor.combo is not None:
        value = editor.combo.itemData(1)
    before = fields.read_value(land_map, key, {"slot": 2})
    other = fields.read_value(land_map, key, {"slot": 3})
    enter_field(editor, value)
    expected = value
    actual = fields.read_value(land_map, key, {"slot": 2})
    assert actual == pytest.approx(expected) if isinstance(expected, (float, int, tuple)) else actual == expected
    assert fields.read_value(land_map, key, {"slot": 3}) == other
    assert len(land_map.history.labels) == 1 and land_map.dirty
    assert land_map.undo() and fields.read_value(land_map, key, {"slot": 2}) == before


def test_shininess_is_editable(editing_window, land_map):
    window = editing_window(land_map, "Paint texture")
    name = "terrain.layer_shininess"
    before = fields.read_value(land_map, name, {"slot": 2})
    enter_field(material_editor(window, name), 64)
    assert fields.read_value(land_map, name, {"slot": 2}) == 64
    assert land_map.dirty and len(land_map.history.labels) == 1
    assert land_map.undo() and fields.read_value(land_map, name, {"slot": 2}) == before


def test_river_passability_independent_of_overlay(editing_window, feature_map):
    doc = feature_map[0]; index = river_track(doc); doc.save(); doc = MapDocument(doc.path)
    window = editing_window(doc); outcomes = []; before = doc.passability.copy()
    for visible in (True, False):
        window.controllers.view.set("passability_visible", visible)
        assert doc.apply_river_passability(index)
        outcomes.append(doc.passability.copy())
        assert np.any(outcomes[-1] != before) and len(doc.history.labels) == 1
        assert doc.undo(); np.testing.assert_array_equal(doc.passability, before)
    np.testing.assert_array_equal(*outcomes)


def test_water_mode_preserves_stored_values(editing_window, land_map):
    window = editing_window(land_map, "Water"); water = window.controllers.water
    names = [s.name for s in water.SETTINGS if s.name != "render_mode"]
    before = {name: water.get(name) for name in names}
    original = water.get("render_mode")
    for mode in ("Water", "Lava", "Ice", "None"):
        assert water.set("render_mode", mode)
        assert water.get("render_mode") == mode
        assert {name: water.get(name) for name in names} == before
    while land_map.can_undo:
        assert land_map.undo()
    assert water.get("render_mode") == original
    assert {name: water.get(name) for name in names} == before


def test_live_extremes_shrink_after_undo(editing_window, bumpy_map):
    window = editing_window(bumpy_map); hub = window.controllers
    assert bumpy_map.heights.max() == 4096 and bumpy_map.height_range() == (0, 200)
    stroke(window, "Smooth")
    assert bumpy_map.height_range()[1] < 200
    # Reference Min/Max retain the source range even when live extrema shrink.
    assert (hub.height.get("height_min"), hub.height.get("height_max")) == (0, 200)
    assert len(bumpy_map.history.labels) == 1 and bumpy_map.undo()
    assert bumpy_map.heights.max() == 4096
    assert (hub.height.get("height_min"), hub.height.get("height_max")) == (0, 200)


def test_texture_ctrl_equals_plain_and_smooth_is_translation_invariant(editing_window, flat_map, tmp_path):
    window = editing_window(flat_map, "Paint texture"); hub = window.controllers
    hub.texture.set("slot", 2); hub.texture.set("radius", 60); hub.texture.set("falloff", "constant")
    outcomes = []
    for mode in ("primary", "invert"):
        stroke(window, "Paint texture", mode=mode)
        outcomes.append(flat_map.layers.copy())
        assert len(flat_map.history.labels) == 1 and flat_map.undo()
    np.testing.assert_array_equal(*outcomes)
    smoothed = []
    for x, y in ((10, 16), (16, 16)):
        values = np.zeros((33, 33), np.int16); values[y, x:x+2] = (4096, 2048)
        doc = make_editable_map(tmp_path, values)
        window.show_document(doc)
        stroke(window, "Smooth", point=(x, y))
        smoothed.append(doc.heights[y-4:y+5, x-4:x+5].copy())
        assert len(doc.history.labels) == 1 and doc.undo()
        np.testing.assert_array_equal(doc.heights, values)
    np.testing.assert_array_equal(*smoothed)
