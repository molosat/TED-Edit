"""Wave 3 real shell controls, deterministic brush footprints and byte outputs.
Repository profile fixtures isolate settings; the native quality probe uses a hidden Win32 window.
"""
from __future__ import annotations

from collections.abc import Callable, Iterator
import ctypes as ct
from dataclasses import replace
import math
import struct
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PySide6.QtCore import QPoint, QPointF, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QComboBox, QDoubleSpinBox, QFileDialog, QPushButton, QLineEdit

from tededit import fields, kernel
from tededit.brushes import Brush, weights
from tededit.cinematic import CinematicDocument
from tededit.d3d.quality import GraphicsQuality, detail_preset
from tededit.d3d.renderer import DLL_PATH, QualityLevels, Renderer
from tededit.document import MapDocument
from tededit.original_brushes import MASK_NAMES
from tededit.ui.classic.height_preview import HeightPreview
from tededit.ui.main_window import MainWindow
from editing_helpers import app, fake_3d, make_window, make_editable_map  # noqa: F401
from test_environments import environment_map, settings_map  # noqa: F401
from test_ui_interface_switch import switch
from test_ui_nature_parity import open_nature, edit_angle, replace_minis
from test_parity_wave2_sequences_ai_tracks import show_cinematic

SHELLS = ("legacy", "modern")
STAMP_CELL = 16
STAMP_WORLD_UNITS = 320.0
STAMP_STRENGTH_WORLD_UNITS = 5.0
REFERENCE_SAMPLES = ((-1024, 2048),)
EXPANDED_REFERENCE_SAMPLES = ((-2048, 4096),)
REFERENCE_BOUNDS_WORLD_UNITS = (-50.0, 100.0)
MASK_COUNTS = (1, 12, 4, 16, 36, 36, 64, 20, 14, 20)
# Independent executable rows: one string per mask, lower Y first, '#' writes a vertex.
MASK_GOLDENS = (
    "......../......../......../...#..../......../......../......../........",
    "....#.#./.#....../...#..#./......../#....#../..#....#/....#.../..#...#.",
    "......../......../......../...##.../...##.../......../......../........",
    "......../......../..####../..####../..####../..####../......../........",
    "...##.../..####../.######./.######./.######./.######./..####../...##...",
    "......../.######./.######./.######./.######./.######./.######./........",
    "########/########/########/########/########/########/########/########",
    "......../.######./.#....#./.#....#./.#....#./.#....#./.######./........",
    "....#.../...#.#../..#...#./.#.....#/.#.....#/..#...#./...#.#../....#...",
    "##....##/##....##/......../...##.../...##.../......../##....##/##....##",
)


@pytest.fixture(params=SHELLS)
def wave_window(request: pytest.FixtureRequest, make_window: Callable[[], MainWindow],
                app: QApplication, tmp_path: Path) -> MainWindow:
    window: MainWindow = make_window()
    document: MapDocument = make_editable_map(tmp_path, np.zeros((33, 33), dtype=np.int16))
    document.path.write_bytes(document.preview_bytes)
    document = MapDocument(document.path)
    window.show_document(document)
    assert switch(window, app, request.param) == (True, "")
    window.show()
    app.processEvents()
    return window


def open_brush(window: MainWindow, application: QApplication, family: str = "height") -> dict[str, Any]:
    window.controllers.session_controller.set("tool", "Raise" if family == "height" else "Paint texture")
    if window.shell.name == "legacy":
        window.shell.tool_pane.select_page(family)
        page = window.shell.tool_pane.pages[family]
        page.refresh()
        result: dict[str, Any] = {key: controls[0] for key, controls in page.controls.items() if controls}
        result[f"{family}.original_style"] = result["height.operation" if family == "height" else "texture.shape"]
    else:
        window.shell.activate_entry("Height" if family == "height" else "Texture")
        window.shell.right_panel.focus_details(family)
        result = window.shell.right_panel.controls
    application.processEvents()
    return result


def select_choice(control: QComboBox, value: object, application: QApplication) -> None:
    if not isinstance(control, QComboBox):
        control = control.findChild(QComboBox)
    index: int = control.findData(value)
    assert index >= 0, value
    control.setCurrentIndex(index)
    control.activated.emit(index)
    application.processEvents()


def edit_number(control: Any, value: float, application: QApplication) -> None:
    line: QLineEdit = control.inner if hasattr(control, "inner") else control.lineEdit()
    line.setFocus()
    line.selectAll()
    QTest.keyClicks(line, str(value))
    QTest.keyClick(line, Qt.Key.Key_Return)
    application.processEvents()


def click_terrain(window: MainWindow, application: QApplication, *, modifiers: Qt.KeyboardModifier = Qt.KeyboardModifier.NoModifier,
                  button: Qt.MouseButton = Qt.MouseButton.LeftButton) -> None:
    window.view_host.show_workspace("2d")
    window.view.fit()
    application.processEvents()
    point: QPoint = window.view.mapFromScene(QPointF(STAMP_CELL+0.25, -STAMP_CELL-0.25))
    QTest.mouseClick(window.view.viewport(), button, modifiers, point)
    application.processEvents()


@pytest.mark.parametrize("mask_index", range(len(MASK_NAMES)))
def test_fixed_masks_real_controls_and_saved_bytes(wave_window: MainWindow, app: QApplication, mask_index: int) -> None:
    window = wave_window
    document: MapDocument = window.document
    controls = open_brush(window, app)
    select_choice(controls["height.original_style"], MASK_NAMES[mask_index], app)
    edit_number(controls["height.strength"], STAMP_STRENGTH_WORLD_UNITS, app)
    expected: np.ndarray = np.zeros_like(document.heights)
    golden: np.ndarray = np.array([[cell == "#" for cell in row] for row in MASK_GOLDENS[mask_index].split("/")])
    assert golden.sum() == MASK_COUNTS[mask_index]
    expected[12:20, 12:20] = golden * int(STAMP_STRENGTH_WORLD_UNITS/document.height_scale)
    # Radius cannot change a fixed footprint, including at the clipping edge.
    for radius in (10.0, 200.0):
        edit_number(controls["height.radius"], radius, app)
        before: np.ndarray = document.heights.copy()
        click_terrain(window, app)
        np.testing.assert_array_equal(document.heights-before, expected)
        result = document.save()
        assert result.written or document.path.read_bytes() == document._stage_current()
        reopened: MapDocument = MapDocument(document.path)
        np.testing.assert_array_equal(reopened.heights, document.heights)
        assert document.path.read_bytes() == document._stage_current()
        assert document.undo()
    brush: Brush = replace(window.controllers.height.brush(), radius=10.0)
    rows, columns, stamp = weights(brush, (0.0, 0.0), document.width, document.height)
    np.testing.assert_array_equal(stamp, golden[4:, 4:])
    assert rows == columns == slice(0, 4)


def test_original_level_smooth_and_cadence_controls(wave_window: MainWindow, app: QApplication) -> None:
    window = wave_window
    document: MapDocument = window.document
    controls = open_brush(window, app)
    select_choice(controls["height.original_style"], "Leveling Code Brush", app)
    edit_number(controls["height.radius"], 100.0, app)
    edit_number(controls["height.target"], 60.0, app)
    click_terrain(window, app, modifiers=Qt.KeyboardModifier.ControlModifier)
    assert -60.0 <= document.heights[STAMP_CELL, STAMP_CELL] * document.height_scale < -50.0
    assert np.all(document.heights <= 0)
    assert document.undo()
    select_choice(controls["height.original_style"], "Point Brush", app)
    edit_number(controls["height.strength"], 5.0, app)
    select_choice(controls["height.cadence"], "Original", app)
    engine = window.controllers.strokes
    assert engine.begin(16, 16)
    engine.move(24, 16)
    assert np.count_nonzero(document.heights) == 1
    assert engine.hold(99) == 0 and engine.hold(1) == 1
    assert np.count_nonzero(document.heights) == 2
    window.controllers.end_stroke()
    assert document.undo()
    edit_number(controls["height.smooth_weight"], 0.0, app)
    document.heights[15, 15] = 900
    before: np.ndarray = document.heights.copy()
    click_terrain(window, app, button=Qt.MouseButton.MiddleButton)
    np.testing.assert_array_equal(document.heights, before)
    edit_number(controls["height.smooth_weight"], 1.0, app)
    assert window.controllers.height.get("smooth_weight") == 1.0
    click_terrain(window, app, button=Qt.MouseButton.MiddleButton)
    assert document.heights[15, 15] == 0  # diagonal excludes the centre, all eight neighbours zero


def test_texture_original_masks_and_movement_cadence(wave_window: MainWindow, app: QApplication) -> None:
    window = wave_window
    controls = open_brush(window, app, "texture")
    select_choice(controls["texture.original_style"], "Big Square Brush", app)
    select_choice(controls["texture.cadence"], "Original", app)
    window.controllers.texture.set("slot", 2)
    click_terrain(window, app)
    assert np.count_nonzero(window.document.layers == 2) == 64
    assert window.document.undo()
    engine = window.controllers.strokes
    assert engine.begin(16, 16)
    assert engine.hold(1000) == 0
    engine.move(24, 16)
    window.controllers.end_stroke()
    assert np.count_nonzero(window.document.layers == 2) == 128
    assert window.document.save().written
    np.testing.assert_array_equal(MapDocument(window.document.path).layers, window.document.layers)


def test_height_reference_controls_export_recompute_and_minimap(wave_window: MainWindow, app: QApplication,
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    window = wave_window
    document: MapDocument = window.document
    controls = open_brush(window, app)
    document._apply_plane("heights", slice(0, 1), slice(0, 2), np.array([[-1024, 2048]], dtype=np.int16), label="Extremes")
    reference: tuple[float, float] = document.height_reference_range
    document._apply_plane("heights", slice(0, 1), slice(0, 2), np.array([[0, 1024]], dtype=np.int16), label="Shrink")
    assert document.height_reference_range == reference
    minimum, maximum = controls["height.height_min"], controls["height.height_max"]
    edit_number(minimum, reference[1]+10, app)
    assert window.controllers.height.get("height_min") == window.controllers.height.get("height_max")
    edit_number(maximum, reference[0]-10, app)
    assert window.controllers.height.get("height_max") == window.controllers.height.get("height_min")
    png: Path = tmp_path / "reference.png"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *args, **kwargs: (str(png), ""))
    controls["height.export_png"].click() if "height.export_png" in controls else window.shell.right_panel.findChild(QPushButton, "height.export_png").click()
    from tededit.controllers.terrain import read_height_png
    pixels: np.ndarray = read_height_png(png)
    assert pixels[-1, 0] == 85 and pixels[-1, 1] == 170
    edit_number(minimum, -50.0, app)
    edit_number(maximum, 100.0, app)
    button = controls.get("height.recompute") or window.shell.right_panel.findChild(QPushButton, "height.recompute")
    button.click()
    app.processEvents()
    assert document.height_reference_range == (-50.0, 100.0)
    assert document.heights[0, 0] == 0  # old zero is one third of the retained source range
    assert document.save().written
    np.testing.assert_array_equal(MapDocument(document.path).heights, document.heights)
    preview: HeightPreview = (window.shell.tool_pane.pages["height"].findChild(HeightPreview) if window.shell.name == "legacy"
                              else window.shell.right_panel.findChild(HeightPreview))
    assert preview is not None
    before: bytes = document.preview_bytes
    QTest.mouseClick(preview, Qt.MouseButton.LeftButton, pos=QPoint(0, 1))
    assert tuple(window.controllers.camera.current().target[:2]) == pytest.approx((0.0, (1-1/(preview.height()-1))*(document.height-1)*20.0))
    QTest.mouseClick(preview, Qt.MouseButton.LeftButton, pos=QPoint(preview.width()-1, preview.height()-1))
    assert tuple(window.controllers.camera.current().target[:2]) == ((document.width-1)*20.0, 0.0)
    assert document.preview_bytes == before


@pytest.mark.parametrize("shell", SHELLS)
def test_numeric_mode_real_nature_controls_and_bytes(make_window: Callable[[], MainWindow], app: QApplication,
    environment_map: tuple[MapDocument, bytes], shell: str) -> None:
    window: MainWindow = make_window()
    document, raw = environment_map
    window.show_document(document)
    controls = open_nature(window, app, shell)
    assert not window.original_limits_action.isChecked()
    edit_angle(controls.editors["env.sun_intensity"], 2.0, app)
    assert fields.read_value(document, "env.sun_intensity", {"env": 0}) == 2.0
    loaded: bytes = document.preview_bytes
    window.original_limits_action.trigger()
    assert document.preview_bytes == loaded
    edit_angle(controls.editors["env.sun_intensity"], 3.0, app)
    assert fields.read_value(document, "env.sun_intensity", {"env": 0}) == 0.75
    controls.force_fill.click()
    app.processEvents()
    edit_angle(controls.editors["env.fill1_z"], 99999.0, app)
    assert fields.read_value(document, "env.fill1_z", {"env": 0}) == pytest.approx(99639.0, abs=0.01)
    edit_angle(controls.editors["env.sun_tilt"], 100.0, app)
    assert fields.read_value(document, "env.sun_tilt", {"env": 0}) == pytest.approx(90.0)
    assert document.save().written
    expected: bytes = replace_minis(raw, 0, {5: struct.pack("<f", 0.75),
        9: struct.pack("<f", math.radians(99639.0)), 11: struct.pack("<f", math.radians(90.0))})
    assert document.path.read_bytes() == expected
    reopened = MapDocument(document.path)
    assert fields.read_value(reopened, "env.sun_intensity", {"env": 0}) == 0.75
    assert not reopened.original_limits


@pytest.mark.parametrize("shell", SHELLS)
def test_numeric_key_neighbours_real_controls_and_tec_bytes(make_window: Callable[[], MainWindow], app: QApplication,
    tmp_path: Path, shell: str) -> None:
    window: MainWindow = make_window()
    window.show_document(make_editable_map(tmp_path, np.zeros((33, 33), np.int16)))
    document: CinematicDocument = CinematicDocument.new()
    for frame in (0, 100, 200):
        document.add_key(0, frame)
    document.set_key_field(0, 1, "ease_in", 0.8)
    window.session.set_document("cinematic", document)
    editor, panel = show_cinematic(window, app, shell, 0)
    window.controllers.cinematics.set("frame", 100)
    window.session.set_record("cinematic.row", 1)
    app.processEvents()
    untouched: bytes = document.tec.to_bytes()
    window.original_limits_action.trigger()
    assert document.tec.to_bytes() == untouched
    frame_spin = panel.controls[1233] if shell == "legacy" else editor.table.cellWidget(1, editor.columns.index(("frame", None)))
    edit_number(frame_spin, 1000, app)
    assert document.key(0, 1).frame == 199
    window.controllers.cinematics.set("frame", 199)
    window.session.set_record("cinematic.row", 1)
    app.processEvents()
    ease_spin = panel.controls[1236] if shell == "legacy" else editor.table.cellWidget(1, editor.columns.index(("ease_in", None)))
    edit_number(ease_spin, 0.9, app)
    assert document.key(0, 1).ease_in == 0.5
    output: Path = tmp_path / "limits.tec"
    assert window.controllers.cinematics.save_as(output)
    assert output.read_bytes() == document.tec.to_bytes()
    assert CinematicDocument.open(output).key(0, 1).frame == 199


@pytest.fixture
def native_renderer() -> Iterator[Renderer]:
    if not DLL_PATH.is_file():
        pytest.skip("Build native/tedrender/build.cmd to run the real D3D9 quality test")
    user = ct.windll.user32
    user.CreateWindowExW.argtypes = (ct.c_ulong, ct.c_wchar_p, ct.c_wchar_p, ct.c_ulong, ct.c_int, ct.c_int, ct.c_int, ct.c_int, ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_void_p)
    user.CreateWindowExW.restype = ct.c_void_p
    user.DestroyWindow.argtypes = (ct.c_void_p,)
    hwnd: int = user.CreateWindowExW(0, "STATIC", "TED quality test", 0, 0, 0, 64, 64, None, None, None, None)
    assert hwnd
    renderer: Renderer | None = None
    try:
        renderer = Renderer(hwnd, 64, 64)
        yield renderer
    finally:
        if renderer is not None:
            renderer.close()
        assert user.DestroyWindow(hwnd)


def test_graphics_controls_requested_current_and_native_settings(wave_window: MainWindow, native_renderer: Renderer,
    app: QApplication, monkeypatch: pytest.MonkeyPatch) -> None:
    window = wave_window
    renderer = native_renderer
    window.view_host.show_workspace("3d")
    window._activate_3d()
    app.processEvents()
    monkeypatch.setattr(window.terrain_view, "set_graphics_quality", renderer.set_graphics_quality)
    menus = window.shell.classic_menus.graphics_menus if window.shell.name == "legacy" else window.graphics_menus
    for key, levels in (("shader_lod", (3, 2, 1, 0)), ("water_lod", (2, 1, 0))):
        for level in levels:
            if key == "water_lod":
                window.controllers.view.set("shader_lod", 3)
            next(action for action in menus.actions[key] if action.data() == level).trigger()
            app.processEvents()
            assert window.controllers.view.get(key) == level
            requested_shader, requested_water, current_shader, current_water = renderer.quality_levels()
            assert requested_shader == window.controllers.view.get("shader_lod")
            assert requested_water == window.controllers.view.get("water_lod")
            assert current_shader <= requested_shader and current_water <= requested_water
            assert (window.controllers.view.current_shader_lod, window.controllers.view.current_water_lod) == (current_shader, current_water)
            for name, current in (("shader_lod", current_shader), ("water_lod", current_water)):
                assert [action.data() for action in menus.actions[name] if action.isChecked()] == [current]
    for level in range(4):
        next(action for action in menus.actions["detail"] if action.data() == level).trigger()
        app.processEvents()
        expected: GraphicsQuality = detail_preset(level)
        assert renderer.graphics_quality == expected
        assert window.controllers.view.get("soft_shadows_visible") == (level == 3)
        assert window.controllers.view.get("shadows_visible") == (level == 3)
        assert window.controllers.view.get("heat_visible") == (level >= 2)
        assert window.controllers.view.get("bloom_visible") == (level >= 2)
        assert renderer.quality_levels().current_shader == expected.shader_limit
    source: bytes = b"technique high < string LOD=\"DX9\"; int WaterLOD=2; > { pass p { VertexShader=NULL; PixelShader=NULL; } } technique medium < string LOD=\"DX8\"; int WaterLOD=1; > { pass p { VertexShader=NULL; PixelShader=NULL; } } technique low < string LOD=\"FIXEDFUNCTION\"; int WaterLOD=0; > { pass p { VertexShader=NULL; PixelShader=NULL; } }"
    effect: int = renderer.load_effect(source)
    for shader, water, expected_name in ((3, 2, "high"), (3, 1, "medium"), (3, 0, "low"), (0, 2, "low")):
        renderer.set_graphics_quality(GraphicsQuality(requested_shader=shader, requested_water=water))
        renderer.set_technique(effect, "high")
        assert renderer.effect_technique(effect) == expected_name
    renderer.release_effect(effect)
    renderer.set_graphics_quality(GraphicsQuality(requested_shader=0))
    effect = renderer.load_effect(source)
    assert renderer.effect_technique(effect) == "low"
    renderer.release_effect(effect)


def test_original_cadence_drives_ted_brush_2d_hold(wave_window: MainWindow, app: QApplication) -> None:
    window = wave_window
    controls = open_brush(window, app)
    select_choice(controls["height.cadence"], "Original", app)
    edit_number(controls["height.radius"], 10.0, app)
    window.view_host.show_workspace("2d")
    window.view.fit()
    app.processEvents()
    point: QPoint = window.view.mapFromScene(QPointF(STAMP_CELL+0.25, -STAMP_CELL-0.25))
    QTest.mousePress(window.view.viewport(), Qt.MouseButton.LeftButton, pos=point)
    before: np.ndarray = window.document.heights.copy()
    # Drive the connected timer signal deterministically, without wall-clock jitter.
    window.view._original_repeat_timer.timeout.emit()
    QTest.mouseRelease(window.view.viewport(), Qt.MouseButton.LeftButton, pos=point)
    assert np.any(window.document.heights > before)
    assert not window.view._original_repeat_timer.isActive()


def test_original_passability_class_from_height_controls(wave_window: MainWindow, app: QApplication) -> None:
    window = wave_window
    controls = open_brush(window, app)
    window.controllers.session_controller.set("tool", "Ramp")
    select_choice(controls["height.original_style"], "Passability Code Brush", app)
    assert window.controllers.tool() == "Raise"
    code_control = controls["passability.code"] if window.shell.name == "legacy" else controls["height.passability_code"]
    assert code_control.isEnabled()
    choices = window.controllers.passability.choices("code")
    code: int = next(choice.value for choice in choices if choice.value != window.controllers.passability.get("code"))
    select_choice(code_control, code, app)
    click_terrain(window, app)
    assert np.count_nonzero(window.document.passability == code) > 0
    expected: bytes = window.document._stage_current()
    assert window.document.save().written
    assert window.document.path.read_bytes() == expected
    np.testing.assert_array_equal(MapDocument(window.document.path).passability, window.document.passability)


def test_flat_recompute_keeps_requested_reference_without_byte_changes(wave_window: MainWindow, app: QApplication) -> None:
    window = wave_window
    controls = open_brush(window, app)
    before: bytes = window.document.preview_bytes
    edit_number(controls["height.height_max"], 100.0, app)
    button = controls.get("height.recompute") or window.shell.right_panel.findChild(QPushButton, "height.recompute")
    button.click()
    app.processEvents()
    assert window.document.height_reference_range == (0.0, 100.0)
    assert window.document.preview_bytes == before


@pytest.mark.parametrize("shell", SHELLS)
def test_height_and_water_edit_context_limits(make_window: Callable[[], MainWindow], app: QApplication,
    settings_map: tuple[MapDocument, bytes], shell: str) -> None:
    window: MainWindow = make_window()
    document, _raw = settings_map
    window.show_document(document)
    assert switch(window, app, shell) == (True, "")
    controls = open_brush(window, app)
    window.original_limits_action.trigger()
    edit_number(controls["height.water_table_height"], 900.0, app)
    assert fields.read_value(document, "terrain.water_table_height") == 900.0
    if shell == "legacy":
        window.shell.tool_pane.select_page("water")
        water_control = window.shell.tool_pane.pages["water"].controls["water.table_height"][0]
    else:
        window.shell.activate_entry("Water")
        window.shell.right_panel.focus_details("water")
        water_control = window.shell.right_panel.controls["water.table_height"]
    app.processEvents()
    edit_number(water_control, 800.0, app)
    assert fields.read_value(document, "terrain.water_table_height") == 500.0
    expected: bytes = document.preview_bytes
    assert document.save().written
    assert document.path.read_bytes() == expected


def test_height_reference_range_tracks_undo_redo_and_script_abort(tmp_path: Path) -> None:
    side_cells: int = STAMP_CELL * 2 + 1
    document: MapDocument = make_editable_map(tmp_path, np.zeros((side_cells, side_cells), np.int16))
    initial_range: tuple[float, float] = document.height_reference_range
    rows: slice = slice(0, 1)
    columns: slice = slice(0, len(REFERENCE_SAMPLES[0]))
    samples: np.ndarray = np.array(REFERENCE_SAMPLES, dtype=np.int16)
    document._apply_plane("heights", rows, columns, samples, label="Reference extremes")
    assert document.height_reference_range == REFERENCE_BOUNDS_WORLD_UNITS
    assert document.undo() and document.height_reference_range == initial_range
    assert document.redo() and document.height_reference_range == REFERENCE_BOUNDS_WORLD_UNITS
    entries: tuple[tuple[str, ...], tuple[str, ...]] = document.history.entries()
    with pytest.raises(ValueError, match="abort"):
        with document.script_run():
            document._apply_plane("heights", rows, columns,
                                  np.array(EXPANDED_REFERENCE_SAMPLES, dtype=np.int16), label="Expand")
            assert document.height_reference_range != REFERENCE_BOUNDS_WORLD_UNITS
            raise ValueError("abort")
    assert document.height_reference_range == REFERENCE_BOUNDS_WORLD_UNITS
    np.testing.assert_array_equal(document.heights[rows, columns], samples)
    assert document.history.entries() == entries


def test_numeric_policy_preserves_unedited_vector_axes_and_frame_zero() -> None:
    document: CinematicDocument = CinematicDocument.new()
    document.add_key(0, 0)
    document.add_key(0, 100)
    document.set_key_field(0, 1, "position", (20000.0, 0.0, -20000.0))
    document.original_limits = True
    document.set_key_field(0, 1, "position", (20000.0, 30000.0, -20000.0))
    assert document.key(0, 1).position == (20000.0, 10000.0, -20000.0)
    document.move_key_frame(0, 0, 25)
    assert document.key(0, 0).frame == 0


@pytest.mark.parametrize("lod,targets", ((0, set()), (1, {"reflection"}), (2, {"reflection", "refraction", "sky_cube"})))
def test_water_lod_allocates_only_selected_targets(lod: int, targets: set[str], monkeypatch: pytest.MonkeyPatch) -> None:
    from test_d3d_water_scene import WaterRenderer, build
    monkeypatch.setattr(WaterRenderer, "quality_levels", lambda self: QualityLevels(3, lod, 3, lod), raising=False)
    scene, renderer, _terrain, _camera, _loaded, settings = build(monkeypatch=monkeypatch)
    assert set(scene._targets) == targets
    from tededit.d3d.water import water_constants
    assert water_constants(replace(settings, fallback_opacity=0.2), lod=lod)["WaterColor"][3] == pytest.approx(0.2 if lod == 0 else settings.opacity)


def test_compatibility_height_clamp_respects_loaded_partner(wave_window: MainWindow, app: QApplication) -> None:
    window = wave_window
    controls = open_brush(window, app)
    window.controllers.height.load({"height_min": -1600.0, "height_max": -1500.0})
    window.original_limits_action.trigger()
    app.processEvents()
    edit_number(controls["height.height_min"], 0.0, app)
    assert window.controllers.height.get("height_min") == -1500.0
    assert window.controllers.height.get("height_max") == -1500.0


def test_additive_original_cone_real_controls_and_saved_heights(wave_window: MainWindow, app: QApplication) -> None:
    window = wave_window
    document: MapDocument = window.document
    controls = open_brush(window, app)
    select_choice(controls["height.original_style"], "Additive Code Brush", app)
    edit_number(controls["height.radius"], 100.0, app)
    edit_number(controls["height.strength"], 5.0, app)
    window.view_host.show_workspace("2d")
    window.view.fit()
    app.processEvents()
    point: QPoint = window.view.mapFromScene(QPointF(STAMP_CELL+0.25, -STAMP_CELL-0.25))
    hit: QPointF = window.view.mapToScene(point)
    row, column = np.indices(document.heights.shape)
    distance: np.ndarray = np.hypot(column*20.0-hit.x()*20.0, row*20.0+hit.y()*20.0)
    expected: np.ndarray = np.trunc(np.maximum(0.0, 1.0-distance/100.0)*5.0/document.height_scale).astype(np.int16)
    QTest.mouseClick(window.view.viewport(), Qt.MouseButton.LeftButton, pos=point)
    np.testing.assert_array_equal(document.heights, expected)
    assert document.save().written
    np.testing.assert_array_equal(MapDocument(document.path).heights, expected)


def test_texture_cadence_compares_whole_world_hits(wave_window: MainWindow, app: QApplication,
    monkeypatch: pytest.MonkeyPatch) -> None:
    window = wave_window
    controls = open_brush(window, app, "texture")
    select_choice(controls["texture.original_style"], "Point Brush", app)
    select_choice(controls["texture.cadence"], "Original", app)
    window.controllers.texture.set("slot", 2)
    engine = window.controllers.strokes
    positions: list[tuple[float, float]] = []
    stamp = engine.step
    def record_stamp(position: np.ndarray) -> None:
        positions.append(tuple(position))
        stamp(position)
    monkeypatch.setattr(engine, "step", record_stamp)
    assert engine.begin(16.049, 16.0)
    engine.move(16.0495, 16.0)  # 320.99 remains the same integer hit.
    assert len(positions) == 1
    engine.move(16.0505, 16.0)  # 321.01 crosses a world-unit boundary with only 0.02 movement.
    assert len(positions) == 2
    window.controllers.end_stroke()
