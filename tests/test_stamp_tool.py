"""Exercise the Stamp controller, height tool panels, and shared viewport gestures."""

from pathlib import Path

import numpy as np
import pytest
from PySide6.QtCore import QPoint, Qt
from PySide6.QtGui import QAction
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QLineEdit

from editing_helpers import app, big_map, fake_3d, flat_map, hub, legacy_window, make_editable_map, make_window  # noqa: F401
from tededit.controllers import Controllers
from tededit.controllers.base import Prompts
from tededit.document import MapDocument
from tededit.session import Session
from tededit.shaping import CELL, ShapeOverlay
from tededit import kernel, sidecar
from tededit.controllers.shaping import ShapeController
from tededit.ui.main_window import MainWindow
from test_ui_interface_switch import switch
from test_ui_shaping import click, pixel, shape_window, shell, use  # noqa: F401
from test_viewport_input import mouse_move

CENTRE_WORLD = (1280.0, 1280.0)
FREE_POINT_WORLD = (3000.0, 1280.0)
PROTECT_BOX_WORLD = ((1140.0, 1140.0), (1420.0, 1140.0), (1420.0, 1420.0), (1140.0, 1420.0))
MASK_POLYGON_WORLD = ((0.0, 1260.0), (4000.0, 1260.0), (4000.0, 1420.0), (0.0, 1420.0))
OUTSIDE_WORLD = (-5000.0, -5000.0)
SLOPED_MAP_SIZE_VERTICES = 129
SLOPED_MAP_CENTRE_WORLD = (640.0, 1280.0)
CLAMP_HEIGHT_WORLD = 2000.0


def test_click_applies_one_undo_step_named_for_the_shape(hub: Controllers, big_map: MapDocument) -> None:
    hub.session_controller.set("tool", "Stamp")
    hub.shape.set("stamp_shape", "Crater")
    before: np.ndarray = big_map.heights.copy()
    assert hub.shape.stamp_apply(*CENTRE_WORLD)
    assert big_map.history.labels[-1] == "Crater" and not np.array_equal(big_map.heights, before)
    big_map.undo()
    np.testing.assert_array_equal(big_map.heights, before)


def test_hover_previews_without_editing(hub: Controllers, big_map: MapDocument) -> None:
    hub.session_controller.set("tool", "Stamp")
    labels: tuple[str, ...] = big_map.history.labels
    hub.shape.stamp_hover(*CENTRE_WORLD)
    preview: ShapeOverlay | None = hub.shape.preview()
    assert preview is not None and preview.surface is not None and big_map.history.labels == labels
    hub.shape.stamp_hover(*CENTRE_WORLD)
    assert hub.shape.preview() is preview


def test_protect_region_and_live_mirror_apply(hub: Controllers, big_map: MapDocument) -> None:
    hub.session_controller.set("tool", "Stamp")
    hub.shape.set("stamp_shape", "Hill")
    hub.shape.set("stamp_radius", 100.0)
    hub.shape.set("stamp_blend", 0.0)
    hub.protect.add(PROTECT_BOX_WORLD)
    hub.height.set("mask_polygon", MASK_POLYGON_WORLD)
    hub.height.mask_document = big_map
    before: np.ndarray = big_map.heights.copy()
    assert not hub.shape.stamp_apply(*CENTRE_WORLD)
    np.testing.assert_array_equal(big_map.heights[big_map.protected], before[big_map.protected])

    hub.session_controller.set("mirror", "X")
    assert hub.shape.stamp_apply(*FREE_POINT_WORLD)
    row, col = round(FREE_POINT_WORLD[1] / CELL), round(FREE_POINT_WORLD[0] / CELL)
    mirrored_col: int = big_map.width - 1 - col
    assert big_map.heights[row, col] != before[row, col]
    assert big_map.heights[row, mirrored_col] == big_map.heights[row, col]
    assert np.array_equal(big_map.heights[:row - 1], before[:row - 1])
    assert big_map.history.labels[-1] == "Hill"


def test_crater_refuses_unreadable_protect_regions(hub: Controllers, big_map: MapDocument) -> None:
    region = sidecar.ProtectRegion("Keep ground", PROTECT_BOX_WORLD)
    payload: dict[str, object] = sidecar.to_json(sidecar.Sidecar(protect=(region,)))
    payload["format"] = sidecar.FORMAT + 1
    unreadable: sidecar.Sidecar
    unreadable, _ = sidecar.from_json(payload)
    assert unreadable.raw_top is not None
    assert big_map.set_sidecar(unreadable, label="Load newer Protect regions")
    hub.session_controller.set("tool", "Stamp")
    hub.shape.set("stamp_shape", "Crater")
    reports: list[tuple[str, str]] = []
    hub.shape.status.connect(lambda level, message: reports.append((level, message)))
    before: np.ndarray = big_map.heights.copy()
    assert not hub.shape.stamp_apply(*CENTRE_WORLD)
    np.testing.assert_array_equal(big_map.heights, before)
    assert reports[-1] == ("warning", "Crater not applied: Protect regions could not be read")


def test_turn_commands_only_with_stamp(hub: Controllers) -> None:
    hub.session_controller.set("tool", "Raise")
    assert not hub.registry.state("shape.stamp_turn").enabled
    assert not hub.registry.state("shape.stamp_turn_quarter").enabled
    hub.session_controller.set("tool", "Stamp")
    hub.registry.run("shape.stamp_turn")
    assert hub.shape.get("stamp_angle") == 15
    hub.registry.run("prefabs.rotate_quarter")
    assert hub.shape.get("stamp_angle") == 105
    hub.registry.run("objects.rotate")
    assert hub.shape.get("stamp_angle") == 120
    assert not hub.registry.state("objects.rotate_left").enabled and not hub.registry.state("objects.rotate_right").enabled


def test_mesa_reports_whether_its_cliff_blocks(hub: Controllers, big_map: MapDocument) -> None:
    hub.session_controller.set("tool", "Stamp")
    hub.shape.set("stamp_shape", "Mesa")
    hub.shape.set("stamp_cliff", 100)
    hub.shape.stamp_hover(*CENTRE_WORLD)
    assert "blocks units" in hub.shape.stamp_cliff_note()


@pytest.mark.parametrize("shape", ["Hill", "Mesa"])
def test_mirrored_stamps_use_ground_under_each_image(tmp_path: Path, app: QApplication, shape: str) -> None:
    slope: np.ndarray = np.tile(np.arange(SLOPED_MAP_SIZE_VERTICES, dtype=np.int16), (SLOPED_MAP_SIZE_VERTICES, 1))
    document: MapDocument = make_editable_map(tmp_path, slope)
    controllers = Controllers(Session(), prompts=Prompts())
    controllers.session.set_document("map", document)
    controllers.configure_tools(document, kernel.known_passability_codes())
    controllers.session_controller.set("tool", "Stamp")
    controllers.session_controller.set("mirror", "X")
    controllers.shape.set("stamp_shape", shape)
    controllers.shape.set("stamp_roughness", 0)
    assert controllers.shape.stamp_apply(*SLOPED_MAP_CENTRE_WORLD)
    row, col = round(SLOPED_MAP_CENTRE_WORLD[1] / CELL), round(SLOPED_MAP_CENTRE_WORLD[0] / CELL)
    mirrored_col: int = document.width - 1 - col
    assert document.heights[row, col] > slope[row, col]
    assert document.heights[row, col] - slope[row, col] == document.heights[row, mirrored_col] - slope[row, mirrored_col]


def test_clipped_stamp_commits_and_outside_stamp_reports(hub: Controllers, flat_map: MapDocument) -> None:
    hub.session_controller.set("tool", "Stamp")
    reports: list[str] = []
    hub.shape.status.connect(lambda _level, message: reports.append(message))
    assert hub.shape.stamp_apply(0.0, 0.0)
    assert flat_map.heights[0, 0] < 0
    assert not hub.shape.stamp_apply(*OUTSIDE_WORLD)
    assert flat_map.history.labels == ("Crater",) and "overlap the map" in reports[-1]


def test_stamp_clamps_and_keeps_passability(hub: Controllers, flat_map: MapDocument) -> None:
    hub.session_controller.set("tool", "Stamp")
    hub.shape.set("stamp_shape", "Hill")
    hub.shape.set("stamp_height", CLAMP_HEIGHT_WORLD)
    hub.shape.set("update_passability", True)
    passability: np.ndarray = flat_map.passability.copy()
    assert hub.shape.stamp_apply(320.0, 320.0)
    assert flat_map.heights.max() == np.iinfo(np.int16).max
    np.testing.assert_array_equal(flat_map.passability, passability)


def test_three_dimensional_shift_click_stamps_once(shape_window: MainWindow, flat_map: MapDocument) -> None:
    use(shape_window, "Stamp")
    centre_world = (320.0, 320.0)
    point: QPoint = pixel(shape_window, *centre_world)
    shape_window.terrain_view.input.move(mouse_move(point.x(), point.y(), Qt.NoButton))
    preview: ShapeOverlay | None = shape_window.controllers.shape.preview()
    assert preview is not None and preview.outline and preview.contours and preview.surface is not None
    click(shape_window, *centre_world, Qt.ShiftModifier)
    assert flat_map.history.labels == ("Crater",)


def test_stamp_hover_survives_apply_undo_and_redo(shape_window: MainWindow, flat_map: MapDocument) -> None:
    use(shape_window, "Stamp")
    shape: ShapeController = shape_window.controllers.shape
    shape.set("stamp_shape", "Mesa")
    centre_world = (320.0, 320.0)
    shape.stamp_hover(*centre_world)
    assert shape.stamp_apply(*centre_world)
    assert flat_map.history.labels == ("Mesa",)
    assert shape._stamp_centre == centre_world and shape.stamp_cliff_note()
    shape_window.undo()
    assert shape._stamp_centre == centre_world and shape.stamp_cliff_note()
    shape_window.redo()
    assert shape._stamp_centre == centre_world and shape.stamp_cliff_note()
    shape_window.terrain_view.input.focus_out()
    assert shape._stamp_centre is None and not shape.stamp_cliff_note()


def test_two_dimensional_click_and_window_shortcuts(
    legacy_window: MainWindow, app: QApplication, flat_map: MapDocument,
) -> None:
    window: MainWindow = legacy_window
    window.view_host.show_workspace("2d")
    window.controllers.session_controller.set("tool", "Stamp")
    app.processEvents()
    regular: QAction = window.command_actions["objects.rotate"]
    quarter: QAction = window.command_actions["prefabs.rotate_quarter"]
    assert regular.isEnabled() and regular.shortcut().toString() == "R"
    assert quarter.isEnabled() and quarter.shortcut().toString() == "Shift+R"
    regular.trigger()
    quarter.trigger()
    assert window.controllers.shape.get("stamp_angle") == 105
    centre_grid = (16, 16)
    point: QPoint = window.view.mapFromScene(window.view.grid_to_scene(*centre_grid))
    QTest.mouseClick(window.view.viewport(), Qt.LeftButton, Qt.NoModifier, point)
    assert flat_map.history.labels == ("Crater",)


@pytest.mark.parametrize("interface", ["legacy", "modern"])
def test_panels_show_only_the_selected_shapes_handles(
    legacy_window: MainWindow, app: QApplication, flat_map: MapDocument, interface: str,
) -> None:
    window: MainWindow = legacy_window
    if interface == "modern":
        assert switch(window, app, interface) == (True, "")
    window.controllers.session_controller.set("tool", "Stamp")
    app.processEvents()
    if interface == "modern":
        panel = window.shell.right_panel
        controls = panel.controls
    else:
        window.shell.tool_pane.select_page("height")
        page = window.shell.tool_pane.pages["height"]
        controls = {key: widgets[0] for key, widgets in page.controls.items()}
    assert not controls["shape.stamp_rim_height"].isHidden()
    assert controls["shape.stamp_cliff"].isHidden()
    window.controllers.shape.set("stamp_shape", "Mesa")
    window.controllers.shape.stamp_hover(320.0, 320.0)
    app.processEvents()
    assert controls["shape.stamp_rim_height"].isHidden()
    assert not controls["shape.stamp_cliff"].isHidden()
    note = controls["shape.stamp_cliff_note"]
    assert isinstance(note, QLineEdit) and note.isReadOnly() and note.text() == "Cliff blocks units"
