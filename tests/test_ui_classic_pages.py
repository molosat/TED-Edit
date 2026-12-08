"""Classic page-table coverage; UI exposure is exercised by pane/reach tests.

Schema additions must choose a page row or document where they belong.
"""

from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass, replace
from pathlib import Path
import threading
from types import SimpleNamespace

import numpy as np
import pytest
from PySide6.QtCore import QModelIndex, QPoint, Qt
from PySide6.QtGui import QColor, QImage
from PySide6.QtTest import QTest
from PySide6.QtWidgets import (QApplication, QCheckBox, QComboBox, QFormLayout, QGroupBox, QLabel,
                               QLayout, QLayoutItem, QLineEdit, QListWidget, QPushButton, QWidget)

from tededit.controllers import CONTROLLER_CLASSES, Controllers
from tededit.controllers.base import ToolController
from tededit.controllers.objects import ObjectsController
from tededit import fields
from tededit.original_brushes import STYLES
from tededit.document import MapDocument
from tededit.templates import TemplateChoice, TemplateProvider
from tededit.thumbnails.cache import YAWS
from tededit.thumbnails.identity import ThumbnailKey
from tededit.controllers.features import ATLAS_CELLS
from tededit.controllers.schema import Setting, ValueState
from tededit.controllers.terrain import HEIGHT_TOOLS, SHAPE_TOOLS
from tededit.ui.asset_browser import _TextureSources
from tededit.ui.bindings import _Binding, pending_value
from tededit.ui.classic.decal_picker import ATLAS_NAME, ClassicDecalPicker
from tededit.ui.classic.field_row import ClassicField
from tededit.ui.classic.float_spin import DISPLAY_DECIMAL_PLACES, ClassicFloatSpin
from tededit.ui.classic.object_tree import AddListCombo, ObjectPreview, ObjectTypeTree
from tededit.ui.classic.pages import PAGES, PAGE_BY_ID, Group, Page, Row
from tededit.ui.classic.pane import ClassicPage, ToolPane
from tededit.ui.classic.page_editors import BrushGlyph, ClampCheckBox, ClassicObjectProperties, TextureResource, ZoneList
from tededit.ui.classic.slot_grid import CELL_SIZE_PX, NO_GAME_REASON, SLOT_COUNT, SlotGrid
from tededit.ui.classic.swatch_button import RGB, SwatchButton
from tededit.ui.colour_dialog import LiveColourDialog
from tededit.ui.main_window import MainWindow
from tededit.tga import write_tga
from editing_helpers import fake_provider, object_map
from test_ui_interface_switch import switch
from test_ui_shells import app, fake_3d, make_window, settings_map, run_until  # noqa: F401
from test_environments import environment_map  # noqa: F401
from test_features import feature_map, zone_geometry_map  # noqa: F401

PRECISE_VALUE = 0.05000000074505806
TYPED_VALUE = 0.051234567
SMALL_STEP = 0.001
TEXTURE_SIZE_PX = 16
SYNTHETIC_RGBA = (30, 90, 150, 255)
RGB_BYTES = (10, 20, 30)
OUT_OF_RANGE_RGB = (-0.25, 1.5, 0.75)
EDITED_RGB_COMPONENT = 1.75
RGB_CHANNEL_MAX = 255
LARGE_VALUE = 1000000.1250001
HIGHER_DECIMAL_PLACES = 3
OUT_OF_RANGE_SHININESS = 512.125
SHININESS_EDIT_RANGE = (1., 256.)
PASSABILITY_RADIUS_WORLD_UNITS = 173.12
DECAL_CELL_SIZE_PX = 64 / 1.5

# These independent captions pin the SS templates, including deliberate omissions
# and TED-Edit additions specified in legacy-classic §3.3–3.9.
PAGE_INVENTORY: tuple[tuple[str, str, tuple[tuple[str, tuple[str, ...]], ...]], ...] = (
    ("texture", "SS §6.3", (
        ("Texture Set", ("Texture slot", "Load", "Save")),
        ("Material Settings", ("Texture Path:", "Bump Texture:", "Surface Type:", "Material Diffuse Color :",
            "Material Specular Color :", "Material Shininess :", "Texture Scale :", "Z Angle:", "Tilt Angle:",
            "Lock Settings", "Hard Edge", "Hole")),
        ("Brush Style", ("Brush Style", "Brush Radius :", "TerrainPassability :")),
    )),
    ("height", "SS §6.4", (
        ("Brush Style", ("Operation",)),
        ("Height Brush Settings", ("Radius:", "Intensity:", "Smooth Weight:", "Terrain Passability :")),
        ("Water Settings", ("Water Table Height",)),
        ("Height Map", ("Min:", "Max:", "Recompute Height Map", "", "Load", "Save As")),
    )),
    ("water", "SS §6.5", (
        ("Water Settings", ("Water Table Height", "Render Mode", "Opacity", "Reflection Distortion", "Refraction Distortion")),
        ("Texture/Color", ("Sky Color", "Water Color 1", "Water Color 2", "Water Texture 1", "Water Texture 2", "Water Texture 3")),
        ("Behavior", ("Size", "Tilt Angle", "Velocity", "Direction", "Size", "Tilt Angle", "Velocity", "Direction")),
    )),
    ("environment", "SS §6.6", (
        ("Environment Settings", ("View By Weather Type", "View All", "Available", "Add", "Remove", "Current", "Weather", "Intensity", "Z Angle", "Tilt Angle",
            "Ambient Color", "Specular Color", "Diffuse Color", "Shadow Color:", "Fog Start", "Fog End", "Fog Color",
            "Fog Enabled", "Force Fill Light Alignment", "Weather")),
        ("Fill Light Settings", ("Intensity 1", "Z Angle 1", "Tilt Angle 1", "Diffuse Color", "Mirror Sun",
            "Intensity 2", "Z Angle 2", "Tilt Angle 2", "Diffuse Color:")),
        ("Sky Dome", ("Dome1", "Z", "Tilt", "Dome2", "Z", "Tilt")),
        ("Weather Settings", ("Heading", "Speed", "Size", "Speed", "Cloud Texture")),
        ("Bloom", ("Cutoff", "Strength", "Size")),
        ("Environment Set Operations", ("Save", "Load", "Merge")),
    )),
    ("objects", "SS §6.7", (
        ("Add Object", ("Object Types", "Add List", "Clear Object List")),
        ("Preview", ("Preview",)),
        ("Object Add Tools", ("Scatter Radius", "Objects per second", "Spacing", "Cell Snap", "Random Angle")),
        ("Selected Object", ("Properties",)),
        ("Current Faction Owner", ("",)),
    )),
    ("zones", "SS §6.8", (
        ("Auto Zoning", ("Total AI Hint Zone Count", "Automatically Generate AI Hint Zones")),
        ("AI Zone Editing", ("Zones", "Delete Zone", "Brush Type", "Cell Radius")),
        ("AI Zone Parameters", ("Current Zone Name", "Current Zone Center Point", "Connection Type:", "Connect Zone",
            "Current Zone Connections", "Hint List:", "Add Hint", "Delete Hint", "Hint Token:", "Hint Value:")),
    )),
    ("decals", "SS §6.9", (
        ("Decals", ("Decal texture",)),
        ("Decal Properties", ("Render Mode", "Scale X and Y Simultaneously", "Scale X", "Scale Y", "Angle", "Intensity")),
    )),
    ("tracks", "SS §6.10", (
        ("Track", ("Type", "Texture", "Track Width", "Segment Width", "U", "V Scroll", "Opacity",
            "Start Opacity", "End Opacity", "Edge1 Opacity", "Edge2 Opacity", "U Stretch (Texture Tiling)",
            "Clamp Texture U", "Clamp Texture V", "Z Adjust (Rivers only)", "Apply River Passability", "Remove")),
        ("Current Control Point", ("Width", "Remove")),
        ("", ("Ctrl + Shift + Left Click to start a new track.\nShift + Left Click to add a point to the track.",)),
    )),
    ("cinematics", "SS §6.12", (
        ("Cinematics", ("Timeline", "")),
        ("Cinematic Frames", ("Current Frame", "Total Frames", "Start Frame", "End Frame")),
        ("", ("Track",)),
        ("Information", ("Current Selected Object", "Camera To Target")),
        ("Cinematic Options", ("Player ID", "Anti-Alias", "Enable Explosion Jitter", "Reaction", "Inertia", "Auto Key Frame", "Preserve Z")),
        ("Save/Load Cinematic Camera", ("Save", "Load")),
        ("Save/Load Game Replay", ("Save", "Load")),
        ("Capture Options", ("Capture Width", "Capture Height", "Directory", "Shot Name", "Capture", "Cinematic View")),
        ("Game Recording", ("Stop", "Pause", "Play", "Previous", "Next")),
    )),

)


@dataclass
class SyntheticTextures:
    game: SimpleNamespace
    worker_threads: list[int]


@pytest.fixture
def synthetic_textures(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest) -> SyntheticTextures:
    pixels: np.ndarray = np.empty((TEXTURE_SIZE_PX, TEXTURE_SIZE_PX, len(SYNTHETIC_RGBA)), dtype=np.uint8)
    pixels[:] = getattr(request, "param", SYNTHETIC_RGBA)
    path: Path = tmp_path / "synthetic.tga"
    write_tga(path, pixels)
    raw: bytes = path.read_bytes()
    worker_threads: list[int] = []

    def read_texture(_sources: _TextureSources, _name: str) -> tuple[str, bytes]:
        worker_threads.append(threading.get_ident())
        return "synthetic.tga", raw

    monkeypatch.setattr(_TextureSources, "read", read_texture)
    return SyntheticTextures(SimpleNamespace(_layers=(), _archives={}, root=tmp_path), worker_threads)


# These entries have a reachable menu, panel or viewport home, or belong to Modern only.
ELSEWHERE: dict[str, str] = {
    "cinematic.toggle_look_through": "menu: View > Panels > Additional commands",
    "cinematic.camera_track": "menu: View > Panels > Additional commands",
    "cinematic.target_track": "menu: View > Panels > Additional commands",
    "brush.smaller": "menu: View > Panels > Additional commands",
    "brush.larger": "menu: View > Panels > Additional commands",
    "passability.reset": "menu: Edit > Reset Passability",
    "water.convert": "menu: Edit > Convert Water",
    "objects.rotate_left": "menu: View > Panels > Additional commands",
    "objects.rotate_right": "menu: View > Panels > Additional commands",
    "objects.variant_next": "viewport: period and greater-than keys",
    "objects.variant_previous": "viewport: comma and less-than keys",
    "objects.delete": "menu: Edit > Delete objects",
    "objects.cut": "menu: Edit > Cut",
    "objects.copy": "menu: Edit > Copy",
    "objects.paste": "menu: Edit > Paste",
    "objects.duplicate": "menu: Edit > Duplicate",
    "objects.rotate": "menu: Edit > Rotate heading",
    "shape.stamp_turn": "viewport: R with the Stamp tool",
    "shape.stamp_turn_quarter": "viewport: Shift+R with the Stamp tool",
    "objects.select_by_owner": "menu: Edit > Select by > Owner",
    "objects.select_by_category": "menu: Edit > Select by > Category",
    "objects.select_by_type": "menu: Edit > Select by > Type",
    "objects.select_in_zone": "menu: Edit > Select by > AI zone",
    "objects.group": "menu: Edit > Group",
    "objects.ungroup": "menu: Edit > Ungroup",
    "objects.replace_type": "menu: Edit > Replace type",
    "objects.scatter_ring_outer_radius": "Modern only: Classic sets the outer edge on the map",
    "objects.scatter_ring_inner_radius": "Modern only: Classic uses the inner radius percentage",
    "objects.scatter_rectangle_width": "Modern only: Rectangle fields are a Modern shape",
    "objects.scatter_rectangle_height": "Modern only: Rectangle fields are a Modern shape",
    "objects.palette_preset": "Modern only: Classic combines presets and saved palettes in one picker",
    "objects.palette_saved": "Modern only: Classic combines presets and saved palettes in one picker",
}
EXPECTED_PAGE_IDS: tuple[str, ...] = (
    "texture", "height", "water", "environment", "objects", "zones", "decals", "tracks", "cinematics",
)


def test_classic_pages_cover_every_setting() -> None:
    controllers: dict[str, type[ToolController]] = {controller.id: controller for controller in CONTROLLER_CLASSES}
    rows: tuple[Row, ...] = tuple(row for page in PAGES for group in page.groups for row in group.rows)
    covered: set[str] = {row.key for row in rows if row.key}
    covered.update(key for row in rows for _tool, key in row.bind_by_tool)
    covered.update(key for row in rows for key in row.editor_keys)
    owned_controller_ids: set[str] = {controller_id for page in PAGES for controller_id in page.controllers}
    owned_keys: set[str] = {
        f"{controller_id}.{setting.name}"
        for controller_id in owned_controller_ids for setting in controllers[controller_id].SETTINGS
    }
    owned_keys.update(
        command.id for controller_id in owned_controller_ids for command in controllers[controller_id].COMMANDS
    )
    missing: set[str] = owned_keys - covered - ELSEWHERE.keys()
    assert not missing, f"Choose a Classic row or document where these belong: {sorted(missing)}"
    assert not ELSEWHERE.keys() - owned_keys, "Remove stale coverage exceptions when a schema entry is removed"
    assert all(home.startswith(("menu:", "hidden panel:", "viewport:", "no Legacy surface before either", "Modern only:"))
               for home in ELSEWHERE.values())

    all_keys: set[str] = {
        f"{controller.id}.{setting.name}" for controller in CONTROLLER_CLASSES for setting in controller.SETTINGS
    }
    all_keys.update(command.id for controller in CONTROLLER_CLASSES for command in controller.COMMANDS)
    assert not covered - all_keys, "Rows must bind registered settings/commands, not spec shorthand"
    assert tuple(page.id for page in PAGES) == EXPECTED_PAGE_IDS
    assert PAGE_BY_ID == {page.id: page for page in PAGES}
    assert all(page.tools and page.groups for page in PAGES)
    assert all(row.key or row.widget_id for row in rows)


def test_runtime_field_rows_use_registered_names() -> None:
    from tededit import kernel

    try:
        registry = kernel.import_kernel_module("ted_fields").REGISTRY
    except (kernel.KernelNotFound, ImportError) as error:
        pytest.skip(str(error))
    field_rows: tuple[Row, ...] = tuple(
        row for page in PAGES for group in page.groups for row in group.rows if row.widget_id.startswith("field:")
    )
    fields: set[str] = {row.widget_id.removeprefix("field:") for row in field_rows}
    expected_fields: set[str] = {
        name for name in registry if name.startswith(("env.", "terrain.layer_")) or name == "terrain.cloud_texture"
    }
    assert fields == expected_fields
    assert all(row.key in {"environment.fields", "texture.layer_material"} for row in field_rows)


def test_page_rows_keep_tool_visibility_and_brush_bindings_explicit() -> None:
    texture: Page = PAGE_BY_ID["texture"]
    height: Page = PAGE_BY_ID["height"]
    texture_radius: Row = next(row for group in texture.groups for row in group.rows if row.key == "texture.radius")
    height_radius: Row = next(row for group in height.groups for row in group.rows if row.key == "height.radius")
    assert dict(texture_radius.bind_by_tool) == {
        "Paint texture": "texture.radius", "Paint passability": "passability.radius",
    }
    assert dict(height_radius.bind_by_tool)["Paint passability"] == "passability.radius"
    assert height_radius.show_when is not None
    assert not {"Ramp", "Plateau", "Stamp", "Protect", "Path"} & height_radius.show_when
    assert all(not page.land_only for page in PAGES if page.id in {"environment", "objects", "cinematics"})
    assert all(page.land_only for page in PAGES if page.id not in {"environment", "objects", "cinematics"})


def test_classic_field_row_displays_fixed_decimals_and_stored_value(
    make_window: Callable[[], MainWindow], environment_map: tuple[MapDocument, bytes],
) -> None:
    document, _ = environment_map
    name: str = "env.sun_intensity"
    document.set_field(name, {"env": 0}, 1.0)
    window: MainWindow = make_window()
    window.show_document(document)
    window.shell.tool_pane.select_page("environment")
    page: ClassicPage = window.shell.tool_pane.pages["environment"]
    field: ClassicField = next(field for field in page.findChildren(ClassicField) if field.name == name)
    spin: ClassicFloatSpin = field.editor.spins[0]
    assert spin.text() == "1.00"
    assert isinstance(spin, ClassicFloatSpin)
    assert "Stored value: 1.0" in spin.toolTip()


def test_two_decimal_display_never_writes(
    make_window: Callable[[], MainWindow], environment_map: tuple[MapDocument, bytes],
    app: QApplication, monkeypatch: pytest.MonkeyPatch,
) -> None:
    document: MapDocument = environment_map[0]
    document.set_field("env.sun_intensity", {"env": 0}, PRECISE_VALUE)
    window: MainWindow = make_window()
    window.show_document(document)
    window.shell.tool_pane.select_page("environment")
    page: ClassicPage = window.shell.tool_pane.pages["environment"]
    field: ClassicField = next(field for field in page.findChildren(ClassicField) if field.name == "env.sun_intensity")
    spin: ClassicFloatSpin = field.editor.spins[0]
    before: tuple[bytes, tuple[str, ...], bool] = document.preview_bytes, document.history.labels, document.dirty
    writes: list[object] = []
    set_field: Callable[..., object] = document.set_field

    def observe_write(name: str, target: dict[str, int] | None, value: object) -> object:
        writes.append(value)
        return set_field(name, target, value)

    monkeypatch.setattr(document, "set_field", observe_write)
    assert spin.text() == "0.05" and spin.value() == PRECISE_VALUE
    assert repr(PRECISE_VALUE) in spin.toolTip()
    spin.setFocus()
    spin.clearFocus()
    spin.editingFinished.emit()
    for page_id in ("texture", "height", "water", "environment"):
        window.shell.tool_pane.select_page(page_id)
        app.processEvents()
        # Precision applies to deferred operation and advanced controls as well.
        page: ClassicPage = window.shell.tool_pane.pages[page_id]
        for spec in page.spec.groups:
            page.ensure_group_built(spec.label)
        for group in page.groups.values():
            if group.isCheckable():
                group.setChecked(True)
        for control in page.findChildren(ClassicFloatSpin):
            assert (control.display_decimals >= DISPLAY_DECIMAL_PLACES or control.objectName() == "tracks.segment_width") and control.suffix() == ""
            if control.objectName() != "unavailable":
                assert repr(control.value()) in control.toolTip()
    assert window.shell.validate_pending() is None
    assert switch(window, app, "modern") == (True, "")
    assert switch(window, app, "legacy") == (True, "")
    assert writes == []
    assert (document.preview_bytes, document.history.labels, document.dirty) == before

    spin.setSingleStep(SMALL_STEP)
    spin.stepBy(1)
    spin.editingFinished.emit()
    assert writes == [pytest.approx(PRECISE_VALUE + SMALL_STEP)]
    assert fields.read_value(document, field.name, {"env": 0}) == pytest.approx(PRECISE_VALUE + SMALL_STEP)
    spin.setFocus()
    spin.selectAll()
    QTest.keyClicks(spin, str(TYPED_VALUE))
    QTest.keyClick(spin, Qt.Key.Key_Return)
    assert writes[-1] == TYPED_VALUE
    assert fields.read_value(document, field.name, {"env": 0}) == pytest.approx(TYPED_VALUE)


def test_classic_spin_large_values_suffixes_and_unedited_range_exceptions(app: QApplication) -> None:
    spin: ClassicFloatSpin = ClassicFloatSpin(decimals=HIGHER_DECIMAL_PLACES)
    spin.setValue(LARGE_VALUE)
    spin.setSuffix(" degrees")
    assert spin.text() == f"{LARGE_VALUE:.{HIGHER_DECIMAL_PLACES}f}"
    assert spin.suffix() == "" and repr(LARGE_VALUE) in spin.toolTip() and "degrees" in spin.toolTip()
    spin.setRange(*SHININESS_EDIT_RANGE)
    spin.setValue(OUT_OF_RANGE_SHININESS)
    assert pending_value(spin, "texture.layer_material", OUT_OF_RANGE_SHININESS) == OUT_OF_RANGE_SHININESS
    assert repr(OUT_OF_RANGE_SHININESS) in spin.toolTip()
    spin.deleteLater()


def test_slot_grid_selects_the_slot_and_shows_thumbnails(
    make_window: Callable[[], MainWindow], settings_map: tuple[MapDocument, bytes],
    app: QApplication, synthetic_textures: SyntheticTextures,
) -> None:
    window: MainWindow = make_window()
    document: MapDocument = settings_map[0]
    window.show_document(document)
    window.game_data = synthetic_textures.game
    window.shell.tool_pane.select_page("texture")
    grid: SlotGrid = window.shell.tool_pane.pages["texture"].controls["texture.slot"][0]
    before: tuple[bytes, tuple[str, ...], bool] = document.preview_bytes, document.history.labels, document.dirty
    run_until(app, lambda: bool(grid.loader.images))
    assert all(worker != threading.get_ident() for worker in synthetic_textures.worker_threads)
    image: QImage = next(iter(grid.loader.images.values()))
    assert image.pixelColor(0, 0).getRgb() == SYNTHETIC_RGBA
    assert grid.model().rowCount() == SLOT_COUNT
    column_count: int = grid.viewport().width() // CELL_SIZE_PX
    assert grid.gridSize().width() == CELL_SIZE_PX
    cells: list[QPoint] = [grid.visualRect(grid.model().index(row, 0)).topLeft() for row in range(column_count + 1)]
    assert len({point.y() for point in cells[:column_count]}) == 1
    assert cells[column_count].y() > cells[0].y()
    selected_index: QModelIndex = grid.model().index(1, 0)
    QTest.mouseClick(grid.viewport(), Qt.MouseButton.LeftButton, pos=grid.visualRect(selected_index).center())
    assert window.controllers.texture.get("slot") == selected_index.data(Qt.ItemDataRole.UserRole)
    assert grid.currentIndex() == selected_index
    assert (document.preview_bytes, document.history.labels, document.dirty) == before


def test_slot_grid_without_game_data(
    make_window: Callable[[], MainWindow], settings_map: tuple[MapDocument, bytes], app: QApplication,
) -> None:
    window: MainWindow = make_window()
    window.show_document(settings_map[0])
    window.shell.tool_pane.select_page("texture")
    grid: SlotGrid = window.shell.tool_pane.pages["texture"].controls["texture.slot"][0]
    app.processEvents()
    assert grid.model().rowCount() and not grid.loader.images
    assert not grid.loader._jobs
    assert NO_GAME_REASON in grid.model().index(0, 0).data(Qt.ItemDataRole.ToolTipRole)
    assert grid.model().index(0, 0).data(Qt.ItemDataRole.DisplayRole).startswith("0:")
    # Rendering the fallback uses only the slot palette, so missing game data is usable.
    assert not grid.grab().isNull()


def test_slot_grid_clears_stale_choices_after_document_replacement(
    make_window: Callable[[], MainWindow], settings_map: tuple[MapDocument, bytes], app: QApplication,
) -> None:
    window: MainWindow = make_window()
    window.show_document(settings_map[0])
    window.shell.tool_pane.select_page("texture")
    grid: SlotGrid = window.shell.tool_pane.pages["texture"].controls["texture.slot"][0]
    assert grid.model().rowCount()
    space: MapDocument = object_map("space")
    window.show_document(space)
    app.processEvents()
    assert grid.model().rowCount() == SLOT_COUNT
    assert grid.choice_items() == ()
    assert all(not grid.model().item(slot).isEnabled() for slot in range(SLOT_COUNT))


@pytest.mark.parametrize("page_id, key, field_name", [
    ("environment", "environment.fields", "env.sun_diffuse"),
    ("texture", "texture.layer_material", "terrain.layer_diffuse"),
    ("water", "water.color_1", "terrain.water_color_1"),
])
def test_swatch_opens_the_live_colour_dialog_one_entry(
    make_window: Callable[[], MainWindow], environment_map: tuple[MapDocument, bytes], app: QApplication,
    page_id: str, key: str, field_name: str,
) -> None:
    window: MainWindow = make_window()
    document: MapDocument = environment_map[0]
    window.show_document(document)
    window.shell.tool_pane.select_page(page_id)
    page: ClassicPage = window.shell.tool_pane.pages[page_id]
    field: ClassicField | None = next((field for field in page.findChildren(ClassicField) if field.name == field_name), None)
    swatch: SwatchButton = field.swatch if field is not None else page.controls[key][0]
    before: tuple[bytes, tuple[str, ...], bool] = document.preview_bytes, document.history.labels, document.dirty
    swatch.click()
    dialog: LiveColourDialog = swatch.dialog
    assert isinstance(dialog, LiveColourDialog) and not dialog.isModal()
    dialog.setCurrentColor(QColor(*RGB_BYTES))
    assert (document.preview_bytes, document.history.labels, document.dirty) == before
    if field_name != "terrain.layer_diffuse":
        assert document.colour_overrides[field_name] == pytest.approx(tuple(value / RGB_CHANNEL_MAX for value in RGB_BYTES))
    dialog.accept()
    app.processEvents()
    assert len(document.history.labels) == len(before[1]) + 1
    assert document.history.labels[-1] == f"Set {field_name}"
    assert not document.colour_overrides
    after: tuple[bytes, tuple[str, ...], bool] = document.preview_bytes, document.history.labels, document.dirty
    committed: RGB | None = swatch.binding_value()
    swatch.click()
    swatch.dialog.setCurrentColor(QColor("red"))
    swatch.dialog.reject()
    app.processEvents()
    assert (document.preview_bytes, document.history.labels, document.dirty) == after
    assert swatch.binding_value() == committed and swatch._painted == committed
    assert not document.colour_overrides


def test_out_of_range_vec3_swatch_opens_the_numeric_editor(
    make_window: Callable[[], MainWindow], environment_map: tuple[MapDocument, bytes], app: QApplication,
) -> None:
    window: MainWindow = make_window()
    document: MapDocument = environment_map[0]
    document.set_field("terrain.layer_diffuse", {"slot": 0}, OUT_OF_RANGE_RGB)
    window.show_document(document)
    window.shell.tool_pane.select_page("texture")
    field: ClassicField = next(field for field in window.shell.tool_pane.pages["texture"].findChildren(ClassicField)
                               if field.name == "terrain.layer_diffuse")
    before: bytes = document.preview_bytes
    assert field.swatch.is_out_of_range() and "Outside 0..1" in field.swatch.toolTip()
    field.swatch.click()
    app.processEvents()
    assert field.swatch.dialog is None and field.editor.isVisibleTo(window)
    assert tuple(spin.value() for spin in field.editor.spins) == OUT_OF_RANGE_RGB
    field.editor.spins[0].editingFinished.emit()
    assert document.preview_bytes == before
    field.editor.spins[1].setValue(EDITED_RGB_COMPONENT)
    field.editor.spins[1].editingFinished.emit()
    assert fields.read_value(document, field.name, {"slot": 0}) == (OUT_OF_RANGE_RGB[0], EDITED_RGB_COMPONENT, OUT_OF_RANGE_RGB[-1])


def test_type_tree_categories_add_list_and_preview(
    make_window: Callable[[], MainWindow], app: QApplication, monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    window: MainWindow = make_window()
    document: MapDocument = object_map()
    window.show_document(document)
    window.template_provider = fake_provider(document)
    objects: ObjectsController = window.controllers.objects
    objects.provider = window.template_provider
    objects.catalogue_changed()
    window.shell.tool_pane.select_page("objects")
    page: ClassicPage = window.shell.tool_pane.pages["objects"]
    tree: ObjectTypeTree = page.controls["objects.placement_type"][0]
    recent: AddListCombo = page.controls["objects.add_list"][0]
    preview: ObjectPreview = page.controls["object_preview"][0]
    before: tuple[bytes, tuple[str, ...], bool] = document.preview_bytes, document.history.labels, document.dirty
    run_until(app, lambda: bool(tree._leaves))
    assert tree.model().item(0).text() == "Props"
    choice: TemplateChoice = next(choice for choice in tree._leaves if choice.name == "PROP_B")
    index: QModelIndex = tree._leaves[choice].index()
    tree.expand(index.parent())
    QTest.mouseClick(tree.viewport(), Qt.MouseButton.LeftButton, pos=tree.visualRect(index).center())
    assert objects.get("placement_type") == choice
    search: QLineEdit = page.controls["objects.type_search"][0]
    QTest.keyClicks(search, "PROP_A")
    run_until(app, lambda: {choice.name for choice in tree._leaves} == {"PROP_A"})
    assert {choice.name for choice in tree._leaves} == {"PROP_A"}
    assert objects.get("type_search") == "PROP_A" and objects.get("placement_type") == choice
    filtered_choice: TemplateChoice = next(iter(tree._leaves))
    tree.setCurrentIndex(tree._leaves[filtered_choice].index())
    assert objects.get("placement_type") == filtered_choice
    objects.set("add_list", (choice,))
    run_until(app, lambda: recent.count() == 1)
    assert recent.itemData(0) == choice
    another: TemplateChoice = next(candidate for candidate in objects.provider.choices() if candidate.name == "PROP_A")
    objects.set("placement_type", another)
    recent.setCurrentIndex(0)
    recent.activated.emit(0)
    assert objects.get("placement_type") == choice
    page.controls["objects.clear_add_list"][0].click()
    run_until(app, lambda: recent.count() == 0)
    assert objects.get("add_list") == () and recent.count() == 0
    run_until(app, lambda: preview.image.text() == "" and bool(preview.image.toolTip()))
    assert preview.notice.text()
    path: Path = tmp_path / "type.png"
    colours: tuple[str, ...] = ("red", "green", "blue", "yellow")
    for yaw, colour in zip(YAWS, colours):
        image: QImage = QImage(TEXTURE_SIZE_PX, TEXTURE_SIZE_PX, QImage.Format.Format_ARGB32)
        image.fill(QColor(colour))
        assert image.save(str(path.with_name(f"{path.stem}-{yaw}.png")))
    assert image.save(str(path))
    monkeypatch.setattr(window.thumbnail_manager, "path", lambda _name, _kind: path)
    window.thumbnail_manager.card_ready.emit(choice.name, document.kind, str(path))
    run_until(app, lambda: len(preview._images) == len(colours))
    assert preview.image.pixmap().toImage().pixelColor(0, 0) == QColor(colours[0])
    run_until(app, lambda: preview.image.pixmap().toImage().pixelColor(0, 0) == QColor(colours[1]))
    assert (document.preview_bytes, document.history.labels, document.dirty) == before


@pytest.mark.parametrize("selected_source", ("map", "index", None))
def test_type_tree_preserves_shared_source_for_duplicate_names(
    make_window: Callable[[], MainWindow], app: QApplication, selected_source: str | None,
) -> None:
    window: MainWindow = make_window()
    document: MapDocument = object_map()
    window.show_document(document)
    provider: TemplateProvider = fake_provider(document)
    # Only catalogue metadata is used here; both sources must offer the same name.
    provider.index.templates["PROP_A"] = provider.index.templates["INDEX_ONLY"]
    window.template_provider = provider
    objects: ObjectsController = window.controllers.objects
    objects.provider = provider
    objects.catalogue_changed()
    selected: TemplateChoice | None = next((choice for choice in provider.choices()
                                           if choice.name == "PROP_A" and choice.source == selected_source), None)
    objects.set("placement_type", selected)
    window.shell.tool_pane.select_page("objects")
    tree: ObjectTypeTree = window.shell.tool_pane.pages["objects"].controls["objects.placement_type"][0]
    run_until(app, lambda: bool(tree._leaves))
    duplicate_leaves: tuple[TemplateChoice, ...] = tuple(choice for choice in tree._leaves if choice.name == "PROP_A")
    assert len(duplicate_leaves) == 1
    assert duplicate_leaves[0].source == (selected_source or "map")
    if selected is not None:
        assert tree.currentIndex().data(Qt.ItemDataRole.UserRole) == selected
        assert tree.currentIndex().flags() & Qt.ItemFlag.ItemIsEnabled
        assert objects.get("placement_type") == selected
        assert objects.applicability("placement_type").enabled
    other_source: str = "index" if selected_source == "map" else "map"
    other: TemplateChoice = next(choice for choice in provider.choices()
                                 if choice.name == "PROP_A" and choice.source == other_source)
    objects.set("placement_type", other)
    run_until(app, lambda: tree.currentIndex().data(Qt.ItemDataRole.UserRole) == other)
    assert objects.get("placement_type") == other


def test_unchanged_preview_refresh_does_not_read_cache(
    make_window: Callable[[], MainWindow], app: QApplication, monkeypatch: pytest.MonkeyPatch,
) -> None:
    window: MainWindow = make_window()
    document: MapDocument = object_map()
    window.show_document(document)
    window.template_provider = fake_provider(document)
    objects: ObjectsController = window.controllers.objects
    objects.provider = window.template_provider
    objects.catalogue_changed()
    window.shell.tool_pane.select_page("objects")
    preview: ObjectPreview = window.shell.tool_pane.pages["objects"].controls["object_preview"][0]
    run_until(app, lambda: preview._signature is not None)
    window.thumbnail_manager.cache.failures()
    snapshots: list[bool] = []
    snapshot: Callable[[], dict[tuple[str, str], str]] = window.thumbnail_manager.cache.failure_snapshot

    def read_snapshot() -> dict[tuple[str, str], str]:
        snapshots.append(True)
        return snapshot()

    def reject_cache_io() -> None:
        pytest.fail("Preview refresh must not read failure records from disk")

    monkeypatch.setattr(window.thumbnail_manager.cache, "failure_snapshot", read_snapshot)
    monkeypatch.setattr(window.thumbnail_manager.cache, "failures", reject_cache_io)
    monkeypatch.setattr(window.thumbnail_manager.cache, "_read_failures", reject_cache_io)
    monkeypatch.setattr(window.thumbnail_manager.cache, "_failure_records", reject_cache_io)
    preview.refresh()
    app.processEvents()
    window.thumbnail_manager.card_failed.emit("UNRELATED_TYPE", document.kind, "Unrelated failure")
    app.processEvents()
    assert snapshots == []
    # A failed card invalidates the display even if its choice and path are unchanged.
    choice: TemplateChoice = objects.get("placement_type")
    reason = "Synthetic preview failure"
    window.thumbnail_manager.cache.fail(ThumbnailKey(choice.name, document.kind, ""), reason, defer=True)
    window.thumbnail_manager.card_failed.emit(choice.name, document.kind, reason)
    run_until(app, lambda: preview.notice.text() == reason)
    assert snapshots == [True]


def test_type_widgets_defer_rebuilds_during_swap(
    make_window: Callable[[], MainWindow], app: QApplication,
) -> None:
    window: MainWindow = make_window()
    document: MapDocument = object_map()
    window.show_document(document)
    window.template_provider = fake_provider(document)
    objects: ObjectsController = window.controllers.objects
    objects.provider = window.template_provider
    objects.catalogue_changed()
    window.shell.tool_pane.select_page("objects")
    page: ClassicPage = window.shell.tool_pane.pages["objects"]
    tree: ObjectTypeTree = page.controls["objects.placement_type"][0]
    recent: AddListCombo = page.controls["objects.add_list"][0]
    run_until(app, lambda: bool(tree._leaves))
    choice: TemplateChoice = next(iter(tree._leaves))
    objects.set("add_list", (choice,))
    run_until(app, lambda: recent.count() == 1)
    swapping = False
    insertions_during_swap: list[bool] = []

    def _on_model_rows_inserted(_parent: QModelIndex, _first: int, _last: int) -> None:
        insertions_during_swap.append(swapping)

    def _on_switcher_started(_destination: str) -> None:
        nonlocal swapping
        swapping = True
        objects.types_changed.emit()

    def _on_switcher_finished(_destination: str, _accepted: bool, _reason: str) -> None:
        nonlocal swapping
        swapping = False

    tree.model().rowsInserted.connect(_on_model_rows_inserted)
    recent.model().rowsInserted.connect(_on_model_rows_inserted)
    window.interface_switcher.started.connect(_on_switcher_started)
    window.interface_switcher.finished.connect(_on_switcher_finished)
    assert switch(window, app, "modern") == (True, "")
    assert switch(window, app, "legacy") == (True, "")
    run_until(app, lambda: bool(tree._leaves))
    assert insertions_during_swap and not any(insertions_during_swap)


def test_decal_picker_atlas(
    make_window: Callable[[], MainWindow], settings_map: tuple[MapDocument, bytes],
    app: QApplication, synthetic_textures: SyntheticTextures,
) -> None:
    window: MainWindow = make_window()
    document: MapDocument = settings_map[0]
    window.show_document(document)
    window.game_data = synthetic_textures.game
    window.shell.tool_pane.select_page("decals")
    picker: ClassicDecalPicker = window.shell.tool_pane.pages["decals"].controls["decals.picker"][0]
    before: bytes = document.preview_bytes
    run_until(app, lambda: picker._image is not None)
    assert ATLAS_NAME in picker.loader.images
    assert picker._image.pixelColor(0, 0).getRgb() == SYNTHETIC_RGBA
    assert all(worker != threading.get_ident() for worker in synthetic_textures.worker_threads)
    QTest.mouseClick(picker, Qt.MouseButton.LeftButton, pos=QPoint(round((ATLAS_CELLS - 1) * DECAL_CELL_SIZE_PX + 1), round((ATLAS_CELLS - 1) * DECAL_CELL_SIZE_PX + 1)))
    assert window.controllers.decals.get("column") == ATLAS_CELLS - 1
    assert window.controllers.decals.get("row") == ATLAS_CELLS - 1
    assert document.preview_bytes == before


def test_decal_picker_without_atlas(
    make_window: Callable[[], MainWindow], settings_map: tuple[MapDocument, bytes], app: QApplication,
) -> None:
    window: MainWindow = make_window()
    window.show_document(settings_map[0])
    window.shell.tool_pane.select_page("decals")
    picker: ClassicDecalPicker = window.shell.tool_pane.pages["decals"].controls["decals.picker"][0]
    app.processEvents()
    assert picker._image is None and "D_MASTER_DECAL was not found" in picker.toolTip()
    assert not picker.grab().isNull()


@pytest.mark.parametrize("page_id, citation, groups", PAGE_INVENTORY, ids=[row[0] for row in PAGE_INVENTORY])
def test_groups_labels_and_order_match_the_inventory(
    make_window: Callable[[], MainWindow], environment_map: tuple[MapDocument, bytes],
    page_id: str, citation: str, groups: tuple[tuple[str, tuple[str, ...]], ...],
) -> None:
    window: MainWindow = make_window()
    window.show_document(environment_map[0])
    window.shell.tool_pane.select_page(page_id)
    page: ClassicPage = window.shell.tool_pane.pages[page_id]
    assert citation in page.spec.source and "REF:" in page.spec.source
    fixed_groups: tuple[Group, ...] = tuple(group for group in page.spec.groups if not group.advanced and group.show_when is None and group.label != "TED-Edit")
    assert tuple(group.label for group in fixed_groups) == tuple(name for name, _labels in groups)
    expected_groups: list[str] = [name for name, _labels in groups]
    expected_groups.append("TED-Edit")
    expected_groups.extend(group.label for group in page.spec.groups if group.show_when is not None)
    assert list(page.groups) == expected_groups
    for group, (_name, labels) in zip(fixed_groups, groups):
        assert tuple(row.label or page._label_for(row.key) for row in group.rows)[:len(labels)] == labels
    assert tuple(page.groups) == tuple(group.label for group in page.spec.groups)
    # This inventory assertion covers the controls inside collapsed groups too.
    for spec in page.spec.groups:
        page.ensure_group_built(spec.label)
    expected_rows: list[Row] = []
    for group in page.spec.groups:
        for row in group.rows:
            bindings: tuple[str, ...] = tuple(dict.fromkeys(key for _tool, key in row.bind_by_tool)) or (row.key,)
            expected_rows.extend([row] * len(bindings))
    assert [row.spec for row in page.rows] == expected_rows
    for row in page.rows:
        expected_caption: str = row.spec.label or page._label_for(row.key)
        if page_id == "water" and row.key.split(".")[-1] in ("color_1", "color_2", "bump_high", "bump_low", "texture_2"):
            expected_caption = window.controllers.water.label_for(row.key.split(".")[-1])
        assert row.control.accessibleName() == expected_caption
        if row.label is not None:
            visible_caption: str = row.label.property("templateCaption") or expected_caption
            if page_id == "water":
                # The fixture uses Water mode; unused faces have no caption.
                runtime_captions: dict[str, str] = {"Sky Color": "", "Water Color 1": "Color", "Water Color 2": "",
                    "Water Texture 1": "High LOD", "Water Texture 2": "Low LOD", "Water Texture 3": ""}
                visible_caption = runtime_captions.get(row.spec.label, visible_caption)
                if row.key in ("water.bump_scroll_tilt", "water.water_scroll_tilt"):
                    visible_caption = "Tilt"
            assert row.label.text() == visible_caption
        if row.key in window.controllers.registry._commands and row.spec.widget_id != "zone_connect_toggle":
            assert isinstance(row.control, QPushButton)
        elif row.spec.widget_id.startswith("field:"):
            assert isinstance(row.control, ClassicField)
            field: ClassicField = row.control
            if field.editor is not None and field.editor.combo is not None:
                assert tuple(field.editor.combo.itemText(index) for index in range(field.editor.combo.count())) == tuple(
                    str(field.editor.combo.itemData(index)) for index in range(field.editor.combo.count()))
            if field.name in {"terrain.layer_lock", "terrain.layer_hard_edge", "terrain.layer_hole", "env.fog_enabled"}:
                assert isinstance(field.checkbox, QCheckBox) and field.editor is None
            elif field.name in {"terrain.layer_color", "terrain.layer_normal", "env.cloud_texture"}:
                assert isinstance(field.resource, TextureResource) and field.resource.name.isReadOnly()
            elif field.name in {"env.skydome_primary", "env.skydome_secondary", "env.weather_scenario"}:
                assert isinstance(field.choice, QComboBox) and field.editor is None
            elif field.swatch is not None:
                assert isinstance(field.swatch, SwatchButton) and field.editor is None
        elif row.spec.widget_id in ("zone_list", "zone_connections", "zone_hints"):
            assert isinstance(row.control, ZoneList)
        elif row.spec.widget_id == "track_clamp":
            assert isinstance(row.control, QCheckBox) and not row.control.isTristate()
        elif row.key == "objects.properties":
            assert isinstance(row.control, ClassicObjectProperties)
    if page_id == "objects":
        mode: QComboBox = page.controls["objects.mode"][0]
        assert tuple(mode.itemText(row) for row in range(mode.count())) == ("Select", "Place", "Spline")
    elif page_id == "environment":
        available: QLineEdit = page.controls["environment_available"][0]
        assert available.isReadOnly() and available.text() == str(len(window.controllers.environment.environment_choices()))
        weather: Group = next(group for group in page.spec.groups if group.label == "Weather Settings")
        assert tuple((row.band, row.label, row.widget_id) for row in weather.rows) == (
            ("Wind Settings", "Heading", "field:env.wind_heading"),
            ("Wind Settings", "Speed", "field:env.wind_speed"),
            ("Cloud Settings", "Size", "field:env.wind_size"),
            ("Cloud Settings", "Speed", "field:env.wind_speed2"),
            ("", "Cloud Texture", "field:env.cloud_texture"),
        )


def test_resource_and_checkbox_fields_commit_only_explicit_edits(
    make_window: Callable[[], MainWindow], environment_map: tuple[MapDocument, bytes],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    window: MainWindow = make_window()
    document: MapDocument = environment_map[0]
    window.show_document(document)
    window.shell.tool_pane.select_page("texture")
    page: ClassicPage = window.shell.tool_pane.pages["texture"]
    texture: ClassicField = next(field for field in page.findChildren(ClassicField) if field.name == "terrain.layer_color")
    lock: ClassicField = next(field for field in page.findChildren(ClassicField) if field.name == "terrain.layer_lock")
    assert texture.resource.name.isReadOnly()
    before: tuple[bytes, tuple[str, ...]] = document.preview_bytes, document.history.labels
    monkeypatch.setattr(TextureResource, "choose_name", lambda _control: None)
    texture.resource.choose.click()
    assert (document.preview_bytes, document.history.labels) == before
    assert isinstance(lock.checkbox, QCheckBox)
    lock.checkbox.click()
    assert fields.read_value(document, lock.name, {"slot": 0}) == int(lock.checkbox.isChecked())
    assert len(document.history.labels) == len(before[1]) + 1
    assert texture.resource.isEnabled()  # Lock Settings remains cosmetic (F22).
    window.shell.tool_pane.select_page("water")
    resource: TextureResource = window.shell.tool_pane.pages["water"].controls["water.bump_high"][0]
    assert resource.name.isReadOnly()
    monkeypatch.setattr(TextureResource, "choose_name", lambda _control: "CLASSIC_BUMP.TGA")
    resource.choose.click()
    assert fields.read_value(document, "terrain.water_bump_high") == "CLASSIC_BUMP.TGA"
    assert resource.name.text() == "CLASSIC_BUMP.TGA" and resource.name.isReadOnly()


def test_visiting_every_page_then_saving_writes_the_same_bytes(
    make_window: Callable[[], MainWindow], environment_map: tuple[MapDocument, bytes], app: QApplication,
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    window: MainWindow = make_window()
    document: MapDocument
    raw: bytes
    document, raw = environment_map
    window.show_document(document)
    writes: list[str] = []
    set_field: Callable[..., object] = document.set_field

    def observe_write(name: str, target: dict[str, int] | None, value: object) -> object:
        writes.append(name)
        return set_field(name, target, value)

    monkeypatch.setattr(document, "set_field", observe_write)
    before: tuple[bytes, tuple[str, ...], bool] = document.preview_bytes, document.history.labels, document.dirty
    for spec in PAGES:
        window.shell.tool_pane.select_page(spec.id)
        page: ClassicPage = window.shell.tool_pane.pages[spec.id]
        # Unchanged drafts must stay harmless in unvisited operation editors too.
        for group_spec in page.spec.groups:
            page.ensure_group_built(group_spec.label)
        for group in page.groups.values():
            if group.isCheckable():
                group.setChecked(True)
        app.processEvents()
        settings_before: dict[str, dict[str, object]] = {
            controller.id: deepcopy(controller.values()) for controller in window.controllers.all()
        }
        for spin in page.findChildren(ClassicFloatSpin):
            spin.setFocus()
            spin.clearFocus()
            spin.editingFinished.emit()
        assert window.shell.validate_pending() is None
        assert {controller.id: controller.values() for controller in window.controllers.all()} == settings_before
    assert switch(window, app, "modern") == (True, "")
    assert switch(window, app, "legacy") == (True, "")
    assert writes == []
    assert (document.preview_bytes, document.history.labels, document.dirty) == before
    output: Path = tmp_path / "visited.ted"
    assert not document.save().written
    assert document.path.read_bytes() == raw
    assert document.save_copy(output).written
    assert output.read_bytes() == raw


def test_ai_centre_and_connections_are_formatted(
    make_window: Callable[[], MainWindow], zone_geometry_map: tuple[MapDocument, bytes], app: QApplication,
) -> None:
    window: MainWindow = make_window()
    document: MapDocument = zone_geometry_map[0]
    window.show_document(document)
    window.shell.tool_pane.select_page("zones")
    page: ClassicPage = window.shell.tool_pane.pages["zones"]
    zones: QListWidget = page.controls["zones.record"][0]
    centre: QLineEdit = page.controls["zones.centre"][0]
    connections: QListWidget = page.controls["zones.connections"][0]
    assert [zones.item(row).text(0) for row in range(zones.count())] == ["Alpha", "Beta"]
    assert centre.text() == "1, -2, 4" and centre.isReadOnly()
    assert [(connections.item(row).text(0), connections.item(row).text(1)) for row in range(connections.count())] == [("Water", "Beta")]
    before: bytes = document.preview_bytes
    zones.setCurrentRow(1)
    app.processEvents()
    assert window.controllers.zones.record == 1
    assert centre.text() == "10, 10, 0"
    assert (connections.item(0).text(0), connections.item(0).text(1)) == ("Steep, Water", "Alpha")
    assert document.preview_bytes == before


def test_track_clamp_checkbox_partial_never_writes(
    make_window: Callable[[], MainWindow], feature_map: tuple[MapDocument, bytes], app: QApplication,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    window: MainWindow = make_window()
    document: MapDocument = feature_map[0]
    window.show_document(document)
    window.shell.tool_pane.select_page("tracks")
    page: ClassicPage = window.shell.tool_pane.pages["tracks"]
    writes: list[tuple[str, object]] = []
    original_set: Callable[..., bool] = window.controllers.tracks.set

    def observe_set(name: str, value: object, *, force: bool = False) -> bool:
        writes.append((name, value))
        return original_set(name, value, force=force)

    monkeypatch.setattr(window.controllers.tracks, "set", observe_set)
    before: tuple[bytes, tuple[str, ...], bool] = document.preview_bytes, document.history.labels, document.dirty
    for key in ("tracks.clamp_u", "tracks.clamp_v"):
        checkbox: ClampCheckBox = page.controls[key][0]
        assert isinstance(checkbox, QCheckBox)
        binding: _Binding = next(binding for binding in window.shell.binder._bindings if binding.widget is checkbox)
        original_setting: Setting = binding.setting
        for state in (ValueState.UNSET, ValueState.MIXED):
            binding.setting = replace(original_setting, value_state=lambda _controller, displayed=state: displayed)
            window.shell.binder.refresh()
            assert checkbox.checkState() is Qt.CheckState.Unchecked
            assert checkbox.binding_value() is None
            checkbox.setFocus()
            checkbox.clearFocus()
            app.processEvents()
            assert window.shell.validate_pending() is None
            assert switch(window, app, "modern") == (True, "")
            assert switch(window, app, "legacy") == (True, "")
            assert checkbox.checkState() is Qt.CheckState.Unchecked
            assert checkbox.binding_value() is None
            assert writes == []
        binding.setting = original_setting
        checkbox.set_binding_value(None)
        assert checkbox.binding_value() is None
        checkbox.click()
        assert checkbox.checkState() is Qt.CheckState.Checked
        assert writes.pop() == (key.split(".")[1], 1)
        checkbox.click()
        assert writes.pop() == (key.split(".")[1], 0)
    assert switch(window, app, "modern") == (True, "")
    assert switch(window, app, "legacy") == (True, "")
    assert writes == []
    # Feature properties remain drafts until Apply properties, as before M4.
    assert (document.preview_bytes, document.history.labels, document.dirty) == before


def test_brush_style_passability_entry_selects_paint_passability(
    make_window: Callable[[], MainWindow], settings_map: tuple[MapDocument, bytes],
) -> None:
    window: MainWindow = make_window()
    window.show_document(settings_map[0])
    window.shell.tool_pane.select_page("texture")
    style: QComboBox = window.shell.tool_pane.pages["texture"].controls["texture.shape"][0]
    before: bytes = window.document.preview_bytes
    style.activated.emit(style.findText("Passability"))
    assert window.controllers.tool() == "Paint passability"
    assert style.currentText() == "Passability"
    assert window.document.preview_bytes == before


def test_embedded_object_fields_keep_the_original_order_and_unchanged_values(
    make_window: Callable[[], MainWindow], app: QApplication,
) -> None:
    window: MainWindow = make_window()
    document: MapDocument = object_map()
    window.show_document(document)
    window.template_provider = fake_provider(document)
    window.controllers.objects.provider = window.template_provider
    window.controllers.objects.catalogue_changed()
    window.shell.tool_pane.select_page("objects")
    window.session.set_selection((document.objects[0].objectid,))
    app.processEvents()
    editor: ClassicObjectProperties = window.shell.tool_pane.pages["objects"].controls["objects.properties"][0]
    from tededit.ui.classic.pages import OBJECT_PROPERTY_IDS
    assert {name: control.property("originalControlId") for name, control in editor.template_controls.items()} == OBJECT_PROPERTY_IDS
    before: tuple[bytes, tuple[str, ...], bool] = document.preview_bytes, document.history.labels, document.dirty
    for spin in editor.findChildren(ClassicFloatSpin):
        assert spin.text() == spin.textFromValue(spin.value()) or not spin.text()
        spin.setFocus()
        spin.clearFocus()
        spin.editingFinished.emit()
    assert window.shell.validate_pending() is None
    assert switch(window, app, "modern") == (True, "")
    assert switch(window, app, "legacy") == (True, "")
    assert (document.preview_bytes, document.history.labels, document.dirty) == before


def test_height_operation_selector_lists_every_operation(
    make_window: Callable[[], MainWindow], settings_map: tuple[MapDocument, bytes],
) -> None:
    window: MainWindow = make_window()
    window.show_document(settings_map[0])
    window.shell.tool_pane.select_page("height")
    operation: QComboBox = window.shell.tool_pane.pages["height"].controls["height.operation"][0]
    assert tuple(operation.itemText(row) for row in range(operation.count())) == (
        *STYLES,
        *(f"TED-Edit: {tool}" for tool in HEIGHT_TOOLS), *SHAPE_TOOLS, "Passability")
    assert tuple(operation.itemData(row) for row in range(operation.count())) == (*STYLES, *HEIGHT_TOOLS, *SHAPE_TOOLS, "Paint passability")


def test_operation_projection_follows_the_session_tool(
    make_window: Callable[[], MainWindow], settings_map: tuple[MapDocument, bytes], app: QApplication,
) -> None:
    window: MainWindow = make_window()
    window.show_document(settings_map[0])
    window.shell.tool_pane.select_page("height")
    operation: QComboBox = window.shell.tool_pane.pages["height"].controls["height.operation"][0]
    before: tuple[bytes, tuple[str, ...], bool] = window.document.preview_bytes, window.document.history.labels, window.document.dirty
    for tool in (*HEIGHT_TOOLS, *SHAPE_TOOLS, "Paint passability"):
        snapshots: dict[str, dict[str, object]] = {controller.id: deepcopy(controller.values()) for controller in window.controllers.all()}
        previous: str = window.controllers.height.get("operation")
        operation.activated.emit(operation.findData(tool))
        app.processEvents()
        assert window.controllers.tool() == tool and operation.currentData() == tool
        expected: str = previous if tool == "Paint passability" else tool
        assert window.controllers.height.get("operation") == expected
        snapshots["height"]["operation"] = expected
        snapshots["session"]["tool"] = tool
        assert {controller.id: controller.values() for controller in window.controllers.all()} == snapshots
        assert (window.document.preview_bytes, window.document.history.labels, window.document.dirty) == before
    for tool in reversed((*HEIGHT_TOOLS, *SHAPE_TOOLS, "Paint passability")):
        window.controllers.session_controller.set("tool", tool)
        assert operation.currentData() == tool


def test_height_page_passability_edits_passability_shape_and_radius_only(
    make_window: Callable[[], MainWindow], settings_map: tuple[MapDocument, bytes],
) -> None:
    window: MainWindow = make_window()
    window.show_document(settings_map[0])
    window.shell.tool_pane.select_page("height")
    window.controllers.session_controller.set("tool", "Paint passability")
    page: ClassicPage = window.shell.tool_pane.pages["height"]
    snapshots: dict[str, dict[str, object]] = {controller.id: deepcopy(controller.values()) for controller in window.controllers.all()}
    before: bytes = window.document.preview_bytes
    assert page.controls["height.shape"][0].isHidden() and page.controls["height.radius"][0].isHidden()
    for key in ("height.strength", "height.falloff", "height.target", "height.seed"):
        assert page.controls[key][0].isHidden()
    shape: QComboBox = page.controls["passability.shape"][0]
    radius: ClassicFloatSpin = page.controls["passability.radius"][0]
    assert shape.isVisibleTo(window) and radius.isVisibleTo(window)
    shape.setCurrentIndex(shape.findData("square"))
    radius.setValue(PASSABILITY_RADIUS_WORLD_UNITS)
    radius.editingFinished.emit()
    snapshots["passability"].update(shape="square", radius=PASSABILITY_RADIUS_WORLD_UNITS)
    assert {controller.id: controller.values() for controller in window.controllers.all()} == snapshots
    assert window.document.preview_bytes == before


def test_texture_brush_style_in_passability_writes_passability_shape(
    make_window: Callable[[], MainWindow], settings_map: tuple[MapDocument, bytes],
) -> None:
    window: MainWindow = make_window()
    window.show_document(settings_map[0])
    window.shell.tool_pane.select_page("texture")
    window.controllers.session_controller.set("tool", "Paint passability")
    page: ClassicPage = window.shell.tool_pane.pages["texture"]
    style: QComboBox = page.controls["passability.shape"][0]
    texture_before: dict[str, object] = deepcopy(window.controllers.texture.values())
    before: bytes = window.document.preview_bytes
    for shape in ("square", "circle"):
        style.activated.emit(style.findData(shape))
        assert window.controllers.passability.get("shape") == shape
        assert window.controllers.tool() == "Paint passability"
        assert window.controllers.texture.values() == texture_before
        assert style.currentText() == "Passability"
    assert window.document.preview_bytes == before


def test_coordinate_drafts_display_without_float_noise_or_unchanged_writes(
    make_window: Callable[[], MainWindow], feature_map: tuple[MapDocument, bytes], app: QApplication,
) -> None:
    window: MainWindow = make_window()
    document: MapDocument = feature_map[0]
    window.show_document(document)
    before: tuple[bytes, tuple[str, ...], bool] = document.preview_bytes, document.history.labels, document.dirty
    for page_id, key in (("decals", "decals.position"), ("tracks", "tracks.point_position")):
        window.shell.tool_pane.select_page(page_id)
        page: ClassicPage = window.shell.tool_pane.pages[page_id]
        controller: ToolController = window.controllers.by_id(key.split(".")[0])
        name: str = key.split(".")[1]
        stored: str = str((PRECISE_VALUE, PRECISE_VALUE, PRECISE_VALUE))
        controller.set(name, stored)
        position: QLineEdit = page.controls[key][0]
        assert position.text() == "0.05, 0.05, 0.05"
        position.setFocus()
        position.clearFocus()
        assert controller.get(name) == stored
        position.setFocus()
        position.selectAll()
        QTest.keyClicks(position, "1, 2, 3")
        assert controller.get(name) == "1, 2, 3"
        position.clearFocus()
        app.processEvents()
        assert position.text() == "1.00, 2.00, 3.00"
        assert window.shell.validate_pending() is None
    assert (document.preview_bytes, document.history.labels, document.dirty) == before


@pytest.mark.parametrize("field_name", ("env.skydome_primary", "env.skydome_secondary", "env.weather_scenario"))
def test_environment_name_combos_preserve_values_until_edited(
    make_window: Callable[[], MainWindow], environment_map: tuple[MapDocument, bytes], app: QApplication,
    field_name: str,
) -> None:
    window: MainWindow = make_window()
    document: MapDocument = environment_map[0]
    window.show_document(document)
    window.shell.tool_pane.select_page("environment")
    page: ClassicPage = window.shell.tool_pane.pages["environment"]
    field: ClassicField = next(field for field in page.findChildren(ClassicField) if field.name == field_name)
    choice: QComboBox = field.choice
    before: tuple[bytes, tuple[str, ...], bool] = document.preview_bytes, document.history.labels, document.dirty
    choice.lineEdit().setFocus()
    choice.lineEdit().clearFocus()
    choice.lineEdit().editingFinished.emit()
    assert window.shell.validate_pending() is None
    assert (document.preview_bytes, document.history.labels, document.dirty) == before
    choice.lineEdit().setFocus()
    choice.lineEdit().selectAll()
    QTest.keyClicks(choice.lineEdit(), "CLASSIC_TEST")
    assert window.shell.validate_pending() is None
    QTest.keyClick(choice.lineEdit(), Qt.Key.Key_Return)
    app.processEvents()
    assert fields.read_value(document, field_name, {"env": 0}) == "CLASSIC_TEST"
    assert len(document.history.labels) == len(before[1]) + 1
    choice.setCurrentIndex(0)
    choice.activated.emit(0)
    assert fields.read_value(document, field_name, {"env": 0}) is None


@pytest.mark.parametrize("page_id", [entry[0] for entry in PAGE_INVENTORY])
def test_rendered_group_widgets_follow_inventory(
    make_window: Callable[[], MainWindow], environment_map: tuple[MapDocument, bytes],
    app: QApplication, page_id: str,
) -> None:
    window: MainWindow = make_window()
    window.show_document(environment_map[0])
    pane: ToolPane = window.shell.tool_pane
    pane.select_page(page_id)
    page: ClassicPage = pane.pages[page_id]
    for tool in page.spec.tools:
        window.controllers.session_controller.set("tool", tool)
        app.processEvents()
        for row in page.rows:
            group: Group = next(group for group in page.spec.groups if any(declared is row.spec for declared in group.rows))
            shown: bool = group.show_when is None or tool in group.show_when
            shown = shown and (row.spec.show_when is None or tool in row.spec.show_when)
            if row.spec.bind_by_tool:
                shown = shown and (tool, row.key) in row.spec.bind_by_tool
            if row.setting is not None:
                shown = shown and not row.setting.applies(row.controller).hidden
            assert row.control.isVisibleTo(page) == shown, (page_id, tool, row.key)
            assert row.control.parentWidget() is page.widget()


@pytest.mark.parametrize("park_legacy", [False, True], ids=["hidden-objects-page", "parked-legacy"])
def test_hidden_classic_object_editor_defers_edits_and_deleted_selection(
    make_window: Callable[[], MainWindow], app: QApplication, monkeypatch: pytest.MonkeyPatch,
    park_legacy: bool,
) -> None:
    from tededit import space_props
    from test_ui_modern_objects import count_calls

    window: MainWindow = make_window()
    document: MapDocument = object_map()
    window.show_document(document)
    pane: ToolPane = window.shell.tool_pane
    pane.select_page("objects")
    controller: ObjectsController = window.controllers.objects
    selected_id: int = document.objects[0].objectid
    controller.select([selected_id])
    app.processEvents()
    editor: ClassicObjectProperties = pane.pages["objects"].controls["objects.properties"][0]
    assert editor.isVisible() and editor._displayed_target.objectids == (selected_id,)
    if park_legacy:
        assert switch(window, app, "modern") == (True, "")
    else:
        pane.select_page("height")
    app.processEvents()
    assert not editor.isVisible()
    calls: list[str] = []
    with monkeypatch.context() as probe:
        for name in ("_inputs", "configure"):
            count_calls(probe, editor, name, calls)
        count_calls(probe, space_props, "layer_depth", calls)
        count_calls(probe, editor.layer_adjust, "setText", calls)
        assert controller.set_field("health", 1)
        assert controller.delete([selected_id])
        # The stale displayed id has now disappeared from the document.
        editor.refresh()
        app.processEvents()
        assert calls == []
    if park_legacy:
        assert switch(window, app, "legacy") == (True, "")
    pane.select_page("objects")
    app.processEvents()
    assert editor.isVisible() and not editor._stale
    assert editor._displayed_target.objectids == ()
    assert editor.layer_adjust.text() == ""


@pytest.mark.parametrize("tool, family", [("Paint texture", "texture"), ("Paint passability", "passability")])
def test_visible_brush_glyph_keeps_its_pattern_with_controller_changes(
    make_window: Callable[[], MainWindow], settings_map: tuple[MapDocument, bytes],
    app: QApplication, monkeypatch: pytest.MonkeyPatch, tool: str, family: str,
) -> None:
    from test_ui_modern_objects import count_calls

    window: MainWindow = make_window()
    window.show_document(settings_map[0])
    pane: ToolPane = window.shell.tool_pane
    pane.select_page("texture")
    window.controllers.session_controller.set("tool", tool)
    controller: ToolController = window.controllers.by_id(family)
    controller.set("shape", "circle")
    app.processEvents()
    glyphs: list[QWidget] = [glyph for glyph in pane.pages["texture"].brush_glyphs if glyph.isVisible()]
    assert len(glyphs) == 1
    glyph: QWidget = glyphs[0]
    before: QImage = glyph.grab().toImage()
    calls: list[str] = []
    count_calls(monkeypatch, glyph, "update", calls)
    controller.set("shape", "square")
    assert calls
    app.processEvents()
    assert glyph.grab().toImage() == before
