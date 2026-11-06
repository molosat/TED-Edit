"""Classic page-table coverage; UI exposure is exercised by pane/reach tests.

Schema additions must choose a page row or an explicit existing Legacy home.
"""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
import threading
from types import SimpleNamespace

import numpy as np
import pytest
from PySide6.QtCore import QModelIndex, QPoint, Qt
from PySide6.QtGui import QColor, QImage
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QLineEdit

from tededit.controllers import CONTROLLER_CLASSES
from tededit.controllers.base import ToolController
from tededit.controllers.objects import ObjectsController
from tededit import fields
from tededit.document import MapDocument
from tededit.templates import TemplateChoice, TemplateProvider
from tededit.thumbnails.cache import YAWS
from tededit.thumbnails.identity import ThumbnailKey
from tededit.controllers.features import ATLAS_CELLS
from tededit.ui.asset_browser import _TextureSources
from tededit.ui.bindings import pending_value
from tededit.ui.classic.decal_picker import ATLAS_NAME, ClassicDecalPicker
from tededit.ui.classic.field_row import ClassicField
from tededit.ui.classic.float_spin import DISPLAY_DECIMAL_PLACES, ClassicFloatSpin
from tededit.ui.classic.object_tree import AddListCombo, ObjectPreview, ObjectTypeTree
from tededit.ui.classic.pages import PAGES, PAGE_BY_ID, Page, Row
from tededit.ui.classic.pane import ClassicPage
from tededit.ui.classic.slot_grid import COLUMN_COUNT, NO_GAME_REASON, SlotGrid
from tededit.ui.classic.swatch_button import RGB, SwatchButton
from tededit.ui.colour_dialog import LiveColourDialog
from tededit.ui.main_window import MainWindow
from tededit.tga import write_tga
from editing_helpers import fake_provider, object_map
from test_ui_interface_switch import switch
from test_ui_shells import app, fake_3d, make_window, settings_map, run_until  # noqa: F401
from test_environments import environment_map  # noqa: F401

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


@dataclass
class SyntheticTextures:
    game: SimpleNamespace
    worker_threads: list[int]


@pytest.fixture
def synthetic_textures(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> SyntheticTextures:
    pixels: np.ndarray = np.empty((TEXTURE_SIZE_PX, TEXTURE_SIZE_PX, len(SYNTHETIC_RGBA)), dtype=np.uint8)
    pixels[:] = SYNTHETIC_RGBA
    path: Path = tmp_path / "synthetic.tga"
    write_tga(path, pixels)
    raw: bytes = path.read_bytes()
    worker_threads: list[int] = []

    def read_texture(_sources: _TextureSources, _name: str) -> tuple[str, bytes]:
        worker_threads.append(threading.get_ident())
        return "synthetic.tga", raw

    monkeypatch.setattr(_TextureSources, "read", read_texture)
    return SyntheticTextures(SimpleNamespace(_layers=(), _archives={}, root=tmp_path), worker_threads)


# These commands already have a reachable menu/panel home, so the page need not repeat them.
ELSEWHERE: dict[str, str] = {
    "brush.smaller": "menu: View > Panels > Additional commands",
    "brush.larger": "menu: View > Panels > Additional commands",
    "passability.reset": "menu: Edit > Reset Passability",
    "water.convert": "menu: Edit > Convert Water",
    "objects.rotate_left": "menu: View > Panels > Additional commands",
    "objects.rotate_right": "menu: View > Panels > Additional commands",
    "objects.delete": "menu: Edit > Delete objects",
    "objects.cut": "menu: Edit > Cut",
    "objects.copy": "menu: Edit > Copy",
    "objects.paste": "menu: Edit > Paste",
    "objects.duplicate": "menu: Edit > Duplicate",
    "objects.rotate": "menu: Edit > Rotate heading",
    "objects.select_by_owner": "menu: Edit > Select by > Owner",
    "objects.select_by_category": "menu: Edit > Select by > Category",
    "objects.select_by_type": "menu: Edit > Select by > Type",
    "objects.select_in_zone": "menu: Edit > Select by > AI zone",
    "objects.group": "menu: Edit > Group",
    "objects.ungroup": "menu: Edit > Ungroup",
    "objects.replace_type": "menu: Edit > Replace type",
}
EXPECTED_PAGE_IDS: tuple[str, ...] = (
    "texture", "height", "water", "environment", "objects", "zones", "decals", "tracks", "cinematics",
)


def test_classic_pages_cover_every_setting() -> None:
    controllers: dict[str, type[ToolController]] = {controller.id: controller for controller in CONTROLLER_CLASSES}
    rows: tuple[Row, ...] = tuple(row for page in PAGES for group in page.groups for row in group.rows)
    covered: set[str] = {row.key for row in rows if row.key}
    covered.update(key for row in rows for _tool, key in row.bind_by_tool)
    owned_controller_ids: set[str] = {controller_id for page in PAGES for controller_id in page.controllers}
    owned_keys: set[str] = {
        f"{controller_id}.{setting.name}"
        for controller_id in owned_controller_ids for setting in controllers[controller_id].SETTINGS
    }
    owned_keys.update(
        command.id for controller_id in owned_controller_ids for command in controllers[controller_id].COMMANDS
    )
    assert not owned_keys - covered - ELSEWHERE.keys(), "Choose a Classic row or document its existing Legacy home"
    assert not ELSEWHERE.keys() - owned_keys, "Remove stale coverage exceptions when a schema entry is removed"
    assert all(home.startswith(("menu:", "hidden panel:", "no Legacy surface before either"))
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
    assert not {"Ramp", "Plateau", "Protect", "Path"} & height_radius.show_when
    assert all(not page.land_only for page in PAGES if page.id in {"environment", "objects", "cinematics"})
    assert all(page.land_only for page in PAGES if page.id not in {"environment", "objects", "cinematics"})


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
        for control in window.shell.tool_pane.pages[page_id].findChildren(ClassicFloatSpin):
            assert control.display_decimals >= DISPLAY_DECIMAL_PLACES and control.suffix() == ""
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
    assert grid.model().rowCount() == len(window.controllers.texture.choices("slot"))
    cells: list[QPoint] = [grid.visualRect(grid.model().index(row, 0)).topLeft() for row in range(COLUMN_COUNT + 1)]
    assert len({point.y() for point in cells[:COLUMN_COUNT]}) == 1
    assert cells[COLUMN_COUNT].y() > cells[0].y()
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
    assert grid.model().rowCount() == 0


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
    run_until(app, lambda: preview.image.text() == "No preview")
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
        pytest.fail("Preview refresh must not read or flush the cache")

    monkeypatch.setattr(window.thumbnail_manager.cache, "failure_snapshot", read_snapshot)
    monkeypatch.setattr(window.thumbnail_manager.cache, "failures", reject_cache_io)
    monkeypatch.setattr(window.thumbnail_manager.cache, "_read_failures", reject_cache_io)
    monkeypatch.setattr(window.thumbnail_manager.cache, "flush", reject_cache_io)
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
    QTest.mouseClick(picker, Qt.MouseButton.LeftButton, pos=QPoint(picker.width() - 1, picker.height() - 1))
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
