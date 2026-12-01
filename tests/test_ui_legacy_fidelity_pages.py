"""Legacy page rectangles, inline rows, asynchronous images and wheel behavior.
Production pages use the generated rectangle table.
"""

from collections.abc import Callable
import json
from pathlib import Path
import threading

import pytest
from PySide6.QtCore import QModelIndex, QPoint, QPointF, QRect, QSize, Qt, QCoreApplication, QEvent, QRunnable, QThreadPool
from PySide6.QtGui import QColor, QFont, QImage, QPalette, QStandardItem, QWheelEvent
from PySide6.QtWidgets import QAbstractItemView, QApplication, QWidget, QSpinBox, QLabel

from tededit import fields
from tededit.cinematic import CinematicDocument, codec
from tededit.document import MapDocument
from tededit.controllers.terrain import HeightController, TextureController, WaterController
from tededit.ui.classic.height_preview import HeightPreview, HeightPreviewJob
from tededit.ui.classic.pages import PAGES, OBJECT_PROPERTY_IDS
from tededit.ui.classic.pane import CINEMATIC_UNSUPPORTED_REASON, ClassicPage, PageRow, ToolPane
from tededit.ui.classic.cinematic import CinematicTracks
from tededit.ui.classic.page_editors import BRUSH_GLYPH_INSET_PX, BrushGlyph, ClassicObjectProperties
from tededit.ui.classic.float_spin import ClassicFloatSpin, SPIN_FONT_SIZE_PT
from tededit.ui.classic.object_tree import ObjectTypeTree
from tededit.templates import TemplateChoice, TemplateProvider, XmlCatalogue
from editing_helpers import fake_provider, object_map
from test_ui_interface_switch import switch
from test_environments import environment_map  # noqa: F401
from test_features import feature_map  # noqa: F401
from xml.etree.ElementTree import Element
from tededit.ui.classic.slot_grid import CELL_HEIGHT_PX, CELL_SIZE_PX, CELL_INSET_PX, SLOT_COLUMN_COUNT, SLOT_COUNT, SlotGrid
from tededit.ui.classic.template_layout import UNAVAILABLE_REASON, convert_rectangle
from tededit.ui.classic.template_rectangles import ControlTemplate, DIALOGS
from tededit.ui.classic.swatch_button import SwatchButton
from tededit.ui.classic.template_tracks import TAB_DIALOG_IDS
from tededit.ui.main_window import MainWindow
from test_ui_shells import app, fake_3d, make_window, settings_map, run_until  # noqa: F401
from test_ui_classic_pages import synthetic_textures, SyntheticTextures, SYNTHETIC_RGBA  # noqa: F401
from test_ui_classic_cinematic import cinematic_window  # noqa: F401

GEOMETRY_TOLERANCE_PX = 2
THUMBNAIL_WIDTH_PX = 27
THUMBNAIL_HEIGHT_PX = 25
CELL_ROW_PITCH_PX = 44.5 / 1.5
COMBO_CLOSED_HEIGHT_PX = 18
NUMERIC_FIELD_HEIGHT_PX = 23
VERTICAL_PX_PER_DU = 19 / 12
WHEEL_STEP = 120
WATER_SKY_COLOUR_ID = 1160
WATER_TEXTURE_COLOUR_IDS = frozenset((1160, 1158, 1078, 1159, 1033, 1034))


@pytest.mark.parametrize("page_id, keys", [
    ("environment", ("field:env.sun_intensity", "field:env.sun_z", "field:env.sun_tilt")),
    ("objects", ("objects.scatter_radius", "objects.scatter_rate", "objects.spacing")),
])
def test_original_three_across_grids(
    make_window: Callable[[], MainWindow], settings_map: tuple[MapDocument, bytes],
    page_id: str, keys: tuple[str, str, str],
) -> None:
    window: MainWindow = make_window()
    window.show_document(settings_map[0])
    window.shell.tool_pane.select_page(page_id)
    page: ClassicPage = window.shell.tool_pane.pages[page_id]
    controls: list[QWidget] = [next(row.control for row in page.rows if identity in (row.key, row.spec.widget_id)) for identity in keys]
    assert len({control.y() for control in controls}) == 1
    assert controls[0].geometry().right() < controls[1].x()
    assert controls[1].geometry().right() < controls[2].x()


def test_extra_rows_follow_original_group_controls(
    make_window: Callable[[], MainWindow], settings_map: tuple[MapDocument, bytes],
) -> None:
    window: MainWindow = make_window()
    window.show_document(settings_map[0])
    window.shell.tool_pane.select_page("height")
    page: ClassicPage = window.shell.tool_pane.pages["height"]
    originals: list[PageRow] = [row for row in page.rows if row.spec.control_id is not None and page.template_layout.row_groups[row.control] == "Height Brush Settings"]
    extra: PageRow = next(row for row in page.rows if row.key == "height.build_up")
    assert extra.control.y() > max(row.control.geometry().bottom() for row in originals)
    assert extra.label.geometry().right() < extra.control.x()
    assert page.groups["TED-Edit"].y() > page.groups["Height Map"].geometry().bottom()
    assert "Advanced" not in page.groups
    command: PageRow = next(row for row in page.rows if row.key == "height.round")
    assert command.label.geometry().right() < command.control.x()
    assert command.control.text() == "Run"


@pytest.mark.parametrize("synthetic_textures", [SYNTHETIC_RGBA, (*SYNTHETIC_RGBA[:3], 0)], indirect=True)
def test_slots_load_when_game_data_arrives_and_paint_only_images(
    make_window: Callable[[], MainWindow], settings_map: tuple[MapDocument, bytes],
    app: QApplication, synthetic_textures: SyntheticTextures,
) -> None:
    window: MainWindow = make_window()
    window.show_document(settings_map[0])
    window.shell.tool_pane.select_page("texture")
    grid: SlotGrid = window.shell.tool_pane.pages["texture"].controls["texture.slot"][0]
    app.processEvents()
    assert not grid.loader.images
    window.game_data = synthetic_textures.game
    window.controllers.objects.types_changed.emit()
    run_until(app, lambda: bool(grid.loader.images))
    assert all(worker != threading.get_ident() for worker in synthetic_textures.worker_threads)
    column_count: int = grid.viewport().width() // CELL_SIZE_PX
    assert grid.gridSize().width() == CELL_SIZE_PX
    cells: list[QRect] = [grid.visualRect(grid.model().index(index, 0)) for index in range(column_count + 1)]
    assert len({cell.y() for cell in cells[:column_count]}) == 1
    assert cells[column_count].y() > cells[0].y()
    image: QImage = grid.viewport().grab().toImage().scaled(grid.viewport().size())
    cell: QRect = cells[0].adjusted(CELL_INSET_PX, CELL_INSET_PX, -CELL_INSET_PX, -CELL_INSET_PX)
    assert image.pixelColor(cell.center()).getRgb() == SYNTHETIC_RGBA
    assert image.pixelColor(cell.center().x(), cell.bottom() - CELL_INSET_PX) == QColor("#7fff7f")
    grid.loader.images.clear()
    image = grid.viewport().grab().toImage().scaled(grid.viewport().size())
    assert image.pixelColor(cell.center()) == QColor("black")


def test_height_preview_is_cached_and_pane_ignores_wheel(
    make_window: Callable[[], MainWindow], settings_map: tuple[MapDocument, bytes], app: QApplication,
) -> None:
    window: MainWindow = make_window()
    window.show_document(settings_map[0])
    pane: ToolPane = window.shell.tool_pane
    pane.select_page("height")
    page: ClassicPage = pane.pages["height"]
    preview: HeightPreview = page.controls["height_preview"][0]
    run_until(app, lambda: not preview.image.isNull())
    image_key: int = preview.image.cacheKey()
    pane.select_page("texture")
    pane.select_page("height")
    app.processEvents()
    assert preview.image.cacheKey() == image_key
    page.verticalScrollBar().setValue(page.verticalScrollBar().maximum())
    before: int = page.verticalScrollBar().value()
    event: QWheelEvent = QWheelEvent(QPointF(), QPointF(), QPoint(), QPoint(0, WHEEL_STEP), Qt.MouseButton.NoButton,
        Qt.KeyboardModifier.NoModifier, Qt.ScrollPhase.NoScrollPhase, False)
    QApplication.sendEvent(page.viewport(), event)
    assert page.verticalScrollBar().value() == before


def test_cinematic_live_cells_keep_edits_and_restore_to_the_panel(
    cinematic_window: MainWindow, app: QApplication,
) -> None:
    window: MainWindow = cinematic_window
    page: ClassicPage = window.shell.tool_pane.pages["cinematics"]
    host: CinematicTracks = page.controls["cinematics.slot"][0]
    from tededit.ui.cinematics import CinematicsEditor
    editor: CinematicsEditor = window.cinematics_dock.editor
    document: CinematicDocument = window.session.cinematic_document
    field: QSpinBox = host.template_page.controls[1233]
    assert field is editor.table.cellWidget(0, editor.columns.index(("frame", None)))
    assert field.parentWidget() is host.template_page
    original_font: QFont = next(home.font for home in host.template_page.homes if home.widget is field)
    assert field.font().pointSize() == SPIN_FONT_SIZE_PT
    field.lineEdit().setText("43")
    field.lineEdit().setModified(True)
    assert window.shell.validate_pending() is None
    window.shell.commit_pending()
    assert document.key(0, 0).frame == 43
    document.add_key(0, 61)
    app.processEvents()
    editor.table.selectRow(1)
    app.processEvents()
    field = host.template_page.controls[1233]
    assert field.value() == 61
    field.setValue(67)
    field.editingFinished.emit()
    assert document.key(0, 1).frame == 67
    window.cinematics_dock.show()
    app.processEvents()
    assert field.parentWidget() is editor.table.viewport()
    assert field.font() == original_font
    assert editor.table.cellWidget(1, editor.columns.index(("frame", None))) is field
    window.cinematics_dock.hide()
    app.processEvents()
    assert field.parentWidget() is host.template_page
    original_font: QFont = next(home.font for home in host.template_page.homes if home.widget is field)
    assert field.font().pointSize() == SPIN_FONT_SIZE_PT


def test_height_worker_can_finish_after_preview_destruction(
    make_window: Callable[[], MainWindow], settings_map: tuple[MapDocument, bytes],
    app: QApplication, monkeypatch: pytest.MonkeyPatch,
) -> None:
    window: MainWindow = make_window()
    jobs: list[HeightPreviewJob] = []
    original_start: Callable[[QThreadPool, QRunnable, int], None] = QThreadPool.start

    def _on_pool_job_started(pool: QThreadPool, job: QRunnable, priority: int = 0) -> None:
        if isinstance(job, HeightPreviewJob):
            jobs.append(job)
        else:
            original_start(pool, job, priority)

    monkeypatch.setattr(QThreadPool, "start", _on_pool_job_started)
    # Mounting the document can process the queued preview before the page is selected explicitly.
    window.show_document(settings_map[0])
    window.shell.tool_pane.select_page("height")
    run_until(app, lambda: bool(jobs))
    preview: HeightPreview = window.shell.tool_pane.pages["height"].controls["height_preview"][0]
    assert len(jobs) == 1
    preview.release()
    preview.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    jobs[0].run()


def test_height_operation_extras_follow_water_and_height_map(
    make_window: Callable[[], MainWindow], settings_map: tuple[MapDocument, bytes], app: QApplication,
) -> None:
    window: MainWindow = make_window()
    window.show_document(settings_map[0])
    window.shell.tool_pane.select_page("height")
    window.controllers.session_controller.set("tool", "Ramp")
    app.processEvents()
    page: ClassicPage = window.shell.tool_pane.pages["height"]
    assert page.groups["TED-Edit"].y() > page.groups["Height Map"].geometry().bottom()
    assert page.groups["Water Settings"].geometry().bottom() < page.groups["Height Map"].y()


def test_slot_alpha_is_material_data_not_transparency(
    make_window: Callable[[], MainWindow], settings_map: tuple[MapDocument, bytes], app: QApplication,
) -> None:
    window: MainWindow = make_window()
    window.show_document(settings_map[0])
    window.shell.tool_pane.select_page("texture")
    grid: SlotGrid = window.shell.tool_pane.pages["texture"].controls["texture.slot"][0]
    app.processEvents()
    transparent_rgb: QColor = QColor(30, 90, 150, 0)
    image: QImage = QImage(CELL_SIZE_PX, CELL_SIZE_PX, QImage.Format.Format_ARGB32)
    image.fill(transparent_rgb)
    grid.loader.images[grid.texture_name(0)] = image
    cell: QRect = grid.visualRect(grid.model().index(0, 0))
    grid.clearSelection()
    rendered: QImage = grid.viewport().grab().toImage().scaled(grid.viewport().size())
    assert rendered.pixelColor(cell.center()).getRgb() == SYNTHETIC_RGBA
    assert cell.width() == CELL_SIZE_PX
    assert rendered.pixelColor(cell.right(), cell.center().y()) == QColor("black")


def test_zone_summary_and_unfocused_white_list(
    make_window: Callable[[], MainWindow], feature_map: tuple[MapDocument, bytes], app: QApplication,
) -> None:
    window: MainWindow = make_window()
    window.show_document(feature_map[0])
    window.shell.tool_pane.select_page("zones")
    app.processEvents()
    page: ClassicPage = window.shell.tool_pane.pages["zones"]
    count: QWidget = next(row.control for row in page.rows if row.spec.widget_id == "zone_count")
    assert count.text() == str(len(window.controllers.zones.records())) == "1"
    zone_list: QWidget = page.controls["zones.record"][0]
    zone_list.setCurrentRow(0)
    page.controls["zones.name"][0].setFocus()
    app.processEvents()
    assert not zone_list.hasFocus()
    for group in (QPalette.ColorGroup.Active, QPalette.ColorGroup.Inactive):
        assert zone_list.palette().color(group, QPalette.ColorRole.Base) == QColor("white")
        assert zone_list.palette().color(group, QPalette.ColorRole.Highlight) == QColor("#0078d7")
        assert zone_list.palette().color(group, QPalette.ColorRole.HighlightedText) == QColor("white")
    image: QImage = zone_list.viewport().grab().toImage()
    assert image.pixelColor(image.width() - CELL_INSET_PX, image.height() - CELL_INSET_PX) == QColor("white")
    assert image.pixelColor(image.width() - CELL_INSET_PX, zone_list.visualItemRect(zone_list.item(0)).center().y()) == QColor("#0078d7")


def test_environment_radios_filter_current_weather_without_editing(
    make_window: Callable[[], MainWindow], environment_map: tuple[MapDocument, bytes], app: QApplication,
) -> None:
    window: MainWindow = make_window()
    document: MapDocument = environment_map[0]
    window.show_document(document)
    window.shell.tool_pane.select_page("environment")
    app.processEvents()
    page: ClassicPage = window.shell.tool_pane.pages["environment"]
    radios: dict[int, QWidget] = {row.spec.control_id: row.control for row in page.rows
        if row.spec.widget_id == "environment_filter"}
    combo: QWidget = page.controls["environment.environment"][0]
    before: tuple[bytes, tuple[str, ...], bool] = document.preview_bytes, document.history.labels, document.dirty
    assert radios[1118].isEnabled() and radios[1119].isEnabled() and radios[1119].isChecked()
    assert combo.count() > 1
    assert not any(combo.view().isRowHidden(index) for index in range(combo.count()))
    radios[1118].click()
    assert not combo.view().isRowHidden(0)
    assert combo.view().isRowHidden(1)
    radios[1119].click()
    assert not any(combo.view().isRowHidden(index) for index in range(combo.count()))
    assert (document.preview_bytes, document.history.labels, document.dirty) == before


@pytest.mark.parametrize("page_id", ("height", "texture"))
def test_brush_glyph_uses_patterned_bitmap(
    make_window: Callable[[], MainWindow], settings_map: tuple[MapDocument, bytes],
    app: QApplication, page_id: str,
) -> None:
    window: MainWindow = make_window()
    window.show_document(settings_map[0])
    window.shell.tool_pane.select_page(page_id)
    app.processEvents()
    page: ClassicPage = window.shell.tool_pane.pages[page_id]
    glyph: BrushGlyph = page.brush_glyphs[0]
    image: QImage = glyph.grab().toImage()
    shades: set[int] = {image.pixelColor(column, row).red()
        for row in range(BRUSH_GLYPH_INSET_PX, image.height() - BRUSH_GLYPH_INSET_PX)
        for column in range(BRUSH_GLYPH_INSET_PX, image.width() - BRUSH_GLYPH_INSET_PX)}
    assert shades == {0, 240}
    controller: HeightController | TextureController = window.controllers.height if page_id == "height" else window.controllers.texture
    controller.set("falloff", "constant")
    app.processEvents()
    assert glyph.grab().toImage() == image


def test_object_tree_uses_collapsed_xml_categories_and_source_tooltips(
    make_window: Callable[[], MainWindow], app: QApplication,
) -> None:
    window: MainWindow = make_window()
    document: MapDocument = object_map()
    provider: TemplateProvider = fake_provider(document)
    window.show_document(document)
    window.template_provider = provider
    window.controllers.objects.provider = provider
    window.controllers.objects.catalogue_changed()
    window.shell.tool_pane.select_page("objects")
    tree: ObjectTypeTree = window.shell.tool_pane.pages["objects"].controls["objects.placement_type"][0]
    run_until(app, lambda: bool(tree._leaves))
    assert {tree.model().item(row).text() for row in range(tree.model().rowCount())} == {"Props"}
    provider.xml = XmlCatalogue({"PROP_A": Element("CIN_GroundProp"),
                                "PROP_B": Element("HeroUnit")}, [], (), {"land": (), "space": ()})
    window.controllers.objects.availability_changed.emit()
    run_until(app, lambda: tree.model().rowCount() > 1)
    categories: set[str] = {tree.model().item(row).text() for row in range(tree.model().rowCount())}
    assert categories == {"CIN_GROUNDPROP", "HEROUNIT", "Props"}
    assert all(tree.isExpanded(tree.model().index(row, 0)) ==
        (tree.model().index(row, 0) == tree.currentIndex().parent()) for row in range(tree.model().rowCount()))
    selected: TemplateChoice = next(choice for choice in tree._leaves if choice.name == "PROP_A")
    leaf: QStandardItem = tree._leaves[selected]
    assert leaf.text() == "PROP_A" and "(map)" in leaf.toolTip()
    window.controllers.objects.set("placement_type", selected)
    run_until(app, lambda: tree.currentIndex() == leaf.index())
    assert tree.isExpanded(leaf.parent().index())


@pytest.mark.parametrize("caption", (
    "Material Diffuse Color :", "Material Specular Color :", "Material Shininess :",
))
def test_texture_material_captions_keep_template_punctuation(
    make_window: Callable[[], MainWindow], settings_map: tuple[MapDocument, bytes], caption: str,
) -> None:
    window: MainWindow = make_window()
    window.show_document(settings_map[0])
    window.shell.tool_pane.select_page("texture")
    page: ClassicPage = window.shell.tool_pane.pages["texture"]
    page.refresh()
    row: PageRow = next(row for row in page.rows if row.spec.label == caption)
    assert row.label.text() == caption
    assert row.label.property("templateCaption") == caption


def test_sparse_texture_layers_retain_all_slot_positions(
    make_window: Callable[[], MainWindow], settings_map: tuple[MapDocument, bytes],
    app: QApplication, monkeypatch: pytest.MonkeyPatch,
) -> None:
    document: MapDocument = settings_map[0]
    used_slots: tuple[int, ...] = (0, 2, 22, 48, 63)
    names: tuple[str, ...] = tuple(f"texture_{slot}.tga" if slot in used_slots else "" for slot in range(SLOT_COUNT))
    monkeypatch.setattr(document, "layer_names", names)
    window: MainWindow = make_window()
    window.show_document(document)
    window.shell.tool_pane.select_page("texture")
    app.processEvents()
    grid: SlotGrid = window.shell.tool_pane.pages["texture"].controls["texture.slot"][0]
    assert grid.model().rowCount() == SLOT_COUNT
    for slot in range(SLOT_COUNT):
        index: QModelIndex = grid.model().index(slot, 0)
        rectangle: QRect = grid.visualRect(index)
        assert index.data(Qt.ItemDataRole.UserRole) == slot
        assert rectangle == QRect(slot % SLOT_COLUMN_COUNT * CELL_SIZE_PX,
            round(slot // SLOT_COLUMN_COUNT * CELL_ROW_PITCH_PX), CELL_SIZE_PX, CELL_HEIGHT_PX)
        assert grid.viewport().rect().contains(QRect(rectangle.topLeft(), QSize(THUMBNAIL_WIDTH_PX, THUMBNAIL_HEIGHT_PX)))
        assert bool(index.flags() & Qt.ItemFlag.ItemIsEnabled) == (slot in used_slots)
    assert not grid.verticalScrollBar().isVisible()
    assert not grid.horizontalScrollBar().isVisible()
    grid.set_binding_value(used_slots[-1])
    assert grid.binding_value() == used_slots[-1]
    app.processEvents()
    assert grid.visualRect(grid.model().index(0, 0)).topLeft() == QPoint(0, 0)
    assert grid.viewport().rect().contains(QRect(grid.visualRect(grid.currentIndex()).topLeft(), QSize(THUMBNAIL_WIDTH_PX, THUMBNAIL_HEIGHT_PX)))
    grid.clearSelection()
    image: QImage = grid.viewport().grab().toImage().scaled(grid.viewport().size())
    assert image.pixelColor(grid.visualRect(grid.model().index(1, 0)).center()) == QColor("black")


@pytest.mark.parametrize("page_id", [page.id for page in PAGES])
def test_every_legacy_item_view_has_its_reference_face(
    make_window: Callable[[], MainWindow], settings_map: tuple[MapDocument, bytes],
    app: QApplication, page_id: str,
) -> None:
    window: MainWindow = make_window()
    window.show_document(settings_map[0])
    window.shell.tool_pane.select_page(page_id)
    page: ClassicPage = window.shell.tool_pane.pages[page_id]
    for group in page.spec.groups:
        page.ensure_group_built(group.label)
    app.processEvents()
    for view in page.findChildren(QAbstractItemView):
        viewport: QWidget = view.viewport()
        expected_face: QColor = QColor("#f0f0f0" if getattr(view, "key", None) == "zones.connections" else "white")
        for group in (QPalette.ColorGroup.Active, QPalette.ColorGroup.Inactive, QPalette.ColorGroup.Disabled):
            assert viewport.palette().color(group, viewport.backgroundRole()) == expected_face, (page_id, view, group)


@pytest.mark.parametrize("mode", ("None", "Water", "Lava", "Ice"))
def test_water_visible_captions_survive_refresh_and_mode_changes(
    make_window: Callable[[], MainWindow], settings_map: tuple[MapDocument, bytes],
    app: QApplication, mode: str,
) -> None:
    window: MainWindow = make_window()
    window.show_document(settings_map[0])
    window.shell.tool_pane.select_page("water")
    water: WaterController = window.controllers.water
    assert water.set("render_mode", mode)
    page: ClassicPage = window.shell.tool_pane.pages["water"]
    page.refresh()
    app.processEvents()
    for row in page.rows:
        if row.spec.control_id not in WATER_TEXTURE_COLOUR_IDS:
            continue
        name: str = row.key.split(".", 1)[1]
        expected: str = "" if row.spec.control_id == WATER_SKY_COLOUR_ID else water.label_for(name)
        if name in ("color_1", "color_2", "texture_2") and water.is_unused(name):
            expected = ""
        labels: list[QLabel] = [label for label in page.findChildren(QLabel)
            if label.isVisibleTo(page) and label.buddy() is row.control]
        assert len(labels) == 1
        assert labels[0].text() == expected


@pytest.mark.parametrize("real_map", (False, True), ids=("distinct-colours", "ryloth"))
def test_water_swatches_match_kernel_and_modern_values(
    make_window: Callable[[], MainWindow], environment_map: tuple[MapDocument, bytes],
    app: QApplication, real_map: bool,
) -> None:
    document: MapDocument = environment_map[0]
    if real_map:
        from tededit.gamedata import GameData, find_game_roots
        for root in find_game_roots():
            game_data = GameData(root)
            matches = game_data.list("DATA/ART/MAPS/*RYLOTH*.TED")
            if matches:
                map_path = matches[0]
                document = MapDocument.from_bytes(game_data.read(map_path), path=Path(map_path).name)
                break
        else:
            pytest.skip("Shipped Ryloth map is unavailable")
    if not real_map:
        document.set_field("terrain.water_color_1", None, (0., 0., 0.))
        document.set_field("terrain.water_color_2", None, (0., 0., 0.))
        document.set_field("env.water_sky_color", {"env": 0}, (1., 1., 1.))
        document.set_field("terrain.water_render_mode", None, "None")
    window: MainWindow = make_window()
    window.show_document(document)
    window.shell.tool_pane.select_page("water")
    assert window.controllers.environment.set("environment", 0)
    page: ClassicPage = window.shell.tool_pane.pages["water"]
    page.refresh()
    app.processEvents()
    expected: dict[str, tuple[float, float, float]] = {}
    for key, field_name in (("environment.fields", "env.water_sky_color"),
                            ("water.color_1", "terrain.water_color_1"),
                            ("water.color_2", "terrain.water_color_2")):
        target: dict[str, int] | None = {"env": 0} if key == "environment.fields" else None
        expected[key] = fields.read_value(document, field_name, target)
        control: QWidget = page.controls[key][0]
        swatch: SwatchButton = control.swatch if key == "environment.fields" else control
        assert swatch.binding_value() == expected[key], (key, swatch.statusTip())
        assert swatch.grab().toImage().pixelColor(swatch.rect().center()) == QColor.fromRgbF(*expected[key])
    assert switch(window, app, "modern") == (True, "")
    window.shell.activate_entry("Water")
    window.shell.right_panel.focus_details("water")
    app.processEvents()
    for key in ("water.color_1", "water.color_2"):
        assert window.shell.right_panel.pages["water"][1][key].binding_value() == expected[key]
