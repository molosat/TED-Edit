"""LF9 tool-pane measurements from the 150 percent reference captures.
These offscreen checks use isolated fixtures and never read or write personal settings.
"""

from collections.abc import Callable

import pytest
from PySide6.QtCore import QPoint, QRect, QSize, Qt
from PySide6.QtTest import QTest
from PySide6.QtGui import QColor, QImage, QPalette, QPainter, QStandardItem
from PySide6.QtWidgets import QApplication, QComboBox, QLineEdit, QPushButton, QStyle, QStyleOptionViewItem, QWidget

from tededit.document import MapDocument
from tededit.features import ZoneInfo
from tededit.ui.classic.cinematic import CinematicTracks, VerticalTimeline
from tededit.ui.classic.field_row import ClassicField
from tededit.ui.classic.object_tree import ObjectPreview, ObjectTypeTree
from tededit.ui.classic.page_editors import ClassicDecalPicker, ZoneList
from tededit.ui.classic.pages import PAGES
from tededit.ui.classic.pane import ClassicPage, PageRow, PANE_WIDTH_PX
from tededit.ui.classic.slot_grid import SlotGrid
from tededit.ui.classic.template_layout import convert_rectangle, GROUP_MARGIN_PX
from tededit.ui.classic.template_rectangles import DIALOGS
from tededit.ui.main_window import MainWindow
from tededit.ui.shells.legacy import DEFAULT_PANE_DOCK_WIDTH_PX
from test_ui_shells import app, fake_3d, make_window, settings_map  # noqa: F401
from test_features import feature_map  # noqa: F401
from test_environments import environment_map  # noqa: F401
from test_ui_classic_cinematic import cinematic_window  # noqa: F401

CAPTURE_SCALE_RATIO = 1.5
CELL_MIDDLE_RATIO = 0.5
EXPECTED_PANE_WIDTH_PX = 186
EXPECTED_BODY_WIDTH_PX = 278
EXPECTED_COMBO_HEIGHT_PX = 18
EXPECTED_NUMERIC_HEIGHT_PX = 23
EXPECTED_MATERIAL_SWATCH_HEIGHT_PX = 24
EXPECTED_TIMELINE_THUMB_WIDTH_PX = 15
EXPECTED_TIMELINE_THUMB_HEIGHT_PX = 10
EXPECTED_SWATCH_WIDTH_PX = 92
EXPECTED_SWATCH_HEIGHT_PX = 20
EXPECTED_BRUSH_WIDTH_PX = 19
EXPECTED_BRUSH_HEIGHT_PX = 21
EXPECTED_ADD_LIST_GAP_PX = 5
READOUT_SAMPLE_INSET_PX = 4
EXPECTED_ROW_PITCH_PX = 38 / CAPTURE_SCALE_RATIO
EXPECTED_THUMBNAIL_WIDTH_PX = round(40 / CAPTURE_SCALE_RATIO)
EXPECTED_THUMBNAIL_HEIGHT_PX = round(37 / CAPTURE_SCALE_RATIO)
EXPECTED_CELL_WIDTH_PX = 32
EXPECTED_CELL_HEIGHT_PX = 30
EXPECTED_GRID_HEIGHT_PX = 237
EXPECTED_SELECTION_CAPTURE_WIDTH_PX = 4
EXPECTED_GRID_BUTTON_GAP_PX = 14
EXPECTED_BRANCH_SIZE_PX = 9
EXPECTED_TREE_ROW_HEIGHT_PX = 15
EXPECTED_ZONE_ROW_HEIGHT_PX = 13
EXPECTED_CONNECTION_COLUMN_WIDTH_PX = 96
EXPECTED_HINT_HEADER_HEIGHT_PX = 17
EXPECTED_DECAL_CELL_SIZE_PX = 64 / CAPTURE_SCALE_RATIO
EXPECTED_TAB_WIDTH_PX = 137
EXPECTED_TAB_HEIGHT_PX = 17
EXPECTED_KEY_STRIP_WIDTH_PX = 37
EXPECTED_CAMERA_X_PX = 45
EXPECTED_CAMERA_HEIGHT_PX = 183
EXPECTED_WEATHER_WIDTH_PX = 198
EXPECTED_MATERIAL_WIDTH_PX = 72
EXPECTED_MATERIAL_COMBO_WIDTH_PX = 144
TOLERANCE_PX = 1
TIMELINE_INTERIOR_FRAME = 100
OUTLINE_COLOUR = "#7fff7f"
READOUT_COLOUR = "#f0f0f0"


@pytest.mark.parametrize("page_id", [page.id for page in PAGES])
def test_original_groups_never_move_for_extras(
    make_window: Callable[[], MainWindow], settings_map: tuple[MapDocument, bytes],
    app: QApplication, page_id: str,
) -> None:
    window: MainWindow = make_window()
    window.show_document(settings_map[0])
    window.shell.tool_pane.select_page(page_id)
    app.processEvents()
    page: ClassicPage = window.shell.tool_pane.pages[page_id]
    originals: list[QRect] = []
    for template in DIALOGS[page.spec.dialog_id]:
        if not template.is_group or template.caption not in page.groups:
            continue
        rectangle: QRect = convert_rectangle(template)
        assert page.groups[template.caption].geometry() == rectangle
        originals.append(rectangle)
    assert page.groups["TED-Edit"].y() > max(rectangle.bottom() for rectangle in originals)
    assert page.widget().width() == EXPECTED_BODY_WIDTH_PX
    assert PANE_WIDTH_PX == EXPECTED_PANE_WIDTH_PX
    assert window.shell.tool_pane.width() == DEFAULT_PANE_DOCK_WIDTH_PX
    assert page.horizontalScrollBarPolicy() == Qt.ScrollBarPolicy.ScrollBarAsNeeded
    assert page.horizontalScrollBar().maximum() == 0     # the default pane shows the whole body
    assert "Advanced" not in page.groups
    for row in page.rows:
        if row.spec.template_extra:
            assert row.control.y() >= page.groups["TED-Edit"].y()


def test_texture_cells_gutters_selection_and_buttons(
    make_window: Callable[[], MainWindow], settings_map: tuple[MapDocument, bytes], app: QApplication,
) -> None:
    window: MainWindow = make_window()
    window.show_document(settings_map[0])
    window.shell.tool_pane.select_page("texture")
    app.processEvents()
    page: ClassicPage = window.shell.tool_pane.pages["texture"]
    grid: SlotGrid = page.controls["texture.slot"][0]
    assert grid.gridSize() == QSize(EXPECTED_CELL_WIDTH_PX, EXPECTED_CELL_HEIGHT_PX)
    assert grid.height() == EXPECTED_GRID_HEIGHT_PX
    assert page.controls["materials.load"][0].y() - grid.geometry().bottom() - 1 == EXPECTED_GRID_BUTTON_GAP_PX
    image: QImage = QImage(QSize(EXPECTED_CELL_WIDTH_PX, EXPECTED_CELL_HEIGHT_PX), QImage.Format.Format_RGB32)
    thumbnail: QImage = QImage(image.size(), QImage.Format.Format_RGB32)
    thumbnail.fill(QColor("red"))
    grid.loader.images[grid.texture_name(0)] = thumbnail
    option: QStyleOptionViewItem = QStyleOptionViewItem()
    option.rect = image.rect()
    painter: QPainter = QPainter(image)
    grid.itemDelegate().paint(painter, option, grid.model().index(0, 0))
    painter.end()
    assert image.pixelColor(EXPECTED_THUMBNAIL_WIDTH_PX - 1, EXPECTED_THUMBNAIL_HEIGHT_PX - 1) == QColor("red")
    assert image.pixelColor(EXPECTED_THUMBNAIL_WIDTH_PX, 0) == QColor("black")
    assert image.pixelColor(0, EXPECTED_THUMBNAIL_HEIGHT_PX) == QColor("black")
    grid.setCurrentIndex(grid.model().index(0, 0))
    app.processEvents()
    capture: QImage = grid.viewport().grab().toImage()
    scale_ratio: float = capture.devicePixelRatio()
    middle_px: int = round(EXPECTED_CELL_HEIGHT_PX * scale_ratio * CELL_MIDDLE_RATIO)
    outline_width_px: int = round(EXPECTED_SELECTION_CAPTURE_WIDTH_PX / CAPTURE_SCALE_RATIO * scale_ratio)
    assert capture.pixelColor(0, middle_px) == QColor(OUTLINE_COLOUR)
    assert capture.pixelColor(outline_width_px - 1, middle_px) == QColor(OUTLINE_COLOUR)
    assert capture.pixelColor(outline_width_px, middle_px) == QColor("red")


def test_height_pattern_and_passability_state(
    make_window: Callable[[], MainWindow], settings_map: tuple[MapDocument, bytes], app: QApplication,
) -> None:
    window: MainWindow = make_window()
    window.show_document(settings_map[0])
    window.shell.tool_pane.select_page("height")
    app.processEvents()
    page: ClassicPage = window.shell.tool_pane.pages["height"]
    image: QImage = page.brush_glyphs[0].grab().toImage()
    colours: set[str] = {image.pixelColor(x, y).name() for y in range(image.height()) for x in range(image.width())}
    assert colours == {"#000000", READOUT_COLOUR}
    black_pixels: list[tuple[int, int]] = [(x, y) for y in range(image.height()) for x in range(image.width())
        if image.pixelColor(x, y) == QColor("black")]
    ink_width_px: float = (max(x for x, _y in black_pixels) - min(x for x, _y in black_pixels) + 1) / image.devicePixelRatio()
    ink_height_px: float = (max(y for _x, y in black_pixels) - min(y for _x, y in black_pixels) + 1) / image.devicePixelRatio()
    assert abs(ink_width_px - EXPECTED_BRUSH_WIDTH_PX) <= TOLERANCE_PX
    assert abs(ink_height_px - EXPECTED_BRUSH_HEIGHT_PX) <= TOLERANCE_PX
    smooth: PageRow = next(row for row in page.rows if row.spec.control_id == 1008)
    assert smooth.control.isEnabled()
    passability: PageRow = next(row for row in page.rows if row.key == "passability.code")
    assert not passability.control.isEnabled() and not passability.label.isEnabled()
    assert page.controls["height.operation"][0].height() == EXPECTED_COMBO_HEIGHT_PX
    radius: QWidget = page.controls["height.radius"][0]
    strength: QWidget = page.controls["height.strength"][0]
    assert abs(strength.y() - radius.y() - EXPECTED_ROW_PITCH_PX) <= TOLERANCE_PX



def test_material_children_keep_original_sizes_and_shininess_state(
    make_window: Callable[[], MainWindow], settings_map: tuple[MapDocument, bytes], app: QApplication,
) -> None:
    window: MainWindow = make_window()
    document: MapDocument = settings_map[0]
    window.show_document(document)
    before_bytes: bytes = document.preview_bytes
    window.shell.tool_pane.select_page("texture")
    app.processEvents()
    page: ClassicPage = window.shell.tool_pane.pages["texture"]
    material: ClassicField = next(row.control for row in page.rows if row.spec.widget_id == "field:terrain.layer_surface_type")
    assert material.editor.combo.width() == EXPECTED_MATERIAL_COMBO_WIDTH_PX
    assert material.editor.combo.height() == EXPECTED_COMBO_HEIGHT_PX
    shininess: ClassicField = next(row.control for row in page.rows if row.spec.widget_id == "field:terrain.layer_shininess")
    assert not shininess.editor.isEnabled()
    assert shininess.editor.spins[0].size() == QSize(EXPECTED_MATERIAL_WIDTH_PX, EXPECTED_NUMERIC_HEIGHT_PX)
    for identity in ("field:terrain.layer_diffuse", "field:terrain.layer_specular"):
        field: ClassicField = next(row.control for row in page.rows if row.spec.widget_id == identity)
        assert field.swatch.width() == EXPECTED_MATERIAL_WIDTH_PX
        assert field.swatch.height() == EXPECTED_MATERIAL_SWATCH_HEIGHT_PX
    assert document.preview_bytes == before_bytes


def test_environment_and_material_fields_fill_template_rectangles(
    make_window: Callable[[], MainWindow], environment_map: tuple[MapDocument, bytes], app: QApplication,
) -> None:
    window: MainWindow = make_window()
    window.show_document(environment_map[0])
    window.shell.tool_pane.select_page("environment")
    app.processEvents()
    page: ClassicPage = window.shell.tool_pane.pages["environment"]
    weather: ClassicField = next(row.control for row in page.rows if row.spec.widget_id == "field:env.weather")
    assert weather.width() == EXPECTED_WEATHER_WIDTH_PX
    assert weather.editor.combo.width() == EXPECTED_WEATHER_WIDTH_PX
    for name in ("env.fill1_z", "env.fill1_tilt", "env.fill2_z", "env.fill2_tilt"):
        field: ClassicField = next(row.control for row in page.rows if row.spec.widget_id == "field:" + name)
        assert not field.editor.isEnabled()
        assert field.editor.spins[0].width() == EXPECTED_MATERIAL_WIDTH_PX
        assert field.editor.spins[0].height() == EXPECTED_NUMERIC_HEIGHT_PX
    assert not page.controls["environment.mirror_sun"][0].isEnabled()
    count: QLineEdit = page.controls["environment_available"][0]
    assert count.alignment() == Qt.AlignmentFlag.AlignCenter
    assert count.grab().toImage().scaled(count.size()).pixelColor(READOUT_SAMPLE_INSET_PX, count.height() // 2) == QColor(READOUT_COLOUR)



def test_object_heading_branches_preview_and_add_list(
    make_window: Callable[[], MainWindow], settings_map: tuple[MapDocument, bytes], app: QApplication,
) -> None:
    window: MainWindow = make_window()
    window.show_document(settings_map[0])
    window.shell.tool_pane.select_page("objects")
    app.processEvents()
    page: ClassicPage = window.shell.tool_pane.pages["objects"]
    tree: ObjectTypeTree = page.controls["objects.placement_type"][0]
    assert not tree.isHeaderHidden()
    assert tree.model().headerData(0, Qt.Orientation.Horizontal) == "Object Types"
    assert tree.header().height() == EXPECTED_HINT_HEADER_HEIGHT_PX
    from tededit.ui.classic.template_layout import TREE_BRANCH_SIZE_PX
    assert TREE_BRANCH_SIZE_PX == EXPECTED_BRANCH_SIZE_PX
    group: QStandardItem = QStandardItem("Category")
    group.appendRow(QStandardItem("Object"))
    tree.model().appendRow(group)
    canvas: QImage = QImage(QSize(EXPECTED_CELL_WIDTH_PX, EXPECTED_TREE_ROW_HEIGHT_PX), QImage.Format.Format_RGB32)
    canvas.fill(QColor("white"))
    painter: QPainter = QPainter(canvas)
    tree.drawBranches(painter, canvas.rect(), group.index())
    painter.end()
    assert canvas.pixelColor(canvas.width() - tree.indentation() // 2, canvas.height() // 2).blue() > canvas.pixelColor(canvas.width() - tree.indentation() // 2, canvas.height() // 2).red()
    recent: QComboBox = page.controls["objects.add_list"][0]
    assert recent.placeholderText() == "" and recent.height() == EXPECTED_COMBO_HEIGHT_PX
    clear: QWidget = page.controls["objects.clear_add_list"][0]
    assert clear.y() - recent.geometry().bottom() - 1 == EXPECTED_ADD_LIST_GAP_PX
    preview: ObjectPreview = page.controls["object_preview"][0]
    image: QImage = preview.image.grab().toImage().scaled(preview.image.size())
    assert image.pixelColor(image.width() // 2, image.height() // 2) == QColor("#ff00ff")


def test_decal_picker_is_black_with_original_cells(
    make_window: Callable[[], MainWindow], feature_map: tuple[MapDocument, bytes], app: QApplication,
) -> None:
    window: MainWindow = make_window()
    window.show_document(feature_map[0])
    window.shell.tool_pane.select_page("decals")
    app.processEvents()
    picker: ClassicDecalPicker = window.shell.tool_pane.pages["decals"].controls["decals.picker"][0]
    assert picker.cell_at(EXPECTED_DECAL_CELL_SIZE_PX, 0) == (1, 0)
    assert picker.cell_at(0, EXPECTED_DECAL_CELL_SIZE_PX) == (0, 1)
    window.controllers.decals.set("column", 0)
    window.controllers.decals.set("row", 0)
    image: QImage = QImage(picker.size() * CAPTURE_SCALE_RATIO, QImage.Format.Format_RGB32)
    image.setDevicePixelRatio(CAPTURE_SCALE_RATIO)
    image.fill(QColor("black"))
    painter: QPainter = QPainter(image)
    picker.render(painter, QPoint())
    painter.end()
    assert image.pixelColor(image.width() - 1, image.height() - 1) == QColor("black")
    assert image.pixelColor(0, EXPECTED_CELL_WIDTH_PX) == QColor("#00ff00")
    assert image.pixelColor(1, EXPECTED_CELL_WIDTH_PX) == QColor("black")


def test_zone_columns_and_integer_centre(
    make_window: Callable[[], MainWindow], feature_map: tuple[MapDocument, bytes], app: QApplication,
) -> None:
    window: MainWindow = make_window()
    window.show_document(feature_map[0])
    window.shell.tool_pane.select_page("zones")
    app.processEvents()
    page: ClassicPage = window.shell.tool_pane.pages["zones"]
    connections: ZoneList = page.controls["zones.connections"][0]
    hints: ZoneList = page.controls["zones.hints"][0]
    assert connections.columnCount() == 2
    zones: ZoneList = page.controls["zones.record"][0]
    assert zones.item(0).sizeHint(0).height() == EXPECTED_ZONE_ROW_HEIGHT_PX
    assert connections.columnWidth(0) == EXPECTED_CONNECTION_COLUMN_WIDTH_PX
    assert not hints.isHeaderHidden()
    assert [hints.headerItem().text(column) for column in range(hints.columnCount())] == ["Name", "Value"]
    assert hints.header().height() == EXPECTED_HINT_HEADER_HEIGHT_PX
    zone: ZoneInfo | None = window.controllers.zones.current()
    assert zone is not None
    centre: QLineEdit = page.controls["zones.centre"][0]
    assert centre.text() == ", ".join(f"{coordinate:.0f}" for coordinate in zone.centre)
    assert page.groups["AI Zone Editing"].isFlat()
    swatch: QWidget = page.controls["zones.colour"][0]
    assert swatch.width() == EXPECTED_SWATCH_WIDTH_PX
    assert swatch.height() == EXPECTED_SWATCH_HEIGHT_PX


def test_tracks_button_caption_clamps_and_passability(
    make_window: Callable[[], MainWindow], feature_map: tuple[MapDocument, bytes], app: QApplication,
) -> None:
    window: MainWindow = make_window()
    window.show_document(feature_map[0])
    window.shell.tool_pane.select_page("tracks")
    app.processEvents()
    page: ClassicPage = window.shell.tool_pane.pages["tracks"]
    assert isinstance(page.controls["tracks.texture"][0], QPushButton)
    assert page.controls["tracks.texture"][0].text() == (window.controllers.tracks.get("texture") or "None")
    assert page.controls["tracks.segment_width"][0].display_decimals == 0
    for key in ("tracks.clamp_u", "tracks.clamp_v"):
        assert page.controls[key][0].layoutDirection() == Qt.LayoutDirection.RightToLeft
    assert next(row.label.text() for row in page.rows if row.key == "tracks.u_scroll") == "U"
    assert page.controls["tracks.apply_river_passability"][0].isEnabled()


def test_cinematic_wrapped_tabs_strip_and_original_groups(cinematic_window: MainWindow, app: QApplication) -> None:
    page: ClassicPage = cinematic_window.shell.tool_pane.pages["cinematics"]
    host: CinematicTracks = page.controls["cinematics.slot"][0]
    app.processEvents()
    assert host.tabs.width() == EXPECTED_TAB_WIDTH_PX
    assert not host.tabs.usesScrollButtons()
    assert {host.tabs.tabRect(index).y() for index in range(host.tabs.count())} == {
        0, EXPECTED_TAB_HEIGHT_PX, 2 * EXPECTED_TAB_HEIGHT_PX}
    assert host.template_page.x() == EXPECTED_CAMERA_X_PX
    assert host.template_page.height() == EXPECTED_CAMERA_HEIGHT_PX
    assert page.controls["cinematic_key_strip"][0].width() == EXPECTED_KEY_STRIP_WIDTH_PX
    timeline: VerticalTimeline = page.controls["cinematics.frame"][0]
    thumb: QRect = timeline.thumb_rectangle()
    assert thumb.size() == QSize(EXPECTED_TIMELINE_THUMB_WIDTH_PX, EXPECTED_TIMELINE_THUMB_HEIGHT_PX)
    timeline.setValue(TIMELINE_INTERIOR_FRAME)
    before_top_px: int = timeline.thumb_rectangle().top()
    QTest.keyClick(timeline, Qt.Key.Key_Up)
    assert timeline.value() < TIMELINE_INTERIOR_FRAME
    assert timeline.thumb_rectangle().top() <= before_top_px
    QTest.keyClick(timeline, Qt.Key.Key_Down)
    assert timeline.value() == TIMELINE_INTERIOR_FRAME
    assert host.extra_body.y() > page.groups["Capture Options"].geometry().bottom()
    for key in ("cinematics.frame", "cinematics.start_frame", "cinematics.end_frame"):
        assert page.controls[key][-1].isReadOnly()
        assert page.controls[key][-1].palette().color(QPalette.ColorRole.Base) == QColor(READOUT_COLOUR)
    assert page.controls["cinematics.total_frames"][0].isEnabled()
    for identity in ("cinematic_selected_object", "cinematic_distance"):
        assert page.controls[identity][0].palette().color(QPalette.ColorRole.Base) == QColor(READOUT_COLOUR)


def test_deferred_operation_follows_common_extras_without_double_shift(
    make_window: Callable[[], MainWindow], settings_map: tuple[MapDocument, bytes], app: QApplication,
) -> None:
    window: MainWindow = make_window()
    window.show_document(settings_map[0])
    window.shell.tool_pane.select_page("height")
    window.controllers.session_controller.set("tool", "Ramp")
    app.processEvents()
    page: ClassicPage = window.shell.tool_pane.pages["height"]
    common_bottom_px: int = max(row.control.geometry().bottom() for row in page.rows
        if page.template_layout.row_groups[row.control] == "TED-Edit" and row.control.isVisibleTo(page))
    ramp_top_px: int = min(row.control.y() for row in page.rows
        if page.template_layout.row_groups[row.control] == "Ramp" and row.control.isVisibleTo(page))
    assert ramp_top_px - common_bottom_px == GROUP_MARGIN_PX
    assert page.groups["TED-Edit"].geometry().bottom() >= page.groups["Ramp"].geometry().bottom()


def test_codec_diagnostic_keeps_numeric_width_and_reaches_hovered_children(
    make_window: Callable[[], MainWindow], settings_map: tuple[MapDocument, bytes], app: QApplication,
) -> None:
    window: MainWindow = make_window()
    window.show_document(settings_map[0])
    window.shell.tool_pane.select_page("environment")
    app.processEvents()
    page: ClassicPage = window.shell.tool_pane.pages["environment"]
    field: ClassicField = next(row.control for row in page.rows if row.spec.widget_id == "field:env.sun_intensity")
    reason: str = field.editor.state.text()
    assert reason and field.editor.state.isHidden()
    spin: QWidget = field.editor.spins[0]
    assert spin.width() == EXPECTED_MATERIAL_WIDTH_PX
    assert all(reason in control.toolTip() for control in (field, field.editor, spin, spin.lineEdit()))
