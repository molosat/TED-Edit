"""LF10 pane regressions use real widget grabs as well as template geometry.
Fixtures isolate settings and caches; Modern widgets are never restyled here.
"""

from collections.abc import Callable
import os

import pytest
from PySide6.QtCore import QRect, QSize, Qt
from PySide6.QtGui import QColor, QImage, QStandardItem
from PySide6.QtWidgets import QApplication, QComboBox, QLabel, QLineEdit, QStyle, QStyleFactory

from tededit.document import MapDocument
from tededit.ui.classic.cinematic import CinematicTracks, VerticalKeyStrip
from tededit.ui.classic.field_row import ClassicField
from tededit.ui.classic.object_tree import ObjectPreview, ObjectTypeTree
from tededit.ui.classic.page_editors import ZoneList
from tededit.ui.classic.pages import PAGES
from tededit.ui.classic.pane import ClassicPage, ToolPane
from tededit.ui.classic.slot_grid import SlotGrid
from tededit.ui.classic.style import VIEWPORT_FRAME_WIDTH_PX, classic_style, has_classic_style
from tededit.ui.main_window import MainWindow
from test_ui_shells import fake_3d, make_window, settings_map  # noqa: F401
from test_features import feature_map  # noqa: F401
from test_environments import environment_map  # noqa: F401
from test_ui_classic_cinematic import cinematic_window  # noqa: F401

CAPTURE_SCALE_RATIO = 1.5
WIDE_PANE_WIDTH_PX = round(575 / CAPTURE_SCALE_RATIO)
NARROW_PANE_WIDTH_PX = round(287 / CAPTURE_SCALE_RATIO)
CANVAS_WIDTH_PX = 278
TREE_HEADER_HEIGHT_PX = round(26 / CAPTURE_SCALE_RATIO)
HINT_NAME_WIDTH_PX = round(111 / CAPTURE_SCALE_RATIO)
ROW_HEIGHT_PX = round(19 / CAPTURE_SCALE_RATIO)
PIXEL_INSET_PX = 4
DARK_PIXEL_LIGHTNESS_MAX = 128
HEIGHT_PREVIEW_WIDTH_PX = round(241 / CAPTURE_SCALE_RATIO)
HEIGHT_PREVIEW_HEIGHT_PX = round(230 / CAPTURE_SCALE_RATIO)
TREE_INDENT_PX = round(23 / CAPTURE_SCALE_RATIO)
TREE_TEXT_INSET_CAPTURE_PX = 31
TEXT_INSET_TOLERANCE_CAPTURE_PX = 2
INK_CHANNEL_MAX = 32
RGB_CHANNEL_COUNT = 3
CAMERA_EDITOR_WIDTH_PX = round(206 / CAPTURE_SCALE_RATIO)
TEXTURE_CELL_WIDTH_PX = 32
TEXTURE_CELL_HEIGHT_PX = 30
KEY_STRIP_BEVEL_PX = 2
TEST_TIMELINE_END_FRAME = 600
TEST_INTERIOR_FRAME = 100
BRUSH_BLACK_PIXEL_COUNT = 432
PREVIEW_TEST_SIZE_PX = 24


@pytest.fixture
def app() -> QApplication:
    # The opt-in run exercises windowsvista with the same isolated window fixtures.
    os.environ["QT_QPA_PLATFORM"] = os.environ.get("TEDEDIT_LF10_QPA", "offscreen")
    application: QApplication = QApplication.instance() or QApplication([])
    if application.platformName() == "windows":
        assert "windowsvista" in [name.lower() for name in QStyleFactory.keys()]
        assert classic_style().baseStyle().objectName().lower() == "windowsvista"
    return application


@pytest.mark.parametrize("page_id", [page.id for page in PAGES])
def test_narrow_pane_can_widen_to_show_original_controls(
    make_window: Callable[[], MainWindow], settings_map: tuple[MapDocument, bytes],
    app: QApplication, page_id: str,
) -> None:
    window: MainWindow = make_window()
    window.show_document(settings_map[0])
    pane: ToolPane = window.shell.tool_pane
    pane.select_page(page_id)
    app.processEvents()
    separator_width_px: int = classic_style().pixelMetric(QStyle.PixelMetric.PM_DockWidgetSeparatorExtent)
    # The user can still narrow the pane to the original editor's footprint.
    window.resizeDocks([pane], [NARROW_PANE_WIDTH_PX - separator_width_px - VIEWPORT_FRAME_WIDTH_PX],
                       Qt.Orientation.Horizontal)
    app.processEvents()
    assert pane.width() + separator_width_px + VIEWPORT_FRAME_WIDTH_PX == NARROW_PANE_WIDTH_PX
    window.resizeDocks([pane], [WIDE_PANE_WIDTH_PX], Qt.Orientation.Horizontal)
    app.processEvents()
    page: ClassicPage = pane.pages[page_id]
    assert pane.width() == WIDE_PANE_WIDTH_PX
    assert page.viewport().width() >= CANVAS_WIDTH_PX
    assert page.horizontalScrollBar().maximum() == 0
    for row in page.rows:
        if row.spec.template_extra:
            continue
        if row.spec.show_when is not None and window.controllers.tool() not in row.spec.show_when:
            assert row.control.isHidden()
            continue
        if row.spec.bind_by_tool and (window.controllers.tool(), row.key) not in row.spec.bind_by_tool:
            continue
        assert row.control.isVisibleTo(page.widget()), row.key or row.spec.widget_id
        assert row.control.width() > 0 and row.control.height() > 0
        assert row.control.geometry().right() < page.widget().width()
    grab: QImage = page.widget().grab().toImage()
    assert not grab.isNull()


def test_tracks_instructions_are_unboxed_top_aligned_two_lines(
    make_window: Callable[[], MainWindow], feature_map: tuple[MapDocument, bytes], app: QApplication,
) -> None:
    window: MainWindow = make_window()
    window.show_document(feature_map[0])
    window.shell.tool_pane.select_page("tracks")
    page: ClassicPage = window.shell.tool_pane.pages["tracks"]
    instructions: QLabel = page.controls["track_instructions"][0]
    assert page.groups[""].isHidden()
    assert instructions.alignment() & Qt.AlignmentFlag.AlignTop
    assert not instructions.wordWrap()
    assert instructions.text().splitlines()[1].startswith("Shift + Left Click")
    assert not instructions.grab().isNull()


def test_height_preview_and_original_irregular_brush_bitmap(
    make_window: Callable[[], MainWindow], settings_map: tuple[MapDocument, bytes], app: QApplication,
) -> None:
    from tededit.ui.classic.page_editors import BRUSH_BITMAP_ROWS

    window: MainWindow = make_window()
    window.show_document(settings_map[0])
    window.shell.tool_pane.select_page("height")
    page: ClassicPage = window.shell.tool_pane.pages["height"]
    assert page.controls["height_preview"][0].size() == QSize(HEIGHT_PREVIEW_WIDTH_PX, HEIGHT_PREVIEW_HEIGHT_PX)
    assert sum(row.count("1") for row in BRUSH_BITMAP_ROWS) == BRUSH_BLACK_PIXEL_COUNT
    assert len(set(BRUSH_BITMAP_ROWS)) > PIXEL_INSET_PX
    assert not page.brush_glyphs[0].grab().isNull()


def test_tree_heading_indent_and_preview_backing(
    make_window: Callable[[], MainWindow], settings_map: tuple[MapDocument, bytes], app: QApplication,
) -> None:
    window: MainWindow = make_window()
    window.show_document(settings_map[0])
    window.shell.tool_pane.select_page("objects")
    app.processEvents()
    page: ClassicPage = window.shell.tool_pane.pages["objects"]
    tree: ObjectTypeTree = page.controls["objects.placement_type"][0]
    assert tree.header().height() == TREE_HEADER_HEIGHT_PX
    assert tree.indentation() == TREE_INDENT_PX
    assert tree.header().height() >= tree.fontMetrics().height()
    if app.platformName() == "windows":
        tree.model().clear()
        tree.model().appendRow(QStandardItem("Category"))
        app.processEvents()
        tree_grab: QImage = tree.viewport().grab().toImage()
        row_height_px: int = round(tree.visualRect(tree.model().index(0, 0)).height() * tree_grab.devicePixelRatio())
        text_left_px: int = min(x for y in range(row_height_px) for x in range(tree_grab.width())
            if max(tree_grab.pixelColor(x, y).getRgb()[:RGB_CHANNEL_COUNT]) < INK_CHANNEL_MAX)
        text_inset_px: float = text_left_px + tree.viewport().x() * tree_grab.devicePixelRatio()
        assert abs(text_inset_px - TREE_TEXT_INSET_CAPTURE_PX) <= TEXT_INSET_TOLERANCE_CAPTURE_PX, text_inset_px
    recent: QComboBox = page.controls["objects.add_list"][0]
    assert has_classic_style(recent)
    recent_grab: QImage = recent.grab().toImage()
    assert recent_grab.pixelColor(PIXEL_INSET_PX, recent_grab.height() // 2) == QColor("#f0f0f0")
    preview: ObjectPreview = page.controls["object_preview"][0]
    image: QImage = QImage(PREVIEW_TEST_SIZE_PX, PREVIEW_TEST_SIZE_PX, QImage.Format.Format_RGB32)
    image.fill(QColor("#1e2833"))
    image.setPixelColor(image.width() // 2, image.height() // 2, QColor("red"))
    preview._images = (image,)
    preview._draw_still()
    grabbed: QImage = preview.image.grab().toImage()
    assert grabbed.pixelColor(PIXEL_INSET_PX, PIXEL_INSET_PX) == QColor("#ff00ff")
    assert preview.image.pixmap().toImage().pixelColor(0, 0).alpha() == 0
    assert page.controls["unavailable"][0].layoutDirection() == Qt.LayoutDirection.RightToLeft
    assert not page.controls["unavailable"][0].isChecked()
    assert page.controls["unavailable"][1].isChecked()


def test_zone_rows_and_hint_name_width(
    make_window: Callable[[], MainWindow], feature_map: tuple[MapDocument, bytes], app: QApplication,
) -> None:
    window: MainWindow = make_window()
    window.show_document(feature_map[0])
    window.shell.tool_pane.select_page("zones")
    app.processEvents()
    page: ClassicPage = window.shell.tool_pane.pages["zones"]
    hints: ZoneList = page.controls["zones.hints"][0]
    assert hints.columnWidth(0) == HINT_NAME_WIDTH_PX
    zones: ZoneList = page.controls["zones.record"][0]
    assert zones.visualItemRect(zones.topLevelItem(0)).height() == ROW_HEIGHT_PX
    centre: QLineEdit = page.controls["zones.centre"][0]
    image: QImage = centre.grab().toImage()
    assert any(image.pixelColor(x, y).lightness() < DARK_PIXEL_LIGHTNESS_MAX
        for y in range(PIXEL_INSET_PX, image.height() - PIXEL_INSET_PX)
        for x in range(PIXEL_INSET_PX, image.width() - PIXEL_INSET_PX))


def test_environment_readout_and_compact_swatch(
    make_window: Callable[[], MainWindow], environment_map: tuple[MapDocument, bytes], app: QApplication,
) -> None:
    window: MainWindow = make_window()
    window.show_document(environment_map[0])
    window.shell.tool_pane.select_page("environment")
    app.processEvents()
    page: ClassicPage = window.shell.tool_pane.pages["environment"]
    count: QLineEdit = page.controls["environment_available"][0]
    count.setText("88")
    image: QImage = count.grab().toImage()
    assert any(image.pixelColor(x, y).lightness() < DARK_PIXEL_LIGHTNESS_MAX
        for y in range(PIXEL_INSET_PX, image.height() - PIXEL_INSET_PX)
        for x in range(PIXEL_INSET_PX, image.width() - PIXEL_INSET_PX))
    field: ClassicField = next(row.control for row in page.rows if row.spec.widget_id == "field:env.sun_ambient")
    assert field.swatch is not None
    field.swatch.set_binding_value((1., 0., 0.))
    image = field.swatch.grab().toImage()
    assert image.pixelColor(PIXEL_INSET_PX, PIXEL_INSET_PX) == QColor("red")


def test_cinematic_editor_opaque_over_strip_and_wrapped_tabs(cinematic_window: MainWindow, app: QApplication) -> None:
    page: ClassicPage = cinematic_window.shell.tool_pane.pages["cinematics"]
    host: CinematicTracks = page.controls["cinematics.slot"][0]
    app.processEvents()
    assert page.groups[""].isHidden()
    assert host.template_page.autoFillBackground()
    assert host.template_page.width() == CAMERA_EDITOR_WIDTH_PX
    image: QImage = host.template_page.grab().toImage()
    assert image.pixelColor(0, image.height() // 2) != QColor("black")
    for index in range(host.tabs.count()):
        rectangle: QRect = host.tabs.tabRect(index)
        assert rectangle.height() >= host.tabs.fontMetrics().height()
        if app.platformName() == "windows":
            assert host.tabs.fontMetrics().horizontalAdvance(host.tabs.tabText(index)) <= rectangle.width()
    assert not host.tabs.grab().isNull()
    strip: VerticalKeyStrip = page.controls["cinematic_key_strip"][0]
    strip.set_range(0, TEST_TIMELINE_END_FRAME)
    strip.set_keys([0], QColor("green"))
    strip.set_frame(TEST_INTERIOR_FRAME)
    grabbed: QImage = strip.grab().toImage()
    middle_px: int = grabbed.width() // 2
    marker_top_px: int = round(KEY_STRIP_BEVEL_PX * grabbed.devicePixelRatio())
    assert grabbed.pixelColor(middle_px, 0) != QColor("green")
    assert grabbed.pixelColor(middle_px, marker_top_px) == QColor("green")


def test_texture_selection_surrounds_cell_gutter(
    make_window: Callable[[], MainWindow], settings_map: tuple[MapDocument, bytes], app: QApplication,
) -> None:
    window: MainWindow = make_window()
    window.show_document(settings_map[0])
    window.shell.tool_pane.select_page("texture")
    app.processEvents()
    page: ClassicPage = window.shell.tool_pane.pages["texture"]
    grid: SlotGrid = page.controls["texture.slot"][0]
    thumbnail: QImage = QImage(TEXTURE_CELL_WIDTH_PX, TEXTURE_CELL_HEIGHT_PX, QImage.Format.Format_RGB32)
    thumbnail.fill(QColor("red"))
    grid.loader.images[grid.texture_name(0)] = thumbnail
    grid.setCurrentIndex(grid.model().index(0, 0))
    grabbed: QImage = grid.viewport().grab().toImage()
    scale_ratio: float = grabbed.devicePixelRatio()
    right_edge_px: int = round((TEXTURE_CELL_WIDTH_PX - 1) * scale_ratio)
    middle_px: int = round(TEXTURE_CELL_HEIGHT_PX / 2 * scale_ratio)
    assert grabbed.pixelColor(right_edge_px, middle_px) == QColor("#7fff7f")


def test_water_sky_swatch_has_plain_face(
    make_window: Callable[[], MainWindow], environment_map: tuple[MapDocument, bytes], app: QApplication,
) -> None:
    window: MainWindow = make_window()
    window.show_document(environment_map[0])
    window.shell.tool_pane.select_page("water")
    app.processEvents()
    page: ClassicPage = window.shell.tool_pane.pages["water"]
    field: ClassicField = next(row.control for row in page.rows if row.spec.widget_id == "field:env.water_sky_color")
    assert field.swatch is not None
    field.swatch.set_binding_value((1., 0., 0.))
    grabbed: QImage = field.swatch.grab().toImage()
    assert grabbed.pixelColor(0, 0) == QColor("#f0f0f0")
    assert grabbed.pixelColor(PIXEL_INSET_PX, PIXEL_INSET_PX) == QColor("red")
