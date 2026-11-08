"""LF11 pane geometry and grab checks exercise Legacy under both Qt platforms.
Window fixtures isolate settings; no native scene tests or Modern styling live here.
"""

from collections.abc import Callable

import pytest

from PySide6.QtCore import QPoint, QRect, Qt
from PySide6.QtGui import QColor, QImage
from PySide6.QtWidgets import QApplication, QLabel, QWidget

from tededit.document import MapDocument
from tededit.ui.classic.cinematic import CinematicTracks, VerticalTimeline
from tededit.ui.classic.field_row import ClassicField
from tededit.ui.classic.object_tree import ObjectTypeTree
from tededit.ui.classic.page_editors import ClassicObjectProperties, ZoneList
from tededit.ui.classic.pane import ClassicPage
from tededit.ui.classic.slot_grid import SlotGrid
from tededit.ui.main_window import MainWindow
from test_ui_legacy_fidelity_lf10_pane import app  # noqa: F401
from test_ui_shells import fake_3d, make_window, settings_map  # noqa: F401
from test_features import feature_map  # noqa: F401
from test_environments import environment_map  # noqa: F401
from test_ui_classic_cinematic import cinematic_window  # noqa: F401

CAPTURE_SCALE_RATIO = 1.5
HINT_VALUE_WIDTH_PX = round(80 / CAPTURE_SCALE_RATIO)
TAB_LEFT_PX = round(68 / CAPTURE_SCALE_RATIO)
TAB_WIDTH_PX = round(206 / CAPTURE_SCALE_RATIO)
TARGET_TEXT_CAPTURE_WIDTH_PX = 53
TARGET_TEXT_WIDTH_TOLERANCE_PX = 2
PIXEL_INSET_PX = 4
THUMBNAIL_TEST_SIZE_PX = 32
BLACK_INK_MAX = 32
GLYPH_CAPTURE_HEIGHT_PX = 16
FAINT_FRAME_MIN_LIGHTNESS = 200
THUMBNAIL_LEFT_CAPTURE_PX = 4
THUMBNAIL_RIGHT_CAPTURE_PX = 44
THUMBNAIL_MIDDLE_CAPTURE_PX = 20
BRUSH_CAPTURE_INK_COUNT = 432
BRUSH_CAPTURE_WIDTH_PX = 28
BRUSH_CAPTURE_HEIGHT_PX = 32


def test_texture_outline_does_not_cover_thumbnail_edges(
    make_window: Callable[[], MainWindow], settings_map: tuple[MapDocument, bytes], app: QApplication,
) -> None:
    window: MainWindow = make_window()
    window.show_document(settings_map[0])
    window.shell.tool_pane.select_page("texture")
    app.processEvents()
    page: ClassicPage = window.shell.tool_pane.pages["texture"]
    grid: SlotGrid = page.controls["texture.slot"][0]
    thumbnail: QImage = QImage(THUMBNAIL_TEST_SIZE_PX, THUMBNAIL_TEST_SIZE_PX, QImage.Format.Format_RGB32)
    thumbnail.fill(QColor("red"))
    grid.loader.images[grid.texture_name(0)] = thumbnail
    grid.setCurrentIndex(grid.model().index(0, 0))
    grab: QImage = grid.viewport().grab().toImage()
    scale_ratio: float = grab.devicePixelRatio()
    left_px: int = round(THUMBNAIL_LEFT_CAPTURE_PX / CAPTURE_SCALE_RATIO * scale_ratio)
    right_px: int = round(THUMBNAIL_RIGHT_CAPTURE_PX / CAPTURE_SCALE_RATIO * scale_ratio) - 1
    middle_px: int = round(THUMBNAIL_MIDDLE_CAPTURE_PX / CAPTURE_SCALE_RATIO * scale_ratio)
    assert grab.pixelColor(left_px, middle_px) == QColor("red")
    assert grab.pixelColor(right_px, middle_px) == QColor("red")
    assert grab.pixelColor(0, middle_px) == QColor("#7fff7f")


def test_object_heading_grab_keeps_descenders_and_readout_has_complete_faint_frame(
    make_window: Callable[[], MainWindow], settings_map: tuple[MapDocument, bytes], app: QApplication,
) -> None:
    window: MainWindow = make_window()
    window.show_document(settings_map[0])
    window.shell.tool_pane.select_page("objects")
    app.processEvents()
    page: ClassicPage = window.shell.tool_pane.pages["objects"]
    tree: ObjectTypeTree = page.controls["objects.placement_type"][0]
    heading: QImage = tree.header().grab().toImage()
    if app.platformName() == "windows":
        ink_rows: list[int] = [y for y in range(heading.height())
            if any(heading.pixelColor(x, y).lightness() < BLACK_INK_MAX for x in range(heading.width()))]
        assert max(ink_rows) - min(ink_rows) + 1 >= GLYPH_CAPTURE_HEIGHT_PX
    properties: ClassicObjectProperties = page.controls["objects.properties"][0]
    readout: QImage = properties.type_name.grab().toImage()
    assert readout.pixelColor(readout.width() // 2, readout.height() - 1).lightness() >= FAINT_FRAME_MIN_LIGHTNESS
    assert readout.pixelColor(readout.width() - 1, readout.height() // 2).lightness() >= FAINT_FRAME_MIN_LIGHTNESS


def test_hint_value_column_has_its_own_visible_boundary(
    make_window: Callable[[], MainWindow], feature_map: tuple[MapDocument, bytes], app: QApplication,
) -> None:
    window: MainWindow = make_window()
    window.show_document(feature_map[0])
    window.shell.tool_pane.select_page("zones")
    page: ClassicPage = window.shell.tool_pane.pages["zones"]
    hints: ZoneList = page.controls["zones.hints"][0]
    assert not hints.header().stretchLastSection()
    assert hints.columnWidth(1) == HINT_VALUE_WIDTH_PX
    assert not hints.header().grab().isNull()


def test_swatch_has_no_colour_outside_lower_or_right_bevel(
    make_window: Callable[[], MainWindow], environment_map: tuple[MapDocument, bytes], app: QApplication,
) -> None:
    window: MainWindow = make_window()
    window.show_document(environment_map[0])
    window.shell.tool_pane.select_page("environment")
    page: ClassicPage = window.shell.tool_pane.pages["environment"]
    field: ClassicField = next(row.control for row in page.rows if row.spec.widget_id == "field:env.sun_ambient")
    assert field.swatch is not None
    field.swatch.set_binding_value((1., 0., 0.))
    grab: QImage = field.swatch.grab().toImage()
    assert grab.pixelColor(grab.width() // 2, grab.height() - 1) == QColor("white")
    assert grab.pixelColor(grab.width() - 1, grab.height() // 2) == QColor("white")
    assert grab.pixelColor(PIXEL_INSET_PX, PIXEL_INSET_PX) == QColor("red")


def test_cinematic_faces_seams_and_frame_caption_stacking(cinematic_window: MainWindow, app: QApplication) -> None:
    page: ClassicPage = cinematic_window.shell.tool_pane.pages["cinematics"]
    host: CinematicTracks = page.controls["cinematics.slot"][0]
    app.processEvents()
    assert host.tabs.x() == TAB_LEFT_PX
    assert host.tabs.width() == TAB_WIDTH_PX
    assert host.template_page.x() == TAB_LEFT_PX
    row_right_edges: dict[int, int] = {}
    for index in range(host.tabs.count()):
        rectangle: QRect = host.tabs.tabRect(index)
        row_right_edges[rectangle.top()] = max(row_right_edges.get(rectangle.top(), 0), rectangle.right() + 1)
    assert set(row_right_edges.values()) == {host.tabs.width()}
    for label in page.widget().findChildren(QLabel, options=Qt.FindChildOption.FindDirectChildrenOnly):
        if label.text() in ("Start Frame", "End Frame"):
            point: QPoint = label.geometry().center()
            assert page.widget().childAt(point) is label
    grab: QImage = host.tabs.grab().toImage()
    inactive: QPoint = host.tabs.tabRect(3).topLeft() + QPoint(PIXEL_INSET_PX, PIXEL_INSET_PX)
    scale_ratio: float = grab.devicePixelRatio()
    assert grab.pixelColor(round(inactive.x() * scale_ratio), round(inactive.y() * scale_ratio)) == QColor("#f3f3f3")
    if app.platformName() == "windows":
        target: QRect = host.tabs.tabRect(1)
        ink_columns: list[int] = [x for x in range(round(target.left() * scale_ratio), round((target.right() + 1) * scale_ratio))
            if any(grab.pixelColor(x, y).lightness() < BLACK_INK_MAX
                for y in range(round(target.top() * scale_ratio), round((target.bottom() + 1) * scale_ratio)))]
        width_px: int = max(ink_columns) - min(ink_columns) + 1
        assert abs(width_px - TARGET_TEXT_CAPTURE_WIDTH_PX) <= TARGET_TEXT_WIDTH_TOLERANCE_PX
    timeline: VerticalTimeline = page.controls["cinematics.frame"][0]
    timeline.setValue(timeline.minimum())
    strip: QWidget = page.controls["cinematic_key_strip"][0]
    assert timeline.y() + timeline.thumb_rectangle().top() > strip.y()
    assert not timeline.grab().isNull()


def test_brush_bitmap_retains_exact_capture_pixel_footprint(
    make_window: Callable[[], MainWindow], settings_map: tuple[MapDocument, bytes], app: QApplication,
) -> None:
    window: MainWindow = make_window()
    window.show_document(settings_map[0])
    window.shell.tool_pane.select_page("height")
    page: ClassicPage = window.shell.tool_pane.pages["height"]
    grab: QImage = page.brush_glyphs[0].grab().toImage()
    if grab.devicePixelRatio() != CAPTURE_SCALE_RATIO:
        pytest.skip("Exact brush bitmap checks require the 150-percent capture scale")
    ink: list[tuple[int, int]] = [(x, y) for y in range(grab.height()) for x in range(grab.width())
        if grab.pixelColor(x, y) == QColor("black")]
    assert len(ink) == BRUSH_CAPTURE_INK_COUNT
    assert max(x for x, _y in ink) - min(x for x, _y in ink) + 1 == BRUSH_CAPTURE_WIDTH_PX
    assert max(y for _x, y in ink) - min(y for _x, y in ink) + 1 == BRUSH_CAPTURE_HEIGHT_PX
