"""LF13 pane contracts retain clipping, white headers and cinematic stacking.
Pixel assertions under windowsvista are owned by the LF13 native-style suite.
"""

from collections.abc import Callable

from PySide6.QtCore import QPoint, QRect, Qt
from PySide6.QtGui import QColor, QImage
from PySide6.QtWidgets import QApplication, QHeaderView, QLabel, QRadioButton, QWidget

from tededit.document import MapDocument
from tededit.ui.classic.cinematic import CinematicTracks, VerticalTimeline
from tededit.ui.classic.object_tree import ObjectTypeTree
from tededit.ui.classic.pane import ClassicPage
from tededit.ui.classic.template_layout import TIMELINE_THUMB_HEIGHT_PX, TIMELINE_THUMB_WIDTH_PX
from tededit.ui.main_window import MainWindow
from test_ui_shells import app, fake_3d, make_window, settings_map  # noqa: F401
from test_ui_classic_cinematic import cinematic_window  # noqa: F401

HEADER_SAMPLE_INSET_PX = 2
OBJECT_LIST_VISIBLE_WIDTH_PX = 17


def test_object_tree_uses_entire_column_and_clips_without_dots(
    make_window: Callable[[], MainWindow], settings_map: tuple[MapDocument, bytes], app: QApplication,
) -> None:
    window: MainWindow = make_window()
    window.show_document(settings_map[0])
    window.shell.tool_pane.select_page("objects")
    app.processEvents()
    page: ClassicPage = window.shell.tool_pane.pages["objects"]
    tree: ObjectTypeTree = page.controls["objects.placement_type"][0]
    assert tree.textElideMode() == Qt.TextElideMode.ElideNone
    assert tree.header().sectionResizeMode(0) == QHeaderView.ResizeMode.Stretch
    assert tree.columnWidth(0) == tree.viewport().width()
    heading: QImage = tree.header().grab().toImage()
    assert heading.pixelColor(heading.width() - HEADER_SAMPLE_INSET_PX, HEADER_SAMPLE_INSET_PX) == QColor("white")


def test_cinematic_tabs_overlap_strip_and_frame_statics(
    cinematic_window: MainWindow, app: QApplication,
) -> None:
    page: ClassicPage = cinematic_window.shell.tool_pane.pages["cinematics"]
    host: CinematicTracks = page.controls["cinematics.slot"][0]
    strip: QWidget = page.controls["cinematic_key_strip"][0]
    app.processEvents()
    tab_area: QRect = QRect(host.tabs.mapTo(page.widget(), QPoint()), host.tabs.size())
    assert tab_area.intersects(strip.geometry())
    for label in page.widget().findChildren(QLabel, options=Qt.FindChildOption.FindDirectChildrenOnly):
        if label.text() in ("Start Frame", "End Frame"):
            assert label.geometry().bottom() > tab_area.top()
            assert page.widget().childAt(label.geometry().center()) is label
    timeline: VerticalTimeline = page.controls["cinematics.frame"][0]
    assert timeline.thumb_rectangle().width() == TIMELINE_THUMB_WIDTH_PX
    assert timeline.thumb_rectangle().height() == TIMELINE_THUMB_HEIGHT_PX


def test_object_list_caption_has_a_visible_text_budget(
    make_window: Callable[[], MainWindow], settings_map: tuple[MapDocument, bytes], app: QApplication,
) -> None:
    window: MainWindow = make_window()
    window.show_document(settings_map[0])
    window.shell.tool_pane.select_page("objects")
    app.processEvents()
    page: ClassicPage = window.shell.tool_pane.pages["objects"]
    radio: QRadioButton = next(radio for radio in page.findChildren(QRadioButton) if radio.text() == "List")
    assert radio.visibleRegion().boundingRect().width() >= OBJECT_LIST_VISIBLE_WIDTH_PX
