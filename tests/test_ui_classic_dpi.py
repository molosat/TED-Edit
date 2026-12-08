"""Visit every Classic page in isolated Qt processes at supported display scales.
At the default pane width every page shows whole, with no sideways scroll bar.
"""

from collections.abc import Callable
import os
from pathlib import Path
import subprocess
import sys

from PySide6.QtCore import QPoint
from PySide6.QtWidgets import (QAbstractScrollArea, QApplication, QGroupBox, QWidget)

from tededit.document import MapDocument
from tededit.controllers.base import ToolController
from tededit.cinematic import CinematicDocument, codec
from tededit.replay import ReplayDocument
from test_settings import settings_map  # noqa: F401

from tededit.ui.classic.cinematic import CinematicTracks
from tededit.ui.classic.pages import PAGES
from tededit.ui.classic.pane import ClassicPage, ToolPane
from tededit.ui.main_window import MainWindow
from tededit.ui.shells.legacy import DEFAULT_PANE_DOCK_WIDTH_PX
from test_ui_shells import app, fake_3d, make_window, make_map  # noqa: F401

SCALES = ("1", "1.25", "1.5")
CHILD_ENV = "TEDEDIT_CLASSIC_DPI_CHILD"
SUBPROCESS_TIMEOUT_SECONDS = 55
WIDTH_TOLERANCE_PX = 2
# The offscreen platform's built-in font draws every glyph 12 px wide, which
# overstates label widths; measure with the installed Windows fonts instead.
WINDOWS_FONT_DIR: Path = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts"


def assert_controls_fit(page: ClassicPage) -> None:
    viewport: QWidget = page.viewport()
    assert not page.horizontalScrollBar().isVisible(), page.spec.id
    assert page.widget().width() <= viewport.width(), (page.spec.id, page.widget().width(), viewport.width())
    for control in page.widget().findChildren(QWidget):
        if not control.isVisibleTo(page):
            continue
        # Tables, trees and slot grids own intentional scrolling of their cells.
        parent: QWidget | None = control.parentWidget()
        inside_item_view = False
        while parent is not None and parent is not page:
            if isinstance(parent, QAbstractScrollArea):
                inside_item_view = True
                break
            parent = parent.parentWidget()
        if inside_item_view:
            continue
        from tededit.ui.classic.template_tracks import CinematicTemplatePage
        if isinstance(control.parentWidget(), CinematicTemplatePage):
            # The original cinematic editor clips its lower template controls.
            continue
        assert control.parentWidget().rect().contains(control.geometry()), (
            page.spec.id, type(control).__name__, control.objectName(), control.geometry(), control.parentWidget().rect())
        left_px: int = control.mapTo(page.widget(), QPoint()).x()
        right_px: int = left_px + control.width()
        assert left_px >= 0 and right_px <= page.widget().width(), (
            page.spec.id, type(control).__name__, control.objectName(), left_px, right_px, viewport.width())


def assert_texture_modes_fit(window: MainWindow, app: QApplication) -> None:
    pane: ToolPane = window.shell.tool_pane
    for tool in ("Paint texture", "Paint passability"):
        pane.select_page("texture")
        window.controllers.session_controller.set("tool", tool)
        controller: ToolController = window.controllers.texture if tool == "Paint texture" else window.controllers.passability
        for choice in controller.choices("mode"):
            controller.set("mode", choice.value)
            app.processEvents()
            assert_controls_fit(pane.pages[pane.current_page_id])


def test_pages_fit_at_100_125_150(
    make_window: Callable[[], MainWindow], app: QApplication, tmp_path: Path,
    settings_map: tuple[MapDocument, bytes],
) -> None:
    if os.environ.get(CHILD_ENV) != "1":
        for scale in SCALES:
            environment: dict[str, str] = dict(os.environ, QT_SCALE_FACTOR=scale, QT_QPA_PLATFORM="offscreen")
            environment[CHILD_ENV] = "1"
            environment["QT_QPA_FONTDIR"] = str(WINDOWS_FONT_DIR)
            result: subprocess.CompletedProcess[str] = subprocess.run(
                [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", __file__,
                 "--basetemp", str(tmp_path / ("scale-" + scale))],
                env=environment, capture_output=True, text=True, timeout=SUBPROCESS_TIMEOUT_SECONDS)
            assert result.returncode == 0, scale + "\n" + result.stdout + result.stderr
        return
    window: MainWindow = make_window()
    window.show_document(settings_map[0])
    window.session.set_document("cinematic", CinematicDocument(codec().new_tec()))
    window.session.set_document("replay", ReplayDocument.new("synthetic.ted"))
    pane: ToolPane = window.shell.tool_pane
    for spec in PAGES:
        pane.select_page(spec.id)
        app.processEvents()
        page: ClassicPage = pane.pages[spec.id]
        assert abs(pane.width() - DEFAULT_PANE_DOCK_WIDTH_PX) <= WIDTH_TOLERANCE_PX, spec.id
        assert_controls_fit(page)
        for group in page.findChildren(QGroupBox):
            if group.isCheckable():
                group.setChecked(True)
        app.processEvents()
        assert_controls_fit(page)
        for host in page.findChildren(CinematicTracks):
            for index in range(host.tabs.count()):
                host.tabs.setCurrentIndex(index)
                app.processEvents()
                assert_controls_fit(page)

        if spec.id == "height":
            for tool in spec.tools:
                window.controllers.session_controller.set("tool", tool)
                app.processEvents()
                assert_controls_fit(pane.pages[pane.current_page_id])
        if spec.id == "objects":
            for choice in window.controllers.objects.choices("mode"):
                window.controllers.objects.set("mode", choice.value)
                app.processEvents()
                assert_controls_fit(page)
        if spec.id == "texture":
            assert_texture_modes_fit(window, app)
