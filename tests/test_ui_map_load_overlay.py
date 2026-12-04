"""Offscreen map-load overlay tests with manually delivered map tasks."""

from collections.abc import Callable
from types import SimpleNamespace

import pytest
from PySide6.QtCore import QEvent, QPointF, Qt, Signal
from PySide6.QtGui import QMouseEvent
from PySide6.QtTest import QSignalSpy, QTest
from PySide6.QtWidgets import QApplication, QPushButton, QWidget

from tededit.brushes import Brush
from tededit.document import MapDocument
from tededit.ui import main_window
from tededit.ui.main_window import MainWindow
from tededit.ui.shells.right_panel import BUILT_UNDER_MAP_LOAD_OVERLAY, RightPanel
from tededit.ui.view_host import MapLoadOverlay, WORKSPACE_2D, WORKSPACE_3D
from test_ui_interface_switch import switch
from test_ui_shells import FakeTerrainView, app, fake_3d, make_map, make_window, run_until  # noqa: F401

TEST_MAP_GRID_VERTICES = 14
TEST_OVERLAY_CAP_MS = 40
PAST_TEST_OVERLAY_CAP_MS = 100
LOAD_TASKS = ("textures", "object_assets")
TEST_BRUSH = Brush(radius=40, strength=20)


class UploadingTerrainView(FakeTerrainView):
    # The test emits when it drains uploads, through MainWindow's real listener.
    objects_uploaded = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.has_pending_uploads = False
        self.mouse_presses = 0

    def uploads_pending(self) -> bool:
        return self.has_pending_uploads

    def mousePressEvent(self, event: QMouseEvent) -> None:
        self.mouse_presses += 1
        event.accept()


@pytest.fixture
def loading_window(make_window: Callable[[], MainWindow], monkeypatch: pytest.MonkeyPatch) -> MainWindow:
    monkeypatch.setattr(main_window, "create_terrain_view", UploadingTerrainView)
    monkeypatch.setattr(main_window, "map_load_pool", lambda: SimpleNamespace(
        start=lambda task: None, tryTake=lambda task: True))
    window: MainWindow = make_window()
    window.view_host.show_workspace(WORKSPACE_3D)

    def queue_map_tasks() -> None:
        for family in LOAD_TASKS:
            key: tuple[str, int, int] = (family, window.game_generation, window._map_generation)
            if key not in window._tasks:
                window._start_task(key, lambda: None, at_once=True)

    monkeypatch.setattr(window, "_request_feature_textures", queue_map_tasks)
    return window


def press(view: QWidget) -> None:
    pos: QPointF = QPointF(view.rect().center())
    QApplication.sendEvent(view, QMouseEvent(
        QEvent.Type.MouseButtonPress, pos, QPointF(view.mapToGlobal(pos.toPoint())),
        Qt.MouseButton.LeftButton, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier,
    ))


@pytest.mark.parametrize("interface", ["legacy", "modern"])
def test_open_blocks_only_the_map_and_tracks_progress(
    loading_window: MainWindow, make_map: Callable[..., tuple[MapDocument, bytes]],
    app: QApplication, interface: str,
) -> None:
    window: MainWindow = loading_window
    if interface == "modern":
        assert switch(window, app, "modern") == (True, "")
    document, _ = make_map(TEST_MAP_GRID_VERTICES, TEST_MAP_GRID_VERTICES)
    assert window.open_map(document.path)
    overlay: MapLoadOverlay = window.view_host.map_load_overlay
    assert overlay.isVisible()
    assert overlay.geometry() == overlay.parentWidget().contentsRect()
    assert overlay.title.text() == "Loading map…"
    assert overlay.progress.text() == window.progress.text() == "Loading terrain textures…"

    terrain: UploadingTerrainView = window.view_host.widget_3d()
    press(terrain)
    assert terrain.mouse_presses == 0
    button: QPushButton = QPushButton("Outside the map", window.statusBar())
    window.statusBar().addPermanentWidget(button)
    clicked: QSignalSpy = QSignalSpy(button.clicked)
    QTest.mouseClick(button, Qt.MouseButton.LeftButton)
    assert clicked.count() == 1

    window.view_host.show_workspace(WORKSPACE_2D)
    assert overlay.isVisible()
    assert overlay.parentWidget().childAt(overlay.geometry().topLeft()) is overlay
    window.view.set_brush(TEST_BRUSH)
    strokes: QSignalSpy = QSignalSpy(window.view.stroke_started)
    selection: tuple[int, ...] = window.session.selection
    press(window.view.viewport())
    assert strokes.count() == 0
    assert window.session.selection == selection

    generation: tuple[int, int] = (window.game_generation, window._map_generation)
    window._task_finished(("textures", *generation), None)
    assert overlay.progress.text() == window.progress.text() == "Loading map objects…"
    window._task_finished(("object_assets", *generation), None)
    assert not overlay.isVisible()
    press(window.view.viewport())
    assert strokes.count() == 1


@pytest.mark.parametrize("finish", ["uploads", "workspace", "renderer"])
def test_overlay_waits_while_uploads_are_pending(
    loading_window: MainWindow, make_map: Callable[..., tuple[MapDocument, bytes]],
    finish: str,
) -> None:
    window: MainWindow = loading_window
    document, _ = make_map(TEST_MAP_GRID_VERTICES, TEST_MAP_GRID_VERTICES)
    assert window.open_map(document.path)
    terrain: UploadingTerrainView = window.view_host.widget_3d()
    terrain.has_pending_uploads = True
    for family in LOAD_TASKS:
        window._task_finished((family, window.game_generation, window._map_generation), None)
    overlay: MapLoadOverlay = window.view_host.map_load_overlay
    assert window._map_loading() and overlay.isVisible()
    if finish == "uploads":
        terrain.has_pending_uploads = False
        terrain.objects_uploaded.emit()
    elif finish == "workspace":
        window.view_host.show_workspace(WORKSPACE_2D)
    else:
        window.set_terrain_renderer("OpenGL")
    assert not window._map_loading() and not overlay.isVisible()


def test_overlay_times_out_during_a_load(
    loading_window: MainWindow, make_map: Callable[..., tuple[MapDocument, bytes]],
    monkeypatch: pytest.MonkeyPatch, app: QApplication,
) -> None:
    monkeypatch.setattr(main_window, "MAP_LOAD_OVERLAY_MAX_MS", TEST_OVERLAY_CAP_MS)
    document, _ = make_map(TEST_MAP_GRID_VERTICES, TEST_MAP_GRID_VERTICES)
    assert loading_window.open_map(document.path)
    overlay: MapLoadOverlay = loading_window.view_host.map_load_overlay
    assert overlay.isVisible()
    run_until(app, overlay.isHidden)
    assert loading_window._map_loading()
    terrain: UploadingTerrainView = loading_window.view_host.widget_3d()
    press(terrain)
    assert terrain.mouse_presses == 1


def test_reopening_restarts_the_cap_and_close_releases_it(
    loading_window: MainWindow, make_map: Callable[..., tuple[MapDocument, bytes]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    window: MainWindow = loading_window
    document, _ = make_map(TEST_MAP_GRID_VERTICES, TEST_MAP_GRID_VERTICES)
    normal_cap_ms: int = main_window.MAP_LOAD_OVERLAY_MAX_MS
    monkeypatch.setattr(main_window, "MAP_LOAD_OVERLAY_MAX_MS", TEST_OVERLAY_CAP_MS)
    assert window.open_map(document.path)
    overlay: MapLoadOverlay = window.view_host.map_load_overlay
    assert overlay.isVisible()
    generation: int = window._map_generation
    monkeypatch.setattr(main_window, "MAP_LOAD_OVERLAY_MAX_MS", normal_cap_ms)
    assert window.open_map(document.path)
    assert window._map_generation != generation
    QTest.qWait(PAST_TEST_OVERLAY_CAP_MS)
    assert overlay.isVisible()
    assert window.close()
    assert overlay.isHidden() and not window._map_load_overlay_timer.isActive()


def test_revert_starts_overlay_and_game_change_clears_it(
    loading_window: MainWindow, make_map: Callable[..., tuple[MapDocument, bytes]],
) -> None:
    window: MainWindow = loading_window
    document, _ = make_map(TEST_MAP_GRID_VERTICES, TEST_MAP_GRID_VERTICES)
    window.show_document(document)
    overlay: MapLoadOverlay = window.view_host.map_load_overlay
    assert window._map_loading() and overlay.isHidden()
    assert window.revert_map()
    assert overlay.isVisible()
    window.set_game_folder(None)
    assert overlay.isHidden() and not window._map_load_overlay_timer.isActive()


def test_the_open_settles_before_the_overlay_lifts(
    loading_window: MainWindow, make_map: Callable[..., tuple[MapDocument, bytes]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The open's full sweep runs while map input is still held, not under
    the user's first gesture after it."""
    window: MainWindow = loading_window
    overlay_visible_at_settle: list[bool] = []
    real_settle: Callable[..., bool] = main_window.collector.settle

    def recording_settle(*, may_sweep: bool) -> bool:
        overlay_visible_at_settle.append(window.view_host.map_load_overlay.isVisible())
        return real_settle(may_sweep=may_sweep)

    monkeypatch.setattr(main_window.collector, "settle", recording_settle)
    document, _ = make_map(TEST_MAP_GRID_VERTICES, TEST_MAP_GRID_VERTICES)
    assert window.open_map(document.path)
    assert window._settle_timer.isActive()
    for family in LOAD_TASKS:
        window._task_finished((family, window.game_generation, window._map_generation), None)
    assert overlay_visible_at_settle == [True]
    assert window.view_host.map_load_overlay.isHidden() and not window._settle_timer.isActive()


def test_the_slow_pages_build_before_the_overlay_lifts(
    app: QApplication, loading_window: MainWindow, make_map: Callable[..., tuple[MapDocument, bytes]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Environment and Texture are built while map input is still held, not
    by the idle prebuild just after the overlay lifts."""
    window: MainWindow = loading_window
    assert switch(window, app, "modern") == (True, "")
    panel: RightPanel = window.shell.right_panel
    overlay_visible_at_build: dict[str, bool] = {}
    real_build: Callable[[str], QWidget] = panel._build_page

    def recording_build(controller_id: str) -> QWidget:
        overlay_visible_at_build.setdefault(controller_id, window.view_host.map_load_overlay.isVisible())
        return real_build(controller_id)

    monkeypatch.setattr(panel, "_build_page", recording_build)
    document, _ = make_map(TEST_MAP_GRID_VERTICES, TEST_MAP_GRID_VERTICES)
    assert window.open_map(document.path)
    for family in LOAD_TASKS:
        window._task_finished((family, window.game_generation, window._map_generation), None)
    assert all(overlay_visible_at_build[page] for page in BUILT_UNDER_MAP_LOAD_OVERLAY)
    assert window.view_host.map_load_overlay.isHidden()
