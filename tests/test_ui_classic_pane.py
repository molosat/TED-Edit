"""Classic pane structure, lazy construction and tool routing.

These offscreen checks exercise the shared session without editing a map.
"""

from collections.abc import Callable

import pytest

from PySide6.QtCore import QCoreApplication, QEvent, Qt
from PySide6.QtWidgets import QApplication, QDockWidget, QDoubleSpinBox, QGroupBox, QStackedWidget

from tededit.document import MapDocument
from tededit.ui.classic.lazy_dock import LazyDock
from tededit.ui.classic.pages import PAGES, PAGE_BY_ID, Group, Page
from tededit.ui.classic.pane import ClassicPage, PageRow, ToolPane
from tededit.ui.main_window import MainWindow
from tededit.ui.shells.legacy import DEFAULT_PANE_DOCK_WIDTH_PX
from test_features import fx
from test_ui_shells import app, fake_3d, make_map, make_window, map_window  # noqa: F401

RESIZED_PANE_WIDTH_PX = 340
WIDTH_TOLERANCE_PX = 2
TEXTURE_RADIUS_WORLD_UNITS = 123.0
HEIGHT_RADIUS_WORLD_UNITS = 234.0
PASSABILITY_RADIUS_WORLD_UNITS = 456.0


def test_pane_is_a_titleless_fixed_left_dock(make_window: Callable[[], MainWindow]) -> None:
    window: MainWindow = make_window()
    pane: ToolPane = window.shell.tool_pane
    assert pane.objectName() == "toolPaneDock"
    assert pane.windowTitle() == "Tool pane"
    assert pane.features() == QDockWidget.DockWidgetFeature.NoDockWidgetFeatures
    assert pane.allowedAreas() == Qt.DockWidgetArea.LeftDockWidgetArea
    assert window.dockWidgetArea(pane) == Qt.DockWidgetArea.LeftDockWidgetArea
    assert pane.titleBarWidget() is not None
    assert pane.titleBarWidget().children() == []
    assert isinstance(pane.widget(), QStackedWidget)
    assert pane.stack.count() == len(PAGES)
    assert not pane.isFloating()


def test_original_pane_width_and_resizable_width_persists(
    make_window: Callable[[], MainWindow], app: QApplication,
) -> None:
    window: MainWindow = make_window()
    pane: ToolPane = window.shell.tool_pane
    assert abs(pane.width() - DEFAULT_PANE_DOCK_WIDTH_PX) <= WIDTH_TOLERANCE_PX
    window.resizeDocks([pane], [RESIZED_PANE_WIDTH_PX], Qt.Orientation.Horizontal)
    app.processEvents()
    dragged_width_px: int = pane.width()
    assert abs(dragged_width_px - RESIZED_PANE_WIDTH_PX) <= WIDTH_TOLERANCE_PX
    for page_id in ("texture", "height", "water", "objects"):
        pane.page_actions[page_id].trigger()
        app.processEvents()
        assert pane.width() == dragged_width_px
    window._save_layout()
    reopened: MainWindow = make_window()
    assert abs(reopened.shell.tool_pane.width() - dragged_width_px) <= WIDTH_TOLERANCE_PX


def test_page_follows_tool_and_tool_follows_page(map_window: MainWindow, app: QApplication) -> None:
    window: MainWindow = map_window
    pane: ToolPane = window.shell.tool_pane
    for spec in PAGES:
        pane.page_actions[spec.id].trigger()
        app.processEvents()
        assert pane.current_page_id == spec.id
        assert window.controllers.tool() in spec.tools
        assert pane.stack.currentWidget() is pane.pages[spec.id]
        assert pane.page_actions[spec.id].isChecked()
    for tool, expected_page in (("Noise", "height"), ("Select", "objects"), ("Decals", "decals")):
        assert window.controllers.session_controller.set("tool", tool)
        app.processEvents()
        assert pane.current_page_id == expected_page
    pane.page_actions["height"].trigger()
    assert window.controllers.tool() == "Noise"


def test_shared_tools_keep_the_current_page(map_window: MainWindow) -> None:
    window: MainWindow = map_window
    pane: ToolPane = window.shell.tool_pane
    for page_id in ("texture", "height", "water"):
        pane.page_actions[page_id].trigger()
        window.controllers.session_controller.set("tool", "Measure")
        assert pane.current_page_id == page_id
    for page_id in ("texture", "height"):
        pane.page_actions[page_id].trigger()
        window.controllers.session_controller.set("tool", "Paint passability")
        assert pane.current_page_id == page_id
    pane.page_actions["objects"].trigger()
    window.controllers.session_controller.set("tool", "Paint passability")
    assert pane.current_page_id == "texture"
    pane.page_actions["objects"].trigger()
    window.controllers.session_controller.set("tool", "Measure")
    assert pane.current_page_id == "height"


def test_page_shows_only_its_tool(map_window: MainWindow, app: QApplication) -> None:
    window: MainWindow = map_window
    pane: ToolPane = window.shell.tool_pane
    for spec in PAGES:
        pane.page_actions[spec.id].trigger()
        app.processEvents()
    for spec in PAGES:
        pane.page_actions[spec.id].trigger()
        app.processEvents()
        visible_pages: list[str] = [page_id for page_id, page in pane.pages.items() if page.isVisibleTo(window)]
        assert visible_pages == [spec.id]
        assert pane.stack.currentWidget().spec is spec


def test_show_when_hides_rows_read_only_rows_stay_visible(map_window: MainWindow, app: QApplication) -> None:
    window: MainWindow = map_window
    pane: ToolPane = window.shell.tool_pane
    window.controllers.session_controller.set("tool", "Set height")
    page: ClassicPage = pane.pages["height"]
    target: PageRow = next(row for row in page.rows if row.key == "height.target")
    code: PageRow = next(row for row in page.rows if row.key == "passability.code")
    assert target.control.isVisibleTo(window)
    window.controllers.session_controller.set("tool", "Raise")
    app.processEvents()
    assert target.control.isHidden()
    intensity: PageRow = next(row for row in page.rows if row.key == "height.strength")
    assert intensity.control.isVisibleTo(window)
    assert target.label is intensity.label and target.label.buddy() is intensity.control
    assert code.control.isVisibleTo(window) and not code.control.isEnabled()
    assert code.control.toolTip()
    app.processEvents()
    image: PageRow = next(row for row in page.rows if row.key == "height.tip_enabled")
    assert image.control.isHidden() and image.label.isHidden()


def test_bind_by_tool_shows_the_current_tools_widget(map_window: MainWindow, app: QApplication) -> None:
    window: MainWindow = map_window
    pane: ToolPane = window.shell.tool_pane
    window.controllers.texture.set("radius", TEXTURE_RADIUS_WORLD_UNITS)
    window.controllers.height.set("radius", HEIGHT_RADIUS_WORLD_UNITS)
    window.controllers.passability.set("radius", PASSABILITY_RADIUS_WORLD_UNITS)
    for page_id, own_tool, own_key in (("texture", "Paint texture", "texture.radius"), ("height", "Raise", "height.radius")):
        pane.page_actions[page_id].trigger()
        window.controllers.session_controller.set("tool", own_tool)
        page: ClassicPage = pane.pages[page_id]
        own_radius = page.controls[own_key][0]
        passability_radius = page.controls["passability.radius"][0]
        assert isinstance(own_radius, QDoubleSpinBox)
        assert isinstance(passability_radius, QDoubleSpinBox)
        own_value: float = window.controllers.by_id(own_key.split(".")[0]).get("radius")
        passability_value: float = window.controllers.passability.get("radius")
        assert own_radius.isVisibleTo(window) and passability_radius.isHidden()
        window.controllers.session_controller.set("tool", "Paint passability")
        app.processEvents()
        assert own_radius.isHidden() and passability_radius.isVisibleTo(window)
        assert own_radius.value() == own_value
        assert passability_radius.value() == passability_value
        assert window.controllers.by_id(own_key.split(".")[0]).get("radius") == own_value


def test_space_map_disables_land_pages_with_reasons(make_window: Callable[[], MainWindow], app: QApplication) -> None:
    window: MainWindow = make_window()
    document: MapDocument = MapDocument.from_bytes(fx.space_map(), "space.ted")
    window.show_document(document)
    app.processEvents()
    pane: ToolPane = window.shell.tool_pane
    tool: str = window.controllers.tool()
    for spec in PAGES:
        action = pane.page_actions[spec.id]
        assert action.isEnabled() == (not spec.land_only)
        if spec.land_only:
            assert action.toolTip() and action.statusTip()
            assert not pane.select_page(spec.id)
            assert window.controllers.tool() == tool
    assert pane.current_page_id in {spec.id for spec in PAGES if tool in spec.tools}
    for page_id in ("environment", "objects", "cinematics"):
        assert pane.select_page(page_id)
        assert pane.current_page_id == page_id


def test_page_switch_never_edits_or_dirties(map_window: MainWindow, app: QApplication) -> None:
    window: MainWindow = map_window
    document: MapDocument = window.document
    before: bytes = document.preview_bytes
    dirty: bool = document.dirty
    pane: ToolPane = window.shell.tool_pane
    for spec in PAGES:
        pane.page_actions[spec.id].trigger()
        page: ClassicPage = pane.pages[spec.id]
        for group in page.groups.values():
            if group.isCheckable():
                group.setChecked(True)
        app.processEvents()
        assert document.preview_bytes == before
        assert document.dirty == dirty
    assert window.shell.validate_pending() is None
    assert document.preview_bytes == before and document.dirty == dirty


def test_pages_build_lazily(make_window: Callable[[], MainWindow], app: QApplication) -> None:
    window: MainWindow = make_window()
    pane: ToolPane = window.shell.tool_pane
    assert set(pane.pages) == {pane.current_page_id}
    lazy_docks: dict[str, LazyDock] = {
        name: dock for name, dock in window.shell.docks.items() if isinstance(dock, LazyDock)
    }
    assert lazy_docks and all(not dock.is_built for dock in lazy_docks.values())
    old_pages: set[str] = set(pane.pages)
    pane.page_actions["texture"].trigger()
    app.processEvents()
    assert set(pane.pages) == old_pages | {"texture"}
    pane.page_actions["height"].trigger()
    app.processEvents()
    assert set(pane.pages) == old_pages | {"texture", "height"}
    assert all(not dock.is_built for dock in lazy_docks.values())
    tools: LazyDock = lazy_docks["tools"]
    tools.toggleViewAction().trigger()
    app.processEvents()
    assert tools.is_built and tools.body_dock is not None
    assert tools.isVisibleTo(window) and tools.windowTitle() == "Tool list"
    assert set(PAGE_BY_ID["height"].tools) - {"Measure"} <= set(tools.buttons)
    assert all(not dock.is_built for name, dock in lazy_docks.items() if name != "tools")


def test_failed_page_build_releases_bindings_and_can_retry(
    map_window: MainWindow, monkeypatch: pytest.MonkeyPatch,
) -> None:
    pane: ToolPane = map_window.shell.tool_pane
    binder = map_window.shell.binder
    bindings_before: int = len(binder._bindings)
    scopes_before: int = len(binder._scopes)
    build_group: Callable[[ClassicPage, Group], None] = ClassicPage._build_group

    def fail_after_materials(page: ClassicPage, group: Group) -> None:
        build_group(page, group)
        if group.label == "Material Settings":
            raise RuntimeError("page construction failed")

    with monkeypatch.context() as patch:
        patch.setattr(ClassicPage, "_build_group", fail_after_materials)
        with pytest.raises(RuntimeError, match="page construction failed"):
            pane.select_page("texture")
    assert "texture" not in pane.pages
    assert len(binder._bindings) == bindings_before
    assert len(binder._scopes) == scopes_before
    assert pane.select_page("texture")
    assert pane.stack.currentWidget() is pane.pages["texture"]


@pytest.mark.parametrize("dock_name", ["layers", "objects"])
def test_failed_dock_initialization_releases_bindings_and_can_retry(
    map_window: MainWindow, monkeypatch: pytest.MonkeyPatch, app: QApplication, dock_name: str,
) -> None:
    shell = map_window.shell
    dock: LazyDock = shell.docks[dock_name]
    bindings_before: int = len(shell.binder._bindings)
    initialize: Callable[[str, QDockWidget], None] = shell.initialize_dock

    def fail_after_initialization(name: str, body: QDockWidget) -> None:
        initialize(name, body)
        raise RuntimeError("dock initialization failed")

    with monkeypatch.context() as patch:
        patch.setattr(shell, "initialize_dock", fail_after_initialization)
        with pytest.raises(RuntimeError, match="dock initialization failed"):
            dock.ensure_built()
    assert not dock.is_built
    assert len(shell.binder._bindings) == bindings_before
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    from test_ui_interface_switch import switch
    assert switch(map_window, app, "modern") == (True, "")
    assert switch(map_window, app, "legacy") == (True, "")
    dock.ensure_built()
    assert dock.is_built


def test_new_page_is_built_after_swap_timing(
    map_window: MainWindow, app: QApplication, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from test_ui_interface_switch import switch

    window: MainWindow = map_window
    classic = window.shell
    assert "water" not in classic.tool_pane.pages
    assert switch(window, app, "modern") == (True, "")
    window.controllers.session_controller.set("tool", "Water")
    assert "water" not in classic.tool_pane.pages
    observations: list[tuple[object, int]] = []
    initialize: Callable[[ClassicPage, ToolPane, Page], None] = ClassicPage.__init__
    timings_before: int = len(window.interface_switcher.timings)

    def record_construction(page: ClassicPage, pane: ToolPane, spec: Page) -> None:
        observations.append((window.interface_switcher.pending, len(window.interface_switcher.timings)))
        initialize(page, pane, spec)

    monkeypatch.setattr(ClassicPage, "__init__", record_construction)
    assert switch(window, app, "legacy") == (True, "")
    assert observations == [(None, timings_before + 1)]
    assert classic.tool_pane.stack.currentWidget() is classic.tool_pane.pages["water"]
