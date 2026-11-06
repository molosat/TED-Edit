"""Classic page work probes cover inactive pages and unchanged presentation.
The optional profile records the native gate's sequence on the largest fixture map.
"""

from collections.abc import Callable
import cProfile
import json
import os
from pathlib import Path
import pstats
from types import SimpleNamespace
from time import perf_counter

import pytest
from PySide6.QtCore import QEvent, QThreadPool
from PySide6.QtWidgets import QApplication, QCheckBox, QComboBox, QGroupBox, QPushButton, QWidget

from tededit.controllers.objects import ObjectsController
from tededit.document import MapDocument
from tededit.ui.asset_browser import _TextureJob
from tededit.ui.classic.texture_loader import TextureLoader
from editing_helpers import fake_provider
from test_environments import environment_map  # noqa: F401
from tededit.ui.bindings import Binder, _Binding
from tededit.ui.classic.pages import PAGES, Row
from tededit.ui.classic.field_row import ClassicField
from tededit.ui.classic.pane import ClassicPage, PageRow, ToolPane
from tededit.ui.classic.style import is_classic
from tededit.ui.main_window import MainWindow
from test_ui_interface_switch import switch
from test_ui_modern_objects import count_calls
from test_ui_document_read_cost import dense_large_map  # noqa: F401
from test_ui_shells import app, fake_3d, make_map, make_window, settings_map  # noqa: F401

WARM_VISIT_RUNS = 5
WORK_PROBE_VISIT_ROUNDS = 2
EDITED_RADIUS_WORLD_UNITS = 123.0
EDITED_SUN_INTENSITY_RATIO = 0.5
PRESENTATION_METHODS = ("setText", "setToolTip", "setStatusTip", "replace_choices")
REFUSAL_REASON = "Synthetic kernel refusal"
EXPANDED_PATCH_COUNT = 2
OUTSIDE_EXTENT_RATIO = 1.5
CENTRE_EXTENT_RATIO = 0.5
WORLD_UNITS_PER_CELL = 20.0
PAGE_IDS: tuple[str, ...] = tuple(page.id for page in PAGES if page.id != "cinematics")


@pytest.mark.skipif(not os.environ.get("TEDEDIT_CLASSIC_PROFILE"), reason="opt-in cProfile probe")
def test_profile_page_visits(
    make_window: Callable[[], MainWindow], dense_large_map: Path,
    app: QApplication,
) -> None:
    output: str | None = os.environ.get("TEDEDIT_CLASSIC_PROFILE")
    assert output is not None
    window: MainWindow = make_window()
    assert window.open_map(dense_large_map)
    pane: ToolPane = window.shell.tool_pane
    for page_id, page in tuple(pane.pages.items()):
        index: int = pane.stack.indexOf(page)
        page.release()
        pane.stack.removeWidget(page)
        pane.stack.insertWidget(index, pane.placeholders[page_id])
        page.deleteLater()
    pane.pages.clear()
    pane.current_page_id = ""
    app.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    app.processEvents()
    window.thumbnail_manager.stop()
    profiles: dict[str, list[dict[str, float | int]]] = {page_id: [] for page_id in PAGE_IDS}
    for run in range(1 + WARM_VISIT_RUNS):
        for page_id in PAGE_IDS:
            # Keep event-loop settling outside the native gate's measured calls.
            profiler: cProfile.Profile = cProfile.Profile()
            started_seconds: float = perf_counter()
            profiler.enable()
            assert pane.select_page(page_id)
            app.sendPostedEvents(None, QEvent.Type.LayoutRequest)
            pane.repaint()
            profiler.disable()
            wall_seconds: float = perf_counter() - started_seconds
            stats: pstats.Stats = pstats.Stats(profiler).strip_dirs()
            profiles[page_id].append({"calls": stats.total_calls, "seconds": stats.total_tt, "wall_seconds": wall_seconds})
            report_path: Path = Path(f"{output}-{page_id}-{run}.txt")
            with report_path.open("w", encoding="utf-8") as report:
                stats.stream = report
                stats.sort_stats("cumulative").print_stats()
            app.processEvents()
    Path(output + ".json").write_text(json.dumps(profiles, indent=2), encoding="utf-8")


def test_page_selection_refreshes_only_the_shown_page_once(
    make_window: Callable[[], MainWindow], settings_map: tuple[MapDocument, bytes],
    app: QApplication, monkeypatch: pytest.MonkeyPatch,
) -> None:
    window: MainWindow = make_window()
    window.show_document(settings_map[0])
    pane: ToolPane = window.shell.tool_pane
    app.processEvents()
    calls: list[str] = []
    refresh: Callable[[ClassicPage], None] = ClassicPage.refresh

    def counted_refresh(page: ClassicPage) -> None:
        calls.append(page.spec.id)
        refresh(page)

    monkeypatch.setattr(ClassicPage, "refresh", counted_refresh)
    for _run in range(WORK_PROBE_VISIT_ROUNDS):
        for page_id in PAGE_IDS:
            calls.clear()
            assert pane.select_page(page_id)
            app.processEvents()
            app.processEvents()
            assert calls == [page_id]


def test_record_loaded_refreshes_summaries_with_unchanged_gates(
    make_window: Callable[[], MainWindow], settings_map: tuple[MapDocument, bytes],
    app: QApplication, monkeypatch: pytest.MonkeyPatch,
) -> None:
    window: MainWindow = make_window()
    window.show_document(settings_map[0])
    pane: ToolPane = window.shell.tool_pane
    pane.select_page("zones")
    app.processEvents()
    page: ClassicPage = pane.pages["zones"]
    calls: list[object] = []
    with monkeypatch.context() as probe:
        count_calls(probe, page, "_refresh_display", calls)
        window.controllers.zones.record_loaded.emit()
        app.processEvents()
        assert len(calls) == 1
        pane.select_page("water")
        calls.clear()
        window.controllers.zones.record_loaded.emit()
        app.processEvents()
        assert calls == []


@pytest.mark.parametrize("park_legacy", [False, True])
def test_hidden_pages_defer_controller_session_and_binder_work(
    make_window: Callable[[], MainWindow], settings_map: tuple[MapDocument, bytes],
    app: QApplication, monkeypatch: pytest.MonkeyPatch, park_legacy: bool,
) -> None:
    window: MainWindow = make_window()
    document: MapDocument = settings_map[0]
    window.show_document(document)
    pane: ToolPane = window.shell.tool_pane
    for page_id in (*PAGE_IDS, "water"):
        pane.select_page(page_id)
        app.processEvents()
    hidden: tuple[ClassicPage, ...] = tuple(pane.pages[page_id] for page_id in PAGE_IDS if page_id != "water")
    if park_legacy:
        assert switch(window, app, "modern") == (True, "")
    calls: list[object] = []
    with monkeypatch.context() as probe:
        sync_choices: Callable[[_Binding], bool] = pane.shell.binder._sync_choices

        def counted_sync_choices(binding: _Binding) -> bool:
            if any(page.scope.contains(binding.scope) for page in hidden):
                calls.append(binding.key)
            return sync_choices(binding)

        probe.setattr(pane.shell.binder, "_sync_choices", counted_sync_choices)
        for page in hidden:
            for name in ("refresh", "_refresh_display", "get_field_spec"):
                count_calls(probe, page, name, calls)
        widgets: list[QWidget] = [widget for page in hidden for widget in (page, *page.findChildren(QWidget))]
        for widget in widgets:
            for name in (method for method in PRESENTATION_METHODS if hasattr(widget, method)):
                count_calls(probe, widget, name, calls)
        assert window.controllers.texture.set("radius", EDITED_RADIUS_WORLD_UNITS)
        window.controllers.environment.changed.emit("environment")
        window.controllers.texture.availability_changed.emit()
        window.controllers.decals.changed.emit("atlas")
        window.session.document_edited.emit("map", document)
        window.controllers.session_controller.set("tool", "Measure")
        window.shell.binder.refresh()
        app.processEvents()
        app.processEvents()
        assert calls == []
    if park_legacy:
        assert switch(window, app, "legacy") == (True, "")
    calls.clear()
    count_calls(monkeypatch, hidden[0], "refresh", calls)
    pane.select_page("texture")
    app.processEvents()
    app.processEvents()
    assert len(calls) == 1
    assert hidden[0].controls["texture.radius"][0].value() == EDITED_RADIUS_WORLD_UNITS


@pytest.mark.parametrize("page_id", PAGE_IDS)
def test_unchanged_page_refresh_does_no_text_tip_or_choice_writes(
    make_window: Callable[[], MainWindow], settings_map: tuple[MapDocument, bytes],
    app: QApplication, monkeypatch: pytest.MonkeyPatch, page_id: str,
) -> None:
    window: MainWindow = make_window()
    window.show_document(settings_map[0])
    pane: ToolPane = window.shell.tool_pane
    pane.select_page(page_id)
    app.processEvents()
    app.processEvents()
    page: ClassicPage = pane.pages[page_id]
    # The unchanged-refresh probe covers deferred operation and advanced controls too.
    for spec in page.spec.groups:
        page.ensure_group_built(spec.label)
    for group in page.groups.values():
        if group.isCheckable():
            group.setChecked(True)
    for row in page.rows:
        if isinstance(row.control, QCheckBox) and row.label is None:
            assert row.control.text() == (row.spec.label or page._label_for(row.key))
    page.refresh()
    calls: list[object] = []
    with monkeypatch.context() as probe:
        for widget in (page, *page.findChildren(QWidget)):
            for name in (method for method in PRESENTATION_METHODS if hasattr(widget, method)):
                count_calls(probe, widget, name, calls)
            if isinstance(widget, QComboBox):
                count_calls(probe, widget, "clear", calls)
                count_calls(probe, widget, "addItem", calls)
        for action in pane.page_actions.values():
            count_calls(probe, action, "setToolTip", calls)
            count_calls(probe, action, "setStatusTip", calls)
        page.refresh()
        pane.sync()
        app.processEvents()
        app.processEvents()
        assert calls == []


def test_field_edit_keeps_unchanged_suggestion_lists(
    make_window: Callable[[], MainWindow], settings_map: tuple[MapDocument, bytes],
    app: QApplication, monkeypatch: pytest.MonkeyPatch,
) -> None:
    window: MainWindow = make_window()
    document: MapDocument = settings_map[0]
    window.show_document(document)
    pane: ToolPane = window.shell.tool_pane
    pane.select_page("environment")
    app.processEvents()
    choices: list[QComboBox] = [field.choice for field in pane.pages["environment"].findChildren(ClassicField)
                               if field.choice is not None]
    assert choices
    calls: list[object] = []
    with monkeypatch.context() as probe:
        for choice in choices:
            count_calls(probe, choice, "clear", calls)
            count_calls(probe, choice, "addItem", calls)
        document.set_field("env.sun_intensity", {"env": 0}, EDITED_SUN_INTENSITY_RATIO)
        app.processEvents()
        app.processEvents()
        assert calls == []


def test_view_move_cache_reapplies_place_at_centre_after_extent_expands(
    make_window: Callable[[], MainWindow], app: QApplication, monkeypatch: pytest.MonkeyPatch,
) -> None:
    window: MainWindow = make_window()
    document: MapDocument = MapDocument.new("land", patches="1x1")
    window.show_document(document)
    window.template_provider = fake_provider(document)
    objects: ObjectsController = window.controllers.objects
    objects.provider = window.template_provider
    assert objects.set("placement_type", objects.provider.choices()[0])
    centre_world_units: float = (document.width - 1) * WORLD_UNITS_PER_CELL * CENTRE_EXTENT_RATIO

    def centre_hits_map() -> bool:
        return centre_world_units < (document.width - 1) * WORLD_UNITS_PER_CELL

    monkeypatch.setattr(window, "view_centre_hit", centre_hits_map)
    pane: ToolPane = window.shell.tool_pane
    assert pane.select_page("objects")
    pane.pages["objects"].groups["Advanced"].setChecked(True)
    button: QPushButton = pane.pages["objects"].controls["objects.place_at_centre"][0]
    window.shell.binder.refresh()
    app.processEvents()
    assert button.isEnabled()
    centre_world_units = (document.width - 1) * WORLD_UNITS_PER_CELL * OUTSIDE_EXTENT_RATIO
    window.controllers.view_moved()
    assert not button.isEnabled()
    assert "not over the map" in button.toolTip()
    binder: Binder = window.shell.binder
    # Hold intermediate resize notifications: the next refresh must see only the expanded extent.
    binder.suspend()
    try:
        assert document.resize_map(EXPANDED_PATCH_COUNT, EXPANDED_PATCH_COUNT)
    finally:
        binder.resume()
    binder.refresh()
    # Queued camera moves can independently repair this button; inspect the refresh itself.
    assert objects.centre_availability().enabled
    assert button.isEnabled()
    assert "not over the map" not in button.toolTip()


@pytest.mark.parametrize("blocked_by", ["swap", "parking"])
def test_identical_atlas_request_resumes_after_blocked_flush(
    app: QApplication, monkeypatch: pytest.MonkeyPatch, blocked_by: str,
) -> None:
    owner: QWidget = QWidget()
    switcher: SimpleNamespace = SimpleNamespace(pending=None)
    shell: SimpleNamespace = SimpleNamespace(
        _parked=False, window=SimpleNamespace(game_data=SimpleNamespace(_layers=()), interface_switcher=switcher))
    loader: TextureLoader = TextureLoader(shell, owner)
    jobs: list[_TextureJob] = []
    monkeypatch.setattr(QThreadPool, "globalInstance", lambda: SimpleNamespace(start=jobs.append))
    try:
        loader.request(("D_MASTER_DECAL",))
        shell._parked = blocked_by == "parking"
        switcher.pending = object() if blocked_by == "swap" else None
        app.processEvents()
        assert not loader._scheduled and jobs == []
        shell._parked = False
        switcher.pending = None
        loader.request(("D_MASTER_DECAL",))
        app.processEvents()
        loader.request(("D_MASTER_DECAL",))
        app.processEvents()
        assert len(jobs) == 1
        assert jobs[0].card.name == "D_MASTER_DECAL"
    finally:
        loader.release()
        owner.deleteLater()


def test_expanding_advanced_field_replays_status_received_while_collapsed(
    make_window: Callable[[], MainWindow], environment_map: tuple[MapDocument, bytes], app: QApplication,
) -> None:
    window: MainWindow = make_window()
    window.show_document(environment_map[0])
    pane: ToolPane = window.shell.tool_pane
    assert pane.select_page("environment")
    page: ClassicPage = pane.pages["environment"]
    group: QGroupBox = page.groups["Advanced"]
    # Status replay concerns the field after its first expansion has built it.
    group.setChecked(True)
    field: ClassicField = next(row for row in page.findChildren(ClassicField) if row.name == "env.name")
    app.processEvents()
    assert field.isVisible()
    window.controllers.environment.status.emit("error", REFUSAL_REASON)
    assert field.notice.isVisible() and field.notice.text() == REFUSAL_REASON
    group.setChecked(False)
    window.controllers.environment.status.emit("ok", "")
    group.setChecked(True)
    app.processEvents()
    assert field.isVisible()
    assert field.notice.isHidden() and field.notice.text() == ""


@pytest.mark.parametrize("page_id", ["environment", "height", "texture"])
def test_classic_sub_modes_do_not_enumerate_unrelated_tools(
    make_window: Callable[[], MainWindow], settings_map: tuple[MapDocument, bytes],
    app: QApplication, monkeypatch: pytest.MonkeyPatch, page_id: str,
) -> None:
    window: MainWindow = make_window()
    window.show_document(settings_map[0])
    assert window.shell.tool_pane.select_page(page_id)
    app.processEvents()
    calls: list[object] = []
    count_calls(monkeypatch, window.controllers.session_controller, "choices", calls)
    window.shell.toolbars.sync()
    assert calls == []


@pytest.mark.parametrize("page_id", [page.id for page in PAGES if any(group.advanced for group in page.groups)])
def test_advanced_controls_are_built_once_on_first_expansion(
    make_window: Callable[[], MainWindow], environment_map: tuple[MapDocument, bytes],
    app: QApplication, monkeypatch: pytest.MonkeyPatch, page_id: str,
) -> None:
    window: MainWindow = make_window()
    window.show_document(environment_map[0])
    pane: ToolPane = window.shell.tool_pane
    pane.select_page(page_id)
    page: ClassicPage = pane.pages[page_id]
    group: QGroupBox = page.groups["Advanced"]
    content: QWidget = page._advanced_contents[group]
    assert not group.isChecked() and content.isHidden()
    assert content.layout() is None and content.findChildren(QWidget) == []
    advanced_rows: tuple[Row, ...] = next(spec.rows for spec in page.spec.groups if spec.advanced)
    assert not any(any(row.spec is declared for declared in advanced_rows) for row in page.rows)
    calls: list[object] = []
    count_calls(monkeypatch, page, "_build_group_rows", calls)
    group.setChecked(True)
    app.processEvents()
    assert len(calls) == 1 and content.isVisibleTo(page)
    built_rows: tuple[PageRow, ...] = tuple(row for row in page.rows
        if any(row.spec is declared for declared in advanced_rows))
    assert built_rows
    assert all(row.control.objectName() == (row.spec.widget_id or row.key) for row in built_rows)
    assert all(is_classic(widget) for widget in content.findChildren(QWidget))
    for row in built_rows:
        if row.spec.widget_id == "texture_slot_search":
            # Search drives the existing registered grid rather than binding the slot a second time.
            assert row.control.grid is page.controls["texture.slot"][0]
            continue
        # Some summaries have no schema key; only schema controls register with the binder.
        if row.setting is not None or row.command is not None:
            registered: tuple[object, ...] = (*pane.shell.binder.widgets.get(row.key, []),
                *pane.shell.binder.editors.get(row.key, []), *pane.shell.binder.triggers.get(row.key, []))
            assert any(isinstance(widget, QWidget) and (widget is row.control or row.control.isAncestorOf(widget))
                       for widget in registered), row.key
    controls: tuple[QWidget, ...] = tuple(row.control for row in built_rows)
    group.setChecked(False)
    group.setChecked(True)
    app.processEvents()
    assert len(calls) == 1
    assert tuple(row.control for row in page.rows if row in built_rows) == controls


def test_reveal_builds_advanced_setting_and_keeps_controller_binding_live(
    make_window: Callable[[], MainWindow], settings_map: tuple[MapDocument, bytes], app: QApplication,
) -> None:
    window: MainWindow = make_window()
    window.show_document(settings_map[0])
    pane: ToolPane = window.shell.tool_pane
    pane.select_page("height")
    page: ClassicPage = pane.pages["height"]
    assert "height.build_up" not in page.controls
    assert not any(binding.key == "height.build_up" and binding.scope is page.scope
                   for binding in pane.shell.binder._bindings)
    control: QWidget | None = page.reveal_setting("height.build_up")
    assert isinstance(control, QCheckBox)
    app.processEvents()
    assert page.groups["Advanced"].isChecked() and control.isVisibleTo(page)
    assert control.objectName() == "height.build_up"
    assert control.isChecked() == window.controllers.height.get("build_up")
    control.click()
    assert window.controllers.height.get("build_up") == control.isChecked()
    assert window.controllers.height.set("build_up", not control.isChecked())
    app.processEvents()
    assert control.isChecked() == window.controllers.height.get("build_up")
    page.groups["Advanced"].setChecked(False)
    pane.select_page("texture")
    pane.shell.focus_pending(control)
    app.processEvents()
    assert pane.current_page_id == "height"
    assert page.groups["Advanced"].isChecked() and control.isVisibleTo(page)
    bindings: list[_Binding] = [binding for binding in pane.shell.binder._bindings if binding.widget is control]
    assert len(bindings) == 1 and bindings[0].scope is page.scope
    assert page.reveal_setting("missing.setting") is None


def test_parking_and_releasing_never_builds_collapsed_groups(
    make_window: Callable[[], MainWindow], settings_map: tuple[MapDocument, bytes],
    app: QApplication, monkeypatch: pytest.MonkeyPatch,
) -> None:
    window: MainWindow = make_window()
    window.show_document(settings_map[0])
    pane: ToolPane = window.shell.tool_pane
    pane.select_page("height")
    page: ClassicPage = pane.pages["height"]
    calls: list[object] = []
    count_calls(monkeypatch, page, "_build_group_rows", calls)
    assert switch(window, app, "modern") == (True, "")
    assert window.controllers.height.set("build_up", True)
    assert switch(window, app, "legacy") == (True, "")
    assert "Advanced" in page._deferred_groups and calls == []
    assert switch(window, app, "modern") == (True, "")
    pane.release()
    assert calls == []
    assert not any(page.scope.contains(binding.scope) for binding in pane.shell.binder._bindings)


def test_colour_numeric_editor_is_built_only_when_requested(
    make_window: Callable[[], MainWindow], environment_map: tuple[MapDocument, bytes], app: QApplication,
) -> None:
    window: MainWindow = make_window()
    window.show_document(environment_map[0])
    pane: ToolPane = window.shell.tool_pane
    pane.select_page("environment")
    field: ClassicField = next(field for field in pane.pages["environment"].findChildren(ClassicField)
                               if field.name == "env.sun_diffuse")
    assert field.swatch is not None and field.editor is None
    assert window.shell.validate_pending() is None
    field._on_swatch_numeric_requested()
    app.processEvents()
    assert field.editor is not None and field.editor.isVisibleTo(field)
    assert is_classic(field.editor)
    editor: QWidget = field.editor
    field._on_swatch_numeric_requested()
    assert field.editor is editor


def test_height_operation_groups_build_only_when_selected_or_revealed(
    make_window: Callable[[], MainWindow], settings_map: tuple[MapDocument, bytes],
    app: QApplication, monkeypatch: pytest.MonkeyPatch,
) -> None:
    window: MainWindow = make_window()
    window.show_document(settings_map[0])
    pane: ToolPane = window.shell.tool_pane
    pane.select_page("height")
    page: ClassicPage = pane.pages["height"]
    assert "shape.ramp_width" not in page.controls
    assert page._group_contents["Ramp"].findChildren(QWidget) == []
    calls: list[object] = []
    count_calls(monkeypatch, page, "_build_group_rows", calls)
    window.controllers.session_controller.set("tool", "Ramp")
    app.processEvents()
    ramp: QWidget = page.controls["shape.ramp_width"][0]
    assert ramp.isVisibleTo(page) and len(calls) == 1
    window.controllers.session_controller.set("tool", "Raise")
    assert not ramp.isVisibleTo(page)
    assert page.reveal_setting("shape.ramp_width") is ramp
    app.processEvents()
    assert window.controllers.tool() == "Ramp" and ramp.isVisibleTo(page)
    assert len(calls) == 1 and "Plateau" in page._deferred_groups
    window.controllers.session_controller.set("tool", "Plateau")
    app.processEvents()
    plateau: QWidget = next(control for control in page.controls["shape.update_passability"]
                            if page.groups["Plateau"].isAncestorOf(control))
    assert page.reveal_setting("shape.update_passability") is plateau
    assert window.controllers.tool() == "Plateau"
    window.controllers.session_controller.set("tool", "Ramp")
    pane.shell.focus_pending(plateau)
    app.processEvents()
    assert window.controllers.tool() == "Plateau" and plateau.isVisibleTo(page)
