"""Shells, the view host and their bindings (offscreen; substitute 3D view)."""

import os

os.environ["QT_QPA_PLATFORM"] = "offscreen"

from collections.abc import Callable
from pathlib import Path

from time import perf_counter
from types import SimpleNamespace

import pytest

pytest.importorskip("PySide6", reason="PySide6 is unavailable; offscreen UI tests require Qt")
from PySide6.QtCore import QByteArray, QCoreApplication, QEvent, QTimer, Signal
from PySide6.QtGui import QAction, QIntValidator
from PySide6.QtWidgets import QAbstractSpinBox, QApplication, QDockWidget, QDoubleSpinBox, QLineEdit, QMessageBox, QMenu, QWidget

from tededit import brushes
from tededit import controllers as hub_module
from tededit.brushes import Brush
from tededit.controllers import Controllers
from tededit.controllers.base import Prompts, ToolController
from tededit.controllers.schema import CommitPolicy, Setting
from tededit.session import Session
from tededit.ui import main_window
from tededit.ui.bindings import Binder
from tededit.ui.main_window import MainWindow
from tededit.ui.shells import DEFERRED_REASON
from tededit.ui.shells.legacy import LegacyShell
from tededit.ui.shells.modern import ModernShell
from tededit.ui.shells.right_panel import SCATTER_LEGACY_ROWS
from tededit.ui.theme import unthemed_widgets
from tededit.ui.theme.tokens import CONTEXT_BAR_HEIGHT, RAIL_WIDTH

from test_document_save import make_map  # noqa: F401  (fixture)
from test_objects import object_map  # noqa: F401
from test_settings import settings_map  # noqa: F401
from test_ui_session import run_until  # noqa: F401

DOCK_NAMES = ("layers", "objects", "tools", "properties", "placement", "cinematics", "events", "settings",
              "features")


class FakeTerrainView(QWidget):
    """A substitute 3D view with the lifecycle contract (verification criteria). Class knobs:
    present_after_ms (None = never presents), fail_on_present (a message)."""

    failed = Signal(str)
    first_presented = Signal(float)
    native_window_replaced = Signal(int)
    present_after_ms = 0
    fail_on_present = None
    instances = []

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMouseTracking(True)   # as the real 3D views: a buttonless move reaches the view's filters
        self.native_window_generation = 0
        self.suspended = False
        self.cancelled = 0
        self.armed = 0
        self.tool = self.brush = None
        self.camera = SimpleNamespace(yaw_deg=12.0, distance=345.0)
        self.model = None
        FakeTerrainView.instances.append(self)

    def __getattr__(self, name):
        if name.startswith("set_"):
            return lambda *args, **kwargs: None
        raise AttributeError(name)

    def editing_capabilities(self):
        from tededit.ui.recovery import DELIVERED_EDITING
        return DELIVERED_EDITING

    def set_model(self, model):
        self.model = model

    def set_tool(self, tool):
        self.tool = tool

    def set_brush(self, brush):
        self.brush = brush

    def expect_first_present(self):
        self.armed += 1
        cls = type(self)
        from tededit.ui.timers import call_later
        if cls.fail_on_present is not None:
            self._scheduled_failure = cls.fail_on_present
            call_later(0, self, self._emit_failure)
        elif cls.present_after_ms is not None:
            call_later(cls.present_after_ms, self, self._emit_presented)

    def _emit_failure(self):
        self.failed.emit(self._scheduled_failure)

    def _emit_presented(self):
        self.first_presented.emit(perf_counter())

    @property
    def rendering_suspended(self):
        return self.suspended

    def suspend_rendering(self):
        self.suspended = True

    def resume_rendering(self):
        self.suspended = False

    def cancel_gestures(self):
        self.cancelled += 1

    def cleanup(self):
        pass


@pytest.fixture
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def fake_3d(monkeypatch):
    FakeTerrainView.present_after_ms, FakeTerrainView.fail_on_present = 0, None
    FakeTerrainView.instances = []
    monkeypatch.setattr(main_window, "create_terrain_view", FakeTerrainView)
    return FakeTerrainView


@pytest.fixture
def make_window(app, monkeypatch, fake_3d, isolated_session_state):   # the conftest's temporary settings
    monkeypatch.setattr(main_window, "find_game_roots", lambda: [])
    monkeypatch.setattr(QMessageBox, "critical", lambda *args: pytest.fail(f"Unexpected dialog: {args[2]}"))
    windows = []

    def make():
        window = MainWindow()
        window.resize(1280, 800)
        window.show()
        app.processEvents()
        windows.append(window)
        return window
    yield make
    for window in windows:
        window.idle_verifier.detach()   # as a close does: a running check stops yielding
        window._detach_document()
        window.autosave.close()
        window.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    app.processEvents()


@pytest.fixture
def map_window(make_window, make_map):
    window = make_window()
    doc, _ = make_map(14, 14, lighting=True)
    assert window.open_map(doc.path)
    return window


def test_window_starts_in_legacy_with_every_dock(make_window):
    window = make_window()
    assert window.shell.name == "legacy" and isinstance(window.shell, LegacyShell)
    docks = {name: getattr(window, f"{name}_dock") for name in DOCK_NAMES}
    assert all(isinstance(dock, QDockWidget) for dock in docks.values())
    assert set(window.findChildren(QDockWidget)) >= set(docks.values())
    toggles = {action.text() for action in window.shell.classic_menus.panels_menu.actions()}   # View > Panels
    assert all(dock.toggleViewAction().text() in toggles for dock in docks.values())
    assert window.view_host.strategy == "stable-host"
    assert window.tabs.count() == 2 and not window.view_host.three_d_active()


# A 1920 x 1080 screen at 150% leaves about 690 logical pixels above the taskbar.
LEGACY_MIN_HEIGHT_BUDGET = 700


def test_default_legacy_window_fits_a_scaled_screen(make_window, settings_map, object_map, app):
    window = make_window()
    for doc, _raw in (settings_map, object_map):
        assert window.open_map(doc.path)
        app.processEvents()
        docks = {name: getattr(window, f"{name}_dock").minimumSizeHint().height() for name in DOCK_NAMES}
        # Stacked dock minimums add up; one taller than the screen makes Qt grow
        # the window past it (1332 logical px on a 912 px screen before this).
        assert window.minimumSizeHint().height() < LEGACY_MIN_HEIGHT_BUDGET, docks
        assert window.height() <= 800, docks


def test_modern_is_themed_editing_shell_and_has_no_docks(map_window, fake_3d):
    window = map_window
    window.controllers.session_controller.set("tool", "Raise", force=True)
    window._replace_shell("modern")
    shell = window.shell
    assert isinstance(shell, ModernShell)
    assert all(getattr(window, f"{name}_dock") is None for name in DOCK_NAMES)
    assert not [d for d in window.findChildren(QDockWidget) if d.isVisible()]
    assert shell.context_bar.height() == CONTEXT_BAR_HEIGHT and shell.rail.width() == RAIL_WIDTH
    assert list(shell.rail_buttons) == [*ModernShell.RAIL, "Settings"]
    assert all(not shell.rail_buttons[name].deferred for name in ModernShell.RAIL)
    # 1024 x 768, clamped to the available screen (offscreen Qt's is 800 x 800).
    available = window.screen().availableGeometry().size()
    frame = window.frameGeometry().size() - window.size()
    assert (window.minimumWidth(), window.minimumHeight()) == (
        min(1024, available.width()-frame.width()), min(768, available.height()-frame.height()))
    assert not window.statusBar().isVisible()
    window.statusBar().showMessage("hello")
    assert shell.status.segment("message") == "hello"
    view = window.terrain_view
    assert isinstance(view, fake_3d) and window.view_host.three_d_active()
    assert view.tool == "Raise" and view.brush is not None       # M2 core editing
    assert window.controllers.tool() == "Raise"                    # the tool itself is kept
    exempt = window.view_host.view_widgets()
    assert [w for root in shell.theme_roots() for w in unthemed_widgets(root, exempt)] == []


def test_every_rail_entry_is_live_and_settings_switches(map_window):
    # Phase 4 M3 delivered the last deferred entries (Decals through Environment).
    window = map_window
    window._replace_shell("modern")
    shell = window.shell
    assert not [name for name, button in shell.rail_buttons.items() if button.deferred]
    shell.rail_buttons["Cinematics"].click()
    assert window.controllers.tool() == "Cinematics" and shell.entry == "Cinematics"
    assert not shell.context_message.isVisibleTo(shell.context_bar)
    assert shell.interface_toggle.isVisibleTo(shell.context_bar)
    shell.rail_buttons["Settings"].click()
    assert shell.interface_toggle.isVisibleTo(shell.context_bar)
    assert shell.renderer_combo.isVisibleTo(shell.context_bar)
    assert shell.retry_button in shell.binder.triggers["renderer.retry_3d"]


def test_schema_coverage_in_both_shells(make_window: Callable[[], MainWindow]) -> None:
    window = make_window()
    registry = window.controllers.registry
    keys = {key for key, _ in registry.settings()} | {key for key, _ in registry.commands()}
    missing: set[str] = keys - window.shell.reachable()
    assert missing == MODERN_SCATTER_KEYS | LEGACY_VIEWPORT_KEYS, f"not reachable in Legacy: {sorted(missing)}"
    assert "view.faction_filter" in window.shell.reachable()
    from tededit.ui.classic.pages import PAGES

    page_keys: set[str] = {row.key for page in PAGES for group in page.groups for row in group.rows if row.key}
    page_keys.update(key for page in PAGES for group in page.groups for row in group.rows
                     for _tool, key in row.bind_by_tool)
    assert page_keys <= window.shell.reachable()
    assert len(window.shell.tool_pane.pages) == 1
    window._replace_shell("modern")
    shell = window.shell
    modern = ({key for key, (_, s) in registry.settings() if s.modern}
              | {key for key, (_, c) in registry.commands() if c.modern})
    assert modern >= {"session.renderer", "interface.toggle", "interface.legacy", "interface.modern",
                      "renderer.retry_3d"}
    assert modern <= shell.reachable()
    assert "view.faction_filter" in shell.reachable()
    assert {"settings.thumbnails", "thumbnails.rebuild", "thumbnails.retry_failed"} <= shell.reachable()
    assert shell.browser.view.model() is shell.browser.proxy
    assert shell.browser.preview.parentWidget() is shell.browser
    assert [shell.right_panel.tabs.tabText(i) for i in range(5)] == ["Selection", "Outliner", "Layers", "History", "Tool Details"]
    assert "objects.place_at_centre" in shell.reachable()
    prefixes = ("height.", "texture.", "passability.", "water.", "camera.",
                "view.", "palette.", "hints.", "rail.")
    # Elevation colours belongs to the preserved Legacy 2D view, not M1-M3.
    delivered = {key for key in keys if key.startswith(prefixes) and key != "view.elevation"} | {"materials.load", "materials.save"}
    assert delivered <= shell.reachable(), sorted(delivered - shell.reachable())
    reachable: set[str] = shell.reachable()
    deferred: dict[str, str] = shell.deferred()
    assert SCATTER_LEGACY_ROWS.isdisjoint(reachable)
    assert MODERN_SCATTER_KEYS <= reachable
    assert set(deferred) == keys - reachable - SCATTER_LEGACY_ROWS
    assert deferred == {"view.elevation": DEFERRED_REASON}
    object_keys: set[str] = {key for key, (controller, _) in registry.settings() if controller.id == "objects"}
    assert object_keys - SCATTER_LEGACY_ROWS <= reachable
    tools = ("decals", "tracks", "zones", "cinematics", "environment", "events")
    every = {key for key, (c, _) in registry.settings() if c.id in tools}
    every |= {key for key, (c, _) in registry.commands() if c.id in tools}
    assert every <= shell.reachable(), sorted(every - shell.reachable())


def test_legacy_rebuilt_after_modern_keeps_controller_state(map_window):
    window = map_window
    hub = window.controllers
    hub.session_controller.set("tool", "Raise", force=True)
    hub.height.set("radius", 321.0)
    hub.view.set("passability_visible", True)
    hub.decals.set("intensity", 0.25)
    window._replace_shell("modern")
    window._replace_shell("legacy")
    assert (hub.tool(), hub.height.get("radius"), hub.view.get("passability_visible"),
            hub.decals.get("intensity")) == ("Raise", 321.0, True, 0.25)
    assert window.tools_dock.radius.value() == 321.0 and window.tools_dock.buttons["Raise"].isChecked()
    assert window.layers_dock.checkboxes["passability"].isChecked()
    assert window.features_dock.controls["decals"]["intensity"].value() == 0.25


def set_nondefault_panel_state(window):
    height, dock = window.controllers.height, window.settings_dock
    assert height.set("height_min", -123.0) and height.set("height_max", 456.0)
    dock.selectors["Environment/Lighting"].setCurrentIndex(1)
    dock.selectors["Layer materials"].setCurrentIndex(7)
    return {"height": (height.get("height_min"), height.get("height_max")),
            "targets": dict(window.controllers.environment.get("targets"))}


def panel_state(window):
    return {"height": (window.controllers.height.get("height_min"), window.controllers.height.get("height_max")),
            "targets": dict(window.controllers.environment.get("targets"))}


def test_nondefault_panel_state_survives_shell_reconstruction(make_window, settings_map):
    window = make_window()
    window.show_document(settings_map[0])
    expected = set_nondefault_panel_state(window)
    window._replace_shell("modern")
    window._replace_shell("legacy")
    assert panel_state(window) == expected
    assert (window.tools_dock.height_map.minimum.value(), window.tools_dock.height_map.maximum.value()) == expected["height"]
    assert {g: s.currentData() for g, s in window.settings_dock.selectors.items()} == expected["targets"]


def test_nonfirst_placement_type_survives_a_round_trip(make_window, object_map, monkeypatch):
    from tededit import templates
    from test_objects import NAMES
    monkeypatch.setattr(templates, "IN_MAP_DUPLICATE_VERIFIED", True)
    window = make_window()
    window.show_document(object_map[0])
    window.set_type_names(NAMES)
    picker = window.placement_dock.types
    assert picker.count() >= 2 and picker.model().item(1).isEnabled()
    picker.setCurrentIndex(1)
    expected = window.controllers.objects.get("placement_type")
    window._replace_shell("modern")
    window._replace_shell("legacy")
    assert window.controllers.objects.get("placement_type") == expected
    assert window.placement_dock.choice == expected and window.placement_dock.types.currentIndex() == 1
    window.controllers.objects.set("placement_type", window.placement_dock.types.itemData(0))
    assert window.placement_dock.types.currentIndex() == 0


def test_stable_host_mount_creates_no_visible_top_level_widget(map_window, app):
    window = map_window
    if window.view_host.strategy != "stable-host":
        pytest.skip("Variant S ownership assertion")
    before = {id(w) for w in QApplication.topLevelWidgets() if w.isVisible()}
    window._replace_shell("modern")
    app.processEvents()
    assert {id(w) for w in QApplication.topLevelWidgets() if w.isVisible()} == before
    assert window.shell.root.parentWidget() is window and not window.shell.root.isVisible()
    assert all(w.isVisibleTo(window) for w in window.shell.chrome().values())
    assert window.view_host.frame.centre is window.tabs


def test_window_paths_run_without_docks(map_window):
    window = map_window
    window._replace_shell("modern")
    hub = window.controllers
    hub.session_controller.set("tool", "Select", force=True)
    ids = [obj.objectid for obj in window.model.objects][:1]
    window._set_selection(ids)
    window.set_type_names({})
    window._refresh_templates()
    window._select_feature("decals", -1)
    window._update_actions()
    brushes.raise_height(window.document, Brush(radius=55, strength=25), (60, 40))
    window._document_changed(window.document)
    hub.registry.run("view.fit")
    assert window.document.dirty and tuple(window.session.selection) == tuple(ids)


def test_retired_shells_release_their_bindings(map_window):
    window = map_window
    first = window.shell
    window._replace_shell("modern")
    modern = window.shell
    window._replace_shell("legacy")
    assert not modern.binder._bindings and not first.binder._bindings
    for key, (controller, setting) in window.controllers.registry.settings():
        controller.changed.emit(setting.name)      # no deleted-widget errors, no stale receivers
    window.controllers.refresh()


def test_shell_sync_preserves_track_preview_but_tool_changes_cancel(map_window):
    from PySide6.QtCore import QPointF

    window = map_window
    window.controllers.session_controller.set("tool", "Tracks", force=True)
    window.view.start_track_placement()
    window.view._add_track_point(QPointF(2, 3))
    window.view._add_track_point(QPointF(3, 4))
    pending, preview = window.controllers.tracks.pending, window.view._pending_track_item
    points = tuple(pending.points)
    window._sync_shell_panels()
    assert pending.active and tuple(pending.points) == points
    assert window.view._pending_track_item is preview
    assert window.view.object_tool == "Tracks"
    window.controllers.session_controller.set("tool", "Select", force=True)
    assert not pending.active and pending.points == []
    assert window.view._pending_track_item is None


def test_layouts_are_saved_per_shell(make_window):
    window = make_window()
    window._save_layout()
    legacy_state = window.settings.value("windowState")
    assert isinstance(legacy_state, (QByteArray, bytes)) and len(legacy_state)
    window._replace_shell("modern")
    window.shell.show_entry("Tracks")
    window._save_layout()
    assert window.settings.value("windowState") == legacy_state
    assert b'"Tracks"' in bytes(window.settings.value("modernLayout"))
    window._replace_shell("legacy")
    assert window.shell.restore_layout(legacy_state)


def test_generated_deferred_spinboxes_declare_editing_finished(map_window):
    for name in ("events", "tools", "features"):
        map_window.shell.docks[name].ensure_built()
    deferred = set()
    for binding in map_window.shell.binder._bindings:
        widget = binding.widget
        if isinstance(widget, QAbstractSpinBox) and not widget.keyboardTracking():
            deferred.add(binding.key)
            assert binding.setting.commit_policy is CommitPolicy.EDITING_FINISHED, binding.key
    assert {"events.total_frames", "height.height_min", "height.height_max",
            "decals.scale_x", "tracks.segment_width", "zones.value"} <= deferred


class Fielded(ToolController):
    id = "fielded"
    attribute = "fielded"
    SETTINGS = (Setting("width", float, 1.0, "Width", "Brush", 0, range=(0.0, 100.0), decimals=2,
                        commit_policy=CommitPolicy.EDITING_FINISHED),
                Setting("code", str, "1", "Code", "Brush", 1))
    COMMANDS = ()


def test_binder_commits_typed_input_and_reports_invalid_input(app, monkeypatch):
    monkeypatch.setattr(hub_module, "CONTROLLER_CLASSES", [Fielded])
    hub = Controllers(Session(), host=None, prompts=Prompts())
    binder = Binder(hub.registry)
    spin, line = QDoubleSpinBox(), QLineEdit()
    binder.bind(spin, "fielded.width")
    line.setValidator(QIntValidator(0, 10))
    binder.bind(line, "fielded.code")
    spin.lineEdit().setText("12.5")                  # typed, editing not finished
    assert hub.fielded.get("width") == 1.0 and binder.pending_invalid() is None
    assert binder.commit_pending() == ["fielded.width"] and hub.fielded.get("width") == 12.5
    line.setText("99")                               # unacceptable input is never committed
    assert hub.fielded.get("code") == "1"
    widget, key, reason = binder.pending_invalid()
    assert (widget, key) == (line, "fielded.code") and "Code" in reason
    binder.release()


def legacy_editor_case(window, kind, app, object_map, settings_map):
    """Real Legacy fields; return (widget, document, typed value, readback)."""
    if kind == "properties":
        window.show_document(object_map[0])
        window.controllers.session_controller.set("tool", "Select", force=True)
        window._set_selection([11])
        window.flush_chrome()
        dock = window.properties_dock
        result = dock.x, window.document, "35", lambda: window.document.object(11).position[0]
    elif kind == "settings":
        window.show_document(settings_map[0])
        dock = window.settings_dock
        from tededit import fields
        result = dock.editors["camera.pitch"].spins[0], window.document, "75", lambda: fields.read_value(window.document, "camera.pitch")
    elif kind == "cinematic":
        controller = window.controllers.cinematics
        controller.new()
        controller.set("slot", 0)
        controller.add_key()
        dock = window.cinematics_dock
        column = dock.columns.index(("position", 0))
        doc = controller.document
        result = dock.table.cellWidget(0, column), doc, "23.5", lambda: doc.key(0, 0).position[0]
    else:
        controller = window.controllers.events
        controller.new()
        controller.add_event()
        dock, doc = window.events_dock, controller.document
        if kind == "replay":
            result = dock.current_frame, doc, "44", lambda: doc.entry(0).frame
        else:
            dock.show()
            dock.raise_()
            dock.table.editItem(dock.table.item(0, 1))
            app.processEvents()
            assert dock.pending_delegate.active is not None
            result = dock.pending_delegate.active[0], doc, "3", lambda: doc.entry(0).player
    dock.show()
    dock.raise_()
    return result


def document_bytes(doc):
    return doc.preview_bytes if hasattr(doc, "preview_bytes") else doc.tec.to_bytes() if hasattr(doc, "tec") else doc.to_bytes()


def type_pending(widget, text):
    (widget.lineEdit() if isinstance(widget, QDoubleSpinBox) or hasattr(widget, "lineEdit") else widget).setText(text)


@pytest.mark.parametrize("kind", ["properties", "settings", "cinematic", "replay", "delegate"])
def test_actual_legacy_editors_validate_and_commit(map_window, app, object_map, settings_map, kind):
    window = map_window
    widget, doc, text, read = legacy_editor_case(window, kind, app, object_map, settings_map)
    before = document_bytes(doc)
    type_pending(widget, "99" if kind == "delegate" else "")
    invalid = window.shell.validate_pending()
    assert invalid is not None and invalid[0] is widget
    assert document_bytes(doc) == before
    type_pending(widget, text)
    assert window.shell.validate_pending() is None and document_bytes(doc) == before
    assert window.shell.commit_pending()
    assert read() == float(text) and document_bytes(doc) != before
    assert doc.undo() and document_bytes(doc) == before


def test_sequence_frame_preparation_ignores_controller_updates_and_stale_displays(map_window):
    window = map_window
    for controller, dock, key in ((window.controllers.cinematics, window.cinematics_dock, "cinematics.frame"),
                                  (window.controllers.events, window.events_dock, "events.frame")):
        controller.new()
        controller.set("frame", 7)
        assert dock.current_frame.value() == 7 and dock.prepare_frame_pending() == []
        # Even if a display update is delayed, an unchanged displayed value is not user input.
        blocked = window.session.blockSignals(True)
        try:
            controller.set("frame", 11)
        finally:
            window.session.blockSignals(blocked)
        assert dock.current_frame.value() == 7 and dock.prepare_frame_pending() == []
        assert window.shell.validate_pending() is None
        assert key not in window.shell.commit_pending() and controller.get("frame") == 11
        dock._playback_changed(controller.kind, 11)
        assert dock.current_frame.value() == 11
        type_pending(dock.current_frame, "19")
        assert window.shell.validate_pending() is None
        assert key in window.shell.commit_pending() and controller.get("frame") == 19


@pytest.mark.parametrize("text, valid", [("23", True), ("", False), ("999999999", False)])
def test_empty_replay_frame_has_independent_real_widget_validation(map_window, text, valid):
    window = map_window
    controller = window.controllers.events
    controller.new()
    dock, doc = window.events_dock, controller.document
    assert dock.current_frame.isEnabled() and dock.selected_entry() is None and dock.table.currentRow() == -1
    before = doc.to_bytes(), len(doc._undo), window.session.playback["replay"]
    type_pending(dock.current_frame, text)  # real QSpinBox validator; keyboard tracking is disabled
    invalid = window.shell.validate_pending()
    assert (doc.to_bytes(), len(doc._undo), window.session.playback["replay"]) == before
    if valid:
        assert invalid is None and "events.frame" in window.shell.commit_pending()
        assert window.session.playback["replay"] == 23 and dock.current_frame.value() == 23
        assert (doc.to_bytes(), len(doc._undo)) == before[:2] and not doc.entries
    else:
        assert invalid is not None and invalid[0] is dock.current_frame and invalid[1]
        assert window.session.playback["replay"] == before[2]


def test_prepared_properties_commit_keeps_its_object_target(map_window, app, object_map, settings_map):
    window = map_window
    widget, doc, text, read = legacy_editor_case(window, "properties", app, object_map, settings_map)
    second = doc.object(12).position
    type_pending(widget, text)
    assert window.shell.validate_pending() is None
    window._set_selection([12])
    window.flush_chrome()
    window.shell.commit_pending()
    assert doc.object(11).position[0] == 35 and doc.object(12).position == second


def test_prepared_cinematic_fields_follow_record_after_frame_sort(map_window):
    window = map_window
    c = window.controllers.cinematics
    c.new()
    c.set("slot", 0)
    c.set("frame", 0)
    c.add_key()
    c.set("frame", 10)
    c.add_key()
    dock, doc = window.cinematics_dock, c.document
    record = doc.key(0, 0)
    type_pending(dock.table.cellWidget(0, dock.columns.index(("frame", None))), "20")
    type_pending(dock.table.cellWidget(0, dock.columns.index(("position", 0))), "23.5")
    assert window.shell.validate_pending() is None
    window.shell.commit_pending()
    assert doc.key(0, 1) is record and record.frame == 20 and record.position[0] == 23.5


@pytest.mark.parametrize("commit_route", ["delegate", "pending"])
def test_replay_delegate_frame_sort_keeps_edited_event_selected(map_window, app, commit_route):
    window = map_window
    controller = window.controllers.events
    controller.new()
    doc = controller.document
    doc.add_entry("Attack", 10, 0, [11])
    doc.add_entry("Move", 20, 0, [12])
    edited, other = doc.entry(0), doc.entry(1)
    dock = window.events_dock
    dock.show()
    dock.raise_()
    window.session.set_record("replay.row", 0)
    controller.set("frame", 7)  # restored row selection must not seek to the edited frame
    app.processEvents()
    dock.table.editItem(dock.table.item(0, 0))
    app.processEvents()
    delegate = dock.pending_delegate
    assert delegate.active is not None
    editor = delegate.active[0]
    assert isinstance(editor, QLineEdit)
    before = doc.to_bytes(), len(doc._undo)
    writes = []
    window.session.playback_changed.connect(lambda kind, frame: writes.append((kind, frame)))
    type_pending(editor, "30")
    assert doc.entry(0) is edited and edited.frame == 10
    if commit_route == "delegate":
        delegate.commitData.emit(editor)  # QTableWidget invokes the real delegate's setModelData
    else:
        assert window.shell.validate_pending() is None
        assert (doc.to_bytes(), len(doc._undo)) == before
        assert window.session.record("replay.row") == 0
        assert "events.entries" in window.shell.commit_pending()
    assert doc.entry(0) is other and doc.entry(1) is edited and edited.frame == 30
    assert window.session.record("replay.row") == dock.table.currentRow() == 1
    assert controller.selected_entry() is edited and dock.selected_entry() is edited
    expected_frame = 30 if commit_route == "delegate" else 7
    assert window.session.playback["replay"] == dock.current_frame.value() == expected_frame
    assert writes[-1:] == [("replay", 30)] if commit_route == "delegate" else writes == []
    assert len(doc._undo) == before[1] + 1
    controller.edit_field(controller.selected_row(), "player", 3)
    assert edited.player == 3 and other.player == 0


@pytest.mark.parametrize("shell_name", ["legacy", "modern"])
def test_faction_filter_ui_both_shells(make_window, app, tmp_path, monkeypatch, shell_name):
    from editing_helpers import object_map
    from tededit.document import MapDocument
    from tededit.templates import XmlCatalogue
    window = make_window(); doc = object_map()
    window.show_document(doc)
    window.template_provider.xml = XmlCatalogue({}, ["Rebellion"], (), {"land": (), "space": ()})
    window._replace_shell(shell_name)
    window.controllers.view.refresh()
    from tededit.ui.d3d_view import D3DTerrainView
    from tededit.ui.terrain3d import Terrain3DView
    concrete = [D3DTerrainView(window), Terrain3DView(window)]
    for view in concrete:
        monkeypatch.setattr(view,"request_frame",lambda: None)
        window._bind_object_visibility(view)
    if shell_name == "legacy":
        control = window.shell.faction_menu
        entries = {action.data(): action for action in control.actions()}
        click = lambda owner: entries[owner].trigger()
        labels = [a.text() for a in entries.values()]
    else:
        window.shell.right_panel.tabs.setCurrentWidget(window.shell.right_panel.layers)
        control = window.shell.right_panel.layer_controls["view.faction_filter"]
        entries = control.checks
        click = lambda owner: entries[owner].click()
        labels = [a.text() for a in entries.values()]
    assert {"All", "Rebellion", "Owner 1"} <= set(labels)
    raw = doc.preview_bytes
    before = (raw, list(doc.pending_operations), doc.history.labels, doc.dirty)
    window.controllers.objects.select([11, 12])
    click(0)
    assert window.controllers.view.get("faction_filter") == frozenset({0})
    assert window.session.selection == (11,)
    assert all(v.hidden_objects == frozenset({12,14,16}) for v in [window.view,*concrete])
    click(None)
    assert all(not v.hidden_objects for v in [window.view,*concrete])
    for view in concrete: view.cleanup()
    assert (doc.preview_bytes, list(doc.pending_operations), doc.history.labels, doc.dirty) == before
    window.controllers.objects.move_object(11, 80, 80); doc.save(tmp_path / "filter.ted")
    control_doc = MapDocument.from_bytes(raw, tmp_path / "control.ted")
    control_doc.move_object(11, 80, 80); control_doc.save()
    assert doc.path.read_bytes() == control_doc.path.read_bytes()


def test_hidden_mask_reaches_every_view(make_window, app, monkeypatch):
    from editing_helpers import object_map
    from tededit.ui.d3d_view import D3DTerrainView
    from tededit.ui.terrain3d import Terrain3DView
    window = make_window(); window.show_document(object_map())
    window.controllers.view.set("faction_filter", frozenset({0}))
    assert window.view.hidden_objects == frozenset({12, 14, 16})
    for cls in (D3DTerrainView, Terrain3DView):
        view = cls(window); frames = []
        monkeypatch.setattr(view, "request_frame", lambda: frames.append(True))
        window._bind_object_visibility(view)
        assert view.hidden_objects == frozenset({12, 14, 16}) and frames
        window.controllers.view.set("faction_filter", frozenset({1}))
        assert view.hidden_objects == frozenset({11, 13, 15})
        window.controllers.view.set("faction_filter", frozenset({0}))
        view.cleanup(); view.deleteLater()


# Phase 3 cumulative coverage (verification criteria). The exact key sets fail loudly when a
# Phase 3 key is added or removed without a coverage decision.
PHASE3_SETTINGS = {"objects.mode", "objects.random_angle", "objects.add_list", "objects.scatter_rate",
                   "objects.scatter_radius", "objects.type_search", "objects.placement_type",
                   "objects.cell_snap", "objects.spacing", "objects.properties", "view.faction_filter"}
PHASE3_COMMANDS = {"objects.place_at_centre", "objects.clear_add_list", "objects.rotate_left",
                   "objects.rotate_right", "objects.delete", "objects.cut", "objects.copy", "objects.paste",
                   "objects.duplicate", "objects.rotate", "thumbnails.rebuild", "thumbnails.retry_failed",
                   "settings.thumbnails", "view.toggle_objects", "objects.variant_next", "objects.variant_previous"}
# Phase 6 M3 built the three fields; two still refuse on this window (no
# game XML, no build pad) with their reason, the Marker Hint is writable.
DEFERRED_G16 = {"vertical_offset": "Layer_Z_Adjust needs the game XML",
                "starting_object": "Not a build pad"}


# Phase 7 M2's Spline mode and palette keys: their coverage decision is
# test_ui_spline.py::test_settings_and_commands_reachable_in_both_shells.
PHASE7_OBJECT_KEYS = {"objects.spline_types", "objects.spline_interval", "objects.spline_jitter_along",
                      "objects.spline_jitter_across", "objects.spline_heading", "objects.spline_heading_offset",
                      "objects.spline_skip_occupied", "objects.spline_seed", "objects.palette",
                      "objects.spline_fixed_height", "objects.spline_height",
                      "objects.spline_apply", "objects.spline_cancel", "objects.spline_reroll",
                      "objects.spline_edit", "objects.spline_detach",
                      "objects.palette_add", "objects.palette_remove", "objects.palette_clear"}
# Phase 7 M4's Density fill: its coverage decision is
# test_ui_scatter_density.py::test_settings_and_commands_reachable_in_both_shells.
PHASE7_DENSITY_KEYS = {"objects.scatter_fill", "objects.scatter_density", "objects.scatter_spacing",
                       "objects.scatter_random_heading", "objects.scatter_max_slope",
                       "objects.scatter_height_min", "objects.scatter_height_max", "objects.scatter_codes",
                       "objects.scatter_skip_occupied", "objects.scatter_seed", "objects.palette_name",
                       "objects.reapply_scatter", "objects.reroll_seed"}
# Phase 8 M3's object editing (X3): its coverage decisions are the
# reachability tests of test_ui_arrange.py, test_ui_replace_type.py,
# test_relative_edit.py and test_select_by.py.
PHASE8_OBJECT_KEYS = {*(f"objects.{name}" for name in (
    "align_axis", "align_to", "circle_radius", "circle_start", "circle_facing", "grid_columns", "grid_spacing",
    "snap_step", "raise_offset", "align", "distribute", "arrange_circle", "arrange_grid", "snap_headings",
    "face_point", "drop_to_terrain", "raise_by", "replace_type", "relative_edit", "select_shape", "select_by_owner",
    "select_by_category", "select_by_type", "select_in_zone",
    # Phase 8 M5: their coverage is test_groups.py's reachability test.
    "group", "ungroup"))}
# Phase 8 M9's Density field rows and commands: their coverage decision is
# test_ui_scatter_zspread.py::test_settings_hidden_and_lazy (and the menu test), and for the
# Ring and Polygon shapes test_ui_scatter_field.py::test_commands_reach_both_shells.
PHASE8_M9_KEYS = {"objects.scatter_depth", "objects.scatter_z_min", "objects.scatter_z_max",
                  "objects.z_spread_50", "objects.palette_load", "objects.scatter_shape",
                  "objects.scatter_ring_inner", "objects.field_apply", "objects.field_cancel"}
MODERN_SCATTER_KEYS = frozenset({
    "objects.scatter_ring_outer_radius", "objects.scatter_ring_inner_radius",
    "objects.scatter_rectangle_width", "objects.scatter_rectangle_height",
    "objects.palette_preset", "objects.palette_saved",
})
# Legacy turns the Stamp ghost with R and Shift+R in the viewport, not a panel row.
LEGACY_VIEWPORT_KEYS = frozenset({"shape.stamp_turn", "shape.stamp_turn_quarter"})


def phase3_keys(registry):
    prefixed = ("objects.", "thumbnails.")
    named = {"view.toggle_objects", "view.faction_filter", "settings.thumbnails"}
    other_settings: set[str] = PHASE7_OBJECT_KEYS | PHASE7_DENSITY_KEYS | PHASE8_OBJECT_KEYS | PHASE8_M9_KEYS
    settings = {k for k, _ in registry.settings()
                if (k.startswith(prefixed) or k in named) and k not in other_settings | MODERN_SCATTER_KEYS}
    commands = {k for k, _ in registry.commands()
                if (k.startswith(prefixed) or k in named) and k not in PHASE7_OBJECT_KEYS | PHASE7_DENSITY_KEYS | PHASE8_OBJECT_KEYS | PHASE8_M9_KEYS}
    return settings, commands


def objects_window(make_window, app):
    from editing_helpers import object_map, fake_provider
    window = make_window(); document = object_map()
    window.show_document(document)
    window.template_provider = fake_provider(document)
    window.type_names = window.template_provider.names
    window.controllers.objects.provider = window.template_provider
    app.processEvents()
    return window


@pytest.mark.parametrize("shell_name", ["legacy", "modern"])
def test_phase3_keys_reachable_in_both_shells(make_window, app, shell_name):
    window = objects_window(make_window, app)
    registry = window.controllers.registry
    settings, commands = phase3_keys(registry)
    assert (settings, commands) == (PHASE3_SETTINGS, PHASE3_COMMANDS)
    window._replace_shell(shell_name)
    shell = window.shell
    if shell_name == "modern":
        assert shell.activate_entry("Objects")
        shell.right_panel.focus_details("objects")
        shell.right_panel.tabs.setCurrentWidget(shell.right_panel.layers)
        app.processEvents()
        assert not (settings | commands) & set(shell.deferred())
    assert settings | commands <= shell.reachable(), sorted((settings | commands) - shell.reachable())
    # Concrete widgets, not only schema reachability: each setting is bound to a
    # live editor and each command to a trigger, menu action or Tool Details button.
    binder = shell.binder
    built = (set(shell.right_panel.controls) | set(shell.context_bar.controls)
             | set(shell.right_panel.layer_controls)) if shell_name == "modern" else set()
    # objects.add_list is a read-only display; the rest are bound editors.
    unbound = {k for k in settings if not (binder.widgets.get(k) or binder.editors.get(k) or k in built)}
    assert not unbound, sorted(unbound)
    from PySide6.QtWidgets import QWidget as Widget
    untriggered = {c for c in commands if not (binder.triggers.get(c) or c in window.command_actions
                                               or window.findChild(Widget, c))}
    assert not untriggered, sorted(untriggered)


@pytest.mark.parametrize("shell_name", ["legacy", "modern"])
def test_phase3_deferred_rows_show_their_reasons(make_window, app, shell_name):
    window = objects_window(make_window, app)
    window._replace_shell(shell_name)
    window.controllers.objects.select([11, 12])
    app.processEvents()
    if shell_name == "legacy":
        forms = [window.properties_dock]
    else:
        panel = window.shell.right_panel
        panel.focus_details("objects")
        forms = [panel.selection.editor, panel.controls["objects.properties"]]
    for form in forms:
        for key in DEFERRED_G16:
            editor = form.editors[key]
            assert not editor.isEnabled(), (type(form).__name__, key)
            assert DEFERRED_G16[key] in editor.toolTip(), (type(form).__name__, key, editor.toolTip())
        assert form.editors["marker_hint"].isEnabled(), type(form).__name__
    for key, reason in DEFERRED_G16.items():
        assert window.controllers.objects.field_state(key)[:2] == (False, reason)
    assert window.controllers.objects.field_state("marker_hint")[:2] == (True, "")
    # G19: selection stays keyed by objectid; the roster carries no team membership.
    from dataclasses import fields
    from tededit.model import ObjectInfo
    assert not {"team_id", "team_members"} & {f.name for f in fields(ObjectInfo)}
    if shell_name == "modern":
        chips = window.shell.browser.chips   # decal and track browsing arrived in Phase 4 M3
        for chip in ("Decals", "Tracks"):
            window.shell.browser.set_chip(chip)
            assert window.shell.browser.proxy.chip == chip and chips[chip].isChecked()


@pytest.mark.parametrize("shell_name", ["legacy", "modern"])
def test_set_up_agent_action_opens_dialog_in_both_shells(
    make_window: Callable[[], MainWindow], app: QApplication, tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch, shell_name: str,
) -> None:
    from tededit.ui.agent_setup_dialog import AgentSetupDialog

    roaming: Path = tmp_path / "redirected-roaming"
    monkeypatch.setenv("APPDATA", str(roaming))
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path / "profile"))
    opened: list[AgentSetupDialog] = []

    def record_dialog_opened(dialog: AgentSetupDialog) -> int:
        assert dialog.windowTitle() == "Set up agent"
        assert dialog.plan is not None
        assert dialog.plan.config_file == roaming / "Claude/claude_desktop_config.json"
        assert str(dialog.plan.config_file) in dialog.preview.toPlainText()
        opened.append(dialog)
        return 0

    monkeypatch.setattr(AgentSetupDialog, "exec", record_dialog_opened)
    window: MainWindow = make_window()
    window._replace_shell(shell_name)
    app.processEvents()
    menus: list[QMenu] = [action.menu() for action in window.menuBar().actions()
                         if action.menu() is not None]
    actions: list[QAction] = []
    while menus:
        menu: QMenu = menus.pop()
        action: QAction
        for action in menu.actions():
            if action.menu() is not None:
                menus.append(action.menu())
            elif action.data() == "agent.setup":
                actions.append(action)
    assert len(actions) == 1
    assert actions[0].isEnabled() and actions[0].isVisible()
    actions[0].trigger()
    assert len(opened) == 1 and opened[0].parent() is window
    assert not roaming.exists()
