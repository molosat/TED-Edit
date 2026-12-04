"""Cinematics, Events and Environment in Modern Tool Details (Phase 4 verification criteria, I1-I16, §3)."""
from time import perf_counter

import pytest
from PySide6.QtCore import Qt
from PySide6.QtGui import QAction
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QLineEdit, QPushButton

from editing_helpers import app, fake_3d, flat_map, make_window  # noqa: F401
from test_features import feature_map, settings_map  # noqa: F401
from test_ui_interface_switch import switch
from tededit.ui.cinematics import CinematicsDock, CinematicsEditor
from tededit.ui.events_dock import EventsEditor
from tededit.ui.settings_dock import EnvironmentEditor
from tededit.ui.shells import right_panel
from tededit.ui.shells.right_panel import PREBUILD_INPUT_QUIET_MS, PREBUILT
from tededit.ui.theme.widgets import ValueSlider

PAGES = {"cinematics": CinematicsEditor, "events": EventsEditor, "environment": EnvironmentEditor}
KEYS = {"cinematics": "cinematics.keys", "events": "events.entries", "environment": "environment.fields"}
CONTEXT_BAR_FRAME = 240


@pytest.fixture
def modern_map(make_window, app, flat_map):
    window = make_window()
    window.show_document(flat_map)
    assert switch(window, app, "modern")[0]
    app.processEvents()
    return window


def cinematics_page(window):
    shell = window.shell
    assert shell.activate_entry("Cinematics")
    panel = shell.right_panel
    panel.focus_details("cinematics")
    editor = panel.controls["cinematics.keys"]
    assert isinstance(editor, CinematicsEditor)
    return panel, editor


def edit_position(editor: CinematicsEditor | CinematicsDock, value: float) -> None:
    coordinate = ("position", 0)
    if isinstance(editor, CinematicsEditor):
        field = editor.selected_key_fields[coordinate]
    else:
        field = editor.table.cellWidget(0, editor.columns.index(coordinate))
    field.setValue(value)
    field.editingFinished.emit()


def test_pinned_editor_targets_its_document(modern_map, app, tmp_path):
    window = modern_map
    hub, session, doc = window.controllers, window.controllers.session, window.document
    panel, editor = cinematics_page(window)
    editor.new_cinematic()
    editor.add_key()
    tec = tmp_path / "shot.tec"
    assert hub.cinematics.save_as(tec)
    panel.pin(True)
    assert window.shell.activate_entry("Height")
    assert panel.controller_id == "cinematics" and editor.isVisibleTo(panel)   # the pin keeps the page
    assert hub.strokes.begin(16, 16)
    hub.end_stroke()
    labels, data = doc.history.labels, doc.preview_bytes
    assert labels and doc.dirty and session.target == "map"
    cinematic = session.document("cinematic")
    before = cinematic.key(0, 0).position[0]
    edit_position(editor, before + 40.)
    assert cinematic.key(0, 0).position[0] == before + 40.
    assert session.target == "cinematic"
    assert panel.history.document_selector.currentData() == "cinematic"
    assert panel.target_text() == "Cinematic: shot.tec (unsaved)"
    assert hub.registry.run("edit.undo")                         # Undo follows the edited document
    assert cinematic.key(0, 0).position[0] == before
    assert doc.history.labels == labels and doc.preview_bytes == data and doc.dirty
    edit_position(editor, before + 40.)
    hub.registry.run("cinematic.save")
    assert tec.read_bytes() == cinematic.tec.to_bytes() and not cinematic.dirty
    assert doc.dirty and doc.history.labels == labels
    assert panel.target_text() == "Cinematic: shot.tec"
    assert hub.strokes.begin(8, 8)                                # a map edit retargets Undo
    hub.end_stroke()
    assert session.target == "map" and panel.history.document_selector.currentData() == "map"


def test_events_through_cinematics_and_palette(modern_map, app):
    window = modern_map
    shell, hub = window.shell, window.controllers
    panel, _editor = cinematics_page(window)
    button = panel.pages["cinematics"][0].findChild(QPushButton, "tool.events")
    assert button is not None and button.text() == "Replay Events"
    assert shell.activate_entry("Height")
    panel.focus_details("cinematics")
    button.click()
    app.processEvents()
    assert hub.tool() == "Cinematics" and shell.rail_buttons["Cinematics"].isChecked()
    assert panel.controller_id == "events" and isinstance(panel.controls["events.entries"], EventsEditor)
    assert panel.current_tab() == "Tool Details" and panel.target_text() == "Replay: none open"
    # The palette finds the command by its label and by the editor's pane name.
    from tededit.controllers.search import search_registry
    for text in ("Replay Events", "Events"):
        assert "tool.events" in [result.id for result in search_registry(hub.registry, text)[:5]], text
    assert shell.activate_entry("Height") and panel.controller_id == "height"
    window.command_dispatcher.dispatch("tool.events")
    app.processEvents()
    assert panel.controller_id == "events" and hub.tool() == "Cinematics"


def test_swap_keeps_pending_track_and_cancels_zone_stroke(make_window, app, feature_map):
    window = make_window()
    document, _ = feature_map
    window.show_document(document)
    hub, session = window.controllers, window.controllers.session
    assert switch(window, app, "modern")[0]
    panel, editor = cinematics_page(window)
    editor.new_cinematic()
    editor.add_key()
    session.set_playback("cinematic", 120)
    editor.table.selectRow(0)
    assert window.shell.activate_entry("Tracks")
    tracks, zones = hub.tracks, hub.zones
    assert tracks.start_at(10., 10.) and tracks.extend_at(30., 10.)
    points = tuple(tracks.pending.points)
    zones.select_record(0)
    zones.set("brush", "Square")
    assert zones.begin_stroke("paint")
    zones.stroke_to(2.5, 2.5)
    labels = {kind: session.history_entries(kind) for kind in ("map", "cinematic", "replay")}
    data, playback, records = document.preview_bytes, dict(session.playback), dict(session.records)
    row = editor.table.currentRow()
    for _ in range(5):
        assert switch(window, app, "legacy")[0]
        assert switch(window, app, "modern")[0]
    assert tuple(tracks.pending.points) == points and tracks.pending.active
    assert zones.stroke is None
    assert {kind: session.history_entries(kind) for kind in labels} == labels
    assert document.preview_bytes == data and session.playback == playback and session.records == records
    editor = window.shell.right_panel.pages["cinematics"][1]["cinematics.keys"]
    assert editor.table.currentRow() == row


def hold_prebuild(panel):
    """Hold the idle prebuild for the rest of the test: its timer stays
    active with a long interval, so a prebuild already chained returns at
    once ("a later open rescheduled it") and none starts."""
    panel._prebuild_timer.setInterval(3_600_000)
    panel._prebuild_timer.start()


def test_tool_details_open_budget(modern_map, app):
    """Informational offscreen (M3's native exit gates it): 150 ms first, 30 ms after.

    Each timed open builds or shows its own page only (M13 verification criteria): the idle
    prebuild (one PREBUILT page per idle turn, PREBUILD_DELAY_MS after the
    switch) is held, and a prebuild turn already due at each open is
    queued on purpose, so it cannot land in a measured processEvents. It
    did on a loaded machine: a reuse open of 115 ms after a first open of 31
    ms, with the next pages' first opens cheap because they were prebuilt."""
    from tededit.ui.shells.right_panel import PREBUILT
    from tededit.ui.timers import call_later
    window = modern_map
    panel = window.shell.right_panel
    panel._prebuild_timer.stop()       # as if PREBUILD_DELAY_MS passed (a loaded machine): a turn may run
    hold_prebuild(panel)
    times, opened = {}, set(panel.pages) & set(PREBUILT)       # none, unless built before the hold
    for page in ("cinematics", "events", "environment"):
        call_later(0, panel, panel.prebuild)            # a prebuild turn due during the open
        started = perf_counter()
        panel.focus_details(page)
        app.processEvents()
        first = (perf_counter() - started) * 1000
        opened.add(page)
        assert set(panel.pages) & set(PREBUILT) == opened, sorted(panel.pages)
        panel.focus_details("height")
        app.processEvents()
        call_later(0, panel, panel.prebuild)
        started = perf_counter()
        panel.focus_details(page)
        app.processEvents()
        times[page] = (first, (perf_counter() - started) * 1000)
        assert set(panel.pages) & set(PREBUILT) == opened, sorted(panel.pages)
        assert isinstance(panel.controls[KEYS[page]], PAGES[page])
    print("TOOL DETAILS OPEN ms", {page: tuple(round(t) for t in pair) for page, pair in times.items()})
    assert all(later <= first + 5 for first, later in times.values())   # later opens reuse the page


def test_sequence_edits_in_modern_match_legacy(make_window, app, flat_map, tmp_path):
    """One cinematic script run through the Legacy dock and the Modern page gives the same bytes."""
    results = {}
    for shell_name in ("legacy", "modern"):
        window = make_window()
        window.show_document(flat_map)
        if shell_name == "modern":
            assert switch(window, app, "modern")[0]
            _panel, editor = cinematics_page(window)
        else:
            editor = window.cinematics_dock
        editor.new_cinematic()
        editor.add_key()
        edit_position(editor, 40.)
        editor.timeline.setValue(100)
        editor.add_key()
        editor.tracks.setCurrentIndex(editor.tracks.findData(1))
        editor.add_key()
        editor.delete_key()
        editor.undo()
        cinematic = window.controllers.session.document("cinematic")
        results[shell_name] = (cinematic.tec.to_bytes(), window.controllers.session.playback["cinematic"])

    assert results["legacy"] == results["modern"]


def test_cinematics_and_environment_bars(modern_map, app):
    window = modern_map
    shell = window.shell
    assert shell.activate_entry("Cinematics")
    bar = shell.context_bar
    assert {"cinematics.slot", "cinematics.frame"} <= set(bar.controls)
    assert {"cinematic.add_key", "cinematic.delete_key"} <= {b.objectName() for b in bar.findChildren(QPushButton)}
    frame: ValueSlider = bar.controls["cinematics.frame"]
    assert frame.slider is None
    frame_field: QLineEdit = frame.lineEdit()
    frame_field.setFocus()
    frame_field.selectAll()
    QTest.keyClicks(frame_field, str(CONTEXT_BAR_FRAME))
    QTest.keyClick(frame_field, Qt.Key.Key_Return)
    assert window.controllers.session.playback["cinematic"] == CONTEXT_BAR_FRAME
    window.controllers.registry.run("cinematic.new")
    assert window.controllers.cinematics.document is not None
    app.processEvents()
    auto_key_action: QAction = next(action for action in bar.more_menu.actions()
                                     if action.objectName() == "cinematics.auto_key")
    auto_key_action.trigger()
    editor: CinematicsEditor = shell.right_panel.controls["cinematics.keys"]
    assert editor.auto_key.hasFocus()
    assert shell.activate_entry("Environment")
    assert "environment.environment" in bar.controls
    assert {"environment.add", "environment.remove", "environment.mirror_sun"} <= {
        b.objectName() for b in bar.findChildren(QPushButton)}
    panel = shell.right_panel
    assert panel.controller_id == "environment" and panel.target_text() == "Map"
    assert set(panel.controls) == {"environment.fields"}   # the page editor shows the rest


def _first_unbuilt_page(panel) -> str:
    return next(page for page in PREBUILT if page not in panel.pages)


def test_prebuild_waits_for_an_open_stroke(modern_map) -> None:
    """A page build under a held stroke would stall it for a whole GUI turn."""
    panel = modern_map.shell.right_panel
    built: set[str] = set(panel.pages)
    pending: str = _first_unbuilt_page(panel)
    assert modern_map.document.begin_stroke("Held")
    panel._prebuild_timer.stop()
    panel.prebuild()
    assert set(panel.pages) == built and panel._prebuild_timer.isActive()
    modern_map.document.end_stroke()
    panel._prebuild_timer.stop()
    panel.prebuild()
    assert set(panel.pages) == built | {pending}


def test_prebuild_waits_for_quiet_after_input(modern_map, monkeypatch) -> None:
    panel = modern_map.shell.right_panel
    built: set[str] = set(panel.pages)
    pending: str = _first_unbuilt_page(panel)
    monkeypatch.setattr(right_panel, "milliseconds_since_input", lambda: PREBUILD_INPUT_QUIET_MS - 1)
    panel._prebuild_timer.stop()
    panel.prebuild()
    assert set(panel.pages) == built and panel._prebuild_timer.isActive()
    monkeypatch.setattr(right_panel, "milliseconds_since_input", lambda: PREBUILD_INPUT_QUIET_MS)
    panel._prebuild_timer.stop()
    panel.prebuild()
    assert set(panel.pages) == built | {pending}


def test_environment_page_follows_a_new_map_and_prebuilds_at_idle(modern_map, app, tmp_path):
    """Modern has no Legacy dock configure: the Environment page follows the
    session's map, and Tool Details pages build at idle after a map opens."""
    import numpy as np
    from editing_helpers import make_editable_map
    from test_ui_shells import run_until
    window = modern_map
    panel = window.shell.right_panel
    assert not set(PREBUILT) & set(panel.pages)   # not in the turns right after the switch
    run_until(app, lambda: set(PREBUILT) <= set(panel.pages), timeout=5000)
    editor = panel.pages["environment"][1]["environment.fields"]
    assert editor.document is window.document and not editor._deferred
    # Built hidden, its editors still hold the map's values (a switch prepares them).
    assert all(field.displayed_document is window.document for field in editor.editors.values())
    assert switch(window, app, "legacy")[0] and switch(window, app, "modern")[0]
    (tmp_path / "second").mkdir()
    window.show_document(make_editable_map(tmp_path / "second", np.ones((33, 33), dtype=np.int16)))
    assert editor.document is window.document and editor._deferred   # hidden: built at idle
    run_until(app, lambda: not editor._deferred, timeout=5000)
    assert editor.editors and all(field.displayed_document is window.document for field in editor.editors.values())
    panel.focus_details("environment")
    app.processEvents()
    assert panel.controls["environment.fields"] is editor and editor.document is window.document


def test_undo_action_follows_a_pinned_edit_and_a_map_save_keeps_it(modern_map, app, tmp_path):
    """The window's Undo/Redo actions (Ctrl+Z) follow Session.target, and a
    map save, which notifies without editing, does not retarget Undo."""
    window = modern_map
    hub, session, doc = window.controllers, window.controllers.session, window.document
    panel, editor = cinematics_page(window)
    editor.new_cinematic()
    editor.add_key()
    hub.registry.run("edit.undo")   # the empty map history stays empty; the add_key is undone
    editor.add_key()
    panel.pin(True)
    assert window.shell.activate_entry("Height")
    assert not doc.history.labels and session.target == "cinematic"
    cinematic = session.document("cinematic")
    before = cinematic.key(0, 0).position[0]
    session.set_target("map")
    app.processEvents()
    assert not window.undo_action.isEnabled()                     # nothing to undo on the map
    edit_position(editor, before + 40.)
    app.processEvents()
    assert session.target == "cinematic"
    assert window.undo_action.isEnabled() and window.undo_action.text() == hub.session_controller.undo_text()
    window.undo_action.trigger()
    assert cinematic.key(0, 0).position[0] == before
    assert window.redo_action.isEnabled()
    edit_position(editor, before + 40.)
    assert hub.strokes.begin(16, 16)
    hub.end_stroke()
    assert session.target == "map"
    edit_position(editor, before + 80.)
    assert session.target == "cinematic"
    doc.save()                                                     # Ctrl+S saves the map
    assert not doc.dirty and session.target == "cinematic"
    window.undo_action.trigger()
    assert cinematic.key(0, 0).position[0] == before + 40. and doc.history.labels


def test_hidden_environment_page_refreshes_once_at_idle(modern_map, app):
    from test_ui_shells import run_until
    window = modern_map
    panel = window.shell.right_panel
    panel.focus_details("environment")
    app.processEvents()
    editor = panel.controls["environment.fields"]
    panel.focus_details("height")
    app.processEvents()
    assert not editor.isVisible()
    calls = []
    original = editor._refresh_environments
    editor._refresh_environments = lambda *a: (calls.append(1), original(*a))[1]
    for _ in range(3):
        window.document._notify()                                  # three map edits
    assert not calls and editor._stale
    run_until(app, lambda: not editor._stale, timeout=5000)
    assert calls == [1]
    window.document._notify()
    panel.focus_details("environment")                             # shown: refreshed at once
    assert calls == [1, 1] and not editor._stale


def test_switch_right_after_a_settings_edit_keeps_it(make_window, app, settings_map):
    """A hidden Environment page refreshes at idle; a switch inside that window
    must not stage the page's old values as pending edits (reverting the edit)."""
    from test_ui_shells import run_until
    from tededit import fields
    from tededit.ui.shells.right_panel import PREBUILT
    from tededit.ui.settings_dock import WATER_FIELDS
    window = make_window()
    window.show_document(settings_map[0])
    assert switch(window, app, "modern")[0]
    panel, doc = window.shell.right_panel, window.document
    run_until(app, lambda: set(PREBUILT) <= set(panel.pages), timeout=5000)
    editor = panel.pages["environment"][1]["environment.fields"]
    assert not editor.isVisible() and not editor._deferred
    field = next(f for f in editor.editors.values() if f.spins and f.isEnabled() and f.spec.group != "Layer materials"
                 and f.spec.name not in WATER_FIELDS.values() and f.spec.codec_name.startswith("f32"))
    name, target = field.spec.name, editor.target(field.spec)
    old = fields.read_value(doc, name, target)
    new = (old + 1.0) if isinstance(old, float) else tuple(v + 1.0 for v in old)
    assert doc.set_field(name, target, new) is not False
    labels = list(doc.history.labels)
    assert editor._stale                                           # hidden: refresh pending
    assert switch(window, app, "legacy")[0]
    assert fields.read_value(doc, name, target) == new and list(doc.history.labels) == labels


def test_hidden_page_builds_without_accessibility_notifications(modern_map, monkeypatch):
    """An attached accessibility client made every number box on a hidden page
    raise text events (~0.8 ms each); the build pauses them and then restores."""
    from PySide6.QtGui import QAccessible
    from tededit.document import MapDocument  # noqa: F401  (the annotation below)
    from tededit.ui import settings_dock
    active_during_build: list[bool] = []
    original_configure = settings_dock.EnvironmentEditor._configure

    def recording_configure(editor: settings_dock.EnvironmentEditor, document: "MapDocument | None") -> "bool | None":
        active_during_build.append(QAccessible.isActive())
        return original_configure(editor, document)

    monkeypatch.setattr(settings_dock.EnvironmentEditor, "_configure", recording_configure)
    was_active: bool = QAccessible.isActive()
    QAccessible.setActive(True)
    try:
        modern_map.shell.right_panel._build_page("environment")
        assert active_during_build and not any(active_during_build)
        assert QAccessible.isActive()
    finally:
        QAccessible.setActive(was_active)
