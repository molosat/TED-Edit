"""Classic cinematic presentation and single-editor moves; no real profile IO."""

from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import shiboken6
from PySide6.QtCore import QCoreApplication, QEvent

import pytest
from PySide6.QtWidgets import QApplication, QTabBar, QSlider

from tededit.cinematic import CinematicDocument, codec
from tededit.replay import ReplayDocument
from tededit.document import MapDocument
from tededit.ui.classic.cinematic import CinematicTracks, TRACK_TABS
from tededit.ui.main_window import MainWindow
from tededit.ui.classic.lazy_dock import LazyDock
from tededit.ui.classic.pane import DEFAULT_TIMELINE_END_FRAME, ClassicPage, cinematic_timeline_range
from tededit.ui.classic import pane as pane_module
from tededit.ui.cinematics import CinematicsEditor
from tededit.ui.events_dock import EventsEditor
from tededit.ui.key_strip import KeyStrip
from test_ui_interface_switch import switch
from test_ui_shells import app, fake_3d, make_window, make_map  # noqa: F401

SELECTED_FRAME = 37
SECOND_FRAME = 61
NARROW_WIDTH_PX = 220
LATER_FRAME = 1200
ROWS_WITH_ADDITION = 2


@pytest.fixture
def cinematic_window(make_window: Callable[[], MainWindow]) -> MainWindow:
    window: MainWindow = make_window()
    cinematic: CinematicDocument = CinematicDocument(codec().new_tec())
    cinematic.add_key(0, SELECTED_FRAME)
    replay: ReplayDocument = ReplayDocument.new("synthetic.ted")
    replay.add_entry("Move", SELECTED_FRAME, 0, [])
    window.session.set_document("cinematic", cinematic)
    window.session.set_document("replay", replay)
    camera_bytes: bytes = cinematic.tec.to_bytes()
    replay_bytes: bytes = replay.to_bytes()
    # A first visit can have no selected track; attaching must still build one body.
    window.session.set_record("cinematic.slot", None)
    window.shell.tool_pane.select_page("cinematics")
    QApplication.processEvents()
    assert cinematic.tec.to_bytes() == camera_bytes and replay.to_bytes() == replay_bytes
    return window


def tracks(window: MainWindow) -> CinematicTracks:
    return window.shell.tool_pane.pages["cinematics"].controls["cinematics.slot"][0]


def test_tabs_in_the_original_order_single_row(cinematic_window: MainWindow) -> None:
    tab_bar: QTabBar = tracks(cinematic_window).tabs
    assert tuple(tab_bar.tabText(index) for index in range(tab_bar.count())) == ("Camera", "Target", "Events", "FOV", "Roll", "Shake", "Fog")
    tab_bar.setFixedWidth(NARROW_WIDTH_PX)
    QApplication.processEvents()
    assert tab_bar.usesScrollButtons()
    assert len({tab_bar.tabRect(index).y() for index in range(tab_bar.count())}) == 1
    window: MainWindow = cinematic_window
    timeline: QSlider = window.shell.tool_pane.pages["cinematics"].controls["cinematics.frame"][0]
    window.controllers.cinematics.set("frame", LATER_FRAME)
    window.shell.tool_pane.pages["cinematics"].refresh()
    assert timeline.maximum() >= LATER_FRAME and timeline.value() == LATER_FRAME
    assert all(tab_bar.tabRect(index).right() < tab_bar.tabRect(index + 1).left()
               for index in range(tab_bar.count() - 1))


def test_tab_selects_the_track_slot(cinematic_window: MainWindow) -> None:
    window: MainWindow = cinematic_window
    for index, (_label, slot) in enumerate(TRACK_TABS):
        if slot is None:
            continue
        tracks(window).tabs.setCurrentIndex(index)
        assert window.controllers.cinematics.get("slot") == slot
        assert window.cinematics_dock.slot_id == slot
        assert window.cinematics_dock.editor.parentWidget() is tracks(window).homes["cinematics"]

    tracks(window).tabs.setCurrentIndex(0)
    window.session.cinematic_document.add_key(0, SECOND_FRAME)
    QApplication.processEvents()
    strip: KeyStrip = window.shell.tool_pane.pages["cinematics"].controls["cinematic_key_strip"][0]
    assert SECOND_FRAME in strip.keys


def test_events_tab_hosts_the_replay_editor(cinematic_window: MainWindow) -> None:
    host: CinematicTracks = tracks(cinematic_window)
    slot: int = cinematic_window.controllers.cinematics.get("slot")
    host.select_events()
    assert cinematic_window.controllers.cinematics.get("slot") == slot
    assert cinematic_window.events_dock.editor.parentWidget() is host.homes["events"]
    assert cinematic_window.events_dock.table.rowCount() == 1
    assert host.homes["cinematics"].isHidden()


def test_replay_events_command_opens_the_events_tab(cinematic_window: MainWindow) -> None:
    window: MainWindow = cinematic_window
    window.shell.tool_pane.select_page("objects")
    window.controllers.registry.run("tool.events")
    assert window.shell.tool_pane.current_page_id == "cinematics"
    assert tracks(window).tabs.tabText(tracks(window).tabs.currentIndex()) == "Events"
    assert window.events_dock.editor.parentWidget() is tracks(window).homes["events"]


@pytest.mark.parametrize("name, kind", (("cinematics", "cinematic"), ("events", "replay")))
def test_editor_body_moves_to_the_panel_and_back(cinematic_window: MainWindow, name: str, kind: str) -> None:
    window: MainWindow = cinematic_window
    host: CinematicTracks = tracks(window)
    if name == "events":
        host.select_events()
    dock: LazyDock = window.shell.docks[name]
    editor: CinematicsEditor | EventsEditor = dock.editor
    editor_class: type[CinematicsEditor] | type[EventsEditor] = CinematicsEditor if kind == "cinematic" else EventsEditor
    assert len([candidate for candidate in window.findChildren(editor_class)
                if candidate.binder._binder is window.shell.binder]) == 1
    document: CinematicDocument | ReplayDocument = editor.document
    editor.table.selectRow(0)
    window.session.set_playback(kind, SECOND_FRAME)
    before_bytes: bytes = document.tec.to_bytes() if kind == "cinematic" else document.to_bytes()
    for visible in (True, False, True, False):
        window.session.set_playback(kind, SECOND_FRAME)
        dock.setVisible(visible)
        QApplication.processEvents()
        assert dock.editor is editor and editor.document is document
        assert editor.table.currentRow() == 0 and editor.table.rowCount() == 1
        assert window.session.playback[kind] == SECOND_FRAME
        assert editor.parentWidget() is (dock.body_dock.widget().viewport() if visible else host.homes[name])
        assert document.can_undo
        document.undo()
        assert (len(document.slot(0).records) if kind == "cinematic" else len(document.entries)) == 0
        document.redo()
        assert (document.tec.to_bytes() if kind == "cinematic" else document.to_bytes()) == before_bytes

    window.shell.tool_pane.select_page("objects")
    if kind == "cinematic":
        document.add_key(0, SECOND_FRAME)
    else:
        document.add_entry("Move", SECOND_FRAME, 0, [])
    assert editor.table.rowCount() == 1
    window.session.set_playback(kind, SECOND_FRAME)
    dock.show()
    QApplication.processEvents()
    assert editor.table.rowCount() == ROWS_WITH_ADDITION
    assert editor.table.currentRow() == 0 and window.session.playback[kind] == SECOND_FRAME
    dock.hide()
    window.shell.tool_pane.select_page("cinematics")
    assert editor.parentWidget() is host.homes[name]


def test_playback_survives_page_switch_and_swap(
    cinematic_window: MainWindow, app: QApplication, monkeypatch: pytest.MonkeyPatch,
) -> None:
    window: MainWindow = cinematic_window
    def keep_clock_manual(*_arguments: object) -> None:
        # Swap resume may restart the timer; deterministic ticks test state, not wall time.
        return None

    window.controllers.cinematics.set("end_frame", SECOND_FRAME)
    for kind, controller in (("cinematic", window.controllers.cinematics), ("replay", window.controllers.events)):
        window.session.set_playback(kind, SELECTED_FRAME)
        controller.clock.play()
        window.session.set_playback(kind, SELECTED_FRAME)
        controller.clock._timer.stop()
        monkeypatch.setattr(controller.clock._timer, "start", keep_clock_manual)
    window.shell.tool_pane.select_page("objects")
    assert switch(window, app, "modern")[0]
    assert switch(window, app, "legacy")[0]
    window.shell.tool_pane.select_page("cinematics")
    tracks(window).select_events()
    assert window.session.playback == {"cinematic": SELECTED_FRAME, "replay": SELECTED_FRAME}
    assert window.events_dock.current_frame.value() == SELECTED_FRAME
    assert window.controllers.cinematics.clock.state == window.controllers.events.clock.state == "playing"


def test_visits_tabs_and_body_moves_save_identical_bytes(
    cinematic_window: MainWindow, tmp_path: Path, make_map: Callable[[], tuple[MapDocument, bytes]],
) -> None:
    window: MainWindow = cinematic_window
    cinematic: CinematicDocument = window.session.cinematic_document
    replay: ReplayDocument = window.session.replay_document
    map_document: MapDocument
    map_bytes: bytes
    map_document, map_bytes = make_map()
    window.show_document(map_document)
    window.session.set_document("cinematic", cinematic)
    window.session.set_document("replay", replay)
    camera_bytes: bytes = cinematic.tec.to_bytes()
    replay_bytes: bytes = replay.to_bytes()
    window.shell.tool_pane.select_page("objects")
    window.shell.tool_pane.select_page("cinematics")
    for index in range(tracks(window).tabs.count()):
        tracks(window).tabs.setCurrentIndex(index)
    for name in ("cinematics", "events"):
        window.shell.docks[name].show()
        window.shell.docks[name].hide()
    camera_path: Path = tmp_path / "camera.tec"
    replay_path: Path = tmp_path / "events.rec"
    map_path: Path = tmp_path / "unchanged.ted"
    map_document.save_copy(map_path)
    cinematic.save(camera_path)
    replay.save(replay_path)
    assert map_path.read_bytes() == map_bytes
    assert camera_path.read_bytes() == camera_bytes
    assert replay_path.read_bytes() == replay_bytes


@pytest.mark.parametrize("name, kind", (("cinematics", "cinematic"), ("events", "replay")))
def test_built_panel_without_page_catches_up_after_swap(
    make_window: Callable[[], MainWindow], app: QApplication, name: str, kind: str,
) -> None:
    window: MainWindow = make_window()
    cinematic: CinematicDocument = CinematicDocument(codec().new_tec())
    cinematic.add_key(0, SELECTED_FRAME)
    replay: ReplayDocument = ReplayDocument.new("synthetic.ted")
    replay.add_entry("Move", SELECTED_FRAME, 0, [])
    window.session.set_document("cinematic", cinematic)
    window.session.set_document("replay", replay)
    dock: LazyDock = window.shell.docks[name]
    dock.show()
    editor: CinematicsEditor | EventsEditor = dock.editor
    assert dock.page_home is None and "cinematics" not in window.shell.tool_pane.pages
    assert switch(window, app, "modern")[0]
    if kind == "cinematic":
        cinematic.add_key(0, SECOND_FRAME)
    else:
        replay.add_entry("Move", SECOND_FRAME, 0, [])
    window.session.set_playback(kind, SECOND_FRAME)
    assert switch(window, app, "legacy")[0]
    assert dock.editor is editor and dock.page_home is None
    assert not editor._classic_stale
    assert editor.table.rowCount() == ROWS_WITH_ADDITION
    assert editor.current_frame.value() == SECOND_FRAME


@pytest.mark.parametrize("name", ("cinematics", "events"))
def test_failed_page_returns_retained_editor_to_dock(
    make_window: Callable[[], MainWindow], monkeypatch: pytest.MonkeyPatch, name: str,
) -> None:
    window: MainWindow = make_window()
    dock: LazyDock = window.shell.docks[name]
    editor: CinematicsEditor | EventsEditor = dock.ensure_built().editor
    original_refresh: Callable[[ClassicPage], None] = ClassicPage.refresh

    def fail_after_editor_moved(page: ClassicPage) -> None:
        original_refresh(page)
        if page.spec.id == "cinematics":
            host: CinematicTracks = page.controls["cinematics.slot"][0]
            if name == "events":
                host.select_events()
            assert editor.parentWidget() is host.homes[name]
            raise RuntimeError("page construction failed after reparenting")

    with monkeypatch.context() as patch:
        patch.setattr(ClassicPage, "refresh", fail_after_editor_moved)
        with pytest.raises(RuntimeError, match="after reparenting"):
            window.shell.tool_pane.select_page("cinematics")
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    assert shiboken6.isValid(editor)
    assert dock.page_home is None
    assert dock.body_dock.widget().widget() is editor
    assert all(candidate.page_home is None for key, candidate in window.shell.docks.items()
               if key in ("cinematics", "events"))
    assert window.shell.tool_pane.select_page("cinematics")
    if name == "events":
        tracks(window).select_events()
    assert dock.editor is editor and editor.parentWidget() is tracks(window).homes[name]


@pytest.mark.parametrize("match_count", (0, 2))
def test_unresolvable_selected_object_does_not_abort_refresh(
    cinematic_window: MainWindow, make_map: Callable[[], tuple[MapDocument, bytes]],
    monkeypatch: pytest.MonkeyPatch, match_count: int,
) -> None:
    window: MainWindow = cinematic_window
    document: MapDocument = make_map()[0]
    window.show_document(document)
    object_id: int = SELECTED_FRAME
    monkeypatch.setattr(document, "object_occurrences", lambda: {
        object_id: [SimpleNamespace(type_crc=0)] * match_count,
    })
    window.session.set_selection((object_id,))
    assert window.shell.tool_pane.select_page("cinematics")
    page: ClassicPage = window.shell.tool_pane.pages["cinematics"]
    page.refresh()
    assert page.controls["cinematic_selected_object"][0].text() == "Unavailable"


@pytest.mark.parametrize("name, kind", (("cinematics", "cinematic"), ("events", "replay")))
def test_hidden_editor_catch_up_uses_session_selection(
    cinematic_window: MainWindow, name: str, kind: str,
) -> None:
    window: MainWindow = cinematic_window
    if name == "events":
        tracks(window).select_events()
    editor: CinematicsEditor | EventsEditor = window.shell.docks[name].editor
    editor.table.selectRow(0)
    window.shell.tool_pane.select_page("objects")
    if kind == "cinematic":
        editor.document.add_key(0, SECOND_FRAME)
    else:
        editor.document.add_entry("Move", SECOND_FRAME, 0, [])
    record_key: str = "cinematic.row" if kind == "cinematic" else "replay.row"
    window.session.set_record(record_key, 1)
    assert editor.table.rowCount() == 1 and editor._classic_stale
    window.shell.tool_pane.select_page("cinematics")
    assert editor.table.rowCount() == ROWS_WITH_ADDITION
    assert editor.table.currentRow() == window.session.record(record_key) == 1


def test_events_route_reveals_pane_and_propagates_refusal(
    cinematic_window: MainWindow, monkeypatch: pytest.MonkeyPatch,
) -> None:
    window: MainWindow = cinematic_window
    window.shell.tool_pane.hide()
    raise_pane: Mock = Mock()
    monkeypatch.setattr(window.shell.tool_pane, "raise_", raise_pane)
    assert window.shell.show_tool_page("events")
    assert not window.shell.tool_pane.isHidden()
    raise_pane.assert_called_once_with()
    window.shell.tool_pane.hide()
    monkeypatch.setattr(window.shell.tool_pane, "select_page", lambda _page: False)
    assert not window.shell.show_tool_page("events")
    assert window.shell.tool_pane.isHidden()


def test_playback_reuses_timeline_and_strip_until_content_or_slot_changes(
    cinematic_window: MainWindow, monkeypatch: pytest.MonkeyPatch,
) -> None:
    window: MainWindow = cinematic_window
    page: ClassicPage = window.shell.tool_pane.pages["cinematics"]
    strip: KeyStrip = page.controls["cinematic_key_strip"][0]
    scan_range: Mock = Mock(wraps=pane_module.cinematic_timeline_range)
    rebuild_keys: Mock = Mock(wraps=strip.set_keys)
    monkeypatch.setattr(pane_module, "cinematic_timeline_range", scan_range)
    monkeypatch.setattr(strip, "set_keys", rebuild_keys)
    for frame in (SELECTED_FRAME, SECOND_FRAME, LATER_FRAME):
        window.session.set_playback("cinematic", frame)
        page.refresh()
    scan_range.assert_not_called()
    rebuild_keys.assert_not_called()
    timeline: QSlider = page.controls["cinematics.frame"][0]
    assert timeline.value() == timeline.maximum() == LATER_FRAME
    document: CinematicDocument = window.session.cinematic_document
    document.add_key(0, SECOND_FRAME)
    page.refresh()
    assert scan_range.call_count == rebuild_keys.call_count == 1
    assert SECOND_FRAME in strip.keys
    window.controllers.cinematics.set("slot", 1)
    page.refresh()
    assert scan_range.call_count == 1 and rebuild_keys.call_count == ROWS_WITH_ADDITION
    assert strip.keys == ()
    replacement: CinematicDocument = CinematicDocument(codec().new_tec())
    replacement.add_key(0, LATER_FRAME)
    window.session.set_document("cinematic", replacement)
    page.refresh()
    assert scan_range.call_count == ROWS_WITH_ADDITION
    assert LATER_FRAME in strip.keys


def test_timeline_range_covers_key_durations_and_live_frame_limits() -> None:
    document: CinematicDocument = CinematicDocument(codec().new_tec())
    document.add_key(0, -SELECTED_FRAME)
    document.add_key(1, LATER_FRAME)
    document.set_key_field(1, 0, "duration", SECOND_FRAME)
    assert cinematic_timeline_range(None, 0, 0) == (0, DEFAULT_TIMELINE_END_FRAME)
    assert cinematic_timeline_range(document, 0, 0) == (-SELECTED_FRAME, LATER_FRAME + SECOND_FRAME)
    assert cinematic_timeline_range(document, -LATER_FRAME, LATER_FRAME + LATER_FRAME) == (
        -LATER_FRAME, LATER_FRAME + LATER_FRAME,
    )
