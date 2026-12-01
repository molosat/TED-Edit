"""Time-based cinematic and replay playback (Phase 5 M2 verification criteria: I4, I5,
K19, K25, K26, the recorded test results).

The clocks advance the session's playback frames on a time base and never
read or write the map; a swap pauses them and resumes them on success and on
rollback.
"""

import os

os.environ["QT_QPA_PLATFORM"] = "offscreen"

import pytest

pytest.importorskip("PySide6")
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QPushButton

from tededit.controllers import Controllers
from tededit.controllers.base import Prompts
from tededit.replay import ReplayDocument
from tededit.session import Session
from editing_helpers import app, fake_3d, make_window, object_map  # noqa: F401
from test_ui_interface_switch import switch
from test_ui_tool_details import cinematics_page


@pytest.fixture
def hub(app):
    doc = object_map()
    hub = Controllers(Session(), prompts=Prompts())
    hub.session.set_document("map", doc)
    hub.cinematics.set_sidecar(doc)
    hub.events.set_sidecar(doc)
    hub.cinematics.new()
    yield hub
    hub.cinematics.clock.stop()
    hub.events.clock.stop()


def states(clock):
    seen = []
    clock.state_changed.connect(seen.append)
    return seen


def test_play_advances_on_a_time_base_and_pauses_at_end(hub):
    c = hub.cinematics
    clock = c.clock
    assert clock.state == "stopped" and not clock._timer.isActive()
    assert c.set("start_frame", 20) and c.set("end_frame", 200)
    assert (clock.first_frame(), clock.last_frame()) == (20, 200)
    c.set("frame", 7)
    seen = states(clock)
    assert clock.play() and clock.state == "playing" and c.get("frame") == 20     # from stopped: at Start
    assert clock._timer.isActive() and clock._timer.interval() == 33
    assert clock._timer.timerType() == Qt.TimerType.PreciseTimer
    assert not clock.play()                                                         # already playing
    assert clock.tick(0.5) and c.get("frame") == 35                                 # 30 frames per second
    assert clock.tick(0.01) and c.get("frame") == 35                                # 0.3 of a frame carried
    assert clock.tick(0.03) and c.get("frame") == 36                                # 0.3 + 0.9 -> one frame
    assert not clock.tick(100.) and c.get("frame") == 200 and clock.state == "paused"
    assert not clock._timer.isActive()
    assert clock.play() and clock.state == "playing" and c.get("frame") == 200     # from paused: resumes
    assert clock.pause() and clock.state == "paused" and not clock.pause()
    assert not clock.tick(1.) and c.get("frame") == 200                             # paused clocks hold
    assert clock.stop() and clock.state == "stopped" and c.get("frame") == 20       # Stop rewinds to Start
    assert not clock.stop()
    assert seen == ["playing", "paused", "playing", "paused", "stopped"]
    hub.cinematics.set_document(None)
    assert not clock.play() and clock.state == "stopped"                            # nothing to play


def test_previous_next_keys_on_every_track(hub):
    c, doc = hub.cinematics, hub.cinematics.document
    for frame in (0, 100, 300):
        doc.add_key(0, frame)
    c.set("slot", 0)
    c.set("frame", 150)
    assert hub.registry.state("cinematic.next_key").enabled and hub.registry.state("cinematic.previous_key").enabled
    assert c.next_key() and c.get("frame") == 300
    assert not hub.registry.state("cinematic.next_key").enabled and not c.next_key()
    assert c.previous_key() and c.get("frame") == 100
    assert c.previous_key() and c.get("frame") == 0
    assert not hub.registry.state("cinematic.previous_key").enabled and not c.previous_key()
    doc.add_key(6, 50)                                 # Shake: the editor's dead case is not copied
    doc.add_key(6, 250)
    c.set("slot", 6)
    c.set("frame", 100)
    assert c.next_key() and c.get("frame") == 250
    assert c.previous_key() and c.get("frame") == 50
    c.set("slot", 3)                                   # an empty track: nothing either way
    assert not c.next_key() and not c.previous_key() and c.get("frame") == 50


def test_marker_press_during_playback_pauses_and_drags(hub):
    """Decision 3: a press on a marker while playing pauses the clock at that
    frame and starts the drag; it is never refused."""
    c = hub.cinematics
    assert c.seed_at(100., 100., 0.)
    assert c.set("end_frame", 300)
    clock = c.clock
    assert clock.play() and clock.tick(2.) and c.get("frame") == 60 and clock.state == "playing"
    camera = next(m for m in c.markers() if m.kind == "camera")
    assert c.set("auto_key", True)
    assert c.begin_marker_drag(camera) and c.drag is not None
    assert clock.state == "paused" and c.get("frame") == 60 and not clock._timer.isActive()
    c.drag_marker_to(140., 100., 0.)
    assert c.end_marker_drag() and c.key_row_at(0, 60) is not None    # Auto Key Frame added the key at 60
    assert c.get("frame") == 60 and clock.state == "paused"
    assert clock.play() and c.get("frame") == 60                        # resumes from the press frame
    seed_row: int | None = c.key_row_at(0, -1)
    assert seed_row is not None
    key = next(m for m in c.markers() if m.kind == "key" and m.slot == 0 and m.row == seed_row)
    assert c.begin_marker_drag(key) and clock.state == "paused"
    assert c.get("frame") == -1                                          # a key press jumps to its seed frame
    c.cancel_marker_drag()
    clock.stop()


def test_replay_playback_to_total_frames(make_window, app):
    window = make_window()
    doc = object_map()
    window.show_document(doc)
    hub = window.controllers
    events = hub.events
    events.new()
    replay = events.document
    replay.add_entry("Move", 5, 0, [11])
    replay.set_entry_field(0, "position", (90., 90., 0.))
    replay.add_entry("Move", 40, 0, [12])
    replay.set_entry_field(1, "position", (30., 30., 0.))
    assert events.set("total_frames", 300)
    clock = events.clock
    assert (clock.first_frame(), clock.last_frame()) == (0, 300)
    assert clock.play() and events.get("frame") == 0
    assert clock.tick(1.) and events.get("frame") == 30
    assert not clock.tick(100.) and events.get("frame") == 300 and clock.state == "paused"
    assert clock.stop() and events.get("frame") == 0
    events.set("frame", 40)
    app.processEvents()
    widths = sorted(item.pen().widthF() for item in window.view.replay_items if hasattr(item, "pen"))
    assert widths and widths[-1] == 2. and widths[0] == 1.   # the entry at the current frame is emphasised
    events.set("frame", 41)
    app.processEvents()
    assert all(item.pen().widthF() == 1. for item in window.view.replay_items if hasattr(item, "pen"))


def map_state(window):
    doc = window.document
    return id(doc), doc.preview_bytes, doc.path, doc.dirty, doc.history.labels


def test_playback_never_reloads_or_edits_the_map(make_window, app, monkeypatch, tmp_path):
    """K19, K25, K26: Play, 300 frames, Stop, leaving the tool, a replay open
    and a save never reload or edit the map."""
    from tededit.ui import main_window
    window = make_window()
    doc = object_map()
    window.show_document(doc)
    hub = window.controllers

    def refuse(*_a, **_k):
        raise AssertionError("open_map must never run during playback")
    monkeypatch.setattr(main_window.MainWindow, "open_map", refuse)
    assert hub.session_controller.set("tool", "Cinematics")
    hub.cinematics.new()
    assert hub.cinematics.seed_at(100., 100., 0.)
    before = map_state(window)
    assert before[3] is False
    clock = hub.cinematics.clock
    assert clock.play()
    clock._timer.setInterval(10 ** 6)          # the test drives the ticks; the real timer stays quiet
    for _ in range(300):
        clock.tick(1 / 30)
        app.processEvents()
    assert hub.cinematics.get("frame") == 300
    assert clock.stop()
    assert switch(window, app, "modern")[0]
    assert window.shell.activate_entry("Height")
    app.processEvents()
    path = tmp_path / "run.rec"
    ReplayDocument.new(str(doc.path), frame_count=900).save(path)
    assert hub.events.open(str(path)) and hub.events.document.path == path
    assert hub.cinematics.get("total_frames") == 900
    assert hub.events.clock.play()
    hub.events.clock._timer.setInterval(10 ** 6)
    for _ in range(60):
        hub.events.clock.tick(1 / 30)
        app.processEvents()
    assert hub.events.clock.stop()
    assert hub.cinematics.save_as(tmp_path / "run.tec")
    assert map_state(window) == before


def test_swap_pauses_and_resumes_playback(make_window, app):
    window = make_window()
    window.show_document(object_map())
    hub = window.controllers
    hub.cinematics.new()
    c, clock = hub.cinematics, hub.cinematics.clock
    assert clock.play()
    clock._timer.setInterval(10 ** 6)          # keep the real timer from ticking during the test
    c.set("frame", 40)
    seen = states(clock)
    frames = []
    hub.session.playback_changed.connect(lambda kind, frame: frames.append((kind, frame)))
    assert switch(window, app, "modern")[0]
    assert seen == ["paused", "playing"] and clock.state == "playing" and c.get("frame") == 40
    assert not frames                            # paused for the transaction: no frame moved
    window.interface_switcher.faults["layout"] = "layout boom"
    ok, message = switch(window, app, "legacy")
    assert not ok and "layout boom" in message and window.shell.name == "modern"
    assert seen == ["paused", "playing", "paused", "playing"] and clock.state == "playing"
    assert c.get("frame") == 40 and not frames
    assert clock.pause()
    assert switch(window, app, "legacy")[0]
    assert clock.state == "paused" and seen[-1] == "paused"   # a paused clock stays paused
    clock.stop()


def test_playback_commands_in_both_shells(make_window, app):
    window = make_window()
    window.show_document(object_map())
    hub = window.controllers
    hub.registry.run("cinematic.new")
    hub.cinematics.document.add_key(0, 0)
    hub.cinematics.document.add_key(0, 100)
    dock = window.cinematics_dock
    clock = hub.cinematics.clock
    buttons = {name: getattr(dock, f"{name}_button") for name in ("play", "pause", "stop", "previous", "next")}
    assert buttons["play"].isEnabled() and not buttons["pause"].isEnabled() and not buttons["stop"].isEnabled()
    buttons["play"].click()
    app.processEvents()
    assert clock.state == "playing" and not buttons["play"].isEnabled() and buttons["pause"].isEnabled()
    buttons["pause"].click()
    app.processEvents()
    assert clock.state == "paused" and buttons["play"].isEnabled() and buttons["stop"].isEnabled()
    hub.cinematics.set("frame", 50)
    buttons["next"].click()
    assert hub.cinematics.get("frame") == 100
    buttons["previous"].click()
    assert hub.cinematics.get("frame") == 0
    buttons["stop"].click()
    app.processEvents()
    assert clock.state == "stopped" and not buttons["stop"].isEnabled()
    assert switch(window, app, "modern")[0]
    assert window.shell.activate_entry("Cinematics")
    window.shell.hint.close_hint()
    app.processEvents()
    bar = window.shell.context_bar
    play = bar.findChild(QPushButton, "cinematic.play")
    pause = bar.findChild(QPushButton, "cinematic.pause")
    stop = bar.findChild(QPushButton, "cinematic.stop")
    assert play.isVisible() and pause.isVisible() and stop.isVisible()
    assert bar.findChild(QPushButton, "cinematic.add_key").isVisible()
    play.click()
    app.processEvents()
    assert clock.state == "playing" and pause.isEnabled() and not play.isEnabled()
    stop.click()
    app.processEvents()
    assert clock.state == "stopped"
    # The Events page shows Play, Pause and Stop for the replay clock.
    hub.events.new()
    assert hub.registry.run("tool.events")
    app.processEvents()
    panel = window.shell.right_panel
    events_editor = panel.controls["events.entries"]
    events_editor.play_button.click()
    app.processEvents()
    assert hub.events.clock.state == "playing" and events_editor.pause_button.isEnabled()
    events_editor.stop_button.click()
    app.processEvents()
    assert hub.events.clock.state == "stopped"
    window.resize(1024, 768)
    assert window.shell.activate_entry("Cinematics")
    app.processEvents()
    bar._fit_to_width()
    from PySide6.QtWidgets import QScrollArea
    assert not bar.findChildren(QScrollArea)
    page = bar.pages["cinematics"][0]
    commands = bar.command_rows["cinematics"][0]
    assert commands.isVisible() and bar.rect().contains(commands.geometry().translated(page.pos()))
