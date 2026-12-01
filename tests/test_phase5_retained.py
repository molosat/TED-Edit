"""Phase 5 (cinematics, replay and parity flip) retained behaviour. The
spec's section 8.1 drag-then-Undo-and-Save test lives here because it spans
both shells.
"""
from pathlib import Path

import pytest
from PySide6.QtCore import QPoint, QPointF, Qt
from PySide6.QtGui import QMouseEvent
from PySide6.QtTest import QTest

from editing_helpers import app, fake_3d, make_window, object_map  # noqa: F401
from tededit.controllers.session_controller import SEQUENCE_EDITS
from test_ui_interface_switch import switch


# Settings and commands Phase 5 added (M1-M4), reachable in both shells.
PHASE5_KEYS = {
 *(f"cinematic.{name}" for name in ("add_key", "camera_track", "capture", "choose_capture_folder", "delete_key",
                                    "link_key", "next_key", "pause", "play", "previous_key", "redo", "stop",
                                    "target_track", "toggle_look_through", "undo", "unlink_key")),
 *(f"replay.{name}" for name in ("add_event", "delete_event", "new", "objects_from_selection", "open", "pause",
                                 "play", "position_from_selection", "redo", "save", "save_as", "stop",
                                 "target_from_selection", "undo")),
 "map.compute_shadows", "map.properties", "map.resize", "map.rotate", "map.shift",
 "theme.dark", "theme.light", "hints.reset",
 *(f"cinematics.{name}" for name in ("auto_key", "capture_folder", "capture_height", "capture_name",
                                     "capture_width", "end_frame", "preserve_z", "start_frame")),
 "events.total_frames", "session.modifiers", "session.theme",
}


def test_hazard_source_pins() -> None:
    """K9: no save dialog disables Qt's overwrite prompt.
    K13 byte-preservation is tested by test_animation_tool after wave three."""
    package = Path(__file__).resolve().parents[1] / "tededit"
    sources = [path for path in package.rglob("*.py")]
    assert sources
    for path in sources:
        text = path.read_text(encoding="utf-8")
        assert "DontConfirmOverwrite" not in text, path


def test_open_of_a_bad_path_keeps_the_current_map(make_window, app, tmp_path, monkeypatch):
    """K4, K32: Open validates before it tears anything down. A missing or
    unreadable path (the command line's or the dialog's) reports and leaves the
    current document, its history and the window as they were."""
    from tededit.ui import main_window
    window = make_window()
    doc = object_map()
    window.show_document(doc)
    hub = window.controllers
    tool = hub.tool()
    before = (doc.preview_bytes, doc.history.labels, doc.dirty, doc.path)
    reports = []
    monkeypatch.setattr(main_window.QMessageBox, "critical", lambda *args: reports.append(args[2]))
    bad = tmp_path / "missing.ted"
    assert window.open_map(str(bad)) is False
    garbage = tmp_path / "garbage.ted"
    garbage.write_bytes(b"not a map at all")
    assert window.open_map(str(garbage)) is False
    app.processEvents()
    assert len(reports) == 2 and all(report for report in reports)
    assert window.document is doc
    assert (doc.preview_bytes, doc.history.labels, doc.dirty, doc.path) == before
    assert hub.tool() == tool and window.isVisible()


def test_no_retained_row_is_deferred(make_window, app):
    """Section 9 exit: the only deferred rows are the three with a 'not a
    retained row' reason, and Modern defers only the Legacy 2D view's colouring."""
    from test_phase3_retained import DEFERRED as phase3
    from test_phase4_retained import DEFERRED as phase4
    from tededit.ui.shells.modern import DEFERRED_REASON
    assert set(phase3) == {"G19", "planet-filter"}   # G16's fields landed in Phase 6 M3
    assert set(phase4) == {"planet-filter"}
    for table in (phase3, phase4):
        for row, reason in table.items():
            assert reason and reason[0].isupper(), (row, reason)
    assert phase3["planet-filter"] == phase4["planet-filter"]
    window = make_window()
    window.show_document(object_map())
    assert switch(window, app, "modern")[0]
    assert window.shell.deferred() == {"view.elevation": DEFERRED_REASON}


def test_both_shells_reach_every_phase5_key(make_window, app):
    window = make_window()
    window.show_document(object_map())
    registry = window.controllers.registry
    keys = {key for key, _ in registry.settings()} | {key for key, _ in registry.commands()}
    assert PHASE5_KEYS <= keys, sorted(PHASE5_KEYS - keys)
    assert PHASE5_KEYS <= window.shell.reachable(), sorted(PHASE5_KEYS - window.shell.reachable())
    assert switch(window, app, "modern")[0]
    shell = window.shell
    assert PHASE5_KEYS <= shell.reachable(), sorted(PHASE5_KEYS - shell.reachable())
    # The theme toggle is a Settings control of the context bar, bound to session.theme.
    shell.activate_entry("Settings"); app.processEvents()
    combo = shell.theme_combo
    assert combo.isVisibleTo(shell.context_bar) and combo.currentData() == "dark"
    combo.setCurrentIndex(combo.findData("light")); app.processEvents()
    assert window.controllers.session_controller.get("theme") == "light" and shell.variant == "light"
    assert combo.property("tedThemeVariant") == "light"
    registry.run("theme.dark"); app.processEvents()
    assert combo.currentData() == "dark" and shell.variant == "dark"


def _legacy_drag(window, app, tec):
    """Seed and drag the camera key marker through the Legacy 2D view."""
    view = window.view
    app.processEvents()

    def at(gx, gy):
        scene = view.grid_to_scene(gx, gy)
        view.centerOn(scene)
        app.processEvents()
        return view.mapFromScene(scene)

    QTest.mouseClick(view.viewport(), Qt.MouseButton.LeftButton, pos=at(10, 10))
    app.processEvents()
    seed = tec.key(0, 0).position
    start = at(10, 10)
    QTest.mousePress(view.viewport(), Qt.MouseButton.LeftButton, pos=start)
    moved = QPointF(start) + QPointF(10, 0)
    view.object_input.move(QMouseEvent(QMouseEvent.Type.MouseMove, moved, moved, Qt.NoButton, Qt.LeftButton,
                                       Qt.NoModifier))
    QTest.mouseRelease(view.viewport(), Qt.MouseButton.LeftButton, pos=start + QPoint(10, 0))
    app.processEvents()
    return seed


def _modern_drag(window, app, tec):
    """Seed and drag the camera key marker through the controller the Modern
    3D router drives (its gestures are covered in test_viewport_cinematics)."""
    c = window.controllers.cinematics
    assert c.seed_at(200., 200., 0.)
    seed = tec.key(0, 0).position
    marker = next(m for m in c.markers() if m.kind == "key" and m.slot == 0)
    assert c.begin_marker_drag(marker)
    c.drag_marker_to(240., 200., 0.)
    assert c.end_marker_drag()
    app.processEvents()
    return seed


@pytest.mark.parametrize("shell_name", ("legacy", "modern"))
def test_marker_drag_then_undo_and_save_in_both_shells(make_window, app, tmp_path, shell_name):
    """the recorded test results: a marker drag followed immediately by Undo and
    Save. Save, Undo, Redo and the History selector target the .tec; the
    cinematic edit is undone and saved to its own path; the map's bytes, dirty
    state, path and history never change."""
    window = make_window()
    doc = object_map()
    window.show_document(doc)
    hub, session = window.controllers, window.controllers.session
    if shell_name == "modern":
        assert switch(window, app, "modern")[0]
        assert window.shell.activate_entry("Cinematics")
        window.shell.hint.close_hint()
    else:
        assert hub.session_controller.set("tool", "Cinematics")
    app.processEvents()
    hub.registry.run("cinematic.new")
    tec = session.cinematic_document
    path = tmp_path / "shot.tec"
    assert hub.cinematics.save_as(path) and tec.path == path
    # A prior map edit: the map history is non-empty and dirty, so a retarget would show.
    assert hub.session_controller.set("tool", "Raise")
    assert hub.strokes.begin(4, 4)
    hub.end_stroke()
    map_before = (doc.preview_bytes, doc.history.labels, doc.dirty, doc.path)
    assert map_before[1] and map_before[2] and session.target == "map"
    assert hub.session_controller.set("tool", "Cinematics")
    app.processEvents()

    seed = (_legacy_drag if shell_name == "legacy" else _modern_drag)(window, app, tec)
    dragged = tec.key(0, 0).position
    assert dragged[0] > seed[0] + 5. and len(tec._undo) == 2        # seed, then the drag
    assert session.target == "cinematic"
    assert hub.session_controller.undo_text() == f"Undo {SEQUENCE_EDITS['cinematic']}"
    assert window.undo_action.text() == hub.session_controller.undo_text()
    if shell_name == "modern":
        panel = window.shell.right_panel
        assert panel.history.document_selector.currentData() == "cinematic"
        assert panel.target_text() == "Cinematic: shot.tec (unsaved)"
    window.undo_action.trigger()                                      # Edit > Undo / Ctrl+Z
    app.processEvents()
    assert tec.key(0, 0).position == pytest.approx(seed) and tec.can_redo
    assert hub.session_controller.redo_text() == f"Redo {SEQUENCE_EDITS['cinematic']}"
    assert (doc.preview_bytes, doc.history.labels, doc.dirty, doc.path) == map_before
    assert hub.registry.run("cinematic.save")
    assert path.read_bytes() == tec.tec.to_bytes() and not tec.dirty and tec.path == path
    assert session.target == "cinematic"                              # a save is not an edit
    assert (doc.preview_bytes, doc.history.labels, doc.dirty, doc.path) == map_before
    if shell_name == "modern":
        assert panel.target_text() == "Cinematic: shot.tec"
        assert panel.history.document_selector.currentData() == "cinematic"
    window.redo_action.trigger()
    app.processEvents()
    assert tec.key(0, 0).position == pytest.approx(dragged) and tec.dirty
    assert (doc.preview_bytes, doc.history.labels, doc.dirty, doc.path) == map_before
