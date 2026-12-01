"""Phase 4 (remaining tools) retained behaviour in both shells, and the
Deferred list: Modern shows no control for a deferred row and Legacy's
stand-ins stay reachable in both shells.
"""
import re
from collections.abc import Callable

import pytest
from PySide6.QtWidgets import QApplication

from tededit.document import MapDocument
from tededit.ui.cinematics import CinematicsEditor
from tededit.ui.main_window import MainWindow
from editing_helpers import app, fake_3d, make_window  # noqa: F401
from test_features import feature_map, settings_map  # noqa: F401
from test_ui_interface_switch import switch


def _modern(make_window, app, document):
    window = make_window()
    window.show_document(document)
    assert switch(window, app, "modern")[0]
    app.processEvents()
    return window


# Rows the matrix found without a shell-level test; asserted here in both shells.

def test_render_mode_names_in_both_shells(make_window, app, feature_map):
    from tededit.controllers.features import DECAL_RENDER_MODES
    window = make_window()
    window.show_document(feature_map[0])
    hub = window.controllers
    names = [choice.label for choice in hub.decals.choices("render_mode")]
    assert names[:len(DECAL_RENDER_MODES)] == list(DECAL_RENDER_MODES) and len(names) == 14
    legacy = window.features_dock.controls["decals"]["render_mode"]
    assert [legacy.itemText(i) for i in range(legacy.count())] == list(DECAL_RENDER_MODES)
    assert switch(window, app, "modern")[0]
    assert window.shell.activate_entry("Decals")
    modern = window.shell.context_bar.controls["decals.render_mode"]
    assert [choice.label for choice in modern.choice_items()] == names
    assert hub.decals.set("render_mode", 4) and hub.decals.get("render_mode") == 4


def test_feature_combos_read_only_in_both_shells(make_window, app, feature_map):
    """H3: typed text never reaches Decal placement. Legacy's combo is
    read-only; Modern's searchable combo rejects text that names no mode."""
    from PySide6.QtTest import QTest
    window = make_window()
    window.show_document(feature_map[0])
    hub = window.controllers
    hub.decals.select_record(0)
    assert not window.features_dock.controls["decals"]["render_mode"].isEditable()
    assert switch(window, app, "modern")[0]
    assert window.shell.activate_entry("Decals")
    modern = window.shell.context_bar.controls["decals.render_mode"]
    before = hub.decals.get("render_mode")
    line = modern.combo.lineEdit()
    line.setFocus()
    line.selectAll()
    QTest.keyClicks(line, "not a mode")
    with pytest.raises(ValueError):
        modern.binding_value()
    line.editingFinished.emit()
    app.processEvents()
    assert hub.decals.get("render_mode") == before
    entries = len(window.document.history.labels)
    assert hub.decals.place_world(30, 30)
    assert len(window.document.history.labels) == entries + 1


def test_scale_lock_in_both_shells(make_window, app, feature_map):
    window = make_window()
    window.show_document(feature_map[0])
    hub = window.controllers
    hub.decals.select_record(0)
    for shell_name in ("legacy", "modern"):
        if shell_name == "modern":
            assert switch(window, app, "modern")[0]
            assert window.shell.activate_entry("Decals")
            assert "decals.scale_lock" in window.shell.context_bar.controls
        assert "decals.scale_lock" in window.shell.reachable()
        assert hub.decals.set("scale_lock", True)
        before = len(window.document.history.labels)
        assert hub.decals.set("scale_x", 22.0 if shell_name == "legacy" else 24.0)
        assert hub.decals.get("scale_y") == hub.decals.get("scale_x")
        assert hub.registry.run("decals.set")   # the staged fields commit as one entry
        assert len(window.document.history.labels) == before + 1
        assert hub.decals.set("scale_lock", False)


def test_cinematic_page_controls_in_modern(
        make_window: Callable[[], MainWindow], app: QApplication,
        feature_map: tuple[MapDocument, bytes]) -> None:
    window = _modern(make_window, app, feature_map[0])
    shell = window.shell
    assert shell.activate_entry("Cinematics")
    shell.right_panel.focus_details("cinematics")
    editor: CinematicsEditor = shell.right_panel.controls["cinematics.keys"]
    assert editor.empty_state is not None and editor.empty_state.isVisibleTo(shell.right_panel)
    assert not editor.timeline.isVisibleTo(shell.right_panel)
    window.controllers.registry.run("cinematic.new")
    app.processEvents()
    for attr in ("timeline", "current_frame", "add_button", "delete_button", "link_button", "unlink_button",
                 "look_through", "preview_actor_animations", "tracks"):
        assert getattr(editor, attr).isVisibleTo(shell.right_panel), attr
    window.controllers.registry.run("cinematic.add_key")
    assert editor.table.rowCount() == 1
    window.controllers.cinematics.prompts.ask = lambda *args, **kwargs: "Discard"


def test_replay_page_file_commands_in_modern(make_window, app, feature_map, tmp_path, monkeypatch):
    window = _modern(make_window, app, feature_map[0])
    shell, hub = window.shell, window.controllers
    assert hub.registry.run("tool.events")
    editor = shell.right_panel.controls["events.entries"]
    assert editor.empty_state.isVisibleTo(shell.right_panel)
    hub.registry.run("replay.new")
    for attr in ("save_button", "save_as_button", "add_button", "objects_button", "target_button", "position_button"):
        assert getattr(editor, attr).isVisibleTo(shell.right_panel), attr
    assert hub.session.document("replay") is not None
    assert shell.right_panel.target_text().startswith("Replay: untitled")
    path = tmp_path / "events.rec"
    assert hub.registry.run("replay.save_as", path=path)
    assert path.is_file() and shell.right_panel.target_text() == "Replay: events.rec"


def test_environment_page_targets_and_files_in_modern(make_window, app, feature_map):
    window = _modern(make_window, app, feature_map[0])
    shell, hub = window.shell, window.controllers
    assert shell.activate_entry("Environment")
    shell.right_panel.focus_details("environment")
    editor = shell.right_panel.controls["environment.fields"]
    assert editor.selectors and all(s.isEnabled() for s in editor.selectors.values())
    for cid in ("environment.save", "environment.load", "environment.merge", "materials.save", "materials.load"):
        assert cid in shell.reachable(), cid
    selector = next(iter(editor.selectors.values()))
    if selector.count() > 1:
        selector.setCurrentIndex(1)
        group = next(iter(editor.selectors))
        assert hub.environment.get("targets")[group] == selector.itemData(1)


# Phase 5 M1 delivered I2 (key-tick strip), I3 (marker drags), I6 and I7 (V, C
# and T) and I17 (frames and options); M2 delivered I4 and I5 (playback) and
# I9 (capture). test_phase5_retained.py now pins those rows.
DEFERRED = {
 "planet-filter": "The planet filter is optional and not scheduled",
}
# Words a delivered control for the row would carry in its key or label.
DEFERRED_WORDS = {"planet-filter": ("planet",)}
# Keys a row's words may match on purpose. X9 names the space backdrop
# command "Place backdrop or planet...": a placement, not a planet filter.
DEFERRED_EXEMPT = {"planet-filter": {"space.backdrop"}}
STAND_INS = {}


@pytest.mark.parametrize("row", DEFERRED, ids=DEFERRED)
def test_phase4_deferred_row(make_window, app, feature_map, row):
    reason = DEFERRED[row]
    window = make_window()
    window.show_document(feature_map[0])
    registry = window.controllers.registry
    entries = [(key, setting.label) for key, (_, setting) in registry.settings()]
    entries += [(cid, command.label) for cid, (_, command) in registry.commands()]
    def tokens(text):   # whole words only: "play" never matches "replay" or "display"
        return "_" + "_".join(re.split(r"[^a-z0-9]+", text.lower())) + "_"
    words = DEFERRED_WORDS[row]
    exempt = DEFERRED_EXEMPT.get(row, set())
    assert not [key for key, label in entries if key not in exempt
                and any(f"_{word}_" in tokens(key) or f"_{word}_" in tokens(label) for word in words)], reason
    stand_in = STAND_INS.get(row)
    if stand_in is not None:   # Legacy's stand-in, and the same stand-in in Modern
        assert getattr(window.cinematics_dock.editor if hasattr(window.cinematics_dock, "editor")
                       else window.cinematics_dock, stand_in) is not None, reason
        assert switch(window, app, "modern")[0]
        assert window.shell.activate_entry("Cinematics")
        window.shell.right_panel.focus_details("cinematics")
        assert getattr(window.shell.right_panel.controls["cinematics.keys"], stand_in).isVisibleTo(
            window.shell.right_panel), reason


def test_delete_and_escape_reach_features_from_modern_3d(make_window, app, monkeypatch, feature_map):
    """H5 and H8 in Modern's 3D view: Delete removes the selected decals and
    Escape discards a pending track while the view has focus."""
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication
    from tededit.ui import main_window
    from test_ui_modern_scaling import FocusableTerrainView
    monkeypatch.setattr(main_window, "create_terrain_view", FocusableTerrainView)
    window = _modern(make_window, app, feature_map[0])
    shell, hub = window.shell, window.controllers
    view = window.terrain_view
    window.activateWindow()
    assert shell.activate_entry("Decals"); shell.hint.close_hint()
    count = len(window.document.decals)
    hub.decals.select_record(0)
    view.setFocus(); app.processEvents()
    assert QApplication.focusWidget() is view
    QTest.keyClick(view, Qt.Key_Delete)
    app.processEvents()
    assert len(window.document.decals) == count - 1
    assert len(window.document.history.labels) == 1
    assert shell.activate_entry("Tracks"); shell.hint.close_hint()
    assert hub.tracks.start_at(300., 300.) and hub.tracks.extend_at(340., 300.)
    view.setFocus(); app.processEvents()
    QTest.keyClick(view, Qt.Key_Escape)
    app.processEvents()
    assert not hub.tracks.pending.points
