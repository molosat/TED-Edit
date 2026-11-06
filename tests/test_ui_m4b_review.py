"""Regression tests for failures found in the M4b review."""

import pytest

from PySide6.QtCore import QEvent, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QDockWidget, QFrame

from tededit.ui.shells.legacy import LegacyShell
from tededit.ui.shells.modern import ModernShell
from tededit.ui import shells
from tededit.ui.bindings import Binder
from test_ui_interface_switch import switch
from test_ui_shells import (app, fake_3d, make_map, make_window, map_window,  # noqa: F401
                           run_until)


def test_pending_switch_blocks_real_keys_in_owned_floating_events(map_window, app, fake_3d):
    window = map_window
    window.controllers.events.new()
    doc = window.session.replay_document
    doc.add_entry("Move", 10, 0, [])
    dock = window.events_dock
    dock.setFloating(True)
    dock.show()
    app.processEvents()
    assert dock.isFloating() and dock.current_frame.window() is not window
    fake_3d.present_after_ms = None
    assert window.interface_switcher.request("modern")
    assert window.interface_switcher.pending is not None
    before = doc.to_bytes(), len(doc._undo)
    editor = dock.current_frame.lineEdit()
    text = editor.text()
    editor.setFocus()
    QTest.keyClick(editor, Qt.Key.Key_A, Qt.KeyboardModifier.ControlModifier)
    QTest.keyClicks(editor, "30")
    QTest.keyClick(editor, Qt.Key.Key_Return)
    assert editor.text() == text
    assert (doc.to_bytes(), len(doc._undo)) == before
    assert window.interface_switcher.blocker.blocked > 0
    window.interface_switcher.abort("test rollback")


def layout_snapshot(window):
    return (window.minimumSize(), window.statusBar().isHidden(), window.centralWidget(),
            bytes(window.shell.save_layout()),
            tuple(window.view_menu.actions()), tuple(window.menuBar().actions()),
            {name: (dock.isHidden(), window.dockWidgetArea(dock), dock.isFloating())
             for name, dock in window.shell.docks.items()})


@pytest.mark.parametrize("operation", ["build_early", "build", "bind", "mount", "source_unmount",
                                      "host_mount", "rollback_unmount"])
def test_partial_lifecycle_failure_restores_entire_legacy_window(map_window, app, monkeypatch, operation):
    window = map_window
    window.setMinimumSize(731, 511)
    window.features_dock.hide()
    window.tabifyDockWidget(window.properties_dock, window.settings_dock)
    window.settings_dock.raise_()
    app.processEvents()
    source = window.shell
    before = layout_snapshot(window)

    def fail_after(original):
        def failing(*args, **kwargs):
            original(*args, **kwargs)
            raise RuntimeError("partial " + operation)
        return failing

    if operation in ("build_early", "build"):
        window.interface_switcher.release_parked()   # build inside the switch, not the idle prebuild
    with monkeypatch.context() as patch:
        if operation == "build_early":
            # Real root allocation precedes failure, with no context_bar yet.
            def build_early(shell):
                shell.root = QFrame(window)
                raise RuntimeError("partial build_early")
            patch.setattr(ModernShell, "build", build_early)
        elif operation == "source_unmount":
            patch.setattr(source, "unmount", fail_after(source.unmount))
        elif operation == "host_mount":
            patch.setattr(window.view_host, "mount", fail_after(window.view_host.mount))
        elif operation == "rollback_unmount":
            patch.setattr(ModernShell, "unmount", fail_after(ModernShell.unmount))
            window.interface_switcher.faults["initialization"] = "force rollback"
        else:
            patch.setattr(ModernShell, operation, fail_after(getattr(ModernShell, operation)))
        ok, message = switch(window, app, "modern")
        assert not ok and "partial " + operation in message
    assert window.shell is source
    assert layout_snapshot(window) == before
    assert not window.interface_switcher.blocker.active
    assert not window.interface_switcher.pending
    app.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    assert set(window.findChildren(QDockWidget)) == set(source.docks.values())
    assert not window.view_host.frame.findChildren(QFrame, "modernContextBar")
    assert switch(window, app, "modern") == (True, "")
    assert switch(window, app, "legacy", workspace="2d") == (True, "")


@pytest.mark.parametrize("operation", ["build", "bind", "mount", "unmount"])
def test_failure_between_real_lifecycle_side_effects(map_window, app, monkeypatch, operation):
    window = map_window
    app.processEvents()
    before = layout_snapshot(window)
    source = window.shell
    calls = []

    def once_after(original):
        def failing(*args, **kwargs):
            result = original(*args, **kwargs)
            calls.append(True)
            if len(calls) == 1:
                raise RuntimeError("inside " + operation)
            return result
        return failing

    if operation == "build":
        window.interface_switcher.release_parked()   # build inside the switch, not the idle prebuild
    with monkeypatch.context() as patch:
        if operation == "build":
            # Fail as the context bar is allocated, after root construction.
            frame = shells.modern.QFrame
            def create_frame(*args, **kwargs):
                calls.append(True)
                if len(calls) == 2:
                    raise RuntimeError("inside build")
                return frame(*args, **kwargs)
            patch.setattr(shells.modern, "QFrame", create_frame)
        elif operation == "bind":
            patch.setattr(Binder, "bind_command", once_after(Binder.bind_command))
        elif operation == "mount":
            patch.setattr(window.statusBar(), "hide", once_after(window.statusBar().hide))
        else:
            # Unmount has already restored minimum size when status restoration fails.
            patch.setattr(window.statusBar(), "setVisible", once_after(window.statusBar().setVisible))
            window.interface_switcher.faults["initialization"] = "force rollback"
        ok, message = switch(window, app, "modern")
        assert not ok and "inside " + operation in message
    assert calls and window.shell is source
    assert layout_snapshot(window) == before
    assert window.interface_switcher.pending is None
    assert not window.interface_switcher.blocker.active


@pytest.mark.parametrize("hidden", [False, True])
@pytest.mark.parametrize("rollback", [False, True])
def test_feature_visibility_and_tab_stack_survive_switch(map_window, app, hidden, rollback):
    window = map_window
    window.controllers.session_controller.set("tool", "Tracks", force=True)
    features, settings = window.features_dock, window.settings_dock
    settings.show()
    app.processEvents()
    window.tabifyDockWidget(settings, features)
    settings.raise_()
    features.setVisible(not hidden)
    settings.raise_()
    app.processEvents()
    expected = bytes(window.shell.save_layout())
    expected_tabified = features in window.tabifiedDockWidgets(settings)
    if rollback:
        window.interface_switcher.faults["initialization"] = "rollback layout"
        assert not switch(window, app, "modern")[0]
    else:
        assert switch(window, app, "modern") == (True, "")
        assert switch(window, app, "legacy", workspace="2d") == (True, "")
    app.processEvents()
    assert window.features_dock.isHidden() == hidden
    assert (window.features_dock in window.tabifiedDockWidgets(window.settings_dock)) == expected_tabified
    assert bytes(window.shell.save_layout()) == expected
    if not hidden:
        assert window.settings_dock.visibleRegion().isEmpty() is False
        assert window.features_dock.visibleRegion().isEmpty()


def test_ordinary_replay_delegate_edit_seeks_to_edited_event(map_window, app):
    window = map_window
    controller = window.controllers.events
    controller.new()
    doc = controller.document
    doc.add_entry("Move", 10, 0, [])
    dock = window.events_dock
    dock.show()
    dock.raise_()
    window.session.set_record("replay.row", 0)
    controller.set("frame", 7)
    app.processEvents()
    dock.table.editItem(dock.table.item(0, 0))
    app.processEvents()
    editor = dock.pending_delegate.active[0]
    editor.selectAll()
    QTest.keyClicks(editor, "30")
    QTest.keyClick(editor, Qt.Key.Key_Return)
    app.processEvents()
    assert doc.entry(0).frame == 30
    assert window.session.playback["replay"] == dock.current_frame.value() == 30
