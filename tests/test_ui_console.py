"""The Python console, Tools > Macros and the Batch dialog (Phase 8 X12, M12
Decision 8) in both shells, driven through QTest, menu actions and widgets:
the Tools entries in place, the lazy Modern tab and the hidden Legacy dock,
Ctrl+Return in the editor only, the time limit's number box, the snippet
controls over a damaged library, the Macros submenu filled on aboutToShow,
the log across a shell switch, the Batch dialog end to end, Overwrite
originals, closing the dialog cancels, and no window leaks. Batch runs are
inline (``BatchJob.run_inline``) except the close test (a real thread); the
poll slot is called directly, never through QTest.qWait."""

import os

os.environ["QT_QPA_PLATFORM"] = "offscreen"

import gc
import time
from types import SimpleNamespace

import pytest

pytest.importorskip("PySide6")
from PySide6.QtCore import QEvent, QPoint, SIGNAL, Qt
from PySide6.QtGui import QAction, QKeyEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QMenu, QApplication

from tededit import batch, snippets
from tededit.controllers import scripting as sc
from tededit.ui.batch_dialog import BatchDialog
from tededit.ui.console_panel import ConsolePanel
from editing_helpers import app, fake_3d, make_window  # noqa: F401
from script_helpers import batch_maps, script_map, sha
from test_ui_generator_windows import click, pasted, typed
from test_ui_interface_switch import switch
from test_ui_scripting import LIFT, folder, held_reaper, held_start, open_rig, save_library, stuck, wait_stuck
from test_ui_shaping import shell  # noqa: F401

# Modern Tools entries, with command ids and submenu titles in presentation order.
BASE_TOOLS = ("agent.bridge", "agent.setup", "animation.open", "map.shift", "map.rotate", "map.resize",
              "map.mirror_half", "map.check", "bounds.toggle",
              "space.backdrop", "generators.erosion", "generators.autopaint", "map.properties",
              "map.compute_shadows", "tool.events", "Brush presets", "passability.reset_slopes",
              "passability.reset", "water.convert")
MODERN_TABS = ("Selection", "Outliner", "Layers", "History", "Tool Details", "Gameplay", "Check", "Game Log")
CTRL = Qt.KeyboardModifier.ControlModifier
SIGNALS = ("output_appended(QString)", "library_changed()", "batch_changed()", "batch_progress(int,int)",
           "limit_changed(int)", "console_text_changed()")


@pytest.fixture
def rig(make_window, app, shell, tmp_path):
    rig = open_rig(make_window, app, shell, script_map(folder(tmp_path / "map")))
    rig.tmp_path = tmp_path
    return rig


def trigger(rig, command):
    rig.window._update_actions()
    action = rig.window.command_actions[command]
    assert action.isEnabled()
    action.trigger()
    rig.app.processEvents()


def panel_of(window):
    if window.shell.name == "legacy":
        return window.console_dock.panel
    return window.shell.right_panel.console


def console(rig):
    """Tools > Python console; the panel it shows."""
    trigger(rig, "scripting.console")
    panel = panel_of(rig.window)
    assert isinstance(panel, ConsolePanel) and panel.isVisible()
    return panel


def entry(action: QAction) -> str:
    if action.menu() is not None:
        return action.menu().title()
    return action.data() if action.data() is not None else action.objectName()


def open_menu(rig, menu):
    """Open and close the submenu (its aboutToShow runs); its entries then."""
    menu.popup(QPoint(0, 0))
    rig.app.processEvents()
    menu.hide()
    rig.app.processEvents()
    return [("-" if a.isSeparator() else a.text(), a.isEnabled()) for a in menu.actions()]


def receivers(ctrl):
    return tuple(ctrl.receivers(SIGNAL(name)) for name in SIGNALS)


def other(shell):
    return "legacy" if shell == "modern" else "modern"


def dialogs_alive():
    return [w for w in QApplication.topLevelWidgets() if isinstance(w, BatchDialog)]


def batch_dialog(rig):
    """Tools > Macros > Batch run...; the dialog it shows."""
    trigger(rig, "scripting.batch")
    shown = [w for w in dialogs_alive() if w.isVisible()]
    assert len(shown) == 1 and not shown[0].isModal()
    return shown[0]


def choose(combo, text):
    index = combo.findText(text)
    assert index >= 0, text
    combo.setCurrentIndex(index)


def tick(box):
    """Click a check box on its indicator."""
    assert box.isEnabled()
    QTest.mouseClick(box, Qt.MouseButton.LeftButton, pos=QPoint(6, box.height() // 2))


def cell(dialog, row, column):
    item = dialog.table.item(row, column)
    return "" if item is None else item.text()


# -- reach and laziness -------------------------------------------------------------------------

def test_reachable_from_the_tools_menu(rig: SimpleNamespace) -> None:
    window = rig.window
    menu: QMenu = (window.shell.classic_menus.ted_edit_menus["tools"]
            if rig.shell == "legacy" else window.tools_menu)
    entries = [entry(a) for a in menu.actions()]
    if rig.shell == "modern":
        presets = BASE_TOOLS.index("Brush presets") + 1
        assert entries == [*BASE_TOOLS[:presets], "scripting.console", "Macros", *BASE_TOOLS[presets:]]
    else:
        # LF-D4 keeps the additions together in the trailing TED-Edit submenu.
        assert entries[-5:] == ["palette.open", "scripting.console", "Macros", "agent.bridge", "agent.setup"]
        assert "animation.open" in entries
        presets_index: int = entries.index("Brush presets")
        assert entries[presets_index - 1] == "generators.autopaint"
        assert entries[presets_index + 1] == "generators.erosion"
    assert "scripting.console" in window.shell.reachable()
    assert window.command_actions["scripting.console"].text() == "Python console"
    console(rig)
    if rig.shell == "legacy":
        dock = window.console_dock
        assert dock.isVisible() and dock.windowTitle() == "Python Console" and dock.objectName() == "consoleDock"
    else:
        tabs = window.shell.right_panel.tabs
        assert tabs.count() == 9 and tabs.tabText(8) == "Console" and tabs.currentIndex() == 8
        trigger(rig, "scripting.console")
        assert tabs.count() == 9 and tabs.currentIndex() == 8


def test_the_modern_console_tab_is_themed(make_window, app, tmp_path):
    """The Console tab is built after the Modern shell was themed: it is
    themed as it is added (as every late-built page is), so it and its Run
    button carry tedTheme == "modern"."""
    rig = open_rig(make_window, app, "modern", script_map(folder(tmp_path / "map")))
    panel = console(rig)
    assert rig.window.shell.right_panel.property("tedTheme") == "modern"
    assert panel.property("tedTheme") == "modern"
    assert panel.run_button.property("tedTheme") == "modern"


def test_lazy_and_no_golden_shift(rig):
    window = rig.window
    if rig.shell == "modern":
        panel = window.shell.right_panel
        tabs = panel.tabs
        assert tuple(tabs.tabText(i) for i in range(tabs.count())) == MODERN_TABS
        assert panel.console is None and panel.findChildren(ConsolePanel) == []
    else:
        dock = window.console_dock
        assert dock.isHidden() and not dock.toggleViewAction().isChecked()
        dock_toggles: set[QAction] = {panel.toggleViewAction() for panel in window.shell.docks.values()}
        toggles: list[QAction] = [action for action in window.shell.classic_menus.panels_menu.actions()
                   if action in dock_toggles]
        names = [a.text() for a in toggles]
        assert names[-1] == "Python Console"
        from tededit.ui.shells import legacy
        assert legacy.DOCKS[-1] == ("console", legacy.BOTTOM) and "console" in legacy.HIDDEN_BY_DEFAULT


def test_a_layout_saved_on_the_console_tab_restores(make_window, app, tmp_path):
    """Modern: a layout saved with the Console tab selected restores in a
    window that has not opened the console (on the first tab)."""
    rig = open_rig(make_window, app, "modern", script_map(folder(tmp_path / "map")))
    console(rig)
    data = rig.window.shell.save_layout()
    fresh = make_window()
    assert switch(fresh, rig.app, "modern") == (True, "")
    assert fresh.shell.restore_layout(data) is True
    assert fresh.shell.right_panel.console is None and fresh.shell.right_panel.tabs.currentIndex() == 0


# -- the console --------------------------------------------------------------------------------

def test_run_by_keyboard(rig):
    doc, ctrl, window = rig.doc, rig.ctrl, rig.window
    panel = console(rig)
    QTest.keyClicks(panel.editor, LIFT)
    assert ctrl.console_text == LIFT == panel.editor.toPlainText()     # R10 (e): one holder
    QTest.keyClick(panel.editor, Qt.Key.Key_Return, CTRL)
    rig.app.processEvents()
    assert doc.history.labels == ("Script",)
    log = ctrl.output_text()
    assert log.count(">>> <console>") == 1 and panel.log.toPlainText() == log
    assert panel.editor.toPlainText() == LIFT          # Ctrl+Return added no line
    press = QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Enter, CTRL | Qt.KeyboardModifier.KeypadModifier)
    QApplication.sendEvent(panel.editor, press)
    assert press.isAccepted()                           # the editor keeps it: no parent sees it
    assert doc.history.labels == ("Script", "Script") and ctrl.output_text().count(">>> <console>") == 2
    log = ctrl.output_text()
    QTest.keyClick(window.view, Qt.Key.Key_Return, CTRL)
    rig.app.processEvents()
    assert doc.history.labels == ("Script", "Script") and ctrl.output_text() == log


@pytest.mark.parametrize("text", ["", "-", "0", "3601", "1.5"])
def test_time_limit_box_gates_run(rig, monkeypatch, text):
    ctrl = rig.ctrl
    panel = console(rig)
    calls = []
    real = ctrl.set_time_limit
    monkeypatch.setattr(ctrl, "set_time_limit", lambda s: calls.append(s) or real(s))
    QTest.keyClicks(panel.editor, LIFT)
    if text == "1.5":
        typed(panel.limit_box, "")
        QApplication.clipboard().setText("1.5")
        QTest.keyClick(panel.limit_box.lineEdit(), Qt.Key.Key_V, CTRL)    # the int box refuses the "."
        assert panel.limit_box.lineEdit().text() == ""
    else:
        pasted(panel.limit_box, text)       # one edit: "3601" never passes through "360"
    assert not panel.run_button.isEnabled()
    assert panel.reason.text() == "Time limit: type a number from 1 to 3600"
    QTest.keyClick(panel.editor, Qt.Key.Key_Return, CTRL)
    assert rig.doc.history.labels == () and calls == [] and ctrl.time_limit() == 30
    typed(panel.limit_box, "45")
    assert panel.run_button.isEnabled() and panel.reason.text() == ""
    assert ctrl.time_limit() == 30 and calls == []      # committed at the end of the edit, not per key
    QTest.keyClick(panel.limit_box.lineEdit(), Qt.Key.Key_Return)
    assert ctrl.time_limit() == 45 and calls == [45]
    click(panel.run_button)
    assert rig.doc.history.labels == ("Script",)


def test_time_limit_is_saved_once_per_edit(rig, monkeypatch):
    """M12 deferred minor: typing "3601" one key at a time never saves the
    complete prefix "360" on the way; the limit is committed when the edit
    ends (Return or focus out), and Run commits a limit still being typed."""
    ctrl = rig.ctrl
    panel = console(rig)
    calls = []
    real = ctrl.set_time_limit
    monkeypatch.setattr(ctrl, "set_time_limit", lambda s: calls.append(s) or real(s))
    typed(panel.limit_box, "3601")
    QTest.keyClick(panel.limit_box.lineEdit(), Qt.Key.Key_Return)
    assert calls == [] and ctrl.time_limit() == 30 and not panel.run_button.isEnabled()
    typed(panel.limit_box, "120")
    assert calls == [] and ctrl.time_limit() == 30
    QTest.keyClicks(panel.editor, LIFT)
    QTest.keyClick(panel.editor, Qt.Key.Key_Return, CTRL)
    assert calls == [120] and ctrl.time_limit() == 120 and rig.doc.history.labels == ("Script",)
    typed(panel.limit_box, "7")
    panel.limit_box.editingFinished.emit()               # as focus leaving the box does
    assert calls == [120, 7] and ctrl.time_limit() == 7


def test_snippet_controls(rig):
    """Review Focus 4: Save..., the combo, Load and Delete... through the
    widgets; a planted unreadable library shows its reason, disables Save
    and Delete, is never rewritten, and Run still works."""
    ctrl, prompts, doc = rig.ctrl, rig.prompts, rig.doc
    panel = console(rig)
    QTest.keyClicks(panel.editor, LIFT)
    prompts.answers[:] = ["Lift"]
    click(panel.save_button)
    assert ("text", "Save snippet", "Snippet name") in prompts.asked
    assert [panel.snippet_box.itemText(i) for i in range(panel.snippet_box.count())] == ["Lift"]
    panel.editor.selectAll()
    QTest.keyClick(panel.editor, Qt.Key.Key_Delete)
    assert ctrl.console_text == ""
    choose(panel.snippet_box, "Lift")
    click(panel.load_button)
    assert panel.editor.toPlainText() == LIFT and ctrl.console_text == LIFT
    prompts.answers[:] = ["Delete"]
    click(panel.delete_button)
    assert panel.snippet_box.count() == 0 and ctrl.snippets().names() == ()
    assert not panel.load_button.isEnabled() and not panel.delete_button.isEnabled()
    # A damaged library, planted while the console is open.
    path = snippets.path_of()
    path.write_bytes(b"{not json")
    trigger(rig, "scripting.console")       # opening the console reads the library again
    reason = ctrl.snippets().reason
    assert reason and panel.library_reason.text() == reason and panel.library_reason.isVisible()
    assert not panel.save_button.isEnabled() and not panel.delete_button.isEnabled()
    click(panel.run_button)
    assert doc.history.labels == ("Script",)
    assert path.read_bytes() == b"{not json"
    # Fixed by another process: Save comes back.
    save_library(("Other", "print(1)"))
    trigger(rig, "scripting.console")
    assert panel.save_button.isEnabled() and panel.library_reason.isHidden()
    assert panel.snippet_box.currentText() == "Other"


def test_log_rereads_the_controller(rig, monkeypatch):
    """R10 (d): the panel shows output_text() after every append, so the
    cap's trim and Clear are what it shows."""
    ctrl = rig.ctrl
    panel = console(rig)
    monkeypatch.setattr(sc, "LOG_CAP", 120)
    for i in range(4):
        assert ctrl.run_console(f"print('line {i}' * 3)").ok
        assert panel.log.toPlainText() == ctrl.output_text()
    assert len(ctrl.output_text()) == 120 and "line 3" in panel.log.toPlainText()
    click(panel.clear_button)
    assert ctrl.output_text() == "" and panel.log.toPlainText() == ""
    assert ctrl.run_console("print('after')").ok
    assert panel.log.toPlainText() == ctrl.output_text() and panel.log.toPlainText().endswith("after\n")



def test_a_trimmed_log_is_not_rebuilt(rig, monkeypatch):
    """M12 deferred minor: once the cap trims the log, an append deletes the
    trimmed start and adds the new text in place (no setPlainText of the
    whole log), and the shown text stays output_text(), wide characters
    included; the log keeps no undo history of its own."""
    ctrl = rig.ctrl
    panel = console(rig)
    monkeypatch.setattr(sc, "LOG_CAP", 120)
    rebuilt = []
    real = panel.log.setPlainText
    monkeypatch.setattr(panel.log, "setPlainText", lambda text: rebuilt.append(text) or real(text))
    for i in range(6):
        assert ctrl.run_console(f"print('line {i} \U0001F600' * 3)").ok
        assert panel.log.toPlainText() == ctrl.output_text()
    assert len(ctrl.output_text()) == 120 and rebuilt == []
    assert not panel.log.document().isUndoAvailable()
    ctrl._append("x" * 500)                             # longer than the cap: nothing shown survives
    assert panel.log.toPlainText() == ctrl.output_text() == "x" * 120 and len(rebuilt) == 1
    click(panel.clear_button)
    assert panel.log.toPlainText() == ""


SMILE = "\U0001F600"      # one code point, two UTF-16 units


def test_trim_cuts_at_and_around_wide_characters(rig, monkeypatch):
    """a cut just before and just after an astral character,
    and one that spans several small appends, each edit the shown log in
    place to exactly output_text()."""
    ctrl = rig.ctrl
    panel = console(rig)
    rebuilt = []
    real = panel.log.setPlainText
    monkeypatch.setattr(panel.log, "setPlainText", lambda text: rebuilt.append(text) or real(text))

    def append(text, log):
        ctrl._append(text)
        assert ctrl.output_text() == log and panel.log.toPlainText() == log
        assert panel.log.document().characterCount() - 1 == len(log.encode("utf-16-le")) // 2
    monkeypatch.setattr(sc, "LOG_CAP", 5)
    append(f"ab{SMILE}cd", f"ab{SMILE}cd")
    append("ZZ", f"{SMILE}cdZZ")                        # the cut just before the smile
    append("Y", "cdZZY")                                # the cut just after it
    monkeypatch.setattr(sc, "LOG_CAP", 6)
    for text, log in (("a", "cdZZYa"), ("b", "dZZYab"), ("c", "ZZYabc"), (SMILE, f"ZYabc{SMILE}"),
                      ("e", f"Yabc{SMILE}e"), ("f", f"abc{SMILE}ef")):
        append(text, log)
    append("WXYZ", "efWXYZ")                            # spans the four appends a, b, c and the smile
    assert rebuilt == []


def test_line_ends_are_shown_as_kept(rig, monkeypatch):
    """output with CRLF and a lone CR is kept with the line
    ends the log shows, so the shown text is output_text(), before and after
    a trim."""
    ctrl = rig.ctrl
    panel = console(rig)
    assert ctrl.run_console("print('a\\r\\nb\\rc')").ok
    log = ctrl.output_text()
    assert "\r" not in log and log.endswith("a\nb\nc\n")
    assert panel.log.toPlainText() == log
    monkeypatch.setattr(sc, "LOG_CAP", 7)
    ctrl._append("x\r\ny\r")
    assert ctrl.output_text() == "b\nc\nx\ny" == panel.log.toPlainText()     # the CR is held back
    ctrl.flush_output()
    assert ctrl.output_text() == "\nc\nx\ny\n"[-7:] == panel.log.toPlainText()


def test_a_crlf_split_across_appends_is_one_line_end(rig):
    """a CR ending one append and the LF starting the next
    are one line end; a CR still held when the output ends (a run's end) is
    a line end of its own."""
    ctrl = rig.ctrl
    panel = console(rig)
    ctrl.clear_output()
    ctrl._append("a\r")
    assert ctrl.output_text() == "a" == panel.log.toPlainText()
    ctrl._append("\nb\r")
    ctrl._append("\r\nc\r")
    assert ctrl.output_text() == "a\nb\n\nc" == panel.log.toPlainText()
    ctrl.flush_output()
    ctrl.flush_output()                                 # nothing held: nothing added
    assert ctrl.output_text() == "a\nb\n\nc\n" == panel.log.toPlainText()
    assert ctrl.run_console("print('d', end='\\r')").ok    # the run's end flushes its CR
    assert ctrl.output_text().endswith("d\n") and panel.log.toPlainText() == ctrl.output_text()


def test_several_appends_shown_at_once(rig, monkeypatch):
    """appends the panel did not hear one by one (here its
    signal blocked), trims included, are shown in one in-place edit at the
    next notification: the shown text is output_text()."""
    ctrl = rig.ctrl
    panel = console(rig)
    monkeypatch.setattr(sc, "LOG_CAP", 24)
    ctrl._append(f"start {SMILE} 0123456789\n")
    rebuilt = []
    real = panel.log.setPlainText
    monkeypatch.setattr(panel.log, "setPlainText", lambda text: rebuilt.append(text) or real(text))
    ctrl.blockSignals(True)
    try:
        for text in ("one\r", "\ntwo ", f"{SMILE}three\r\n", "four"):
            ctrl._append(text)
    finally:
        ctrl.blockSignals(False)
    assert panel.log.toPlainText() != ctrl.output_text()
    ctrl._append("!")
    rig.app.processEvents()
    whole = f"start {SMILE} 0123456789\none\ntwo {SMILE}three\nfour!"
    assert panel.log.toPlainText() == ctrl.output_text() == whole[-24:]
    assert rebuilt == []


def test_a_typed_limit_is_saved_when_the_window_closes(rig):
    """a limit typed but not committed (no Return, no focus
    out) is saved when the window closes."""
    panel = console(rig)
    typed(panel.limit_box, "45")
    assert rig.ctrl.time_limit() == 30
    rig.window.close()
    assert rig.window._closed and rig.ctrl.time_limit() == 45
    assert str(rig.window.settings.value(sc.SETTINGS_KEY)) == "45"


# -- Tools > Macros -----------------------------------------------------------------------------

def test_macros_menu(rig):
    window, ctrl, doc = rig.window, rig.ctrl, rig.doc
    menu = window.macros_menu
    save_library(("Lift", LIFT), ("Boom", "raise ValueError('boom')"))
    entries = open_menu(rig, menu)
    assert entries == [("Lift", True), ("Boom", True), ("-", True), ("Batch run...", True)]
    assert menu.actions()[-1] is window.command_actions["scripting.batch"]
    counts = {len(menu.actions())}
    for _ in range(3):
        open_menu(rig, menu)
        counts.add(len(menu.actions()))
    assert counts == {4}
    lift = next(a for a in menu.actions() if a.text() == "Lift")
    lift.trigger()
    rig.app.processEvents()
    assert doc.history.labels == ("Script",) and ctrl.output_text().count(">>> <snippet Lift>") == 1
    save_library()
    assert open_menu(rig, menu) == [("No saved snippets", False), ("-", True), ("Batch run...", True)]
    snippets.path_of().write_bytes(b"{not json")
    entries = open_menu(rig, menu)
    reason = ctrl.snippets().reason
    assert entries == [(reason, False), ("-", True), ("Batch run...", True)]


def test_console_survives_a_shell_switch(rig):
    """Review Focus 5: the log written in one shell is shown by the other's
    console after a switch, and again after switching back."""
    ctrl, window, app = rig.ctrl, rig.window, rig.app
    first = console(rig)
    QTest.keyClicks(first.editor, "print('kept across')")
    click(first.run_button)
    log = ctrl.output_text()
    assert "kept across" in log
    assert switch(window, app, other(rig.shell)) == (True, "")
    second = console(rig)
    assert second is not first
    assert second.log.toPlainText() == log and second.editor.toPlainText() == "print('kept across')"
    assert switch(window, app, rig.shell) == (True, "")
    again = console(rig)
    assert again is first and again.log.toPlainText() == log


# -- the Batch dialog ---------------------------------------------------------------------------

def test_batch_dialog_by_widgets(rig, monkeypatch):
    """Review Focus 3: maps added (one listed twice: two rows), the output
    folder chosen, a snippet picked, Run; the progress and a row per map. An
    output folder equal to the source folder shows the planned refusal
    before Run."""
    ctrl, prompts = rig.ctrl, rig.prompts
    maps = batch_maps(rig.tmp_path, 2)
    sources = {path: sha(path) for path in maps}
    out = rig.tmp_path / "out"
    out.mkdir()
    save_library(("Lift", LIFT))
    dialog = batch_dialog(rig)
    assert dialog.reason.text() == batch.NO_MAPS and not dialog.run_button.isEnabled()
    prompts.paths[:] = [(str(maps[0]), str(maps[1]), str(maps[0]))]
    click(dialog.add_maps_button)
    assert dialog.map_list.count() == 2
    assert dialog.reason.text() == batch.NO_OUTPUT
    prompts.paths[:] = [str(maps[0].parent)]
    click(dialog.choose_button)
    choose(dialog.snippet_box, "Lift")
    assert dialog.output_line.text() == str(maps[0].parent)
    assert dialog.table.rowCount() == 2
    assert [cell(dialog, r, 2) for r in range(2)] == [batch.SAME_AS_SOURCE] * 2
    assert [cell(dialog, r, 1) for r in range(2)] == ["refused"] * 2
    prompts.paths[:] = [str(out)]
    click(dialog.choose_button)
    assert [cell(dialog, r, 2) for r in range(2)] == ["", ""] and dialog.reason.text() == ""
    held_start(monkeypatch)
    click(dialog.run_button)
    job = ctrl._job
    assert job is not None and job.inputs.source_name == "Lift" and len(job.inputs.maps) == 2
    assert dialog.progress.text() == "0 of 2" and dialog.cancel_button.isEnabled()
    job.run_inline()
    ctrl._poll_batch()
    assert dialog.progress.text() == "2 of 2" and not dialog.cancel_button.isEnabled()
    assert [cell(dialog, r, 0) for r in range(2)] == ["m0.ted", "m1.ted"]
    assert [cell(dialog, r, 1) for r in range(2)] == ["written"] * 2
    assert [cell(dialog, r, 2) for r in range(2)] == [f"Written to {out / 'm0.ted'}", f"Written to {out / 'm1.ted'}"]
    assert all(sha(path) == digest for path, digest in sources.items())
    click(dialog.close_button)


def test_batch_time_limit_is_saved_once_per_edit(rig, monkeypatch):
    """M12 deferred minor (row 11): the Batch dialog's limit is not saved per
    key either ("3601" never saves "360"); it is committed when the edit ends,
    when Run starts a job, and when the dialog or the window closes."""
    ctrl = rig.ctrl
    calls = []
    real = ctrl.set_time_limit
    monkeypatch.setattr(ctrl, "set_time_limit", lambda s: calls.append(s) or real(s))
    maps = batch_maps(rig.tmp_path, 1)
    out = rig.tmp_path / "out"
    out.mkdir()
    save_library(("Lift", LIFT))
    dialog = batch_dialog(rig)
    typed(dialog.limit_box, "3601")
    QTest.keyClick(dialog.limit_box.lineEdit(), Qt.Key.Key_Return)
    assert calls == [] and ctrl.time_limit() == 30
    typed(dialog.limit_box, "120")
    assert calls == [] and ctrl.time_limit() == 30
    dialog.limit_box.editingFinished.emit()               # as focus leaving the box does
    assert calls == [120] and ctrl.time_limit() == 120
    rig.prompts.paths[:] = [(str(maps[0]),)]
    click(dialog.add_maps_button)
    rig.prompts.paths[:] = [str(out)]
    click(dialog.choose_button)
    choose(dialog.snippet_box, "Lift")
    typed(dialog.limit_box, "45")
    assert calls == [120]
    held_start(monkeypatch)
    click(dialog.run_button)                              # a limit still being typed runs the job
    assert calls == [120, 45] and ctrl._job is not None and ctrl._job.inputs.limit_s == 45
    ctrl._job.run_inline()
    ctrl._poll_batch()
    typed(dialog.limit_box, "50")
    click(dialog.close_button)
    assert calls == [120, 45, 50]
    dialog = batch_dialog(rig)
    typed(dialog.limit_box, "60")
    rig.window.close()
    assert rig.window._closed and calls == [120, 45, 50, 60]
    assert str(rig.window.settings.value(sc.SETTINGS_KEY)) == "60"


def test_a_snippet_named_like_the_console_caption_is_a_snippet(rig, monkeypatch):
    """Ruling R17: the combo's items are identities, not captions. A saved
    snippet named exactly "Console text", chosen in the dialog, runs its own
    code; the console item still runs the console text."""
    ctrl, prompts = rig.ctrl, rig.prompts
    maps = batch_maps(rig.tmp_path, 1)
    out = rig.tmp_path / "out"
    out.mkdir()
    save_library((batch.CONSOLE_TEXT, LIFT))
    ctrl.console_text = "print('console')\n"
    dialog = batch_dialog(rig)
    prompts.paths[:] = [(str(maps[0]),)]
    click(dialog.add_maps_button)
    prompts.paths[:] = [str(out)]
    click(dialog.choose_button)
    box = dialog.snippet_box
    same = [i for i in range(box.count()) if box.itemText(i) == batch.CONSOLE_TEXT]
    assert len(same) == 2
    held_start(monkeypatch)
    ran = {}
    for index in same:
        box.setCurrentIndex(index)
        assert dialog.reason.text() == ""
        click(dialog.run_button)
        job = ctrl._job
        ran[tuple(box.itemData(index))] = (job.inputs.code, job.inputs.source_name)
        job.cancel()
        job.run_inline()            # ended (its map not run), so Run is enabled again
        ctrl._poll_batch()
    assert ran == {("console", ""): ("print('console')\n", batch.CONSOLE_TEXT),
                   ("snippet", batch.CONSOLE_TEXT): (LIFT, batch.CONSOLE_TEXT)}
    with pytest.raises(TypeError):
        ctrl.batch_inputs(maps, batch.CONSOLE_TEXT, out, False)     # a caption is not a source
    click(dialog.close_button)


def test_console_text_typed_refreshes_the_dialogs_run(rig):
    """with Console text chosen and the console empty, Run
    is disabled ("The snippet is empty"); typing in the console editor
    enables Run in the open dialog at once (the controller's
    console_text_changed), and clearing it disables Run again."""
    ctrl, prompts = rig.ctrl, rig.prompts
    maps = batch_maps(rig.tmp_path, 1)
    out = rig.tmp_path / "out"
    out.mkdir()
    panel = console(rig)
    panel.editor.clear()
    assert ctrl.console_text == ""
    dialog = batch_dialog(rig)
    prompts.paths[:] = [(str(maps[0]),)]
    click(dialog.add_maps_button)
    prompts.paths[:] = [str(out)]
    click(dialog.choose_button)
    choose(dialog.snippet_box, batch.CONSOLE_TEXT)
    assert dialog.reason.text() == batch.NO_CODE and not dialog.run_button.isEnabled()
    QTest.keyClicks(panel.editor, LIFT)
    assert ctrl.console_text == LIFT
    assert dialog.reason.text() == "" and dialog.run_button.isEnabled()
    panel.editor.selectAll()
    QTest.keyClick(panel.editor, Qt.Key.Key_Delete)
    assert ctrl.console_text == ""
    assert dialog.reason.text() == batch.NO_CODE and not dialog.run_button.isEnabled()
    click(dialog.close_button)
    QTest.keyClicks(panel.editor, LIFT)         # the closed dialog no longer listens
    assert ctrl.console_text == LIFT


def test_add_folder_that_cannot_be_read(rig):
    """Add folder... on a folder that cannot be listed (here: removed after
    it was chosen) adds nothing and says why in the status bar; the slot
    does not raise."""
    prompts = rig.prompts
    maps = batch_maps(rig.tmp_path, 1)
    gone = rig.tmp_path / "gone"
    with pytest.raises(OSError) as raised:
        list(gone.iterdir())
    dialog = batch_dialog(rig)
    prompts.paths[:] = [(str(maps[0]),)]
    click(dialog.add_maps_button)
    prompts.paths[:] = [str(gone)]
    click(dialog.add_folder_button)
    assert dialog.map_list.count() == 1 and dialog.reason.text() == batch.NO_OUTPUT
    error = raised.value.strerror or raised.value
    assert ("warning", f"The folder gone could not be read: {error}") in rig.statuses
    click(dialog.close_button)


def test_a_new_row_redraws_only_the_rows(rig, monkeypatch):
    """A poll tick that carries a row while the job's rows are shown redraws
    the rows and the buttons only: the inputs did not move, so the reason is
    not derived again (no batch_inputs, no library read) and stays shown."""
    ctrl, prompts = rig.ctrl, rig.prompts
    maps = batch_maps(rig.tmp_path, 2)
    out = rig.tmp_path / "out"
    out.mkdir()
    save_library(("Lift", LIFT))
    dialog = batch_dialog(rig)
    prompts.paths[:] = [tuple(str(p) for p in maps)]
    click(dialog.add_maps_button)
    prompts.paths[:] = [str(out)]
    click(dialog.choose_button)
    choose(dialog.snippet_box, "Lift")
    held_start(monkeypatch)
    click(dialog.run_button)
    job = ctrl._job
    job.run_inline()
    derived = []
    real_inputs = ctrl.batch_inputs

    def counting_inputs(*args):
        derived.append(args)
        return real_inputs(*args)
    monkeypatch.setattr(ctrl, "batch_inputs", counting_inputs)
    ctrl._poll_batch()
    assert [cell(dialog, r, 1) for r in range(2)] == ["written"] * 2
    assert not dialog.cancel_button.isEnabled() and dialog.reason.text() == ""
    assert derived == []
    click(dialog.close_button)


# A snippet that prints, then fails on the first map only (M13 verification criteria).
BOOM = ("print('map', doc.path.name)\n"
        "if doc.path.name == 'm0.ted':\n"
        "    raise ValueError('boom')\n" + LIFT)


def click_cell(dialog, row, column):
    """Select a results cell by a mouse click on it."""
    rect = dialog.table.visualItemRect(dialog.table.item(row, column))
    QTest.mouseClick(dialog.table.viewport(), Qt.MouseButton.LeftButton, pos=rect.center())
    QApplication.processEvents()
    return dialog.details.toPlainText()


def ready_dialog(rig, monkeypatch, code, out_name="out"):
    ctrl, prompts = rig.ctrl, rig.prompts
    maps = batch_maps(rig.tmp_path, 2)
    out = rig.tmp_path / out_name
    out.mkdir()
    save_library(("Boom", code))
    dialog = batch_dialog(rig)
    prompts.paths[:] = [tuple(str(p) for p in maps)]
    click(dialog.add_maps_button)
    prompts.paths[:] = [str(out)]
    click(dialog.choose_button)
    choose(dialog.snippet_box, "Boom")
    held_start(monkeypatch)
    return dialog, maps, out


def test_details_show_the_traceback(rig, monkeypatch):
    """M13 verification criteria (Review Focus 4): the details pane under the results shows
    the selected row's message, then what its snippet printed, then, for a
    failed map, the traceback; the Details cell keeps the summary and its
    tooltip carries the same text."""
    ctrl = rig.ctrl
    dialog, _maps, out = ready_dialog(rig, monkeypatch, BOOM)
    assert dialog.details.isReadOnly() and dialog.details.toPlainText() == ""
    click(dialog.run_button)
    ctrl._job.run_inline()
    ctrl._poll_batch()
    assert [cell(dialog, r, 1) for r in range(2)] == ["failed", "written"]
    failed = click_cell(dialog, 0, 0)
    summary = cell(dialog, 0, 2)
    assert summary == "Script failed: ValueError: boom; nothing changed"
    assert failed.startswith(summary + "\n")
    assert "map m0.ted" in failed and "Traceback" in failed and failed.rstrip().endswith("ValueError: boom")
    assert dialog.table.item(0, 2).toolTip() == failed
    written = click_cell(dialog, 1, 2)
    assert written == f"Written to {out / 'm1.ted'}\n\nmap m1.ted"
    assert dialog.table.item(1, 2).toolTip() == written
    click(dialog.close_button)


def test_details_follow_the_current_job(rig, monkeypatch):
    """The pane shows only the current rows: a planned refusal before Run,
    nothing for a map not run yet, and a new Run empties it at once."""
    ctrl, prompts = rig.ctrl, rig.prompts
    dialog, maps, out = ready_dialog(rig, monkeypatch, BOOM)
    prompts.paths[:] = [str(maps[0].parent)]
    click(dialog.choose_button)
    assert click_cell(dialog, 0, 0) == batch.SAME_AS_SOURCE
    prompts.paths[:] = [str(out)]
    click(dialog.choose_button)
    assert dialog.details.toPlainText() == ""
    click(dialog.run_button)
    first = ctrl._job
    assert click_cell(dialog, 0, 0) == ""              # not run yet
    first.run_inline()
    ctrl._poll_batch()
    assert "ValueError: boom" in click_cell(dialog, 0, 0)
    second_out = rig.tmp_path / "second"
    second_out.mkdir()
    prompts.paths[:] = [str(second_out)]
    click(dialog.choose_button)
    assert dialog.details.toPlainText() == ""          # the plan again: no refusal for row 0
    dialog.table.setCurrentCell(0, 0)
    click(dialog.run_button)
    assert ctrl._job is not first
    assert dialog.details.toPlainText() == "" and cell(dialog, 0, 2) == ""
    ctrl._job.run_inline()
    ctrl._poll_batch()
    assert "ValueError: boom" in dialog.details.toPlainText()   # the selection stays on row 0
    click(dialog.close_button)


def test_overwrite_toggle(rig, monkeypatch):
    ctrl, prompts = rig.ctrl, rig.prompts
    maps = batch_maps(rig.tmp_path, 2)
    dialog = batch_dialog(rig)
    prompts.paths[:] = [tuple(str(p) for p in maps)]
    click(dialog.add_maps_button)
    QTest.keyClicks(console(rig).editor, LIFT)
    assert dialog.reason.text() == batch.NO_OUTPUT and dialog.overwrite_note.isHidden()
    tick(dialog.overwrite_box)
    assert dialog.overwrite_box.isChecked()
    assert not dialog.output_line.isEnabled() and not dialog.choose_button.isEnabled()
    assert dialog.overwrite_note.isVisible()
    assert dialog.overwrite_note.text() == "Each original is replaced; a backup is kept beside it"
    assert dialog.reason.text() == "" and dialog.run_button.isEnabled()
    held_start(monkeypatch)
    prompts.answers[:] = ["No"]
    click(dialog.run_button)
    assert ("ask", "Batch run", "Save over 2 original maps? Each gets a backup.") in prompts.asked
    assert ctrl._job is None
    tick(dialog.overwrite_box)
    assert not dialog.overwrite_box.isChecked() and dialog.output_line.isEnabled() and dialog.overwrite_note.isHidden()
    click(dialog.close_button)


def test_closing_the_dialog_cancels(rig):
    """Review Focus 5: Close while a looping snippet runs on the real thread
    cancels the job; its thread ends within 2 s."""
    ctrl, prompts = rig.ctrl, rig.prompts
    maps = batch_maps(rig.tmp_path, 2)
    out = rig.tmp_path / "out"
    out.mkdir()
    save_library(("Loop", "while True:\n    pass\n"))
    dialog = batch_dialog(rig)
    prompts.paths[:] = [tuple(str(p) for p in maps), str(out)]
    click(dialog.add_maps_button)
    click(dialog.choose_button)
    choose(dialog.snippet_box, "Loop")
    click(dialog.run_button)
    job = ctrl._job
    deadline = time.monotonic() + 30
    while not job.snippet_started and time.monotonic() < deadline:
        time.sleep(0.01)
    assert job.snippet_started and job._thread.is_alive()
    started = time.monotonic()
    click(dialog.close_button)
    assert job.join(2) and time.monotonic() - started < 2
    assert not job._thread.is_alive()
    assert [row.status for row in job.rows()] == ["cancelled", "not run"]
    rig.app.processEvents()
    assert [w for w in dialogs_alive() if w.isVisible()] == []


def test_cancel_ends_a_worker_stuck_in_c(rig, monkeypatch):
    """Ruling R13: the snippet waits inside C (``time.sleep(1000)``), where
    the cancel never reaches. Cancel arms the reaper (held here, then fired
    explicitly): the job ends, both maps read "not run", the worker process
    is gone, the poll timer stops with the summary and Run is enabled."""
    ctrl, prompts = rig.ctrl, rig.prompts
    maps = batch_maps(rig.tmp_path, 2)
    out = folder(rig.tmp_path / "out")
    marker = rig.tmp_path / "sleeping"
    save_library(("Stuck", stuck(marker)))
    reaps = held_reaper(monkeypatch)
    dialog = batch_dialog(rig)
    prompts.paths[:] = [tuple(str(p) for p in maps), str(out)]
    click(dialog.add_maps_button)
    click(dialog.choose_button)
    choose(dialog.snippet_box, "Stuck")
    click(dialog.run_button)
    job = ctrl._job
    try:
        wait_stuck(job, marker)
        click(dialog.cancel_button)
        assert reaps == [(int(batch.STOP_GRACE_S * 1000), job)]
        time.sleep(0.3)
        ctrl._poll_batch()
        assert job.worker.poll() is None and ctrl.batch_running()       # the cancel alone does not end it
        assert not dialog.run_button.isEnabled() and dialog.cancel_button.isEnabled()
        ctrl._reap_cancelled(job)
        assert job.join(batch.KILL_WAIT_S + 5), job.rows()
        ctrl._poll_batch()
        assert job.worker.poll() is not None and not job.alive()
        assert not ctrl.batch_running() and not ctrl._poll_timer.isActive()
        assert [row.status for row in ctrl.batch_rows()] == ["not run", "not run"]
        assert [cell(dialog, r, 1) for r in range(2)] == ["not run", "not run"]
        assert dialog.run_button.isEnabled() and not dialog.cancel_button.isEnabled()
        assert ("info", "Batch done: 0 written, 0 unchanged, 0 failed, 2 not run") in rig.statuses
        assert not any(out.iterdir())
    finally:
        if job.worker is not None and job.worker.poll() is None:
            job.worker.kill()
            job.worker.wait()
    click(dialog.close_button)


def test_windows_do_not_leak(rig):
    ctrl, window, app = rig.ctrl, rig.window, rig.app
    before = receivers(ctrl)
    for _ in range(3):
        dialog = batch_dialog(rig)
        assert receivers(ctrl) != before
        click(dialog.close_button)
        assert receivers(ctrl) == before        # disconnected at the close
        del dialog
    app.processEvents()
    QApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    gc.collect()
    assert [o for o in gc.get_objects() if isinstance(o, BatchDialog)] == [] and dialogs_alive() == []
    # The console in both shells, then three more round trips.
    console(rig)
    assert switch(window, app, other(rig.shell)) == (True, "")
    console(rig)
    steady = receivers(ctrl)
    for _ in range(3):
        assert switch(window, app, rig.shell) == (True, "")
        console(rig)
        assert switch(window, app, other(rig.shell)) == (True, "")
        console(rig)
    app.processEvents()
    QApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    gc.collect()
    assert len([o for o in gc.get_objects() if isinstance(o, ConsolePanel)]) <= 2      # one per shell
    assert receivers(ctrl) == steady
    # Retiring the parked shell releases its console before the widget is deleted.
    window.interface_switcher.release_parked()
    output, library, batch_changed, progress, limit, console_text = steady
    assert receivers(ctrl) == (output - 1, library - 1, batch_changed, progress, limit - 1, console_text)
    app.processEvents()
    QApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    gc.collect()
    assert len([o for o in gc.get_objects() if isinstance(o, ConsolePanel)]) <= 1
