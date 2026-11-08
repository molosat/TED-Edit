"""The Erosion and Auto-paint windows (Phase 8 X10, M10 Decision 7) in both
shells: reached from the Tools menu, built at first use, every control
written through the generator controller and every step driven through
QTest and the menu actions. Number boxes that hold no complete in-range
number keep Preview and Apply disabled without calling the controller.
Closing a window, a shell switch and a map switch end its preview; the
windows hold nothing alive once closed. Jobs run through the recorded
``run_background``; debounces are held and fired by the tests; prompts are
the headless ``Prompts`` (no real modal dialog)."""

import os

os.environ["QT_QPA_PLATFORM"] = "offscreen"

import dataclasses
import gc
from types import SimpleNamespace

import pytest

pytest.importorskip("PySide6")
from PySide6.QtCore import QEvent, QPointF, SIGNAL, Qt
from PySide6.QtGui import QFocusEvent, QMouseEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QMenu, QApplication, QPushButton

from tededit import erosion, paint_rules
from tededit.controllers import generators as gc_module
from tededit.paint_rules import PaintRule
from tededit.ui.generator_windows import AutoPaintWindow, ErosionWindow, RuleTable
from tededit.ui.shells.right_panel import tool_commands
from editing_helpers import app, fake_3d, make_window, object_map  # noqa: F401
from gameplay_helpers import space_gameplay_map
from generator_helpers import Jobs, doc_state, fire, generator_map
from test_ui_generators import RULES, THERMAL, open_rig, own, rename_slot
from test_ui_interface_switch import switch
from test_ui_objects_2d import click as click_2d, event, pixel
from test_ui_shaping import shell  # noqa: F401

KINDS = gc_module.KINDS
CLASSES = {"erosion": ErosionWindow, "autopaint": AutoPaintWindow}
COMMANDS = {"erosion": "generators.erosion", "autopaint": "generators.autopaint"}
LABELS = {"erosion": "Erosion...", "autopaint": "Auto-paint..."}
PLATEAU = ((200.0, 200.0), (440.0, 200.0), (440.0, 440.0))


@pytest.fixture
def rig(make_window, app, shell, monkeypatch, tmp_path):
    rig = open_rig(make_window, app, shell, monkeypatch, generator_map(tmp_path))
    rig.tmp_path = tmp_path
    return rig


# -- real input --------------------------------------------------------------------------

def windows_alive(kind=None):
    classes = (CLASSES[kind],) if kind else tuple(CLASSES.values())
    return [w for w in QApplication.topLevelWidgets() if isinstance(w, classes)]


def open_window(rig, kind):
    """Trigger the Tools menu action; the window it shows."""
    window = rig.window
    window._update_actions()
    action = window.command_actions[COMMANDS[kind]]
    assert action.isEnabled()
    action.trigger()
    rig.app.processEvents()             # the rule-set library is read at idle
    shown = [w for w in windows_alive(kind) if w.isVisible()]
    assert len(shown) == 1
    return shown[0]


def click(widget):
    assert widget.isEnabled()
    QTest.mouseClick(widget, Qt.LeftButton)


def typed(box, text):
    """Select the box's text and type ``text`` (a Delete for empty)."""
    edit = box.lineEdit()
    QTest.keyClick(edit, Qt.Key.Key_A, Qt.KeyboardModifier.ControlModifier)
    if text:
        QTest.keyClicks(edit, text)
    else:
        QTest.keyClick(edit, Qt.Key.Key_Delete)


def pasted(box, text):
    """Replace the box's text in one edit (select all, paste), so no
    intermediate text reaches the box: "90" never passes through "9"."""
    QApplication.clipboard().setText(text)
    edit = box.lineEdit()
    QTest.keyClick(edit, Qt.Key.Key_A, Qt.KeyboardModifier.ControlModifier)
    if text:
        QTest.keyClick(edit, Qt.Key.Key_V, Qt.KeyboardModifier.ControlModifier)
    else:
        QTest.keyClick(edit, Qt.Key.Key_Delete)
    assert edit.text() == text


def pick(combo, text):
    """Choose ``text`` with the arrow keys (each step emits ``activated``)."""
    target = combo.findText(text)
    assert target >= 0, [combo.itemText(i) for i in range(combo.count())]
    while combo.currentIndex() != target:
        QTest.keyClick(combo, Qt.Key.Key_Down if combo.currentIndex() < target else Qt.Key.Key_Up)
    assert combo.currentText() == text


def select_row(table, row):
    header = table.verticalHeader()
    y = header.sectionViewportPosition(row) + header.sectionSize(row) // 2
    QTest.mouseClick(header.viewport(), Qt.LeftButton, Qt.NoModifier, QPointF(4, y).toPoint())
    assert table.currentRow() == row


def checkbox(window, text):
    return next(box for box in window.findChildren(type(window.invert_box)) if box.text() == text)


def tick(box):
    """Click a check box on its indicator (a click past its text misses it)."""
    assert box.isEnabled()
    QTest.mouseClick(box, Qt.LeftButton, Qt.NoModifier, QPointF(6, box.height() / 2).toPoint())


def preview_on(rig, window):
    """Preview clicked: its one job, taken and not delivered."""
    click(window.preview_button)
    assert window.preview_button.isChecked() and rig.gen.preview_on(window.kind)
    assert own(rig) == [f"generators.{window.kind}"]
    return rig.jobs.take(window.kind)


def shown(rig, window):
    assert Jobs.deliver(preview_on(rig, window))
    preview = rig.gen.preview(window.kind)
    assert preview is not None and preview.changed
    assert window.apply_button.isEnabled() and window.summary.text() == preview.summary
    return preview


def drawn(rig, kind):
    return kind in rig.window.view._tint_images


# -- the menu ------------------------------------------------------------------------------

def test_reachable_from_the_tools_menu(rig: SimpleNamespace) -> None:
    window, hub = rig.window, rig.hub
    menu: QMenu = (window.shell.classic_menus.ted_edit_menus["tools"]
            if window.shell.name == "legacy" else window.tools_menu)
    actions = menu.actions()
    backdrop = actions.index(window.command_actions["space.backdrop"])
    for offset, kind in enumerate(KINDS, 1):
        action = window.command_actions[COMMANDS[kind]]
        assert COMMANDS[kind] in window.shell.reachable()
        assert action.text() == LABELS[kind]
        if window.shell.name == "legacy":
            action_index: int = actions.index(action)
            if kind == "erosion":
                assert actions[action_index - 1] is window.brush_presets_menu.menuAction()
                assert actions[action_index + 1].data() == "measure.tool"
            else:
                assert actions[action_index - 1].data() == "brush.larger"
                assert actions[action_index + 1] is window.brush_presets_menu.menuAction()
        else:
            assert actions.index(action) == backdrop + offset
    assert tool_commands(hub.registry, "generators") == ()      # no Tool Details button
    assert not [b for b in window.findChildren(QPushButton) if b.text() in LABELS.values()]
    opened = {kind: open_window(rig, kind) for kind in KINDS}
    assert isinstance(opened["erosion"], ErosionWindow) and isinstance(opened["autopaint"], AutoPaintWindow)
    for kind in KINDS:
        assert not opened[kind].isModal()
        window.command_actions[COMMANDS[kind]].trigger()        # a second trigger raises the same window
        assert windows_alive(kind) == [opened[kind]] and opened[kind].isVisible()
    window.show_document(space_gameplay_map())
    rig.app.processEvents()
    window._update_actions()
    for kind in KINDS:
        action = window.command_actions[COMMANDS[kind]]
        assert not action.isEnabled() and action.toolTip() == gc_module.LAND_ONLY


def test_lazy_and_no_golden_shift(rig):
    assert windows_alive() == []
    assert rig.window._generator_windows == {}
    open_window(rig, "erosion")
    assert len(windows_alive("erosion")) == 1 and windows_alive("autopaint") == []


# -- the erosion window -----------------------------------------------------------------------

def test_erosion_window_drives_the_controller(rig):
    gen = rig.gen
    window = open_window(rig, "erosion")
    typed(window.iterations, "20")
    typed(window.talus, "40")
    assert (gen.erosion_params().iterations, gen.erosion_params().talus) == (20, 40.0)
    pick(window.kind_box, erosion.HYDRAULIC)
    assert gen.erosion_params().kind == erosion.HYDRAULIC
    assert window.talus.isHidden() and not window.rain.isHidden() and not window.solubility.isHidden()
    pick(window.kind_box, erosion.THERMAL)
    assert not window.passability_box.isChecked()
    tick(window.passability_box)
    assert gen.erosion_params() == dataclasses.replace(THERMAL, iterations=20, talus=40.0, update_passability=True)
    assert not window.talus.isHidden() and window.rain.isHidden()
    job = preview_on(rig, window)
    progress = gen._progress["erosion"]
    assert window.progress.value() == 0
    progress.done = 7                   # the worker's counter, polled every PROGRESS_MS
    gen._poll_progress()
    assert (window.progress.value(), window.progress.maximum()) == (7, 20)
    assert window.cancel_button.isEnabled() and not window.apply_button.isEnabled()
    assert Jobs.deliver(job)
    assert (window.progress.value(), window.progress.maximum()) == (0, 1)
    preview = gen.preview("erosion")
    assert preview is not None and window.summary.text() == preview.summary
    click(window.apply_button)
    assert rig.doc.history.labels == ("Erosion",)
    assert not window.preview_button.isChecked() and not gen.preview_on("erosion")


BAD_TALUS = ("-", "1e", "", "90")


def test_number_boxes_gate_preview(rig):
    """Review Focus 4: an unfinished or out-of-range text disables Apply,
    and turning Preview on, with its reason; the controller is not called.
    A Preview that is on stays enabled, so it can always be turned off."""
    gen = rig.gen
    window = open_window(rig, "erosion")
    before = gen.erosion_params()
    calls = []
    real = gen.set_erosion_params
    gen.set_erosion_params = lambda params: calls.append(params) or real(params)
    try:
        for preview in (False, True):
            if preview:
                shown(rig, window)
            for text in BAD_TALUS:
                pasted(window.talus, text)
                assert window.preview_button.isEnabled() == preview and not window.apply_button.isEnabled(), text
                assert window.reason.text() == "Talus angle: type a number from 0.0 to 89.0", text
                assert gen.erosion_params() == before and calls == [], text
            if preview:
                click(window.preview_button)        # off, despite the reason
                assert not gen.preview_on("erosion") and not window.preview_button.isEnabled()
            pasted(window.talus, "20")              # the value again: complete, so it is written
            assert window.preview_button.isEnabled() and window.reason.text() == ""
            assert gen.erosion_params() == before
            calls.clear()
        pasted(window.talus, "30")
        assert gen.erosion_params().talus == 30.0 and window.preview_button.isEnabled()
        assert window.reason.text() == ""
    finally:
        del gen.set_erosion_params


def test_refusal_follows_the_map(rig):
    """With Preview off, the reason follows what the controller hears: a
    Plateau drawn by clicks enables erosion's Preview, and a slot locked in
    the document (a document-only change that moves ``resolve``) moves
    auto-paint's reason."""
    gen, hub, view = rig.gen, rig.hub, rig.window.view
    windows = {kind: open_window(rig, kind) for kind in KINDS}
    erosion_window, paint_window = windows["erosion"], windows["autopaint"]
    pick(erosion_window.scope_box, "Plateau polygon")
    assert erosion_window.reason.text() == gc_module.NO_POLYGON["erosion"]
    assert not erosion_window.preview_button.isEnabled()
    assert hub.session_controller.set("tool", "Plateau")
    rig.window.view_host.show_workspace("2d")
    rig.window.activateWindow()
    rig.app.processEvents()
    view.fit()
    rig.app.processEvents()
    view.setFocus()
    surface = (rig.window, rig.doc, hub, view)
    for x, y in PLATEAU:
        click_2d(surface, x, y)
    assert hub.height.pending_plateau() is not None and not gen.preview_on("erosion")
    assert erosion_window.reason.text() == "" and erosion_window.preview_button.isEnabled()
    assert paint_window.reason.text() == "" and paint_window.preview_button.isEnabled()
    assert rig.doc.set_field("terrain.layer_lock", {"slot": 1}, 1)       # "rock" is locked
    assert paint_window.reason.text() == "Rule 1: slot 1 (rock) is locked"
    assert not paint_window.preview_button.isEnabled() and not gen.preview_on("autopaint")
    assert rig.doc.undo()
    assert paint_window.reason.text() == "" and paint_window.preview_button.isEnabled()


# -- the auto-paint window --------------------------------------------------------------------

def test_rule_table_edits(rig):
    """Review Focus 4: the cell editors, the mask and the order reach the
    rules; an empty range cell is None; a minimum above its maximum shows
    the rule's refusal."""
    gen = rig.gen
    assert gen.set_paint_rules(())
    window = open_window(rig, "autopaint")
    table = window.table
    assert isinstance(table, RuleTable)
    assert window.reason.text() == gc_module.NO_RULES and not window.preview_button.isEnabled()
    click(window.add_button)
    click(window.add_button)
    current = rig.doc.layer_names[rig.hub.texture.get("slot")]
    assert gen.paint_rules() == (PaintRule(current), PaintRule(current))
    pick(table.texture_box(0), "rock")
    pick(table.texture_box(1), "sand")
    typed(table.box(0, "slope_min"), "20")
    typed(table.box(1, "height_min"), "-5")
    typed(table.box(1, "height_max"), "12.5")
    typed(table.box(1, "blend"), "40")
    select_row(table, 0)
    tick(checkbox(window, "Steep"))
    tick(checkbox(window, "grass"))
    tick(window.invert_box)
    first = PaintRule("rock", slope_min=20.0, codes=frozenset({0x2}), on_textures=("grass",), invert=True)
    second = PaintRule("sand", height_min=-5.0, height_max=12.5, blend=40.0)
    assert gen.paint_rules() == (first, second)
    click(window.down_button)
    assert gen.paint_rules() == (second, first) and table.currentRow() == 1
    assert table.texture_box(0).currentText() == "sand" and table.box(1, "slope_min").lineEdit().text() == "20.0"
    assert window.invert_box.isChecked()                # the mask follows the moved rule
    click(window.remove_button)
    click(window.remove_button)
    assert gen.paint_rules() == ()
    assert not window.preview_button.isEnabled() and window.reason.text() == "Add a rule first"
    # An empty range cell is None; a minimum above its maximum is the rule's refusal.
    extra = (("note", '"kept"'),)
    assert gen.set_paint_rules((PaintRule("rock", slope_min=30.0, extra=extra),))
    assert table.box(0, "slope_min").lineEdit().text() == "30.0"
    typed(table.box(0, "slope_min"), "")
    rule = gen.paint_rules()[0]
    assert rule.slope_min is None and rule.extra == extra       # edited with replace: unknown keys kept
    typed(table.box(0, "height_min"), "50")
    typed(table.box(0, "height_max"), "10")
    assert (gen.paint_rules()[0].height_min, gen.paint_rules()[0].height_max) == (50.0, 10.0)
    assert window.reason.text() == "Rule 1: Height min is above Height max"
    assert not window.preview_button.isEnabled()
    # A cell that is no number yet keeps Preview off and leaves the rule alone.
    typed(table.box(0, "height_max"), "60")
    assert window.preview_button.isEnabled()
    before = gen.paint_rules()
    pasted(table.box(0, "slope_max"), "1e")
    assert gen.paint_rules() == before and not window.preview_button.isEnabled()
    assert window.reason.text().startswith("Rule 1 Slope max: type a number from 0.0 to 90.0")



def test_rule_cells_say_their_range(app):
    """M10 deferred minor: every range and blend cell's tooltip names its
    limits (the height cells' fixed +/-100000 included) and, for a range
    cell, that empty means no limit."""
    table = RuleTable()
    try:
        table.show_rules((PaintRule("rock"),), ("rock",))
        assert table.box(0, "height_min").toolTip() == (
            "Height min (world units): -100000.0 to 100000.0, or empty for no limit")
        assert table.box(0, "height_max").toolTip() == (
            "Height max (world units): -100000.0 to 100000.0, or empty for no limit")
        assert table.box(0, "slope_max").toolTip() == "Slope max (degrees): 0.0 to 90.0, or empty for no limit"
        assert table.box(0, "blend").toolTip() == f"Blend (world units): 0.0 to {paint_rules.MAX_BLEND:.1f}"
    finally:
        table.deleteLater()

def test_rule_sets_from_the_window(rig):
    gen, prompts = rig.gen, rig.hub.prompts
    window = open_window(rig, "autopaint")
    assert window.save_button.isEnabled() and not window.delete_button.isEnabled()
    typed(window.seed_box, "42")
    assert gen.paint_seed() == 42
    click(window.reroll_button)
    seed = gen.paint_seed()
    assert seed != 42 and window.seed_box.lineEdit().text() == str(seed)
    prompts.answers.append("Hills")
    click(window.save_button)
    assert gen.rule_sets().names() == ("Hills",)
    assert gen.set_paint_seed(7) and window.seed_box.lineEdit().text() == "7"
    assert [window.set_box.itemText(i) for i in range(window.set_box.count())][1:] == ["Hills"]
    click(window.remove_button)
    click(window.remove_button)
    assert gen.paint_rules() == ()
    pick(window.set_box, "Hills")
    assert gen.paint_rules() == RULES and window.table.rowCount() == len(RULES)
    assert gen.paint_seed() == seed and window.seed_box.lineEdit().text() == str(seed)
    prompts.answers.append("Delete")
    click(window.delete_button)
    assert gen.rule_sets().names() == () and window.set_box.count() == 1
    assert prompts.asked[-1][0] == "ask"                    # the delete was confirmed
    click(window.close_button)
    # An unreadable library file: read-only with its reason, never rewritten.
    path = paint_rules.path_of()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"{not json")
    window = open_window(rig, "autopaint")
    assert window.library_note.text() == "paint_rules.json could not be read; fix or move it to save rule sets"
    assert not window.save_button.isEnabled() and not window.delete_button.isEnabled()
    shown(rig, window)
    click(window.apply_button)
    assert rig.doc.history.labels == ("Auto-paint",)
    assert path.read_bytes() == b"{not json"


# -- ends --------------------------------------------------------------------------------------

def esc(window):
    QTest.keyClick(window, Qt.Key.Key_Escape)


def close_button(window):
    click(window.close_button)


def title_bar(window):
    window.close()


ENDS = {"Esc": esc, "Close": close_button, "title bar": title_bar}


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("end", list(ENDS))
def test_closing_ends_the_preview(rig, kind, end):
    """Review Focus 5: closing the window (Esc, Close, the title bar) turns
    Preview off, cancels the running job, clears the drawing and leaves the
    document untouched."""
    gen, state = rig.gen, doc_state(rig.doc)
    window = open_window(rig, kind)
    shown(rig, window)
    assert drawn(rig, kind)
    ENDS[end](window)
    assert not window.isVisible() and not gen.preview_on(kind) and gen.preview(kind) is None
    assert not drawn(rig, kind) and rig.window._generator_windows == {}
    window = open_window(rig, kind)
    job = preview_on(rig, window)
    progress = gen._progress[kind]
    ENDS[end](window)
    assert progress.cancelled() and gen.state(kind) == "idle" and not gen.preview_on(kind)
    assert not Jobs.deliver(job)                            # the late delivery is dropped
    assert gen.preview(kind) is None and not drawn(rig, kind)
    assert doc_state(rig.doc) == state and rig.doc.history.labels == ()


def test_shell_switch_ends_but_keeps_the_window(rig):
    """Review Focus 5: a shell switch ends a shown preview and a running
    job, with the status; the window stays open with Preview unchecked."""
    gen, state = rig.gen, doc_state(rig.doc)
    window = open_window(rig, "erosion")
    other = {"legacy": "modern", "modern": "legacy"}
    shown(rig, window)
    assert switch(rig.window, rig.app, other[rig.shell]) == (True, "")
    assert ("info", "Erosion preview ended (interface switch)") in rig.statuses
    assert window.isVisible() and not window.preview_button.isChecked()
    assert gen.preview("erosion") is None and not drawn(rig, "erosion")
    job = preview_on(rig, window)
    rig.statuses.clear()
    assert switch(rig.window, rig.app, rig.shell) == (True, "")
    assert ("info", "Erosion preview ended (interface switch)") in rig.statuses
    assert window.isVisible() and not window.preview_button.isChecked() and gen.state("erosion") == "idle"
    assert not Jobs.deliver(job) and gen.preview("erosion") is None and not drawn(rig, "erosion")
    assert doc_state(rig.doc) == state


def test_map_switch_ends_the_preview(rig):
    gen = rig.gen
    windows = {kind: open_window(rig, kind) for kind in KINDS}
    shown(rig, windows["erosion"])
    job = preview_on(rig, windows["autopaint"])
    other = generator_map(rig.tmp_path / "other", slots=("dirt", "lava"))
    rig.window.show_document(other)
    rig.app.processEvents()
    for kind, window in windows.items():
        assert not gen.preview_on(kind) and gen.preview(kind) is None and not drawn(rig, kind)
        assert window.isVisible() and not window.preview_button.isChecked()
    assert not Jobs.deliver(job)
    table = windows["autopaint"].table
    combo = table.texture_box(0)
    assert [combo.itemText(i) for i in range(combo.count())] == ["dirt", "lava", "rock (no slot on this map)"]
    assert windows["autopaint"].reason.text().startswith("Rule 1: the texture rock has no slot on this map")
    select_row(table, 0)
    texts = [box.text() for box in windows["autopaint"].texture_boxes]
    assert texts == ["dirt", "lava"]


def move_2d(view, x, y):
    """A move with no button down (the release was lost with the focus)."""
    pos = QPointF(pixel(view, x, y))
    QApplication.sendEvent(view.viewport(), QMouseEvent(QMouseEvent.Type.MouseMove, pos, pos, Qt.NoButton,
                                                        Qt.NoButton, Qt.NoModifier))


def test_scope_lasso_and_focus_loss(rig, monkeypatch):
    """Review Focus 5: a new Shift-drag lasso for the erosion scope clears the
    shown preview at its first point; a focus loss mid-lasso ends it through
    ShapeController.cancel_drag with its points kept; no job starts while it
    is drawn, and one recompute runs for the kept polygon."""
    gen, hub, view = rig.gen, rig.hub, rig.window.view
    surface = (rig.window, rig.doc, hub, view)
    assert hub.session_controller.set("tool", "Plateau")
    for x, y in PLATEAU:
        assert hub.shape.add_point(x, y)
    window = open_window(rig, "erosion")
    pick(window.scope_box, "Plateau polygon")
    assert gen.scope("erosion") == "Plateau polygon"
    shown(rig, window)
    ended = []
    real = hub.shape.cancel_drag

    def cancel_drag():
        ended.append(list(hub.shape.points))
        return real()
    monkeypatch.setattr(hub.shape, "cancel_drag", cancel_drag)
    rig.window.view_host.show_workspace("2d")  # the 2D view (the modern shell opens on 3D)
    rig.window.activateWindow()         # back to the map, as the user's click there does
    rig.app.processEvents()
    view.fit()
    rig.app.processEvents()
    view.setFocus()
    assert view.hasFocus()
    event(surface, QMouseEvent.Type.MouseButtonPress, 100, 100, Qt.ShiftModifier)
    assert hub.shape.lasso and gen.preview("erosion") is None and not drawn(rig, "erosion")
    for x, y in ((500, 100), (500, 500), (100, 500)):
        event(surface, QMouseEvent.Type.MouseMove, x, y, Qt.ShiftModifier)
    assert fire(rig.window, "erosion") and own(rig) == []   # re-armed while the lasso is drawn
    QApplication.sendEvent(view, QFocusEvent(QEvent.Type.FocusOut))
    assert ended and not hub.shape.lasso
    kept = hub.shape.points
    assert len(kept) > 3 and kept == ended[-1] and hub.height.pending_plateau() is not None
    move_2d(view, 300, 300)
    assert not hub.shape.lasso and hub.shape.points == kept and own(rig) == []
    assert fire(rig.window, "erosion")
    assert own(rig) == ["generators.erosion"]
    job = rig.jobs.take("erosion")
    assert job[2].__self__.inputs.polygon == hub.height.pending_plateau()
    assert not fire(rig.window, "erosion")                  # exactly one recompute
    assert Jobs.deliver(job) and gen.preview("erosion") is not None


def receivers(rig):
    """Every controller signal a window connects to (it connects to no other)."""
    gen = rig.gen
    return (gen.receivers(SIGNAL("state_changed(QString)")), gen.receivers(SIGNAL("preview_changed(QString)")),
            gen.receivers(SIGNAL("progress_changed(QString,int,int)")), gen.receivers(SIGNAL("library_changed()")),
            gen.receivers(SIGNAL("refusal_changed(QString)")))


def test_windows_do_not_leak(rig):
    before = receivers(rig)
    for _ in range(3):
        for kind in KINDS:
            window = open_window(rig, kind)
            assert receivers(rig) != before
            click(window.close_button)
            assert receivers(rig) == before     # disconnected at the close, before the window is deleted
            del window
    rig.app.processEvents()
    QApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    gc.collect()
    assert [o for o in gc.get_objects() if isinstance(o, (ErosionWindow, AutoPaintWindow, RuleTable))] == []
    assert windows_alive() == [] and receivers(rig) == before



# -- final review fixes -------------------------------------------------------------------

@pytest.mark.parametrize("kind", KINDS)
def test_failed_preview_says_why(rig, kind):
    """Final review (Minor 3): after a failed job the window keeps Preview
    checked and says why; an invalidation clears the reason."""
    gen = rig.gen
    window = open_window(rig, kind)
    assert Jobs.deliver(preview_on(rig, window), RuntimeError("broken on purpose")) is False
    assert gen.state(kind) == "failed" and window.preview_button.isChecked()
    expected = f"{gc_module.LABELS[kind]} preview failed: {gen.failure(kind)}"
    assert "broken on purpose" in expected and window.summary.text() == expected
    if kind == "erosion":
        typed(window.iterations, "13")
    else:
        typed(window.seed_box, "6")
    assert gen.state(kind) == "idle" and window.summary.text() == ""


def texture_items(combo):
    return [combo.itemText(i) for i in range(combo.count())]


def test_slot_lists_follow_layer_materials(rig):
    """Final review (Minor 4): the rule table's slot lists follow a Layer
    materials change, both when it moves the refusal and when it does not."""
    window = open_window(rig, "autopaint")
    combo = window.table.texture_box(0)
    assert texture_items(combo) == ["grass", "rock", "sand", "snow"]
    rename_slot(rig.doc, 3, "ice")                      # no rule names "snow"
    assert texture_items(combo) == ["grass", "rock", "sand", "ice"] and window.reason.text() == ""
    rename_slot(rig.doc, 1, "gravel")                   # rule 1's "rock" has no slot
    assert window.reason.text() == rig.gen.refusal("autopaint") != ""
    assert texture_items(combo) == ["grass", "gravel", "sand", "ice", "rock (no slot on this map)"]
    assert combo.currentText() == "rock (no slot on this map)"


def test_switching_kind_moves_the_default_count(rig):
    """Final review (Minor 5): switching Kind moves the old kind's default
    iteration count to the new kind's; a count the user chose is kept."""
    gen = rig.gen
    assert gen.set_erosion_params(erosion.default_for(erosion.THERMAL))
    window = open_window(rig, "erosion")
    pick(window.kind_box, erosion.HYDRAULIC)
    assert gen.erosion_params().iterations == erosion.default_for(erosion.HYDRAULIC).iterations == 100
    assert window.iterations.value() == 100
    pick(window.kind_box, erosion.THERMAL)
    assert gen.erosion_params().iterations == 50 and window.iterations.value() == 50
    typed(window.iterations, "70")
    pick(window.kind_box, erosion.HYDRAULIC)
    assert gen.erosion_params().iterations == 70 and window.iterations.value() == 70
