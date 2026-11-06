"""Phase 8 M3 verification criteria: the Properties ± mode (X3, G33, P8-D10 c): typed
numbers add to each selected object's own value; land z is editable in the
± mode only."""
import os
from collections.abc import Callable

os.environ["QT_QPA_PLATFORM"] = "offscreen"

import pytest

pytest.importorskip("PySide6")
from PySide6.QtWidgets import QApplication, QCheckBox, QDoubleSpinBox

from tededit import object_fields, object_ops
from tededit.object_fields import ground_height
from tededit.document import MapDocument
from tededit.templates import TemplateChoice, TemplateProvider
from tededit.ui.main_window import MainWindow
from tededit.ui.docks import RELATIVE_PREFIX
from editing_helpers import app, make_window, object_map, retype_provider, seated_map, fake_3d  # noqa: F401
from test_ui_shaping import shell  # noqa: F401

HS = 25 / 512
HEALTH = object_fields.field_for("health")


def show(
    make_window: Callable[[], MainWindow], app: QApplication, shell: str,
    doc: MapDocument, selection: tuple[int, ...], provider: TemplateProvider | None = None,
) -> MainWindow:
    from test_ui_interface_switch import switch
    window = make_window()
    window.show_document(doc)
    if provider is not None:
        window.template_provider = provider
        window.controllers.objects.provider = provider
    if shell == "modern":
        assert switch(window, app, "modern") == (True, "")
        window.shell.activate_entry("Objects")
    window.controllers.objects.select(selection)
    if shell == "legacy":
        window.properties_dock.show()
    sync(window, app)
    return window


def sync(window, app):
    window.flush_chrome()
    app.processEvents()


def form(window):
    if window.shell.name == "modern":
        return window.shell.right_panel.selection.editor
    return window.properties_dock


def relative(window, app, on):
    box = form(window).relative
    box.setChecked(on)
    assert window.controllers.objects.get("relative_edit") is on
    sync(window, app)


def type_text(widget, text, *, prefix=True):
    text = (RELATIVE_PREFIX if prefix else "") + str(text)
    widget.lineEdit().setText(text)
    widget.lineEdit().textEdited.emit(text)


def finish(widget):
    widget.editingFinished.emit()


def statuses(window):
    messages = []
    window.controllers.objects.status.connect(lambda level, text: messages.append((level, text)))
    return messages


def health(doc, oid):
    return object_fields.display_value(doc.object(oid), HEALTH, doc)


def test_relative_heading_and_health_add_to_each(make_window, app, shell):
    doc = object_map()
    window = show(make_window, app, shell, doc, (11, 12, 13))
    relative(window, app, True)
    editors = form(window).editors
    assert editors["angle_z"].prefix() == RELATIVE_PREFIX and editors["angle_z"].value() == 0
    headings = {oid: doc.object(oid).rotation[2] for oid in (11, 12, 13)}
    type_text(editors["angle_z"], 10)
    finish(editors["angle_z"])
    for oid in (11, 12, 13):
        assert doc.object(oid).rotation[2] == pytest.approx(headings[oid] + 10)
    assert doc.history.labels == ("Offset Z Angle",)
    sync(window, app)
    type_text(editors["health"], -20)
    finish(editors["health"])
    assert [health(doc, oid) for oid in (11, 12, 13)] == pytest.approx([80, 80, 80])
    assert doc.history.labels == ("Offset Z Angle", "Offset Initial Health")


def test_land_z_is_read_only_outside_relative_mode(make_window, app, shell, seated_map):
    doc = seated_map
    window = show(make_window, app, shell, doc, (12,))
    z = form(window).z
    assert z.isReadOnly() and z.buttonSymbols() == QDoubleSpinBox.ButtonSymbols.NoButtons
    assert z.toolTip() == "Land object z follows terrain"
    relative(window, app, True)
    assert not z.isReadOnly() and z.isEnabled() and z.value() == 0
    type_text(z, 15)
    finish(z)
    assert doc.object(12).position[2] == pytest.approx(90)
    assert doc.history.labels == ("Offset z",)
    rows, cols = slice(14, 19), slice(14, 19)
    raise_units = int(round(20 / HS))
    offsets = {o.objectid: o.position[2] - ground_height(doc, *o.position[:2]) for o in doc.objects}
    doc.apply_shape(rows, cols, doc.heights[rows, cols] + raise_units, label="Plateau", offsets=offsets)
    assert doc.object(12).position[2] == pytest.approx(90 + raise_units * HS, abs=1e-3)
    relative(window, app, False)
    assert z.isReadOnly()


def test_relative_xy_moves_each_by_the_delta(make_window, app, shell):
    doc = object_map()
    window = show(make_window, app, shell, doc, (11, 12, 13))
    before = {oid: tuple(doc.object(oid).position) for oid in (11, 12, 13)}
    relative(window, app, True)
    x = form(window).x
    type_text(x, 20)
    finish(x)
    for oid in (11, 12, 13):
        position = doc.object(oid).position
        assert position[0] == pytest.approx(before[oid][0] + 20)
        assert position[1:] == pytest.approx(before[oid][1:])
    assert doc.history.labels == ("Offset position",)


@pytest.mark.parametrize("start", [False, True])
def test_toggle_with_a_pending_draft_commits_nothing(make_window, app, shell, start):
    doc = object_map()
    window = show(make_window, app, shell, doc, (11, 12))
    relative(window, app, start)
    editor = form(window).editors["health"]
    type_text(editor, 50 if not start else 10, prefix=start)
    assert "health" in form(window)._drafts
    relative(window, app, not start)
    finish(editor)
    for edit in form(window).prepare_pending():
        edit.commit()
    assert doc.history.labels == () and not doc.dirty
    assert [health(doc, oid) for oid in (11, 12)] == pytest.approx([100, 100])


def test_mixed_and_missing_values(make_window, app, shell):
    doc = object_map()
    provider = retype_provider(doc)
    bare = doc.place_objects(provider, TemplateChoice("PROP_BARE", "index"), [(200., 200.)])[0]
    doc.set_object_fields((11,), "health", 50)
    entries = len(doc.history.labels)
    window = show(make_window, app, shell, doc, (bare, 11), provider)
    messages = statuses(window)
    relative(window, app, True)
    editor = form(window).editors["health"]
    assert editor.isEnabled()
    type_text(editor, 10)
    finish(editor)
    assert health(doc, 11) == pytest.approx(60)
    assert health(doc, bare) is None
    assert doc.history.labels[entries:] == ("Offset Initial Health",)
    assert messages[-1][1].endswith("1 without a value skipped")


def test_zero_delta_is_a_no_op(make_window, app, shell):
    doc = object_map()
    window = show(make_window, app, shell, doc, (11, 12))
    relative(window, app, True)
    editor = form(window).editors["angle_z"]
    type_text(editor, 0)
    finish(editor)
    assert doc.history.labels == () and not doc.dirty
    assert window.controllers.objects.offset_field("angle_z", 0.0) is False


def test_relative_edit_skips_locked_objects(make_window, app, shell, monkeypatch):
    monkeypatch.setattr(object_ops, "locked_ids", lambda document: frozenset({12}))
    doc = object_map()
    window = show(make_window, app, shell, doc, (11, 12, 13))
    headings = {oid: doc.object(oid).rotation[2] for oid in (11, 12, 13)}
    relative(window, app, True)
    editor = form(window).editors["angle_z"]
    type_text(editor, 10)
    finish(editor)
    assert doc.object(12).rotation[2] == headings[12]
    assert doc.object(11).rotation[2] == pytest.approx(headings[11] + 10)


def test_relative_toggle_reachable_in_both_shells(make_window, app, shell):
    doc = object_map()
    window = show(make_window, app, shell, doc, (11,))
    assert "objects.relative_edit" in window.shell.reachable()
    if shell == "legacy":
        surfaces = [window.properties_dock]
    else:
        right = window.shell.right_panel
        window.controllers.session_controller.set("tool", "Select")
        right.show_controller("objects", force=True)
        page, controls = right.pages["objects"]
        assert "objects.relative_edit" not in controls
        surfaces = [page, right.selection.editor]
    for surface in surfaces:
        assert len(surface.findChildren(QCheckBox, "objects.relative_edit")) == 1


def test_absolute_edits_unchanged(make_window, app, shell):
    doc = object_map()
    window = show(make_window, app, shell, doc, (11, 12, 13))
    editor = form(window).editors["health"]
    assert editor.prefix() == ""
    type_text(editor, 30, prefix=False)
    finish(editor)
    assert [health(doc, oid) for oid in (11, 12, 13)] == pytest.approx([30, 30, 30])
    assert doc.history.labels == ("Edit Initial Health",)


def test_relative_toggle_hidden_without_a_selection(make_window, app, shell):
    """The ± box takes no room while nothing is selected (there is nothing
    to offset), so the empty Properties surfaces keep their layout; it shows
    with the first selected object."""
    doc = object_map()
    window = show(make_window, app, shell, doc, (11,))
    if shell == "legacy":
        surfaces = [window.properties_dock]
    else:
        right = window.shell.right_panel
        right.show_controller("objects", force=True)
        surfaces = [right.pages["objects"][0], right.selection.editor]
    boxes = [s.findChildren(QCheckBox, "objects.relative_edit")[0] for s in surfaces]
    assert all(not box.isHidden() for box in boxes)
    window.controllers.objects.select(())
    app.processEvents()
    assert all(box.isHidden() for box in boxes)
    window.controllers.objects.select((12,))
    app.processEvents()
    assert all(not box.isHidden() for box in boxes)


@pytest.mark.parametrize("start", [False, True])
def test_clicking_the_toggle_discards_the_typed_draft(make_window, app, shell, start):
    """A real click on the ± box moves the focus off the field (its
    editingFinished) before the box toggles: the draft typed in the old mode
    must be dropped, not committed (review)."""
    from PySide6.QtCore import QPoint, Qt
    from PySide6.QtTest import QTest
    doc = object_map()
    window = show(make_window, app, shell, doc, (11, 12, 13))
    if start:
        relative(window, app, True)
    window.show()
    window.activateWindow()
    sync(window, app)
    editor = form(window).editors["health"]
    editor.setFocus()
    sync(window, app)
    assert editor.hasFocus() or editor.lineEdit().hasFocus()
    before = [health(doc, oid) for oid in (11, 12, 13)]
    labels = doc.history.labels
    type_text(editor, 7 if start else 33, prefix=start)
    box = form(window).relative
    QTest.mouseClick(box, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, QPoint(8, box.height() // 2))
    sync(window, app)
    assert window.controllers.objects.get("relative_edit") is (not start)
    assert doc.history.labels == labels
    assert [health(doc, oid) for oid in (11, 12, 13)] == pytest.approx(before)
    # Focus leaving the box afterwards commits nothing either.
    other = form(window).editors["enable_level"]
    QTest.mouseClick(other, Qt.MouseButton.LeftButton)
    sync(window, app)
    assert doc.history.labels == labels


def test_tabbing_through_the_toggle_still_commits(make_window, app, shell):
    """Focus that only passes the ± box (no toggle) commits the draft in its
    mode once it leaves the box."""
    doc = object_map()
    window = show(make_window, app, shell, doc, (11, 12, 13))
    window.show()
    window.activateWindow()
    sync(window, app)
    editor = form(window).editors["health"]
    editor.setFocus()
    sync(window, app)
    type_text(editor, 40, prefix=False)
    box = form(window).relative
    box.setFocus()
    sync(window, app)
    assert doc.history.labels == ()
    form(window).editors["enable_level"].setFocus()
    sync(window, app)
    assert doc.history.labels == ("Edit Initial Health",)
    assert [health(doc, oid) for oid in (11, 12, 13)] == pytest.approx([40, 40, 40])


@pytest.mark.parametrize("start", [False, True])
@pytest.mark.parametrize("step", ["edit.undo", "edit.redo"])
def test_history_step_drops_a_draft_deferred_on_the_toggle(make_window, app, shell, start, step):
    """A draft whose commit waits for the focus to leave the ± box is dropped
    when Undo or Redo changes the document first: it is never applied to the
    new state, and the redo (or undo) chain survives."""
    doc = object_map()
    ids = (11, 12, 13)
    doc.set_object_fields(ids, "health", 80)
    if step == "edit.redo":
        assert doc.undo()
    window = show(make_window, app, shell, doc, ids)
    if start:
        relative(window, app, True)
    window.show()
    window.activateWindow()
    sync(window, app)
    editor = form(window).editors["health"]
    editor.setFocus()
    sync(window, app)
    type_text(editor, 7 if start else 33, prefix=start)
    form(window).relative.setFocus()          # editingFinished: deferred on the box
    sync(window, app)
    assert window.controllers.registry.run(step)
    sync(window, app)
    after = [health(doc, oid) for oid in ids]
    can_undo, can_redo = doc.can_undo, doc.can_redo
    assert can_redo is (step == "edit.undo")
    form(window).editors["enable_level"].setFocus()
    sync(window, app)
    assert window.controllers.objects.get("relative_edit") is start
    assert [health(doc, oid) for oid in ids] == pytest.approx(after)
    assert (doc.can_undo, doc.can_redo) == (can_undo, can_redo)


@pytest.mark.parametrize("start", [False, True])
def test_opening_a_map_drops_a_draft_deferred_on_the_toggle(make_window, app, shell, start):
    """Revert and open replace the document under the dock: a deferred draft
    is dropped, never written to the map that replaced it."""
    doc = object_map()
    ids = (11, 12, 13)
    window = show(make_window, app, shell, doc, ids)
    if start:
        relative(window, app, True)
    window.show()
    window.activateWindow()
    sync(window, app)
    editor = form(window).editors["health"]
    editor.setFocus()
    sync(window, app)
    type_text(editor, 7 if start else 33, prefix=start)
    form(window).relative.setFocus()
    sync(window, app)
    opened = object_map()
    window.show_document(opened)
    window.controllers.objects.select(ids)
    sync(window, app)
    before = [health(opened, oid) for oid in ids]
    form(window).editors["enable_level"].setFocus()
    sync(window, app)
    # The open path may resolve pending edits on the outgoing map first (the
    # binder's commit before a document change); the incoming one never gets it.
    assert opened.history.labels == ()
    assert [health(opened, oid) for oid in ids] == pytest.approx(before)
