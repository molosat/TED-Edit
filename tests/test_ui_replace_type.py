"""Phase 8 M3 verification criteria: Replace type in the controller, the dialog and the
menus (X3, G30)."""
import os
from collections.abc import Callable

os.environ["QT_QPA_PLATFORM"] = "offscreen"

import pytest

pytest.importorskip("PySide6")
from PySide6.QtWidgets import QApplication, QDialog

from tededit import kernel, object_fields, object_ops
from tededit.cinematic import CinematicDocument, codec
from tededit.templates import TemplateChoice
from tededit.ui.main_window import MainWindow
from editing_helpers import app, make_window, object_map, retype_provider, fake_3d  # noqa: F401
from test_mirror_strokes import hub_for
from test_ui_shaping import shell  # noqa: F401

crc = kernel.import_kernel_module("crc").eaw_crc32
PROP_C = TemplateChoice("PROP_C", "index")
PROP_BARE = TemplateChoice("PROP_BARE", "index")


def retype_hub(doc=None, selection=()):
    doc = object_map() if doc is None else doc
    hub = hub_for(doc)
    hub.session_controller.set("tool", "Select")
    hub.objects.provider = retype_provider(doc)
    hub.objects.select(selection)
    messages = []
    hub.objects.status.connect(lambda level, text: messages.append((level, text)))
    return doc, hub, messages


def test_controller_replace_reports_and_reselects(app):
    doc, hub, messages = retype_hub(selection=(11, 14))
    result = hub.objects.replace_type(from_crc=crc("PROP_A"), to=PROP_C, scope="Whole map")
    assert list(result.mapping) == [11, 12, 13]
    assert hub.session.selection == tuple(result.mapping.values())
    level, text = messages[-1]
    assert level == "info" and text.startswith("Replaced 3 objects with PROP_C")
    assert doc.history.labels == ("Replace type",)


def test_selection_scope_without_from_takes_every_type(app):
    doc, hub, _ = retype_hub(selection=(11, 14))
    result = hub.objects.replace_type(from_crc=None, to=PROP_C, scope="Selection")
    assert list(result.mapping) == [11, 14]


def test_scope_selection_and_last_lasso(app):
    doc, hub, _ = retype_hub(selection=(11, 12))
    assert hub.objects.replace_candidates(crc("PROP_A"), "Selection") == ((11, 12), 0)
    assert hub.objects.replace_candidates(crc("PROP_A"), "Inside the last lasso") == ((), 0)
    from tededit.ui.replace_type_dialog import ReplaceTypeDialog
    dialog = ReplaceTypeDialog(hub.objects)
    button = dialog.scope_buttons["Inside the last lasso"]
    assert not button.isEnabled()
    assert button.toolTip() == "Draw a lasso with the Select tool's Lasso shape first"
    hub.objects.set_lasso_polygon(((30, 50), (70, 50), (70, 70), (30, 70)))
    assert hub.objects.replace_candidates(crc("PROP_A"), "Inside the last lasso") == ((11, 12), 0)
    result = hub.objects.replace_type(from_crc=crc("PROP_A"), to=PROP_C, scope="Inside the last lasso")
    assert list(result.mapping) == [11, 12]
    other, hub2, _ = retype_hub(selection=(11, 12))
    result = hub2.objects.replace_type(from_crc=crc("PROP_A"), to=PROP_C, scope="Selection")
    assert list(result.mapping) == [11, 12]


def test_cinematic_links_are_warned_not_rewritten(app):
    doc, hub, messages = retype_hub(selection=(11,))
    cine = CinematicDocument(codec().new_tec(camera=[codec().PositionKey(frame=0, index=11)]))
    hub.session.set_document("cinematic", cine)
    hub.objects.replace_type(from_crc=crc("PROP_A"), to=PROP_C, scope="Selection")
    level, text = messages[-1]
    assert level == "warning"
    assert "1 cinematic keys still link to the replaced ids (the .tec file is not changed)" in text
    assert cine.key(0, 0).index == 11 and not cine.dirty


def test_dropped_fields_are_named_in_the_status(app, monkeypatch):
    doc, hub, messages = retype_hub(selection=(11, 12, 13))
    doc.set_object_fields((11, 12, 13), "health", 50)
    gate = object_fields.field_gate

    def refusing(field, document, ids, **kw):
        if field.key == "health" and not set(ids) & {11, 12, 13, 14, 15, 16}:
            return False, "no health"
        return gate(field, document, ids, **kw)

    monkeypatch.setattr(object_fields, "field_gate", refusing)
    hub.objects.replace_type(from_crc=crc("PROP_A"), to=PROP_C, scope="Selection")
    level, text = messages[-1]
    assert level == "warning" and "not carried: Initial Health (3)" in text


def test_locked_objects_are_not_replaced(app, monkeypatch):
    monkeypatch.setattr(object_ops, "locked_ids", lambda document: frozenset({12}))
    doc, hub, messages = retype_hub()
    result = hub.objects.replace_type(from_crc=crc("PROP_A"), to=PROP_C, scope="Whole map")
    assert list(result.mapping) == [11, 13]
    assert 12 in {o.objectid for o in doc.objects}
    assert messages[-1][1].endswith("Replaced 2 objects with PROP_C; 1 locked object skipped")


def test_refusal_reports_and_keeps_the_selection(app):
    doc, hub, messages = retype_hub(selection=(11, 12))
    assert hub.objects.replace_type(from_crc=crc("PROP_A"), to=PROP_BARE, scope="Selection") is None
    level, text = messages[-1]
    assert level == "error" and "owner" in text
    assert hub.session.selection == (11, 12)
    assert doc.history.labels == () and not doc.dirty


def test_dialog_counts_and_enables(app):
    from tededit.ui.replace_type_dialog import ReplaceTypeDialog
    doc, hub, _ = retype_hub(selection=(14, 11))
    dialog = ReplaceTypeDialog(hub.objects)
    assert dialog.from_box.currentText() == "PROP_A"
    dialog.scope_buttons["Whole map"].click()
    dialog.to_box.setCurrentIndex(dialog.to_box.findText("PROP_C"))
    assert dialog.count.text() == "3 objects will be replaced"
    assert dialog.ok.isEnabled() and dialog.ok.text() == "Replace"
    dialog.to_box.setCurrentIndex(dialog.to_box.findText("PROP_A"))
    assert not dialog.ok.isEnabled()
    dialog.to_box.setEditText("")
    assert not dialog.ok.isEnabled()
    completer = dialog.to_box.completer()
    completer.setCompletionPrefix("C")
    model = completer.completionModel()
    assert "PROP_C" in {model.index(row, 0).data() for row in range(model.rowCount())}


def test_no_host_dialog_warns(app):
    doc, hub, messages = retype_hub(selection=(11,))
    assert hub.objects.replace_type() is None
    assert messages[-1] == ("warning", "Choose the types in the Replace type dialog")


def replace_window(make_window, app):
    window = make_window()
    document = object_map()
    window.show_document(document)
    window.template_provider = retype_provider(document)
    window.controllers.objects.provider = window.template_provider
    window.controllers.session_controller.set("tool", "Select")
    app.processEvents()
    return window, document


def test_replace_reachable_in_both_shells(
    make_window: Callable[[], MainWindow], app: QApplication, shell: str,
) -> None:
    from test_ui_interface_switch import switch
    window, _doc = replace_window(make_window, app)
    if shell == "modern":
        assert switch(window, app, "modern") == (True, "")
    assert "objects.replace_type" in window.shell.reachable()
    edit = next(a.menu() for a in window.menuBar().actions() if a.text() == "&Edit")
    if window.shell.name == "legacy":
        edit = window.shell.classic_menus.ted_edit_menus["edit"]
    actions = edit.actions()
    rotate = next(i for i, a in enumerate(actions) if a.data() == "objects.rotate")
    if shell == "legacy":
        replace_index: int = actions.index(window.command_actions["objects.replace_type"])
        assert [action.data() for action in actions[rotate:replace_index + 1]] == [
            "objects.rotate", "objects.rotate_left", "objects.rotate_right", "objects.replace_type"]
        assert actions[replace_index + 1].data() == "favourites.pin"
    else:
        assert actions[rotate + 1].isSeparator()
        replace_index = rotate + 2
        assert actions[replace_index].data() == "objects.replace_type"
    assert actions[replace_index].text() == "Replace type..."
    assert window.controllers.registry.state("objects.replace_type").enabled


def test_dialog_accept_runs_the_replace(make_window, app, monkeypatch):
    from tededit.ui import replace_type_dialog
    window, doc = replace_window(make_window, app)
    monkeypatch.setattr(replace_type_dialog.ReplaceTypeDialog, "exec",
                        lambda self: QDialog.DialogCode.Accepted)
    monkeypatch.setattr(replace_type_dialog.ReplaceTypeDialog, "values",
                        lambda self: (crc("PROP_A"), PROP_C, "Whole map"))
    assert window.controllers.registry.run("objects.replace_type") is not None
    assert doc.history.labels == ("Replace type",)
