"""Groups (X5, G36): Group, Ungroup, and a click on one member selects the
group in every view; list rows still select one member."""

import statistics
from dataclasses import replace
from time import perf_counter

import pytest
from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import QMouseEvent

from tededit.object_layers import Group, UserLayer
from editing_helpers import app, fake_3d, fake_provider, layered, make_window, object_map  # noqa: F401
from test_mirror_strokes import hub_for
from test_ui_shaping import shell  # noqa: F401
from test_viewport_objects import click, move, press, release, rig  # noqa: F401
import test_ui_objects_2d as two_d

GROUP_REASON = "This map's groups were written by a newer TED-Edit"


def test_group_and_ungroup_one_entry_each(app):
    doc = object_map()
    hub = hub_for(doc)
    hub.objects.select((11, 12, 13))
    assert hub.registry.run("objects.group")
    assert doc.history.labels == ("Group",)
    assert doc.sidecar.groups == (Group("Group 1", (11, 12, 13)),)
    assert doc.dirty and not doc.map_dirty
    hub.objects.select((12,))
    assert hub.registry.run("objects.ungroup")
    assert doc.history.labels == ("Group", "Ungroup") and doc.sidecar.groups == ()
    doc.undo()
    assert doc.sidecar.groups == (Group("Group 1", (11, 12, 13)),)
    doc.undo()
    assert doc.sidecar.groups == () and not doc.dirty


def test_group_names_take_the_smallest_free_number(app):
    doc = object_map()
    hub = hub_for(doc)
    layered(doc, groups=(Group("Group 2", (15, 16)),))
    hub.objects.select((11, 12))
    hub.registry.run("objects.group")
    assert doc.sidecar.groups[-1] == Group("Group 1", (11, 12))


def test_regrouping_moves_members(app):
    doc = object_map()
    hub = hub_for(doc)
    hub.objects.select((11, 12)); hub.registry.run("objects.group")
    hub.objects.select((12, 13, 14), mode="replace"); hub.registry.run("objects.group")
    assert doc.sidecar.groups == (Group("Group 1", (12, 13, 14)),)


def test_click_selects_the_group_rig(rig):
    doc, hub, surface, router = rig
    layered(doc, groups=(Group("G", (11, 12, 13)),))
    surface.hit = 12
    click(rig, 60, 60)
    assert hub.session.selection == (11, 13, 12) and hub.objects.primary() == 12
    click(rig, 60, 60, Qt.ControlModifier)
    assert hub.session.selection == ()


@pytest.fixture
def window_rig(make_window, app):
    window = make_window(); doc = object_map(); window.show_document(doc)
    hub = window.controllers; window.template_provider = fake_provider(doc)
    hub.session_controller.set("tool", "Select"); window.view.fit(); app.processEvents()
    return window, doc, hub, window.view


def test_click_selects_the_group_2d(window_rig):
    window, doc, hub, view = window_rig
    layered(doc, groups=(Group("G", (11, 12, 13)),))
    two_d.click(window_rig, 60, 60)
    assert hub.session.selection == (11, 13, 12)
    two_d.click(window_rig, 60, 60, Qt.ControlModifier)
    assert hub.session.selection == ()


def test_click_selects_the_group_3d(window_rig):
    window, doc, hub, view = window_rig
    layered(doc, groups=(Group("G", (11, 12, 13)),))
    window._terrain_objects_picked([12], False)
    assert hub.session.selection == (11, 13, 12)
    window._terrain_objects_picked([12], True)
    assert hub.session.selection == ()


def test_marquee_touching_one_member_selects_the_group(rig):
    doc, hub, surface, router = rig
    layered(doc, groups=(Group("G", (11, 12, 13)),))
    press(rig, 30, 50); move(rig, 50, 70); release(rig, 50, 70)
    assert set(hub.session.selection) == {11, 12, 13}


def test_list_click_selects_one_member(window_rig, app):
    window, doc, hub, view = window_rig
    layered(doc, groups=(Group("G", (11, 12, 13)),))
    dock = window.objects_dock
    dock.show(); app.processEvents()
    dock.table.selectRow(dock.shown_ids().index(12)); app.processEvents()
    assert hub.session.selection == (12,)


def test_list_click_selects_one_member_modern(make_window, app):
    from test_ui_interface_switch import switch
    window = make_window(); doc = object_map(); window.show_document(doc); app.processEvents()
    assert switch(window, app, "modern") == (True, "")
    layered(doc, groups=(Group("G", (11, 12, 13)),))
    outliner = window.shell.right_panel.outliner
    window.shell.right_panel.tabs.setCurrentWidget(outliner); app.processEvents()
    index = outliner.proxy.mapFromSource(outliner.rows[12].index())
    outliner.tree.selectionModel().select(index, outliner.tree.selectionModel().SelectionFlag.ClearAndSelect
                                          | outliner.tree.selectionModel().SelectionFlag.Rows)
    app.processEvents()
    assert window.controllers.session.selection == (12,)


def test_group_skips_locked_and_hidden_members(rig):
    doc, hub, surface, router = rig
    layered(doc, groups=(Group("G", (11, 12, 13)),),
            layers=(UserLayer("K", (12,), locked=True), UserLayer("H", (13,), hidden=True)))
    surface.hit = 11
    click(rig, 40, 60)
    assert hub.session.selection == (11,)


def test_group_needs_two_and_unreadable_disables(rig):
    doc, hub, surface, router = rig
    hub.objects.select((11,))
    state = hub.registry.state("objects.group")
    assert not state.enabled and state.reason == "Select at least 2 objects"
    assert hub.registry.state("objects.ungroup").reason == "The selection is not grouped"
    layered(doc, groups=(Group("G", (11, 12, 13)),))
    doc.sidecar = replace(doc.sidecar, extra=(("groups", '{"format": 2}'),))
    hub.objects.select((11, 12))
    for cid in ("objects.group", "objects.ungroup"):
        state = hub.registry.state(cid)
        assert not state.enabled and state.reason == GROUP_REASON
    hub.objects.select(())
    surface.hit = 12
    click(rig, 60, 60)
    assert hub.session.selection == (12,)


def test_group_expansion_cost(app):
    from types import SimpleNamespace
    from tededit.object_layers import expand_groups
    from tededit.sidecar import Sidecar
    groups = tuple(Group(f"G{n}", tuple(range(n * 5, n * 5 + 5))) for n in range(400))
    sidecar = Sidecar(groups=groups)
    expand_groups(sidecar, (3,), lambda oid: True)          # warm the index, as an open does
    times = []
    for n in range(100):
        start = perf_counter()
        expand_groups(sidecar, (n * 17 % 2000,), lambda oid: True)
        times.append(perf_counter() - start)
    assert statistics.median(times) <= 1e-3


@pytest.mark.parametrize("how", ["open", "edit"])
def test_the_group_index_is_built_with_the_document_not_the_first_pick(app, monkeypatch, how):
    """the index was built lazily inside the first pick. It
    is built when the document or its sidecar changes; a pick only reads it."""
    from tededit import object_layers
    from tededit.sidecar import Sidecar
    doc = object_map()
    groups = (Group("G", (11, 12)), *(Group(f"G{n}", (1000 + 2 * n, 1001 + 2 * n)) for n in range(300)))
    if how == "open":
        doc.sidecar = Sidecar(groups=groups)       # as an open reads it
        hub = hub_for(doc)
    else:
        hub = hub_for(doc)
        layered(doc, groups=groups)
    assert object_layers._GROUP_INDEX[0] is doc.sidecar.groups
    built = []
    real = object_layers._group_index
    monkeypatch.setattr(object_layers, "_group_index",
                        lambda g: built.append(object_layers._GROUP_INDEX[0] is not g) or real(g))
    hub.objects.pick([11])
    assert hub.session.selection == (12, 11) and not any(built)


def test_groups_reachable_in_both_shells(make_window, app, shell):
    from test_ui_interface_switch import switch
    from tededit.ui.object_menu import object_context_menu
    window = make_window(); doc = object_map(); window.show_document(doc); app.processEvents()
    if shell == "modern":
        assert switch(window, app, "modern") == (True, "")
    hub = window.controllers
    assert {"objects.group", "objects.ungroup"} <= window.shell.reachable()
    assert hub.registry.command("objects.group")[1].shortcut == ("Ctrl+Shift+G",)
    assert hub.registry.command("objects.ungroup")[1].shortcut == ("Ctrl+Shift+U",)
    assert hub.registry.conflicts() == []
    edit = next(a.menu() for a in window.menuBar().actions() if a.text() == "&Edit")
    if window.shell.name == "legacy":
        edit = window.shell.classic_menus.ted_edit_menus["edit"]
    texts = [a.text() for a in edit.actions()]
    assert "Group" in texts and "Ungroup" in texts
    menu = object_context_menu(window, window)
    labels = [a.text() for a in menu.actions() if not a.isSeparator()]
    assert "Group" in labels and "Ungroup" in labels
    menu.deleteLater()
