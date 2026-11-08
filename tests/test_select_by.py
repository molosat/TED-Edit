"""Phase 8 M3 verification criteria: Select by owner, category, type and inside an AI
zone (X3, G34), from the Edit menu and the object lists' menu."""
import os

os.environ["QT_QPA_PLATFORM"] = "offscreen"

import pytest
from types import SimpleNamespace

pytest.importorskip("PySide6")
from PySide6.QtCore import QPoint, Qt
from PySide6.QtWidgets import QMenu

from tededit import object_ops
from tededit.features import ZoneInfo
from editing_helpers import app, make_window, object_map, fake_3d  # noqa: F401
from test_mirror_strokes import hub_for
from test_ui_shaping import shell  # noqa: F401

COMMANDS = ("objects.select_by_owner", "objects.select_by_category", "objects.select_by_type",
            "objects.select_in_zone")


class Catalogue:
    """Just enough of an XML catalogue for the chips: PROP_A is a prop and
    PROP_B a unit."""
    def __init__(self):
        self.names = ("PROP_A", "PROP_B")
        self.definitions = {"PROP_A": SimpleNamespace(tag="Props"), "PROP_B": SimpleNamespace(tag="Unit")}


def selected_hub(doc=None, selection=(11,)):
    doc = object_map() if doc is None else doc
    hub = hub_for(doc)
    hub.objects.select(selection)
    messages = []
    hub.objects.status.connect(lambda level, text: messages.append((level, text)))
    return doc, hub, messages


def with_chips(hub, monkeypatch):
    from tededit.templates import TemplateProvider
    provider = TemplateProvider(hub.session.map_document, {})
    provider.xml = Catalogue()
    chips = {"PROP_A": "Props", "PROP_B": "Units"}
    monkeypatch.setattr(provider, "chip", lambda choice: chips.get(choice.name, "Other"))
    monkeypatch.setattr(provider, "type_name", lambda obj: {
        o.type_crc: name for o, name in zip(hub.session.map_document.objects,
                                            ("PROP_A",) * 3 + ("PROP_B",) * 3)}.get(obj.type_crc))
    hub.objects.provider = provider


def test_select_by_owner_type_and_category(app, monkeypatch):
    doc, hub, messages = selected_hub()
    assert hub.objects.select_by("owner", add=False) == 3
    assert hub.session.selection == (13, 15, 11)
    assert messages[-1] == ("info", "Selected 3 objects by owner")
    hub.objects.select((11,))
    hub.objects.select_by("type", add=False)
    assert hub.session.selection == (12, 13, 11)
    state = hub.registry.state("objects.select_by_category")
    assert not state.enabled and state.reason == "Select by category needs the game XML"
    with_chips(hub, monkeypatch)
    hub.objects.select((11,))
    assert hub.registry.state("objects.select_by_category").enabled
    hub.objects.select_by("category", add=False)
    assert hub.session.selection == (12, 13, 11)


def test_select_by_adds_with_shift(app, monkeypatch):
    doc, hub, _ = selected_hub(selection=(16, 11))
    hub.objects.select_by("owner", add=True)
    assert hub.session.selection == (16, 11, 13, 15)
    hub.objects.select((16, 11))
    monkeypatch.setattr(type(hub.objects), "_shift_held", staticmethod(lambda: True))
    hub.registry.run("objects.select_by_owner")
    assert hub.session.selection == (16, 11, 13, 15)


def test_select_in_zone(app):
    doc = object_map()
    # 11 at (40, 60) is cell (2, 3); 12 at (60, 60) is (3, 3); 13 is (4, 3).
    doc.zones = (ZoneInfo(0, "Z0", (0., 0., 0.), (), (), ((2, 3, 1), (3, 3, 1)), 0),)
    doc, hub, messages = selected_hub(doc, (11,))
    hub.objects.select_by("zone", add=False)
    assert hub.session.selection == (12, 11)
    hub.objects.select((13,))
    assert hub.objects.select_by("zone", add=False) == 0
    assert messages[-1] == ("warning", "OBJECTID 13 is in no AI zone")
    assert hub.session.selection == (13,)
    space, hub2, _ = selected_hub(object_map("space"), (11,))
    assert not hub2.registry.state("objects.select_in_zone").enabled


def test_unknowns_never_match(app):
    from dataclasses import replace
    doc = object_map()
    doc.objects = tuple(replace(o, owner=None) if o.objectid in (11, 13) else o for o in doc.objects)
    doc, hub, messages = selected_hub(doc, (11,))
    assert hub.objects.select_by("owner", add=False) == 0
    assert messages[-1] == ("warning", "OBJECTID 11 has no owner")
    hub.objects.select((15,))
    hub.objects.select_by("owner", add=False)
    assert hub.session.selection == (15,)


def test_select_by_skips_locked_and_hidden(app, monkeypatch):
    monkeypatch.setattr(object_ops, "locked_ids", lambda document: frozenset({13}))
    doc, hub, messages = selected_hub()
    hub.view.set("faction_filter", frozenset({0}))
    hub.objects.select((11,))
    hub.objects.select_by("type", add=False)
    assert hub.session.selection == (11,)
    assert messages[-1][1].endswith("1 locked object skipped")


def test_select_by_reachable_and_in_context_menus(make_window, app, shell, monkeypatch):
    from test_ui_interface_switch import switch
    from tededit.ui.object_menu import object_context_menu
    window = make_window()
    doc = object_map()
    window.show_document(doc)
    app.processEvents()
    if shell == "modern":
        assert switch(window, app, "modern") == (True, "")
    assert {*COMMANDS, "objects.select_shape"} <= window.shell.reachable()
    edit = next(a.menu() for a in window.menuBar().actions() if a.text() == "&Edit")
    if window.shell.name == "legacy":
        edit = window.shell.classic_menus.ted_edit_menus["edit"]
    select_by = next(a.menu() for a in edit.actions() if a.menu() is not None and a.text() == "Select by")
    assert [a.data() for a in select_by.actions()] == list(COMMANDS)
    menu = object_context_menu(window, window)
    labels = [a.text() for a in menu.actions() if not a.isSeparator()]
    assert labels == ["Select by owner", "Select by category", "Select by type", "Select inside AI zone",
                      "Replace type...", "Drop to terrain", "Raise by", "Group", "Ungroup",
                      "Save selection as prefab...", "Assign selection to layer"]
    menu.deleteLater()
    shown = []
    from tededit.ui import object_menu
    monkeypatch.setattr(object_menu, "exec_menu", lambda menu, pos: shown.append(menu))
    window.controllers.objects.select((11,))
    if shell == "legacy":
        dock = window.objects_dock
        dock.show()
        app.processEvents()
        table = dock.table
        row = dock.shown_ids().index(14)
        rect = table.visualItemRect(table.item(row, 0))
        assert table.contextMenuPolicy() == Qt.ContextMenuPolicy.CustomContextMenu
        table.customContextMenuRequested.emit(rect.center())
    else:
        panel = window.shell.right_panel
        panel.tabs.setCurrentWidget(panel.outliner)
        app.processEvents()
        tree = panel.outliner.tree
        item = panel.outliner.rows[14]
        index = panel.outliner.proxy.mapFromSource(item.index())
        tree.scrollTo(index)
        assert tree.contextMenuPolicy() == Qt.ContextMenuPolicy.CustomContextMenu
        tree.customContextMenuRequested.emit(tree.visualRect(index).center())
    assert shown
    assert window.controllers.objects.primary() == 14


def test_rmb_in_the_views_still_pans(make_window, app):
    window = make_window()
    window.show_document(object_map())
    app.processEvents()
    assert window.view.viewport().contextMenuPolicy() == Qt.ContextMenuPolicy.DefaultContextMenu


def test_select_by_category_never_matches_unknown_types(app, monkeypatch):
    """A type the game XML does not define has no category: it is never
    matched, and a reference of such a type refuses (review: the chip helper
    calls every unknown type Props)."""
    from tededit.templates import TemplateProvider
    doc, hub, messages = selected_hub()
    provider = TemplateProvider(hub.session.map_document, {})
    catalogue = Catalogue()
    catalogue.definitions = {"PROP_A": SimpleNamespace(tag="Props")}     # PROP_B is unknown to the XML
    provider.xml = catalogue
    monkeypatch.setattr(provider, "chip", lambda choice: "Props")
    monkeypatch.setattr(provider, "type_name", lambda obj: {
        o.type_crc: name for o, name in zip(doc.objects, ("PROP_A",) * 3 + ("PROP_B",) * 3)}.get(obj.type_crc))
    hub.objects.provider = provider
    hub.objects.select((11,))
    hub.objects.select_by("category", add=False)
    assert hub.session.selection == (12, 13, 11)
    hub.objects.select((14,))
    assert hub.objects.select_by("category", add=False) == 0
    assert messages[-1] == ("warning", "OBJECTID 14: its type is not in the game XML")
    assert hub.session.selection == (14,)
