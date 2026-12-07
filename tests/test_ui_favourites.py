"""Type favourites in both shells (Phase 8 X8, M8 Decision 9): pinned from
the Edit menu or a Modern card's menu, shown as Modern's Favourites chip and
Legacy's favouritesList, kept across games and profiles, read at idle, and
never touching the recents."""

import json
import os

os.environ["QT_QPA_PLATFORM"] = "offscreen"

import pytest

pytest.importorskip("PySide6")
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QListWidget

from tededit import favourites
from tededit.controllers import favourites as favourites_controller
from editing_helpers import app, fake_3d, make_window, object_map, fake_provider  # noqa: F401
from test_ui_interface_switch import switch


def on_disk():
    path = favourites.path_of()
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def stored(**lists):
    favourites.path_of().parent.mkdir(parents=True, exist_ok=True)
    favourites.path_of().write_text(json.dumps({"format": 1, **lists}), encoding="utf-8")


def open_objects(make_window, app, shell):
    window = make_window()
    document = object_map()
    window.show_document(document)
    window.template_provider = fake_provider(document)
    window.type_names = window.template_provider.names
    window.controllers.objects.provider = window.template_provider
    if shell == "modern":
        assert switch(window, app, "modern")[0]
        window.shell.activate_entry("Objects")
    else:
        window.placement_dock.show()
    app.processEvents()
    window.found = []
    for controller in window.controllers.all():
        controller.status.connect(lambda level, text: window.found.append((level, text)))
    return window


@pytest.fixture(params=["legacy", "modern"])
def shell(request):
    return request.param


@pytest.fixture
def window(make_window, app, shell):
    return open_objects(make_window, app, shell)


def choice(window, name):
    provider = window.controllers.objects.provider
    return next(c for c in provider.choices() if c.name == name)


def pin_menu_action(browser, name, text):
    card = browser.model.cards[browser.model.rows[(name, "land")]]
    menu = browser.card_menu(card)
    try:
        return next(a for a in menu.actions() if a.text() == text)
    finally:
        menu.deleteLater()


def favourites_list(window):
    return window.placement_dock.findChild(QListWidget, "favouritesList")


def test_pin_from_the_card_menu_shows_the_chip(make_window, app):
    window = open_objects(make_window, app, "modern")
    browser = window.shell.browser
    browser.sync_catalogue()
    chip = browser.chips["Favourites"]
    assert chip.isHidden() and not chip.isEnabled()      # hidden chips are never reachable
    pin_menu_action(browser, "PROP_A", "Pin to Favourites").trigger()
    app.processEvents()
    assert on_disk()["land"] == ["PROP_A"]
    assert not chip.isHidden() and chip.isEnabled()
    QTest.mouseClick(chip, Qt.LeftButton)
    assert browser.proxy.chip == "Favourites" and chip.isChecked()
    assert [browser.proxy.index(r, 0).data(Qt.UserRole).name for r in range(browser.proxy.rowCount())] == ["PROP_A"]
    assert [a.text() for a in browser.card_menu(browser.model.cards[browser.model.rows[("PROP_A", "land")]]).actions()
            if "Favourites" in a.text()] == ["Unpin from Favourites"]
    pin_menu_action(browser, "PROP_A", "Unpin from Favourites").trigger()
    app.processEvents()
    assert on_disk()["land"] == []
    assert chip.isHidden() and not chip.isEnabled() and browser.proxy.chip == "Uncategorised" and browser.chips["Uncategorised"].isChecked()


def test_legacy_list_and_edit_menu(make_window, app):
    window = open_objects(make_window, app, "legacy")
    hub = window.controllers
    assert favourites_list(window) is None
    assert hub.objects.set("placement_type", None)
    app.processEvents()
    action = window.command_actions["favourites.pin"]
    assert not action.isEnabled() and action.toolTip() == favourites_controller.NO_TYPE
    assert hub.objects.set("placement_type", choice(window, "INDEX_ONLY"))
    app.processEvents()
    assert action.isEnabled()
    action.trigger()
    app.processEvents()
    rows = favourites_list(window)
    assert rows is not None and rows.isVisible() and rows.count() == 1 and rows.item(0).text() == "INDEX_ONLY"
    assert not action.isEnabled() and action.toolTip() == favourites_controller.ALREADY
    assert window.command_actions["favourites.unpin"].isEnabled()
    assert hub.objects.set("placement_type", choice(window, "PROP_A"))
    rect = rows.visualItemRect(rows.item(0))
    QTest.mouseClick(rows.viewport(), Qt.LeftButton, Qt.NoModifier, rect.center())
    assert hub.objects.get("placement_type").name == "INDEX_ONLY"
    window.command_actions["favourites.unpin"].trigger()
    app.processEvents()
    assert on_disk()["land"] == [] and rows.count() == 0 and not rows.isVisible()


def test_missing_types_are_kept_disabled(window, app, shell):
    hub = window.controllers
    stored(land=["NO_SUCH_TYPE", "PROP_A"])
    hub.favourites.load_library()
    app.processEvents()
    rows = hub.favourites.choices()
    assert [(c.label, c.enabled, c.reason) for c in rows] == [
        ("NO_SUCH_TYPE", False, "Not in this game or map"), ("PROP_A", True, "")]

    def shown():
        if shell == "legacy":
            widget = favourites_list(window)
            return [(widget.item(i).text(), bool(widget.item(i).flags() & Qt.ItemIsEnabled), widget.item(i).toolTip())
                    for i in range(widget.count())]
        browser = window.shell.browser
        browser.sync_catalogue()
        browser.set_chip("Favourites")
        return [browser.proxy.index(r, 0).data(Qt.UserRole).name for r in range(browser.proxy.rowCount())]
    expected = ([("NO_SUCH_TYPE", False, "Not in this game or map"), ("PROP_A", True, "")]
                if shell == "legacy" else ["PROP_A"])
    assert shown() == expected
    from tededit import profiles
    profiles.save(profiles.Profiles((profiles.Profile("Other"),)))
    hub.profiles.load_library()
    assert hub.profiles.switch("Other")
    window.set_game_folder(None)
    app.processEvents()
    assert on_disk()["land"] == ["NO_SUCH_TYPE", "PROP_A"]
    if shell == "legacy":
        assert [label for label, *_ in shown()] == ["NO_SUCH_TYPE", "PROP_A"]


def test_recents_unchanged(window, app):
    hub = window.controllers
    objects = hub.objects
    first = choice(window, "PROP_A")
    assert objects.set("placement_type", first)
    objects._remember_choice()
    recents = objects.get("add_list")
    assert recents[0] == first
    window.command_actions["favourites.pin"].trigger()
    app.processEvents()
    assert on_disk()["land"] == ["PROP_A"] and objects.get("add_list") == recents
    second = choice(window, "INDEX_ONLY")
    assert objects.set("placement_type", second)
    objects._remember_choice()
    assert objects.get("add_list")[:2] == (second, first)


def test_read_only_library_disables_pin(window, app):
    hub = window.controllers
    path = favourites.path_of()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b'{"format": 9}')
    hub.favourites.load_library()
    assert hub.objects.set("placement_type", choice(window, "PROP_A"))
    app.processEvents()
    action = window.command_actions["favourites.pin"]
    assert not action.isEnabled() and "newer TED-Edit" in action.toolTip()
    assert window.command_dispatcher.dispatch("favourites.pin") is False
    assert hub.favourites.pin("PROP_A", "land") is False
    assert path.read_bytes() == b'{"format": 9}'
    assert [text for level, text in window.found if level == "warning"][-1] == hub.favourites.known_library().reason


def test_library_read_at_idle_not_at_build(make_window, app, monkeypatch):
    from tededit.ui import main_window
    stored(land=["PROP_A"])
    calls = []
    original = favourites.load
    monkeypatch.setattr(favourites, "load", lambda path=None: calls.append(path) or original(path))
    built = []
    init = main_window.MainWindow.__init__

    def counted(self, *args, **kwargs):
        init(self, *args, **kwargs)
        built.append((len(calls), self.controllers.favourites.names("land")))
    monkeypatch.setattr(main_window.MainWindow, "__init__", counted)
    window = make_window()
    app.processEvents()
    assert built == [(0, ())] and len(calls) == 1
    assert window.controllers.favourites.names("land") == ("PROP_A",)
