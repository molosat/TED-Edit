"""The type browser's source-mod badge (QOL 3.11): where each type's XML
definition was read from (a mod, the expansion or the base game)."""

import os

os.environ["QT_QPA_PLATFORM"] = "offscreen"

import pytest

pytest.importorskip("PySide6")
from PySide6.QtCore import QRect, Qt
from PySide6.QtGui import QImage, QPainter
from PySide6.QtWidgets import QStyleOptionViewItem

from tededit.catalogue import build_xml_catalogue
from tededit.templates import XmlCatalogue
from tededit.ui.asset_browser import AssetCard
from test_objects import object_map  # noqa: F401
from test_ui_editor import window  # noqa: F401
from test_ui_modern_objects import modern_objects, app, fake_3d, make_window  # noqa: F401
from test_ui_objects import show_objects


def _xml(root, name, text):
    path = root / "Data" / "XML" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def _types(*names):
    return "<Root>" + "".join(f'<Type Name="{n}"><Land_Model_Name>p.alo</Land_Model_Name></Type>' for n in names) + "</Root>"


@pytest.fixture
def install(tmp_path):
    """A base game (GameData), the expansion beside it (Corruption) and one
    mod. The mod lists its own file after the base ones (redefining a base
    type there), replaces the expansion's file by the same path and ships
    an unlisted file that redefines a base type."""
    base, foc, mod = tmp_path / "GameData", tmp_path / "Corruption", tmp_path / "mods" / "MyMod"
    _xml(base, "GameObjectFiles.xml", "<Root><File>BaseUnits.xml</File><File>FocUnits.xml</File></Root>")
    _xml(mod, "GameObjectFiles.xml", "<Root><File>BaseUnits.xml</File><File>FocUnits.xml</File>"
                                     "<File>ModUnits.xml</File></Root>")
    _xml(base, "FactionFiles.xml", "<Root><File>Factions.xml</File></Root>")
    _xml(base, "Factions.xml", '<Root><Faction Name="Empire"/></Root>')
    _xml(base, "BaseUnits.xml", _types("BASE_TYPE", "DUPLICATED"))
    _xml(foc, "FocUnits.xml", _types("FOC_TYPE"))
    _xml(mod, "FocUnits.xml", _types("FOC_TYPE", "FOC_MOD_TYPE"))       # the same path: the mod's file wins
    _xml(mod, "ModUnits.xml", _types("MOD_TYPE", "DUPLICATED"))         # registered after BaseUnits.xml
    _xml(mod, "ZZ_Overrides.xml", _types("BASE_TYPE", "UNLISTED_ONLY"))  # in no <File> entry
    return foc, mod


def test_catalogue_records_where_each_definition_was_read(install):
    """The engine's GameObject registry: only GAMEOBJECTFILES.XML's files
    define types, in <File> order, and the first registration of a name
    wins; a file is supplied by the highest layer that has its path."""
    foc, mod = install
    catalogue = build_xml_catalogue(foc, mods=(mod,))
    assert catalogue.sources == {"BASE_TYPE": "Base game", "DUPLICATED": "Base game",
                                 "FOC_TYPE": "MyMod", "FOC_MOD_TYPE": "MyMod", "MOD_TYPE": "MyMod"}
    assert "UNLISTED_ONLY" not in catalogue.names
    # Without the mod, the expansion supplies its own file.
    plain = build_xml_catalogue(foc)
    assert plain.sources == {"BASE_TYPE": "Base game", "DUPLICATED": "Base game", "FOC_TYPE": "Expansion"}


def catalogue(sources):
    names = tuple(sources)
    return XmlCatalogue({}, [], names, {"land": (), "space": ()}, {}, dict(sources))


def deliver(window, app, sources):
    """A finished XML catalogue build, delivered as the worker's would be."""
    window._apply_task_result(("xml", window._game_generation), catalogue(sources))
    for _ in range(3):
        app.processEvents()


def _index(browser, name):
    card = browser.model.cards[browser.model.rows[(name, "land")]]
    if browser.proxy.chip != card.chip:
        browser.set_chip(card.chip)
    index = browser.proxy.mapFromSource(browser.model.index(browser.model.rows[(name, "land")]))
    assert index.isValid()
    return index


def _painted(browser, name, *, origin=None):
    """The delegate's paint of ``name``'s card (with ``origin`` in place of
    the card's own when given), as an image."""
    index = _index(browser, name)
    card = index.data(Qt.UserRole)
    kept = card.origin
    if origin is not None:
        card.origin = origin
    try:
        delegate = browser.view.itemDelegate()
        size = delegate.sizeHint(None, index)
        image = QImage(max(size.width(), 600), size.height(), QImage.Format_ARGB32)
        image.fill(Qt.GlobalColor.white)
        painter = QPainter(image)
        option = QStyleOptionViewItem()
        option.rect = QRect(0, 0, image.width(), image.height())
        delegate.paint(painter, option, index)
        painter.end()
        return image
    finally:
        card.origin = kept


def test_modern_card_shows_the_badge(modern_objects, app):
    """PROP_A: a base-game definition; INDEX_ONLY: a mod's; PROP_B: a map
    type no catalogue defines (no badge). The catalogue arrives through the
    window's delivery, and the browser follows it by itself."""
    window = modern_objects
    browser = window.shell.browser
    deliver(window, app, {"PROP_A": "Base game", "INDEX_ONLY": "MyMod"})
    cards = {card.name: card for card in browser.model.cards if card.choice is not None}
    assert cards["PROP_A"].origin == "Base game"
    assert cards["INDEX_ONLY"].origin == "MyMod"
    assert cards["PROP_B"].origin == ""

    def tooltip(name):
        return browser.model.data(browser.model.index(browser.model.rows[(name, "land")]), Qt.ToolTipRole)
    assert "Defined by: MyMod" in tooltip("INDEX_ONLY")
    assert "Defined by" not in tooltip("PROP_B")
    # Grid: the badge is painted over the thumbnail; the same card without
    # an origin paints none. List mode: the origin ends the row's text.
    assert not browser.list_mode
    assert _painted(browser, "INDEX_ONLY") != _painted(browser, "INDEX_ONLY", origin="")
    browser.toggle_mode()
    assert browser.list_mode
    assert _painted(browser, "INDEX_ONLY") != _painted(browser, "INDEX_ONLY", origin="")
    browser.toggle_mode()
    # The preview, opened as a double click opens it, names it.
    browser.open_preview(_index(browser, "INDEX_ONLY"))
    app.processEvents()
    assert browser.preview.isVisible()
    mod_card: AssetCard = cards["INDEX_ONLY"]
    assert browser.preview.description.text() == (
        f"INDEX_ONLY\n{mod_card.category} · {mod_card.source} · MyMod\nPreview unavailable"
    )
    browser.open_preview(_index(browser, "PROP_B"))
    app.processEvents()
    plain: AssetCard = cards["PROP_B"]
    assert browser.preview.description.text() == (
        f"PROP_B\n{plain.category} · {plain.source}\nPreview unavailable"
    )
    browser.preview.close()


def test_catalogue_change_updates_the_badge(modern_objects, app):
    window = modern_objects
    browser = window.shell.browser
    deliver(window, app, {"PROP_A": "Base game"})
    assert browser.model.cards[browser.model.rows[("PROP_A", "land")]].origin == "Base game"
    deliver(window, app, {"PROP_A": "MyMod"})
    assert browser.model.cards[browser.model.rows[("PROP_A", "land")]].origin == "MyMod"


def test_legacy_type_list_tooltip_names_the_source(window, app, object_map):
    show_objects(window, app, object_map)
    dock = window.placement_dock

    def tips():
        return {dock.types.itemData(i).name: dock.types.model().item(i).toolTip() for i in range(dock.types.count())}
    deliver(window, app, {"PROP_A": "Base game", "DEFENDING FORCES POSITION": "MyMod"})
    assert tips()["PROP_A"] == "Defined by: Base game"
    assert tips()["DEFENDING FORCES POSITION"] == "Defined by: MyMod"
    # A type no catalogue defines has no tooltip.
    deliver(window, app, {"PROP_A": "Base game"})
    assert tips()["DEFENDING FORCES POSITION"] == ""
