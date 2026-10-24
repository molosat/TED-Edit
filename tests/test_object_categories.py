"""M1 editor XML categories and browser chip precedence."""
import pytest
from tededit.object_categories import CHIPS, editor_category, browser_chip
from tededit.ui.background import build_xml_catalogue
from tededit.gamedata import find_game_roots
from tededit.templates import TemplateProvider


@pytest.mark.parametrize("category,name,expected", [
 ("MARKER","X","Markers"),("GROUNDSTRUCTURE","X","Structures"),("SPACEUNIT","X","Units"),
 ("PROP","TREE_ENDOR_01","Vegetation"),("PROP","CRATE","Props"),("UNKNOWN","Y","Props"),
 ("HERO_MARKER","TREE","Markers"),("BUILDABLE_UNIT","X","Structures"),
 ("PROP","FLORA_X","Vegetation"),("SPACEUNIT","TREE","Units")])
def test_browser_chip_precedence(category,name,expected):
    assert browser_chip(category,name) == expected
    assert editor_category({},"missing") == "Unknown"


def test_categories_from_catalogue():
    roots=find_game_roots()
    if not roots: pytest.skip("No installed game XML")
    catalogue=build_xml_catalogue(roots[0])
    assert catalogue.categories
    assert all(browser_chip(editor_category(catalogue.definitions,n),n) in CHIPS for n in catalogue.offered["land"])


def test_provider_categories_follow_the_catalogue():
    """The provider keeps each type's category for its catalogue; a new
    catalogue answers afresh."""
    from types import SimpleNamespace
    from tededit.templates import TemplateChoice, XmlCatalogue

    def catalogue(tag):
        return XmlCatalogue({"CRATE": SimpleNamespace(tag=tag)}, [], ("CRATE",), {"land": ("CRATE",)})
    provider = TemplateProvider(None)
    crate = TemplateChoice("CRATE", "xml")
    assert provider.category(crate) == "Unknown" and provider.chip(crate) == "Props"
    provider.xml = catalogue("GroundStructure")
    assert provider.category(crate) == "GroundStructure" and provider.chip(crate) == "Structures"
    assert provider.category(TemplateChoice("MISSING", "xml")) == "Unknown"
    provider.xml = catalogue("Marker")
    assert provider.category(crate) == "Marker" and provider.chip(crate) == "Markers"
