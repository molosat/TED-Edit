"""M1 editor XML categories and browser chip precedence."""
import pytest
from pathlib import Path
from types import SimpleNamespace
from tededit import kernel, profiles
from tededit.object_categories import CHIPS, editor_category, browser_chip
from tededit.ui.background import build_xml_catalogue
from tededit.gamedata import find_game_roots
from tededit.templates import TemplateChoice, TemplateProvider, XmlCatalogue


@pytest.mark.parametrize("category,name,expected", [
 ("MARKER","X","Markers"),("GROUNDSTRUCTURE","X","Structures"),("SPACEUNIT","X","Units"),
 ("PROP","TREE_ENDOR_01","Trees & plants"),("PROP","CRATE","Debris & clutter"),("UNKNOWN","Y","Uncategorised"),
 ("HERO_MARKER","TREE","Markers"),("BUILDABLE_UNIT","X","Structures"),
 ("PROP","FLORA_X","Trees & plants"),("SPACEUNIT","TREE","Units"),
 ("PROP","PROP_FELUCIA_SHROOM00A","Ground cover"),("PROP","BOULDER01","Rocks & cliffs"),
 ("PROP","PROP_URBAN_BUILDFACADE_A","Building props & ruins"),("PROP","UM05_SITH_TORCH","Lights & lamps"),
 ("PROP","PROP_NABOO_THEED_WALL_A","Fences & walls"),("PROP","CIN_W_TILE","Other props"),
 ("PROP","FIN_A_ASSAULT_FRIGATE","Other props"),("PROPS_STORY","TREE_ENDOR_01","Story & cinematic"),
 ("CIN_GROUNDPROP","X","Story & cinematic"),("SPACEPROP","ALDERAAN_BACKDROP_LARGE","Space props"),
 ("SPACEPROP","ASTEROID_01","Rocks & cliffs")])
def test_browser_chip_precedence(category: str, name: str, expected: str) -> None:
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
    assert provider.category(crate) == "Unknown" and provider.chip(crate) == "Uncategorised"
    provider.xml = catalogue("GroundStructure")
    assert provider.category(crate) == "GroundStructure" and provider.chip(crate) == "Structures"
    assert provider.category(TemplateChoice("MISSING", "xml")) == "Unknown"
    provider.xml = catalogue("Marker")
    assert provider.category(crate) == "Marker" and provider.chip(crate) == "Markers"


def test_override_precedence_and_both_caches() -> None:
    browser_chip.cache_clear()
    provider = TemplateProvider(None)
    provider.xml = XmlCatalogue({"CRATE": SimpleNamespace(tag="Prop")}, [], ("CRATE",), {})
    crate = TemplateChoice("CRATE", "xml")
    assert provider.categories_and_chips([crate]) == [("Prop", "Debris & clutter")]
    assert browser_chip.cache_info().currsize == 1
    assert provider.set_category_overrides({"crate": "Units", "missing": "Markers", "0x12345678": "Structures"})
    assert browser_chip.cache_info().currsize == 0
    assert provider.categories_and_chips([crate]) == [("Prop", "Units")]
    assert provider.chip(TemplateChoice("MISSING", "xml")) == "Markers"
    assert provider.category_lookup()[0x12345678] == "Structures"
    provider.set_category_overrides({})
    assert provider.chip(crate) == "Debris & clutter"


def test_overrides_round_trip_per_mod(tmp_path: Path) -> None:
    first, second = tmp_path / "first", tmp_path / "second"
    profile_path = tmp_path / "profiles.json"
    library = profiles.with_category_override(profiles.Profiles(), first, "crate", "Units")
    library = profiles.with_category_override(library, second, "crate", "Markers")
    profiles.save(library, profile_path)
    restored, messages = profiles.load(profile_path)
    assert not messages
    assert restored.categories_for_mod(first) == {"CRATE": "Units"}
    assert restored.categories_for_mod(second) == {"CRATE": "Markers"}
    reset = profiles.with_category_override(restored, first, "CRATE", None)
    assert reset.categories_for_mod(first) == {}
    assert reset.categories_for_mod(second) == {"CRATE": "Markers"}


def test_crc_override_survives_when_xml_names_a_type(tmp_path: Path) -> None:
    type_crc = kernel.import_kernel_module("crc").eaw_crc32("CRATE")
    overrides = {f"0X{type_crc:08X}": "Markers"}
    provider = TemplateProvider(None)
    provider.set_category_overrides(overrides)
    assert provider.category_lookup()[type_crc] == "Markers"
    provider.xml = XmlCatalogue({"CRATE": SimpleNamespace(tag="Prop")}, [], ("CRATE",), {})
    assert provider.chip(TemplateChoice("CRATE", "xml")) == "Markers"
    assert provider.category_lookup()[type_crc] == "Markers"
    library = profiles.with_category_override(profiles.Profiles(), tmp_path, next(iter(overrides)), "Markers")
    library = profiles.with_category_override(library, tmp_path, "CRATE", None)
    assert library.categories_for_mod(tmp_path) == {}
