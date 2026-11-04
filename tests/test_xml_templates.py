"""XML placement uses synthetic game data and the kernel's map fixtures."""

from types import SimpleNamespace

import pytest

from tededit import kernel
from tededit.document import MapDocument
from tededit.templates import TemplateChoice, TemplateProvider, XmlCatalogue
from test_objects import NAMES, crc, fx, object_map

try:
    synth = kernel.import_kernel_module("ted_object_synth")
except (kernel.KernelNotFound, ModuleNotFoundError) as exc:
    pytest.skip(str(exc), allow_module_level=True)


class FakeGameData:
    def __init__(self):
        self.files = {
            "DATA/XML/GAMEOBJECTFILES.XML": b"<Root><File>B.XML</File><File>sub\\A.XML</File></Root>",
            "DATA/XML/FACTIONFILES.XML": b"<Root><File>FACTIONS.XML</File></Root>",
            "DATA/XML/FACTIONS.XML": b'<Root><Faction Name="Rebel"/><Faction Name="Empire"/><Faction Name="Neutral"/></Root>',
            "DATA/XML/B.XML": b'''<Root>
                <Type Name="XML_ONLY"><Affiliation>Empire, Rebel</Affiliation><SpaceBehavior>MARKER</SpaceBehavior><Land_Model_Name>prop.alo</Land_Model_Name><Space_Model_Name>prop.alo</Space_Model_Name></Type>
                <Type Name="prop_a"><Land_Model_Name>prop.alo</Land_Model_Name></Type><Type Name="DEFENDING FORCES POSITION"/>
                <Type Name="TEAM_MEMBER"><LandBehavior>MARKER</LandBehavior><Land_Model_Name>prop.alo</Land_Model_Name></Type>
                <Type Name="INDEX_ONLY"><Land_Model_Name>prop.alo</Land_Model_Name></Type>
                <Type Name="VARIANT"><Variant_Of_Existing_Type>XML_ONLY</Variant_Of_Existing_Type></Type>
                </Root>''',
            "DATA/XML/SUB/A.XML": b'<Root><Type Name="xml_only"/><Type name="LAST"><Land_Model_Name>prop.alo</Land_Model_Name></Type><Type><Child Name="NESTED"/></Type></Root>',
            "DATA/XML/OTHER.XML": b'<Root><Type Name="NOT_PLACEABLE"/></Root>',
        }

    def read(self, path):
        try:
            return self.files[path.replace("\\", "/").upper()]
        except KeyError:
            raise FileNotFoundError(path) from None

    def list(self, pattern):
        assert pattern == "DATA/XML/*.XML"
        # Definitions use listing order, independent of the Add Object list.
        return list(reversed(self.files))


@pytest.fixture
def catalogue(monkeypatch):
    pytest.importorskip("PySide6")
    from tededit import catalogue as catalogue_module
    from tededit.ui import background
    game = FakeGameData()
    def editor_data(root, *, patches):
        assert patches is False
        return game
    monkeypatch.setattr(catalogue_module, "GameData", editor_data)   # the seam moved with it (M6)
    return background.build_xml_catalogue("fake")


def test_background_catalogue_order_and_direct_children(catalogue):
    assert catalogue.names == ("XML_ONLY", "PROP_A", "DEFENDING FORCES POSITION",
                               "TEAM_MEMBER", "INDEX_ONLY", "VARIANT", "LAST")
    assert catalogue.factions == ["Rebel", "Empire", "Neutral"]
    # OTHER.XML is in no <File> entry: the engine never registers its types.
    assert "NOT_PLACEABLE" not in catalogue.definitions
    # B.XML is registered before SUB/A.XML, so its XML_ONLY wins.
    assert catalogue.definitions["XML_ONLY"].children
    assert "NESTED" not in catalogue.definitions
    assert catalogue.offered == {
        "land": ("XML_ONLY", "PROP_A", "TEAM_MEMBER", "INDEX_ONLY", "VARIANT", "LAST"),
        "space": ("XML_ONLY", "VARIANT"),
    }


@pytest.fixture
def filtered_catalogue(monkeypatch):
    pytest.importorskip("PySide6")
    from tededit import catalogue as catalogue_module
    from tededit.ui import background
    game = FakeGameData()
    game.files["DATA/XML/B.XML"] = b'''<Root>
        <Type Name="LAND_ONLY"><Land_Model_Name>prop.alo</Land_Model_Name></Type>
        <Type Name="BROKEN"><Variant_Of_Existing_Type>MISSING</Variant_Of_Existing_Type></Type>
        <Type Name="SQUADRON"><Squadron_Units>FIGHTER</Squadron_Units></Type>
        <Type Name="CYCLE"><Variant_Of_Existing_Type>CYCLE</Variant_Of_Existing_Type></Type>
        <Type Name="HIDDEN"><Is_Editor_Placed>false</Is_Editor_Placed><Land_Model_Name>prop.alo</Land_Model_Name><Space_Model_Name>prop.alo</Space_Model_Name></Type>
        <LandPrimarySkydome Name="LAND_PRIMARY"><Land_Model_Name>sky.alo</Land_Model_Name><Space_Model_Name>sky.alo</Space_Model_Name></LandPrimarySkydome>
        <LandSecondarySkydome Name="LAND_SECONDARY"><Land_Model_Name>sky.alo</Land_Model_Name><Space_Model_Name>sky.alo</Space_Model_Name></LandSecondarySkydome>
        <SpacePrimarySkydome Name="SPACE_PRIMARY"><Land_Model_Name>sky.alo</Land_Model_Name><Space_Model_Name>sky.alo</Space_Model_Name></SpacePrimarySkydome>
        <SpaceSecondarySkydome Name="SPACE_SECONDARY"><Land_Model_Name>sky.alo</Land_Model_Name><Space_Model_Name>sky.alo</Space_Model_Name></SpaceSecondarySkydome>
        </Root>'''
    def editor_data(root, *, patches):
        assert patches is False
        return game
    monkeypatch.setattr(catalogue_module, "GameData", editor_data)   # the seam moved with it (M6)
    return background.build_xml_catalogue("fake")


@pytest.mark.parametrize("name,kinds", [
    ("LAND_ONLY", {"land"}), ("SQUADRON", {"space"}), ("HIDDEN", set()),
    ("LAND_PRIMARY", set()), ("LAND_SECONDARY", set()),
    ("SPACE_PRIMARY", set()), ("SPACE_SECONDARY", set()),
    ("BROKEN", set()), ("CYCLE", set()),
])
def test_xml_offers_follow_current_map_kind(filtered_catalogue, name, kinds):
    provider = TemplateProvider(MapDocument.from_bytes(fx.land_map()))
    provider.xml = filtered_catalogue
    assert name in filtered_catalogue.names
    assert name in filtered_catalogue.definitions
    assert provider.type_name(SimpleNamespace(type_crc=crc(name))) == name
    for kind, map_bytes in (("land", fx.land_map()), ("space", fx.space_map())):
        provider.document = MapDocument.from_bytes(map_bytes)
        assert (name in filtered_catalogue.offered[kind]) == (kind in kinds)
        assert (TemplateChoice(name, "xml") in provider.choices()) == (kind in kinds)


def test_broken_chains_leave_rest_of_catalogue_available(filtered_catalogue):
    assert filtered_catalogue.offered == {
        "land": ("LAND_ONLY", "LAST"), "space": ("SQUADRON",),
    }


def test_hidden_xml_type_still_resolves(filtered_catalogue):
    provider = TemplateProvider(MapDocument.from_bytes(fx.land_map()))
    provider.xml = filtered_catalogue
    choice = TemplateChoice("HIDDEN", "xml")
    assert choice not in provider.choices()
    _, template = provider.resolve(choice)
    assert template.record_bytes == synth.fresh_template(
        filtered_catalogue.definitions, filtered_catalogue.factions, "HIDDEN", "land").record_bytes


def test_choices_keep_existing_sources_and_do_not_synthesize(catalogue, object_map, monkeypatch):
    doc, _ = object_map
    provider = TemplateProvider(doc, NAMES)
    provider.xml = catalogue
    t = kernel.import_kernel_module("ted_templates")
    provider.game = {"land": t.TemplateIndex(t.E2_PROVEN_EDITOR_BUILD, {
        "TEAM_MEMBER": synth.fresh_template(catalogue.definitions, catalogue.factions, "TEAM_MEMBER", "land")})}
    provider.index = t.TemplateIndex(t.E2_PROVEN_EDITOR_BUILD, {"INDEX_ONLY": None})
    def refuse(*args):
        pytest.fail("Listing or filtering must not build templates")
    monkeypatch.setattr(synth, "fresh_template", refuse)
    choices = provider.choices()
    assert TemplateChoice("XML_ONLY", "xml") in choices
    assert all(provider.enabled(choice) for choice in choices)
    assert {c.name for c in choices if c.source == "xml"} == {"XML_ONLY", "VARIANT", "LAST"}
    assert len({c.name for c in choices}) == len(choices)
    from tededit.ui.docks import PlacementDock
    from PySide6.QtWidgets import QApplication
    app = QApplication.instance() or QApplication([])
    dock = PlacementDock()
    dock.provider = provider
    dock.refresh()
    dock.search.setText("xml_only")
    assert dock.types.count() == 1
    assert dock.types.itemText(0) == "XML_ONLY (xml)"
    dock.close()


@pytest.mark.parametrize("name,owner,team", [("XML_ONLY", 0, False), ("LAST", 2, False),
                                            ("DEFENDING FORCES POSITION", 2, True),
                                            ("TEAM_MEMBER", 2, False), ("VARIANT", 0, False)])
def test_resolve_exact_bytes_and_land_placement(catalogue, name, owner, team):
    doc = MapDocument.from_bytes(fx.land_map(fx.modern_object_record(
        11, crc("PROP_A"), (0, 0, 0), (0, 0, 0))))
    initial = doc.objects
    provider = TemplateProvider(doc)
    provider.xml = catalogue
    choice = TemplateChoice(name, "xml")
    index, template = provider.resolve(choice)
    expected = synth.fresh_template(catalogue.definitions, catalogue.factions, name, "land")
    assert template.record_bytes == expected.record_bytes
    assert index.templates[name] is template
    assert template.team_entry is team
    oid = doc.place_object(provider, choice, 20, 20)
    assert doc.object(oid).type_crc == crc(name)
    assert doc.object(oid).has_team_entry is team
    assert provider.type_name(doc.object(oid)) == name
    objects = kernel.import_kernel_module("ted_objects")
    record = objects._object_records(kernel.parse_readonly(doc._object_preview_bytes))[-1]
    assert objects._u32(objects._transform_minis(record), 0x02) == owner
    assert doc.undo() and doc.objects == initial
    assert doc.redo() and doc.object(oid).type_crc == crc(name)


def test_space_behavior_uses_current_document_kind(catalogue):
    provider = TemplateProvider(MapDocument.from_bytes(fx.land_map()))
    provider.xml = catalogue
    choice = TemplateChoice("XML_ONLY", "xml")
    templates = kernel.import_kernel_module("ted_templates")
    _, land = templates.parse_record(provider.resolve(choice)[1].record_bytes)
    assert 0x46E not in {child.type_id for child in land.body.children}
    provider.document = MapDocument.from_bytes(fx.space_map())
    _, template = provider.resolve(choice)
    assert template.kind == "space"
    assert template.record_bytes == synth.fresh_template(
        catalogue.definitions, catalogue.factions, choice.name, "space").record_bytes
    _, space = templates.parse_record(template.record_bytes)
    assert 0x46E in {child.type_id for child in space.body.children}
    oid = provider.document.place_object(provider, choice, 0, 0)
    assert provider.document.object(oid).type_crc == crc(choice.name)


@pytest.mark.parametrize("failure", ["missing", "base", "cycle", "neutral", "unavailable"])
def test_xml_refusal_preserves_other_sources(catalogue, object_map, failure):
    doc, _ = object_map
    provider = TemplateProvider(doc, NAMES)
    provider.xml = catalogue
    definitions = dict(catalogue.definitions)
    factions = catalogue.factions
    name = "LAST"
    if failure == "missing":
        name = "MISSING"
    elif failure == "base":
        definitions.pop("XML_ONLY")
        name = "VARIANT"
    elif failure == "cycle":
        parser = kernel.import_kernel_module("xml_tolerant")
        node, _ = parser.parse_bytes(b'<Root><Type Name="LAST"><Variant_Of_Existing_Type>LAST</Variant_Of_Existing_Type></Type></Root>')
        definitions["LAST"] = node.children[0]
    elif failure == "neutral":
        factions = ["Rebel", "Empire"]
    provider.xml = None if failure == "unavailable" else XmlCatalogue(
        definitions, factions, catalogue.names, catalogue.offered)
    with pytest.raises(kernel.WriteRefusal) as refusal:
        provider.resolve(TemplateChoice(name, "xml"))
    assert refusal.value.error_class == "no-template"
    assert provider.resolve(TemplateChoice("PROP_A", "map", crc("PROP_A")))[1].type_name == "PROP_A"
    assert not doc.dirty


# A listed file that is missing is skipped now (test_definitions), so the
# registry itself is the second way the parse fails.
@pytest.mark.parametrize("failure", ["registry", "parse"])
def test_background_failure_disables_xml_without_disturbing_harvested(monkeypatch, tmp_path, failure):
    pytest.importorskip("PySide6")
    from PySide6.QtCore import QSettings
    from PySide6.QtWidgets import QApplication
    from tededit import catalogue as catalogue_module
    from tededit.ui import background, main_window
    app = QApplication.instance() or QApplication([])
    settings = QSettings(str(tmp_path / "xml.ini"), QSettings.Format.IniFormat)
    monkeypatch.setattr(main_window, "QSettings", lambda *args: settings)
    monkeypatch.setattr(main_window, "find_game_roots", lambda: [])
    jobs = []
    monkeypatch.setattr(main_window.MainWindow, "_start_task", lambda self, key, operation: jobs.append((key, operation)))
    game = FakeGameData()
    if failure == "registry":
        game.files["DATA/XML/GAMEOBJECTFILES.XML"] = b"no XML here"
    else:
        game.files["DATA/XML/B.XML"] = b"no XML here"
    def editor_data(root, *, patches):
        assert patches is False
        return game
    monkeypatch.setattr(catalogue_module, "GameData", editor_data)   # the seam moved with it (M6)
    window = main_window.MainWindow()
    window.show_document(MapDocument.from_bytes(fx.land_map()))
    window.set_game_folder(tmp_path)
    generation = window._game_generation
    window._task_finished(("names", generation), (SimpleNamespace(root=tmp_path, list=lambda _: []), NAMES))
    t = kernel.import_kernel_module("ted_templates")
    good = FakeGameData()
    definitions = synth.load_definitions(good.read, lambda: good.list("DATA/XML/*.XML"))
    template = synth.fresh_template(definitions, synth.load_factions(good.read), "LAST", "land")
    indexes = {"land": t.TemplateIndex(t.E2_PROVEN_EDITOR_BUILD, {"LAST": template})}
    window._task_finished(("templates", generation), indexes)
    key, operation = jobs[-1]
    assert key == ("xml", generation)
    try:
        result = operation()
    except Exception as exc:
        result = exc
    assert isinstance(result, Exception)
    window._task_finished(key, result)
    assert window.template_provider.xml is None
    assert window.template_provider.game is indexes
    assert "XML object catalogue unavailable" in window.statusBar().currentMessage()
    assert TemplateChoice("LAST", "game") in window.template_provider.choices()
    assert window.template_provider.resolve(TemplateChoice("LAST", "game"))[1] is template
    window.close()


def test_xml_task_success_reset_and_stale_result(catalogue, monkeypatch, tmp_path):
    pytest.importorskip("PySide6")
    from PySide6.QtCore import QSettings
    from PySide6.QtWidgets import QApplication
    from tededit.ui import main_window
    app = QApplication.instance() or QApplication([])
    settings = QSettings(str(tmp_path / "success.ini"), QSettings.Format.IniFormat)
    monkeypatch.setattr(main_window, "QSettings", lambda *args: settings)
    monkeypatch.setattr(main_window, "find_game_roots", lambda: [])
    monkeypatch.setattr(main_window.MainWindow, "_start_task", lambda *args: None)
    window = main_window.MainWindow()
    window.show_document(MapDocument.from_bytes(fx.land_map()))
    window.set_game_folder(tmp_path)
    key = ("xml", window._game_generation)
    window._task_finished(key, catalogue)
    assert window.template_provider.xml is catalogue
    assert "XML_ONLY (xml)" in [window.placement_dock.types.itemText(i)
                                for i in range(window.placement_dock.types.count())]
    assert window.statusBar().currentMessage() == "XML object catalogue ready: 7 types"
    window.set_game_folder(None)
    assert window.template_provider.xml is None
    window._task_finished(key, catalogue)
    assert window.template_provider.xml is None
    assert all(c.source != "xml" for c in window.template_provider.choices())
    window.close()


# The FoC faction load order: Rebel 0, Empire 1, Pirates 2, Neutral 3, ... Underworld 6.
FOC_FACTIONS = ["Rebel", "Empire", "Pirates", "Neutral", "Hostile", "Sarlacc", "Underworld", "Hutts"]


@pytest.fixture
def owner_catalogue():
    """FoC-shaped types: the Hutt asteroid base and a build pad list Neutral
    (the pad first, as shipped, with an earlier Affiliation the later one
    overrides); a variant inherits the pad's; a fighter and a marker do not
    list Neutral."""
    parser = kernel.import_kernel_module("xml_tolerant")
    root, _ = parser.parse_bytes(b"""<Objects>
      <SecondaryStructure Name="Skirmish_Hutt_Asteroid_Base">
        <Affiliation>Rebel, Empire, Neutral, Underworld</Affiliation>
        <Space_Model_Name>base.alo</Space_Model_Name>
      </SecondaryStructure>
      <GroundBuildable Name="SKIRMISH_BUILD_PAD">
        <Affiliation>Rebel</Affiliation>
        <Affiliation>Neutral, Rebel, Empire, Pirates, Underworld, Hutts</Affiliation>
        <Land_Model_Name>pad.alo</Land_Model_Name>
      </GroundBuildable>
      <GroundBuildable Name="PAD_VARIANT"><Variant_Of_Existing_Type>SKIRMISH_BUILD_PAD</Variant_Of_Existing_Type></GroundBuildable>
      <SpaceUnit Name="REBEL_FIGHTER">
        <Affiliation>Rebel, Underworld</Affiliation>
        <Space_Model_Name>fighter.alo</Space_Model_Name>
      </SpaceUnit>
      <SpaceUnit Name="EMPTY_NEUTRAL"><Affiliation>Neutral</Affiliation><Space_Model_Name>m.alo</Space_Model_Name></SpaceUnit>
      <SpaceUnit Name="HOSTILE_ONLY"><Affiliation>Hostile, Empire</Affiliation><Space_Model_Name>m.alo</Space_Model_Name></SpaceUnit>
    </Objects>""")
    definitions = {child.attrib["Name"].upper(): child for child in root.children}
    return XmlCatalogue(definitions, list(FOC_FACTIONS), tuple(definitions),
                        {"land": ("SKIRMISH_BUILD_PAD", "PAD_VARIANT"),
                         "space": ("SKIRMISH_HUTT_ASTEROID_BASE", "REBEL_FIGHTER", "EMPTY_NEUTRAL", "HOSTILE_ONLY")})


def _placed_owner(doc):
    objects = kernel.import_kernel_module("ted_objects")
    record = objects._object_records(kernel.parse_readonly(doc._object_preview_bytes))[-1]
    return objects._u32(objects._transform_minis(record), 0x02)


@pytest.mark.parametrize("name,kind,mint,owner", [
    ("SKIRMISH_HUTT_ASTEROID_BASE", "space", 0, 3),     # session 3: Rebel 0 never appeared in game
    ("SKIRMISH_BUILD_PAD", "land", 0, 3),               # the later Affiliation wins, as the kernel reads it
    ("PAD_VARIANT", "land", 0, 3),                      # inherited through Variant_Of_Existing_Type
    ("EMPTY_NEUTRAL", "space", 3, 3),                   # already Neutral
    ("REBEL_FIGHTER", "space", 0, 0),                   # faction-owned: the mint stands
    ("HOSTILE_ONLY", "space", 1, 1),                    # no Neutral listed: the load-order mint stands
])
def test_xml_types_listing_neutral_are_placed_neutral(owner_catalogue, name, kind, mint, owner):
    """A new XML-minted object whose Affiliation lists Neutral is placed with
    the faction list's Neutral owner (the shipped maps' owner for every such
    type); every other byte is the kernel mint's, and undo removes it."""
    from tededit.templates import placement_owner
    assert synth.type_facts(owner_catalogue.definitions, owner_catalogue.factions, name, kind).owner == mint
    assert placement_owner(owner_catalogue, name, mint) == owner
    doc = MapDocument.from_bytes(fx.space_map() if kind == "space" else fx.land_map())
    initial, raw = doc.objects, doc.preview_bytes
    provider = TemplateProvider(doc)
    provider.xml = owner_catalogue
    choice = TemplateChoice(name, "xml")
    _, template = provider.resolve(choice)
    facts = synth.type_facts(owner_catalogue.definitions, owner_catalogue.factions, name, kind)
    assert template.record_bytes == synth.fresh_record(
        facts.name, owner=owner, abilities=facts.abilities, behaviours=facts.behaviours)
    assert template.team_entry is facts.team_entry
    if owner == mint:
        assert template.record_bytes == synth.fresh_template(
            owner_catalogue.definitions, owner_catalogue.factions, name, kind).record_bytes
    oid = doc.place_object(provider, choice, 0, 0)
    assert doc.object(oid).type_crc == crc(name)
    assert doc.object(oid).owner == owner and _placed_owner(doc) == owner
    assert doc.history.labels == ("Place object",)
    assert doc.undo() and doc.objects == initial and doc.preview_bytes == raw
    assert doc.redo() and doc.object(oid).owner == owner


def test_neutral_owner_needs_a_neutral_in_the_faction_list(owner_catalogue):
    """Without a faction named Neutral the mint stands (the kernel already
    found a listed faction for it)."""
    from tededit.templates import placement_owner
    factions = [f for f in FOC_FACTIONS if f != "Neutral"]
    catalogue = XmlCatalogue(owner_catalogue.definitions, factions, owner_catalogue.names, owner_catalogue.offered)
    assert placement_owner(catalogue, "SKIRMISH_HUTT_ASTEROID_BASE", 0) == 0
    provider = TemplateProvider(MapDocument.from_bytes(fx.space_map()))
    provider.xml = catalogue
    _, template = provider.resolve(TemplateChoice("SKIRMISH_HUTT_ASTEROID_BASE", "xml"))
    assert template.record_bytes == synth.fresh_template(
        catalogue.definitions, factions, "SKIRMISH_HUTT_ASTEROID_BASE", "space").record_bytes
    assert placement_owner(catalogue, "MISSING", 5) == 5


def test_neutral_owner_spans_a_multi_type_placement(owner_catalogue):
    """Spline-style mixed placement resolves each type: the base takes
    Neutral and the fighter keeps Rebel, in one undo entry."""
    doc = MapDocument.from_bytes(fx.space_map())
    initial = doc.objects
    provider = TemplateProvider(doc)
    provider.xml = owner_catalogue
    base, fighter = TemplateChoice("SKIRMISH_HUTT_ASTEROID_BASE", "xml"), TemplateChoice("REBEL_FIGHTER", "xml")
    ids = doc.place_objects(provider, base, [(0, 0), (100, 0), (200, 0)], choices=(base, fighter, base))
    assert [doc.object(oid).owner for oid in ids] == [3, 0, 3]
    assert len(doc.history.labels) == 1
    assert doc.undo() and doc.objects == initial
