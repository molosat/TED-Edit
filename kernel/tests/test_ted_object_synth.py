"""Synthetic object synthesis tests; no installed game or captured bytes."""
import itertools
import struct
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eaw_formats import ted_object_synth as S
from eaw_formats import ted_templates as T
from eaw_formats.crc import eaw_crc32
from eaw_formats.xml_tolerant import parse_bytes
from ted_fixtures import chunk, mini


def chunks(raw):
    result = []
    pos = 0
    while pos < len(raw):
        tid, word = struct.unpack_from("<II", raw, pos)
        end = pos + 8 + (word & 0x7fffffff)
        assert end <= len(raw)
        result.append((tid, word, raw[pos + 8:end]))
        pos = end
    assert pos == len(raw)
    return result


def minis(raw):
    result = []
    pos = 0
    while pos < len(raw):
        mid, size = raw[pos:pos + 2]
        result.append((mid, raw[pos + 2:pos + 2 + size]))
        pos += 2 + size
    assert pos == len(raw)
    return result


def sheet(record):
    children = chunks(chunks(record)[0][2])
    inner = chunks(children[1][2])
    assert inner[1] == (0x4B9, 0, b"")
    assert inner[2][0] == 0x4BA and inner[2][1] & 0x80000000
    return chunks(inner[2][2])


def definitions(xml):
    root, _ = parse_bytes(("<Objects>" + xml + "</Objects>").encode())
    return {node.attrib["Name"].upper(): node for node in root.children}


def test_plain_prop_hand_built_bytes():
    # Independent fixture: literal TLV defaults, with only owner/CRC supplied.
    transform = bytes.fromhex("0204030000000004000000000104")
    transform += struct.pack("<I", eaw_crc32("MOD_PROP"))
    transform += bytes.fromhex(
        "03040000803f040c000000000000000000000000050c000000000000000000000000"
        "120c000000000000000000000000150c0000000000000000000000000b0100"
        "0c04000000000f04ffff3f002201ff1401ff2801012901002b0400000000"
        "060800000000000000000904000000002a01003201ff3304ffffffff340103"
        "3501003604000000003704000000003b0400000000")
    empty_slot = chunk(0, b"\x01\x05NONE\0\x00\x01\0\x02\x01\0")
    expected = chunk(0x44C,
        chunk(0x454, b"\x00\x08" + bytes(8) + b"\x01\x08" + bytes(8))
        + chunk(0x459, chunk(0x4B0, transform) + chunk(0x4B9, b"")
                + chunk(0x4BA, empty_slot * 77, container_bit=True), container_bit=True),
        container_bit=True)
    assert S.fresh_record("mod_prop", owner=3, abilities=(), behaviours=()) == expected


@pytest.mark.parametrize("index,name", list(enumerate(S.UNIT_ABILITY_ENUM))[1:76])
def test_each_registered_ability_occupies_its_enum_slot(index, name):
    slots = sheet(S.fresh_record("UNIT", owner=0, abilities=[name.lower(), "MOD_ABILITY"],
                                behaviours=[]))
    assert len(slots) == 77
    for i, (tid, word, body) in enumerate(slots):
        assert tid == 0 and not word & 0x80000000
        assert minis(body) == [(1, (name if i == index else "NONE").encode() + b"\0"),
                               (0, b"\0"), (2, b"\0")]


def test_multiple_abilities_and_reserved_slots():
    slots = sheet(S.fresh_record("UNIT", owner=0, abilities=S.UNIT_ABILITY_ENUM,
                                behaviours=[]))
    assert [minis(body)[0][1] for _, _, body in slots] == [
        name.encode() + b"\0" for name in S.UNIT_ABILITY_ENUM]
    assert len(S.UNIT_ABILITY_ENUM) == 77
    assert S.UNIT_ABILITY_ENUM[0] == S.UNIT_ABILITY_ENUM[76] == "NONE"


@pytest.mark.parametrize("enabled", list(itertools.product((False, True), repeat=3)))
def test_optional_leaves_and_order(enabled):
    names = ("MARKER", "HINT", "TACTICAL_BUILD_OBJECTS")
    ids = (0x46E, 0x482, 0x476)
    raw = S.fresh_record("PROP", owner=0, abilities=[],
                         behaviours=[name.lower() for name, on in zip(names, enabled) if on])
    children = chunks(chunks(raw)[0][2])
    assert [tid for tid, _, _ in children] == [0x454, 0x459] + [
        tid for tid, on in zip(ids, enabled) if on]
    for tid, word, body in children[2:]:
        assert word & 0x80000000
        if tid == 0x476:
            inner = chunks(body)
            assert len(inner) == 1 and inner[0][:2] == (1, 47)
            assert minis(inner[0][2]) == [
                (0, bytes(8)), (1, bytes(8)), (2, bytes(4)), (3, b"\xff" * 4),
                (4, b"\0"), (5, bytes(4)), (6, bytes(4))]
        else:
            assert chunks(body) == [(0, 3, b"\x01\x01\0")]
    ted, _ = T.parse_record(raw)
    assert ted.to_bytes(use_cache=False)[24:] == raw
    assert T.normalize_record(raw) == raw


def test_owner_load_order_beats_affiliation_order_and_neutral_fallback():
    defs = definitions('<Prop Name="SKIRMISH_BUILD_PAD"><Affiliation>Neutral, Rebel</Affiliation>'
                       '</Prop><Prop Name="OTHER"><Affiliation>ModFaction</Affiliation></Prop>')
    factions = ["Rebel", "Empire", "Pirates", "Neutral"]
    assert S.type_facts(defs, factions, "skirmish_build_pad", "land").owner == 0
    assert S.type_facts(defs, factions, "OTHER", "space").owner == 3
    assert S.type_facts(defs, list(reversed(factions)), "SKIRMISH_BUILD_PAD", "land").owner == 0


def test_repeated_tags_use_last_occurrence_within_nearest_definition():
    # Installed SKIRMISH_BUILD_PAD repeats Affiliation; its mint gets Rebel 0.
    defs = definitions('''<Prop Name="PAD"><Affiliation>Neutral</Affiliation>
        <Affiliation>Neutral, Rebel, Empire</Affiliation><Behavior>MARKER</Behavior>
        <Behavior>HINT</Behavior></Prop>''')
    facts = S.type_facts(defs, ["Rebel", "Empire", "Neutral"], "PAD", "land")
    assert facts.owner == 0 and facts.behaviours == {"HINT"}


def test_inheritance_resolves_each_tag_and_reports_unknown_abilities():
    defs = definitions('''
      <Unit Name="BASE"><Behavior>Marker, HINT</Behavior><LandBehavior>LAND_ONLY</LandBehavior>
        <SpaceBehavior>SPACE_ONLY</SpaceBehavior><Affiliation>Empire</Affiliation>
        <Unit_Abilities_Data><Unit_Ability><Type>DEFEND</Type></Unit_Ability></Unit_Abilities_Data></Unit>
      <Unit Name="MID"><Variant_Of_Existing_Type>base</Variant_Of_Existing_Type>
        <LandBehavior>TACTICAL_BUILD_OBJECTS</LandBehavior>
        <Unit_Abilities_Data><Unit_Ability><Type>sprint</Type></Unit_Ability>
        <Unit_Ability><Type>MOD_POWER</Type></Unit_Ability></Unit_Abilities_Data></Unit>
      <Unit Name="CHILD"><Variant_Of_Existing_Type>mid</Variant_Of_Existing_Type>
        <Behavior>HINT</Behavior></Unit>
      <Unit Name="EMPTY"><Variant_Of_Existing_Type>child</Variant_Of_Existing_Type>
        <Behavior/><Unit_Abilities_Data/><Affiliation/></Unit>''')
    factions = ["Rebel", "Empire", "Neutral"]
    facts = S.type_facts(defs, factions, "child", "land")
    assert facts.name == "CHILD" and facts.owner == 1
    assert facts.abilities == {"SPRINT"} and facts.unknown_abilities == {"MOD_POWER"}
    assert facts.behaviours == {"HINT", "TACTICAL_BUILD_OBJECTS"}
    assert S.type_facts(defs, factions, "CHILD", "space").behaviours == {"HINT", "SPACE_ONLY"}
    empty = S.type_facts(defs, factions, "EMPTY", "land")
    assert empty.abilities == empty.unknown_abilities == frozenset()
    assert empty.behaviours == {"TACTICAL_BUILD_OBJECTS"} and empty.owner == 2


def test_cycles_are_errors_even_when_child_defines_all_tags():
    defs = definitions('<Unit Name="A"><Variant_Of_Existing_Type>B</Variant_Of_Existing_Type>'
                       '<Behavior/><Affiliation>Neutral</Affiliation><Unit_Abilities_Data/></Unit>'
                       '<Unit Name="B"><Variant_Of_Existing_Type>A</Variant_Of_Existing_Type></Unit>')
    with pytest.raises(ValueError, match="cycle"):
        S.type_facts(defs, ["Neutral"], "A", "land")


@pytest.mark.parametrize("name,team", [("SKIRMISH_BUILD_PAD", True), ("HUTT_BUILD_PAD", False),
                                      ("MOD_PROP", False)])
def test_template_and_team_entry(name, team):
    defs = definitions(f'<Prop Name="{name}"><Behavior>MARKER</Behavior></Prop>')
    facts = S.type_facts(defs, ["Neutral"], name.lower(), "space")
    template = S.fresh_template(defs, ["Neutral"], name.lower(), "space")
    assert facts.team_entry is team and template.team_entry is team
    assert template.type_name == name and template.kind == "space"
    assert template.record_bytes == S.fresh_record(name, owner=0, abilities=[], behaviours=["MARKER"])


def test_loaders_use_virtual_readers_and_faction_file_order():
    files = {
        "DATA/XML/ONE.XML": b'<Objects><Prop Name="a"><Behavior>Marker</Behavior></Prop></Objects>',
        "DATA/XML/TWO.XML": b'<Objects><Prop name="A"><Behavior>Hint</Behavior></Prop></Objects>',
        "DATA/XML/FACTIONFILES.XML": b'<Faction_Files><File>F2.XML</File><File>DATA\\XML\\F1.XML</File></Faction_Files>',
        "DATA/XML/F2.XML": b'<Factions><Faction Name="Rebel"/><Faction Name="Empire"/></Factions>',
        "DATA/XML/F1.XML": b'<Factions><Faction Name="Neutral"/><Other Name="ignore"/></Factions>',
    }
    defs = S.load_definitions(files.__getitem__, lambda: ["DATA/XML/ONE.XML", "DATA/XML/TWO.XML"])
    factions = S.load_factions(files.__getitem__)
    assert factions == ["Rebel", "Empire", "Neutral"]
    # No GAMEOBJECTFILES.XML: every listed file counts and the first definition wins.
    assert S.type_facts(defs, factions, "A", "land").behaviours == {"MARKER"}


def prop(name, behaviour):
    return f'<Prop Name="{name}"><Behavior>{behaviour}</Behavior></Prop>'


def objects(*elements):
    return ("<Objects>" + "".join(elements) + "</Objects>").encode()


def registry(*entries):
    return ("<Game_Object_Files>" + "".join(f"<File>{entry}</File>" for entry in entries)
            + "<Comment>NOT_A_FILE.XML</Comment></Game_Object_Files>").encode()


def behaviour(defs, name):
    return defs[name].children[0].text


def test_definitions_follow_registry_order_and_first_registration_wins():
    files = {
        "DATA/XML/GAMEOBJECTFILES.XML": registry("Second.xml", "sub\\First.xml", "SECOND.XML"),
        "DATA/XML/SECOND.XML": objects(prop("Shared", "SECOND"), prop("OnlySecond", "S"),
                                       prop("shared", "SECOND_AGAIN")),
        "DATA/XML/SUB/FIRST.XML": objects(prop("SHARED", "FIRST"), prop("OnlyFirst", "F")),
        "DATA/XML/UNLISTED.XML": objects(prop("Shared", "UNLISTED"), prop("OnlyUnlisted", "U")),
    }
    listed = []

    def list_xml():
        listed.append(True)
        return sorted(files)

    defs = S.load_definitions(files.__getitem__, list_xml)
    assert set(defs) == {"SHARED", "ONLYSECOND", "ONLYFIRST"}
    assert behaviour(defs, "SHARED") == "SECOND"
    assert list(defs) == ["SHARED", "ONLYSECOND", "ONLYFIRST"]
    assert listed == []     # the registry decides; the listing is not consulted


def test_definitions_skip_registered_files_no_reader_supplies():
    files = {
        "DATA/XML/GAMEOBJECTFILES.XML": registry("Missing.xml", "Present.xml", "Gone.xml"),
        "DATA/XML/PRESENT.XML": objects(prop("A", "PRESENT")),
    }

    def read(path):
        if path == "DATA/XML/GONE.XML":
            raise FileNotFoundError(path)
        return files[path]

    defs = S.load_definitions(read, lambda: sorted(files))
    assert set(defs) == {"A"} and behaviour(defs, "A") == "PRESENT"


@pytest.mark.parametrize("missing", [KeyError, FileNotFoundError])
def test_definitions_fall_back_to_every_listed_file_first_wins(missing):
    files = {
        "DATA/XML/B.XML": objects(prop("Shared", "B"), prop("OnlyB", "B")),
        "DATA/XML/A.XML": objects(prop("Shared", "A")),
    }

    def read(path):
        if path not in files:
            raise missing(path)
        return files[path]

    defs = S.load_definitions(read, lambda: ["DATA/XML/B.XML", "DATA/XML/A.XML"])
    assert behaviour(defs, "SHARED") == "B" and set(defs) == {"SHARED", "ONLYB"}


def test_definitions_ignore_the_registry_when_asked():
    files = {
        "DATA/XML/GAMEOBJECTFILES.XML": registry("A.XML"),
        "DATA/XML/A.XML": objects(prop("Shared", "A")),
        "DATA/XML/B.XML": objects(prop("Shared", "B"), prop("OnlyB", "B")),
    }
    defs = S.load_definitions(files.__getitem__, lambda: ["DATA/XML/B.XML", "DATA/XML/A.XML"],
                              registry=None)
    assert behaviour(defs, "SHARED") == "B" and "ONLYB" in defs


def test_invalid_facts_fail_explicitly():
    defs = definitions('<Prop Name="A"/>')
    with pytest.raises(ValueError, match="kind"):
        S.type_facts(defs, ["Neutral"], "A", "orbit")
    with pytest.raises(ValueError, match="Neutral"):
        S.type_facts(defs, ["Empire"], "A", "land")
    with pytest.raises(KeyError):
        S.type_facts(defs, ["Neutral"], "MISSING", "land")
    defs = definitions('<Prop Name="A"><Variant_Of_Existing_Type>MISSING</Variant_Of_Existing_Type></Prop>')
    with pytest.raises(KeyError):
        S.type_facts(defs, ["Neutral"], "A", "land")


@pytest.mark.parametrize("category,tag,kind", [
    ("Prop", "Land_Model_Name", "land"),
    ("Squadron", "Squadron_Units", "space"),
    ("Company", "Company_Units", "land"),
    ("Unit", "Space_Model_Name", "space"),
])
def test_editor_offers_model_or_units_for_map_kind(category, tag, kind):
    defs = definitions(f'<{category} Name="A"><{tag}> asset </{tag}></{category}>')
    assert S.editor_offers(defs, "a", kind)
    assert not S.editor_offers(defs, "A", "space" if kind == "land" else "land")


def test_token_list_keeps_order_and_repeats_beside_the_set():
    text = " squad_trooper,Squad_Trooper  squad_officer,\n squad_trooper "
    assert S.token_list(text) == ("SQUAD_TROOPER", "SQUAD_TROOPER", "SQUAD_OFFICER", "SQUAD_TROOPER")
    assert S._tokens(text) == frozenset({"SQUAD_TROOPER", "SQUAD_OFFICER"})
    assert S.token_list("") == () and S.token_list(" , ") == ()


@pytest.mark.parametrize("false", ["NO", " false ", "0"])
def test_editor_placed_false_and_child_override(false):
    defs = definitions(f'''<Prop Name="BASE"><Land_Model_Name>model</Land_Model_Name>
        <Is_Editor_Placed>{false}</Is_Editor_Placed></Prop>
      <Prop Name="CHILD"><Variant_Of_Existing_Type>base</Variant_Of_Existing_Type></Prop>
      <Prop Name="YES"><Variant_Of_Existing_Type>child</Variant_Of_Existing_Type>
        <Is_Editor_Placed>yes</Is_Editor_Placed></Prop>''')
    assert not S.editor_offers(defs, "BASE", "land")
    assert not S.editor_offers(defs, "CHILD", "land")
    assert S.editor_offers(defs, "YES", "land")


@pytest.mark.parametrize("value", ["", "yes", "1", "other"])
def test_editor_placed_other_values_are_true(value):
    defs = definitions(f'''<Prop Name="A"><Land_Model_Name>model</Land_Model_Name>
        <Is_Editor_Placed>{value}</Is_Editor_Placed></Prop>''')
    assert S.editor_offers(defs, "A", "land")


@pytest.mark.parametrize("category", ["LandPrimarySkydome", "LandSecondarySkydome",
                                      "SpacePrimarySkydome", "SpaceSecondarySkydome"])
def test_editor_hides_skydomes_using_own_category(category):
    defs = definitions(f'''<{category} Name="BASE"><Land_Model_Name>model</Land_Model_Name>
        <Space_Model_Name>model</Space_Model_Name></{category}>
      <Prop Name="CHILD"><Variant_Of_Existing_Type>base</Variant_Of_Existing_Type></Prop>''')
    for kind in ("land", "space"):
        assert not S.editor_offers(defs, "BASE", kind)
        assert S.editor_offers(defs, "CHILD", kind)


def test_editor_empty_child_and_repeated_tags_override():
    defs = definitions('''<Prop Name="BASE"><Land_Model_Name>model</Land_Model_Name></Prop>
      <Prop Name="EMPTY"><Variant_Of_Existing_Type>base</Variant_Of_Existing_Type>
        <Land_Model_Name> </Land_Model_Name></Prop>
      <Prop Name="REPEATED"><Variant_Of_Existing_Type>base</Variant_Of_Existing_Type>
        <Is_Editor_Placed>NO</Is_Editor_Placed><Is_Editor_Placed>YES</Is_Editor_Placed>
        <Land_Model_Name/><Land_Model_Name>model</Land_Model_Name></Prop>
      <Prop Name="LAST_EMPTY"><Variant_Of_Existing_Type>base</Variant_Of_Existing_Type>
        <Land_Model_Name>model</Land_Model_Name><Land_Model_Name/></Prop>''')
    assert not S.editor_offers(defs, "EMPTY", "land")
    assert S.editor_offers(defs, "REPEATED", "land")
    assert not S.editor_offers(defs, "LAST_EMPTY", "land")


def test_editor_invalid_inputs_and_full_chain_errors():
    defs = definitions('''<Prop Name="A"/>
      <Prop Name="MISSING_BASE"><Variant_Of_Existing_Type>missing</Variant_Of_Existing_Type>
        <Is_Editor_Placed>NO</Is_Editor_Placed></Prop>
      <Prop Name="CYCLE"><Variant_Of_Existing_Type>cycle</Variant_Of_Existing_Type>
        <Land_Model_Name>model</Land_Model_Name></Prop>''')
    with pytest.raises(ValueError, match="kind"):
        S.editor_offers(defs, "A", "orbit")
    for name in ("MISSING", "MISSING_BASE"):
        with pytest.raises(KeyError):
            S.editor_offers(defs, name, "land")
    with pytest.raises(ValueError, match="cycle"):
        S.editor_offers(defs, "CYCLE", "land")
