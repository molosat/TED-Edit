"""Phase 8 M9 verification criteria: a type's space facts and the layer depth (X9, E10, E11).

One reader (`space_props.read`) gives a type's background, obstacle, radius,
asteroid flags and Scale_Factor; `hazard` is the one blocking / damaging /
unknown classifier; `layer_depth` and `field_z` are the one Layer_Z_Adjust
path for a space z (Decision 2). An unparseable flag or radius is unknown,
never guessed (Review Focus 4)."""
import numpy as np
import pytest

from tededit import gameplay, object_fields, space_props, templates
from tededit.space_props import SpaceProps, field_z, hazard, layer_depth, read
from gameplay_helpers import crc, record, space_catalogue, space_gameplay_map, space_provider_for


@pytest.fixture(scope="module")
def cat():
    return space_catalogue()


# name: (in_background, obstacle, radius, impassable, field, scale_factor, layer_z_adjust)
READ_TABLE = {
    "Asteroid Huge": (False, True, 280.0, True, False, None, -140.0),
    "Asteroid Small": (False, True, 30.0, True, False, None, -20.0),
    "Asteroid Field Large": (False, True, 700.0, False, True, None, -100.0),
    "Space_Junk_Large": (False, True, 600.0, False, True, None, -100.0),
    "Space_Junk_Large_NO_Collision": (False, False, 0.0, False, False, None, -100.0),
    "Nebula Large": (False, True, 630.0, False, False, None, -100.0),
    "Alderaan_Backdrop_Large": (True, False, None, False, False, 500.0, -2500.0),
    "Moon_Small": (True, False, None, False, False, 150.0, -2500.0),
    "Death_Star_Chunks": (True, True, 1600.0, True, False, 1.0, -2500.0),
    "Death_Star_Position": (True, False, None, False, False, 2.0, 0.0),
    "Team_00_Spawn_Point_Marker": (False, False, None, False, False, None, 0.0),
}


@pytest.mark.parametrize("name", READ_TABLE)
def test_read_table(cat, name):
    props = read(cat, name)
    assert isinstance(props, SpaceProps)
    got = (props.in_background, props.obstacle, props.radius, props.impassable, props.field,
           props.scale_factor, props.layer_z_adjust)
    assert got == READ_TABLE[name]
    assert read(cat, name.upper()) == props == read(cat, name.lower())


def test_read_decoration_and_unknown_type(cat):
    assert read(cat, "Moon_Small").decoration is True
    assert read(cat, "Alderaan_Backdrop_Large").decoration is False
    assert read(cat, "Asteroid Huge").decoration is False          # no tag
    assert read(cat, "Not_A_Space_Type") is None                    # not in the catalogue
    assert templates.layer_z_adjust(cat, "Not_A_Space_Type") is None


# Review Focus 4: every flag spelling parses, anything else is unknown (None).
FLAG_TABLE = [
    ("Asteroid Small", "impassable", True),             # true
    ("Fake Asteroid Field Large_NonPassable", "impassable", True),   # Yes
    ("Flag_Digit_Rock", "impassable", True),            # " 1 " (stripped)
    ("Flag_Digit_Rock", "field", False),                # 0
    ("Flag_Word_Rock", "impassable", False),            # False
    ("Flag_Word_Rock", "field", True),                  # TRUE (casefold)
    ("Nebula Large", "field", False),                   # No
    ("Odd_Flag_Rock", "impassable", None),              # Maybe: unknown
    ("Odd_Flag_Rock", "field", False),                  # missing tag
    ("Asteroid Huge", "in_background", False),          # missing tag
    ("Death_Star_Position", "in_background", True),     # Yes
    ("Radius_Word_Rock", "radius", None),               # abc
    ("Radius_Negative_Rock", "radius", None),           # -5
    ("Radius_Word_Rock", "radius_unreadable", True),
    ("Radius_Negative_Rock", "radius_unreadable", True),
    ("Alderaan_Backdrop_Large", "radius_unreadable", False),   # no radius tag: not unreadable
    ("Asteroid Huge", "radius_unreadable", False),
    ("Space_Junk_Large_NO_Collision", "radius", 0.0),   # 0 is a radius
    ("Asteroid Huge", "scale_factor", None),            # missing tag
]


@pytest.mark.parametrize("name,attribute,expected", FLAG_TABLE)
def test_flags_parse_or_are_unknown(cat, name, attribute, expected):
    assert getattr(read(cat, name), attribute) == expected
    if expected is None:
        assert getattr(read(cat, name), attribute) is None


def test_flag_parser_spellings():
    flag = space_props._flag
    for text in ("Yes", "true", "1", " YES ", "True"):
        assert flag(text) is True
    for text in ("No", "False", "0", " no "):
        assert flag(text) is False
    for text in ("Maybe", "", "2", "yes please"):
        assert flag(text) is None


HAZARD_TABLE = [
    ("Asteroid Small", "blocking"),
    ("Fake Asteroid Field Large_NonPassable", "blocking"),
    ("Asteroid Field Large", "damaging"),
    ("Space_Junk_Large", "damaging"),
    ("Space_Junk_Large_NO_Collision", None),      # radius 0
    ("Nebula Large", None),
    ("Nebula Large Ion", None),
    ("Odd_Flag_Rock", "unknown"),
    ("Radius_Word_Rock", "unknown"),              # impassable, radius abc: unknown, never clear
    ("Radius_Negative_Rock", "unknown"),          # impassable, radius -5
    ("Radius_Word_Nebula", None),                 # radius abc, both flags False
    ("Alderaan_Backdrop_Large", None),
    (None, None),                                 # no props
]


@pytest.mark.parametrize("name,expected", HAZARD_TABLE)
def test_hazard_kinds(cat, name, expected):
    props = None if name is None else read(cat, name)
    assert hazard(props) == expected


@pytest.mark.parametrize("radius,unreadable,impassable,field,expected", [
    (100.0, False, False, None, "unknown"),     # an unparseable Is_Asteroid_Field
    (100.0, False, True, None, "unknown"),      # either flag unknown is unknown
    (0.0, False, True, False, None),            # a flagged rock with radius 0 never flags
    (0.0, False, None, None, None),
    (None, False, True, True, None),            # no radius tag at all
    (None, True, True, False, "unknown"),       # unreadable radius on an impassable rock
    (None, True, False, True, "unknown"),       # ... on a field
    (None, True, None, False, "unknown"),       # ... with an unknown flag
    (None, True, False, False, None),           # ... with both flags False
    (100.0, False, True, True, "blocking"),     # impassable wins over the field flag
])
def test_hazard_edges(radius, unreadable, impassable, field, expected):
    props = SpaceProps(False, True, radius, impassable, field, False, None, 0.0, unreadable)
    assert hazard(props) == expected


def test_layer_depth_is_the_documents_reader():
    doc = space_gameplay_map()
    calls = []

    def recorder(type_crc):
        calls.append(type_crc)
        return -42.5

    doc.layer_z_adjust = recorder
    assert layer_depth(doc, 1234) == -42.5
    assert calls == [1234]
    doc.layer_z_adjust = lambda type_crc: None
    assert layer_depth(doc, 1234) is None
    assert field_z(-20.0, 0.1) == float(np.float32(-19.9))
    assert type(field_z(-20.0, 0.1)) is float


def test_vertical_offset_agrees_on_space(cat):
    name = "Asteroid Huge"
    doc = space_gameplay_map([record(7, name, (100., 200., -190.))])
    names = {crc(name): name}
    doc.layer_z_adjust = lambda type_crc: templates.layer_z_adjust(cat, names[type_crc])
    obj = doc.object(7)
    type_crc = obj.type_crc
    assert layer_depth(doc, type_crc) == -140.0
    assert object_fields.stored_value(obj, object_fields.field_for("vertical_offset"), doc) == -50.0
    assert field_z(layer_depth(doc, type_crc), -50.0) == float(obj.position[2]) == -190.0


def test_type_table_space_cached_per_crc(cat, monkeypatch):
    doc = space_gameplay_map()
    provider = space_provider_for(doc)
    reads = []
    original = space_props.read

    def counting(catalogue, name):
        reads.append(name)
        return original(catalogue, name)

    monkeypatch.setattr(space_props, "read", counting)
    table = gameplay.TypeTable(provider, "space")
    huge, small = crc("Asteroid Huge"), crc("Asteroid Small")
    first = table.space(huge)
    assert first == original(cat, "Asteroid Huge")
    assert table.space(huge) is first
    assert table.space(small).radius == 30.0
    table.space(small)
    assert [name.upper() for name in reads] == ["ASTEROID HUGE", "ASTEROID SMALL"]
    assert table.space(0xDEADBEEF) is None                     # an unnamed type
    # Another catalogue state is another table: it reads again.
    again = gameplay.TypeTable(space_provider_for(doc), "space")
    assert again.space(huge) == first
    assert len(reads) == 3


def test_type_table_space_without_xml():
    doc = space_gameplay_map()
    table = gameplay.TypeTable(space_provider_for(doc, xml=False), "space")
    assert table.space(crc("Asteroid Huge")) is None           # named, but no game XML


@pytest.mark.parametrize("text,expected", [
    ("280", 280.0), (" 1.5e2 ", 150.0), ("-20.0", -20.0), ("+3", 3.0), (".5", 0.5), ("7.", 7.0),
    ("1_000", None), ("nan", None), ("inf", None), ("-Infinity", None), ("abc", None), ("", None),
    ("0x10", None), ("1e", None),
])
def test_number_is_a_plain_decimal(text, expected):
    assert space_props._number(text) == expected


ODD_XML = b"""<?xml version="1.0"?>
<GameObjectFiles>
  <SpaceProp Name="Underscore_Rock"><Behavior>SPACE_OBSTACLE</Behavior><Is_Impassable_Asteroid>Yes</Is_Impassable_Asteroid><Space_Obstacle_Radius>1_000</Space_Obstacle_Radius><Scale_Factor>1_0</Scale_Factor></SpaceProp>
  <SpaceProp Name="NaN_Depth_Rock"><Layer_Z_Adjust>nan</Layer_Z_Adjust></SpaceProp>
  <SpaceProp Name="Inf_Depth_Rock"><Layer_Z_Adjust>-inf</Layer_Z_Adjust></SpaceProp>
  <SpaceProp Name="Word_Depth_Rock"><Layer_Z_Adjust>deep</Layer_Z_Adjust></SpaceProp>
  <SpaceProp Name="Underscore_Depth_Rock"><Layer_Z_Adjust>1_0</Layer_Z_Adjust></SpaceProp>
  <SpaceProp Name="Plain_Depth_Rock"><Layer_Z_Adjust> -2.5e3 </Layer_Z_Adjust></SpaceProp>
</GameObjectFiles>"""


def test_odd_numbers_are_unknown():
    from gameplay_helpers import catalogue
    odd = catalogue(ODD_XML)
    props = read(odd, "Underscore_Rock")
    assert props.radius is None and props.radius_unreadable and props.scale_factor is None
    assert hazard(props) == "unknown"
    # A non-finite Layer_Z_Adjust is one the catalogue cannot give (None), so
    # the type's space facts are unknown; so is unparseable text or a
    # number that is not a plain decimal (step-3 row 30: never guessed as 0).
    assert templates.layer_z_adjust(odd, "NaN_Depth_Rock") is None
    assert templates.layer_z_adjust(odd, "Inf_Depth_Rock") is None
    assert templates.layer_z_adjust(odd, "Word_Depth_Rock") is None
    assert templates.layer_z_adjust(odd, "Underscore_Depth_Rock") is None
    assert templates.layer_z_adjust(odd, "Plain_Depth_Rock") == -2.5e3
    for name in ("NaN_Depth_Rock", "Inf_Depth_Rock", "Word_Depth_Rock", "Underscore_Depth_Rock"):
        assert read(odd, name) is None
