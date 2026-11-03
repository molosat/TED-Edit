"""Synthetic maps and catalogues for the Phase 7 M5 tests (gameplay markers,
balance and Check map): real records with owners, build-pad leaves, a
num_players header, playable bounds and a passability plane."""
import struct
from pathlib import Path

import numpy as np

from tededit import kernel
from tededit.document import MapDocument
from tededit.templates import TemplateProvider, XmlCatalogue
from test_document_save import fx

FACTIONS = ["Rebel", "Empire", "Neutral"]

TYPES_XML = b"""<?xml version="1.0"?>
<GameObjectFiles>
  <Marker Name="Team_00_Base_Position_Marker"><Behavior>MARKER</Behavior></Marker>
  <Marker Name="Team_01_Base_Position_Marker"><Behavior>MARKER</Behavior></Marker>
  <Marker Name="Team_02_Base_Position_Marker"><Behavior>MARKER</Behavior></Marker>
  <Marker Name="Team_03_Base_Position_Marker"><Behavior>MARKER</Behavior></Marker>
  <Marker Name="Team_00_Spawn_Point_Marker"><Behavior>MARKER</Behavior></Marker>
  <Marker Name="Team_01_Spawn_Point_Marker"><Behavior>MARKER</Behavior></Marker>
  <Marker Name="Reinforcement_Point_Plus2_Cap"><Behavior>MARKER</Behavior></Marker>
  <Marker Name="Team_00_Reinforcement_Point_Plus2_Cap"><Behavior>MARKER</Behavior></Marker>
  <GroundBuildable Name="Skirmish_Build_Pad">
    <Behavior>TACTICAL_BUILD_OBJECTS</Behavior>
  </GroundBuildable>
  <GroundBuildable Name="Bunker_Pad">
    <Behavior>TACTICAL_BUILD_OBJECTS</Behavior>
  </GroundBuildable>
  <GroundStructure Name="Garrison_Bunker_Capturable">
    <LandBehavior>CAPTURE_POINT, GARRISON</LandBehavior>
  </GroundStructure>
  <Props Name="Prop_Rock"><LandBehavior>LAND_OBSTACLE</LandBehavior></Props>
  <Props Name="Prop_Raised"><Layer_Z_Adjust>30</Layer_Z_Adjust></Props>
</GameObjectFiles>"""


def crc(name):
    return kernel.import_kernel_module("crc").eaw_crc32(name)


def record(objectid, name, position, *, owner=None, rotation=(0., 0., 0.), pad=False, type_crc=None):
    """A 0x44C record of ``name`` (or ``type_crc``) with an optional owner
    mini (0x02) and an empty build-pad leaf (0x476/c:1)."""
    f32x3 = lambda v: struct.pack("<3f", *v)   # noqa: E731
    minis = (fx.mini(0x00, struct.pack("<I", objectid))
             + fx.mini(0x01, struct.pack("<I", crc(name) if type_crc is None else type_crc))
             + fx.mini(0x04, f32x3(position)) + fx.mini(0x05, f32x3(rotation))
             + fx.mini(0x12, f32x3(rotation)) + fx.mini(0x15, f32x3(position))
             + fx.mini(0x06, b"\0" * 8) + fx.mini(0x36, b"\0" * 4) + fx.mini(0x37, b"\0" * 4)
             + fx.mini(0x3B, b"\0" * 4))
    if owner is not None:
        minis += fx.mini(0x02, struct.pack("<I", owner)) + fx.mini(0x03, struct.pack("<f", 1.0))
    body = (fx.chunk(0x454, fx.mini(0, b"\0" * 8) + fx.mini(1, b"\0" * 8))
            + fx.chunk(0x459, fx.chunk(0x4B0, minis), container_bit=True))
    if pad:
        synth = kernel.import_kernel_module("ted_object_synth")
        leaf = synth._chunk(1, synth._BUILD_BODY)
        body += fx.chunk_with_word(0x476, 0x80000000 | len(leaf), leaf)
    return fx.chunk(0x44C, body, container_bit=True)


def gameplay_map(objects=(), *, size=33, num_players=2, bounds=((20., 20.), (620., 620.)),
                 codes=None, heights=None, path="gameplay.ted", lighting=False, camera=None, camera_yaw=0.):
    """A land map with ``objects`` (record bytes), a header carrying
    num_players (None leaves the mini out), playable bounds and a
    passability plane ``codes`` [iy, ix] (all Clear by default).
    ``lighting`` adds what a save's lighting bake reads (the water and sun
    minis, as test_document_save's lit maps carry). ``camera`` (x, y, z)
    adds the stored map camera (c:1/c:10C) with that target and
    ``camera_yaw``."""
    width = height = size
    heights = np.zeros((height, width), dtype=np.int16) if heights is None else np.asarray(heights, np.int16)
    codes = np.ones((height, width), dtype=np.uint32) if codes is None else np.asarray(codes, np.uint32)
    cells = (heights.astype(np.int64) & 0xffff).ravel().tolist()
    layers = fx.layer_list(fx.retail_like_names())
    passability = fx.passability_chunk(codes.T.ravel().tolist())     # storage order ix * height + iy
    extra = passability
    if lighting:
        props = b"".join((
            fx.mini(0, struct.pack("<I", width)), fx.mini(1, struct.pack("<I", height)),
            fx.mini(0x16, struct.pack("<I", 0)), fx.mini(0x15, struct.pack("<f", 0)), fx.mini(0x11, b"\x00"),
        ))
        grid = fx.chunk(0x101, fx.chunk(0, props) + layers + fx.chunk(5, struct.pack(f"<{len(cells)}I", *cells)))
        extra += fx.chunk(0x100, fx.chunk(4, fx.chunk(6, fx.mini(0x0B, struct.pack("<f", np.pi / 2))
                                                     + fx.mini(0x08, struct.pack("<f", 0))))
                          + fx.chunk(8, fx.mini(0x25, struct.pack("<I", 0))))
    else:
        grid = fx.height_grid(width, height, cells=cells, layers=layers)
    if bounds is not None:
        extra += fx.land_bounds((*bounds[0], 0.), (*bounds[1], 0.))
    if camera is not None:
        extra += fx.chunk(0x10C, fx.camera_stream(target=camera, pitch=40., yaw=camera_yaw, distance=300.))
    obj_list = fx.chunk(0x01, b"".join(objects), container_bit=True)
    object_chunk = fx.chunk(0x102, fx.chunk(0x00, b"") + obj_list + fx.chunk(0x08, b""), container_bit=True)
    header = fx.canvas_header((0x01, 0x02) if num_players is not None else (0x01,), kind=1,
                              num_players=num_players or 0)
    raw = fx.file(header, fx.chunk(0x01, grid + extra + object_chunk, container_bit=True))
    return MapDocument.from_bytes(raw, Path(path))


def catalogue(xml=TYPES_XML, factions=FACTIONS):
    synth = kernel.import_kernel_module("ted_object_synth")
    definitions = synth.load_definitions(lambda path: xml, lambda: ["DATA/XML/OBJECTS.XML"], registry=None)
    return XmlCatalogue(definitions, list(factions), tuple(definitions), {"land": (), "space": ()})


def provider_for(document, *, xml=True, names=()):
    """A provider naming the map's types; ``xml`` adds the catalogue
    (behaviours and factions)."""
    table = {crc(n): n for n in names}
    provider = TemplateProvider(document, table)
    if xml:
        provider.xml = catalogue()
    return provider


# M9 (space maps): the E12 markers, starbases and pads, the E10 rocks,
# fields, junk and nebulae and the E11 backdrops, with the shipped tags
# (the design notes), plus the odd types the "unknown
# means don't touch" cases need.
def _prop(name, radius, depth, *, impassable=None, field=None, nebula=None, ion=None, behaviour="SPACE_OBSTACLE, IDLE"):
    tags = f"<Behavior>{behaviour}</Behavior>"
    for tag, value in (("Is_Impassable_Asteroid", impassable), ("Is_Asteroid_Field", field),
                       ("Is_Nebula", nebula), ("Is_Ion_Storm", ion)):
        if value is not None:
            tags += f"<{tag}>{value}</{tag}>"
    tags += f"<Space_Obstacle_Radius>{radius}</Space_Obstacle_Radius><Layer_Z_Adjust>{depth}</Layer_Z_Adjust>"
    return f'  <SpaceProp Name="{name}">{tags}</SpaceProp>\n'


_SPAWN = "<Text_ID>TEXT_SKIRMISH_PLAYER_SPAWN_POINT</Text_ID><Behavior>MARKER</Behavior>"
_PAD = "<Behavior>SPACE_OBSTACLE, TACTICAL_BUILD_OBJECTS, REVEAL, CAPTURE_POINT, HIDE_WHEN_FOGGED</Behavior>"
_BACKDROP = "<Behavior>IDLE, DUMMY_SPECIAL_WEAPON_SOURCE, DUMMY_TACTICAL_SUPER_WEAPON_TARGET</Behavior>"

SPACE_TYPES_XML = ("""<?xml version="1.0"?>
<GameObjectFiles>
""" + "".join(
    f'  <Marker Name="Team_{team:02d}_Base_Position_Marker"><Behavior>MARKER</Behavior></Marker>\n'
    f'  <Marker Name="Team_{team:02d}_Spawn_Point_Marker">{_SPAWN}</Marker>\n'
    f'  <SpaceStructure Name="Team_{team:02d}_Space_Station"><Behavior>MARKER</Behavior></SpaceStructure>\n'
    for team in range(4)) + "".join(
    f'  <Marker Name="Player_{player}_Spawn_Point_Marker">{_SPAWN}</Marker>\n' for player in range(4)) + f"""\
  <Marker Name="Attacker Entry Position"><Behavior>MARKER, HINT</Behavior></Marker>
  <Marker Name="Defending Forces Position"><Behavior>MARKER, HINT</Behavior></Marker>
  <Marker Name="Space Station Position"><Behavior>MARKER</Behavior></Marker>
  <Marker Name="Orbital Special Structure Position"><Behavior>MARKER</Behavior></Marker>
  <Marker Name="Death_Star_Position"><Behavior>MARKER</Behavior><In_Background>Yes</In_Background><Scale_Factor>2.0</Scale_Factor></Marker>
  <Marker Name="Reinforcement_Point"><Behavior>MARKER</Behavior></Marker>
  <StarBase Name="Skirmish_Rebel_Star_Base_1"><Behavior>DUMMY_STARBASE</Behavior></StarBase>
  <StarBase Name="Skirmish_Empire_Star_Base_1"><Behavior>DUMMY_STARBASE</Behavior></StarBase>
  <StarBase Name="Skirmish_Underworld_Star_Base_1"><Behavior>DUMMY_STARBASE</Behavior></StarBase>
  <StarBase Name="Skirmish_Rebel_Star_Base_2"><Behavior>DUMMY_STARBASE</Behavior></StarBase>
  <SpaceBuildable Name="Mineral_Extractor_Pad"><Text_ID>TEXT_ASTEROID_MINING_FACILITY</Text_ID>{_PAD}</SpaceBuildable>
  <SpaceBuildable Name="Mod_Mining_Rig"><Text_ID>TEXT_ASTEROID_MINING_FACILITY</Text_ID></SpaceBuildable>
  <SpaceBuildable Name="Defense_Satellite_Laser_Pad">{_PAD}</SpaceBuildable>
  <SpaceBuildable Name="N_Remote_Sensor_Pod"><Behavior>REVEAL, CAPTURE_POINT</Behavior></SpaceBuildable>
""" + "".join((
    _prop("Asteroid Small", 30, "-20.0", impassable="true"),
    _prop("Asteroid Medium", 60, "-60.0", impassable="true"),
    _prop("Asteroid Large", 90, "-135.0", impassable="true"),
    _prop("Asteroid Huge", 280, "-140.0", impassable="true"),
    _prop("Asteroid Field Small", 300, "-100.0", field="Yes"),
    _prop("Asteroid Field Medium", 500, "-100.0", field="Yes"),
    _prop("Asteroid Field Large", 700, "-100.0", field="Yes", behaviour="SPACE_OBSTACLE, IDLE, UNIT_AI"),
    _prop("Fake Asteroid Field Large_NonPassable", 700, "-100.0", impassable="Yes"),
    _prop("Space_Junk_Small", 250, "-100", field="Yes", behaviour="SPACE_OBSTACLE, IDLE, UNIT_AI"),
    _prop("Space_Junk_Medium", 450, "-100", field="Yes", behaviour="SPACE_OBSTACLE, IDLE, UNIT_AI"),
    _prop("Space_Junk_Large", 600, "-100", field="Yes", behaviour="SPACE_OBSTACLE, IDLE, UNIT_AI"),
    *(_prop(f"Nebula {size}", radius, "-100.0", field="No", nebula="Yes", ion="No")
      for size, radius in (("Small", 135), ("Medium", 570), ("Large", 630), ("Huge", 800), ("Friggin Huge", 2800))),
    *(_prop(f"Nebula {size} Ion", radius, "-100.0", field="No", nebula="Yes", ion=ion)
      for size, radius, ion in (("Small", 135, "Yes"), ("Medium", 570, "Yes"), ("Large", 630, "Yes"),
                                ("Huge", 800, "Yes"), ("Friggin Huge", 2800, "No"))),
    _prop("Odd_Flag_Rock", 100, "-20.0", impassable="Maybe"),
    # The other flag spellings and the unusable radii (Review Focus 4).
    _prop("Flag_Digit_Rock", 40, "-20.0", impassable=" 1 ", field="0"),
    _prop("Flag_Word_Rock", 40, "-20.0", impassable="False", field="TRUE"),
    _prop("Radius_Word_Rock", "abc", "-20.0", impassable="Yes"),
    _prop("Radius_Negative_Rock", "-5", "-20.0", impassable="Yes"),
    _prop("Radius_Word_Nebula", "abc", "-100.0", field="No", nebula="Yes"),
)) + f"""\
  <SpaceProp Name="Space_Junk_Large_NO_Collision"><Variant_Of_Existing_Type>Space_Junk_Large</Variant_Of_Existing_Type><Behavior>IDLE</Behavior><Is_Asteroid_Field>No</Is_Asteroid_Field><Space_Obstacle_Radius>0</Space_Obstacle_Radius></SpaceProp>
  <SpaceProp Name="Alderaan_Backdrop_Large">{_BACKDROP}<Is_Decoration>No</Is_Decoration><In_Background>Yes</In_Background><Scale_Factor>500.0</Scale_Factor><Layer_Z_Adjust>-2500.0</Layer_Z_Adjust></SpaceProp>
  <SpaceProp Name="Coruscant_Backdrop">{_BACKDROP}<Is_Decoration>No</Is_Decoration><In_Background>Yes</In_Background><Scale_Factor>75.0</Scale_Factor><Layer_Z_Adjust>-1300.0</Layer_Z_Adjust></SpaceProp>
  <SpaceProp Name="Moon_Small"><Behavior>IDLE</Behavior><Is_Decoration>Yes</Is_Decoration><In_Background>Yes</In_Background><Scale_Factor>150.0</Scale_Factor><Layer_Z_Adjust>-2500.0</Layer_Z_Adjust></SpaceProp>
  <SpaceProp Name="Black_hole"><Is_Decoration>Yes</Is_Decoration><In_Background>Yes</In_Background><Scale_Factor>7.0</Scale_Factor><Layer_Z_Adjust>-2000</Layer_Z_Adjust></SpaceProp>
  <SpaceProp Name="Death_Star_Chunks"><Behavior>SPACE_OBSTACLE, IDLE</Behavior><Is_Impassable_Asteroid>true</Is_Impassable_Asteroid><In_Background>Yes</In_Background><Space_Obstacle_Radius>1600</Space_Obstacle_Radius><Scale_Factor>1.0</Scale_Factor><Layer_Z_Adjust>-2500.0</Layer_Z_Adjust></SpaceProp>
</GameObjectFiles>""").encode("utf-8")


def space_catalogue(xml=SPACE_TYPES_XML, factions=FACTIONS):
    return catalogue(xml, factions)


def space_type_names():
    """Every type name SPACE_TYPES_XML defines (upper case, as the catalogue keys them)."""
    return tuple(space_catalogue().definitions)


def space_provider_for(document, *, xml=True):
    """A provider for a space map. With ``xml`` the space catalogue names
    the types and gives their behaviours, Text_IDs and factions; without it
    only the names are known (as a map's own templates give them), so only
    the name and build-pad rules can apply."""
    if xml:
        provider = TemplateProvider(document, {})
        provider.xml = space_catalogue()
        return provider
    return TemplateProvider(document, {crc(name): name for name in space_type_names()})


def space_gameplay_map(objects=(), *, num_players=2, bounds=((-2000., -2000.), (2000., 2000.)),
                       extent=(5000., 5000.), path="space.ted"):
    """A space map holding ``objects`` (record bytes): a header with
    num_players (None leaves the mini out) and the world dims ``extent``,
    and c:1/c:103 with the outer pair (half the extent) and the playable
    corners ``bounds`` in minis 7 and 8, as fx.space_bounds writes them
    (``bounds=None`` leaves the corners out)."""
    width, height = extent
    header = fx.mini(0x01, struct.pack("<I", 2))
    if num_players is not None:
        header += fx.mini(0x02, struct.pack("<I", num_players))
    header += fx.mini(0x10, struct.pack("<f", width)) + fx.mini(0x11, struct.pack("<f", height))
    ox, oy = width / 2.0, height / 2.0
    corners = fx.mini(0x04, struct.pack("<3f", -ox, -oy, -5000.0)) + fx.mini(0x05, struct.pack("<3f", ox, oy, 5000.0))
    if bounds is not None:
        (x0, y0), (x1, y1) = bounds
        corners += fx.mini(0x07, struct.pack("<3f", x0, y0, 0.0)) + fx.mini(0x08, struct.pack("<3f", x1, y1, 0.0))
    raw = fx.space_map(*objects, dims=extent, bounds=fx.chunk(0x103, corners))
    # fx.space_map's header carries the kind and dims only: swap in one with num_players.
    old = fx.space_header(2, extent)
    assert raw.startswith(old)
    raw = fx.properties_chunk(header) + raw[len(old):]
    return MapDocument.from_bytes(raw, Path(path))
