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
  <GroundBuildable Name="Skirmish_Build_Pad">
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
                 codes=None, heights=None, path="gameplay.ted", lighting=False):
    """A land map with ``objects`` (record bytes), a header carrying
    num_players (None leaves the mini out), playable bounds and a
    passability plane ``codes`` [iy, ix] (all Clear by default).
    ``lighting`` adds what a save's lighting bake reads (the water and sun
    minis, as test_document_save's lit maps carry)."""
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
    obj_list = fx.chunk(0x01, b"".join(objects), container_bit=True)
    object_chunk = fx.chunk(0x102, fx.chunk(0x00, b"") + obj_list + fx.chunk(0x08, b""), container_bit=True)
    header = fx.canvas_header((0x01, 0x02) if num_players is not None else (0x01,), kind=1,
                              num_players=num_players or 0)
    raw = fx.file(header, fx.chunk(0x01, grid + extra + object_chunk, container_bit=True))
    return MapDocument.from_bytes(raw, Path(path))


def catalogue(xml=TYPES_XML, factions=FACTIONS):
    synth = kernel.import_kernel_module("ted_object_synth")
    definitions = synth.load_definitions(lambda path: xml, lambda: ["DATA/XML/OBJECTS.XML"])
    return XmlCatalogue(definitions, list(factions), tuple(definitions), {"land": (), "space": ()})


def provider_for(document, *, xml=True, names=()):
    """A provider naming the map's types; ``xml`` adds the catalogue
    (behaviours and factions)."""
    table = {crc(n): n for n in names}
    provider = TemplateProvider(document, table)
    if xml:
        provider.xml = catalogue()
    return provider
