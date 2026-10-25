"""Generate Petroglyph File > New templates without an editor-produced file.

OBSERVED 2026-10-12: defaults from newland_a/newland_b/newspace_a; see
docs/the recorded test results. These reproduce the saved templates, including
their stale lighting and session camera state; use ted_canvas.mint_canvas
to bake a map of the desired dimensions.
"""
from __future__ import annotations

import struct

from .ted_canvas import CAMERA_STREAM, PATCH_VERTICES, VIEW_STATE_MINI
from .ted_fields import REGISTRY
from .ted_format import (ChunkBody, ChunkNode, MiniBody, MiniNode, RawBody, RelSpan,
                         SrcSpan, TedFile)
from .ted_terrain import CELL_WORLD_UNITS

__all__ = ["build_new_land", "build_new_space"]

DEFAULT_PATCHES = 5
DEFAULT_VERTICES = PATCH_VERTICES * DEFAULT_PATCHES + 1
DEFAULT_SPACE_EXTENT = 10000.0
LAYER_SLOTS = 64
HEIGHT_FILL = 0x00000000  # low height 0, layer 0, baked light 0 (not resize FF)
PASSABILITY_CLEAR = 0x01
PASSABILITY_RIM = 0x02   # Steep, two complete border rings
RIM_WIDTH = 2
CLOUD_TEXTURE = "W_Clouds00"
WATER_BUMP_TEXTURE = "W_WaterBump00"
GROUND_TEXTURE = "W_512TemperateDirt00"
GROUND_NORMAL = "W_512TemperateDirt00_B"
WHITE = (1.0, 1.0, 1.0)
BLACK = (0.0, 0.0, 0.0)
FOG_COLOR = WHITE
FOG_ENABLED = 0
FOG_START = 1000.0
FOG_END = 10000.0
CAMERA_TARGET = (448.125, 489.45599365234375, 0.0)

# Undecoded session view-state mini 0x27: fixed verbatim from newland_a.
# newland_b differs only here; neither value is a geometric camera target.
LAND_VIEW_STATE = b"\x72\x00\x65\x00\x6e\x00\x74\x00\x56\x00\x65\x00"
# Undecoded space view-state mini 0x27, fixed from newspace_a (includes NaN).
SPACE_VIEW_STATE = b"\xff\xff\xff\xff\x05\x00\x00\x00\x25\xe1\x00\x00"
# Undecoded c:101/c:7 and c:8 leaves, identical 32-byte records.
TERRAIN_RAW_RECORD = (
    b"\xcd\x5b\xa4\x0a\x18\x00\x00\x00\x00\x04\x00\x00\x16\x43\x01\x04"
    b"\x00\x00\x00\x00\x02\x04\xcd\xcc\x4c\x3d\x03\x04\x00\x00\x00\x00")

# Source spans are meaningful only on parsed nodes. The kernel writer
# computes all lengths and preserves only bit 31 of each raw size word.
_NO_SOURCE = SrcSpan(0, 0)
_NO_MINI_SOURCE = RelSpan(0, 0)
_CONTAINER_FLAG = 0x80000000


def _mini(mini_id: int, payload: bytes) -> MiniNode:
    return MiniNode(mini_id, payload, _NO_MINI_SOURCE)


def _field(name: str, value: object) -> MiniNode:
    spec = REGISTRY[name]
    return _mini(spec.mini_id, spec.codec.encode(value))


def _u32(mini_id: int, value: int) -> MiniNode:
    return _mini(mini_id, struct.pack("<I", value))


def _f32(mini_id: int, value: float) -> MiniNode:
    return _mini(mini_id, struct.pack("<f", value))


def _node(type_id: int, body, *, flagged: bool = False) -> ChunkNode:
    return ChunkNode(type_id, _CONTAINER_FLAG if flagged else 0, body, _NO_SOURCE)


def _minis(type_id: int, minis: list[MiniNode]) -> ChunkNode:
    return _node(type_id, MiniBody(minis))


def _children(type_id: int, children: list[ChunkNode], *, flagged: bool = True) -> ChunkNode:
    return _node(type_id, ChunkBody(children), flagged=flagged)


def _raw(type_id: int, payload: bytes = b"", *, flagged: bool = False) -> ChunkNode:
    return _node(type_id, RawBody(payload), flagged=flagged)


def _serialize(roots: list[ChunkNode]) -> bytes:
    return TedFile(roots, b"", []).to_bytes(use_cache=False)


def _stream(minis: list[MiniNode]) -> bytes:
    # Use the kernel mini encoder, discarding only the temporary chunk header.
    return _serialize([_minis(0, minis)])[8:]


def _header(kind: str) -> ChunkNode:
    world = DEFAULT_VERTICES * CELL_WORLD_UNITS if kind == "land" else DEFAULT_SPACE_EXTENT
    return _minis(0, [
        _u32(0x00, 0x201),  # header version
        _u32(0x01, 1 if kind == "land" else 2),  # map kind
        _field("map.num_players", 1), _field("map.levels", 0),
        _u32(0x04, 1),  # Clear supported-weather mask
        _field("map.faction_owner", "Rebel"), _field("map.type", "Temperate"),
        _u32(0x07, 0),  # undecoded header mini
        _field("map.custom", 1), _field("map.name", ""),
        _field("map.planet_name", ""), _field("map.game_types", ""),
        _field("map.world_width", world), _field("map.world_height", world),
        _mini(0x12, b"\x00"),  # skirmish flag
    ])


def _environment() -> ChunkNode:
    # Radian codecs accept degrees. These measured degree values retain the
    # editor's binary32 rounding (notably its nominal 210-degree fill angle).
    defaults = [
        ("env.sun_diffuse", WHITE), ("env.fill1_diffuse", (0.25, 0.25, 0.5)),
        ("env.fill2_diffuse", (0.25, 0.25, 0.5)), ("env.sun_specular", WHITE),
        ("env.sun_ambient", BLACK), ("env.sun_intensity", 0.5),
        ("env.fill1_intensity", 1.0), ("env.fill2_intensity", 1.0),
        ("env.sun_z", 0.0), ("env.fill1_z", 120.00000333930423),
        ("env.fill2_z", 210.00001267397155), ("env.sun_tilt", 45.00000125223908),
        ("env.fill1_tilt", -10.000000562866568), ("env.fill2_tilt", -10.000000562866568),
        ("env.weather", "Clear"), ("env.name", "Environment 1"),
        ("env.fog_enabled", FOG_ENABLED), ("env.fog_start", FOG_START),
        ("env.fog_end", FOG_END), ("env.fog_color", FOG_COLOR),
        ("env.water_sky_color", (0.3, 0.3, 0.7)), ("env.weather_scenario", None),
        ("env.shadow_color", (0.5, 0.5, 0.5)), ("env.skydome_primary", None),
        ("env.skydome_secondary", None), ("env.const_0x1b", 1.0),
        ("env.const_0x1c", 1.0), ("env.dome1_tilt", 0.0), ("env.dome2_tilt", 0.0),
        ("env.dome1_z", 0.0), ("env.dome2_z", 0.0), ("env.unknown_0x21", 0.0),
        ("env.weather_cutoff", 0.9), ("env.bloom_strength", 0.0), ("env.bloom_size", 0.0),
        ("env.wind_heading", 0.0), ("env.wind_speed", 2.0), ("env.wind_size", 500.0),
        ("env.wind_speed2", 30.0), ("env.cloud_texture", CLOUD_TEXTURE),
    ]
    # The 37-byte fog TLV is a chunk 0 enclosing four tagged value cells.
    fog = _serialize([_minis(0, [
        _mini(tag, REGISTRY[name].codec.encode(value))
        for tag, name, value in (
            (0, "env.fog_color", FOG_COLOR), (1, "env.fog_enabled", FOG_ENABLED),
            (2, "env.fog_start", FOG_START), (3, "env.fog_end", FOG_END))
    ])])
    # Undecoded selection minis: observed active index 0 and sentinel -1.
    selection = _stream([_u32(0x25, 0), _u32(0x2A, 0xFFFFFFFF)])
    return _children(0x100, [
        _children(4, [_minis(6, [_field(name, value) for name, value in defaults]), _raw(5)]),
        _raw(2, fog, flagged=True), _raw(8, selection),
    ])


def _terrain_properties() -> ChunkNode:
    n = DEFAULT_VERTICES
    return _minis(0, [
        _u32(0x00, n), _u32(0x01, n), _u32(0x04, n * n), _u32(0x05, LAYER_SLOTS),
        _f32(0x0F, 500.0),  # wind-size mirror
        _mini(0x10, struct.pack("<3f", 30.0, 0.0, 0.0)),  # wind-speed2 vector mirror
        _field("terrain.cloud_texture", CLOUD_TEXTURE),
        _mini(0x11, b"\x00"),  # undecoded terrain-property mini
        _field("terrain.water_table_height", 0.0), _field("terrain.water_render_mode", "Water"),
        _field("terrain.water_opacity", 0.5), _field("terrain.water_fallback_opacity", 0.5),
        _field("terrain.water_reflection_distortion", 0.5),
        _field("terrain.water_refraction_distortion", 0.5),
        _field("terrain.water_color_1", WHITE), _field("terrain.water_color_2", WHITE),
        _field("terrain.water_bump_high", WATER_BUMP_TEXTURE),
        _field("terrain.water_bump_low", WATER_BUMP_TEXTURE),
        _field("terrain.water_texture_2", None), _field("terrain.water_edge_fade_opacity", 0.0),
        _field("terrain.water_edge_fade_depth", 10.0),
    ])


def _layers() -> ChunkNode:
    slots = []
    for slot in range(LAYER_SLOTS):
        defaults = [
            ("terrain.layer_shininess", 64.0), ("terrain.layer_lock", 0),
            ("terrain.layer_texture_scale", 256.0 if slot == 0 else 100.0),
            ("terrain.layer_z_angle", 0.0), ("terrain.layer_tilt_angle", 0.0),
            ("terrain.layer_diffuse", WHITE), ("terrain.layer_specular", WHITE),
            ("terrain.layer_color", GROUND_TEXTURE if slot == 0 else None),
            ("terrain.layer_normal", GROUND_NORMAL if slot == 0 else None),
            ("terrain.layer_hard_edge", 0), ("terrain.layer_hole", 0),
            ("terrain.layer_surface_type", "Default"),
        ]
        slots.append(_minis(3, [_field(name, value) for name, value in defaults]))
    return _children(2, slots)


def _terrain() -> ChunkNode:
    heightfield = struct.pack("<I", HEIGHT_FILL) * DEFAULT_VERTICES ** 2
    return _children(0x101, [
        _terrain_properties(), _raw(7, TERRAIN_RAW_RECORD, flagged=True),
        _raw(8, TERRAIN_RAW_RECORD, flagged=True), _raw(5, heightfield),
        _layers(), _raw(6), _raw(9),
    ])


def _passability() -> ChunkNode:
    n = DEFAULT_VERTICES
    clear = struct.pack("<I", PASSABILITY_CLEAR)
    steep = struct.pack("<I", PASSABILITY_RIM)
    # Passability storage is ix*n + iy: constant rim columns, then columns
    # with two Steep cells at each end and a Clear interior.
    column = steep * RIM_WIDTH + clear * (n - 2 * RIM_WIDTH) + steep * RIM_WIDTH
    border = steep * (n * RIM_WIDTH)
    return _raw(0x10A, border + column * (n - 2 * RIM_WIDTH) + border)


def _objects() -> ChunkNode:
    return _children(0x102, [_raw(0), _children(1, [], flagged=False), _raw(8)])


def _bounds(kind: str) -> ChunkNode:
    if kind == "land":
        return _minis(0x103, [
            _field("map.playable_min", (640.0, 640.0, 0.0)),
            _field("map.playable_max", (2480.0, 2480.0, 0.0)),
        ])
    return _minis(0x103, [
        _field("map.space_outer_min", (-5000.0, -5000.0, -5000.0)),
        _field("map.space_outer_max", (5000.0, 5000.0, 5000.0)),
        _field("map.space_playable_min", (-4600.0, -4600.0, -5000.0)),
        _field("map.space_playable_max", (4600.0, 4600.0, 5000.0)),
    ])


def _camera_minis(kind: str) -> list[MiniNode]:
    known = [_field("camera.pitch", 34.0), _field("camera.yaw", 0.0),
             _field("camera.target", CAMERA_TARGET), _field("camera.distance", 900.0)]
    payloads = {mini.mini_id: mini.payload for mini in known}
    # Remaining scalar minis are undecoded: only their f32 storage and
    # measured default values are represented here, without semantic names.
    scalars = {0x04: 900.0, 0x06: 0.1, 0x07: 10.0, 0x08: 55.0, 0x09: 55.0,
               0x0B: 0.1, 0x0C: 10.0, 0x10: 0.1, 0x11: 10.0, 0x12: 45.0,
               0x14: 2894.0, 0x15: 25.0, 0x1D: 1.0, 0x1E: 1.0,
               0x20: 0.1, 0x21: 10.0}
    payloads[0x16] = struct.pack("<3f", *CAMERA_TARGET)  # target mirror
    payloads[VIEW_STATE_MINI] = LAND_VIEW_STATE if kind == "land" else SPACE_VIEW_STATE
    return [_mini(mini_id, payloads[mini_id] if mini_id in payloads
                  else struct.pack("<f", scalars.get(mini_id, 0.0)) if length == 4
                  else bytes(length))
            for mini_id, length in CAMERA_STREAM]


def build_new_land() -> bytes:
    """Return the exact 201,075-byte New Land save (5x5 patches, 156x156)."""
    return _serialize([_header("land"), _children(1, [
        _environment(), _terrain(), _passability(), _objects(), _bounds("land"),
        _raw(0x10B), _minis(0x10C, _camera_minis("land")),
    ])])


def build_new_space() -> bytes:
    """Return the exact 874-byte New Space save (10000x10000 world units)."""
    return _serialize([_header("space"), _children(1, [
        _environment(), _objects(), _bounds("space"),
        _raw(0x105, _stream(_camera_minis("space"))),
    ])])
