"""Read particle-system .alo files (root chunk 0x0900) for the D3D view (no Qt).

Layout (format reference: the particle editor's MIT ParticleSystemSerialization.cpp;
the editor's own reader is DECOMPILED in pass53):

- 0x0900 system: 0x0000 name, 0x0001 version, 0x0800 emitter list, 0x0002
  leave-particles flag.
- 0x0700 emitter (FUN_1401356f0): 0x0002 property minis, 0x0003 colour
  texture, 0x0016 name, 0x0029 groups (three 0x1100 chunks, each with a
  0x1101 64-byte record: speed, lifetime, position), 0x0001 tracks (R, G, B,
  A as byte tracks, then scale, index and rotation speed as float tracks;
  each a 0x00 chunk with minis 2 first, 3 last, 4 interpolation and a 0x01
  chunk of key minis 5 holding value and time), 0x0036 children (minis 0x37
  on death, 0x39 during life) and 0x0045 the normal texture.

The editor bakes every track into a 32-entry table when it loads
(FUN_140118600 bytes, FUN_140118820 floats): entry i is the track at time
i/32 (so the last entry is 31/32, not 1), with LINEAR (0), SMOOTH (1, a
cosine ease) or STEP (2, the left key) interpolation between the implicit
first key at time 0, the file's keys and the implicit last key at time 1.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from functools import cached_property
import math
import struct

import numpy as np

from .alo import AloError, _chunks, _minis, _string

PARTICLE_ROOT = 0x0900
TABLE_SIZE = 32
F = np.float32

# Blend modes (mini 0x04, ParticleSystem.h).
BLEND_NONE, BLEND_ADDITIVE, BLEND_TRANSPARENT = 0, 1, 2
BLEND_HEAT, BLEND_BUMP = 10, 11
# Group types and slots.
GROUP_EXACT, GROUP_BOX, GROUP_CUBE, GROUP_SPHERE, GROUP_CYLINDER = 0, 1, 2, 3, 4
# Ground behaviours (mini 0x2F).
GROUND_NONE, GROUND_DISAPPEAR, GROUND_BOUNCE, GROUND_STICK = 0, 1, 2, 3
NO_CHILD = 0xFFFFFFFF


def is_particle_alo(data) -> bool:
    return len(data) >= 8 and struct.unpack_from("<I", data, 0)[0] == PARTICLE_ROOT


@dataclass(frozen=True)
class Group:
    """A 0x1101 record as the editor keeps it (FUN_1401324c0 sorts each
    axis' min and max)."""
    type: int = GROUP_EXACT
    low: tuple = (0., 0., 0.)
    high: tuple = (0., 0., 0.)
    side: float = 0.
    sphere_radius: float = 0.
    sphere_edge: bool = False
    cylinder_radius: float = 0.
    cylinder_edge: bool = False
    cylinder_height: float = 0.
    value: tuple = (0., 0., 0.)


def _group(raw):
    if len(raw) < 64:
        raise AloError("Short particle group record")
    t = struct.unpack_from("<I", raw, 0)[0]
    f = struct.unpack_from("<6f", raw, 4)
    side, sphere_r = struct.unpack_from("<2f", raw, 28)
    sphere_edge = raw[36] != 0
    cyl_r = struct.unpack_from("<f", raw, 40)[0]
    cyl_edge = raw[44] != 0
    cyl_h = struct.unpack_from("<f", raw, 48)[0]
    value = struct.unpack_from("<3f", raw, 52)
    low = tuple(min(f[i], f[i + 3]) for i in range(3))
    high = tuple(max(f[i], f[i + 3]) for i in range(3))
    return Group(t, low, high, side, sphere_r, sphere_edge, cyl_r, cyl_edge, cyl_h, value)


@dataclass(frozen=True)
class Track:
    first: float
    last: float
    interpolation: int
    keys: tuple                 # ((value, time), ...) sorted by time; byte values for colour tracks
    table: np.ndarray = field(compare=False, repr=False)   # TABLE_SIZE entries (uint8 or float32)


def _interp_byte(mode, a, b, t, ta, tb):
    """FUN_140118c70."""
    if mode == 1:
        if tb != ta:
            f = F(math.cos(float(F(F(t - ta) / F(tb - ta)) * F(math.pi))))
            f = F(F(F(1) - f) * F(0.5))
            return int(F(F(F(1) - f) * F(a)) + F(F(b) * f)) & 0xFF
        return a
    if mode == 2:
        return a
    if tb != ta:
        return int(F(F(F(F(tb - t) * F(a)) + F(F(t - ta) * F(b))) / F(tb - ta))) & 0xFF
    return b & 0xFF


def _interp_float(mode, a, b, t, ta, tb):
    """FUN_140118d70."""
    a, b = F(a), F(b)
    if mode == 1:
        if tb != ta:
            f = F(math.cos(float(F(F(t - ta) / F(tb - ta)) * F(math.pi))))
            f = F(F(F(1) - f) * F(0.5))
            return F(F(F(F(1) - f) * a) + F(f * b))
        return a
    if mode == 2:
        return a
    if tb != ta:
        return F(F(F(F(tb - t) * a) + F(F(t - ta) * b)) / F(tb - ta))
    return b


def track_table(first, last, mode, keys, byte=False, size=TABLE_SIZE):
    """The editor's baked table (FUN_140118600 / FUN_140118820): entry i at
    time i/size between (0, first), the keys and (1, last)."""
    interp = _interp_byte if byte else _interp_float
    out = []
    step = F(F(1) / F(size))
    for i in range(size):
        t = F(F(i) * step)
        if not keys:
            out.append(interp(mode, first, last, t, F(0), F(1)))
            continue
        k0, kn = F(keys[0][1]), F(keys[-1][1])
        if not k0 < t:
            a, b, ta, tb = first, keys[0][0], F(0), k0
        elif t <= kn:
            a = b = ta = tb = None
            for j in range(len(keys) - 1):
                lo, hi = F(keys[j][1]), F(keys[j + 1][1])
                if lo <= t <= hi:
                    a, b, ta, tb = keys[j][0], keys[j + 1][0], lo, hi
                    break
            if a is None:     # unreachable for sorted keys (k0 < t <= kn)
                a, b, ta, tb = keys[-1][0], last, kn, F(1)
        else:
            a, b, ta, tb = keys[-1][0], last, kn, F(1)
        out.append(interp(mode, a, b, t, ta, tb))
    return np.array(out, dtype=np.uint8 if byte else np.float32)


@dataclass(frozen=True, eq=False)
class Emitter:
    name: str
    texture: str
    normal_texture: str
    blend: int
    vertices: int               # 3 (one triangle) or 4 (a quad), +0x870
    use_bursts: bool
    link_to_system: bool
    inward_speed: float         # raw file value (+0x10fc)
    acceleration: tuple
    inward_acceleration: float  # raw (+0x1100)
    gravity: float
    lifetime: float
    texture_size: int
    random_colours: tuple       # r, g, b, a (+0x848)
    grayscale: bool
    random_scale: float
    random_lifetime: float
    rotation_variance: float
    random_rotation_direction: bool
    random_rotation: bool
    initial_delay: float
    burst_delay: float
    per_burst: int
    bursts: int                 # u32; 0 or 0xFFFFFFFF never end
    per_second: int
    link_strength: float
    use_link_strength: bool
    sorted: bool                # 0x2B (+0x87c)
    world_oriented: bool
    ground: int
    bounciness: float
    affected_by_wind: bool
    freeze_time: float
    skip_time: float
    emit_from_mesh: int
    mesh_offset: float
    object_space_acceleration: bool
    heat: bool
    weather: bool
    weather_cube_size: float
    weather_fade_start: float
    weather_fade_length: float
    weather_cube_distance: float
    has_tail: bool
    tail_size: float
    no_depth_test: bool
    speed: Group
    life: Group
    position: Group
    tracks: tuple               # r, g, b, a, scale, index, rotation
    death_child: int = NO_CHILD
    life_child: int = NO_CHILD
    index: int = 0              # position in the system
    is_child: bool = False      # +0x1107: some emitter names it as a child

    @property
    def colour_tables(self):
        return np.stack([t.table for t in self.tracks[:4]])

    @cached_property
    def particle_life(self):
        """The lifetime group the editor samples: FUN_14013df00 (the
        emitter's reset, DECOMPILED pass53) replaces the file's 0x1101 bounds
        with [max(0, lifetime - lifetime x randomLifetime), lifetime] (the
        type and exact value stay), so a file group such as
        P_SMOKE_SMALL01's 4 .. 16 runs as 4 .. 10."""
        life = F(self.lifetime)
        low = F(life - F(life * F(self.random_lifetime)))
        low = max(low, F(0.))
        return replace(self.life, low=(float(min(low, life)), 0., 0.), high=(float(max(low, life)), 0., 0.))

    @property
    def interval(self):
        """+0x8b8 after FUN_140139b90: the burst delay, or 1/rate."""
        if self.use_bursts:
            return float(self.burst_delay)
        return float(F(1) / F(self.per_second)) if self.per_second else math.inf

    def pool_size(self, parent_pool=1):
        """FUN_140139b90: ceil(rate x lifetime) particles (lifetime 1 for
        weather), the rate itself when the interval exceeds the lifetime,
        capped at 5003 and multiplied by the parent's pool for a child."""
        life = F(1) if self.weather else F(self.lifetime)
        if self.use_bursts:
            interval = F(self.burst_delay)
            count = F(self.per_burst)
            rate = F(count / interval) if interval else F(math.inf)
        else:
            count = F(self.per_second)
            interval = F(F(1) / count) if count else F(math.inf)
            rate = count
        value = F(rate * life) if interval <= life else count
        if not math.isfinite(float(value)):
            n = 0x138B
        else:
            n = math.ceil(float(value)) if value > 0 else int(value)
        n = min(n, 0x138B)
        return max(0, n * int(parent_pool))


@dataclass(frozen=True, eq=False)
class ParticleSystem:
    name: str
    emitters: tuple
    leave_particles: bool = True


_DEFAULTS = dict(blend=1, nt=1, use_bursts=False, link=False, inward_speed=0., accel=(0., 0., 0.),
                 inward_accel=0., gravity=0., lifetime=1., texture_size=64, random_colours=(0., 0., 0., 0.),
                 grayscale=False, random_scale=0., random_lifetime=0., rotation_variance=0.,
                 random_rotation_direction=False, random_rotation=False, initial_delay=0., burst_delay=0.,
                 per_burst=10, bursts=1, per_second=1, link_strength=0., use_link_strength=False, sorted=True,
                 world_oriented=False, ground=0, bounciness=1., affected_by_wind=False, freeze_time=0.,
                 skip_time=0., emit_from_mesh=0, mesh_offset=.5, object_space_acceleration=False, heat=False,
                 weather=False, weather_cube_size=500., weather_fade_start=50., weather_fade_length=100.,
                 weather_cube_distance=0., has_tail=False, tail_size=50., no_depth_test=False)

_U32, _F32, _BOOL = "u32", "f32", "bool"
_PROPS = {0x04: ("blend", _U32), 0x05: ("nt", _U32), 0x07: ("use_bursts", _BOOL), 0x08: ("link", _BOOL),
          0x09: ("inward_speed", _F32), 0x0B: ("inward_accel", _F32), 0x0C: ("gravity", _F32),
          0x0F: ("lifetime", _F32), 0x10: ("texture_size", _U32), 0x12: ("random_scale", _F32),
          0x13: ("random_lifetime", _F32), 0x17: ("rotation_variance", _F32),
          0x23: ("random_rotation_direction", _BOOL), 0x24: ("initial_delay", _F32),
          0x25: ("burst_delay", _F32), 0x26: ("per_burst", _U32), 0x27: ("bursts", _U32),
          0x28: ("link_strength", _F32), 0x2A: ("per_second", _U32), 0x2B: ("sorted", _BOOL),
          0x2D: ("grayscale", _BOOL), 0x2E: ("world_oriented", _BOOL), 0x2F: ("ground", _U32),
          0x30: ("bounciness", _F32), 0x31: ("affected_by_wind", _BOOL), 0x32: ("freeze_time", _F32),
          0x33: ("skip_time", _F32), 0x34: ("emit_from_mesh", _U32), 0x35: ("object_space_acceleration", _BOOL),
          0x3B: ("heat", _BOOL), 0x3C: ("mesh_offset", _F32), 0x3D: ("weather", _BOOL),
          0x3E: ("weather_cube_size", _F32), 0x3F: ("weather_fade_start", _F32),
          0x40: ("weather_fade_length", _F32), 0x41: ("has_tail", _BOOL), 0x42: ("tail_size", _F32),
          0x43: ("use_link_strength", _BOOL), 0x46: ("no_depth_test", _BOOL),
          0x47: ("weather_cube_distance", _F32), 0x48: ("random_rotation", _BOOL)}


def _value(kind, raw):
    if kind == _BOOL:
        return bool(raw[0]) if raw else False
    if len(raw) < 4:
        raise AloError("Short particle property")
    return struct.unpack_from("<I" if kind == _U32 else "<f", raw, 0)[0]


def _properties(data, a, b):
    props = dict(_DEFAULTS)
    for ident, x, y in _minis(data, a, b):
        raw = bytes(data[x:y])
        if ident in _PROPS:
            name, kind = _PROPS[ident]
            props[name] = _value(kind, raw)
        elif ident == 0x0A:
            if len(raw) < 12:
                raise AloError("Short particle acceleration")
            props["accel"] = struct.unpack_from("<3f", raw, 0)
        elif ident == 0x2C:
            if len(raw) < 16:
                raise AloError("Short particle random colours")
            props["random_colours"] = struct.unpack_from("<4f", raw, 0)
        elif ident == 0x11 and len(raw) >= 4:
            # FUN_1401356f0: one value copied to r, g and b.
            c = struct.unpack_from("<f", raw, 0)[0]
            props["random_colours"] = (c, c, c, props["random_colours"][3])
    return props


def _track(data, header, keys_range, byte):
    first = last = None
    mode = 0
    keys = []
    for mini, p, q in _minis(data, *header):
        raw = bytes(data[p:q])
        if mini in (2, 3):
            value = (raw[0] if raw else 0) if byte else _value(_F32, raw)
            if mini == 2:
                first = value
            else:
                last = value
        elif mini == 4:
            mode = _value(_U32, raw)
    if keys_range is not None:
        for mini, p, q in _minis(data, *keys_range):
            if mini != 5 or q - p < 8:
                continue
            if byte:
                value = struct.unpack_from("<I", data, p)[0] & 0xFF
            else:
                value = struct.unpack_from("<f", data, p)[0]
            keys.append((value, struct.unpack_from("<f", data, p + 4)[0]))
    if first is None or last is None:
        raise AloError("Particle track without endpoints")
    # FUN_140144ae0 / FUN_140144e10 keep the keys sorted by time.
    keys.sort(key=lambda k: k[1])
    return Track(first, last, int(mode), tuple(keys), track_table(first, last, int(mode), keys, byte))


def _tracks(data, a, b):
    """Seven tracks, each a 0x00 header chunk followed by a 0x01 key chunk."""
    pairs = []
    for ident, _, x, y in _chunks(data, a, b):
        if ident == 0:
            pairs.append([(x, y), None])
        elif ident == 1 and pairs and pairs[-1][1] is None:
            pairs[-1][1] = (x, y)
    if len(pairs) != 7:
        raise AloError(f"Particle emitter has {len(pairs)} tracks, expected 7")
    return tuple(_track(data, header, keys, byte=i < 4) for i, (header, keys) in enumerate(pairs))


def _emitter(data, a, b, index):
    props, texture, normal, name = None, "p_particle_master.tga", "", ""
    groups, tracks = [], None
    death = life = NO_CHILD
    for ident, _, x, y in _chunks(data, a, b):
        if ident == 0x02:
            props = _properties(data, x, y)
        elif ident == 0x03:
            texture = _string(data, x, y)
        elif ident == 0x16:
            name = _string(data, x, y)
        elif ident == 0x45:
            normal = _string(data, x, y)
        elif ident == 0x29:
            for g, _, gx, gy in _chunks(data, x, y):
                if g != 0x1100:
                    continue
                for r, _, rx, ry in _chunks(data, gx, gy):
                    if r == 0x1101:
                        groups.append(_group(bytes(data[rx:ry])))
        elif ident == 0x01:
            tracks = _tracks(data, x, y)
        elif ident == 0x36:
            for mini, p, q in _minis(data, x, y):
                if q - p >= 4:
                    v = struct.unpack_from("<I", data, p)[0]
                    if mini == 0x37:
                        death = v
                    elif mini == 0x39:
                        life = v
    if props is None or tracks is None or len(groups) != 3:
        raise AloError(f"Particle emitter {index} is incomplete")
    nt = props["nt"]
    vertices = 3 if nt == 0 else 4
    return Emitter(
        name=name, texture=texture, normal_texture=normal, blend=int(props["blend"]) % 14, vertices=vertices,
        use_bursts=props["use_bursts"], link_to_system=props["link"], inward_speed=props["inward_speed"],
        acceleration=tuple(props["accel"]), inward_acceleration=props["inward_accel"], gravity=props["gravity"],
        lifetime=props["lifetime"], texture_size=int(props["texture_size"]),
        random_colours=tuple(props["random_colours"]), grayscale=props["grayscale"],
        random_scale=props["random_scale"], random_lifetime=props["random_lifetime"],
        rotation_variance=props["rotation_variance"],
        random_rotation_direction=props["random_rotation_direction"], random_rotation=props["random_rotation"],
        initial_delay=props["initial_delay"], burst_delay=props["burst_delay"], per_burst=int(props["per_burst"]),
        bursts=int(props["bursts"]), per_second=int(props["per_second"]), link_strength=props["link_strength"],
        use_link_strength=props["use_link_strength"], sorted=props["sorted"],
        world_oriented=props["world_oriented"], ground=int(props["ground"]), bounciness=props["bounciness"],
        affected_by_wind=props["affected_by_wind"], freeze_time=props["freeze_time"],
        skip_time=props["skip_time"], emit_from_mesh=int(props["emit_from_mesh"]),
        mesh_offset=props["mesh_offset"], object_space_acceleration=props["object_space_acceleration"],
        heat=props["heat"], weather=props["weather"], weather_cube_size=props["weather_cube_size"],
        weather_fade_start=props["weather_fade_start"], weather_fade_length=props["weather_fade_length"],
        weather_cube_distance=props["weather_cube_distance"], has_tail=props["has_tail"],
        tail_size=props["tail_size"], no_depth_test=props["no_depth_test"],
        speed=groups[0], life=groups[1], position=groups[2], tracks=tracks,
        death_child=death, life_child=life, index=index)


def parse_particle_alo(data) -> ParticleSystem:
    data = memoryview(bytes(data))
    name, emitters, leave = "", [], True
    found = False
    for ident, _, a, b in _chunks(data):
        if ident != PARTICLE_ROOT:
            continue
        found = True
        for child, _, x, y in _chunks(data, a, b):
            if child == 0x0000:
                name = _string(data, x, y)
            elif child == 0x0002 and y > x:
                leave = bool(data[x])
            elif child == 0x0800:
                for e, _, ex, ey in _chunks(data, x, y):
                    if e == 0x0700:
                        emitters.append(_emitter(data, ex, ey, len(emitters)))
        break
    if not found:
        raise AloError("Not a particle system (no 0x0900 chunk)")
    children = {e.death_child for e in emitters} | {e.life_child for e in emitters}
    out = []
    for e in emitters:
        for child in (e.death_child, e.life_child):
            if child != NO_CHILD and not 0 <= child < len(emitters):
                raise AloError(f"Particle emitter {e.index} names child {child} out of range")
        out.append(replace(e, is_child=e.index in children))
    return ParticleSystem(name, tuple(out), leave)

