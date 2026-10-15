"""Particle ALO reader on small synthetic systems built here (no game files)."""

import struct

import numpy as np
import pytest

from tededit import particle_alo
from tededit.alo import AloError
from tededit.particle_alo import (GROUP_BOX, GROUP_EXACT, NO_CHILD, TABLE_SIZE, is_particle_alo,
                                  parse_particle_alo, track_table)


def chunk(ident, payload, container=False):
    return struct.pack("<II", ident, len(payload) | (0x80000000 if container else 0)) + payload


def mini(ident, payload):
    return bytes((ident, len(payload))) + payload


def cstring(text):
    return text.encode("latin-1") + b"\0"


def group(kind=GROUP_EXACT, low=(0., 0., 0.), high=(0., 0., 0.), side=0., value=(0., 0., 0.)):
    raw = struct.pack("<I6f2f", kind, *low, *high, side, 0.) + bytes(4) + struct.pack("<f", 0.) + bytes(4)
    raw += struct.pack("<f", 0.) + struct.pack("<3f", *value)
    raw += bytes(64 - len(raw))
    return chunk(0x1100, chunk(0x1101, raw), container=True)


def track(first, last, keys=(), mode=0, byte=False):
    def value(v):
        return bytes((int(v),)) if byte else struct.pack("<f", v)
    header = mini(2, value(first)) + mini(3, value(last)) + mini(4, struct.pack("<I", mode))
    body = b"".join(mini(5, struct.pack("<If", int(v), t) if byte else struct.pack("<ff", v, t))
                    for v, t in keys)
    return chunk(0, header) + chunk(1, body)


def emitter(name="e", texture="p_test.tga", props=None, tracks=None, life=None, speed=None, position=None,
            death=NO_CHILD, during=NO_CHILD):
    """An 0x0700 emitter. ``props`` maps mini ids to packed payloads."""
    props = {0x0F: struct.pack("<f", 1.), 0x2A: struct.pack("<I", 10), 0x04: struct.pack("<I", 2),
             0x05: struct.pack("<I", 1), **(props or {})}
    tracks = tracks or ([track(255, 255, byte=True)] * 4 + [track(20., 20.), track(0., 0.), track(0., 0.)])
    groups = (speed or group()) + (life or group()) + (position or group())
    children = mini(0x37, struct.pack("<I", death)) + mini(0x39, struct.pack("<I", during))
    body = (chunk(0x02, b"".join(mini(k, v) for k, v in props.items())) + chunk(0x03, cstring(texture))
            + chunk(0x16, cstring(name)) + chunk(0x29, groups, container=True)
            + chunk(0x01, b"".join(tracks), container=True) + chunk(0x36, children))
    return chunk(0x0700, body, container=True)


def system(*emitters, name="p_test"):
    body = (chunk(0x0000, cstring(name)) + chunk(0x0001, struct.pack("<I", 0))
            + chunk(0x0800, b"".join(emitters), container=True) + chunk(0x0002, b"\x01"))
    return chunk(0x0900, body, container=True)


def f32(v):
    return struct.pack("<f", v)


def u32(v):
    return struct.pack("<I", v)


def test_identity_and_basic_fields():
    data = system(emitter("smoke", props={0x0F: f32(4.), 0x13: f32(.5), 0x2A: u32(25), 0x10: u32(16),
                                          0x3D: b"\x01", 0x3E: f32(300.)}))
    assert is_particle_alo(data) and not is_particle_alo(chunk(0x0200, b"", container=True))
    ps = parse_particle_alo(data)
    assert ps.name == "p_test" and ps.leave_particles
    (e,) = ps.emitters
    assert (e.name, e.texture, e.blend, e.vertices) == ("smoke", "p_test.tga", 2, 4)
    assert (e.lifetime, e.random_lifetime, e.per_second, e.texture_size) == (4., .5, 25, 16)
    assert e.weather and e.weather_cube_size == 300.
    assert e.death_child == NO_CHILD and not e.is_child
    # Defaults for the minis the file leaves out.
    assert e.bounciness == 1. and e.tail_size == 50. and e.sorted


def test_one_triangle_and_blend_wraps_mod_14():
    e = parse_particle_alo(system(emitter(props={0x05: u32(0), 0x04: u32(15)}))).emitters[0]
    assert e.vertices == 3 and e.blend == 1


def test_random_colour_mini_0x11_copies_to_rgb():
    e = parse_particle_alo(system(emitter(props={0x2C: struct.pack("<4f", .1, .2, .3, .4),
                                                 0x11: f32(.7)}))).emitters[0]
    assert e.random_colours == pytest.approx((.7, .7, .7, .4))


def test_track_tables_bake_32_entries_at_i_over_32():
    t = track_table(0., 32., 0, [])
    assert t.dtype == np.float32 and len(t) == TABLE_SIZE
    assert t[0] == 0. and t[31] == 31.
    # A key at 0.5 = 100 then back to 0 at 1.
    t = track_table(0., 0., 0, [(100., .5)])
    assert t[16] == 100. and t[8] == pytest.approx(50.) and t[24] == pytest.approx(50.)
    # STEP keeps the left key.
    t = track_table(0., 9., 2, [(5., .5)])
    assert t[16] == 0. and t[17] == 5. and t[31] == 5.
    # Byte tracks truncate.
    b = track_table(0, 255, 0, [], byte=True)
    assert b.dtype == np.uint8 and b[1] == int(255 / 32)


def test_keys_are_sorted_by_time():
    data = system(emitter(tracks=[track(255, 255, byte=True)] * 4
                          + [track(0., 0., keys=((10., .75), (20., .25))), track(0., 0.), track(0., 0.)]))
    scale = parse_particle_alo(data).emitters[0].tracks[4]
    assert scale.keys == ((20., .25), (10., .75))
    assert scale.table[8] == 20. and scale.table[24] == 10.


def test_groups_sort_each_axis():
    life = group(GROUP_BOX, low=(16., 0., 0.), high=(4., 0., 0.))
    e = parse_particle_alo(system(emitter(life=life))).emitters[0]
    assert e.life.type == GROUP_BOX and e.life.low[0] == 4. and e.life.high[0] == 16.


def test_particle_life_is_the_reset_range_not_the_file_group():
    """FUN_14013df00: [max(0, L - L x rl), L] (P_SMOKE_SMALL01: 4 .. 16 runs as 4 .. 10)."""
    life = group(GROUP_BOX, low=(4., 0., 0.), high=(16., 0., 0.))
    e = parse_particle_alo(system(emitter(life=life, props={0x0F: f32(10.), 0x13: f32(.6)}))).emitters[0]
    assert e.particle_life.type == GROUP_BOX
    assert e.particle_life.low[0] == pytest.approx(4.) and e.particle_life.high[0] == 10.
    e = parse_particle_alo(system(emitter(life=life, props={0x0F: f32(2.), 0x13: f32(1.5)}))).emitters[0]
    assert e.particle_life.low[0] == 0. and e.particle_life.high[0] == 2.


def test_pool_size():
    def pool(props):
        return parse_particle_alo(system(emitter(props=props))).emitters[0]
    assert pool({0x0F: f32(2.5), 0x2A: u32(10)}).pool_size() == 25
    # An interval longer than the lifetime keeps the rate itself.
    assert pool({0x0F: f32(.05), 0x2A: u32(3)}).pool_size() == 3
    # Bursts: per burst / delay x lifetime.
    assert pool({0x07: b"\x01", 0x25: f32(.5), 0x26: u32(4), 0x0F: f32(2.)}).pool_size() == 16
    # Weather lives one second for its pool; the cap is 5003; a child multiplies.
    assert pool({0x3D: b"\x01", 0x0F: f32(9.), 0x2A: u32(30)}).pool_size() == 30
    assert pool({0x0F: f32(100.), 0x2A: u32(1000)}).pool_size() == 5003
    assert pool({0x0F: f32(1.), 0x2A: u32(5)}).pool_size(parent_pool=3) == 15


def test_children_mark_is_child_and_out_of_range_is_rejected():
    ps = parse_particle_alo(system(emitter("a", death=1), emitter("b")))
    assert ps.emitters[0].death_child == 1 and ps.emitters[1].is_child and not ps.emitters[0].is_child
    with pytest.raises(AloError):
        parse_particle_alo(system(emitter("a", during=5)))


def test_malformed_systems_raise():
    with pytest.raises(AloError):
        parse_particle_alo(chunk(0x0200, b"", container=True))
    with pytest.raises(AloError):
        parse_particle_alo(system(emitter(tracks=[track(0, 0, byte=True)] * 3)))
    data = system(emitter())
    with pytest.raises(AloError):
        parse_particle_alo(data[:-12])


def test_reader_exports():
    assert particle_alo.PARTICLE_ROOT == 0x0900
