"""Particle simulation and vertices (tededit.d3d.particles) on synthetic systems."""

import math

import numpy as np
import pytest

from tededit.d3d import particles as P
from tededit.d3d.particle_scene import WeatherScenario, WeatherTimeline
from tededit.particle_alo import GROUND_DISAPPEAR, GROUP_BOX, GROUP_CUBE, GROUP_EXACT, parse_particle_alo
from test_particle_alo import emitter, f32, group, system, track, u32

# A camera 50 units behind the origin along -y, looking +y, z up.
CAMERA = P.Camera(np.array((0., -50., 0.)), np.array((1., 0., 0.)), np.array((0., 0., 1.)),
                  np.array((0., 1., 0.)), 1., 1.)


def batch(*emitters, transforms=(P.IDENTITY,), seed=1):
    return P.SystemBatch(parse_particle_alo(system(*emitters)), transforms, P.Random(seed))


def test_random_is_the_editors_lcg():
    x, expected = 7, []
    for _ in range(5000):      # past one jump-table block
        x = (x * 0x41C64E6D + 0xBDF) & 0xFFFFFFFF
        expected.append((x >> 10) & 0x7FFF)
    rng = P.Random(7)
    got = np.concatenate((rng.raw(3), rng.raw(4997)))
    assert got.tolist() == expected
    assert rng.state == x
    assert P.Random(0).raw(1)[0] == (0xBDF >> 10) & 0x7FFF


def test_randint_stays_within_inclusive_bounds():
    rng = P.Random(3)
    values = rng.randint(np.full(2000, -5), np.zeros(2000))
    assert values.min() == -5 and values.max() == 0
    assert rng.randint(np.full(3, 4), np.full(3, 4)).tolist() == [4, 4, 4]


def test_bump_colours_match_the_float32_table():
    """FUN_1401411a0 (OBSERVED trace_space's asteroid RGB per rotation step)."""
    assert P.BUMP_COLOURS.dtype == np.uint32 and len(P.BUMP_COLOURS) == 256
    assert P.BUMP_COLOURS[0] == 0xFF7F7F
    assert P.BUMP_COLOURS[64] == 0x7FFF7F
    assert P.BUMP_COLOURS[128] == 0x007F7F
    assert P.BUMP_COLOURS[192] == 0x7F007F
    assert np.all(P.BUMP_COLOURS & 0xFF == 127)


def test_ground_collider_terrain_and_water():
    heights = np.full((3, 3), 10.)
    collide = P.ground_collider(heights)
    p0 = np.array(((15., 15., 11.), (15., 15., 9.), (15., 15., 12.)))
    p1 = np.array(((15., 15., 9.), (15., 15., 11.), (15., 15., 11.)))
    hit, point, normal = collide(p0, p1)
    assert hit.tolist() == [True, False, False]       # down through it only
    assert point[0] == pytest.approx((15., 15., 10.))
    assert normal[0] == pytest.approx((0., 0., 1.))
    # A slope: the cell's lower triangle (x + y <= 1 in cell units).
    sloped = np.array(((0., 20., 40.), (0., 20., 40.), (0., 20., 40.)))
    hit, point, normal = P.ground_collider(sloped)(np.array(((5., 5., 50.),)), np.array(((5., 5., -50.),)))
    assert hit[0] and point[0, 2] == pytest.approx(5.)
    assert normal[0] == pytest.approx(np.array((-1., 0., 1.)) / math.sqrt(2.))
    # Water above the terrain is the surface.
    hit, point, normal = P.ground_collider(heights, level=20.)(np.array(((15., 15., 21.),)),
                                                                np.array(((15., 15., 19.),)))
    assert hit[0] and point[0, 2] == pytest.approx(20.)
    assert P.ground_collider(None) is None


def test_ground_disappear_kills_on_the_surface():
    b = batch(emitter(props={0x2F: u32(GROUND_DISAPPEAR), 0x0C: f32(100.), 0x0F: f32(10.), 0x2A: u32(10)},
                      life=group(GROUP_EXACT, value=(10., 0., 0.)), position=group(value=(15., 15., 30.))))
    b.ground = P.ground_collider(np.zeros((3, 3)))
    for _ in range(40):
        b.advance(1 / 60)
    state = b.emitters[0]
    alive = state.age >= 0.
    assert alive.any() and np.all(state.pos[alive, 2] >= -1e-6)


def weather_batch(rate=10):
    return batch(emitter(props={0x3D: b"\x01", 0x2A: u32(rate), 0x0F: f32(1.)},
                         life=group(GROUP_EXACT, value=(1., 0., 0.))))


def test_weather_intensity_enables_slots_in_slot_order():
    """FUN_140139a30: ceil(N x f) live slots; the first disabled are enabled,
    the first enabled disabled."""
    b = weather_batch()
    state = b.emitters[0]
    assert state.n == 10
    state.age[:] = .5
    b.set_intensity(.45)
    assert state.enabled.tolist() == [False] * 5 + [True] * 5
    b.set_intensity(.7)
    assert state.enabled.tolist() == [True, True] + [False] * 3 + [True] * 5
    b.set_intensity(1.)
    assert state.enabled.all()


def test_weather_timeline_phases_and_ease():
    scenario = WeatherScenario("Test", "P_RAIN.ALO", ((1., 10., 4.), (0., 20., 2.)))
    timeline = WeatherTimeline(scenario, P.Random(5))
    unit = P.Random(5).unit(1)[0]
    expected = np.float32((np.float32(10.) - np.float32(3.)) * np.float32(unit) + np.float32(3.))
    assert timeline.length == pytest.approx(float(expected)) and 3. <= timeline.length <= 10.
    assert timeline.intensity == 1.
    phase = timeline.length
    assert timeline.advance(phase - .01) == 1. and not timeline.easing
    timeline.advance(.02)
    assert timeline.easing and 1.2 <= timeline.length <= 4.
    ease = timeline.length
    mid = timeline.advance(ease / 2 - timeline.elapsed)
    assert mid == pytest.approx(.5, abs=1e-6)
    timeline.advance(ease)
    assert timeline.index == 1 and timeline.intensity == 0. and 6. <= timeline.length <= 20.


def quad_emitter(**props):
    base = {0x0F: f32(5.), 0x2A: u32(10)}
    base.update(props)
    return emitter(props=base, life=group(GROUP_EXACT, value=(5., 0., 0.)),
                   position=group(GROUP_EXACT, value=(1., 2., 3.)))


def test_billboard_quad_geometry_colour_and_atlas():
    b = batch(quad_emitter())
    b.advance(.05)
    (out,) = P.batch_vertices(b, b.emitters[0], CAMERA)
    assert out.count == 1 and out.per_particle == 4
    v = out.vertices
    centre = np.array((1., 2., 3.))
    # Size 0.5 x 20; corners (-1,-1), (-1,1), (1,1), (1,-1) on right/up.
    expected = centre + 10. * np.array(((-1., 0., -1.), (-1., 0., 1.), (1., 0., 1.), (1., 0., -1.)))
    assert v["position"] == pytest.approx(expected.astype(np.float32))
    assert np.all(v["colour"] == 0xFFFFFFFF)
    assert v["uv"].tolist() == [[0., .125], [0., 0.], [.125, 0.], [.125, .125]]
    assert P.batch_indices(4, 2, 8).tolist() == [8, 9, 10, 10, 11, 8, 12, 13, 14, 14, 15, 12]
    assert P.batch_indices(3, 2).tolist() == [0, 1, 2, 3, 4, 5]


def test_placement_transform_moves_the_particles():
    move = P.Transform(np.eye(3), np.array((100., 0., 0.)))
    b = batch(quad_emitter(), transforms=(P.IDENTITY, move))
    b.advance(.05)
    outs = P.batch_vertices(b, b.emitters[0], CAMERA)
    assert [o.instance for o in outs] == [0, 1]
    assert outs[1].centres[0] - outs[0].centres[0] == pytest.approx((100., 0., 0.))


def spread_emitter(blend, props=None):
    base = {0x04: u32(blend), 0x0F: f32(100.), 0x2A: u32(20)}
    base.update(props or {})
    return emitter(props=base, life=group(GROUP_EXACT, value=(100., 0., 0.)),
                   position=group(GROUP_BOX, low=(-40., -40., -40.), high=(40., 40., 40.)))


def order_is_far_to_near(out):
    d = ((out.centres - CAMERA.eye) ** 2).sum(axis=1)
    return bool(np.all(np.diff(d) <= 1e-9))


def test_sorted_blends_draw_far_to_near_and_others_in_slot_order():
    for blend, sorted_ in ((2, True), (5, True), (0, True), (11, True), (1, False), (3, False)):
        b = batch(spread_emitter(blend))
        for _ in range(20):
            b.advance(.1)
        (out,) = P.batch_vertices(b, b.emitters[0], CAMERA)
        assert out.count > 10
        if sorted_:
            assert order_is_far_to_near(out), blend
        else:
            state = b.emitters[0]
            alive = np.flatnonzero(state.age >= 0.)
            assert out.centres == pytest.approx(state.pos[alive]), blend


def test_frozen_bump_emitters_draw_unsorted():
    """FUN_1401464f0's mask 0x25: a frozen system's blend 11 is unsorted
    (OBSERVED: the asteroid fields)."""
    frozen = batch(spread_emitter(11, {0x32: f32(1.), 0x33: f32(1.)}))
    running = batch(spread_emitter(11, {0x33: f32(1.)}))
    for b in (frozen, running):
        b.advance(.05)          # the skip time runs; the freeze is seen at the next step
        b.advance(.1)
    assert frozen.emitters[0].frozen and not running.emitters[0].frozen
    (a,) = P.batch_vertices(frozen, frozen.emitters[0], CAMERA)
    (b,) = P.batch_vertices(running, running.emitters[0], CAMERA)
    assert a.count > 10 and b.count > 10
    state = frozen.emitters[0]
    assert a.centres == pytest.approx(state.pos[np.flatnonzero(state.age >= 0.)])
    assert not order_is_far_to_near(a) and order_is_far_to_near(b)


def test_bump_rgb_is_the_rotation_steps_entry():
    b = batch(spread_emitter(11, {0x48: b"\x01"}), seed=4)
    b.emitters[0].d.tracks[6].table[:] = .3          # an initial random turn
    for _ in range(5):
        b.advance(.1)
    (out,) = P.batch_vertices(b, b.emitters[0], CAMERA)
    state = b.emitters[0]
    rot = np.clip((state.angle[np.flatnonzero(state.age >= 0.)] * (256 / (2 * math.pi))).astype(int), 0, 255)
    colours = out.vertices["colour"].reshape(-1, 4)[:, 0]
    order = np.argsort(-((state.pos[state.age >= 0.] - CAMERA.eye) ** 2).sum(axis=1), kind="stable")
    assert (colours & 0xFFFFFF).tolist() == P.BUMP_COLOURS[rot[order]].tolist()
    assert np.all(colours >> 24 == 255)


def test_tail_stretches_along_the_screen_velocity():
    """FUN_14013e890: v1 trails by size x stretch, v3 leads by size, v0/v2
    are the screen perpendicular; stretch = 1 + tailSize for a velocity
    across the view at the speed group's reach."""
    e = emitter(props={0x0F: f32(5.), 0x2A: u32(10), 0x41: b"\x01", 0x42: f32(2.)},
                life=group(GROUP_EXACT, value=(5., 0., 0.)), speed=group(GROUP_EXACT, value=(10., 0., 0.)),
                position=group(GROUP_EXACT, value=(0., 0., 0.)))
    b = batch(e)
    b.advance(.05)
    (out,) = P.batch_vertices(b, b.emitters[0], CAMERA)
    v = out.vertices["position"].astype(np.float64)
    c = out.centres[0]
    assert v[1] - c == pytest.approx((-30., 0., 0.), abs=1e-4)
    assert v[3] - c == pytest.approx((10., 0., 0.), abs=1e-4)
    assert v[0] - c == pytest.approx((0., 0., 10.), abs=1e-4) or v[0] - c == pytest.approx((0., 0., -10.), abs=1e-4)
    assert v[2] - c == pytest.approx(-(v[0] - c), abs=1e-4)


def test_due_rounds_schedule():
    d = parse_particle_alo(system(quad_emitter())).emitters[0]
    ages, last, rounds = P.due_rounds(d, .05, -1., 0.)
    assert ages == [pytest.approx(.05)] and last == 0. and rounds == 1
    ages, last, rounds = P.due_rounds(d, .35, 0., 0., rounds)
    assert len(ages) == 3 and last == pytest.approx(.3)
    assert ages[0] == pytest.approx(.25) and ages[-1] == pytest.approx(.05)


def test_throttle_steps_ten_times_a_second():
    b = batch(quad_emitter())
    assert b.advance(1 / 60)         # the first frame steps at once
    stepped = [b.advance(1 / 60) for _ in range(14)]
    assert stepped.count(True) == 2


def test_weather_factor_set_before_the_pool_spawns_holds():
    b = weather_batch()
    b.set_intensity(0.)
    b.advance(.05)
    state = b.emitters[0]
    assert state.spawned_weather and not np.any(state.enabled & (state.age >= 0.))
    b.set_intensity(.3)
    assert int(np.count_nonzero(state.enabled & (state.age >= 0.))) == 3


def test_zero_burst_delay_spawns_once_per_update():
    e = emitter(props={0x07: b"", 0x25: f32(0.), 0x26: u32(2), 0x27: u32(0), 0x0F: f32(1.)},
                life=group(GROUP_EXACT, value=(1., 0., 0.)))
    b = batch(e)
    for _ in range(5):
        b.advance(.1)
    assert b.emitters[0].count > 0


def test_old_rounds_are_skipped_without_looping():
    d = parse_particle_alo(system(quad_emitter())).emitters[0]
    ages, last, rounds = P.due_rounds(d, 1e6, 0., 0.)
    assert len(ages) == 50 and max(ages) < 5. and last == pytest.approx(1e6, abs=.1)


def test_freeze_without_skip_marks_the_emitter_frozen():
    b = batch(spread_emitter(11, {0x32: f32(1.)}))
    for _ in range(15):
        b.advance(.1)
    state = b.emitters[0]
    assert state.frozen and state.clock <= 1.
    (out,) = P.batch_vertices(b, state, CAMERA)
    assert out.centres == pytest.approx(state.pos[np.flatnonzero(state.age >= 0.)])


def test_randint_range_draws_as_randint():
    for lo, hi, n in ((0, 0, 5), (0, 1, 50), (-25, 0, 300), (0, 100, 1000), (7, 3, 40), (0, 40000, 64), (-3, -3, 0)):
        a, b = P.Random(11), P.Random(11)
        expected = a.randint(np.full(n, lo), np.full(n, hi))
        assert b.randint_range(n, lo, hi).tolist() == expected.tolist()
        assert a.state == b.state


def _sample_reference(table, t, byte):
    """pass53's per-entry sampling (masks over the linear part)."""
    i = t.astype(np.int64)
    out = np.empty(t.shape, dtype=np.int64 if byte else np.float64)
    low, high = i < 1, i >= 31
    mid = ~(low | high)
    out[low], out[high] = table[0], table[31]
    im, f = i[mid], t[mid] - i[mid]
    if byte:
        out[mid] = (table[im] * (1. - f) + table[im + 1].astype(np.float64) * f).astype(np.int64)
    else:
        out[mid] = (1. - f) * table[im] + f * table[im + 1]
    return out


def test_track_sampling_matches_the_per_entry_formula():
    rng = np.random.default_rng(2)
    t = np.concatenate(([0., .5, 1., 1.5, 30., 30.999, 31., 40.], rng.uniform(0., 31.5, 500)))
    floats = rng.uniform(-3., 9., 32).astype(np.float32)
    colours = rng.integers(0, 256, (4, 32)).astype(np.uint8)
    got = P.sample_float(floats, t)
    assert got.dtype == np.float64 and got.tobytes() == _sample_reference(floats, t, False).tobytes()
    rows = P.sample_bytes(colours, None, P.track_points(t))
    for k in range(4):
        assert rows[k].tolist() == _sample_reference(colours[k], t, True).tolist()


def _reference_vertices(system, state, camera, view_projection=None):
    """pass53's per-emitter vertex build (before the frame-time work), kept
    as the reference: [(instance, vertex bytes, centre bytes)]."""
    d = state.d
    alive = np.flatnonzero((state.age >= 0.) & state.enabled)
    if not alive.size:
        return []
    age = state.age[alive] / state.life[alive] * 31.
    size = np.maximum(.5 * _sample_reference(d.tracks[4].table, age, False) * (1. + state.random_scale[alive]), 0.)
    channels = [np.clip(_sample_reference(d.tracks[i].table, age, True) + state.colour_offset[alive, i], 0, 255)
                .astype(np.float64) for i in range(4)]
    side = max(1, int(math.isqrt(max(1, d.texture_size))))
    index = _sample_reference(d.tracks[5].table, age, False).astype(np.int64)
    du = 1. / side
    rot = (state.angle[alive] * (P.ROTATION_STEPS / P.TWO_PI)).astype(np.int64)
    if d.random_rotation_direction:
        rot = np.where(state.reverse[alive], 255 - rot, rot)
    rot = np.clip(rot, 0, 255)
    u, v = (index % side) * du, (index // side) * du
    uv = np.empty((len(alive), d.vertices, 2))
    if d.vertices == 4:
        uv[:, :, 0] = np.stack((u, u, u + du, u + du), axis=1)
        uv[:, :, 1] = np.stack((v + du, v, v, v + du), axis=1)
    else:
        uv[:, :, 0] = np.stack((u + .5 * du, u + du, u), axis=1)
        uv[:, :, 1] = np.stack((v, v + du, v + du), axis=1)
    inst = state.instance_of(alive)
    colour = P._pack(channels, d, rot)
    sel = np.arange(len(alive))
    fade = None
    if d.weather:
        centre = P.weather_centre(camera, d)
        centres = centre + P.wrap_cube(state.pos[alive] - centre, d.position.side)
        if d.weather_fade_length != 0.:
            dist = np.linalg.norm(centres - camera.eye, axis=1)
            fade = np.clip((dist - d.weather_fade_start) / d.weather_fade_length, 0., 1.)
    else:
        centres = system.world_points(state, alive)
    if view_projection is not None:
        starts = np.flatnonzero(np.r_[True, inst[1:] != inst[:-1]])
        low = np.minimum.reduceat(centres, starts, axis=0) - P._reach(d)
        high = np.maximum.reduceat(centres, starts, axis=0) + P._reach(d)
        corners = np.where(P._BOX_CORNERS[None], high[:, None, :], low[:, None, :])
        clip = corners @ view_projection[:3] + view_projection[3]
        w = clip[..., 3]
        out = (np.all(clip[..., 0] > w, axis=1) | np.all(clip[..., 0] < -w, axis=1)
               | np.all(clip[..., 1] > w, axis=1) | np.all(clip[..., 1] < -w, axis=1)
               | np.all(clip[..., 2] > w, axis=1) | np.all(clip[..., 2] < 0, axis=1) | np.all(w <= 0, axis=1))
        sel = sel[np.repeat(~out, np.diff(np.r_[starts, len(alive)]))]
        if not sel.size:
            return []
    if d.sorted and d.blend in (P.FROZEN_SORTED_BLENDS if state.frozen else P.SORTED_BLENDS) and not d.no_depth_test:
        dist = ((centres[sel] - camera.eye) ** 2).sum(axis=1)
        sel = sel[np.lexsort((-dist, inst[sel]))]
    alive, inst, centres = alive[sel], inst[sel], centres[sel]
    size, rot = size[sel], rot[sel]
    if fade is None:
        colour = colour[sel]
    else:
        channels = [c[sel] for c in channels]
        fade = fade[sel]
        if d.blend in (1, 4):
            for i in range(3):
                channels[i] = np.floor(channels[i] * fade)
        elif d.blend in (2, 5, 7):
            channels[3] = np.floor(channels[3] * fade)
        colour = P._pack(channels, d, rot)
    nv = d.vertices
    base = P.CORNERS[nv][rot]
    if d.world_oriented:
        if d.link_to_system:
            ax = system.rotations[inst][:, :, 0]
            ay = system.rotations[inst][:, :, 1]
            ax = ax / np.maximum(np.linalg.norm(ax, axis=1, keepdims=True), 1e-12)
            ay = ay / np.maximum(np.linalg.norm(ay, axis=1, keepdims=True), 1e-12)
            offsets = base[..., 0:1] * ax[:, None, :] + base[..., 1:2] * ay[:, None, :]
        else:
            offsets = base[..., 0:1] * np.array((1., 0., 0.)) + base[..., 1:2] * np.array((0., 1., 0.))
    else:
        offsets = base[..., 0:1] * camera.right + base[..., 1:2] * camera.up
    offsets = offsets * size[:, None, None]
    if d.has_tail:
        velocity = state.velocity[alive]
        if d.link_to_system:
            velocity = P._rotate_by(system.rotations, inst, velocity)
        tails = P._tails(d, velocity, centres, size, camera, nv)
        if tails is not None:
            mask, tail_offsets = tails
            offsets[mask] = tail_offsets
    vertices = np.empty((len(alive), nv), dtype=P.VERTEX)
    vertices["position"] = centres[:, None, :] + offsets
    vertices["colour"] = colour[:, None]
    vertices["uv"] = uv[sel]
    starts = np.flatnonzero(np.r_[True, inst[1:] != inst[:-1]])
    ends = np.r_[starts[1:], len(inst)]
    return [(int(inst[s]), vertices[s:e].reshape(-1).tobytes(), centres[s:e].tobytes())
            for s, e in zip(starts.tolist(), ends.tolist())]


def test_frame_batches_match_the_per_emitter_build():
    """One numpy pass over many emitters gives each emitter what pass53's
    per-emitter build gave (sorted and unsorted blends, triangles, tails,
    world-oriented and linked emitters, weather with its fade, culled
    instances, varying colour, scale and atlas tracks)."""
    tracks = ([track(10, 250, ((90, .3), (200, .7)), byte=True), track(255, 0, byte=True),
               track(30, 30, byte=True), track(255, 40, ((128, .5),), byte=True),
               track(4., 30., ((12., .4),)), track(0., 63.), track(.2, .4)])

    def spread_tracked(blend, props=None):
        base = {0x04: u32(blend), 0x0F: f32(10.), 0x2A: u32(20), 0x10: u32(64), 0x23: b"\x01"}
        base.update(props or {})
        return emitter(props=base, tracks=tracks, life=group(GROUP_EXACT, value=(10., 0., 0.)),
                       position=group(GROUP_BOX, low=(-40., -40., -40.), high=(40., 40., 40.)),
                       speed=group(GROUP_BOX, low=(-3., -3., 1.), high=(3., 3., 4.)))
    tail = emitter(props={0x0F: f32(5.), 0x2A: u32(10), 0x41: b"\x01", 0x42: f32(2.)}, tracks=tracks,
                   life=group(GROUP_EXACT, value=(5., 0., 0.)), speed=group(GROUP_EXACT, value=(10., 0., 0.)),
                   position=group(GROUP_BOX, low=(-9., -9., -9.), high=(9., 9., 9.)))
    rain = emitter(props={0x04: u32(2), 0x3D: b"\x01", 0x2A: u32(200), 0x0F: f32(1.), 0x3F: f32(5.),
                          0x40: f32(40.), 0x47: f32(30.)}, tracks=tracks,
                   life=group(GROUP_EXACT, value=(1., 0., 0.)), position=group(GROUP_CUBE, side=60.),
                   speed=group(GROUP_EXACT, value=(0., 0., -20.)))
    turn = np.array(((0., -1., 0.), (1., 0., 0.), (0., 0., 1.)))
    far = P.Transform(np.eye(3), np.array((0., -500., 0.)))     # behind the camera: culled
    systems = [batch(spread_tracked(2), spread_tracked(1, {0x05: u32(0)}), spread_tracked(11), tail,
                     spread_tracked(3, {0x2E: b"\x01"}), spread_tracked(1, {0x2E: b"\x01", 0x08: b"\x01"}),
                     transforms=(P.IDENTITY, far, P.Transform(turn * 2., np.array((30., 0., 0.)))), seed=3),
               batch(spread_tracked(5), quad_emitter(), seed=9), batch(rain, seed=5)]
    for b in systems:
        for _ in range(12):
            b.advance(.1)
    view = np.eye(4)
    view[:3, :3] = np.stack((CAMERA.right, CAMERA.up, -CAMERA.forward), axis=1)
    view[3, :3] = -CAMERA.eye @ view[:3, :3]
    projection = np.diag((1., 1., -1.0001, 0.))
    projection[3, 2], projection[2, 3] = -.10001, -1.
    items = [(b, s) for b in systems for s in b.emitters]
    for vp in (None, view @ projection):
        together = P.frame_batches(items, CAMERA, vp)
        assert sum(len(x) for x in together) > 10 and (vp is not None or all(together))
        for (b, s), got in zip(items, together):
            assert [(x.instance, x.vertices.tobytes(), x.centres.tobytes()) for x in got] == \
                   _reference_vertices(b, s, CAMERA, vp)
    culled = P.batch_vertices(systems[0], systems[0].emitters[0], CAMERA, view @ projection)
    assert [x.instance for x in culled] == [0, 2]


def test_a_held_system_keeps_its_snapshot():
    b = batch(quad_emitter())
    b.advance(.05)
    state = b.emitters[0]
    first = P.particle_data(b, state)
    b.held = True
    b.step(.1)
    assert P.particle_data(b, state) is first          # the frame keeps drawing the last snapshot
    b.held = False
    second = P.particle_data(b, state)
    assert second is not first and second["key"] == b.changes and second["alive"].size > first["alive"].size
    fresh = batch(quad_emitter())
    fresh.held = True                                   # its first step is queued: nothing to draw yet
    fresh.advance(.05)
    assert P.particle_data(fresh, fresh.emitters[0]) is None and fresh.emitters[0].cache is None
