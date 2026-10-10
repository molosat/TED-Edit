"""Synthetic retail map rotations; no game files or third-party numerics."""
import math
import random
import struct

import pytest

from eaw_formats.ted_format import RawBody, parse
from eaw_formats.ted_objects import _object_records, _transform_minis
from eaw_formats.ted_rotate import (DEG, HS, NZ_LIMIT, RotateReport, _encode_normal,
                                    _ray_cells, compute_terrain_shadows,
                                    cosf, f32, normal_table, rotate_map, sinf)
from ted_fixtures import chunk, mini, object_record


def bits(v):
    return struct.unpack('<I', struct.pack('<f', v))[0]


def from_bits(v):
    return struct.unpack('<f', struct.pack('<I', v))[0]


def path(*ids):
    return tuple(('c', ident) for ident in ids)


def node(ted, *ids):
    return ted.find_all(path(*ids))[0]


def field(record, ident):
    return next(m for m in _transform_minis(record) if m.mini_id == ident)


def map_bytes(n=9, heights=None, paint=None, *, mode=0, water=0, tilt=math.pi / 2,
              sun_z=0, objects=b'', team_ids=(), pairs=(), active=0, shadow_flag=None):
    heights = heights if heights is not None else [0] * (n * n)
    paint = paint if paint is not None else list(range(n * n))
    header = chunk(0, mini(0x10, struct.pack('<f', n * 20))
                   + mini(0x11, struct.pack('<f', n * 20)))
    props = mini(0x16, struct.pack('<I', mode)) + mini(0x15, struct.pack('<f', water))
    if shadow_flag is not None:
        props += mini(0x11, bytes([shadow_flag]))
    terrain = chunk(0x101, chunk(0, props)
                    + chunk(5, b''.join(struct.pack('<hBB', h, b2 % 256, 73)
                                        for h, b2 in zip(heights, paint)))
                    + chunk(6, b'opaque decals') + chunk(9, b'opaque tracks'))
    env = chunk(0x100, chunk(4, chunk(6, mini(0x0B, struct.pack('<f', tilt))
                                    + mini(0x08, struct.pack('<f', sun_z))))
                + chunk(8, mini(0x25, struct.pack('<I', active)) + mini(99, b'keep')))
    objs = chunk(0x102, chunk(0, b'') + chunk(1, objects) + chunk(8, b''))
    teams = chunk(2, b''.join(chunk(0x0B, mini(0x0C, struct.pack('<I', oid))
                                  + mini(0x0D, b'keep')
                                  + mini(0x0E, struct.pack('<f', -7))
                                  + mini(0x0F, struct.pack('<f', -8))) for oid in team_ids))
    return header + chunk(1, terrain + env + objs
                          + chunk(0x10A, struct.pack('<I', 0x80) * n * n)
                          + chunk(0x10B, b'opaque hint zones')) + teams + chunk(
                              3, struct.pack('<I', len(pairs))
                              + b''.join(struct.pack('<2f', *pair) for pair in pairs))


def vertices(ted):
    return list(struct.iter_unpack('<hBB', node(ted, 1, 0x101, 5).body.payload))


def codes(ted):
    payload = node(ted, 1, 0x10A).body.payload
    return struct.unpack(f'<{len(payload) // 4}I', payload)


def assert_refusal(ted, reason, angle=45, **kwargs):
    before, cached = ted.to_bytes(), ted._source
    with pytest.raises(ValueError, match=reason):
        rotate_map(ted, angle, **kwargs)
    assert ted.to_bytes() == before
    assert ted._source is cached


@pytest.mark.parametrize('angle,grid,objects', [
    (30, (0x3F5DB3D6, 0xBF000003), (0x3F5DB3D7, 0x3F000000)),
    (45, (0x3F3504F2, 0xBF3504F5), (0x3F3504F3, 0x3F3504F3)),
    (137.5, (0xBF3CBE36, 0xBF2CF37A), (0xBF3CBE35, 0x3F2CF37B)),
    (270, (0xB33BBD2E, 0x3F800000), (0x324CDE2E, 0xBF800000)),
])
def test_crt_trig_capture_bits(angle, grid, objects):
    a = f32(angle)
    th = f32(f32(360 - a) * DEG)
    th2 = f32(a * DEG)
    assert (bits(cosf(th)), bits(sinf(th))) == grid
    assert (bits(cosf(th2)), bits(sinf(th2))) == objects


def test_normal_table_capture_bits():
    table = normal_table()
    assert isinstance(table, tuple) and len(table) == 256
    expected = {0: (0x3F800000, 0, 0),
                1: (0xBF5105EB, 0xB39949CA, 0x3F13CD3A),
                2: (0xB2D8C845, 0x3F13CD3A, 0x3F5105EC),
                254: (0xBF0AFBE3, 0x3C5A5BF0, 0x3F56F5C6),
                255: (0, 0, 0x3F800000)}
    for i, triple in expected.items():
        assert tuple(map(bits, table[i])) == triple
    assert sum(e[2] < NZ_LIMIT for e in table) == 236


def test_normal_candidate_filter_matches_full_f32_scan_and_ties():
    rng, table = random.Random(24), normal_table()
    samples = list(table)
    samples += [tuple(a + b for a, b in zip(table[i], table[i + 1]))
                for i in range(254)]
    samples += [(rng.uniform(-1, 1), rng.uniform(-1, 1), rng.random()) for _ in range(100)]
    for sample in samples:
        length = math.sqrt(sum(v * v for v in sample))
        normal = tuple(f32(v / length) for v in sample)
        dots = [f32(f32(f32(normal[0] * e[0]) + f32(normal[1] * e[1]))
                    + f32(normal[2] * e[2])) for e in table]
        assert _encode_normal(normal, table) == dots.index(max(dots))
    assert _encode_normal((0, 0, 0), table) == 0  # First maximum wins.


@pytest.mark.parametrize('angle,cos_bits,sin_bits', [
    (30, 0x3F5DB3D6, 0xBF000003), (45, 0x3F3504F2, 0xBF3504F5),
    (137.5, 0xBF3CBE36, 0xBF2CF37A), (270, 0xB33BBD2E, 0x3F800000),
])
def test_flat_footprint_and_nearest_paint(angle, cos_bits, sin_bits):
    n, cx = 9, 90.0
    ted = parse(map_bytes(n, [1234] * (n * n)))
    rotate_map(ted, angle)
    c, s = from_bits(cos_bits), from_bits(sin_bits)
    expected = []
    for j in range(n):
        for i in range(n):
            rx, ry = float(i * 20 - cx), float(j * 20 - cx)
            x = f32(f32(f32(rx * c) - f32(ry * s)) + cx)
            y = f32(f32(f32(rx * s) + f32(ry * c)) + cx)
            if 0 <= x < 180 and 0 <= y < 180:
                ix = min(n - 1, math.floor(f32(f32(from_bits(0x3D4CCCCD) * x) + 0.5)))
                iy = min(n - 1, math.floor(f32(f32(from_bits(0x3D4CCCCD) * y) + 0.5)))
                expected.append((1234, iy * n + ix, 255))
            else:
                expected.append((0, 0, 255))  # u32 FF000000, before and after mode-0 light.
    assert vertices(ted) == expected


def test_half_turn_asymmetric_grid():
    # The centre is N*20/2, so a half turn reads (N-x,N-y), clamped
    # to the final vertex: source row/column 0 falls outside the footprint.
    n = 4
    ted = parse(map_bytes(n, [-1000 - 40 * y - 8 * x for y in range(n) for x in range(n)]))
    rotate_map(ted, 180)
    got = vertices(ted)
    assert [v[1] for v in got] == [0, 0, 0, 0,
                                  0, 15, 14, 13,
                                  0, 11, 10, 9,
                                  0, 7, 6, 5]
    for y in range(1, n):
        for x in range(1, n):
            expected = -1000 - 40 * (n - y) - 8 * (n - x)
            assert got[y * n + x][0] == expected
    assert all(got[k] == (0, 0, 255) for k in (0, 1, 2, 3, 4, 8, 12))


def test_bilinear_resampling_on_linear_height_plane():
    n = 8
    ted = parse(map_bytes(n, [100 * x + 200 * y for y in range(n) for x in range(n)]))
    rotate_map(ted, 45)
    got = vertices(ted)
    # Inverse 45-degree sampling of destination (100,80) reads approximately
    # (94.1421,65.8579): 5*x+10*y = 1129.2893, truncated to 1129.
    assert got[4 * n + 5] == (1129, 3 * n + 5, 255)
    # Destination (80,100) reads (94.1421,94.1421), height 1412.1320.
    assert got[5 * n + 4] == (1412, 5 * n + 5, 255)


def test_flat_passability_border_ring_and_authored_codes_replaced():
    n = 9
    ted = parse(map_bytes(n))
    rotate_map(ted, 45)
    assert codes(ted) == tuple(1 if 2 <= x < n - 2 and 2 <= y < n - 2 else 2
                              for x in range(n) for y in range(n))


def test_steep_ramp_is_impassable():
    n = 9
    ted = parse(map_bytes(n, [x * 3000 for y in range(n) for x in range(n)]))
    rotate_map(ted, 45)
    assert set(codes(ted)) == {2}


def test_asymmetric_passability_is_transposed_and_angle_independent():
    n = 9
    # Only x >= 5 touches the cliff. In the transposed plane those are
    # contiguous storage rows, independent of the actual rotation angle.
    raw = map_bytes(n, [15000 if x >= 6 else 0 for y in range(n) for x in range(n)])
    a, b = parse(raw), parse(raw)
    rotate_map(a, 30)
    rotate_map(b, 137.5)
    expected = tuple(1 if 2 <= x <= 4 and 2 <= y <= 6 else 2
                     for x in range(n) for y in range(n))
    assert codes(a) == codes(b) == expected
    assert node(a, 1, 0x101, 5).body.payload != node(b, 1, 0x101, 5).body.payload


def reference_bake(n, heights, mode, water, sun_z, tilt):
    """Independent all-triangle segment bake; deliberately no traversal/pruning."""
    sun_z, tilt, water = f32(sun_z), f32(tilt), f32(water)
    d = (math.cos(tilt) * math.sin(sun_z),
         -math.cos(tilt) * math.cos(sun_z), math.sin(tilt))

    def sub(a, b):
        return tuple(x - y for x, y in zip(a, b))

    def cross(a, b):
        return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2],
                a[0] * b[1] - a[1] * b[0])

    def dot(a, b):
        return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]

    def hit(p0, e, a, b, c):
        e1, e2 = sub(b, a), sub(c, a)
        p = cross(e, e2)
        det = dot(e1, p)
        if abs(det) < 1e-4:
            return False
        inv = 1 / det
        s = sub(p0, a)
        u = dot(s, p) * inv
        if not 0 <= u <= 1:
            return False
        q = cross(s, e1)
        w = dot(e, q) * inv
        if w < 0 or u + w > 1:
            return False
        return 0 < dot(e2, q) * inv < 1

    vs = [[(x * 20.0, y * 20.0, heights[y * n + x] * HS)
           for x in range(n)] for y in range(n)]
    triangles = []
    for y in range(n - 1):
        for x in range(n - 1):
            a, b, c, last = vs[y][x], vs[y][x + 1], vs[y + 1][x + 1], vs[y + 1][x]
            triangles.extend(((a, b, c), (a, c, last)))
    raw = []
    for row in vs:
        lights = []
        for v in row:
            p0 = tuple(a + b for a, b in zip(v, d))
            p1 = tuple(a + 10000 * b for a, b in zip(v, d))
            e = sub(p1, p0)
            water_hit = mode and e[2] != 0 and 0 < (water - p0[2]) / e[2] < 1
            lights.append(0 if water_hit or any(hit(p0, e, *tri) for tri in triangles) else 255)
        raw.append(lights)
    unblurred = [row[:] for row in raw]
    for y in range(1, n - 1):
        for x in range(1, n - 1):
            raw[y][x] = sum(raw[j][i] for j in range(y - 1, y + 2)
                            for i in range(x - 1, x + 2)) // 9
    return unblurred, [v for row in raw for v in row]


@pytest.mark.parametrize('tilt', [0, 0.25, math.pi / 2])
def test_flat_no_water_is_fully_lit(tilt):
    ted = parse(map_bytes(7, tilt=tilt))
    compute_terrain_shadows(ted)
    assert {v[2] for v in vertices(ted)} == {255}


def test_spike_shadow_and_raster_blur():
    n = 7
    heights = [0] * (n * n)
    heights[3 * n + 3] = 3000
    ted = parse(map_bytes(n, heights, tilt=0.25, sun_z=0))
    raw, expected = reference_bake(n, heights, 0, 0, 0, 0.25)
    # Sun points toward -y along x=3's cell border. Only vertices behind
    # the spike in that column are blocked; the spike and side columns see sun.
    assert raw == [[0 if x == 3 and y >= 4 else 255 for x in range(n)] for y in range(n)]
    compute_terrain_shadows(ted)
    lights = [v[2] for v in vertices(ted)]
    assert lights == expected
    assert lights[3 * n + 2:3 * n + 5] == [226, 223, 223]
    # Raster-order sums here are 1720, 1628, 1897 (divide by 9).
    assert lights[4 * n + 2:4 * n + 5] == [191, 180, 210]
    assert lights[6 * n + 3] == 0  # Raw border ring is never blurred.


@pytest.mark.parametrize('mode,expected', [(1, 0), (0, 255)])
def test_flat_below_water_render_mode(mode, expected):
    ted = parse(map_bytes(7, mode=mode, water=20, tilt=0.25))
    compute_terrain_shadows(ted)
    assert {v[2] for v in vertices(ted)} == {expected}


@pytest.mark.parametrize('water,tilt,expected', [(0, 0.25, 255), (0.5, math.pi / 2, 255),
                                               (20, 0, 255), (20000, 0.25, 255)])
def test_water_segment_endpoints_and_parallel_ray(water, tilt, expected):
    ted = parse(map_bytes(6, mode=1, water=water, tilt=tilt))
    compute_terrain_shadows(ted)
    assert {v[2] for v in vertices(ted)} == {expected}


@pytest.mark.parametrize('sun_z,tilt', [(0, 0.15), (0, 0), (0, -0.3),
                                     (0.7, 0.45), (math.pi / 2, 0.1),
                                     (-1.9, 0.25), (2.8, -0.2), (0.4, math.pi / 2)])
def test_fast_bake_equals_brute_force_on_seeded_rough_maps(sun_z, tilt):
    rng = random.Random(241010)
    for n in (6, 9, 12):
        heights = [rng.randint(-3000, 5000) for _ in range(n * n)]
        ted = parse(map_bytes(n, heights, sun_z=sun_z, tilt=tilt))
        _, expected = reference_bake(n, heights, 0, 0, sun_z, tilt)
        compute_terrain_shadows(ted)
        assert [v[2] for v in vertices(ted)] == expected


def test_dda_supercover_corners_borders_and_vertical_projection():
    cells = list(_ray_cells(1, 1, 100, 100, 6))
    assert {(x, y) for x, y, _, _ in cells} == (
        {(i, i) for i in range(5)} | {(i + 1, i) for i in range(4)}
        | {(i, i + 1) for i in range(4)})
    assert {(x, y) for x, y, _, _ in _ray_cells(40, 99, 0, -100, 6)} == (
        {(x, y) for x in (1, 2) for y in range(5)})
    assert {(x, y) for x, y, _, _ in _ray_cells(40, 40, 0, 0, 6)} == (
        {(x, y) for x in (1, 2) for y in (1, 2)})
    assert {(x, y) for x, y, _, _ in _ray_cells(99, 99, -100, -100, 6)} == (
        {(x, y) for x, y, _, _ in cells})
    # Near-corner side intervals must include their whole possible z range.
    near = list(_ray_cells(1, 1, 100, 100 + 1e-11, 6))
    side = next((start, end) for x, y, start, end in near if (x, y) == (0, 1))
    assert side == (19 / (100 + 1e-11), 19 / 100)


def test_compute_shadows_preserves_all_other_bytes_and_is_idempotent():
    rng = random.Random(24)
    ted = parse(map_bytes(9, [rng.randrange(-500, 2500) for _ in range(81)], tilt=0.3))
    before = ted.to_bytes()
    original = node(ted, 1, 0x101, 5).body.payload
    compute_terrain_shadows(ted)
    baked = ted.to_bytes()
    payload = node(ted, 1, 0x101, 5).body.payload
    assert all(payload[i:i + 3] == original[i:i + 3] for i in range(0, len(payload), 4))
    node(ted, 1, 0x101, 5).body = RawBody(original)
    assert ted.to_bytes() == before  # Every other chunk is byte-identical.
    node(ted, 1, 0x101, 5).body = RawBody(payload)
    compute_terrain_shadows(ted)
    assert ted.to_bytes() == baked
    assert ted._source is None


def test_flat_rotation_needs_no_lighting_inputs_and_matches_rotate_then_bake():
    heights = [3000 if x == 5 and y == 6 else 0 for y in range(12) for x in range(12)]
    raw = map_bytes(12, heights, mode=1, water=10, tilt=0.3)
    baked, flat, absent = parse(raw), parse(raw), parse(raw)
    node(absent, 1, 0x101, 0).body.minis.clear()
    node(absent, 1).body.children.remove(node(absent, 1, 0x100))
    assert rotate_map(absent, 30, light='flat').light_rule == 'flat'
    assert {v[2] for v in vertices(absent)} == {255}
    rotate_map(flat, 30, light='flat')
    assert rotate_map(baked, 30).light_rule == 'terrain-shadow-bake'
    a, b = vertices(flat), vertices(baked)
    assert [v[:2] for v in a] == [v[:2] for v in b]
    assert {v[2] for v in a} == {255}
    compute_terrain_shadows(flat)
    assert flat.to_bytes() == baked.to_bytes()


def flag(ted):
    return next(m for m in node(ted, 1, 0x101, 0).body.minis if m.mini_id == 0x11).payload


@pytest.mark.parametrize('start', [0, 1])
def test_shadow_valid_flag_follows_bake_and_plain_rotate(start):
    # OBSERVED pass 24: Ctrl+E saves terrain-props mini 0x11 = 1; a plain
    # Rotate Map (bake, then the clearing terrain update) saves 0.
    raw = map_bytes(9, shadow_flag=start)
    baked, flat, rotated = parse(raw), parse(raw), parse(raw)
    compute_terrain_shadows(baked)
    rotate_map(flat, 30, light='flat')
    rotate_map(rotated, 30)
    assert (flag(baked), flag(flat), flag(rotated)) == (b'\x01', b'\x00', b'\x01')


@pytest.mark.parametrize('payload', [b'', b'\x01\x00'])
def test_malformed_shadow_valid_flag_is_atomic(payload):
    ted = parse(map_bytes(9, shadow_flag=0))
    next(m for m in node(ted, 1, 0x101, 0).body.minis if m.mini_id == 0x11).payload = payload
    before = ted.to_bytes()
    for call in (lambda: compute_terrain_shadows(ted), lambda: rotate_map(ted, 30)):
        with pytest.raises(ValueError, match='shadow-valid flag'):
            call()
        assert ted.to_bytes() == before


def test_active_environment_occurrence_order():
    ted = parse(map_bytes(5, mode=1, water=0.5))
    second = parse(map_bytes(5, tilt=math.pi / 2))
    node(ted, 1, 0x100, 4).body.children.append(node(second, 1, 0x100, 4, 6))
    node(ted, 1, 0x100, 8).body = RawBody(mini(0x25, struct.pack('<I', 1)) + mini(99, b'keep'))
    rotate_map(ted, 45)
    assert {v[2] for v in vertices(ted)} == {255}


def with_mirror(oid, crc, pos, rot, mirror=(9, 8, 7)):
    return object_record(oid, crc, pos, rot, rot_mirror=mirror)


def test_objects_margin_order_yaw_mirror_z_and_vertical_offsets():
    # At 180 degrees these map to x=100.125 (kept), 99.875 (deleted),
    # 200.125 (deleted), and 150 (kept); y stays at the centre.
    objs = (with_mirror(1, 55, (199.875, 150, 999), (0.1, 0.2, 250))
            + object_record(2, 66, (200.125, 150, 999), (0, 0, 1))
            + chunk(0x777, b'non-object record')
            + object_record(3, 66, (99.875, 150, 999), (0, 0, 1))
            + with_mirror(4, 77, (150, 150, 999), (0, 0, 0))
            + with_mirror(5, 88, (150, 150, 999), (0, 0, -10)))
    ted = parse(map_bytes(15, [2048] * 225, objects=objs))
    before = {struct.unpack('<I', field(r, 0).payload)[0]:
              (field(r, 5).payload, field(r, 0x12).payload)
              for r in _object_records(ted) if struct.unpack('<I', field(r, 0).payload)[0] in (4, 5)}
    report = rotate_map(ted, 180, vertical_offsets={55: 7.25})
    assert report == RotateReport((2, 3), 'terrain-shadow-bake')
    records = _object_records(ted)
    assert [struct.unpack('<I', field(r, 0).payload)[0] for r in records] == [1, 4, 5]
    assert [r.type_id for r in node(ted, 1, 0x102, 1).body.children] == [0x44C, 0x777, 0x44C, 0x44C]
    first = records[0]
    nx, ny, nz = struct.unpack('<3f', field(first, 4).payload)
    assert nx == 100.125 and ny == pytest.approx(150, abs=2e-5)
    assert nz == 2048 * HS + 7.25
    assert struct.unpack('<3f', field(first, 5).payload)[2] == 70
    assert field(first, 0x12).payload == field(first, 5).payload
    for record in records[1:]:
        oid = struct.unpack('<I', field(record, 0).payload)[0]
        assert (field(record, 5).payload, field(record, 0x12).payload) == before[oid]
        assert struct.unpack('<3f', field(record, 4).payload) == (150, 150, 2048 * HS)
    assert ted._source is None


def test_object_z_samples_new_asymmetric_grid():
    # (140,120) turns to (180,200). The NEW grid there has h=152;
    # sampling the old grid at the new position would incorrectly give 232.
    n = 16
    ted = parse(map_bytes(n, [x * 8 + y * 16 for y in range(n) for x in range(n)],
                          objects=object_record(1, 55, (140, 120, -999), (0, 0, 1), rot_mirror=None)))
    rotate_map(ted, 180)
    record = _object_records(ted)[0]
    assert struct.unpack('<3f', field(record, 4).payload) == (180, 200, 152 * HS)
    assert not any(m.mini_id == 0x12 for m in _transform_minis(record))


def test_success_preserves_hints_overlays_optional_roots_and_heap_pointers():
    ted = parse(map_bytes(15, objects=object_record(1, 55, (150, 150, 0), (1, 2, 3)), team_ids=(1,)))
    paths = [(1, 0x10B), (1, 0x101, 9), (1, 0x101, 6)]
    before = {ids: node(ted, *ids) for ids in paths}
    encoded = parse(ted.to_bytes())
    pointer = _object_records(ted)[0].body.children[0]
    pointer_bytes = [(m.mini_id, m.payload) for m in pointer.body.minis]
    rotate_map(ted, 45)
    for ids in paths:
        assert node(ted, *ids) is before[ids]
        assert node(ted, *ids) == node(encoded, *ids)
    assert [(m.mini_id, m.payload) for m in pointer.body.minis] == pointer_bytes
    assert ted.to_bytes(use_cache=True) == ted.to_bytes()


@pytest.mark.parametrize('angle', [0, 360, -5, float('nan'), True, float('inf'), '45', None])
def test_invalid_angles_are_atomic(angle):
    assert_refusal(parse(map_bytes()), 'angle must', angle)


@pytest.mark.parametrize('payload', [b'', b'x', bytes(20), bytes(63)])
def test_non_square_grid_is_atomic(payload):
    ted = parse(map_bytes())
    node(ted, 1, 0x101, 5).body = RawBody(payload)
    assert_refusal(ted, r'4\*N\*N')


def test_passability_length_is_atomic():
    ted = parse(map_bytes())
    node(ted, 1, 0x10A).body = RawBody(bytes(4))
    assert_refusal(ted, 'passability grid length')


@pytest.mark.parametrize('ident', [0x10, 0x11])
def test_world_dimension_mismatch_is_atomic(ident):
    ted = parse(map_bytes())
    next(m for m in node(ted, 0).body.minis if m.mini_id == ident).payload = struct.pack('<f', 181)
    assert_refusal(ted, 'world_width/world_height')


def test_absent_world_dimensions_are_supported():
    ted = parse(map_bytes())
    node(ted, 0).body.minis.clear()
    rotate_map(ted, 45)
    assert node(ted, 0).body.minis == []


@pytest.mark.parametrize('ident', [0x15, 0x16])
def test_missing_water_minis_are_atomic(ident):
    ted = parse(map_bytes())
    props = node(ted, 1, 0x101, 0).body.minis
    props.remove(next(m for m in props if m.mini_id == ident))
    assert_refusal(ted, 'water')


@pytest.mark.parametrize('payload', [b'', mini(1, bytes(4)), mini(0x25, b'x'),
                                      mini(0x25, bytes(4)) + b'x', bytes((0x25, 4, 0))])
def test_malformed_active_environment_minis_are_atomic(payload):
    ted = parse(map_bytes())
    node(ted, 1, 0x100, 8).body = RawBody(payload)
    assert_refusal(ted, 'active environment')


def test_out_of_range_environment_is_atomic():
    assert_refusal(parse(map_bytes(active=1)), 'active environment index')


def test_missing_sun_tilt_is_atomic():
    ted = parse(map_bytes())
    node(ted, 1, 0x100, 4, 6).body.minis.clear()
    assert_refusal(ted, 'sun tilt')


@pytest.mark.parametrize('ident', [0, 8])
def test_unsupported_object_chunks_are_atomic(ident):
    ted = parse(map_bytes())
    node(ted, 1, 0x102, ident).body = RawBody(b'unsupported')
    assert_refusal(ted, 'non-empty unsupported')


def test_teams_remove_deleted_entry_and_rewrite_kept_fractions_in_order():
    objects = (object_record(7, 55, (0, 0, 0), (0, 0, 1))
               + object_record(8, 55, (125, 140, 0), (0, 0, 1))
               + object_record(9, 55, (150, 160, 0), (0, 0, 1)))
    ted = parse(map_bytes(15, objects=objects, team_ids=(9, 7, 8)))
    entries = node(ted, 2).body.children
    originals = {id(e): [(m.mini_id, m.payload) for m in e.body.minis[:2]] for e in entries}
    report = rotate_map(ted, 137.5)
    assert report.deleted_object_ids == (7,)
    surviving = node(ted, 2).body.children
    assert surviving == [entries[0], entries[2]]
    positions = {struct.unpack('<I', field(r, 0).payload)[0]:
                 struct.unpack('<3f', field(r, 4).payload)[:2] for r in _object_records(ted)}
    for e in surviving:
        assert [(m.mini_id, m.payload) for m in e.body.minis[:2]] == originals[id(e)]
        key = struct.unpack('<I', e.body.minis[0].payload)[0]
        assert [m.payload for m in e.body.minis[2:]] == [
            struct.pack('<f', f32(f32(v) / f32(f32(15) * 20))) for v in positions[key]]


@pytest.mark.parametrize('objects', [b'', object_record(7, 55, (150, 150, 0), (0, 0, 1)) * 2])
def test_dangling_or_ambiguous_team_key_is_atomic(objects):
    assert_refusal(parse(map_bytes(15, objects=objects, team_ids=(7,))), 'exactly one kept object')


@pytest.mark.parametrize('malformation', ['missing', 'wrong-size', 'extra', 'wrong-entry', 'raw'])
def test_malformed_team_table_is_atomic(malformation):
    ted = parse(map_bytes(15, objects=object_record(7, 55, (0, 0, 0), (0, 0, 1)), team_ids=(7,)))
    entry = node(ted, 2).body.children[0]
    if malformation == 'missing':
        entry.body.minis.pop()
    elif malformation == 'wrong-size':
        entry.body.minis[0].payload = bytes(3)
    elif malformation == 'extra':
        entry.body.minis.append(entry.body.minis[0])
    elif malformation == 'wrong-entry':
        entry.type_id = 0x99
    else:
        node(ted, 2).body = RawBody(b'opaque')
    assert_refusal(ted, 'team')


@pytest.mark.parametrize('angle', [30, 137.5, 270])
def test_root_three_pairs_rotate_like_objects_without_deletion(angle):
    pairs = ((140.25, 160.5), (-100, 500), (0, 0))
    ted = parse(map_bytes(15, pairs=pairs,
                          objects=object_record(1, 55, (*pairs[0], 0), (0, 0, 1))))
    rotate_map(ted, angle)
    c, s = cosf(f32(f32(angle) * DEG)), sinf(f32(f32(angle) * DEG))
    expected = []
    for x, y in pairs:
        dx, dy = f32(x - 150), f32(y - 150)
        expected.append((f32(f32(f32(dx * c) - f32(dy * s)) + 150),
                         f32(f32(f32(dx * s) + f32(dy * c)) + 150)))
    payload = node(ted, 3).body.payload
    assert payload[:4] == struct.pack('<I', 3)
    assert payload[4:] == b''.join(struct.pack('<2f', *xy) for xy in expected)
    assert field(_object_records(ted)[0], 4).payload[:8] == payload[4:12]


@pytest.mark.parametrize('payload', [b'', bytes(3), struct.pack('<I', 1), struct.pack('<I', 0) + bytes(8)])
def test_malformed_root_three_is_atomic(payload):
    ted = parse(map_bytes())
    node(ted, 3).body = RawBody(payload)
    assert_refusal(ted, 'root 3 length')


@pytest.mark.parametrize('light', ['water-plane-blur', '', None, True, 123, []])
def test_invalid_light_is_atomic(light):
    assert_refusal(parse(map_bytes()), 'light must', light=light)


@pytest.mark.parametrize('ident,value', [(0x08, float('nan')), (0x08, float('inf')),
                                       (0x0B, 2**24), (0x0B, float('nan'))])
def test_bad_sun_angles_are_atomic_for_bake_and_rotate(ident, value):
    ted = parse(map_bytes())
    next(m for m in node(ted, 1, 0x100, 4, 6).body.minis if m.mini_id == ident).payload = struct.pack('<f', value)
    assert_refusal(ted, 'CRT trig input')
    before, cached = ted.to_bytes(), ted._source
    with pytest.raises(ValueError, match='CRT trig input'):
        compute_terrain_shadows(ted)
    assert ted.to_bytes() == before and ted._source is cached


@pytest.mark.parametrize('malformation,reason', [('grid', r'4\*N\*N'), ('water', 'water height'),
                                               ('sun-z', 'sun Z angle'), ('active', 'active environment')])
def test_compute_shadows_refusals_are_atomic(malformation, reason):
    ted = parse(map_bytes())
    if malformation == 'grid':
        node(ted, 1, 0x101, 5).body = RawBody(bytes(20))
    elif malformation == 'water':
        next(m for m in node(ted, 1, 0x101, 0).body.minis if m.mini_id == 0x15).payload = struct.pack('<f', float('nan'))
    elif malformation == 'sun-z':
        minis = node(ted, 1, 0x100, 4, 6).body.minis
        minis.remove(next(m for m in minis if m.mini_id == 0x08))
    else:
        node(ted, 1, 0x100, 8).body = RawBody(mini(0x25, struct.pack('<I', 99)))
    before, cached = ted.to_bytes(), ted._source
    with pytest.raises(ValueError, match=reason):
        compute_terrain_shadows(ted)
    assert ted.to_bytes() == before and ted._source is cached


@pytest.mark.parametrize('ident', [4, 5, 0x12])
def test_malformed_object_transform_is_atomic(ident):
    ted = parse(map_bytes(15, objects=with_mirror(1, 55, (150, 150, 0), (0, 0, 1))))
    field(_object_records(ted)[0], ident).payload = bytes(8)
    assert_refusal(ted, '12-byte|12 bytes')


def test_unreadable_object_list_is_atomic():
    ted = parse(map_bytes())
    node(ted, 1, 0x102, 1).body = RawBody(b'opaque')
    assert_refusal(ted, 'unreadable object records')


def test_non_progressing_yaw_wrap_is_atomic():
    ted = parse(map_bytes(15, objects=object_record(1, 55, (150, 150, 0), (0, 0, 1e30))))
    assert_refusal(ted, 'yaw is too large')


@pytest.mark.parametrize('off', [float('inf'), True, 'bad', 1e100])
def test_bad_vertical_offsets_are_atomic(off):
    ted = parse(map_bytes(15, objects=object_record(1, 55, (150, 150, 0), (0, 0, 1))))
    assert_refusal(ted, 'vertical offset|numeric range', vertical_offsets={55: off})
