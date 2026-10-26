"""Equivalence pins for the save-path cost work (TED-Edit RT10): every
faster form below is compared with the form it replaced, kept here as the
reference, on random and adversarial inputs, refusals included."""
import copy
import random
import struct
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eaw_formats import ted_format, ted_paint, ted_rotate, ted_sculpt, ted_terrain
from eaw_formats.ted_format import RawBody, TedParseError, parse, parse_reusing
from eaw_formats.ted_populate import PopulateRefusal
from eaw_formats.ted_terrain import LAYER_INDEX_MAX, TerrainRefusal
from ted_fixtures import height_grid, land_map, layer_list, retail_like_names
from test_ted_edit_parse_reuse import _real_map  # noqa: E402
from test_ted_rotate import map_bytes  # noqa: E402

# The reference loop's ``~byte_mask`` on a bool mask (an adversarial input
# both forms must handle alike) warns on Python 3.12+.
pytestmark = pytest.mark.filterwarnings("ignore:Bitwise inversion:DeprecationWarning")

_CELLS = (("c", 0x01), ("c", 0x101), ("c", 0x05))
_DIMS = (("c", 0x01), ("c", 0x101), ("c", 0x00))
_TERRAIN = (("c", 0x01), ("c", 0x101))


# --- the replaced forms (kernel the reference revision), verbatim but for their names -------

def reference_read_height_grid(ted):
    width, height, payload = ted_terrain._grid_parts(ted)
    cells_u32 = struct.unpack(f"<{width * height}I", payload)
    s16_values = tuple(
        ((value & 0xFFFF) - 0x10000) if (value & 0x8000)
        else (value & 0xFFFF)
        for value in cells_u32)
    heights = tuple(value * ted_terrain.HEIGHT_SCALE for value in s16_values)
    layer_indices = tuple((value >> 16) & 0xFF for value in cells_u32)
    return ted_terrain.HeightGrid(
        width=width, height=height, heights=heights,
        s16_values=s16_values, cells_u32=cells_u32,
        layer_indices=layer_indices)


def _reference_snapshot(ted, grid):
    target = reference_read_height_grid(ted)
    if (target.width != grid.width or target.height != grid.height
            or target.cells_u32 != grid.cells_u32):
        raise TerrainRefusal(
            "height-snapshot-mismatch",
            "target heightfield does not match the supplied snapshot")


def reference_write_height_grid(ted, grid, new_s16):
    expected_length = grid.width * grid.height
    if len(new_s16) != expected_length:
        raise TerrainRefusal(
            "invalid-s16",
            f"height plane has {len(new_s16)} entries; expected {expected_length}")
    for value in new_s16:
        if type(value) is not int or not -32768 <= value <= 32767:
            raise TerrainRefusal(
                "invalid-s16",
                "height plane entries must be signed 16-bit integers")
    _reference_snapshot(ted, grid)
    return ted_terrain._with_cells_payload(ted, struct.pack(
        f"<{expected_length}I",
        *[(cell & 0xFFFF0000) | (value & 0xFFFF)
          for cell, value in zip(grid.cells_u32, new_s16)]))


def reference_write_layer_indices(ted, grid, new_b2):
    expected_length = grid.width * grid.height
    if len(new_b2) != expected_length:
        raise TerrainRefusal(
            "invalid-layer-index",
            f"layer plane has {len(new_b2)} entries; expected {expected_length}")
    for value in new_b2:
        if type(value) is not int or not 0 <= value <= LAYER_INDEX_MAX:
            raise TerrainRefusal(
                "invalid-layer-index",
                f"layer plane entries must be integers in [0, {LAYER_INDEX_MAX}]")
    _reference_snapshot(ted, grid)
    return ted_terrain._with_cells_payload(ted, struct.pack(
        f"<{expected_length}I",
        *[(cell & 0xFF00FFFF) | (value << 16)
          for cell, value in zip(grid.cells_u32, new_b2)]))


def reference_sculpt_registry_gate(original_bytes, staged_bytes, *,
                                   original_tree=None, staged_tree=None):
    try:
        original_grid = reference_read_height_grid(parse_reusing(original_bytes, original_tree))
        staged_grid = reference_read_height_grid(parse_reusing(staged_bytes, staged_tree))
        staged_grid.s16_values
    except (TedParseError, TerrainRefusal) as exc:
        raise PopulateRefusal(
            "registry-gate", f"could not read staged heightfield: {exc}") from exc
    if (original_grid.width, original_grid.height) != (
            staged_grid.width, staged_grid.height):
        raise PopulateRefusal(
            "registry-gate", "staged heightfield dimensions changed")


def reference_paint_registry_gate(original_bytes, staged_bytes, *,
                                  original_tree=None, staged_tree=None):
    try:
        original = parse_reusing(original_bytes, original_tree)
        staged = parse_reusing(staged_bytes, staged_tree)
        original_grid = reference_read_height_grid(original)
        staged_grid = reference_read_height_grid(staged)
        original_table = ted_paint.read_layer_table(original)
        staged_table = ted_paint.read_layer_table(staged)
    except (TedParseError, TerrainRefusal) as exc:
        raise PopulateRefusal(
            "registry-gate", f"could not read staged map: {exc}") from exc
    if (original_grid.width, original_grid.height) != (
            staged_grid.width, staged_grid.height):
        raise PopulateRefusal("registry-gate", "staged heightfield dimensions changed")
    if any(not 0 <= v <= LAYER_INDEX_MAX for v in staged_grid.layer_indices):
        raise PopulateRefusal(
            "registry-gate", "staged layer index outside the loader bound [0, 63]")
    if original_table != staged_table:
        raise PopulateRefusal("registry-gate", "staged layer material table changed")


def _outcome(call):
    """What ``call`` did: its result, or the exception's type, class
    attribute and message (a refusal is compared in full)."""
    try:
        return ("ok", call())
    except Exception as exc:  # noqa: BLE001 - the comparison is the point
        return ("raised", type(exc).__name__, getattr(exc, "error_class", None), str(exc))


def _random_cells(rnd, count):
    special = [0, 0xFFFFFFFF, 0x00008000, 0x00007FFF, 0x0000FFFF, 0xFF000000,
               0x00FF0000, 0x003F8000, 0x80008000]
    return [rnd.choice(special) if rnd.random() < 0.2 else rnd.getrandbits(32)
            for _ in range(count)]


def _cells_map(width, height, cells, *, layers=None):
    return land_map(grid=height_grid(width, height, cells=cells, layers=layers))


# --- read_height_grid -------------------------------------------------------

@pytest.mark.parametrize("seed", range(12))
def test_read_height_grid_equals_the_per_sample_decode(seed):
    rnd = random.Random(seed)
    width, height = rnd.randint(2, 40), rnd.randint(2, 40)
    ted = parse(_cells_map(width, height, _random_cells(rnd, width * height)))
    assert ted_terrain.read_height_grid(ted) == reference_read_height_grid(ted)


def test_read_height_grid_gives_the_same_element_types():
    ted = parse(_cells_map(2, 2, [0x0000FFFF, 0x12348000, 0x7FFF, 0]))
    grid = ted_terrain.read_height_grid(ted)
    for field in ("cells_u32", "s16_values", "heights", "layer_indices"):
        value = getattr(grid, field)
        assert type(value) is tuple
        assert [type(v) for v in value] == [type(v) for v in getattr(
            reference_read_height_grid(ted), field)]
    assert grid.s16_values == (-1, -32768, 32767, 0)
    assert grid.layer_indices == (0, 0x34, 0, 0)


@pytest.mark.parametrize("mutate", [
    lambda ted: setattr(ted.find_all(_CELLS)[0].body, "payload",
                        ted.find_all(_CELLS)[0].body.payload[:-4]),
    lambda ted: setattr(ted.find_all(_DIMS)[0], "body", RawBody(b"bad")),
    lambda ted: ted.find_all(_TERRAIN)[0].body.children.append(
        copy.deepcopy(ted.find_all(_CELLS)[0])),
])
def test_read_height_grid_refuses_as_before(mutate):
    ted = parse(_cells_map(3, 2, list(range(6))))
    mutate(ted)
    assert _outcome(lambda: ted_terrain.read_height_grid(ted)) == _outcome(
        lambda: reference_read_height_grid(ted))
    assert _outcome(lambda: ted_terrain.read_height_grid(ted))[0] == "raised"


# --- the terrain writers ----------------------------------------------------

def _writer_cases(seed):
    rnd = random.Random(seed)
    width, height = rnd.randint(2, 24), rnd.randint(2, 24)
    count = width * height
    data = _cells_map(width, height, _random_cells(rnd, count))
    ted = parse(data, sealed=True)
    grid = ted_terrain.read_height_grid(ted)
    heights = [rnd.choice((-32768, 32767, -1, 0)) if rnd.random() < 0.1
               else rnd.randint(-32768, 32767) for _ in range(count)]
    layers = [rnd.randint(0, LAYER_INDEX_MAX) for _ in range(count)]
    return data, ted, grid, heights, layers


@pytest.mark.parametrize("seed", range(10))
def test_writers_stage_the_reference_bytes(seed):
    data, ted, grid, heights, layers = _writer_cases(seed)
    assert (ted_terrain.write_height_grid(ted, grid, heights).to_bytes()
            == reference_write_height_grid(ted, grid, heights).to_bytes())
    assert (ted_terrain.write_layer_indices(ted, grid, layers).to_bytes()
            == reference_write_layer_indices(ted, grid, layers).to_bytes())


def _snapshots(grid):
    """Snapshots the writers must refuse or accept exactly as before."""
    cells = list(grid.cells_u32)
    other = list(cells)
    other[-1] ^= 1
    def with_cells(values, **dims):
        return ted_terrain.HeightGrid(
            width=dims.get("width", grid.width), height=dims.get("height", grid.height),
            heights=grid.heights, s16_values=grid.s16_values,
            cells_u32=values, layer_indices=grid.layer_indices)
    return {
        "same": grid,
        "list-cells": with_cells(list(cells)),
        "float-cells": with_cells(tuple(float(v) for v in cells)),
        "bool-cells": with_cells(tuple(bool(v) if v in (0, 1) else v for v in cells)),
        "one-changed": with_cells(tuple(other)),
        "negative": with_cells(tuple([-1] + cells[1:])),
        "too-wide": with_cells(tuple([1 << 32] + cells[1:])),
        "short": with_cells(tuple(cells[:-1])),
        "long": with_cells(tuple(cells + [0])),
        "string": with_cells(tuple(["x"] + cells[1:])),
        "width": with_cells(tuple(cells), width=grid.width + 1),
        "height": with_cells(tuple(cells), height=grid.height + 1),
        "transposed": with_cells(tuple(cells), width=grid.height, height=grid.width),
    }


@pytest.mark.parametrize("seed", range(4))
def test_writers_refuse_and_accept_snapshots_as_before(seed):
    data, ted, grid, heights, layers = _writer_cases(seed)
    for name, snapshot in _snapshots(grid).items():
        count = snapshot.width * snapshot.height
        plane_h = (heights * 2)[:count]
        plane_l = (layers * 2)[:count]
        for new, reference in ((lambda: ted_terrain.write_height_grid(ted, snapshot, plane_h),
                                lambda: reference_write_height_grid(ted, snapshot, plane_h)),
                               (lambda: ted_terrain.write_layer_indices(ted, snapshot, plane_l),
                                lambda: reference_write_layer_indices(ted, snapshot, plane_l))):
            got = _outcome(lambda: new().to_bytes())
            want = _outcome(lambda: reference().to_bytes())
            assert got == want, name


@pytest.mark.parametrize("plane", [
    [0, 1, 2], [0, 1, 2, 3, 4], [0, 1, 2, True], [0, 1, 2, 3.0], [0, 1, 2, 40000],
    [0, 1, 2, -40000], [0, 1, 2, 64], [0, 1, 2, -1], [0, 1, 2, "3"],
])
def test_writers_refuse_planes_as_before(plane):
    ted = parse(_cells_map(2, 2, [1, 2, 3, 4]), sealed=True)
    grid = ted_terrain.read_height_grid(ted)
    for new, reference in ((ted_terrain.write_height_grid, reference_write_height_grid),
                           (ted_terrain.write_layer_indices, reference_write_layer_indices)):
        assert _outcome(lambda: new(ted, grid, plane).to_bytes()) == _outcome(
            lambda: reference(ted, grid, plane).to_bytes())


# --- writers that carry their bytes (restage_from) ---------------------------

@pytest.mark.parametrize("seed", range(6))
def test_restaged_writers_carry_the_bytes_a_full_encode_gives(seed):
    data, ted, grid, heights, layers = _writer_cases(seed)
    snapshot = ted.to_bytes()
    for write, plane in ((ted_terrain.write_height_grid, heights),
                         (ted_terrain.write_layer_indices, layers)):
        plain = write(ted, grid, plane)
        carried = write(ted, grid, plane, restage_from=data)
        assert ted_format.is_sealed(carried) and carried.deferred_verification
        assert carried.to_bytes(use_cache=True) == plain.to_bytes() == carried.to_bytes()
        assert carried.to_bytes(use_cache=True) == parse(carried.to_bytes()).to_bytes()
        assert carried == parse(plain.to_bytes())
    # The input tree and its bytes are untouched.
    assert ted.to_bytes() == snapshot == data and ted.to_bytes(use_cache=True) == data


def test_restage_from_falls_back_to_the_plain_copy_when_it_cannot_prove():
    data, ted, grid, heights, layers = _writer_cases(0)
    other = bytearray(data)
    other[-1] ^= 0xFF
    unsealed = parse(data)
    for tree, before in ((ted, bytes(other)),      # not the bytes of ``ted``
                         (unsealed, data),          # not a sealed parse
                         (ted, data[:-1])):
        out = ted_terrain.write_height_grid(tree, grid, heights, restage_from=before)
        assert not ted_format.is_sealed(out) and out._source is None
        assert out.to_bytes() == ted_terrain.write_height_grid(tree, grid, heights).to_bytes()


def test_restaged_passability_writer_carries_the_bytes_a_full_encode_gives():
    from eaw_formats import ted_passability
    from ted_fixtures import passability_map
    raw = passability_map([0x1, 0x2, 0x20, 0x80, 0x100, 0x1], width=3, height=2)
    ted = parse(raw, sealed=True)
    grid = ted_passability.read_passability_grid(ted, ted_terrain.read_height_grid(ted))
    codes = [0x100, 0x2, 0x1, 0x80, 0x100, 0x20]
    plain = ted_passability.write_passability_grid(ted, grid, codes)
    carried = ted_passability.write_passability_grid(ted, grid, codes, restage_from=raw)
    assert ted_format.is_sealed(carried) and carried.deferred_verification
    assert carried.to_bytes(use_cache=True) == plain.to_bytes() != raw
    assert ted.to_bytes(use_cache=True) == raw == ted.to_bytes()
    unsealed = ted_passability.write_passability_grid(parse(raw), grid, codes, restage_from=raw)
    assert not ted_format.is_sealed(unsealed) and unsealed.to_bytes() == plain.to_bytes()


def _rough_map(shadow_flag=0):
    rnd = random.Random(23)
    return map_bytes(12, [rnd.randrange(-500, 3500) for _ in range(144)], mode=1,
                     water=200, tilt=0.3, shadow_flag=shadow_flag)


@pytest.mark.parametrize("name", ["flag", "no-flag", "corellia"])
def test_restaged_bake_carries_the_bytes_a_full_encode_gives(name):
    raw = (_real_map(name) if name == "corellia"
           else _rough_map(0 if name == "flag" else None))
    ted = parse(raw, sealed=True)
    plain = ted_rotate.compute_terrain_shadows(ted, in_place=False)
    carried = ted_rotate.compute_terrain_shadows(ted, in_place=False, restage_from=raw)
    assert ted_format.is_sealed(carried) and carried.deferred_verification
    assert carried.to_bytes(use_cache=True) == plain.to_bytes() == carried.to_bytes()
    assert carried == parse(plain.to_bytes())
    assert plain.to_bytes() != raw
    assert ted.to_bytes(use_cache=True) == raw == ted.to_bytes()


def test_in_place_bake_ignores_restage_from():
    raw = _rough_map()
    ted = parse(raw)
    out = ted_rotate.compute_terrain_shadows(ted, restage_from=raw)
    assert out is ted and not ted_format.is_sealed(out) and out._source is None
    assert out.to_bytes() == ted_rotate.compute_terrain_shadows(parse(raw)).to_bytes()


# --- registry gates -----------------------------------------------------------

def _gate_pairs():
    names = retail_like_names()
    table = layer_list(names)
    base_cells = [(i % 7) << 16 | (i * 37 & 0xFFFF) for i in range(12)]
    original = _cells_map(4, 3, base_cells, layers=table)
    def rewrite(mutate, image=original):
        ted = parse(image)
        mutate(ted)
        return ted.to_bytes()
    staged_ok = _cells_map(4, 3, [c ^ 0x5 for c in base_cells], layers=table)
    high = list(base_cells)
    high[5] = (64 << 16) | 3
    highest = list(base_cells)
    highest[0] = (255 << 16)
    other_names = list(names)
    other_names[1] = other_names[1] + "_X"
    return original, {
        "ok": staged_ok,
        "layer-64": _cells_map(4, 3, high, layers=table),
        "layer-255": _cells_map(4, 3, highest, layers=table),
        "dims": _cells_map(3, 4, base_cells, layers=table),
        "short": rewrite(lambda ted: setattr(ted.find_all(_CELLS)[0].body, "payload", b"\x00" * 12)),
        "dims-chunk": rewrite(lambda ted: setattr(ted.find_all(_DIMS)[0], "body", RawBody(b"bad"))),
        "duplicate": rewrite(lambda ted: ted.find_all(_TERRAIN)[0].body.children.append(
            copy.deepcopy(ted.find_all(_CELLS)[0]))),
        "table": _cells_map(4, 3, base_cells, layers=layer_list(other_names)),
        "no-table": _cells_map(4, 3, base_cells),
        "garbage": struct.pack("<II", 0x01, 1),
    }


@pytest.mark.parametrize("gate, reference", [
    (ted_sculpt.registry_gate, reference_sculpt_registry_gate),
    (ted_paint.registry_gate, reference_paint_registry_gate),
])
def test_registry_gates_give_the_reference_verdicts(gate, reference):
    original, staged = _gate_pairs()
    verdicts = set()
    for name, image in staged.items():
        for a, b in ((original, image), (image, original)):
            got = _outcome(lambda: gate(a, b))
            assert got == _outcome(lambda: reference(a, b)), name
            verdicts.add(got[0])
            # The caller's parses, where they read, give the same verdicts.
            try:
                trees = {"original_tree": parse(a, sealed=True), "staged_tree": parse(b, sealed=True)}
            except TedParseError:
                continue
            assert _outcome(lambda: gate(a, b, **trees)) == got, name
    assert verdicts == {"ok", "raised"}


# --- differential_gate_multi: vectorised and reference forms ---------------

@pytest.fixture
def every_patch_vectorised(monkeypatch):
    monkeypatch.setattr(ted_sculpt, "_NUMPY_PATCH_MIN", 1)


def _reference_outcome(monkeypatch, call):
    with monkeypatch.context() as m:
        m.setattr(ted_sculpt, "_numpy", lambda: None)
        return _outcome(call)


def _gate_inputs(rnd):
    width, height = rnd.randint(2, 12), rnd.randint(2, 12)
    count = width * height
    original = _cells_map(width, height, _random_cells(rnd, count)) + b"tail"
    staged = bytearray(original)
    off = parse(original).find_all(_CELLS)[0].src_span.offset + 8
    return original, staged, off, count


def _expected_values(rnd, count):
    kind = rnd.randrange(6)
    if kind == 0:
        return tuple(rnd.getrandbits(32) for _ in range(count))
    if kind == 1:
        return [rnd.randint(-(1 << 40), 1 << 40) for _ in range(count)]
    if kind == 2:
        return tuple(rnd.randint(-32768, 32767) for _ in range(count))
    if kind == 3:
        return tuple(rnd.getrandbits(64) for _ in range(count))       # uint64 range
    if kind == 4:
        return [rnd.choice((True, False, 7, -7)) for _ in range(count)]
    return tuple(rnd.getrandbits(70) - (1 << 69) for _ in range(count))   # object dtype


@pytest.mark.parametrize("seed", range(60))
def test_vectorised_patches_match_the_reference(seed, monkeypatch, every_patch_vectorised):
    rnd = random.Random(seed)
    original, staged, off, count = _gate_inputs(rnd)
    mask = rnd.choice((0x0000FFFF, 0x00FF0000, 0xFF000000, 0xFFFFFFFF, 0xFF00FFFF, -1, 1 << 40 | 0xFF))
    selected = frozenset(rnd.sample(range(count), rnd.randint(1, count)))
    expected = _expected_values(rnd, count)
    # Staged: the reference's own expected file, then (half the time) one
    # byte flipped inside or outside the selection.
    _reference = ted_sculpt._patch_python
    want_file = bytearray(original)
    try:
        _reference(want_file, original, off, ted_sculpt.Patch(selected, expected, mask))
    except Exception:  # noqa: BLE001 - the outcome comparison covers it
        pass
    staged = bytearray(want_file)
    if rnd.random() < 0.5:
        staged[rnd.randrange(len(staged))] ^= 1 << rnd.randrange(8)
    staged = bytes(staged)
    call = lambda: ted_sculpt.differential_gate(original, staged, selected, expected, byte_mask=mask)
    assert _outcome(call) == _reference_outcome(monkeypatch, call)


@pytest.mark.parametrize("label, selected, expected", [
    ("index-past-chunk", lambda count: frozenset({0, count}), lambda count: list(range(count + 1))),
    ("index-past-file", lambda count: frozenset({0, 10 ** 6}), lambda count: [0] * (10 ** 6 + 1)),
    ("negative-index", lambda count: frozenset({-1, 0}), lambda count: list(range(count))),
    ("bool-index", lambda count: frozenset({True, 2}), lambda count: list(range(count))),
    ("float-index", lambda count: frozenset({1.0, 2}), lambda count: list(range(count))),
    ("short-expected", lambda count: frozenset(range(count)), lambda count: list(range(count - 1))),
    ("float-expected", lambda count: frozenset(range(count)), lambda count: [1.0] * count),
    ("string-expected", lambda count: frozenset(range(count)), lambda count: ["a"] * count),
    ("nested-expected", lambda count: frozenset(range(count)), lambda count: [[1, 2]] * count),
    ("dict-expected", lambda count: frozenset(range(count)), lambda count: {i: i for i in range(count)}),
    ("generator-selection", lambda count: (i for i in range(count)), lambda count: list(range(count))),
    ("empty", lambda count: frozenset(), lambda count: []),
])
def test_adversarial_patches_match_the_reference(label, selected, expected, monkeypatch,
                                                 every_patch_vectorised):
    rnd = random.Random(label)
    original, staged, off, count = _gate_inputs(rnd)
    for mask in (0xFFFF, 0xFFFFFFFF, True):
        for image in (original, bytes(staged[:-1]) + b"X"):
            sel, exp = selected(count), expected(count)
            call = lambda: ted_sculpt.differential_gate(original, image, sel, exp, byte_mask=mask)
            got = _outcome(call)
            sel, exp = selected(count), expected(count)
            assert got == _reference_outcome(monkeypatch, call), (label, mask)


def test_vectorised_multi_patch_gate_matches_the_reference(monkeypatch, every_patch_vectorised):
    from ted_fixtures import passability_chunk
    rnd = random.Random(7)
    width = height = 5
    count = width * height
    original = land_map(grid=height_grid(width, height, cells=_random_cells(rnd, count)),
                        extra_terrain=passability_chunk([rnd.getrandbits(16) for _ in range(count)]))
    try:
        path = ted_format.parse(original)
        from eaw_formats import ted_passability
        pass_path = ted_passability.PASSABILITY_PATH
        assert len(path.find_all(pass_path)) == 1
    except (AssertionError, TedParseError):
        pytest.skip("fixture has no sole passability chunk")
    patches = [ted_sculpt.Patch(frozenset(range(0, count, 2)), [rnd.getrandbits(32) for _ in range(count)], 0xFFFF),
               ted_sculpt.Patch(frozenset(range(1, count, 3)), [rnd.getrandbits(32) for _ in range(count)],
                                0xFFFFFFFF, pass_path)]
    want = bytearray(original)
    tree = parse(original)
    for patch in patches:
        node = tree.find_all(patch.chunk_path or _CELLS)[0]
        ted_sculpt._patch_python(want, original, node.src_span.offset + 8, patch)
    for staged in (bytes(want), bytes(want[:-1]) + bytes([want[-1] ^ 1])):
        call = lambda: ted_sculpt.differential_gate_multi(original, staged, patches)
        assert _outcome(call) == _reference_outcome(monkeypatch, call)
    assert _outcome(lambda: ted_sculpt.differential_gate_multi(original, bytes(want), patches))[0] == "ok"


def _numpy_or_none():
    try:
        import numpy
    except ImportError:
        return None
    return numpy


@pytest.fixture
def vectorised_runs(monkeypatch):
    """Patches the vectorised form wrote (it returned True)."""
    done = []
    real = ted_sculpt._patch_numpy

    def counted(*args):
        result = real(*args)
        if result:
            done.append(1)
        return result
    monkeypatch.setattr(ted_sculpt, "_patch_numpy", counted)
    return done


def _whole_grid(width=100, height=90):
    count = width * height
    original = _cells_map(width, height, list(range(count)))
    expected = [i << 24 for i in range(count)]
    want = bytearray(original)
    off = parse(original).find_all(_CELLS)[0].src_span.offset + 8
    ted_sculpt._patch_python(want, original, off,
                             ted_sculpt.Patch(frozenset(range(count)), expected, 0xFF000000))
    return original, bytes(want), count, expected


@pytest.mark.skipif(_numpy_or_none() is None, reason="numpy does not import")
def test_the_vectorised_form_runs_for_wide_patches(vectorised_runs):
    """A whole-grid patch is written by the vectorised form at the default
    size (a negative control for the equivalence tests above, which would
    pass with the vectorised form disabled)."""
    original, want, count, expected = _whole_grid()
    ted_sculpt.differential_gate(original, want, frozenset(range(count)), expected,
                                 byte_mask=0xFF000000)
    assert vectorised_runs == [1]
    with pytest.raises(PopulateRefusal):
        ted_sculpt.differential_gate(original, want[:-1] + bytes([want[-1] ^ 1]),
                                     frozenset(range(count)), expected, byte_mask=0xFF000000)
    assert vectorised_runs == [1, 1]
    ted_sculpt.differential_gate(original, original, frozenset(range(10)), list(range(count)))
    assert vectorised_runs == [1, 1]   # a narrow patch keeps the reference loop


def test_without_numpy_the_reference_loop_gives_the_verdicts(monkeypatch):
    monkeypatch.setattr(ted_sculpt, "_numpy", lambda: None)
    original, want, count, expected = _whole_grid()
    ted_sculpt.differential_gate(original, want, frozenset(range(count)), expected,
                                 byte_mask=0xFF000000)
    with pytest.raises(PopulateRefusal):
        ted_sculpt.differential_gate(original, original, frozenset(range(count)), expected,
                                     byte_mask=0xFF000000)


def _typed_inputs(count):
    np = _numpy_or_none()
    cases = {"python": [0] * count, "bools": [False] * count}
    if np is not None:
        for dtype in ("uint64", "int64", "int32", "int8", "uint8", "uint32"):
            cases[dtype] = np.zeros(count, dtype=dtype)
            cases[dtype + "-tuple"] = tuple(np.zeros(count, dtype=dtype))
        cases["mixed-scalar"] = [0] * (count - 1) + [np.int32(0)]
    return cases


@pytest.mark.parametrize("count", [8191, 8192])
@pytest.mark.parametrize("mask", [0xFFFF, 0xFF000000, 0xFFFFFFFF, -1, -0x10000, 1 << 32, (1 << 40) | 0xFF, 0])
def test_typed_expected_and_odd_masks_match_the_reference(monkeypatch, count, mask):
    """Numpy arrays and scalars of any dtype, bools, negative and oversized
    masks give the reference's verdict, refusal or error at the size where
    the vectorised form would run and just below it."""
    width = 128
    height = -(-count // width)
    cells = count if count % width == 0 else width * height
    original = _cells_map(width, height, [0] * cells)
    for name, expected in _typed_inputs(cells).items():
        selected = frozenset(range(count))
        call = lambda: ted_sculpt.differential_gate(original, original, selected, expected, byte_mask=mask)
        assert _outcome(call) == _reference_outcome(monkeypatch, call), (name, hex(mask))


@pytest.mark.skipif(_numpy_or_none() is None, reason="numpy does not import")
def test_numpy_scalar_snapshots_take_the_reference_path():
    import numpy as np
    ted = parse(_cells_map(2, 2, [0, 1, 2, 3]), sealed=True)
    grid = ted_terrain.read_height_grid(ted)
    for dtype in ("int32", "uint32", "int64", "uint64", "int8"):
        snapshot = ted_terrain.HeightGrid(
            width=2, height=2, heights=grid.heights, s16_values=grid.s16_values,
            cells_u32=tuple(np.array(grid.cells_u32, dtype=dtype)), layer_indices=grid.layer_indices)
        for new, reference, plane in ((ted_terrain.write_height_grid, reference_write_height_grid, [5, 6, 7, 8]),
                                      (ted_terrain.write_layer_indices, reference_write_layer_indices, [1, 2, 3, 4])):
            got = _outcome(lambda: new(ted, snapshot, plane).to_bytes())
            assert got == _outcome(lambda: reference(ted, snapshot, plane).to_bytes()), dtype


def test_buffer_layer_planes_write_as_before():
    # An array or memoryview of a wider item type is a valid plane of ints;
    # its raw buffer is not one byte per entry.
    from array import array
    ted = parse(_cells_map(2, 2, [0, 1, 2, 3]), sealed=True)
    grid = ted_terrain.read_height_grid(ted)
    for plane in (array("I", [1, 2, 3, 4]), array("H", [1, 2, 3, 4]),
                  memoryview(array("I", [1, 2, 3, 4])), array("B", [1, 2, 3, 4])):
        got = _outcome(lambda: ted_terrain.write_layer_indices(ted, grid, plane).to_bytes())
        assert got == _outcome(lambda: reference_write_layer_indices(ted, grid, plane).to_bytes()), plane
        assert got[0] == "ok", (plane, got)


def test_an_unmeasurable_selection_refuses_as_before(monkeypatch):
    # len() of a huge range overflows; the threshold probe falls back to the
    # reference loop, which raises what it always did.
    original = _cells_map(2, 2, [0, 1, 2, 3])
    call = lambda: ted_sculpt.differential_gate_multi(
        original, original, [ted_sculpt.Patch(range(1 << 100), [], 0xFFFF)])
    assert _outcome(call) == _reference_outcome(monkeypatch, call)


class _Disagreeing:
    """A sequence whose len() and iteration disagree."""
    def __init__(self, items, length):
        self.items, self.length = items, length

    def __len__(self):
        return self.length

    def __iter__(self):
        return iter(self.items)


def test_one_shot_and_disagreeing_planes_write_as_before():
    ted = parse(_cells_map(2, 2, [0, 1, 2, 3]), sealed=True)
    grid = ted_terrain.read_height_grid(ted)
    planes = [lambda: iter([1, 2, 3, 4]), lambda: (v for v in [1, 2, 3, 4]),
              lambda: _Disagreeing([1, 2, 3, 4, 5], 4), lambda: _Disagreeing([1, 2, 3], 4)]
    np = _numpy_or_none()
    if np is not None:
        planes.append(lambda: np.array([0, 1, 2, 3], dtype=object).flat)
    for make in planes:
        for new, reference in ((ted_terrain.write_height_grid, reference_write_height_grid),
                               (ted_terrain.write_layer_indices, reference_write_layer_indices)):
            got = _outcome(lambda: new(ted, grid, make()).to_bytes())
            assert got == _outcome(lambda: reference(ted, grid, make()).to_bytes()), (make, new)


def test_one_shot_and_disagreeing_selections_gate_as_before(monkeypatch):
    width, height = 128, 64
    count = width * height
    original = _cells_map(width, height, [0] * count)
    expected = [1] + [0] * (count - 1)
    selections = [lambda: iter(range(count)), lambda: _Disagreeing([0], -1),
                  lambda: _Disagreeing(list(range(count)), count + 5)]
    np = _numpy_or_none()
    if np is not None:
        selections.append(lambda: np.arange(count).flat)
    for make in selections:
        call = lambda: ted_sculpt.differential_gate_multi(
            original, original, [ted_sculpt.Patch(make(), expected, 0xFFFF)])
        assert _outcome(call) == _reference_outcome(monkeypatch, call), make


class _AlwaysUnequal(tuple):
    def __ne__(self, other):
        return True


def test_constructed_snapshots_write_as_before():
    from dataclasses import replace
    ted = parse(_cells_map(2, 2, [0, 1, 2, 3]), sealed=True)
    grid = ted_terrain.read_height_grid(ted)
    for snapshot in (replace(grid, width=2.0), replace(grid, height=2.0),
                     replace(grid, cells_u32=_AlwaysUnequal(grid.cells_u32))):
        for new, reference in ((ted_terrain.write_height_grid, reference_write_height_grid),
                               (ted_terrain.write_layer_indices, reference_write_layer_indices)):
            got = _outcome(lambda: new(ted, snapshot, [1, 2, 3, 4]).to_bytes())
            assert got == _outcome(lambda: reference(ted, snapshot, [1, 2, 3, 4]).to_bytes()), (snapshot, new)
