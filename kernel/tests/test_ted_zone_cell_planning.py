"""Zone cell edits plan and read back without re-encoding the family (RT6, 2026-10-24).

A 40-cell paint or erase on a 96-zone, 46,656-cell land map took 32-44 ms
of kernel time: the family planner encoded every zone chunk about nine
times, a paint built tuples of every cell of every zone twice, and the
read-back decoded and encoded the whole family again. Now:
- plan_families encodes the collection once per write and reuses that
  encoding for every check up to the next write (``current``);
- a cell list's identities are ints ``x | y << 16`` read from its source
  bytes, memoized by the list's content (``_cell_keys``);
- the edited list's expected bytes come from its source body, not from
  decoding and encoding its records;
- an undecoded cell list's framing is checked by strided slices
  (``_CellFraming``), not by the cell-record pattern;
- a decoded editor cell record is read without the generic mini search;
- the read-back re-decodes only the records the plan changed or checks
  (``_zone_records_hold``), and only to accept: anything it cannot prove
  runs the whole read-back, so every refusal is the old one, message too;
- verify_identity compares intervals in place (``_same_bytes``).

Each is compared with what it replaces (the eager codec, which takes every
old code path; the whole-family read-back; slice comparisons; the
pattern), refusals included, on fixtures, retail maps (EAW_INSTALL) and a
large map (TED_LARGE_MAP), and each memo or skip has a control showing the
planner depends on it.
"""
import dataclasses
import os
import random
import struct
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eaw_formats import ted_edit as edit, ted_family_edit as families  # noqa: E402
from eaw_formats import ted_format, ted_hint_zones as hz  # noqa: E402
import test_ted_edit_parse_reuse as reuse  # noqa: E402
from test_ted_edit_families import FLAGS, pass30_image  # noqa: E402
from test_ted_hint_zones_lazy import image, standard_zones  # noqa: E402

ZONES = (("c", 1), ("c", 0x10B))


@pytest.fixture
def enabled(monkeypatch):
    for flag in FLAGS:
        monkeypatch.setattr(edit, flag, True)


@pytest.fixture
def eager(monkeypatch):
    """Switch the codec to the eager decode (every old planner path)."""
    def switch():
        monkeypatch.setattr(hz, "_LAZY", {})
        families._CELL_KEYS.clear()
    return switch


@pytest.fixture(autouse=True)
def fresh_memo():
    families._CELL_KEYS.clear()
    yield
    families._CELL_KEYS.clear()


def _large_map():
    path = os.environ.get("TED_LARGE_MAP")
    if not path or not Path(path).is_file():
        pytest.skip("set TED_LARGE_MAP to a large land .ted to run the real-map differentials")
    return Path(path).read_bytes()


MAPS = {
    "standard": lambda: image(standard_zones()),
    "standard_u32": lambda: image(standard_zones(width=4)),
    "pass30": pass30_image,
    "corellia": lambda: reuse._real_map("corellia"),
    "muunilinst": lambda: reuse._real_map("muunilinst"),
    "large": _large_map,
}


def _payload(raw):
    return ted_format.parse(raw).find_all(ZONES)[0].body.payload


def _cell_lists(payload):
    """The source bodies of every cell list (route 0/7) in a zone payload."""
    for top in hz.parse(payload).zones:
        for child in top.children:
            if child.chunk_id == 7 and child.container_flag:
                yield child.payload


# --- the strided framing check is the pattern ------------------------------

def _mutants(body, rng, count):
    yield body
    yield body[:-1]
    yield body + b"\0"
    yield b""
    for offset in range(min(17, len(body))):
        for value in (0, 1, 2, 4, 9, 0xff, body[offset] ^ 1):
            yield body[:offset] + bytes((value,)) + body[offset + 1:]
    for _ in range(count):
        position = rng.randrange(max(1, len(body)))
        kind = rng.randrange(4)
        if kind == 0:
            yield body[:position] + bytes((rng.randrange(256),)) + body[position + 1:]
        elif kind == 1:
            yield body[:position]
        elif kind == 2:
            yield body[:position] + bytes((rng.randrange(256),)) + body[position:]
        else:
            yield body[:position] + body[position + 1:]


@pytest.mark.parametrize("source", MAPS)
def test_cell_framing_has_the_patterns_verdict(source):
    rng = random.Random(7)
    bodies = list(_cell_lists(_payload(MAPS[source]())))[:12]
    assert bodies
    checked = 0
    for body in bodies:
        for candidate in _mutants(body, rng, 120):
            assert (bool(hz._CellFraming.fullmatch(candidate))
                    is bool(hz._STANDARD_CELL.fullmatch(candidate))), candidate[:34]
            checked += 1
    assert checked >= 100 * len(bodies)


def test_cell_framing_checks_every_fixed_byte():
    record = struct.pack("<II", 0, 9) + struct.pack("<BBHHBBB", 1, 4, 3, 4, 2, 1, 1)
    body = record * 5
    assert hz._CellFraming.fullmatch(body) and hz._STANDARD_CELL.fullmatch(body)
    for offset in range(17):
        for index in range(5):
            at = index * 17 + offset
            changed = body[:at] + bytes(((body[at] + 1) % 256,)) + body[at + 1:]
            fixed = offset < 10 or offset in (14, 15)
            assert bool(hz._CellFraming.fullmatch(changed)) is not fixed
            assert bool(hz._STANDARD_CELL.fullmatch(changed)) is not fixed


# --- cell identities --------------------------------------------------------

@pytest.mark.parametrize("source", MAPS)
def test_standard_cell_keys_are_the_cells(source):
    collection = hz.parse(_payload(MAPS[source]()))
    seen = 0
    for zone in collection.zones:
        for child in zone.children:
            if child.chunk_id != 7 or not child.container_flag or child.decoded:
                continue
            cells = hz.standard_cells(child)
            assert hz.standard_cell_keys(child) == frozenset(x | y << 16 for x, y, _ in cells)
            seen += 1
            child.children  # decoded: no longer read from the source
            assert hz.standard_cell_keys(child) is None
    # pass30's lists hold extra minis: none is read lazily.
    assert seen or source == "pass30"


def _generic_cells(zone):
    """Zone.cells before RT6: the generic mini search for every record."""
    result = []
    for minis in zone._records(7):
        xy, flag = hz._number(minis, 1, "2H"), hz._number(minis, 2, "B")
        if xy is not None and flag is not None:
            result.append((*xy, flag))
    return result


RECORD_SHAPES = {
    "standard": [hz.Mini(1, struct.pack("<2H", 3, 4)), hz.Mini(2, b"\x01")],
    "reversed": [hz.Mini(2, b"\x00"), hz.Mini(1, struct.pack("<2H", 5, 6))],
    "extra": [hz.Mini(1, struct.pack("<2H", 7, 8)), hz.Mini(2, b"\x01"), hz.Mini(9, b"x")],
    "long-xy": [hz.Mini(1, struct.pack("<2HB", 1, 2, 3)), hz.Mini(2, b"\x01")],
    "long-flag": [hz.Mini(1, struct.pack("<2H", 1, 2)), hz.Mini(2, b"\x01\x02")],
    "two-ids": [hz.Mini(1, struct.pack("<2H", 9, 9)), hz.Mini(1, struct.pack("<2H", 8, 8))],
    "other-ids": [hz.Mini(3, struct.pack("<2H", 1, 1)), hz.Mini(2, b"\x01")],
    "short": [hz.Mini(1, struct.pack("<2H", 1, 1))],
    "empty": [],
}


@pytest.mark.parametrize("shape", RECORD_SHAPES)
def test_decoded_cells_read_as_the_generic_search(shape):
    collection = hz.parse(standard_zones())
    zone = collection.zones[0]
    node = zone._list_chunk(7)
    records = node.children + [hz.Chunk(0, minis=list(RECORD_SHAPES[shape])),
                               hz.Chunk(5, minis=[hz.Mini(1, struct.pack("<2H", 1, 1)),
                                                  hz.Mini(2, b"\x01")])]
    zone._set_records(node, records)
    assert zone.cells == _generic_cells(zone)
    assert len(zone.cells) == 24 + (shape in ("standard", "reversed", "extra"))


@pytest.mark.parametrize("source", MAPS)
def test_decoded_cells_of_real_lists_read_as_the_generic_search(source):
    collection = hz.parse(_payload(MAPS[source]()))
    for zone in collection.zones[:12]:
        lazy = zone.cells
        for child in zone.children:
            child.children  # decode every list
        assert zone.cells == _generic_cells(zone) == lazy


# --- the identity memo -------------------------------------------------------

def test_the_memo_is_keyed_by_content(monkeypatch):
    payload = standard_zones(opaque=False)
    calls = []
    keys = hz.standard_cell_keys
    monkeypatch.setattr(hz, "standard_cell_keys", lambda node: calls.append(1) or keys(node))
    first = [families._zone_list(z, 7, keys=True)[1] for z in hz.parse(payload).zones]
    assert len(calls) == 6
    second_parse = hz.parse(payload)  # the same content in new bytes objects
    body = second_parse.zones[0]._list_chunk(7).payload
    assert body is not next(iter(families._CELL_KEYS))
    second = [families._zone_list(z, 7, keys=True)[1] for z in second_parse.zones]
    assert second == first and len(calls) == 6  # every list served from the memo
    other = hz.parse(payload)
    other.zones[0].paint_cells(((15, 15),))
    edited = hz.parse(other.to_bytes())
    assert families._zone_list(edited.zones[0], 7, keys=True)[1] == first[0] | {15 | 15 << 16}
    assert len(calls) == 7  # other content: computed


def test_a_decoded_list_is_never_served_from_its_source_bytes():
    """A decoded list's ``payload`` is still its source body, which no
    longer says what it holds: the memo must not be asked."""
    zone = hz.parse(standard_zones(opaque=False)).zones[0]
    source = zone._list_chunk(7).payload
    stale = families._zone_list(zone, 7, keys=True)[1]
    assert families._CELL_KEYS[source] == stale
    zone.erase_cells(((0, 0), (1, 0)))
    node = zone._list_chunk(7)
    assert node.decoded
    node.payload = source  # the memo holds this body: a lookup would be stale
    keys = families._zone_list(zone, 7, keys=True)[1]
    assert keys == stale - {0, 1} == frozenset(x | y << 16 for x, y, _ in zone.cells)


def test_the_memo_is_what_paint_reads(enabled):
    """Negative control: a poisoned entry (another zone's list said to hold
    the cell) changes the paint, so the planner really reads the memo; and
    the poison is in the memo only, never in the bytes."""
    raw = image(standard_zones(opaque=False))
    ops = [edit.PaintZoneCells(100, ((15, 15),))]
    clean, _ = edit.apply_edits(raw, ops, "land")
    assert clean != raw
    collection = hz.parse(_payload(raw))
    body = collection.zones[1]._list_chunk(7).payload
    keys = families._cell_keys(collection.zones[1]._list_chunk(7))
    # Same size (the duplicate check counts the set), one key replaced.
    families._CELL_KEYS[body] = keys - {min(keys)} | {15 | 15 << 16}
    poisoned, results = edit.apply_edits(raw, ops, "land")
    assert poisoned == raw and results[0].status == "applied(already-satisfied)"
    families._CELL_KEYS.clear()
    assert edit.apply_edits(raw, ops, "land")[0] == clean


def test_the_memo_is_bounded():
    families._CELL_KEYS.update((bytes((i % 256, i // 256)), frozenset())
                               for i in range(families._CELL_KEYS_LIMIT))
    zone = hz.parse(standard_zones(opaque=False)).zones[0]
    families._zone_list(zone, 7, keys=True)
    assert len(families._CELL_KEYS) == 1


# --- planning outcomes against the eager codec (the old paths) ---------------

def _zone_ops(raw):
    collection = hz.parse(_payload(raw))
    zs = collection.zones
    width, height = 16, 16
    if len(zs) > 8:  # a real map
        from eaw_formats.ted_terrain import height_grid_dims
        width, height = height_grid_dims(ted_format.parse(raw))
    occupied = {(x, y) for z in zs for x, y, _ in z.cells}
    free = [(x, y) for y in range(height) for x in range(width) if (x, y) not in occupied]
    big = max(zs, key=lambda z: len(z.cells))
    small = min(zs, key=lambda z: (len(z.cells), z.zone_id))
    other = next(z for z in zs if z.zone_id != big.zone_id)
    own = [c[:2] for c in big.cells]
    others = [c[:2] for c in other.cells if c[:2] not in set(own)]
    return {
        "erase": [edit.EraseZoneCells(big.zone_id, tuple(own[:40]))],
        "erase-all": [edit.EraseZoneCells(small.zone_id, tuple(c[:2] for c in small.cells))],
        "erase-absent": [edit.EraseZoneCells(big.zone_id, tuple(free[:3]))],
        "erase-others": [edit.EraseZoneCells(big.zone_id, tuple(others[:5] + own[:5]))],
        "paint": [edit.PaintZoneCells(big.zone_id, tuple(free[:40]))],
        "paint-small": [edit.PaintZoneCells(small.zone_id, tuple(free[40:50]))],
        "paint-stacked": [edit.PaintZoneCells(big.zone_id, tuple(others[:20] + free[:20]))],
        "paint-owned": [edit.PaintZoneCells(big.zone_id, tuple(own[:10]))],
        "paint-outside": [edit.PaintZoneCells(big.zone_id, ((width, 0),))],
        "paint-duplicate": [edit.PaintZoneCells(big.zone_id, (free[0], free[0]))],
        "paint-absent-zone": [edit.PaintZoneCells(0x7777777, (free[0],))],
        "two-zones": [edit.PaintZoneCells(big.zone_id, tuple(free[:5])),
                      edit.EraseZoneCells(other.zone_id, tuple(others[:3]))],
        "satisfied-then-not": [edit.PaintZoneCells(big.zone_id, tuple(own[:3])),
                               edit.EraseZoneCells(other.zone_id, tuple(others[:3]))],
        "changed-then-satisfied": [edit.EraseZoneCells(other.zone_id, tuple(others[:3])),
                                   edit.PaintZoneCells(big.zone_id, tuple(own[:3]))],
        "same-zone-twice": [edit.PaintZoneCells(big.zone_id, tuple(free[:2])),
                            edit.EraseZoneCells(big.zone_id, tuple(own[:2]))],
        "cells-and-connect": [edit.EraseZoneCells(big.zone_id, tuple(own[:4])),
                              edit.ConnectZones(small.zone_id, other.zone_id, 4)],
        "connect": [edit.ConnectZones(big.zone_id, other.zone_id, 2)],
        "centre": [edit.SetZoneCentre(big.zone_id, (1.0, 2.0, 3.0))],
        "name": [edit.SetZoneName(big.zone_id, "Renamed")],
        "add": [edit.AddZone((1.0, 2.0, 3.0), name="New")],
        "delete": [edit.DeleteZone(small.zone_id)],
        "reset": [edit.ResetZoneConnections()],
    }


def _outcome(raw, ops, mode):
    try:
        if mode == "local":
            after, results, tree = edit.apply_edits(
                raw, ops, "land", before_tree=ted_format.parse(raw, sealed=True),
                return_tree=True, verify="local")
            if tree.deferred_verification:
                edit.verify_full(after, tree)
            return after, results
        return edit.apply_edits(raw, ops, "land")
    except edit.TedEditError as exc:
        return f"refused {type(exc).__name__}: {exc}"


def _duplicate_cell_map():
    collection = hz.parse(standard_zones())
    zone = collection.zones[1]
    node = zone._list_chunk(7)
    first = node.children[0]
    zone._set_records(node, node.children + [hz.Chunk(0, minis=[
        hz.Mini(m.mini_id, m.payload) for m in first.minis])])
    for m in zone.minis:
        if m.mini_id == 3:
            m.payload = struct.pack("<I", len(node.children))
    return image(collection.to_bytes())


def _wrong_count_map():
    collection = hz.parse(standard_zones())
    for m in collection.zones[2].minis:
        if m.mini_id == 3:
            m.payload = struct.pack("<I", 1)
    return image(collection.to_bytes())


OUTCOME_MAPS = {**MAPS, "duplicate-cell": _duplicate_cell_map, "wrong-count": _wrong_count_map}


@pytest.mark.parametrize("mode", ["full", "local"])
@pytest.mark.parametrize("source", OUTCOME_MAPS)
def test_zone_edits_have_the_eager_codecs_outcome(source, mode, enabled, eager):
    raw = OUTCOME_MAPS[source]()
    cases = _zone_ops(raw)
    lazy = {name: _outcome(raw, ops, mode) for name, ops in cases.items()}
    eager()
    for name, ops in _zone_ops(raw).items():
        assert _outcome(raw, ops, mode) == lazy[name], name
    if source in MAPS and source != "pass30":  # pass30's grid is 4x4
        for name in ("erase", "paint", "paint-stacked", "two-zones"):
            assert not isinstance(lazy[name], str), (name, lazy[name])
        assert lazy["satisfied-then-not"][1][0].status == "applied(already-satisfied)"
        assert lazy["satisfied-then-not"][1][1].status == "applied"
        # Each op's prior image is the one before it, not the original.
        assert lazy["changed-then-satisfied"][1][0].status == "applied"
        assert lazy["changed-then-satisfied"][1][1].status == "applied(already-satisfied)"
        assert "ConflictingOps" in lazy["same-zone-twice"]
    if source == "duplicate-cell":
        assert "DuplicateTarget" in lazy["paint"] and "DuplicateTarget" in lazy["paint-small"]
    if source == "wrong-count":
        assert "cell count" in lazy["paint"]


@pytest.mark.parametrize("source", ["standard", "pass30", "corellia", "large"])
def test_local_and_full_zone_bytes_agree(source, enabled):
    raw = MAPS[source]()
    for name, ops in _zone_ops(raw).items():
        full, local = _outcome(raw, ops, "full"), _outcome(raw, ops, "local")
        assert full == local, name


def test_seeded_random_cell_chains_equal_the_eager_codec(enabled, eager):
    """Chains of paints and erases, each planned on the previous step's
    local tree (memo warm, as in an editing session), against the eager
    codec on fresh parses."""
    raw = image(standard_zones(count=8, cells=20, grid=24, opaque=False), grid=24)
    rng = random.Random(11)
    steps = []
    current, tree = raw, ted_format.parse(raw, sealed=True)
    for _ in range(25):
        zs = hz.parse(_payload(current)).zones
        zone = rng.choice(zs)
        if rng.random() < 0.5 or not zone.cells:
            cells = tuple(sorted({(rng.randrange(24), rng.randrange(24))
                                  for _ in range(rng.randrange(1, 12))}))
            ops = [edit.PaintZoneCells(zone.zone_id, cells)]
        else:
            owned = [c[:2] for c in zone.cells]
            ops = [edit.EraseZoneCells(zone.zone_id, tuple(rng.sample(owned, min(len(owned), 5))))]
        after, results, tree = edit.apply_edits(current, ops, "land", before_tree=tree,
                                                return_tree=True, verify="local")
        edit.verify_full(after, tree)
        steps.append((current, ops, after, results))
        current = after
    eager()
    for before, ops, after, results in steps:
        assert edit.apply_edits(before, ops, "land") == (after, results)


# --- the read-back -----------------------------------------------------------

def _planned(raw, ops):
    remaining, _ = edit.plan_ops(raw, ops, "land", ted=ted_format.parse(raw, sealed=True))
    return next(p for p in remaining if isinstance(p.op, families.FamilyBatch))


def _after_tree(raw, payload):
    """``raw`` with its zone leaf replaced by ``payload`` (sizes fixed)."""
    tree = ted_format.parse(raw)
    private = ted_format.CopyOnWrite(tree)
    private.own_all(ZONES)
    node = private.tree.find_all(ZONES)[0]
    node.body = ted_format.RawBody(payload)
    node.raw_size_word = (node.raw_size_word & 0x80000000) | len(payload)
    return ted_format.parse(private.tree.to_bytes(use_cache=False))


def _verdict(fn, *args):
    """"ok", or the refusal's exact type and message."""
    try:
        fn(*args)
    except edit.TedEditError as exc:
        return f"{type(exc).__name__}: {exc}"
    return "ok"


def _same_refusal(pair, kind):
    """Both read-backs refused with the same type and message, of ``kind``."""
    record, whole = pair
    assert record == whole
    assert record.startswith(kind + ": "), record


def _both(after_ted, planned):
    """The record read-back's verdict and the whole-family read-back's."""
    assert planned.op.before_records is not None and planned.op.zone_ids is None
    whole = dataclasses.replace(planned, op=dataclasses.replace(planned.op, before_records=None))
    return (_verdict(families.verify_batch, after_ted, planned),
            _verdict(families.verify_batch, after_ted, whole))


def _tampers(planned):
    batch = planned.op
    records = list(batch.expected_records)
    changed = next(i for i, (a, b) in enumerate(zip(records, batch.before_records)) if a != b)
    untouched = next(i for i, (a, b) in enumerate(zip(records, batch.before_records))
                     if a == b and len(a) > 40)

    def flip(i, at):
        r = records[i]
        return records[:i] + [r[:at] + bytes((r[at] ^ 1,)) + r[at + 1:]] + records[i + 1:]

    def resized(i):
        r = records[i] + struct.pack("<II", 0x55, 0)
        return records[:i] + [r] + records[i + 1:]
    yield "as planned", records
    yield "changed record, last byte", flip(changed, len(records[changed]) - 1)
    yield "changed record, a cell", flip(changed, len(records[changed]) - 7)
    yield "untouched record, last byte", flip(untouched, len(records[untouched]) - 1)
    yield "untouched record, header", flip(untouched, 5)
    yield "untouched record grown inside", records[:untouched] + [
        records[untouched][:4] + struct.pack(
            "<I", struct.unpack_from("<I", records[untouched], 4)[0] + 8)
        + records[untouched][8:] + struct.pack("<II", 0x55, 0)] + records[untouched + 1:]
    yield "extra top-level chunk", resized(len(records) - 1)
    swapped = list(records)
    swapped[changed], swapped[untouched] = swapped[untouched], swapped[changed]
    yield "records swapped", swapped
    yield "record dropped", records[:untouched] + records[untouched + 1:]


@pytest.mark.parametrize("source", ["standard", "pass30", "corellia", "large"])
def test_the_record_read_back_has_the_whole_read_backs_verdict(source, enabled):
    raw = MAPS[source]()
    if source == "pass30":
        # pass30's zones hold one or two cells; erase zone 7's only cell.
        ops = [edit.EraseZoneCells(7, ((1, 2),))]
    else:
        ops = _zone_ops(raw)["erase"]
    planned = _planned(raw, ops)
    for label, records in _tampers(planned):
        after_ted = _after_tree(raw, b"".join(records))
        record_verdict, whole_verdict = _both(after_ted, planned)
        assert record_verdict == whole_verdict, label
        assert (record_verdict == "ok") is (label == "as planned"), label


def test_the_record_read_back_runs_the_checks_on_the_checked_zone(enabled):
    raw = image(standard_zones())
    planned = _planned(raw, [edit.EraseZoneCells(101, ((8, 1), (9, 1)))])
    after_ted = _after_tree(raw, b"".join(planned.op.expected_records))
    assert _both(after_ted, planned) == ("ok", "ok")
    # The roster index of a check is a zone's, not a chunk's (an opaque
    # chunk sits second in this family): a wrong goal fails both ways.
    assert planned.op.checks
    for i, (index, key, value) in enumerate(planned.op.checks):
        checks = list(planned.op.checks)
        checks[i] = (index, key, value[:-1] if key == "cells" else value + 1)
        bad = dataclasses.replace(planned, op=dataclasses.replace(planned.op, checks=tuple(checks)))
        _same_refusal(_both(after_ted, bad), "PostconditionFailed")
    # A check on an unchanged zone is decoded and run too.
    zone_ids = [z.zone_id for z in hz.parse(_payload(raw)).zones]
    unchanged = zone_ids.index(103)
    cells = hz.parse(_payload(raw)).zones[unchanged].cells
    for goal, verdict in ((cells, "ok"), (cells[:-1], "PostconditionFailed")):
        extra = dataclasses.replace(planned, op=dataclasses.replace(
            planned.op, checks=planned.op.checks + ((unchanged, "cells", goal),)))
        pair = _both(after_ted, extra)
        if verdict == "ok":
            assert pair == ("ok", "ok")
        else:
            _same_refusal(pair, verdict)


def test_the_record_read_back_decodes_only_changed_and_checked_records(enabled, monkeypatch):
    raw = image(standard_zones(count=12, cells=30, grid=32, opaque=False), grid=32)
    planned = _planned(raw, [edit.EraseZoneCells(101, ((8, 1), (9, 1)))])
    after_ted = _after_tree(raw, b"".join(planned.op.expected_records))
    parsed = []
    parse = hz.parse
    monkeypatch.setattr(hz, "parse", lambda payload: parsed.append(len(payload)) or parse(payload))
    families.verify_batch(after_ted, planned)
    assert len(parsed) == 1  # zone 101 only, not the family
    assert parsed[0] < len(_payload(raw)) / 6


def test_a_plan_without_before_records_reads_back_whole(enabled, monkeypatch):
    raw = image(standard_zones())
    planned = _planned(raw, [edit.AddZone((1.0, 2.0, 3.0))])
    assert planned.op.zone_ids is not None  # membership: whole read-back
    called = []
    monkeypatch.setattr(families, "_zone_records_hold", lambda *a: called.append(a))
    after, _ = edit.apply_edits(raw, [edit.AddZone((1.0, 2.0, 3.0))], "land")
    assert not called and after != raw


# --- planning encodes once per write -----------------------------------------

def test_a_cell_edit_encodes_each_untouched_zone_three_times(enabled, monkeypatch):
    """For the codec check of the payload, after the write (the codec's
    check of every chunk) and for the satisfaction check, which the next
    prior image and the final records reuse (was about nine)."""
    raw = image(standard_zones(count=8, cells=10, grid=16, opaque=False))
    zones = hz.parse(_payload(raw)).zones
    names = {z.name for z in zones}
    counts = {}
    to_bytes = hz.Chunk.to_bytes

    def counting(self):
        if self.container_flag and self.chunk_id == 0:
            name = hz.Zone(self).name if self.decoded else None
            if name in names:
                counts[name] = counts.get(name, 0) + 1
        return to_bytes(self)
    monkeypatch.setattr(hz.Chunk, "to_bytes", counting)
    edit.plan_ops(raw, [edit.EraseZoneCells(101, ((10, 0),))], "land",
                  ted=ted_format.parse(raw, sealed=True))
    untouched = [count for name, count in counts.items() if name != "Zone 1"]
    assert untouched and max(untouched) <= 3, counts


# --- verify_identity compares in place ---------------------------------------

def test_same_bytes_is_slice_equality():
    rng = random.Random(3)
    before = bytes(rng.randrange(4) for _ in range(64))
    after = bytes(rng.randrange(4) for _ in range(48)) + before[:16]
    for _ in range(20000):
        a0, a1 = rng.randrange(-5, 70), rng.randrange(-5, 70)
        b0 = rng.randrange(-5, 70)
        b1 = b0 + (a1 - a0) if rng.random() < 0.7 else rng.randrange(-5, 70)
        assert (edit._same_bytes(after, a0, a1, before, b0, b1)
                == (after[a0:a1] == before[b0:b1])), (a0, a1, b0, b1)


def test_verify_identity_refuses_every_changed_byte(enabled):
    raw = image(standard_zones(count=3, cells=4, opaque=False))
    ops = [edit.EraseZoneCells(101, ((4, 0),))]
    planned, _ = edit.plan_ops(raw, ops, "land")
    script, private = edit._derive_script_and_tree(raw, planned)
    after = private.tree.to_bytes(use_cache=False)
    edit.verify_identity(raw, after, script)
    for at in range(len(after)):
        bad = after[:at] + bytes((after[at] ^ 0x40,)) + after[at + 1:]
        with pytest.raises(edit.UnexpectedBytes):
            edit.verify_identity(raw, bad, script)
    for bad in (after[:-1], after + b"\0", after[1:] + after[:1]):
        with pytest.raises(edit.UnexpectedBytes):
            edit.verify_identity(raw, bad, script)


# --- refusals only a faulty codec could reach: negative controls -------------

def test_a_codec_that_does_not_reproduce_the_payload_is_refused(enabled, monkeypatch):
    raw = image(standard_zones())
    to_bytes = hz.Mini.to_bytes
    monkeypatch.setattr(hz.Mini, "to_bytes", lambda self: (
        to_bytes(hz.Mini(self.mini_id, b"Zone 9\0")) if self.payload == b"Zone 3\0" else to_bytes(self)))
    with pytest.raises(edit.CodecMismatch, match="does not reproduce"):
        edit.apply_edits(raw, [edit.EraseZoneCells(101, ((8, 1),))], "land")


def test_a_codec_write_to_an_untargeted_record_is_refused(enabled, monkeypatch):
    """SetZoneName goes through the generic codec path, where the check of
    the untouched records is the only guard."""
    raw = image(standard_zones())
    set_name = hz.Zone.set_name

    def stray(self, name):
        set_name(self, name)
        for zone in _COLLECTION[0].zones:
            if zone.chunk is not self.chunk:
                zone.set_centre((9.0, 9.0, 9.0))
                break
    _COLLECTION.clear()
    read = families._read
    monkeypatch.setattr(families, "_read", lambda payload, name: _COLLECTION.append(
        read(payload, name)) or _COLLECTION[-1])
    monkeypatch.setattr(hz.Zone, "set_name", stray)
    with pytest.raises(edit.UnexpectedBytes, match="untargeted"):
        edit.apply_edits(raw, [edit.SetZoneName(102, "Renamed")], "land")


_COLLECTION = []


def _replaced(planned, payload_records, index, record):
    records = list(payload_records)
    records[index] = record
    batch = dataclasses.replace(planned.op, expected_records=tuple(records))
    return dataclasses.replace(planned, op=batch), b"".join(records)


def test_planned_records_the_read_back_must_refuse(enabled, monkeypatch):
    """A plan whose own records are faulty (what only a codec bug could
    produce) is refused by both read-backs: a changed record that does not
    decode, one that decodes to other bytes, a checked zone that fails
    validation."""
    raw = image(standard_zones())
    planned = _planned(raw, [edit.EraseZoneCells(101, ((8, 1), (9, 1)))])
    records = planned.op.expected_records
    roster = [i for i, r in enumerate(records) if r[:4] == bytes(4) and r[7] & 0x80]
    untouched = roster[3]
    target = roster[1]
    # An unchecked record that does not decode (a zone of a cut header).
    bad, payload = _replaced(planned, records, untouched,
                             struct.pack("<II", 0, 0x80000004) + b"\x01\x02\x03\x04")
    _same_refusal(_both(_after_tree(raw, payload), bad), "PostconditionFailed")
    # The checked zone's name loses its NUL (same length): validation fails.
    name = b"Zone 1\0"
    record = records[target]
    assert record.count(name) == 1
    bad, payload = _replaced(planned, records, target, record.replace(name, b"Zone 1X"))
    _same_refusal(_both(_after_tree(raw, payload), bad), "CodecMismatch")
    # A changed record whose decode encodes to other bytes.
    after_ted = _after_tree(raw, b"".join(records))
    to_bytes = hz.Mini.to_bytes
    monkeypatch.setattr(hz.Mini, "to_bytes", lambda self: (
        to_bytes(hz.Mini(self.mini_id, b"Zone 7\0")) if self.payload == name else to_bytes(self)))
    _same_refusal(_both(after_ted, planned), "PostconditionFailed")


def test_a_refused_read_back_reports_the_whole_read_backs_message(enabled):
    """a review repro (RT6 review): the last byte of the erased zone's record
    flipped, which cuts a cell record short. The whole read-back's parser
    reports the overrun; the record read-back cannot prove the payload and
    must leave the verdict to it, message included."""
    raw = image(standard_zones())
    planned = _planned(raw, [edit.EraseZoneCells(101, ((8, 1), (9, 1)))])
    records = list(planned.op.expected_records)
    changed = next(i for i, (a, b) in enumerate(zip(records, planned.op.before_records))
                   if a != b)
    record = records[changed]
    records[changed] = record[:-1] + bytes((record[-1] ^ 1,))
    after_ted = _after_tree(raw, b"".join(records))
    record_verdict, whole_verdict = _both(after_ted, planned)
    assert record_verdict == whole_verdict
    assert record_verdict.startswith(
        "PostconditionFailed: cannot reparse family postconditions: chunk body overruns input at")


def test_the_record_read_back_accepts_without_the_whole_read_back(enabled, monkeypatch):
    """What it proves it accepts by itself, a check on an unchanged zone
    included (decoded and run there): the whole read-back is never asked."""
    raw = image(standard_zones())
    planned = _planned(raw, [edit.EraseZoneCells(101, ((8, 1), (9, 1)))])
    zones = hz.parse(_payload(raw)).zones
    unchanged = [z.zone_id for z in zones].index(103)
    extra = dataclasses.replace(planned, op=dataclasses.replace(
        planned.op, checks=planned.op.checks + ((unchanged, "cells", zones[unchanged].cells),)))
    after_ted = _after_tree(raw, b"".join(planned.op.expected_records))
    whole = []
    read = families._read
    monkeypatch.setattr(families, "_read", lambda *a: whole.append(a) or read(*a))
    for batch in (planned, extra):
        families.verify_batch(after_ted, batch)
    assert not whole
