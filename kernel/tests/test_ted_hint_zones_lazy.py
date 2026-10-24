"""Hint-zone cell and connection lists decode lazily (2026-10-23).

A zone stroke release on a 96-zone, 46,656-cell land map re-encoded every
cell record about ten times (planning plus readback) and decoded the leaf
twice: 0.6-1.2 s per stroke. ``ted_hint_zones.parse`` now proves each
standard cell / connection list's framing with one pattern match and keeps
the list as its source bytes until something reads it, so untouched zones
encode as their source and only the edited lists are decoded.

Every test compares the lazy codec with the eager one (``_LAZY`` emptied):
the same trees, reads, mutations, encodings, refusals, and the same
apply_edits outcome for every zone operation.
"""
import copy
import struct
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eaw_formats import ted_edit as edit, ted_format, ted_hint_zones as hz  # noqa: E402
from ted_fixtures import chunk, mini  # noqa: E402
from test_ted_edit_families import FLAGS, pass30_image  # noqa: E402
from test_ted_edit_parse_reuse import _real_map  # noqa: E402

ZONES = (("c", 1), ("c", 0x10B))


@pytest.fixture
def enabled(monkeypatch):
    for flag in FLAGS:
        monkeypatch.setattr(edit, flag, True)


@pytest.fixture
def eager(monkeypatch):
    """Switch the codec to the eager decode; call it to apply."""
    return lambda: monkeypatch.setattr(hz, "_LAZY", {})


def standard_zones(count=6, cells=24, width=8, grid=16, *, opaque=True):
    """Zones exactly as the editor writes them (standard cell and
    connection records), so every list is read lazily; zone 3 also keeps
    an empty-leaf connection list and zone 4 an opaque cell record."""
    collection = hz.HintZones()
    for index in range(count):
        ident = 100 + index
        zone = collection.append_zone((index * 20.0, 5.0, 0.0), f"Zone {index}",
                                      (1, 0, 0, 1), ident, width)
        zone.add_hint("Base", 1.5)
        start = index * cells
        zone.paint_cells(tuple(((start + k) % grid, (start + k) // grid) for k in range(cells)))
        if index != 3:
            for other in range(count):
                if other != index and (other + index) % 2:
                    zone.set_connection_bit(100 + other, 1 << ((other + index) % 9), width)
    if opaque:
        odd = collection.zones[4]._list_chunk(7).children[0]
        odd.minis.append(hz.Mini(0xf2, b"cell opaque"))
    collection.chunks.insert(1, hz.Chunk(0xdef, payload=b"family opaque"))
    return collection.to_bytes()


def image(payload, grid=16):
    terrain = chunk(0, mini(0, struct.pack("<I", grid)) + mini(1, struct.pack("<I", grid)))
    terrain += chunk(5, b"\0" * (grid * grid * 4))
    return (chunk(1, chunk(0x101, terrain) + chunk(0x10B, payload, container_bit=True),
                  container_bit=True) + chunk(0x13, b"preview\xff", container_bit=True) + b"tail")


def _payload(raw):
    return ted_format.parse(raw).find_all(ZONES)[0].body.payload


SOURCES = {
    "standard": standard_zones,
    "standard_u32": lambda: standard_zones(width=4),
    "pass30": lambda: _payload(pass30_image()),
    "corellia": lambda: _payload(_real_map("corellia")),
    "muunilinst": lambda: _payload(_real_map("muunilinst")),
}


def _lists(collection):
    for top in collection.chunks:
        if top.container_flag:
            for child in top.children:
                if child.chunk_id in (7, 14) and child.container_flag:
                    yield child


def _reads(collection):
    return [(z.zone_id, z.zone_id_width, z.name, z.centre, z.colour, z.hint_count,
             z.cell_count, z.list_index, z.hints, z.connections, z.cells)
            for z in collection.zones]


@pytest.mark.parametrize("source", SOURCES)
def test_lazy_parse_equals_the_eager_parse(source, eager):
    payload = SOURCES[source]()
    lazy = hz.parse(payload)
    assert lazy.to_bytes() == payload
    pending = [not c.decoded for c in _lists(lazy)]
    if source.startswith("standard"):
        # Every list but zone 4's (an opaque record) stays undecoded.
        assert sum(pending) == len(pending) - 1
    reads = _reads(lazy)
    eager()
    reference = hz.parse(payload)
    assert all(c.decoded for c in _lists(reference))
    assert _reads(reference) == reads
    assert lazy == reference
    assert lazy.to_bytes() == reference.to_bytes() == payload


def test_reading_cells_does_not_decode_the_list():
    lazy = hz.parse(standard_zones())
    before = [c.decoded for c in _lists(lazy)]
    cells = [z.cells for z in lazy.zones]
    assert [c.decoded for c in _lists(lazy)] == before
    assert sum(len(c) for c in cells) == 6 * 24
    node = lazy.zones[0]._list_chunk(7)
    assert hz.standard_cells(node) == lazy.zones[0].cells
    node.children  # decoded on the first read of its records
    assert node.decoded and hz.standard_cells(node) is None


def _first_list(collection, ident):
    return collection.zones[0]._list_chunk(ident)


MUTATIONS = {
    "paint": lambda c: c.zones[0].paint_cells(((15, 15), (14, 15))),
    "erase": lambda c: c.zones[1].erase_cells(((0, 2), (1, 2))),
    "connect": lambda c: c.zones[0].set_connection_bit(105, 256, 8),
    "disconnect": lambda c: c.zones[0].set_connection_bit(101, 0xFFFF, 8, clear=True),
    "clear-connections": lambda c: c.zones[2].clear_connections(),
    "centre": lambda c: c.zones[0].set_centre((1.0, 2.0, 3.0)),
    "delete-zone": lambda c: c.delete_zone(c.zones[1]),
    "append-zone": lambda c: c.append_zone((0, 0, 0), "New", (0, 0, 0, 1), 999, 8),
    "list-payload": lambda c: setattr(_first_list(c, 7), "payload", b""),
    "list-flag": lambda c: setattr(_first_list(c, 7), "container_flag", False),
    "list-id": lambda c: setattr(_first_list(c, 14), "chunk_id", 0x55),
    "list-children": lambda c: setattr(_first_list(c, 7), "children", []),
    "list-minis": lambda c: setattr(_first_list(c, 14), "minis", [hz.Mini(1, b"x")]),
    "append-record": lambda c: _first_list(c, 7).children.append(
        hz.Chunk(0, minis=[hz.Mini(1, struct.pack("<2H", 9, 9)), hz.Mini(2, b"\x01")])),
    "record-payload": lambda c: setattr(_first_list(c, 7).children[0].minis[0], "payload",
                                        struct.pack("<2H", 7, 7)),
    "deepcopy-then-erase": lambda c: c.chunks.__setitem__(
        0, _erased_copy(c.chunks[0])),
}


def _erased_copy(top):
    clone = copy.deepcopy(top)
    hz.Zone(clone).erase_cells(((0, 0),))
    return clone


@pytest.mark.parametrize("mutation", MUTATIONS)
def test_mutations_encode_as_the_eager_codec(mutation, eager):
    payload = standard_zones()
    lazy = hz.parse(payload)
    MUTATIONS[mutation](lazy)
    lazy_bytes = lazy.to_bytes()
    eager()
    reference = hz.parse(payload)
    MUTATIONS[mutation](reference)
    assert lazy_bytes == reference.to_bytes()
    assert lazy == reference
    if mutation not in ("list-payload", "list-minis"):  # containers ignore both
        assert lazy_bytes != payload


def _corrupt(payload, how):
    collection = hz.parse(payload)
    node = collection.zones[0]._list_chunk(7 if how != "connection" else 14)
    body = node.payload
    if how == "truncated-record":
        body = body[:-3]
    elif how == "overrun-record":
        body = body[:4] + struct.pack("<I", 0x7FFF) + body[8:]
    else:
        body = body[:-1]
    framed = struct.pack("<II", node.chunk_id, len(body) | 0x80000000) + body
    raw = node.to_bytes()
    start = payload.index(raw)
    # Resize every enclosing chunk the cut list belongs to (the zone).
    zone_raw = collection.zones[0].to_bytes()
    zone_start = payload.index(zone_raw)
    new_zone_body = zone_raw[8:].replace(raw, framed)
    new_zone = struct.pack("<II", 0, len(new_zone_body) | 0x80000000) + new_zone_body
    assert zone_start <= start
    return payload[:zone_start] + new_zone + payload[zone_start + len(zone_raw):]


@pytest.mark.parametrize("how", ["truncated-record", "overrun-record", "connection"])
def test_malformed_lists_refuse_at_parse_exactly_as_eager(how, eager):
    payload = _corrupt(standard_zones(), how)
    with pytest.raises(ValueError) as lazy_error:
        hz.parse(payload)
    eager()
    with pytest.raises(ValueError) as eager_error:
        hz.parse(payload)
    assert str(lazy_error.value) == str(eager_error.value)


# --- the family planner over lazy lists -------------------------------------

def _zone_ops():
    return {
        "erase": [edit.EraseZoneCells(101, ((8, 1), (9, 1), (10, 1)))],
        "erase-absent": [edit.EraseZoneCells(101, ((15, 15),))],
        "paint": [edit.PaintZoneCells(100, ((15, 15), (14, 15), (0, 1)))],
        "paint-two": [edit.PaintZoneCells(100, ((15, 14),)),
                      edit.EraseZoneCells(102, ((0, 3),))],
        "paint-outside": [edit.PaintZoneCells(100, ((16, 0),))],
        "connect": [edit.ConnectZones(100, 103, 4)],
        "disconnect": [edit.DisconnectZones(100, 101, 2)],
        "centre": [edit.SetZoneCentre(102, (1.0, 2.0, 3.0))],
        "name": [edit.SetZoneName(102, "Renamed")],
        "hint-value": [edit.SetHintValue(102, "Base", 4.0)],
        "add-hint": [edit.AddHint(102, "Retreat", 2.0)],
        "delete": [edit.DeleteZone(101)],
        "add": [edit.AddZone((1.0, 2.0, 3.0), name="New")],
        "reset": [edit.ResetZoneConnections()],
        "autoconnect": [edit.AutoConnectZones()],
    }


def _outcome(raw, ops):
    try:
        after, results = edit.apply_edits(raw, ops, "land")
    except edit.TedEditError as exc:
        return f"refused {type(exc).__name__}: {exc}"
    return after, results


def _with_duplicate_cell(payload):
    collection = hz.parse(payload)
    zone = collection.zones[1]
    node = zone._list_chunk(7)
    node.children = node.children + [copy.deepcopy(node.children[0])]
    for m in zone.minis:
        if m.mini_id == 3:
            m.payload = struct.pack("<I", len(node.children))
    return collection.to_bytes()


def _with_wrong_count(payload):
    collection = hz.parse(payload)
    for m in collection.zones[2].minis:
        if m.mini_id == 3:
            m.payload = struct.pack("<I", 1)
    return collection.to_bytes()


IMAGES = {
    "standard": standard_zones,
    "duplicate-cell": lambda: _with_duplicate_cell(standard_zones()),
    "wrong-count": lambda: _with_wrong_count(standard_zones()),
}


@pytest.mark.parametrize("ops", _zone_ops())
@pytest.mark.parametrize("which", IMAGES)
def test_zone_edits_have_the_eager_outcome(which, ops, enabled, eager):
    raw = image(IMAGES[which]())
    planned = _zone_ops()[ops]
    lazy = _outcome(raw, planned)
    eager()
    assert _outcome(raw, _zone_ops()[ops]) == lazy
    if which == "standard" and ops in ("erase", "paint", "connect", "delete", "add"):
        assert not isinstance(lazy, str), lazy
    if which == "duplicate-cell" and ops in ("paint", "paint-two"):
        assert isinstance(lazy, str) and "DuplicateTarget" in lazy


def test_a_zone_cell_edit_decodes_and_encodes_only_the_edited_list(enabled, monkeypatch):
    """Planning and readback of one zone's erase used to decode every cell
    list twice and encode every cell record about ten times."""
    zones, cells = 12, 40
    raw = image(standard_zones(count=zones, cells=cells, grid=32, opaque=False), grid=32)
    decoded, encoded = [], []
    read_chunks, to_bytes = hz._read_chunks, hz.Chunk.to_bytes

    def counting_read(data, path=()):
        decoded.extend([path] if path == (0, 7) else [])
        return read_chunks(data, path)

    def counting_encode(self):
        if (self.minis is not None and [m.mini_id for m in self.minis] == [1, 2]
                and len(self.minis[1].payload) == 1):
            encoded.append(self)
        return to_bytes(self)

    monkeypatch.setattr(hz, "_read_chunks", counting_read)
    monkeypatch.setattr(hz.Chunk, "to_bytes", counting_encode)
    after, _ = edit.apply_edits(raw, [edit.EraseZoneCells(101, ((8, 1), (9, 1)))], "land")
    monkeypatch.undo()
    # Only zone 101's list is decoded (once, by the planner), and only its
    # records are encoded: never the other 11 zones' 440.
    assert decoded == [(0, 7)]
    assert len({id(record) for record in encoded}) <= cells
    erased = hz.parse(_payload(after)).zones[1].cells
    assert len(erased) == cells - 2 and (8, 1, 1) not in erased
