"""The hint-zone decode lands on disk: a map's leaf is the same bytes every
time it opens, and its decode is half a second of GUI-thread Python."""

import json

import pytest

from tededit import features, kernel
from tededit.gamedata import _cache_dir
from test_features import helper


@pytest.fixture(autouse=True)
def kernel_on_path():
    kernel._modules(editing=False)   # the kernel's own test helper imports eaw_formats


@pytest.fixture
def payload():
    zones = helper("test_ted_hint_zones")
    cells = [(x, y, 1 if (x + y) % 7 else 0) for y in range(96) for x in range(96)]
    return (zones.zone(zones.properties(0x123456789abcdef0, "Alpha", [("Base", 2.0), ("Chokepoint", 0.25)]),
                       [(0xabcdef0123456789, 32), (9, 128)], cells)
            + zones.zone(zones.properties(7, "Beta", id_width=4), [], [(1, 2, 255)], connection_width=4))


@pytest.fixture
def cold(monkeypatch):
    monkeypatch.setattr(features, "_zone_cache", [None, ()])
    features.ZONE_DISK_CACHE_STATS.update(hits=0, misses=0)


def counting_parse(monkeypatch):
    hints = kernel.import_kernel_module("ted_hint_zones")
    counts = {"parse": 0}
    parse = hints.parse

    def counted(payload):
        counts["parse"] += 1
        return parse(payload)
    monkeypatch.setattr(hints, "parse", counted)
    return counts


def test_a_second_open_reads_the_decode_from_disk(payload, cold, monkeypatch):
    counts = counting_parse(monkeypatch)
    assert len(payload) >= features.ZONE_DISK_CACHE_MIN_BYTES
    first = features._zone_infos(payload)
    assert counts["parse"] == 1 and features.ZONE_DISK_CACHE_STATS == {"hits": 0, "misses": 1}
    files = list(_cache_dir().glob("zones-*.json"))
    assert len(files) == 1 and not list(_cache_dir().glob("*.tmp"))
    features._zone_cache[:] = [None, ()]   # another process
    second = features._zone_infos(payload)
    assert counts["parse"] == 1 and features.ZONE_DISK_CACHE_STATS == {"hits": 1, "misses": 1}
    assert second == first
    # The same Python values: tuples where the decode makes tuples, exact numbers.
    for a, b in zip(second, first):
        for name in ("centre", "hints", "connections", "cells", "colour"):
            assert type(getattr(a, name)) is type(getattr(b, name))
        assert all(type(cell) is tuple for cell in a.cells)
        assert a.zone_id == b.zone_id and type(a.zone_id) is int
    assert second[0].zone_id == 0x123456789abcdef0 and second[0].hints == (("Base", 2.0), ("Chokepoint", 0.25))
    assert second[0].centre == (1.25, -2.5, 3.75) and second[1].id_width == 4
    assert len(second[0].cells) == 96 * 96 and second[0].cells[8] == (8, 0, 1)
    # Equal bytes in the same process still read the in-memory decode.
    assert features._zone_infos(bytes(payload)) is second


def test_a_damaged_or_foreign_cache_file_is_decoded_afresh(payload, cold, monkeypatch):
    counts = counting_parse(monkeypatch)
    features._zone_infos(payload)
    path = next(_cache_dir().glob("zones-*.json"))
    path.write_text("{not json", encoding="utf-8")
    features._zone_cache[:] = [None, ()]
    assert features._zone_infos(payload)[0].name == "Alpha"
    assert counts["parse"] == 2
    assert json.loads(path.read_text(encoding="utf-8"))["version"] == features.ZONE_DISK_CACHE_VERSION
    saved = json.loads(path.read_text(encoding="utf-8"))
    saved["version"] = features.ZONE_DISK_CACHE_VERSION + 1
    path.write_text(json.dumps(saved), encoding="utf-8")
    features._zone_cache[:] = [None, ()]
    features._zone_infos(payload)
    assert counts["parse"] == 3


def test_the_cache_follows_the_kernel_decoder_and_the_leaf(payload, cold, monkeypatch):
    counts = counting_parse(monkeypatch)
    features._zone_infos(payload)
    features._zone_cache[:] = [None, ()]
    zones = helper("test_ted_hint_zones")
    other = zones.zone(zones.properties(3, "Gamma"), [], [(x, y, 0) for y in range(96) for x in range(96)])
    assert features._zone_infos(other)[0].name == "Gamma"   # other bytes: a different leaf
    assert counts["parse"] == 2
    monkeypatch.setattr(features, "_zone_decoder_fingerprint", lambda: "other-decoder")
    features._zone_cache[:] = [None, ()]
    features._zone_infos(payload)
    assert counts["parse"] == 3 and len(list(_cache_dir().glob("zones-*.json"))) == 3


def test_small_leaves_and_unwritable_caches_decode_as_before(cold, monkeypatch, tmp_path):
    counts = counting_parse(monkeypatch)
    zones = helper("test_ted_hint_zones")
    small = zones.zone(zones.properties(1, "Tiny"), [], [(1, 1, 1)])
    assert features._zone_infos(small)[0].name == "Tiny"
    assert counts["parse"] == 1 and not list(_cache_dir().glob("zones-*.json"))
    assert features.ZONE_DISK_CACHE_STATS == {"hits": 0, "misses": 0}
    big = small * 2000
    # A decoder without a file keeps the cache off.
    with pytest.MonkeyPatch.context() as context:
        context.setattr(features, "_zone_decoder_fingerprint", lambda: None)
        assert features._zone_disk_cache_path(big) is None
    blocked = tmp_path / "blocked"
    blocked.write_text("a file where the cache directory should be")
    monkeypatch.setenv("LOCALAPPDATA", str(blocked))
    monkeypatch.setattr(features, "_zone_disk_cache_path",
                        lambda payload: blocked / "TED-Edit" / "cache" / "zones-x.json")
    # A fresh decode (no recent decode whose zone records it repeats).
    features._zone_cache[:] = [None, ()]
    assert len(features._zone_infos(big)) == 2000
    assert counts["parse"] == 2 and features.ZONE_DISK_CACHE_STATS["misses"] == 1


def test_the_disk_cache_keeps_the_newest_files(tmp_path, monkeypatch):
    import os
    monkeypatch.setattr(features, "ZONE_DISK_CACHE_KEEP", 2)
    for index in range(4):
        path = tmp_path / f"zones-{index}.json"
        path.write_text("{}", encoding="utf-8")
        os.utime(path, ns=(index * 10**9, index * 10**9))
    features._prune_zone_disk_cache(tmp_path)
    assert sorted(path.name for path in tmp_path.glob("zones-*.json")) == ["zones-2.json", "zones-3.json"]


# --- edits: the zone records an edit did not touch keep their decode -------------------

def _leaf(zones, alpha_cells, beta_name="Beta"):
    return (zones.zone(zones.properties(0x123456789abcdef0, "Alpha", [("Base", 2.0)]), [(9, 128)], alpha_cells)
            + zones.zone(zones.properties(7, beta_name, id_width=4), [], [(1, 2, 255)], connection_width=4)
            + zones.zone(zones.properties(8, "Gamma"), [], [(x, 50, 0) for x in range(96)]))


def _fresh(payload):
    decoded = kernel.import_kernel_module("ted_hint_zones").parse(payload)
    return tuple(features._zone_info(zone) for zone in decoded.zones)


def test_an_edit_decodes_only_the_zones_it_changed_and_skips_the_disk(cold, monkeypatch):
    zones = helper("test_ted_hint_zones")
    cells = [(x, y, 1) for y in range(96) for x in range(96)]
    before = _leaf(zones, cells)
    first = features._zone_infos(before)
    assert len(list(_cache_dir().glob("zones-*.json"))) == 1
    built = []
    real = features._zone_info
    monkeypatch.setattr(features, "_zone_info", lambda zone: built.append(zone.name) or real(zone))
    reads = []
    monkeypatch.setattr(features, "_read_zone_disk_cache", lambda path: reads.append(path))
    after = _leaf(zones, cells[:-40])                    # an erase of 40 cells from Alpha
    second = features._zone_infos(after)
    assert built == ["Alpha"] and reads == []
    assert second == _fresh(after) and second[0] != first[0]
    assert second[1] is first[1] and second[2] is first[2]
    assert len(list(_cache_dir().glob("zones-*.json"))) == 1      # nothing written for the edit
    # Undo and redo: the earlier bytes (equal, not identical) read the recent decode.
    built.clear()
    assert features._zone_infos(bytes(bytearray(before))) is first and built == []
    assert features._zone_infos(bytes(bytearray(after))) is second and built == []


def test_most_zones_changed_takes_the_whole_decode(cold):
    zones = helper("test_ted_hint_zones")
    features._zone_infos(_leaf(zones, [(1, 1, 1)]))
    other = (zones.zone(zones.properties(3, "Delta"), [], [(x, 3, 0) for x in range(96)])
             + zones.zone(zones.properties(4, "Epsilon"), [], [(x, 4, 0) for x in range(96)]))
    assert features._zone_infos(other) == _fresh(other)


def test_an_edit_after_a_disk_hit_still_reuses_the_unchanged_zones(cold, monkeypatch):
    zones = helper("test_ted_hint_zones")
    cells = [(x, y, 1) for y in range(96) for x in range(96)]
    before = _leaf(zones, cells)
    features._zone_infos(before)
    features._zone_cache[:] = [None, ()]                 # another process: the disk serves it
    first = features._zone_infos(before)
    assert features.ZONE_DISK_CACHE_STATS["hits"] == 1
    after = _leaf(zones, cells, beta_name="Renamed")
    second = features._zone_infos(after)
    assert second == _fresh(after) and second[0] is first[0] and second[2] is first[2]


def test_a_saved_leaf_is_written_to_the_disk_cache(cold):
    zones = helper("test_ted_hint_zones")
    cells = [(x, y, 1) for y in range(96) for x in range(96)]
    features._zone_infos(_leaf(zones, cells))
    edited = _leaf(zones, cells[:-1])
    infos = features._zone_infos(edited)
    assert len(list(_cache_dir().glob("zones-*.json"))) == 1
    fmt = kernel.import_kernel_module("ted_format")
    leaf = fmt.ChunkNode(type_id=0x10B, raw_size_word=len(edited), body=fmt.RawBody(edited),
                         src_span=fmt.SrcSpan(0, 0))
    tree = fmt.TedFile(roots=[fmt.ChunkNode(type_id=1, raw_size_word=0x80000000,
                                            body=fmt.ChunkBody([leaf]), src_span=fmt.SrcSpan(0, 0))],
                       tail=b"", degradations=[])
    features.persist_zone_decode(tree)
    assert len(list(_cache_dir().glob("zones-*.json"))) == 2
    features._zone_cache[:] = [None, ()]
    hits = features.ZONE_DISK_CACHE_STATS["hits"]
    assert features._zone_infos(edited) == infos and features.ZONE_DISK_CACHE_STATS["hits"] == hits + 1
