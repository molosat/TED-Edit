"""Model, grammar, and find_all tests for tools/eaw_formats/ted_format.py."""
import struct

import pytest

from eaw_formats.ted_format import (
    ANY, Grammar, V1_GRAMMAR,
    ChunkBody, ChunkNode, Degradation, MiniBody, MiniNode, RawBody,
    RelSpan, SrcSpan, TedFile, TedParseError, TedWriteError, parse,
)
import ted_fixtures as fx
from eaw_formats import ted_format


def test_model_construction_and_error_fields():
    mini = MiniNode(12, b"GRASS.TGA\x00", RelSpan(8, 12))
    leaf = ChunkNode(0x00, 0x0000000C, MiniBody([mini]), SrcSpan(16, 20))
    root = ChunkNode(0x01, 0x80000014, ChunkBody([leaf]), SrcSpan(0, 28))
    ted = TedFile(roots=[root], tail=b"\xFF", degradations=[])
    assert ted.roots[0].body.children[0].body.minis[0].payload == b"GRASS.TGA\x00"
    assert ted.roots[0].raw_size_word & 0x80000000  # bit 31 carried, never derived

    deg = Degradation(path=(("c", 0x01),), offset=0)
    assert deg.offset == 0

    err = TedParseError("body overruns EOF", 8, (("c", 0x13),))
    assert err.offset == 8 and err.path == (("c", 0x13),)
    assert "8" in str(err)

    werr = TedWriteError("mini payload exceeds u8 length field", (("c", 0x00), ("m", 29)))
    assert werr.path[-1] == ("m", 29)


def test_v1_grammar_matches_spec_table():
    # Wrapped terrain spine (records 1-5) + env routes + root map-properties;
    # everything else raw. Direct-root 0x101 (former records 6-9) RETIRED to
    # raw 2026-08-26 (0 witnesses across 2,430 real maps; no independent parser
    # reads it) -- see the four "raw" assertions below.
    assert V1_GRAMMAR.kind_for((("c", 0x01),)) == "chunks"
    assert V1_GRAMMAR.kind_for((("c", 0x01), ("c", 0x101))) == "chunks"
    assert V1_GRAMMAR.kind_for((("c", 0x01), ("c", 0x101), ("c", 0x00))) == "minis"
    assert V1_GRAMMAR.kind_for((("c", 0x01), ("c", 0x101), ("c", 0x02))) == "chunks"
    assert V1_GRAMMAR.kind_for(
        (("c", 0x01), ("c", 0x101), ("c", 0x02), ("c", 0x1234))) == "minis"  # wildcard
    # direct-root 0x101 is RETIRED -- a top-level terrain chunk now decodes raw
    assert V1_GRAMMAR.kind_for((("c", 0x101),)) == "raw"
    assert V1_GRAMMAR.kind_for((("c", 0x101), ("c", 0x00))) == "raw"
    assert V1_GRAMMAR.kind_for((("c", 0x101), ("c", 0x02))) == "raw"
    assert V1_GRAMMAR.kind_for((("c", 0x101), ("c", 0x02), ("c", 0x99))) == "raw"
    # P1a: wrapped environment routes
    assert V1_GRAMMAR.kind_for((("c", 0x01), ("c", 0x100))) == "chunks"
    assert V1_GRAMMAR.kind_for((("c", 0x01), ("c", 0x100), ("c", 0x4))) == "chunks"
    assert V1_GRAMMAR.kind_for(
        (("c", 0x01), ("c", 0x100), ("c", 0x4), ("c", 0x6))) == "minis"
    # P1b: root map-properties is a mini-list (proof: the recorded test results
    # "P1b properties-route proof", E02 pair)
    assert V1_GRAMMAR.kind_for((("c", 0x00),)) == "minis"
    # siblings of 0x4 stay raw by omission (0x2 per-map global, 0x8 constant)
    assert V1_GRAMMAR.kind_for((("c", 0x01), ("c", 0x100), ("c", 0x2))) == "raw"
    assert V1_GRAMMAR.kind_for((("c", 0x01), ("c", 0x100), ("c", 0x8))) == "raw"
    # direct-root 0x100 is NOT authorized (0/439 witnesses)
    assert V1_GRAMMAR.kind_for((("c", 0x100),)) == "raw"
    # unauthorised paths default to raw
    assert V1_GRAMMAR.kind_for((("c", 0x13),)) == "raw"
    assert V1_GRAMMAR.kind_for((("c", 0x01), ("c", 0x101), ("c", 0x05))) == "raw"  # depth-3 exact, no wildcard at this position
    # full-path exact-length: a longer path never matches a shorter pattern
    assert V1_GRAMMAR.kind_for((("c", 0x01), ("c", 0x01))) == "raw"


def test_exact_beats_wildcard():
    g = Grammar([
        ((("c", 0x02), ("c", ANY)), "minis"),
        ((("c", 0x02), ("c", 0x07)), "raw"),
    ])
    assert g.kind_for((("c", 0x02), ("c", 0x07))) == "raw"     # exact wins
    assert g.kind_for((("c", 0x02), ("c", 0x08))) == "minis"   # wildcard catches rest


def test_load_time_rejections():
    with pytest.raises(ValueError):   # identical patterns (equal specificity)
        Grammar([((("c", 0x01),), "chunks"), ((("c", 0x01),), "raw")])
    with pytest.raises(ValueError):   # two wildcards at the same position
        Grammar([((("c", 0x01), ("c", ANY)), "minis"),
                 ((("c", 0x01), ("c", ANY)), "chunks")])
    with pytest.raises(ValueError):   # mini-targeted pattern forbidden (s5.2)
        Grammar([((("c", 0x01), ("m", 12)), "raw")])
    with pytest.raises(ValueError):   # wildcard not in final position
        Grammar([((("c", ANY), ("c", 0x01)), "chunks")])
    with pytest.raises(ValueError):   # empty pattern
        Grammar([((), "chunks")])


from ted_fixtures import FOREIGN_LAYER_ID, foreign_wrapped_map


def test_find_all_addresses_chunks_and_minis():
    ted = parse(foreign_wrapped_map())
    layers = ted.find_all((("c", 0x01), ("c", 0x101), ("c", 0x02), ("c", FOREIGN_LAYER_ID)))
    assert len(layers) == 1 and layers[0].type_id == FOREIGN_LAYER_ID
    colors = ted.find_all(
        (("c", 0x01), ("c", 0x101), ("c", 0x02), ("c", FOREIGN_LAYER_ID), ("m", 12)))
    assert [m.payload for m in colors] == [b"GRASS.TGA\x00"]
    assert ted.find_all((("c", 0x99),)) == []
    # exact-length: a prefix of a real path matches only the node at that depth
    assert [n.type_id for n in ted.find_all((("c", 0x01),))] == [0x01]


def test_object_subtree_frames_as_nodes():
    data = fx.object_map(
        fx.object_record(1001, 0xAABBCCDD, (10.0, 20.0, 30.0), (0.0, 0.0, 90.0)),
        team_entries=(fx.team_entry(1001),),
    )
    ted = parse(data)
    # 0x44C list body frames as chunks
    lst = ted.find_all((("c", 0x01), ("c", 0x102), ("c", 0x01)))[0]
    assert isinstance(lst.body, ChunkBody)
    assert [c.type_id for c in lst.body.children] == [0x44C]
    # 0x4B0 frames as a mini body
    b0 = ted.find_all((("c", 0x01), ("c", 0x102), ("c", 0x01),
                       ("c", 0x44C), ("c", 0x459), ("c", 0x4B0)))[0]
    assert isinstance(b0.body, MiniBody)
    assert {m.mini_id for m in b0.body.minis} >= {0x00, 0x01, 0x04, 0x05}
    # root 0x02 team entries frame as minis
    entry = ted.find_all((("c", 0x02), ("c", 0x0B)))[0]
    assert isinstance(entry.body, MiniBody)


def test_object_map_round_trips_byte_identical():
    data = fx.object_map(
        fx.object_record(1001, 0xAABBCCDD, (10.0, 20.0, 30.0), (0.0, 0.0, 90.0)),
        team_entries=(fx.team_entry(1001),),
    )
    assert parse(data).to_bytes(use_cache=False) == data


@pytest.mark.parametrize("enabled", [True, False])
@pytest.mark.parametrize("data", [fx.wrapped_map(), struct.pack("<II", 1, 64)])
def test_parse_pauses_the_collector_and_restores_the_callers_state(enabled, data):
    import gc
    seen = []
    original = ted_format._parse

    def recording(raw, grammar):
        seen.append(gc.isenabled())
        return original(raw, grammar)

    was = gc.isenabled()
    (gc.enable if enabled else gc.disable)()
    ted_format._parse = recording
    try:
        try:
            parse(data)
        except TedParseError:
            pass
        assert seen == [False]
        assert gc.isenabled() is enabled
    finally:
        ted_format._parse = original
        (gc.enable if was else gc.disable)()


def test_dropped_trees_free_without_the_cyclic_collector():
    # The walks must not hold the trees in reference cycles: a real map's
    # discarded edit and save trees were each left for the collector.
    import gc
    import weakref
    from eaw_formats.ted_format import CopyOnWrite

    layer = (("c", 0x01), ("c", 0x101), ("c", 0x02), ("c", FOREIGN_LAYER_ID))
    was = gc.isenabled()
    gc.collect()
    gc.disable()
    try:
        ted = parse(foreign_wrapped_map())
        assert ted.find_all(layer + (("m", 12),)) and ted.degradations is not None
        cow = CopyOnWrite(ted)
        cow.own_all(layer)
        assert cow.tree.find_all(layer)[0] is not ted.find_all(layer)[0]
        refs = [weakref.ref(ted), weakref.ref(cow.tree), weakref.ref(cow),
                weakref.ref(ted.roots[0])]
        del ted, cow
        assert [ref() for ref in refs] == [None] * len(refs)
    finally:
        if was:
            gc.enable()
