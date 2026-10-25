"""Mini spans are relative to their chunk (RT7, 2026-10-24).

A mini's ``rel_span`` is a RelSpan whose offset is relative to its owning
chunk's header offset; chunk spans stay absolute. A chunk moved by an edit
then shares its mini body unchanged, so restage re-spans chunk nodes only.
What this file pins:
- every mini's relative offset plus its chunk's offset is the mini's
  header in the file, by an independent walk of the bytes (fixtures,
  retail maps with EAW_INSTALL, a large map with TED_LARGE_MAP);
- the rename is loud: ``mini.src_span`` raises AttributeError naming
  mini_span (sealed or not, read or write; hasattr is False), a reader
  written for absolute mini spans fails rather than slicing other bytes,
  a RelSpan never equals or hashes as a SrcSpan and does not unpack into
  two names, mini_span refuses a mini of another chunk;
- equality, repr, copy, deepcopy and pickling keep RelSpan;
- restage after an edit at the front, middle and tail of a file gives
  tree == parse(after), with every moved chunk's mini body shared.
"""
import copy
import os
import pickle
import struct
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import test_ted_edit_local_verify as rt3  # noqa: E402
import test_ted_edit_parse_reuse as reuse  # noqa: E402
from eaw_formats import ted_edit, ted_format, ted_objects  # noqa: E402
from eaw_formats.ted_edit import DeleteObject, SetField  # noqa: E402
from eaw_formats.ted_format import (  # noqa: E402
    ChunkBody, MiniBody, MiniNode, RelSpan, SrcSpan, body_kind, mini_span, mini_spans,
)

_SOURCES = ["land_three", "space_three", "families", "markers", "zones", "autoconnect",
            "corellia", "muunilinst", "space_kuat", "large"]


def _large_map():
    path = os.environ.get("TED_LARGE_MAP")
    if not path or not Path(path).is_file():
        pytest.skip("set TED_LARGE_MAP to a large land .ted")
    return Path(path).read_bytes()


def _source(name):
    return _large_map() if name == "large" else reuse._source(name)


def _mini_chunks(tree):
    """Every chunk with a mini body, in pre-order."""
    out, stack = [], list(reversed(tree.roots))
    while stack:
        node = stack.pop()
        kind = body_kind(node.body)
        if kind is MiniBody:
            out.append(node)
        elif kind is ChunkBody:
            stack.extend(reversed(node.body.children))
    return out


def _reference_mini_offsets(data, chunk_offset):
    """The file offsets of the mini headers of the chunk whose header is at
    ``chunk_offset``, from the bytes alone: 2-byte (id, length) framing over
    the chunk's body."""
    _, word = struct.unpack_from("<II", data, chunk_offset)
    pos, end, out = chunk_offset + 8, chunk_offset + 8 + (word & 0x7FFFFFFF), []
    while pos < end:
        out.append(pos)
        pos += 2 + data[pos + 1]
    assert pos == end
    return out


@pytest.mark.parametrize("name", _SOURCES)
@pytest.mark.parametrize("sealed", [True, False], ids=["sealed", "plain"])
def test_relative_offsets_plus_the_chunk_offset_are_the_file_offsets(name, sealed):
    data = _source(name)
    tree = ted_format.parse(data, sealed=sealed)
    chunks = _mini_chunks(tree)
    assert chunks
    count = 0
    for chunk in chunks:
        reference = _reference_mini_offsets(data, chunk.src_span.offset)
        minis = chunk.body.minis
        assert len(minis) == len(reference)
        pairs = list(mini_spans(chunk))
        for mini, at, (same, span) in zip(minis, reference, pairs):
            rel = mini.rel_span
            assert type(rel) is RelSpan and rel.relative_to == "chunk"
            assert chunk.src_span.offset + rel.offset == at
            assert rel.offset >= 8 and rel.length == 2 + len(mini.payload)
            assert same is mini and span == mini_span(chunk, mini) == SrcSpan(at, rel.length)
            assert type(span) is SrcSpan
            assert data[at] == mini.mini_id and data[at + 1] == len(mini.payload)
            assert data[at + 2:at + rel.length] == mini.payload
            count += 1
    assert count == sum(len(c.body.minis) for c in chunks)


# --- the rename is loud --------------------------------------------------------

def _a_mini(sealed):
    tree = ted_format.parse(reuse._land_three(), sealed=sealed)
    chunk = next(c for c in _mini_chunks(tree) if c.src_span.offset > 0)
    return tree, chunk, chunk.body.minis[-1]


@pytest.mark.parametrize("sealed", [True, False], ids=["sealed", "plain"])
def test_reading_a_mini_src_span_raises_and_says_why(sealed):
    _, _, mini = _a_mini(sealed)
    with pytest.raises(AttributeError, match="no src_span since RT7.*mini_span"):
        mini.src_span
    assert not hasattr(mini, "src_span")
    assert getattr(mini, "src_span", None) is None
    with pytest.raises(AttributeError):
        mini.src_span.offset
    if not sealed:
        with pytest.raises(AttributeError, match="no src_span since RT7"):
            mini.src_span = SrcSpan(0, 2)
    else:
        with pytest.raises((AttributeError, ted_format.SealedTreeError)):
            mini.src_span = SrcSpan(0, 2)
    assert "src_span" not in [f.name for f in __import__("dataclasses").fields(MiniNode)]
    with pytest.raises(TypeError):
        MiniNode(1, b"", src_span=SrcSpan(0, 2))


def _pre_rt7_reader(data, chunk):
    """A reader written for absolute mini spans (the shape of every
    byte-addressing reader before RT7)."""
    return [data[m.src_span.offset + 2:m.src_span.offset + m.src_span.length]
            for m in chunk.body.minis]


def _relative_misread(data, chunk):
    """The hazard the rename guards: a relative offset used as a file offset."""
    return [data[m.rel_span.offset + 2:m.rel_span.offset + m.rel_span.length]
            for m in chunk.body.minis]


@pytest.mark.parametrize("sealed", [True, False], ids=["sealed", "plain"])
def test_a_stale_reader_fails_instead_of_reading_other_bytes(sealed):
    data = reuse._land_three()
    tree, chunk, _ = _a_mini(sealed)
    with pytest.raises(AttributeError, match="mini_span"):
        _pre_rt7_reader(data, chunk)
    payloads = [m.payload for m in chunk.body.minis]
    # Taking the relative offset for an absolute one would read other bytes:
    assert _relative_misread(data, chunk) != payloads
    # through the helper, the bytes are the payloads:
    assert [data[s.offset + 2:s.offset + s.length] for _, s in mini_spans(chunk)] == payloads


def test_a_relspan_never_passes_for_a_srcspan():
    rel, src = RelSpan(10, 6), SrcSpan(10, 6)
    assert rel != src and src != rel and not (rel == src)
    assert rel != (10, 6) and (10, 6) != rel
    assert hash(rel) != hash(src) and src not in {rel} and rel not in {src: 1}
    assert repr(rel) == "RelSpan(offset=10, length=6, relative_to='chunk')"
    assert rel == RelSpan(10, 6) and hash(rel) == hash(RelSpan(10, 6))
    with pytest.raises(ValueError):
        offset, length = rel
    with pytest.raises(TypeError):
        SrcSpan(*rel)
    assert type(rel) is not SrcSpan and not isinstance(rel, SrcSpan)


def test_mini_span_refuses_a_mini_of_another_chunk():
    data = reuse._land_three()
    one, two = ted_format.parse(data), ted_format.parse(data)
    chunk = _mini_chunks(one)[1]
    other = _mini_chunks(two)[1]
    assert chunk == other
    with pytest.raises(ValueError, match="is not a mini of the chunk"):
        mini_span(chunk, other.body.minis[0])
    with pytest.raises(ValueError, match="is not a mini of the chunk"):
        mini_span(_mini_chunks(one)[0], chunk.body.minis[0])
    assert mini_span(chunk, chunk.body.minis[0]).offset == (
        chunk.src_span.offset + chunk.body.minis[0].rel_span.offset)


def test_tree_represents_rejects_an_absolute_offset_in_a_rel_span():
    data = reuse._land_three()
    tree = ted_format.parse(data)
    chunk = next(c for c in _mini_chunks(tree) if c.src_span.offset > 0)
    mini = chunk.body.minis[0]
    assert ted_format.tree_represents(tree, data)
    mini.rel_span = RelSpan(chunk.src_span.offset + mini.rel_span.offset, mini.rel_span.length)
    assert not ted_format.tree_represents(tree, data)
    mini.rel_span = RelSpan(mini.rel_span.offset - chunk.src_span.offset, mini.rel_span.length)
    assert ted_format.tree_represents(tree, data)
    assert ted_format.parse_reusing(data, tree) is tree


# --- equality, repr, copies, pickles --------------------------------------------

def test_copies_and_pickles_keep_relative_spans():
    data = reuse._land_three()
    sealed, plain = ted_format.parse(data, sealed=True), ted_format.parse(data)
    assert sealed == plain
    for tree in (sealed, plain):
        for clone in (pickle.loads(pickle.dumps(tree)), copy.deepcopy(tree), copy.copy(tree)):
            assert clone == plain
            for chunk in _mini_chunks(clone):
                assert all(type(m.rel_span) is RelSpan for m in chunk.body.minis)
    assert ted_format.is_sealed(pickle.loads(pickle.dumps(sealed)))
    _, chunk, mini = _a_mini(True)
    assert "rel_span=RelSpan(offset=" in repr(mini) and "src_span" not in repr(mini)
    assert copy.deepcopy(mini) == mini and type(copy.deepcopy(mini)) is MiniNode
    # two equal minis under chunks at other offsets are equal: the span is relative
    moved = ted_format._shifted(chunk, 100)
    assert moved.body is chunk.body and moved.src_span.offset == chunk.src_span.offset + 100


def test_a_mini_with_another_relative_offset_is_another_node():
    _, _, mini = _a_mini(False)
    other = MiniNode(mini.mini_id, mini.payload,
                     RelSpan(mini.rel_span.offset + 1, mini.rel_span.length))
    assert other != mini
    assert MiniNode(mini.mini_id, mini.payload, SrcSpan(*mini.rel_span[:2])) != mini


# --- restage at the front, middle and tail ------------------------------------------

def _records(tree):
    return ted_objects._object_records(tree)


def _edits(data):
    tree = ted_format.parse(data)
    ids = [o.objectid for o in ted_objects.objects_roster(tree)]
    team = ted_objects._team_keys(tree)
    plain = [i for i in ids if i not in team] or ids
    return {
        # c:0 (map properties) is the first root: every byte after it moves
        "first_root": [SetField("map.name", None, "RT7 front edit, a longer name")],
        "front": [DeleteObject(plain[0])],
        "middle": [DeleteObject(plain[len(plain) // 2])],
        "tail": [DeleteObject(plain[-1])],
    }


@pytest.mark.parametrize("name", ["land_three", "large"])
@pytest.mark.parametrize("where", ["first_root", "front", "middle", "tail"])
def test_restage_at_the_front_middle_and_tail_is_the_parse(name, where):
    before = _source(name)
    ops = _edits(before)[where]
    full_text, full_after, _ = rt3._outcome(before, ops, "land")
    if full_after is None and where == "first_root":
        pytest.skip(f"no map name to lengthen: {full_text}")
    tree = ted_format.parse(before, sealed=True)
    text, after, out = rt3._outcome(before, ops, "land", before_tree=tree, verify="local")
    assert text == full_text and after == full_after and after is not None
    assert len(after) != len(before)
    rt3._assert_tree_is_the_parse(out, after)
    assert out == ted_format.parse(after, sealed=True)
    assert ted_format.tree_represents(out, after)
    # every chunk the edit moved but did not rewrite shares its mini body
    before_by_body = {id(c.body): c for c in _mini_chunks(tree)}
    moved = [c for c in _mini_chunks(out) if id(c.body) in before_by_body]
    assert moved
    shifted = [c for c in moved if c.src_span != before_by_body[id(c.body)].src_span]
    if where != "tail":
        assert shifted  # the edit moved chunks and their mini bodies came along
    for chunk in shifted:
        assert chunk is not before_by_body[id(chunk.body)]
    for chunk in moved:
        for mini, span in mini_spans(chunk):
            assert after[span.offset + 2:span.offset + span.length] == mini.payload
    fresh = ted_edit.verify_full(after, out)
    assert fresh == out and out.deferred_verification is False


# --- runs of shared siblings (restage places them as one slice) --------------------

def _delete_first_record_view(tree):
    private = ted_format.CopyOnWrite(tree)
    private.own_all(ted_objects.OBJECT_LIST_PATH)
    records = private.tree.find_all(ted_objects.OBJECT_LIST_PATH)[0].body.children
    del records[0]
    return private


def test_a_run_of_shared_siblings_is_one_slice_and_the_parse(monkeypatch):
    before = reuse._land_three()
    tree = ted_format.parse(before, sealed=True)
    old = tree.find_all(ted_objects.OBJECT_LIST_PATH)[0].body.children
    runs = []
    real = ted_format._Restage.shared_run

    def spy(self, run, out):
        runs.append(tuple(run))
        pieces = len(self.pieces)
        real(self, run, out)
        assert len(self.pieces) == pieces + 1  # one slice of the before bytes per run
    monkeypatch.setattr(ted_format._Restage, "shared_run", spy)
    after, out = ted_format.restage(_delete_first_record_view(tree), before)
    # the records after the deleted one are placed as one run, not one by one
    assert [run for run in runs if run[0] is old[1]] == [tuple(old[1:])]
    assert len(old) - 1 >= 2
    rt3._assert_tree_is_the_parse(out, after)
    new = out.find_all(ted_objects.OBJECT_LIST_PATH)[0].body.children
    assert len(new) == len(old) - 1
    for moved, original in zip(new, old[1:]):  # the run: shifted copies, bodies shared
        assert moved is not original and moved.src_span.offset < original.src_span.offset
        assert [c.body for c in _mini_chunks(ted_format.TedFile([moved], b"", []))] == [
            c.body for c in _mini_chunks(ted_format.TedFile([original], b"", []))]


def test_a_run_whose_spans_do_not_tile_takes_the_full_path():
    """Siblings consecutive in the before tree tile its bytes, so a run is one
    slice; a sealed tree whose spans say otherwise (an explicit object-level
    write) is not proven, and restage declines it."""
    before = reuse._land_three()
    tree = ted_format.parse(before, sealed=True)
    last = tree.find_all(ted_objects.OBJECT_LIST_PATH)[0].body.children[-1]
    span = last.src_span
    object.__setattr__(last, "src_span", SrcSpan(span.offset + 1, span.length))
    assert ted_format.restage(_delete_first_record_view(tree), before) is None
    object.__setattr__(last, "src_span", span)
    assert ted_format.restage(_delete_first_record_view(tree), before) is not None
