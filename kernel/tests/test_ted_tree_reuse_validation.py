"""A reused tree can never change a gate's verdict on the bytes (2026-10-23).

The save gates (original_tree / staged_tree keywords) and apply_edits
(before_tree) let a caller hand in a parse it already holds. They used to
check only that the tree's kept source equalled the bytes, so a tree
modified in place after its parse -- its source still equal -- was read
instead of the bytes: a staged file with a forbidden passability code
passed passability.registry_gate given a tree whose passability payload
had been replaced, and apply_edits wrote a change the caller had made to
its tree into the edited bytes.

ted_format.tree_represents(tree, data) now decides reuse: it holds exactly
when the tree is what parse(data) builds (every header, span, body kind,
mini, payload, the tail and the degradations checked against the bytes),
and any other tree is declined and the bytes are parsed. Each regression
below hands a gate the bytes it must refuse and a tree that says
otherwise, and requires the verdict it gives without a tree.
"""
import random
import struct
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eaw_formats import (  # noqa: E402
    ted_edit, ted_format, ted_paint, ted_passability, ted_sculpt, ted_tracks)
from eaw_formats.ted_format import (  # noqa: E402
    ChunkBody, Degradation, MiniBody, RawBody, RelSpan, SrcSpan, tree_represents)
from test_ted_edit_families import FLAGS, image as families_image  # noqa: E402
from test_ted_edit_parse_reuse import _land_three, _moves, _real_map  # noqa: E402
from test_ted_gate_tree_reuse import (  # noqa: E402
    CELLS, OBJECTS, _heights, _layers, _map, _outcome, _rewrite)
from test_ted_hint_zones_lazy import image as zone_image, standard_zones  # noqa: E402

TRACKS = (("c", 1), ("c", 0x101), ("c", 9))
ZONES = (("c", 1), ("c", 0x10B))


# --- tree_represents ----------------------------------------------------------

def _nodes(tree):
    stack = list(reversed(tree.roots))
    while stack:
        node = stack.pop()
        yield node
        if isinstance(node.body, ChunkBody):
            stack.extend(reversed(node.body.children))


def _first(tree, cls):
    return next(n for n in _nodes(tree) if type(n.body) is cls and (
        cls is not ChunkBody or len(n.body.children) > 1) and (
        cls is not MiniBody or n.body.minis) and (
        cls is not RawBody or n.body.payload))


def _flip_last(payload):
    return payload[:-1] + bytes([payload[-1] ^ 1])


def _mutations():
    """(name, mutate(tree)) pairs, each leaving a tree that is not parse(raw)."""
    def raw_payload(t):
        node = _first(t, RawBody)
        node.body = RawBody(_flip_last(node.body.payload))

    def raw_payload_type(t):
        node = _first(t, RawBody)
        node.body = RawBody(bytearray(node.body.payload))

    def mini_payload(t):
        mini = _first(t, MiniBody).body.minis[0]
        mini.payload = _flip_last(mini.payload) if mini.payload else b"\0"

    def mini_id(t):
        mini = _first(t, MiniBody).body.minis[0]
        mini.mini_id ^= 1

    def mini_span(t):
        mini = _first(t, MiniBody).body.minis[0]
        mini.rel_span = RelSpan(mini.rel_span.offset + 1, mini.rel_span.length)

    def chunk_span(t):
        node = _first(t, RawBody)
        node.src_span = SrcSpan(node.src_span.offset, node.src_span.length + 1)

    def type_id(t):
        _first(t, RawBody).type_id ^= 0x40

    def size_word_bit31(t):
        _first(t, RawBody).raw_size_word ^= 0x80000000

    def children_order(t):
        children = _first(t, ChunkBody).body.children
        children[0], children[-1] = children[-1], children[0]

    def child_removed(t):
        _first(t, ChunkBody).body.children.pop()

    def decoded_as_raw(t):
        # Same bytes on re-encode, other structure: parse decodes this body.
        node = _first(t, ChunkBody)
        node.body = RawBody(ted_format.encode_chunk(node, ())[8:])

    def minis_as_raw(t):
        node = _first(t, MiniBody)
        node.body = RawBody(ted_format.encode_chunk(node, ())[8:])

    def decoded_as_recorded_raw(t):
        # As decoded_as_raw, with the degradation list made to match: only
        # the grammar's decode decision tells this tree from the parse.
        decoded_as_raw(t)
        t.degradations[:] = ted_format._collect_degradations(t.roots, ted_format.V1_GRAMMAR)

    def degradation_added(t):
        t.degradations.append(Degradation(((("c", 1),)), 0))

    def tail(t):
        t.tail = t.tail + b"x"

    def root_added(t):
        t.roots.append(t.roots[-1])

    return [(f.__name__, f) for f in (
        raw_payload, raw_payload_type, mini_payload, mini_id, mini_span, chunk_span,
        type_id, size_word_bit31, children_order, child_removed, decoded_as_raw,
        minis_as_raw, decoded_as_recorded_raw, degradation_added, tail, root_added)]


def _source(name):
    return {"fixture": _map, "families": families_image,
            "zones": lambda: zone_image(standard_zones())}.get(name, lambda: _real_map(name))()


SOURCES = ["fixture", "families", "zones", "corellia", "space_kuat"]


@pytest.mark.parametrize("source", SOURCES)
def test_a_parse_represents_its_bytes(source):
    raw = _source(source)
    tree = ted_format.parse(raw)
    assert tree_represents(tree, raw)
    assert tree_represents(tree, bytearray(raw))
    assert not tree_represents(tree, raw + b"\0" * 8)
    assert not tree_represents(tree, raw[:-1])
    assert not tree_represents(raw, raw)
    assert not tree_represents(None, raw)


@pytest.mark.parametrize("name,mutate", _mutations(), ids=[m[0] for m in _mutations()])
@pytest.mark.parametrize("source", ["fixture", "corellia"])
def test_any_change_to_the_tree_is_seen(source, name, mutate):
    raw = _source(source)
    tree = ted_format.parse(raw)
    mutate(tree)
    assert tree._source == raw  # what the old check compared
    assert not tree_represents(tree, raw)
    assert ted_format.parse_reusing(raw, tree) is not tree


def test_random_payload_changes_are_seen():
    raw = _real_map("muunilinst")
    rng = random.Random(1023)
    tree = ted_format.parse(raw)
    leaves = [n for n in _nodes(tree) if type(n.body) in (RawBody, MiniBody)]
    for _ in range(200):
        node = rng.choice(leaves)
        if type(node.body) is RawBody and node.body.payload:
            old = node.body.payload
            i = rng.randrange(len(old))
            node.body.payload = old[:i] + bytes([old[i] ^ (1 << rng.randrange(8))]) + old[i + 1:]
            assert not tree_represents(tree, raw)
            node.body.payload = old
        elif type(node.body) is MiniBody:
            mini = rng.choice(node.body.minis)
            old = mini.payload
            if not old:
                continue
            i = rng.randrange(len(old))
            mini.payload = old[:i] + bytes([old[i] ^ (1 << rng.randrange(8))]) + old[i + 1:]
            assert not tree_represents(tree, raw)
            mini.payload = old
        assert tree_represents(tree, raw)


# --- the gates ----------------------------------------------------------------

def _swapped(bad, good):
    """parse(bad), then modified in place until it is parse(good) except for
    its kept source (still bad): a review repro, generalised."""
    tree = ted_format.parse(bad)
    other = ted_format.parse(good)
    tree.roots[:] = other.roots
    tree.degradations[:] = other.degradations
    tree.tail = other.tail
    assert tree._source == bad
    return tree


def _shifted_cells(original, by):
    """parse(original) with the heightfield chunk's span moved ``by`` bytes."""
    tree = ted_format.parse(original)
    node = tree.find_all(CELLS)[0]
    node.src_span = SrcSpan(node.src_span.offset + by, node.src_span.length)
    return tree


def _patched_at(original, selected, values, mask, offset):
    data = bytearray(original)
    for index in selected:
        start = offset + 4 * index
        (word,) = struct.unpack("<I", data[start:start + 4])
        data[start:start + 4] = struct.pack(
            "<I", (word & ~mask & 0xFFFFFFFF) | (values[index] & 0xFFFFFFFF & mask))
    return bytes(data)


def _false_pass_cases():
    original = _map()
    heights, selected, values = _heights(original)
    resized = _map(5, 3, codes=[0x1] * 15)
    no_table = _map(layers=False)
    bad_code = _rewrite(original, lambda t: setattr(
        t.find_all(ted_passability.PASSABILITY_PATH)[0].body, "payload",
        struct.pack("<12I", *([0x3] * 12))))
    degraded = _rewrite(heights, lambda t: setattr(
        t.find_all(OBJECTS)[0], "body", RawBody(b"broken")))

    def review_tree():
        # parse the staged bytes, then replace only the parsed
        # tree's passability payload with valid codes.
        tree = ted_format.parse(bad_code)
        tree.find_all(ted_passability.PASSABILITY_PATH)[0].body = RawBody(
            ted_format.parse(original).find_all(
                ted_passability.PASSABILITY_PATH)[0].body.payload)
        return tree

    def original_with_degradation():
        tree = ted_format.parse(original)
        tree.degradations.append(Degradation(OBJECTS, tree.find_all(OBJECTS)[0].src_span.offset))
        return tree

    # The heightfield moved by one sample in the tree: the gate then expects
    # the patch one sample later, which is what this staged file holds.
    off = ted_format.parse(original).find_all(CELLS)[0].src_span.offset + 8
    late = _patched_at(original, selected, values, 0xFFFF, off + 4)

    def differential(o, s, **trees):
        ted_sculpt.differential_gate(o, s, selected, values, **trees)

    def multi(o, s, **trees):
        ted_sculpt.differential_gate_multi(
            o, s, (ted_sculpt.Patch(selected, values, 0xFFFF),), **trees)

    return [
        ("passability-registry-review", ted_passability.registry_gate, original, bad_code,
         {"staged_tree": review_tree}),
        ("passability-registry-swap", ted_passability.registry_gate, original, bad_code,
         {"staged_tree": lambda: _swapped(bad_code, original)}),
        ("codes-registry", ted_passability.codes_registry_gate, original, resized,
         {"staged_tree": lambda: _swapped(resized, heights)}),
        ("paint-registry", ted_paint.registry_gate, original, no_table,
         {"staged_tree": lambda: _swapped(no_table, _layers(original))}),
        ("sculpt-registry", ted_sculpt.registry_gate, original, resized,
         {"staged_tree": lambda: _swapped(resized, heights)}),
        ("kernel-staged", ted_sculpt.kernel_gate, original, degraded,
         {"staged_tree": lambda: _swapped(degraded, heights)}),
        ("kernel-original", ted_sculpt.kernel_gate, original, degraded,
         {"original_tree": original_with_degradation}),
        ("differential", differential, original, late,
         {"original_tree": lambda: _shifted_cells(original, 4)}),
        ("multi", multi, original, late,
         {"original_tree": lambda: _shifted_cells(original, 4)}),
    ]


FALSE_PASS = _false_pass_cases()


@pytest.mark.parametrize("label,gate,original,staged,trees", FALSE_PASS,
                         ids=[c[0] for c in FALSE_PASS])
def test_a_tree_that_says_otherwise_cannot_pass_refused_bytes(label, gate, original, staged, trees):
    verdict = _outcome(lambda: gate(original, staged))
    assert verdict != "passed"
    supplied = {key: make() for key, make in trees.items()}
    assert _outcome(lambda: gate(original, staged, **supplied)) == verdict
    # Both trees at once, with an honest parse beside the bad one.
    both = {"original_tree": ted_format.parse(original), "staged_tree": ted_format.parse(staged)}
    both.update({key: make() for key, make in trees.items()})
    if gate in (ted_passability.registry_gate, ted_passability.codes_registry_gate,
                ted_paint.registry_gate, ted_sculpt.registry_gate, ted_sculpt.kernel_gate):
        assert _outcome(lambda: gate(original, staged, **both)) == verdict


@pytest.mark.parametrize("label,gate,original,staged,trees", FALSE_PASS,
                         ids=[c[0] for c in FALSE_PASS])
def test_the_bad_trees_are_declined_not_read(label, gate, original, staged, trees):
    for key, make in trees.items():
        tree = make()
        data = original if key == "original_tree" else staged
        assert not tree_represents(tree, data)
        assert ted_format.parse_reusing(data, tree) == ted_format.parse(data)


# --- apply_edits(before_tree=...) ----------------------------------------------

@pytest.fixture
def enabled(monkeypatch):
    for flag in FLAGS:
        monkeypatch.setattr(ted_edit, flag, True)


def _payload_tree(raw, path, payload):
    tree = ted_format.parse(raw)
    node = tree.find_all(path)[0]
    assert len(node.body.payload) == len(payload)
    node.body = RawBody(payload)
    assert tree._source == raw
    return tree


def _family_cases():
    tracks = families_image()
    stray, _ = ted_edit.apply_edits(tracks, [ted_edit.SetTrackProperty(1, "opacity", 0.25)], "land")
    x, y, z = ted_tracks.parse_tracks(
        ted_format.parse(tracks).find_all(TRACKS)[0].body.payload).tracks[0].points[0]
    zones = zone_image(standard_zones())
    zone_stray, _ = ted_edit.apply_edits(zones, [ted_edit.SetHintValue(102, "Base", 3.0)], "land")
    return [
        ("track", tracks, [ted_edit.MovePoint(0, 0, (x + 20.0, y, z))],
         TRACKS, ted_format.parse(stray).find_all(TRACKS)[0].body.payload),
        ("zone", zones, [ted_edit.EraseZoneCells(101, ((8, 1),))],
         ZONES, ted_format.parse(zone_stray).find_all(ZONES)[0].body.payload),
    ]


@pytest.mark.parametrize("verify", ["full", "local"])
@pytest.mark.parametrize("case", [0, 1], ids=["track", "zone"])
def test_a_modified_before_tree_cannot_reach_the_edited_bytes(case, verify, enabled):
    _, raw, ops, path, stray = _family_cases()[case]
    plain, _, plain_tree = ted_edit.apply_edits(raw, ops, "land", return_tree=True, verify=verify)
    mutated = _payload_tree(raw, path, stray)
    if len(stray) != len(mutated.find_all(path)[0].body.payload):
        pytest.skip("stray change resized the family")
    after, _, after_tree = ted_edit.apply_edits(
        raw, ops, "land", before_tree=mutated, return_tree=True, verify=verify)
    assert after == plain
    assert tree_represents(after_tree, after)
    assert after_tree == plain_tree


@pytest.mark.parametrize("which", [0, -1], ids=["first-kept-mini", "last-kept-mini"])
@pytest.mark.parametrize("verify", ["full", "local"])
def test_a_modified_before_tree_cannot_reach_an_object_edit(verify, which):
    before = _land_three()
    ops = _moves(1)(before)
    plain, _, plain_tree = ted_edit.apply_edits(before, ops, kind="land", return_tree=True,
                                                verify=verify)
    tree = ted_format.parse(before)
    # A field the move does not write, in the moved record, changed in place.
    record, changed = next(
        (node, new) for node, new in zip(_nodes(tree), _nodes(ted_format.parse(plain)))
        if type(node.body) is MiniBody and node.body != new.body)
    kept = [m for m, new in zip(record.body.minis, changed.body.minis)
            if m.payload == new.payload and m.payload][which]
    kept.payload = _flip_last(kept.payload)
    assert not tree_represents(tree, before)
    after, _, after_tree = ted_edit.apply_edits(before, ops, kind="land", before_tree=tree,
                                                return_tree=True, verify=verify)
    assert after == plain
    assert tree_represents(after_tree, after)
    assert after_tree == plain_tree
