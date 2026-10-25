"""Sealed trees: read-only parses the kernel trusts without re-checking (2026-10-23).

A reused tree must be the parse of the bytes a gate or an edit is about
(test_ted_tree_reuse_validation). Checking an arbitrary tree costs about
40% of a parse, too much for every edit on a large map, so a tree can be
sealed instead: ``parse(data, sealed=True)``, and every tree apply_edits
returns from a sealed input. Every write to a sealed tree raises, so it
stays the parse of the bytes it kept, and ``can_reuse`` accepts it for
those bytes in O(1). Unsealed trees stay writable and are still checked in
full; planning memos are kept only for sealed trees.
"""
import copy
import gc
import pickle
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eaw_formats import (  # noqa: E402
    ted_edit, ted_format, ted_passability, ted_rotate, ted_sculpt, ted_paint)
from eaw_formats.ted_format import (  # noqa: E402
    ChunkBody, ChunkNode, CopyOnWrite, Degradation, MiniBody, MiniNode, RawBody,
    RelSpan, SealedTreeError, SrcSpan, is_sealed)
from test_ted_edit_parse_reuse import (  # noqa: E402
    _land_three, _moves, _ParseRecorder, _real_map, _structure)
from test_ted_gate_tree_reuse import _heights, _map, _outcome  # noqa: E402
from test_ted_rotate import map_bytes  # noqa: E402

OBJECTS = (("c", 1), ("c", 0x102))


def _nodes(tree):
    stack = list(reversed(tree.roots))
    while stack:
        node = stack.pop()
        yield node
        if isinstance(node.body, ChunkBody):
            stack.extend(reversed(node.body.children))


def _first(tree, kind):
    return next(n for n in _nodes(tree) if isinstance(n.body, kind) and (
        kind is not ChunkBody or len(n.body.children) > 1) and (
        kind is not MiniBody or len(n.body.minis) > 1))


@pytest.fixture
def sealed():
    return ted_format.parse(_land_three(), sealed=True)


# --- every write raises -------------------------------------------------------

def _writes(tree):
    chunk, minis, raw = _first(tree, ChunkBody), _first(tree, MiniBody), _first(tree, RawBody)
    mini = minis.body.minis[0]
    children = chunk.body.children
    other = ChunkNode(1, 0, RawBody(b""), SrcSpan(0, 8))
    writes = {
        "chunk.type_id": lambda: setattr(chunk, "type_id", 7),
        "chunk.raw_size_word": lambda: setattr(chunk, "raw_size_word", 0),
        "chunk.body": lambda: setattr(raw, "body", RawBody(b"x")),
        "chunk.src_span": lambda: setattr(raw, "src_span", SrcSpan(0, 0)),
        "chunk.new-attribute": lambda: setattr(raw, "note", 1),
        "chunk.del": lambda: delattr(raw, "body"),
        "mini.mini_id": lambda: setattr(mini, "mini_id", 9),
        "mini.payload": lambda: setattr(mini, "payload", b"x"),
        "mini.rel_span": lambda: setattr(mini, "rel_span", RelSpan(0, 2)),
        "mini.del": lambda: delattr(mini, "payload"),
        "raw.payload": lambda: setattr(raw.body, "payload", b"x"),
        "minibody.minis": lambda: setattr(minis.body, "minis", []),
        "chunkbody.children": lambda: setattr(chunk.body, "children", []),
        "tree.roots": lambda: setattr(tree, "roots", []),
        "tree.tail": lambda: setattr(tree, "tail", b"x"),
        "tree.degradations": lambda: setattr(tree, "degradations", []),
        "tree._source": lambda: setattr(tree, "_source", b"x"),
        "tree.deferred-true": lambda: setattr(tree, "deferred_verification", True),
        "tree.del-roots": lambda: delattr(tree, "roots"),
    }
    lists = {"children": children, "minis": minis.body.minis, "roots": tree.roots,
             "degradations": tree.degradations}
    for name, items in lists.items():
        item = items[0] if items else Degradation(OBJECTS, 0)
        writes.update({
            f"{name}.append": lambda items=items, item=item: items.append(item),
            f"{name}.insert": lambda items=items, item=item: items.insert(0, item),
            f"{name}.setitem": lambda items=items, item=item: items.__setitem__(0, item),
            f"{name}.setslice": lambda items=items: items.__setitem__(slice(0, 1), []),
            f"{name}.delitem": lambda items=items: items.__delitem__(0),
            f"{name}.delslice": lambda items=items: items.__delitem__(slice(0, None)),
            f"{name}.extend": lambda items=items, item=item: items.extend([item]),
            f"{name}.sort": lambda items=items: items.sort(key=id),
            f"{name}.reverse": lambda items=items: items.reverse(),
            f"{name}.remove": lambda items=items, item=item: items.remove(item),
            f"{name}.pop": lambda items=items: items.pop(),
            f"{name}.clear": lambda items=items: items.clear(),
            f"{name}.iadd": lambda items=items, item=item: items.__iadd__([item]),
            f"{name}.imul": lambda items=items: items.__imul__(2),
        })
    del other
    return writes


WRITES = sorted(_writes(ted_format.parse(_land_three(), sealed=True)))


@pytest.mark.parametrize("name", WRITES)
def test_every_write_to_a_sealed_tree_raises(name, sealed):
    raw = _land_three()
    shape = _structure(sealed)
    # Node and tree attributes refuse the write; the containers are tuples,
    # which have no mutators (AttributeError) or refuse item assignment.
    expected = (AttributeError, TypeError) if name.split(".")[0] in (
        "children", "minis", "roots", "degradations") else SealedTreeError
    with pytest.raises(expected):
        _writes(sealed)[name]()
    assert _structure(sealed) == shape
    assert sealed == ted_format.parse(raw)
    assert sealed.to_bytes(use_cache=False) == raw


def test_a_sealed_tree_keeps_caller_caches_and_clears_its_flag(sealed):
    sealed._tededit_environment = (3, 1)  # TED-Edit caches this on its trees
    assert sealed._tededit_environment == (3, 1)
    sealed.deferred_verification = False
    assert ted_format.can_reuse(sealed, _land_three())


@pytest.mark.parametrize("source", ["fixture", "corellia", "space_kuat"])
def test_a_sealed_parse_is_the_parse(source):
    raw = _land_three() if source == "fixture" else _real_map(source)
    plain, sealed = ted_format.parse(raw), ted_format.parse(raw, sealed=True)
    assert is_sealed(sealed) and not is_sealed(plain)
    assert sealed == plain and plain == sealed
    assert sealed.to_bytes(use_cache=False) == raw
    assert ted_format.tree_represents(sealed, raw)
    assert all(isinstance(n, ChunkNode) for n in _nodes(sealed))
    assert all(isinstance(m, MiniNode) for n in _nodes(sealed)
               if isinstance(n.body, MiniBody) for m in n.body.minis)
    for clone in (pickle.loads(pickle.dumps(sealed)), copy.copy(sealed)):
        assert is_sealed(clone) and clone == plain
        with pytest.raises(SealedTreeError):
            clone.roots[0].type_id = 5
    # A deep copy is made to be written: plain and writable, equal.
    clone = copy.deepcopy(sealed)
    assert not is_sealed(clone) and clone == plain and plain == clone
    assert all(type(n) is ChunkNode for n in _nodes(clone))
    clone.roots[0].type_id ^= 1
    assert sealed == plain


def test_plain_parses_stay_writable_for_in_place_users():
    raw = map_bytes(9, [i * 37 % 900 for i in range(81)], tilt=0.3, shadow_flag=0)
    tree = ted_format.parse(raw)
    assert ted_rotate.compute_terrain_shadows(tree) is tree
    ted_rotate.rotate_map(ted_format.parse(raw), 30)
    _first(tree, MiniBody).body.minis.append(MiniNode(1, b"", RelSpan(0, 2)))
    sealed = ted_format.parse(raw, sealed=True)
    shape = _structure(sealed)
    with pytest.raises(SealedTreeError):
        ted_rotate.compute_terrain_shadows(sealed)
    assert _structure(sealed) == shape
    baked = ted_rotate.compute_terrain_shadows(sealed, in_place=False)
    assert not is_sealed(baked) and _structure(sealed) == shape
    assert baked.to_bytes() == ted_rotate.compute_terrain_shadows(ted_format.parse(raw)).to_bytes()


def test_copy_on_write_over_a_sealed_tree_owns_writable_copies(sealed):
    raw = _land_three()
    shape = _structure(sealed)
    view = CopyOnWrite(sealed)
    view.own_all(OBJECTS + (("c", 1),))
    assert not is_sealed(view.tree)
    for node in view.tree.find_all(OBJECTS + (("c", 1),)):
        assert view.owns(node)
        node.body.children.append(node.body.children[0])
        node.src_span = SrcSpan(0, 0)
    view.tree.roots.append(view.tree.roots[0])
    assert _structure(sealed) == shape and sealed == ted_format.parse(raw)


# --- trust ------------------------------------------------------------------------

class _Spy:
    def __init__(self, monkeypatch):
        self.calls = 0
        real = ted_format.tree_represents

        def spy(tree, data):
            self.calls += 1
            return real(tree, data)

        monkeypatch.setattr(ted_format, "tree_represents", spy)


def _gates(original, staged):
    _, selected, values = _heights(original)
    return [
        ("differential", lambda **t: ted_sculpt.differential_gate(
            original, staged, selected, values, original_tree=t["original_tree"])),
        ("kernel", lambda **t: ted_sculpt.kernel_gate(original, staged, **t)),
        ("sculpt-registry", lambda **t: ted_sculpt.registry_gate(original, staged, **t)),
        ("paint-registry", lambda **t: ted_paint.registry_gate(original, staged, **t)),
        ("passability-registry", lambda **t: ted_passability.registry_gate(original, staged, **t)),
        ("codes-registry", lambda **t: ted_passability.codes_registry_gate(original, staged, **t)),
    ]


@pytest.mark.parametrize("index", range(6), ids=[g[0] for g in _gates(_map(), _map())])
def test_gates_trust_sealed_trees_without_checking_them(index, monkeypatch):
    original = _map()
    staged, _, _ = _heights(original)
    trees = {"original_tree": ted_format.parse(original, sealed=True),
             "staged_tree": ted_format.parse(staged, sealed=True)}
    _, gate = _gates(original, staged)[index]
    spy, parses = _Spy(monkeypatch), _ParseRecorder(monkeypatch)
    verdict = _outcome(lambda: gate(**trees))
    assert spy.calls == 0 and parses.calls == []
    # Unsealed trees of the same bytes are checked, once each, not parsed.
    plain = {key: ted_format.parse(original if key == "original_tree" else staged)
             for key in trees}
    parses.calls.clear()
    assert _outcome(lambda: gate(**plain)) == verdict
    assert spy.calls == (1 if index == 0 else 2) and parses.calls == []


def test_a_sealed_tree_of_other_bytes_is_checked_and_declined(monkeypatch):
    original = _map()
    staged, _, _ = _heights(original)
    other = ted_format.parse(staged, sealed=True)
    spy = _Spy(monkeypatch)
    reused = ted_format.parse_reusing(original, other)
    assert reused is not other and reused == ted_format.parse(original)
    assert spy.calls == 1


def test_apply_edits_trusts_a_sealed_before_tree(monkeypatch):
    before = _land_three()
    ops = _moves(2)(before)
    plain = ted_edit.apply_edits(before, ops, kind="land")
    tree = ted_format.parse(before, sealed=True)
    spy, parses = _Spy(monkeypatch), _ParseRecorder(monkeypatch)
    after, results, out = ted_edit.apply_edits(before, ops, kind="land", before_tree=tree,
                                               return_tree=True, verify="local")
    assert spy.calls == 0
    assert [data for data, _ in parses.calls] == []  # local: no parse at all
    assert (after, results) == plain
    assert is_sealed(out) and out.deferred_verification
    # The result is trusted as it is by the next edit, and sealed through.
    again = _moves(3)(after)
    parses.calls.clear()  # the roster above parsed after; the edit must not
    after2, _, out2 = ted_edit.apply_edits(after, again, kind="land", before_tree=out,
                                           return_tree=True, verify="local")
    assert spy.calls == 0
    assert [data for data, _ in parses.calls if data == after] == []
    assert is_sealed(out2) and out2 == ted_format.parse(after2)
    assert out == ted_format.parse(after) and tree == ted_format.parse(before)


def test_full_path_and_internal_parses_are_sealed():
    before = _land_three()
    ops = _moves(2)(before)
    after, _, out = ted_edit.apply_edits(before, ops, kind="land", return_tree=True)
    assert is_sealed(out) and not out.deferred_verification
    after, _, local = ted_edit.apply_edits(before, ops, kind="land", return_tree=True,
                                           verify="local")
    assert is_sealed(local) and local.deferred_verification
    fresh = ted_edit.verify_full(after, local)
    assert is_sealed(fresh) and not local.deferred_verification


def test_an_unsealed_before_tree_is_checked_and_left_writable(monkeypatch):
    before = _land_three()
    ops = _moves(2)(before)
    tree = ted_format.parse(before)
    spy = _Spy(monkeypatch)
    _, _, out = ted_edit.apply_edits(before, ops, kind="land", before_tree=tree,
                                     return_tree=True, verify="local")
    assert spy.calls == 1
    assert not is_sealed(out) and not is_sealed(tree)
    _first(tree, ChunkBody).body.children.reverse()  # still the caller's to write
    _first(tree, ChunkBody).body.children.reverse()


# --- memos ------------------------------------------------------------------------

def _count_walks(monkeypatch, call):
    walks = []
    real = ted_edit.MapView._walk_chunks

    def counting(self, path):
        walks.append(path)
        return real(self, path)

    monkeypatch.setattr(ted_edit.MapView, "_walk_chunks", counting)
    try:
        call()
    finally:
        monkeypatch.setattr(ted_edit.MapView, "_walk_chunks", real)
    return len(walks)


def test_memos_are_never_kept_for_unsealed_trees(monkeypatch):
    before = _land_three()
    ops = _moves(3)(before)
    tree = ted_format.parse(before)
    first = _count_walks(monkeypatch, lambda: ted_edit.plan_ops(before, ops, "land", ted=tree))
    again = _count_walks(monkeypatch, lambda: ted_edit.plan_ops(before, ops, "land", ted=tree))
    assert first > 0 and again == first
    assert id(tree) not in ted_edit._TREE_MEMOS
    _, _, out = ted_edit.apply_edits(before, ops, kind="land", before_tree=tree,
                                     return_tree=True, verify="local")
    assert id(tree) not in ted_edit._TREE_MEMOS and id(out) not in ted_edit._TREE_MEMOS
    # A tree changed after planning is planned on what it is now.
    sealed = ted_format.parse(before, sealed=True)
    _count_walks(monkeypatch, lambda: ted_edit.plan_ops(before, ops, "land", ted=sealed))
    assert id(sealed) in ted_edit._TREE_MEMOS
    assert _count_walks(monkeypatch,
                        lambda: ted_edit.plan_ops(before, ops, "land", ted=sealed)) == 0


def test_sealed_parse_leaves_no_garbage():
    raw = _land_three()
    ted_format.parse(raw, sealed=True)
    gc.collect()
    enabled = gc.isenabled()
    gc.disable()
    try:
        tree = ted_format.parse(raw, sealed=True)
        del tree
        unreachable = gc.collect()
    finally:
        if enabled:
            gc.enable()
    assert unreachable == 0
