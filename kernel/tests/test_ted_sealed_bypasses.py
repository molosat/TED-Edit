"""No ordinary Python operation changes a sealed tree (2026-10-24).

a review re-review of the sealed trees (3ae6525) changed one through
ordinary calls: the sealed lists were list subclasses, so their inherited
``__init__`` and ``list.append(sealed, x)`` rewrote them; the sealed
TedFile kept its fields in its ``__dict__``, and its ``__class__`` could
be set back to TedFile; a frozen-dataclass SrcSpan could be re-initialised
or written through its ``__dict__``. A gate then trusted the changed tree
for its kept bytes (a staged file with forbidden passability codes passed)
and apply_edits wrote a caller's stray change into the edited bytes.

Now a sealed tree holds tuples, its TedFile and nodes keep their fields
in slots and refuse every attribute write, ``__class__`` included, and
spans and degradations are named tuples. What stays possible is an
explicit object-level call (``object.__setattr__``, a slot descriptor's
``__set__``, a base class's inherited ``object.__setattr__``), which
Python cannot refuse; the scan below keeps the kernel from making one
outside the sealing code itself. It bans the names rather than matching
call shapes (``builtins.getattr(ChunkNode, "__setattr__")`` and
``getattr(builtins.list, "append")`` escaped 3e9acf3's shapes): any
reference to a writer name or ``__class__``, as an attribute, a name or a
string constant, is a finding, as is a list mutator reached through
``list``. A name built at run time (``"__set" + "attr__"``) is the known
limit; sealing, not the scan, is what refuses ordinary writes.

tree_represents, which decides reuse of an unsealed tree, now also
requires the exact types parse builds for every field it reads (a review:
a ``(b"",)`` payload passed ``bytes.startswith``; a SimpleNamespace span
was read as one).
"""
import ast
import copy
from collections import Counter
import pickle
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eaw_formats import ted_edit, ted_format  # noqa: E402
from eaw_formats.ted_format import (  # noqa: E402
    ChunkBody, ChunkNode, Degradation, MiniBody, MiniNode, RawBody, RelSpan, SrcSpan,
    TedFile, is_sealed, tree_represents)
from test_ted_edit_families import FLAGS  # noqa: E402
from test_ted_edit_parse_reuse import _land_three, _moves, _structure  # noqa: E402
from test_ted_gate_tree_reuse import _outcome  # noqa: E402
from test_ted_sealed_trees import _first, _nodes  # noqa: E402
from test_ted_tree_reuse_validation import FALSE_PASS, _family_cases  # noqa: E402

OBJECTS = (("c", 1), ("c", 0x102))
TOOLS = Path(__file__).resolve().parents[1]


def _degraded():
    """A map whose parse records a degradation (the kernel-gate case)."""
    return next(case for case in FALSE_PASS if case[0] == "kernel-staged")[3]


SOURCES = {"objects": _land_three, "degraded": _degraded}


def _snapshot(tree):
    """Identity, value and type of everything a reader of the tree sees."""
    return (_structure(tree), type(tree), getattr(tree, "_seal_generation", None),
            [(type(n), type(n.body), type(n.src_span), n.src_span) for n in _nodes(tree)],
            [(type(m), type(m.rel_span)) for n in _nodes(tree)
             if isinstance(n.body, MiniBody) for m in n.body.minis],
            [type(d) for d in tree.degradations])


# --- ordinary operations -------------------------------------------------------

def _slice(items, new):
    items[:] = new


def _augment(owner, attr, new):
    value = getattr(owner, attr)  # owner.attr += new
    value += tuple(new) if isinstance(value, tuple) else new
    setattr(owner, attr, value)


def _multiply(owner, attr):
    value = getattr(owner, attr)  # owner.attr *= 2
    value *= 2
    setattr(owner, attr, value)


def _bypasses(tree):
    """name -> call, every ordinary way to change a tree in place that
    a review used or that the same kinds of call reach."""
    chunk, minis, raw = _first(tree, ChunkBody), _first(tree, MiniBody), _first(tree, RawBody)
    mini, span = minis.body.minis[0], raw.src_span
    donor = ChunkNode(1, 0, RawBody(b""), SrcSpan(0, 8))
    ops = {}
    containers = {
        "roots": (tree, "roots", [donor]),
        "children": (chunk.body, "children", [donor]),
        "minis": (minis.body, "minis", [MiniNode(1, b"", RelSpan(0, 2))]),
        "degradations": (tree, "degradations", [Degradation(OBJECTS, 0)]),
    }
    for name, (owner, attr, new) in containers.items():
        items = getattr(owner, attr)
        ops.update({
            f"{name}.__init__": lambda items=items, new=new: items.__init__(new),
            f"{name}.slice-assign": lambda items=items, new=new: _slice(items, new),
            f"{name}.augmented-add": lambda o=owner, a=attr, new=new: _augment(o, a, new),
            f"{name}.augmented-mul": lambda o=owner, a=attr: _multiply(o, a),
        })
        for method, args in (("__init__", (new,)), ("append", (new[0],)), ("extend", (new,)),
                             ("insert", (0, new[0])), ("__setitem__", (slice(None), new)),
                             ("__delitem__", (slice(None),)), ("__iadd__", (new,)),
                             ("__imul__", (2,)), ("sort", ()), ("reverse", ()), ("clear", ())):
            ops[f"{name}.list.{method}"] = (
                lambda items=items, method=method, args=args:
                getattr(list, method)(items, *args))
    ops.update({
        # the TedFile
        "tree.__class__": lambda: setattr(tree, "__class__", TedFile),
        "tree.__dict__-assign": lambda: setattr(tree, "__dict__", {"roots": [donor]}),
        "tree.__dict__-del": lambda: delattr(tree, "__dict__"),
        "tree.TedFile.__init__": lambda: TedFile.__init__(tree, [donor], b"", []),
        "tree.deferred-true": lambda: setattr(tree, "deferred_verification", True),
        "tree._seal_generation": lambda: setattr(tree, "_seal_generation", 1),
        # nodes, bodies, minis
        "chunk.__class__": lambda: setattr(raw, "__class__", ChunkNode),
        "chunk.__init__": lambda: ChunkNode.__init__(raw, 1, 0, RawBody(b""), SrcSpan(0, 8)),
        "chunk.__dict__": lambda: vars(raw).update(type_id=1),
        "chunkbody.__class__": lambda: setattr(chunk.body, "__class__", ChunkBody),
        "chunkbody.__init__": lambda: ChunkBody.__init__(chunk.body, [donor]),
        "minibody.__class__": lambda: setattr(minis.body, "__class__", MiniBody),
        "minibody.__init__": lambda: MiniBody.__init__(minis.body, []),
        "mini.__class__": lambda: setattr(mini, "__class__", MiniNode),
        "mini.__init__": lambda: MiniNode.__init__(mini, 1, b"", SrcSpan(0, 2)),
        "mini.__dict__": lambda: vars(mini).update(mini_id=1),
        "raw.__class__": lambda: setattr(raw.body, "__class__", RawBody),
        "raw.__init__": lambda: RawBody.__init__(raw.body, b"x"),
        # spans
        "span.offset": lambda: setattr(span, "offset", 0),
        "span.__class__": lambda: setattr(span, "__class__", tuple),
        "span.__init__": lambda: span.__init__(0, 0),
        "span.SrcSpan.__init__": lambda: SrcSpan.__init__(span, 0, 0),
        "span.__dict__": lambda: vars(span).update(offset=0),
    })
    for key in ("roots", "tail", "degradations", "_source", "_seal_generation"):
        ops[f"tree.__dict__[{key}]"] = (
            lambda key=key: tree.__dict__.__setitem__(key, [donor] if key != "tail" else b"x"))
    ops["tree.vars-update"] = lambda: vars(tree).update(roots=[donor], tail=b"x")
    if tree.degradations:
        degradation = tree.degradations[0]
        ops.update({
            "degradation.offset": lambda: setattr(degradation, "offset", 0),
            "degradation.__init__": lambda: Degradation.__init__(degradation, OBJECTS, 0),
            "degradation.__dict__": lambda: vars(degradation).update(offset=0),
        })
    return ops


# Calls that run and change nothing: a tuple's __init__ is object.__init__,
# and a TedFile's __dict__ holds caller caches no field reads (its fields
# are slots). Every other ordinary operation raises.
NO_EFFECT = {"roots.__init__", "children.__init__", "minis.__init__", "degradations.__init__",
             "span.__init__", "span.SrcSpan.__init__", "degradation.__init__",
             "tree.vars-update"} | {
    f"tree.__dict__[{key}]" for key in ("roots", "tail", "degradations", "_source",
                                        "_seal_generation")}
CASES = sorted({(source, name) for source, make in SOURCES.items()
                for name in _bypasses(ted_format.parse(make(), sealed=True))})


@pytest.mark.parametrize("source,name", CASES, ids=[f"{s}-{n}" for s, n in CASES])
def test_no_ordinary_operation_changes_a_sealed_tree(source, name):
    raw = SOURCES[source]()
    tree = ted_format.parse(raw, sealed=True)
    before = _snapshot(tree)
    call = _bypasses(tree)[name]
    if name in NO_EFFECT:
        call()
    else:
        with pytest.raises((AttributeError, TypeError)):  # SealedTreeError is a TypeError
            call()
    assert _snapshot(tree) == before
    assert is_sealed(tree) and tree == ted_format.parse(raw)
    assert tree.to_bytes() == raw and tree_represents(tree, raw)
    assert ted_format.can_reuse(tree, raw)


def test_the_only_remaining_writes_are_explicit_object_level_calls():
    # Documented, not defended: Python cannot refuse these. The scan below
    # keeps the kernel from making them outside the sealing code.
    tree = ted_format.parse(_land_three(), sealed=True)
    node = tree.roots[0]
    object.__setattr__(node, "type_id", node.type_id ^ 1)
    assert not tree_represents(tree, _land_three())
    tree = ted_format.parse(_land_three(), sealed=True)
    TedFile.roots.__set__(tree, ())
    assert tree.roots == ()


def test_sealed_containers_compare_as_the_lists_they_stand_for():
    raw = SOURCES["degraded"]()
    sealed, plain = ted_format.parse(raw, sealed=True), ted_format.parse(raw)
    assert sealed.degradations == plain.degradations and plain.degradations == sealed.degradations
    assert sealed.roots == plain.roots and not (sealed.roots != plain.roots)
    chunk = _first(sealed, ChunkBody)
    assert chunk.body.children == list(chunk.body.children)
    assert ted_format.parse(_land_three(), sealed=True).degradations == []
    assert isinstance(sealed.roots, tuple) and sealed.roots != plain.roots[:-1]


def test_a_deep_copy_of_a_sealed_record_is_the_callers_to_write():
    # TED-Edit privatises an object record with copy.deepcopy, then writes it.
    raw = _land_three()
    tree = ted_format.parse(raw, sealed=True)
    record = tree.find_all(OBJECTS + (("c", 1),))[0]
    private = copy.deepcopy(record)
    assert private == record and type(private) is ChunkNode
    assert all(type(n) is ChunkNode and type(n.body) in (ChunkBody, MiniBody, RawBody)
               for n in _nodes(TedFile([private], b"", [])))
    children = private.body.children
    assert type(children) is list
    children.insert(0, children[-1])
    private.src_span = SrcSpan(0, 0)
    assert tree == ted_format.parse(raw) and tree_represents(tree, raw)
    assert copy.copy(record) == record and type(copy.copy(record)) is type(record)


# --- the false-pass regressions, built from sealed trees ------------------------

def _force(sealed, target):
    """Try every ordinary way to make ``sealed`` say what ``target`` says
    (the trees of the false-pass regressions); each must fail."""
    attempts = [
        lambda: sealed.roots.__init__(target.roots),
        lambda: list.__init__(sealed.roots, target.roots),
        lambda: _slice(sealed.roots, target.roots),
        lambda: list.__init__(sealed.degradations, target.degradations),
        lambda: _slice(sealed.degradations, target.degradations),
        lambda: setattr(sealed, "roots", target.roots),
        lambda: setattr(sealed, "degradations", target.degradations),
        lambda: setattr(sealed, "tail", target.tail),
        lambda: sealed.__dict__.update(roots=target.roots, tail=target.tail,
                                       degradations=target.degradations),
        lambda: setattr(sealed, "__dict__", {"roots": target.roots}),
        lambda: TedFile.__init__(sealed, target.roots, target.tail, target.degradations),
        lambda: setattr(sealed, "__class__", TedFile),
    ]
    for node, other in zip(_nodes(sealed), _nodes(target)):
        if (node.src_span, node.type_id, node.raw_size_word) != (
                other.src_span, other.type_id, other.raw_size_word) or node.body != other.body:
            attempts += [
                lambda n=node, o=other: setattr(n, "body", o.body),
                lambda n=node, o=other: setattr(n, "src_span", o.src_span),
                lambda n=node, o=other: ChunkNode.__init__(
                    n, o.type_id, o.raw_size_word, o.body, o.src_span),
                lambda n=node: setattr(n, "__class__", ChunkNode),
                lambda n=node, o=other: n.src_span.__init__(*o.src_span),
            ]
            if isinstance(node.body, RawBody) and isinstance(other.body, RawBody):
                attempts.append(lambda n=node, o=other: RawBody.__init__(n.body, o.body.payload))
            if isinstance(node.body, ChunkBody) and isinstance(other.body, ChunkBody):
                attempts.append(lambda n=node, o=other: n.body.children.__init__(o.body.children))
            if isinstance(node.body, MiniBody) and isinstance(other.body, MiniBody):
                attempts.append(lambda n=node, o=other: n.body.minis.__init__(o.body.minis))
    for attempt in attempts:
        try:
            attempt()
        except (AttributeError, TypeError):
            pass
    return sealed


@pytest.mark.parametrize("label,gate,original,staged,trees", FALSE_PASS,
                         ids=[c[0] for c in FALSE_PASS])
def test_a_sealed_tree_cannot_be_made_to_pass_refused_bytes(label, gate, original, staged, trees):
    verdict = _outcome(lambda: gate(original, staged))
    assert verdict != "passed"
    supplied = {}
    for key, make in trees.items():
        data = original if key == "original_tree" else staged
        sealed = _force(ted_format.parse(data, sealed=True), make())
        assert is_sealed(sealed) and sealed == ted_format.parse(data)
        supplied[key] = sealed
    assert _outcome(lambda: gate(original, staged, **supplied)) == verdict


@pytest.fixture
def enabled(monkeypatch):
    for flag in FLAGS:
        monkeypatch.setattr(ted_edit, flag, True)


@pytest.mark.parametrize("verify", ["full", "local"])
@pytest.mark.parametrize("case", [0, 1], ids=["track", "zone"])
def test_a_sealed_before_tree_cannot_carry_a_stray_edit(case, verify, enabled):
    _, raw, ops, path, stray = _family_cases()[case]
    plain, _, plain_tree = ted_edit.apply_edits(raw, ops, "land", return_tree=True, verify=verify)
    mutated = ted_format.parse(raw)
    node = mutated.find_all(path)[0]
    if len(stray) != len(node.body.payload):
        pytest.skip("stray change resized the family")
    node.body = RawBody(stray)
    sealed = _force(ted_format.parse(raw, sealed=True), mutated)
    assert sealed == ted_format.parse(raw)
    after, _, after_tree = ted_edit.apply_edits(
        raw, ops, "land", before_tree=sealed, return_tree=True, verify=verify)
    assert after == plain and after_tree == plain_tree


# --- memos never outlive a seal ---------------------------------------------------

def test_a_resealed_tree_never_keeps_the_memos_of_its_old_seal():
    before = _land_three()
    ops = _moves(3)(before)
    tree = ted_format.parse(before, sealed=True)
    ted_edit.plan_ops(before, ops, "land", ted=tree)
    old = ted_edit._tree_memos(tree)
    assert ted_edit._tree_memos(tree) is old
    # Unsealed by the explicit object-level call (the only way left),
    # changed, and sealed again by the kernel: a new seal, so new memos.
    object.__setattr__(tree, "__class__", TedFile)
    tree.roots = list(tree.roots)[:1]
    ted_format._seal_view(tree)
    assert is_sealed(tree)
    assert ted_edit._tree_memos(tree) is not old
    memos = ted_edit._tree_memos(tree)
    assert ted_edit._tree_memos(tree) is memos  # the new seal keeps its own


def test_every_seal_is_a_new_generation():
    raw = _land_three()
    first, second = ted_format.parse(raw, sealed=True), ted_format.parse(raw, sealed=True)
    assert first._seal_generation != second._seal_generation
    assert ted_format.parse(raw)._seal_generation == 0
    clone = pickle.loads(pickle.dumps(first))
    assert is_sealed(clone) and clone._seal_generation not in (
        0, first._seal_generation, second._seal_generation)


# --- tree_represents reads only the types parse builds -------------------------------

def _wrong_types():
    """(name, source, mutate(tree)) for every field tree_represents reads:
    each leaves a value equal, or prefix-equal, to the parse's but of
    another type."""
    def mini(t):
        return _first(t, MiniBody).body.minis[0]

    def raw(t):
        return _first(t, RawBody)

    def chunk(t):
        return _first(t, ChunkBody)

    def span_ns(s):
        return SimpleNamespace(offset=s.offset, length=s.length)

    def floats(s, which):
        return SrcSpan(float(s.offset), s.length) if which == "offset" else SrcSpan(
            s.offset, float(s.length))

    def rel_floats(s, which):
        return RelSpan(float(s.offset), s.length) if which == "offset" else RelSpan(
            s.offset, float(s.length))

    def set_mini(t, **fields):
        m = mini(t)
        values = {"mini_id": m.mini_id, "payload": m.payload, "rel_span": m.rel_span}
        values.update(fields)
        _first(t, MiniBody).body.minis[0] = MiniNode(**values)

    cases = [
        # a review two
        ("mini.payload-tuple-prefix", "objects",
         lambda t: set_mini(t, payload=(b"",) * len(mini(t).payload))),
        ("mini.rel_span-namespace", "objects",
         lambda t: set_mini(t, rel_span=span_ns(mini(t).rel_span))),
        # the rest of the minis
        ("mini.payload-bytearray", "objects",
         lambda t: set_mini(t, payload=bytearray(mini(t).payload))),
        ("mini.payload-memoryview", "objects",
         lambda t: set_mini(t, payload=memoryview(mini(t).payload))),
        ("mini.mini_id-float", "objects", lambda t: set_mini(t, mini_id=float(mini(t).mini_id))),
        ("mini.rel_span-tuple", "objects",
         lambda t: set_mini(t, rel_span=tuple(mini(t).rel_span))),
        # RT7: a SrcSpan of the same numbers, a relative offset in the absolute type
        ("mini.rel_span-srcspan", "objects",
         lambda t: set_mini(t, rel_span=SrcSpan(*mini(t).rel_span[:2]))),
        ("mini.rel_span.offset-float", "objects",
         lambda t: set_mini(t, rel_span=rel_floats(mini(t).rel_span, "offset"))),
        ("mini.rel_span.length-float", "objects",
         lambda t: set_mini(t, rel_span=rel_floats(mini(t).rel_span, "length"))),
        ("mini.rel_span.relative_to-other", "objects",
         lambda t: set_mini(t, rel_span=mini(t).rel_span._replace(relative_to="file"))),
        ("mini.node-namespace", "objects", lambda t: _first(t, MiniBody).body.minis.__setitem__(
            0, SimpleNamespace(mini_id=mini(t).mini_id, payload=mini(t).payload,
                               rel_span=mini(t).rel_span))),
        ("minis-container", "objects", lambda t: setattr(
            _first(t, MiniBody).body, "minis", _ListLike(_first(t, MiniBody).body.minis))),
        # chunks
        ("chunk.type_id-float", "objects",
         lambda t: setattr(raw(t), "type_id", float(raw(t).type_id))),
        ("chunk.type_id-bool", "objects", lambda t: _bool_type_id(t)),
        ("chunk.raw_size_word-float", "objects",
         lambda t: setattr(raw(t), "raw_size_word", float(raw(t).raw_size_word))),
        ("chunk.src_span-namespace", "objects",
         lambda t: setattr(raw(t), "src_span", span_ns(raw(t).src_span))),
        ("chunk.src_span-relspan", "objects",
         lambda t: setattr(raw(t), "src_span", RelSpan(*raw(t).src_span))),
        ("chunk.src_span-tuple", "objects",
         lambda t: setattr(raw(t), "src_span", tuple(raw(t).src_span))),
        ("chunk.src_span.offset-float", "objects",
         lambda t: setattr(raw(t), "src_span", floats(raw(t).src_span, "offset"))),
        ("chunk.src_span.length-float", "objects",
         lambda t: setattr(raw(t), "src_span", floats(raw(t).src_span, "length"))),
        ("chunk.node-namespace", "objects", lambda t: _replace_child(t, lambda n: SimpleNamespace(
            type_id=n.type_id, raw_size_word=n.raw_size_word, body=n.body, src_span=n.src_span))),
        ("chunk.body-namespace", "objects", lambda t: setattr(
            chunk(t), "body", SimpleNamespace(children=chunk(t).body.children))),
        ("children-container", "objects", lambda t: setattr(
            chunk(t).body, "children", _ListLike(chunk(t).body.children))),
        ("raw.payload-bytearray", "objects",
         lambda t: setattr(raw(t), "body", RawBody(bytearray(raw(t).body.payload)))),
        ("raw.payload-tuple-prefix", "objects",
         lambda t: setattr(raw(t), "body", RawBody((b"",) * len(raw(t).body.payload)))),
        # the tree
        ("roots-container", "objects", lambda t: setattr(t, "roots", _ListLike(t.roots))),
        ("tail-bytearray", "objects", lambda t: setattr(t, "tail", bytearray(t.tail))),
        ("degradations-container", "degraded",
         lambda t: setattr(t, "degradations", _ListLike(t.degradations))),
        ("degradation-tuple", "degraded",
         lambda t: t.degradations.__setitem__(0, tuple(t.degradations[0]))),
        ("degradation.offset-float", "degraded", lambda t: t.degradations.__setitem__(
            0, Degradation(t.degradations[0].path, float(t.degradations[0].offset)))),
        ("degradation.path-list", "degraded", lambda t: t.degradations.__setitem__(
            0, Degradation(list(t.degradations[0].path), t.degradations[0].offset))),
        ("degradation.path-element-list", "degraded", lambda t: t.degradations.__setitem__(
            0, Degradation(tuple(list(e) for e in t.degradations[0].path),
                           t.degradations[0].offset))),
    ]
    return cases


class _ListLike(list):
    """A list subclass: equal to the parse's list, not the type parse builds."""


def _bool_type_id(tree):
    node = next((n for n in _nodes(tree) if n.type_id in (0, 1)), None)
    if node is None:
        pytest.skip("no chunk with type id 0 or 1")
    node.type_id = bool(node.type_id)


def _replace_child(tree, make):
    body = _first(tree, ChunkBody).body
    body.children[0] = make(body.children[0])


WRONG_TYPES = _wrong_types()


@pytest.mark.parametrize("name,source,mutate", WRONG_TYPES, ids=[c[0] for c in WRONG_TYPES])
def test_tree_represents_rejects_a_field_of_another_type(name, source, mutate):
    raw = SOURCES[source]()
    tree = ted_format.parse(raw)
    assert tree_represents(tree, raw)
    mutate(tree)
    assert not tree_represents(tree, raw)
    reused = ted_format.parse_reusing(raw, tree)
    assert reused is not tree and reused == ted_format.parse(raw)


def test_the_wrong_type_sweep_covers_every_field_tree_represents_reads():
    names = {case[0] for case in WRONG_TYPES}
    fields = {"mini.payload", "mini.mini_id", "mini.rel_span", "mini.rel_span.offset",
              "mini.rel_span.length", "mini.rel_span.relative_to", "mini.node", "minis",
              "chunk.type_id",
              "chunk.raw_size_word", "chunk.src_span", "chunk.src_span.offset",
              "chunk.src_span.length", "chunk.node", "chunk.body", "children", "raw.payload",
              "roots", "tail", "degradations", "degradation", "degradation.offset",
              "degradation.path"}
    assert {field for field in fields if not any(
        name.rsplit("-", 1)[0] == field for name in names)} == set()


# --- the kernel makes no object-level write -----------------------------------------

_LIST_MUTATORS = frozenset((
    "__init__", "__setitem__", "__delitem__", "__iadd__", "__imul__", "append", "extend",
    "insert", "pop", "remove", "clear", "sort", "reverse"))
# The names that reach round an instance's own __setattr__: the base-class
# or object writers, a descriptor's own setter, and the class itself.
_BANNED = frozenset(("__setattr__", "__delattr__", "__set__", "__delete__", "__class__"))
# As a string, also the instance dictionary (setattr(x, "__dict__", ...),
# vars(x)["__dict__"]); ``Class.__dict__[...]`` reads stay ordinary.
_BANNED_STRINGS = _BANNED | {"__dict__"}
_LIST_NAMES = frozenset(("list", "List"))


def _final_name(node):
    """``list`` for ``list``, ``builtins.list`` or ``typing.List``: the last
    name of a dotted reference, or None."""
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return None


def _scan(path, tree):
    """Every object-level write path in a module, by name rather than by
    call shape: (file, enclosing function, kind, source text of the
    statement), one entry per occurrence. Kinds:

    - ``attr:<name>`` / ``name:<name>``: any attribute or name reference to
      ``__setattr__``, ``__delattr__``, ``__set__``, ``__delete__`` or
      ``__class__``, read or written, whatever its receiver or what it is
      passed to (``object.``, ``ted_format.ChunkNode.``, ``type(x).``,
      ``super().``, an alias);
    - ``string:<name>``: one of those names, or ``__dict__``, as a string
      constant anywhere (``getattr``, ``builtins.getattr``,
      ``operator.attrgetter``, ``operator.methodcaller``, ``vars(...)[...]``,
      the literal part of an f-string), or a list mutator's name as a string
      inside a ``getattr`` whose first argument mentions ``list``;
    - ``list.<method>``: a list mutator reached as an attribute of
      ``list``, ``builtins.list``, ``typing.List`` or a name assigned or
      imported from one of them in the module.

    Known limit: a name built at run time (``"__set" + "attr__"``, an
    f-string's formatted part, ``"".join(...)``) is not seen; the scan is
    defence in depth on top of sealing, which no ordinary operation passes.
    """
    found = []
    list_names = set(_LIST_NAMES)
    for node in ast.walk(tree):  # ``L = builtins.list``, ``from typing import List as L``
        if (isinstance(node, ast.Assign) and _final_name(node.value) in _LIST_NAMES
                and isinstance(node.value, (ast.Name, ast.Attribute))):
            list_names.update(t.id for t in node.targets if isinstance(t, ast.Name))
        if isinstance(node, ast.ImportFrom):
            list_names.update(a.asname for a in node.names if a.name in _LIST_NAMES and a.asname)

    def visit(node, scope, statement):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            scope = scope + (node.name,)
        if isinstance(node, ast.stmt):
            statement = node
        where = ".".join(scope)

        def report(kind):
            found.append((path, where, kind, ast.unparse(statement)))

        if isinstance(node, ast.Attribute):
            if node.attr in _BANNED:
                report(f"attr:{node.attr}")
            if node.attr in _LIST_MUTATORS and _final_name(node.value) in list_names:
                report(f"list.{node.attr}")
        elif isinstance(node, ast.Name) and node.id in _BANNED:
            report(f"name:{node.id}")
        elif isinstance(node, ast.Constant) and node.value in _BANNED_STRINGS:
            report(f"string:{node.value}")
        elif (isinstance(node, ast.Call) and _final_name(node.func) == "getattr"
                and node.args and "list" in ast.unparse(node.args[0]).lower()):
            for arg in node.args[1:]:
                if isinstance(arg, ast.Constant) and arg.value in _LIST_MUTATORS:
                    report(f"string:{arg.value}")
        for child in ast.iter_child_nodes(node):
            visit(child, scope, statement)

    visit(tree, (), tree)
    return found


_SEALING = "eaw_formats/ted_format.py"
# Exactly the references the kernel makes to the banned names, by file,
# enclosing function, kind and statement, with their counts: the sealing
# code itself (its class flips, its own refusing __setattr__, the names of
# the fields it refuses, TedFile's __dict__ slot), and modules that set fields of their own frozen
# or cached objects, never tree nodes (alamo_anim's skeleton index and
# read-only bone map, ted_hint_zones' lazily decoded zone chunk,
# ted_sites' digest caches on frozen sites). Any other reference, or one
# more of these, fails the scan.
ALLOWED = Counter({
    ('eaw_formats/alamo_anim.py', 'Animation.__post_init__', 'attr:__setattr__',
     "object.__setattr__(self, 'bones', MappingProxyType(dict(self.bones)))"): 1,
    ('eaw_formats/alamo_anim.py', 'Skeleton.__post_init__', 'attr:__setattr__',
     "object.__setattr__(self, '_names', MappingProxyType(names))"): 1,
    (_SEALING, '', 'string:__class__',
     ("_SEALED_FIELDS = frozenset(('roots', 'tail', 'degradations', '_source', "
      "'_seal_generation', '__class__', '__dict__'))")): 1,
    (_SEALING, '', 'string:__dict__',
     ("_SEALED_FIELDS = frozenset(('roots', 'tail', 'degradations', '_source', "
      "'_seal_generation', '__class__', '__dict__'))")): 1,
    (_SEALING, 'TedFile', 'string:__dict__',
     "__slots__ = ('__dict__',)"): 1,
    (_SEALING, '_SealedTedFile.__delattr__', 'attr:__delattr__',
     'object.__delattr__(self, name)'): 1,
    (_SEALING, '_SealedTedFile.__setattr__', 'attr:__setattr__',
     'object.__setattr__(self, name, value)'): 1,
    (_SEALING, '_build_sealed', 'attr:__class__',
     'body.__class__ = _SealedChunkBody'): 1,
    (_SEALING, '_build_sealed', 'attr:__class__',
     'body.__class__ = _SealedMiniBody'): 1,
    (_SEALING, '_build_sealed', 'attr:__class__',
     'body.__class__ = _SealedRawBody'): 1,
    (_SEALING, '_build_sealed', 'attr:__class__',
     'mini.__class__ = _SealedMiniNode'): 1,
    (_SEALING, '_build_sealed', 'attr:__class__',
     'node.__class__ = _SealedChunkNode'): 3,
    (_SEALING, '_build_ticking', 'attr:__class__',
     'body.__class__ = _SealedChunkBody'): 1,
    (_SEALING, '_build_ticking', 'attr:__class__',
     'body.__class__ = _SealedMiniBody'): 1,
    (_SEALING, '_build_ticking', 'attr:__class__',
     'body.__class__ = _SealedRawBody'): 1,
    (_SEALING, '_build_ticking', 'attr:__class__',
     'node.__class__ = _SealedChunkNode'): 3,
    (_SEALING, '_reseal', 'attr:__class__',
     'obj.__class__ = sealed_class'): 1,
    (_SEALING, '_seal_tree', 'attr:__class__',
     'ted.__class__ = _SealedTedFile'): 1,
    (_SEALING, '_seal_view', 'attr:__class__',
     'body.__class__ = _SealedChunkBody'): 1,
    (_SEALING, '_seal_view', 'attr:__class__',
     'body.__class__ = _SealedMiniBody'): 1,
    (_SEALING, '_seal_view', 'attr:__class__',
     'body.__class__ = _SealedRawBody'): 1,
    (_SEALING, '_seal_view', 'attr:__class__',
     'mini.__class__ = _SealedMiniNode'): 1,
    (_SEALING, '_seal_view', 'attr:__class__',
     'node.__class__ = _SealedChunkNode'): 1,
    (_SEALING, '_sealed_class', 'string:__delattr__',
     ("return type(base.__name__, (base,), {'__slots__': (), '__setattr__': _re"
      "fuse_write, '__delattr__': _refuse_write, '__eq__': __eq__, '__hash__': "
      "None, '__reduce__': __reduce__, '__deepcopy__': __deepcopy__, '__module_"
      "_': __name__, '__qualname__': f'_Sealed{base.__name__}', '__doc__': f'A "
      "sealed {base.__name__} (read-only).'})")): 1,
    (_SEALING, '_sealed_class', 'string:__setattr__',
     ("return type(base.__name__, (base,), {'__slots__': (), '__setattr__': _re"
      "fuse_write, '__delattr__': _refuse_write, '__eq__': __eq__, '__hash__': "
      "None, '__reduce__': __reduce__, '__deepcopy__': __deepcopy__, '__module_"
      "_': __name__, '__qualname__': f'_Sealed{base.__name__}', '__doc__': f'A "
      "sealed {base.__name__} (read-only).'})")): 1,
    (_SEALING, '_sealed_minis', 'attr:__class__',
     'mini.__class__ = _SealedMiniNode'): 1,
    # RT5: ted_format.restage re-spans a moved shared subtree as sealed copies
    # (RT6: leaf children copied in their parent's loop, minis in one pass).
    (_SEALING, '_shifted', 'attr:__class__',
     'moved.__class__ = _SealedChunkBody'): 1,
    (_SEALING, '_shifted', 'attr:__class__',
     'moved_child.__class__ = _SealedChunkNode'): 1,
    (_SEALING, '_shifted', 'attr:__class__',
     'out.__class__ = _SealedChunkNode'): 1,
    ('eaw_formats/ted_hint_zones.py', 'Chunk.__setattr__', 'attr:__setattr__',
     'object.__setattr__(self, name, value)'): 1,
    ('eaw_formats/ted_sites.py', '_canonical_record', 'attr:__setattr__',
     "object.__setattr__(site, '_canon_cache', canon)"): 1,
    ('eaw_formats/ted_sites.py', 'site_digest', 'attr:__setattr__',
     "object.__setattr__(site, '_digest_cache', digest)"): 1,
})

def _kernel_writes():
    files = [p for p in sorted(TOOLS.rglob("*.py")) if "tests" not in p.relative_to(TOOLS).parts]
    assert any(p.name == "ted_format.py" for p in files) and len(files) > 50
    found = []
    for path in files:
        rel = path.relative_to(TOOLS).as_posix()
        found += _scan(rel, ast.parse(path.read_text(encoding="utf-8"), filename=rel))
    return Counter(found)


def test_the_kernel_makes_no_object_level_write_outside_the_sealing_code():
    found = _kernel_writes()
    assert found - ALLOWED == Counter()  # nothing else, and no more of these
    assert ALLOWED - found == Counter()  # and the allowance list stays exact


# (statement, the kinds the scan must report for it)
BYPASSES = [
    ('object.__setattr__(node, "type_id", 1)', {"attr:__setattr__"}),
    ('object.__delattr__(node, "body")', {"attr:__delattr__"}),
    ('ChunkNode.__setattr__(node, "type_id", 1)', {"attr:__setattr__"}),
    ('ted_format.ChunkNode.__setattr__(node, "type_id", 42)', {"attr:__setattr__"}),
    ('eaw_formats.ted_format.TedFile.__setattr__(tree, "roots", [])', {"attr:__setattr__"}),
    ('super().__setattr__("type_id", 1)', {"attr:__setattr__"}),
    ('type(node).__setattr__(node, "type_id", 1)', {"attr:__setattr__"}),
    ('type(node).__mro__[1].__setattr__(node, "type_id", 1)', {"attr:__setattr__"}),
    ('write = object.__setattr__', {"attr:__setattr__"}),
    ('write = __setattr__', {"name:__setattr__"}),
    ('getattr(ChunkNode, "__setattr__")(node, "type_id", 1)', {"string:__setattr__"}),
    # a qualified getattr escaped the bare-name check
    ('builtins.getattr(ChunkNode, "__setattr__")(node, "type_id", 42)',
     {"string:__setattr__"}),
    ('getattr(type(node), "__delattr__")(node, "body")', {"string:__delattr__"}),
    ('operator.attrgetter("__setattr__")(ChunkNode)(node, "type_id", 1)',
     {"string:__setattr__"}),
    ('operator.methodcaller("__setattr__", "type_id", 1)(node)', {"string:__setattr__"}),
    ('vars(ChunkNode)["__setattr__"](node, "type_id", 1)', {"string:__setattr__"}),
    ('vars(type(node))["__setattr__"](node, "type_id", 1)', {"string:__setattr__"}),
    ('ChunkNode.__dict__["type_id"].__set__(node, 1)', {"attr:__set__"}),
    ('TedFile.roots.__set__(tree, ())', {"attr:__set__"}),
    ('ChunkNode.type_id.__delete__(node)', {"attr:__delete__"}),
    ('getattr(ChunkNode.type_id, f"__set__")(node, 1)', {"string:__set__"}),
    ('list.append(tree.roots, node)', {"list.append"}),
    ('list.__init__(tree.roots, [])', {"list.__init__"}),
    ('builtins.list.extend(tree.roots, [node])', {"list.extend"}),
    ('typing.List.insert(tree.roots, 0, node)', {"list.insert"}),
    ('getattr(list, "insert")(tree.roots, 0, node)', {"string:insert"}),
    # a qualified list escaped the bare-name check
    ('getattr(builtins.list, "append")(tree.roots, node)', {"string:append"}),
    ('node.__class__ = ChunkNode', {"attr:__class__"}),
    ('a, node.__class__ = 1, ChunkNode', {"attr:__class__"}),
    ('setattr(node, "__class__", ChunkNode)', {"string:__class__"}),
    ('builtins.setattr(node, "__class__", ChunkNode)', {"string:__class__"}),
    ('x = operator.attrgetter("__class__")(node)', {"string:__class__"}),
    ('x = node.__class__', {"attr:__class__"}),
    ('setattr(tree, "__dict__", {})', {"string:__dict__"}),
    ('vars(tree)["__dict__"] = {}', {"string:__dict__"}),
]


@pytest.mark.parametrize("statement,kinds", BYPASSES, ids=[b[0] for b in BYPASSES])
def test_the_scan_finds_each_kind_of_bypass(statement, kinds):
    source = f"def f(tree, node):\n    {statement}\n"
    found = _scan("x.py", ast.parse(source))
    assert {kind for _, _, kind, _ in found} == kinds
    assert all(where == "f" and text == ast.unparse(ast.parse(statement))
               for _, where, _, text in found)


@pytest.mark.parametrize("alias", ["L = builtins.list", "from typing import List as L"])
def test_the_scan_follows_list_aliases(alias):
    source = (f"{alias}\n"
              "def f(tree, node):\n"
              "    L.append(tree.roots, node)\n")
    assert [kind for _, _, kind, _ in _scan("x.py", ast.parse(source))] == ["list.append"]


def test_the_scan_passes_ordinary_code():
    source = (
        "def f(tree, node, items):\n"
        "    node.type_id = 1\n"
        "    items.append(node)\n"
        "    setattr(node, 'type_id', 2)\n"
        "    getattr(node, 'body')\n"
        "    getattr(items, 'append')(node)\n"
        "    x = type(node)\n"
        "    d = {'__init__': 1, 'append': 2}\n")
    assert _scan("x.py", ast.parse(source)) == []


def test_the_scan_misses_names_built_at_run_time():
    # The known limit (see _scan): a name assembled at run time.
    source = ('def f(node):\n'
              '    getattr(object, "__set" + "attr__")(node, "type_id", 1)\n')
    assert _scan("x.py", ast.parse(source)) == []


@pytest.mark.parametrize("extra", [
    "    object.__setattr__(ted, 'roots', [])\n",  # another write in an allowed function
    "    ted.__class__ = _SealedTedFile\n",        # one more of an allowed write
    "    ted.__class__ = TedFile\n",               # an allowed kind, another target
])
def test_an_allowance_covers_only_its_own_statement(extra):
    found = _kernel_writes()
    seal_tree = Counter({entry: n for entry, n in found.items() if entry[1] == "_seal_tree"})
    allowed = "def _seal_tree(ted):\n    ted.__class__ = _SealedTedFile\n"
    unpatched = found - seal_tree + Counter(_scan(_SEALING, ast.parse(allowed)))
    assert unpatched - ALLOWED == Counter()
    patched = found - seal_tree + Counter(_scan(_SEALING, ast.parse(allowed + extra)))
    assert patched - ALLOWED != Counter()
