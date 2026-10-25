"""Object deletes and placements decode each sealed record once (RT6-O, 2026-10-24).

A placement read the whole object list five times (the ids, the team-table
inputs three times, the roster twice) and a delete twice, about 3 us a
record each on a 2,000-record map. A sealed record cannot change, so its
decode is now kept in its span-free memo (ted_format.span_free_memo):
ted_objects' record fields (objectid, type CRC, position, rotation), which
the roster, the OBJECTID index, the base-position bookkeeping and the team
table read, preflight's per-record shape and the sole-objectid read. A
re-spanned copy (restage moving a record) has its original's content with
other spans, so it shares its original's memo. Readers that only need rows
(the delete postconditions, the registry gate, base positions) skip the
per-record ObjectRead.

What this file pins:
- span_free_memo: one memo per live sealed chunk node, none for anything
  else, never another node's (its identity is checked through a weak
  reference on every lookup), dropped with its node; a re-spanned copy
  shares its original's, an edited copy starts without one;
- every memo-backed read of every after tree (every object op kind on
  fixtures, retail maps and the large map, and seeded random chains of
  deletes, placements and moves, each planned on the previous step's tree)
  equals the same read of a fresh unsealed parse, which has no memos;
- outcomes on trees whose memos are warm equal the pre-change goldens and
  the outcomes with memos switched off, refusals included;
- the memos are load-bearing: a delete on a warm tree decodes no record at
  all, a placement only its new records;
- negative controls: a stale entry under a reused id is never served, an
  unsealed node never gets a memo, a refused record never leaves one that
  skips its check, and the delete postconditions still refuse a record or
  team entry that is left behind.
"""
import gc
import os
import random
import struct
import sys
import weakref
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import test_ted_edit_local_verify as rt3  # noqa: E402
import test_ted_edit_parse_reuse as reuse  # noqa: E402
import test_ted_edit_restage as rt5  # noqa: E402
import test_ted_populate_parse_reuse as populate_reuse  # noqa: E402
import ted_fixtures  # noqa: E402
from eaw_formats import ted_edit, ted_format, ted_objects, ted_populate  # noqa: E402
from eaw_formats.crc import eaw_crc32  # noqa: E402
from eaw_formats.ted_edit import DeleteObject, MoveObject  # noqa: E402
from ted_fixtures import chunk, mini, modern_object_record, object_record, team_entry  # noqa: E402
from test_ted_populate import EVIDENCE  # noqa: E402

_SEED = 20261024
_MEMO_USERS = (ted_objects, ted_populate)


def _sealed(data):
    return ted_format.parse(data, sealed=True)


def _records(tree):
    lists = tree.find_all(ted_objects.OBJECT_LIST_PATH)
    return list(lists[0].body.children) if lists else []


def _memos_off(monkeypatch):
    for module in _MEMO_USERS:
        monkeypatch.setattr(module, "span_free_memo", lambda node: None)


def _attempt(fn, *args):
    try:
        return ("ok", fn(*args))
    except Exception as exc:  # noqa: BLE001 -- the refusal is the read
        return ("refused", type(exc).__name__, str(exc))


def _reads(tree):
    """Every read the memos serve, as values: the roster and its rows, the
    OBJECTID index, each record's fields and shape, the team-table inputs,
    the sole objectids and preflight's verdict."""
    records = _records(tree)
    index = ted_objects.ObjectIndex(tree)
    return (
        _attempt(ted_objects.objects_roster, tree),
        _attempt(ted_objects.roster_fields, tree),
        (index._unreadable, index._hits),
        [ted_objects._record_fields(r) for r in records],
        [ted_populate._record_shape(r) for r in records],
        [ted_populate._record_shape_proven(r) for r in records
         if ted_format.is_sealed(tree)],
        _attempt(ted_populate._team_record_inputs, records),
        _attempt(ted_populate._record_objectid_payloads, records),
        _attempt(lambda t: (lambda p: (p.kind, len(p.object_list.body.children)))(
            ted_populate.preflight(t)), tree),
    )


def _assert_reads_are_fresh(tree, data):
    """The memo-backed reads of ``tree`` (a sealed tree of ``data``) equal
    those of a fresh unsealed parse, which has no memos; twice, so the
    second reading is served from the memos the first one filled."""
    fresh = _reads(ted_format.parse(data))
    want = fresh[:5] + ([True] * len(fresh[3]) if fresh[4] == [True] * len(fresh[4])
                        else [s for s in fresh[4]],) + fresh[6:]
    assert _reads(tree) == want
    assert _reads(tree) == want


# --- span_free_memo --------------------------------------------------------------

def test_one_memo_per_live_sealed_chunk_node_and_none_for_anything_else():
    data = reuse._land_three()
    tree = _sealed(data)
    first, second = _records(tree)[:2]
    memo = ted_format.span_free_memo(first)
    assert isinstance(memo, dict) and ted_format.span_free_memo(first) is memo
    assert ted_format.span_free_memo(second) is not memo
    plain = ted_format.parse(data)
    assert ted_format.span_free_memo(_records(plain)[0]) is None  # unsealed: can change
    sealed_mini = ted_objects._transform_minis(first)[0]
    assert ted_format.span_free_memo(sealed_mini) is None
    assert ted_format.span_free_memo(first.body) is None
    view = ted_format.CopyOnWrite(tree)
    view.own_all(ted_objects.OBJECT_LIST_PATH)
    owned = view.tree.find_all(ted_objects.OBJECT_LIST_PATH)[0]
    assert ted_format.span_free_memo(owned) is None  # a view's own copy


def test_a_stale_entry_under_a_reused_id_is_never_served():
    data = reuse._land_three()
    tree = _sealed(data)
    record = _records(tree)[0]
    other = _records(tree)[1]
    # An entry under this node's id whose reference is another node's (what
    # a reused id would leave if the entry outlived its node).
    planted = {ted_objects._FIELDS: ("planted",)}
    ref = ted_format._MemoRef(other, ted_format._forget_memo)
    ref.key = id(record)
    ted_format._SPAN_FREE_MEMOS[id(record)] = (ref, planted)
    copy = ted_format._shifted(record, 8)  # a re-spanned copy does not carry it
    assert ted_format.span_free_memo(copy) is not planted
    assert ted_objects._record_fields(copy)[0] == 1001
    memo = ted_format.span_free_memo(record)
    assert memo is not planted and ted_objects._FIELDS not in memo
    assert ted_objects._record_fields(record)[0] == 1001
    # A dead node's entry (a weak reference to nothing) is not served either.
    holder = ted_format.parse(data, sealed=True)
    gone = _records(holder)[0]
    dead_ref = ted_format._MemoRef(gone)
    dead_ref.key = id(record)
    del holder, gone
    gc.collect()
    assert dead_ref() is None
    ted_format._SPAN_FREE_MEMOS[id(record)] = (dead_ref, planted)
    assert ted_format.span_free_memo(record) is not planted


def test_a_memo_goes_with_its_node():
    tree = _sealed(reuse._land_three())
    keys = [id(r) for r in _records(tree)]
    for record in _records(tree):
        ted_objects._record_fields(record)
    assert all(k in ted_format._SPAN_FREE_MEMOS for k in keys)
    probe = weakref.ref(_records(tree)[0])
    del tree, record
    gc.collect()
    assert probe() is None
    assert not any(k in ted_format._SPAN_FREE_MEMOS
                   and ted_format._SPAN_FREE_MEMOS[k][0]() is None for k in keys)


def test_a_re_spanned_copy_shares_its_originals_memo_and_content():
    data = reuse._land_three()
    tree = _sealed(data)
    record = _records(tree)[1]
    fields = ted_objects._record_fields(record)
    copy = ted_format._shifted(record, 8)
    assert copy is not record and copy.src_span.offset == record.src_span.offset + 8
    assert ted_format.span_free_memo(copy) is ted_format.span_free_memo(record)
    assert ted_objects._record_fields(copy) is fields
    # Content other than spans is the original's, so the shared values hold.
    assert _shape(copy) == _shape(record)
    # A leaf copy (made in its parent's loop) starts without a memo entry.
    leaf = copy.body.children[0]
    assert id(leaf) not in ted_format._SPAN_FREE_MEMOS


def _shape(node):
    body = node.body
    kind = ted_format.body_kind(body)
    if kind is ted_format.ChunkBody:
        inner = tuple(_shape(c) for c in body.children)
    elif kind is ted_format.MiniBody:
        inner = tuple((m.mini_id, m.payload) for m in body.minis)
    else:
        inner = body.payload
    return (node.type_id, node.raw_size_word, kind.__name__, inner)


def test_an_edited_record_is_decoded_afresh():
    """A record the edit rewrote is a copy the view owns, sealed with the
    result: its decode is its own, never the original's."""
    for ops in ([MoveObject(1002, to=(7.0, 8.0, 9.0))],                    # RT3's path
                # restaged: a move ahead of a deletion (a later one's path shifts)
                [DeleteObject(1002), MoveObject(1001, to=(1.5, 2.5, 3.5))]):
        data = reuse._land_three()
        tree = _sealed(data)
        _reads(tree)  # warm every memo of the before tree
        after, _, out = rt5._local(data, ops, tree=tree)
        moved = {o.objectid: o.position for o in ted_objects.objects_roster(out)}
        target = ops[-1]
        assert moved[target.objectid] == tuple(struct.unpack("<3f", struct.pack("<3f", *target.to)))
        _assert_reads_are_fresh(out, after)


def test_an_unsealed_record_is_read_as_it_is_now():
    tree = ted_format.parse(reuse._land_three())
    record = _records(tree)[0]
    assert ted_objects._record_fields(record)[0] == 1001
    for m in ted_objects._transform_minis(record):
        if m.mini_id == 0x00:
            m.payload = struct.pack("<I", 4242)
    assert ted_objects._record_fields(record)[0] == 4242
    assert ted_populate._record_objectid_payloads([record]) == [4242]


# --- every object op kind: reads equal a fresh parse's -------------------------

def _many(count=60, *, team_every=7):
    """A land map of ``count`` modern records, every ``team_every``-th keyed
    in the team table: enough records that a delete near the front moves
    most of the list."""
    records = [modern_object_record(2000 + i, eaw_crc32(f"TYPE_{i % 5}"),
                                    (float(i), float(2 * i), 0.0), (0.0, 0.0, float(i)))
               for i in range(count)]
    entries = [team_entry(2000 + i, key=1) for i in range(0, count, team_every)]
    return ted_fixtures.land_map(*records, team_entries=tuple(entries))


def _delete_cases(data):
    tree = ted_format.parse(data)
    roster = ted_objects.objects_roster(tree)
    team = ted_objects._team_keys(tree)
    plain = [o.objectid for o in roster if o.objectid not in team]
    keyed = [o.objectid for o in roster if o.objectid in team]
    rng = random.Random(f"{_SEED}-delete")
    cases = [("spread", rng.sample(plain, min(20, len(plain)))),
             ("early", plain[:min(20, len(plain))]),
             ("tail", plain[-min(20, len(plain)):]),
             ("one_first", plain[:1])]
    if keyed:
        cases.append(("keyed", keyed[:2] + plain[1:4]))
    return [(label, [DeleteObject(i) for i in ids]) for label, ids in cases if ids]


_DELETE_SOURCES = {"three": reuse._land_three, "many": _many, "markers": reuse._markers,
                   "space": reuse._space_three}


@pytest.mark.parametrize("source", list(_DELETE_SOURCES))
def test_deletes_on_a_warm_tree_match_the_full_path_and_read_fresh(source):
    data = _DELETE_SOURCES[source]()
    kind = "space" if source == "space" else "land"
    for label, ops in _delete_cases(data):
        tree = _sealed(data)
        _reads(tree)  # warm
        full_text, full_after, _ = rt5._outcome(data, ops, kind)
        text, after, out = rt5._outcome(data, ops, kind, before_tree=tree, verify="local")
        assert text == full_text, label
        if after is None:
            continue
        assert after == full_after, label
        rt5._assert_local_tree(out, after)
        _assert_reads_are_fresh(out, after)
        rt5._assert_verifies(out, after)


def _place_cases():
    many = _many()
    return [
        ("one", populate_reuse._source("land_one"), populate_reuse.INDEX,
         [populate_reuse._job()]),
        ("many_plain", many, populate_reuse.LAND_EXTRA,
         [populate_reuse._job("PROP_X", x=float(i), y=1.0, z=0.0) for i in range(6)]),
        ("many_team", many, populate_reuse.LAND_EXTRA,
         [populate_reuse._job(populate_reuse.DEFENDERS, x=float(i), y=2.0, z=0.0)
          for i in range(6)]),
        ("many_marker", many, populate_reuse.LAND_EXTRA,
         [populate_reuse._job(populate_reuse.MARKER, x=3.0, y=4.0, z=0.0)]),
        ("team_create", populate_reuse._source("land_one"), populate_reuse.LAND_EXTRA,
         [populate_reuse._job(populate_reuse.DEFENDERS, x=4.0, y=8.0, z=0.0)]),
        ("empty_first", populate_reuse._source("land_empty"), populate_reuse.INDEX,
         [populate_reuse._job(), populate_reuse._job(x=1.0)]),
    ]


@pytest.mark.parametrize("label", [c[0] for c in _place_cases()])
def test_places_on_a_warm_tree_match_the_full_path_and_read_fresh(label):
    _, data, index, jobs = next(c for c in _place_cases() if c[0] == label)
    full = rt5._place(data, jobs, index, None)
    tree = _sealed(data)
    _reads(tree)
    local = rt5._place(data, jobs, index, tree, verify="local")
    assert local == full
    rt5._assert_local_tree(local.staged_tree, local.staged_bytes)
    _assert_reads_are_fresh(local.staged_tree, local.staged_bytes)
    rt5._assert_verifies(local.staged_tree, local.staged_bytes)


@pytest.mark.parametrize("source", list(rt5._REAL_SOURCES))
def test_real_map_object_ops_read_fresh(source):
    data = rt5._REAL_SOURCES[source]()
    tree = _sealed(data)
    _reads(tree)
    for label, ops in _delete_cases(data):
        full_text, full_after, _ = rt5._outcome(data, ops, "land")
        text, after, out = rt5._outcome(data, ops, "land", before_tree=tree, verify="local")
        assert text == full_text, label
        assert after == full_after, label
        _assert_reads_are_fresh(out, after)
    for name, team in (("PROP_RT6_TEST", False), ("DEFENDING FORCES POSITION", True)):
        index, jobs = rt5._in_map_place(data, name, team, 14)
        full = rt5._place(data, jobs, index, None)
        local = rt5._place(data, jobs, index, tree, verify="local")
        assert local == full, name
        _assert_reads_are_fresh(local.staged_tree, local.staged_bytes)
        rt5._assert_verifies(local.staged_tree, local.staged_bytes)


# --- outcomes with warm memos equal the goldens and memos off -------------------

@pytest.mark.parametrize("scenario,source,kind,build", reuse.SCENARIOS,
                         ids=[s[0] for s in reuse.SCENARIOS])
def test_edit_outcomes_on_warm_memos_equal_the_goldens_and_memos_off(
        scenario, source, kind, build, monkeypatch):
    before = reuse._source(source)
    ops = build(before)
    try:
        tree = _sealed(before)
    except ted_format.TedParseError:
        tree = None
    if tree is not None:
        _reads(tree)
    text, after, out = rt5._outcome(before, ops, kind, before_tree=tree, verify="local")
    assert reuse._digest(text) == reuse.GOLDENS[scenario], text
    if after is not None and after is not before:
        _assert_reads_are_fresh(out, after)
    _memos_off(monkeypatch)
    cold = _sealed(before) if tree is not None else None
    assert rt5._outcome(before, ops, kind, before_tree=cold, verify="local")[0] == text


@pytest.mark.parametrize("scenario,source,index,build,patches,kwargs",
                         populate_reuse.SCENARIOS,
                         ids=[s[0] for s in populate_reuse.SCENARIOS])
def test_place_outcomes_on_warm_memos_equal_the_goldens_and_memos_off(
        scenario, source, index, build, patches, kwargs, monkeypatch):
    before = populate_reuse._source(source)
    jobs, idx = build(before), index(before)
    populate_reuse._patch(monkeypatch, patches)
    tree = _sealed(before)
    _reads(tree)
    text = populate_reuse._outcome(before, jobs, idx, kwargs, tree=tree, verify="local")
    assert populate_reuse._digest(text) == populate_reuse.GOLDENS[scenario], text
    _memos_off(monkeypatch)
    assert populate_reuse._outcome(before, jobs, idx, kwargs, tree=_sealed(before),
                                   verify="local") == text


# --- refusals keep their checks ---------------------------------------------------

def _record_without_transform(objectid):
    """A 0x44C record whose c:459 holds no c:4B0 (preflight and the roster
    refuse it)."""
    c459 = chunk(0x459, chunk(0x4B9, b"\x00" * 4), container_bit=True)
    c454 = chunk(0x454, mini(0x00, b"\x00" * 8) + mini(0x01, b"\x00" * 8))
    return chunk(0x44C, c454 + c459, container_bit=True)


def _record_two_ids(objectid):
    """A record whose c:4B0 carries m:0x00 twice (the id read refuses)."""
    record = modern_object_record(objectid, eaw_crc32("PROP_X"), (1.0, 2.0, 0.0), (0.0, 0.0, 0.0))
    tree = ted_format.parse(ted_fixtures.land_map(record))
    minis = ted_objects._transform_minis(_records(tree)[0])
    minis.insert(1, ted_format.MiniNode(0x00, struct.pack("<I", objectid + 1),
                                        ted_format.RelSpan(0, 0)))
    return ted_format.encode_chunk(_records(tree)[0], ted_objects.OBJECT_LIST_PATH + (("c", 0x44C),))


_BAD = {  # the record, and the refusal it meets first
    "no_transform": (_record_without_transform,
                     "structure-ambiguous: expected exactly one mini-bodied c:4B0 per record"),
    "two_ids": (_record_two_ids,
                "structure-ambiguous: object record lacks exactly one 4-byte id mini"),
}


@pytest.mark.parametrize("bad", list(_BAD))
def test_a_refused_record_is_refused_every_time_alike(bad, monkeypatch):
    good = modern_object_record(10, eaw_crc32("PROP_X"), (1.0, 1.0, 0.0), (0.0, 0.0, 0.0))
    make, refusal = _BAD[bad]
    data = ted_fixtures.land_map(good, make(11))
    jobs, index = [populate_reuse._job()], populate_reuse.INDEX
    plain = populate_reuse._outcome(data, jobs, index, {})
    assert plain.startswith("refused PopulateRefusal " + refusal), plain
    tree = _sealed(data)
    _reads(tree)  # every read of the bad record, memoized where it can be
    for _ in range(2):
        assert populate_reuse._outcome(data, jobs, index, {}, tree=tree, verify="local") == plain
        assert populate_reuse._outcome(data, jobs, index, {}, tree=tree) == plain
    assert _reads(tree)[6:8] == _reads(ted_format.parse(data))[6:8]
    _memos_off(monkeypatch)
    assert populate_reuse._outcome(data, jobs, index, {}, tree=_sealed(data),
                                   verify="local") == plain


def test_the_delete_postconditions_refuse_what_is_left_behind():
    """Planned on the before tree and checked against a tree that still
    holds the record (and its team entry): both checks refuse."""
    data = reuse._land_three()
    tree = _sealed(data)
    _reads(tree)

    def without(objectid):
        """The before tree with the record of ``objectid`` removed."""
        view = ted_format.CopyOnWrite(tree)
        view.own_all(ted_objects.OBJECT_LIST_PATH)
        listed = view.tree.find_all(ted_objects.OBJECT_LIST_PATH)[0]
        listed.body.children[:] = [r for r in listed.body.children
                                   if ted_objects._record_fields(r)[0] != objectid]
        return view.tree

    # Another record removed instead (the count holds): the roster check refuses.
    for deleted, removed in ((1002, 1003), (1003, 1002), (1001, 1002)):
        remaining, _ = ted_edit.plan_ops(data, [DeleteObject(deleted)], "land", ted=tree)
        with pytest.raises(ted_edit.PostconditionFailed,
                           match=f"OBJECTID {deleted} still present in record list"):
            ted_edit._readback_postconditions(tree, without(removed), remaining, [])
    # The record removed but its team entry kept: the team check refuses.
    for deleted in (1001, 1003):
        remaining, _ = ted_edit.plan_ops(data, [DeleteObject(deleted)], "land", ted=tree)
        with pytest.raises(ted_edit.PostconditionFailed,
                           match=f"OBJECTID {deleted} still keyed in team table"):
            ted_edit._readback_postconditions(tree, without(deleted), remaining, [])


# --- the memos are load-bearing --------------------------------------------------

class _Decodes:
    """Records whose transform ted_objects decoded (each call)."""

    def __init__(self, monkeypatch):
        self.records = []
        real = ted_objects._transform_minis

        def counting(record):
            self.records.append(record)
            return real(record)

        monkeypatch.setattr(ted_objects, "_transform_minis", counting)


def test_a_delete_on_a_warm_tree_decodes_no_record(monkeypatch):
    data = _many()
    tree = _sealed(data)
    _reads(tree)
    ids = [o.objectid for o in ted_objects.objects_roster(tree)]
    ops = [DeleteObject(i) for i in (ids[1], ids[2], ids[30])]  # most of the list moves
    decodes = _Decodes(monkeypatch)
    after, _, out = rt5._local(data, ops, tree=tree)
    assert decodes.records == []
    # ... and the next edit on the restaged tree plans and checks warm too.
    after2, _, out2 = rt5._local(after, [DeleteObject(ids[5])], tree=out)
    assert decodes.records == []
    monkeypatch.undo()
    _assert_reads_are_fresh(out2, after2)


def test_a_placement_on_a_warm_tree_decodes_only_its_new_records(monkeypatch):
    data = _many()
    tree = _sealed(data)
    _reads(tree)
    jobs = [populate_reuse._job(populate_reuse.DEFENDERS, x=float(i), y=2.0, z=0.0)
            for i in range(3)]
    existing = {o.objectid for o in ted_objects.objects_roster(tree)}
    decodes = _Decodes(monkeypatch)
    result = rt5._place(data, jobs, populate_reuse.LAND_EXTRA, tree, verify="local")
    monkeypatch.undo()
    decoded = {ted_objects._record_fields(r)[0] for r in decodes.records}
    placed = {p.objectid for p in result.placed}
    assert decoded == placed and not decoded & existing
    # each new record a few times on the view (unsealed there), then once sealed
    assert len(decodes.records) <= 4 * len(jobs)


# --- seeded random chains of object edits ------------------------------------------

def _chain_step(rng, data, tree):
    """One random object edit drawn from the current map: deletes, a
    placement (plain or team-owning) or moves, possibly mixed."""
    roster = ted_objects.objects_roster(ted_format.parse(data))
    choice = rng.random()
    if choice < 0.35 or not roster:
        name = rng.choice(["PROP_X", populate_reuse.DEFENDERS, populate_reuse.MARKER])
        jobs = [populate_reuse._job(name, x=rng.uniform(0, 60), y=rng.uniform(0, 60), z=0.0)
                for _ in range(rng.randint(1, 4))]
        return "place", jobs
    ids = [o.objectid for o in roster]
    picked = sorted(rng.sample(range(len(ids)), min(len(ids), rng.randint(1, 6))))
    if choice < 0.8:
        return "edit", [DeleteObject(ids[i]) for i in picked]
    # moves, and a deletion after every moved record (a later move's path
    # would shift: refused alike on both paths, so not drawn)
    ops = [MoveObject(ids[i], to=(rng.uniform(0, 60), rng.uniform(0, 60), 0.0))
           for i in picked[:3]]
    if len(picked) > 3:
        ops.append(DeleteObject(ids[picked[-1]]))
    return "edit", ops


def _run_chains(data, chains, length, seed):
    rng = random.Random(seed)
    steps = 0
    for _ in range(chains):
        current, tree = data, _sealed(data)
        for _ in range(length):
            kind, payload = _chain_step(rng, current, tree)
            if kind == "place":
                full = rt5._place(current, payload, populate_reuse.LAND_EXTRA, None)
                local = rt5._place(current, payload, populate_reuse.LAND_EXTRA, tree,
                                   verify="local")
                assert local == full, payload
                after, out = local.staged_bytes, local.staged_tree
            else:
                full_text, full_after, _ = rt5._outcome(current, payload, "land")
                text, after, out = rt5._outcome(current, payload, "land", before_tree=tree,
                                                verify="local")
                assert text == full_text, payload
                if after is None:
                    continue
                assert after == full_after, payload
            if after is not current:
                rt5._assert_local_tree(out, after)
            _assert_reads_are_fresh(out, after)
            current, tree = after, out
            steps += 1
        rt5._assert_verifies(tree, current)
    return steps


def test_random_object_chains_on_fixtures():
    assert _run_chains(_many(40), chains=6, length=8, seed=f"{_SEED}-fixtures") >= 40


def test_random_object_chains_on_the_large_map():
    data = rt5._large_map()
    assert _run_chains(data, chains=2, length=5, seed=f"{_SEED}-large") >= 8
