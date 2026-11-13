"""Batched object planning walks the tree once per placement (2026-10-19).

``plan_ops`` used to resolve every object-targeted op with its own walk of
the whole object tree, its own degradation walk and its own OBJECTID scan:
about 37 ms per SetField on a 1,971-object land map. MapView now memoizes
those per path and ``ted_objects.ObjectIndex`` answers OBJECTID lookups from
one scan, so a batch of N ops costs one walk plus O(N).

The goldens below were captured from the pre-change kernel (the reference revision): every
scenario must keep its exact plan, apply output, or refusal type and message.
Regenerate (only after an intended behaviour change) by running this file
as a script with PYTHONPATH naming the kernel (see ``__main__``).
"""
import collections
import hashlib
import random
import struct
import time

import pytest

from eaw_formats import ted_edit, ted_objects
from eaw_formats.ted_edit import (
    DeleteObject, MoveObject, RotateObject, SetField, plan_ops,
)
from eaw_formats.ted_format import parse
from eaw_formats.ted_views import MapView
from ted_fixtures import chunk, land_map, mini, object_record, team_entry


# --- map sources ------------------------------------------------------------

def _panel(objectid, position, rotation=(0.0, 0.0, 0.0), **fields):
    return object_record(objectid, 0xA0 + objectid % 16, position, rotation,
                         panel_fields=fields)


def _mixed_map(*extra):
    """Six objects; 1005 has no Object-panel minis (absent fields)."""
    return land_map(
        _panel(1001, (10.0, 20.0, 0.0)),
        _panel(1002, (30.0, 40.0, 5.0), (0.0, 0.0, 45.0), owner=2),
        _panel(1003, (50.0, 60.0, 0.0)),
        _panel(1004, (70.0, 80.0, 1.0), (0.0, 0.0, 90.0)),
        object_record(1005, 0xEE, (90.0, 10.0, 0.0), (0.0, 0.0, 0.0)),
        _panel(1006, (11.0, 12.0, 13.0)),
        *extra,
        team_entries=(team_entry(1001), team_entry(1006, key=2)))


def _record_without_transform(objectid):
    """A 0x44C record whose 0x459 lacks the 0x4B0 transform chunk."""
    c454 = chunk(0x454, mini(0x00, b"\x00" * 8) + mini(0x01, b"\x00" * 8))
    c459 = chunk(0x459, chunk(0x4B1, mini(0x00, struct.pack("<I", objectid))),
                 container_bit=True)
    return chunk(0x44C, c454 + c459, container_bit=True)


def _record_with_degraded_transform():
    """A 0x44C record whose mini-framed 0x4B0 holds a torn mini."""
    c459 = chunk(0x459, chunk(0x4B0, b"\xff"), container_bit=True)
    return chunk(0x44C, c459, container_bit=True)


_FIELDS = [
    SetField("object.health", {"objectid": 1001}, 0.5),
    SetField("object.owner", {"objectid": 1002}, 4),
    SetField("object.render_flags", {"objectid": 1003}, 1),
]
_TRANSFORMS = [
    MoveObject(1003, to=(55.0, 66.0, 0.0)),
    MoveObject(1004, by=(1.0, -2.0, 0.5)),
    RotateObject(1001, to=(0.0, 0.0, 30.0)),
    RotateObject(1002, by=(0.0, 0.0, 15.0)),
    # Already satisfied: lands in ``satisfied``, not ``remaining``.
    SetField("object.position", {"objectid": 1006}, (11.0, 12.0, 13.0)),
]

SCENARIOS = [
    ("mixed_fields_moves_rotations", _mixed_map, _FIELDS + _TRANSFORMS),
    ("mixed_with_delete", _mixed_map,
     _FIELDS + _TRANSFORMS[:4] + [DeleteObject(1006)]),
    ("duplicate_objectid_refused",
     lambda: _mixed_map(_panel(2000, (1.0, 1.0, 1.0)),
                        _panel(2000, (2.0, 2.0, 2.0))),
     _FIELDS + [SetField("object.health", {"objectid": 2000}, 0.25)]),
    ("duplicate_objectid_relative_move_refused",
     lambda: _mixed_map(_panel(2000, (1.0, 1.0, 1.0)),
                        _panel(2000, (2.0, 2.0, 2.0))),
     _FIELDS + [MoveObject(2000, by=(1.0, 0.0, 0.0))]),
    ("absent_field_refused", _mixed_map,
     _FIELDS + _TRANSFORMS + [SetField("object.health", {"objectid": 1005}, 0.5)]),
    ("missing_objectid_refused", _mixed_map,
     _FIELDS + [MoveObject(9999, to=(1.0, 2.0, 3.0))]),
    ("missing_objectid_delete_refused", _mixed_map,
     _FIELDS + [DeleteObject(9999)]),
    ("unreadable_record_after_target_refused",
     lambda: _mixed_map(_record_without_transform(3000)),
     [SetField("object.health", {"objectid": 1001}, 0.5)]),
    ("degraded_object_list_refused",
     lambda: _mixed_map(_record_with_degraded_transform()),
     [SetField("object.health", {"objectid": 1001}, 0.5)]),
    ("same_target_twice_refused", _mixed_map,
     _FIELDS + [SetField("object.health", {"objectid": 1001}, 0.75)]),
]


def _outcome(data, ops, kind="land"):
    """Plan and apply text: exact plans and output, or the refusal."""
    try:
        remaining, satisfied = plan_ops(data, ops, kind)
    except Exception as exc:  # noqa: BLE001 -- the refusal class is the result
        return f"refused {type(exc).__name__}: {exc}"
    after, results = ted_edit.apply_edits(data, ops, kind=kind)
    return (f"plan {remaining!r} {satisfied!r}\n"
            f"after {hashlib.sha256(after).hexdigest()} {results!r}")


def _digest(text):
    return hashlib.md5(text.encode()).hexdigest()


GOLDENS = {
    'mixed_fields_moves_rotations': '44f26b11a011e9df5b37c7e37385b0a9',  # applied
    'mixed_with_delete': 'a720dc70655bc19c5bd9837a51272407',  # applied
    'duplicate_objectid_refused': '3e959830a733bec9fd2ca5fa16ac102a',  # refused ObjectResolutionError
    'duplicate_objectid_relative_move_refused': '3e959830a733bec9fd2ca5fa16ac102a',  # refused ObjectResolutionError
    'absent_field_refused': 'be191d567bddf70b91b335ef7064c3a5',  # refused FieldAbsent
    'missing_objectid_refused': 'e81dd146ca767b624bff170c57dda9bf',  # refused ObjectResolutionError
    'missing_objectid_delete_refused': 'e81dd146ca767b624bff170c57dda9bf',  # refused ObjectResolutionError
    'unreadable_record_after_target_refused': '6e94a2cc4af54e847b45c0d759428e40',  # refused TedParseError
    'degraded_object_list_refused': '6c6ec1b6c2d7fd7ee452e9227c5eb9d0',  # refused DegradedRegion
    'same_target_twice_refused': '6773cf94d6e853c8c21d48b63a7f9535',  # refused ConflictingOps
}


@pytest.fixture(autouse=True)
def _delete_gate_open(monkeypatch):
    monkeypatch.setattr(ted_edit, "OBJECT_DELETE_VERIFIED", True)


@pytest.mark.parametrize("scenario,source,ops", SCENARIOS,
                         ids=[s[0] for s in SCENARIOS])
def test_outcome_matches_pre_index_golden(scenario, source, ops):
    text = _outcome(source(), ops)
    assert _digest(text) == GOLDENS[scenario], text


class _ColdView(MapView):
    """Re-derives every memo on each use: the pre-index cost model."""

    def _walk(self, path):
        self.invalidate()
        return super()._walk(path)

    def _path_is_degraded(self, path):
        self.invalidate()
        return super()._path_is_degraded(path)

    def _candidates_of_object(self, path, idx):
        self.invalidate()
        return super()._candidates_of_object(path, idx)

    def resolve_objectid(self, objectid):
        self.invalidate()
        return super().resolve_objectid(objectid)


@pytest.mark.parametrize("scenario,source,ops", SCENARIOS,
                         ids=[s[0] for s in SCENARIOS])
def test_memoized_plan_equals_cold_plan(scenario, source, ops, monkeypatch):
    data = source()
    warm = _outcome(data, ops)
    chunks_of_type = ted_edit._chunks_of_type
    monkeypatch.setattr(ted_edit, "MapView", _ColdView)
    monkeypatch.setattr(
        ted_edit, "_chunks_of_type",
        lambda nodes, ident, by_type: chunks_of_type(nodes, ident, None))
    assert _outcome(data, ops) == warm


def test_degraded_scenario_really_is_degraded():
    """Guard the fixture: the torn transform must parse as a degradation."""
    ted = parse(_mixed_map(_record_with_degraded_transform()))
    assert ted.degradations


# --- call counts ------------------------------------------------------------

_OBJECTS = 200


def _big_map():
    return land_map(*(
        _panel(5000 + i, (float(i), float(i % 7), 0.0), (0.0, 0.0, float(i)))
        for i in range(_OBJECTS)))


def _batch(n):
    ops = []
    for i in range(n):
        objectid = 5000 + i
        if i % 4 == 0:
            ops.append(SetField("object.position", {"objectid": objectid},
                                (float(i), 1.0, 2.0)))
        elif i % 4 == 1:
            ops.append(SetField("object.health", {"objectid": objectid}, 0.5))
        elif i % 4 == 2:
            ops.append(RotateObject(objectid, by=(0.0, 0.0, 10.0)))
        else:
            ops.append(MoveObject(objectid, by=(1.0, 1.0, 0.0)))
    return ops


def _count_walks(monkeypatch, run):
    counts = collections.Counter()

    def counting(name, fn):
        def wrapper(*args, **kwargs):
            counts[name] += 1
            return fn(*args, **kwargs)
        return wrapper

    with monkeypatch.context() as patch:
        patch.setattr(MapView, "_walk_chunks",
                      counting("walk", MapView._walk_chunks))
        patch.setattr(MapView, "_walk_degraded",
                      counting("degraded", MapView._walk_degraded))
        patch.setattr(ted_objects, "_object_records",
                      counting("records", ted_objects._object_records))
        run()
    return counts


def test_planning_200_ops_walks_the_tree_a_bounded_number_of_times(
        monkeypatch):
    data = _big_map()
    # Separate trees: planning keeps a tree's memos while it lives (below).
    small = _count_walks(monkeypatch,
                         lambda: plan_ops(data, _batch(20), "land", ted=parse(data)))
    large = _count_walks(monkeypatch,
                         lambda: plan_ops(data, _batch(_OBJECTS), "land", ted=parse(data)))

    # Walks do not grow with the batch: each distinct placement path is
    # walked once (position, rotation + its 0x12 mirror, health share the
    # same chunk path), and the object list is scanned once.
    assert large == small
    assert large["walk"] <= 2
    assert large["degraded"] <= 2
    assert large["records"] == 1


def test_planning_again_on_the_same_tree_does_not_walk_it(monkeypatch):
    """plan_ops keeps a tree's MapView memos while the tree lives (RT3,
    2026-10-23): TED-Edit plans every edit on the tree it shows. Only a
    sealed tree keeps them (RT4): an unsealed one could change under them."""
    data = _big_map()
    ted = parse(data, sealed=True)
    first = _count_walks(monkeypatch,
                         lambda: plan_ops(data, _batch(20), "land", ted=ted))
    again = _count_walks(monkeypatch,
                         lambda: plan_ops(data, _batch(_OBJECTS), "land", ted=ted))
    assert first["walk"] >= 1 and first["records"] == 1
    assert sum(again.values()) == 0
    # Same plan as on a fresh tree of the same bytes.
    assert (_outcome_plan(plan_ops(data, _batch(_OBJECTS), "land", ted=ted))
            == _outcome_plan(plan_ops(data, _batch(_OBJECTS), "land", ted=parse(data))))
    # forget_tree drops them; a fresh tree of equal bytes never shares them.
    ted_edit.forget_tree(ted)
    assert _count_walks(monkeypatch,
                        lambda: plan_ops(data, _batch(20), "land", ted=ted)) == first
    assert _count_walks(monkeypatch,
                        lambda: plan_ops(data, _batch(20), "land",
                                         ted=parse(data, sealed=True))) == first


def _outcome_plan(plan):
    remaining, satisfied = plan
    return (repr([(p.op, p.writes, p.guards) for p in remaining]), repr(satisfied))


def test_tree_memos_do_not_keep_a_tree_alive():
    import gc
    import weakref
    data = _big_map()
    ted = parse(data, sealed=True)
    plan_ops(data, _batch(20), "land", ted=ted)
    key = id(ted)
    assert key in ted_edit._TREE_MEMOS
    ref = weakref.ref(ted)
    del ted
    gc.collect()
    assert ref() is None
    assert key not in ted_edit._TREE_MEMOS


def test_tree_memos_are_bounded():
    data = _big_map()
    trees = [parse(data, sealed=True) for _ in range(ted_edit._TREE_MEMOS_MAX + 3)]
    for tree in trees:
        plan_ops(data, _batch(4), "land", ted=tree)
    assert len(ted_edit._TREE_MEMOS) <= ted_edit._TREE_MEMOS_MAX
    assert id(trees[-1]) in ted_edit._TREE_MEMOS
    assert id(trees[0]) not in ted_edit._TREE_MEMOS


def test_cold_view_really_rewalks_per_op(monkeypatch):
    """Guard the counting harness: without memos the walks scale with N."""
    data = _big_map()
    ted = parse(data)
    monkeypatch.setattr(ted_edit, "MapView", _ColdView)
    counts = _count_walks(monkeypatch,
                          lambda: plan_ops(data, _batch(20), "land", ted=ted))
    assert counts["walk"] >= 20
    assert counts["records"] >= 20


def test_bulk_delete_planning_cpu_budget() -> None:
    """Include a coupled team deletion for every object; time only planning."""
    count = 5010
    data = land_map(*(
        object_record(5000 + i, 0xA0, (float(i), 0.0, 0.0), (0.0, 0.0, 0.0))
        for i in range(count)), team_entries=tuple(
            team_entry(5000 + i, key=i) for i in range(count)))
    ted = parse(data)
    ops = [DeleteObject(5000 + i) for i in range(count)]

    start = time.thread_time()
    remaining, satisfied = plan_ops(data, ops, "land", ted=ted)
    elapsed = time.thread_time() - start

    assert [item.op for item in remaining] == ops
    assert all(len(item.writes) == 1 for item in remaining)
    assert satisfied == []
    # The quadratic planner took 18.89 thread-CPU seconds on this fixture.
    # Leave ample headroom for slower machines, excluding scheduling delays.
    assert elapsed < 3.0, f"bulk-delete planning took {elapsed:.3f} CPU seconds"
    print(f"5010 coupled deletes: {elapsed:.6f} thread CPU seconds")


@pytest.mark.parametrize("delete_first", [False, True])
@pytest.mark.parametrize("health", [0.5, 1.0])
def test_delete_contains_write_conflict(delete_first: bool, health: float) -> None:
    ops = [SetField("object.health", {"objectid": 1001}, health),
           DeleteObject(1001)]
    if delete_first:
        ops.reverse()
    with pytest.raises(ted_edit.ConflictingOps) as exc:
        plan_ops(_mixed_map(), ops, "land")
    assert str(exc.value) == "an operation owns bytes inside a deleted record"


def test_delete_contains_other_delete_conflict() -> None:
    with pytest.raises(ted_edit.ConflictingOps) as exc:
        plan_ops(_mixed_map(), [DeleteObject(1001), DeleteObject(1001)], "land")
    assert str(exc.value) == "an operation owns bytes inside a deleted record"


@pytest.mark.parametrize("metadata", [False, True])
def test_duplicate_field_target_conflict(metadata: bool) -> None:
    target = {"objectid": 1001}
    if metadata:
        # Ignored selectors still participate in target equality, including
        # nested unhashable values; dictionary insertion order does not.
        target["metadata"] = [{"values": [1, 2]}]
    other = dict(reversed(list(target.items())))
    with pytest.raises(ted_edit.ConflictingOps) as exc:
        plan_ops(_mixed_map(), [
            SetField("object.health", target, 1.0),
            SetField("object.health", other, 0.5),
        ], "land")
    assert str(exc.value) == (
        f"more than one op addresses ('object.health', {other!r})")


def test_delete_containment_index_matches_pairwise_check() -> None:
    """Exercise equal bounds, crossing spans and same-owner exclusion."""
    rng = random.Random(5010)
    for _ in range(500):
        owned = []
        for _ in range(rng.randrange(1, 12)):
            spans = []
            for _ in range(rng.randrange(8)):
                start = rng.randrange(20)
                spans.append((start, rng.randrange(start, 25)))
            owned.append(tuple(spans))
        deletes = [(index, span) for index, spans in enumerate(owned)
                   for span in spans if rng.randrange(3) == 0]
        conflict = any(
            index != delete_index and delete_start <= start and end <= delete_end
            for delete_index, (delete_start, delete_end) in deletes
            for index, spans in enumerate(owned) for start, end in spans)
        if conflict:
            with pytest.raises(ted_edit.ConflictingOps) as exc:
                ted_edit._check_delete_containment(owned, deletes)
            assert str(exc.value) == "an operation owns bytes inside a deleted record"
        else:
            ted_edit._check_delete_containment(owned, deletes)


# --- ObjectIndex keeps resolve_objectid's exact contract --------------------

def test_index_refuses_every_lookup_when_any_record_is_unreadable():
    ted = parse(_mixed_map(_record_without_transform(3000)))
    index = ted_objects.ObjectIndex(ted)
    for objectid in (1001, 3000, 9999):
        with pytest.raises(ted_objects.ObjectListUnreadable,
                           match="object record 6 has no 0x4B0 transform"):
            index.resolve(objectid)


def test_index_duplicate_and_missing_messages():
    ted = parse(_mixed_map(_panel(2000, (1.0, 1.0, 1.0)),
                           _panel(2000, (2.0, 2.0, 2.0))))
    index = ted_objects.ObjectIndex(ted)
    with pytest.raises(ted_objects.ObjectAmbiguous,
                       match="OBJECTID 2000 matches 2 records"):
        index.resolve(2000)
    with pytest.raises(ted_objects.ObjectNotFound,
                       match="no object with OBJECTID 9999"):
        index.resolve(9999)
    with pytest.raises(ted_objects.ObjectNotFound):
        index.resolve([2000])  # unhashable equals no stored OBJECTID
    assert index.resolve(1003) == ted_objects.resolve_objectid(ted, 1003) == 2


def test_invalidate_rebuilds_memos_after_an_in_place_mutation():
    ted = parse(_mixed_map())
    view = MapView(ted, kind="land")
    target = {"objectid": 1006}
    assert view.get("object.position", target=target).state == "value"
    object_list = ted.find_all(ted_objects.OBJECT_LIST_PATH)[0]
    del object_list.body.children[-1]

    view.invalidate()

    with pytest.raises(ted_objects.ObjectNotFound):
        view.get("object.position", target=target)
    assert view.get("object.position",
                    target={"objectid": 1005}).value == (90.0, 10.0, 0.0)


if __name__ == "__main__":
    # PYTHONPATH picks the kernel the goldens come from, e.g.
    # Run the format tests from the TED-Edit checkout.
    ted_edit.OBJECT_DELETE_VERIFIED = True
    for scenario, source, ops in SCENARIOS:
        text = _outcome(source(), ops)
        print(f"    {scenario!r}: {_digest(text)!r},  # {text[:40]}")
