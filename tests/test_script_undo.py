"""Phase 8 M12 verification criteria: a script run is one undo entry "Script" or nothing
(X12, P8-D8, Decision 2), and the commands that cannot join that entry
refuse inside a run while keeping their own texts outside one."""
import os

os.environ["QT_QPA_PLATFORM"] = "offscreen"

from dataclasses import replace

import numpy as np
import pytest

from tededit import kernel
from tededit.changes import FULL
from tededit.document import (ATTRIBUTE_REPLACED, RUN_ADMITTED, SCRIPT_LABEL, SCRIPT_REFUSAL, TRANSFORM_IN_SCRIPT,
                              MapDocument, PrefabPlacement, ScriptDirectWrite)
from tededit.history import History
from tededit.object_layers import UserLayer
from tededit.templates import TemplateChoice
from editing_helpers import retype_provider
from generator_helpers import doc_state
from script_helpers import primed_redo, script_map

PROP_C = TemplateChoice("PROP_C", "index")
ACTIVE = "active-stroke"


def content(doc):
    """doc_state plus the pending operations, the sidecar and the objects."""
    return (doc_state(doc), tuple(doc.pending_operations), doc.sidecar,
            tuple((o.objectid, o.type_crc, tuple(o.position)) for o in doc.objects))


def full_state(doc):
    """content plus the history's undo and redo stacks."""
    return content(doc), doc.history.entries()


def write_everything(doc):
    """A whole-map heights write through apply_shape, a layers and a
    passability window through _apply_plane, an object move, a set_field,
    a sidecar change through the document's own method and a replace_type."""
    n = doc.height
    whole = slice(0, n)
    raised = (doc.heights.astype(np.int32) + 9).astype(np.int16)
    assert doc.apply_shape(whole, slice(0, doc.width), raised, label=SCRIPT_LABEL, offsets=doc.ground_offsets())
    assert doc._apply_plane("layers", slice(10, 13), slice(2, 5), np.full((3, 3), 1, doc.layers.dtype),
                            label=SCRIPT_LABEL)
    assert doc._apply_plane("passability", slice(1, 4), slice(8, 11),
                            np.full((3, 3), 128, doc.passability.dtype), label=SCRIPT_LABEL)
    assert doc.move_objects({11: (80.0, 80.0)})
    assert doc.set_field("terrain.layer_lock", {"slot": 1}, 1)
    assert doc.set_sidecar(replace(doc.sidecar, layers=doc.sidecar.layers + (UserLayer("Made"),)),
                           label=SCRIPT_LABEL)
    return doc.replace_type((13,), retype_provider(doc), PROP_C).mapping[13]


def test_a_run_is_one_entry(tmp_path):
    doc = script_map(tmp_path)
    before = content(doc)
    with doc.script_run() as stroke:
        assert doc.script_running and stroke is doc.history.stroke and stroke.label == SCRIPT_LABEL
        write_everything(doc)
    assert not doc.script_running
    assert doc.history.entries() == ((SCRIPT_LABEL,), ())
    after = content(doc)
    assert after != before and doc.dirty
    for _ in range(3):
        assert doc.undo()
        assert full_state(doc) == (before, ((), (SCRIPT_LABEL,)))
        assert doc.redo()
        assert full_state(doc) == (after, ((SCRIPT_LABEL,), ()))


class Custom(BaseException):
    pass


def refused(doc):
    return doc.mirror_half("X", "left", seam=0, renumber=False, provider=None)


@pytest.mark.parametrize("raised", [ValueError("boom"), SystemExit(3), KeyboardInterrupt(), Custom("custom"),
                                    "refusal", "compound"],
                         ids=["ValueError", "SystemExit", "KeyboardInterrupt", "BaseException", "refusal",
                              "compound re-raised"])
def test_any_exception_abandons(tmp_path, raised):
    doc = primed_redo(script_map(tmp_path))
    before = full_state(doc)
    clamps = doc.clamps
    expected = kernel.WriteRefusal if raised in ("refusal", "compound") else type(raised)
    with pytest.raises(expected) as caught:
        with doc.script_run():
            made = write_everything(doc)
            vars(doc)["clamps"] += 4      # around the document's __setattr__ (R29)
            if raised == "refusal":
                refused(doc)            # a refused command, left uncaught
            if raised == "compound":
                try:
                    doc.replace_type((made,), retype_provider(doc), PROP_C)
                except kernel.WriteRefusal as exc:
                    assert str(exc) == "Every target is already PROP_C"
                    raise
            raise raised
    if raised not in ("refusal", "compound"):
        assert caught.value is raised
    assert full_state(doc) == before
    assert doc.history.entries() == ((), ("Primed",))
    assert doc.clamps == clamps
    assert not doc.script_running and doc.history.stroke is None
    # The editor keeps working: the redo entry still redoes.
    assert doc.redo() and doc.history.entries() == (("Primed",), ())


def recorder(doc):
    seen = []
    doc.callbacks.append(lambda d: seen.append(d.change))
    return seen


def test_abandon_notifies_only_what_changed(tmp_path):
    doc = script_map(tmp_path)
    seen = recorder(doc)
    window = (slice(4, 7), slice(5, 8))
    with pytest.raises(ValueError):
        with doc.script_run():
            assert doc._apply_plane("heights", *window, doc.heights[window] + 3, label=SCRIPT_LABEL)
            raise ValueError
    assert len(seen) == 1
    change = seen[0]
    assert change is not FULL and not change.full and not change.stroke_active
    assert "heights" in change.planes
    rows, cols = change.window
    assert rows.start <= 4 and rows.stop >= 7 and cols.start <= 5 and cols.stop >= 8
    # One that wrote nothing sends nothing.
    seen.clear()
    with pytest.raises(ValueError):
        with doc.script_run():
            doc.heights.sum()
            raise ValueError
    assert seen == []


def test_a_failed_run_releases_a_leaked_hold(tmp_path):
    """Hardening: a nested hold that never released (as a second watchdog
    shot landing between held_notifications' increment and its try would
    leave it; simulated here by the bare increment) is put back when the run
    fails, so the abandon is announced and later edits notify again."""
    doc = script_map(tmp_path)
    seen = recorder(doc)
    window = (slice(4, 7), slice(5, 8))
    with pytest.raises(ValueError):
        with doc.script_run():
            assert doc._apply_plane("heights", *window, doc.heights[window] + 3, label=SCRIPT_LABEL)
            doc._held += 1
            raise ValueError
    assert doc._held == 0 and len(seen) == 1
    assert doc._apply_plane("heights", *window, doc.heights[window] + 1, label="Later")
    assert len(seen) == 2


def test_nothing_captured_keeps_redo(tmp_path):
    doc = primed_redo(script_map(tmp_path))
    before = full_state(doc)
    seen = recorder(doc)
    clamps = doc.clamps
    window = (slice(0, 3), slice(0, 3))
    with doc.script_run():
        assert doc.heights.sum() is not None and len(doc.objects) == 3
        # A write of the values already there captures nothing but counts clamps.
        assert doc._apply_plane("heights", *window, doc.heights[window].copy(), label=SCRIPT_LABEL, clamps=3) == 0
        assert doc.history.entries()[1] == ()          # held aside while the run is open
    assert full_state(doc) == before and seen == [] and doc.clamps == clamps
    assert doc.history.entries() == ((), ("Primed",)) and not doc.script_running


def _shape(doc):
    rows, cols = slice(2, 6), slice(3, 9)
    return doc.apply_shape(rows, cols, (doc.heights[rows, cols].astype(np.int32) + 11).astype(np.int16),
                           label="Ramp", offsets=doc.ground_offsets())


def _replace(doc):
    return doc.replace_type((11,), retype_provider(doc), PROP_C).mapping


def _prefab(doc):
    carried = doc.carried_values(11)
    placements = [PrefabPlacement(PROP_C, x, 120.0, 0.0, (0.0, 0.0, 30.0), None, carried) for x in (100.0, 140.0)]
    return doc.place_prefab(retype_provider(doc), placements).ids


def _bounds(doc):
    return doc.set_playable_bounds(((40.0, 20.0), (300.0, 300.0)))


def _slopes(doc):
    # script_map's Clear border band becomes Steep under the rule.
    return doc.reset_slope_passability()[0]


JOINABLE = {"apply_shape": _shape, "replace_type": _replace, "place_prefab": _prefab,
            "set_playable_bounds": _bounds, "reset_slope_passability": _slopes}


@pytest.mark.parametrize("name", list(JOINABLE))
def test_joinable_commands_join(tmp_path, name):
    doc = script_map(tmp_path)
    command = JOINABLE[name]
    before = content(doc)
    with doc.script_run():
        assert command(doc)
    # One label added: the command's own label never reaches the history.
    assert doc.history.entries() == ((SCRIPT_LABEL,), ())
    after = content(doc)
    assert after != before
    for _ in range(3):
        assert doc.undo() and full_state(doc) == (before, ((), (SCRIPT_LABEL,)))
        assert doc.redo() and full_state(doc) == (after, ((SCRIPT_LABEL,), ()))


def _red(doc):
    return np.full((doc.height, doc.width), 100, np.uint8)


# Each refused command, called the way its menu calls it; the arguments past
# the stroke guard are never read.
TRANSFORMS = {
    "Shift": lambda d: d.shift_map(1, 0),
    "Rotate": lambda d: d.rotate_map(90),
    "Resize": lambda d: d.resize_map(1, 1),
    "Convert Water": lambda d: d.convert_water(),
    "Reset Passability": lambda d: d.reset_passability(),
    "load_height_map": lambda d: d.load_height_map(_red(d), 0, 100),
    "recompute_height_map": lambda d: d.recompute_height_map(0, 100),
}
PLAN_BASED = {
    "import_region": lambda d: d.import_region(None, filters={}),
    "plan_path": lambda d: d.plan_path(None, index=0),
    "apply_path": lambda d: d.apply_path(None),
    "mirror_half": refused,
    "replay_from_checkpoint": lambda d: d.replay_from_checkpoint(),
    "compute_shadows": lambda d: d.compute_shadows(),
}
REFUSED = {**{k: (v, TRANSFORM_IN_SCRIPT) for k, v in TRANSFORMS.items()},
           **{k: (v, SCRIPT_REFUSAL) for k, v in PLAN_BASED.items()}}


def test_texts():
    assert SCRIPT_LABEL == "Script"
    assert SCRIPT_REFUSAL == ("This command can't join the script's single undo entry; run it from its menu "
                              "after the script")
    assert TRANSFORM_IN_SCRIPT == ("Whole-map transforms can't run inside a script (they can't join its undo "
                                   "entry); run them as commands from the Tools menu")


@pytest.mark.parametrize("name", list(REFUSED))
def test_refused_inside_a_run(tmp_path, name):
    doc = script_map(tmp_path)
    command, text = REFUSED[name]
    with doc.script_run():
        doc._apply_plane("heights", slice(0, 2), slice(0, 2), doc.heights[0:2, 0:2] + 1, label=SCRIPT_LABEL)
        inside = full_state(doc)
        with pytest.raises(kernel.WriteRefusal) as caught:
            command(doc)
        assert (caught.value.error_class, str(caught.value)) == ("script", text)
        assert full_state(doc) == inside and doc.script_running
    assert doc.history.entries() == ((SCRIPT_LABEL,), ())


def test_save_undo_redo_and_a_nested_run_are_refused(tmp_path):
    """Ruling R22: inside a run, save, undo, redo and a nested run are
    refused by the run guard before they read anything (they used to keep
    their open-stroke errors, which read the script-reachable stroke)."""
    doc = primed_redo(script_map(tmp_path))
    doc.redo(); doc.undo()
    with doc.script_run():
        doc._apply_plane("heights", slice(0, 2), slice(0, 2), doc.heights[0:2, 0:2] + 1, label=SCRIPT_LABEL)
        inside = full_state(doc)
        for method in (doc.save, doc.undo, doc.redo, doc.script_run):
            with pytest.raises(kernel.WriteRefusal) as refused:
                method()
            assert (refused.value.error_class, str(refused.value)) == ("script", SCRIPT_REFUSAL)
        assert doc.script_running and full_state(doc) == inside
    assert not doc.script_running and doc.history.entries() == ((SCRIPT_LABEL,), ())


# Every site that calls _require_no_stroke, with base ac4fbf6's text (Ruling R4).
BASE_TEXTS = {
    "apply_shape": (_shape, "Finish the stroke first"),
    "replace_type": (_replace, "Finish the stroke first"),
    "place_prefab": (_prefab, "Finish the stroke first"),
    "set_playable_bounds": (_bounds, "Finish the stroke first"),
    "reset_slope_passability": (_slopes, "Finish the stroke first"),
    **{name: (command, "Finish the stroke before transforming the map") for name, command in TRANSFORMS.items()},
    "import_region": (PLAN_BASED["import_region"], "Finish the stroke first"),
    "plan_path": (PLAN_BASED["plan_path"], "Finish the stroke first"),
    "apply_path": (PLAN_BASED["apply_path"], "Finish the stroke first"),
    "mirror_half": (refused, "Finish the stroke first"),
    "replay_from_checkpoint": (PLAN_BASED["replay_from_checkpoint"], "Finish the stroke before replaying"),
    "compute_shadows": (PLAN_BASED["compute_shadows"], "Finish the stroke before computing shadows"),
    # New in M12: a run cannot start inside an ordinary stroke.
    "script_run": (lambda d: d.script_run().__enter__(), "Finish the stroke first"),
}


@pytest.mark.parametrize("name", list(BASE_TEXTS))
def test_messages_unchanged_outside_a_run(tmp_path, name):
    doc = script_map(tmp_path)
    command, text = BASE_TEXTS[name]
    doc.begin_stroke("Raise")
    before = full_state(doc)
    with pytest.raises(kernel.WriteRefusal) as caught:
        command(doc)
    assert (caught.value.error_class, str(caught.value)) == (ACTIVE, text)
    assert full_state(doc) == before and not doc.script_running
    doc.history.cancel_stroke()


def test_held_until_the_end(tmp_path):
    doc = script_map(tmp_path)
    seen = recorder(doc)
    with doc.script_run():
        _shape(doc)
        doc._apply_plane("layers", slice(10, 13), slice(2, 5), np.full((3, 3), 1, doc.layers.dtype),
                         label=SCRIPT_LABEL)
        assert doc.move_objects({11: (80.0, 80.0)})
        assert seen == []
    assert len(seen) == 1
    change = seen[0]
    assert not change.full and not change.stroke_active
    assert {"heights", "layers"} <= change.planes and 11 in change.objects


# Ruling R5: a joinable command that fails part-way inside a run is rolled
# back to its own start (grouped's savepoint); the run keeps its other writes.
def _fail_shape(doc, monkeypatch, written):
    def refuse(*args, **kwargs):
        written()
        raise kernel.WriteRefusal("read-only-map", "Objects cannot be seated on this terrain")
    monkeypatch.setattr(doc, "_apply_objects", refuse)
    rows, cols = slice(2, 6), slice(3, 9)
    # With clamps counted, so the savepoint must put the count back too.
    return doc.apply_shape(rows, cols, (doc.heights[rows, cols].astype(np.int32) + 11).astype(np.int16),
                           label="Ramp", offsets=doc.ground_offsets(), clamps=2)


def _fail_carry(command):
    def run(doc, monkeypatch, written):
        def refuse(*args, **kwargs):
            written()
            raise kernel.WriteRefusal("owner", "forced part-way failure")
        monkeypatch.setattr(doc, "_carry", refuse)
        return command(doc)
    return run


def _fail_bounds(doc, monkeypatch, written):
    stage = doc._stage_field
    calls = []

    def second_refuses(op, label):
        calls.append(op)
        if len(calls) == 2:
            written()
            raise kernel.WriteRefusal("bounds-frame", "forced part-way failure")
        return stage(op, label)
    monkeypatch.setattr(doc, "_stage_field", second_refuses)
    # Both corners move, so the max corner crosses script_map's protect region;
    # the up-front rectangle check is not what this case is about.
    monkeypatch.setattr(doc, "_check_bounds_rect", lambda *args, **kwargs: None)
    return doc.set_playable_bounds(((40.0, 20.0), (280.0, 300.0)))      # both corners change


PART_WAY = {"apply_shape": _fail_shape, "replace_type": _fail_carry(_replace),
            "place_prefab": _fail_carry(_prefab), "set_playable_bounds": _fail_bounds}


@pytest.mark.parametrize("name", list(PART_WAY))
def test_a_joinable_failing_part_way_is_rolled_back(tmp_path, monkeypatch, name):
    doc = script_map(tmp_path)
    before = content(doc)
    reached = []
    with doc.script_run():
        doc._apply_plane("layers", slice(10, 13), slice(2, 5), np.full((3, 3), 1, doc.layers.dtype),
                         label=SCRIPT_LABEL)
        earlier, clamps = content(doc), doc.clamps

        def written():
            reached.append(content(doc) != earlier)     # the command had written something
        with pytest.raises(kernel.WriteRefusal, match="Objects cannot be seated|forced part-way"):
            PART_WAY[name](doc, monkeypatch, written)
        assert reached == [True]
        assert content(doc) == earlier and doc.clamps == clamps
        monkeypatch.undo()
    assert doc.history.entries() == ((SCRIPT_LABEL,), ())
    after = content(doc)
    unlabelled = lambda state: (state[0][0], *state[0][2:], *state[1:])      # noqa: E731
    assert unlabelled(after) == unlabelled(earlier)      # only the earlier write was kept
    for _ in range(2):
        assert doc.undo() and full_state(doc) == (before, ((), (SCRIPT_LABEL,)))
        assert doc.redo() and full_state(doc) == (after, ((SCRIPT_LABEL,), ()))


def _edit(doc):
    assert doc._apply_plane("layers", slice(10, 13), slice(2, 5), np.full((3, 3), 1, doc.layers.dtype),
                            label=SCRIPT_LABEL)


def _caught(doc, monkeypatch, name):
    with pytest.raises(kernel.WriteRefusal):
        PART_WAY[name](doc, monkeypatch, lambda: None)
    monkeypatch.undo()


def _write_back(doc, saved):
    assert doc._apply_plane("layers", slice(10, 13), slice(2, 5), saved, label=SCRIPT_LABEL)


# (steps, an entry kept, Redo kept): M13 verification criteria, Review Focus 3.
CAUGHT_RUNS = {
    "only the caught failure": (("caught",), False, True),
    "an edit, then the caught failure": (("edit", "caught"), True, False),
    "the caught failure, then an edit": (("caught", "edit"), True, False),
    "an edit, the caught failure, the edit written back": (("edit", "caught", "back"), False, False),
}


@pytest.mark.parametrize("name", list(PART_WAY))
@pytest.mark.parametrize("case", list(CAUGHT_RUNS))
def test_a_caught_rolled_back_group_keeps_redo(tmp_path, monkeypatch, case, name):
    """M13 verification criteria: a joinable command that fails part-way and is caught is
    rolled back to its own start (R5) and no longer counts as touched, so a
    run whose only change it was ends with no entry and the Redo list kept,
    as a failed edit in the editor does; real edits around it still decide."""
    doc = primed_redo(script_map(tmp_path))
    steps, entry, redo = CAUGHT_RUNS[case]
    before = full_state(doc)
    saved = doc.layers[10:13, 2:5].copy()
    with doc.script_run():
        for step in steps:
            if step == "edit":
                _edit(doc)
            elif step == "back":
                _write_back(doc, saved)
            else:
                _caught(doc, monkeypatch, name)
    undo, redo_stack = doc.history.entries()
    assert (undo == (SCRIPT_LABEL,)) is entry
    assert (redo_stack == ("Primed",)) is redo
    if not entry:
        assert content(doc) == before[0]
    if redo:
        assert full_state(doc) == before and doc._run_verdict == ""


def test_grouped_outside_a_run_is_unchanged(tmp_path):
    """Outside a run, a group joining an open stroke keeps a failure's writes
    for the stroke's owner to cancel (no savepoint), as before M12."""
    doc = script_map(tmp_path)
    doc.begin_stroke("Raise")
    window = (slice(0, 2), slice(0, 2))
    with pytest.raises(ValueError):
        with doc.grouped("Inner"):
            doc._apply_plane("heights", *window, doc.heights[window] + 1, label="Inner")
            written = doc.heights[window].copy()
            raise ValueError
    assert np.array_equal(doc.heights[window], written) and doc.history.stroke is not None
    doc.history.cancel_stroke()


# Ruling R18 at the document's level (no runner, no PlaneGuard): script_run's
# own end check, History's capture check, and snapshots from the owned record.
REPLACED_OBJECTS = "The script replaced doc.objects directly; change it through the document's methods"


def test_script_run_checks_provenance_at_its_end(tmp_path):
    doc = primed_redo(script_map(tmp_path))
    before = full_state(doc)
    with pytest.raises(ScriptDirectWrite, match="replaced doc.objects"):
        with doc.script_run():
            doc._apply_plane("layers", slice(10, 13), slice(2, 5), np.full((3, 3), 1, doc.layers.dtype),
                             label=SCRIPT_LABEL)
            vars(doc)["objects"] = ()     # around the document's __setattr__ (R29)
    assert full_state(doc) == before and doc.history.entries() == ((), ("Primed",))


@pytest.mark.parametrize("capture", ["capture_objects", "capture"])
def test_history_checks_provenance_before_a_capture(tmp_path, capture):
    """A capture outside the document's owned operations still checks first."""
    doc = primed_redo(script_map(tmp_path))
    before = full_state(doc)
    with pytest.raises(ScriptDirectWrite, match="replaced doc.objects"):
        with doc.script_run():
            vars(doc)["objects"] = ()     # around the document's __setattr__ (R29)
            if capture == "capture":
                doc.history.capture("heights", slice(0, 2), slice(0, 2))
            else:
                doc.history.capture_objects()
            raise AssertionError("captured")
    assert full_state(doc) == before


def test_a_snapshot_reads_the_owned_record(tmp_path):
    """Inside a run a snapshot never takes a live value the document did not produce."""
    doc = script_map(tmp_path)
    owned = doc.objects
    with pytest.raises(ValueError):
        with doc.script_run():
            vars(doc)["objects"] = ()     # around the document's __setattr__ (R29)
            assert doc._object_snapshot()[1] is owned
            raise ValueError
    assert doc.objects is owned


# Ruling R20 at the document level: outside a run stroke control is unchanged;
# inside one, a cancel or abandon that got past the guard (simulated here by
# setting script_run's own token) still restores through the owned record,
# never writing into the read-only live planes.

def test_stroke_control_outside_a_run_is_unchanged(tmp_path):
    doc = primed_redo(script_map(tmp_path))
    start = full_state(doc)
    for close in (doc.history.cancel_stroke, doc.history.abandon_stroke):
        doc.begin_stroke("Raise")
        doc._apply_plane("heights", slice(0, 2), slice(0, 2), doc.heights[0:2, 0:2] + 1, label="Raise")
        assert close() and full_state(doc) == start
    doc.history.begin_stroke("Raise")
    doc._apply_plane("heights", slice(0, 2), slice(0, 2), doc.heights[0:2, 0:2] + 1, label="Raise")
    assert doc.end_stroke() and doc.history.entries()[0][-1] == "Raise"


@pytest.mark.parametrize("close", ["cancel_stroke", "abandon_stroke"])
def test_a_restore_in_a_run_goes_through_the_owned_record(tmp_path, close):
    doc = primed_redo(script_map(tmp_path))
    start = full_state(doc)
    heights = doc.heights
    with pytest.raises(RuntimeError, match="^out$"):
        with doc.script_run():
            assert doc._apply_plane("heights", slice(0, 2), slice(0, 2),
                                    (doc.heights[0:2, 0:2].astype(np.int32) + 7).astype(np.int16),
                                    label=SCRIPT_LABEL)
            assert not heights.flags.writeable
            # As if script_run had issued this one call (the token, R23).
            doc._run_issued = getattr(History, close)
            try:
                assert getattr(doc.history, close)()
            finally:
                doc._run_issued = None
            assert doc.heights is heights and not heights.flags.writeable
            # The planes are the owned record again; only the stroke the run
            # opened is gone from the history, which R21 names (and the
            # failure path abandons the run's own stroke anyway).
            assert doc._check_provenance() == ATTRIBUTE_REPLACED.format(name="history.stroke")
            assert full_state(doc)[0] == start[0]
            raise RuntimeError("out")
    assert full_state(doc) == start and doc.heights is heights and heights.flags.writeable


# Ruling R22: one allowlist (document.RUN_ADMITTED) owns what a script run
# admits on MapDocument and History; every other public entry point is
# refused during a run, before argument binding and before it reads or
# touches anything. The refused set is pinned here, so a new public method
# must be either admitted (listed) or seen refused by this walk.
EXPECTED_REFUSED = {
    MapDocument: {
        "adopt_owned", "apply_path", "autosave_job", "begin_stroke", "compute_shadows", "convert_water",
        "end_stroke", "from_bytes", "held_notifications", "import_region", "load_height_map", "mirror_half",
        "new", "next_gesture", "open", "plan_path", "recompute_height_map", "recover", "redeliver", "redo",
        "replay_from_checkpoint", "reset_passability", "resize_map", "rotate_map", "save", "save_copy",
        "script_run", "settle_replay_base", "shift_map", "undo", "verification_check", "verify_now",
    },
    History: {"abandon_stroke", "begin_stroke", "cancel_stroke", "end_stroke", "last_restored", "redo",
              "relabel_newest", "release_dropped", "undo"},
}
TRANSFORM_NAMES = {"convert_water", "load_height_map", "recompute_height_map", "reset_passability", "resize_map",
                   "rotate_map", "shift_map"}


def public_entry_points(cls):
    """Every public method, property, classmethod and staticmethod of ``cls``
    (class constants are data, not entry points)."""
    import types
    kinds = (types.FunctionType, property, classmethod, staticmethod)
    return {name: value for name, value in vars(cls).items() if not name.startswith("_") and isinstance(value, kinds)}


def _stacks(doc):
    return tuple(map(id, doc.history._undo)), tuple(map(id, doc.history._redo))


def _files(path):
    return {p: (p.stat().st_size, p.stat().st_mtime_ns) for p in path.rglob("*") if p.is_file()}


def _enter(cls, holder, name, value):
    """Reach the entry point with no arguments (the guard comes first)."""
    if isinstance(value, property):
        return getattr(holder, name)
    if isinstance(value, (classmethod, staticmethod)):
        return getattr(cls, name)()
    return getattr(holder, name)()


@pytest.mark.parametrize("cls", [MapDocument, History], ids=lambda c: c.__name__)
def test_the_allowlist_partitions_the_public_entry_points(cls):
    members = public_entry_points(cls)
    admitted = RUN_ADMITTED[cls.__name__]
    assert admitted <= set(members), sorted(admitted - set(members))     # no stale entry
    assert set(members) - admitted == EXPECTED_REFUSED[cls]
    for name, value in members.items():
        inner = value.fget if isinstance(value, property) else getattr(value, "__func__", value)
        # Admitted entry points are the plain functions (the editor path pays nothing).
        assert getattr(inner, "__run_guarded__", False) == (name not in admitted), name


def test_every_entry_point_a_run_does_not_admit_is_refused(tmp_path, monkeypatch):
    doc = primed_redo(script_map(tmp_path))
    calls = []
    real_stage, real_install = MapDocument._stage_with_base, kernel.install_document

    def stage(self, *args, **kwargs):
        calls.append("stage")
        return real_stage(self, *args, **kwargs)

    def install(*args, **kwargs):
        calls.append("install")
        return real_install(*args, **kwargs)
    monkeypatch.setattr(MapDocument, "_stage_with_base", stage)
    monkeypatch.setattr(kernel, "install_document", install)
    start, start_stacks, disk = full_state(doc), _stacks(doc), _files(tmp_path)
    walked = []
    with pytest.raises(RuntimeError, match="^out$"):
        with doc.script_run():
            doc._apply_plane("heights", slice(0, 2), slice(0, 2), doc.heights[0:2, 0:2] + 1, label=SCRIPT_LABEL)
            inside, held, stroke, history = full_state(doc), _stacks(doc), doc.history.stroke, doc.history
            for cls, holder in ((MapDocument, doc), (History, doc.history)):
                for name, value in sorted(public_entry_points(cls).items()):
                    if name in RUN_ADMITTED[cls.__name__]:
                        continue
                    with pytest.raises(kernel.WriteRefusal) as refused:
                        _enter(cls, holder, name, value)
                    text = TRANSFORM_IN_SCRIPT if name in TRANSFORM_NAMES else SCRIPT_REFUSAL
                    assert (refused.value.error_class, str(refused.value)) == ("script", text), name
                    assert full_state(doc) == inside and _stacks(doc) == held, name
                    assert doc.history is history and doc.history.stroke is stroke, name
                    assert _files(tmp_path) == disk and not calls, name
                    walked.append((cls, name))
            # Construction and re-initialisation are refused too (a fresh
            # history over the document, or the document reset in place).
            for construct in (lambda: doc.__init__(None), lambda: doc.history.__init__(doc),
                              lambda: MapDocument(None), lambda: History(doc)):
                with pytest.raises(kernel.WriteRefusal):
                    construct()
                assert full_state(doc) == inside and _stacks(doc) == held
            raise RuntimeError("out")
    assert {name for cls, name in walked if cls is MapDocument} == EXPECTED_REFUSED[MapDocument]
    assert {name for cls, name in walked if cls is History} == EXPECTED_REFUSED[History]
    assert full_state(doc) == start and _stacks(doc) == start_stacks and _files(tmp_path) == disk and not calls
    assert doc.redo()


def test_the_guard_is_not_bound_to_the_running_thread(tmp_path):
    """The run flag is the document's: a thread the script starts is refused too."""
    import threading
    doc = primed_redo(script_map(tmp_path))
    start, held = full_state(doc), _stacks(doc)
    caught = []

    def undo():
        try:
            doc.history.stroke = None
            doc.undo()
        except BaseException as exc:    # noqa: BLE001
            caught.append(exc)
    with pytest.raises(RuntimeError, match="^out$"):
        with doc.script_run():
            thread = threading.Thread(target=undo)
            thread.start()
            thread.join()
            raise RuntimeError("out")
    assert len(caught) == 1 and isinstance(caught[0], kernel.WriteRefusal), caught
    assert full_state(doc) == start and _stacks(doc) == held


def test_the_history_document_is_read_only(tmp_path):
    """The history's guard reads its document's run flag, so the document a
    history serves cannot be swapped (a public attribute would let a script
    point it at an object outside the run)."""
    doc = script_map(tmp_path)
    with pytest.raises(AttributeError):
        doc.history.document = object()
    assert doc.history.document is doc


def test_outside_a_run_the_guarded_entry_points_work(tmp_path):
    """The positive control: outside a run, undo, redo, stroke control, the
    held notifications and a save behave as before."""
    doc = primed_redo(script_map(tmp_path))
    assert doc.redo() and doc.undo()
    with doc.held_notifications():
        doc.begin_stroke("Raise")
        doc._apply_plane("heights", slice(0, 2), slice(0, 2), doc.heights[0:2, 0:2] + 1, label="Raise")
        assert doc.end_stroke()
    assert doc.history.entries()[0][-1] == "Raise"
    assert doc.save().written
    assert doc.history.release_dropped() >= 0


@pytest.mark.parametrize("cls", [MapDocument, History], ids=lambda c: c.__name__)
def test_no_refused_entry_point_exposes_its_original(cls):
    """Ruling R25 (a): a refused entry point's wrapper carries the name and
    the docstring only, never ``__wrapped__`` (the unguarded function)."""
    guarded = []
    for name, value in public_entry_points(cls).items():
        if name in RUN_ADMITTED[cls.__name__]:
            continue
        parts = ((value.fget, value.fset) if isinstance(value, property)
                 else (getattr(value, "__func__", value),))
        guarded += [(name, part) for part in parts if part is not None]
    guarded.append(("__init__", cls.__init__))
    assert len(guarded) > len(EXPECTED_REFUSED[cls])
    for name, wrapper in guarded:
        assert wrapper.__run_guarded__, name
        assert not hasattr(wrapper, "__wrapped__"), name
        assert wrapper.__qualname__ == f"{cls.__name__}.{wrapper.__name__}", name
        assert wrapper.__module__ == cls.__module__, name
