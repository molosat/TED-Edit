"""RT3 verification fails closed: absence of evidence is never "verified".

Regressions for the review of 686dbbf (both let a save reach the installer
with no whole-file check): the read cache evicting a staged tree between
its publication and the check's creation, and a concurrent failure landing
between ``after_edit``'s reads of its parent. Then a randomised
interleaving of edits, undo, redo, worker checks, cache churn and saves
against an independent taint oracle: a save never installs bytes spliced
from bytes the kernel's whole-file check rejects."""
import random
import sys
import threading

import pytest

from editing_helpers import object_map
from tededit import kernel, verify
from tededit.document import UNVERIFIED, MapDocument, SaveRefused
from test_realtime_verify import Verifications, nudge, saved


@pytest.fixture
def checks(monkeypatch):
    fake = Verifications(kernel.verify_full)
    monkeypatch.setattr(kernel, "verify_full", fake)
    return fake


class Installs(list):
    """kernel.install_document calls once ``armed`` (recorded, not written);
    before that (the test's own setup saves) the real installer."""
    armed = False


@pytest.fixture
def installs(monkeypatch):
    calls, real = Installs(), kernel.install_document

    def install(path, staged, **kwargs):
        if not calls.armed:
            return real(path, staged, **kwargs)
        calls.append(staged)
    monkeypatch.setattr(kernel, "install_document", install)
    return calls


@pytest.fixture
def full_path_deletes(monkeypatch):
    """Object deletes take the kernel's full path: a fresh parse of the
    written bytes, nothing deferred. RT3's kernel staged every length change
    so, and a kernel with local staging for length changes (RT5) still does
    for any script it cannot prove locally; these tests need such a step
    beside local ones, whichever kernel runs them."""
    apply = kernel._apply_edits
    edit = kernel.import_kernel_module("ted_edit")

    def full_for_deletes(before, tree, edits, kind):
        if any(isinstance(item, edit.DeleteObject) for item in edits):
            with kernel.full_verification():
                return apply(before, tree, edits, kind)
        return apply(before, tree, edits, kind)
    monkeypatch.setattr(kernel, "_apply_edits", full_for_deletes)


def opened(tmp_path, installs, **kwargs):
    doc = saved(tmp_path, object_map(**kwargs))
    installs.armed = True
    return doc


def churn_cache(count=6):
    """Read-only parses of distinct byte identities: the bounded read cache
    (4 entries) drops every tree it held."""
    base = object_map().preview_bytes
    for i in range(count):
        kernel.parse_readonly(bytes(bytearray(base)))


# --- P1-1: eviction between publication and check creation -----------------

@pytest.mark.parametrize("fails", [False, True])
def test_cache_eviction_while_an_edit_is_adopted_keeps_its_check(tmp_path, checks, installs,
                                                                 monkeypatch, fails):
    doc = opened(tmp_path, installs)
    roster = kernel.incremental_object_roster

    def evicting(staged, previous, operations):
        churn_cache()          # between staging and the end of adoption
        return roster(staged, previous, operations)
    monkeypatch.setattr(kernel, "incremental_object_roster", evicting)
    nudge(doc, 11)
    assert doc.verification == verify.PENDING
    staged = doc.preview_bytes
    if fails:
        checks.fail(staged)
        with pytest.raises(SaveRefused) as refusal:
            doc.save(backup=False)
        assert refusal.value.error_class == UNVERIFIED and installs == []
        return
    doc.save(backup=False)
    assert [after for after, _ in checks.calls] == [staged] and installs == [staged]


def test_cache_eviction_inside_a_multi_step_staging_keeps_every_debt(tmp_path, checks, installs,
                                                                     monkeypatch):
    """The staging call's own steps: the tree a local step returns is pinned
    before the next step runs, whatever the cache does in between."""
    doc = opened(tmp_path, installs)
    apply = kernel._apply_edits

    def evicting(*args):
        result = apply(*args)
        churn_cache()
        return result
    monkeypatch.setattr(kernel, "_apply_edits", evicting)
    nudge(doc, 11)
    assert doc.verification == verify.PENDING and doc.verification_check.tree is not None
    checks.fail(doc.preview_bytes)
    with pytest.raises(SaveRefused):
        doc.save(backup=False)
    assert installs == []


# --- P1-2: a concurrent failure between the reads of a parent ----------------

def _inject_during_after_edit(event_index, inject):
    """Run ``inject`` on another thread at the ``event_index``-th line
    after_edit executes (and in the frames it calls in verify.py), waiting
    briefly for it: a failure landing at that point of the reads."""
    state = {"events": 0, "thread": None}
    code_file = verify.__file__

    def local(frame, event, arg):
        if event == "line" and state["thread"] is None:
            state["events"] += 1
            if state["events"] == event_index:
                worker = threading.Thread(target=inject)
                state["thread"] = worker
                worker.start()
                worker.join(0.5)        # it may need a lock this frame holds
        return local

    def tracer(frame, event, arg):
        if frame.f_code.co_filename == code_file:
            return local
        return None
    return state, tracer


def _move_then_delete(doc):
    nudge(doc, 11)                                   # local: owes its own check
    doc.delete_objects([13])                         # full path, planned on the pending tree


@pytest.mark.parametrize("event_index", range(1, 25))
def test_a_failure_landing_inside_after_edit_still_blocks_the_save(tmp_path, checks, installs, event_index,
                                                                   full_path_deletes):
    doc = opened(tmp_path, installs)
    _move_then_delete(doc)
    moved = doc.verification_check.inherited[0]
    parent = doc.verification_check
    checks.fail(moved.data)
    state, tracer = _inject_during_after_edit(event_index, parent.ensure)
    sys.settrace(tracer)
    try:
        doc.delete_objects([14])                     # another full-path edit on the parent
    finally:
        sys.settrace(None)
    if state["thread"] is not None:
        state["thread"].join(5)
    with pytest.raises(SaveRefused) as refusal:
        doc.save(backup=False)
    assert refusal.value.error_class == UNVERIFIED and installs == []
    assert doc.verification == verify.FAILED and parent.state == verify.FAILED
    # Failure is recorded on top of the obligations; they are never cleared.
    assert parent.inherited == (moved,)


def test_a_child_of_a_parent_that_fails_later_is_failed(tmp_path, checks, installs, full_path_deletes):
    doc = opened(tmp_path, installs)
    _move_then_delete(doc)
    parent = doc.verification_check
    doc.delete_objects([14])
    child = doc.verification_check
    checks.fail(parent.inherited[0].data)
    assert parent.ensure() == verify.FAILED          # e.g. the idle verifier, after the child exists
    assert child.ensure() == verify.FAILED and not child.verified
    with pytest.raises(SaveRefused):
        doc.save(backup=False)
    assert installs == []


# --- every branch defaults to unverified --------------------------------------

def test_an_unknown_state_is_verified_only_by_a_replay(tmp_path, checks):
    doc = saved(tmp_path, object_map())
    nudge(doc, 11)
    staged = doc.preview_bytes
    replays = []

    def replay(result):
        def run():
            replays.append(result)
            return result
        return run
    unknown = verify.PreviewCheck.after_edit(None, staged, None, replay(staged))
    assert unknown.pending and unknown.tree is None
    assert unknown.ensure() == verify.VERIFIED and unknown.proof == verify.REPLAY and replays
    other = verify.PreviewCheck.after_edit(None, staged, None, replay(b"different bytes"))
    assert other.ensure() == verify.FAILED and not other.verified
    with pytest.raises(ValueError):
        verify.PreviewCheck.after_edit(None, staged, None)


def test_a_deferred_tree_nobody_collected_makes_the_state_unknown(tmp_path):
    doc = saved(tmp_path, object_map())
    nudge(doc, 11)
    staged = doc.preview_bytes
    # Debts that do not account for a deferred tree the kernel holds for these bytes.
    unknown = verify.PreviewCheck.after_edit(None, staged, [], lambda: staged)
    assert unknown.debt is None and unknown.replay is not None


def test_a_check_with_no_evidence_route_fails():
    check = verify.PreviewCheck(b"bytes")
    assert check.ensure() == verify.FAILED and "no verification evidence" in check.error


def test_the_local_path_needs_a_collector(monkeypatch):
    """Outside kernel.deferred_staging nothing is staged locally, so no
    deferred check can exist without an owner."""
    doc = object_map()
    edit = kernel.import_kernel_module("ted_edit")
    modes = []
    original = edit.apply_edits

    def recorded(*args, **kwargs):
        modes.append(kwargs.get("verify", "full"))
        return original(*args, **kwargs)
    recorded.__signature__ = __import__("inspect").signature(original)
    monkeypatch.setattr(edit, "apply_edits", recorded)
    source = doc.preview_bytes
    nudge(doc, 11)
    assert modes == ["local"]
    staged = kernel.stage_object_operations(source, doc.pending_operations)
    assert modes == ["local", "full"] and kernel.deferred_tree(staged) is None


# --- randomised interleavings --------------------------------------------------

class Taint:
    """Independent oracle: which bytes a save must not write.

    A local staging may be corrupt: its bytes and its tree disagree, which
    the fake verify_full rejects. Corruption flows to every descendant, with
    one exception, the subsumption rule: a local child staged on a pending
    local parent's tree cleans that parent's own corruption for the child
    (the child's whole-file check decides its bytes); taint the parent
    inherited from further up still flows."""

    def __init__(self, rng, checks, monkeypatch):
        # Strong references throughout: no id is reused while it is looked up.
        self.parent, self.corrupt, self.rng = {}, {}, rng
        staging = kernel.stage_object_operations

        def staged(before, operations):
            on_local_pair = kernel.deferred_tree(before) is not None
            after = staging(before, operations)
            if after is not before:
                local = kernel.deferred_tree(after) is not None
                self.parent[id(after)] = (after, before, local and on_local_pair)
                # Only a local staging can be wrong without its own gates noticing.
                if local and self.rng.random() < .25:
                    self.corrupt[id(after)] = after
                    checks.fail(after)
            return after
        monkeypatch.setattr(kernel, "stage_object_operations", staged)

    def tainted(self, raw, subsumption=True):
        """Whether a save of ``raw`` must be refused; without
        ``subsumption``, whether any pair it descends from was corrupt (the
        most a save can be refused for)."""
        own_cleaned = False
        while raw is not None:
            if not own_cleaned and self.corrupt.get(id(raw)) is raw:
                return True
            entry = self.parent.get(id(raw))
            if entry is None or entry[0] is not raw:
                return False
            raw, own_cleaned = entry[1], entry[2] and subsumption
        return False


@pytest.mark.parametrize("seed,actions", [*((seed, 30) for seed in range(12)),
                                           *((seed, 150) for seed in range(100, 106))])
def test_randomised_interleavings_never_save_unverified_bytes(tmp_path, checks, monkeypatch, seed, actions):
    rng = random.Random(seed)
    doc = saved(tmp_path, object_map(count=10))
    taint = Taint(rng, checks, monkeypatch)
    installed = []
    install = kernel.install_document

    violations, refusals = [], []

    def guarded(path, staged, **kwargs):
        check = doc.verification_check
        if taint.tainted(staged) or not (check is None or check.state == verify.VERIFIED):
            violations.append(staged)       # the save path would wrap a raise here
        installed.append(staged)
        return install(path, staged, **kwargs)
    monkeypatch.setattr(kernel, "install_document", guarded)
    roster = kernel.incremental_object_roster

    def churning(staged, previous, operations):
        if rng.random() < .3:
            churn_cache()
        return roster(staged, previous, operations)
    monkeypatch.setattr(kernel, "incremental_object_roster", churning)

    stop = threading.Event()
    errors = []

    def worker():
        while not stop.is_set():
            check = doc.verification_check
            try:
                if check is not None:
                    check.ensure()
            except Exception as exc:            # pragma: no cover - reported below
                errors.append(exc)
            stop.wait(0.0005)
    interval = sys.getswitchinterval()
    sys.setswitchinterval(1e-5)
    thread = threading.Thread(target=worker)
    thread.start()
    try:
        ids = [obj.objectid for obj in doc.objects]
        for _ in range(actions):
            roll = rng.random()
            live = [oid for oid in ids if doc.object_occurrences().get(oid)]
            try:
                if roll < .12 and doc.can_undo:
                    doc.undo()
                elif roll < .2 and doc.can_redo:
                    doc.redo()
                elif roll < .45:
                    oid = rng.choice(live)
                    obj = doc.object(oid)
                    doc.move_object(oid, obj.position[0] + rng.uniform(-9, 9), obj.position[1] + rng.uniform(-9, 9))
                elif roll < .6:
                    doc.rotate_objects({rng.choice(live): rng.uniform(-3, 3)})
                elif roll < .7 and len(live) > 4:
                    doc.delete_objects([rng.choice(live)])
                elif roll < .9:
                    try:
                        doc.save(backup=False)
                    except SaveRefused as exc:
                        assert exc.error_class in (UNVERIFIED, "source-changed")
                        if exc.error_class == UNVERIFIED:
                            # Refused only for a corrupt pair it descends from.
                            assert taint.tainted(doc.preview_bytes, subsumption=False)
                            refusals.append(exc)
                        if rng.random() < .5:
                            doc.replay_from_checkpoint()
                else:
                    try:
                        doc.autosave_job()()
                    except SaveRefused as exc:
                        assert exc.error_class == UNVERIFIED
                        assert taint.tainted(doc.preview_bytes, subsumption=False)
            except kernel.WriteRefusal:
                pass
    finally:
        stop.set()
        thread.join(10)
        sys.setswitchinterval(interval)
    assert not errors
    assert not violations, f"{len(violations)} of {len(installed)} saves installed unverified bytes"


# --- unbounded chains --------------------------------------------------------

def _full_path_chain(length, leaf_bytes, replayed):
    """``length`` full-path pairs, each staged on the one before it (no
    debts collected, so each owes its parent), above a leaf whose state was
    unknown and which a replay proves when it rebuilds ``replayed``."""
    check = verify.PreviewCheck.after_edit(None, leaf_bytes, None, lambda: replayed)
    for i in range(length):
        check = verify.PreviewCheck.after_edit(check, b"pair %d" % i, [])
    assert check.debt is None and len(check.inherited) == 1
    return check


@pytest.mark.parametrize("passes", [True, False])
def test_a_chain_longer_than_the_recursion_limit_saves_or_refuses_cleanly(tmp_path, checks, installs, passes):
    doc = opened(tmp_path, installs)
    nudge(doc, 11)
    staged = doc.preview_bytes
    leaf = b"leaf bytes"
    chain = _full_path_chain(5 * sys.getrecursionlimit(), leaf, leaf if passes else b"other bytes")
    # The nudge, as if staged on the far end of that chain.
    doc._check = verify.PreviewCheck(staged, doc._check.debt, (chain,))
    if passes:
        doc.save(backup=False)
        assert installs == [staged] and doc.verification == verify.VERIFIED
        assert [after for after, _ in checks.calls] == [staged]
        return
    with pytest.raises(SaveRefused) as refusal:
        doc.save(backup=False)
    message = str(refusal.value)
    assert refusal.value.error_class == UNVERIFIED and installs == []
    assert "produced different bytes" in message and "earlier edit this one depends on" in message
    assert doc.verify_now() == verify.FAILED and doc.verification_check.cause.data == leaf
    assert checks.calls == []                          # the nudge's own check never ran
    with pytest.raises(SaveRefused) as autosave:
        doc.autosave_job()()
    assert autosave.value.error_class == UNVERIFIED


def test_a_long_chain_checked_on_two_threads_at_once_runs_each_check_once():
    leaf, replays = b"leaf bytes", []

    def replay():
        replays.append(1)
        return leaf
    chain = verify.PreviewCheck.after_edit(None, leaf, None, replay)
    for i in range(2 * sys.getrecursionlimit()):
        chain = verify.PreviewCheck.after_edit(chain, b"pair %d" % i, [])
    states = []

    def run():
        states.append(chain.ensure())
    threads = [threading.Thread(target=run) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(30)
    assert states == [verify.VERIFIED] * 2 and replays == [1] and chain.verified


# --- a proof is required ---------------------------------------------------------

def _marked_verified_without_proof(check):
    with verify._state:              # a bug elsewhere: the state without its evidence
        check.state = verify.VERIFIED
    return check


def test_a_check_marked_verified_without_a_proof_does_not_save(tmp_path, checks, installs):
    doc = opened(tmp_path, installs)
    nudge(doc, 11)
    _marked_verified_without_proof(doc.verification_check)
    with pytest.raises(SaveRefused) as refusal:
        doc.save(backup=False)
    assert refusal.value.error_class == UNVERIFIED and installs == []
    assert "without a recorded proof" in str(refusal.value)
    with pytest.raises(SaveRefused):
        doc.autosave_job()()


def test_an_obligation_marked_verified_without_a_proof_fails_its_dependants():
    bogus = _marked_verified_without_proof(verify.PreviewCheck(b"parent"))
    child = verify.PreviewCheck(b"child", None, (bogus,))
    assert child.ensure() == verify.FAILED and not child.verified and child.cause is bogus


# --- nested staging blocks -------------------------------------------------------

def _move(doc, objectid, batch, d=10.):
    x, y, z = doc.object(objectid).position
    return kernel.ObjectOperation("move", objectid, (x + d, y + d, z), batch=batch)


def test_nested_staging_blocks_keep_only_what_succeeded():
    doc = object_map()
    source = doc.preview_bytes
    with kernel.deferred_staging() as outer:
        first = kernel.stage_object_operations(source, [_move(doc, 11, 1)])
        with pytest.raises(RuntimeError):
            with kernel.deferred_staging() as inner:
                dropped = kernel.stage_object_operations(first, [_move(doc, 12, 2)])
                assert len(inner) == 1 and inner[0].data is dropped
                raise RuntimeError("a refusal after the inner staging")
        with kernel.deferred_staging() as kept:
            second = kernel.stage_object_operations(first, [_move(doc, 13, 3)])
        assert len(kept) == 1
    assert [debt.data for debt in outer] == [first, second]
    del inner
    churn_cache()
    # The dropped pair's pin went with its record; the kept ones are pinned still.
    assert kernel.deferred_tree(dropped) is None
    assert kernel.deferred_tree(first) is not None and kernel.deferred_tree(second) is not None


def test_a_failing_outer_staging_block_releases_every_pin():
    doc = object_map()
    source = doc.preview_bytes
    with pytest.raises(RuntimeError):
        with kernel.deferred_staging():
            first = kernel.stage_object_operations(source, [_move(doc, 11, 1)])
            with kernel.deferred_staging():
                second = kernel.stage_object_operations(first, [_move(doc, 12, 2)])
            raise RuntimeError("a refusal at the end of the outer staging")
    churn_cache()
    assert kernel.deferred_tree(first) is None and kernel.deferred_tree(second) is None


def test_a_refusal_after_staging_leaves_the_document_and_its_check_alone(tmp_path, checks, installs,
                                                                      monkeypatch):
    doc = opened(tmp_path, installs)
    nudge(doc, 11)
    before, check = doc.preview_bytes, doc.verification_check
    roster, refused = kernel.incremental_object_roster, []

    def refusing(staged, previous, operations):
        refused.append(staged)
        raise kernel.WriteRefusal("test", "refused after the staging")
    monkeypatch.setattr(kernel, "incremental_object_roster", refusing)
    with pytest.raises(kernel.WriteRefusal):
        nudge(doc, 12)
    assert doc.preview_bytes is before and doc.verification_check is check
    monkeypatch.setattr(kernel, "incremental_object_roster", roster)
    churn_cache()
    # The refused pair's record (and pin) went with the adoption; the document's stands.
    assert kernel.deferred_tree(refused[0]) is None and kernel.deferred_tree(before) is not None
    checks.fail(before)
    with pytest.raises(SaveRefused):
        doc.save(backup=False)
    assert installs == []


# --- genuinely multi-step staging -------------------------------------------------

def _evicting_between_steps(monkeypatch):
    apply = kernel._apply_edits

    def evicting(*args):
        result = apply(*args)
        churn_cache()
        return result
    monkeypatch.setattr(kernel, "_apply_edits", evicting)


@pytest.mark.parametrize("first_fails", [False, True])
def test_a_local_chain_inside_one_staging_owes_one_check(checks, monkeypatch, first_fails):
    doc = object_map()
    _evicting_between_steps(monkeypatch)
    source = doc.preview_bytes
    operations = [_move(doc, 11, 1), _move(doc, 12, 2), _move(doc, 13, 3)]
    with kernel.deferred_staging() as debts:
        staged = kernel.stage_object_operations(source, operations)
    assert len(debts) == 3 and debts[-1].data is staged
    assert debts[1].planned_on is debts[0] and debts[2].planned_on is debts[1]
    check = verify.PreviewCheck.after_edit(None, staged, debts, lambda: staged)
    assert check.debt is debts[-1] and check.inherited == ()
    if first_fails:
        checks.fail(debts[0].data)       # spliced over by the later steps, whose check covers the file
    assert check.ensure() == verify.VERIFIED and check.proof == verify.OWN_CHECK
    assert [after for after, _ in checks.calls] == [staged]


@pytest.mark.parametrize("fails", [None, "first", "last"])
def test_a_full_path_step_inside_one_staging_keeps_the_earlier_step_owed(checks, monkeypatch, fails,
                                                                        full_path_deletes):
    doc = object_map()
    _evicting_between_steps(monkeypatch)
    source = doc.preview_bytes
    operations = [_move(doc, 11, 1), kernel.ObjectOperation("delete", 14, batch=2), _move(doc, 12, 3)]
    with kernel.deferred_staging() as debts:
        staged = kernel.stage_object_operations(source, operations)
    assert len(debts) == 2 and debts[1].planned_on is None      # planned on the delete's fresh parse
    check = verify.PreviewCheck.after_edit(None, staged, debts, lambda: staged)
    assert check.debt is debts[1] and [owed.debt for owed in check.inherited] == [debts[0]]
    if fails == "first":
        checks.fail(debts[0].data)
    elif fails == "last":
        checks.fail(staged)
    assert check.ensure() == (verify.VERIFIED if fails is None else verify.FAILED)
    if fails == "first":
        assert check.cause is check.inherited[0] and check.cause.state == verify.FAILED
        assert [after for after, _ in checks.calls] == [debts[0].data]
    else:
        assert [after for after, _ in checks.calls] == [debts[0].data, staged]


# --- subsumption across edits -------------------------------------------------------

def test_a_burst_of_local_edits_owes_one_check(tmp_path, checks, installs):
    doc = opened(tmp_path, installs)
    for i in range(10):
        nudge(doc, 11 + i % 3, 1. + i)
        churn_cache()
    check = doc.verification_check
    assert check.inherited == () and len(check.subsumed) == 1
    doc.save(backup=False)
    assert len(installs) == 1 and [after for after, _ in checks.calls] == [check.data]


def test_a_parent_failing_does_not_fail_the_child_that_subsumed_it(tmp_path, checks, installs):
    doc = opened(tmp_path, installs)
    nudge(doc, 11)
    parent = doc.verification_check
    nudge(doc, 12)
    child = doc.verification_check
    assert child.subsumed == (parent,) and child.inherited == ()
    checks.fail(parent.data)
    assert parent.ensure() == verify.FAILED        # e.g. the idle verifier, after the child exists
    assert child.pending                           # recorded on the parent only
    doc.save(backup=False)
    assert installs == [child.data] and child.verified
    assert [after for after, _ in checks.calls] == [parent.data, child.data]


def test_undo_to_a_subsumed_parent_still_checks_the_parent(tmp_path, checks, installs):
    doc = opened(tmp_path, installs)
    nudge(doc, 11)
    parent = doc.verification_check
    nudge(doc, 12)
    assert doc.verify_now() == verify.VERIFIED       # the child's own check
    assert parent.pending and parent.tree is not None
    checks.fail(parent.data)
    assert doc.undo() and doc.verification_check is parent
    with pytest.raises(SaveRefused) as refusal:
        doc.save(backup=False)
    assert installs == [] and "earlier edit" not in str(refusal.value)
    assert parent.state == verify.FAILED and doc.redo() and doc.verification == verify.VERIFIED


def test_subsumption_keeps_obligations_from_paths_that_do_not_preserve_the_tree(tmp_path, checks, installs,
                                                                                full_path_deletes):
    doc = opened(tmp_path, installs)
    nudge(doc, 11)
    first = doc.verification_check                  # local
    doc.delete_objects([13])                         # full path: a fresh parse
    deleted = doc.verification_check
    nudge(doc, 12)
    after_delete = doc.verification_check            # local on the fresh parse: owes the delete
    assert after_delete.inherited == (deleted,) and after_delete.subsumed == ()
    nudge(doc, 14)
    last = doc.verification_check                    # local on a local pair: subsumes it, keeps its debts
    assert last.subsumed == (after_delete,) and last.inherited == (deleted,)
    checks.fail(first.data)
    with pytest.raises(SaveRefused) as refusal:
        doc.save(backup=False)
    assert installs == [] and "earlier edit this one depends on" in str(refusal.value)
    assert last.state == verify.FAILED and last.cause is first


def test_a_local_child_planned_on_a_fresh_parse_does_not_subsume_its_parent(tmp_path, checks, installs,
                                                                         monkeypatch):
    """The planned_on identity guard: a local child staged on a fresh parse
    of its pending local parent's bytes (not the parent's pinned tree) has a
    tree that describes those bytes as they are, so its own check cannot
    catch the parent's discrepancy. It owes the parent's check."""
    doc = opened(tmp_path, installs)
    nudge(doc, 11)
    parent = doc.verification_check
    assert parent.tree is not None and parent.pending
    readonly, fresh = kernel.parse_readonly, []

    def fresh_for_parent(raw):
        if raw is parent.data:
            fresh.append(kernel.import_kernel_module("ted_format").parse(raw))
            return fresh[-1]
        return readonly(raw)
    monkeypatch.setattr(kernel, "parse_readonly", fresh_for_parent)
    nudge(doc, 12)
    monkeypatch.setattr(kernel, "parse_readonly", readonly)
    child = doc.verification_check
    assert fresh and fresh[0] is not parent.tree
    assert child.tree is not None and child.debt.planned_on is None    # local, on the fresh parse
    assert child.subsumed == () and child.inherited == (parent,)
    checks.fail(parent.data)
    with pytest.raises(SaveRefused) as refusal:
        doc.save(backup=False)
    assert refusal.value.error_class == UNVERIFIED and installs == []
    assert "earlier edit this one depends on" in str(refusal.value)
    assert child.state == verify.FAILED and child.cause is parent and parent.state == verify.FAILED
