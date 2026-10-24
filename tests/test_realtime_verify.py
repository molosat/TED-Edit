"""Real-time editing RT3: local staging and its deferred whole-file checks.

Moves, rotations and fixed-width fields take the kernel's local path
(``apply_edits(verify="local")``; length-changing edits too on a kernel that
stages them locally, tests/test_realtime_length_changes.py); the whole-file
re-encode and re-parse it defers run at idle (tests/test_ui_realtime_verify.py) and always before a
save, a Save As, an autosave or a Test again export. A pair that fails is
unverified: nothing is written until the edits are replayed from the last
verified checkpoint. A fake ``kernel.verify_full`` fails on demand."""
import random
import threading

import numpy as np
import pytest

from editing_helpers import object_map, pad_map
from tededit import document, kernel, verify
from tededit.document import UNVERIFIED, MapDocument, SaveRefused
from test_features import build_feature_map
from test_settings import settings_map  # noqa: F401  (fixture)


class Verifications:
    """``kernel.verify_full`` that records each call and fails the bytes
    in ``failing`` (all calls while ``fail_all``), else the real check."""

    def __init__(self, real):
        self.real, self.calls, self.failing, self.fail_all = real, [], set(), False
        self.threads, self.checkpoints = [], []

    def __call__(self, after, tree, **kwargs):
        self.calls.append((after, tree))
        self.threads.append(threading.current_thread())
        self.checkpoints.append(kwargs.get("checkpoint"))
        if self.fail_all or id(after) in self.failing:
            raise kernel.import_kernel_module("ted_edit").UnexpectedBytes("fake whole-file failure")
        return self.real(after, tree, **kwargs)

    def fail(self, raw):
        self.failing.add(id(raw))


@pytest.fixture
def checks(monkeypatch):
    fake = Verifications(kernel.verify_full)
    monkeypatch.setattr(kernel, "verify_full", fake)
    return fake


@pytest.fixture
def applied(monkeypatch):
    """The ``verify`` mode and ``before_tree`` of every kernel apply_edits."""
    edit = kernel.import_kernel_module("ted_edit")
    original, calls = edit.apply_edits, []

    def recorded(before, ops, kind="Unknown", **kwargs):
        calls.append((kwargs.get("verify", "full"), kwargs.get("before_tree")))
        return original(before, ops, kind, **kwargs)
    # The signature gates feature detection; keep the kernel's own.
    recorded.__signature__ = __import__("inspect").signature(original)
    monkeypatch.setattr(edit, "apply_edits", recorded)
    return calls


def saved(tmp_path, doc, name="map.ted"):
    path = tmp_path / name
    doc.save_copy(path, backup=False)
    return MapDocument(path)


def nudge(doc, objectid, d=10.):
    obj = doc.object(objectid)
    return doc.move_object(objectid, obj.position[0] + d, obj.position[1] + d)


# --- the local path and the pinned tree ------------------------------------

def test_local_edits_owe_a_check_and_the_next_edit_plans_on_their_tree(applied):
    doc = object_map()
    nudge(doc, 11)
    check = doc.verification_check
    assert doc.verification == verify.PENDING and check.tree.deferred_verification
    assert applied[-1][0] == "local"
    # The bounded read cache may drop it (here: all of it); the pin keeps it.
    kernel.forget_readonly_parses()
    assert kernel.parse_readonly(doc.preview_bytes) is check.tree
    doc.rotate_objects({12: .5})
    assert applied[-1] == ("local", check.tree)       # never a fresh parse of unverified bytes
    second = doc.verification_check
    # Its own tree; planned on the pending local pair's tree, its own check
    # subsumes that pair's (which keeps its own check, for undo).
    assert second.inherited == () and second.subsumed == (check,) and second.tree is not check.tree
    assert check.state == verify.PENDING and check.tree is not None


def test_a_verified_check_releases_its_tree_and_its_pin(checks):
    doc = object_map()
    nudge(doc, 11)
    check, raw = doc.verification_check, doc.preview_bytes
    tree = check.tree
    assert doc.verify_now() == verify.VERIFIED and checks.calls == [(raw, tree)]
    assert check.tree is None and not tree.deferred_verification
    assert doc.verify_now() == verify.VERIFIED and len(checks.calls) == 1      # once per pair
    kernel.forget_readonly_parses()
    assert kernel.parse_readonly(raw) is not tree                            # unpinned


def test_a_full_path_edit_on_a_pending_pair_inherits_its_check(checks):
    doc = object_map()
    nudge(doc, 11)
    moved = doc.verification_check
    with kernel.full_verification():
        doc.delete_objects([13])                      # the kernel's full path
    deleted = doc.verification_check
    assert deleted.tree is None and deleted.inherited == (moved,)
    checks.fail(moved.data)
    assert doc.verify_now() == verify.FAILED
    assert moved.state == verify.FAILED and "fake whole-file failure" in doc.verification_error


def test_a_pair_staged_from_a_failed_pair_is_failed(checks):
    doc = object_map()
    nudge(doc, 11)
    checks.fail(doc.preview_bytes)
    assert doc.verify_now() == verify.FAILED
    calls = len(checks.calls)
    nudge(doc, 12)                                    # local, on the failed tree
    assert doc.verification == verify.FAILED
    doc.delete_objects([13])                          # local or full path: failed either way
    assert doc.verification == verify.FAILED and len(checks.calls) == calls


def test_feature_and_settings_edits_follow_the_same_rules(checks, settings_map):
    doc, _ = build_feature_map(settings_map)
    doc.move_control_point(0, 0, 25., 25.)
    point = doc.verification_check
    assert point is not None and point.tree is not None      # a track point move is local
    doc.move_decal(0, 30., 30.)
    decal = doc.verification_check
    assert decal.tree is not None and decal.inherited == () and decal.subsumed == (point,)
    doc.set_field("map.name", None, "Changed")              # settings: the full path
    named = doc.verification_check
    assert named.tree is None and named.inherited == (decal,)
    checks.fail(decal.data)
    assert doc.verify_now() == verify.FAILED and point.state == verify.PENDING
    assert doc.undo() and doc.verification == verify.FAILED
    assert doc.undo() and doc.verify_now() == verify.VERIFIED


# --- saves ------------------------------------------------------------------

def test_save_runs_the_owed_check_before_writing(tmp_path, checks, monkeypatch):
    doc = saved(tmp_path, object_map())
    nudge(doc, 11)
    check, raw = doc.verification_check, doc.preview_bytes
    order = []
    install = kernel.install_document
    monkeypatch.setattr(kernel, "install_document",
                        lambda *a, **k: (order.append(("install", check.state)), install(*a, **k))[1])
    assert doc.save(backup=False).written
    assert checks.calls == [(raw, checks.calls[0][1])] and order == [("install", verify.VERIFIED)]
    assert doc.verification == verify.VERIFIED and doc.path.read_bytes() == raw


@pytest.mark.parametrize("how", ["save", "save_as", "save_copy", "autosave"])
def test_a_failing_check_refuses_every_write_and_marks_the_document(tmp_path, checks, monkeypatch, how):
    doc = saved(tmp_path, object_map())
    before = doc.path.read_bytes()
    nudge(doc, 11)
    checks.fail(doc.preview_bytes)
    installs = []
    monkeypatch.setattr(kernel, "install_document", lambda *a, **k: installs.append(a))
    target = tmp_path / "copy.ted"
    with pytest.raises(SaveRefused) as refusal:
        if how == "save":
            doc.save(backup=False)
        elif how == "save_as":
            doc.save(target, backup=False)
        elif how == "save_copy":
            doc.save_copy(target, backup=False)        # Save As of an edited map
        else:
            doc.autosave_job()()
    assert refusal.value.error_class == UNVERIFIED
    assert not installs and not target.exists() and doc.path.read_bytes() == before
    assert doc.verification == verify.FAILED and doc.dirty


def test_replay_from_the_checkpoint_recovers_a_failed_document(tmp_path, checks):
    doc = saved(tmp_path, object_map())
    original = doc.original_bytes
    nudge(doc, 11)
    doc.rotate_objects({12: .75})
    doc.delete_objects([14])
    pending = tuple(doc.pending_operations)
    checks.fail_all = True
    with pytest.raises(SaveRefused):
        doc.save(backup=False)
    assert doc.verification == verify.FAILED
    checks.fail_all = False
    labels = doc.history.labels
    doc.replay_from_checkpoint()
    assert doc.verification == verify.VERIFIED and doc.history.labels == (*labels, "Replay from the verified state")
    with kernel.full_verification():
        expected = kernel.stage_operations(original, pending)
    assert doc.preview_bytes == expected
    assert doc.save(backup=False).written and doc.path.read_bytes() == expected
    assert doc.undo() and doc.verification == verify.FAILED      # the failed pair, as it was


def test_a_refused_replay_leaves_the_document_unverified(tmp_path, checks, monkeypatch):
    doc = saved(tmp_path, object_map())
    nudge(doc, 11)
    checks.fail(doc.preview_bytes)
    doc.verify_now()
    snapshot, labels = doc._object_snapshot(), doc.history.labels

    def refuse(*args):
        raise kernel.WriteRefusal("kernel-gate", "replay refused")
    monkeypatch.setattr(kernel, "stage_operations_from", refuse)
    with pytest.raises(kernel.WriteRefusal):
        doc.replay_from_checkpoint()
    assert doc._object_snapshot() == snapshot and doc.history.labels == labels
    assert doc.verification == verify.FAILED


def test_replays_and_checkpoints_never_use_the_local_path(tmp_path, applied, checks):
    doc = saved(tmp_path, object_map())
    nudge(doc, 11)
    applied.clear()
    current, _ = doc._replay_operations()
    assert applied and all(mode == "full" for mode, _ in applied)
    assert kernel.deferred_tree(current) is None
    assert doc.save(backup=False).written
    assert kernel.deferred_tree(doc._object_base_bytes) is None
    assert kernel.deferred_tree(doc.original_bytes) is None


def test_a_map_transform_replays_from_the_checkpoint_and_is_verified(tmp_path, checks):
    doc = saved(tmp_path, object_map())
    nudge(doc, 11)
    checks.fail(doc.preview_bytes)
    assert doc.verify_now() == verify.FAILED
    assert doc.reset_passability()                  # replays every edit through the full gates
    assert doc.verification == verify.VERIFIED and kernel.deferred_tree(doc.preview_bytes) is None
    assert doc.save(backup=False).written


# --- undo and redo ----------------------------------------------------------

def test_verification_state_follows_the_pair_undo_and_redo_restore(tmp_path, checks):
    doc = saved(tmp_path, object_map())
    nudge(doc, 11)
    first = doc.verification_check
    assert doc.verify_now() == verify.VERIFIED
    nudge(doc, 12)
    second = doc.verification_check
    checks.fail(second.data)
    assert doc.verify_now() == verify.FAILED
    assert doc.undo() and doc.verification == verify.VERIFIED and doc.verification_check is first
    assert doc.save(backup=False).written                 # the verified pair saves
    saved_bytes = doc.path.read_bytes()
    assert saved_bytes == first.data
    assert doc.redo() and doc.verification == verify.FAILED and doc.verification_check is second
    with pytest.raises(SaveRefused):
        doc.save(backup=False)
    assert doc.path.read_bytes() == saved_bytes


def test_a_pending_pair_restored_by_undo_is_checked_with_its_own_tree(tmp_path, checks):
    doc = saved(tmp_path, object_map())
    nudge(doc, 11)
    first = doc.verification_check
    tree = first.tree
    nudge(doc, 12)
    kernel.forget_readonly_parses()
    assert doc.undo() and doc.verification == verify.PENDING and doc.verification_check is first
    assert kernel.parse_readonly(doc.preview_bytes) is tree
    assert doc.verify_now() == verify.VERIFIED and checks.calls == [(first.data, tree)]


# --- equivalence ------------------------------------------------------------

def _random_session(doc, rng, steps):
    ids = [obj.objectid for obj in doc.objects]
    for _ in range(steps):
        roll = rng.random()
        if roll < .15 and doc.can_undo:
            doc.undo()
        elif roll < .25 and doc.can_redo:
            doc.redo()
        elif roll < .55:
            chosen = rng.sample(ids, rng.randint(1, len(ids)))
            doc.move_objects({oid: (doc.object(oid).position[0] + rng.uniform(-15, 15),
                                    doc.object(oid).position[1] + rng.uniform(-15, 15)) for oid in chosen})
        elif roll < .8:
            doc.rotate_objects({oid: rng.uniform(-3, 3) for oid in rng.sample(ids, rng.randint(1, 3))})
        else:
            doc.set_object_fields([rng.choice(ids)], "health", rng.choice((.25, .5, 1.)))


@pytest.mark.parametrize("seed", range(6))
def test_local_sessions_save_exactly_what_the_full_path_saves(tmp_path, seed, applied):
    """A random run of local edits, undo and redo, saved; the same run with
    every edit on the kernel's full path (a second document) saves the same
    bytes, as does the replay of the pending operations from the opened map."""
    source = saved(tmp_path, object_map(count=8)).path
    local = MapDocument(source)
    _random_session(local, random.Random(seed), 25)
    assert any(mode == "local" for mode, _ in applied)
    local_path = tmp_path / "local.ted"
    local.save(local_path, backup=False)
    applied.clear()
    full = MapDocument(source)
    with kernel.full_verification():
        _random_session(full, random.Random(seed), 25)
        full_path = tmp_path / "full.ted"
        full.save(full_path, backup=False)
        replayed = kernel.stage_operations(MapDocument(source).original_bytes, local.pending_operations)
    assert applied and all(mode == "full" for mode, _ in applied)
    assert local_path.read_bytes() == full_path.read_bytes() == replayed
