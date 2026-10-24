"""Whole-file verification of locally staged previews (real-time editing RT3).

Object moves, rotations, field edits and deletes, placements, and decal,
track and zone edits are staged by the kernel's local path
(``kernel._apply_edits`` and ``kernel._synthesize_objects`` inside
``kernel.deferred_staging``): every planner refusal and semantic
postcondition runs. An edit that keeps every length (a move, a rotation, a
fixed-width field) has its replaced bytes checked exactly and the rest of
the file copied from the bytes before (RT3); a length-changing one (a
delete, a placement, a zone paint or erase, a track point add or delete) is
rebuilt from its edited copy-on-write tree, every untouched node a slice of
the bytes before and every written node encoded and re-decoded (RT5). The
kernel takes its full path for anything it cannot prove locally, and then
nothing is deferred. The whole-file re-encode and re-parse are deferred
(spec decision 1). A ``PreviewCheck`` is the verification one staged
preview still owes.

The state fails closed: absence of evidence is never "verified".
- Evidence is created, never looked up. The kernel records each deferred
  pair (``kernel.Deferred``: its bytes, its copy-on-write tree and the
  pending local pair it was planned on, if any) and pins its tree the
  moment the kernel returns; the document builds the check from the debts
  its staging call collected (``after_edit``).
- A pair is verified only by its own evidence: ``kernel.verify_full`` on its
  own (bytes, tree) for a locally staged pair, the kernel's full gates at
  staging for a full-path pair, or a replay from the last verified
  checkpoint through the full gates that reproduces its bytes exactly
  (``replay``, for a pair whose evidence is unknown) -- and, in every case,
  only once every obligation it inherited is verified too.
- Obligations: the parent pair when it is not verified, and every pair the
  same staging call deferred, except the ones the pair's own check
  subsumes (below). Failure is recorded on top of the obligations, which
  are never cleared by it.
- Subsumption. A local pair planned on a pending local pair's tree (its
  tree a copy-on-write derivative of that tree, its bytes a splice of
  those bytes) discharges that pair's own serialization obligation for
  itself: its whole-file check proves its bytes encode and parse as its
  tree, which carries the earlier edits, so a discrepancy the earlier pair
  left either fails this check or was overwritten. The child takes over
  only the earlier pair's inherited obligations (full-path edits,
  transforms, anything planned on a fresh parse, which still need their
  own evidence). The earlier pair keeps its own check, for undo back to
  it. Its failure, now or later, is recorded on it and does not fail a
  child that subsumed it: the child's own check decides the child's bytes.
  A pair staged from a pair already failed is born failed.
  So a burst of K local edits owes one check, at idle or before a save.
- State, error, cause and obligations change, and ``after_edit`` reads a
  parent's state and obligations, under one lock (``_state``). ``ensure``
  walks the obligations iteratively (chains are unbounded: history limits
  do not shorten them) and runs each check outside that lock, one run per
  check at a time (its own run lock); only the final transition takes
  ``_state``. An unexpected error anywhere fails the check it was running
  for, with its message.
- Every branch defaults to unverified: ``ensure`` with no evidence route
  fails, and ``verified`` (the property save gates on) is true only for the
  VERIFIED state with a recorded proof; an obligation counts as passed only
  under the same test.
- A check travels with its pair: the document keeps it beside its preview
  bytes and in its undo snapshots, so undo and redo bring back the state of
  the pair they restore. A verified pair never becomes unverified again.
- Yielding (RT4). The idle verifier's run passes a ``checkpoint`` that the
  kernel calls about every 0.3 ms of the check and that may block while the
  GUI thread has work. A caller that needs the outcome now (save, autosave,
  quit: ``ensure()`` without one) makes every run in progress stop yielding
  until it returns (``_urgent``), waking a wait in progress (the
  checkpoint's ``hurry()``), so it never waits on a run that waits on it.
  A checkpoint only delays a check; it never decides one.
"""
import threading

from . import kernel

PENDING, VERIFIED, FAILED = "pending", "verified", "failed"
# How a VERIFIED check was proved (PreviewCheck.proof).
OWN_CHECK, FULL_GATES, REPLAY = "verify_full", "full-gates", "replay"
PROOFS = (OWN_CHECK, FULL_GATES, REPLAY)

# One lock for every check's state transitions and for the reads after_edit
# makes of a parent; never held while a check runs.
_state = threading.RLock()
# The checkpoints of the ensure() calls in progress that yield, and how many
# callers that cannot wait are in ensure() now (both under _state): while
# one is, no run yields.
_yielding = []
_urgent = 0


def _yielding_while_calm(checkpoint):
    """``checkpoint`` as the kernel calls it: a no-op while a caller that
    needs the outcome now is waiting."""
    def call():
        if not _urgent:
            checkpoint()
    return call


def _hurry(add):
    """Count a caller that cannot wait in (``add`` 1) or out (-1); coming
    in, wake every yielding run's wait."""
    global _urgent
    with _state:
        _urgent += add
        waiting = list(_yielding) if add > 0 else ()
    for checkpoint in waiting:
        hurry = getattr(checkpoint, "hurry", None)
        if hurry is not None:
            hurry()


class PreviewCheck:
    """The deferred whole-file verification of one staged preview.

    Compared by identity (undo snapshots compare it so), and alive as long
    as the document or a snapshot holds it; its debt's pin dies with it."""

    __slots__ = ("data", "debt", "inherited", "subsumed", "replay", "state", "error", "cause",
                 "proof", "_run", "__weakref__")

    def __init__(self, data, debt=None, inherited=(), *, replay=None, failed=None, subsumed=()):
        if debt is not None and debt.data is not data:
            raise ValueError("a check's debt must be for exactly its bytes")
        self.data, self.debt, self.inherited, self.replay = data, debt, tuple(inherited), replay
        # The local pairs whose own serialization check this one discharges.
        self.subsumed = tuple(subsumed)
        self.state, self.error, self.cause, self.proof = PENDING, None, None, None
        if failed is not None:
            # Spliced from bytes the kernel's whole-file checks rejected.
            self.state, self.error, self.cause = FAILED, failed.error, failed.cause
        self._run = threading.Lock()

    @property
    def tree(self):
        """The pair's pinned copy-on-write tree while its own check is owed."""
        debt = self.debt
        return None if debt is None else debt.tree

    @classmethod
    def after_edit(cls, parent, staged, debts, replay=None):
        """The check of ``staged``, the preview one staging call produced from
        the pair ``parent`` describes (None: a verified pair), given the
        ``kernel.Deferred`` records that call collected (``debts``; None when
        it did not collect, which makes the state unknown). ``replay``
        rebuilds ``staged`` from the last verified checkpoint through the
        full gates; it is the route for an unknown state.

        Returns None only when the staging deferred nothing and the parent
        is verified: then the kernel's full gates verified ``staged``."""
        with _state:
            parent_state = None if parent is None else parent.state
            parent_inherited = () if parent is None else parent.inherited
        if parent_state == FAILED:
            return cls(staged, None, (parent,), failed=parent)
        pending_parent = parent_state not in (None, VERIFIED)
        if debts is None or not kernel.staged_with_debts(debts, staged):
            # No evidence for these bytes: verify them by the definitive route.
            if replay is None:
                raise ValueError("an unknown verification state needs a replay")
            return cls(staged, None, (parent,) if pending_parent else (), replay=replay)
        own = debts[-1] if debts and debts[-1].data is staged else None
        # The local chain ending in this pair: each step planned on the tree
        # of the one before it, all within this call.
        chain = []
        if own is not None:
            chain.append(own)
            for debt in reversed(debts[:-1]):
                if chain[-1].planned_on is not debt:
                    break
                chain.append(debt)
        subsumed, inherited = (), ()
        if pending_parent:
            parent_debt = parent.debt
            if chain and parent_debt is not None and chain[-1].planned_on is parent_debt:
                # The child's check covers the parent's serialization; the
                # parent's own obligations still stand.
                subsumed, inherited = (parent,), parent_inherited
            else:
                inherited = (parent,)
        inherited += tuple(cls(debt.data, debt) for debt in debts if debt not in chain)
        if own is None and not inherited:
            return None
        return cls(staged, own, inherited, subsumed=subsumed)

    @property
    def pending(self):
        with _state:
            return self.state not in (VERIFIED, FAILED)

    @property
    def verified(self):
        """Verified by its own evidence (and every obligation's): the only
        state a save, an autosave or an export accepts."""
        with _state:
            return self._proved()

    def _proved(self):
        return self.state == VERIFIED and self.proof in PROOFS

    def ensure(self, checkpoint=None):
        """Run the owed checks unless they ran; returns the state. Safe on a
        worker thread: it reads the bytes and trees only, and a second
        caller waits for the first one's outcome. Never raises for a check:
        any error fails this check (fail closed).

        ``checkpoint`` goes to each check's kernel.verify_full (a callable
        the kernel calls about every 0.3 ms; it may block to let the GUI
        thread run). Without one the caller needs the outcome now: runs in
        progress stop yielding while it waits for or runs the checks."""
        if checkpoint is None:
            _hurry(1)
            hook = None
        else:
            with _state:
                _yielding.append(checkpoint)
            hook = _yielding_while_calm(checkpoint)
        try:
            for check in self._owed():
                check._run_own(hook)
        except Exception as exc:
            self.fail(f"the check could not run: {kernel.error_message(exc)}")
        finally:
            if checkpoint is None:
                _hurry(-1)
            else:
                with _state:
                    _yielding.remove(checkpoint)
        with _state:
            return self.state

    def _owed(self):
        """Every unfinished check this one depends on, itself last, each after
        its obligations (an iterative post-order walk)."""
        order, seen = [], set()
        stack = [(self, False)]
        while stack:
            check, expanded = stack.pop()
            if expanded:
                order.append(check)
                continue
            if id(check) in seen:
                continue
            seen.add(id(check))
            with _state:
                if check.state in (VERIFIED, FAILED):
                    continue
                inherited = check.inherited
            stack.append((check, True))
            stack.extend((obligation, False) for obligation in reversed(inherited))
        return order

    def _run_own(self, checkpoint=None):
        """This check's own step; its obligations are final already."""
        with self._run:
            with _state:
                if self.state in (VERIFIED, FAILED):
                    return
                inherited, debt, replay = self.inherited, self.debt, self.replay
                failed = next((check for check in inherited if not check._proved()), None)
                if failed is not None:
                    error, cause = failed.error, failed.cause
            if failed is not None:
                self._finish(FAILED, error or "an earlier edit's check did not pass", cause or failed)
                return
            try:
                if debt is not None:
                    if checkpoint is None:
                        kernel.verify_full(self.data, debt.tree)
                    else:
                        kernel.verify_full(self.data, debt.tree, checkpoint=checkpoint)
                    proof = OWN_CHECK
                elif replay is not None:
                    if replay() != self.data:
                        self._finish(FAILED, "a replay from the last verified state produced "
                                             "different bytes", self)
                        return
                    proof = REPLAY
                elif inherited:
                    proof = FULL_GATES      # staged on the full path; its obligations passed
                else:
                    self._finish(FAILED, "no verification evidence for the edited map", self)
                    return
            except Exception as exc:
                self._finish(FAILED, kernel.error_message(exc), self)
                return
            self._finish(VERIFIED, None, None, proof)

    def fail(self, error):
        """Record a failure from outside the walk (an error escaped a run);
        a final state stays as it is."""
        return self._finish(FAILED, error, self)

    def _finish(self, state, error, cause, proof=None):
        with _state:
            if self.state in (VERIFIED, FAILED):
                return self.state
            self.state, self.error, self.cause, self.proof = state, error, cause, proof
            if state == VERIFIED:
                debt, self.debt, self.inherited, self.replay = self.debt, None, (), None
                self.subsumed = ()
            else:
                debt = None         # a failed pair keeps its obligations and its pin
        if debt is not None:
            kernel.unpin_readonly(debt.data, debt)
        return state
