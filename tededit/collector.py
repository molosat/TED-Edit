"""Keep Python's cyclic garbage collector off the kernel's large trees.

A real 6 MB land map parses to about 300k objects, and one edit or save
stages, verifies and reads several such trees. They hold no reference
cycles (the format kernel keeps its walks acyclic), so reference counting
frees them, but every collection that triggers while they are alive scans
them, and each full collection scans the whole heap: about 0.5 s at 1.2M
objects. On the real map that was half of a zone stroke and of a save
(2026-10-20, Legacy 2D: stroke 2.8 s -> 1.6 s, save after an edit 1.7 s ->
0.9 s with both measures below).

- ``paused`` runs a heavy kernel entry point with automatic collection off,
  as the kernel's own parse does. Collection resumes when the outermost
  paused call returns, on whichever thread that is.
- ``settle`` moves the surviving heap to the permanent generation
  (``gc.freeze``) once edits go quiet, so later full collections scan only
  what changed since. A frozen cycle that dies is not reclaimed while
  frozen, so the first settle after ``sweep_soon`` (a map opening) or
  ``release`` (the window closing) collects first. An open leaves the heap
  frozen: unfrozen, the collections the open itself triggers would rescan
  the whole earlier heap. A sweep is a full collection, 0.3-1 s on the GUI
  thread on the real map, so that one waits for a longer quiet spell
  (``delay_ms``). ``opening`` freezes the heap as an open starts, so the
  open's own collections skip everything built before it (the first open
  otherwise rescans the whole startup heap); that sweep is then due.
- The frozen dead cycles of ``SWEEP_EVERY`` later freezes (settles, and
  ``retain`` calls between them) are swept by ``idle_sweep``, which the
  window runs after ``IDLE_SWEEP_MS`` with no edit and no input, or when it
  is deactivated (2026-10-23, RT1): as the ``SWEEP_EVERY``-th settle
  itself, 2 s after an edit, it stalled the next gesture of a user who had
  paused (323 ms on the real map).
- Reclamation stays bounded while editing never pauses: a sweep is
  overdue once it has been due for ``SWEEP_CAP_MS`` (``overdue_in_ms``
  says when), or as soon as the heap looks grown by ``SWEEP_GROWTH``
  allocated blocks since the last sweep. The window keeps a timer for that
  moment that edits do not restart, and sweeps when it fires outside a
  gesture (no open stroke, no held button) and with no modal dialog or
  popup open, or at the first moment after.
  The growth signal is a heuristic, not a bound: pymalloc blocks count
  live and dead objects alike and miss large allocations, and where
  ``sys.getallocatedblocks`` reports 0 (another allocator) only the time
  cap applies.
- A sweep never runs inside a gesture or a modal dialog (whose nested
  event loop runs the window's timers): the window passes
  ``may_sweep=False`` to the settle that would sweep after an open, which
  then waits for a later settle or the overdue timer.

Frozen objects are invisible to ``gc.get_objects()``, which leak-count
tests read, so the offscreen test session turns ``freezing`` off.
"""
import functools
import gc
import sys
import threading
import time

SWEEP_EVERY = 32
SETTLE_MS, SWEEP_MS = 250, 2000
IDLE_SWEEP_MS = 10000
# Growth is counted in pymalloc blocks (sys.getallocatedblocks, 0.1 ms;
# gc.get_freeze_count walks the frozen heap, 6 ms at 1.5M objects). A real
# land map's parse is about 450k blocks (157k tracked objects) and the
# read-only cache keeps four, so live growth after a sweep stays near half
# of this; about nine retained dead trees reach it.
SWEEP_CAP_MS, SWEEP_GROWTH = 60000, 4_000_000
_clock = time.monotonic

freezing = True

_lock = threading.Lock()
_depth = 0
_resume = False
_settles = 0
_settled = False   # a settle froze the heap and no release has thawed it
_due_since = None  # _clock() when the pending sweep became due
_freezes = 0       # settles and retains that froze since the last sweep
_swept_blocks = 0  # sys.getallocatedblocks() just after the last sweep


def paused(function):
    """Decorate ``function`` to run with automatic collection off."""
    @functools.wraps(function)
    def call(*args, **kwargs):
        global _depth, _resume
        with _lock:
            if _depth == 0:
                _resume = gc.isenabled()
                gc.disable()
            _depth += 1
        try:
            return function(*args, **kwargs)
        finally:
            with _lock:
                _depth -= 1
                if _depth == 0 and _resume:
                    gc.enable()
    return call


def delay_ms():
    """How long edits must stay quiet before ``settle``."""
    return SWEEP_MS if _settles == 0 else SETTLE_MS


def _sweep():
    gc.unfreeze()
    gc.collect()


def _swept():
    global _due_since, _swept_blocks, _freezes
    gc.freeze()
    _due_since, _swept_blocks, _freezes = None, sys.getallocatedblocks(), 0


def _note_due():
    global _due_since
    if _due_since is None and sweep_due():
        _due_since = _clock()


def settle(*, may_sweep=True):
    """Freeze the settled heap, sweeping it first after an open or release.

    With ``may_sweep`` false (a gesture or dialog is open) the settle that would
    sweep does nothing and the sweep stays pending; returns False then."""
    global _settles, _settled, _freezes
    if not freezing:
        return True
    sweep = _settles == 0
    if sweep and not may_sweep:
        return False
    if sweep:
        _sweep()
    _settles += 1
    gc.freeze()
    _settled = True
    if sweep:
        _swept()
    else:
        _freezes += 1
    _note_due()
    return True


def _grown():
    # A heuristic (module docstring); 0 means the allocator does not count.
    blocks = sys.getallocatedblocks()
    return blocks > 0 and blocks - _swept_blocks >= SWEEP_GROWTH


def sweep_due():
    """Whether a sweep is due: a map opened since the last one (``sweep_soon``),
    ``SWEEP_EVERY`` freezes since it, or the heap has grown by
    ``SWEEP_GROWTH`` blocks."""
    return freezing and _settled and (_settles == 0 or _freezes >= SWEEP_EVERY or _grown())


def overdue_in_ms():
    """None while no sweep is due, else the milliseconds until it is overdue
    (0: overdue now): ``SWEEP_CAP_MS`` after it fell due, or at once once
    the heap has grown by ``SWEEP_GROWTH`` blocks."""
    global _due_since
    if not sweep_due():
        return None
    if _grown():
        return 0
    if _due_since is None:
        _due_since = _clock()
    return max(0., SWEEP_CAP_MS - (_clock() - _due_since) * 1000)


def sweep_overdue():
    """Whether a due sweep may wait no longer for an idle (``overdue_in_ms``)."""
    return overdue_in_ms() == 0


def idle_sweep():
    """Sweep the frozen heap when due (``sweep_due``) and freeze it again.

    The caller decides that the user is idle (or that the sweep is overdue
    and no gesture is open); returns whether it swept."""
    global _settles
    if not sweep_due():
        return False
    _sweep()
    _settles = max(_settles, 1)
    _swept()
    return True


def retain():
    """Extend a settled (frozen) heap with what was built since, without
    counting as a settle.

    Called when a read-only parse is published (kernel._remember_readonly):
    the tree is acyclic, about 300k objects on a real map, and lives until
    newer parses displace it. Left young, the first collections after the
    edit scan all of it (gen0 then gen1, about 80 ms of every object edit on
    the real map, 2026-10-23). Reference counting still frees it; dead
    cycles frozen with it wait for the next sweep, so each call counts
    toward ``SWEEP_EVERY``: edits less than ``SETTLE_MS`` apart never settle
    but still retain. Freezing starts only with a settle: before the first
    one, and after ``release``, this does nothing. It may run on a worker
    thread; the counters it moves only time a sweep."""
    global _freezes
    if freezing and _settled:
        gc.freeze()
        _freezes += 1
        _note_due()


def sweep_soon():
    """Make the next settle a sweep, leaving the heap frozen until then;
    while frozen the pending sweep is due (``sweep_due``)."""
    global _settles
    _settles = 0
    _note_due()


def opening():
    """A map is opening: freeze the heap now and make the next settle a
    sweep (``sweep_soon``).

    Before the first settle nothing is frozen, so the full collections that
    an open's own allocations trigger rescan the whole startup heap (the XML
    catalogue and Qt's wrappers: 0.2-0.3 s of the first open on the real
    map, 2026-11-02). Frozen, they scan only what the open builds. The
    previous map's dead cycles, frozen with the rest, wait for that sweep;
    an open that fails leaves the sweep due, so the idle or overdue sweep
    still reclaims them."""
    global _settled
    if not freezing:
        return
    sweep_soon()
    gc.freeze()
    _settled = True
    _note_due()


def release():
    """Hand the frozen heap back to the collector; the next settle sweeps."""
    global _settles, _settled, _due_since, _freezes
    _settles = 0
    _settled = False
    _due_since, _freezes = None, 0
    gc.unfreeze()
