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
  ``release`` (the window closing) and every ``SWEEP_EVERY``-th settle
  collect first. An open leaves the heap frozen: unfrozen, the collections
  the open itself triggers would rescan the whole earlier heap.
  A sweep is a full collection, about 1 s on the real map, so it waits for
  a longer quiet spell (``delay_ms``).

Frozen objects are invisible to ``gc.get_objects()``, which leak-count
tests read, so the offscreen test session turns ``freezing`` off.
"""
import functools
import gc
import threading

SWEEP_EVERY = 32
SETTLE_MS, SWEEP_MS = 250, 2000

freezing = True

_lock = threading.Lock()
_depth = 0
_resume = False
_settles = 0
_settled = False   # a settle froze the heap and no release has thawed it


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
    return SWEEP_MS if _settles % SWEEP_EVERY == 0 else SETTLE_MS


def settle():
    """Freeze the settled heap, sweeping it first when due."""
    global _settles, _settled
    if not freezing:
        return
    if _settles % SWEEP_EVERY == 0:
        gc.unfreeze()
        gc.collect()
    _settles += 1
    gc.freeze()
    _settled = True


def retain():
    """Extend a settled (frozen) heap with what was built since, without
    counting as a settle.

    Called when a read-only parse is published (kernel._remember_readonly):
    the tree is acyclic, about 300k objects on a real map, and lives until
    newer parses displace it. Left young, the first collections after the
    edit scan all of it (gen0 then gen1, about 80 ms of every object edit on
    the real map, 2026-10-23). Reference counting still frees it; dead
    cycles frozen with it wait for the next sweep, as after any settle.
    Freezing starts only with a settle: before the first one, and after
    ``release``, this does nothing."""
    if freezing and _settled:
        gc.freeze()


def sweep_soon():
    """Make the next settle a sweep, leaving the heap frozen until then."""
    global _settles
    _settles = 0


def release():
    """Hand the frozen heap back to the collector; the next settle sweeps."""
    global _settles, _settled
    _settles = 0
    _settled = False
    gc.unfreeze()
