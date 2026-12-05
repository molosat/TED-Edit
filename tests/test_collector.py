"""The cyclic collector's pause around kernel calls and the settled-heap freeze."""

import gc
import sys
import threading
import weakref

import pytest

from tededit import collector


class Node:
    pass


def cycle():
    node = Node()
    node.self = node
    return weakref.ref(node)


@pytest.fixture
def collector_state(monkeypatch):
    monkeypatch.setattr(collector, "freezing", True)
    # A long xdist worker that never swept keeps a zero baseline, so its heap already counts as grown.
    monkeypatch.setattr(collector, "_swept_blocks", sys.getallocatedblocks())
    was = gc.isenabled()
    gc.enable()
    collector.release()
    yield
    collector.release()
    (gc.enable if was else gc.disable)()


def test_paused_calls_run_without_the_collector_and_restore_it(collector_state):
    seen = []

    @collector.paused
    def inner():
        seen.append(gc.isenabled())

    @collector.paused
    def outer():
        inner()
        seen.append(gc.isenabled())
        raise ValueError("refused")

    with pytest.raises(ValueError):
        outer()
    assert seen == [False, False] and gc.isenabled()
    gc.disable()
    inner()
    assert not gc.isenabled()   # a caller's own pause is kept


def test_overlapping_paused_calls_on_two_threads_end_collecting(collector_state):
    inside, release = threading.Event(), threading.Event()

    @collector.paused
    def hold():
        inside.set()
        assert release.wait(5)

    worker = threading.Thread(target=hold)
    worker.start()
    assert inside.wait(5)

    @collector.paused
    def short():
        return gc.isenabled()

    assert short() is False and not gc.isenabled()   # the worker's call is still paused
    release.set()
    worker.join(5)
    assert gc.isenabled()


def test_settle_freezes_and_sweeps_the_cycles_that_died_frozen(collector_state):
    dead = cycle()
    collector.settle()   # the first settle after a release sweeps first
    assert dead() is None and gc.get_freeze_count() > 0
    alive = Node()
    alive.self = alive
    ref = weakref.ref(alive)
    collector.settle()   # frozen while alive
    del alive
    gc.collect()
    assert ref() is not None   # a frozen cycle waits for the next sweep
    collector.release()
    assert gc.get_freeze_count() == 0
    collector.settle()
    assert ref() is None


def test_later_settles_only_freeze_and_idle_sweep_collects_when_due(collector_state, monkeypatch):
    """RT1 (2026-10-23): every SWEEP_EVERY-th settle used to sweep, 2 s
    after an edit, on the GUI thread (323 ms on the real map), so a user who
    paused and started a gesture landed in it. Settles after the first now
    only freeze; once SWEEP_EVERY of them have, the sweep is due and
    idle_sweep, which the window runs at a long idle or on deactivation,
    collects the cycles that died frozen."""
    monkeypatch.setattr(collector, "SWEEP_EVERY", 3)
    assert collector.delay_ms() == collector.SWEEP_MS
    collector.settle()   # the first settle sweeps
    assert collector.delay_ms() == collector.SETTLE_MS
    assert not collector.sweep_due() and not collector.idle_sweep()
    refs = []
    for count in range(3):
        node = Node()
        node.self = node
        refs.append(weakref.ref(node))
        collector.settle()
        del node
        assert collector.sweep_due() == (count == 2)
        assert collector.delay_ms() == collector.SETTLE_MS   # no settle waits for a sweep
    assert not any(ref() is None for ref in refs)            # and none swept
    assert collector.idle_sweep()
    assert all(ref() is None for ref in refs) and gc.get_freeze_count() > 0
    assert not collector.sweep_due() and not collector.idle_sweep()
    for _ in range(3):
        collector.settle()
    assert collector.sweep_due()                              # due again after as many


def test_idle_sweep_does_nothing_while_freezing_is_off_or_before_a_settle(collector_state, monkeypatch):
    monkeypatch.setattr(collector, "SWEEP_EVERY", 1)
    assert not collector.sweep_due() and not collector.idle_sweep()   # released: nothing frozen
    collector.settle()
    collector.settle()
    assert collector.sweep_due()
    monkeypatch.setattr(collector, "freezing", False)
    assert not collector.sweep_due() and not collector.idle_sweep()


def test_settle_does_nothing_while_freezing_is_off(collector_state, monkeypatch):
    monkeypatch.setattr(collector, "freezing", False)
    collector.settle()
    assert gc.get_freeze_count() == 0


def test_sweep_soon_keeps_the_heap_frozen_until_the_sweep(collector_state):
    collector.settle()
    alive = Node()
    alive.self = alive
    ref = weakref.ref(alive)
    collector.settle()
    del alive
    collector.sweep_soon()   # a map opened
    assert gc.get_freeze_count() > 0 and ref() is not None
    assert collector.delay_ms() == collector.SWEEP_MS
    collector.settle()
    assert ref() is None and gc.get_freeze_count() > 0


def tracked(obj):
    """Whether the collector still tracks ``obj`` in a generation it scans
    (frozen objects are left out of gc.get_objects())."""
    return any(o is obj for o in gc.get_objects())


def test_retain_freezes_what_was_built_since_the_settle(collector_state):
    collector.settle()   # settle 0 sweeps
    young = Node()
    assert tracked(young)
    collector.retain()
    assert not tracked(young)
    # Not a settle: the next one is still the first plain freeze.
    assert collector.delay_ms() == collector.SETTLE_MS


def test_retained_objects_are_still_reclaimed(collector_state):
    """Reference counting frees a retained acyclic object at once; a
    retained dead cycle waits for the next sweep."""
    collector.settle()
    acyclic, loop = Node(), Node()
    loop.self = loop
    refs = weakref.ref(acyclic), weakref.ref(loop)
    collector.retain()
    del acyclic, loop
    assert refs[0]() is None and refs[1]() is not None
    gc.collect()
    assert refs[1]() is not None          # frozen: no collection reaches it
    collector.sweep_soon()
    collector.settle()                    # the sweep thaws and collects
    assert refs[1]() is None


def test_retain_waits_for_the_first_settle(collector_state):
    """Freezing starts with a settle: before it, and after a release, the
    heap stays thawed so the policy's sweep still comes first."""
    before = Node()
    collector.retain()
    assert tracked(before) and gc.get_freeze_count() == 0
    collector.settle()
    after = Node()
    collector.retain()
    assert not tracked(after)
    collector.release()
    thawed = Node()
    collector.retain()
    assert tracked(thawed) and tracked(after) and gc.get_freeze_count() == 0


def test_retain_does_nothing_while_freezing_is_off(collector_state, monkeypatch):
    collector.settle()
    monkeypatch.setattr(collector, "freezing", False)
    young = Node()
    collector.retain()
    assert tracked(young)


def test_a_published_read_only_parse_is_retained(collector_state):
    """Publishing a parse freezes the heap a settle froze, so the tree's
    nodes stay out of every later collection."""
    from tededit import kernel
    raw = bytes(kernel.new_map_bytes("land"))
    collector.settle()
    tree = kernel.parse_readonly(raw)
    assert not tracked(tree.roots)
    assert kernel.parse_readonly(raw) is tree


def test_a_due_sweep_is_overdue_after_the_cap_and_a_sweep_resets_it(collector_state, monkeypatch):
    """Edits that keep the window from idling postpone the sweep at most
    SWEEP_CAP_MS from when it fell due (the window then runs it at a settle
    outside a gesture)."""
    now = [100.]
    monkeypatch.setattr(collector, "_clock", lambda: now[0])
    monkeypatch.setattr(collector, "SWEEP_EVERY", 2)
    collector.settle()                       # the opening sweep
    for _ in range(2):
        now[0] += 5
        collector.settle()
    assert collector.sweep_due() and not collector.sweep_overdue()
    due = now[0]
    for _ in range(11):                      # more settles do not move the deadline
        now[0] += 5
        collector.settle()
        assert collector.sweep_overdue() == (now[0] - due >= collector.SWEEP_CAP_MS / 1000)
    now[0] = due + collector.SWEEP_CAP_MS / 1000
    assert collector.sweep_overdue()
    dead = cycle()
    assert collector.idle_sweep() and dead() is None
    assert not collector.sweep_due() and not collector.sweep_overdue()
    now[0] += 3600                           # a fresh due time after the sweep
    for _ in range(2):
        collector.settle()
    assert collector.sweep_due() and not collector.sweep_overdue()


def test_frozen_growth_makes_a_sweep_due_and_overdue_at_once(collector_state, monkeypatch):
    """Dead cycles that hold parse trees grow the heap fast; past
    SWEEP_GROWTH allocated blocks since the last sweep the sweep is overdue
    whatever the settle count or the clock."""
    monkeypatch.setattr(collector, "SWEEP_GROWTH", 20000)
    collector.settle()                       # the opening sweep
    assert not collector.sweep_due()
    held = []
    for _ in range(3):
        node = Node()
        node.self = node
        node.payload = [Node() for _ in range(10000)]   # a dead cycle holding a "tree"
        held.append(weakref.ref(node))
        del node
        collector.settle()
    assert collector.sweep_due() and collector.sweep_overdue()
    assert collector.idle_sweep()
    assert all(ref() is None for ref in held)
    assert not collector.sweep_due() and not collector.sweep_overdue()


def test_the_settle_path_never_walks_the_frozen_heap(collector_state, monkeypatch):
    """gc.get_freeze_count walks the permanent generation (6 ms at 1.5M
    objects); the window asks sweep_due and sweep_overdue at every settle."""
    def walk():
        raise AssertionError("gc.get_freeze_count on the settle path")
    monkeypatch.setattr(collector, "SWEEP_EVERY", 1)
    monkeypatch.setattr(collector.gc, "get_freeze_count", walk)
    for _ in range(3):
        collector.settle()
        collector.sweep_due(), collector.sweep_overdue()
    assert collector.idle_sweep()
    collector.retain()


def test_retains_between_settles_make_a_sweep_due_and_overdue(collector_state, monkeypatch):
    """Edits less than SETTLE_MS apart never settle, but each publishes a
    parse whose retain freezes what died since: those count toward
    SWEEP_EVERY, and the due time they set starts the cap."""
    now = [100.]
    monkeypatch.setattr(collector, "_clock", lambda: now[0])
    monkeypatch.setattr(collector, "SWEEP_EVERY", 3)
    collector.settle()                       # the opening sweep
    assert collector.overdue_in_ms() is None
    dead = []
    for count in range(3):
        dead.append(cycle())
        now[0] += 0.1
        collector.retain()
        assert collector.sweep_due() == (count == 2)
    assert collector.overdue_in_ms() == collector.SWEEP_CAP_MS
    now[0] += collector.SWEEP_CAP_MS / 2000
    assert collector.overdue_in_ms() == pytest.approx(collector.SWEEP_CAP_MS / 2)
    collector.retain()                       # later retains do not move the deadline
    now[0] += collector.SWEEP_CAP_MS / 2000
    assert collector.sweep_overdue() and collector.overdue_in_ms() == 0
    assert not any(ref() is None for ref in dead)
    assert collector.idle_sweep() and all(ref() is None for ref in dead)
    assert collector.overdue_in_ms() is None


def test_without_a_block_count_only_the_time_cap_applies(collector_state, monkeypatch):
    """sys.getallocatedblocks is 0 under another allocator: the growth
    heuristic then never fires and the cap bounds the wait alone."""
    now = [100.]
    monkeypatch.setattr(collector, "_clock", lambda: now[0])
    monkeypatch.setattr(collector, "SWEEP_GROWTH", 1)
    monkeypatch.setattr(collector, "SWEEP_EVERY", 2)
    monkeypatch.setattr(collector.sys, "getallocatedblocks", lambda: 0)
    collector.settle()
    held = [Node() for _ in range(1000)]
    collector.settle()
    assert not collector.sweep_due()         # grown by any count, but none is reported
    collector.settle()
    assert collector.sweep_due() and not collector.sweep_overdue()
    now[0] += collector.SWEEP_CAP_MS / 1000
    assert collector.sweep_overdue()
    del held


def test_a_settle_that_may_not_sweep_leaves_the_opening_sweep_pending(collector_state, monkeypatch):
    """Inside a gesture the window settles with may_sweep=False: the settle
    after a release then freezes nothing, and the one after an open keeps
    the old map's frozen cycles until a later settle or an overdue sweep."""
    now = [100.]
    monkeypatch.setattr(collector, "_clock", lambda: now[0])
    assert collector.settle(may_sweep=False) is False
    assert gc.get_freeze_count() == 0 and collector.delay_ms() == collector.SWEEP_MS
    assert not collector.sweep_due()         # nothing frozen to sweep
    assert collector.settle() is True and gc.get_freeze_count() > 0
    dead = cycle()
    collector.settle()                       # frozen with the heap
    collector.sweep_soon()                   # a map opened
    assert collector.sweep_due() and collector.overdue_in_ms() == collector.SWEEP_CAP_MS
    assert collector.settle(may_sweep=False) is False
    assert dead() is not None and collector.delay_ms() == collector.SWEEP_MS
    now[0] += collector.SWEEP_CAP_MS / 1000
    assert collector.sweep_overdue()
    assert collector.idle_sweep() and dead() is None   # the window's overdue sweep
    assert collector.delay_ms() == collector.SETTLE_MS and not collector.sweep_due()
    assert collector.settle(may_sweep=False) is True    # a plain freeze needs no guard


def test_an_opening_map_freezes_the_heap_until_its_sweep(collector_state, monkeypatch):
    """Before the first settle nothing was frozen, so the full collections a
    first open's own allocations trigger rescanned the whole startup heap
    (the XML catalogue: 0.2-0.3 s of a 1.5 s open on the real map).
    ``opening`` freezes it as the open starts; what died frozen waits for
    the open's sweep, the first settle after it."""
    now = [100.]
    monkeypatch.setattr(collector, "_clock", lambda: now[0])
    startup, live = Node(), Node()
    live.self = live
    ref = weakref.ref(live)
    assert tracked(startup) and gc.get_freeze_count() == 0
    collector.opening()
    assert not tracked(startup) and gc.get_freeze_count() > 0
    del live                                 # the previous map's cycles die frozen
    gc.collect()
    assert ref() is not None
    assert collector.sweep_due() and collector.delay_ms() == collector.SWEEP_MS
    assert collector.overdue_in_ms() == collector.SWEEP_CAP_MS   # a failed open still sweeps
    young = Node()
    collector.retain()                       # the open's parses extend the frozen heap
    assert not tracked(young)
    assert collector.settle() is True        # the open's settle sweeps
    assert ref() is None and gc.get_freeze_count() > 0 and not collector.sweep_due()


def test_opening_does_nothing_while_freezing_is_off(collector_state, monkeypatch):
    monkeypatch.setattr(collector, "freezing", False)
    startup = Node()
    collector.opening()
    assert tracked(startup) and gc.get_freeze_count() == 0


# How long a test waits for a thread it holds or releases.
THREAD_WAIT_SECONDS = 5
# Allocations, in young-generation thresholds, that make a young collection due.
YOUNG_THRESHOLDS_ALLOCATED = 2


def test_a_window_takes_automatic_collection_and_the_last_one_hands_it_back(collector_state: None) -> None:
    first: int = collector.take_automatic_collection()
    second: int = collector.take_automatic_collection()
    assert not gc.isenabled()
    collector.return_automatic_collection(first)
    collector.return_automatic_collection(first)   # its destruction after its close
    assert not gc.isenabled()
    collector.return_automatic_collection(second)
    assert gc.isenabled()


def test_a_paused_call_in_flight_keeps_automatic_collection_taken(collector_state: None) -> None:
    inside, release = threading.Event(), threading.Event()

    @collector.paused
    def hold() -> None:
        inside.set()
        assert release.wait(THREAD_WAIT_SECONDS)

    worker = threading.Thread(target=hold)
    worker.start()
    assert inside.wait(THREAD_WAIT_SECONDS)
    owner: int = collector.take_automatic_collection()
    release.set()
    worker.join(THREAD_WAIT_SECONDS)
    assert not gc.isenabled()    # the pause ended after the window took collection
    collector.return_automatic_collection(owner)
    assert gc.isenabled()


def test_due_collections_run_only_for_an_owner_and_outside_a_pause(collector_state: None) -> None:
    young: list[weakref.ref] = []
    owner: int = collector.take_automatic_collection()
    try:
        young.append(cycle())
        allocations: list[list[int]] = [[] for _ in range(YOUNG_THRESHOLDS_ALLOCATED * gc.get_threshold()[0])]
        assert allocations      # alive, so they count toward the young generation
        assert collector.paused(collector.collect_due_generation)() is None
        assert young[0]() is not None
        assert collector.collect_due_generation() is not None
        assert young[0]() is None
    finally:
        collector.return_automatic_collection(owner)
    assert collector.collect_due_generation() is None
