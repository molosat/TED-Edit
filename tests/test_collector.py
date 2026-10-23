"""The cyclic collector's pause around kernel calls and the settled-heap freeze."""

import gc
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


def test_every_sweep_every_th_settle_collects(collector_state, monkeypatch):
    monkeypatch.setattr(collector, "SWEEP_EVERY", 3)
    assert collector.delay_ms() == collector.SWEEP_MS
    collector.settle()   # settle 0 sweeps
    assert collector.delay_ms() == collector.SETTLE_MS
    refs = []
    for _ in range(3):   # settles 1 and 2 freeze; settle 3 sweeps the two that died
        node = Node()
        node.self = node
        refs.append(weakref.ref(node))
        collector.settle()
        del node
    assert [ref() is None for ref in refs] == [True, True, False]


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
