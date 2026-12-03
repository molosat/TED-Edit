"""verify_full(..., checkpoint=...) lets its caller's GUI thread run (2026-10-24).

TED-Edit runs verify_full (about 150 ms of pure Python on a 5 MB map) on
a worker thread while the editor stays live. The worker holds the GIL in
5 ms slices, so every Qt-to-Python callback of the GUI thread waited for
one: hover 23 -> 120 ms and a field edit 118 -> 236 ms during the check
(RT3). A shorter switch interval and sleep(0) yields made input slower;
a cooperative hook called between nodes brought it back to no-check speed.

``checkpoint`` is called every few hundred nodes of all three passes (the
re-encode, the parse, the compare). It may block or raise; a raise aborts
the check with nothing written, the deferred flag left set. Without it
verify_full runs the plain passes, at the same cost.
"""
import gc
import statistics
import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eaw_formats import _native, ted_edit, ted_format  # noqa: E402
from eaw_formats.ted_format import (  # noqa: E402
    CHECKPOINT_UNITS, WIDE_RUN, ChunkBody, MiniBody, MiniNode, RawBody, SealedTreeError,
    TedParseError, TedWriteError, is_sealed)
from test_ted_edit_parse_reuse import (  # noqa: E402
    _land_three, _moves, _real_map, _structure)
from test_ted_sealed_trees import _nodes  # noqa: E402
from test_ted_tree_reuse_validation import FALSE_PASS, _mutations  # noqa: E402

PHASES = {"_encode_into": "encode", "_build_ticking": "parse",
          "trees_equal_checkpointed": "compare",
          # the calls between the passes, and after the encode's allocation
          "_encode_checkpointed": "boundary", "_verify_checkpointed": "boundary"}


def _local(raw, count=3, sealed=True):
    before = ted_format.parse(raw, sealed=sealed)
    after, _, tree = ted_edit.apply_edits(raw, _moves(count)(raw), kind="land",
                                          before_tree=before, return_tree=True,
                                          verify="local")
    assert tree.deferred_verification
    return after, tree


def _thread_clock():
    """Nanoseconds of this thread's CPU time (cycle-exact on Windows, where
    thread_time ticks in 15.6 ms steps), so a busy machine cannot widen
    the measured gaps."""
    if sys.platform != "win32":
        return time.thread_time_ns
    import ctypes
    kernel = ctypes.WinDLL("kernel32")
    kernel.GetCurrentThread.restype = ctypes.c_void_p
    kernel.QueryThreadCycleTime.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint64)]

    def cycles():
        value = ctypes.c_uint64()
        kernel.QueryThreadCycleTime(kernel.GetCurrentThread(), ctypes.byref(value))
        return value.value
    start_cycles, start = cycles(), time.perf_counter_ns()
    while time.perf_counter_ns() < start + 200_000_000:
        pass
    per_ns = (cycles() - start_cycles) / (time.perf_counter_ns() - start)
    return lambda: cycles() / per_ns


class _Recorder:
    """A checkpoint recording the pass of each call, when it ran, and how
    many units its pass had done before it."""

    clock = staticmethod(time.perf_counter_ns)

    def __init__(self, fail_at=None, error=None):
        self.phases, self.times, self.done = [], [], []
        self.fail_at, self.error = fail_at, error

    def __call__(self):
        frame, phase, ticker = sys._getframe(1), None, None
        while frame is not None and phase is None:
            if ticker is None and type(frame.f_locals.get("self")) is ted_format._Ticker:
                ticker = frame.f_locals["self"]
            phase = PHASES.get(frame.f_code.co_name)
            frame = frame.f_back
        self.phases.append(phase)
        self.done.append(getattr(ticker, "done", None))
        self.times.append(self.clock())
        if self.fail_at is not None and len(self.phases) == self.fail_at:
            raise self.error

    def unit_gaps(self, phase):
        done = [d for p, d in zip(self.phases, self.done) if p == phase]
        return [b - a for a, b in zip([0] + done, done)]


def _units(tree):
    nodes = list(_nodes(tree))
    return len(nodes) + sum(len(n.body.minis) for n in nodes if isinstance(n.body, MiniBody))


def _real(name):
    raw = _real_map(name)
    return raw, _local(raw)


@pytest.mark.parametrize("source", ["corellia", "space_kuat"])
def test_the_hook_runs_in_every_pass_at_its_cadence(source):
    raw, (after, tree) = _real(source)
    recorder = _Recorder()
    fresh = ted_edit.verify_full(after, tree, checkpoint=recorder)
    assert is_sealed(fresh) and not tree.deferred_verification
    units = _units(tree)
    for phase in ("encode", "parse", "compare"):
        calls = recorder.phases.count(phase)
        every = CHECKPOINT_UNITS[phase]
        # One call per ``every`` units, at most WIDE_RUN late; the parse
        # also counts a wide body's frames as it tiles them.
        bound = 2 * units // every if phase == "parse" else units // every
        assert units // (every + WIDE_RUN) - 1 <= calls <= bound, (phase, calls)
    assert set(recorder.phases) == {"encode", "parse", "compare", "boundary"}
    # In pass order, never interleaved, with calls between the passes (and
    # after the encode's buffer is allocated).
    order = [p for i, p in enumerate(recorder.phases) if i == 0 or recorder.phases[i - 1] != p]
    assert order == ["boundary", "encode", "boundary", "parse", "boundary", "compare"]
    assert recorder.phases.count("boundary") == 5


def _wide(kind, count):
    """The fixture map with one body made ``count`` minis or children wide
    (a mini or a raw child repeated), as bytes the grammar decodes so."""
    tree = ted_format.parse(_land_three())
    if kind == "minis":
        node = next(n for n in _nodes(tree) if isinstance(n.body, MiniBody)
                    and any(len(m.payload) <= 4 for m in n.body.minis))
        mini = next(m for m in node.body.minis if len(m.payload) <= 4)
        node.body.minis[:] = [MiniNode(mini.mini_id, mini.payload, mini.rel_span)] * count
    else:
        node = next(n for n in _nodes(tree) if isinstance(n.body, ChunkBody) and any(
            isinstance(c.body, RawBody) and len(c.body.payload) <= 16 for c in n.body.children))
        child = next(c for c in node.body.children
                     if isinstance(c.body, RawBody) and len(c.body.payload) <= 16)
        node.body.children[:] = [child] * count
    data = tree.to_bytes()
    parsed = ted_format.parse(data)
    widest = max(len(n.body.minis) if isinstance(n.body, MiniBody) else
                 len(n.body.children) if isinstance(n.body, ChunkBody) else 0
                 for n in _nodes(parsed))
    assert widest == count and not parsed.degradations
    return data


@pytest.mark.parametrize("kind", ["minis", "children"])
def test_a_wide_body_is_checkpointed_along_its_length(kind):
    # a body of 100,000 minis gave 3 calls in all, 32-77 ms apart.
    data = _wide(kind, 100_000)
    tree = ted_format.parse(data, sealed=True)
    units = _units(tree)
    recorder = _Recorder()
    assert ted_edit.verify_full(data, tree, checkpoint=recorder) == ted_format.parse(data)
    for phase in ("encode", "parse", "compare"):
        every = CHECKPOINT_UNITS[phase]
        assert recorder.phases.count(phase) >= units // (every + WIDE_RUN) - 1, phase
        # Never more than one run late, whatever the body's shape.
        gaps = recorder.unit_gaps(phase)
        assert max(gaps) <= every + WIDE_RUN, (phase, max(gaps))


@pytest.mark.parametrize("kind", ["minis", "children"])
def test_the_run_at_a_time_parse_is_the_parse_on_damaged_wide_bodies(kind):
    # A wide body is tiled and built a run at a time; one that stops tiling
    # in a later run must still come out raw, with the degradations of what
    # was built of it dropped, exactly as parse decides it.
    import random
    data = _wide(kind, 2_000)
    rng = random.Random(20261024)
    for _ in range(150):
        damaged = bytearray(data)
        for _ in range(rng.choice((1, 2, 4))):
            damaged[rng.randrange(len(damaged))] = rng.randrange(256)
        damaged = bytes(damaged)
        try:
            plain = ted_format.parse(damaged)
        except TedParseError as exc:
            with pytest.raises(TedParseError) as raised:
                ted_format.parse_checkpointed(damaged, lambda: None)
            assert str(raised.value) == str(exc)
            continue
        hooked = ted_format.parse_checkpointed(damaged, lambda: None)
        assert hooked == plain
        assert list(hooked.degradations) == list(plain.degradations)


def test_a_wide_body_that_stops_tiling_late_drops_what_it_built():
    # Run-at-a-time building, the case it must get right: the first child
    # of a wide body degrades, and the body itself stops tiling in its last
    # run. parse records only the body's own degradation, not the child's.
    import struct
    tree = ted_format.parse(_land_three())
    grammar = ted_format.V1_GRAMMAR

    def walk(node, path):
        yield node, path
        if isinstance(node.body, ChunkBody):
            for child in node.body.children:
                yield from walk(child, path + (("c", child.type_id),))
    parent, path, child = next(
        (n, p, c) for root in tree.roots for n, p in walk(root, (("c", root.type_id),))
        if isinstance(n.body, ChunkBody) and grammar.kind_for(p) == "chunks"
        for c in n.body.children if grammar.kind_for(p + (("c", c.type_id),)) == "minis")
    copies = [ted_format.ChunkNode(child.type_id, child.raw_size_word, child.body, child.src_span)
              for _ in range(3 * WIDE_RUN)]
    copies[0] = ted_format.ChunkNode(child.type_id, child.raw_size_word, RawBody(b""),
                                     child.src_span)  # one byte: no mini tiles it
    parent.body.children[:] = copies
    data = bytearray(tree.to_bytes())
    built = ted_format.parse(bytes(data))
    assert any(d.path == path + (("c", child.type_id),) for d in built.degradations)
    # Make the last child overrun its parent: the parent no longer tiles.
    target = next(n for root in built.roots for n, p in walk(root, (("c", root.type_id),))
                  if p == path and isinstance(n.body, ChunkBody)
                  and len(n.body.children) == 3 * WIDE_RUN)
    last = target.body.children[-1].src_span.offset
    (word,) = struct.unpack_from("<I", data, last + 4)
    struct.pack_into("<I", data, last + 4, word + 1000)
    plain = ted_format.parse(bytes(data))
    assert [d.path for d in plain.degradations].count(path) == 1
    assert not any(d.path == path + (("c", child.type_id),) for d in plain.degradations)
    hooked = ted_format.parse_checkpointed(bytes(data), lambda: None)
    assert hooked == plain and list(hooked.degradations) == list(plain.degradations)


@pytest.mark.timing
def test_the_hook_is_called_about_every_quarter_millisecond():
    raw, (after, tree) = _real("corellia")
    ted_edit.verify_full(after, tree, checkpoint=lambda: None)  # warm
    _, tree = _local(raw)
    recorder = _Recorder()
    recorder.clock = _thread_clock()
    gc.disable()
    try:
        recorder.times.append(recorder.clock())
        fresh = ted_edit.verify_full(after, tree, checkpoint=recorder)
        recorder.times.append(recorder.clock())
    finally:
        gc.enable()
    del fresh  # dropping the result is the caller's cost, not the check's
    gaps = sorted((b - a) / 1e6 for a, b in zip(recorder.times, recorder.times[1:]))
    # Measured on myrkr (4.9 MB): median 0.26 ms, p99 0.75, max 1.5-1.7 ms
    # (the encode/parse boundary); far below the 5 ms GIL switch interval
    # the hook exists to beat. Thread CPU time, so load does not stretch them.
    assert statistics.median(gaps) < 0.5
    assert gaps[int(len(gaps) * 0.99)] < 1.5
    assert gaps[-1] < 3.0


@pytest.mark.parametrize("phase,nth", [("encode", 1), ("encode", -1), ("parse", 1),
                                       ("parse", -1), ("compare", 1), ("compare", -1)])
def test_a_raising_hook_aborts_and_writes_nothing(phase, nth):
    raw = _real_map("corellia")
    after, tree = _local(raw)
    calls = _Recorder()
    ted_edit.verify_full(after, _local(raw)[1], checkpoint=calls)
    positions = [i + 1 for i, p in enumerate(calls.phases) if p == phase]
    error = KeyboardInterrupt("abort")  # not an Exception subclass: nothing may swallow it
    recorder = _Recorder(fail_at=positions[0 if nth == 1 else -1], error=error)
    shape, memos = _structure(tree), ted_edit._TREE_MEMOS.get(id(tree))
    collecting = gc.isenabled()
    with pytest.raises(KeyboardInterrupt) as raised:
        ted_edit.verify_full(after, tree, checkpoint=recorder)
    assert raised.value is error and recorder.phases[-1] == phase
    assert tree.deferred_verification  # flag untouched
    assert _structure(tree) == shape and is_sealed(tree)
    assert ted_edit._TREE_MEMOS.get(id(tree)) is memos
    assert gc.isenabled() == collecting  # the parse pass restored the collector
    # The tree checks out afterwards, as if never interrupted.
    assert ted_edit.verify_full(after, tree) == ted_format.parse(after)


ERRORS = {
    "RuntimeError": lambda: RuntimeError("cancelled"),
    "ValueError": lambda: ValueError("cancelled"),
    # The kernel's own types, which verify_full also raises or catches: a
    # checkpoint's must still come out as the very object it raised.
    "TedParseError": lambda: TedParseError("cancelled", 0, ()),
    "PostconditionFailed": lambda: ted_edit.PostconditionFailed("cancelled"),
    "UnexpectedBytes": lambda: ted_edit.UnexpectedBytes("cancelled"),
    "TedWriteError": lambda: TedWriteError("cancelled", ()),
    "SealedTreeError": lambda: SealedTreeError("cancelled"),
}


@pytest.mark.parametrize("error", sorted(ERRORS))
@pytest.mark.parametrize("phase", ["encode", "parse", "compare"])
def test_any_exception_from_the_hook_propagates_unchanged(phase, error, monkeypatch):
    monkeypatch.setattr(ted_format, "CHECKPOINT_UNITS", dict.fromkeys(CHECKPOINT_UNITS, 4))
    raw = _land_three()
    after, tree = _local(raw, 2)
    calls = _Recorder()
    ted_edit.verify_full(after, _local(raw, 2)[1], checkpoint=calls)
    exc = ERRORS[error]()
    recorder = _Recorder(fail_at=calls.phases.index(phase) + 1, error=exc)
    shape = _structure(tree)
    with pytest.raises(type(exc)) as raised:
        ted_edit.verify_full(after, tree, checkpoint=recorder)
    assert raised.value is exc and recorder.phases[-1] == phase
    assert raised.value.__context__ is None and raised.value.__cause__ is None
    assert tree.deferred_verification and _structure(tree) == shape


@pytest.mark.parametrize("hooked", [False, True], ids=["plain", "hooked"])
def test_a_parser_failure_is_still_a_postcondition_failure(hooked, monkeypatch):
    raw = _land_three()
    after, tree = _local(raw, 2)

    def broken(*args, **kwargs):
        raise TedParseError("does not parse", 0, ())
    monkeypatch.setattr(ted_edit, "parse_checkpointed" if hooked else "parse", broken)
    with pytest.raises(ted_edit.PostconditionFailed) as raised:
        ted_edit.verify_full(after, tree, checkpoint=(lambda: None) if hooked else None)
    assert isinstance(raised.value.__cause__, TedParseError)
    assert tree.deferred_verification


@pytest.mark.parametrize("sealed", [True, False], ids=["sealed-input", "plain-input"])
@pytest.mark.parametrize("source", ["fixture", "corellia", "space_kuat"])
def test_results_are_identical_with_and_without_the_hook(source, sealed):
    raw = _land_three() if source == "fixture" else _real_map(source)
    after, tree = _local(raw, sealed=sealed)
    _, twin = _local(raw, sealed=sealed)
    plain = ted_edit.verify_full(after, tree)
    hooked = ted_edit.verify_full(after, twin, checkpoint=lambda: None)
    assert hooked == plain and is_sealed(hooked) and is_sealed(plain)
    assert hooked.degradations == plain.degradations and hooked.tail == plain.tail
    assert _structure(hooked)[1:] == _structure(plain)[1:] or hooked == plain
    assert not tree.deferred_verification and not twin.deferred_verification
    # The checkpointed passes are the plain ones.
    assert ted_format.to_bytes_checkpointed(tree, lambda: None) == tree.to_bytes()
    assert ted_format.parse_checkpointed(after, lambda: None) == ted_format.parse(after)
    assert ted_format.parse_checkpointed(raw, lambda: None).degradations == (
        ted_format.parse(raw).degradations)


def test_the_checkpointed_parse_records_the_same_degradations():
    raw = next(case for case in FALSE_PASS if case[0] == "kernel-staged")[3]
    plain = ted_format.parse(raw)
    assert plain.degradations  # a map with a body that does not tile
    hooked = ted_format.parse_checkpointed(raw, lambda: None, every=1)
    assert hooked == plain and list(hooked.degradations) == list(plain.degradations)
    assert is_sealed(hooked) and ted_format.tree_represents(hooked, raw)


@pytest.mark.parametrize("name,mutate", _mutations(), ids=[m[0] for m in _mutations()])
def test_the_checkpointed_compare_is_tree_equality(name, mutate):
    raw = _land_three()
    fresh = ted_format.parse(raw, sealed=True)
    for other in (ted_format.parse(raw), ted_format.parse(raw, sealed=True)):
        assert ted_format.trees_equal_checkpointed(fresh, other, lambda: None)
    changed = ted_format.parse(raw)
    mutate(changed)
    for a, b in ((fresh, changed), (changed, fresh), (ted_format.parse(raw), changed)):
        assert ted_format.trees_equal_checkpointed(a, b, lambda: None) == (a == b)


def test_failures_are_identical_with_and_without_the_hook():
    raw = _land_three()
    after, tree = _local(raw, 2)
    # Re-encode differs: other bytes than the tree's.
    other = bytearray(after)
    other[-1] ^= 1
    tree._source  # noqa: B018 (sealed: the source check refuses other bytes first)
    unsealed_after, unsealed = _local(raw, 2, sealed=False)
    cases = []
    for checkpoint in (None, lambda: None):
        outcome = []
        for data, make in ((bytes(other), lambda: _local(raw, 2, sealed=False)[1]),
                           (unsealed_after, lambda: _with_changed_mini(raw))):
            try:
                ted_edit.verify_full(data, _detached(make()), checkpoint=checkpoint)
                outcome.append("passed")
            except (ted_edit.UnexpectedBytes, ted_edit.PostconditionFailed) as exc:
                outcome.append((type(exc).__name__, str(exc)))
        cases.append(outcome)
    assert cases[0] == cases[1] and "passed" not in cases[0]


def _detached(tree):
    tree._source = None  # unsealed: skip the kept-source check, reach the passes
    return tree


def _with_changed_mini(raw):
    after, tree = _local(raw, 2, sealed=False)
    mini = next(m for n in _nodes(tree) if isinstance(n.body, MiniBody) for m in n.body.minis
                if len(m.payload) == 4)
    mini.payload = bytes(4) if mini.payload != bytes(4) else b"\1\0\0\0"
    return tree


@pytest.mark.timing
def test_without_a_hook_verify_full_costs_the_same(monkeypatch: pytest.MonkeyPatch) -> None:
    # The checkpointed passes are Python; compare them with the Python plain passes, not
    # the native accelerator's (about 2x faster on this map).
    monkeypatch.setattr(_native, "native", None)
    raw = _real_map("corellia")
    after, _ = _local(raw)

    def once(checkpoint):
        _, tree = _local(raw)
        gc.collect()
        gc.disable()
        try:
            start = time.perf_counter()
            ted_edit.verify_full(after, tree, checkpoint=checkpoint)
            return time.perf_counter() - start
        finally:
            gc.enable()

    once(None)
    plain, hooked = [], []
    for _ in range(5):  # interleaved, so machine load falls on both alike
        plain.append(once(None))
        hooked.append(once(lambda: None))
    assert min(hooked) < min(plain) * 1.25  # the hooked passes cost about the same
