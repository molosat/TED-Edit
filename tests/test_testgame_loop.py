"""Phase 7 W7 (Decision 17): running games, closing, the slot preview and
the game's logs. Every process function takes injected names, openers and
clocks; nothing real is opened, launched, signalled or killed here (conftest
guards the primitives)."""

import hashlib
import os
from pathlib import Path

import numpy as np
import pytest

from tededit import testgame


@pytest.fixture
def game(tmp_path):
    root = tmp_path / "game"
    (root / "Data").mkdir(parents=True)
    (root / "swfoc.exe").write_bytes(b"dummy")
    return root


class FakeClock:
    def __init__(self):
        self.now = 100.0

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


class FakeProcess:
    """A held process handle that records what was asked of it."""

    def __init__(self, path, *, pid=1, exits_after=None, dies_on_terminate=True, clock=None):
        self.pid, self.path, self.clock = pid, path, clock or FakeClock()
        self.exits_at = None if exits_after is None else self.clock.now + exits_after
        self.dies_on_terminate = dies_on_terminate
        self.calls, self.terminated, self.released = [], False, False

    def image_path(self):
        assert not self.released, "used after release"
        return self.path

    def alive(self):
        assert not self.released, "used after release"
        if self.terminated and self.dies_on_terminate:
            return False
        return self.exits_at is None or self.clock.now < self.exits_at

    def request_close(self):
        self.calls.append(("close", self.clock.now))
        return 1

    def terminate(self):
        self.calls.append(("terminate", self.clock.now))
        self.terminated = True
        return True

    def release(self):
        self.released = True


# -- running games (P7-K4) ----------------------------------------------------

def test_running_games_only_under_game_root(game, tmp_path):
    other = tmp_path / "other install"
    processes = [
        (10, str(game / "swfoc.exe")),
        (11, str(game / "StarWarsG.exe")),
        (12, str(game).upper() + "\\STARWARSG.EXE" if os.name == "nt" else str(game / "StarWarsG.exe")),
        (20, str(other / "swfoc.exe")),                  # another install: never ours
        (21, str(game.parent / "swfoc.exe")),            # beside the root, not under it
        (22, str(game / "notepad.exe")),                 # under the root, not the game
        (23, None),                                      # image unreadable: never assumed
        (24, str(game) + "x\\swfoc.exe"),                # a sibling folder sharing the prefix
        (25, str(game / "Mods/Bin/StarWarsG.exe")),      # anywhere below the root
    ]
    assert testgame.running_games(game, processes) == [10, 11, 12, 25]
    assert testgame.running_games(other, processes) == [20]
    assert testgame.running_games(game, []) == []


def test_detection_holds_each_game_and_checks_its_path_through_that_handle(game, tmp_path):
    """open_games opens only game-named processes, reads each one's path
    through the handle it holds, keeps those under the root and releases the
    rest at once; a refused or exited process is skipped."""
    made = {}
    paths = {1: str(game / "swfoc.exe"), 2: str(tmp_path / "other/StarWarsG.exe"), 4: None,
             6: str(game / "StarWarsG.exe")}

    def opener(pid):
        if pid == 5:
            raise PermissionError("denied")
        if pid == 7:
            return None                                    # exited before it was opened
        made[pid] = FakeProcess(paths[pid], pid=pid)
        return made[pid]
    names = [(1, "swfoc.exe"), (2, "StarWarsG.exe"), (3, "notepad.exe"), (4, "SWFOC.EXE"),
             (5, "swfoc.exe"), (6, "StarWarsG.exe"), (7, "swfoc.exe")]
    held = testgame.open_games(game, opener=opener, names=lambda: names)
    assert [p.pid for p in held] == [1, 6] and not any(p.released for p in held)
    assert sorted(made) == [1, 2, 4, 6]                      # notepad was never opened
    assert made[2].released and made[4].released           # outside the root, unreadable path
    # The default (no processes given) holds and releases wait-only handles.
    watched = []

    def watch_opener(pid):
        watched.append(FakeProcess(paths.get(pid), pid=pid))
        return watched[-1]
    held = testgame.open_games(game, opener=watch_opener, names=lambda: names[:2])
    assert [p.pid for p in held] == [1]


def test_strict_detection_refuses_what_it_cannot_classify(game):
    """the launch gate's strict mode raises when a game-named
    process cannot be opened or its path cannot be read, releasing what it
    held; the lenient mode (the Ask's detection) skips it."""
    made = []

    def opener_for(paths, refused=()):
        def opener(pid):
            if pid in refused:
                raise PermissionError(f"denied {pid}")
            made.append(FakeProcess(paths[pid], pid=pid))
            return made[-1]
        return opener
    names = lambda: [(1, "swfoc.exe"), (2, "StarWarsG.exe")]
    good = str(game / "swfoc.exe")
    cases = [({1: good, 2: good}, (2,), "denied 2"),
             ({1: good, 2: None}, (), "could not be read"),
             ({1: good, 2: "boom"}, (), "query failed")]
    for paths, refused, match in cases:
        made.clear()
        opener = opener_for(paths, refused)
        if paths[2] == "boom":
            def opener(pid, inner=opener):
                process = inner(pid)
                if pid == 2:
                    process.image_path = lambda: (_ for _ in ()).throw(OSError("query failed"))
                return process
        with pytest.raises(OSError, match=match):
            testgame.open_games(game, opener=opener, names=names, strict=True)
        assert made and all(p.released for p in made)
        made.clear()
        held = testgame.open_games(game, opener=opener, names=names)
        assert [p.pid for p in held] == [1]
    # Strict still skips what it can classify: a process outside the root,
    # or one that exited before it was opened.
    held = testgame.open_games(game, opener=lambda pid: None if pid == 2 else FakeProcess(
        str(game.parent / "other/swfoc.exe"), pid=pid), names=names, strict=True)
    assert held == []


def test_running_games_default_releases_every_handle(game, monkeypatch):
    opened = []

    def watch(cls, pid):
        opened.append(FakeProcess(str(game / "swfoc.exe") if pid == 7 else "C:/elsewhere/swfoc.exe", pid=pid))
        return opened[-1]
    monkeypatch.setattr(testgame, "process_names", lambda: [(7, "swfoc.exe"), (8, "swfoc.exe")])
    monkeypatch.setattr(testgame.GameProcess, "watch", classmethod(watch))
    assert testgame.running_games(game) == [7]
    assert len(opened) == 2 and all(p.released for p in opened)


def test_detection_failure_releases_what_it_held(game):
    held = []

    def opener(pid):
        if pid == 3:
            raise RuntimeError("broken")
        held.append(FakeProcess(str(game / "swfoc.exe"), pid=pid))
        return held[-1]
    with pytest.raises(RuntimeError):
        testgame.open_games(game, opener=opener, names=lambda: [(1, "swfoc.exe"), (2, "swfoc.exe"), (3, "swfoc.exe")])
    assert len(held) == 2 and all(p.released for p in held)


@pytest.mark.skipif(os.name != "nt", reason="the Toolhelp listing is Windows only")
def test_real_listing_reads_names_only():
    """The snapshot names processes without opening any; detection over it
    with a fake opener asks only for the game-named ones."""
    names = testgame.process_names()
    assert any(pid == os.getpid() for pid, _name in names)
    asked = []
    testgame.open_games("C:/no such game", opener=lambda pid: asked.append(pid), names=lambda: names)
    game_named = {pid for pid, name in names if name.casefold() in ("swfoc.exe", "starwarsg.exe")}
    assert set(asked) == game_named


def test_no_test_reaches_a_real_process_handle():
    """conftest's guard: the primitives every handle and path read go
    through refuse in every test, so a missing fake fails instead of acting."""
    for opener in (testgame.GameProcess.open, testgame.GameProcess.watch):
        with pytest.raises(AssertionError, match="real process primitive"):
            opener(os.getpid())
    with pytest.raises(AssertionError, match="real process primitive"):
        testgame._open_process(0x1000, os.getpid())
    with pytest.raises(AssertionError, match="real process primitive"):
        testgame._query_image(None)
    with pytest.raises(AssertionError, match="real process primitive"):
        testgame.close_game(os.getpid(), Path(os.__file__).parent)



def test_monkeypatch_undo_cannot_drop_the_guard(game, monkeypatch):
    """the guard has its own session-long MonkeyPatch, so a
    test's ``monkeypatch.undo()`` leaves it in place. It fails closed: the
    handle primitives, ``subprocess.Popen``, ``os.startfile`` and
    ``testgame.launch``'s default launcher all refuse the game. The paths
    here do not exist, so even without the guard nothing could start."""
    import subprocess
    monkeypatch.setattr(testgame, "HANDOVER_SECONDS", 1.0)
    monkeypatch.undo()                                     # what an earlier run test did
    with pytest.raises(AssertionError, match="real process primitive"):
        testgame._query_image(None)
    with pytest.raises(AssertionError, match="real process primitive"):
        testgame._close_handle(None)
    with pytest.raises(AssertionError, match="real process primitive"):
        testgame._open_process(0x1000, os.getpid())
    missing = game / "missing"
    for name in ("swfoc.exe", "StarWarsG.exe", "SWFOC.EXE"):
        with pytest.raises(AssertionError, match="launched the game"):
            subprocess.Popen([str(missing / name), "MODPATH=Mods\\Test"])
        with pytest.raises(AssertionError, match="launched the game"):
            subprocess.Popen(f'"{missing / name}" WINDOWED')
    assert issubclass(subprocess.Popen, subprocess.Popen.__mro__[1])     # isinstance keeps working
    assert subprocess.Popen.__mro__[1].__name__ == "Popen"
    if hasattr(os, "startfile"):
        with pytest.raises(AssertionError, match="started the game"):
            os.startfile(str(missing / "swfoc.exe"))
    with pytest.raises(AssertionError, match="launched the game"):
        testgame.launch(game, game / "Mods/Test", True)    # the default launcher


def test_guard_checks_the_effective_executable(game):
    """the guard reads the executable the process would run: the
    ``executable`` keyword, its positional place (third), a list's first
    element and a command line's first token. Paths here do not exist."""
    import subprocess
    missing = game / "missing"
    refused = [
        ((["python"],), {"executable": str(missing / "swfoc.exe")}),
        ((["python"], -1, str(missing / "StarWarsG.exe")), {}),
        (([missing / "STARWARSG.EXE", "WINDOWED"],), {}),
        ((f'"{missing / "swfoc.exe"}" MODPATH=Mods\\Test',), {}),
        ((f'{missing / "swfoc.exe"} WINDOWED',), {}),
        ((str(missing / "swfoc.exe").encode(),), {}),
    ]
    for args, options in refused:
        with pytest.raises(AssertionError, match="launched the game"):
            subprocess.Popen(*args, **options)


def test_guard_allows_commands_that_only_mention_the_game():
    """a command whose executable is not the game runs, even with
    ``swfoc.exe`` in an argument (this starts a Python child, not a game)."""
    import subprocess
    import sys
    done = subprocess.run([sys.executable, "-c", "print('swfoc.exe StarWarsG.exe')"],
                          capture_output=True, text=True, timeout=60)
    assert done.returncode == 0 and "swfoc.exe" in done.stdout
    done = subprocess.run(f'"{sys.executable}" -c "import sys; print(sys.argv[1])" swfoc.exe',
                          capture_output=True, text=True, timeout=60)
    assert done.returncode == 0 and done.stdout.strip() == "swfoc.exe"
    # Unquoted, the game's path is an argument of the executable before it.
    done = subprocess.run(f'{sys.executable} -c "import sys; print(sys.argv[1])" C:/game/swfoc.exe',
                          capture_output=True, text=True, timeout=60)
    assert done.returncode == 0 and done.stdout.strip() == "C:/game/swfoc.exe"


@pytest.fixture
def inert_popen(monkeypatch):
    """The real Popen's constructor replaced by a recorder: what the guard
    lets through is recorded, and nothing starts."""
    import subprocess
    base = subprocess.Popen.__mro__[1]
    started = []
    monkeypatch.setattr(base, "__init__", lambda self, args, *rest, **options: started.append((args, options)))
    return started


def test_guard_refuses_extensionless_game_commands(game, inert_popen):
    """CreateProcess adds .exe to a name without an extension, so
    ``swfoc`` and ``StarWarsG`` start the game too."""
    import subprocess
    missing = game / "missing"
    for args in (["swfoc"], ["STARWARSG"], "StarWarsG", "swfoc WINDOWED", f'"{missing / "swfoc"}" MODPATH=x',
                 [str(missing / "StarWarsG"), "WINDOWED"], f"{missing / 'swfoc'}"):
        with pytest.raises(AssertionError, match="launched the game"):
            subprocess.Popen(args)
    for executable in ("swfoc", str(missing / "StarWarsG")):
        with pytest.raises(AssertionError, match="launched the game"):
            subprocess.Popen(["python"], executable=executable)
    assert inert_popen == []


def test_guard_executable_override_decides_alone(game, inert_popen):
    """when ``executable`` is given it is what runs, so it alone
    decides: a game name in args[0] is only the program's argv[0]."""
    import subprocess
    import sys
    subprocess.Popen(["swfoc.exe", "-c", "pass"], executable=sys.executable)
    subprocess.Popen("StarWarsG.exe -c pass", None, sys.executable)
    assert [args for args, _options in inert_popen] == [["swfoc.exe", "-c", "pass"], "StarWarsG.exe -c pass"]
    with pytest.raises(AssertionError, match="launched the game"):
        subprocess.Popen([sys.executable], executable=str(game / "missing/swfoc.exe"))

# -- closing a game ------------------------------------------------------------

def test_close_game_asks_then_terminates_after_timeout(game):
    clock = FakeClock()
    stubborn = FakeProcess(str(game / "StarWarsG.exe"), pid=42, clock=clock)
    start = clock.now
    assert testgame.close_game(42, game, timeout=10.0, wait=clock.sleep, opener=lambda pid: stubborn, clock=clock)
    assert stubborn.calls[0] == ("close", start)                  # asked first
    (kind, when), = stubborn.calls[1:]
    assert kind == "terminate" and 10.0 <= when - start < 10.5    # then terminated after the timeout
    assert stubborn.released

    clock = FakeClock()
    polite = FakeProcess(str(game / "swfoc.exe"), pid=43, exits_after=3.0, clock=clock)
    assert testgame.close_game(43, game, wait=clock.sleep, opener=lambda pid: polite, clock=clock)
    assert [kind for kind, _ in polite.calls] == ["close"]      # exited on request: never terminated
    assert clock.now - 100.0 < 4.0


def test_terminate_rechecks_the_path_through_the_held_handle(game, tmp_path):
    """Right before terminating, the closer reads the path again through its
    handle: unreadable or outside the root, it refuses visibly and does not
    terminate."""
    for later in (None, str(tmp_path / "other/swfoc.exe")):
        clock = FakeClock()
        process = FakeProcess(str(game / "swfoc.exe"), pid=9, clock=clock)
        closer = testgame.GameCloser(process, game, timeout=10.0, clock=clock)
        assert closer.step() == "closing"
        process.path = later                                     # what the handle now reports
        clock.sleep(10.0)
        assert closer.step() == "refused"
        assert [kind for kind, _ in process.calls] == ["close"] and process.released
        assert "was not terminated" in closer.message


def test_closer_records_whether_it_asked_the_process(game):
    """a close that found the process already gone did not end it
    (``acted`` False): a launcher that exited by itself is a hand-over, not a
    launcher Test again closed."""
    clock = FakeClock()
    gone = FakeProcess(str(game / "swfoc.exe"), pid=3, exits_after=0, clock=clock)
    closer = testgame.GameCloser(gone, game, clock=clock)
    assert closer.step() == "closed" and not closer.acted
    live = FakeProcess(str(game / "swfoc.exe"), pid=4, exits_after=1.0, clock=clock)
    closer = testgame.GameCloser(live, game, clock=clock)
    assert closer.step() == "closing" and closer.acted
    clock.sleep(2.0)
    assert closer.step() == "closed" and closer.acted


def test_close_game_refuses_a_process_outside_the_game_root(game, tmp_path):
    clock = FakeClock()
    other = FakeProcess(str(tmp_path / "other/swfoc.exe"), pid=9, clock=clock)
    closer = testgame.GameCloser(other, game, clock=clock)
    assert closer.step() == "refused"
    assert other.calls == [] and other.released
    assert "is not the game under the game folder" in closer.message and "not asked to close" in closer.message
    unknown = FakeProcess(None, pid=9, clock=clock)
    assert testgame.GameCloser(unknown, game, clock=clock).step() == "refused"
    assert unknown.calls == [] and unknown.released


def test_closer_acts_only_on_the_held_process(game):
    """The closer is given the held process, never a bare id: a process that
    exited while the user was asked is reported closed, and nothing else is
    opened or touched."""
    clock = FakeClock()
    gone = FakeProcess(str(game / "swfoc.exe"), pid=11, exits_after=0.0, clock=clock)
    closer = testgame.GameCloser(gone, game, clock=clock)
    assert closer.step() == "closed" and gone.calls == [] and gone.released
    assert "opener" not in testgame.GameCloser.__init__.__code__.co_varnames


def test_close_game_resolves_every_outcome_within_its_bounds(game):
    clock = FakeClock()
    assert testgame.close_game(5, game, wait=clock.sleep, opener=lambda pid: None, clock=clock)  # already gone

    def denied(pid):
        raise PermissionError("access denied")
    assert not testgame.close_game(5, game, wait=clock.sleep, opener=denied, clock=clock)
    # A game that survives its termination fails after the grace, never loops.
    zombie = FakeProcess(str(game / "swfoc.exe"), pid=6, dies_on_terminate=False, clock=clock)
    closer = testgame.GameCloser(zombie, game, timeout=10.0, clock=clock)
    steps = 0
    while not closer.done:
        closer.step()
        clock.sleep(0.25)
        steps += 1
        assert steps < 200
    assert closer.state == "failed" and "did not exit" in closer.message
    assert [kind for kind, _ in zombie.calls] == ["close", "terminate"] and zombie.released
    assert closer.step() == "failed" and len(zombie.calls) == 2
    # An error from the handle ends the close, reported, with the handle released.
    broken = FakeProcess(str(game / "swfoc.exe"), pid=7, clock=clock)
    broken.alive = lambda: (_ for _ in ()).throw(OSError("handle broke"))
    closer = testgame.GameCloser(broken, game, clock=clock)
    assert closer.step() == "failed" and "handle broke" in closer.message and broken.released


def test_cancel_releases_without_closing(game):
    clock = FakeClock()
    process = FakeProcess(str(game / "swfoc.exe"), pid=8, clock=clock)
    closer = testgame.GameCloser(process, game, clock=clock)
    closer.step()
    closer.cancel()
    clock.sleep(20)
    assert closer.step() == "cancelled" and process.released
    assert [kind for kind, _ in process.calls] == ["close"]       # no terminate after the cancel


# -- watching a launched game ------------------------------------------------------

class FakeLaunch:
    def __init__(self, pid=900):
        self.code, self.pid = None, pid

    def poll(self):
        return self.code


class Table:
    """Running game-named processes and the handles opened on them."""

    def __init__(self, game, clock):
        self.game, self.clock, self.rows, self.listings, self.opened = game, clock, {}, 0, []

    def names(self):
        self.listings += 1
        return [(pid, Path(path).name) for pid, path in sorted(self.rows.items())]

    def opener(self, pid):
        if pid not in self.rows:
            return None
        process = FakeProcess(self.rows[pid], pid=pid, clock=self.clock)
        self.opened.append(process)
        return process


def test_watch_follows_the_launcher_then_the_game_it_starts(game, tmp_path):
    """swfoc.exe starts StarWarsG.exe and exits: once a game is held, a step
    only checks handles; the run ends when no game is left."""
    clock = FakeClock()
    table = Table(game, clock)
    table.rows = {31: str(game / "StarWarsG.exe"), 40: str(tmp_path / "other/swfoc.exe")}
    launched = FakeLaunch()
    watch = testgame.GameWatch(game, launched, opener=table.opener, names=table.names, clock=clock)
    assert watch.step() == "running" and watch.phase == "playing" and watch.pids == [31]
    for _ in range(5):
        assert watch.step() == "running"
    assert table.listings == 1                                   # held: no more listings
    launched.code = 0
    assert watch.step() == "running" and table.listings == 1
    held = next(p for p in table.opened if p.pid == 31)
    held.exits_at = clock.now
    del table.rows[31]
    assert watch.step() == "exited" and table.listings == 2 and held.released
    assert all(p.released for p in table.opened)
    assert watch.step() == "exited" and table.listings == 2       # resolved: nothing more is read


def test_watch_handover_is_bounded(game):
    """The launcher exited and no game has appeared: the watch waits in the
    hand-over for at most ``handover`` seconds, then ends."""
    clock = FakeClock()
    table = Table(game, clock)
    launched = FakeLaunch()
    watch = testgame.GameWatch(game, launched, opener=table.opener, names=table.names, clock=clock, handover=10.0)
    assert watch.step() == "running" and watch.phase == "starting"
    launched.code = 0
    assert watch.step() == "running" and watch.phase == "handover"
    clock.sleep(9.0)
    assert watch.step() == "running" and watch.phase == "handover"
    clock.sleep(1.5)
    assert watch.step() == "exited" and "no game process appeared" in watch.message
    # A game that appears inside the hand-over is followed.
    clock = FakeClock()
    table = Table(game, clock)
    launched = FakeLaunch()
    launched.code = 0
    watch = testgame.GameWatch(game, launched, opener=table.opener, names=table.names, clock=clock, handover=10.0)
    assert watch.step() == "running" and watch.phase == "handover"
    table.rows[50] = str(game / "StarWarsG.exe")
    clock.sleep(5.0)
    assert watch.step() == "running" and watch.phase == "playing" and watch.pids == [50]



def test_watch_hands_over_after_a_listed_launcher_exits(game):
    """the launcher is listed and held from the first step,
    and that is not the game. When it exits, the watch waits in the hand-over
    until the game appears or ``handover`` seconds pass."""
    clock = FakeClock()
    table = Table(game, clock)
    launched = FakeLaunch(pid=900)
    table.rows = {900: str(game / "swfoc.exe")}
    watch = testgame.GameWatch(game, launched, opener=table.opener, names=table.names, clock=clock, handover=10.0)
    assert watch.step() == "running" and watch.phase == "starting" and watch.pids == [900]
    assert not watch.found
    launched.code = 0
    table.opened[0].exits_at = clock.now
    del table.rows[900]
    assert watch.step() == "running" and watch.phase == "handover" and table.opened[0].released
    clock.sleep(5.0)
    assert watch.step() == "running" and watch.phase == "handover"
    table.rows[50] = str(game / "StarWarsG.exe")
    assert watch.step() == "running" and watch.phase == "playing" and watch.pids == [50]
    # No game after the listed launcher: the bound ends it, reported.
    clock = FakeClock()
    table = Table(game, clock)
    launched = FakeLaunch(pid=900)
    table.rows = {900: str(game / "swfoc.exe")}
    watch = testgame.GameWatch(game, launched, opener=table.opener, names=table.names, clock=clock, handover=10.0)
    assert watch.step() == "running" and watch.phase == "starting"
    launched.code = 0
    table.opened[0].exits_at = clock.now
    del table.rows[900]
    assert watch.step() == "running" and watch.phase == "handover"
    clock.sleep(10.5)
    assert watch.step() == "exited" and "no game process appeared" in watch.message
    assert all(p.released for p in table.opened)


def test_watch_failed_listing_after_the_launcher_exit_is_already_the_handover(game):
    """the hand-over starts when the launcher's exit is seen, before
    the listing, which can fail: a failed listing never leaves the watch
    ``starting`` with no launcher. One failed listing, then an empty one."""
    clock = FakeClock()
    table = Table(game, clock)
    launched = FakeLaunch()
    failing = {"count": 0}

    def names():
        if failing["count"]:
            failing["count"] -= 1
            raise OSError("listing failed")
        return table.names()
    watch = testgame.GameWatch(game, launched, opener=table.opener, names=names, clock=clock, handover=10.0)
    assert watch.step() == "running" and watch.phase == "starting"
    launched.code, failing["count"] = 0, 1
    assert watch.step() == "running" and watch.phase == "handover" and watch.launcher is None
    assert watch.failures == 1 and "listing failed" in watch.error
    assert watch.step() == "running" and watch.phase == "handover" and watch.failures == 0
    clock.sleep(10.5)
    assert watch.step() == "exited" and "no game process appeared" in watch.message


def test_watch_of_a_direct_game_launch_plays_and_ends_without_handover(game):
    """launching StarWarsG.exe itself launches the game, not a
    bootstrap launcher: it plays at once, and its exit ends the run."""
    for listed in (False, True):
        clock = FakeClock()
        table = Table(game, clock)
        launched = FakeLaunch(pid=900)
        if listed:
            table.rows = {900: str(game / "StarWarsG.exe")}
        watch = testgame.GameWatch(game, launched, opener=table.opener, names=table.names, clock=clock,
                                   handover=10.0, executable=game / "StarWarsG.exe")
        assert watch.step() == "running" and watch.phase == "playing" and watch.found
        launched.code = 0
        for process in table.opened:
            process.exits_at = clock.now
        table.rows.clear()
        assert watch.step() == "exited" and "no game process appeared" not in watch.message
        assert all(p.released for p in table.opened)
    # swfoc.exe, or no executable named, is a bootstrap launcher.
    watch = testgame.GameWatch(game, FakeLaunch(), opener=lambda pid: None, names=lambda: [],
                               executable=game / "swfoc.exe")
    assert watch.step() == "running" and watch.phase == "starting"


def test_watch_launcher_closed_by_test_again_starts_no_handover(game):
    clock = FakeClock()
    table = Table(game, clock)
    launched = FakeLaunch()
    watch = testgame.GameWatch(game, launched, opener=table.opener, names=table.names, clock=clock, handover=10.0)
    assert watch.step() == "running" and watch.phase == "starting"
    watch.launcher_was_closed()
    launched.code = 1
    assert watch.step() == "exited" and "closed" in watch.message


def test_failed_watch_stays_unresolved_while_its_launcher_may_run(game):
    """a watch that failed may still own a process: while its
    launcher has not reported an exit, or its game may still appear within
    the hand-over, it is unresolved (the gate refuses)."""
    clock = FakeClock()
    launched = FakeLaunch()
    watch = testgame.GameWatch(game, launched, opener=lambda pid: None,
                               names=lambda: (_ for _ in ()).throw(OSError("no listing")), clock=clock, handover=10.0)
    for _ in range(testgame.GameWatch.MAX_FAILURES):
        watch.step()
    assert watch.state == "failed" and watch.unresolved()
    launched.code = 0                                          # it exits: the hand-over bound runs
    assert watch.unresolved()
    clock.sleep(10.5)
    assert not watch.unresolved()
    # A poll that keeps failing stays unresolved; a game seen before the
    # failure is listed by the gate itself, so that watch is resolved.
    launched = FakeLaunch()
    launched.poll = lambda: (_ for _ in ()).throw(OSError("poll failed"))
    watch = testgame.GameWatch(game, launched, opener=lambda pid: None, names=lambda: [], clock=clock)
    assert watch.step() == "failed" and watch.unresolved()
    table = Table(game, clock)
    table.rows = {31: str(game / "StarWarsG.exe")}
    launched = FakeLaunch()
    launched.code = 0
    watch = testgame.GameWatch(game, launched, opener=table.opener, names=table.names, clock=clock)
    assert watch.step() == "running" and watch.phase == "playing"
    table.opened[0].alive = lambda: (_ for _ in ()).throw(OSError("wait failed"))
    assert watch.step() == "failed" and not watch.unresolved()
    assert not testgame.GameWatch(game, None).unresolved()

def test_watch_ends_and_reports_when_the_listing_keeps_failing(game):
    launched = FakeLaunch()
    launched.code = 1

    def broken():
        raise OSError("snapshot failed")
    watch = testgame.GameWatch(game, launched, opener=lambda pid: None, names=broken)
    limit = testgame.GameWatch.MAX_FAILURES
    states = [watch.step() for _ in range(limit + 2)]
    assert states[:limit - 1] == ["running"] * (limit - 1) and states[limit - 1:] == ["failed"] * 3
    assert "snapshot failed" in watch.message


def test_watch_errors_end_it_reported_with_the_handles_released(game):
    clock = FakeClock()
    table = Table(game, clock)
    table.rows = {31: str(game / "StarWarsG.exe")}
    launched = FakeLaunch()
    watch = testgame.GameWatch(game, launched, opener=table.opener, names=table.names, clock=clock)
    assert watch.step() == "running"

    def broken_poll():
        raise OSError("poll failed")
    launched.poll = broken_poll
    assert watch.step() == "failed" and "poll failed" in watch.message
    assert all(p.released for p in table.opened)
    # A held handle whose check raises ends it the same way.
    table = Table(game, clock)
    table.rows = {32: str(game / "StarWarsG.exe")}
    watch = testgame.GameWatch(game, None, opener=table.opener, names=table.names, clock=clock)
    assert watch.step() == "running"
    table.opened[0].alive = lambda: (_ for _ in ()).throw(OSError("wait failed"))
    assert watch.step() == "failed" and "wait failed" in watch.message and table.opened[0].released


def test_watch_cancel_releases_without_acting(game):
    clock = FakeClock()
    table = Table(game, clock)
    table.rows = {31: str(game / "StarWarsG.exe")}
    watch = testgame.GameWatch(game, FakeLaunch(), opener=table.opener, names=table.names, clock=clock)
    watch.step()
    watch.cancel()
    assert watch.state == "cancelled" and all(p.released for p in table.opened)
    assert all(p.calls == [] for p in table.opened)
    assert watch.step() == "cancelled"


def test_game_process_finalizer_closes_a_forgotten_handle(monkeypatch):
    closed = []
    monkeypatch.setattr(testgame, "_close_handle", closed.append)
    process = testgame.GameProcess(5, 1234)
    process.release()
    process.release()
    assert closed == [1234] and process.released
    import gc
    forgotten = testgame.GameProcess(6, 5678)
    del forgotten
    gc.collect()
    assert closed == [1234, 5678]



class FakeKernel:
    """``WaitForSingleObject`` returning one code; nothing else is called."""

    def __init__(self, code):
        self.code, self.waits = code, []

    def WaitForSingleObject(self, handle, milliseconds):
        self.waits.append((handle, milliseconds))
        return self.code


@pytest.mark.parametrize("code, alive", [(0x0, False), (0x102, True), (0xFFFFFFFF, None), (0x80, None)])
def test_game_process_wait_codes(monkeypatch, code, alive):
    """WAIT_OBJECT_0 is an exit and WAIT_TIMEOUT a running
    process. WAIT_FAILED, or anything else, raises with the code: it is
    never taken for an exit."""
    closed = []
    monkeypatch.setattr(testgame, "_close_handle", closed.append)
    kernel = FakeKernel(code)
    monkeypatch.setattr(testgame, "_kernel32", kernel, raising=False)
    process = testgame.GameProcess(7, 4321)
    try:
        if alive is None:
            with pytest.raises(OSError, match=f"{code:#x}"):
                process.alive()
        else:
            assert process.alive() is alive
        assert kernel.waits == [(4321, 0)]
    finally:
        process.release()
    assert closed == [4321]


def test_failed_waits_end_closer_and_watch_failed_with_handles_released(game, monkeypatch):
    closed = []
    monkeypatch.setattr(testgame, "_close_handle", closed.append)
    monkeypatch.setattr(testgame, "_query_image", lambda handle: str(game / "StarWarsG.exe"))
    monkeypatch.setattr(testgame, "_kernel32", FakeKernel(0xFFFFFFFF), raising=False)
    closer = testgame.GameCloser(testgame.GameProcess(8, 801), game, clock=FakeClock())
    assert closer.step() == "failed" and "0xffffffff" in closer.message and closed == [801]
    clock = FakeClock()
    watch = testgame.GameWatch(game, None, opener=lambda pid: testgame.GameProcess(pid, 900 + pid),
                               names=lambda: [(9, "StarWarsG.exe")], clock=clock)
    assert watch.step() == "running" and watch.pids == [9]
    assert watch.step() == "failed" and "0xffffffff" in watch.message
    assert closed == [801, 909] and watch.pids == []

# -- the slot preview ------------------------------------------------------------

def test_slot_preview_path_and_refusal_inside_game_data(game, tmp_path, monkeypatch):
    monkeypatch.setattr(testgame.gamedata, "find_game_roots", lambda: [game])
    mod = game / "Mods/Test"
    assert testgame.slot_preview_path(mod, "_mp_land_utapau") == (
        mod / "Data/Art/Textures/_MP_LAND_UTAPAU.DDS").resolve()
    external = tmp_path / "external mod"
    assert testgame.slot_preview_path(external, "_MP_SPACE_X", game_root=game) == (
        external / "Data/Art/Textures/_MP_SPACE_X.DDS").resolve()
    for folder in (game, game / "Data", game / "Data/Art"):
        with pytest.raises(ValueError, match="game"):
            testgame.slot_preview_path(folder, "_MP_LAND_X", game_root=game)
        with pytest.raises(ValueError, match="game"):
            testgame.slot_preview_path(folder, "_MP_LAND_X")      # the found installs refuse too
    for slot in ("", "UTAPAU", "../_MP_LAND_X", "_MP_LAND_X.TED"):
        with pytest.raises(ValueError, match="Slot"):
            testgame.slot_preview_path(mod, slot)


def test_preview_backup_once_when_not_ours(tmp_path):
    path = tmp_path / "Data/Art/Textures/_MP_LAND_X.DDS"
    assert testgame.preview_backup(path, None) is None           # nothing on disk
    path.parent.mkdir(parents=True)
    path.write_bytes(b"the mapper's own preview")
    ours = testgame.file_hash(path)
    assert testgame.preview_backup(path, ours) is None           # the file we wrote: no copy
    backup = testgame.preview_backup(path, "0" * 64)
    assert backup == path.with_name("_MP_LAND_X.DDS.bak")
    assert backup.read_bytes() == b"the mapper's own preview" and path.exists()
    # Once: the same file again needs no second copy.
    assert testgame.preview_backup(path, "0" * 64) == backup
    assert sorted(p.name for p in path.parent.iterdir()) == ["_MP_LAND_X.DDS", "_MP_LAND_X.DDS.bak"]
    # A different file never overwrites an earlier backup.
    path.write_bytes(b"another file of the mapper's")
    second = testgame.preview_backup(path, None)
    assert second.name == "_MP_LAND_X.DDS.bak2" and backup.read_bytes() == b"the mapper's own preview"
    assert second.read_bytes() == b"another file of the mapper's"


def test_preview_backup_never_replaces_a_backup_written_meanwhile(tmp_path, monkeypatch):
    """Another writer takes ``.bak`` between the check and the publication:
    ours is never published over it, and goes to the next free name."""
    path = tmp_path / "_MP_LAND_X.DDS"
    path.write_bytes(b"the mapper's preview")
    link = os.link
    raced = []

    def interleaved(source, target):
        if not raced:
            raced.append(target)
            Path(target).write_bytes(b"another writer's backup")
        return link(source, target)
    monkeypatch.setattr(testgame.os, "link", interleaved)
    backup = testgame.preview_backup(path, None)
    assert Path(raced[0]).name == "_MP_LAND_X.DDS.bak"
    assert (tmp_path / "_MP_LAND_X.DDS.bak").read_bytes() == b"another writer's backup"
    assert backup.name == "_MP_LAND_X.DDS.bak2" and backup.read_bytes() == b"the mapper's preview"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["_MP_LAND_X.DDS", "_MP_LAND_X.DDS.bak",
                                                          "_MP_LAND_X.DDS.bak2"]


def test_preview_backup_publishes_without_replacement_when_links_fail(tmp_path, monkeypatch):
    """Where hard links are unsupported, the copy is renamed onto a new name,
    which refuses an existing target too."""
    path = tmp_path / "_MP_LAND_X.DDS"
    path.write_bytes(b"the mapper's preview")

    def no_links(*args):
        raise OSError("links unsupported")
    monkeypatch.setattr(testgame.os, "link", no_links)
    if os.name != "nt":
        with pytest.raises(OSError, match="links unsupported"):
            testgame.preview_backup(path, None)
        return
    rename = os.rename
    raced = []

    def interleaved(source, target):
        if not raced:
            raced.append(target)
            Path(target).write_bytes(b"another writer's backup")
        return rename(source, target)
    monkeypatch.setattr(testgame.os, "rename", interleaved)
    backup = testgame.preview_backup(path, None)
    assert backup.name == "_MP_LAND_X.DDS.bak2"
    assert (tmp_path / "_MP_LAND_X.DDS.bak").read_bytes() == b"another writer's backup"


def test_preview_backup_failure_keeps_the_original(tmp_path, monkeypatch):
    path = tmp_path / "_MP_LAND_X.DDS"
    path.write_bytes(b"precious")

    def fail(*args):
        raise OSError("disk full")
    monkeypatch.setattr(testgame.os, "link", fail)
    monkeypatch.setattr(testgame.os, "rename", fail)
    with pytest.raises(OSError, match="disk full"):
        testgame.preview_backup(path, None)
    assert path.read_bytes() == b"precious"
    assert [p.name for p in tmp_path.iterdir()] == ["_MP_LAND_X.DDS"]


def test_write_slot_preview_is_atomic_and_returns_its_hash(game, tmp_path, monkeypatch):
    monkeypatch.setattr(testgame.gamedata, "find_game_roots", lambda: [game])
    image = np.zeros((512, 512, 4), np.uint8)
    image[..., 0], image[..., 3] = 200, 255
    path = testgame.slot_preview_path(game / "Mods/Test", "_MP_LAND_X")
    written, digest = testgame.write_slot_preview(path, image)
    assert written == path and digest == hashlib.sha256(path.read_bytes()).hexdigest()
    from tededit.dds import decode_dds
    assert decode_dds(path.read_bytes()).shape == (512, 512, 4)
    before = path.read_bytes()

    def fail(*args):
        raise OSError("replace failed")
    monkeypatch.setattr(testgame.os, "replace", fail)
    image[..., 1] = 90
    with pytest.raises(OSError, match="replace failed"):
        testgame.write_slot_preview(path, image)
    assert path.read_bytes() == before                           # the old preview survives
    assert [p.name for p in path.parent.iterdir()] == [path.name]
    with pytest.raises(ValueError, match="512"):
        testgame.write_slot_preview(path, np.zeros((4, 4, 4), np.uint8))


# -- logs ------------------------------------------------------------------------

def test_log_dir_is_the_game_log_folder(game):
    assert testgame.log_dir(game) == Path(game) / "log"


def test_log_changes_new_and_modified_only(tmp_path):
    folder = tmp_path / "log"
    assert testgame.log_snapshot(folder) == {}                     # no folder yet
    folder.mkdir()
    (folder / "CrashLog.txt").write_text("old crash")
    (folder / "PGCrashCollector.txt").write_text("collector")
    (folder / "sub").mkdir()
    before = testgame.log_snapshot(folder)
    assert set(before) == {"CrashLog.txt", "PGCrashCollector.txt"}
    assert testgame.log_changes(before, folder) == []
    (folder / "CrashLog.txt").write_text("a new, longer crash")      # modified (size)
    stamp = before["PGCrashCollector.txt"][1]
    os.utime(folder / "PGCrashCollector.txt", ns=(stamp + 5_000_000_000, stamp + 5_000_000_000))  # touched
    (folder / "New.log").write_text("new")                           # new
    (folder / "sub" / "Nested.txt").write_text("not listed")
    changes = testgame.log_changes(before, folder)
    assert [p.name for p in changes] == ["CrashLog.txt", "New.log", "PGCrashCollector.txt"]
    assert all(p.parent == folder for p in changes)
    (folder / "New.log").unlink()                                    # removed files are not changes
    assert [p.name for p in testgame.log_changes(before, folder)] == ["CrashLog.txt", "PGCrashCollector.txt"]
    assert testgame.log_changes(before, tmp_path / "missing") == []


def test_log_access_failures_raise_instead_of_reading_empty(tmp_path, monkeypatch):
    """A missing folder is empty; a folder or file that cannot be read is a
    failure, never an empty result."""
    folder = tmp_path / "log"
    folder.mkdir()
    (folder / "CrashLog.txt").write_text("crash")
    scandir = os.scandir

    def refused(path):
        raise PermissionError("access denied")
    monkeypatch.setattr(testgame.os, "scandir", refused)
    with pytest.raises(PermissionError):
        testgame.log_snapshot(folder)
    with pytest.raises(PermissionError):
        testgame.log_changes({}, folder)

    class Entry:
        name = "CrashLog.txt"

        def is_file(self):
            return True

        def stat(self):
            raise PermissionError("stat refused")
    monkeypatch.setattr(testgame.os, "scandir", lambda path: iter([Entry()]))
    with pytest.raises(PermissionError, match="stat refused"):
        testgame.log_snapshot(folder)
    monkeypatch.setattr(testgame.os, "scandir", scandir)
    assert set(testgame.log_snapshot(folder)) == {"CrashLog.txt"}


def test_read_log_tail_decodes_and_caps(tmp_path):
    plain = tmp_path / "CrashLog.txt"
    plain.write_bytes(b"line one\r\nline two\r\n")
    assert testgame.read_log(plain) == "line one\nline two\n"
    wide = tmp_path / "Wide.txt"
    wide.write_bytes("\ufeffunicode log".encode("utf-16-le"))
    assert testgame.read_log(wide) == "unicode log"
    big = tmp_path / "Big.txt"
    big.write_bytes(b"x" * 100 + b"tail")
    text = testgame.read_log(big, limit=10)
    assert text.endswith("xxxxxxtail") and "first" in text.splitlines()[0]
    assert testgame.read_log(tmp_path / "gone.txt").startswith("Could not read")


@pytest.mark.parametrize("encoding, mark", [("utf-16-le", b"\xff\xfe"), ("utf-16-be", b"\xfe\xff")])
@pytest.mark.parametrize("limit", [9, 10, 11, 12])
def test_read_log_utf16_tail_keeps_its_encoding_and_code_units(tmp_path, encoding, mark, limit):
    """The encoding mark is read from the start of the file, and the tail
    starts on a code unit, whatever the limit."""
    body = "first line\r\nthe crash: ÄÖ\r\n"
    path = tmp_path / "Wide.txt"
    path.write_bytes(mark + body.encode(encoding))
    text = testgame.read_log(path, limit=limit)
    first, tail = text.split("\n", 1)
    assert "not shown" in first
    assert body.replace("\r\n", "\n").endswith(tail)
    assert len(tail) >= (limit - 1) // 2 - 1 and "\ufffd" not in tail
