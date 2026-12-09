import dataclasses
import json
import os
import re
import shutil
import sys
from collections.abc import Iterator
from types import ModuleType

import pytest
from PySide6.QtCore import QThread

import hang_guard
import worker_deaths

# Qt takes the first thread that touches it as the process's main thread, and the
# suite builds its QApplication only when a test asks for one. An agent test's AnyIO
# worker thread (QImage work) got there first in one xdist worker, and every
# application event filter (Legacy's classic style, the switch's input blocker, the
# menu bar's Alt release) then stayed silent for the rest of that worker.
QThread.currentThread()

# Read before isolated_session_state replaces it: the golden references live
# in the real profile, and the comparison only reads them.
_PROFILE = os.environ.get("LOCALAPPDATA")

# Windows the tests build start the thumbnail worker with this backend
# (main_window reads it, default "d3d"). The real D3D9 backend cannot serve the
# suite: under QT_QPA_PLATFORM=offscreen, which every tests/test_ui_*.py module
# sets, and wherever tededit/native/tedrender.dll is not built (any fresh
# worktree), the worker answers each job "Thumbnails need the Direct3D 9
# renderer" (tededit/thumbnails/worker.py, D3DBackend), and the generated
# installs' textures are not DDS anyway. Tests that wait for a card then time
# out after 15 s. So the suite defaults to the fake backend, as
# tools/run_natives.py does; tests of the real backend name it explicitly.
os.environ.setdefault("TEDEDIT_THUMBNAIL_BACKEND", "fake")

# Held because "import conftest" is unreliable: conftest files outside packages share that
# module name, and pytest replaces sys.modules["conftest"] with kernel/tests/conftest.py
# whenever both suites are collected.
_THIS_CONFTEST = sys.modules[__name__]


@pytest.fixture
def tests_conftest() -> ModuleType:
    """This module (tests/conftest.py), for tests that read its state or helpers."""
    return _THIS_CONFTEST


@pytest.fixture
def space_object_fields(monkeypatch):
    """Simulate a kernel whose object.position/rotation apply to space maps.

    The shipped kernel labels both fields land-only until the space evidence
    wave widens them; tests of the space move/rotate path opt in explicitly.
    """
    from tededit import kernel
    registry = kernel.import_kernel_module("ted_fields").REGISTRY
    for name in ("object.position", "object.rotation"):
        monkeypatch.setitem(registry, name, dataclasses.replace(registry[name], applicability="both"))


class _Profile:
    """Where the window settings (``main_window.QSettings``), LOCALAPPDATA
    (the thumbnail, game-data and template caches), APPDATA, the prefab
    library (TEDEDIT_USER_LIBRARY) and the autosave folder
    point: a temporary folder that is renewed, never restored.

    Each test starts on a fresh folder and, from its teardown until the next
    test starts, everything points at another fresh one, so nothing that
    outlives a test (a worker still running after its window closed, a test
    that undid its own monkeypatch, a module-scoped fixture) carries state
    into another test. Nothing is put back at the end of the session either:
    the process ends with it, and a worker or a window outliving it must not
    reach the user's registry key or profile. The golden references under
    the real LOCALAPPDATA stay readable through TEDEDIT_GOLDEN_DIR."""

    root = None
    seed = None          # a GameDataSeed in native runs (tests/conftest.py, below)

    def renew(self, root):
        root.mkdir(exist_ok=True)
        if _PROFILE and not os.environ.get("TEDEDIT_GOLDEN_DIR"):
            os.environ["TEDEDIT_GOLDEN_DIR"] = os.path.join(_PROFILE, "TED-Edit", "golden")
        os.environ["LOCALAPPDATA"] = str(root / "user")
        os.environ["TEDEDIT_AUTOSAVE_DIR"] = str(root / "autosave")
        # The prefab library (Phase 8 X5) and anything else under APPDATA.
        os.environ["TEDEDIT_USER_LIBRARY"] = str(root / "library")
        os.environ["APPDATA"] = str(root / "roaming")
        self.root = root
        if self.seed is not None:
            self.seed.plant(_game_cache(root / "user"))
        return root

    def settings(self, *args):
        """``main_window.QSettings``: whatever the arguments (the editor asks
        for ``("tededit", "tededit")``), the current folder's ini file.
        Instances on one file share their values within the process, so a
        value a fixture sets is the one a window built afterwards reads."""
        from PySide6.QtCore import QSettings
        return QSettings(str(self.root / "tededit.ini"), QSettings.Format.IniFormat)


def _game_cache(local):
    """gamedata._cache_dir() under the LOCALAPPDATA ``local``."""
    return os.path.join(str(local), "TED-Edit", "cache")


class GameDataSeed:
    """Native runs: the game-data caches a window's first start writes, put
    into each later test's fresh profile, as a user's second start finds
    them. Without it every native window rebuilt the type-name index and the
    object templates from the install (about 4-8 s of its 10-20 s start).

    Only two derived files are carried, both keyed by the install's content
    (gamedata._cache_key) and revalidated by their readers on every read:
    ``types-<key>-v<n>.json`` (gamedata.type_names) and ``templates-<key>-v1.json``
    (game_templates.load_or_build). Nothing else is: not the thumbnail cards
    or content hashes (test_real_map_thumbnail_heartbeat measures a cold
    thumbnail cache), not the zone or golden caches. The first window of
    each process starts cold and writes them, so the cold path still runs
    in every native process; TEDEDIT_NATIVE_COLD_CACHE=1 turns the seed off,
    as tools/run_natives.py does for the native_timing tier (the gates'
    own cold conditions; docs/testing-natives.md).
    The seed folder is exported as TEDEDIT_NATIVE_SEED_DIR, so the DPI child
    processes (tests/test_native_editing.py) start from it too."""

    PATTERNS = (re.compile(r"types-[0-9a-f]{64}-v\d+\.json"), re.compile(r"templates-[0-9a-f]{64}-v1\.json"))

    def __init__(self, folder):
        self.folder = folder
        os.makedirs(folder, exist_ok=True)
        os.environ["TEDEDIT_NATIVE_SEED_DIR"] = folder

    @classmethod
    def carried(cls, name):
        return any(pattern.fullmatch(name) for pattern in cls.PATTERNS)

    def plant(self, cache):
        names = [name for name in os.listdir(self.folder) if self.carried(name)]
        if names:
            os.makedirs(cache, exist_ok=True)
            for name in names:
                shutil.copyfile(os.path.join(self.folder, name), os.path.join(cache, name))

    def collect(self, cache):
        """Keep the carried files a test's windows wrote, once each: whole
        JSON files only (a reader that finds one torn rebuilds it anyway)."""
        if not os.path.isdir(cache):
            return
        for name in os.listdir(cache):
            target = os.path.join(self.folder, name)
            if not self.carried(name) or os.path.exists(target):
                continue
            try:
                with open(os.path.join(cache, name), encoding="utf-8") as handle:
                    json.load(handle)
            except (OSError, ValueError):
                continue
            temporary = target + ".partial"
            shutil.copyfile(os.path.join(cache, name), temporary)
            os.replace(temporary, target)


def _native_run():
    return sys.platform == "win32" and not _offscreen_platform()


@pytest.fixture(autouse=True, scope="session")
def isolated_profile(tmp_path_factory):
    """The redirect for the whole session, whatever the display mode, set
    before any test or fixture builds a window. A test that patches
    main_window.QSettings itself gets this factory back when its monkeypatch
    is undone, and the factory follows the current test's folder."""
    profile = _Profile()
    if _native_run() and os.environ.get("TEDEDIT_NATIVE_COLD_CACHE") != "1":
        profile.seed = GameDataSeed(os.environ.get("TEDEDIT_NATIVE_SEED_DIR")
                                    or str(tmp_path_factory.mktemp("gamedata-seed")))
    profile.renew(tmp_path_factory.mktemp("profile"))
    try:
        from tededit.ui import main_window
    except ImportError:
        return profile
    main_window.QSettings = profile.settings
    return profile


@pytest.fixture(autouse=True)
def isolated_session_state(isolated_profile, tmp_path_factory):
    """A fresh settings file, LOCALAPPDATA and autosave folder for each test,
    returned as their root; another fresh one from its teardown on.

    Independent of the test's monkeypatch, so undoing that cannot expose
    another test's state. Tests that need their own QSettings still patch
    main_window.QSettings themselves; that patch replaces this default.
    Window fixtures shared between files (tests/test_native_ui_modern.py's
    make_window among them) request this fixture by name, so a module that
    imports them from outside tests/, without this conftest, fails at setup
    instead of writing to the user's settings.
    """
    root = isolated_profile.renew(tmp_path_factory.mktemp("session"))
    yield root
    if isolated_profile.seed is not None:
        isolated_profile.seed.collect(_game_cache(root / "user"))
    isolated_profile.renew(root / "idle")


@pytest.fixture(autouse=True)
def offscreen_opengl_default(request: pytest.FixtureRequest) -> Iterator[None]:
    """Offscreen windows start on OpenGL until a test picks a renderer.

    The offscreen platform cannot present Direct3D 9, and most offscreen tests
    build a window from a blank settings file while stubbing the task runner;
    the shipped Direct3D 9 default made those windows start the native view's
    terrain-prep task (MainWindow._prepare_terrain_scene) they never expected.
    Native runs keep the shipped default. Set and restored by hand: requesting
    monkeypatch here would set it up before the window fixtures, so a test's
    own patches would still be in place when its leftover window is closed."""
    if not _offscreen_platform() or "shipped_renderer_default" in request.keywords:
        yield
        return
    from tededit.ui import renderer_crash_guard
    shipped_default: str = renderer_crash_guard.DEFAULT_RENDERER
    renderer_crash_guard.DEFAULT_RENDERER = renderer_crash_guard.OPENGL
    yield
    renderer_crash_guard.DEFAULT_RENDERER = shipped_default


def reset_input_state():
    """Release any keyboard modifier or mouse button Qt still records as
    held (process-wide: QGuiApplication.keyboardModifiers(),
    QApplication.mouseButtons()) on a throwaway widget that never shows."""
    widgets = sys.modules.get("PySide6.QtWidgets")
    if widgets is None or widgets.QApplication.instance() is None:
        return
    from PySide6.QtCore import QPoint, Qt
    from PySide6.QtTest import QTest
    held = widgets.QApplication.mouseButtons()
    if widgets.QApplication.keyboardModifiers() == Qt.KeyboardModifier.NoModifier and held == Qt.MouseButton.NoButton:
        return
    probe = widgets.QWidget()
    probe.resize(8, 8)
    try:
        for button in (Qt.MouseButton.LeftButton, Qt.MouseButton.RightButton, Qt.MouseButton.MiddleButton):
            if held & button:
                QTest.mouseRelease(probe, button, Qt.KeyboardModifier.NoModifier, QPoint(4, 4))
        QTest.keyRelease(probe, Qt.Key.Key_unknown, Qt.KeyboardModifier.NoModifier)
    finally:
        probe.deleteLater()
    assert widgets.QApplication.keyboardModifiers() == Qt.KeyboardModifier.NoModifier
    assert widgets.QApplication.mouseButtons() == Qt.MouseButton.NoButton


@pytest.fixture(autouse=True)
def neutral_input_state():
    """Start every test with no keyboard modifier and no mouse button held.

    A QTest click or key with Shift, Ctrl or Alt, or a double click, leaves
    them recorded as held after the test ends, and the next test in the same
    process then ran with that key "held": QTableView.selectRow under a
    leaked Shift selects nothing (test_ui_smoke's viewer selection failed
    whenever a ShiftTab case of test_ui_modern_scaling had run before it in
    its xdist worker), and the idle sweep reads a leaked button as a gesture."""
    reset_input_state()
    yield


def _main_windows():
    """The editor windows Qt still has (closed or not), or () without Qt."""
    main_window = sys.modules.get("tededit.ui.main_window")
    widgets = sys.modules.get("PySide6.QtWidgets")
    if main_window is None or widgets is None or widgets.QApplication.instance() is None:
        return ()
    return tuple(w for w in widgets.QApplication.topLevelWidgets() if isinstance(w, main_window.MainWindow))


def _release_window(window):
    """What a close releases before the window goes: the thumbnail worker
    through the manager's bounded shutdown (one two-second budget, a worker
    that survives it is terminated natively and moved off the window, so
    deleting the window never reaches QProcess's kill-and-wait destructor),
    then the window's tasks and document. A window whose build failed part
    way has only what it built; renderer_recovery is set after everything
    the detach steps read."""
    manager = getattr(window, "thumbnail_manager", None)
    if manager is not None:
        manager.task_starter = None
        manager.shutdown()
    if getattr(window, "_closed", True) or not hasattr(window, "renderer_recovery"):
        return
    window.idle_verifier.detach()   # a running idle check stops yielding (its switch interval)
    window._detach_tasks()          # running workers drop their results, as a close does
    window._detach_document()


def dispose_windows(windows):
    """Delete ``windows``. Each one is released and deleted on its own: a
    release that raises still deletes that window and the rest, and the
    errors are raised together afterwards."""
    from PySide6.QtCore import QCoreApplication, QEvent
    errors = []
    for window in windows:
        try:
            _release_window(window)
        except Exception as exc:
            errors.append(f"{type(window).__name__} {id(window):#x}: {type(exc).__name__}: {exc}")
        finally:
            try:
                window.deleteLater()
            except RuntimeError as exc:     # its C++ object is already gone
                errors.append(f"{type(window).__name__} {id(window):#x}: {exc}")
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    if errors:
        raise RuntimeError("releasing a window a test left open failed:\n" + "\n".join(errors))


@pytest.fixture(autouse=True)
def no_watched_run_outlives_its_test():
    """Fail the test that leaves an idle check's run watched (its switch
    interval lowered: tededit.ui.idle_verify._switch), after every window it
    left is released, and put the interval back. Otherwise the next test of
    the xdist worker inherited the 1 ms interval and test_ui_idle_yield's
    switch-interval test failed there instead (a window deleted mid-check
    without its close's idle_verifier.detach())."""
    yield
    idle_verify = sys.modules.get("tededit.ui.idle_verify")
    if idle_verify is None:
        return
    with idle_verify._switch_lock:
        left = list(idle_verify._switch)
        if left[0]:
            sys.setswitchinterval(left[1])
            idle_verify._switch[:] = [0, None]
    if left[0]:
        pytest.fail(f"a watched idle check outlived the test: {left[0]} run(s), interval was {left[1]}")


@pytest.fixture(autouse=True)
def no_window_outlives_its_test(isolated_session_state, no_watched_run_outlives_its_test):
    """Delete every editor window a test leaves behind (built directly and
    never closed, or left by a failed assertion), after its own fixtures'
    teardown. Nothing else frees such a window (gc.collect() does not): it
    stayed a top-level MainWindow for the rest of the process, so a later
    test's last close saw it as another live session and kept the light
    theme default. test_ui_theme_variant's closing-one-of-two test failed
    whenever an xdist worker had run such a test before it (the game-switch
    test of test_ui_gamedata, or a failed test_ui_smoke). Set up after the
    profile, so torn down before it moves on."""
    before = set(map(id, _main_windows()))
    yield
    left = [w for w in _main_windows() if id(w) not in before]
    if left:
        dispose_windows(left)


GAME_EXECUTABLE_NAMES = frozenset({"swfoc.exe", "starwarsg.exe"})


def _is_game(path):
    """True when ``path`` names a game executable by its file name, with
    ``.exe`` added to a name without an extension, as CreateProcess does."""
    try:
        text = os.fsdecode(os.fspath(path))
    except TypeError:
        return False
    name = os.path.basename(text.replace("\\", "/")).casefold()
    if not os.path.splitext(name)[1]:
        name += ".exe"
    return name in GAME_EXECUTABLE_NAMES


def _executables_of(command):
    """The executables a command line may run: a quoted first token, or,
    unquoted, each prefix ending before a space (CreateProcess tries
    ``C:\\Program Files\\x.exe`` that way), so a path with spaces is checked."""
    text = os.fsdecode(command).strip()
    if text.startswith('"'):
        end = text.find('"', 1)
        return [text[1:end if end > 0 else len(text)]]
    return [text[:index] for index, char in enumerate(text) if char.isspace()] + [text]


def _starts_a_game(args, executable=None):
    """True when Popen would run a game executable: ``executable`` when
    given (it is what runs, and it alone decides), else a list's first
    element or a command line's first token. Arguments that only mention the
    game are not checked."""
    if executable is not None:
        return _is_game(executable)
    if isinstance(args, (str, bytes)):
        import shutil
        for candidate in _executables_of(args):     # as CreateProcess: the first that exists runs
            if _is_game(candidate):
                return True
            if candidate and (os.path.isfile(candidate) or shutil.which(candidate)):
                return False
        return False
    if isinstance(args, (list, tuple)):
        return bool(args) and _is_game(args[0])
    return _is_game(args)


@pytest.fixture(autouse=True, scope="session")
def no_real_game_process():
    """Phase 7 W7 (P7-K4): no test opens, signals, terminates or launches a
    real game process.

    The guard has its own MonkeyPatch for the whole session, so no test's
    ``monkeypatch.undo()`` can remove it. It fails closed:
    - every process handle is opened in ``testgame._open_process`` and every
      path is read in ``testgame._query_image``: both refuse;
    - ``testgame._close_handle`` refuses (a test closes only fake handles,
      with its own recorder);
    - ``subprocess.Popen`` (a subclass, so ``isinstance`` keeps working) and
      ``os.startfile`` refuse ``swfoc.exe`` and ``StarWarsG.exe``, and so does
      ``testgame.launch``'s default launcher. Popen's effective executable is
      checked: the ``executable`` keyword or its positional place, else a
      list's first element or a command line's first token.
    Tests inject their own names, openers and launchers."""
    import subprocess
    from tededit import testgame

    def refuse(*args):
        raise AssertionError(f"a test reached a real process primitive {args!r}; inject a fake")

    class GuardedPopen(subprocess.Popen):
        def __init__(self, args, *rest, **options):
            # Popen(args, bufsize=-1, executable=None, ...): executable is third.
            executable = options.get("executable", rest[1] if len(rest) > 1 else None)
            if _starts_a_game(args, executable):
                raise AssertionError(f"a test launched the game for real ({args!r}, executable={executable!r}); "
                                     f"inject a fake")
            super().__init__(args, *rest, **options)

    guard = pytest.MonkeyPatch()
    guard.setattr(testgame, "_open_process", refuse)
    guard.setattr(testgame, "_query_image", refuse)
    guard.setattr(testgame, "_close_handle", refuse)
    guard.setattr(subprocess, "Popen", GuardedPopen)
    defaults = list(testgame.launch.__defaults__)
    defaults[-1] = GuardedPopen
    guard.setattr(testgame.launch, "__defaults__", tuple(defaults))
    startfile = getattr(os, "startfile", None)
    if startfile is not None:
        def guarded_startfile(path, *args, **kwargs):
            if _is_game(path):
                raise AssertionError(f"a test started the game for real ({path!r}); inject a fake")
            return startfile(path, *args, **kwargs)
        guard.setattr(os, "startfile", guarded_startfile)
    try:
        yield guard
    finally:
        guard.undo()


def pytest_configure(config):
    """The hang guard (tests/hang_guard.py) and the worker death evidence
    (tests/worker_deaths.py), then the native markers. tests/test_native_*.py run one file per process
    (tools/run_natives.py: the behaviour tier, then the native_timing tier,
    each judged node by node against its collected inventory). A test that
    asserts any timing gate carries native_timing even when it also checks
    behaviour, so its gate is only ever measured on a quiet machine. See
    docs/testing-natives.md."""
    if not config.pluginmanager.has_plugin("hang_guard"):
        config.pluginmanager.register(hang_guard, "hang_guard")
    if not config.pluginmanager.has_plugin("worker_deaths"):
        config.pluginmanager.register(worker_deaths, "worker_deaths")
    config.addinivalue_line(
        "markers",
        "native_windows: needs Qt's windows platform with real D3D9/OpenGL presentation; "
        "run without QT_QPA_PLATFORM and collect only the native test files")
    config.addinivalue_line(
        "markers",
        "native_timing: a native test that asserts a timing gate (thread CPU, a wall budget or a rate); "
        "tools/run_natives.py runs these serially on a quiet machine, after the behaviour tier")
    config.addinivalue_line(
        "markers",
        "shipped_renderer_default: an offscreen test that keeps the shipped Direct3D 9 default "
        "instead of offscreen_opengl_default's OpenGL")


def _offscreen_platform():
    platform = os.environ.get("QT_QPA_PLATFORM", "").lower().split(":", 1)[0]
    return platform in ("offscreen", "minimal")


def pytest_collection_modifyitems(config, items):
    # Checked after collection: importing any tests/test_ui_*.py module sets
    # QT_QPA_PLATFORM=offscreen, so a mixed collection always skips these.
    if sys.platform == "win32" and not _offscreen_platform():
        return
    # Frozen objects are invisible to gc.get_objects(), which the offscreen
    # leak counts read; native runs keep the editor's settled-heap freeze.
    from tededit import collector
    collector.freezing = False
    skip = pytest.mark.skip(reason="native Windows test: run on Windows without QT_QPA_PLATFORM, "
                                   "collecting only tests/test_native_*.py")
    for item in items:
        if "native_windows" in item.keywords:
            item.add_marker(skip)
