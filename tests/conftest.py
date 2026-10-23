import dataclasses
import os
import sys

import pytest

# Read before isolated_session_state replaces it: the golden references live
# in the real profile, and the comparison only reads them.
_PROFILE = os.environ.get("LOCALAPPDATA")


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


@pytest.fixture(autouse=True)
def isolated_session_state(monkeypatch, tmp_path_factory):
    """Keep autosave copies and window settings out of the user's profile.

    Tests that need their own QSettings still patch main_window.QSettings
    themselves; that patch replaces this default.
    """
    root = tmp_path_factory.mktemp("session")
    if _PROFILE and not os.environ.get("TEDEDIT_GOLDEN_DIR"):
        monkeypatch.setenv("TEDEDIT_GOLDEN_DIR", os.path.join(_PROFILE, "TED-Edit", "golden"))
    monkeypatch.setenv("LOCALAPPDATA", str(root / "user"))
    monkeypatch.setenv("TEDEDIT_AUTOSAVE_DIR", str(root / "autosave"))
    try:
        from PySide6.QtCore import QSettings
        from tededit.ui import main_window
    except ImportError:
        return
    path = str(root / "tededit.ini")
    monkeypatch.setattr(main_window, "QSettings",
                        lambda *args: QSettings(path, QSettings.Format.IniFormat))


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
    config.addinivalue_line(
        "markers",
        "native_windows: needs Qt's windows platform with real D3D9/OpenGL presentation; "
        "run without QT_QPA_PLATFORM and collect only the native test files")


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
