"""Tests never WRITE the user's settings or profile: the registry key behind
QSettings("tededit", "tededit"), LOCALAPPDATA's caches or the autosave
folder. Deliberate reads stay allowed: the golden references under the real
LOCALAPPDATA (TEDEDIT_GOLDEN_DIR) and test_native_phase5's read-only before
and after check of the real themeVariant. tests/conftest.py redirects every
writable place for every test, native ones included, for module- and
session-scoped code, between tests and after the session; these checks run
offscreen and cover the native files by reading their source."""
import ast
import json
import os
import subprocess
import sys
from pathlib import Path

os.environ["QT_QPA_PLATFORM"] = "offscreen"

import pytest

pytest.importorskip("PySide6", reason="PySide6 is unavailable; offscreen UI tests require Qt")
from PySide6.QtCore import QSettings

from tededit import autosave, gamedata
from tededit.thumbnails import cache as thumbnail_cache
from tededit.ui import main_window
from test_ui_shells import app, fake_3d, make_window  # noqa: F401  (offscreen MainWindow fixtures)

REAL_SETTINGS_SCOPE = ("tededit", "tededit")    # what MainWindow asks for: HKCU\Software\tededit\tededit
ROOT = Path(__file__).resolve().parent.parent
TESTS = ROOT / "tests"
WINREG_WRITES = {"SetValue", "SetValueEx", "DeleteValue", "DeleteKey", "DeleteKeyEx", "CreateKey", "CreateKeyEx"}
WRITE_ACCESS = {"KEY_SET_VALUE", "KEY_WRITE", "KEY_ALL_ACCESS", "KEY_CREATE_SUB_KEY"}


def under(path, base):
    return Path(path).resolve().is_relative_to(Path(base).resolve())


def assert_isolated(settings, base):
    assert settings.format() == QSettings.Format.IniFormat, settings.fileName()
    assert under(settings.fileName(), base), (settings.fileName(), base)


def assert_profile_isolated(base):
    for name in ("LOCALAPPDATA", "TEDEDIT_AUTOSAVE_DIR"):
        assert under(os.environ[name], base), (name, os.environ[name])
    for path in (autosave.default_directory(), thumbnail_cache.default_root(), gamedata._cache_dir()):
        assert under(path, base), path


@pytest.fixture(scope="module")
def module_scope_store(tmp_path_factory):
    """What module-scoped code sees, before any test's own monkeypatch."""
    settings = main_window.QSettings(*REAL_SETTINGS_SCOPE)
    assert_profile_isolated(tmp_path_factory.getbasetemp())
    return settings


def test_module_scoped_code_reaches_a_temporary_store(module_scope_store, tmp_path_factory):
    assert_isolated(module_scope_store, tmp_path_factory.getbasetemp())


def test_each_test_has_its_own_temporary_store_and_profile(isolated_session_state):
    assert_isolated(main_window.QSettings(*REAL_SETTINGS_SCOPE), isolated_session_state)
    assert_profile_isolated(isolated_session_state)


def test_a_main_window_builds_its_settings_through_the_isolated_factory(make_window, isolated_session_state,
                                                                        monkeypatch):
    """A spy on main_window.QSettings sees the editor's real scope asked for,
    and the window holds the temporary store it got back. A value set first
    through the same factory, as the native make_window sets terrainRenderer,
    is what the window reads."""
    main_window.QSettings(*REAL_SETTINGS_SCOPE).setValue("terrainRenderer", "Direct3D9")
    isolated = main_window.QSettings
    calls = []

    def spy(*args):
        calls.append((args, isolated(*args)))
        return calls[-1][1]
    monkeypatch.setattr(main_window, "QSettings", spy)
    window = make_window()
    assert [args for args, _ in calls] == [REAL_SETTINGS_SCOPE]
    assert window.settings is calls[0][1]
    assert_isolated(window.settings, isolated_session_state)
    assert window.renderer_actions["Direct3D9"].isChecked()


def calls_to(tree, name):
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            func = node.func
            if (isinstance(func, ast.Name) and func.id == name) or (isinstance(func, ast.Attribute)
                                                                    and func.attr == name):
                yield node


def names_ini_file(call):
    return any(isinstance(node, ast.Attribute) and node.attr == "IniFormat"
               for arg in call.args for node in ast.walk(arg))


def where(path, node):
    return f"{path.relative_to(ROOT).as_posix()}:{node.lineno}"


def test_the_editor_reaches_its_settings_scope_only_through_main_window():
    """Only main_window's module-level name builds the editor's scope, which
    the conftest replaces; anything else must name its own ini file."""
    stray = []
    for path in sorted((ROOT / "tededit").rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8-sig"))
        for call in calls_to(tree, "QSettings"):
            patched = path.name == "main_window.py" and path.parent.name == "ui" and isinstance(call.func, ast.Name)
            if not (patched or names_ini_file(call)):
                stray.append(where(path, call))
    assert not stray, f"QSettings built outside main_window.QSettings: {stray}"


def test_tests_reach_settings_only_through_the_patched_factory_and_never_write_the_registry():
    stray = []
    for path in sorted(TESTS.glob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8-sig"))
        for call in calls_to(tree, "QSettings"):
            through_main_window = (isinstance(call.func, ast.Attribute) and isinstance(call.func.value, ast.Name)
                                   and call.func.value.id == "main_window")
            if not (through_main_window or names_ini_file(call)):
                stray.append(where(path, call))
        for node in ast.walk(tree):
            if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)):
                continue
            if node.func.attr in WINREG_WRITES and isinstance(node.func.value, ast.Name) \
                    and node.func.value.id == "winreg":
                stray.append(where(path, node))
            elif node.func.attr in ("OpenKey", "OpenKeyEx") and any(
                    isinstance(n, ast.Attribute) and n.attr in WRITE_ACCESS
                    for arg in node.args + [k.value for k in node.keywords] for n in ast.walk(arg)):
                stray.append(where(path, node))
    assert not stray, f"a test could reach the user's settings: {stray}"


def test_native_window_builders_are_isolated():
    """Every native function that builds a MainWindow requests the conftest's
    isolated_session_state (so a copy imported outside tests/ fails at setup)
    or patches main_window.QSettings itself; every other native window comes
    from make_window."""
    native = sorted(TESTS.glob("test_native_*.py"))
    assert native
    unisolated = []
    for path in native:
        tree = ast.parse(path.read_text(encoding="utf-8-sig"))
        for function in tree.body:           # a fixture's nested builder is checked as its fixture
            if not isinstance(function, ast.FunctionDef) or not any(calls_to(function, "MainWindow")):
                continue
            parameters = {a.arg for a in function.args.args + function.args.kwonlyargs}
            patches_settings = any(
                isinstance(call.func, ast.Attribute) and call.func.attr == "setattr"
                and any(isinstance(a, ast.Constant) and a.value == "QSettings" for a in call.args)
                for call in calls_to(function, "setattr"))
            if "isolated_session_state" not in parameters and not patches_settings:
                unisolated.append(where(path, function))
    assert not unisolated, f"native MainWindow built without the isolated settings: {unisolated}"
    shared = ast.parse((TESTS / "test_native_ui_modern.py").read_text(encoding="utf-8-sig"))
    make = next(f for f in ast.walk(shared) if isinstance(f, ast.FunctionDef) and f.name == "make_window")
    assert "isolated_session_state" in {a.arg for a in make.args.args}


INNER_SESSION = r'''
import atexit, json, os, threading
from PySide6.QtCore import QRunnable, QSettings, QThreadPool
from tededit import autosave, gamedata
from tededit.thumbnails import cache as thumbnail_cache
from tededit.ui import main_window
from test_ui_shells import app, fake_3d, make_window  # noqa: F401

released = {"after its test": threading.Event(), "after the session": threading.Event()}
seen = {}


def temporary_settings():
    """The editor's settings, refused unless they are an ini file: a broken
    redirect fails here instead of writing the user's registry key."""
    settings = main_window.QSettings("tededit", "tededit")
    assert settings.format() == QSettings.Format.IniFormat, settings.fileName()
    return settings


def where():
    return {"settings": main_window.QSettings("tededit", "tededit").fileName(),
            "LOCALAPPDATA": os.environ["LOCALAPPDATA"], "autosave": str(autosave.default_directory()),
            "thumbnails": str(thumbnail_cache.default_root()), "cache": str(gamedata._cache_dir())}


def finish(moment):
    released[moment].wait(30)
    seen[moment] = where()
    gamedata._cache_dir().mkdir(parents=True, exist_ok=True)     # a late job writes its cache


class Job(QRunnable):
    def run(self):
        finish("after its test")


JOB = Job()
JOB.setAutoDelete(False)
LAST = threading.Thread(target=finish, args=("after the session",), daemon=True)


@atexit.register
def report():
    released["after the session"].set()
    LAST.join(30)
    with open(os.environ["ISOLATION_RESULTS"], "w", encoding="utf-8") as stream:
        json.dump(seen, stream)


def test_a_writes_after_undoing_its_monkeypatch(monkeypatch):
    monkeypatch.setattr(main_window, "QSettings", QSettings)
    monkeypatch.setenv("LOCALAPPDATA", "elsewhere")
    monkeypatch.undo()
    temporary_settings().setValue("leak", "test a")
    gamedata._cache_dir().mkdir(parents=True)
    (gamedata._cache_dir() / "leak").write_text("test a", encoding="utf-8")


def test_b_sees_nothing_test_a_wrote(monkeypatch):
    monkeypatch.setattr(main_window, "QSettings", QSettings)
    monkeypatch.undo()                 # what B reads after an undo is its own, too
    assert temporary_settings().value("leak") is None
    assert not (gamedata._cache_dir() / "leak").exists()


def test_c_closes_a_window_with_jobs_running(make_window):
    window = make_window()
    QThreadPool.globalInstance().start(JOB)
    LAST.start()
    assert window.close()


def test_d_the_window_job_finishes_after_its_test():
    released["after its test"].set()
    assert QThreadPool.globalInstance().waitForDone(30000)
    assert "after its test" in seen
'''


def test_nothing_carries_across_tests_or_outlives_the_redirect(tmp_path):
    """An inner session with this conftest: a value test A writes after
    undoing its monkeypatch is not test B's; a job running when its window
    closes, released in a later test, and one released after the session
    ended, still resolve and write the temporary folders, never the
    profile the session started with."""
    real = tmp_path / "real-profile"
    real.mkdir()
    inner, basetemp = tmp_path / "inner", tmp_path / "inner-temp"
    inner.mkdir()
    (inner / "conftest.py").write_text((TESTS / "conftest.py").read_text(encoding="utf-8-sig"), encoding="utf-8")
    (inner / "test_inner.py").write_text(INNER_SESSION, encoding="utf-8")
    results = tmp_path / "results.json"
    env = {k: v for k, v in os.environ.items() if k not in ("TEDEDIT_AUTOSAVE_DIR", "TEDEDIT_GOLDEN_DIR",
                                                             "PYTEST_XDIST_WORKER", "PYTEST_ADDOPTS")}
    env.update(LOCALAPPDATA=str(real), ISOLATION_RESULTS=str(results), QT_QPA_PLATFORM="offscreen",
               PYTHONPATH=os.pathsep.join([str(ROOT), str(TESTS)]), PYTHONIOENCODING="utf-8")
    run = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-p", "no:xdist",
                          "--basetemp", str(basetemp), str(inner / "test_inner.py")],
                         cwd=inner, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace",
                         timeout=300)
    assert run.returncode == 0 and "4 passed" in run.stdout, run.stdout + run.stderr
    seen = json.loads(results.read_text(encoding="utf-8"))
    assert set(seen) == {"after its test", "after the session"}, seen
    for moment, places in seen.items():
        for name, path in places.items():
            assert under(path, basetemp) and not under(path, real), (moment, name, path)
    assert not any(real.iterdir()), list(real.rglob("*"))
