"""tools/run_natives.py: verdicts from per-node results against an
independently collected inventory, process exit statuses, record identity,
tiers, environment and command lines. The end-to-end cases run real pytest
processes on small demo files (no native window)."""

import json
import re
import shlex
import shutil
import subprocess
import sys
from collections.abc import Callable
from io import StringIO
from pathlib import Path
from threading import Event, Lock

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import run_natives  # noqa: E402

DPI = "tests/test_native_editing.py::test_overlay_groups_child[OpenGL]"
# The checked-in configuration a DPI child record must show.
CHILD_CONFIG = json.loads(run_natives.CONFIG_SNAPSHOT.read_text(encoding="utf-8"))["roles"]["child"]
DPI_REASON = "fresh native DPI subprocess only"


def _record(outcomes, collected=None, child=False, reasons=None, **extra):
    record = {"token": "t", "pid": 1, "ppid": 0, "child": child,
              "collected": list(outcomes) if collected is None else collected,
              "outcomes": outcomes, "calls": {node: 1 for node in outcomes}, "reasons": reasons or {},
              "collect_errors": [], "collect_skips": [], "exitstatus": 0, "plugins": [],
              "effective": {"options": dict(run_natives.REQUIRED_OPTIONS, markexpr="", override_ini=None)},
              "config": CHILD_CONFIG, "markers": {}}
    record.update(extra)
    return record


def test_judge_all_passed_is_green():
    accounting, skips, problems = run_natives.judge(["a::x", "a::y"], _record({"a::x": "passed", "a::y": "passed"}), [])
    assert problems == [] and accounting == {"inventory": 2, "passed": 2, "allowed skips": 0}


def test_judge_a_skip_beside_passes_is_not_green():
    """D3D passing while the OpenGL test skips for an unavailable context."""
    parent = _record({"a::t[Direct3D9]": "passed", "a::t[OpenGL]": "skipped"},
                     reasons={"a::t[OpenGL]": "OpenGL 3.3 context unavailable"})
    accounting, skips, problems = run_natives.judge(["a::t[Direct3D9]", "a::t[OpenGL]"], parent, [])
    assert problems and "OpenGL 3.3 context unavailable" in problems[0] and accounting["skipped"] == 1


def test_judge_allows_the_dpi_parent_skip_only_when_the_child_passed():
    parent = _record({DPI: "skipped", "x::y": "passed"}, reasons={DPI: DPI_REASON})
    child = _record({DPI: "passed"}, child=True, pid=2, ppid=1)
    accounting, skips, problems = run_natives.judge([DPI, "x::y"], parent, [child])
    assert problems == [] and accounting["allowed skips"] == 1 and skips == [(DPI, DPI_REASON, "child passed")]
    accounting, skips, problems = run_natives.judge([DPI, "x::y"], parent, [])
    assert problems and accounting["skipped"] == 1
    assert run_natives.judge([DPI], _record({DPI: "skipped"}, reasons={DPI: "something else"}), [child])[2]


@pytest.mark.parametrize("outcome", ["failed", "error", "xfailed", "xpassed"])
def test_judge_other_outcomes_are_not_green(outcome):
    accounting, skips, problems = run_natives.judge(["a::x"], _record({"a::x": outcome}), [])
    assert problems and accounting[outcome] == 1


def test_judge_a_node_that_did_not_run_is_not_green():
    parent = _record({"a::x": "passed"}, collected=["a::x", "a::y"])
    accounting, skips, problems = run_natives.judge(["a::x", "a::y"], parent, [])
    assert problems and accounting["not run"] == 1


def test_judge_a_narrower_collection_is_not_green():
    problems = run_natives.judge(["a::x", "a::y"], _record({"a::x": "passed"}), [])[2]
    assert any("not the inventory's 2" in problem for problem in problems)


def test_judge_a_node_outside_the_inventory_is_not_green():
    assert run_natives.judge(["a::x"], _record({"a::x": "passed", "a::z": "passed"}, collected=["a::x"]), [])[2]


def test_judge_duplicate_node_ids_are_not_green():
    collected_twice = _record({"a::x": "passed"}, collected=["a::x", "a::x"])
    assert any("twice" in problem for problem in run_natives.judge(["a::x"], collected_twice, [])[2])
    reported_twice = _record({"a::x": "passed"}, calls={"a::x": 2})
    assert any("twice" in problem for problem in run_natives.judge(["a::x"], reported_twice, [])[2])
    assert run_natives.judge(["a::x", "a::x"], _record({"a::x": "passed"}), [])[2]   # multiplicity kept


def test_accept_takes_only_this_runs_records_from_its_processes():
    parent, child = _record({}, pid=10), _record({}, pid=11, ppid=10, child=True)
    stale = _record({}, pid=10, token="old")
    stranger = _record({}, pid=12, ppid=99)
    assert run_natives.accept([parent, child], "t", 10) == (parent, [child], [])
    for extra in (stale, stranger, _record({}, pid=10), {"unreadable": "x.json"}):
        assert run_natives.accept([parent, child, extra], "t", 10)[2]
    assert run_natives.accept([child], "t", 10)[0] is None


def test_every_invocation_gets_a_new_run_directory_and_token(tmp_path):
    first, second = run_natives.Run(tmp_path / "a.log", 60, []), run_natives.Run(tmp_path / "a.log", 60, [])
    assert first.run_dir != second.run_dir and first.token != second.token
    assert first.run_dir.is_dir() and not any(first.run_dir.iterdir())


def test_the_inventory_uses_exactly_the_run_arguments():
    for tier in run_natives.TIERS:
        run = run_natives.command("tests/test_native_x.py", tier, ["-k", "y"])
        collect = run_natives.command("tests/test_native_x.py", tier, ["-k", "y"], collect=True)
        collect.remove("--collect-only")
        assert collect == run


DEMO = '''import os
import subprocess
import sys
import time

import pytest

{prelude}


def test_behaviour():
    {behaviour}


@pytest.mark.native_timing
def test_timing():
    {timing}
'''


DEMO_INI = "[pytest]\nmarkers =\n    native_timing: demo\n"
CLEARED = ("TEDEDIT_NATIVE_CHILD", "PYTEST_PLUGINS", "TEDEDIT_NATIVE_RESULTS_DIR", "TEDEDIT_NATIVE_RUN_TOKEN",
           "PYTEST_ADDOPTS")


@pytest.fixture(scope="session")
def demo_snapshot(tmp_path_factory):
    """The demo projects' configuration snapshot, written once by the runner's
    own --write-config-snapshot code from the baseline demo project (records
    read the root directory as <root>, so it fits every demo project)."""
    root = tmp_path_factory.mktemp("snapshot")
    (root / "tests").mkdir()
    (root / "pytest.ini").write_text(DEMO_INI, encoding="utf-8")
    (root / "tests" / "test_native_demo.py").write_text(DEMO.format(behaviour="pass", timing="pass", prelude=""),
                                                        encoding="utf-8")
    (root / "tests" / "test_native_dpi.py").write_text(CHILD.format(child="pass"), encoding="utf-8")
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(run_natives, "ROOT", root)
        patch.setattr(run_natives, "CONFIG_SNAPSHOT", root / "expected.json")
        for name in CLEARED:
            patch.delenv(name, raising=False)
        run_natives.write_config_snapshot("tests/test_native_demo.py", "tests/test_native_dpi.py::test_child")
    return (root / "expected.json").read_text(encoding="utf-8")


@pytest.fixture
def project(tmp_path, monkeypatch, demo_snapshot):
    """A tmp project the runner treats as its root: pytest.ini, a tests/ folder
    and the configuration snapshot of that baseline project."""
    (tmp_path / "tests").mkdir()
    (tmp_path / "pytest.ini").write_text(DEMO_INI, encoding="utf-8")
    (tmp_path / "expected.json").write_text(demo_snapshot, encoding="utf-8")
    monkeypatch.setattr(run_natives, "ROOT", tmp_path)
    monkeypatch.setattr(run_natives, "CONFIG_SNAPSHOT", tmp_path / "expected.json")
    monkeypatch.setattr(run_natives, "nudge_mouse", lambda: None)
    for name in CLEARED:
        monkeypatch.delenv(name, raising=False)
    return tmp_path


def _demo(project, name="test_native_demo.py", behaviour="pass", timing="pass", prelude="", text=None):
    path = project / "tests" / name
    path.write_text(text if text is not None else DEMO.format(behaviour=behaviour, timing=timing, prelude=prelude),
                    encoding="utf-8")
    return f"tests/{name}"


def _run(project, *argv):
    log = project / "natives.log"
    status = run_natives.main(["--log", str(log), *argv])
    return status, log.read_text(encoding="utf-8")


def test_a_green_run_prints_per_tier_accounting(project):
    status, log = _run(project, _demo(project))
    assert status == 0, log
    assert "behaviour: inventory 1: 1 passed, 0 allowed skips" in log
    assert "timing: inventory 1: 1 passed, 0 allowed skips" in log
    assert "total GREEN: 2 of 2 nodes" in log


def test_a_skip_beside_a_pass_fails_the_run(project):
    path = _demo(project, timing='pytest.skip("OpenGL 3.3 context unavailable")')
    status, log = _run(project, path)
    assert status == 1 and "NOT GREEN: tests/test_native_demo.py::test_timing skipped: OpenGL 3.3" in log


def test_a_module_level_skip_fails_the_run(project):
    path = _demo(project, prelude='pytest.skip("Format kernel not found", allow_module_level=True)')
    status, log = _run(project, path)
    assert status == 1 and "collection skipped" in log and "Format kernel not found" in log


def test_a_file_without_tests_fails_the_run(project):
    status, log = _run(project, _demo(project, text="X = 1\n"))
    assert status == 1 and "the file collects no tests" in log


def test_a_collection_error_fails_the_run(project):
    status, log = _run(project, _demo(project, text="import not_a_module_anywhere\n"))
    assert status == 1 and "collection error" in log


def test_an_xfail_fails_the_run(project):
    status, log = _run(project, _demo(project, timing='pytest.xfail("known")'))
    assert status == 1 and "xfailed" in log


def test_a_tier_without_nodes_is_green_when_the_other_tier_holds_them(project):
    status, log = _run(project, _demo(project, text="def test_one():\n    pass\n"))
    assert status == 0, log
    assert "inventory 0: every one of the file's 1 tests is in the other tier" in log


def test_each_files_lines_stay_under_its_header(project):
    first = _demo(project, "test_native_a.py")
    second = _demo(project, "test_native_b.py", text="def test_one():\n    pass\n")    # no timing nodes
    status, log = _run(project, first, second, "--tier", "timing")
    assert status == 0, log
    lines = [line for line in log.splitlines() if line.startswith(("==", "   inventory"))]
    assert lines == ["== tests/test_native_a.py [timing] " + lines[0].rsplit(" ", 1)[1],
                     "   inventory 1: 1 passed, 0 allowed skips",
                     "== tests/test_native_b.py [timing] " + lines[2].rsplit(" ", 1)[1],
                     "   inventory 0: every one of the file's 1 tests is in the other tier"], log


# Inherited filters --------------------------------------------------------

def test_pytest_addopts_needs_partial(project, monkeypatch):
    path = _demo(project)
    monkeypatch.setenv("PYTEST_ADDOPTS", "-k behaviour")
    with pytest.raises(SystemExit):
        run_natives.parse([path])
    status, log = _run(project, "--partial", path)
    assert status == 0, log
    assert "total PARTIAL (not a full run): 1 of 1 nodes" in log   # judged against an inventory with the filter


@pytest.mark.parametrize("option", ["-k behaviour", "--deselect tests/test_native_demo.py::test_timing",
                                    "-m native_timing", "--maxfail=1"])
def test_filtering_addopts_in_the_configuration_file_are_not_green(project, option):
    (project / "pytest.ini").write_text(f"[pytest]\nmarkers =\n    native_timing: demo\naddopts = {option}\n",
                                        encoding="utf-8")
    status, log = _run(project, _demo(project))
    assert status == 1 and "NOT GREEN" in log, log


# Process exit statuses ------------------------------------------------------

EXIT_AFTER_RECORD = '''import os


def pytest_unconfigure(config):
    if os.environ.get("TEDEDIT_NATIVE_RESULTS_DIR") and {when}:
        os._exit(3)                        # after the result plugin wrote a clean record
'''


def test_a_run_that_exits_nonzero_after_a_clean_record_is_not_green(project):
    (project / "tests" / "conftest.py").write_text(EXIT_AFTER_RECORD.format(when="not config.option.collectonly"),
                                                   encoding="utf-8")
    status, log = _run(project, _demo(project))
    assert status == 1 and "pytest exit status 3" in log, log


def test_a_collection_that_exits_nonzero_after_a_clean_record_is_not_green(project):
    (project / "tests" / "conftest.py").write_text(EXIT_AFTER_RECORD.format(when="config.option.collectonly"),
                                                   encoding="utf-8")
    status, log = _run(project, _demo(project))
    assert status == 1 and "--collect-only exit status 3" in log, log


def test_a_timed_out_run_is_not_green(project):
    status, log = _run(project, "--timeout", "3", _demo(project, behaviour="time.sleep(30)"), "--tier", "behaviour")
    assert status == 1 and "timed out after 3 s and was killed" in log, log


# Stale and foreign records ------------------------------------------------

PLANT = '''import json, os
from pathlib import Path


def test_behaviour():
    folder = Path(os.environ["TEDEDIT_NATIVE_RESULTS_DIR"])
    record = {{"token": {token}, "pid": 4242, "ppid": 1, "child": False, "collected": [], "outcomes": {{}}}}
    (folder / "4242.json").write_text(json.dumps(record), encoding="utf-8")
'''


@pytest.mark.parametrize("token, expected", [('"stale"', "a record from another run"),
                                             ('os.environ["TEDEDIT_NATIVE_RUN_TOKEN"]', "neither the started")])
def test_a_planted_record_is_not_green(project, token, expected):
    path = _demo(project, text=PLANT.format(token=token))
    status, log = _run(project, path, "--tier", "behaviour")
    assert status == 1 and expected in log, log


# Duplicate node ids -----------------------------------------------------------

DUPLICATE = '''def pytest_collection_modifyitems(items):
    items.append(items[0])                 # the same node twice
'''


def test_a_node_collected_twice_is_not_green(project):
    (project / "tests" / "conftest.py").write_text(DUPLICATE, encoding="utf-8")
    status, log = _run(project, _demo(project))
    assert status == 1 and "twice" in log, log


# Collection settings and the source cross-check ---------------------------------

WITH_PARTS = DEMO + '''

def test_parts():
    pass
'''


def test_a_collection_setting_cannot_narrow_a_full_run(project):
    """The reviewer's override: with python_functions = test_*[!s] every
    collection alike lost test_parts and the run was GREEN on fewer nodes.
    The runner's own -o wins over the ini setting."""
    (project / "pytest.ini").write_text("[pytest]\nmarkers =\n    native_timing: demo\npython_functions = test_*[!s]\n",
                                        encoding="utf-8")
    status, log = _run(project, _demo(project, text=WITH_PARTS.format(behaviour="pass", timing="pass", prelude="")))
    assert status == 0, log
    assert "behaviour: inventory 2: 2 passed" in log and "total GREEN: 3 of 3 nodes" in log, log


def test_an_override_in_addopts_is_not_green_even_when_the_runners_wins(project):
    (project / "pytest.ini").write_text("[pytest]\nmarkers =\n    native_timing: demo\n"
                                        "addopts = -o python_functions=test_*[!s]\n", encoding="utf-8")
    status, log = _run(project, _demo(project, text=WITH_PARTS.format(behaviour="pass", timing="pass", prelude="")))
    assert status == 1 and "option override_ini is ['python_functions=test_*[!s]'" in log, log


def _filter_record(**ini):
    values = dict(run_natives.CANONICAL_COLLECTION, **ini)
    options = dict(run_natives.REQUIRED_OPTIONS, markexpr="native_timing", override_ini=run_natives.runner_overrides())
    return {"effective": {"args": ["tests/test_native_x.py"], "markexpr": "native_timing", "options": options},
            "ini": values}


def test_collection_settings_other_than_canonical_are_not_green():
    assert run_natives.filters(_filter_record(), "tests/test_native_x.py", "timing") == []
    narrowed = _filter_record(python_functions=["test_*[!s]"])
    assert any("python_functions" in problem for problem in
               run_natives.filters(narrowed, "tests/test_native_x.py", "timing"))
    assert run_natives.filters(_filter_record(python_classes=["Check"]), "tests/test_native_x.py", "timing")
    record = _filter_record()
    del record["ini"]
    assert run_natives.filters(record, "tests/test_native_x.py", "timing")


@pytest.mark.parametrize("collect", [False, True])
@pytest.mark.parametrize("tier", [None, "behaviour", "timing"])
def test_every_command_line_carries_the_canonical_collection_settings(tier, collect):
    command = run_natives.command("tests/test_native_x.py", tier, [], collect=collect)
    for setting in ("python_files=test_*.py *_test.py", "python_classes=Test", "python_functions=test"):
        assert command[command.index(setting) - 1] == "-o"


SOURCE = '''import pytest


def test_a():
    pass


async def test_b():
    pass


def helper_test():
    pass


class TestThings:
    def test_c(self):
        pass

    def helper(self):
        pass


class TestWithInit:
    def __init__(self):
        pass

    def test_d(self):
        pass


class Other:
    def test_e(self):
        pass
'''


def test_source_tests_follow_the_naming_rules():
    assert run_natives.source_tests(SOURCE) == ["test_a", "test_b", "TestThings::test_c"]


DROP = '''def pytest_pycollect_makeitem(collector, name, obj):
    if name == "test_parts":
        return []                          # never generated, in every collection alike
'''


def test_a_test_never_generated_in_any_collection_is_not_green(project, monkeypatch):
    """With the makeitem hook allowed (the plugin check refuses it first), the
    source check still finds the test never generated."""
    (project / "tests" / "conftest.py").write_text(DROP, encoding="utf-8")
    path = _demo(project, text=WITH_PARTS.format(behaviour="pass", timing="pass", prelude=""))
    status, log = _run(project, path)
    assert status == 1 and "implements pytest_pycollect_makeitem, not on ALLOWED_HOOKS" in log, log
    monkeypatch.setitem(run_natives.ALLOWED_HOOKS, ("tests/conftest.py", "pytest_pycollect_makeitem"), "demo")
    status, log = _run(project, path)
    assert status == 1 and "test functions in the source are in no inventory: ['test_parts']" in log, log
    monkeypatch.setattr(run_natives, "SOURCE_EXEMPT", ((f"{path}::test_parts", "dropped on purpose"),))
    status, log = _run(project, path)
    assert status == 0, log


# Items removed after generation ----------------------------------------------------

SIZES = DEMO + '''

@pytest.mark.native_timing
@pytest.mark.parametrize("size", ["small", "large"])
def test_sizes(size):
    pass
'''

SILENT_DROP = '''def pytest_collection_modifyitems(items):
    items[:] = [item for item in items if not item.name.endswith("[large]")]   # every collection alike
'''

REPORTED_DROP = '''def pytest_collection_modifyitems(config, items):
    removed = [item for item in items if item.name.endswith("[large]")]
    items[:] = [item for item in items if item not in removed]
    config.hook.pytest_deselected(items=removed)
'''


def test_sizes_run_green_without_a_hook(project):
    status, log = _run(project, _demo(project, text=SIZES.format(behaviour="pass", timing="pass", prelude="")))
    assert status == 0 and "timing: inventory 3: 3 passed" in log, log


@pytest.mark.parametrize("hook, expected", [(SILENT_DROP, "removed without being reported as deselected"),
                                            (REPORTED_DROP, "removed by something other than the tier's")],
                         ids=["silent", "reported"])
def test_a_parametrized_case_dropped_from_every_collection_is_not_green(project, hook, expected):
    """The reviewer's case: one parametrized case (the large of small/large)
    dropped by a conftest hook from every collection; the surviving case kept
    the name-level source check satisfied and every inventory agreed."""
    (project / "tests" / "conftest.py").write_text(hook, encoding="utf-8")
    status, log = _run(project, _demo(project, text=SIZES.format(behaviour="pass", timing="pass", prelude="")))
    assert status == 1 and expected in log and "total NOT GREEN" in log, log


# Plugins and the hooks that shape collection and running ---------------------------

MAKEITEM_WRAPPER = '''import pytest


@pytest.hookimpl(wrapper=True)
def pytest_pycollect_makeitem(collector, name, obj):
    result = yield
    if isinstance(result, list):           # pytest built [small] and [large]; [large] never reaches itemcollected
        result = [item for item in result if not getattr(item, "name", "").endswith("[large]")]
    return result
'''


def test_a_makeitem_wrapper_dropping_a_case_before_it_is_generated_is_not_green(project, monkeypatch):
    """The reviewer's probe: the wrapper removes [large] before
    pytest_itemcollected sees it, and the name-only source check accepts the
    surviving [small]. The plugin check refuses the unlisted hook; allowed,
    the same run would be green, which is why only listed hooks are trusted."""
    (project / "tests" / "conftest.py").write_text(MAKEITEM_WRAPPER, encoding="utf-8")
    path = _demo(project, text=SIZES.format(behaviour="pass", timing="pass", prelude=""))
    status, log = _run(project, path)
    assert status == 1 and "plugin tests/conftest.py implements pytest_pycollect_makeitem, not on ALLOWED_HOOKS" \
        in log and "total NOT GREEN" in log, log
    monkeypatch.setitem(run_natives.ALLOWED_HOOKS, ("tests/conftest.py", "pytest_pycollect_makeitem"), "demo")
    status, log = _run(project, path)
    assert status == 0 and "timing: inventory 2: 2 passed" in log, log


def test_an_unknown_plugin_is_not_green(project):
    """A plugin loaded through the configuration file's addopts (-p), with no
    hooks at all, is refused because it is not on ALLOWED_PLUGINS."""
    (project / "demo_extra.py").write_text("VALUE = 1\n", encoding="utf-8")
    (project / "pytest.ini").write_text("[pytest]\nmarkers =\n    native_timing: demo\npythonpath = .\n"
                                        "addopts = -p demo_extra\n", encoding="utf-8")
    status, log = _run(project, _demo(project))
    assert status == 1 and "plugin demo_extra.py is not on ALLOWED_PLUGINS" in log, log


# A test module's own pytest_* names ------------------------------------------------

# The reviewer's probe: the module's own pytest_generate_tests (called on the module,
# never registered as a plugin) narrows the declared ['small', 'large'] to ['small'].
# (Overriding a fixture's params this way fails to collect under pytest 9: the fixture
# manager parametrizes first and the hook's call is a duplicate parametrization.)
MODULE_HOOK = DEMO + '''

SIZES = ["small", "large"]


@pytest.mark.native_timing
def test_sizes(size):
    assert size in SIZES


def pytest_generate_tests(metafunc):
    if "size" in metafunc.fixturenames:
        metafunc.parametrize("size", SIZES[:1])
'''


def test_a_test_modules_own_generate_tests_hook_is_not_green(project, monkeypatch):
    path = _demo(project, text=MODULE_HOOK.format(behaviour="pass", timing="pass", prelude=""))
    status, log = _run(project, path)
    assert status == 1 and "pytest_generate_tests (pytest hook or setting in a test module)" in log, log
    monkeypatch.setattr(run_natives, "SOURCE_EXEMPT", ((f"{path}::pytest_generate_tests", "demo"),))
    status, log = _run(project, path)
    assert status == 0 and "timing: inventory 2: 2 passed" in log, log    # [large] never generated


PYTEST_NAMES = '''import pytest
from somewhere import pytest_generate_tests as hidden
import helpers as pytest_helpers

pytestmark = [pytest.mark.native_windows, pytest.mark.native_timing]
pytest_plugins = ["extra"]
globals()["pytest_collection_modifyitems"] = None


def helper():
    pytestmark = pytest.mark.native_windows


def pytest_configure(config):
    pass
'''


def test_pytest_names_in_a_test_module_are_unreadable():
    import ast
    assert sorted(run_natives.pytest_names(ast.parse(PYTEST_NAMES))) == sorted([
        "pytest_helpers (pytest hook or setting in a test module)",
        "pytest_plugins (pytest hook or setting in a test module)",
        "pytest_collection_modifyitems (string naming a pytest hook or setting)",
        "pytest_configure (pytest hook or setting in a test module)",
        "pytestmark (other than a module-level native mark)"])
    for allowed in ("pytestmark = pytest.mark.native_windows", "pytestmark = [pytest.mark.native_timing]"):
        assert run_natives.pytest_names(ast.parse(allowed)) == [], allowed
    for refused in ("pytestmark = pytest.mark.skip", "pytestmark = []",
                    "pytestmark = pytest.mark.parametrize('size', ['small'], indirect=True)",
                    "pytestmark = mark.native_windows", "pytestmark += [pytest.mark.native_timing]"):
        assert run_natives.pytest_names(ast.parse(refused)), refused


def test_an_aliased_hook_import_is_unreadable():
    """``from m import pytest_generate_tests`` binds the hook name itself."""
    import ast
    assert run_natives.pytest_names(ast.parse("from m import pytest_generate_tests")) == [
        "pytest_generate_tests (pytest hook or setting in a test module)"]


# Options that change what runs or an outcome -------------------------------------------

XFAIL = DEMO.format(behaviour='pytest.xfail("known broken")', timing="pass", prelude="")


@pytest.mark.parametrize("addopts, expected", [
    ("--runxfail", "option runxfail is True, not False"),
    ("--import-mode=importlib", "option importmode is 'importlib', not 'prepend'"),
    ("-p no:skipping", "option plugins is ['no:skipping', 'no:cacheprovider', 'no:anyio']"),
    ("--continue-on-collection-errors", "option continue_on_collection_errors is True"),
], ids=["runxfail", "import-mode", "no-skipping", "continue-on-collection-errors"])
def test_an_outcome_option_in_the_configuration_file_is_not_green(project, addopts, expected):
    """--runxfail turns pytest.xfail into a no-op: the xfailing test then
    records as passed, and was GREEN before options were recorded."""
    (project / "pytest.ini").write_text(f"[pytest]\nmarkers =\n    native_timing: demo\naddopts = {addopts}\n",
                                        encoding="utf-8")
    status, log = _run(project, _demo(project, text=XFAIL))
    assert status == 1 and expected in log, log


def test_without_runxfail_the_xfail_is_not_green_either(project):
    status, log = _run(project, _demo(project, text=XFAIL))
    assert status == 1 and "xfailed" in log, log


def test_option_problems_require_the_defaults_but_for_the_runners_own():
    options = dict(run_natives.REQUIRED_OPTIONS, markexpr="native_timing", override_ini=run_natives.runner_overrides())
    assert run_natives.option_problems({"effective": {"options": options}}, "timing") == []
    assert run_natives.option_problems({"effective": {"options": options}}, "behaviour")       # the tier's -m
    for name, value in (("runxfail", True), ("setuponly", True), ("noconftest", True), ("rootdir", "x"),
                        ("override_ini", run_natives.runner_overrides() + ["usefixtures=skipper"]),
                        ("plugins", ["no:cacheprovider"]),
                        ("plugins", ["no:anyio", "no:cacheprovider"]),
                        ("stepwise", True), ("lf", True), ("maxfail", 1)):
        assert run_natives.option_problems({"effective": {"options": dict(options, **{name: value})}}, "timing"), name
    del options["runxfail"]
    assert run_natives.option_problems({"effective": {"options": options}}, "timing")


# The whole configuration against the snapshot ---------------------------------------

def test_the_configuration_snapshot_covers_every_role(demo_snapshot):
    roles = json.loads(demo_snapshot)["roles"]
    assert sorted(roles) == ["behaviour", "child", "file", "timing"]
    for config in roles.values():
        assert {"ini", "option", "inipath", "rootpath", "warnoptions", "PYTHONWARNINGS"} <= set(config)
        assert config["rootpath"] == "." and config["inipath"] == "<root>/pytest.ini"
        assert "file_or_dir" not in config["option"] and "basetemp" not in config["option"]


# The reviewer's probe 1: a wildcard import binds the module hook that narrows the cases.
WILDCARD_HOOKS = '''SIZES = ["small", "large"]


def pytest_generate_tests(metafunc):
    if "size" in metafunc.fixturenames:
        metafunc.parametrize("size", SIZES[:1])
'''

WILDCARD = DEMO + '''
from demo_hooks import *  # noqa: F401,F403


@pytest.mark.native_timing
def test_sizes(size):
    pass
'''


def test_a_wildcard_import_of_a_hook_is_not_green(project):
    (project / "tests" / "demo_hooks.py").write_text(WILDCARD_HOOKS, encoding="utf-8")
    status, log = _run(project, _demo(project, text=WILDCARD.format(behaviour="pass", timing="pass", prelude="")))
    assert status == 1 and "demo_hooks.* (wildcard import)" in log, log


def test_wildcard_imports_are_unreadable():
    import ast
    assert run_natives.pytest_names(ast.parse("from os.path import *")) == ["os.path.* (wildcard import)"]
    assert run_natives.pytest_names(ast.parse("from . import *")) == [".* (wildcard import)"]


# The reviewer's probe 2: collect_imported_tests = false drops an imported test function.
IMPORTED = DEMO + '''
from demo_imported import test_imported  # noqa: F401
'''


def test_collect_imported_tests_false_is_not_green(project):
    (project / "tests" / "demo_imported.py").write_text("def test_imported():\n    pass\n", encoding="utf-8")
    path = _demo(project, text=IMPORTED.format(behaviour="pass", timing="pass", prelude=""))
    status, log = _run(project, path)
    assert status == 0 and "behaviour: inventory 2: 2 passed" in log, log           # collected by default
    (project / "pytest.ini").write_text(DEMO_INI + "collect_imported_tests = false\n", encoding="utf-8")
    status, log = _run(project, path)
    assert status == 1 and "ini.collect_imported_tests: False (expected True)" in log, log


# The reviewer's probe 3: -W ignore in addopts beats filterwarnings = error.
WARNS = DEMO.format(behaviour='import warnings; warnings.warn("deprecated", DeprecationWarning)', timing="pass",
                    prelude="")


def _rebaseline(project, ini_extra):
    """The project's configuration becomes DEMO_INI plus ``ini_extra`` and its
    snapshot is rewritten from it, as for a repository with that setting."""
    (project / "pytest.ini").write_text(DEMO_INI + ini_extra, encoding="utf-8")
    sample = _demo(project, "test_native_sample.py", text=DEMO.format(behaviour="pass", timing="pass", prelude=""))
    _demo(project, "test_native_dpi.py", text=CHILD.format(child="pass"))
    run_natives.write_config_snapshot(sample, "tests/test_native_dpi.py::test_child")
    for name in ("test_native_sample.py", "test_native_dpi.py"):
        (project / "tests" / name).unlink()


# Per-test marks: the reviewer's probe, where only the marker changes.
MARKED = DEMO + '''

@pytest.mark.parametrize("case", ["plain", {marked}])
def test_cases(case):
    import warnings
    warnings.warn("deprecated", DeprecationWarning)
'''


@pytest.mark.parametrize("marked, refused", [
    ('pytest.param("ignored", marks=pytest.mark.filterwarnings("ignore"))', "test_cases[ignored] has filterwarnings"),
    ('"also-plain"', None),
], ids=["param-marks", "baseline"])
def test_a_filterwarnings_mark_on_a_case_is_not_green(project, marked, refused):
    _rebaseline(project, "filterwarnings = error\n")
    status, log = _run(project, _demo(project, text=MARKED.format(behaviour="pass", timing="pass", prelude="",
                                                                   marked=marked)))
    assert status == 1, log
    if refused:                                      # the marked case passed; only the marker check refuses it
        assert refused in log and "test_cases[ignored] failed" not in log, log
    else:                                            # unmarked, the warning fails both cases
        assert "test_cases[plain] failed" in log and "test_cases[also-plain] failed" in log, log


def test_a_filterwarnings_decorator_is_not_green(project):
    _rebaseline(project, "filterwarnings = error\n")
    warns = 'import warnings; warnings.warn("deprecated", DeprecationWarning)'
    path = _demo(project, text=DEMO.format(behaviour=warns, timing="pass", prelude=""))
    status, log = _run(project, path)
    assert status == 1 and "test_behaviour failed" in log, log
    text = DEMO.format(behaviour=warns, timing="pass", prelude="").replace(
        "def test_behaviour", '@pytest.mark.filterwarnings("ignore")\ndef test_behaviour')
    path = _demo(project, text=text)
    status, log = _run(project, path)
    assert status == 1 and "test_behaviour has filterwarnings" in log and "test_behaviour failed" not in log, log


def test_marker_problems_allow_only_the_listed_markers(monkeypatch):
    allowed = ["native_windows", "native_timing", "parametrize"]
    assert run_natives.marker_problems({"markers": {"f::a[1]": allowed}}) == []
    for name in ("filterwarnings", "usefixtures", "skip", "skipif", "xfail", "anything"):
        assert run_natives.marker_problems({"markers": {"f::a": ["native_windows", name]}}), name
    assert run_natives.marker_problems({"markers": {DPI: ["native_windows", "skipif"]}}) == []   # the DPI gate
    assert run_natives.marker_problems({"markers": {DPI: ["xfail"]}})
    assert run_natives.marker_problems({})                                                         # an older record


# The interpreter: PYTHONOPTIMIZE strips asserts outside the rewritten test modules.
HELPER_ASSERT = DEMO.format(behaviour="demo_check.check()", timing="pass", prelude="import demo_check")


def test_an_optimized_interpreter_is_not_green(project, monkeypatch):
    (project / "tests" / "demo_check.py").write_text("def check():\n    assert 1 == 2, 'the helper caught it'\n",
                                                     encoding="utf-8")
    path = _demo(project, text=HELPER_ASSERT)
    status, log = _run(project, path)
    assert status == 1 and "test_behaviour failed" in log, log
    monkeypatch.setenv("PYTHONOPTIMIZE", "1")
    status, log = _run(project, path)
    assert status == 1 and "the interpreter runs with optimize 1" in log, log
    assert "test_behaviour failed" not in log, log                # the helper's assert was stripped: it passed


def test_python_problems_need_optimize_zero():
    flags = dict(CHILD_CONFIG["python"]["flags"])
    assert run_natives.python_problems({"config": {"python": {"flags": flags}}}) == []
    assert run_natives.python_problems({"config": {"python": {"flags": dict(flags, optimize=2)}}})
    assert run_natives.python_problems({"config": {}})


def test_a_warning_filter_that_turns_a_failure_into_a_pass_is_not_green(project):
    """A repository whose configuration says filterwarnings = error (its
    snapshot written with that setting): the warning fails the test, and an
    addopts -W ignore makes it pass, caught only by the snapshot."""
    _rebaseline(project, "filterwarnings = error\n")
    path = _demo(project, text=WARNS)
    status, log = _run(project, path)
    assert status == 1 and "test_behaviour failed" in log, log                       # the warning fails the test
    (project / "pytest.ini").write_text(DEMO_INI + "filterwarnings = error\naddopts = -W ignore\n", encoding="utf-8")
    status, log = _run(project, path)
    assert status == 1 and "option.pythonwarnings: ['ignore'] (expected None)" in log, log
    assert "test_behaviour failed" not in log, log            # it passed: only the snapshot caught it


def test_an_unrelated_ini_key_is_not_green(project):
    """No check names console_output_style: the snapshot catches settings
    nobody enumerated."""
    (project / "pytest.ini").write_text(DEMO_INI + "console_output_style = classic\n", encoding="utf-8")
    status, log = _run(project, _demo(project))
    assert status == 1 and "ini.console_output_style: classic (expected progress)" in log, log


def test_python_warning_options_are_not_green(project, monkeypatch):
    monkeypatch.setenv("PYTHONWARNINGS", "ignore")
    status, log = _run(project, _demo(project))
    assert status == 1 and "PYTHONWARNINGS: ignore (expected None)" in log, log


def test_config_problems_need_the_snapshot_and_the_record(project, monkeypatch):
    record = {"config": json.loads((project / "expected.json").read_text(encoding="utf-8"))["roles"]["timing"]}
    assert run_natives.config_problems(record, "timing", collect=True) == []
    assert run_natives.config_problems(record, "timing", collect=False)              # collectonly differs
    record["config"]["option"]["new_plugin_option"] = 1                               # a newly registered key
    assert "option.new_plugin_option" in run_natives.config_problems(record, "timing", collect=True)[0]
    assert run_natives.config_problems({}, "timing", collect=True)
    monkeypatch.setattr(run_natives, "CONFIG_SNAPSHOT", project / "missing.json")
    assert "no configuration snapshot" in run_natives.config_problems(record, "timing", collect=True)[0]


def test_an_unknown_conftest_is_not_green(project):
    (project / "conftest.py").write_text("VALUE = 1\n", encoding="utf-8")
    status, log = _run(project, _demo(project))
    assert status == 1 and "plugin conftest.py is not on ALLOWED_PLUGINS" in log, log


def test_plugin_problems_allow_only_listed_plugins_and_hooks():
    def record(*plugins):
        return {"plugins": [{"id": ident, "hooks": list(hooks)} for ident, hooks in plugins]}
    assert run_natives.plugin_problems(record(("pytest-xdist:xdist.plugin", ()),
                                              ("tests/conftest.py", ("pytest_collection_modifyitems",)))) == []
    assert run_natives.plugin_problems(record(("anyio:anyio.pytest_plugin", ())))
    assert run_natives.plugin_problems(record(("pytest-randomly:pytest_randomly", ())))   # not installed today
    assert run_natives.plugin_problems(record(("pytest-xdist:xdist.plugin", ("pytest_collection_modifyitems",))))
    assert run_natives.plugin_problems(record(("tests/conftest.py", ("pytest_generate_tests",))))
    assert run_natives.plugin_problems({})                                            # an older record


def _selected(items, collected, timing=(), deselected=()):
    return {"items": list(items), "collected": list(collected), "timing_items": list(timing),
            "deselected": list(deselected)}


def test_selection_keeps_exactly_the_tiers_marker_subset():
    items, timing = ["f::a", "f::b[1]", "f::b[2]"], ["f::b[1]", "f::b[2]"]
    assert run_natives.selection(_selected(items, items), None) == []
    assert run_natives.selection(_selected(items, timing, timing, ["f::a"]), "timing", items) == []
    assert run_natives.selection(_selected(items, ["f::a"], timing, timing), "behaviour", items) == []
    # the whole file loses nothing, even when reported
    assert run_natives.selection(_selected(items, items[:2], timing, ["f::b[2]"]), None)
    # a tier loses a marked case, reported or not
    assert run_natives.selection(_selected(items, ["f::b[1]"], timing, ["f::a", "f::b[2]"]), "timing", items)
    assert run_natives.selection(_selected(items, ["f::b[1]"], timing, ["f::a"]), "timing", items)
    # the tier's own removal unreported, or a deselection of a collected item
    assert run_natives.selection(_selected(items, timing, timing), "timing", items)
    assert run_natives.selection(_selected(items, items, timing, ["f::a"]), None)
    # generated items differ from the whole file's, or the record predates the fields
    assert run_natives.selection(_selected(items[:2], ["f::b[1]"], ["f::b[1]"], ["f::a"]), "timing", items)
    assert run_natives.selection({"collected": items}, None)


# Test classes the source check cannot read ----------------------------------------

CLASSES = '''class Base:
    def test_inherited(self):
        pass


class TestOuter:
    def test_x(self):
        pass

    class TestInner:
        def test_y(self):
            pass


class TestDerived(Base):
    def test_own(self):
        pass


class TestPlain(object):
    def test_z(self):
        pass


class TestMeta(metaclass=type):
    pass
'''


HIDDEN = '''import pytest


def helper():
    class Local:
        pass


if True:
    def test_conditional():
        pass

try:
    class TestInTry:
        pass
except ImportError:
    pass


def test_twice():
    pass


def test_twice():
    pass
'''


def test_every_class_and_every_test_function_off_the_module_level_is_unreadable():
    assert run_natives.unreadable_definitions(CLASSES) == [
        "Base (class)", "TestOuter (class)", "TestOuter::TestInner (class)", "TestDerived (class)",
        "TestPlain (class)", "TestMeta (class)"]
    assert run_natives.unreadable_definitions(HIDDEN) == [
        "helper::Local (class)", "test_conditional (test function not at module level)", "TestInTry (class)",
        "test_twice (test function defined twice)"]
    assert run_natives.unreadable_definitions("def test_a():\n    pass\n\n\ndef helper():\n    pass\n") == []


def test_exemptions_name_a_definition_or_what_it_encloses(monkeypatch):
    monkeypatch.setattr(run_natives, "SOURCE_EXEMPT", (("f.py::helper::POINT", "local"),))
    assert run_natives.exempt("f.py::helper::POINT") and run_natives.exempt("f.py::helper::POINT::inner")
    assert not run_natives.exempt("f.py::helper::POINTER") and not run_natives.exempt("f.py::helper")


def test_the_native_files_define_only_what_the_source_check_can_vouch_for():
    """Today no native file defines a test class or a test function off the
    module level; the one class (a ctypes structure inside a helper) is exempt."""
    for path in sorted((ROOT / "tests").glob("test_native_*.py")):
        relative = path.relative_to(ROOT).as_posix()
        unread = [entry for entry in run_natives.unreadable_definitions(path.read_text(encoding="utf-8-sig"))
                  if not run_natives.exempt(f"{relative}::{entry.split(' ', 1)[0]}")]
        assert unread == [], relative


INHERITED = '''class Base:
    def test_inherited(self):
        pass


class TestDerived(Base):
    pass
'''

NESTED = '''class TestOuter:
    class TestInner:
        def test_y(self):
            pass
'''

# The reviewer's probes: classes inside compound statements escaped both walkers.
CONDITIONAL_NESTED = '''class TestOuter:
    if True:
        class TestInner:
            def test_y(self):
                pass
'''

CONDITIONAL_INHERITED = '''class Base:
    def test_inherited(self):
        pass


if True:
    class TestDerived(Base):
        pass
'''


@pytest.mark.parametrize("body, name", [(INHERITED, "TestDerived"), (NESTED, "TestOuter::TestInner"),
                                        (CONDITIONAL_NESTED, "TestOuter::TestInner"),
                                        (CONDITIONAL_INHERITED, "TestDerived")],
                         ids=["inherited", "nested", "nested-under-if", "inherited-under-if"])
def test_a_file_with_an_unreadable_test_class_is_not_green(project, monkeypatch, body, name):
    path = _demo(project, prelude=body)
    status, log = _run(project, path)
    assert status == 1 and "the source check cannot vouch for" in log and f"{name} (class)" in log, log
    top = name.split("::")[0]
    monkeypatch.setattr(run_natives, "SOURCE_EXEMPT", ((f"{path}::{top}", "read by hand"),
                                                        (f"{path}::Base", "read by hand")))
    status, log = _run(project, path)
    assert status == 0, log


# DPI child records ---------------------------------------------------------------

def _child(**extra):
    record = _record({DPI: "passed"}, child=True, pid=2, ppid=1)
    record.update(extra)
    return record


@pytest.mark.parametrize("change", [
    {"exitstatus": 1},
    {"collect_errors": [{"node": "x", "error": "boom"}]},
    {"collect_skips": [{"node": "x", "reason": "no"}]},
    {"collected": [DPI, "tests/test_native_editing.py::other"]},
    {"collected": ["tests/test_native_editing.py::other"], "outcomes": {"tests/test_native_editing.py::other": "passed"},
     "calls": {"tests/test_native_editing.py::other": 1}},
    {"outcomes": {DPI: "skipped"}},
    {"outcomes": {DPI: "passed", "x::y": "failed"}},
    {"calls": {DPI: 2}},
    {"plugins": [{"id": "conftest.py", "hooks": []}]},
    {"plugins": [{"id": "anyio:anyio.pytest_plugin", "hooks": []}]},
    {"effective": {"options": dict(run_natives.REQUIRED_OPTIONS, markexpr="", override_ini=None, runxfail=True)}},
    {"effective": {"options": dict(run_natives.REQUIRED_OPTIONS, markexpr="", override_ini=None,
                                   plugins=["no:cacheprovider", "no:skipping"])}},
    {"effective": {}},
    {"config": dict(CHILD_CONFIG, warnoptions=["ignore"])},
    {"plugins": [{"id": "tests/conftest.py", "hooks": ["pytest_runtest_makereport"]}]},
])
def test_an_incomplete_child_record_vouches_for_nothing(change):
    parent = _record({DPI: "skipped"}, reasons={DPI: DPI_REASON})
    accounting, skips, problems = run_natives.judge([DPI], parent, [_child(**change)])
    assert accounting["allowed skips"] == 0 and problems
    assert run_natives.judge([DPI], parent, [_child()])[2] == []


def test_a_child_for_a_node_off_the_allowlist_is_not_green_beside_a_valid_child():
    """Pins the child allowlist on its own: the valid child covers the
    parent's skip, so only the allowlist rejects the extra child."""
    other = "tests/test_native_editing.py::other"
    extra = _child(pid=3, collected=[other], outcomes={other: "passed"}, calls={other: 1})
    parent = _record({DPI: "skipped"}, reasons={DPI: DPI_REASON})
    accounting, skips, problems = run_natives.judge([DPI], parent, [_child(), extra])
    assert accounting["allowed skips"] == 1
    assert problems and all("pid 3" in problem and "not one allowed child node" in problem for problem in problems)


# The DPI allowance, partial mode, the environment and command lines -----------

CHILD = '''import os
import subprocess
import sys

import pytest


def test_parent():
    env = dict(os.environ, TEDEDIT_NATIVE_CHILD="1")
    done = subprocess.run([sys.executable, "-m", "pytest", "-q", "-rs", "-p", "no:cacheprovider", "-p", "no:anyio",   # CHILD_ARGS
                           __file__ + "::test_child"], env=env, capture_output=True, text=True)
    assert done.returncode == 0, done.stdout


@pytest.mark.skipif(os.environ.get("TEDEDIT_NATIVE_CHILD") != "1", reason="fresh native DPI subprocess only")
def test_child():
    {child}
'''


def test_the_dpi_skip_is_allowed_only_with_the_child_pass(project, monkeypatch):
    monkeypatch.setattr(run_natives, "ALLOWED_SKIPS", (("tests/test_native_dpi.py::test_child", DPI_REASON,
                                                        "child passed"),))
    path = _demo(project, "test_native_dpi.py", text=CHILD.format(child="pass"))
    status, log = _run(project, path, "--tier", "behaviour")
    assert status == 1 and "tests/test_native_dpi.py::test_child has skipif" in log, log   # the gate's mark
    monkeypatch.setattr(run_natives, "ITEM_MARKER_EXEMPT",
                        (("tests/test_native_dpi.py::test_child", "skipif", "gate"),))
    status, log = _run(project, path, "--tier", "behaviour")
    assert status == 0, log
    assert "skipped tests/test_native_dpi.py::test_child: fresh native DPI subprocess only (allowed: child passed)" in log
    path = _demo(project, "test_native_dpi.py", text=CHILD.format(child='pytest.skip("no context")'))
    status, log = _run(project, path, "--tier", "behaviour")
    assert status == 1, log


def test_filters_need_partial(project):
    path = _demo(project)
    with pytest.raises(SystemExit):
        run_natives.parse([path, "--", "-k", "behaviour"])
    with pytest.raises(SystemExit):
        run_natives.parse([path + "::test_behaviour"])


def test_a_partial_run_is_labelled_and_judged_against_its_own_inventory(project):
    status, log = _run(project, "--partial", _demo(project), "--", "-k", "behaviour")
    assert status == 0, log
    assert "total PARTIAL (not a full run): 1 of 1 nodes" in log


def test_an_empty_full_run_is_not_green(project, monkeypatch):
    monkeypatch.setattr(run_natives, "native_files", lambda: [])
    status, log = _run(project)
    assert status == 1 and "NOT GREEN" in log


INVENTORY_TEST_WORKERS = 2
INVENTORY_SYNC_TIMEOUT_SECONDS = 3
FAKE_RUN_TIMEOUT_SECONDS = 10
FAKE_HANG_POLL_SECONDS = 0.75
FAKE_EXIT_DELAY_SECONDS = 0.125
FAKE_KILL_STATUS = 1


class FakeInventoryChild:
    finish_collection: Callable[[], None]

    def __init__(self, pid: int) -> None:
        self.pid: int = pid
        self.returncode = 0

    def poll(self) -> int:
        return self.returncode

    def communicate(self, *, timeout: float) -> tuple[str, None]:
        self.finish_collection()
        return "fake collection", None


class FakeInventoryProcesses:
    def __init__(self) -> None:
        self.files: list[str] = [f"tests/test_native_{name}.py" for name in ("z", "a", "m", "b")]
        self.commands: dict[str, list[list[str]]] = {}
        self.finished: list[str] = []
        self.desktop: list[tuple[str, str]] = []
        self.failing_file: str | None = None
        self.finish_second_first = False
        self.first_started: Event = Event()
        self.second_finished: Event = Event()
        self.lock: Lock = Lock()
        self.active = 0
        self.peak = 0
        self.pid = 0

    def launch(
        self, line: list[str], *, cwd: Path, stdout: object, stderr: int,
        text: bool, encoding: str, errors: str, env: dict[str, str],
    ) -> FakeInventoryChild:
        path: str = line[-1]
        tier: str | None = next((tier for tier, marker in run_natives.TIERS.items() if marker in line), None)
        is_collection: bool = "--collect-only" in line
        with self.lock:
            self.pid += 1
            child: FakeInventoryChild = FakeInventoryChild(self.pid)
            if is_collection:
                self.commands.setdefault(path, []).append(line)
                self.active += 1
                self.peak = max(self.active, self.peak)
            else:
                assert tier is not None
                if self.finish_second_first:
                    assert self.active == 0 and set(self.finished) == set(self.files)
                self.desktop.append((path, tier))
        results: Path = Path(env["TEDEDIT_NATIVE_RESULTS_DIR"])
        outcomes: dict[str, str] = {f"{path}::test_{name}": "passed" for name in run_natives.TIERS
                                    if tier is None or name == tier}
        record: run_natives.Record = _record(outcomes, token=env["TEDEDIT_NATIVE_RUN_TOKEN"], pid=child.pid)
        if not is_collection:
            (results / "record.json").write_text(json.dumps(record), encoding="utf-8")
            return child

        def finish_collection() -> None:
            # Force the first submitted inventory to finish after the second without relying on sleep.
            is_whole_file: bool = tier is None
            if self.finish_second_first and is_whole_file:
                self.wait_for_other_collection(path)
            if path != self.failing_file:
                (results / "record.json").write_text(json.dumps(record), encoding="utf-8")
            with self.lock:
                self.active -= 1
                if tier == "timing":
                    self.finished.append(path)
                    if path == self.files[1]:
                        self.second_finished.set()

        child.finish_collection = finish_collection
        return child

    def wait_for_other_collection(self, path: str) -> None:
        if path == self.files[0]:
            self.first_started.set()
            assert self.second_finished.wait(INVENTORY_SYNC_TIMEOUT_SECONDS), "inventories did not overlap"
        if path == self.files[1]:
            assert self.first_started.wait(INVENTORY_SYNC_TIMEOUT_SECONDS), "inventories did not overlap"


class FakeInventoryCensus:
    def __init__(self) -> None:
        self.pid: int
        self.closed = False

    def start(self, launch: Callable[[list[str]], FakeInventoryChild], line: list[str]) -> FakeInventoryChild:
        child: FakeInventoryChild = launch(line)
        self.pid = child.pid
        return child

    def result(self) -> dict[str, int]:
        assert not self.closed
        return {"total": 1, "pid": self.pid}

    def close(self) -> None:
        self.closed = True


@pytest.fixture
def inventory_processes(monkeypatch: pytest.MonkeyPatch) -> FakeInventoryProcesses:
    processes: FakeInventoryProcesses = FakeInventoryProcesses()
    monkeypatch.setattr(run_natives.subprocess, "Popen", processes.launch)
    monkeypatch.setattr(run_natives, "nudge_mouse", lambda: None)
    return processes


def test_inventories_overlap_within_worker_limit_and_merge_before_desktop_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, inventory_processes: FakeInventoryProcesses,
) -> None:
    processes: FakeInventoryProcesses = inventory_processes
    processes.finish_second_first = True
    monkeypatch.setattr(run_natives, "INVENTORY_WORKERS", INVENTORY_TEST_WORKERS)
    monkeypatch.setattr(run_natives.select_natives, "Census", FakeInventoryCensus)
    run: run_natives.Run = run_natives.Run(tmp_path / "natives.log", FAKE_RUN_TIMEOUT_SECONDS, [], partial=True,
                                          evidence=True)

    for tier in run_natives.TIERS:
        run.tier(processes.files, tier, jobs=1)

    assert processes.peak == INVENTORY_TEST_WORKERS
    assert processes.finished[0] == processes.files[1]
    assert list(run.inventories) == processes.files
    assert processes.desktop == [(path, tier) for tier in run_natives.TIERS for path in processes.files]
    assert not run.failed
    collection_traces: list[tuple[str, str]] = [
        (path, trace.name.split("-", 1)[1]) for path, trace, _ in run.traced if "-collect-" in trace.name
    ]
    assert collection_traces == [(path, f"collect-{tier or 'file'}-{Path(path).stem}.trace")
                                 for path in processes.files for tier in (None, *run_natives.TIERS)]
    for path in processes.files:
        assert processes.commands[path] == [
            run_natives.command(path, tier, [], collect=True) for tier in (None, *run_natives.TIERS)
        ]


@pytest.mark.parametrize("stop_on_failure", [True, False])
def test_inventory_failure_obeys_stop_on_failure(
    tmp_path: Path, inventory_processes: FakeInventoryProcesses, stop_on_failure: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(run_natives, "INVENTORY_WORKERS", INVENTORY_TEST_WORKERS)
    processes: FakeInventoryProcesses = inventory_processes
    processes.failing_file = processes.files[1]
    run: run_natives.Run = run_natives.Run(tmp_path / "natives.log", FAKE_RUN_TIMEOUT_SECONDS, [], partial=True,
                                          stop_on_failure=stop_on_failure)

    run.tier(processes.files, "behaviour", jobs=1)

    assert run.failed and run.not_green == [f"{Path(processes.failing_file).stem} [inventory]"]
    assert processes.active == 0
    if stop_on_failure:
        assert not processes.desktop
        assert set(processes.commands) == set(processes.files[:INVENTORY_TEST_WORKERS])
    else:
        assert processes.desktop == [(path, "behaviour") for path in processes.files if path != processes.failing_file]


class FakeExitClock:
    def __init__(self, exit_seconds: float | None) -> None:
        self.now_seconds = 0.0
        self.exit_seconds: float | None = exit_seconds
        self.returncode: int | None = None
        self.waits: list[float] = []

    def monotonic(self) -> float:
        return self.now_seconds

    def sleep(self, seconds: float) -> None:
        self.now_seconds += seconds

    def poll(self) -> int | None:
        if self.exit_seconds is not None and self.now_seconds >= self.exit_seconds:
            self.returncode = 0
        return self.returncode

    def wait(self, *, timeout: float | None = None) -> int:
        if self.returncode is not None:
            return self.returncode
        assert timeout is not None
        self.waits.append(timeout)
        if self.exit_seconds is not None and self.exit_seconds <= self.now_seconds + timeout:
            self.now_seconds = self.exit_seconds
            self.returncode = 0
            return self.returncode
        self.now_seconds += timeout
        raise subprocess.TimeoutExpired("fake process", timeout)

    def kill(self) -> None:
        self.returncode = FAKE_KILL_STATUS


@pytest.mark.parametrize("exits", [True, False])
def test_wait_wakes_on_exit_without_missing_the_hang_poll_or_deadline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, exits: bool,
) -> None:
    exit_seconds: float = FAKE_HANG_POLL_SECONDS + FAKE_EXIT_DELAY_SECONDS
    clock: FakeExitClock = FakeExitClock(exit_seconds if exits else None)
    run: run_natives.Run = run_natives.Run(tmp_path / "natives.log", 1, [])
    monkeypatch.setattr(run_natives, "time", clock)
    monkeypatch.setattr(run_natives, "HANG_POLL_SECONDS", FAKE_HANG_POLL_SECONDS)
    inspections: list[float] = []

    def inspect(process: FakeExitClock, folder: Path, reported: set[Path]) -> None:
        inspections.append(clock.monotonic())

    monkeypatch.setattr(run, "end_new_hangs", inspect)
    monkeypatch.setattr(run, "record_finished_census", lambda process: None)
    status: int
    problems: list[str]
    status, problems, _ = run.wait_for("test.py", "behaviour", clock, StringIO(), clock.monotonic(), tmp_path)

    assert inspections == [0, FAKE_HANG_POLL_SECONDS]
    assert clock.waits == [FAKE_HANG_POLL_SECONDS, run.timeout - FAKE_HANG_POLL_SECONDS]
    assert clock.monotonic() == (exit_seconds if exits else run.timeout)
    assert (status, bool(problems)) == ((0, False) if exits else (FAKE_KILL_STATUS, True))


def _started_environment(monkeypatch, tmp_path, tier):
    seen = {}

    class Process:
        pid = 1

        def wait(self, timeout=None):
            return 0

    def popen(command, **kwargs):
        seen.update(kwargs["env"])
        return Process()
    monkeypatch.setattr(run_natives.subprocess, "Popen", popen)
    monkeypatch.setattr(run_natives, "nudge_mouse", lambda: None)
    run = run_natives.Run(tmp_path / "natives.log", 60, [])
    started = run.start("tests/test_native_phase5.py", tier)
    started[1].close()
    return seen


@pytest.mark.parametrize("inherited", [None, "0", "1"])
def test_the_timing_tier_is_always_cold(monkeypatch, tmp_path, inherited):
    if inherited is None:
        monkeypatch.delenv("TEDEDIT_NATIVE_COLD_CACHE", raising=False)
    else:
        monkeypatch.setenv("TEDEDIT_NATIVE_COLD_CACHE", inherited)
    assert _started_environment(monkeypatch, tmp_path, "timing")["TEDEDIT_NATIVE_COLD_CACHE"] == "1"


def test_the_behaviour_tier_keeps_the_callers_seed_setting(monkeypatch, tmp_path):
    monkeypatch.delenv("TEDEDIT_NATIVE_COLD_CACHE", raising=False)
    assert "TEDEDIT_NATIVE_COLD_CACHE" not in _started_environment(monkeypatch, tmp_path, "behaviour")


def _main(monkeypatch, tmp_path, argv):
    """Run main() with the processes stubbed: [(files, tier)] and the extra
    pytest arguments it would have used."""
    calls, extras = [], []

    def tier(self, files, tier, jobs):
        calls.append((list(files), tier))
        extras.append(list(self.extra))
    monkeypatch.setattr(run_natives.Run, "tier", tier)
    monkeypatch.setattr(run_natives, "write_config_snapshot", lambda: calls.append(("snapshot", None)) or {})
    monkeypatch.setattr(run_natives, "evidence_preconditions", lambda log: None)
    monkeypatch.setattr(run_natives, "finish_evidence", lambda run, status, start, path: True)
    monkeypatch.setattr(run_natives.select_natives, "snapshot", lambda *args, **kwargs: {})
    monkeypatch.delenv("PYTEST_ADDOPTS", raising=False)
    argv = list(argv)
    if "--log" in argv:
        argv[argv.index("--log") + 1] = str(tmp_path / Path(argv[argv.index("--log") + 1].replace("\\", "/")).name)
    else:
        argv = ["--log", str(tmp_path / "natives.log")] + argv
    run_natives.main(argv)
    return calls, extras[0] if extras else []


def test_files_before_options_parse(monkeypatch, tmp_path):
    calls, extra = _main(monkeypatch, tmp_path, ["tests/test_native_phase7.py", "--tier", "timing"])
    assert calls == [(["tests/test_native_phase7.py"], "timing")] and extra == []


def test_arguments_after_a_lone_dash_dash_go_to_pytest(monkeypatch, tmp_path):
    calls, extra = _main(monkeypatch, tmp_path, ["--tier", "behaviour", "--partial", "tests/test_native_tools.py",
                                                 "--", "-k", "gestures", "--tier"])
    assert calls == [(["tests/test_native_tools.py"], "behaviour")] and extra == ["-k", "gestures", "--tier"]


def test_every_documented_runner_command_parses(monkeypatch, tmp_path):
    texts = [(ROOT / "docs" / "testing-natives.md").read_text(encoding="utf-8"),
             (ROOT / "tools" / "run_natives.py").read_text(encoding="utf-8")]
    pattern = re.compile(r"^\s*py -3\.12 tools/run_natives\.py(.*)$", re.M)
    commands = sorted({match.strip() for text in texts for match in pattern.findall(text)})
    assert len(commands) >= 3
    for line in commands:
        argv = shlex.split(line, posix=False)
        calls, extra = _main(monkeypatch, tmp_path, argv)
        args, expected_extra = run_natives.parse(argv)
        assert extra == expected_extra, line
        if args.write_config_snapshot:
            assert calls == [("snapshot", None)], line              # writes the snapshot and runs nothing
            continue
        assert [tier for _, tier in calls] == (["behaviour", "timing"] if args.tier == "all" else [args.tier]), line
        for files, _ in calls:
            assert all(path.startswith("tests/test_native_") and path.endswith(".py") for path in files), line


def test_no_documented_command_names_a_removed_option():
    text = (ROOT / "docs" / "testing-natives.md").read_text(encoding="utf-8")
    for removed in ("--cover", "native_owners.json", "--write-owners", "test/native-select"):
        assert removed not in text


# --- --select and --write-evidence (tools/select_natives.py) ----------------------------------

class _Selection:
    def __init__(self, files, natives):
        self.files, self.natives, self.everything, self.reasons, self.evidence = files, natives, [], {}, None

    def seconds(self, files):
        return None


def _stub_selection(project, monkeypatch, chosen):
    """Two demo native files; the selector stubbed to choose ``chosen``."""
    first, second = _demo(project, "test_native_a.py"), _demo(project, "test_native_b.py")
    natives = [first, second]
    files = [natives[index] for index in chosen]
    seen = {}

    def select(evidence, changed_from, root):
        seen.update(evidence=evidence, changed_from=changed_from, root=root)
        return _Selection(files, natives)
    monkeypatch.setattr(run_natives.select_natives, "select", select)
    return natives, seen


def test_a_selected_run_is_partial_and_runs_only_the_selection(project, monkeypatch):
    natives, seen = _stub_selection(project, monkeypatch, [1])
    status, log = _run(project, "--select", "--changed-from", "main", "--evidence", "e.json")
    assert status == 0 and "total PARTIAL (selected 1 of 2 native files; not a full run): 2 of 2 nodes" in log, log
    assert f"== {natives[1]} [behaviour]" in log and f"== {natives[0]} [behaviour]" not in log
    assert "select: selected 1 of 2 native files" in log and " SELECTED" in log.splitlines()[0]
    assert seen == {"evidence": "e.json", "changed_from": "main", "root": run_natives.ROOT}
    scope = log.index(f"select: {run_natives.select_natives.SCOPE}")
    assert scope < log.index("select: selected 1 of 2")                # the scope tops every selected run


def test_the_runner_help_states_the_selector_s_scope_and_backstop():
    text = run_natives.parser().format_help()
    assert "machine drift" in text.lower() and "nightly full run" in text


def test_a_selection_of_nothing_runs_nothing_and_is_partial(project, monkeypatch):
    _stub_selection(project, monkeypatch, [])
    status, log = _run(project, "--select")
    assert status == 0 and "total PARTIAL (selected 0 of 2 native files; not a full run): 0 of 0 nodes" in log, log
    assert "[behaviour]" not in log


def test_a_selection_of_every_file_is_a_full_run(project, monkeypatch):
    _stub_selection(project, monkeypatch, [0, 1])
    status, log = _run(project, "--select")
    assert status == 0 and "total GREEN (the selector chose every native file): 4 of 4 nodes" in log, log


def test_a_failing_selected_file_is_not_green(project, monkeypatch):
    natives, _ = _stub_selection(project, monkeypatch, [1])
    _demo(project, "test_native_b.py", behaviour="assert False")
    status, log = _run(project, "--select")
    assert status == 1 and "total NOT GREEN" in log


def test_a_run_of_some_files_or_one_tier_is_partial(project):
    first, second = _demo(project, "test_native_a.py"), _demo(project, "test_native_b.py")
    status, log = _run(project, first)
    assert status == 0 and "total PARTIAL (1 of 2 native files; not a full run)" in log, log
    status, log = _run(project, first, second, "--tier", "behaviour")
    assert status == 0 and "total PARTIAL (2 of 2 native files, behaviour tier only; not a full run)" in log, log


@pytest.mark.parametrize("argv", [["--changed-from", "x"], ["--select", "tests/test_native_a.py"],
                                  ["--select", "--partial"], ["--select", "--write-evidence"],
                                  ["--write-evidence", "tests/test_native_a.py"], ["--write-evidence", "--partial"],
                                  ["--write-evidence", "--tier", "timing"]])
def test_select_and_evidence_options_refuse_what_they_cannot_honour(argv):
    with pytest.raises(SystemExit):
        run_natives.parse(argv)


def test_the_tracer_reaches_a_process_only_with_evidence(monkeypatch, tmp_path):
    monkeypatch.setenv("TEDEDIT_NATIVE_TRACE_DIR", "inherited")
    monkeypatch.setenv("TEDEDIT_NATIVE_TRACE_LABEL", "inherited")
    plain = run_natives.environment("behaviour", tmp_path, "t")
    assert "TEDEDIT_NATIVE_TRACE_DIR" not in plain and "TEDEDIT_NATIVE_TRACE_LABEL" not in plain
    assert str(run_natives.select_natives.TRACE_DIR) not in plain["PYTHONPATH"]
    traced = run_natives.environment("timing", tmp_path, "t", tmp_path / "trace", "tests/test_native_x.py")
    assert traced["TEDEDIT_NATIVE_TRACE_DIR"] == str((tmp_path / "trace").resolve())
    assert traced["TEDEDIT_NATIVE_TRACE_LABEL"] == "tests/test_native_x.py"
    parts = traced["PYTHONPATH"].split(run_natives.os.pathsep)
    assert parts[:3] == [".", str(run_natives.TOOLS), str(run_natives.select_natives.TRACE_DIR)]


def _git(root, *args):
    import subprocess
    subprocess.run(["git", "-C", str(root), *args], check=True, capture_output=True, text=True)


def _committed(project):
    _git(project, "init", "-q")
    _git(project, "config", "user.email", "t@example.com")
    _git(project, "config", "user.name", "t")
    _git(project, "add", ".")
    _git(project, "commit", "-q", "-m", "demo")


@pytest.fixture
def roots(project, tmp_path_factory, monkeypatch):
    """The external roots of a demo project's evidence run: the interpreter's
    folders and the runner's tools (its processes load both) and a data
    folder; no kernel. Hashed by size and mtime only here: the interpreter's
    16,000 files take minutes to hash (hashing has its own tests)."""
    import site
    data = tmp_path_factory.mktemp("data")
    (data / "input.txt").write_text("input", encoding="utf-8")
    folders = sorted({sys.base_prefix, sys.prefix, *site.getsitepackages(), site.getusersitepackages()})
    declared = {f"python {index}": Path(folder) for index, folder in enumerate(folders)}
    declared.update(tools=run_natives.TOOLS, data=data)
    monkeypatch.setattr(run_natives.select_natives, "declared_roots", lambda root, env=None: dict(declared))
    monkeypatch.setattr(run_natives.select_natives, "hash_table", lambda base, table: (
        {name: list(entry[:2]) + (["-"] if entry[0] >= 0 else list(entry[2:])) for name, entry in table.items()}, []))
    monkeypatch.setenv("TEDEDIT_FORMAT_DIR", str(data / "no-kernel"))
    return data


@pytest.mark.skipif(sys.platform != "win32", reason="the evidence's process census is a Windows job object")
def test_write_evidence_then_select_end_to_end(project, roots, tmp_path_factory, monkeypatch):
    """A real traced full run of two demo files writes evidence; the selector
    then picks only the file a change reaches, and nothing for a document."""
    (project / "tests" / "demo_helper.py").write_text("def value():\n    return 1\n", encoding="utf-8")
    _demo(project, "test_native_a.py", prelude="from demo_helper import value\n")
    _demo(project, "test_native_b.py")
    (project / "notes.md").write_text("notes\n", encoding="utf-8")
    (project / ".gitignore").write_text("__pycache__/\n", encoding="utf-8")
    _committed(project)
    outside = tmp_path_factory.mktemp("logs")
    evidence = outside / "evidence.json"
    status = run_natives.main(["--log", str(outside / "natives.log"), "--write-evidence", "--evidence", str(evidence)])
    log = (outside / "natives.log").read_text(encoding="utf-8")
    assert status == 0 and "total GREEN: 4 of 4 nodes" in log and "evidence written" in log, log
    assert "0 unbounded native files" in log and "the unchanged tree selects 0 of 2" in log, log
    data = json.loads(evidence.read_text(encoding="utf-8"))
    assert "<root>/tests/demo_helper.py" in data["natives"]["tests/test_native_a.py"]["files"]
    assert "<root>/tests/demo_helper.py" not in data["natives"]["tests/test_native_b.py"]["files"]
    select = run_natives.select_natives.select
    assert select(evidence, root=project).files == []
    (project / "notes.md").write_text("more notes\n", encoding="utf-8")
    assert select(evidence, root=project).files == []
    (project / "tests" / "demo_helper.py").write_text("def value():\n    return 2\n", encoding="utf-8")
    assert select(evidence, root=project).files == ["tests/test_native_a.py"]


def test_write_evidence_refuses_a_dirty_checkout_or_a_log_inside_it(project, roots, tmp_path_factory):
    _demo(project)
    _committed(project)
    outside = tmp_path_factory.mktemp("logs")
    with pytest.raises(SystemExit, match="outside the checkout"):
        run_natives.main(["--log", str(project / "natives.log"), "--write-evidence"])
    (project / "untracked.txt").write_text("x", encoding="utf-8")
    with pytest.raises(SystemExit, match="not clean"):
        run_natives.main(["--log", str(outside / "natives.log"), "--write-evidence"])


def test_a_run_that_is_not_green_writes_no_evidence(project, roots, tmp_path_factory):
    _demo(project, behaviour="assert False")
    _committed(project)
    outside = tmp_path_factory.mktemp("logs")
    evidence = outside / "evidence.json"
    status = run_natives.main(["--log", str(outside / "natives.log"), "--write-evidence", "--evidence", str(evidence)])
    log = (outside / "natives.log").read_text(encoding="utf-8")
    assert status == 1 and "evidence NOT written: the run is NOT GREEN" in log and not evidence.exists(), log


def test_a_checkout_that_changes_during_the_run_writes_no_evidence(project, roots, tmp_path_factory, monkeypatch):
    _demo(project)
    _committed(project)
    outside = tmp_path_factory.mktemp("logs")
    evidence = outside / "evidence.json"
    real = run_natives.Run.tier

    def tier(self, files, tier, jobs):
        real(self, files, tier, jobs)
        (project / "late.txt").write_text("x", encoding="utf-8")
    monkeypatch.setattr(run_natives.Run, "tier", tier)
    status = run_natives.main(["--log", str(outside / "natives.log"), "--write-evidence", "--evidence", str(evidence)])
    log = (outside / "natives.log").read_text(encoding="utf-8")
    assert status == 1 and "evidence NOT written" in log and "not clean" in log and not evidence.exists(), log


@pytest.mark.skipif(sys.platform != "win32", reason="the evidence's process census is a Windows job object")
@pytest.mark.parametrize("edit_input", [False, True])
def test_the_runner_excludes_only_its_own_artifacts(project, roots, monkeypatch, edit_input):
    """The log, its results folder, the output logs and the evidence file sit
    in a folder of a declared root beside an input. The run's own artifacts
    must not count as a change of the root (or no evidence is ever written);
    the input beside them must (excluding the log's folder would hide it)."""
    _demo(project)
    (project / ".gitignore").write_text("__pycache__/\n", encoding="utf-8")
    _committed(project)
    logs = roots / "logs"
    logs.mkdir()
    beside = logs / "beside.txt"
    beside.write_text("before", encoding="utf-8")
    evidence = logs / "evidence.json"
    if edit_input:
        real = run_natives.Run.tier

        def tier(self, files, tier, jobs):
            real(self, files, tier, jobs)
            beside.write_text("edited during the run", encoding="utf-8")
        monkeypatch.setattr(run_natives.Run, "tier", tier)
    status = run_natives.main(["--log", str(logs / "natives.log"), "--write-evidence", "--evidence", str(evidence)])
    log = (logs / "natives.log").read_text(encoding="utf-8")
    if edit_input:
        assert status == 1 and "evidence NOT written: changed during the run: root data: logs/beside.txt" in log, log
        assert not evidence.exists()
    else:
        assert status == 0 and "evidence written" in log and "the unchanged tree selects 0 of 1" in log, log


def test_the_repository_inventory_passes_the_plugin_and_configuration_checks(tmp_path):
    """The real conftest's plugins and markers, collected by the runner's own
    whole-file inventory command, pass plugin_problems and config_problems:
    a plugin or marker added to the test setup fails here, offscreen, and not
    first in a full native run."""
    import subprocess
    import uuid
    token = uuid.uuid4().hex
    line = run_natives.command(run_natives.CHILD_NODE.split("::")[0], None, [], collect=True)
    done = subprocess.run(line, cwd=ROOT, env=run_natives.environment(None, tmp_path, token), capture_output=True,
                          text=True, encoding="utf-8", errors="replace", timeout=300)
    records = run_natives.read_records(tmp_path)
    assert done.returncode == 0 and len(records) == 1, done.stdout[-2000:]
    assert run_natives.plugin_problems(records[0]) == []
    assert run_natives.config_problems(records[0], "file", True) == []


# Hung tests: the hang guard's kill, the resume and --stop-on-failure -------------------

# Short enough that a hang costs the suite seconds, long enough for a passing demo test.
DEMO_HANG_LIMIT_SECONDS = 2
# Registers the repository's hang guard the way tests/conftest.py does.
GUARD_CONFTEST = '''import hang_guard


def pytest_configure(config):
    config.pluginmanager.register(hang_guard, "hang_guard")
'''
HANGS = '''import time

import pytest


def test_before():
    pass


def test_hangs():
    time.sleep(60)


def test_after():
    pass


@pytest.mark.native_timing
def test_timing():
    pass
'''
HANGS_AGAIN = '''import time


def test_hangs_first():
    time.sleep(60)


def test_hangs_second():
    time.sleep(60)


def test_hangs_third():
    time.sleep(60)


def test_after():
    pass
'''


def _guard(project: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The project runs the repository's own tests/hang_guard.py, registered as
    tests/conftest.py registers it, under a limit of DEMO_HANG_LIMIT_SECONDS;
    its snapshot is rewritten for the guard's marker. No native dump tool is
    found unless a test fakes one (CI has neither py-spy nor procdump)."""
    shutil.copy(ROOT / "tests" / "hang_guard.py", project / "tests" / "hang_guard.py")
    (project / "tests" / "conftest.py").write_text(GUARD_CONFTEST, encoding="utf-8")
    _rebaseline(project, "")
    monkeypatch.setattr(run_natives, "NATIVE_HANG_LIMIT_SECONDS", DEMO_HANG_LIMIT_SECONDS)
    monkeypatch.setattr(run_natives, "find_native_dumper", lambda: None)


def _fake_dumper(monkeypatch: pytest.MonkeyPatch, code: str) -> None:
    """A native dumper that runs ``code`` with the hung pid as its argument and
    whose stdout is the dump, found in place of py-spy."""
    fake = run_natives.NativeDumper("fake-dumper", ("-c", code, "{pid}"), True, ".native.txt")
    monkeypatch.setattr(run_natives, "find_native_dumper", lambda: (sys.executable, fake))


def test_every_process_runs_under_the_native_hang_limit(monkeypatch, tmp_path):
    env = _started_environment(monkeypatch, tmp_path, "behaviour")
    assert env["TEDEDIT_TEST_TIMEOUT"] == str(run_natives.NATIVE_HANG_LIMIT_SECONDS)
    # the guard's own kill waits past the runner's native dump
    assert float(env["TEDEDIT_TEST_KILL_GRACE_SECONDS"]) > run_natives.NATIVE_DUMP_TIMEOUT_SECONDS
    assert run_natives.NATIVE_HANG_LIMIT_SECONDS <= 180
    # faulthandler_timeout would turn the hang guard off (tests/hang_guard.py)
    assert not any("faulthandler_timeout" in part for part in run_natives.command("x", "behaviour", []))


def test_a_run_under_the_hang_guard_stays_green(project, monkeypatch):
    _guard(project, monkeypatch)
    status, log = _run(project, _demo(project))
    assert status == 0, log
    assert "HANG" not in log


def test_a_hung_test_costs_only_itself(project, monkeypatch):
    _guard(project, monkeypatch)
    status, log = _run(project, _demo(project, text=HANGS))
    assert status == 1, log
    hang = re.search(r"^   HANG tests/test_native_demo.py::test_hangs after 2 s, stacks: (.+?), native: (.+)$",
                     log, re.M)
    assert hang, log
    assert "Timeout (" in Path(hang.group(1)).read_text(encoding="utf-8", errors="replace")
    assert hang.group(2).startswith("none (no native dump tool found: py-spy, procdump not on PATH)"), log
    assert "resume 1 of" in log, log
    assert "behaviour: inventory 3: 2 passed, 0 allowed skips, 1 hung" in log, log
    assert "NOT GREEN: tests/test_native_demo.py::test_hangs hung: killed by the hang guard after 2 s" in log, log
    assert "timing: inventory 1: 1 passed, 0 allowed skips" in log, log
    assert "test_hangs passed" not in log


def test_resumes_stop_at_the_cap(project, monkeypatch):
    _guard(project, monkeypatch)
    monkeypatch.setattr(run_natives, "MAX_RESUMES_PER_FILE", 1)
    status, log = _run(project, _demo(project, text=HANGS_AGAIN), "--tier", "behaviour")
    assert status == 1, log
    assert log.count("   HANG tests/test_native_demo.py::test_hangs_") == 2, log
    assert "resume 2 of" not in log, log
    assert "inventory 4: 0 passed, 0 allowed skips, 2 hung, 2 not run" in log, log
    assert "2 nodes not run after 1 resumes (MAX_RESUMES_PER_FILE)" in log, log


def test_stop_on_failure_stops_after_the_first_not_green_process(project):
    failing = _demo(project, "test_native_a.py", behaviour="assert False")
    passing = _demo(project, "test_native_b.py")
    status, log = _run(project, failing, passing, "--stop-on-failure")
    assert status == 1, log
    assert "== tests/test_native_b.py [behaviour]" not in log and "[timing]" not in log, log
    assert "stopped (--stop-on-failure)" in log, log
    status, log = _run(project, failing, passing)
    assert "== tests/test_native_b.py [behaviour]" in log and "== tests/test_native_b.py [timing]" in log, log


def test_a_hung_process_is_dumped_natively_before_it_is_killed(project, monkeypatch):
    _guard(project, monkeypatch)
    _fake_dumper(monkeypatch, "import sys; print('native frames of pid', sys.argv[1])")
    status, log = _run(project, _demo(project, text=HANGS), "--tier", "behaviour")
    assert status == 1, log
    hang = re.search(r"^   HANG tests/test_native_demo.py::test_hangs after 2 s, stacks: (.+?), native: (.+)$",
                     log, re.M)
    assert hang, log
    pid = hang.group(1).rsplit("-", 1)[1].removesuffix(".log")
    assert Path(hang.group(2)).read_text(encoding="utf-8").strip() == f"native frames of pid {pid}", log
    assert "inventory 3: 2 passed, 0 allowed skips, 1 hung" in log, log


def test_a_stuck_native_dumper_is_cut_off(project, monkeypatch):
    _guard(project, monkeypatch)
    monkeypatch.setattr(run_natives, "NATIVE_DUMP_TIMEOUT_SECONDS", 1)
    _fake_dumper(monkeypatch, "import time; time.sleep(60)")
    status, log = _run(project, _demo(project, text=HANGS), "--tier", "behaviour")
    assert status == 1, log
    assert "native: none (fake-dumper timed out after 1 s and was killed)" in log, log
    assert "inventory 3: 2 passed, 0 allowed skips, 1 hung" in log, log


def test_a_hang_file_deleted_while_it_is_read_is_no_hang(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The guard deletes its file when its process ends normally, which can
    fall between the runner listing the folder and reading the file."""
    results = tmp_path / "results"
    vanishing = run_natives.hang_folder(results) / "session-123.log"
    vanishing.parent.mkdir()
    vanishing.write_text(run_natives.HANG_FILE_HEADER, encoding="utf-8")
    read_text = Path.read_text

    def read_after_the_guard_deleted_it(path: Path, *args: object, **kwargs: object) -> str:
        path.unlink()
        return read_text(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", read_after_the_guard_deleted_it)
    assert run_natives.find_hangs(results) == []
