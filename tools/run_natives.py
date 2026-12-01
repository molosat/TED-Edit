"""Run TED-Edit's native test files: the behaviour tier, then the timing tier.

    py -3.12 tools/run_natives.py --log natives.log
    py -3.12 tools/run_natives.py tests/test_native_phase7.py --tier timing
    py -3.12 tools/run_natives.py --partial tests/test_native_tools.py -- -k gestures
    py -3.12 tools/run_natives.py --select --changed-from origin/master --log natives.log
    py -3.12 tools/run_natives.py --write-evidence --log natives.log
    py -3.12 tools/run_natives.py --stop-on-failure --log natives.log

Only a run of every native file in both tiers can be GREEN; fewer files or
one tier is PARTIAL, and so is anything ``--partial``. Runner options and
native files may come in any order; everything after a lone ``--`` goes to
every pytest process.

``--select`` runs the native files tools/select_natives.py chooses for the
working tree (each one whole, judged as in a full run); the log starts with
the selection and its reasons and the totals say PARTIAL (selected k of N
native files) unless it chose every file. ``--write-evidence`` is a full run
that traces every process (tools/native_trace, each started process inside
a select_natives.Census job) and, when GREEN from a clean checkout whose snapshot
(trees, external roots, environment) did not change during the run, writes
the selector's evidence (``--evidence`` chooses the file). The selector
covers the TED-Edit checkout and the declared external roots only;
machine drift is left to the nightly full run. See tools/select_natives.py.

Every native file runs in processes of its own, one tier at a time:

1. the behaviour tier, ``-m "not native_timing"``: tests that assert only
   behaviour. ``--jobs N`` runs N files at once; keep the default 1 unless
   the machine has a screen per window (see docs/testing-natives.md: every
   window is held topmost, and Windows grants that to the foreground
   process only, so concurrent native windows fail);
2. the timing tier, ``-m native_timing``: tests that assert a timing gate,
   one file at a time, after the behaviour tier, on a quiet machine, always
   with TEDEDIT_NATIVE_COLD_CACHE=1 (whatever the caller set): every window
   starts on cold game-data caches as the gates were set and measured
   before the seed (tests/conftest.py GameDataSeed) existed. Warm caches
   move background work relative to the timed windows: the OpenGL
   minimap edit gate of test_real_map_minimap_metrics failed 5 of 6
   seeded runs (a 250 ms-debounced worker landing in an edit's GUI stall),
   0 of 4 cold ones.

How a tier is judged. Before running anything, the runner collects each
file's inventory: one --collect-only process for the whole file, and one
per tier with exactly the arguments that tier's run uses. Independent
files collect concurrently, and all inventories finish before either tier
runs. Every process (the DPI children too) loads tools/native_results.py,
which records each node's outcome; the verdict comes from those records and the processes'
real exit statuses, never from pytest's text summary. A file and tier is
green only when

- every process exited as expected: a run with status 0; a --collect-only
  with 0, or 5 when it collected nothing and its record agrees; no timeout
  or kill;
- the records are this invocation's: each carries the run token from a
  fresh run directory, from the process the runner started or (DPI
  children) its child processes; anything else in a process's folder is
  NOT GREEN;
- the options in force (from the command line, PYTEST_ADDOPTS or a
  configuration file's addopts) filter nothing in a full run: the only
  file argument is the whole file, the marker expression is the tier's,
  no -k, --deselect, --ignore or --maxfail; in a partial run the run's
  options equal its inventory's;
- the collection settings are the repository's: every command line passes
  CANONICAL_COLLECTION (python_files, python_classes, python_functions)
  with -o, and the records must show exactly those values in force;
- nothing is lost between generating a node and running it: every item
  pytest generated (recorded before any pytest_collection_modifyitems
  implementation runs) survives in the whole-file collection; each tier
  generated the same items and keeps exactly its marker's subset; every
  removal was reported through pytest_deselected. The whole-file
  inventory is that generated set;
- every plugin loaded is pytest's own, tools/native_results.py or on
  ALLOWED_PLUGINS (the plugins installed and loaded today), and every
  implementation of a hook that can shape collection, running or
  reporting (native_results.SHAPING_HOOKS) outside pytest is on
  ALLOWED_HOOKS; this covers the hook shapes the checks below cannot see,
  such as a pytest_pycollect_makeitem wrapper or pytest_generate_tests;
- the source agrees: every module-level test function the file's source
  defines (ast, by those naming rules) appears by name among the
  whole-file collection's generated items, and the whole module (any
  depth, inside any statement) has no wildcard import, no class, no test
  function other than a direct module-level statement, no test function
  name twice, no
  pytest_* name (a module's own pytest_generate_tests is called on the
  module and never appears among the plugins; pytest_plugins) and no
  pytestmark other than a module-level native mark (ALLOWED_MODULE_MARKS),
  unless SOURCE_EXEMPT names it;
- the options in force that can change what collects or runs, or an
  outcome (native_results.OUTCOME_OPTIONS: --runxfail, --import-mode,
  --noconftest, -p, --setup-only, --pyargs, ...), have pytest's defaults
  in every process, the DPI children included, but for what the runner
  passes itself (REQUIRED_OPTIONS);
- the whole effective configuration (every ini key, every config.option
  attribute, the ini file and root, sys.warnoptions, PYTHONWARNINGS, as
  native_results records it) equals CONFIG_SNAPSHOT for the process's role:
  the whole-file inventory, a tier's inventory or run, the DPI child. This
  is the backstop for settings no check names, and it includes the
  interpreter's flags and the Python and pytest versions (optimize must be 0
  in any case: PYTHONOPTIMIZE strips helper asserts); --write-config-snapshot
  rewrites the snapshot, a deliberate, reviewed change;
- every collected item's markers (item.iter_markers) are on
  ALLOWED_ITEM_MARKERS (native_windows, native_timing, parametrize) or
  ITEM_MARKER_EXEMPT names that node (the DPI child's skipif): a
  filterwarnings, usefixtures, skip or xfail mark, on a function or a
  pytest.param, is NOT GREEN;
- no node id appears twice in an inventory or a record, and no node
  reported twice;
- a DPI child record counts only when it is complete: status 0, no
  collection errors or skips, one collected node an ALLOWED_SKIPS entry
  names, run once and passed, with only allowed plugins and hooks; any
  other child record is NOT GREEN;
- every node of the inventory ran and passed, or skipped for a reason on
  ALLOWED_SKIPS under that entry's condition. Today the only entry is the
  DPI parent-process skip, allowed only when a child process of the same
  run passed that very node id.

Anything else is NOT GREEN: a node that did not run, failed, errored,
xfailed, xpassed or skipped for another reason (an unavailable OpenGL
context, a missing real map), a node run outside the inventory, a
collection error or skip (a missing kernel), or a file that collects
nothing. A tier with no nodes is green only when the file's other tier
holds all of them. The exit status is 1 when anything is not green.

Hung tests. Every process (the DPI children too) runs the per-test hang
guard (tests/hang_guard.py) with TEDEDIT_TEST_TIMEOUT set to
NATIVE_HANG_LIMIT_SECONDS: a test past it has its Python stacks dumped to a
hang file beside the process's results folder. The runner, watching that
folder, takes a native dump of the hung process (NATIVE_DUMPERS: py-spy,
else procdump, within NATIVE_DUMP_TIMEOUT_SECONDS; none found is noted,
never a failure), since a thread blocked in C++ holding the GIL shows
nothing useful in the Python stacks, and kills it; the guard's own kill
follows GUARD_KILL_GRACE_SECONDS later as the fallback. The runner logs
``HANG <node id> after <s> s, stacks: <path>, native: <path or why none>``
at once, fails that node ("hung", never a pass or an allowed skip), and resumes the
file and tier in a new process with ``--deselect`` for the hung node and for
every node the killed process finished (its journal, tools/native_results.py),
whose outcomes count as they were. A resumed tier is NOT GREEN, so a resume
is checked for its plugins, markers and interpreter only: the filter,
selection and configuration checks would refuse the deselection it needs.
After MAX_RESUMES_PER_FILE resumes the rest of the file and tier is not run.
``--stop-on-failure`` ends the run after the first NOT GREEN process (an
inventory or a run); by default every file and tier runs.

Partial runs. Extra pytest arguments (after ``--``: -k, -m, -x, ...), node
ids (tests/test_native_x.py::test_y) and a set PYTEST_ADDOPTS change what
runs, so they need ``--partial``: the inventory is then collected with the
same arguments and the totals say PARTIAL; a partial run is never a full
run's green result.

The log: a head line with the run directory, then per file and tier
"== <file> [<tier>] HH:MM:SS", any HANG and resume lines, the node
accounting, every skip with its reason, any NOT GREEN reasons and pytest's
own summary line (for reading only), then per-tier accounting and the
totals. Each process's full output is written beside the log as
<log stem>_<tier>_<file>.log (a resume appends to its file's), with
pytest's durations of a second or more; its result records, hang files and
journal stay in the run directory (a new tempfile.mkdtemp folder beside the
log, never reused).

The environment is the caller's, with QT_QPA_PLATFORM and
TEDEDIT_NATIVE_RENDERER removed (native windows on both renderers),
PYTHONPATH starting with "." and tools/, TEDEDIT_TEST_TIMEOUT,
TEDEDIT_TEST_KILL_GRACE_SECONDS, TEDEDIT_TEST_HANG_DIR and
TEDEDIT_NATIVE_JOURNAL_DIR the runner's own, and
TEDEDIT_THUMBNAIL_BACKEND=fake unless set. TEDEDIT_REAL_MAP is the caller's to set, and so is TEDEDIT_FORMAT_DIR,
which only overrides the in-repo kernel (kernel/).
"""

import argparse
import ctypes
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import uuid
from collections import Counter
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import IO, Any, TypedDict

TOOLS = Path(__file__).resolve().parent
ROOT = TOOLS.parent
sys.path.insert(0, str(TOOLS))
import select_natives  # noqa: E402  (tools/select_natives.py: --select and --write-evidence)
from native_gate_junit import NativeJUnit  # noqa: E402

TIERS = {"behaviour": "not native_timing", "timing": "native_timing"}
INVENTORY_TIERS: tuple[str | None, ...] = (None, *TIERS)
# Concurrent per-file inventories: collection is CPU-light, and two keep the test machine quiet enough for the next timing tier.
INVENTORY_WORKERS = 2
COLLECTION_TIMEOUT_SECONDS = 600
COLLECTION_DUPLICATE_EXAMPLES = 3
INVENTORY_SOURCE_EXAMPLES = 5
# The pytest options of every run process and of the --collect-only that takes its inventory.
# The mcp dependency brings anyio, whose plugin can shape collection and calls. No
# faulthandler_timeout: it would turn the per-test hang guard off (tests/hang_guard.py).
RUNNER_OPTIONS = ("-q", "-s", "-rs", "-p", "no:cacheprovider", "-p", "no:anyio",
                  "--durations=0", "--durations-min=1.0")
# Each native test's hang limit (tests/hang_guard.py, through TEDEDIT_TEST_TIMEOUT): about
# three times the slowest test on record (test_native_object_edit_cost_on_real_map, 57 s),
# so a loaded machine still passes and a hang costs three minutes, not the old 15. A test
# that needs longer takes @pytest.mark.hang_timeout with a named constant.
NATIVE_HANG_LIMIT_SECONDS = 180
# How often one file and tier is restarted after a hang (without the nodes that already
# ran and the hung one) before the rest of its nodes are reported not run.
MAX_RESUMES_PER_FILE = 3
# The first line of a hang file the guard's kill leaves behind (tests/hang_guard.py
# writes it before each test), followed by the node id; "Timeout (" starts the stacks.
HANG_FILE_HEADER = "hang guard: killed after "
HANG_STACKS_START = "Timeout ("
# How often the runner looks for a hang file with stacks while a process runs.
HANG_POLL_SECONDS = 0.5
# The longest a native dump of a hung process may take before the dumper is killed, so a
# stuck dumper cannot bring back a long hang. A full procdump of a 5 GB editor fits.
NATIVE_DUMP_TIMEOUT_SECONDS = 60
# The guard's own kill waits this long after its stack dump (TEDEDIT_TEST_KILL_GRACE_SECONDS):
# past the runner's native dump plus polling, so the runner dumps and kills first. The
# guard's kill stays the fallback, e.g. a second file running beside the one waited on.
# The margin covers the poll interval, starting the dumper and the runner's own kill.
GUARD_KILL_MARGIN_SECONDS = 30
GUARD_KILL_GRACE_SECONDS = NATIVE_DUMP_TIMEOUT_SECONDS + GUARD_KILL_MARGIN_SECONDS
# The repository's collection settings (pyproject.toml sets none of these, so pytest's
# defaults), passed explicitly on every command line: an ini file or addopts that set
# them otherwise cannot narrow a run, and the records must show exactly these values.
CANONICAL_COLLECTION = {"python_files": ["test_*.py", "*_test.py"], "python_classes": ["Test"],
                        "python_functions": ["test"]}
# Test functions the source check may find missing from a whole-file inventory, and
# definitions it cannot vouch for (any class, a test function not at module level or
# defined twice): (node id prefix "tests/<file>.py::<name>", reason).
SOURCE_EXEMPT = (
    ("tests/test_native_editing.py::overlay_round_trip::POINT",
     "a ctypes structure local to a helper function; pytest collects nothing inside a function body"),
    ("tests/test_native_phase8.py::_send_inputs",
     "SendInput's ctypes structures, local to a helper function; pytest collects nothing inside a function body"),
)
# Plugins a full run may load besides pytest's own and tools/native_results.py, by the
# id native_results records ("<distribution>:<module>" or a path under the root): the
# ones installed and loaded today. Any other plugin is NOT GREEN.
ALLOWED_PLUGINS = {
    "tests/conftest.py": "the repository's conftest (seed, markers, offscreen gating)",
    "tests/hang_guard.py": "the per-test hang guard, registered by the conftest; adds the hang_timeout marker",
    "tests/worker_deaths.py": "xdist worker death evidence, registered by the conftest; implements no shaping hook "
                              "and is inert outside xdist workers and their controller (every runner process)",
    "pytest-xdist:xdist.plugin": "installed for the offscreen suite's -n; implements no shaping hook",
    "pytest-xdist:xdist.looponfail": "loaded with pytest-xdist; implements no shaping hook",
    "platformdirs:platformdirs.pytest_plugin": "registered by platformdirs 4.14.8+ (a dependency, not ours); adds the "
                                               "platformdirs_isolated fixture only and implements no hook",
}
# (plugin id, hook): why an allowed plugin may implement one of native_results'
# SHAPING_HOOKS (hooks that can change what is collected, run or reported). Any
# other implementation is NOT GREEN.
ALLOWED_HOOKS = {
    ("tests/conftest.py", "pytest_collection_modifyitems"):
        "under an offscreen platform, marks native_windows tests skipped; removes nothing, and a skip is NOT GREEN",
    ("tests/hang_guard.py", "pytest_runtest_protocol"):
        "a wrapper that only yields: it arms a kill after NATIVE_HANG_LIMIT_SECONDS (every runner process and "
        "the DPI child), so a hang ends as a failure the runner reports, never a pass",
}
# The values a full run's processes (parent and DPI child) must show for native_results'
# OUTCOME_OPTIONS: pytest's defaults (None when the option is not registered, as lf,
# failedfirst, newfirst, stepwise and stepwise_skip are without cacheprovider), but for
# what the runner itself passes (override_ini, plugins; markexpr is the tier's) and the
# DPI child's own command line (-p no:cacheprovider -p no:anyio, no -o).
REQUIRED_OPTIONS = {
    "runxfail": False, "setuponly": False, "setupplan": False, "noconftest": False, "confcutdir": None,
    "rootdir": None, "importmode": "prepend", "inifilename": None, "pyargs": False, "doctestmodules": False,
    "doctestglob": [], "keepduplicates": False, "continue_on_collection_errors": False,
    "collect_in_virtualenv": False, "deselect": None, "ignore": None, "ignore_glob": None, "keyword": "",
    "maxfail": None, "plugins": ["no:cacheprovider", "no:anyio"], "disable_plugin_autoload": False, "numprocesses": None,
    "dist": "no", "looponfail": False, "trace": False, "usepdb": False, "lf": None, "failedfirst": None,
    "newfirst": None, "stepwise": None, "stepwise_skip": None,
}
NO_TESTS = 5                       # pytest's exit status when it collected nothing
# The DPI child test and the pytest arguments tests/test_native_editing.py starts it with
# (besides its node and --basetemp); the configuration snapshot's child role is
# collected with these.
CHILD_NODE = "tests/test_native_editing.py::test_overlay_groups_child"
# The mcp dependency brings anyio, whose plugin can shape collection and calls.
CHILD_ARGS = ("-q", "-rs", "-p", "no:cacheprovider", "-p", "no:anyio")
# The marker names a collected native item may carry (item.iter_markers), with why each
# cannot change which tests run or their outcome. Any other marker (filterwarnings,
# usefixtures, skip, skipif, xfail, ...) is NOT GREEN unless ITEM_MARKER_EXEMPT names
# its node; audited on the real suite, which uses these and one skipif.
ALLOWED_ITEM_MARKERS = {
    "native_windows": "the module gate every native file sets: the offscreen suite skips these",
    "native_timing": "chooses the timing tier; the tier partition is checked",
    "parametrize": "creates the cases the generated-items and source checks account for",
    "hang_timeout": "moves only that test's hang-guard kill; a killed test is reported hung, never passed",
}
# (node id prefix, marker, reason): markers allowed on particular nodes.
ITEM_MARKER_EXEMPT = (
    (CHILD_NODE + "[", "skipif", "the DPI child gate: skips in the parent process, allowed only when a child "
                                 "process of the same run passed that node (ALLOWED_SKIPS), and runs in the child"),
)
# The expected effective configuration of every process of a full run, per role (the
# whole-file inventory, each tier's inventory, the DPI child), as native_results
# records it. Written by `run_natives.py --write-config-snapshot`; updating it is a
# deliberate edit, reviewed like code (docs/testing-natives.md).
CONFIG_SNAPSHOT = TOOLS / "native_config_expected.json"
# (node id prefix, exact skip reason, condition): the skips a green tier may hold.
ALLOWED_SKIPS = ((CHILD_NODE + "[", "fresh native DPI subprocess only",
                  "child passed"),)


def native_files():
    return sorted(f"tests/{path.name}" for path in (ROOT / "tests").glob("test_native_*.py"))


def nudge_mouse():
    """A one-pixel move and back: the display stays awake (a sleeping display
    makes Direct3D9 report S_PRESENT_OCCLUDED)."""
    if sys.platform == "win32":
        user32 = ctypes.windll.user32
        user32.mouse_event(1, 1, 0, 0, 0)
        user32.mouse_event(1, -1, 0, 0, 0)


def environment(tier, results, token, trace=None, label=None):
    """A process's environment; ``trace``: the folder the evidence tracer
    (tools/native_trace) writes to, ``label`` the native file it traces."""
    env = dict(os.environ)
    for name in ("QT_QPA_PLATFORM", "TEDEDIT_NATIVE_RENDERER", "TEDEDIT_NATIVE_CHILD", "TEDEDIT_NATIVE_COVER_DIR",
                 "TEDEDIT_NATIVE_TRACE_DIR", "TEDEDIT_NATIVE_TRACE_LABEL"):
        env.pop(name, None)
    tracer = str(select_natives.TRACE_DIR) if trace else None
    env["PYTHONPATH"] = os.pathsep.join(part for part in (".", str(TOOLS), tracer, env.get("PYTHONPATH")) if part)
    if trace:
        env["TEDEDIT_NATIVE_TRACE_DIR"] = str(Path(trace).resolve())
        env["TEDEDIT_NATIVE_TRACE_LABEL"] = label
    env["PYTEST_PLUGINS"] = "native_results"
    env["TEDEDIT_NATIVE_RESULTS_DIR"] = str(Path(results).resolve())
    env["TEDEDIT_NATIVE_RUN_TOKEN"] = token
    env["TEDEDIT_NATIVE_JOURNAL_DIR"] = str(journal_folder(Path(results)).resolve())
    env["TEDEDIT_TEST_HANG_DIR"] = str(hang_folder(Path(results)).resolve())
    env["TEDEDIT_TEST_TIMEOUT"] = str(NATIVE_HANG_LIMIT_SECONDS)    # the runner's limit, never inherited
    env["TEDEDIT_TEST_KILL_GRACE_SECONDS"] = str(GUARD_KILL_GRACE_SECONDS)
    if tier == "timing":
        env["TEDEDIT_NATIVE_COLD_CACHE"] = "1"   # the gates' own conditions (module docstring), never inherited
    env.setdefault("TEDEDIT_THUMBNAIL_BACKEND", "fake")
    env.setdefault("PYTHONIOENCODING", "utf-8")
    return env


def command(path, tier, extra, collect=False):
    """A tier's run command, or (``collect``) its inventory's: the same
    arguments plus --collect-only. ``tier`` None: the whole file."""
    marker = ["-m", TIERS[tier]] if tier else []
    canonical = [part for name, values in CANONICAL_COLLECTION.items() for part in ("-o", f"{name}={' '.join(values)}")]
    return [sys.executable, "-m", "pytest", *RUNNER_OPTIONS, *canonical, *(["--collect-only"] if collect else []),
            *marker, *extra, path]


def _pattern_match(name, patterns):
    """pytest's python_functions/python_classes rule: a prefix, or a glob when
    the pattern has a wildcard."""
    from fnmatch import fnmatch
    return any(fnmatch(name, pattern) if any(c in pattern for c in "*?[") else name.startswith(pattern)
               for pattern in patterns)


def source_tests(source):
    """The test names a module's source defines by the canonical naming rules:
    module-level functions, and methods of test classes without __init__, as
    "name" and "Class::name"."""
    import ast
    names = []
    functions, classes = CANONICAL_COLLECTION["python_functions"], CANONICAL_COLLECTION["python_classes"]
    for node in ast.parse(source).body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and _pattern_match(node.name, functions):
            names.append(node.name)
        elif isinstance(node, ast.ClassDef) and _pattern_match(node.name, classes):
            members = [item for item in node.body if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef))]
            if any(item.name == "__init__" for item in members):
                continue
            names += [f"{node.name}::{item.name}" for item in members if _pattern_match(item.name, functions)]
    return names


def unreadable_definitions(source):
    """Definitions the source check cannot vouch for, walking the whole module
    at any depth and inside any statement (if, try, with, for, a function, a
    class): every class ("Name (class)"; nested, inherited or conditional
    test classes all collect tests the name check cannot list), every test
    function that is not a direct module-level statement ("Name (test function
    not at module level)"; a class's own methods are covered by its entry),
    any test function name defined twice at module level (the later
    definition hides the earlier), and what pytest_names finds. Names are
    qualified by their enclosing classes and functions, "Outer::Inner"."""
    import ast
    tree, found = ast.parse(source), []
    functions = CANONICAL_COLLECTION["python_functions"]
    top = {id(node) for node in tree.body}

    def visit(node, prefix):
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                name = f"{prefix}{child.name}"
                if isinstance(child, ast.ClassDef):
                    found.append(f"{name} (class)")
                elif (_pattern_match(child.name, functions) and id(child) not in top
                      and not isinstance(node, ast.ClassDef)):           # a method: its class is reported
                    found.append(f"{name} (test function not at module level)")
                visit(child, f"{name}::")
            else:
                visit(child, prefix)

    visit(tree, "")
    found += pytest_names(tree)
    names = [node.name for node in tree.body
             if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and _pattern_match(node.name, functions)]
    found += [f"{name} (test function defined twice)" for name in sorted(set(names)) if names.count(name) > 1]
    return found


# The module marks a native test file may set with pytestmark: they pick a tier or the
# native platform gate and cannot change which parameters, outcomes or tests exist.
ALLOWED_MODULE_MARKS = ("native_windows", "native_timing")


def _native_mark(node):
    """Whether ``node`` is pytest.mark.<an ALLOWED_MODULE_MARKS name>, or a list
    or tuple of them."""
    import ast
    if isinstance(node, (ast.List, ast.Tuple)):
        return bool(node.elts) and all(_native_mark(item) for item in node.elts)
    return (isinstance(node, ast.Attribute) and node.attr in ALLOWED_MODULE_MARKS
            and isinstance(node.value, ast.Attribute) and node.value.attr == "mark"
            and isinstance(node.value.value, ast.Name) and node.value.value.id == "pytest")


def pytest_names(tree):
    """What a test module binds or names for pytest itself, anywhere in it: a
    module's own hooks (pytest_generate_tests is called on the module directly
    and never appears among the plugins), pytest_plugins and other pytest_*
    names, by definition, assignment, walrus, import or a string constant (a
    globals()[...] or setattr), any wildcard import (it binds names this
    source cannot list, a pytest_generate_tests among them), and any
    pytestmark other than a direct module-level ``pytestmark =
    pytest.mark.native_windows`` (or another ALLOWED_MODULE_MARKS mark, or a
    list of them)."""
    import ast
    found, allowed = [], set()
    for node in tree.body:
        if (isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)
                and node.targets[0].id == "pytestmark" and _native_mark(node.value)):
            allowed.add(id(node.targets[0]))
    for node in ast.walk(tree):
        names = []
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names = [node.name]
        elif isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
            names = [node.id]
        elif isinstance(node, ast.ImportFrom) and any(alias.name == "*" for alias in node.names):
            # binds names nobody can list from this source, a pytest_generate_tests among them
            found.append(f"{'.' * node.level}{node.module + '.' if node.module else ''}* (wildcard import)")
        elif isinstance(node, ast.alias):
            names = [node.asname or node.name.split(".")[0]]
        elif isinstance(node, (ast.Global, ast.Nonlocal)):
            names = list(node.names)
        elif isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value.startswith("pytest_"):
            found.append(f"{node.value.split()[0][:60]} (string naming a pytest hook or setting)")
        for name in names:
            if name.startswith("pytest_"):
                found.append(f"{name} (pytest hook or setting in a test module)")
            elif name == "pytestmark" and id(node) not in allowed:
                found.append("pytestmark (other than a module-level native mark)")
    return found


def exempt(name):
    """Whether SOURCE_EXEMPT names ``name`` ("tests/<file>.py::<qualified name>")
    or a definition enclosing it."""
    return any(name == entry or name.startswith(entry + "::") for entry, _ in SOURCE_EXEMPT)


def missing_from_source(path, inventory):
    """Test functions ``path``'s source defines that the whole-file
    ``inventory`` lacks (by name, before parametrisation), less SOURCE_EXEMPT."""
    collected = {node.split("::", 1)[1].split("[", 1)[0] for node in inventory if "::" in node}
    source = (ROOT / path).read_text(encoding="utf-8-sig")
    return [name for name in source_tests(source) if name not in collected
            and not exempt(f"{path}::{name}")]


def unread_definitions(path):
    """unreadable_definitions in ``path``'s source, less SOURCE_EXEMPT."""
    source = (ROOT / path).read_text(encoding="utf-8-sig")
    return [entry for entry in unreadable_definitions(source)
            if not exempt(f"{path}::{entry.split(' ', 1)[0]}")]


def git_head(path):
    try:
        return subprocess.run(["git", "-C", str(path), "rev-parse", "--short", "HEAD"], capture_output=True,
                              text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def last_line(text):
    lines = [line for line in text.splitlines() if line.strip()]
    return lines[-1].strip("= ") if lines else "(no output)"


def read_records(folder):
    records = []
    for path in sorted(Path(folder).iterdir()) if Path(folder).is_dir() else ():
        try:
            records.append(json.loads(path.read_text(encoding="utf-8")))
        except (OSError, ValueError):
            records.append({"unreadable": path.name})
    return records


def hang_folder(results: Path) -> Path:
    """Where the hang guard of the process writing to ``results`` (and of its
    DPI children) leaves hang files: beside that folder, which holds records only."""
    return results.with_name(results.name + ".hangs")


def journal_folder(results: Path) -> Path:
    """Where the process writing to ``results`` journals each finished node
    (tools/native_results.py), beside that folder."""
    return results.with_name(results.name + ".journal")


@dataclass(frozen=True)
class Hang:
    """One test the hang guard killed: its process died with it."""
    node: str
    limit_seconds: str                  # as the guard wrote it in the header
    pid: int
    stacks: Path


class JournalEntry(TypedDict):
    node: str
    outcome: str
    reason: str


# A skip as judge() reports it: (node id, reason, the ALLOWED_SKIPS condition it met, or None).
Skip = tuple[str, str, str | None]
# A process's record as tools/native_results.py writes it (parsed JSON).
Record = dict[str, Any]
# A census consumed by select_natives.assemble: (native file, trace folder, job result).
TraceCensus = tuple[str, Path, dict[str, Any] | None]
# accept()'s problem when the started process wrote no record: expected after a hang-guard kill.
NO_PARENT_RECORD = "no record from the started process"
# How many node ids a problem line shows as examples.
EXAMPLE_NODES_SHOWN = 2


def find_hangs(results: Path) -> list[Hang]:
    """Every kill the hang guard recorded for the process writing to ``results``
    and its DPI children. The guard deletes its file when a process ends
    normally; a file without stacks belongs to a process killed some other way
    (the runner's --timeout), which is reported as that, not as a hang."""
    hangs: list[Hang] = []
    for path in sorted(hang_folder(results).glob("*.log")):
        try:
            text: str = path.read_text(encoding="utf-8", errors="replace")
        except FileNotFoundError:
            continue    # its process ended normally after the listing: the guard deleted it
        if not text.startswith(HANG_FILE_HEADER) or HANG_STACKS_START not in text:
            continue
        limit_seconds, node = text.splitlines()[0].removeprefix(HANG_FILE_HEADER).split(" s: ", 1)
        pid = int(path.stem.rsplit("-", 1)[1])          # the guard names it <session>-<pid>.log
        hangs.append(Hang(node, limit_seconds, pid, path))
    return hangs


@dataclass(frozen=True)
class NativeDumper:
    """A tool that dumps a live process's native stacks: Python's own dump
    cannot show a thread blocked inside C++ while it holds the GIL (the
    2026-11-25 hang sat in a QDoubleSpinBox constructor)."""
    executable: str                     # looked up on PATH
    arguments: tuple[str, ...]          # "{pid}" and "{file}" are filled in
    prints_dump: bool                   # True: the dump is its stdout; False: it writes {file} itself
    suffix: str                         # the dump file's, beside the hang file


# In order of preference: py-spy's text is readable at once; procdump's full minidump
# needs a debugger. procdump asks for its EULA once per machine; the dump times out
# until someone has accepted it by hand.
NATIVE_DUMPERS = (
    NativeDumper("py-spy", ("dump", "--native", "--pid", "{pid}"), True, ".native.txt"),
    NativeDumper("procdump", ("-ma", "{pid}", "{file}"), False, ".dmp"),
)


def find_native_dumper() -> tuple[str, NativeDumper] | None:
    """(its path, the dumper) for the first NATIVE_DUMPERS tool on PATH, or None."""
    for dumper in NATIVE_DUMPERS:
        found: str | None = shutil.which(dumper.executable)
        if found:
            return found, dumper
    return None


def capture_native_dump(hang: Hang) -> str:
    """Dump ``hang``'s still-running process with the first native dumper on
    PATH, within NATIVE_DUMP_TIMEOUT_SECONDS; what the HANG line says about it.
    Never raises over the dump: the hang is reported either way."""
    found = find_native_dumper()
    if found is None:
        return f"none (no native dump tool found: {', '.join(d.executable for d in NATIVE_DUMPERS)} not on PATH)"
    executable, dumper = found
    target = hang.stacks.with_suffix(dumper.suffix)
    line = [executable, *(part.format(pid=hang.pid, file=target) for part in dumper.arguments)]
    try:
        dumper_run = subprocess.run(line, capture_output=True, text=True, encoding="utf-8", errors="replace",
                                    timeout=NATIVE_DUMP_TIMEOUT_SECONDS)
    except subprocess.TimeoutExpired:
        return f"none ({dumper.executable} timed out after {NATIVE_DUMP_TIMEOUT_SECONDS} s and was killed)"
    except OSError as error:
        return f"none ({dumper.executable} could not start: {error})"
    if dumper.prints_dump:
        target.write_text(dumper_run.stdout + dumper_run.stderr, encoding="utf-8")
    if dumper_run.returncode != 0 or not target.exists():
        return f"{target if target.exists() else 'none'} ({dumper.executable} exit status {dumper_run.returncode})"
    return str(target)


def end_hung_process(process: subprocess.Popen, pid: int) -> None:
    """Kill the hung process ``pid``: the started ``process`` or one of its DPI
    children. The guard's fallback kill may have got there first."""
    if pid == process.pid:
        process.kill()
        return
    try:
        os.kill(pid, signal.SIGTERM)
    except OSError:
        pass                                            # already gone: the guard's own kill ended it


def read_journal(results: Path, pid: int) -> dict[str, JournalEntry]:
    """{node id: entry} for every node process ``pid`` finished, from its journal."""
    path = journal_folder(results) / f"{pid}.jsonl"
    if not path.exists():
        return {}                                       # it hung in its first node
    entries: dict[str, JournalEntry] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        entry: JournalEntry = json.loads(line)
        entries[entry["node"]] = entry
    return entries


def add_counts(totals: dict[str, int], counts: dict[str, int]) -> None:
    """Add ``counts`` (an accounting) into ``totals`` in place."""
    for key, value in counts.items():
        totals[key] = totals.get(key, 0) + value


def accept(records, token, pid):
    """(parent record, child records, problems): the record of process
    ``pid`` and those of its DPI children, all with ``token``; any other
    record in the folder is a problem."""
    parent, children, problems = None, [], []
    for record in records:
        if "unreadable" in record:
            problems.append(f"an unreadable record {record['unreadable']}")
        elif record.get("token") != token:
            problems.append(f"a record from another run (pid {record.get('pid')})")
        elif record.get("pid") == pid and not record.get("child"):
            if parent is not None:
                problems.append(f"two records from pid {pid}")
            parent = record
        elif record.get("ppid") == pid and record.get("child"):
            children.append(record)
        else:
            problems.append(f"a record from pid {record.get('pid')}, neither the started process {pid} "
                            f"nor its child")
    if parent is None:
        problems.append(f"{NO_PARENT_RECORD} {pid} (the result plugin did not run)")
    return parent, children, problems


def duplicates(nodes):
    return sorted(node for node, count in Counter(nodes).items() if count > 1)


def filters(record, path, tier):
    """Why the options in force in ``record`` (a full run's process) filter
    what the whole file's tier collects, or []."""
    effective, problems = record.get("effective", {}), []
    if [arg.replace("\\", "/") for arg in effective.get("args", [])] != [path]:
        problems.append(f"file arguments {effective.get('args')} are not the whole file {path}")
    if effective.get("markexpr", "") != TIERS.get(tier, ""):
        problems.append(f"marker expression {effective.get('markexpr')!r} is not the tier's {TIERS.get(tier, '')!r}")
    for name in ("keyword", "deselect", "ignore", "ignore_glob", "maxfail"):
        if effective.get(name):
            problems.append(f"{name} {effective.get(name)!r} in force"
                            + (f" (addopts {record.get('addopts')})" if record.get("addopts") else ""))
    problems += option_problems(record, tier)
    ini = record.get("ini")
    if not isinstance(ini, dict):
        problems.append("the record has no collection settings")
    else:
        for name, values in CANONICAL_COLLECTION.items():
            if ini.get(name) != values:
                problems.append(f"{name} {ini.get(name)!r} in force, not the canonical {values!r}")
    return problems


def selection(record, tier, whole_items=None):
    """Why ``record`` (a full run's process) lost a node between generating
    and running it, or []. Every generated item (pytest_itemcollected, before
    any pytest_collection_modifyitems implementation) must survive except
    what the tier's marker expression removes: the whole file keeps them all,
    the timing tier exactly the items marked native_timing, the behaviour
    tier exactly the rest, and every removal must have been reported through
    pytest_deselected. ``whole_items``: the whole-file collection's items,
    which every tier's process must have generated too."""
    if not all(isinstance(record.get(key), list) for key in ("items", "timing_items", "deselected")):
        return ["the record has no generated items or deselections (an older native_results)"]
    items, collected, deselected = record["items"], record.get("collected", []), record["deselected"]
    problems = []
    if whole_items is not None and Counter(items) != Counter(whole_items):
        problems.append(f"generated {len(items)} items, not the whole file's {len(whole_items)}")
    timing = Counter(record["timing_items"])
    if tier is None:
        kept = Counter(items)
    elif TIERS.get(tier) == "native_timing":
        kept = Counter(items) & timing
    else:
        kept = Counter(items) - timing
    if Counter(collected) != kept:
        lost, added = sorted((kept - Counter(collected)).elements()), sorted((Counter(collected) - kept).elements())
        problems.append(f"collected {len(collected)} nodes, not the {sum(kept.values())} the tier selects "
                        f"from the {len(items)} generated ({len(lost)} removed by something other than the "
                        f"tier's marker expression, e.g. {lost[:2]}; {len(added)} added, e.g. {added[:2]})")
    removed = Counter(items) - Counter(collected)
    if removed - Counter(deselected):
        problems.append(f"{sum((removed - Counter(deselected)).values())} generated items removed without "
                        f"being reported as deselected, e.g. {sorted((removed - Counter(deselected)).elements())[:2]}")
    if Counter(deselected) - removed:
        problems.append(f"deselections reported for items still collected or never generated: "
                        f"{sorted((Counter(deselected) - removed).elements())[:2]}")
    return problems


def plugin_problems(record):
    """Why the plugins ``record``'s process loaded could shape it, or []:
    any plugin not on ALLOWED_PLUGINS, any shaping hook not on ALLOWED_HOOKS."""
    plugins = record.get("plugins")
    if not isinstance(plugins, list):
        return ["the record has no plugin list (an older native_results)"]
    problems = []
    for plugin in plugins:
        ident = plugin.get("id")
        if ident not in ALLOWED_PLUGINS:
            problems.append(f"plugin {ident} is not on ALLOWED_PLUGINS (hooks {plugin.get('hooks')})")
            continue
        problems += [f"plugin {ident} implements {hook}, not on ALLOWED_HOOKS" for hook in plugin.get("hooks", [])
                     if (ident, hook) not in ALLOWED_HOOKS]
    return problems


def runner_overrides():
    """The -o values every runner command line passes, in order."""
    line = command("x", None, [])
    return [line[index + 1] for index, part in enumerate(line) if part == "-o"]


def option_problems(record, tier=None, child=False):
    """Why the OUTCOME_OPTIONS in force in ``record`` differ from what a full
    run allows, or []: REQUIRED_OPTIONS, the tier's marker expression, and the
    runner's own -o values (a DPI child: none)."""
    options = record.get("effective", {}).get("options")
    if not isinstance(options, dict):
        return ["the record has no outcome options (an older native_results)"]
    required = dict(REQUIRED_OPTIONS, markexpr="" if child else TIERS.get(tier, ""),
                    override_ini=None if child else runner_overrides())
    return [f"option {name} is {options.get(name)!r}, not {value!r}" for name, value in required.items()
            if options.get(name, "(missing)") != value]


def _flatten(value, prefix=""):
    if isinstance(value, dict):
        flat = {}
        for key, item in value.items():
            flat.update(_flatten(item, f"{prefix}{key}." if isinstance(item, dict) else f"{prefix}{key}"))
        return flat if flat or not prefix else {prefix.rstrip("."): {}}
    return {prefix: value}


def config_problems(record, role, collect):
    """Why ``record``'s effective configuration differs from CONFIG_SNAPSHOT's
    ``role`` ("file", a tier, "child"), or []. A run differs from its
    inventory only by --collect-only, so a run is compared with its tier's
    inventory snapshot with option.collectonly false."""
    try:
        snapshot = json.loads(CONFIG_SNAPSHOT.read_text(encoding="utf-8"))
        expected = snapshot["roles"][role]
    except (OSError, ValueError, KeyError):
        return [f"no configuration snapshot for {role} in {CONFIG_SNAPSHOT.name} "
                "(run_natives.py --write-config-snapshot)"]
    if role != "child":
        expected = dict(expected, option=dict(expected["option"], collectonly=collect))
    actual = record.get("config")
    if not isinstance(actual, dict):
        return ["the record has no configuration (an older native_results)"]
    want, have = _flatten(expected), _flatten(actual)
    keys = sorted(key for key in set(want) | set(have) if want.get(key, "(absent)") != have.get(key, "(absent)"))
    if not keys:
        return []
    shown = "; ".join(f"{key}: {str(have.get(key, '(absent)'))[:60]} (expected {str(want.get(key, '(absent)'))[:60]})"
                      for key in keys[:6])
    return [f"configuration differs from {CONFIG_SNAPSHOT.name} [{role}] at {len(keys)} keys: {shown}"
            + ("; ..." if len(keys) > 6 else "")]


def write_config_snapshot(sample=None, child_node=CHILD_NODE):
    """Collect ``sample`` (a native file; by default the child's) once per
    role with the runner's own command lines, and the child node with
    CHILD_ARGS, and write their recorded configurations to CONFIG_SNAPSHOT."""
    sample = sample or child_node.split("::")[0]
    token, roles = uuid.uuid4().hex, {}
    with tempfile.TemporaryDirectory(prefix="native-config-") as folder:
        jobs = [(tier or "file", command(sample, tier, [], collect=True), tier, {}) for tier in (None, *TIERS)]
        jobs.append(("child", [sys.executable, "-m", "pytest", *CHILD_ARGS, child_node, "--collect-only"], None,
                     {"TEDEDIT_NATIVE_CHILD": "1"}))
        for role, line, tier, extra_env in jobs:
            results = Path(folder) / role
            env = dict(environment(tier, results, token), **extra_env)
            done = subprocess.run(line, cwd=ROOT, env=env, capture_output=True, text=True, encoding="utf-8",
                                  errors="replace")
            records = read_records(results)
            if done.returncode != 0 or len(records) != 1 or "config" not in records[0]:
                raise SystemExit(f"{role}: collection failed ({done.returncode}): {last_line(done.stdout)}")
            roles[role] = records[0]["config"]
    roles["child"]["option"]["collectonly"] = False
    CONFIG_SNAPSHOT.write_text(json.dumps({"roles": roles}, indent=1, sort_keys=True) + "\n", encoding="utf-8",
                               newline="\n")
    return roles


def marker_problems(record):
    """Why the markers on ``record``'s collected items could change what runs
    or an outcome, or []: any marker not on ALLOWED_ITEM_MARKERS that
    ITEM_MARKER_EXEMPT does not name for that node."""
    markers = record.get("markers")
    if not isinstance(markers, dict):
        return ["the record has no item markers (an older native_results)"]
    refused = sorted((node, name) for node, names in markers.items() for name in names
                     if name not in ALLOWED_ITEM_MARKERS
                     and not any(node.startswith(prefix) and name == mark for prefix, mark, _ in ITEM_MARKER_EXEMPT))
    if not refused:
        return []
    return [f"{len(refused)} item markers not on ALLOWED_ITEM_MARKERS, e.g. "
            + "; ".join(f"{node} has {name}" for node, name in refused[:3])]


def python_problems(record):
    """Why ``record``'s interpreter could change an outcome, or []: optimize
    must be 0 (PYTHONOPTIMIZE or -O strips asserts outside the rewritten test
    modules). The snapshot comparison covers the other flags and versions."""
    python = record.get("config", {}).get("python")
    if not isinstance(python, dict) or not isinstance(python.get("flags"), dict):
        return ["the record has no interpreter flags (an older native_results)"]
    optimize = python["flags"].get("optimize")
    return [] if optimize == 0 else [f"the interpreter runs with optimize {optimize} (PYTHONOPTIMIZE or -O)"]


def same_options(collected, ran):
    """Problems when a run's options in force differ from its inventory's."""
    left = {key: value for key, value in collected.get("effective", {}).items() if key != "collect_only"}
    right = {key: value for key, value in ran.get("effective", {}).items() if key != "collect_only"}
    return [] if left == right else [f"options in force differ from the inventory's: {right} vs {left}"]


def child_problem(record):
    """Why a DPI child ``record`` cannot vouch for its node, or None: it must
    have completed with status 0, collected exactly one node that an
    ALLOWED_SKIPS entry names, without collection errors or skips, and run
    it once, passing."""
    collected = record.get("collected", [])
    if record.get("exitstatus") != 0:
        return f"exit status {record.get('exitstatus')}"
    if record.get("collect_errors") or record.get("collect_skips"):
        return "collection errors or skips"
    if len(collected) != 1 or not any(collected[0].startswith(prefix) for prefix, _, _ in ALLOWED_SKIPS):
        return f"collected {collected[:3]}, not one allowed child node"
    if record.get("outcomes") != {collected[0]: "passed"} or record.get("calls") != {collected[0]: 1}:
        return f"outcomes {record.get('outcomes')} with calls {record.get('calls')}, not one pass"
    plugins = (plugin_problems(record) + option_problems(record, child=True) + config_problems(record, "child", False)
               + marker_problems(record) + python_problems(record))
    if plugins:
        return plugins[0]
    return None


def allowed_skip(node, reason, child_passed):
    """The ALLOWED_SKIPS condition ``node`` skipped for ``reason`` meets, or None."""
    for prefix, allowed_reason, condition in ALLOWED_SKIPS:
        if node.startswith(prefix) and reason == allowed_reason:
            if condition == "child passed" and node in child_passed:
                return condition
    return None


def judge(inventory, parent, children):
    """(accounting, skips, problems) for one run process: ``inventory`` is
    the node ids it had to run, ``parent`` its record, ``children`` its DPI
    children's records."""
    accounting = {"inventory": len(inventory), "passed": 0, "allowed skips": 0}
    skips, problems = [], []
    for record in [parent, *children]:
        twice = duplicates(record.get("collected", [])) + sorted(
            node for node, count in record.get("calls", {}).items() if count > 1)
        if twice:
            problems.append(f"node ids collected or reported twice in pid {record.get('pid')}: {twice[:3]}")
    child_passed = set()
    for record in children:
        problem = child_problem(record)
        if problem:
            problems.append(f"DPI child record pid {record.get('pid')} not accepted: {problem}")
        else:
            child_passed.add(record["collected"][0])
    for error in parent.get("collect_errors", []):
        problems.append(f"collection error in {error['node'] or 'the session'}")
    for skip in parent.get("collect_skips", []):
        problems.append(f"collection skipped {skip['node']}: {skip['reason']}")
    collected = parent.get("collected", [])
    if Counter(collected) != Counter(inventory):
        missing, extra = set(inventory) - set(collected), set(collected) - set(inventory)
        problems.append(f"collected {len(collected)} nodes, not the inventory's {len(inventory)} "
                        f"({len(missing)} missing, {len(extra)} extra)")
    outcomes, reasons = parent.get("outcomes", {}), parent.get("reasons", {})
    for node in inventory:
        outcome = outcomes.get(node)
        if outcome == "passed":
            accounting["passed"] += 1
            continue
        if outcome == "skipped":
            condition = allowed_skip(node, reasons.get(node, ""), child_passed)
            skips.append((node, reasons.get(node, ""), condition))
            if condition:
                accounting["allowed skips"] += 1
                continue
            accounting["skipped"] = accounting.get("skipped", 0) + 1
            problems.append(f"{node} skipped: {reasons.get(node, '')}")
            continue
        key = outcome or "not run"
        accounting[key] = accounting.get(key, 0) + 1
        problems.append(f"{node} {key}" + (f": {reasons[node]}" if node in reasons else ""))
    outside = sorted(set(outcomes) - set(inventory))
    if outside:
        problems.append(f"{len(outside)} nodes ran outside the inventory, e.g. {outside[0]}")
    return accounting, skips, problems


def describe(accounting):
    rest = ", ".join(f"{value} {key}" for key, value in accounting.items()
                     if key not in ("inventory", "passed", "allowed skips") and value)
    return (f"inventory {accounting['inventory']}: {accounting['passed']} passed, "
            f"{accounting['allowed skips']} allowed skips" + (f", {rest}" if rest else ""))


@dataclass(frozen=True)
class PendingCensus:
    job: select_natives.Census
    trace_folder: Path
    native_file: str

    def finish(self) -> TraceCensus:
        try:
            result: dict[str, Any] | None = self.job.result()
        finally:
            self.job.close()
        # The evidence uses the in-memory result. Keep a copy beside the trace for diagnosis.
        report: Path = self.trace_folder.with_name(self.trace_folder.name + ".census.json")
        report.write_text(json.dumps(result) + "\n", encoding="utf-8")
        return self.native_file, self.trace_folder, result


@dataclass(frozen=True)
class Collection:
    nodes: list[str]
    record: Record | None
    problems: list[str]
    trace: TraceCensus | None
    elapsed_seconds: float | None


@dataclass(frozen=True)
class FileInventory:
    collections: dict[str | None, Collection]
    problems: list[str]


def find_source_problems(path: str, record: Record) -> list[str]:
    problems: list[str] = []
    missing: list[str] = missing_from_source(path, record["items"])
    if missing:
        problems.append(f"{len(missing)} test functions in the source are in no inventory: "
                        f"{missing[:INVENTORY_SOURCE_EXAMPLES]}")
    unread: list[str] = unread_definitions(path)
    if unread:
        problems.append(f"the source check cannot vouch for {len(unread)} definitions (classes, "
                        f"test functions not at module level, or defined twice; SOURCE_EXEMPT "
                        f"can accept them): {unread[:INVENTORY_SOURCE_EXAMPLES]}")
    return problems


class Run:
    def __init__(self, log: str | Path, timeout: int, extra: list[str], partial: bool = False, evidence: bool = False,
                 stop_on_failure: bool = False, junit: NativeJUnit | None = None) -> None:
        self.log, self.timeout, self.extra, self.partial = Path(log), timeout, extra, partial
        self.stop_on_failure = stop_on_failure
        self.junit = junit
        # --write-evidence: every process is traced and counted (select_natives.Census)
        self.evidence = evidence
        self.traced: list[TraceCensus] = []
        self.censuses: dict[int, PendingCensus] = {}
        self.seconds: dict[str, dict[str, float]] = {}
        self.failed, self.started = False, time.monotonic()
        self.not_green: list[str] = []
        self.tiers: dict[str, dict[str, int]] = {}
        self.inventories: dict[str, dict[str | None, Collection] | None] = {}
        self.generated: dict[str, list[str]] = {}
        self.log.parent.mkdir(parents=True, exist_ok=True)
        # A new folder per invocation (raises if it cannot be made): records of
        # earlier runs can never be read as this run's.
        self.run_dir = Path(tempfile.mkdtemp(prefix=f"{self.log.stem}-results-", dir=self.log.parent))
        self.token = uuid.uuid4().hex
        self.serial = 0
        self.started_ns = time.time_ns()  # first-access identities older than this predate the run

    def write(self, line):
        with self.log.open("a", encoding="utf-8", newline="\n") as handle:
            handle.write(line + "\n")
        print(line, flush=True)

    def output_path(self, tier, path):
        return self.log.with_name(f"{self.log.stem}_{tier}_{Path(path.split('::')[0]).stem}.log")

    def folder(self, kind, path):
        """A new, empty results folder for one process (raises if it exists)."""
        self.serial += 1
        folder = self.run_dir / f"{self.serial:03d}-{kind}-{Path(path.split('::')[0]).stem}"
        folder.mkdir()
        return folder

    def spawn(self, line: list[str], path: str, tier: str | None, folder: Path, *,
              stdout: int | IO[str]) -> tuple[subprocess.Popen[str], PendingCensus | None]:
        """Start one pytest process for ``path``; with --write-evidence, traced
        (into a folder beside its results folder) and inside a
        select_natives.Census job."""
        native_file: str = path.split("::")[0]
        trace: Path | None = folder.with_name(folder.name + ".trace") if self.evidence else None
        env: dict[str, str] = environment(tier, folder, self.token, trace, native_file)
        launch: partial[subprocess.Popen[str]] = partial(
            subprocess.Popen, cwd=ROOT, env=env, stdout=stdout, stderr=subprocess.STDOUT,
            text=True, encoding="utf-8", errors="replace",
        )
        if trace is None:
            return launch(line), None
        job: select_natives.Census = select_natives.Census()
        try:
            process: subprocess.Popen[str] = job.start(launch, line)
        except BaseException:
            job.close()
            raise
        return process, PendingCensus(job, trace, native_file)

    def record_finished_census(self, process: subprocess.Popen[str]) -> None:
        """Record a finished process's trace folder and process count."""
        census: PendingCensus | None = self.censuses.pop(process.pid, None)
        if census is not None:
            self.traced.append(census.finish())

    def spent(self, path, kind, seconds):
        native = self.seconds.setdefault(path.split("::")[0], {})
        native[kind] = round(native.get(kind, 0.0) + seconds, 1)

    def flag(self, label: str, problems: list[str]) -> None:
        if self.junit is not None:
            self.junit.record(label, problems)
        for problem in problems[:20]:
            self.write(f"   NOT GREEN: {problem}")
        if len(problems) > 20:
            self.write(f"   NOT GREEN: ... and {len(problems) - 20} more")
        self.not_green.append(label)
        self.failed = True

    def collect(self, path: str, tier: str | None, folder: Path, whole_items: list[str] | None) -> Collection:
        began_seconds: float = time.monotonic()
        process: subprocess.Popen[str]
        census: PendingCensus | None
        process, census = self.spawn(command(path, tier, self.extra, collect=True), path, tier, folder,
                                     stdout=subprocess.PIPE)
        try:
            output, _ = process.communicate(timeout=COLLECTION_TIMEOUT_SECONDS)
        except subprocess.TimeoutExpired:
            process.kill()
            process.communicate()
            timeout: str = f"--collect-only timed out after {COLLECTION_TIMEOUT_SECONDS} s and was killed"
            return Collection([], None, [timeout], census.finish() if census is not None else None, None)
        trace: TraceCensus | None = census.finish() if census is not None else None
        elapsed_seconds: float = time.monotonic() - began_seconds
        status: int = process.returncode
        parent: Record | None
        problems: list[str]
        parent, _, problems = accept(read_records(folder), self.token, process.pid)
        if parent is None:
            problems.append(f"--collect-only exit status {status}: {last_line(output)}")
            return Collection([], None, problems, trace, elapsed_seconds)
        nodes: list[str] = parent["collected"]
        has_invalid_exit: bool = status not in (0, NO_TESTS) or parent["exitstatus"] != status
        has_nodes_with_no_tests: bool = status == NO_TESTS and bool(nodes)
        if has_invalid_exit or has_nodes_with_no_tests:
            problems.append(f"--collect-only exit status {status} (record {parent['exitstatus']}, "
                            f"{len(nodes)} nodes)")
        problems += [f"collection error in {error['node'] or 'the session'}" for error in parent["collect_errors"]]
        problems += [f"collection skipped {skip['node']}: {skip['reason']}" for skip in parent["collect_skips"]]
        repeated_nodes: list[str] = duplicates(nodes)
        if repeated_nodes:
            problems.append(f"node ids collected twice: {repeated_nodes[:COLLECTION_DUPLICATE_EXAMPLES]}")
        if not self.partial:
            problems += filters(parent, path, tier)
            problems += selection(parent, tier, whole_items)
            problems += plugin_problems(parent)
            problems += config_problems(parent, tier or "file", collect=True)
            problems += marker_problems(parent) + python_problems(parent)
        return Collection(nodes, parent, problems, trace, elapsed_seconds)

    def collect_inventory(self, path: str, folders: dict[str | None, Path]) -> FileInventory:
        collections: dict[str | None, Collection] = {}
        problems: list[str] = []
        # Both tier collections reconcile against this worker's whole-file collection.
        whole_items: list[str] | None = None
        for tier in INVENTORY_TIERS:
            collected: Collection = self.collect(path, tier, folders[tier], whole_items)
            collections[tier] = collected
            problems += [f"[{tier or 'whole file'}] {item}" for item in collected.problems]
            if tier is None:
                whole_items = (collected.record or {}).get("items") or []
        if problems:
            return FileInventory(collections, problems)
        whole: set[str] = set(collections[None].nodes)
        behaviour: set[str] = set(collections["behaviour"].nodes)
        timing: set[str] = set(collections["timing"].nodes)
        if not whole:
            problems.append("the file collects no tests")
        elif behaviour | timing != whole or behaviour & timing:
            problems.append("the two tiers' inventories do not partition the file's")
        if not self.partial and "::" not in path:
            record: Record | None = collections[None].record
            assert record is not None
            problems += find_source_problems(path, record)
        return FileInventory(collections, problems)

    def record_inventory(self, path: str, inventory: FileInventory) -> None:
        for collected in inventory.collections.values():
            if collected.trace is not None:
                self.traced.append(collected.trace)
            if collected.elapsed_seconds is not None:
                self.spent(path, "collect", collected.elapsed_seconds)
        if inventory.problems:
            self.write(f"== {path} [inventory] {time.strftime('%H:%M:%S')}")
            self.flag(f"{Path(path.split('::')[0]).stem} [inventory]", inventory.problems)
            self.inventories[path] = None
            return
        self.inventories[path] = inventory.collections
        if not self.partial:
            record: Record | None = inventory.collections[None].record
            assert record is not None
            self.generated[path] = record.get("items") or []

    def prepare_inventories(self, files: list[str]) -> None:
        paths: list[str] = list(dict.fromkeys(path for path in files if path not in self.inventories))
        if not paths or self.is_stopping():
            return
        # In fail-fast mode, start only one worker-sized batch before checking its verdicts.
        batch_size: int = INVENTORY_WORKERS if self.stop_on_failure else len(paths)
        workers: ThreadPoolExecutor = ThreadPoolExecutor(max_workers=INVENTORY_WORKERS)
        try:
            for offset in range(0, len(paths), batch_size):
                self.prepare_inventory_batch(workers, paths[offset:offset + batch_size])
                if self.is_stopping():
                    return
        finally:
            # Join running workers before the desktop tiers. A failed stage needs no queued work.
            workers.shutdown(wait=True, cancel_futures=True)

    def prepare_inventory_batch(self, workers: ThreadPoolExecutor, paths: list[str]) -> None:
        pending: dict[str, Future[FileInventory]] = {}
        for path in paths:
            folders: dict[str | None, Path] = {
                tier: self.folder(f"collect-{tier or 'file'}", path) for tier in INVENTORY_TIERS
            }
            pending[path] = workers.submit(self.collect_inventory, path, folders)
        # Folder numbers, log lines and evidence follow the caller's file order.
        for path, future in pending.items():
            self.record_inventory(path, future.result())
            if self.is_stopping():
                # Fail-fast ends the run; later files' traces and timings are not needed.
                return

    def start(self, path: str, tier: str,
              deselected: list[str] | None = None) -> tuple[subprocess.Popen, IO[str], float, Path]:
        """Start ``path``'s ``tier`` run. ``deselected``: a resume after a hang,
        which leaves those nodes out and appends to the same output log."""
        nudge_mouse()
        is_resume = deselected is not None
        if not is_resume:
            self.write(f"== {path} [{tier}] {time.strftime('%H:%M:%S')}")
        folder = self.folder(f"{tier}-resume" if is_resume else tier, path)
        arguments = [*self.extra, *(part for node in deselected or () for part in ("--deselect", node))]
        out = self.output_path(tier, path).open("a" if is_resume else "w", encoding="utf-8", newline="\n")
        process: subprocess.Popen[str]
        census: PendingCensus | None
        process, census = self.spawn(command(path, tier, arguments), path, tier, folder, stdout=out)
        if census is not None:
            self.censuses[process.pid] = census
        return process, out, time.monotonic(), folder

    def finish(self, path: str, tier: str, inventory: list[str], collected: Record, process: subprocess.Popen,
               out: IO[str], began: float, folder: Path) -> None:
        accounting, skips, problems = self.run_to_the_end(path, tier, inventory, collected, process, out, began,
                                                          folder)
        self.account(tier, accounting)
        self.write(f"   {describe(accounting)}")
        for node, reason, condition in skips:
            self.write(f"   skipped {node}: {reason}" + (f" (allowed: {condition})" if condition else ""))
        label: str = f"{Path(path.split('::')[0]).stem} [{tier}]"
        if problems:
            self.flag(label, problems)
        elif self.junit is not None:
            self.junit.record(label, [])
        text = self.output_path(tier, path).read_text(encoding="utf-8", errors="replace")
        self.write(f"   pytest: {last_line(text)}")

    def run_to_the_end(self, path: str, tier: str, inventory: list[str], collected: Record, process: subprocess.Popen,
                       out: IO[str], began: float, folder: Path) -> tuple[dict[str, int], list[Skip], list[str]]:
        """(accounting, skips, problems) for ``path``'s ``tier`` over its whole
        ``inventory``. A test the hang guard kills is logged at once as a HANG
        line and fails; the file is then resumed without it and without every
        node that already finished, at most MAX_RESUMES_PER_FILE times."""
        accounting: dict[str, int] = {"inventory": 0, "passed": 0, "allowed skips": 0}
        skips: list[Skip] = []
        problems: list[str] = []
        nodes, resumes = list(inventory), 0
        while True:
            status, timeout_problems, reported = self.wait_for(path, tier, process, out, began, folder)
            hangs = find_hangs(folder)
            for hang in hangs:
                if hang.stacks not in reported:
                    self.report_hang(hang, "none (the process ended before the runner could dump it)")
            own_hang = next((hang for hang in hangs if hang.pid == process.pid), None)
            if own_hang is None:
                part, part_skips, part_problems = self.judge_run(path, tier, nodes, collected, process, status,
                                                                 folder, is_resume=resumes > 0)
                nodes = []
            else:
                part, part_skips, part_problems, nodes = self.judge_hung(nodes, process, folder, own_hang)
            add_counts(accounting, part)
            skips += part_skips
            problems += timeout_problems + part_problems
            if not nodes:
                return accounting, skips, problems
            if resumes == MAX_RESUMES_PER_FILE:
                add_counts(accounting, {"inventory": len(nodes), "not run": len(nodes)})
                problems.append(f"{len(nodes)} nodes not run after {resumes} resumes (MAX_RESUMES_PER_FILE), "
                                f"e.g. {nodes[:EXAMPLE_NODES_SHOWN]}")
                return accounting, skips, problems
            resumes += 1
            self.write(f"   resume {resumes} of {MAX_RESUMES_PER_FILE}: {len(nodes)} nodes left")
            process, out, began, folder = self.start(path, tier, [node for node in inventory if node not in nodes])

    def wait_for(self, path: str, tier: str, process: subprocess.Popen, out: IO[str], began: float,
                 folder: Path) -> tuple[int, list[str], set[Path]]:
        """(exit status, problems, the hang files already reported): waits for
        ``process`` up to the --timeout, killing it past that. Meanwhile every
        hang the guard records is dumped, reported and killed at once."""
        problems: list[str] = []
        reported: set[Path] = set()
        deadline_seconds: float = began + self.timeout
        while process.poll() is None:
            if time.monotonic() >= deadline_seconds:
                process.kill()
                process.wait()
                out.write(f"\nrun_natives: killed after {self.timeout} s\n")
                problems.append(f"timed out after {self.timeout} s and was killed")
                break
            self.end_new_hangs(process, folder, reported)
            # A native dump can consume the remaining time. Recompute before waiting.
            remaining_seconds: float = max(0.0, deadline_seconds - time.monotonic())
            try:
                process.wait(timeout=min(HANG_POLL_SECONDS, remaining_seconds))
            except subprocess.TimeoutExpired:
                continue  # Recheck the deadline and hang files while the child is alive.
            break
        out.close()
        self.record_finished_census(process)
        self.spent(path, tier, time.monotonic() - began)
        return process.returncode, problems, reported

    def end_new_hangs(self, process: subprocess.Popen, folder: Path, reported: set[Path]) -> None:
        """For each hang file with stacks not yet in ``reported`` (added to it):
        a native dump of the hung process (the started one or a DPI child),
        the HANG line, then the kill the guard would otherwise make."""
        for hang in find_hangs(folder):
            if hang.stacks in reported:
                continue
            reported.add(hang.stacks)
            self.report_hang(hang, capture_native_dump(hang))
            end_hung_process(process, hang.pid)

    def report_hang(self, hang: Hang, native_dump: str) -> None:
        self.write(f"   HANG {hang.node} after {hang.limit_seconds} s, stacks: {hang.stacks}, native: {native_dump}")

    def judge_run(self, path: str, tier: str, nodes: list[str], collected: Record, process: subprocess.Popen,
                  status: int, folder: Path, is_resume: bool) -> tuple[dict[str, int], list[Skip], list[str]]:
        """(accounting, skips, problems) for a process that ended on its own (or
        by the --timeout) and had ``nodes`` to run."""
        parent, children, problems = accept(read_records(folder), self.token, process.pid)
        if status != 0:
            problems.append(f"pytest exit status {status}")
        if parent is None:
            return ({"inventory": len(nodes), "passed": 0, "allowed skips": 0, "not run": len(nodes)}, [],
                    problems)
        if parent.get("exitstatus") != status:
            problems.append(f"the record's exit status {parent.get('exitstatus')} is not the process's {status}")
        if is_resume:
            # A resume deselects what already ran, by design: the filter, selection and
            # configuration checks would refuse exactly that, and the tier hung, so it
            # is NOT GREEN whatever its resumes show.
            problems += plugin_problems(parent) + marker_problems(parent) + python_problems(parent)
        elif self.partial:
            problems += same_options(collected, parent)
        else:
            problems += filters(parent, path, tier)
            problems += selection(parent, tier, self.generated.get(path, []))
            problems += plugin_problems(parent)
            problems += config_problems(parent, tier, collect=False)
            problems += marker_problems(parent) + python_problems(parent)
        accounting, skips, verdict = judge(nodes, parent, children)
        return accounting, skips, problems + verdict

    def judge_hung(self, nodes: list[str], process: subprocess.Popen, folder: Path,
                   hang: Hang) -> tuple[dict[str, int], list[Skip], list[str], list[str]]:
        """(accounting, skips, problems, nodes still to run) for a process the
        hang guard killed: the nodes its journal shows finished are judged as a
        run's would be, and the hung node fails."""
        _, children, trouble = accept(read_records(folder), self.token, process.pid)
        # A killed process never writes its own record; its DPI children may have.
        problems = [problem for problem in trouble if not problem.startswith(NO_PARENT_RECORD)]
        finished = read_journal(folder, process.pid)
        done = [node for node in nodes if node in finished]
        # Stands in for the missing record: the keys judge() reads, from the journal.
        record: Record = {"pid": process.pid, "collected": done,
                  "outcomes": {node: finished[node]["outcome"] for node in done},
                  "reasons": {node: finished[node]["reason"] for node in done if finished[node]["reason"]}}
        accounting, skips, verdict = judge(done, record, children)
        add_counts(accounting, {"inventory": 1, "hung": 1})
        problems += verdict
        problems.append(f"{hang.node} hung: killed by the hang guard after {hang.limit_seconds} s; "
                        f"stacks: {hang.stacks}")
        remaining = [node for node in nodes if node not in finished and node != hang.node]
        return accounting, skips, problems, remaining

    def account(self, tier, accounting):
        add_counts(self.tiers.setdefault(tier, {}), accounting)

    def is_stopping(self) -> bool:
        """Whether --stop-on-failure ends the run: a process was NOT GREEN."""
        return self.stop_on_failure and self.failed

    def tier(self, files: list[str], tier: str, jobs: int) -> None:
        self.prepare_inventories(files)
        running: list[tuple[str, str, list[str], Record, subprocess.Popen[str], IO[str], float, Path]] = []
        for path in files:
            if self.is_stopping():
                break
            found: dict[str | None, Collection] | None = self.inventories[path]
            if found is None:
                continue
            collected: Collection = found[tier]
            nodes: list[str] = collected.nodes
            if not nodes:
                while running:                     # keep each file's lines under its own header
                    self.finish(*running.pop(0))
                self.write(f"== {path} [{tier}] {time.strftime('%H:%M:%S')}")
                self.write(f"   inventory 0: every one of the file's {len(found[None].nodes)} tests is in the other tier")
                continue
            while len(running) >= jobs:
                self.finish(*running.pop(0))
            if self.is_stopping():
                break
            assert collected.record is not None
            running.append((path, tier, nodes, collected.record, *self.start(path, tier)))
        while running:
            self.finish(*running.pop(0))


def parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=f"{__doc__.splitlines()[0]}\n\n--select {select_natives.SCOPE}",
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("files", nargs="*", help="native files to run (default: all of them)")
    parser.add_argument("--tier", choices=("all", "behaviour", "timing"), default="all")
    parser.add_argument("--jobs", type=int, default=1, help="behaviour-tier files at once (default 1)")
    parser.add_argument("--log", default=str(Path(tempfile.gettempdir()) / "tededit-natives" / "natives.log"))
    parser.add_argument("--junitxml", type=Path, help="write native file and tier verdicts as JUnit XML")
    parser.add_argument("--timeout", type=int, default=3600, help="seconds per process")
    parser.add_argument("--stop-on-failure", action="store_true",
                        help="stop after the first NOT GREEN process (default: run everything)")
    parser.add_argument("--partial", action="store_true",
                        help="allow node ids, extra pytest arguments and PYTEST_ADDOPTS; the run is labelled PARTIAL")
    parser.add_argument("--write-config-snapshot", action="store_true",
                        help=f"record the repository's effective pytest configuration to {CONFIG_SNAPSHOT.name} "
                             "and exit (a deliberate, reviewed change)")
    parser.add_argument("--select", action="store_true",
                        help="run only the native files tools/select_natives.py selects; labelled PARTIAL "
                             "unless it selects every file")
    parser.add_argument("--changed-from", metavar="REF",
                        help="with --select: also count the changes since REF's merge base")
    parser.add_argument("--write-evidence", action="store_true",
                        help="a full run that traces every process and, when GREEN from a clean checkout, "
                             "writes the selector's evidence")
    parser.add_argument("--evidence", metavar="PATH",
                        help="the evidence file for --select and --write-evidence (default: in the git common dir)")
    parser.epilog = "Arguments after a lone -- go to every pytest process (they need --partial)."
    return parser


def parse(argv):
    """(runner options, pytest arguments): the runner's own options are
    everything before a lone ``--``; intermixed parsing lets native files and
    options come in any order. Node ids, pytest arguments and a set
    PYTEST_ADDOPTS need --partial."""
    argv = list(argv)
    extra = []
    if "--" in argv:
        cut = argv.index("--")
        argv, extra = argv[:cut], argv[cut + 1:]
    options = parser()
    args = options.parse_intermixed_args(argv)
    args.files = [path.replace("\\", "/") for path in args.files]
    if args.changed_from and not args.select:
        options.error("--changed-from needs --select")
    if args.select and (args.files or args.partial or args.write_evidence):
        options.error("--select chooses the files itself: no native files, --partial or --write-evidence")
    if args.write_evidence and (args.files or args.partial or args.tier != "all"):
        options.error("--write-evidence needs a full run: every native file, both tiers, no --partial")
    if not args.partial:
        if extra or any("::" in path for path in args.files):
            options.error("node ids and pytest arguments filter what runs: pass --partial (never a full run)")
        if os.environ.get("PYTEST_ADDOPTS", "").strip():
            options.error(f"PYTEST_ADDOPTS={os.environ['PYTEST_ADDOPTS']!r} reaches every pytest process: "
                          "unset it, or pass --partial (never a full run)")
    return args, extra


def main(argv: list[str] | None = None) -> int:
    args, extra = parse(sys.argv[1:] if argv is None else argv)
    if args.write_config_snapshot:
        roles = write_config_snapshot()
        counts = ", ".join(f"{role}: {len(_flatten(config))} keys" for role, config in roles.items())
        print(f"wrote {CONFIG_SNAPSHOT} ({counts})")
        return 0
    every = native_files()
    log = Path(args.log)
    evidence_start = None
    if args.write_evidence:
        evidence_preconditions(log)                       # exits when the run could never write evidence
    selection = select_natives.select(args.evidence, args.changed_from, ROOT) if args.select else None
    files = selection.files if selection is not None else (args.files or every)
    log.unlink(missing_ok=True)
    junit: NativeJUnit | None = NativeJUnit(args.junitxml) if args.junitxml else None
    run = Run(log, args.timeout, extra, args.partial, evidence=args.write_evidence,
              stop_on_failure=args.stop_on_failure, junit=junit)
    kernel_override: str | None = os.environ.get("TEDEDIT_FORMAT_DIR")
    # Without the override the kernel is kernel/ in this checkout, so the head already names it.
    kernel_label: str = git_head(kernel_override) if kernel_override else "in-repo"
    run.write(f"head {git_head(ROOT)} kernel {kernel_label} "
              f"files {len(files)} start {time.strftime('%H:%M:%S')}" + (" PARTIAL" if args.partial else "")
              + (" SELECTED" if selection is not None else "") + (" EVIDENCE" if args.write_evidence else ""))
    run.write(f"results {run.run_dir}")
    if args.write_evidence:
        # Before the first process: the state the evidence will describe (checked again after the run).
        evidence_start = select_natives.snapshot(ROOT, excluded=evidence_exclusions(run, args.evidence))
    if selection is not None:
        run.write(f"select: {select_natives.SCOPE}")
        for line in select_natives.describe(selection):
            run.write(f"select: {line.strip()}")
    tiers = ("behaviour", "timing") if args.tier == "all" else (args.tier,)
    if not files and selection is None:
        run.flag("no native files", ["no native file to run"])
    for tier in tiers:
        if run.is_stopping():
            break
        run.tier(files, tier, max(1, args.jobs) if tier == "behaviour" else 1)
    if run.is_stopping():
        run.write(f"stopped (--stop-on-failure) after the first NOT GREEN process ({run.not_green[0]}); "
                  "later files and tiers did not run")
    elapsed = time.monotonic() - run.started
    run.write(f"done {time.strftime('%H:%M:%S')}")
    for tier in tiers:
        run.write(f"{tier}: {describe(run.tiers.get(tier, {'inventory': 0, 'passed': 0, 'allowed skips': 0}))}")
    nodes = sum(totals["inventory"] for totals in run.tiers.values())
    passed = sum(totals["passed"] + totals["allowed skips"] for totals in run.tiers.values())
    whole = sorted(files) == every and args.tier == "all"
    if run.not_green:
        status = f"NOT GREEN ({', '.join(run.not_green)})"
    elif args.partial:
        status = "PARTIAL (not a full run)"
    elif selection is not None and not whole:
        status = f"PARTIAL (selected {len(files)} of {len(every)} native files; not a full run)"
    elif not whole:
        status = (f"PARTIAL ({len(files)} of {len(every)} native files"
                  + (f", {args.tier} tier only" if args.tier != "all" else "") + "; not a full run)")
    else:
        status = "GREEN" + (" (the selector chose every native file)" if selection is not None else "")
    run.write(f"total {status}: {passed} of {nodes} nodes passed or allowed in {elapsed:.0f} s "
              f"({elapsed / 60:.1f} min)")
    if junit is not None:
        accounting: dict[str, int] = {"inventory": 0, "passed": 0, "allowed skips": 0}
        for totals in run.tiers.values():
            add_counts(accounting, totals)
        junit.write(accounting, elapsed)
    if args.write_evidence:
        if not finish_evidence(run, status, evidence_start, args.evidence):
            return 1
    return 1 if run.failed else 0


def evidence_preconditions(log):
    """SystemExit when the run could never write evidence: a tree (the
    checkout or the kernel's) that is not clean, or a log folder inside the
    checkout (the run directory would make it dirty)."""
    folder = log.resolve().parent
    if folder == ROOT.resolve() or ROOT.resolve() in folder.parents:
        raise SystemExit("--write-evidence: put the log outside the checkout (its results folder would dirty it)")
    for base in select_natives.Trees.of(ROOT).bases.values():
        problems = select_natives.clean_checkout(base)
        if problems:
            raise SystemExit(f"--write-evidence: {problems[0]}; evidence describes committed trees")


def evidence_target(path):
    return Path(path) if path else select_natives.default_evidence(ROOT)


def evidence_exclusions(run, path):
    """The run's own artifacts, the only paths the evidence leaves out: its
    results and trace folder, the log, the per-process output logs and the
    evidence file. Never a folder that merely holds one of them."""
    target = evidence_target(path)
    outputs = [run.output_path(tier, native) for native in native_files() for tier in TIERS]
    return [run.run_dir, run.log, target, target.with_suffix(".partial"), *outputs]


def finish_evidence(run, status, start, path):
    """Write the evidence when the run was a GREEN full run and nothing it
    describes changed between the snapshot before the first process and the
    one after the last process ended; True when written."""
    excluded = evidence_exclusions(run, path)
    problems = [] if status == "GREEN" else [f"the run is {status.split(' (')[0]}, not GREEN"]
    for base in select_natives.Trees.of(ROOT).bases.values():
        problems += select_natives.clean_checkout(base)
    end = select_natives.snapshot(ROOT, excluded=excluded)
    changed = select_natives.compare_snapshots(start, end)
    if changed:
        problems.append(f"changed during the run: {'; '.join(changed[:4])}")
    if problems:
        run.write(f"evidence NOT written: {'; '.join(problems)}")
        return False
    natives = native_files()
    info = {"verdict": "GREEN", "head": end["trees"]["<root>"]["head"], "natives": natives, "token": run.token,
            "log": str(run.log),
            "elapsed": round(time.monotonic() - run.started, 1),
            "nodes": {path: len(found[None].nodes) for path, found in run.inventories.items() if found}}
    target = evidence_target(path)
    evidence = select_natives.assemble(run.traced, ROOT, end, excluded=excluded, run=info, seconds=run.seconds,
                                       started_ns=run.started_ns)
    if evidence["invalid"]:
        run.write(f"evidence NOT written: {len(evidence['invalid'])} inputs changed during the run, e.g. "
                  f"{evidence['invalid'][0]}")
        return False
    select_natives.write_evidence(evidence, target)
    unbounded = {native: entry["unbounded"] for native, entry in evidence["natives"].items() if entry["unbounded"]}
    files = sum(len(root["files"]) for root in evidence["roots"].values())
    run.write(f"evidence written: {target} ({len(evidence['paths'])} traced tree files, {len(evidence['roots'])} "
              f"roots with {files} entries, {len(unbounded)} unbounded native files)")
    for native, reasons in sorted(unbounded.items()):
        run.write(f"   unbounded {native}: {reasons[0]}" + (f" (+{len(reasons) - 1} more)" if len(reasons) > 1 else ""))
    # The unchanged tree must select only the unbounded files: anything else means
    # the evidence holds something the run itself changed (narrowing is lost, never safety).
    check = select_natives.select(target, root=ROOT)
    run.write(f"evidence self-check: the unchanged tree selects {len(check.files)} of {len(check.natives)} "
              f"native files")
    for line in select_natives.describe(check)[1:]:
        run.write(f"   {line.strip()}")
    return True


if __name__ == "__main__":
    sys.exit(main())
