"""Pytest plugin: per-node results for tools/run_natives.py.

tools/run_natives.py loads it in every process it starts (PYTEST_PLUGINS,
with tools/ on PYTHONPATH, both inherited by the DPI child processes) and
sets TEDEDIT_NATIVE_RESULTS_DIR and TEDEDIT_NATIVE_RUN_TOKEN. Without both
variables the plugin does nothing. Each process writes <dir>/<pid>.json:

- ``token``, ``pid``, ``ppid``, ``child``: the runner invocation's token,
  this process, its parent, and whether it is a DPI child process
  (TEDEDIT_NATIVE_CHILD=1). The runner accepts only records with its own
  token from the process it started or that process's children;
- ``args``: the command-line arguments; ``effective``: the options in
  force after every source (command line, PYTEST_ADDOPTS, the
  configuration file's addopts) that can change what is collected or run:
  the file and node arguments, -m, -k, --deselect, --ignore,
  --ignore-glob, --maxfail, --collect-only, and ``options``: every option in
  OUTCOME_OPTIONS (absent ones as None) that can change which tests
  collect or run or what their outcome is; ``ini``: the effective
  collection settings (COLLECTION_INI, after any -o override); ``addopts`` and
  ``env_addopts``: the configuration file's addopts and PYTEST_ADDOPTS;
- ``items``: every node id pytest generated, recorded by
  pytest_itemcollected as each item is made, so before any
  pytest_collection_modifyitems implementation (a conftest hook, the
  marker plugin) can remove one; ``timing_items``: those that carry the
  native_timing marker; ``deselected``: what was reported through
  pytest_deselected;
- ``markers``: each collected node id's effective marker names
  (item.iter_markers: its own, its parametrize case's, its module's);
- ``collected``: the node ids after collection and deselection, in
  order, duplicates kept; ``collect_errors`` and ``collect_skips``;
- ``outcomes``: each node id's worst outcome (passed, skipped, xfailed,
  xpassed, failed, error); ``calls``: how many call-or-skip reports each
  node id produced (more than one means two nodes share an id);
  ``reasons``: skip and xfail reasons;
- ``plugins``: every plugin loaded at session start, after collection and
  at session finish, except pytest's own (module and every shaping hook
  defined inside the _pytest package) and this recorder: its ``id`` (the
  distribution and module for an installed plugin, else its file relative
  to the root directory, else its module), and which SHAPING_HOOKS it
  implements, the hooks that can change what is collected, run or
  reported;
- ``config``: the whole effective configuration, for the runner to compare
  with tools/native_config_expected.json: every registered ini key (its
  getini value), every attribute of config.option but PER_PROCESS_OPTIONS,
  the ini file and root directory, sys.warnoptions and PYTHONWARNINGS, and
  ``python``: the interpreter's sys.flags but PER_PROCESS_FLAGS (optimize:
  PYTHONOPTIMIZE strips asserts from helper modules), its version and
  implementation, and pytest's version.
  Paths under the root directory read "<root>/..." so the record does not
  depend on where the checkout lives;
- ``exitstatus``.

A process the hang guard kills never reaches pytest_sessionfinish, so it
writes no record. When TEDEDIT_NATIVE_JOURNAL_DIR is set too, each process
also appends one JSON line per finished node to <journal dir>/<pid>.jsonl
(``node``, its worst ``outcome``, its skip or xfail ``reason``) as that
node's teardown is reported: the runner reads it to resume a killed file
without the nodes that already ran.

The runner judges a tier from these records and an inventory it collects
with the same arguments in a separate --collect-only process, never from
pytest's text summary.
"""

import inspect
import json
import os
import sys
from pathlib import Path

import pytest

FORMAT = 8
# config.option attributes left out of ``config``, each checked another way:
# file_or_dir (the runner checks the file arguments, and a child's one node) and
# basetemp (a DPI child's own per-test temporary folder; it changes no outcome).
PER_PROCESS_OPTIONS = ("file_or_dir", "basetemp")
# sys.flags left out of ``python``: dont_write_bytecode (PYTHONDONTWRITEBYTECODE; set by
# some shells and not others, and whether .pyc files are written changes no outcome).
PER_PROCESS_FLAGS = ("dont_write_bytecode",)
# Hooks that can change which items exist, which run, or what their reports say.
SHAPING_HOOKS = ("pytest_collection", "pytest_ignore_collect", "pytest_collect_directory", "pytest_collect_file",
                 "pytest_pycollect_makemodule", "pytest_pycollect_makeitem", "pytest_generate_tests",
                 "pytest_make_parametrize_id", "pytest_make_collect_report", "pytest_collectreport",
                 "pytest_itemcollected", "pytest_collection_modifyitems", "pytest_deselected",
                 "pytest_collection_finish", "pytest_runtestloop", "pytest_runtest_protocol",
                 "pytest_runtest_setup", "pytest_runtest_call", "pytest_runtest_teardown",
                 "pytest_runtest_makereport", "pytest_runtest_logreport", "pytest_pyfunc_call",
                 "pytest_fixture_setup")
# config.option values that can change which tests collect or run, or their outcome
# (--runxfail turns pytest.xfail into a no-op). lf, failedfirst, newfirst, stepwise
# and stepwise_skip exist only while the cacheprovider plugin is loaded.
OUTCOME_OPTIONS = ("runxfail", "setuponly", "setupplan", "noconftest", "confcutdir", "rootdir", "importmode",
                   "inifilename", "pyargs", "doctestmodules", "doctestglob", "keepduplicates",
                   "continue_on_collection_errors", "collect_in_virtualenv", "deselect", "ignore", "ignore_glob",
                   "keyword", "markexpr", "maxfail", "plugins", "disable_plugin_autoload", "override_ini",
                   "numprocesses", "dist", "looponfail", "trace", "usepdb", "lf", "failedfirst", "newfirst",
                   "stepwise", "stepwise_skip")
# The ini values that decide what pytest collects (recorded with their effective values).
COLLECTION_INI = ("python_files", "python_classes", "python_functions", "testpaths", "norecursedirs")
SEVERITY = ("passed", "skipped", "xfailed", "xpassed", "failed", "error")   # a node keeps its worst phase
_state = {"items": [], "timing_items": [], "deselected": [], "collected": [], "markers": {}, "collect_errors": [],
          "collect_skips": [], "outcomes": {}, "calls": {}, "reasons": {}}
_plugins = {}                                       # id: {"id", "hooks"}


def _inside(path, folder):
    try:
        return path is not None and Path(path).resolve().is_relative_to(folder)
    except (OSError, ValueError):
        return False


def _record_plugins(config):
    """Add every loaded plugin but pytest's own and this one to _plugins."""
    import _pytest
    builtin = Path(_pytest.__file__).resolve().parent
    manager, root = config.pluginmanager, Path(config.rootpath).resolve()
    dists = {id(plugin): dist.project_name for plugin, dist in manager.list_plugin_distinfo()}
    hooks = {}
    for name in SHAPING_HOOKS:
        for impl in getattr(manager.hook, name).get_hookimpls():
            code = getattr(getattr(impl, "function", None), "__code__", None)
            hooks.setdefault(id(impl.plugin), []).append((name, getattr(code, "co_filename", None)))
    for name, plugin in manager.list_name_plugin():
        if plugin is None or plugin is sys.modules.get(__name__):
            continue
        if inspect.ismodule(plugin):
            module = plugin.__name__
            source = getattr(plugin, "__file__", None)
        else:
            module = getattr(plugin if inspect.isclass(plugin) else type(plugin), "__module__", "") or ""
            source = getattr(sys.modules.get(module), "__file__", None)
        implemented = hooks.get(id(plugin), [])
        if _inside(source, builtin) and all(_inside(code, builtin) for _, code in implemented):
            continue
        if id(plugin) in dists:
            ident = f"{dists[id(plugin)]}:{module}"
        elif _inside(source, root):
            ident = Path(source).resolve().relative_to(root).as_posix()
        else:
            ident = module or str(name)
        entry = _plugins.setdefault(ident, {"id": ident, "hooks": []})
        entry["hooks"] = sorted(set(entry["hooks"]) | {hook for hook, _ in implemented})


def _normal(value, root):
    """``value`` as JSON, with paths under ``root`` as "<root>/...", "<root>"."""
    if value is None or isinstance(value, (bool, int, float)):
        return value
    if isinstance(value, (list, tuple, set, frozenset)):
        items = [_normal(item, root) for item in value]
        return sorted(items, key=repr) if isinstance(value, (set, frozenset)) else items
    if isinstance(value, dict):
        return {str(key): _normal(item, root) for key, item in sorted(value.items(), key=lambda pair: str(pair[0]))}
    text = str(value)
    if isinstance(value, (str, os.PathLike)) and os.path.isabs(text):
        try:
            relative = Path(text).resolve().relative_to(root).as_posix()
            return "<root>" if relative == "." else f"<root>/{relative}"
        except (OSError, ValueError):
            return text.replace(os.sep, "/")
    return text if isinstance(value, (str, os.PathLike)) else f"<{type(value).__name__}>"


def _config(config):
    """The whole effective configuration (see the module docstring)."""
    root = Path(config.rootpath).resolve()
    ini = {}
    for name in sorted(config._parser._inidict):
        try:
            ini[name] = _normal(config.getini(name), root)
        except Exception as error:                  # a key whose value cannot be read is a difference too
            ini[name] = f"<unreadable: {type(error).__name__}>"
    option = {name: _normal(value, root) for name, value in sorted(vars(config.option).items())
              if name not in PER_PROCESS_OPTIONS}
    return {"ini": ini, "option": option, "inipath": _normal(config.inipath, root),
            "rootpath": _normal(os.path.relpath(root, Path.cwd().resolve()), root).replace(os.sep, "/"),
            "warnoptions": list(sys.warnoptions), "PYTHONWARNINGS": os.environ.get("PYTHONWARNINGS"),
            "python": _python()}


def _python():
    import pytest
    flags = {name: getattr(sys.flags, name) for name in type(sys.flags).__match_args__
             if name not in PER_PROCESS_FLAGS}
    return {"flags": flags, "version": list(sys.version_info), "implementation": sys.implementation.name,
            "pytest": pytest.__version__}


def pytest_sessionstart(session):
    _record_plugins(session.config)


def _active():
    return bool(os.environ.get("TEDEDIT_NATIVE_RESULTS_DIR")) and bool(os.environ.get("TEDEDIT_NATIVE_RUN_TOKEN"))


def _reason(report):
    longrepr = report.longrepr
    text = str(longrepr[2]) if isinstance(longrepr, tuple) and len(longrepr) == 3 else str(longrepr or "")
    return text.removeprefix("Skipped: ").strip()


def pytest_collectreport(report):
    if report.failed:
        _state["collect_errors"].append({"node": report.nodeid, "error": str(report.longrepr)[-500:]})
    elif report.skipped:
        _state["collect_skips"].append({"node": report.nodeid, "reason": _reason(report)})


def pytest_itemcollected(item):
    _state["items"].append(item.nodeid)
    if item.get_closest_marker("native_timing") is not None:
        _state["timing_items"].append(item.nodeid)


def pytest_deselected(items):
    _state["deselected"].extend(item.nodeid for item in items)


def pytest_collection_finish(session):
    _state["collected"] = [item.nodeid for item in session.items]
    _state["markers"] = {item.nodeid: sorted({mark.name for mark in item.iter_markers()}) for item in session.items}
    _record_plugins(session.config)


def pytest_runtest_logreport(report: pytest.TestReport) -> None:
    _record_outcome(report)
    if report.when == "teardown":                  # pytest reports a teardown for every node it started
        _append_journal(report.nodeid)


def _record_outcome(report: pytest.TestReport) -> None:
    outcomes, reasons, calls, node = _state["outcomes"], _state["reasons"], _state["calls"], report.nodeid
    xfail = getattr(report, "wasxfail", None)
    if report.when == "call" or (report.when == "setup" and report.skipped):
        calls[node] = calls.get(node, 0) + 1
    if report.when == "call" and xfail is not None:
        outcome = "xfailed" if report.skipped else "xpassed"
        reasons[node] = str(xfail)
    elif report.failed:
        outcome = "failed" if report.when == "call" else "error"
    elif report.skipped:
        outcome = "skipped"
        reasons[node] = _reason(report)
    elif report.when == "call" and report.passed:
        outcome = "passed"
    else:
        return                                     # a passing setup or teardown phase
    previous = outcomes.get(node)
    if previous is None or SEVERITY.index(outcome) > SEVERITY.index(previous):
        outcomes[node] = outcome


def _append_journal(node: str) -> None:
    """One line for a finished node (see the module docstring), written at once:
    a killed process writes nothing after."""
    folder: str | None = os.environ.get("TEDEDIT_NATIVE_JOURNAL_DIR")
    if not folder or not _active():
        return
    entry = {"node": node, "outcome": _state["outcomes"].get(node), "reason": _state["reasons"].get(node, "")}
    Path(folder).mkdir(parents=True, exist_ok=True)
    with open(Path(folder) / f"{os.getpid()}.jsonl", "a", encoding="utf-8") as journal:
        journal.write(json.dumps(entry) + "\n")


def _effective(config):
    option = config.option
    return {"args": [str(arg) for arg in config.args], "markexpr": getattr(option, "markexpr", "") or "",
            "keyword": getattr(option, "keyword", "") or "",
            "deselect": [str(item) for item in (getattr(option, "deselect", None) or [])],
            "ignore": [str(item) for item in (getattr(option, "ignore", None) or [])],
            "ignore_glob": [str(item) for item in (getattr(option, "ignore_glob", None) or [])],
            "maxfail": int(getattr(option, "maxfail", 0) or 0),
            "collect_only": bool(getattr(option, "collectonly", False)),
            "options": {name: _plain(getattr(option, name, None)) for name in OUTCOME_OPTIONS}}


def _plain(value):
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    return str(value)


def pytest_sessionfinish(session, exitstatus):
    if not _active():
        return
    config = session.config
    _record_plugins(config)
    record = {"format": FORMAT, "token": os.environ["TEDEDIT_NATIVE_RUN_TOKEN"], "pid": os.getpid(),
              "ppid": os.getppid(), "child": os.environ.get("TEDEDIT_NATIVE_CHILD") == "1",
              "args": [str(arg) for arg in config.invocation_params.args], "effective": _effective(config),
              "ini": {name: [str(value) for value in config.getini(name)] for name in COLLECTION_INI},
              "addopts": [str(item) for item in config.getini("addopts")],
              "env_addopts": os.environ.get("PYTEST_ADDOPTS", ""), "exitstatus": int(exitstatus),
              "plugins": sorted(_plugins.values(), key=lambda entry: entry["id"]), "config": _config(config),
              **_state}
    folder = Path(os.environ["TEDEDIT_NATIVE_RESULTS_DIR"])
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{os.getpid()}.json"
    temporary = path.with_suffix(".partial")
    temporary.write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
    os.replace(temporary, path)
