# Running the native tests

`tests/test_native_*.py` open real editor windows on Qt's `windows` platform,
with D3D9 and OpenGL presentation. Offscreen runs skip them. Run them on
Windows, with no `QT_QPA_PLATFORM` set, one file per process.

## The runner

```
set TEDEDIT_REAL_MAP=C:\path\to\a\large.ted
py -3.12 tools/run_natives.py --log natives.log
py -3.12 tools/run_natives.py tests/test_native_phase7.py --tier timing
py -3.12 tools/run_natives.py --partial tests/test_native_tools.py -- -k gestures
```

A run is either full or explicitly partial. The first command runs every
native file; the second runs one whole file in one tier. Native files and
runner options can come in any order. Everything after a lone `--` goes to
each pytest process. Extra pytest arguments, node ids
(`tests/test_native_x.py::test_y`) and a set `PYTEST_ADDOPTS` change what
runs, so they need `--partial`, as in the last command. A partial run is
labelled PARTIAL and never counts as a full run's green result.

`tools/run_natives.py` runs every file in its own pytest process. It
works in two tiers:

1. **Behaviour** (`-m "not native_timing"`): tests that check only behaviour,
   such as pixels, state or counts.
2. **Timing** (`-m native_timing`): every test that asserts a timing gate (a
   thread-CPU budget, a wall budget or a rate). This includes tests that also
   check behaviour, so a gate is only ever measured in this tier. These run
   one file at a time after the behaviour tier, so the machine should stay
   quiet: no other native run, build or render sweep. They always run with
   the game-data seed turned off (below), even if the caller's environment
   turns it on, so the gates are measured under the conditions they were
   set in.

### How a tier is judged

The runner does not read pytest's text summary. Before running anything, it
collects each file's inventory in separate `--collect-only` processes: one
for the whole file, and one for each tier using exactly the arguments that
tier's run will use. Every pytest process, the DPI child processes
included, loads `tools/native_results.py`, which records each node's
outcome, the options in force and the process's identity.

A file and tier is green only when all of the following hold:

- Every process exited as expected: a run with status 0, and a
  `--collect-only` with 0 (or 5 when it collected nothing and its record
  agrees). A timeout or a kill is never green, whatever the records say.
- The records belong to this invocation. Each runner invocation makes a
  new run directory (`tempfile.mkdtemp`, named in the log's second line)
  and a run token. It accepts only records that carry that token and come
  from the process it started or, for the DPI children, from that
  process's child processes. Anything else in a process's folder is NOT
  GREEN.
- In a full run, the options in force filter nothing, wherever they come
  from (command line, `PYTEST_ADDOPTS`, or a configuration file's
  `addopts`). The only file argument is the whole file, the marker
  expression is the tier's, and there is no `-k`, `--deselect`, `--ignore`
  or `--maxfail`. In a partial run, the run's options must equal its
  inventory's.
- The collection settings are the repository's. Every command line passes
  `python_files`, `python_classes` and `python_functions` explicitly with
  the repository's values (pytest's defaults; `pyproject.toml` sets none
  of them). The records must show exactly these values in force, so an ini
  setting or an `addopts -o` cannot narrow what a full run collects.
- Nothing is lost between generating a node and running it. Every
  process records each item as pytest generates it (before any
  `pytest_collection_modifyitems` hook, a conftest's or the marker
  plugin's, can remove one), which items carry `native_timing`, and every
  `pytest_deselected` report. In a full run the whole-file collection must
  keep every generated item; each tier must generate the same items and
  keep exactly its marker's subset (the timing tier the `native_timing`
  items, the behaviour tier the rest); and every item removed must have
  been reported as deselected. A hook that drops one parametrized case
  from every collection alike, silently or through `pytest_deselected`,
  is NOT GREEN. The whole-file inventory is that generated set.
- Only known plugins shape a run. Every process records each plugin it
  loaded, apart from pytest's own (its module and every hook it implements
  live inside the `_pytest` package) and `tools/native_results.py`. It
  also records which of the hooks that can change what is collected, run
  or reported each plugin implements (`SHAPING_HOOKS` in
  `tools/native_results.py`: the `pytest_collect_*`, `pytest_pycollect_*`,
  `pytest_generate_tests`, `pytest_collection*`, `pytest_deselected`,
  `pytest_runtest_*`, `pytest_pyfunc_call` and `pytest_fixture_setup`
  hooks, among others). A plugin not on the runner's `ALLOWED_PLUGINS`
  (the plugins installed and loaded today: `tests/conftest.py` and the two
  pytest-xdist modules) is NOT GREEN, and so is any shaping hook not on
  `ALLOWED_HOOKS`, where each entry names the plugin, the hook and why it
  is safe. Today the only entry is the conftest's
  `pytest_collection_modifyitems`, which marks tests skipped under an
  offscreen platform and removes nothing. This check covers the hook
  shapes the checks below cannot see, such as a `pytest_pycollect_makeitem`
  wrapper that drops a parametrized case before it is generated, or a
  `pytest_generate_tests` that changes the parameter sets. A newly
  installed pytest plugin or a new conftest hook must be added to these
  lists, with a reason, before a full run can be green.
- The source agrees. Each native file is parsed with `ast`. Every
  module-level test function it defines by those naming rules must
  appear, by name before parametrisation, among the whole-file
  collection's generated items; this catches a test that is never
  generated in any collection. The module, walked in full at any depth and
  inside any statement (`if`, `try`, a function, a class), must define no
  class, no test function other than a direct module-level statement, and
  no test function name twice. It must also bind or name nothing that
  starts with `pytest_`, by definition, assignment, import or a string
  (`globals()[...]`): a test module's own hooks, such as a
  `pytest_generate_tests` that narrows a parameter list, are called on the
  module directly and never appear among the plugins, and
  `pytest_plugins` would load more. `pytestmark` is allowed only as a
  direct module-level `pytestmark = pytest.mark.native_windows` (or
  `native_timing`, or a list of the two): those marks choose the platform
  gate or the tier, which the tier partition already checks, while any
  other module mark (a `parametrize` with `indirect=True`, a `usefixtures`)
  could change what runs. Anything else is NOT GREEN unless the
  runner's `SOURCE_EXEMPT` list names it. Today the list holds one entry:
  the ctypes `POINT` structure local to the helper `overlay_round_trip` in
  `tests/test_native_editing.py`, since pytest collects nothing inside a
  function body. Wildcard imports (`from x import *`) are refused too: they
  bind names the source does not list, a `pytest_generate_tests` among
  them.
- No option that changes what collects or runs, or an outcome, is in
  force, wherever it comes from. Every process records
  `OUTCOME_OPTIONS` (in `tools/native_results.py`): `--runxfail` (which
  turns `pytest.xfail` into a no-op, so an xfailing test records as
  passed), `--setup-only`, `--setup-plan`, `--noconftest`,
  `--confcutdir`, `--rootdir`, `--import-mode`, `-c`, `--pyargs`,
  `--doctest-modules`, `--keep-duplicates`,
  `--continue-on-collection-errors`, `-p` (plugins blocked or added), the
  last-failed and stepwise options, `-n`, `--pdb` and `--trace`, besides
  the filters above. Each must have pytest's default (`REQUIRED_OPTIONS`
  in the runner), except what the runner passes itself: its `-o` values
  and `-p no:cacheprovider`. DPI child records must show the defaults
  with the child's own `-p no:cacheprovider` and no `-o`.
- The whole configuration is the checked-in one. The specific checks
  above name the settings known to matter; the backstop names none. Every
  process records its whole effective configuration: every registered ini
  key (its effective value), every attribute of `config.option`, the ini
  file and root directory, `sys.warnoptions` and `PYTHONWARNINGS`, the
  interpreter's `sys.flags`, the Python version and implementation and
  pytest's version, with
  paths under the root written as `<root>/...` so the record does not
  depend on where the checkout lives. Two `config.option` values are left
  out because they are checked elsewhere or vary by design: `file_or_dir`
  (the file arguments and the child's one node are checked on their own)
  and `basetemp` (the DPI child's per-test temporary folder); one flag,
  `dont_write_bytecode` (`PYTHONDONTWRITEBYTECODE` is set by some shells
  and not others, and writing `.pyc` files changes no outcome). Whatever
  the snapshot says, `optimize` must be 0: `PYTHONOPTIMIZE` or `-O` strips
  the asserts of helper modules, which pytest does not rewrite, so a
  failing helper check would pass. A Python or pytest upgrade changes the
  snapshot and needs it rewritten. In a full
  run each record must equal `tools/native_config_expected.json` for its
  role: the whole-file inventory, each tier's inventory, a tier's run (its
  inventory's configuration with `collectonly` false: the two command
  lines differ only by `--collect-only`) and the DPI child (started with
  the runner's `CHILD_ARGS`, `-q -rs -p no:cacheprovider`, as
  `tests/test_native_editing.py` starts it). Any difference is NOT GREEN
  and the log lists the keys that differ: an ini setting nobody
  enumerated (`console_output_style`, `collect_imported_tests`,
  `filterwarnings`), a `-W` option, a new key a newly installed plugin
  registers.

  Updating the snapshot is a deliberate change, reviewed in its pull
  request like code: after changing the pytest configuration
  (`pyproject.toml`'s `[tool.pytest.ini_options]`, the conftest's
  options, the installed pytest plugins or pytest itself, or the DPI
  child's command line together with `CHILD_ARGS`), run

      py -3.12 tools/run_natives.py --write-config-snapshot

  and commit `tools/native_config_expected.json` with the change, saying
  in the pull request why each changed key is safe.
- Every collected item carries only allowed markers. Every process records
  each collected node's effective marker names (`item.iter_markers()`:
  its own, its `pytest.param` case's and its module's). A marker not on
  the runner's `ALLOWED_ITEM_MARKERS` (`native_windows`, `native_timing`,
  `parametrize`, audited on the real suite) is NOT GREEN unless
  `ITEM_MARKER_EXEMPT` names that node with a reason. Today the one
  exemption is the DPI child's `skipif` on `test_overlay_groups_child`,
  whose parent-process skip is allowed only with a passing child. So a
  `@pytest.mark.filterwarnings("ignore")` that turns a warning-as-error
  failure into a pass, a `usefixtures`, `skip` or `xfail` mark, on a test
  or a `pytest.param`, cannot reach a green run.
- No node id appears twice in an inventory or a record, and no node
  reports twice.
- A DPI child record counts only if it is complete: exit status 0, no
  collection errors or skips, and exactly one collected node, which an
  allowlist entry names and which ran once and passed, with only allowed
  plugins and hooks. Any other child record is NOT GREEN.
- Every node in the inventory ran and either passed or skipped for a reason
  on the runner's exact allowlist (`ALLOWED_SKIPS`). Today the list has one
  entry: the DPI parent-process skip ("fresh native DPI subprocess only"),
  allowed only when a child process of the same run passed that same node.

Everything else is **NOT GREEN** and makes the exit status 1:

- a node that did not run, failed, errored, xfailed or xpassed;
- a node that skipped for any other reason, such as an unavailable OpenGL
  context or a missing `TEDEDIT_REAL_MAP`, even when the file's other tests
  passed;
- a node that ran outside the inventory;
- a collection error or skip, such as a missing kernel;
- a file that collects nothing.

A tier with no nodes is green only when the file's other tier holds all of
them.

The log shows, per file and tier, the node accounting
(`inventory N: P passed, A allowed skips, ...`), every skip with its reason,
any `NOT GREEN:` reasons, and pytest's summary line for reading only. At the
end come the per-tier accounting and a totals line that starts with GREEN,
NOT GREEN or PARTIAL. Each process's full output, including durations of
1 s or more, is written next to the log as `<log stem>_<tier>_<file>.log`.

Before each process the runner moves the mouse one pixel and
back, because a sleeping display makes D3D9 report `S_PRESENT_OCCLUDED`.

### Parallel windows: keep `--jobs 1`

`--jobs N` runs N behaviour-tier files at once, but on a normal desk it
fails. The editor windows under test are held topmost (`keep_on_top`), and
Windows grants `HWND_TOPMOST` only to the foreground process. With three
concurrent processes, both background processes failed their topmost checks
(13 and 9 errors) and only the last-started one passed. A second window can
overlap the first and spoil the pixel reads. The safe number of concurrent
native windows is one.

## Future work: choosing files for a change

Running only the native files a change needs is planned for a later
milestone. The work in progress is kept on the branch `test/native-select`:
a selector, a coverage plugin and an evidence table of which native files
ran each tededit module. It is not part of this runner. Its open review
findings must be solved by design there:

- **Source fingerprints.** The evidence must record a fingerprint of the
  sources it was collected on, and the selector must refuse evidence whose
  fingerprints do not match the tree.
- **Shared outcome semantics.** Coverage must judge nodes exactly as this
  runner does: the same records, inventories, allowlist and exit-status
  rules.
- **Complete children.** The DPI child processes must be required to
  complete, just like their parents.

## Shared game data between tests

Each test gets a fresh LOCALAPPDATA, so before this change every native
window rebuilt the type-name index and the object templates from the install.
In native runs, `tests/conftest.py` (`GameDataSeed`) now copies those two
derived JSON caches (both keyed by the install's content and checked again
on every read) into each later test's profile. The first window of each
process still starts cold. `TEDEDIT_NATIVE_COLD_CACHE=1` turns the seed off.
Nothing else is carried between tests; in particular the thumbnail caches
stay cold, and test_real_map_thumbnail_heartbeat measures them.

The runner turns the seed off for the timing tier. With warm caches, the
background work starts at different times relative to the timed windows.
The OpenGL minimap edit gate of test_real_map_minimap_metrics failed in 5 of
6 seeded runs (about 30 ms against 16) and passed in all 4 cold runs (about
8 ms). The cause: the minimap worker, debounced by 250 ms, started during
the GUI stall of about 200 ms that follows each brush edit, and waiting for
the GIL stretched its wall time. That stall also exists on master; this
can be followed up as a finding of its own. Warm caches are what a user has
from the second start on.

## Why each test opens its own window

Sharing one window or one real map per module was tried and dropped. After
resetting a shared window (reopening the map, restoring the settings and the
controller values, rebuilding the shell), its state never matched a fresh
window. Earlier tests leave state that depends on load order: dock pages
built on demand, owner combo labels, the parked Legacy placement combo,
hint counts, layout and feature-generation counters. Every reset had to fall
back to a rebuild, and the objects behaviour tier got slower (129 s instead of
101 s). The time a fresh window costs was cut instead, by the seed above and
by fixing the placement list's row-by-row refresh, which used to freeze the
GUI thread for about 10 s per window.

## Nightly

```
py -3.12 tools/run_natives.py --log %TEMP%\tededit-natives\nightly.log
```

Run it with the real map configured, with the display
awake and nothing else running. No scheduled task is set up for this.
