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
py -3.12 tools/run_natives.py --select --log natives.log
```

Only a run of every native file in both tiers can be GREEN. The first
command is such a full run; the second runs one whole file in one tier, and
its totals line says PARTIAL (1 of 9 native files, timing tier only). Native
files and runner options can come in any order. Everything after a lone
`--` goes to each pytest process. Extra pytest arguments, node ids
(`tests/test_native_x.py::test_y`) and a set `PYTEST_ADDOPTS` change what
runs, so they need `--partial`, as in the third command. The last command
runs only the files the selector chooses for the working tree (below),
labelled PARTIAL (selected k of 9 native files) unless it chose all of
them. A partial run never counts as a full run's green result, but each
file it runs is judged exactly as in a full run.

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
  and `-p no:cacheprovider -p no:anyio`. The mcp dependency brings anyio,
  whose plugin can shape collection and calls; it is explicitly disabled.
  DPI child records must show the defaults
  with the child's own `-p no:cacheprovider -p no:anyio` and no `-o`.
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
  the runner's `CHILD_ARGS`, `-q -rs -p no:cacheprovider -p no:anyio`, as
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
NOT GREEN or PARTIAL; with `--write-evidence`, a last line says whether
the evidence was written. Each process's full output, including durations of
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

## Choosing files for a change

```
py -3.12 tools/run_natives.py --write-evidence --log %TEMP%\tededit-natives\evidence.log
py -3.12 tools/select_natives.py --explain
py -3.12 tools/run_natives.py --select --changed-from origin/master --log natives.log
```

`tools/select_natives.py` lists the native files the working tree needs to
run. It is conservative: when anything is in doubt it selects every file.
The nightly full run stays the backstop. Both tools print the scope in
`--help`, and every `--select` run and selector call starts with it.

**Scope.** The selector answers whether a change to the TED-Edit tree, the
kernel tree or a declared external root needs native tests. Drift on the
machine outside those (registry, drivers, system DLLs, the display) is out
of scope and left to the nightly full run, which also rebuilds the
evidence. What can be fingerprinted cheaply about the machine (the Windows
build and the display driver versions) is part of the environment
fingerprint, so a changed machine selects everything.

The selection is fine-grained only inside the two git trees. Outside them,
completeness does not depend on tracing: every declared external root is
fingerprinted whole, and any difference in one selects everything.

**The trees.** The TED-Edit checkout, which holds the kernel in `kernel/`. A tree's files are its tracked, untracked
and ignored files, except scratch (`EPHEMERAL` in the selector, each with
its reason: `__pycache__` and `.pyc`, `.pytest_cache`, the test base temps
`.pytest_tmp*`, `.test-tmp`, `.test-temp*` and `tmp_pytest`, and the agent
folders `.automation-state` and `.automation-drafts`) and a declared root inside it
(`tededit/native`). The evidence makes a native file unbounded if it read
anything under a scratch folder, so the list cannot hide an input.

**The external roots.** Everything outside the trees that native code is
declared to use:

- the Python installation (`sys.base_prefix`, and `sys.prefix` in a venv);
- every site-packages folder, the user site included (so `numpy.libs`, Qt's
  DLLs and plugins, and every distribution's files);
- the real map (`TEDEDIT_REAL_MAP`);
- the game data, found as `tededit/gamedata.py` finds it: `TEDEDIT_GAME`,
  Steam's `libraryfolders.vdf`, and each library's game folder;
- the renderer DLL folder, `tededit/native`.

A root's manifest holds every file under it (relative path, size,
`mtime_ns` and SHA-256, bytecode skipped) and every folder, by logical
path. Linked folders (junctions, mount points, directory symlinks) are
followed, and what they hold is recorded under the link's path along with
the link's target. A folder whose real location was already walked (a
cycle, or a second path to one place) is recorded but walked once.
Something the walk cannot read or follow (a dangling link, access denied)
makes every native file that read under that root unbounded. A selection
walks each root again. A path added or removed, another size, another
link target, or another mtime whose content now hashes differently selects
everything. A file touched without a content change selects nothing.

**The evidence.** The first command is a full run that also traces every
Python process it starts. `tools/native_trace/sitecustomize.py` is put on
`PYTHONPATH`, so the pytest processes, the DPI children and the template and
thumbnail workers they start all load it. Each process appends to a trace
file, line by line, so a killed worker keeps what it wrote: every source
file whose code ran (`sys.monitoring` PY_START, so a module reached only
through `importlib.import_module` is covered), every file opened for
reading or writing (`r+`, `a+` and `O_RDWR` give both), renamed, removed or
created, every directory listed, every library loaded by path, each with
the file's identity (size, mtime, inode) at its first access, and an end
record when the process exits.

Each started pytest process runs in a Windows job object, created suspended
and resumed once inside it. The job counts every process that ran, its
notifications name each one, and the runner waits until the job has no
active process left.

Before the first process starts and again after the last one has ended, the
runner takes a snapshot: the environment fingerprint; for each tree its
HEAD, index, untracked files, and the size and mtime of every tracked,
untracked and ignored file; and each root's manifest without hashes. The
run's own artifacts (its results and trace folder, the log, the
per-process output logs and the evidence file) are left out, and nothing
else is, not even the folder holding the log. Evidence is written only when:

- the run is GREEN as a full run;
- the checkout was clean (no modified or untracked files) and the log lies
  outside the checkout;
- the two snapshots are identical;
- no file changed while it was hashed (each is checked against its size
  and mtime again after hashing);
- no traced input inside a tree differs from its identity at first access.

For each native file the evidence records a fingerprint (size, mtime,
SHA-256, and where the path resolves) of every tree file its processes
executed or read, the tree folders its own code listed, and the seconds
each tier took.

The tracer records the path a process used. When that differs from where
it resolves (a link in a tree, or `DOCS` for the tree's `docs`), the
evidence keeps both as dependencies: a retargeted link and a changed
target are each seen. The spelling the process used is matched to its
tree whatever the case of the drive letter or the checkout folder, since
recording one more dependency only widens. A path that does not exist keeps its logical
spelling. Any test that can only add files to a selection (an
added document's folder against the listed folders, git's spelling of
the runner or of a test file) ignores case. A test that leaves something
out needs exact evidence. In the tracer, a listing's code is the first
frame outside the standard library: a frame is skipped as standard
library only when its resolved file lies exactly under the standard
library and no `site-packages` folder, in any case, is on its path. A
listing counts as pytest's only when that frame's file is inside the
installed pytest or pluggy package.

A native file is **unbounded**, selected on every change, when:

- the traces do not account for all its processes (but for the console
  hosts Windows starts for `CREATE_NO_WINDOW` workers);
- a process was still running, or left neither an exit notification nor an
  end record;
- the tracer failed;
- it read a file that existed before the run and that the run then wrote;
- it read a tree file that was gone by the end;
- it read anything under a scratch folder;
- it read under a root the walk could not read or follow whole;
- it read, listed or probed anything outside the trees, the declared roots
  and the Windows folder. The roots are declarations, and this checks them
  against what the run did.

What the run wrote is output, not evidence, only when the run created it
(a new file, or one under a directory the run created) and git does not
track it.

The evidence also holds the checkout manifest and its untracked and
ignored files with hashes, every root's manifest, and the environment
fingerprint: the interpreter and its flags, every installed distribution
and version, the site-packages `.pth` files, the machine identity
(platform, Windows build, display driver versions), and a hash of each
inherited environment variable except those listed in `ENV_VOLATILE` (the
variables the runner sets itself, and a short list of per-session values:
shell bookkeeping such as `PWD` and `SHLVL`, terminal and agent session
ids, crash-reporter pipe names), each listed with its reason. Any other
variable that differs, the launching shell's `SHELL` included, selects
everything.
Variable values are never stored, only their hashes. The log must lie
outside the checkout. The evidence file is
`<git common dir>/tededit-natives/evidence.json` (shared by every worktree;
`--evidence PATH` chooses another).

**The selection.** Every native file is selected when:

- the evidence is missing, unreadable, of another format, not from a GREEN
  full run, or invalid;
- the environment, the trees' locations or the set of declared roots
  differ from the evidence run's;
- any root differs (above);
- git cannot list the changes;
- the change touches the runner, the selector, the tracer or the
  configuration snapshot, or a `conftest.py`, `sitecustomize.py`,
  `usercustomize.py` or `.pth` file anywhere;
- the change adds, deletes or renames any file or folder in either tree,
  untracked and ignored ones included. Two kinds are exempt: inert files,
  and offscreen test files (`tests/test_*.py`, but not `test_native_*`)
  that no native process executed or read. These select only a native file
  whose own code listed their folder. This rule replaces any record of
  what an import or a glob failed to find;
- the change modifies a file that is not Python source and not inert.
  Inert files are the documents (`docs/`, `*.md`), the packaging,
  instruments and verification-round folders, and `tests/golden/`. Data, images,
  `pyproject.toml` and C++ sources select everything, because Qt, the DLL
  or D3D can read a file the tracer cannot see.

The change is each tree (committed, staged, unstaged, untracked and ignored
files) against the evidence, plus, with `--changed-from REF`, everything
changed in the TED-Edit tree since REF's merge base. Otherwise a native file
is selected when it is new, it changed, it is unbounded, or any tree file
its fingerprints cover changed content, resolves elsewhere, was deleted or
cannot be read. A Python file no native process executed or read selects
nothing: an offscreen test, a helper only offscreen tests import, a product
or kernel module the natives never load.

The log of a selected run starts with the scope, then the selection and its
reasons, and the totals line says `PARTIAL (selected k of 9 native files;
not a full run)`. When the selector chooses every file, the run is a full
run and can be GREEN; the totals line says so. A selection of nothing runs
nothing and says PARTIAL (selected 0 of 9 native files).

**Blind spots.**

- A root file whose content changed while its size and `mtime_ns` stayed
  the same. A tree file cannot hide this way: its traced fingerprint is
  hashed in full.
- A code path the evidence run did not take (a branch that depends on
  timing, an error handler). A change there is not selected until it shows
  in a full run.
- Anything native code reads outside the roots without Python seeing it
  (system DLLs, the registry). That is machine scope.
- An alias outside the checkout and every root (a junction or link elsewhere
  on the machine) that resolves into a root. A read through it counts as
  inside that root, but retargeting the alias itself is not seen.

Evidence goes stale as the trees move away from it, and the selection grows
towards everything. Rebuild it after merges, for example with the nightly
run (`--write-evidence` on clean checkouts of master).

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

## Windows start in the interface a user starts in

`make_window` (tests/test_native_ui_modern.py, shared by every native file)
starts a window as `tededit/__main__.py` does: built in Legacy, shown, then
`apply_saved_interface()`. The test profile has no saved interface, so that
is Modern, the default. Before, native windows stayed in the Legacy shell
startup builds first, and a Modern-only cost (the parked Legacy shell's
show/hide loop, #334) went unmeasured. `make_window(renderer,
stay_in_legacy=True)` keeps the old start, only for tests about the Legacy
shell or a swap out of it.

## The real thumbnail backend

Every other test runs the thumbnail worker on the fake backend (the runner
and tests/conftest.py set `TEDEDIT_THUMBNAIL_BACKEND=fake`).
tests/test_native_thumbnails.py names the Direct3D 9 backend itself: twenty
real cards in the behaviour tier, and in the timing tier an editor's first
start on a cold thumbnail cache, gated on the time to the first real card
and on the GUI thread's longest stall while the cards render. A card counts
as real when its corners hold render_capture's clear colour; the fake
backend's gradient fails that check.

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

## Hung tests

Every pytest run is guarded per test by `tests/hang_guard.py`, which
`tests/conftest.py` registers. A test whose setup, call and teardown
together pass the limit is killed: its stacks go to
`<temp>/tededit-test-hangs/<session>-<pid>.log`, xdist fails that test and
starts a fresh worker, and the summary names it with its log. Under a
single process the run ends at the kill, and the log is the record.

Native runs use the same guard with the runner's own limit,
`NATIVE_HANG_LIMIT_SECONDS` in `tools/run_natives.py` (180 s, about three
times the slowest native test), and its hang files in the run directory.
When the guard writes the Python stacks, the runner first takes a native
dump of the hung process, `py-spy dump --native` if `py-spy` is on PATH,
else a `procdump -ma` minidump, within `NATIVE_DUMP_TIMEOUT_SECONDS`: a GUI
thread blocked inside C++ while holding the GIL (the 2026-11-25 hang, in a
`QDoubleSpinBox` constructor) shows nothing useful in the Python stacks.
procdump asks for its EULA once per machine; accept it by hand first. With
neither tool the HANG line says `native: none (no native dump tool found
...)` and the run goes on. The runner then kills the process, logs
`HANG <node id> after <s> s, stacks: <path>, native: <path>`, fails that
test, and reruns the file without it
and without the tests that already finished, so only the hung test is
lost (at most `MAX_RESUMES_PER_FILE` times per file and tier). Grep the
log for `HANG` to find it. `--stop-on-failure` ends the whole run at the
first NOT GREEN file instead of finishing it. The runner's `--timeout`
(default 3600 s per process) still covers a hang outside any test.

- `TEDEDIT_TEST_TIMEOUT`: the limit in seconds (default 600; 0 turns it off;
  the native runner sets it).
- `@pytest.mark.hang_timeout(seconds)`: one test's own limit.
- `TEDEDIT_TEST_HANG_DIR`: where the logs go.
- `TEDEDIT_TEST_KILL_GRACE_SECONDS`: how long the kill waits after the stack
  dump (default 0.25; the native runner sets a longer one to dump first).

The usual cause is a modal `dialog.exec()` or message box that no timer
answers; the stack shows the `exec` line. `tools/hang_watch.py` covers what
the per-test guard cannot (a hang outside any test, or a run that is only far
too slow): it reports any pytest run older than `--minutes` (default 40),
skipping xdist workers and native runs, and exits 1 at the first one, so it
can sit in the background beside a long session.

## Dead workers

An xdist worker that dies mid-test (a native library's `exit(1)`, a crash, a
failed allocation) shows as `[gwN] node down: Not properly terminated` and a
failure with no traceback, blamed on the test it was running.
`tests/worker_deaths.py` (registered after the hang guard) keeps the
evidence. Each worker's capture files are named files in the hang folder
instead of temporary ones, so they hold the running test's output. When a
worker dies, the run prints its pid, exit code and test at once, and its
summary lists every death. `<session>-deaths.txt` in the same folder holds,
for each death, the exit code with a likely meaning, the test, the free
memory and the end of that test's stdout and stderr. Exit code 1 with low free
memory usually means OpenBLAS gave up on an allocation; `0xC0000005` is an
access violation, whose stack faulthandler prints in the run's own output.
A clean run leaves nothing behind. A run that is itself killed leaves its
small worker files there; nothing sweeps them, since several runs share the
folder at once and none can prove another's files abandoned. Exit codes and
memory are read on Windows only.

The evidence is best effort: if the folder cannot be written, or pytest's
capture internals change, the controller prints one `worker death evidence
not kept` line and the run is otherwise the same as without the plugin. Output
a test holds in its own `capsys` or `capfd` fixture is not kept, since those
fixtures capture into their own temporary files; only the global capture is
moved.

## Nightly

```
py -3.12 tools/run_natives.py --write-evidence --log %TEMP%\tededit-natives\nightly.log
```

Run it with `TEDEDIT_REAL_MAP` set, with the display
awake and nothing else running. No scheduled task is set up for this.
