"""Which native test files (tests/test_native_*.py) the working tree needs to run.

    py -3.12 tools/select_natives.py --explain
    py -3.12 tools/select_natives.py --changed-from origin/master
    py -3.12 tools/run_natives.py --select --log natives.log

Prints the selected native files, one per line (the scope, and with
--explain the reasons, go to stderr). The selection is conservative: when
anything is in doubt it selects every native file. A full run
(tools/run_natives.py without --select, nightly) stays the backstop; a
selected run is always labelled PARTIAL.

Scope (SCOPE): whether a change to the TED-Edit checkout or a
declared external root needs native tests. Machine drift outside those
(registry, drivers, system DLLs, the display) is left to the nightly full
run, which also rebuilds the evidence; the cheaply read machine identity
(Windows build, display driver versions) is in the environment
fingerprint, so a changed machine selects everything.

The TED-Edit checkout ("<root>") includes kernel/. Its files are
its tracked, untracked and ignored files, less EPHEMERAL ones (bytecode,
temporary test files) and a declared root inside it. Only here is the
selection fine-grained:

- a changed Python file selects the native files whose processes executed
  or read it (traced by tools/native_trace, fingerprinted in the evidence);
- any added, deleted or renamed file selects everything, but for documents
  (INERT) and offscreen test files no native process executed or read:
  those select only a native file whose own code listed their folder;
- a changed file that is not Python source selects everything, unless INERT;
- a change to the runner, the selector or the tracer, or to a conftest.py,
  sitecustomize.py, usercustomize.py or .pth file, selects everything.

The external roots (declared_roots): everything outside the trees that
native code is declared to use, fingerprinted whole, traced or not: the
Python installation (sys.base_prefix, sys.prefix), every site-packages
folder (the user site included; numpy.libs and Qt's DLLs with them), the
real map (TEDEDIT_REAL_MAP), the game data (TEDEDIT_GAME, Steam's
libraryfolders.vdf and each library's game folder, as tededit/gamedata.py
finds them), the renderer DLL folder, and the kernel folder.
A root's manifest holds every file under it (relative path, size,
mtime_ns, SHA-256; bytecode skipped) and every folder, by logical path:
linked folders (junctions, mount points, directory symlinks) are followed
and keep their target, a real location is walked once (cycles end), and a
root the walk cannot read or follow whole makes its readers unbounded. Any
difference in any root selects everything: a path added or removed,
another size or link target, or another mtime with other content (hashed
then).

The evidence: ``tools/run_natives.py --write-evidence`` is a full run that
traces every Python process it starts and counts every process (a Windows
job object per started process, waited on until none is active). Before
the first process and again after the last has ended it takes a snapshot
(the environment, each tree's HEAD, index, untracked list and file stats,
each root's manifest); any difference, a file that changes while it is
hashed, or a traced input whose identity differs from its first access
invalidates the evidence. Only a GREEN run from a clean checkout writes it (by
default <git common dir>/tededit-natives/evidence.json). A native file is
"unbounded" (always selected) when a process the job counted left no trace
or no end record, one still ran, the tracer failed, it read a file before
the run wrote it, a traced input vanished, it read under a root that could
not be walked whole, or it read anything outside the trees, the declared
roots and the Windows folder.

Blind spots: a root file whose content changed with its size and mtime_ns
kept; a code path the evidence run did not take (a timing-dependent
branch); what native code reads outside the roots without Python seeing
it (system DLLs, the registry), which is machine scope; an alias outside
both trees and every root (a junction or link elsewhere) that resolves
into a root: a read through it counts as in that root, but retargeting
the alias itself is not seen.
"""

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from collections import Counter
from collections.abc import Mapping
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FORMAT = 4
KIND = "tededit-native-evidence"
SCOPE = ("scope: changes to the TED-Edit checkout and to the declared external roots (Python, "
         "site-packages, the real map, the game data, the renderer DLL). Machine drift (registry, drivers, "
         "system DLLs, the display) is not covered: the nightly full run is the backstop and rebuilds the evidence.")
RUNNER_FILES = ("tools/run_natives.py", "tools/native_results.py", "tools/select_natives.py",
                "tools/native_config_expected.json")
RUNNER_PREFIXES = ("tools/native_trace/",)
ALL_NAMES = ("conftest.py", "sitecustomize.py", "usercustomize.py")
INERT = (re.compile(r"docs/"), re.compile(r"[^/]*\.md$"), re.compile(r".*/[^/]*\.md$"), re.compile(r"packaging/"),
         re.compile(r"instruments/"), re.compile(r"tests/golden/"),
         re.compile(r"(accept|canvas|movement|obstacle_ledger|p3|passability|patchmeg)_[^/]*/"))
OFFSCREEN_TEST = re.compile(r"(?:.*/)?tests/test_[^/]*\.py")
# Untracked or ignored folders of either tree that hold only scratch, with the reason; the
# evidence makes a native file unbounded if it read anything under one.
EPHEMERAL = {
    "__pycache__": "bytecode, derived from the source beside it",
    ".pytest_cache": "pytest's cache; the runner disables it (-p no:cacheprovider)",
    ".automation-state": "agent session state", ".automation-drafts": "agent session state",
}
EPHEMERAL_PATTERN = re.compile(r"\.pytest_tmp.*|\.test-te?mp.*|tmp_pytest")     # test base temps
# The environment fingerprint covers every inherited variable (by a hash of its value, so
# no secret reaches the evidence file) except these, each with its reason:
ENV_VOLATILE = {
    # the runner sets or removes these itself for every process: the caller's value never reaches a test
    "TEDEDIT_NATIVE_RESULTS_DIR": "runner", "TEDEDIT_NATIVE_RUN_TOKEN": "runner",
    "TEDEDIT_NATIVE_TRACE_DIR": "runner", "TEDEDIT_NATIVE_TRACE_LABEL": "runner", "TEDEDIT_NATIVE_CHILD": "runner",
    "TEDEDIT_NATIVE_RENDERER": "runner", "TEDEDIT_NATIVE_COVER_DIR": "runner", "QT_QPA_PLATFORM": "runner",
    "PYTEST_PLUGINS": "runner",
    # shell bookkeeping: the runner starts every process in the checkout's root with its own cwd
    "PWD": "shell", "OLDPWD": "shell", "SHLVL": "shell", "_": "shell", "PROMPT": "shell",
    # whether .pyc files are written: changes no outcome (sys.flags.dont_write_bytecode is excluded too)
    "PYTHONDONTWRITEBYTECODE": "bytecode",
    # terminal and agent session identifiers, new in every session; no TED-Edit or test code reads them
    "WT_SESSION": "session", "WT_PROFILE_ID": "session", "TERM_SESSION_ID": "session",
    "AUTOMATION_SESSION_ID": "session", "AUTOMATION_HOST_SESSION_ID": "session", "AUTOMATION_PID": "session",
    "AUTOMATION_MESSAGING_SOCKET": "session", "AUTOMATION_MESSAGING_TOKEN": "session",
    "AUTOMATION_CHILD_SESSION": "session", "BAGGAGE": "session", "SENTRY-TRACE": "session",
    "CHROME_CRASHPAD_PIPE_NAME": "session",
}
TRACE_DIR = Path(__file__).resolve().with_name("native_trace")
# Where tededit/gamedata.py looks for the game (its DEFAULT_STEAM_ROOT and _GAME_FOLDER).
STEAM_ROOT = Path("C:/Program Files (x86)/Steam")
GAME_FOLDER = Path("steamapps/common/Star Wars Empire at War")
WINDOWS = os.environ.get("SystemRoot", r"C:\Windows")
# Processes a native process may start that run no Python and so leave no trace: the
# console host Windows starts for a CREATE_NO_WINDOW child (the game-template and
# thumbnail workers).
ALLOWED_UNTRACED = (os.path.join(WINDOWS, "System32", "conhost.exe"),)


# --- paths and fingerprints -------------------------------------------------------------

def native_files(root=None):
    return sorted(f"tests/{path.name}" for path in (Path(root or ROOT) / "tests").glob("test_native_*.py"))


# INVARIANT: a case-folded match (_canonical) may only widen a selection. Every
# narrowing decision (exclude, prune, deduplicate, skip a safeguard) takes exact
# evidence: unfolded _exact()/_real() strings, or the same st_dev/st_ino.
def _canonical(raw):
    """A cheap comparable form of a path, case and separators folded: for
    widening decisions only (the invariant above)."""
    return os.path.normcase(os.path.normpath(os.path.abspath(str(raw))))


def _exact(raw):
    """A path as given, absolute and normalised, its case kept."""
    return os.path.normpath(os.path.abspath(str(raw)))


def _real(raw):
    """Where a path resolves, with its case as on disk (never folded)."""
    try:
        return os.path.normpath(os.path.realpath(str(raw)))
    except (OSError, ValueError):
        return _exact(raw)


def _forms(raw):
    """The exact forms of a path: as given and as it resolves."""
    return {_exact(raw), _real(raw)}


def _under(canonical, folders):
    """Whether ``canonical`` or one of its parent folders is in ``folders``."""
    while True:
        if canonical in folders:
            return True
        parent = os.path.dirname(canonical)
        if parent == canonical:
            return False
        canonical = parent


def identity(path):
    """"size mtime_ns inode" of ``path`` now (the tracer's first-access form), or "-"."""
    try:
        stat = os.stat(path)
    except (OSError, ValueError):
        return "-"
    return f"{stat.st_size} {stat.st_mtime_ns} {stat.st_ino}"


def _sha256(path):
    try:
        hasher = hashlib.sha256()
        with open(path, "rb") as handle:
            for block in iter(lambda: handle.read(1 << 20), b""):
                hasher.update(block)
        return hasher.hexdigest()
    except OSError:
        return None


def _stat(path):
    """[size, mtime_ns] of a file now, or None."""
    try:
        stat = os.stat(path)
    except (OSError, ValueError):
        return None
    return [stat.st_size, stat.st_mtime_ns]


class Trees:
    """Fine-grained selection covers paths in the TED-Edit checkout. Those paths become keys like "<root>/tededit/core.py"."""

    def __init__(self, root, kernel=None):
        self.bases = {"<root>": Path(root)}
        if kernel is not None:
            self.bases["<kernel>"] = Path(kernel)
        self._forms = []                 # (exact form, prefix): as given and as resolved, case kept
        for prefix, base in self.bases.items():
            for form in _forms(base):
                self._forms.append((form.rstrip(os.sep), prefix))
        self._forms.sort(key=lambda item: -len(item[0]))
        self._located = {}

    @classmethod
    def of(cls, root, env=None):
        return cls(root, kernel_tree(root, env))

    def locate(self, path):
        """(prefix, relative posix path; "" for the tree itself) or None. A
        path is in a tree only on exact evidence: its unfolded form, as it
        resolves or as given, lies under the tree's (a case-folded match would
        let a sibling such as Repo/ pass for repo/). The resolved form comes
        first, so a key carries the on-disk spelling of what exists (a trace's
        DOCS is the tree's docs); a missing tail keeps its logical spelling."""
        text = str(path)
        if text not in self._located:
            self._located[text] = self._find(_real(text)) or self._find(_exact(text))
        return self._located[text]

    def keys(self, path):
        """Every key of a tree path: as it resolves and as given. An alias in
        a tree (a link) is a dependency on its own entry and on its target, so
        a retargeted link and a changed target are both seen (a union only
        widens). Adding a key only widens, so the logical one is found by a
        case-insensitive match of whole folder names (c:\\repo is the tree
        C:\\Repo); the rest of the path keeps its own spelling."""
        text = str(path)
        found = {self._find(_real(text)), self._find(_exact(text)), self._find_folded(_exact(text))} - {None}
        return {f"{prefix}/{relative}" for prefix, relative in found}

    def _find_folded(self, form):
        """_find with each folder name of the tree compared case-folded: for
        decisions that add a key, never for ones that leave something out."""
        parts = form.rstrip(os.sep).split(os.sep)
        for base, prefix in self._forms:
            names = base.split(os.sep)
            if len(parts) >= len(names) and \
                    [part.casefold() for part in parts[:len(names)]] == [name.casefold() for name in names]:
                return prefix, "/".join(parts[len(names):])
        return None

    def _find(self, form):
        for base, prefix in self._forms:
            if form == base:
                return prefix, ""
            if form.startswith(base + os.sep):
                return prefix, form[len(base) + 1:].replace(os.sep, "/")
        return None

    def key(self, path):
        found = self.locate(path)
        if found:
            return f"{found[0]}/{found[1]}"
        return os.path.abspath(str(path)).replace(os.sep, "/")

    def unkey(self, name):
        prefix, slash, rest = name.partition("/")
        if slash and prefix in self.bases:
            return self.bases[prefix] / rest
        return Path(name)


def fingerprint(path, trees, cache=None):
    """[size, mtime_ns, sha256, where it resolves (a key)] of a file, or None.
    ``cache`` ({(size, mtime, inode): sha256}) spares hashing one file twice
    within one assembly or selection."""
    try:
        stat = os.stat(path)
        if not os.path.isfile(path):
            return None
    except (OSError, ValueError):
        return None
    marker = (stat.st_size, stat.st_mtime_ns, stat.st_ino)
    digest = None if cache is None else cache.get(marker)
    if digest is None:
        digest = _sha256(path)
        if digest is None:
            return None
        if cache is not None:
            cache[marker] = digest
    return [stat.st_size, stat.st_mtime_ns, digest, trees.key(os.path.realpath(path))]


def same_file(recorded, current):
    """The same size, content and resolved location."""
    if current is None or recorded is None or len(recorded) != 4:
        return False
    return recorded[0] == current[0] and recorded[2] == current[2] and recorded[3] == current[3]


def ephemeral(relative):
    """Whether a tree path (untracked or ignored) is scratch (EPHEMERAL)."""
    parts = relative.rstrip("/").split("/")
    return relative.endswith(".pyc") or any(part in EPHEMERAL or EPHEMERAL_PATTERN.fullmatch(part) for part in parts)


def _walk(folder, prefix="", skip=frozenset(), drop=None):
    """{relative path: [size, mtime_ns]} of every file under ``folder`` and
    {relative + "/": [-1, 0]} for every folder, by logical path. A linked
    folder (junction, mount point, directory symlink) is followed and its
    contents recorded under the link's path: [-1, 0, "link <target>"]. A
    folder whose real location was already walked (a cycle, or two paths to
    one place) is recorded with "walked at <real path>" and not entered
    again. Anything that cannot be read or followed (access denied, a
    dangling link): [-2, 0, why] (see unwalkable()). Paths whose canonical
    form is in ``skip`` and names ``drop(relative)`` accepts are left out."""
    table, stack = {}, [(prefix, str(folder), _real(folder))]
    try:
        walked = {_folder_identity(folder)}
    except OSError as error:                         # a provider failing on the root itself
        table[prefix + "/" if prefix else "/"] = [-2, 0, f"unreadable root folder: {error.strerror or error}"]
        return table
    while stack:
        relative, current, real_current = stack.pop()
        try:
            entries = sorted(os.scandir(current), key=lambda entry: entry.name, reverse=True)
        except OSError as error:                     # a dangling junction surfaces here
            key = relative + "/" if relative else "/"
            table[key] = [-2, 0, f"unreadable folder: {error.strerror}", *table.get(key, [])[2:3]]
            continue
        for entry in entries:
            name = f"{relative}/{entry.name}" if relative else entry.name
            if (drop is not None and drop(name)) or \
                    (skip and (os.path.join(real_current, entry.name) in skip or _exact(entry.path) in skip)):
                continue
            try:
                linked = entry.is_symlink() or entry.is_junction()
                if linked and not os.path.exists(entry.path):
                    folder_like = entry.is_junction() or entry.is_dir(follow_symlinks=False)
                    table[name + "/" if folder_like else name] = [-2, 0, f"dangling link {os.readlink(entry.path)}"]
                    continue
                if entry.is_dir(follow_symlinks=False) or (linked and os.path.isdir(entry.path)):
                    record = [-1, 0, f"link {os.readlink(entry.path)}"] if linked else [-1, 0]
                    real = _folder_identity(entry.path)
                    if real in walked:                  # a cycle, or a place already walked
                        table[name + "/"] = record + [f"walked at {Path(os.path.realpath(entry.path)).as_posix()}"]
                        continue
                    walked.add(real)
                    table[name + "/"] = record
                    stack.append((name, entry.path,
                                  _real(entry.path) if linked else os.path.join(real_current, entry.name)))
                    continue
                stat = entry.stat()
            except OSError as error:
                table[name] = [-2, 0, f"unreadable: {error.strerror}"]
                continue
            table[name] = [stat.st_size, stat.st_mtime_ns]
    return table


def _folder_identity(path):
    """What makes two folders the same place: the volume and file index (not
    a case-folded path: a case-sensitive folder may hold both A and a), or,
    where a provider reports no index, the unfolded real path."""
    stat = os.stat(path)
    if stat.st_ino:
        return ("file", stat.st_dev, stat.st_ino)
    return ("path", os.path.realpath(str(path)))


def unwalkable(table):
    """The entries of a walk that could not be read or followed."""
    return sorted(name for name, entry in table.items() if entry[0] == -2)


def _bytecode(relative):
    name = relative.rsplit("/", 1)[-1]
    return name == "__pycache__" or name.endswith(".pyc")


def walk_root(path, skip=frozenset()):
    """A root's manifest without hashes: {"kind": "dir" | "file" | "missing",
    "files": {relative: [size, mtime_ns]}} (bytecode left out)."""
    path = Path(path)
    if os.path.isdir(path):
        return {"kind": "dir", "files": _walk(path, skip=skip, drop=_bytecode)}
    found = _stat(path)
    if found is None:
        return {"kind": "missing", "files": {}}
    return {"kind": "file", "files": {"": found}}


def hash_table(base, table):
    """(table with SHA-256 appended to each file, [paths that changed while
    hashed or could not be read]). A file is re-read after hashing: its size
    and mtime must still be the ones the walk recorded."""
    hashed, changed = {}, []
    for relative, entry in sorted(table.items()):
        if entry[0] < 0:
            hashed[relative] = list(entry)
            continue
        path = os.path.join(str(base), relative) if relative else str(base)
        digest = _sha256(path)
        if digest is None or _stat(path) != entry[:2]:
            changed.append(path.replace(os.sep, "/"))
            continue
        hashed[relative] = [entry[0], entry[1], digest]
    return hashed, changed


def table_changes(recorded, current, base, limit=None):
    """[relative paths that differ] between a hashed ``recorded`` table and a
    ``current`` walk: added, removed, another size, or another mtime with
    other content (hashed now)."""
    found = []
    for relative in sorted(set(recorded) | set(current)):
        old, new = recorded.get(relative), current.get(relative)
        if old is None or new is None:
            found.append((relative, "added" if old is None else "deleted"))
        elif old[0] < 0 or new[0] < 0 or old[0] != new[0]:
            if old[:2] != new[:2] or old[2:] != new[2:]:
                found.append((relative, "modified"))
        elif old[1] != new[1]:
            path = os.path.join(str(base), relative) if relative else str(base)
            if len(old) < 3 or _sha256(path) != old[2]:
                found.append((relative, "modified"))
        if limit and len(found) >= limit:
            break
    return found


# --- the trees and the roots ----------------------------------------------------------------

def kernel_folder(root: str | Path, env: Mapping[str, str] | None = None) -> Path:
    """The kernel folder as tededit/kernel.py finds it: TEDEDIT_FORMAT_DIR, else <root>/kernel."""
    env = os.environ if env is None else env
    configured = env.get("TEDEDIT_FORMAT_DIR")
    return Path(configured).expanduser() if configured else Path(root) / "kernel"


def kernel_tree(root, env=None):
    """The the configured source folder holding the kernel, or None (missing, not in
    git, or in the TED-Edit tree, whose own selection then covers it)."""
    folder: Path = kernel_folder(root, env)
    if not folder.is_dir():
        return None
    try:
        top = Path(_git(folder, "rev-parse", "--show-toplevel").strip())
    except (OSError, subprocess.CalledProcessError, ValueError):
        return None
    if _real(top) == _real(root):
        return None
    return top


def declared_roots(root, env=None):
    """{name: path} of the external roots (module docstring); one inside
    another is left out."""
    import site
    env = os.environ if env is None else env
    roots = {"python": Path(sys.base_prefix)}
    if _real(sys.prefix) != _real(sys.base_prefix):
        roots["prefix"] = Path(sys.prefix)
    for folder in [*site.getsitepackages(), site.getusersitepackages()]:
        roots[f"site-packages {Path(folder).as_posix()}"] = Path(folder)
    if env.get("TEDEDIT_REAL_MAP"):
        roots["real map"] = Path(env["TEDEDIT_REAL_MAP"]).expanduser()
    if env.get("TEDEDIT_GAME"):
        roots["game TEDEDIT_GAME"] = Path(env["TEDEDIT_GAME"]).expanduser()
    vdf = STEAM_ROOT / "steamapps" / "libraryfolders.vdf"
    roots["steam libraries"] = vdf
    libraries = [STEAM_ROOT]
    if vdf.is_file():
        text = vdf.read_text(encoding="utf-8", errors="replace")
        libraries += [Path(path.replace("\\\\", "\\")) for path in
                      re.findall(r'"(?:path|\d+)"\s*"([^"\r\n]+)"', text, re.I)]
    for library in libraries:
        # gamedata.py's pattern also matches the file's numbered app entries: relative
        # "libraries" it resolves against the process's folder, the checkout
        roots[f"game {library.as_posix()}"] = (library if library.is_absolute() else Path(root) / library) \
            / GAME_FOLDER
    roots["renderer DLL"] = Path(root) / "tededit" / "native"
    kernel_location: Path = kernel_folder(root, env)
    is_kernel_in_root: bool = _under(_real(kernel_location), {_real(root)})
    if kernel_tree(root, env) is None and not is_kernel_in_root:
        roots["kernel"] = kernel_location
    kept, forms = {}, {}
    for name, path in roots.items():
        form = _real(path)                              # exact: folding may not merge or prune roots
        if form not in forms.values():                  # site-packages can be the prefix itself
            kept[name], forms[name] = path, form
    return {name: path for name, path in kept.items()
            if not any(other != name and _under(forms[name], {forms[other]}) for other in kept)}


def tree_others(base, skip=frozenset(), inside=frozenset()):
    """{relative: [size, mtime_ns]} of a tree's untracked and ignored files and
    folders, less EPHEMERAL ones, ``skip`` and anything under ``inside`` (a
    declared root in the tree)."""
    real_base = _real(base)

    def drop(relative):
        form = os.path.normpath(os.path.join(real_base, relative))        # exact: may only narrow on it
        return ephemeral(relative) or _under(form, inside)
    table = {}
    for flags in (("--others", "--exclude-standard"), ("--others", "--ignored", "--exclude-standard")):
        for relative in _git(base, "ls-files", "-z", "--directory", *flags).split("\0"):
            if not relative or drop(relative) or _forms(os.path.join(str(base), relative)) & skip:
                continue
            full = os.path.join(str(base), relative)
            if relative.endswith("/"):
                table[relative] = [-1, 0]
                table.update(_walk(full, relative.rstrip("/"), skip, drop))
            else:
                table[relative] = _stat(full) or [-2, 0]
    return table


def tree_state(base, skip=frozenset(), inside=frozenset()):
    """One tree for a snapshot: HEAD, the index, the stats of its tracked
    files, its untracked files and its other (untracked and ignored) files."""
    entries = manifest(base)
    untracked = sorted(path for path in _git(base, "ls-files", "-z", "--others", "--exclude-standard").split("\0")
                       if path)
    return {"path": Path(base).as_posix(), "head": _git(base, "rev-parse", "HEAD").strip(), "manifest": entries,
            "tracked": {path: _stat(os.path.join(str(base), path)) for path in entries},
            "untracked": untracked, "others": tree_others(base, skip, inside)}


def snapshot(root, env=None, excluded=()):
    """What the evidence describes, without hashes: the environment, both
    trees and every root's manifest. ``excluded``: the run's own artifacts."""
    root = Path(root).resolve()
    trees = Trees.of(root, env)
    roots = declared_roots(root, env)
    skip = {form for path in excluded for form in _forms(path)}
    inside = {form for path in roots.values() if trees.locate(path) for form in _forms(path)}
    return {"environment": environment_fingerprint(env),
            "trees": {prefix: tree_state(base, skip, inside) for prefix, base in trees.bases.items()},
            "roots": {name: dict(path=Path(path).as_posix(), **walk_root(path, skip)) for name, path in roots.items()}}


def compare_snapshots(before, after, limit=4):
    """What changed between two snapshots, as readable lines ([] when nothing)."""
    lines = []
    if before["environment"] != after["environment"]:
        lines.append("the environment")
    for prefix in sorted(set(before["trees"]) | set(after["trees"])):
        old, new = before["trees"].get(prefix), after["trees"].get(prefix)
        if old is None or new is None:
            lines.append(f"{prefix} {'appeared' if old is None else 'disappeared'}")
            continue
        for part in ("path", "head", "manifest", "tracked", "untracked", "others"):
            if old[part] != new[part]:
                if isinstance(old[part], dict):
                    names = sorted(name for name in set(old[part]) | set(new[part])
                                   if old[part].get(name) != new[part].get(name))
                    lines.append(f"{prefix} {part}: {', '.join(names[:limit])}")
                else:
                    lines.append(f"{prefix} {part}")
    for name in sorted(set(before["roots"]) | set(after["roots"])):
        old, new = before["roots"].get(name), after["roots"].get(name)
        if old != new:
            if old is None or new is None or old["kind"] != new["kind"]:
                lines.append(f"root {name}")
                continue
            names = sorted(path for path in set(old["files"]) | set(new["files"])
                           if old["files"].get(path) != new["files"].get(path))
            lines.append(f"root {name}: {', '.join(names[:limit])}")
    return lines


# --- the environment ----------------------------------------------------------------------

def machine_identity():
    """The Windows build and the display drivers (description and version from
    the display adapter class key): a changed machine selects everything."""
    import platform
    identity_ = {"platform": platform.platform(), "machine": platform.machine()}
    if sys.platform == "win32":
        version = sys.getwindowsversion()
        identity_["windows"] = [version.major, version.minor, version.build, version.service_pack]
        drivers = []
        try:
            import winreg
            base = r"SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}"
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, base) as adapters:
                index = 0
                while True:
                    try:
                        name = winreg.EnumKey(adapters, index)
                    except OSError:
                        break
                    index += 1
                    try:
                        with winreg.OpenKey(adapters, name) as adapter:
                            values = [winreg.QueryValueEx(adapter, value)[0] for value in ("DriverDesc", "DriverVersion")]
                    except OSError:
                        continue
                    drivers.append(" ".join(str(value) for value in values))
        except OSError as error:
            drivers.append(f"unreadable: {error}")
        identity_["display_drivers"] = sorted(drivers)
    return identity_


def environment_fingerprint(env=None):
    """What outside the trees and roots decides how a native process runs:
    the interpreter, its flags, the distributions, the .pth files, a hash of
    each inherited variable except those in ENV_VOLATILE (each with its
    reason) and the machine identity."""
    import importlib.metadata
    import site
    env = os.environ if env is None else env
    variables = {name.upper(): hashlib.sha256(value.encode("utf-8", "surrogatepass")).hexdigest()[:16]
                 for name, value in sorted(env.items()) if name.upper() not in ENV_VOLATILE}
    distributions = sorted({f"{dist.metadata['Name']}=={dist.version}" for dist in importlib.metadata.distributions()},
                           key=str.lower)
    pth = {}
    for folder in [*site.getsitepackages(), site.getusersitepackages()]:
        for path in sorted(Path(folder).glob("*.pth")) if Path(folder).is_dir() else ():
            pth[path.as_posix()] = _sha256(path)
    flags = {name: getattr(sys.flags, name) for name in type(sys.flags).__match_args__
             if name != "dont_write_bytecode"}
    return {"executable": Path(sys.executable).as_posix(), "version": sys.version, "flags": flags,
            "distributions": distributions, "pth": pth, "variables": variables, "machine": machine_identity()}


# --- git ------------------------------------------------------------------------------------

def _git(root, *args):
    return subprocess.run(["git", "-c", "core.quotepath=off", "-C", str(root), *args], check=True,
                          capture_output=True, text=True, encoding="utf-8").stdout


def manifest(root):
    """{path: "mode sha"} of the index (a conflicted path: "conflict")."""
    entries = {}
    for entry in _git(root, "ls-files", "-s", "-z").split("\0"):
        if not entry:
            continue
        info, path = entry.split("\t", 1)
        mode, sha, stage = info.split()
        entries[path] = f"{mode} {sha}" if stage == "0" else "conflict"
    return entries


def clean_checkout(root):
    """Problems that keep the checkout from being exactly its HEAD, or []."""
    status = _git(root, "status", "--porcelain=v1", "--untracked-files=all", "-z")
    paths = [entry[3:] for entry in status.split("\0") if entry]
    return [f"the checkout {Path(root).as_posix()} is not clean ({len(paths)} paths, e.g. {paths[:3]})"] if paths \
        else []


def tree_changes(base, recorded, changed_from=None, inside=frozenset(), skip=frozenset()):
    """{relative: "added" | "deleted" | "modified"} between the evidence's
    ``recorded`` tree and the tree now: the index, unstaged changes, what
    changed since ``changed_from``'s merge base, and the untracked and
    ignored files (by their recorded hashes)."""
    current = manifest(base)
    found = {}
    for path in set(recorded["manifest"]) | set(current):
        if recorded["manifest"].get(path) != current.get(path):
            found[path] = "added" if path not in recorded["manifest"] else "deleted" if path not in current \
                else "modified"
    dirty = [path for path in _git(base, "diff", "--name-only", "--no-renames", "-z").split("\0") if path]
    if changed_from:
        merge = _git(base, "merge-base", changed_from, "HEAD").split()[0]
        dirty += [path for path in _git(base, "diff", "--name-only", "--no-renames", "-z", merge).split("\0") if path]
    for path in dirty:
        exists = (Path(base) / path).exists()
        found[path] = "deleted" if not exists else "added" if path not in recorded["manifest"] else "modified"
    for path, status in table_changes(recorded["others"], tree_others(base, skip, inside), base):
        found.setdefault(path, status)
    return found


def inert(path):
    return any(rule.match(path) for rule in INERT)


def classify(prefix, path, status, traced=frozenset()):
    """("all", reason), ("self", None) for a changed native file, ("listers",
    None) for an added or deleted document or offscreen test (selects the
    native files that listed its folder), ("none", None) for a change only
    fingerprints can judge. ``traced``: the keys any native process
    executed or read."""
    # git spells a path as its index does: the tests that can only widen (to everything,
    # or to the native file itself) compare case-folded; the ones that narrow stay exact.
    name = path.rstrip("/").rsplit("/", 1)[-1]
    shown = f"{prefix}/{path}"
    folded = path.casefold()
    if prefix == "<root>" and (folded in RUNNER_FILES or folded.startswith(RUNNER_PREFIXES)):
        return "all", f"{shown} is the runner, the selector or the tracer"
    if name.casefold() in ALL_NAMES or name.casefold().endswith(".pth"):
        return "all", f"{shown} configures every process ({status})"
    if status in ("added", "deleted"):
        if inert(path):
            return "listers", None
        native = prefix == "<root>" and folded.startswith("tests/test_native_")
        if OFFSCREEN_TEST.fullmatch(path) and not native and \
                shown.casefold() not in {key.casefold() for key in traced}:
            return "listers", None
        return "all", f"{shown} was {status}: the tree's file set changed"
    if not name.endswith(".py"):
        return ("none", None) if inert(path) else ("all", f"{shown} is not Python source ({status})")
    if prefix == "<root>" and folded.startswith("tests/test_native_") and "/" not in path[len("tests/"):]:
        return "self", None
    return "none", None


# --- evidence ---------------------------------------------------------------------------------

def default_evidence(root=None):
    common = _git(root or ROOT, "rev-parse", "--path-format=absolute", "--git-common-dir").strip()
    return Path(common) / "tededit-natives" / "evidence.json"


def read_trace(path):
    """One tools/native_trace/sitecustomize.py trace file: X, R and D as {path:
    {first-access identities}}, L as {(lister, folder): {"1" or "-"}}, W, M
    and I as sets, the headers, tracer errors and normal exits."""
    trace = {"X": {}, "R": {}, "D": {}, "L": {}, "W": set(), "M": set(), "I": set(), "S": set()}
    trace.update(E=[], header=None, label=None, headers=[], exits=0)
    for line in path.read_text(encoding="utf-8", errors="surrogateescape").splitlines():
        kind, _, value = line.partition("\t")
        if kind == "H":
            ids, _, label = value.partition("\t")
            trace["header"], trace["label"] = ids, label
            trace["headers"].append((ids, label))        # a reused pid appends a second process's lines
        elif kind in ("X", "R", "D"):
            target, _, seen = value.rpartition("\t")
            if not target:                                  # no identity column: unusable
                trace["E"].append(f"{kind} line without an identity: {value[:80]}")
                continue
            trace[kind].setdefault(target, set()).add(seen)
        elif kind == "L":
            lister, _, rest = value.partition("\t")
            folder, _, exists = rest.rpartition("\t")
            if not folder:
                trace["E"].append(f"L line without an existence flag: {value[:80]}")
                continue
            trace["L"].setdefault((lister, folder), set()).add(exists)
        elif kind == "E":
            trace["E"].append(value)
        elif kind == "Z":
            trace["exits"] += 1
        elif kind in trace and kind != "A":
            trace[kind].add(value)
    return trace


def untraced(name, census, traces):
    """Why the processes of one started process (``census``: Census.result())
    are not all accounted for by ``traces`` [(path, read_trace())], or []:
    every process the job held must have ended before the evidence was
    assembled (the job empty, an end record for each: the job's exit
    notification or the tracer's own exit line) and, but for console hosts,
    left a trace."""
    if not census:
        return [f"{name}: no process census (no job object)"]
    processes = census["processes"]
    if census["total"] != len(processes):
        return [f"{name}: the job held {census['total']} processes but reported {len(processes)}"]
    if census.get("active", 1) != 0:
        return [f"{name}: {census.get('active')} processes still ran when the run ended"]
    # Windows reuses process ids: one id can name several processes of a job (each
    # traced process then appended its own header to the same trace file).
    traced = Counter(ids.split()[0] for _, trace in traces for ids, _ in trace["headers"] if ids.split())
    ended = Counter(str(pid) for pid in census.get("exited", ()))
    for _, trace in traces:
        for ids, _ in trace["headers"][:trace["exits"]]:
            ended[ids.split()[0]] += 1
    problems = []
    for pid, image in processes:
        if ended[str(pid)] > 0:
            ended[str(pid)] -= 1
        else:
            problems.append(f"{name}: process {pid} ({image or 'image unknown'}) has no end record")
        if image is not None and _real(image) in {_real(path) for path in ALLOWED_UNTRACED}:
            continue
        if traced[str(pid)] > 0:
            traced[str(pid)] -= 1
            continue
        problems.append(f"{name}: process {pid} ({image or 'image unknown'}) left no trace")
    return problems


def _mtime(seen):
    return int(seen.split()[1])


EMPTY_SNAPSHOT = {"environment": {}, "trees": {}, "roots": {}}


def assemble(processes, root, state=None, excluded=(), run=None, seconds=None, started_ns=0):
    """The evidence dict from a GREEN full run's traced processes:
    ``processes`` is [(native file, trace folder, Census.result())];
    ``state``: the snapshot taken after the run (snapshot()); ``excluded``:
    the run's own artifacts (results and trace folder, log, output logs,
    evidence file), the only paths that never count; ``started_ns``: when
    the run began (time.time_ns()). The evidence's "invalid" list says why
    it must not be used (an input changed during the run); a native file's
    "unbounded" list why it is always selected."""
    state = state or EMPTY_SNAPSHOT
    kernel = state["trees"].get("<kernel>")
    trees = Trees(root, Path(kernel["path"]) if kernel else None)
    canonical = {}

    def canon(raw):
        if raw not in canonical:
            canonical[raw] = _canonical(raw)
        return canonical[raw]

    # Every set that can narrow (leave a read out, accept it as covered) holds exact,
    # unfolded forms; only the partial-root rule, which widens, uses folded ones.
    outside = {form for path in excluded for form in _forms(path)}
    # The null device (subprocess.DEVNULL opens it read-write) has no content to depend on.
    null_device = {os.devnull, _exact(os.devnull)}
    tracked = {os.path.normpath(os.path.join(base, path)) for prefix, tree in state["trees"].items()
               for base in _forms(trees.bases[prefix]) for path in tree["manifest"]}
    # Git spells a tracked path as its index does, which may not be the disk's: being
    # tracked keeps a read from counting as a run output, so that test folds (widens).
    tracked_folded = {canon(path) for path in tracked}
    root_folders = {form for entry in state["roots"].values() if entry["kind"] != "file" for form in _forms(entry["path"])}
    root_files = {form for entry in state["roots"].values() if entry["kind"] == "file" for form in _forms(entry["path"])}
    machine = _forms(WINDOWS)
    # A root whose walk could not read or follow something (a dangling link, access
    # denied) does not cover its readers: what they read there may be unrecorded.
    partial_roots = {form: f"{name}: {unwalkable(entry['files'])[0]}"
                     for name, entry in state["roots"].items() if unwalkable(entry["files"])
                     for form in (canon(entry["path"]), canon(os.path.realpath(entry["path"])))}
    by_native, produced, created = {}, set(), set()
    for native, folder, census in processes:
        entry = by_native.setdefault(native, {"traces": [], "unbounded": []})
        traces = [(path, read_trace(path)) for path in sorted(Path(folder).glob("*.trace"))]
        entry["unbounded"] += untraced(Path(folder).name, census, traces)
        for path, trace in traces:
            if not trace["headers"]:
                entry["unbounded"].append(f"{path.name}: no header")
            for _, label in trace["headers"]:
                if label != native:
                    entry["unbounded"].append(f"{path.name}: labelled {label!r}")
            for error in trace["E"]:
                entry["unbounded"].append(f"{path.name}: tracer error {error}")
            entry["traces"].append(trace)
            produced |= {_exact(raw) for raw in trace["W"]}
            created |= {_exact(raw) for raw in trace["M"]}

    def generated(form):
        """Made during the run: inside a folder the run created, or (not
        tracked) a file it wrote."""
        return canon(form) not in tracked_folded and (_under(form, created) or form in produced)

    def in_root(form):
        return form in root_files or _under(form, root_folders)

    invalid, paths, natives, hashes = [], {}, {}, {}
    for native, entry in sorted(by_native.items()):
        accessed, listed = {}, set()
        for trace in entry["traces"]:
            for kind in ("X", "R", "D"):
                for raw, seen in trace[kind].items():
                    accessed.setdefault(raw, set()).update(seen)
            for (lister, raw), seen in trace["L"].items():
                if lister in ("code", "import"):
                    accessed.setdefault((lister, raw), set()).update(seen)
        unbounded, files = list(entry["unbounded"]), set()
        for item, seen in accessed.items():
            lister, raw = item if isinstance(item, tuple) else (None, item)
            form = _exact(raw)
            if form.endswith(".pyc") or f"{os.sep}__pycache__{os.sep}" in form or _under(form, outside) \
                    or form in null_device:
                continue
            if generated(form):
                if (lister is None and not _under(form, created) and form in produced
                        and any(item != "-" and _mtime(item) < started_ns for item in seen)):
                    unbounded.append(f"{trees.key(raw)}: read as it was before the run, then written")
                continue
            # A root governs what lies in it, by the path as recorded or as it resolves,
            # even inside a tree (the renderer DLL folder): a partial root bounds no reader.
            forms = {form, _real(raw)}
            rooted = any(in_root(each) for each in forms)              # exact: it may waive the safeguard
            folded = {canon(each) for each in forms}                   # folded: it only widens
            for base, problem in partial_roots.items():
                if any(_under(each, {base}) for each in folded):
                    unbounded.append(f"{trees.key(raw)}: in a root that could not be walked whole ({problem})")
                    break
            # Every spelling of the path counts, as given (in any case) and as it resolves
            # (Trees.keys), before a root is considered: a root only widens, so a path with
            # a tree key (an in-tree link into the Python root) stays tree-tracked as well.
            names = trees.keys(raw)
            if not names:
                if not rooted and not any(_under(each, machine) for each in forms):
                    what = "listed" if lister else "missing when read" if seen == {"-"} else "read"
                    unbounded.append(f"{trees.key(raw)}: {what} outside the trees and the declared roots")
                continue
            if any(ephemeral(name.partition("/")[2]) for name in names) and not forms & tracked:
                unbounded.append(f"{trees.key(raw)}: read under an ephemeral folder")
                continue
            if lister is not None:
                if lister == "code" and "-" not in seen:
                    listed |= names
                continue
            if seen == {"-"}:
                continue                         # an added file anywhere in a tree selects everything
            now = identity(raw)
            if now == "-":
                unbounded.append(f"{trees.key(raw)}: read, then gone by the end of the run")
                continue
            if any(item not in ("-", now) for item in seen):
                invalid.append(f"{trees.key(raw)} changed during the run ({sorted(seen)[0]} -> {now})")
                continue
            if os.path.isfile(raw):
                files |= names
        for name in files:                       # fingerprinted as selection will: by key
            if name not in paths:
                path = trees.unkey(name)
                found = fingerprint(path, trees, hashes)
                if found is not None and _stat(path) != found[:2]:
                    invalid.append(f"{name} changed while it was hashed")
                paths[name] = found
        unbounded += [f"{name}: could not be fingerprinted" for name in sorted(files) if paths[name] is None]
        natives[native] = {
            "unbounded": unbounded, "processes": sum(len(trace["headers"]) for trace in entry["traces"]),
            "files": sorted(files), "listed": sorted(listed),
            "seconds": (seconds or {}).get(native, {})}
    evidence_trees = {}
    for prefix, tree in state["trees"].items():
        others, changed = hash_table(trees.bases[prefix], tree["others"])
        invalid += [f"{path} changed while it was hashed" for path in changed]
        evidence_trees[prefix] = {"path": tree["path"], "head": tree["head"], "manifest": tree["manifest"],
                                  "others": others}
    roots = {}
    for name, entry in state["roots"].items():
        table, changed = hash_table(entry["path"], entry["files"])
        invalid += [f"{path} changed while it was hashed" for path in changed]
        roots[name] = {"path": entry["path"], "kind": entry["kind"], "files": table}
    return {"format": FORMAT, "kind": KIND, "created": time.strftime("%Y-%m-%d %H:%M:%S"),
            "run": run or {}, "environment": state["environment"], "trees": evidence_trees, "roots": roots,
            "paths": paths, "natives": natives, "invalid": sorted(set(invalid)),
            "excluded": sorted({Path(os.path.abspath(str(path))).as_posix() for path in excluded})}


def write_evidence(evidence, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".partial")
    temporary.write_text(json.dumps(evidence, indent=0, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    os.replace(temporary, path)


def load_evidence(path):
    """(evidence, None) or (None, why it cannot be used)."""
    try:
        evidence = json.loads(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None, f"no evidence at {path} (tools/run_natives.py --write-evidence)"
    except (OSError, ValueError) as error:
        return None, f"the evidence {path} is unreadable: {error}"
    if not isinstance(evidence, dict) or evidence.get("kind") != KIND or evidence.get("format") != FORMAT:
        return None, f"the evidence {path} is not format {FORMAT} evidence"
    run = evidence.get("run")
    if not isinstance(run, dict) or run.get("verdict") != "GREEN":
        return None, "the evidence is not from a GREEN full run"
    for name, kind in (("trees", dict), ("roots", dict), ("paths", dict), ("natives", dict),
                       ("environment", dict), ("invalid", list), ("excluded", list)):
        if not isinstance(evidence.get(name), kind):
            return None, f"the evidence has no {name}"
    if evidence["invalid"]:
        return None, f"the evidence is invalid: {evidence['invalid'][0]}"
    if "<root>" not in evidence["trees"] or not evidence["roots"]:
        return None, "the evidence has no TED-Edit tree or no roots"
    for prefix, tree in evidence["trees"].items():
        if not isinstance(tree, dict) or not all(isinstance(tree.get(name), dict) for name in ("manifest", "others")):
            return None, f"the evidence for the tree {prefix} is incomplete"
    for name, root in evidence["roots"].items():
        if not isinstance(root, dict) or not isinstance(root.get("files"), dict) or "kind" not in root:
            return None, f"the evidence for the root {name} is incomplete"
    for native, entry in evidence["natives"].items():
        if not isinstance(entry, dict) or not all(isinstance(entry.get(name), list) for name in
                                                  ("unbounded", "files", "listed")):
            return None, f"the evidence for {native} is incomplete"
        if any(name not in evidence["paths"] for name in entry["files"]):
            return None, f"the evidence for {native} names a file it does not fingerprint"
    if sorted(evidence["natives"]) != sorted(run.get("natives", ())):
        return None, "the evidence does not cover exactly the run's native files"
    return evidence, None


# --- selection ----------------------------------------------------------------------------------

class Selection:
    """``files``: the selected native files; ``everything``: why every file
    is selected ([] when the selection is narrower); ``reasons``: {native:
    [why]}; ``natives``: every native file; ``evidence``: the evidence used."""

    def __init__(self, natives):
        self.natives, self.everything, self.reasons, self.evidence = list(natives), [], {}, None

    def all(self, reason):
        self.everything.append(reason)

    def add(self, native, reason):
        self.reasons.setdefault(native, []).append(reason)

    @property
    def files(self):
        if self.everything:
            return list(self.natives)
        return sorted(native for native in self.reasons if native in self.natives)

    def seconds(self, files):
        """The evidence run's seconds for ``files`` (None when unknown)."""
        if self.evidence is None:
            return None
        total = 0.0
        for native in files:
            spent = self.evidence["natives"].get(native, {}).get("seconds") or {}
            if not spent:
                return None
            total += sum(spent.values())
        return total


def select(evidence_path=None, changed_from=None, root=None, env=None):
    """The Selection for the working tree at ``root`` (module docstring)."""
    root = Path(root or ROOT).resolve()
    selection = Selection(native_files(root))
    try:
        _select(selection, Path(evidence_path) if evidence_path else default_evidence(root), changed_from, root, env)
    except Exception as error:                      # in doubt: everything
        selection.all(f"the selector failed: {type(error).__name__}: {error}")
    return selection


def _environment_differences(expected, actual):
    detail = []
    for name in sorted(name for name in set(expected) | set(actual) if expected.get(name) != actual.get(name)):
        left, right = expected.get(name), actual.get(name)
        if isinstance(left, dict) and isinstance(right, dict):
            inner = sorted(k for k in set(left) | set(right) if left.get(k) != right.get(k))
            detail.append(f"{name} ({', '.join(inner[:4])})")
        elif isinstance(left, list) and isinstance(right, list):
            detail.append(f"{name} ({', '.join(sorted(set(left) ^ set(right))[:4])})")
        else:
            detail.append(name)
    return detail


def _select(selection, evidence_path, changed_from, root, env):
    evidence, problem = load_evidence(evidence_path)
    if problem:
        selection.all(problem)
        return
    selection.evidence = evidence
    detail = _environment_differences(evidence["environment"], environment_fingerprint(env))
    if detail:
        selection.all(f"the environment differs from the evidence run's: {'; '.join(detail)}")
        return
    trees = Trees.of(root, env)
    recorded = {prefix: _real(tree["path"]) for prefix, tree in evidence["trees"].items()}
    if recorded != {prefix: _real(base) for prefix, base in trees.bases.items()}:
        selection.all(f"the trees differ from the evidence run's: {sorted(recorded)} -> {sorted(trees.bases)}")
        return
    roots = declared_roots(root, env)
    if {name: _real(path) for name, path in roots.items()} != \
            {name: _real(entry["path"]) for name, entry in evidence["roots"].items()}:
        selection.all(f"the declared roots differ from the evidence run's: "
                      f"{sorted(set(roots) ^ set(evidence['roots']))[:4] or 'their locations'}")
        return
    # The evidence run's own artifacts (its log, results folder, output logs, the
    # evidence file) are skipped exactly as the run skipped them; nothing else is.
    skip = {form for path in [*evidence["excluded"], evidence_path] for form in _forms(path)}
    for name, path in sorted(roots.items()):
        recorded_root = evidence["roots"][name]
        current = walk_root(path, skip)
        if current["kind"] != recorded_root["kind"]:
            selection.all(f"the root {name} is now {current['kind']} (was {recorded_root['kind']})")
            continue
        changed = table_changes(recorded_root["files"], current["files"], path, limit=4)
        if changed:
            shown = ", ".join(f"{relative or Path(path).name} {status}" for relative, status in changed)
            selection.all(f"the root {name} ({Path(path).as_posix()}) changed: {shown}")
    if selection.everything:
        return
    inside = {form for path in roots.values() if trees.locate(path) for form in _forms(path)}
    changed = {}
    try:
        for prefix, base in trees.bases.items():
            found = tree_changes(base, evidence["trees"][prefix], changed_from if prefix == "<root>" else None, inside,
                                 skip)
            changed.update({(prefix, path): status for path, status in found.items()})
    except (OSError, subprocess.CalledProcessError, ValueError) as error:
        selection.all(f"git could not list the changes: {error}")
        return
    natives = evidence["natives"]
    traced = {name for entry in natives.values() for name in entry["files"]}
    for (prefix, path), status in sorted(changed.items()):
        verdict, reason = classify(prefix, path, status, traced)
        if verdict == "all":
            selection.all(reason)
        elif verdict == "self" and (root / path).is_file():
            spelled = [native for native in selection.natives if native.casefold() == path.casefold()]
            for native in spelled:
                selection.add(native, f"the native file itself is {status}")
            if not spelled:
                selection.all(f"{prefix}/{path} ({status}) matches no native file's spelling")
        elif verdict == "listers":
            # git's spelling and a listing's need not agree in case: this ancestor test
            # can only add listers, so it compares case-folded (widen-only).
            parts = path.rstrip("/").split("/")
            folders = {f"{prefix}/{'/'.join(parts[:index])}".casefold() for index in range(len(parts))}
            for native, entry in natives.items():
                if folders & {name.casefold() for name in entry["listed"]}:
                    selection.add(native, f"{prefix}/{path} ({status}) is in a folder its code listed")
    if selection.everything:
        return
    for native in selection.natives:
        if native not in natives:
            selection.add(native, "not in the evidence (a new native file)")
    checked, hashes = {}, {}
    for native, entry in sorted(natives.items()):
        if native not in selection.natives:
            continue
        for reason in entry["unbounded"]:
            selection.add(native, f"unbounded: {reason}")
        for name in entry["files"]:
            if name not in checked:
                checked[name] = same_file(evidence["paths"][name], fingerprint(trees.unkey(name), trees, hashes))
            if not checked[name]:
                selection.add(native, f"{name} changed")


# --- the Windows process census -------------------------------------------------------------------

class Census:
    """A Windows job object around one started process. Every process it and
    its descendants start belongs to the job; ``result()`` is {"total": how
    many processes the job ever held (the kernel's count), "processes": [[pid,
    image path or None], ...] in start order (an id can repeat)} from the job's new-process notifications, read on a
    thread while the processes run (None where no job could be made). The
    evidence trusts a native file's processes only when the two agree and
    every process left a trace or is a console host (ALLOWED_UNTRACED)."""

    CREATE_SUSPENDED = 0x4
    NEW_PROCESS = 6                  # JOB_OBJECT_MSG_NEW_PROCESS
    EXITS = (7, 8)                   # JOB_OBJECT_MSG_EXIT_PROCESS, JOB_OBJECT_MSG_ABNORMAL_EXIT_PROCESS
    ASSOCIATE_PORT = 7               # JobObjectAssociateCompletionPortInformation

    def __init__(self):
        self.job = self.port = self.thread = None
        self.processes, self.exited, self.stopping = [], [], False
        if sys.platform != "win32":
            return
        import ctypes
        from ctypes import wintypes
        self._ctypes, self._wintypes = ctypes, wintypes
        kernel32 = self.kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.CreateJobObjectW.restype = wintypes.HANDLE
        kernel32.CreateJobObjectW.argtypes = (ctypes.c_void_p, wintypes.LPCWSTR)
        kernel32.CreateIoCompletionPort.restype = wintypes.HANDLE
        kernel32.CreateIoCompletionPort.argtypes = (wintypes.HANDLE, wintypes.HANDLE, ctypes.c_size_t, wintypes.DWORD)
        kernel32.SetInformationJobObject.argtypes = (wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD)
        kernel32.AssignProcessToJobObject.argtypes = (wintypes.HANDLE, wintypes.HANDLE)
        kernel32.QueryInformationJobObject.argtypes = (wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p,
                                                       wintypes.DWORD, ctypes.c_void_p)
        kernel32.GetQueuedCompletionStatus.argtypes = (wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD),
                                                       ctypes.POINTER(ctypes.c_size_t),
                                                       ctypes.POINTER(ctypes.c_void_p), wintypes.DWORD)
        kernel32.OpenProcess.restype = wintypes.HANDLE
        kernel32.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
        kernel32.QueryFullProcessImageNameW.argtypes = (wintypes.HANDLE, wintypes.DWORD, wintypes.LPWSTR,
                                                        ctypes.POINTER(wintypes.DWORD))
        kernel32.CloseHandle.argtypes = (wintypes.HANDLE,)

        class Port(ctypes.Structure):
            _fields_ = [("CompletionKey", ctypes.c_void_p), ("CompletionPort", wintypes.HANDLE)]
        job = kernel32.CreateJobObjectW(None, None)
        port = kernel32.CreateIoCompletionPort(wintypes.HANDLE(-1), None, 0, 1) if job else None
        info = Port(None, port)
        if job and port and kernel32.SetInformationJobObject(job, self.ASSOCIATE_PORT, ctypes.byref(info),
                                                             ctypes.sizeof(info)):
            self.job, self.port = job, port
            import threading
            self.thread = threading.Thread(target=self._drain, name="native-census", daemon=True)
            self.thread.start()
        else:
            for handle in (job, port):
                if handle:
                    kernel32.CloseHandle(handle)

    def _image(self, pid):
        handle = self.kernel32.OpenProcess(0x1000, False, pid)       # PROCESS_QUERY_LIMITED_INFORMATION
        if not handle:
            return None
        try:
            buffer, size = self._ctypes.create_unicode_buffer(1024), self._wintypes.DWORD(1024)
            ok = self.kernel32.QueryFullProcessImageNameW(handle, 0, buffer, self._ctypes.byref(size))
            return buffer.value if ok else None
        finally:
            self.kernel32.CloseHandle(handle)

    def _drain(self):
        ctypes, wintypes = self._ctypes, self._wintypes
        code, key, overlapped = wintypes.DWORD(), ctypes.c_size_t(), ctypes.c_void_p()
        while True:
            if self.kernel32.GetQueuedCompletionStatus(self.port, ctypes.byref(code), ctypes.byref(key),
                                                       ctypes.byref(overlapped), 200):
                if code.value == self.NEW_PROCESS:
                    pid = overlapped.value or 0
                    self.processes.append([pid, self._image(pid)])
                elif code.value in self.EXITS:
                    self.exited.append(overlapped.value or 0)
            elif self.stopping:
                return

    def start(self, popen, line, **kwargs):
        """``popen(line, **kwargs)`` started suspended, put in the job, resumed."""
        if self.job is None:
            return popen(line, **kwargs)
        kwargs["creationflags"] = kwargs.get("creationflags", 0) | self.CREATE_SUSPENDED
        process = popen(line, **kwargs)
        handle = int(process._handle)
        if not self.kernel32.AssignProcessToJobObject(self.job, handle):
            self.close()                           # no count: the evidence calls the file unbounded
        ntdll = self._ctypes.WinDLL("ntdll")
        ntdll.NtResumeProcess.argtypes = (self._wintypes.HANDLE,)
        status = ntdll.NtResumeProcess(handle)
        if status != 0:
            process.kill()
            raise OSError(f"could not resume the started process (NTSTATUS {status:#x})")
        return process

    def result(self, quiet_seconds=60):
        """{"total", "processes"} once the started process has ended (stops the
        notification thread), or None when there is no job."""
        if self.job is None:
            return None
        ctypes, wintypes = self._ctypes, self._wintypes

        class Accounting(ctypes.Structure):
            _fields_ = [("TotalUserTime", ctypes.c_int64), ("TotalKernelTime", ctypes.c_int64),
                        ("ThisPeriodTotalUserTime", ctypes.c_int64), ("ThisPeriodTotalKernelTime", ctypes.c_int64),
                        ("TotalPageFaultCount", wintypes.DWORD), ("TotalProcesses", wintypes.DWORD),
                        ("ActiveProcesses", wintypes.DWORD), ("TotalTerminatedProcesses", wintypes.DWORD)]
        info = Accounting()
        deadline = time.monotonic() + quiet_seconds
        while True:                      # wait until every process of the job has ended
            ok = self.kernel32.QueryInformationJobObject(self.job, 1, ctypes.byref(info), ctypes.sizeof(info), None)
            if not ok or info.ActiveProcesses == 0 or time.monotonic() > deadline:
                break
            time.sleep(0.2)
        time.sleep(0.5)                  # the last exit notifications reach the port
        self.stopping = True
        self.thread.join(timeout=30)
        if not ok or self.thread.is_alive():
            return None
        return {"total": int(info.TotalProcesses), "active": int(info.ActiveProcesses),
                "processes": [list(entry) for entry in self.processes], "exited": list(self.exited)}

    def close(self):
        self.stopping = True
        if self.thread is not None and self.thread.is_alive():
            self.thread.join(timeout=30)
        for name in ("job", "port"):
            handle = getattr(self, name)
            if handle is not None:
                self.kernel32.CloseHandle(handle)
                setattr(self, name, None)


# --- command line ------------------------------------------------------------------------------------

def describe(selection):
    """Lines explaining ``selection``."""
    files, natives = selection.files, selection.natives
    lines = [f"selected {len(files)} of {len(natives)} native files"]
    spent, full = selection.seconds(files), selection.seconds(natives)
    if spent is not None and full:
        lines[0] += f" (evidence run: {spent / 60:.1f} of {full / 60:.1f} min)"
    for reason in selection.everything[:10]:
        lines.append(f"  ALL: {reason}")
    if len(selection.everything) > 10:
        lines.append(f"  ALL: ... and {len(selection.everything) - 10} more")
    if not selection.everything:
        for native in files:
            reasons = selection.reasons.get(native) or ["selected"]
            lines.append(f"  {native}: {reasons[0]}" + (f" (+{len(reasons) - 1} more)" if len(reasons) > 1 else ""))
    return lines


def parser():
    parser = argparse.ArgumentParser(description=f"{__doc__.splitlines()[0]}\n\n{SCOPE}",
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--changed-from", metavar="REF", help="also count the changes since REF's merge base")
    parser.add_argument("--evidence", metavar="PATH", help="the evidence file (default: in the git common dir)")
    parser.add_argument("--explain", action="store_true", help="print why each file is selected")
    return parser


def main(argv=None):
    args = parser().parse_args(argv)
    selection = select(args.evidence, args.changed_from)
    print(SCOPE, file=sys.stderr)
    if args.explain:
        for line in describe(selection):
            print(line, file=sys.stderr)
    for path in selection.files:
        print(path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
