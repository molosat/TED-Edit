"""tools/select_natives.py and tools/native_trace: the native-file selection
errs only towards more files, and its evidence cannot silently go stale.

Most cases build two small git repositories (the TED-Edit tree and a kernel
tree) and three external roots (a Python installation, a game folder, a real
map), write the trace files the tracer would have written for two native
files, assemble evidence from them as tools/run_natives.py --write-evidence
does, change something and select. The tracer and census cases run real
processes."""

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

TOOLS = Path(__file__).resolve().parents[1] / "tools"
sys.path.insert(0, str(TOOLS))
import select_natives  # noqa: E402

REAL_DECLARED_ROOTS = select_natives.declared_roots
ENV = {"PYTHONIOENCODING": "utf-8"}
FILES = {
    ".gitignore": "__pycache__/\n*.pyc\n*.ted\n.pytest_cache/\n.pytest_tmp*/\n",
    "pyproject.toml": "[tool.demo]\n",
    "README.md": "readme\n",
    "docs/guide.md": "guide\n",
    "tools/run_natives.py": "# runner\n",
    "tededit/__init__.py": "",
    "tededit/core.py": "def core():\n    return 1\n",
    "tededit/extra.py": "def extra():\n    return 2\n",
    "tededit/dyn_target.py": "VALUE = 3\n",
    "tededit/unused.py": "UNUSED = 4\n",
    "tededit/data.json": "{}\n",
    "tests/conftest.py": "",
    "tests/helper.py": "def helper():\n    return 5\n",
    "tests/test_offscreen.py": "def test_offscreen():\n    pass\n",
    "tests/golden/image.txt": "golden\n",
    "tests/test_native_a.py": "def test_a():\n    pass\n",
    "tests/test_native_b.py": "def test_b():\n    pass\n",
}
KERNEL_FILES = {
    ".gitignore": "__pycache__/\n",
    "README.md": "kernel\n",
    "formats/grammar.py": "G = 1\n",
    "formats/table.dat": "table",
    "formats/tests/test_grammar.py": "def test_g():\n    pass\n",
}
NATIVES = ["tests/test_native_a.py", "tests/test_native_b.py"]


def _git(root, *args):
    return subprocess.run(["git", "-C", str(root), *args], check=True, capture_output=True, text=True).stdout


def _repository(folder, files):
    for name, text in files.items():
        path = folder / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8", newline="\n")
    _git(folder, "init", "-q")
    _git(folder, "config", "user.email", "t@example.com")
    _git(folder, "config", "user.name", "t")
    _git(folder, "config", "core.autocrlf", "false")
    _git(folder, "add", ".")
    _git(folder, "commit", "-q", "-m", "base")


@pytest.fixture
def world(tmp_path, monkeypatch):
    """The TED-Edit checkout and the external
    roots (declared_roots replaced by three small ones)."""
    repo, kernel, roots = tmp_path / "repo", tmp_path / "kernel", tmp_path / "roots"
    _repository(repo, FILES)
    _repository(kernel, KERNEL_FILES)
    python, game, real_map = roots / "python", roots / "game", roots / "map.ted"
    (python / "Lib").mkdir(parents=True)
    (python / "Lib" / "os.py").write_text("OS = 1\n", encoding="utf-8")
    (python / "numpy.libs").mkdir()
    (python / "numpy.libs" / "libopenblas.dll").write_bytes(b"blas")
    (game / "Data").mkdir(parents=True)
    (game / "Data" / "config.meg").write_bytes(b"meg")
    real_map.write_bytes(b"ted")
    declared = {"python": python, "game": game, "real map": real_map}
    monkeypatch.setattr(select_natives, "declared_roots", lambda root, env=None: dict(declared))
    monkeypatch.setitem(ENV, "TEDEDIT_FORMAT_DIR", str(kernel / "tools"))
    return SimpleNamespace(repo=repo, kernel=kernel, python=python, game=game, map=real_map, tmp=tmp_path,
                           declared=declared)


def _trace(folder, pid, label, lines, exit=True):
    """A trace file as the tracer writes it: X, R and D lines get the file's
    identity now (as at first access) unless they carry one, L lines whether
    the folder exists."""
    folder.mkdir(parents=True, exist_ok=True)
    rendered = []
    for kind, value in lines:
        value = str(value)
        if kind in ("X", "R", "D") and "\t" not in value:
            value = f"{value}\t{select_natives.identity(value)}"
        elif kind == "L" and value.count("\t") == 1:
            value = f"{value}\t{'1' if os.path.isdir(value.split(chr(9))[1]) else '-'}"
        rendered.append(f"{kind}\t{value}\n")
    text = f"H\t{pid} 1\t{label}\nA\t['python']\n" + "".join(rendered) + ("Z\texit\n" if exit else "")
    with open(folder / f"{pid}.trace", "a", encoding="utf-8") as handle:
        handle.write(text)


def _census(*pids, extra=(), exited=None, active=0):
    processes = [[pid, sys.executable] for pid in pids] + [list(entry) for entry in extra]
    return {"total": len(processes), "processes": processes, "active": active,
            "exited": [pid for pid, _ in processes] if exited is None else list(exited)}


def _lines(w):
    """The trace lines of the two native files: a runs core, the helper, a
    module it imports by a computed name and the kernel, reads a kernel
    table and the game data, and loads a DLL from the Python root; b runs
    extra, lists docs/ and reads the real map."""
    repo, kernel = w.repo, w.kernel
    common = [("X", repo / "tests/conftest.py"), ("X", repo / "tededit/__init__.py"),
              ("R", repo / "pyproject.toml"), ("X", w.python / "Lib/os.py"), ("I", "tededit"),
              ("L", f"import\t{repo / 'tededit'}"), ("L", f"pytest\t{repo / 'tests'}")]
    a = common + [("X", repo / "tests/test_native_a.py"), ("X", repo / "tests/helper.py"),
                  ("X", repo / "tededit/core.py"), ("X", repo / "tededit/dyn_target.py"),
                  ("X", kernel / "formats/grammar.py"), ("R", kernel / "formats/table.dat"),
                  ("R", w.game / "Data/config.meg"), ("D", w.python / "numpy.libs/libopenblas.dll")]
    b = common + [("X", repo / "tests/test_native_b.py"), ("X", repo / "tededit/extra.py"),
                  ("L", f"code\t{repo / 'docs'}"), ("R", w.map)]
    return {"tests/test_native_a.py": a, "tests/test_native_b.py": b}


def _assembled(w, lines=None, censuses=None, natives=NATIVES, started_ns=0, excluded=None):
    lines = lines or _lines(w)
    processes = []
    for index, native in enumerate(natives):
        folder = w.tmp / "run" / f"{index:03d}.trace"
        pid = 100 + index
        _trace(folder, pid, native, lines.get(native, []))
        processes.append((native, folder, (censuses or {}).get(native, _census(pid))))
    excluded = [w.tmp / "run"] if excluded is None else excluded
    state = select_natives.snapshot(w.repo, ENV, excluded)
    return select_natives.assemble(processes, w.repo, state, excluded=excluded,
                                   run={"verdict": "GREEN", "natives": list(natives)},
                                   seconds={native: {"behaviour": 60.0, "timing": 30.0} for native in natives},
                                   started_ns=started_ns)


def _evidence(w, name="evidence.json", **kwargs):
    """Write evidence the way run_natives --write-evidence does; its path."""
    overrides = kwargs.pop("overrides", {})
    evidence = _assembled(w, **kwargs)
    evidence.update(overrides)
    path = w.tmp / name
    select_natives.write_evidence(evidence, path)
    return path


def _select(w, evidence, **kwargs):
    selection = select_natives.select(evidence, root=w.repo, env=kwargs.pop("env", ENV), **kwargs)
    return selection.files, selection


def _write(folder, name, text):
    path = folder / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="\n")


def _same_stat_rewrite(path, data):
    """Other bytes of the same size with the old mtime: the one change a
    root's manifest cannot see, but a traced file's hash can."""
    stat = path.stat()
    path.write_bytes(data)
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns))


@pytest.fixture
def built(world):
    return world, _evidence(world)


def _everything(w, evidence, fragment=None, **kwargs):
    files, selection = _select(w, evidence, **kwargs)
    assert files == selection.natives and selection.everything, selection.reasons
    if fragment is not None:
        assert any(fragment in reason for reason in selection.everything), selection.everything
    return selection


# --- A: fine-grained inside the two trees --------------------------------------------------------

def test_an_unchanged_world_selects_nothing(built):
    w, evidence = built
    files, selection = _select(w, evidence)
    assert files == [] and selection.everything == []


@pytest.mark.parametrize("name", ["docs/guide.md", "README.md", "tests/golden/image.txt"])
def test_changed_documents_and_golden_files_select_nothing(built, name):
    w, evidence = built
    _write(w.repo, name, "changed\n")
    assert _select(w, evidence)[0] == []


def test_offscreen_tests_select_nothing_changed_added_or_deleted(built):
    w, evidence = built
    _write(w.repo, "tests/test_offscreen_new.py", "def test_new():\n    pass\n")
    _write(w.repo, "tests/test_offscreen.py", "def test_offscreen():\n    assert 1\n")
    assert _select(w, evidence)[0] == []
    (w.repo / "tests/test_offscreen.py").unlink()
    assert _select(w, evidence)[0] == []


def test_a_product_change_selects_only_the_native_files_that_ran_it(built):
    w, evidence = built
    _write(w.repo, "tededit/core.py", "def core():\n    return 10\n")
    files, selection = _select(w, evidence)
    assert files == ["tests/test_native_a.py"]
    assert "<root>/tededit/core.py changed" in selection.reasons["tests/test_native_a.py"]


def test_a_committed_change_counts_like_an_uncommitted_one(built):
    w, evidence = built
    _write(w.repo, "tededit/extra.py", "def extra():\n    return 20\n")
    _git(w.repo, "commit", "-qam", "extra")
    assert _select(w, evidence)[0] == ["tests/test_native_b.py"]


def test_a_module_reached_only_by_a_computed_import_is_covered(built):
    """No import statement names dyn_target; the trace saw its code run."""
    w, evidence = built
    _write(w.repo, "tededit/dyn_target.py", "VALUE = 30\n")
    assert _select(w, evidence)[0] == ["tests/test_native_a.py"]


def test_a_python_change_in_the_kernel_tree_selects_its_users(built):
    w, evidence = built
    _write(w.kernel, "formats/grammar.py", "G = 2\n")
    files, selection = _select(w, evidence)
    assert files == ["tests/test_native_a.py"]
    assert "<kernel>/formats/grammar.py changed" in selection.reasons[files[0]]
    _git(w.kernel, "commit", "-qam", "grammar")
    assert _select(w, evidence)[0] == ["tests/test_native_a.py"]


def test_an_unused_python_change_in_the_kernel_tree_selects_nothing(built):
    w, evidence = built
    _write(w.kernel, "formats/tests/test_grammar.py", "def test_g():\n    assert 1\n")
    _write(w.kernel, "README.md", "more\n")
    assert _select(w, evidence)[0] == []


def test_a_same_size_change_with_the_old_mtime_is_still_found_in_a_tree(built):
    """Traced tree files are compared by content, not by size and mtime."""
    w, evidence = built
    _same_stat_rewrite(w.repo / "tededit/core.py", b"def core():\n    return 7\n")
    assert _select(w, evidence)[0] == ["tests/test_native_a.py"]


def test_a_changed_native_file_selects_itself(built):
    w, evidence = built
    _write(w.repo, "tests/test_native_b.py", "def test_b():\n    assert True\n")
    assert _select(w, evidence)[0] == ["tests/test_native_b.py"]


def test_a_fingerprinted_file_that_cannot_be_read_selects_its_users(built, monkeypatch):
    w, evidence = built
    real = select_natives.fingerprint
    target = (w.repo / "tests/helper.py").resolve()
    monkeypatch.setattr(select_natives, "fingerprint",
                        lambda path, *rest: None if Path(path).resolve() == target else real(path, *rest))
    assert _select(w, evidence)[0] == ["tests/test_native_a.py"]


def test_a_path_that_resolves_elsewhere_selects_its_users(built, monkeypatch):
    """A logical path kept, its resolution changed (a retargeted link) to a
    file with the same bytes."""
    w, evidence = built
    other = w.tmp / "same_bytes.py"
    other.write_bytes((w.repo / "tededit/extra.py").read_bytes())
    real = os.path.realpath
    target = os.path.normcase(str(w.repo / "tededit" / "extra.py"))
    monkeypatch.setattr(os.path, "realpath",
                        lambda path, **kw: str(other) if os.path.normcase(str(path)) == target else real(path, **kw))
    assert _select(w, evidence)[0] == ["tests/test_native_b.py"]


# --- B: any added, deleted or renamed tree file selects everything ---------------------------------

@pytest.mark.parametrize("change", [
    lambda w: (w.repo / "tests/helper.py").unlink(),                              # a deleted helper
    lambda w: _git(w.repo, "mv", "tests/helper.py", "tests/renamed_helper.py"),   # a renamed one
    lambda w: (w.repo / "tededit/unused.py").unlink(),                            # unused, still a file set change
    lambda w: _write(w.repo, "tededit/brand_new.py", "X = 1\n"),                  # a module an import may now find
    lambda w: _write(w.repo, "tededit/optional_codec.py", "X = 1\n"),
    lambda w: _write(w.repo, "tests/test_native_c.py", "def test_c():\n    pass\n"),   # a new native file
    lambda w: _write(w.repo, "tests/new_helper.py", "X = 1\n"),                   # not an offscreen test file
    lambda w: _write(w.repo, "local.ted", "ignored by git, still a tree file"),
    lambda w: (w.repo / "tededit" / "plugins").mkdir(),                           # an empty folder (a namespace package)
    lambda w: _write(w.kernel, "tools/late_plugin.py", "P = 1\n"),                 # the kernel tree too
    lambda w: (w.kernel / "formats/table.dat").unlink(),
])
def test_an_added_deleted_or_renamed_tree_file_selects_everything(built, change):
    w, evidence = built
    change(w)
    _everything(w, evidence)


def test_a_committed_rename_selects_everything(built):
    w, evidence = built
    _git(w.repo, "mv", "tededit/extra.py", "tededit/extra2.py")
    _git(w.repo, "commit", "-qm", "rename")
    _everything(w, evidence, "was")


@pytest.mark.parametrize("name", ["tededit/__pycache__/core.cpython-312.pyc", ".pytest_cache/v/x",
                                  ".pytest_tmp7/data.txt", "tests/stale.pyc"])
def test_ephemeral_files_are_not_tree_files(built, name):
    w, evidence = built
    _write(w.repo, name, "scratch")
    assert _select(w, evidence)[0] == []


def test_an_added_document_or_offscreen_test_selects_a_native_that_listed_its_folder(built):
    """b's code listed docs/: a new document there changes what it saw."""
    w, evidence = built
    _write(w.repo, "docs/new.md", "new\n")
    files, selection = _select(w, evidence)
    assert files == ["tests/test_native_b.py"] and "listed" in selection.reasons[files[0]][0]
    (w.repo / "docs/new.md").unlink()
    _write(w.kernel, "tools/tests/test_new.py", "def test_n():\n    pass\n")
    assert _select(w, evidence)[0] == []


def _listing_docs_as(w, spelling):
    """b's lines with its docs/ listing recorded under another spelling."""
    lines = _lines(w)
    b = lines["tests/test_native_b.py"]
    b[b.index(("L", f"code\t{w.repo / 'docs'}"))] = ("L", f"code\t{w.repo / spelling}")
    return lines


@pytest.mark.skipif(sys.platform != "win32", reason="a case-insensitive folder")
def test_a_listing_recorded_in_another_case_is_keyed_by_the_disk_s_spelling(world):
    """The code listed DOCS, which on disk is docs: the evidence keys it as
    docs, so a document added there selects the lister (control: nothing
    listed docs, nothing is selected)."""
    w = world
    evidence = _evidence(w, lines=_listing_docs_as(w, "DOCS"))
    data = json.loads(evidence.read_text(encoding="utf-8"))
    assert data["natives"]["tests/test_native_b.py"]["listed"] == ["<root>/DOCS", "<root>/docs"]   # both spellings
    _write(w.repo, "docs/review-added.md", "new\n")
    assert _select(w, evidence)[0] == ["tests/test_native_b.py"]
    control = _evidence(w, "control.json", lines=_listing_docs_as(w, "tededit"))
    assert _select(w, control)[0] == []


def test_a_listing_whose_spelling_cannot_be_resolved_still_selects_its_lister(world, monkeypatch):
    """Where no on-disk spelling can be looked up (simulated: resolving
    keeps the spelling as given) the listing stays DOCS; the ancestor test
    against git's docs/ is widen-only and still selects the lister."""
    w = world
    monkeypatch.setattr(select_natives, "_real", select_natives._exact)
    evidence = _evidence(w, lines=_listing_docs_as(w, "DOCS"))
    data = json.loads(evidence.read_text(encoding="utf-8"))
    assert data["natives"]["tests/test_native_b.py"]["listed"] == ["<root>/DOCS"]
    _write(w.repo, "docs/review-added.md", "new\n")
    assert _select(w, evidence)[0] == ["tests/test_native_b.py"]


def _in_tree_link(w, monkeypatch):
    """A tracked tededit/active.py that is a link to a.py (simulated: the
    file holds what the link shows, and resolving it gives its target, which
    the returned dict can change)."""
    for name, text in (("a.py", "A = 1\n"), ("b.py", "B = 2\n"), ("active.py", "A = 1\n")):
        _write(w.repo, f"tededit/{name}", text)
    _git(w.repo, "add", ".")
    _git(w.repo, "commit", "-qm", "link")
    link = os.path.normcase(str(w.repo / "tededit" / "active.py"))
    target = {"to": str(w.repo / "tededit" / "a.py")}
    real = os.path.realpath
    monkeypatch.setattr(os.path, "realpath", lambda path, *args, **kwargs:
                        target["to"] if os.path.normcase(os.path.abspath(os.fspath(path))) == link
                        else real(path, *args, **kwargs))
    lines = _lines(w)
    lines["tests/test_native_b.py"].append(("X", w.repo / "tededit/active.py"))
    return target, lines


def test_a_retargeted_link_in_a_tree_selects_its_reader(world, monkeypatch):
    """The link and its target are both dependencies: retargeting
    active.py from a.py to b.py (git: modified Python source, a.py
    untouched) selects the reader (control: until then, nothing is)."""
    w = world
    target, lines = _in_tree_link(w, monkeypatch)
    evidence = _evidence(w, lines=lines)
    files = json.loads(evidence.read_text(encoding="utf-8"))["natives"]["tests/test_native_b.py"]["files"]
    assert {"<root>/tededit/active.py", "<root>/tededit/a.py"} <= set(files)
    assert _select(w, evidence)[0] == []
    target["to"] = str(w.repo / "tededit" / "b.py")
    _write(w.repo, "tededit/active.py", "B = 2\n")
    files, selection = _select(w, evidence)
    assert files == ["tests/test_native_b.py"], selection.reasons


def test_a_changed_link_target_in_a_tree_selects_its_reader(world, monkeypatch):
    """The other half: the link is kept and its target a.py changes."""
    w = world
    target, lines = _in_tree_link(w, monkeypatch)
    evidence = _evidence(w, lines=lines)
    _write(w.repo, "tededit/a.py", "A = 3\n")
    assert _select(w, evidence)[0] == ["tests/test_native_b.py"]


def _respelled(path, how):
    """``path`` with its drive letter or its checkout folder in another case."""
    text = str(path)
    if how == "drive":
        return text[0].swapcase() + text[1:]
    head, sep, tail = text.rpartition(f"{os.sep}repo{os.sep}")
    return f"{head}{os.sep}REPO{os.sep}{tail}"


@pytest.mark.skipif(sys.platform != "win32", reason="a case-insensitive file system")
@pytest.mark.parametrize("where", ["tree", "root"])
@pytest.mark.parametrize("how", ["drive", "checkout"])
def test_a_link_read_under_another_case_of_the_tree_keeps_its_own_key(world, monkeypatch, how, where):
    """The process read c:\\...\\active.py (or ...\\REPO\\...): the link's key
    is still recorded, so retargeting it between two files of identical
    content, which only that key can see, selects the reader (control:
    nothing is selected before). The targets lie in the tree, or in the
    Python root, which must not stand in for the tree key."""
    w = world
    target, lines = _in_tree_link(w, monkeypatch)
    _write(w.repo, "tededit/b.py", "A = 1\n")                       # identical to a.py
    _git(w.repo, "commit", "-qam", "same content")
    folder = w.repo / "tededit" if where == "tree" else w.python / "Lib"
    for name in ("a.py", "b.py"):
        _write(folder, name, "A = 1\n")
    target["to"] = str(folder / "a.py")
    lines["tests/test_native_b.py"][-1] = ("X", _respelled(w.repo / "tededit" / "active.py", how))
    evidence = _evidence(w, lines=lines)
    files = json.loads(evidence.read_text(encoding="utf-8"))["natives"]["tests/test_native_b.py"]["files"]
    assert "<root>/tededit/active.py" in files, files
    assert _select(w, evidence)[0] == []
    target["to"] = str(folder / "b.py")
    files, selection = _select(w, evidence)
    assert files == ["tests/test_native_b.py"], selection.reasons


@pytest.mark.parametrize("through_scratch", [True, False])
def test_a_link_in_a_scratch_folder_makes_its_reader_unbounded(world, monkeypatch, through_scratch):
    """.pytest_cache/link.txt (scratch: outside the tree's file set, so a
    retarget is never seen) resolves to notes/plain.txt, an ordinary
    untracked file: the reader is unbounded (control: reading
    notes/plain.txt directly is an ordinary tree read)."""
    w = world
    _write(w.repo, "notes/plain.txt", "plain")
    _write(w.repo, ".pytest_cache/link.txt", "plain")
    link = os.path.normcase(str(w.repo / ".pytest_cache" / "link.txt"))
    real = os.path.realpath
    monkeypatch.setattr(os.path, "realpath", lambda path, *args, **kwargs:
                        str(w.repo / "notes" / "plain.txt") if os.path.normcase(os.path.abspath(os.fspath(path))) == link
                        else real(path, *args, **kwargs))
    lines = _lines(w)
    read = w.repo / (".pytest_cache/link.txt" if through_scratch else "notes/plain.txt")
    lines["tests/test_native_b.py"].append(("R", read))
    reasons = _assembled(w, lines=lines)["natives"]["tests/test_native_b.py"]["unbounded"]
    assert any("ephemeral" in reason for reason in reasons) == through_scratch, reasons


@pytest.mark.skipif(sys.platform != "win32", reason="a case-insensitive folder")
def test_a_tracked_file_the_run_wrote_under_another_spelling_is_no_output(world):
    """git's index spells it tededit/core.py, the run wrote and read
    TEDEDIT/core.py: still the tracked file, fingerprinted for its reader
    (control: an untracked file the run wrote is an output)."""
    w = world
    lines = _lines(w)
    lines["tests/test_native_b.py"] += [("W", w.repo / "TEDEDIT/core.py"), ("R", w.repo / "TEDEDIT/core.py"),
                                       ("W", w.repo / "scratch.txt"), ("R", w.repo / "scratch.txt")]
    (w.repo / "scratch.txt").write_text("out", encoding="utf-8")
    files = _assembled(w, lines=lines)["natives"]["tests/test_native_b.py"]["files"]
    assert "<root>/tededit/core.py" in files
    assert not any("scratch" in name for name in files)


def test_git_paths_in_another_case_only_widen_the_classification():
    """git may spell a path otherwise than the disk: a test that can only
    widen compares case-folded (control: the exact allowlist still applies)."""
    assert select_natives.classify("<root>", "Tools/Run_Natives.py", "modified")[0] == "all"
    assert select_natives.classify("<root>", "tests/Conftest.py", "modified")[0] == "all"
    assert select_natives.classify("<root>", "tests/test_offscreen.py", "added",
                                   {"<root>/Tests/Test_Offscreen.py"})[0] == "all"
    assert select_natives.classify("<root>", "tests/test_offscreen.py", "added",
                                   {"<root>/tests/test_other.py"})[0] == "listers"


def test_a_deleted_offscreen_test_a_native_ran_selects_everything(world):
    w = world
    lines = _lines(w)
    lines["tests/test_native_a.py"].append(("X", w.repo / "tests/test_offscreen.py"))
    evidence = _evidence(w, lines=lines)
    (w.repo / "tests/test_offscreen.py").unlink()
    _everything(w, evidence, "test_offscreen.py was deleted")


def test_a_missing_input_inside_a_tree_that_appears_selects_everything(world):
    """No negative dependencies: the failed read needs no record, the new file
    is a file set change."""
    w = world
    lines = _lines(w)
    lines["tests/test_native_b.py"].append(("R", f"{w.repo / 'tededit/optional.cfg'}\t-"))
    evidence = _evidence(w, lines=lines)
    assert _select(w, evidence)[0] == []
    _write(w.repo, "tededit/optional.cfg", "x")
    _everything(w, evidence)


@pytest.mark.parametrize("name, text", [
    ("tests/conftest.py", "import os\n"),                     # changed test configuration
    ("tests/sub/conftest.py", ""),                            # a new conftest anywhere
    ("tededit/newpkg/__init__.py", ""),                       # a new package
    ("tededit/site.pth", "import os\n"),
    ("sitecustomize.py", ""),
    ("pyproject.toml", "[tool.demo]\nx = 1\n"),               # configuration
    ("pytest.ini", "[pytest]\n"),                             # new configuration
    ("tededit/data.json", "{\"a\": 1}\n"),                    # data native code may read
    ("tededit/icon.svg", "<svg/>\n"),
    ("tools/run_natives.py", "# changed runner\n"),
    ("tools/select_natives.py", "# a selector\n"),
    ("tools/native_trace/sitecustomize.py", "# tracer\n"),
    ("tools/native_config_expected.json", "{}\n"),
])
def test_configuration_runner_and_non_python_changes_select_everything(built, name, text):
    w, evidence = built
    _write(w.repo, name, text)
    _everything(w, evidence)


def test_a_non_python_change_in_the_kernel_tree_selects_everything(built):
    w, evidence = built
    _write(w.kernel, "formats/table.dat", "TABLE")
    _everything(w, evidence, "<kernel>/formats/table.dat is not Python source")


def test_changed_from_widens_the_change(world):
    """The evidence is newer than the base: the tree matches the evidence,
    but the change since the base touched data, so everything runs."""
    w = world
    base = _git(w.repo, "rev-parse", "HEAD").strip()
    _write(w.repo, "tededit/data.json", "{\"b\": 2}\n")
    _git(w.repo, "commit", "-qam", "data")
    fresh = _evidence(w)
    assert _select(w, fresh)[0] == []
    assert _select(w, fresh, changed_from=base)[0] == NATIVES


# --- C: the external roots, fingerprinted whole ---------------------------------------------------

@pytest.mark.parametrize("change", [
    lambda w: (w.python / "numpy.libs" / "libopenblas.dll").write_bytes(b"BLAS but longer"),  # a bundled DLL
    lambda w: (w.python / "numpy.libs" / "libgfortran.dll").write_bytes(b"new"),               # added
    lambda w: (w.python / "Lib" / "os.py").unlink(),                                          # removed
    lambda w: (w.python / "Lib" / "site-packages").mkdir(),                                   # a new folder
    lambda w: (w.game / "Data" / "config.meg").write_bytes(b"MEG"),                           # same size, new mtime
    lambda w: w.map.write_bytes(b"another map"),
    lambda w: w.map.unlink(),
])
def test_any_difference_in_an_external_root_selects_everything(built, change):
    """Whether or not any trace named the file: the roots need no tracing."""
    w, evidence = built
    time.sleep(0.01)
    change(w)
    _everything(w, evidence, "root")


def test_a_root_file_touched_without_a_content_change_selects_nothing(built):
    w, evidence = built
    path = w.game / "Data" / "config.meg"
    os.utime(path, ns=(path.stat().st_atime_ns, path.stat().st_mtime_ns + 10**9))
    assert _select(w, evidence)[0] == []


def test_bytecode_written_into_a_root_is_not_a_change(built):
    w, evidence = built
    _write(w.python, "Lib/__pycache__/os.cpython-312.pyc", "pyc")
    assert _select(w, evidence)[0] == []


def test_a_root_that_appears_selects_everything(world, monkeypatch):
    w = world
    late = w.tmp / "roots" / "late_game"
    declared = dict(w.declared, late=late)
    monkeypatch.setattr(select_natives, "declared_roots", lambda root, env=None: dict(declared))
    evidence = _evidence(w)
    assert _select(w, evidence)[0] == []
    late.mkdir()                                      # empty: the same (empty) manifest, another kind
    _everything(w, evidence, "late")
    (late / "Data").mkdir()
    _everything(w, evidence, "late")


def test_another_set_of_roots_selects_everything(built, monkeypatch):
    w, evidence = built
    monkeypatch.setattr(select_natives, "declared_roots", lambda root, env=None: {"python": w.python})
    _everything(w, evidence, "declared roots differ")


def test_every_root_file_is_hashed_whatever_its_size(world):
    """A game archive replaced by other bytes of the same size: its new mtime
    leads to a hash, and there is no size threshold."""
    w = world
    archive = w.game / "Data" / "big.meg"
    archive.write_bytes(b"A" * (33 * 1024 * 1024))
    evidence = _evidence(w)
    data = json.loads(evidence.read_text(encoding="utf-8"))
    assert len(data["roots"]["game"]["files"]["Data/big.meg"][2]) == 64
    stat = archive.stat()
    archive.write_bytes(b"B" * (33 * 1024 * 1024))
    os.utime(archive, ns=(stat.st_atime_ns, stat.st_mtime_ns + 10**7))
    _everything(w, evidence, "big.meg")


def _junction(link, target):
    """A directory junction (no privilege needed, unlike a symlink)."""
    import _winapi
    _winapi.CreateJunction(str(target), str(link))


WINDOWS_ONLY = pytest.mark.skipif(sys.platform != "win32", reason="directory junctions are a Windows feature")


@WINDOWS_ONLY
def test_a_junction_in_a_root_is_followed_and_what_it_holds_fingerprinted(world):
    """Game assets relocated behind a junction: the files are recorded under
    the logical path and a change behind the link selects everything."""
    w = world
    relocated = w.tmp / "relocated"
    relocated.mkdir()
    (relocated / "textures.meg").write_bytes(b"tex")
    _junction(w.game / "Art", relocated)
    lines = _lines(w)
    lines["tests/test_native_a.py"].append(("R", w.game / "Art" / "textures.meg"))
    evidence = _evidence(w, lines=lines)
    files = json.loads(evidence.read_text(encoding="utf-8"))["roots"]["game"]["files"]
    assert files["Art/"][2].startswith("link ") and len(files["Art/textures.meg"][2]) == 64
    assert _select(w, evidence)[0] == []
    time.sleep(0.01)
    (relocated / "textures.meg").write_bytes(b"other textures")
    _everything(w, evidence, "Art/textures.meg")


@WINDOWS_ONLY
def test_a_retargeted_junction_selects_everything_even_to_identical_content(world):
    import shutil
    w = world
    first, second = w.tmp / "first", w.tmp / "second"
    first.mkdir()
    (first / "textures.meg").write_bytes(b"tex")
    shutil.copytree(first, second)                        # the same names, bytes and mtimes
    _junction(w.game / "Art", first)
    evidence = _evidence(w)
    assert _select(w, evidence)[0] == []
    os.rmdir(w.game / "Art")                              # removes the junction, not its target
    _junction(w.game / "Art", second)
    _everything(w, evidence, "Art/")


@WINDOWS_ONLY
def test_a_junction_cycle_is_walked_once(world):
    w = world
    _junction(w.game / "Data" / "loop", w.game)
    table = select_natives.walk_root(w.game)["files"]
    assert table["Data/loop/"][2].startswith("link ") and table["Data/loop/"][3].startswith("walked at ")
    assert select_natives.unwalkable(table) == [] and len(table) < 10, sorted(table)[:20]
    evidence = _evidence(w)
    assert _select(w, evidence)[0] == []


@WINDOWS_ONLY
def test_a_dangling_junction_makes_the_readers_of_its_root_unbounded(world):
    """What the link pointed at cannot be fingerprinted: a native that read in
    that root is not bounded by the evidence; one that did not is."""
    w = world
    gone = w.tmp / "gone"
    gone.mkdir()
    _junction(w.game / "Moved", gone)
    gone.rmdir()
    table = select_natives.walk_root(w.game)["files"]
    assert select_natives.unwalkable(table) == ["Moved/"] and "dangling link" in table["Moved/"][2], table
    assert select_natives.unwalkable(select_natives.walk_root(w.python)["files"]) == []
    evidence = _assembled(w)
    assert any("could not be walked whole" in reason
               for reason in evidence["natives"]["tests/test_native_a.py"]["unbounded"])   # a reads game/Data
    assert evidence["natives"]["tests/test_native_b.py"]["unbounded"] == []                # b does not


def _with_renderer_root(w, monkeypatch):
    """A declared root inside the TED-Edit tree, as tededit/native is."""
    renderer = w.repo / "tededit" / "native"
    renderer.mkdir()
    (renderer / "tedrender.dll").write_bytes(b"dll")
    declared = dict(w.declared, renderer=renderer)
    monkeypatch.setattr(select_natives, "declared_roots", lambda root, env=None: dict(declared))
    lines = _lines(w)
    lines["tests/test_native_a.py"].append(("D", renderer / "tedrender.dll"))
    return renderer, lines


def test_an_asset_changed_in_a_root_inside_the_tree_selects_everything(world, monkeypatch):
    w = world
    renderer, lines = _with_renderer_root(w, monkeypatch)
    (renderer / "shaders").mkdir()
    (renderer / "shaders" / "terrain.fxo").write_bytes(b"fx")
    evidence = _evidence(w, lines=lines)
    assert _select(w, evidence)[0] == []
    (renderer / "shaders" / "terrain.fxo").write_bytes(b"other fx")
    _everything(w, evidence, "renderer")


@WINDOWS_ONLY
def test_a_root_inside_the_tree_that_cannot_be_walked_whole_bounds_no_reader(world, monkeypatch):
    """The root's rules come before the tree's: a dangling link under the
    renderer folder makes the reader of its DLL unbounded."""
    w = world
    renderer, lines = _with_renderer_root(w, monkeypatch)
    gone = w.tmp / "gone_shaders"
    gone.mkdir()
    _junction(renderer / "shaders", gone)
    gone.rmdir()
    evidence = _assembled(w, lines=lines)
    assert any("could not be walked whole" in reason
               for reason in evidence["natives"]["tests/test_native_a.py"]["unbounded"])
    assert evidence["natives"]["tests/test_native_b.py"]["unbounded"] == []


@WINDOWS_ONLY
def test_a_reader_recorded_by_an_alias_is_judged_by_where_it_resolves(world):
    """A path through a junction outside every root that resolves into the
    game root: covered by that root, and unbounded when the root is partial."""
    w = world
    alias = w.tmp / "alias"
    _junction(alias, w.game)
    lines = _lines(w)
    lines["tests/test_native_b.py"].append(("R", alias / "Data" / "config.meg"))
    assert _assembled(w, lines=lines)["natives"]["tests/test_native_b.py"]["unbounded"] == []
    gone = w.tmp / "gone_art"
    gone.mkdir()
    _junction(w.game / "Art", gone)
    gone.rmdir()
    reasons = _assembled(w, lines=lines)["natives"]["tests/test_native_b.py"]["unbounded"]
    assert any("could not be walked whole" in reason for reason in reasons), reasons


def test_a_tree_file_that_only_case_folds_into_a_root_stays_tracked(world, monkeypatch):
    """On a case-sensitive folder tededit/Native is not the tededit/native
    root, but case-folded containment says it is. The root's walk never
    sees the file, so the reader must still fingerprint it as a tree file
    (simulated: the fold maps a sibling folder onto the root)."""
    w = world
    renderer, lines = _with_renderer_root(w, monkeypatch)
    _write(w.repo, "tededit/sibling/core2.py", "X = 1\n")
    _git(w.repo, "add", ".")
    _git(w.repo, "commit", "-qm", "sibling")
    lines["tests/test_native_b.py"].append(("X", w.repo / "tededit/sibling/core2.py"))
    real = os.path.normcase
    folded = f"{os.sep}tededit{os.sep}sibling", f"{os.sep}tededit{os.sep}native"
    monkeypatch.setattr(os.path, "normcase", lambda path: real(path).replace(*folded))
    evidence = _evidence(w, lines=lines)
    data = json.loads(evidence.read_text(encoding="utf-8"))
    assert "<root>/tededit/sibling/core2.py" in data["natives"]["tests/test_native_b.py"]["files"]
    _write(w.repo, "tededit/sibling/core2.py", "X = 2\n")
    assert "tests/test_native_b.py" in _select(w, evidence)[0]


def _fold(monkeypatch, alias, onto):
    """Simulate a case-sensitive folder: case folding maps the sibling
    ``alias`` onto ``onto`` although on disk they are two places."""
    real = os.path.normcase
    pair = real(str(alias)), real(str(onto))
    monkeypatch.setattr(os.path, "normcase", lambda path: real(path).replace(*pair))


@WINDOWS_ONLY
def test_a_tree_read_that_only_folds_into_a_partial_root_is_unbounded(world, monkeypatch):
    """Folding may widen: a tree file whose folded path lies in a root that
    could not be walked whole bounds its reader, though on exact evidence
    the file is beside the root (negative control: without the fold it is
    an ordinary tree file)."""
    w = world
    renderer, lines = _with_renderer_root(w, monkeypatch)
    gone = w.tmp / "gone_shaders"
    gone.mkdir()
    _junction(renderer / "shaders", gone)
    gone.rmdir()
    _write(w.repo, "tededit/sibling/core2.py", "X = 1\n")
    _git(w.repo, "add", ".")
    _git(w.repo, "commit", "-qm", "sibling")
    lines["tests/test_native_b.py"].append(("X", w.repo / "tededit/sibling/core2.py"))
    assert _assembled(w, lines=lines)["natives"]["tests/test_native_b.py"]["unbounded"] == []
    _fold(monkeypatch, w.repo / "tededit" / "sibling", renderer)
    reasons = _assembled(w, lines=lines)["natives"]["tests/test_native_b.py"]["unbounded"]
    assert any("could not be walked whole" in reason for reason in reasons), reasons


def test_a_file_appearing_beside_a_root_in_a_tree_selects_everything_whatever_folding_says(world, monkeypatch):
    """The native looked for tededit/sibling/new.cfg and found nothing: its
    appearance is a file set change, even though case folding would put
    the sibling folder inside the tededit/native root."""
    w = world
    renderer, lines = _with_renderer_root(w, monkeypatch)
    (w.repo / "tededit" / "sibling").mkdir()
    _fold(monkeypatch, w.repo / "tededit" / "sibling", renderer)
    lines["tests/test_native_b.py"].append(("R", f"{w.repo / 'tededit/sibling/new.cfg'}\t-"))
    evidence = _evidence(w, lines=lines)
    assert _select(w, evidence)[0] == []
    _write(w.repo, "tededit/sibling/new.cfg", "appeared")
    _everything(w, evidence, "new.cfg")


def test_case_sensitive_sibling_roots_are_neither_merged_nor_pruned(tmp_path, monkeypatch):
    """TEDEDIT_GAME=.../Data and TEDEDIT_REAL_MAP=.../data/map.ted on a
    case-sensitive folder: the map is its own root, not part of the game's."""
    game, maps = tmp_path / "audit" / "Data", tmp_path / "audit" / "data_sibling"
    game.mkdir(parents=True)
    maps.mkdir()
    (maps / "map.ted").write_bytes(b"ted")
    _fold(monkeypatch, maps, game)
    roots = REAL_DECLARED_ROOTS(TOOLS.parent, {"TEDEDIT_GAME": str(game), "TEDEDIT_REAL_MAP": str(maps / "map.ted")})
    assert roots["real map"] == maps / "map.ted" and roots["game TEDEDIT_GAME"] == game


def test_a_read_that_only_folds_into_a_root_keeps_the_outside_safeguard(world, monkeypatch):
    w = world
    stray = w.tmp / "roots" / "game_sibling"
    stray.mkdir()
    (stray / "map.ted").write_bytes(b"ted")
    _fold(monkeypatch, stray, w.game)
    lines = _lines(w)
    lines["tests/test_native_b.py"].append(("R", stray / "map.ted"))
    reasons = _assembled(w, lines=lines)["natives"]["tests/test_native_b.py"]["unbounded"]
    assert any("outside the trees and the declared roots" in reason for reason in reasons), reasons


def test_folders_whose_names_differ_only_in_case_are_both_walked(world, monkeypatch):
    """On a case-sensitive folder, A and a are two places: the walk tells
    folders apart by their file identity, never by a case-folded path (the
    real paths are made to differ only in case here)."""
    w = world
    for name in ("first", "second"):
        (w.game / name).mkdir()
        (w.game / name / "asset.dat").write_bytes(name.encode())
    real = os.path.realpath
    cased = {os.path.normcase(str(w.game / "first")): str(w.game / "Case"),
             os.path.normcase(str(w.game / "second")): str(w.game / "case")}
    monkeypatch.setattr(os.path, "realpath", lambda path, **kw: cased.get(os.path.normcase(str(path)), real(path, **kw)))
    table = select_natives.walk_root(w.game)["files"]
    assert "first/asset.dat" in table and "second/asset.dat" in table, sorted(table)


def test_a_root_folder_that_cannot_be_identified_makes_its_readers_unbounded(world, monkeypatch):
    """A provider failing on the root itself: recorded as unreadable, the
    evidence still assembles and the root's readers are unbounded."""
    w = world
    real = select_natives._folder_identity

    def failing(path):
        if os.path.normcase(str(path)) == os.path.normcase(str(w.game)):
            raise OSError(5, "provider error")
        return real(path)
    monkeypatch.setattr(select_natives, "_folder_identity", failing)
    assert select_natives.unwalkable(select_natives.walk_root(w.game)["files"]) == ["/"]
    evidence = _assembled(w)
    assert any("could not be walked whole" in reason
               for reason in evidence["natives"]["tests/test_native_a.py"]["unbounded"])   # a reads game/Data


def test_the_real_roots_cover_the_interpreter_and_bundled_native_libraries():
    """numpy's wheel loads its DLLs from numpy.libs with no event the tracer
    sees: the declared roots must hold that folder, and a root's walk must
    list its files."""
    import site
    roots = REAL_DECLARED_ROOTS(TOOLS.parent, {})
    forms = [select_natives._canonical(path) for path in roots.values()]
    for folder in [sys.base_prefix, sys.prefix, *site.getsitepackages(), site.getusersitepackages()]:
        assert select_natives._under(select_natives._canonical(folder), set(forms)), folder
    assert any(path == TOOLS.parent / "tededit" / "native" for path in roots.values())
    assert any(name.startswith("game") for name in roots) and "steam libraries" in roots
    numpy_libs = [Path(folder) / "numpy.libs" for folder in [*site.getsitepackages(), site.getusersitepackages()]
                  if (Path(folder) / "numpy.libs").is_dir()]
    if not numpy_libs:
        pytest.skip("numpy.libs is not installed here")
    holder = next(path for path in roots.values()
                  if select_natives._under(select_natives._canonical(numpy_libs[0]), {select_natives._canonical(path)}))
    walked = select_natives._walk(numpy_libs[0], drop=select_natives._bytecode)
    assert walked and all(entry[0] >= 0 for name, entry in walked.items() if not name.endswith("/"))
    assert select_natives._under(select_natives._canonical(numpy_libs[0]), {select_natives._canonical(holder)})


def test_a_root_the_kernel_is_when_it_is_not_in_git(tmp_path):
    loose = tmp_path / "loose" / "tools"
    loose.mkdir(parents=True)
    roots = REAL_DECLARED_ROOTS(TOOLS.parent, {"TEDEDIT_FORMAT_DIR": str(loose)})
    assert roots["kernel"] == loose


def test_the_in_repo_kernel_is_covered_by_the_ted_edit_tree() -> None:
    no_override: dict[str, str] = {}
    assert select_natives.kernel_folder(TOOLS.parent, no_override) == TOOLS.parent / "kernel"
    assert select_natives.kernel_tree(TOOLS.parent, no_override) is None
    assert "kernel" not in REAL_DECLARED_ROOTS(TOOLS.parent, no_override)


def test_the_real_map_and_game_variable_are_roots(tmp_path):
    roots = REAL_DECLARED_ROOTS(TOOLS.parent, {"TEDEDIT_REAL_MAP": str(tmp_path / "m.ted"),
                                               "TEDEDIT_GAME": str(tmp_path / "game")})
    assert roots["real map"] == tmp_path / "m.ted" and roots["game TEDEDIT_GAME"] == tmp_path / "game"


# --- D: stability between the snapshots, and while hashing ------------------------------------

@pytest.mark.parametrize("change", [
    lambda w: (w.game / "Data" / "late.meg").write_bytes(b"late"),          # a root gained a file
    lambda w: (w.python / "numpy.libs" / "libopenblas.dll").write_bytes(b"other"),
    lambda w: _write(w.repo, "tededit/late.py", "X = 1\n"),                 # an untracked tree file
    lambda w: _write(w.repo, "late.ted", "ignored"),                        # an ignored one
    lambda w: _write(w.repo, "tededit/core.py", "def core():\n    return 1\n"),   # same bytes, new mtime
    lambda w: _git(w.kernel, "commit", "-q", "--allow-empty", "-m", "moved"),     # the kernel's HEAD
])
def test_any_change_between_the_snapshots_is_reported(world, change):
    w = world
    before = select_natives.snapshot(w.repo, ENV)
    time.sleep(0.01)
    change(w)
    assert select_natives.compare_snapshots(before, select_natives.snapshot(w.repo, ENV))


def test_an_environment_change_between_the_snapshots_is_reported(world):
    w = world
    before = select_natives.snapshot(w.repo, ENV)
    after = select_natives.snapshot(w.repo, dict(ENV, LATE_VARIABLE="1"))
    assert select_natives.compare_snapshots(before, after) == ["the environment"]


def test_identical_snapshots_compare_equal(world):
    w = world
    assert select_natives.compare_snapshots(select_natives.snapshot(w.repo, ENV),
                                            select_natives.snapshot(w.repo, ENV)) == []


def test_the_run_s_own_artifacts_stay_out_of_the_snapshots(world):
    w = world
    log, results = w.game / "natives.log", w.game / "natives-results-x"
    before = select_natives.snapshot(w.repo, ENV, excluded=[log, results])
    log.write_text("log", encoding="utf-8")
    (results / "001").mkdir(parents=True)
    after = select_natives.snapshot(w.repo, ENV, excluded=[log, results])
    assert select_natives.compare_snapshots(before, after) == []


@pytest.mark.parametrize("victim", ["root", "tree"])
def test_a_file_that_changes_while_it_is_hashed_invalidates_the_evidence(world, monkeypatch, victim):
    w = world
    target = w.game / "Data" / "config.meg" if victim == "root" else w.repo / "tededit" / "core.py"
    real = select_natives._sha256

    def hashing(path):
        digest = real(path)
        if Path(path) == target:
            time.sleep(0.01)
            target.write_bytes(target.read_bytes() + b"\n")
        return digest
    monkeypatch.setattr(select_natives, "_sha256", hashing)
    evidence = _assembled(w)
    assert any("changed while it was hashed" in reason for reason in evidence["invalid"]), evidence["invalid"]


def test_an_input_that_changed_during_the_run_invalidates_the_evidence(world):
    """The kernel module the tests ran was edited before assembly: its new
    hash was never tested."""
    w = world
    module = w.kernel / "formats" / "grammar.py"
    seen = select_natives.identity(module)
    time.sleep(0.01)
    module.write_text("G = 'edited after it ran'\n", encoding="utf-8")
    lines = _lines(w)
    lines["tests/test_native_a.py"] = [item for item in lines["tests/test_native_a.py"]
                                       if item != ("X", w.kernel / "formats/grammar.py")]
    lines["tests/test_native_a.py"].append(("X", f"{module}\t{seen}"))
    evidence = _evidence(w, lines=lines)
    data = json.loads(evidence.read_text(encoding="utf-8"))
    assert data["invalid"] and "grammar.py changed during the run" in data["invalid"][0]
    _everything(w, evidence, "invalid")


# --- what makes a native file unbounded --------------------------------------------------------

def test_a_read_outside_the_trees_and_roots_makes_its_reader_unbounded(world):
    """The roots are declarations: the trace checks them. An undeclared input
    (here a settings file, then a missing one and a listed folder) is never
    silently out of the evidence."""
    w = world
    stray = w.tmp / "elsewhere"
    stray.mkdir()
    (stray / "settings.ini").write_text("x", encoding="utf-8")
    for line in [("R", stray / "settings.ini"), ("R", f"{stray / 'missing.cfg'}\t-"), ("L", f"code\t{stray}")]:
        lines = _lines(w)
        lines["tests/test_native_b.py"].append(line)
        evidence = _assembled(w, lines=lines)
        reasons = evidence["natives"]["tests/test_native_b.py"]["unbounded"]
        assert any("outside the trees and the declared roots" in reason for reason in reasons), (line, reasons)


def test_reads_under_the_windows_folder_are_machine_scope(world):
    w = world
    lines = _lines(w)
    lines["tests/test_native_b.py"].append(("D", Path(select_natives.WINDOWS) / "System32" / "opengl32.dll"))
    evidence = _assembled(w, lines=lines)
    assert evidence["natives"]["tests/test_native_b.py"]["unbounded"] == []


def test_a_read_under_an_ephemeral_folder_makes_its_reader_unbounded(world):
    w = world
    _write(w.repo, ".pytest_cache/v/cache/lastfailed", "{}")
    lines = _lines(w)
    lines["tests/test_native_b.py"].append(("R", w.repo / ".pytest_cache/v/cache/lastfailed"))
    evidence = _assembled(w, lines=lines)
    assert any("ephemeral" in reason for reason in evidence["natives"]["tests/test_native_b.py"]["unbounded"])


def test_a_file_read_before_the_run_wrote_it_makes_its_reader_unbounded(world):
    """An r+ open reads the pre-run content and writes: the dependency on the
    content before the run cannot be fingerprinted after it."""
    w = world
    settings = w.tmp / "settings.ini"
    settings.write_text("old", encoding="utf-8")
    seen = select_natives.identity(settings)
    started = time.time_ns() + 1
    settings.write_text("new content", encoding="utf-8")
    lines = _lines(w)
    lines["tests/test_native_b.py"] += [("R", f"{settings}\t{seen}"), ("W", settings)]
    evidence = _evidence(w, lines=lines, started_ns=started)
    files, selection = _select(w, evidence)
    assert files == ["tests/test_native_b.py"] and "before the run" in selection.reasons[files[0]][0]


def test_the_null_device_opened_read_write_is_not_a_dependency(world):
    w = world
    lines = _lines(w)
    for raw in (os.devnull, os.path.abspath(os.devnull)):
        lines["tests/test_native_b.py"] += [("R", f"{raw}\t{select_natives.identity(raw)}"), ("W", raw)]
    evidence = _assembled(w, lines=lines, started_ns=time.time_ns() + 10**12)
    assert evidence["natives"]["tests/test_native_b.py"]["unbounded"] == []


def test_a_file_the_run_wrote_and_then_read_is_an_output(world):
    w = world
    started = time.time_ns() - 1
    made = w.tmp / "made.txt"
    made.write_text("made by the run", encoding="utf-8")
    lines = _lines(w)
    lines["tests/test_native_b.py"] += [("W", made), ("R", made)]
    evidence = _evidence(w, lines=lines, started_ns=started)
    assert _select(w, evidence)[0] == []


def test_outputs_of_the_run_are_not_evidence(world):
    """Files the run wrote or created folders for are outputs; a tracked file
    stays evidence even inside a created folder."""
    w = world
    scratch = w.tmp / "scratch"
    scratch.mkdir()
    (scratch / "made.txt").write_text("x", encoding="utf-8")
    lines = _lines(w)
    lines["tests/test_native_b.py"] += [("M", scratch), ("R", scratch / "made.txt"), ("L", f"code\t{scratch}"),
                                        ("M", w.repo / "tests"), ("R", w.repo / "tests/helper.py"),
                                        ("X", w.tmp / "gone.py")]
    evidence = _evidence(w, lines=lines)
    data = json.loads(evidence.read_text(encoding="utf-8"))
    entry = data["natives"]["tests/test_native_b.py"]
    assert "<root>/tests/helper.py" in entry["files"]
    assert any("gone.py" in reason for reason in entry["unbounded"])       # neither an output nor declared
    assert not any("scratch" in reason for reason in entry["unbounded"])


def test_assembly_stays_fast_with_many_outputs(world):
    """The real suite records about 1,000 created folders and 40,000 written
    files; checking each read against them must not be quadratic."""
    w = world
    made = w.tmp / "made"
    lines = _lines(w)
    lines["tests/test_native_b.py"] += [("M", made / str(index)) for index in range(2000)]
    lines["tests/test_native_b.py"] += [("W", made / str(index % 2000) / f"{index}.txt") for index in range(40000)]
    lines["tests/test_native_b.py"] += [("R", made / str(index % 2000) / f"{index}.txt") for index in range(40000)]
    began = time.perf_counter()
    _assembled(w, lines=lines)
    assert time.perf_counter() - began < 20


def test_bytecode_caches_are_not_evidence(world):
    w = world
    cache = w.repo / "tededit" / "__pycache__"
    _write(cache, "core.cpython-312.pyc", "pyc")
    lines = _lines(w)
    lines["tests/test_native_a.py"].append(("R", cache / "core.cpython-312.pyc"))
    evidence = _evidence(w, lines=lines)
    (cache / "core.cpython-312.pyc").write_bytes(b"other")
    assert _select(w, evidence)[0] == []


def test_a_traced_file_that_vanished_makes_its_reader_unbounded(world):
    w = world
    lines = _lines(w)
    lines["tests/test_native_b.py"].append(("R", f"{w.repo / 'tededit/gone.txt'}\t1 2 3"))
    evidence = _assembled(w, lines=lines)
    assert any("gone by the end" in reason for reason in evidence["natives"]["tests/test_native_b.py"]["unbounded"])


def test_a_process_still_running_makes_its_file_unbounded(world):
    w = world
    evidence = _evidence(w, censuses={"tests/test_native_b.py": _census(101, active=1)})
    files, selection = _select(w, evidence)
    assert files == ["tests/test_native_b.py"] and "still ran" in selection.reasons[files[0]][0]


def test_a_trace_without_an_end_record_makes_its_file_unbounded(world):
    """No job exit notification and no tracer exit line: the process may not
    have ended before the evidence was assembled."""
    w = world
    folder = w.tmp / "run" / "001.trace"
    _trace(folder, 101, "tests/test_native_b.py", [], exit=False)
    unended = select_natives.assemble([("tests/test_native_b.py", folder, _census(101, exited=[]))], w.repo)
    assert any("no end record" in reason for reason in unended["natives"]["tests/test_native_b.py"]["unbounded"])
    killed = select_natives.assemble([("tests/test_native_b.py", folder, _census(101))], w.repo)
    assert killed["natives"]["tests/test_native_b.py"]["unbounded"] == []      # the job saw it end
    other = w.tmp / "run" / "002.trace"
    _trace(other, 102, "tests/test_native_b.py", [])
    exited = select_natives.assemble([("tests/test_native_b.py", other, _census(102, exited=[]))], w.repo)
    assert exited["natives"]["tests/test_native_b.py"]["unbounded"] == []      # its own exit line


def test_a_process_without_a_trace_makes_its_file_unbounded(world):
    w = world
    evidence = _evidence(w, censuses={"tests/test_native_b.py": _census(101, extra=[(999, sys.executable)])})
    files, selection = _select(w, evidence)
    assert files == ["tests/test_native_b.py"] and "999" in selection.reasons["tests/test_native_b.py"][0]


def test_a_console_host_needs_no_trace(world):
    w = world
    host = os.path.join(select_natives.WINDOWS, "System32", "conhost.exe")
    evidence = _evidence(w, censuses={"tests/test_native_b.py": _census(101, extra=[(7, host)])})
    assert _select(w, evidence)[0] == []


@pytest.mark.parametrize("census", [None, {"total": 3, "processes": [[101, sys.executable]]},
                                    {"total": 2, "processes": [[101, sys.executable], [8, None]]},
                                    {"total": 2, "processes": [[101, sys.executable], [101, sys.executable]]}])
def test_an_incomplete_census_makes_the_file_unbounded(world, census):
    w = world
    evidence = _evidence(w, censuses={"tests/test_native_b.py": census})
    assert _select(w, evidence)[0] == ["tests/test_native_b.py"]


def test_a_reused_process_id_needs_a_header_for_each_process(world):
    w = world
    evidence = _assembled(w, censuses={"tests/test_native_b.py": _census(101, 101)})
    assert evidence["natives"]["tests/test_native_b.py"]["unbounded"]           # one header, two processes
    with open(w.tmp / "run" / "001.trace" / "101.trace", "a", encoding="utf-8") as handle:
        handle.write("H\t101 1\ttests/test_native_b.py\n")
    processes = [("tests/test_native_b.py", w.tmp / "run" / "001.trace", _census(101, 101))]
    state = select_natives.snapshot(w.repo, ENV)
    assert select_natives.assemble(processes, w.repo, state)["natives"]["tests/test_native_b.py"]["unbounded"] == []


def test_a_tracer_error_makes_the_file_unbounded(world):
    w = world
    lines = _lines(w)
    lines["tests/test_native_a.py"].append(("E", "open: ValueError: boom"))
    evidence = _evidence(w, lines=lines)
    assert _select(w, evidence)[0] == ["tests/test_native_a.py"]


def test_a_trace_labelled_for_another_file_makes_the_file_unbounded(world):
    w = world
    folder = w.tmp / "run" / "009.trace"
    _trace(folder, 555, "tests/test_native_a.py", [])
    built = select_natives.assemble([("tests/test_native_b.py", folder, _census(555))], w.repo)
    assert any("labelled" in reason for reason in built["natives"]["tests/test_native_b.py"]["unbounded"])


# --- stale or unusable evidence ------------------------------------------------------------------------

def test_missing_evidence_selects_everything(world):
    _everything(world, world.tmp / "none.json", "no evidence")


@pytest.mark.parametrize("change", [
    lambda e: e.update(format=2),
    lambda e: e.update(kind="other"),
    lambda e: e["run"].update(verdict="NOT GREEN"),
    lambda e: e["run"].update(natives=["tests/test_native_a.py"]),
    lambda e: e.pop("trees"),
    lambda e: e.pop("roots"),
    lambda e: e.update(roots={}),
    lambda e: e["trees"]["<root>"].pop("others"),
    lambda e: e["roots"]["game"].pop("files"),
    lambda e: e["natives"]["tests/test_native_a.py"].pop("listed"),
    lambda e: e["natives"]["tests/test_native_a.py"]["files"].append("<root>/never_fingerprinted.py"),
    lambda e: e.update(invalid=["something changed"]),
    lambda e: e.pop("excluded"),
])
def test_evidence_of_another_shape_selects_everything(built, change):
    w, evidence = built
    data = json.loads(evidence.read_text(encoding="utf-8"))
    change(data)
    evidence.write_text(json.dumps(data), encoding="utf-8")
    _everything(w, evidence)


def test_unreadable_evidence_selects_everything(built):
    w, evidence = built
    evidence.write_text("{not json", encoding="utf-8")
    _everything(w, evidence)


def test_another_kernel_location_selects_everything(built):
    w, evidence = built
    _everything(w, evidence, env=dict(ENV, TEDEDIT_FORMAT_DIR=str(w.tmp / "elsewhere")))


@pytest.mark.parametrize("name", ["PATH", "TEMP", "LOCALAPPDATA", "QSG_RHI_BACKEND", "QT_SCALE_FACTOR",
                                  "SOME_NEW_VARIABLE", "TEDEDIT_NATIVE_COLD_CACHE"])
def test_any_inherited_variable_is_environment(built, name):
    w, evidence = built
    _everything(w, evidence, name, env=dict(ENV, **{name: "changed"}))


@pytest.mark.parametrize("name", ["AUTOMATION_SESSION_ID", "WT_SESSION", "PWD", "PYTHONDONTWRITEBYTECODE",
                                  "TEDEDIT_NATIVE_RUN_TOKEN", "QT_QPA_PLATFORM"])
def test_listed_volatile_variables_are_not_environment(built, name):
    w, evidence = built
    assert _select(w, evidence, env=dict(ENV, **{name: "changed"}))[0] == []


def test_variable_values_never_reach_the_evidence_file(world, monkeypatch):
    w = world
    monkeypatch.setitem(ENV, "SERVICE_API_KEY", "secret-value-123")
    text = _evidence(w).read_text(encoding="utf-8")
    assert "SERVICE_API_KEY" in text and "secret-value-123" not in text


def test_another_interpreter_or_package_set_selects_everything(built, monkeypatch):
    w, evidence = built
    real = select_natives.environment_fingerprint

    def upgraded(env=None):
        found = real(env)
        found["distributions"] = found["distributions"] + ["PySide6==99.0"]
        return found
    monkeypatch.setattr(select_natives, "environment_fingerprint", upgraded)
    _everything(w, evidence, "distributions")


def test_a_changed_machine_selects_everything(built, monkeypatch):
    w, evidence = built
    real = select_natives.machine_identity
    monkeypatch.setattr(select_natives, "machine_identity", lambda: dict(real(), display_drivers=["Another GPU 1.0"]))
    _everything(w, evidence, "machine")


def test_a_tree_git_cannot_read_selects_everything(built, monkeypatch):
    w, evidence = built

    def broken(root, *args):
        raise subprocess.CalledProcessError(128, "git")
    monkeypatch.setattr(select_natives, "_git", broken)
    _everything(w, evidence)


def test_a_selector_failure_selects_everything(built, monkeypatch):
    w, evidence = built
    monkeypatch.setattr(select_natives, "classify", lambda *args: 1 / 0)
    _write(w.repo, "tededit/core.py", "def core():\n    return 11\n")
    _everything(w, evidence, "selector failed")


def test_the_seconds_estimate_comes_from_the_evidence_run(built):
    w, evidence = built
    _write(w.repo, "tededit/core.py", "def core():\n    return 10\n")
    selection = _select(w, evidence)[1]
    assert selection.seconds(selection.files) == 90.0 and selection.seconds(selection.natives) == 180.0
    assert "1.5 of 3.0 min" in select_natives.describe(selection)[0]


@pytest.mark.parametrize("prefix, path, status, verdict", [
    ("<root>", "docs/a.md", "modified", "none"), ("<root>", "notes.md", "added", "listers"),
    ("<root>", "tests/golden/x.png", "modified", "none"), ("<root>", "tededit/a.py", "modified", "none"),
    ("<root>", "tededit/a.py", "added", "all"), ("<root>", "tededit/a.py", "deleted", "all"),
    ("<root>", "tests/test_x.py", "added", "listers"), ("<root>", "tests/test_x.py", "deleted", "listers"),
    ("<root>", "tests/test_native_x.py", "added", "all"), ("<root>", "tests/test_native_x.py", "modified", "self"),
    ("<root>", "tededit/__init__.py", "modified", "none"), ("<root>", "tests/conftest.py", "modified", "all"),
    ("<root>", "x/conftest.py", "added", "all"), ("<root>", "lib/thing.pth", "added", "all"),
    ("<root>", "tededit/style.qss", "modified", "all"), ("<root>", ".gitignore", "modified", "all"),
    ("<root>", "native/tedrender/src.cpp", "modified", "all"), ("<root>", "tools/native_results.py", "modified", "all"),
    ("<root>", "tededit/new/", "added", "all"), ("<kernel>", "tools/tests/test_k.py", "added", "listers"),
    ("<kernel>", "tools/run_natives.py", "modified", "none"), ("<kernel>", "tools/x.dat", "modified", "all"),
])
def test_classify(prefix, path, status, verdict):
    assert select_natives.classify(prefix, path, status)[0] == verdict


def test_a_traced_offscreen_test_is_not_allowlisted():
    assert select_natives.classify("<root>", "tests/test_x.py", "deleted", {"<root>/tests/test_x.py"})[0] == "all"


# --- the scope is part of the interface ---------------------------------------------------------------

def test_the_scope_and_the_nightly_backstop_are_in_the_help():
    text = select_natives.parser().format_help()
    assert "machine drift" in text.lower() and "nightly full run" in text


def test_the_selector_prints_the_scope_first(built, monkeypatch, capsys):
    w, evidence = built
    monkeypatch.setattr(select_natives, "ROOT", w.repo)
    monkeypatch.setattr(os, "environ", dict(ENV))
    select_natives.main(["--evidence", str(evidence)])
    assert capsys.readouterr().err.startswith(select_natives.SCOPE)


# --- the census: a real surviving descendant ---------------------------------------------------------

DESCENDANT = ("import subprocess, sys; subprocess.Popen([sys.executable, '-c', 'import time; time.sleep({})'], "
              "creationflags=getattr(subprocess, 'DETACHED_PROCESS', 0))")


@pytest.mark.skipif(sys.platform != "win32", reason="the process census is a Windows job object")
def test_the_census_waits_until_a_surviving_descendant_has_ended():
    """The started process exits at once; its child lives 3 s longer. The
    census must wait for it, not report the moment the first one ended."""
    census = select_natives.Census()
    began = time.monotonic()
    process = census.start(subprocess.Popen, [sys.executable, "-c", DESCENDANT.format(3)])
    assert process.wait(timeout=60) == 0
    result = census.result(quiet_seconds=60)
    census.close()
    assert result["active"] == 0 and result["total"] == 2 and len(result["exited"]) == 2, result
    assert time.monotonic() - began >= 2.5


@pytest.mark.skipif(sys.platform != "win32", reason="the process census is a Windows job object")
def test_a_descendant_alive_at_the_deadline_makes_the_file_unbounded():
    census = select_natives.Census()
    process = census.start(subprocess.Popen, [sys.executable, "-c", DESCENDANT.format(60)])
    assert process.wait(timeout=60) == 0
    result = census.result(quiet_seconds=1)
    census.close()
    try:
        assert result["active"] == 1, result
        assert "still ran" in select_natives.untraced("001.trace", result, [])[0]
    finally:
        for pid, _ in result["processes"]:
            if pid != process.pid:
                try:
                    os.kill(pid, signal.SIGTERM)
                except OSError:
                    pass


# --- the tracer ----------------------------------------------------------------------------------------

def test_the_tracer_records_both_modes_of_a_read_write_open(tmp_path):
    trace = tmp_path / "trace"
    targets = {name: tmp_path / f"{name}.txt" for name in ("plus", "append", "rdwr")}
    for target in targets.values():
        target.write_text("x", encoding="utf-8")
    env = dict(os.environ, TEDEDIT_NATIVE_TRACE_DIR=str(trace), PYTHONPATH=str(select_natives.TRACE_DIR))
    code = (f"import os; open(r'{targets['plus']}', 'r+').close(); open(r'{targets['append']}', 'a+').close(); "
            f"os.close(os.open(r'{targets['rdwr']}', os.O_RDWR))")
    subprocess.run([sys.executable, "-c", code], env=env, check=True)
    (path,) = trace.glob("*.trace")
    recorded = select_natives.read_trace(path)
    for name, target in targets.items():         # one file per mode: no open covers for another
        assert str(target) in recorded["R"], name
        assert str(target) in recorded["W"], name


FRAMED_SCRIPT = r'''
import os, sys, _pytest
stdlib = os.path.dirname(os.__file__)
reader, caller = {"os": os}, {}
exec(compile("def read(path):\n    return os.listdir(path)\n", os.path.join(stdlib, sys.argv[2]), "exec"), reader)
exec(compile("def call(read, path):\n    return read(path)\n",
             os.path.join(os.path.dirname(_pytest.__file__), "framed_caller.py"), "exec"), caller)
caller["call"](reader["read"], sys.argv[1])
'''


@pytest.mark.parametrize("reader, label", [
    (os.path.join("SITE-PACKAGES", "example", "reader.py"), "code"),   # a package: never exempt
    (os.path.join("json", "framed_reader.py"), "pytest"),               # control: the standard library is
])
def test_the_tracer_exempts_only_frames_exactly_in_the_standard_library(tmp_path, reader, label):
    """A listing made by code under Lib/SITE-PACKAGES (Windows keeps that
    spelling in module file names) and called from pytest is the code's:
    exempting the frame would drop its reader."""
    trace, listed = tmp_path / "trace", tmp_path / "listed"
    listed.mkdir()
    env = dict(os.environ, TEDEDIT_NATIVE_TRACE_DIR=str(trace), PYTHONPATH=str(select_natives.TRACE_DIR))
    subprocess.run([sys.executable, "-c", FRAMED_SCRIPT, str(listed), reader], env=env, check=True)
    (path,) = trace.glob("*.trace")
    labels = {lister for lister, folder in select_natives.read_trace(path)["L"] if folder == str(listed)}
    assert labels == {label}


TRACED_SCRIPT = r'''
import importlib, os, subprocess, sys
name = open(sys.argv[1], encoding="utf-8").read().strip()
importlib.import_module(name)                                  # a module reached only by a computed name
import unicodedata                                             # an extension module: no "open" event
os.listdir(sys.argv[2])
os.makedirs(sys.argv[3], exist_ok=True)
with open(os.path.join(sys.argv[3], "out.txt"), "w") as handle:
    handle.write("x")
flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
subprocess.run([sys.executable, "-c", "import child_mod"], check=True, creationflags=flags,
               env=dict(os.environ, PYTHONPATH=os.environ["PYTHONPATH"] + os.pathsep + sys.argv[4]))
if len(sys.argv) > 5:
    subprocess.run([sys.executable, "-I", "-c", "pass"], check=True)   # isolated: no tracer
'''


def _traced_run(tmp_path, untraced=False):
    """Run TRACED_SCRIPT under the tracer and a Census, inside a work tree;
    (work tree, trace folder, census)."""
    work = tmp_path / "work"
    (work / "mods").mkdir(parents=True)
    (work / "mods" / "dynamic_target.py").write_text("VALUE = 1\n", encoding="utf-8")
    (work / "child").mkdir()
    (work / "child" / "child_mod.py").write_text("C = 1\n", encoding="utf-8")
    (work / "name.txt").write_text("dynamic_target\n", encoding="utf-8")
    (work / "listed").mkdir()
    script = work / "script.py"
    script.write_text(TRACED_SCRIPT, encoding="utf-8")
    # Cached bytecode: the import system then reads the .pyc, never the source,
    # so only the executed-code records can name these modules.
    clean = {name: value for name, value in os.environ.items() if name != "PYTHONDONTWRITEBYTECODE"}
    subprocess.run([sys.executable, "-m", "compileall", "-q", str(work / "mods"), str(work / "child")],
                   check=True, env=clean)
    trace = tmp_path / "trace"
    env = dict(os.environ, TEDEDIT_NATIVE_TRACE_DIR=str(trace), TEDEDIT_NATIVE_TRACE_LABEL="tests/test_native_t.py",
               PYTHONPATH=os.pathsep.join([str(select_natives.TRACE_DIR), str(work / "mods")]))
    args = [sys.executable, str(script), str(work / "name.txt"), str(work / "listed"), str(work / "out"),
            str(work / "child")] + (["untraced"] if untraced else [])
    census = select_natives.Census()
    process = census.start(subprocess.Popen, args, env=env, cwd=work)     # as the runner: cwd is the tree
    assert process.wait(timeout=120) == 0
    result = census.result()
    census.close()
    return work, trace, result


def _python_roots():
    """The interpreter's own folders as roots, without their (slow) hashes:
    membership is all the assembly needs from them here."""
    import site
    folders = {sys.base_prefix, sys.prefix, *site.getsitepackages(), site.getusersitepackages()}
    roots = {f"r{index}": {"path": Path(folder).as_posix(), "kind": "dir", "files": {}}
             for index, folder in enumerate(sorted(folders))}
    roots["tracer"] = {"path": select_natives.TRACE_DIR.as_posix(), "kind": "dir", "files": {}}
    return {"environment": {}, "trees": {}, "roots": roots}


@pytest.mark.skipif(sys.platform != "win32", reason="the process census is a Windows job object")
def test_the_tracer_records_what_every_process_ran_and_read(tmp_path):
    work, trace, census = _traced_run(tmp_path)
    assert census["total"] == len(census["processes"]) >= 2
    evidence = select_natives.assemble([("tests/test_native_t.py", trace, census)], work, _python_roots())
    entry = evidence["natives"]["tests/test_native_t.py"]
    assert entry["unbounded"] == [], entry["unbounded"]
    files = set(entry["files"])
    for name in ("script.py", "mods/dynamic_target.py", "child/child_mod.py", "name.txt"):
        assert f"<root>/{name}" in files, name
    assert "<root>/listed" in entry["listed"]
    assert not any("out.txt" in name for name in files)                     # an output
    assert entry["processes"] == 2
    recorded = [select_natives.read_trace(path) for path in trace.glob("*.trace")]
    assert any(name.lower().endswith("unicodedata.pyd") for item in recorded for name in item["X"])


@pytest.mark.skipif(sys.platform != "win32", reason="the process census is a Windows job object")
def test_the_tracer_s_reads_outside_the_declared_roots_are_caught(tmp_path):
    """Without the interpreter's folders declared, its standard library is an
    undeclared input: the real trace shows it."""
    work, trace, census = _traced_run(tmp_path)
    evidence = select_natives.assemble([("tests/test_native_t.py", trace, census)], work)
    assert any("outside the trees and the declared roots" in reason
               for reason in evidence["natives"]["tests/test_native_t.py"]["unbounded"])


@pytest.mark.skipif(sys.platform != "win32", reason="the process census is a Windows job object")
def test_an_isolated_python_child_without_the_tracer_makes_the_file_unbounded(tmp_path):
    work, trace, census = _traced_run(tmp_path, untraced=True)
    evidence = select_natives.assemble([("tests/test_native_t.py", trace, census)], work, _python_roots())
    assert any("left no trace" in reason for reason in evidence["natives"]["tests/test_native_t.py"]["unbounded"])


def test_the_tracer_does_nothing_without_its_folder(tmp_path):
    env = {name: value for name, value in os.environ.items() if not name.startswith("TEDEDIT_NATIVE_TRACE")}
    env["PYTHONPATH"] = str(select_natives.TRACE_DIR)
    done = subprocess.run([sys.executable, "-c", "import sys; print(sys.monitoring.get_tool(4))"], env=env,
                          capture_output=True, text=True, check=True)
    assert done.stdout.strip() == "None"


def test_the_tracer_never_breaks_the_audited_operation(tmp_path):
    """An open the hook cannot describe (a file descriptor) still works."""
    trace = tmp_path / "trace"
    env = dict(os.environ, TEDEDIT_NATIVE_TRACE_DIR=str(trace), PYTHONPATH=str(select_natives.TRACE_DIR))
    code = "import os; fd = os.open(__import__('sys').executable, os.O_RDONLY); f = open(fd, 'rb'); f.read(2)"
    subprocess.run([sys.executable, "-c", code], env=env, check=True)
    (text,) = [path.read_text(encoding="utf-8") for path in trace.glob("*.trace")]
    assert "\nE\t" not in text and "\nZ\texit" in text
