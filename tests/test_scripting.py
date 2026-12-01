"""Phase 8 M12 verification criteria: the script runner (X12, Decisions 1, 3, 4 and 5):
a fresh namespace per run, one "Script" entry or nothing, the time limit
and cancel by an asynchronous exception, and the guard on writes that go
around the verified paths. Qt-free; no window."""
import os

os.environ["QT_QPA_PLATFORM"] = "offscreen"

import re
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest

from tededit import scripting
from tededit.document import SCRIPT_LABEL, SCRIPT_REFUSAL, MapDocument
from tededit.scripting import (OUTPUT_CAP, RETRY_S, SCRIPT_MODULES, ScriptView, Watchdog)
from editing_helpers import fx, retype_provider
from generator_helpers import doc_state
from script_helpers import primed_redo, run_text, script_map

ROOT = Path(__file__).resolve().parents[1]
FRAME = re.compile(r'File "([^"]+)", line (\d+)')


def content(doc):
    """doc_state plus the pending operations, the sidecar and the objects."""
    return (doc_state(doc), tuple(doc.pending_operations), doc.sidecar,
            tuple((o.objectid, o.type_crc, tuple(o.position)) for o in doc.objects))


def full_state(doc):
    return content(doc), doc.history.entries()


def planes(doc):
    return {name: getattr(doc, name).copy() for name in ("heights", "layers", "passability")
            if getattr(doc, name) is not None}


def first_frame(error):
    found = FRAME.search(error)
    return (found.group(1), int(found.group(2))) if found else None


# --- the namespace -----------------------------------------------------------

NAMESPACE = """\
print(type(doc).__name__, selection, view.tool, provider)
print(np.__name__, math.__name__)
for name in MODULES:
    assert globals()[name].__name__ == "tededit." + name, name
print(__name__)
try:
    input()
except Exception as exc:
    print(type(exc).__name__, exc)
defined_here = 1
"""


def test_namespace(tmp_path):
    doc = script_map(tmp_path)
    marker = object()
    code = f"MODULES = {SCRIPT_MODULES!r}\n" + NAMESPACE
    result = run_text(doc, code, selection=(11, 13), view=ScriptView((1.0, 2.0), None, "brush"),
                      provider=marker)
    assert result.ok, result.error
    lines = result.output.splitlines()
    assert lines[0] == f"MapDocument (11, 13) brush {marker}"
    assert lines[1] == "numpy math"
    assert lines[2] == "__tededit_script__"
    assert lines[3] == "ScriptError input() is not available in scripts"
    assert not result.changed and result.summary == "Script done: no change" and result.stop == ""
    second = run_text(doc, "print(defined_here)")
    assert not second.ok and second.error.rstrip().endswith("NameError: name 'defined_here' is not defined")
    assert second.summary == "Script failed: NameError: name 'defined_here' is not defined; nothing changed"


def test_script_modules_are_qt_free():
    # -I ignores PYTHONPATH, so the checkout goes on sys.path by hand.
    code = (f"import sys\nsys.path.insert(0, {str(ROOT)!r})\nimport importlib\n"
            f"for name in {SCRIPT_MODULES!r}:\n"
            "    importlib.import_module('tededit.' + name)\n"
            "    if 'PySide6' in sys.modules:\n"
            "        print('qt', name)\n"
            "        break\n"
            "else:\n"
            "    print('clean')\n")
    out = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True, cwd=ROOT,
                         timeout=120)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "clean"


def test_only_the_runner_execs():
    # A call of the builtin exec; Qt's .exec() of dialogs and menus is not one.
    import ast

    def calls_exec(path):
        tree = ast.parse(path.read_text(encoding="utf-8-sig"))
        return any(isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "exec"
                   for node in ast.walk(tree))

    found = sorted(path.relative_to(ROOT).as_posix() for path in (ROOT / "tededit").rglob("*.py")
                   if calls_exec(path))
    assert found == ["tededit/scripting.py"]


# --- write_plane ---------------------------------------------------------------

def test_write_plane_whole_heights_reseats_and_keeps_protected(tmp_path):
    doc = script_map(tmp_path)
    before = doc.heights.copy()
    offsets = doc.ground_offsets()
    mask = doc.protected
    result = run_text(doc, "print(write_plane('heights', doc.heights.astype(np.int32) + 50))")
    assert result.ok and result.changed, result.error
    assert np.array_equal(doc.heights[mask], before[mask])
    assert np.array_equal(doc.heights[~mask], before[~mask] + 50)
    after = doc.ground_offsets()
    for o in doc.objects:
        assert after[o.objectid] == pytest.approx(offsets[o.objectid], abs=1e-3)
    moved = sum(1 for o in doc.objects if o.position[2] != 0.0)
    assert int(result.output) == int(np.count_nonzero(~mask)) + moved
    assert moved == 3


@pytest.mark.parametrize("name, value, rows, cols", [
    ("heights", 77, (2, 6), (3, 9)),
    ("layers", 0, (0, 17), (0, 17)),
    ("layers", 1, (10, 13), (2, 5)),
    ("passability", 128, (0, 17), (0, 17)),
    ("passability", 128, (1, 4), (8, 11)),
])
def test_write_plane_windows(tmp_path, name, value, rows, cols):
    doc = script_map(tmp_path)
    plane = getattr(doc, name)
    before = plane.copy()
    rs, cs = slice(*rows), slice(*cols)
    shape = (rs.stop - rs.start, cs.stop - cs.start)
    mask = doc.protected
    keep = mask[rs, cs]
    expected = np.where(keep, before[rs, cs], value)
    count = int(np.count_nonzero(expected != before[rs, cs]))
    code = f"print(write_plane({name!r}, np.full({shape!r}, {value}), rows=slice{rows!r}, cols=slice{cols!r}))"
    result = run_text(doc, code)
    assert result.ok, result.error
    if name == "heights":
        moved = sum(1 for o in doc.objects if o.position[2] != 0.0)
        assert int(result.output) == count + moved
    else:
        assert int(result.output) == count
    assert np.array_equal(plane[rs, cs], expected)
    outside = np.ones(plane.shape, bool)
    outside[rs, cs] = False
    assert np.array_equal(plane[outside], before[outside])
    assert np.array_equal(plane[mask], before[mask])          # protected vertices keep their values
    assert doc.history.entries() == (((SCRIPT_LABEL,), ()) if count else ((), ()))


def no_passability_map(tmp_path):
    raw = fx.land_map(grid=fx.height_grid(9, 9, cells=[0] * 81, layers=fx.layer_list(fx.retail_like_names())))
    doc = MapDocument.from_bytes(raw, tmp_path / "nopass.ted")
    assert doc.passability is None and doc.editable
    return doc


REFUSALS = [
    ("NaN", "values = np.zeros((17, 17)); values[2, 2] = np.nan\nwrite_plane('heights', values)",
     "write_plane: heights values must be whole numbers from -32768 to 32767"),
    ("fraction", "write_plane('heights', np.full((17, 17), 1.5))",
     "write_plane: heights values must be whole numbers from -32768 to 32767"),
    ("too high", "write_plane('heights', np.full((17, 17), 40000))",
     "write_plane: heights values must be whole numbers from -32768 to 32767"),
    ("layers 300", "write_plane('layers', np.full((3, 3), 300), rows=slice(0, 3), cols=slice(0, 3))",
     "write_plane: layers values must be whole numbers from 0 to 255"),
    ("shape", "write_plane('layers', np.zeros((5, 5)))",
     "write_plane: values have shape (5, 5); the window is (17, 17)"),
    ("window shape", "write_plane('heights', np.zeros((2, 2)), rows=slice(0, 3), cols=slice(0, 3))",
     "write_plane: values have shape (2, 2); the window is (3, 3)"),
    ("name", "write_plane('light', np.zeros((17, 17)))",
     "write_plane: unknown plane 'light'; use heights, layers or passability"),
    ("no passability", "write_plane('passability', np.zeros((9, 9)))",
     "write_plane: this map has no passability plane"),
]


@pytest.mark.parametrize("case, code, text", REFUSALS, ids=[r[0] for r in REFUSALS])
def test_write_plane_refusals(tmp_path, case, code, text):
    doc = no_passability_map(tmp_path) if case == "no passability" else primed_redo(script_map(tmp_path))
    before = full_state(doc)
    # A valid write first, so the refusal must undo it too.
    first = "write_plane('heights', np.zeros(doc.heights.shape))\n"
    result = run_text(doc, first + code)
    assert not result.ok
    assert result.error.rstrip().splitlines()[-1] == f"ScriptError: {text}"
    assert result.summary == f"Script failed: ScriptError: {text}; nothing changed"
    assert full_state(doc) == before and not doc.script_running


def test_one_entry_and_undo(tmp_path):
    doc = script_map(tmp_path)
    before = content(doc)
    code = ("write_plane('heights', doc.heights.astype(np.int32) - 20)\n"
            "write_plane('layers', np.full((3, 3), 1), rows=slice(10, 13), cols=slice(2, 5))\n"
            "write_plane('passability', np.full((2, 2), 64), rows=slice(5, 7), cols=slice(5, 7))\n"
            "doc.move_objects({11: (80.0, 80.0)})\n")
    result = run_text(doc, code)
    assert result.ok and result.changed, result.error
    assert result.summary == "Script done: one undo entry" and result.error == "" and result.stop == ""
    assert doc.history.entries() == ((SCRIPT_LABEL,), ())
    after = content(doc)
    assert after != before
    for _ in range(2):
        assert doc.undo() and full_state(doc) == (before, ((), (SCRIPT_LABEL,)))
        assert doc.redo() and full_state(doc) == (after, ((SCRIPT_LABEL,), ()))


# --- Review Focus 1: every way a run can end badly ------------------------------

WRITES = """\
from dataclasses import replace
from tededit.object_layers import UserLayer
from tededit.templates import TemplateChoice
write_plane("heights", doc.heights.astype(np.int32) + 9)
write_plane("layers", np.full((3, 3), 1), rows=slice(10, 13), cols=slice(2, 5))
write_plane("passability", np.full((3, 3), 128), rows=slice(1, 4), cols=slice(8, 11))
doc.move_objects({11: (80.0, 80.0)})
doc.set_field("terrain.layer_lock", {"slot": 1}, 1)
doc.set_sidecar(replace(doc.sidecar, layers=doc.sidecar.layers + (UserLayer("Made"),)), label="Script")
made = doc.replace_type((13,), provider, TemplateChoice("PROP_C", "index")).mapping[13]
"""
FAIL_AT = len(WRITES.splitlines()) + 1

LOOP = "while True:\n    pass\n"
# The plan's "x = 1" body has no point where an asynchronous exception lands
# (only the outer loop's jump does), so the try holds an inner loop: nearly
# every stop lands inside the try.
GUARDED_LOOP = ("while True:\n    try:\n        for _ in range(1000):\n            x = 1\n"
                "    except Exception:\n        pass\n")
COMPOUND = ("try:\n"
            "    doc.replace_type((made,), provider, TemplateChoice('PROP_C', 'index'))\n"
            "except Exception as exc:\n"
            "    assert str(exc) == 'Every target is already PROP_C', str(exc)\n"
            "    raise\n")
STOPPED = "Script stopped after 0.3 s; nothing changed"
DIRECT = "The script changed doc.heights directly; write planes with write_plane() so the change is undoable"

# (id, tail, summary, the failing lines (first frame), run keywords)
BAD_ENDS = [
    ("SyntaxError", "x = (\n", "Script failed: SyntaxError: '(' was never closed; nothing changed", {0}, {}),
    ("ValueError", "raise ValueError('boom')\n", "Script failed: ValueError: boom; nothing changed", {0}, {}),
    ("exit()", "exit()\n", "Script failed: SystemExit; nothing changed", {0}, {}),
    ("sys.exit(3)", "import sys\nsys.exit(3)\n", "Script failed: SystemExit: 3; nothing changed", {1}, {}),
    ("quit()", "quit()\n", "Script failed: SystemExit; nothing changed", {0}, {}),
    ("KeyboardInterrupt", "raise KeyboardInterrupt\n", "Script failed: KeyboardInterrupt; nothing changed", {0}, {}),
    ("refusal", "doc.mirror_half('X', 'left', seam=0, renumber=False, provider=None)\n",
     f"Script failed: WriteRefusal: {SCRIPT_REFUSAL}; nothing changed", {0}, {}),
    ("time-out", LOOP, STOPPED, {0, 1}, {"limit_s": 0.3}),
    ("time-out in except Exception", GUARDED_LOOP, STOPPED, {0, 1, 2, 3, 4, 5}, {"limit_s": 0.3}),
    # Ruling R18 (c): a plane is read-only while a run holds it, so an
    # in-place write fails at once; one that sets the flag first is refused.
    ("read-only plane", "doc.heights[3, 3] += 1\n",
     "Script failed: ValueError: assignment destination is read-only; nothing changed", {0}, {}),
    ("PlaneGuard", "doc.heights.setflags(write=True)\ndoc.heights[3, 3] += 1\n",
     f"Script failed: ScriptDirectWrite: {DIRECT}; nothing changed", None, {}),
    ("compound re-raised", COMPOUND,
     "Script failed: WriteRefusal: Every target is already PROP_C; nothing changed", {1, 4}, {}),
]


def test_writes_alone_succeed(tmp_path):
    """The control for the table: the writes before each failure change the map."""
    doc = script_map(tmp_path)
    before = content(doc)
    result = run_text(doc, WRITES, provider=retype_provider(doc))
    assert result.ok and result.changed, result.error
    assert content(doc) != before and doc.history.entries() == ((SCRIPT_LABEL,), ())


@pytest.mark.parametrize("case, tail, summary, lines, kw", BAD_ENDS, ids=[c[0] for c in BAD_ENDS])
def test_errors_leave_the_document_untouched(tmp_path, case, tail, summary, lines, kw):
    doc = primed_redo(script_map(tmp_path))
    before = full_state(doc)
    started = time.monotonic()
    result = run_text(doc, WRITES + tail, provider=retype_provider(doc), **kw)
    elapsed = time.monotonic() - started
    assert not result.ok and not result.changed
    assert result.summary == summary, result.error
    assert result.selected is None
    assert full_state(doc) == before
    assert doc.history.entries() == ((), ("Primed",))
    assert not doc.script_running and doc.history.stroke is None
    assert "scripting.py" not in result.error, result.error         # no runner frame
    frame = first_frame(result.error)
    if lines is None:
        assert frame is None
        assert result.error.rstrip().splitlines()[-1] == f"ScriptDirectWrite: {DIRECT}"
    else:
        assert frame[0] == "<console>" and frame[1] - FAIL_AT in lines, result.error
    if "time-out" in case:
        assert result.stop == "timeout"
        assert result.error.rstrip().splitlines()[-1] == "Stopped after 0.3 s (the time limit)"
        assert elapsed < 0.3 + RETRY_S + 0.5
    else:
        assert result.stop == ""
    # The editor keeps working: the redo entry still redoes.
    assert doc.redo() and doc.history.entries() == (("Primed",), ())


def test_an_error_in_a_multi_line_call_shows_its_first_line(tmp_path: Path) -> None:
    """Python 3.13's traceback formatter prints every line a call spans and
    raised IndexError on the one source line the runner gave it; both
    versions now print the call's first line alone."""
    doc = script_map(tmp_path)
    result = run_text(doc, "size = 1\nint(\n    'x')\n")
    assert not result.ok and not result.changed
    assert result.error == ("Traceback (most recent call last):\n"
                            '  File "<console>", line 2, in <module>\n'
                            "    int(\n"
                            "ValueError: invalid literal for int() with base 10: 'x'\n"), result.error


# --- Review Focus 2: writes around the verified paths ----------------------------

WINDOW = "write_plane('heights', np.full((4, 4), 99), rows=slice(2, 6), cols=slice(2, 6))\n"


def _replaced(name):
    return f"The script replaced doc.{name} directly; change it through the document's methods"


def _changed(name):
    return f"The script changed doc.{name} directly; write planes with write_plane() so the change is undoable"


def _unlocked(name):
    """A plane is read-only during a run (Ruling R18); a script can set the
    flag back, and the provenance check refuses what it then writes."""
    return f"doc.{name}.setflags(write=True)\n"


# During a run the document refuses public assignment and deletion (Ruling
# R29), so these tables replace and delete attributes through vars(doc),
# around its __setattr__: the provenance check behind it stays under test.
DIRECT_WRITES = [
    ("heights +=", _unlocked("heights") + "doc.heights[3, 3] += 1\n", _changed("heights")),
    ("layers[:] = 0", _unlocked("layers") + "doc.layers[:] = 0\n", _changed("layers")),
    ("np.add out=", _unlocked("passability") + "np.add(doc.passability, 1, out=doc.passability)\n",
     _changed("passability")),
    ("inside a written window", WINDOW + _unlocked("heights") + "doc.heights[3, 3] += 5\n", _changed("heights")),
    ("sidecar = {}", "vars(doc)['sidecar'] = {}\n", _replaced("sidecar")),
    ("sidecar then a valid write",
     "from dataclasses import replace\nvars(doc)['sidecar'] = replace(doc.sidecar, protect=())\n" + WINDOW,
     _replaced("sidecar")),
    ("direct then a valid write elsewhere",
     _unlocked("heights") + "doc.heights[3, 3] += 1\n"
     "write_plane('layers', np.full((2, 2), 1), rows=slice(10, 12), cols=slice(0, 2))\n",
     _changed("heights")),
    ("direct then a valid write over it", _unlocked("heights") + "doc.heights[3, 3] += 1\n" + WINDOW,
     _changed("heights")),
    ("plane replaced", "vars(doc)['layers'] = doc.layers.copy()\ndoc.layers[0, 0] = 9\n", _changed("layers")),
    ("pending operations dropped", "doc.pending_operations.pop(0)\n", _replaced("pending_operations")),
    ("pending operations replaced", WINDOW + "vars(doc)['pending_operations'] = doc.pending_operations[1:]\n",
     _replaced("pending_operations")),
]


def guarded_map(tmp_path):
    """script_map with one committed edit (so pending_operations is not
    empty) and one undone edit (a redo entry)."""
    doc = script_map(tmp_path)
    rows, cols = slice(0, 2), slice(14, 16)
    assert doc._apply_plane("heights", rows, cols, (doc.heights[rows, cols].astype(np.int32) + 5).astype(np.int16),
                            label="Before")
    assert doc.pending_operations
    return primed_redo(doc)


@pytest.mark.parametrize("case, code, text", DIRECT_WRITES, ids=[c[0] for c in DIRECT_WRITES])
def test_direct_writes_are_refused(tmp_path, case, code, text):
    doc = guarded_map(tmp_path)
    before_planes = planes(doc)
    identities = {name: getattr(doc, name) for name in ("heights", "layers", "passability", "sidecar")}
    pending = list(doc.pending_operations)
    before = full_state(doc)
    result = run_text(doc, code)
    assert not result.ok and not result.changed
    assert result.error.rstrip().splitlines()[-1] == f"ScriptDirectWrite: {text}"
    assert result.summary == f"Script failed: ScriptDirectWrite: {text}; nothing changed"
    for name, plane in before_planes.items():
        assert np.array_equal(getattr(doc, name), plane), name
    for name, value in identities.items():
        assert getattr(doc, name) is value, name
    assert doc.pending_operations == pending
    assert full_state(doc) == before and not doc.script_running


# Ruling R15: after a legitimate edit (which captures the object snapshot)
# every guarded attribute must still be what the document's own changes
# produced; a direct replacement anywhere in the run is refused.
LEGITIMATE = [
    ("write_plane", WINDOW),
    ("doc method", "doc.move_objects({11: (80.0, 80.0)})\n"),
]
CLEAR_PROTECTION = "from dataclasses import replace\nvars(doc)['sidecar'] = replace(doc.sidecar, protect=())\n"
REPLACEMENTS = [
    ("objects", "vars(doc)['objects'] = ()\n", _replaced("objects")),
    ("decals", "vars(doc)['decals'] = ()\n", _replaced("decals")),
    ("tracks", "vars(doc)['tracks'] = ()\n", _replaced("tracks")),
    ("zones", "vars(doc)['zones'] = ()\n", _replaced("zones")),
    ("sidecar", "from tededit.sidecar import Sidecar\nvars(doc)['sidecar'] = Sidecar()\n", _replaced("sidecar")),
    ("protection cleared", CLEAR_PROTECTION, _replaced("sidecar")),
    ("protection cleared, protected heights written",
     CLEAR_PROTECTION + "write_plane('heights', doc.heights.astype(np.int32) + 4)\n", _replaced("sidecar")),
    ("protected heights changed directly", _unlocked("heights") + "doc.heights[doc.protected] += 1\n",
     _changed("heights")),
]


@pytest.mark.parametrize("replacement, code, text", REPLACEMENTS, ids=[c[0] for c in REPLACEMENTS])
@pytest.mark.parametrize("legitimate, edit", LEGITIMATE, ids=[c[0] for c in LEGITIMATE])
def test_no_direct_replacement_after_a_legitimate_edit(tmp_path, legitimate, edit, replacement, code, text):
    doc = guarded_map(tmp_path)
    before = full_state(doc)
    pending = list(doc.pending_operations)
    result = run_text(doc, edit + code)
    assert not result.ok and not result.changed, result.summary
    assert result.error.rstrip().splitlines()[-1] == f"ScriptDirectWrite: {text}"
    assert result.summary == f"Script failed: ScriptDirectWrite: {text}; nothing changed"
    assert full_state(doc) == before
    assert doc.history.entries() == ((("Before",)), ("Primed",))
    assert doc.pending_operations == pending
    assert not doc.script_running and doc.history.stroke is None


@pytest.mark.parametrize("legitimate, edit", LEGITIMATE, ids=[c[0] for c in LEGITIMATE])
def test_legitimate_edits_alone_pass(tmp_path, legitimate, edit):
    """The control for the table above: each legitimate edit alone succeeds."""
    doc = guarded_map(tmp_path)
    result = run_text(doc, edit)
    assert result.ok and result.changed, result.error


def test_a_run_starts_from_the_document_as_it_is(tmp_path):
    """The guard adopts the live values at take(): an attribute replaced
    outside any run (here directly, as a test or a recovery might) does not
    make the next legitimate run refuse."""
    doc = guarded_map(tmp_path)
    doc.objects = tuple(list(doc.objects))      # equal, but another object
    # A layers write: it reseats no object, so the record is not renewed by it.
    result = run_text(doc, "write_plane('layers', np.full((2, 2), 1), rows=slice(10, 12), cols=slice(0, 2))\n")
    assert result.ok and result.changed, result.error


def test_valid_writes_pass_the_guard(tmp_path):
    """Writes through write_plane and the document's methods, overlapping
    windows included, are not taken for direct writes."""
    doc = script_map(tmp_path)
    code = (WINDOW + WINDOW.replace("99", "-40") +
            "write_plane('heights', doc.heights.astype(np.int32) + 3)\n"
            "doc.move_objects({11: (90.0, 90.0)})\n" + WINDOW.replace("slice(2, 6)", "slice(4, 8)"))
    result = run_text(doc, code)
    assert result.ok and result.changed, result.error


# --- the time limit and cancel --------------------------------------------------

@pytest.mark.parametrize("loop", [LOOP, GUARDED_LOOP], ids=["pass", "except Exception"])
def test_time_limit_stops_python(tmp_path, loop):
    doc = primed_redo(script_map(tmp_path))
    before = full_state(doc)
    started = time.monotonic()
    result = run_text(doc, "write_plane('heights', np.zeros(doc.heights.shape))\n" + loop, limit_s=0.3)
    elapsed = time.monotonic() - started
    assert elapsed < 0.3 + RETRY_S + 0.5
    assert not result.ok and result.stop == "timeout" and result.summary == STOPPED
    assert result.error.rstrip().splitlines()[-1] == "Stopped after 0.3 s (the time limit)"
    assert full_state(doc) == before


SWALLOWED = "try:\n    while True:\n        pass\nexcept BaseException:\n    pass\n"


@pytest.mark.parametrize("after", ["while True:\n    pass\n", "print('kept going')\n"],
                         ids=["raised again", "finished anyway"])
def test_a_swallowed_stop_still_stops(tmp_path, after):
    """A bare except keeps the first stop: the watchdog raises again after
    RETRY_S, and a script that finishes anyway still counts as stopped."""
    doc = primed_redo(script_map(tmp_path))
    before = full_state(doc)
    started = time.monotonic()
    result = run_text(doc, "write_plane('heights', np.zeros(doc.heights.shape))\n" + SWALLOWED + after,
                      limit_s=0.3)
    assert time.monotonic() - started < 0.3 + RETRY_S + 0.5
    assert not result.ok and result.stop == "timeout" and result.summary == STOPPED
    assert full_state(doc) == before


def test_a_run_inside_the_limit_leaves_nothing_behind(tmp_path):
    doc = script_map(tmp_path)
    result = run_text(doc, "import time\ntime.sleep(0.1)\nprint('done')", limit_s=0.3)
    assert result.ok and result.output == "done\n" and result.stop == "", result.error
    # Nothing lands in this thread after the run: a pure-Python wait of 1 s.
    deadline = time.monotonic() + 1.0
    while time.monotonic() < deadline:
        pass


def test_cancel_from_another_thread(tmp_path):
    doc = primed_redo(script_map(tmp_path))
    before = full_state(doc)
    watchdog = Watchdog(threading.get_ident(), None)
    timer = threading.Timer(0.2, watchdog.interrupt)
    timer.start()
    started = time.monotonic()
    try:
        result = run_text(doc, "write_plane('heights', np.zeros(doc.heights.shape))\n" + GUARDED_LOOP,
                          watchdog=watchdog)
    finally:
        timer.cancel()
    assert time.monotonic() - started < 0.2 + RETRY_S + 0.5
    assert not result.ok and result.stop == "cancelled"
    assert result.summary == "Script cancelled; nothing changed"
    assert result.error.rstrip().splitlines()[-1] == "Cancelled"
    assert watchdog.fired and full_state(doc) == before


def test_a_passed_watchdog_keeps_its_own_limit(tmp_path):
    """Ruling R1: run() uses the watchdog's limit, not limit_s."""
    watchdog = Watchdog(threading.get_ident(), 0.2)
    started = time.monotonic()
    result = run_text(None, LOOP, watchdog=watchdog, limit_s=30)
    assert time.monotonic() - started < 0.2 + RETRY_S + 0.5
    assert result.stop == "timeout" and result.summary == "Script stopped after 0.2 s; nothing changed"


def test_stop_clears_a_pending_exception():
    import ctypes
    ident = threading.get_ident()
    watchdog = Watchdog(ident, None)
    watchdog.start()
    holding, calling = threading.Event(), threading.Event()

    def inject():
        # Under the watchdog's lock, while this test's thread waits for it in stop().
        with watchdog._lock:
            holding.set()
            calling.wait(2)
            time.sleep(0.2)
            watchdog._fire(scripting.ScriptCancelled)

    helper = threading.Thread(target=inject)
    helper.start()
    try:
        holding.wait(2)
        calling.set()
        assert watchdog.stop()
        assert sum(range(10 ** 6)) == 499999500000
        for _ in range(10 ** 5):
            pass
    finally:
        ctypes.pythonapi.PyThreadState_SetAsyncExc(ctypes.c_ulong(ident), None)
        helper.join(2)



# The names a stop can land at as the runner stops its watchdog: Watchdog.stop
# and, while one existed, the retry helper around it.
STOP_NAMES = ("stop", "_stop_surely")


@pytest.mark.parametrize("site", ["inner", "outer"], ids=["inner stop", "outer stop"])
def test_a_stop_landing_at_the_stop_call_is_kept(tmp_path, monkeypatch, site):
    """A shot (or a cancel) delivered as the runner calls its stop, before any
    try could catch it: the watchdog is still stopped before script_run
    abandons, nothing escapes run(), and the document, the history (the redo
    stack too) and the pending operations are as before. A sys.settrace
    'call' hook raises the shot at the first stop call (inner) or the first
    after the abandon (outer), as CPython delivers a pending async exception
    at a function's RESUME."""
    import ctypes
    doc = primed_redo(script_map(tmp_path))
    before = full_state(doc)
    ident = threading.get_ident()
    watchdog = Watchdog(ident, 30, retry_s=0.02)
    shot = []
    armed_at_abandon = []

    def tracer(frame, event, arg):
        if (event == "call" and frame.f_code.co_name in STOP_NAMES and frame.f_code.co_filename == scripting.__file__
                and not shot and (site == "inner" or armed_at_abandon)):
            shot.append(frame.f_code.co_name)
            with watchdog._lock:
                if watchdog._running:
                    # The watchdog's first shot: fired, and raised again every retry_s.
                    watchdog.fired, watchdog.kind = True, scripting.ScriptTimeout
            watchdog._wake.set()
            raise scripting.ScriptTimeout()
        return None

    real_issue = MapDocument._issue_stroke

    def slow_issue(self, function, history, *args):
        # script_run issues History's abandon here (Ruling R23).
        if function.__name__ == "abandon_stroke":
            armed_at_abandon.append(watchdog._running)
            for _ in range(10):         # 5 retry periods, in pure Python between sleeps
                time.sleep(0.01)
        return real_issue(self, function, history, *args)

    monkeypatch.setattr(MapDocument, "_issue_stroke", slow_issue)
    sys.settrace(tracer)
    try:
        result = run_text(doc, "write_plane('heights', np.zeros(doc.heights.shape))\nraise ValueError('late')\n",
                          watchdog=watchdog)
    finally:
        sys.settrace(None)
        ctypes.pythonapi.PyThreadState_SetAsyncExc(ctypes.c_ulong(ident), None)
    assert shot and armed_at_abandon == [False]
    assert not watchdog._running and not result.ok and not result.changed
    if site == "inner":
        assert result.stop == "timeout" and result.summary == "Script stopped after 30 s; nothing changed"
    else:
        assert result.stop == "" and result.summary == "Script failed: ValueError: late; nothing changed"
    assert full_state(doc) == before and doc.history.stroke is None
    for _ in range(10):             # nothing lands after the run
        time.sleep(0.01)


def test_a_timeout_on_a_watchdog_without_a_limit():
    """interrupt(ScriptTimeout) where no limit was set: no limit to name."""
    watchdog = Watchdog(threading.get_ident(), None)
    timer = threading.Timer(0.1, watchdog.interrupt, args=(scripting.ScriptTimeout,))
    timer.start()
    try:
        result = run_text(None, LOOP, watchdog=watchdog)
    finally:
        timer.cancel()
    assert result.stop == "timeout" and result.summary == "Script stopped; nothing changed"
    assert result.error.rstrip().splitlines()[-1] == "Stopped (the time limit)"


def begin_spy(monkeypatch):
    """The labels of the strokes script_run opens. It issues History's
    begin_stroke through _issue_stroke (Ruling R23), so the spy sits there."""
    calls = []
    real = MapDocument._issue_stroke

    def issue(self, function, history, *args):
        if function.__name__ == "begin_stroke":
            calls.append(*args)
        return real(self, function, history, *args)
    monkeypatch.setattr(MapDocument, "_issue_stroke", issue)
    return calls


def test_a_parser_overflow_begins_nothing(tmp_path, monkeypatch):
    """compile() raising MemoryError ("Parser stack overflowed") is a failed
    result, not an exception out of run(), and opens no stroke."""
    doc = primed_redo(script_map(tmp_path))
    before = full_state(doc)
    calls = begin_spy(monkeypatch)
    result = run_text(doc, "-" * 200000 + "1")
    assert calls == [] and not result.ok and not result.changed
    assert result.summary.startswith("Script failed: MemoryError") and result.summary.endswith("; nothing changed")
    assert full_state(doc) == before

# --- the rest of the contract ---------------------------------------------------

def test_syntax_error_begins_nothing(tmp_path, monkeypatch):
    doc = script_map(tmp_path)
    calls = begin_spy(monkeypatch)
    result = run_text(doc, "print(1)\nprint(2)\nprint(3)\nx = = 1")
    assert calls == [] and not result.ok and not result.changed
    assert first_frame(result.error) == ("<console>", 4)
    lines = result.error.splitlines()
    assert lines[-3].strip() == "x = = 1" and lines[-2].strip().startswith("^")
    assert result.summary.startswith("Script failed: SyntaxError:")
    # A run that does write opens the stroke through the spy.
    assert run_text(doc, "write_plane('layers', np.zeros((2, 2)), rows=slice(10, 12), cols=slice(0, 2))").ok
    assert calls == [SCRIPT_LABEL]


def test_output_cap():
    result = run_text(None, "for _ in range(2000):\n    print('x' * 999)")
    assert result.ok
    assert result.output.endswith("[output truncated]")
    assert result.output[:OUTPUT_CAP] == ("x" * 999 + "\n") * (OUTPUT_CAP // 1000)
    assert len(result.output) == OUTPUT_CAP + len("\n[output truncated]")


def test_no_document():
    result = run_text(None, "print(1 + 1)\nprint(doc)")
    assert result.ok and not result.changed and result.output == "2\nNone\n"
    assert result.summary == "Script done: no change"
    refused = run_text(None, "write_plane('heights', np.zeros((2, 2)))")
    assert not refused.ok and refused.error.rstrip().endswith("ScriptError: write_plane: no map is open")


def test_select_recorded_only_on_success(tmp_path):
    doc = script_map(tmp_path)
    assert run_text(doc, "select([1, 2])").selected == (1, 2)
    assert run_text(doc, "print(1)").selected is None
    failed = run_text(doc, "select([1, 2])\nraise RuntimeError")
    assert not failed.ok and failed.selected is None
    batch = run_text(doc, "select([1, 2])", batch=True)
    assert batch.ok and batch.selected is None and batch.output == "select() is ignored in batch runs\n"


def test_a_failure_after_the_commit_says_so(tmp_path):
    """A held-notification callback that raises after the entry was
    committed: the entry is kept, and the result says so (verification criteria's note).
    The held notification goes out once the run is over (Ruling R23)."""
    doc = script_map(tmp_path)
    fired = []

    def explode(document):
        if fired:
            return
        fired.append(document.script_running)
        raise RuntimeError("callback")

    doc.callbacks.append(explode)
    result = run_text(doc, "write_plane('layers', np.zeros((2, 2)), rows=slice(0, 2), cols=slice(0, 2))")
    doc.callbacks.remove(explode)
    assert not result.ok and result.changed and fired == [False]
    assert doc.history.entries() == ((SCRIPT_LABEL,), ())
    assert np.array_equal(doc.layers[0:2, 0:2], np.zeros((2, 2)))      # the committed write is not undone
    assert result.summary == "Script failed: RuntimeError: callback; its one undo entry was kept"


# --- Ruling R18: provenance before anything, restores from the owned record ------
#
# During a run the document changes only through its own operations, and the
# only thing ever restored is the document's own record. Each case below is
# refused and leaves the document byte-identical (doc_state, pending
# operations, sidecar, roster, both history stacks, every plane's dtype,
# shape, strides and flag, and the protect mask), the redo entry still
# redoes, and protection still holds on the next editor edit.

GUARDED_PLANES = ("heights", "layers", "passability")
REACHED = "reached"
WARNINGS_OFF = "import warnings\nwith warnings.catch_warnings():\n    warnings.simplefilter('ignore')\n"


def plane_meta(doc):
    return tuple((name, None if (p := getattr(doc, name)) is None
                  else (p.dtype.str, p.shape, p.strides, bool(p.flags.writeable), bool(p.flags.c_contiguous)))
                 for name in GUARDED_PLANES)


def mask_state(doc):
    mask = doc.protected
    return None if mask is None else (mask.tobytes(), mask.dtype.str, mask.shape, mask.strides,
                                      bool(mask.flags.writeable))


def guarded_state(doc):
    """full_state plus what doc_state cannot see: the planes' metadata,
    the other pending lists and the protect mask."""
    return (full_state(doc), plane_meta(doc), tuple(doc.pending_object_ops), tuple(doc.pending_field_ops),
            mask_state(doc))


def protection_holds(doc):
    """A normal editor edit over the whole map after the run keeps every
    protected vertex and changes the others (and the planes are writable
    again: the editor path writes in place)."""
    mask = doc.protected
    assert mask is not None and mask.any() and not mask.all()
    before = doc.heights.copy()
    raised = (doc.heights.astype(np.int32) + 5).astype(np.int16)
    assert doc._apply_plane("heights", slice(0, doc.height), slice(0, doc.width), raised, label="After")
    assert np.array_equal(doc.heights[mask], before[mask])
    assert np.array_equal(doc.heights[~mask], raised[~mask])


def assert_refused(doc, result, before, entries):
    assert not result.ok and not result.changed, (result.summary, result.error)
    assert result.summary.endswith("; nothing changed"), result.summary
    assert guarded_state(doc) == before
    assert doc.history.entries() == entries
    assert not doc.script_running and doc.history.stroke is None
    for name in GUARDED_PLANES:
        assert getattr(doc, name).flags.writeable, name
    assert not doc.protected.flags.writeable
    assert doc.redo() and doc.history.entries() == ((*entries[0], *entries[1]), ())
    protection_holds(doc)


def positive_guarded_map(tmp_path):
    """guarded_map with every height positive (so an int16 -> uint16 view
    reads the same numbers) and the protect region back afterwards."""
    from dataclasses import replace
    doc = script_map(tmp_path)
    protect = doc.sidecar.protect
    assert doc.set_sidecar(replace(doc.sidecar, protect=()), label="Unprotect")
    whole = (slice(0, doc.height), slice(0, doc.width))
    assert doc._apply_plane("heights", *whole, (np.abs(doc.heights.astype(np.int32)) + 1).astype(np.int16),
                            label="Positive")
    assert doc.set_sidecar(replace(doc.sidecar, protect=protect), label="Protect")
    assert (doc.heights > 0).all()
    rows, cols = slice(0, 2), slice(14, 16)
    assert doc._apply_plane("heights", rows, cols, (doc.heights[rows, cols].astype(np.int32) + 5).astype(np.int16),
                            label="Before")
    return primed_redo(doc)


CAUGHT_SHAPE = ("try:\n"
                "    doc.apply_shape(slice(2, 6), slice(2, 6), np.full((4, 4), 50, np.int16), label='Ramp',\n"
                "                    passability=np.zeros((3, 3), np.uint16))\n"
                "except ValueError:\n"
                "    pass\n"
                "print('reached')\n")
LAYERS_WRITE = "write_plane('layers', np.full((2, 2), 1), rows=slice(10, 12), cols=slice(0, 2))\n"

# (id, map, code, the refusal's last line)
REVIEW_R2 = [
    ("objects replaced, caught apply_shape ValueError", "guarded", "vars(doc)['objects'] = ()\n" + CAUGHT_SHAPE,
     f"ScriptDirectWrite: {_replaced('objects')}"),
    ("sidecar replaced, caught apply_shape ValueError", "guarded",
     "from tededit.sidecar import Sidecar\nvars(doc)['sidecar'] = Sidecar()\n" + CAUGHT_SHAPE,
     f"ScriptDirectWrite: {_replaced('sidecar')}"),
    ("protected cleared, then write_plane", "guarded",
     "doc.protected[:] = False\nwrite_plane('heights', doc.heights.astype(np.int32) + 4)\nprint('reached')\n",
     "ValueError: assignment destination is read-only"),
    ("protected cleared, then raise", "guarded", "doc.protected[:] = False\nraise RuntimeError('after')\n",
     "ValueError: assignment destination is read-only"),
    ("heights int16 to uint16 in place", "positive", WARNINGS_OFF + "    doc.heights.dtype = np.uint16\n",
     f"ScriptDirectWrite: {_changed('heights')}"),
    ("heights flattened in place", "guarded", WARNINGS_OFF + "    doc.heights.shape = (-1,)\n",
     f"ScriptDirectWrite: {_changed('heights')}"),
    ("layers written, made read-only, raise", "guarded",
     LAYERS_WRITE + "doc.layers.setflags(write=False)\nraise RuntimeError('late')\n", "RuntimeError: late"),
]


@pytest.mark.parametrize("case, kind, code, last", REVIEW_R2, ids=[c[0] for c in REVIEW_R2])
def test_review_round_2_bypasses_are_refused(tmp_path, case, kind, code, last):
    doc = (positive_guarded_map if kind == "positive" else guarded_map)(tmp_path)
    entries = doc.history.entries()
    assert entries[1] == ("Primed",)
    before = guarded_state(doc)
    result = run_text(doc, code)
    assert result.error.rstrip().splitlines()[-1] == last, result.error
    assert REACHED not in result.output
    assert_refused(doc, result, before, entries)


def test_a_caught_write_to_the_protect_mask_changes_nothing(tmp_path):
    """The mask a run hands out cannot be written (or made writable), so a
    script that swallows the error still writes around protected vertices."""
    doc = guarded_map(tmp_path)
    mask, heights = doc.protected.copy(), doc.heights.copy()
    attempts = ("doc.protected[:] = False", "doc.protected.setflags(write=True)",
                "doc.protected.base.setflags(write=True)")
    code = "".join(f"try:\n    {a}\nexcept ValueError:\n    print('refused')\n" for a in attempts)
    code += "write_plane('heights', doc.heights.astype(np.int32) + 4)\n"
    result = run_text(doc, code)
    assert result.ok and result.changed, result.error
    assert result.output == "refused\n" * 3
    assert np.array_equal(doc.protected, mask)
    assert np.array_equal(doc.heights[mask], heights[mask]) and not np.array_equal(doc.heights, heights)


# The generic table: every guarded attribute, plane, list and cache, every
# kind of tampering, after a legitimate edit and either before another one
# (the entry check refuses it: "reached" is never printed) or at the end
# (the end-of-run check refuses it).
BEFORE_EDIT = LAYERS_WRITE
AFTER_EDIT = ("from dataclasses import replace\nfrom tededit.object_layers import UserLayer\n"
              "doc.set_sidecar(replace(doc.sidecar, layers=doc.sidecar.layers + (UserLayer('After'),)),"
              " label='Script')\nprint('reached')\n")
OTHER_DTYPE = {"heights": "np.uint16", "layers": "np.int8", "passability": "np.int16"}


def after_write(case):
    """A write_plane straight to _apply_plane (no group), to a plane the
    tampering did not touch (write_plane reads its own plane's shape)."""
    if case.startswith("layers"):
        return ("write_plane('passability', np.full((2, 2), 128), rows=slice(12, 14), cols=slice(0, 2))\n"
                "print('reached')\n")
    return "write_plane('layers', np.full((2, 2), 1), rows=slice(12, 14), cols=slice(0, 2))\nprint('reached')\n"


ALWAYS_EQUAL = ("class E:\n    def __eq__(self, other):\n        return True\n"
                "    def __ne__(self, other):\n        return False\n    __hash__ = None\n")

WHERE = ["before a sidecar edit", "before a plane write", "at the end"]

# The script clears the run's stroke, or swaps in another Stroke (a shallow
# copy of the run's own, so it looks the same). Through vars(): the history's
# own __setattr__ refuses the plain assignment at once (Ruling R26), and these
# tables test the layers behind it (R21, R22).
HISTORY_STROKE = "vars(doc.history)['stroke']"
STROKE_TAMPERINGS = [("cleared", "None"),
                     ("replaced", "__import__('dataclasses').replace(doc.history.stroke)")]


def _tamperings():
    cases = []
    for name in GUARDED_PLANES:
        text = _changed(name)
        cases += [
            (f"{name} replaced", f"vars(doc)['{name}'] = doc.{name}.copy()\n", text),
            (f"{name} written (flag set)", f"doc.{name}.setflags(write=True)\ndoc.{name}[1, 1] += 1\n", text),
            # The plane keeps its own flag and metadata: only its content tells.
            (f"{name} written through a view, flag put back",
             f"v = doc.{name}.view()\ndoc.{name}.setflags(write=True)\nv.setflags(write=True)\nv[1, 1] += 1\n"
             f"doc.{name}.setflags(write=False)\n", text),
            (f"{name} dtype", WARNINGS_OFF + f"    doc.{name}.dtype = {OTHER_DTYPE[name]}\n", text),
            (f"{name} shape", WARNINGS_OFF + f"    doc.{name}.shape = (-1,)\n", text),
            (f"{name} flag only", f"doc.{name}.setflags(write=True)\n", text),
        ]
    for name, value in (("objects", "()"), ("decals", "()"), ("tracks", "()"), ("zones", "()"),
                        ("sidecar", "__import__('tededit.sidecar').sidecar.Sidecar()")):
        cases.append((f"{name} replaced", f"vars(doc)['{name}'] = {value}\n", _replaced(name)))
    for name in ("pending_operations", "pending_object_ops", "pending_field_ops"):
        cases += [
            (f"{name} replaced", f"vars(doc)['{name}'] = list(doc.{name})\n", _replaced(name)),
            (f"{name} appended to", f"doc.{name}.append(None)\n", _replaced(name)),
        ]
    # An item swapped for one that equals everything: items compare by identity.
    cases.append(("pending_operations item always-equal", ALWAYS_EQUAL + "doc.pending_operations[0] = E()\n",
                  _replaced("pending_operations")))
    # The run's own stroke is part of the owned record (Ruling R21).
    cases += [(f"history.stroke {kind}", f"{HISTORY_STROKE} = {value}\n", _replaced("history.stroke"))
              for kind, value in STROKE_TAMPERINGS]
    # A deleted attribute is refused and put back like a replaced one (the
    # sidecar and heights are left out: the table's later edits read them
    # before any document operation starts).
    cases += [(f"{name} deleted", f"del vars(doc)['{name}']\n", (_changed if name in GUARDED_PLANES else _replaced)(name))
              for name in ("layers", "passability", "objects", "zones", "pending_operations")]
    cached = "The script changed doc.protected directly; change it through the document's methods"
    cases += [
        ("protected shape", WARNINGS_OFF + "    doc.protected.shape = (-1,)\n", cached),
        ("protected dtype", WARNINGS_OFF + "    doc.protected.dtype = np.uint8\n", cached),
    ]
    return cases


TAMPERINGS = _tamperings()


@pytest.mark.parametrize("where", WHERE)
@pytest.mark.parametrize("case, tamper, text", TAMPERINGS, ids=[c[0] for c in TAMPERINGS])
def test_every_tampering_is_refused(tmp_path, case, tamper, text, where):
    doc = guarded_map(tmp_path)
    entries = doc.history.entries()
    before = guarded_state(doc)
    after = {"before a sidecar edit": AFTER_EDIT, "before a plane write": after_write(case), "at the end": ""}
    code = BEFORE_EDIT + tamper + after[where]
    result = run_text(doc, code)
    assert result.error.rstrip().splitlines()[-1] == f"ScriptDirectWrite: {text}", result.error
    assert REACHED not in result.output
    assert_refused(doc, result, before, entries)


@pytest.mark.parametrize("after", [AFTER_EDIT, after_write("heights"), after_write("layers")],
                         ids=["sidecar edit", "layers write", "passability write"])
def test_the_tampering_table_edits_alone_pass(tmp_path, after):
    """The control: the legitimate edits around each tampering succeed."""
    doc = guarded_map(tmp_path)
    result = run_text(doc, BEFORE_EDIT + after)
    assert result.ok and result.changed and result.output == "reached\n", result.error


def test_a_group_checks_on_entry(tmp_path):
    """grouped() runs the provenance check before its savepoint, even with
    nothing inside the group to check (a script may open a group itself)."""
    doc = guarded_map(tmp_path)
    entries = doc.history.entries()
    before = guarded_state(doc)
    code = BEFORE_EDIT + "vars(doc)['objects'] = ()\nwith doc.grouped('Mine'):\n    print('inside')\n"
    result = run_text(doc, code)
    assert result.error.rstrip().splitlines()[-1] == f"ScriptDirectWrite: {_replaced('objects')}"
    assert "inside" not in result.output
    assert_refused(doc, result, before, entries)


@pytest.mark.parametrize("name", [*GUARDED_PLANES, "protected"])
def test_an_in_place_write_fails_at_once(tmp_path, name):
    """Ruling R18 (c): what a run hands out is read-only, so a script's
    in-place write is an immediate error and the run is abandoned."""
    doc = guarded_map(tmp_path)
    entries = doc.history.entries()
    before = guarded_state(doc)
    result = run_text(doc, BEFORE_EDIT + f"doc.{name}[1, 1] = 0\n" + AFTER_EDIT)
    assert result.error.rstrip().splitlines()[-1] == "ValueError: assignment destination is read-only"
    assert REACHED not in result.output
    assert_refused(doc, result, before, entries)


@pytest.mark.parametrize("code", ["", "raise RuntimeError('x')\n"], ids=["success", "failure"])
def test_flags_are_restored_after_every_run(tmp_path, code):
    """The editor path is unchanged after a run: every plane writable again
    (an editor edit writes in place) and the mask read-only, as always."""
    doc = guarded_map(tmp_path)
    flags = {name: getattr(doc, name).flags.writeable for name in GUARDED_PLANES}
    assert all(flags.values()) and not doc.protected.flags.writeable
    probe = ("flags = {n: getattr(doc, n).flags.writeable for n in ('heights', 'layers', 'passability')}\n"
             "print(sorted(flags.items()))\n")
    result = run_text(doc, probe + LAYERS_WRITE + code)
    assert result.output == "[('heights', False), ('layers', False), ('passability', False)]\n"
    assert result.ok is (code == "")
    assert {name: getattr(doc, name).flags.writeable for name in GUARDED_PLANES} == flags
    assert not doc.protected.flags.writeable
    protection_holds(doc)


def test_a_restore_reinstalls_a_broken_plane_whole(tmp_path):
    """A plane whose own array object was broken in place (its shape) is
    reinstalled from the owned copy, and the views are told the whole plane;
    an intact one is restored in place (the same object)."""
    doc = guarded_map(tmp_path)
    heights, layers = doc.heights, doc.layers
    expected = heights.copy()
    seen = []
    doc.callbacks.append(lambda d: seen.append(d.change))
    result = run_text(doc, LAYERS_WRITE + WARNINGS_OFF + "    doc.heights.shape = (-1,)\n")
    assert not result.ok
    assert doc.heights is not heights and np.array_equal(doc.heights, expected)
    assert doc.layers is layers
    assert seen and "heights" in seen[-1].planes and (seen[-1].window is None or seen[-1].full)


def test_an_always_equal_pending_item_is_refused(tmp_path):
    """The pending lists are compared item by item by identity (as the base
    guard did), in the check and in the restore: an item that equals every
    other is still not the document's own."""
    doc = guarded_map(tmp_path)
    entries = doc.history.entries()
    before = guarded_state(doc)
    items = tuple(doc.pending_operations)
    result = run_text(doc, ALWAYS_EQUAL + "doc.pending_operations[0] = E()\n" + LAYERS_WRITE + "print('reached')\n")
    assert result.error.rstrip().splitlines()[-1] == f"ScriptDirectWrite: {_replaced('pending_operations')}"
    assert REACHED not in result.output
    # guarded_state compares by equality, which the swapped item would pass.
    assert len(doc.pending_operations) == len(items)
    assert all(a is b for a, b in zip(doc.pending_operations, items))
    assert_refused(doc, result, before, entries)


# Ruling R20: inside a run, stroke control that script_run did not issue is
# refused before it touches anything; since Ruling R22 undo and redo are
# refused the same way (the one run guard on every entry point a run does not
# admit). Each follows a legitimate heights write, so the live heights are
# read-only when the call comes (the R18 re-review's I1 repro is the first).
STROKE_REFUSED = f"WriteRefusal: {SCRIPT_REFUSAL}"
UNDO_REFUSED = STROKE_REFUSED
STROKE_CONTROL = [
    ("history.cancel_stroke", "doc.history.cancel_stroke()", STROKE_REFUSED),
    ("history.abandon_stroke", "doc.history.abandon_stroke()", STROKE_REFUSED),
    ("history.end_stroke", "doc.history.end_stroke()", STROKE_REFUSED),
    ("history.begin_stroke", "doc.history.begin_stroke('Mine')", STROKE_REFUSED),
    ("doc.end_stroke", "doc.end_stroke()", STROKE_REFUSED),
    ("doc.begin_stroke", "doc.begin_stroke('Mine')", STROKE_REFUSED),
    ("doc.undo", "doc.undo()", UNDO_REFUSED),
    ("doc.redo", "doc.redo()", UNDO_REFUSED),
    ("history.undo", "doc.history.undo()", UNDO_REFUSED),
    ("history.redo", "doc.history.redo()", UNDO_REFUSED),
]


@pytest.mark.parametrize("case, call, last", STROKE_CONTROL, ids=[c[0] for c in STROKE_CONTROL])
def test_stroke_control_in_a_run_is_refused(tmp_path, case, call, last):
    doc = guarded_map(tmp_path)
    entries = doc.history.entries()
    assert entries[1] == ("Primed",)
    before = guarded_state(doc)
    result = run_text(doc, WINDOW + call + "\nprint('reached')\n")
    assert result.error.rstrip().splitlines()[-1] == last, result.error
    assert REACHED not in result.output
    assert_refused(doc, result, before, entries)


@pytest.mark.parametrize("then", ["writes", "nothing"])
@pytest.mark.parametrize("case, call, last", STROKE_CONTROL, ids=[c[0] for c in STROKE_CONTROL])
def test_caught_stroke_control_keeps_the_run(tmp_path, case, call, last, then):
    """A script that swallows the refusal goes on with the stroke untouched:
    its writes (before and after) end as one Script entry, or a run that
    wrote nothing as nothing (the redo entry kept)."""
    doc = guarded_map(tmp_path)
    entries = doc.history.entries()
    before, start = guarded_state(doc), content(doc)
    catch = f"try:\n    {call}\nexcept Exception as exc:\n    print(type(exc).__name__)\n"
    code = WINDOW + catch + LAYERS_WRITE if then == "writes" else catch
    result = run_text(doc, code)
    assert result.ok, result.error
    assert result.output == last.split(":")[0] + "\n"
    assert doc.history.stroke is None and not doc.script_running
    if then == "nothing":
        assert not result.changed and guarded_state(doc) == before and doc.history.entries() == entries
    else:
        assert result.changed and doc.history.entries() == ((*entries[0], SCRIPT_LABEL), ())
        assert (doc.heights[2:6, 2:6] == 99).all() and (doc.layers[10:12, 0:2] == 1).all()
        assert doc.undo() and content(doc) == start
        assert doc.redo() and doc.history.entries() == ((*entries[0], SCRIPT_LABEL), ())
    for name in GUARDED_PLANES:
        assert getattr(doc, name).flags.writeable, name
    protection_holds(doc)


# Ruling R21: the run's own stroke is part of the owned record. A script that
# clears or swaps doc.history.stroke (a public attribute, no method guard sees
# it) is refused by the next owned operation or the end-of-run check, and a
# failure abandons the run's own stroke whatever the history holds. Each
# follows a heights write (the re-review's probe4 case is the first).
RUN_STROKE = [
    ("cleared, raise", f"{HISTORY_STROKE} = None\nraise RuntimeError('x')\n", "RuntimeError: x"),
    ("cleared, write_plane", f"{HISTORY_STROKE} = None\n" + LAYERS_WRITE + "print('reached')\n",
     f"ScriptDirectWrite: {_replaced('history.stroke')}"),
    ("replaced, raise", f"{HISTORY_STROKE} = {STROKE_TAMPERINGS[1][1]}\nraise RuntimeError('x')\n",
     "RuntimeError: x"),
    ("replaced, otherwise a success", f"{HISTORY_STROKE} = {STROKE_TAMPERINGS[1][1]}\n",
     f"ScriptDirectWrite: {_replaced('history.stroke')}"),
    # The history itself is part of the owned record too (a swapped History
    # holding the run's stroke would otherwise pass).
    ("history swapped, raise",
     "import copy\nh = copy.copy(doc.history)\nvars(doc)['history'] = h\nraise RuntimeError('x')\n", "RuntimeError: x"),
    ("history swapped, write_plane",
     "import copy\nh = copy.copy(doc.history)\nvars(doc)['history'] = h\n" + LAYERS_WRITE + "print('reached')\n",
     f"ScriptDirectWrite: {_replaced('history')}"),
    ("history swapped, otherwise a success",
     "import copy\nh = copy.copy(doc.history)\nvars(doc)['history'] = h\n",
     f"ScriptDirectWrite: {_replaced('history')}"),
]


@pytest.mark.parametrize("case, code, last", RUN_STROKE, ids=[c[0] for c in RUN_STROKE])
def test_the_runs_own_stroke_is_owned(tmp_path, case, code, last):
    doc = guarded_map(tmp_path)
    entries = doc.history.entries()
    assert entries[1] == ("Primed",)
    before = guarded_state(doc)
    result = run_text(doc, WINDOW + code)
    assert result.error.rstrip().splitlines()[-1] == last, result.error
    assert REACHED not in result.output
    assert_refused(doc, result, before, entries)


# Ruling R22: whether a command is admitted during a run never
# depends on state a script can reach. Clearing or swapping the history's
# stroke, swapping the history itself or clearing script_running (all public)
# before undo, redo, save or stroke control used to let them through: undo
# popped an earlier entry and reported "nothing changed", and a save reached
# staging. Each call is now refused before it touches anything.
R22_TAMPERINGS = [
    ("stroke cleared", f"{HISTORY_STROKE} = None\n"),
    ("stroke replaced", f"{HISTORY_STROKE} = {STROKE_TAMPERINGS[1][1]}\n"),
    ("history replaced", "import copy\nvars(doc)['history'] = copy.copy(doc.history)\n"),
    ("script_running cleared", "vars(doc)['script_running'] = False\n"),
]
R22_CALLS = [
    ("doc.undo", "doc.undo()"),
    ("doc.redo", "doc.redo()"),
    ("doc.save", "doc.save(TARGET)"),
    ("doc.save_copy", "doc.save_copy(TARGET)"),
    ("history.undo", "doc.history.undo()"),
    ("history.redo", "doc.history.redo()"),
    ("history.end_stroke", "doc.history.end_stroke()"),
]


def stacks(doc):
    """The history's undo and redo stacks as entry objects (identity)."""
    return tuple(map(id, doc.history._undo)), tuple(map(id, doc.history._redo))


def files(path):
    """Every file under ``path`` with its size and mtime."""
    return {p: (p.stat().st_size, p.stat().st_mtime_ns) for p in Path(path).rglob("*") if p.is_file()}


@pytest.fixture
def no_staging(monkeypatch):
    """Records any save staging or install (a refused save reaches neither)."""
    from tededit import kernel
    calls = []
    real_stage, real_install = MapDocument._stage_with_base, kernel.install_document

    def stage(self, *args, **kwargs):
        calls.append("stage")
        return real_stage(self, *args, **kwargs)

    def install(*args, **kwargs):
        calls.append("install")
        return real_install(*args, **kwargs)
    monkeypatch.setattr(MapDocument, "_stage_with_base", stage)
    monkeypatch.setattr(kernel, "install_document", install)
    return calls


def _r22_code(tmp_path, code):
    return f"TARGET = {str(tmp_path / 'out' / 'saved.ted')!r}\n" + code


@pytest.mark.parametrize("call", R22_CALLS, ids=[c[0] for c in R22_CALLS])
@pytest.mark.parametrize("tamper", R22_TAMPERINGS, ids=[t[0] for t in R22_TAMPERINGS])
def test_review_round_3_tampered_admission_is_refused(tmp_path, no_staging, tamper, call):
    doc = guarded_map(tmp_path)
    (tmp_path / "out").mkdir()
    no_staging.clear()          # the map's own setup saved it
    entries, held = doc.history.entries(), stacks(doc)
    assert entries[1] == ("Primed",)
    before, disk = guarded_state(doc), files(tmp_path)
    result = run_text(doc, _r22_code(tmp_path, WINDOW + tamper[1] + call[1] + "\nprint('reached')\n"))
    assert result.error.rstrip().splitlines()[-1] == STROKE_REFUSED, result.error
    assert REACHED not in result.output
    assert stacks(doc) == held and files(tmp_path) == disk and not no_staging
    assert not (tmp_path / "out" / "saved.ted").exists()
    assert_refused(doc, result, before, entries)


@pytest.mark.parametrize("call", R22_CALLS, ids=[c[0] for c in R22_CALLS])
@pytest.mark.parametrize("tamper", R22_TAMPERINGS, ids=[t[0] for t in R22_TAMPERINGS])
def test_review_round_3_a_caught_refusal_changes_nothing(tmp_path, no_staging, tamper, call):
    """The script swallows the refusal: nothing it reached changed anything
    (a tampered stroke or history is then refused at the run's end; a
    cleared script_running alone ends as a run with no change)."""
    doc = guarded_map(tmp_path)
    (tmp_path / "out").mkdir()
    no_staging.clear()          # the map's own setup saved it
    entries, held = doc.history.entries(), stacks(doc)
    before, disk = guarded_state(doc), files(tmp_path)
    catch = f"try:\n    {call[1]}\nexcept Exception as exc:\n    print(type(exc).__name__)\n"
    result = run_text(doc, _r22_code(tmp_path, tamper[1] + catch))
    assert result.output == "WriteRefusal\n", (result.output, result.error)
    assert not result.changed
    assert guarded_state(doc) == before and doc.history.entries() == entries and stacks(doc) == held
    assert files(tmp_path) == disk and not no_staging
    assert doc.history.stroke is None and not doc.script_running
    assert doc.redo() and doc.history.entries() == ((*entries[0], *entries[1]), ())


def _layer_map(tmp_path):
    """script_map whose last undo entry adds a user layer, and a primed redo."""
    from dataclasses import replace
    from tededit.object_layers import UserLayer
    doc = script_map(tmp_path)
    assert doc.set_sidecar(replace(doc.sidecar, layers=doc.sidecar.layers + (UserLayer("Made"),)),
                           label="New layer")
    return primed_redo(doc)


@pytest.mark.parametrize("prefix", ["", WINDOW], ids=["first", "after a write"])
@pytest.mark.parametrize("kind", ["layer", "terrain"])
def test_review_round_3_an_earlier_entry_is_never_undone(tmp_path, kind, prefix):
    """with the stroke cleared, undo popped the last entry
    (a layer vanished; a terrain undo failed on the frozen plane after the
    pop). The undo is refused and the entry, and what it made, stay."""
    doc = _layer_map(tmp_path) if kind == "layer" else guarded_map(tmp_path)
    entries, held = doc.history.entries(), stacks(doc)
    assert entries[0][-1] == ("New layer" if kind == "layer" else "Before")
    layers = doc.sidecar.layers
    before = guarded_state(doc)
    result = run_text(doc, prefix + f"{HISTORY_STROKE} = None\ndoc.undo()\nprint('reached')\n")
    assert result.error.rstrip().splitlines()[-1] == STROKE_REFUSED, result.error
    assert REACHED not in result.output
    assert stacks(doc) == held and doc.sidecar.layers == layers
    assert_refused(doc, result, before, entries)


# Ruling R23 (re-review of R22): the token that lets script_run's own stroke
# control through admitted any refused entry point while it was set, and the
# failure path's abandon_stroke called the public doc.history.callbacks with
# it set, so a callback the script registered could undo an earlier entry
# (and the run said "nothing changed") or finish a save during the run. Now
# History and document notifications are held for the whole run and sent
# after it, and the token admits only the one call script_run issues.
R23_CALLS = [
    ("undo", "d.undo()"),
    ("redo", "d.redo()"),
    ("save", "d.save(TARGET)"),
    ("save_copy", "d.save_copy(TARGET)"),
    ("adopt_owned", "d.adopt_owned()"),
]
R23_ENDS = [("raises", "raise ValueError('boom')\n"), ("finishes", "")]
R23_LOG = "r23_callback_log"
R23_CALLBACKS = """\
import sys
log = sys.modules[{log!r}].entries
def attempt(d, source):
    if not d.script_running:
        log.append((source, 'after'))       # after the run: not the attack
        return
    try:
        {call}
        log.append((source, 'executed'))
    except Exception as exc:
        log.append((source, type(exc).__name__))
def on_history(d):
    attempt(d, 'history')
def on_document(d):
    attempt(d, 'document')
doc.history.callbacks.append(on_history)
doc.callbacks.append(on_document)
"""


@pytest.mark.parametrize("end", R23_ENDS, ids=[e[0] for e in R23_ENDS])
@pytest.mark.parametrize("call", R23_CALLS, ids=[c[0] for c in R23_CALLS])
def test_review_round_3_rereview_no_callback_runs_inside_a_run(tmp_path, monkeypatch, no_staging, call, end):
    """The probe's cases A and B, for every refused call a callback could
    make: no callback the script registered runs inside the run, nor after
    it (the callback lists are owned, Ruling R24): the run is refused at its
    next write, the document byte-identical with its redo, and no file is
    written."""
    import types
    log = types.SimpleNamespace(entries=[])
    monkeypatch.setitem(sys.modules, R23_LOG, log)
    doc = guarded_map(tmp_path)
    (tmp_path / "out").mkdir()
    no_staging.clear()          # the map's own setup saved it
    entries, held = doc.history.entries(), stacks(doc)
    before, disk = guarded_state(doc), files(tmp_path)
    code = R23_CALLBACKS.format(log=R23_LOG, call=call[1]) + WINDOW + end[1]
    result = run_text(doc, _r22_code(tmp_path, code))
    assert log.entries == []
    assert files(tmp_path) == disk and not no_staging
    assert not (tmp_path / "out" / "saved.ted").exists()
    # The registration comes before the write, which is refused (R24).
    assert result.error.rstrip().splitlines()[-1] == f"ScriptDirectWrite: {_replaced('callbacks')}", result.error
    assert stacks(doc) == held
    assert_refused(doc, result, before, entries)
    assert log.entries == []


# Ruling R24 (re-review of R23): a callback a script registered fired after
# the run, where it could undo an earlier entry or save while the run said
# "nothing changed". The document's and the history's callback lists are
# part of the owned record: a registration, removal or replacement is
# refused at the next owned operation or the run's end, and the failure path
# puts the recorded lists back before the held notifications go out.
# (id, the list, its name in the refusal, how the script replaces it: the
# history's through vars(), around its __setattr__, Ruling R26)
R24_LISTS = [("document", "doc.callbacks", "callbacks", "vars(doc)['callbacks']"),
             ("history", "doc.history.callbacks", "history.callbacks", "vars(doc.history)['callbacks']")]
R24_TAMPERS = [
    ("appended-undo", "{target}.append(hook)\n", "d.undo()"),
    ("appended-save", "{target}.append(hook)\n", "d.save(TARGET)"),
    ("inserted-save", "{target}.insert(0, hook)\n", "d.save(TARGET)"),
    ("removed", "{target}.clear()\n", "d.undo()"),
    ("items-swapped", "{target}[:] = [hook]\n", "d.save(TARGET)"),
    ("list-replaced", "{assign} = [hook]\n", "d.undo()"),
]
R24_ENDS = [
    ("raises", "raise ValueError('boom')\n"),
    ("finishes", ""),
    ("writes", "write_plane('heights', np.full((2, 2), 7), rows=slice(8, 10), cols=slice(8, 10))\n"
               "print('reached')\n"),
]
R24_LOG = "r24_hook_log"
R24_HOOK = """\
import sys
log = sys.modules[{log!r}]
def hook(d):
    log.calls += 1
    try:
        {call}
    except Exception:
        pass
"""


@pytest.mark.parametrize("end", R24_ENDS, ids=[e[0] for e in R24_ENDS])
@pytest.mark.parametrize("tamper", R24_TAMPERS, ids=[t[0] for t in R24_TAMPERS])
@pytest.mark.parametrize("which", R24_LISTS, ids=[w[0] for w in R24_LISTS])
def test_review_r24_the_callback_lists_are_owned(tmp_path, monkeypatch, no_staging, which, tamper, end):
    """A script that registers, removes or replaces a callback is refused
    (or abandoned by its own raise): the hook is never called, the lists are
    the ones the run found, the document is byte-identical with its undo and
    redo stacks, no file is written, and the existing consumers still hear
    of the run once after it."""
    import types
    log = types.SimpleNamespace(calls=0)
    monkeypatch.setitem(sys.modules, R24_LOG, log)
    doc = guarded_map(tmp_path)
    (tmp_path / "out").mkdir()
    no_staging.clear()          # the map's own setup saved it
    heard = []

    def on_document(d):
        heard.append(("document", d.script_running))

    def on_history(d):
        heard.append(("history", d.script_running))
    doc.callbacks.append(on_document)
    doc.history.callbacks.append(on_history)
    lists = [(doc.callbacks, tuple(doc.callbacks)), (doc.history.callbacks, tuple(doc.history.callbacks))]
    entries, held = doc.history.entries(), stacks(doc)
    before, disk = guarded_state(doc), files(tmp_path)
    code = (R24_HOOK.format(log=R24_LOG, call=tamper[2]) + WINDOW + tamper[1].format(target=which[1], assign=which[3])
            + end[1])
    result = run_text(doc, _r22_code(tmp_path, code))
    assert log.calls == 0
    for live, (items_list, items) in zip((doc.callbacks, doc.history.callbacks), lists):
        assert live is items_list and len(live) == len(items) and all(a is b for a, b in zip(live, items))
    assert sorted(heard) == [("document", False), ("history", False)], heard
    assert files(tmp_path) == disk and not no_staging
    assert not (tmp_path / "out" / "saved.ted").exists()
    last = "ValueError: boom" if end[0] == "raises" else f"ScriptDirectWrite: {_replaced(which[2])}"
    assert result.error.rstrip().splitlines()[-1] == last, result.error
    assert REACHED not in result.output
    assert stacks(doc) == held
    assert_refused(doc, result, before, entries)
    assert log.calls == 0


def test_r24_a_run_that_leaves_the_lists_alone_commits(tmp_path):
    """The positive control: a script that reads the callback lists and
    writes commits one Script entry, and the consumers hear of it after."""
    doc = guarded_map(tmp_path)
    heard = []

    def on_document(d):
        heard.append(("document", d.script_running))

    def on_history(d):
        heard.append(("history", d.script_running))
    doc.callbacks.append(on_document)
    doc.history.callbacks.append(on_history)
    entries = doc.history.entries()
    result = run_text(doc, "print(len(doc.callbacks), len(doc.history.callbacks))\n" + WINDOW)
    assert result.ok and result.changed, (result.summary, result.error)
    assert doc.history.entries() == ((*entries[0], SCRIPT_LABEL), ())
    assert sorted(heard) == [("document", False), ("history", False)], heard


def test_the_token_admits_only_the_issued_call(tmp_path, monkeypatch):
    """While script_run's failure path abandons its stroke (the token held
    for that one call), a call to doc.undo from inside the abandon is
    refused: the token is bound to History.abandon_stroke and spent on it."""
    doc = guarded_map(tmp_path)
    entries, held = doc.history.entries(), stacks(doc)
    before = guarded_state(doc)
    seen = []
    real = MapDocument._stroke_closed

    def closed(self, *args, **kwargs):
        if self._run is not None:
            try:
                self.undo()
                seen.append("executed")
            except Exception as exc:      # noqa: BLE001 - an admitted undo fails on the frozen plane
                seen.append((type(exc).__name__, getattr(exc, "error_class", None), str(exc)))
        return real(self, *args, **kwargs)
    monkeypatch.setattr(MapDocument, "_stroke_closed", closed)
    result = run_text(doc, WINDOW + "raise ValueError('boom')\n")
    assert seen == [("WriteRefusal", "script", SCRIPT_REFUSAL)]
    monkeypatch.undo()
    assert stacks(doc) == held
    assert_refused(doc, result, before, entries)


@pytest.mark.parametrize("name", ["abandon_stroke", "end_stroke"])
def test_the_run_issues_the_class_stroke_control(tmp_path, name):
    """script_run calls History's own stroke control, not an attribute of
    the same name a script set on the history object: the abandon still
    restores everything and the commit still records the Script entry."""
    doc = guarded_map(tmp_path)
    entries, before = doc.history.entries(), guarded_state(doc)
    patch = f"vars(doc.history)[{name!r}] = lambda *a: False\n"     # around __setattr__ (R26)
    if name == "abandon_stroke":
        result = run_text(doc, WINDOW + patch + "raise ValueError('boom')\n")
        assert result.error.rstrip().splitlines()[-1] == "ValueError: boom", result.error
        assert_refused(doc, result, before, entries)
    else:
        result = run_text(doc, WINDOW + patch)
        assert result.ok and result.changed, (result.summary, result.error)
        assert doc.history.entries() == ((*entries[0], SCRIPT_LABEL), ())
        assert doc.history.stroke is None and not doc.script_running


# --- Ruling R25: the interpreter-level doors ----------------

def _hooks():
    """The interpreter hooks a script could set: this thread's and the
    threading module's profile and trace functions."""
    return sys.getprofile(), sys.gettrace(), threading.getprofile(), threading.gettrace()


@pytest.fixture
def hooks_kept():
    """The hooks before the test; put back afterwards even when a broken run
    left a script's hook installed (so one failure cannot leak into others)."""
    before = _hooks()
    yield before
    sys.setprofile(before[0])
    sys.settrace(before[1])
    threading.setprofile(before[2])
    threading.settrace(before[3])


R25_LOG = "r25_hook_log"
R25_WRAPPED = [
    ("history-undo", "type(doc.history).undo.__wrapped__(doc.history)\n"),
    ("document-undo", "type(doc).undo.__wrapped__(doc)\n"),
    ("document-save", "type(doc).save.__wrapped__(doc, TARGET)\n"),
    ("history-init", "type(doc.history).__init__.__wrapped__(doc.history, doc)\n"),
]


@pytest.mark.parametrize("call", R25_WRAPPED, ids=[c[0] for c in R25_WRAPPED])
def test_r25_a_refused_entry_point_has_no_unguarded_original(tmp_path, no_staging, call):
    """Probe W1: a refused entry point exposes no ``__wrapped__`` to call
    around the guard; the script fails there and the run is abandoned."""
    doc = guarded_map(tmp_path)
    (tmp_path / "out").mkdir()
    no_staging.clear()          # the map's own setup saved it
    entries, held = doc.history.entries(), stacks(doc)
    before, disk = guarded_state(doc), files(tmp_path)
    code = WINDOW + f"s = doc.history.stroke\n{HISTORY_STROKE} = None\n" + call[1] + "print('reached')\n"
    result = run_text(doc, _r22_code(tmp_path, code))
    last = result.error.rstrip().splitlines()[-1]
    assert last == "AttributeError: 'function' object has no attribute '__wrapped__'", result.error
    assert REACHED not in result.output
    assert files(tmp_path) == disk and not no_staging
    assert not (tmp_path / "out" / "saved.ted").exists()
    assert stacks(doc) == held
    assert_refused(doc, result, before, entries)


@pytest.mark.parametrize("name", ["abandon_stroke", "end_stroke"])
def test_r25_the_run_ignores_a_class_patch_of_its_stroke_control(tmp_path, monkeypatch, name):
    """Probe W2: script_run binds History's stroke control at import, so a
    script that patches the class's abandon_stroke and raises still has the
    run abandoned byte-identical, and a patched end_stroke still commits."""
    from tededit.history import History
    monkeypatch.setattr(History, name, getattr(History, name))      # put back after the test
    doc = guarded_map(tmp_path)
    entries, held, before = doc.history.entries(), stacks(doc), guarded_state(doc)
    patch = f"type(doc.history).{name} = lambda *a: False\n"
    if name == "abandon_stroke":
        result = run_text(doc, WINDOW + patch + "raise ValueError('boom')\n")
        assert getattr(History, name)(doc.history) is False     # the patch took
        monkeypatch.undo()
        assert result.error.rstrip().splitlines()[-1] == "ValueError: boom", result.error
        assert stacks(doc) == held
        assert_refused(doc, result, before, entries)
    else:
        result = run_text(doc, WINDOW + patch)
        assert getattr(History, name)(doc.history) is False
        monkeypatch.undo()
        assert result.ok and result.changed, (result.summary, result.error)
        assert doc.history.entries() == ((*entries[0], SCRIPT_LABEL), ())
        assert doc.history.stroke is None and not doc.script_running
        assert doc.undo() and content(doc) == before[0][0]


R25_SETTERS = [
    ("profile", "sys.setprofile(hook)\n"),
    ("trace", "sys.settrace(hook)\n"),
    ("both", "sys.setprofile(hook)\nsys.settrace(hook)\n"),
]
R25_THREADING = "threading.setprofile(hook)\nthreading.settrace(hook)\n"
R25_STEAL = """\
import sys, threading
log = sys.modules[{log!r}]
history = doc.history
def hook(frame, event, arg):
    if event == 'call' and not log.stolen and doc._run is not None and doc._run_issued is not None:
        log.stolen.append('token')
        try:
            history.abandon_stroke()
            log.stolen.append('admitted')
        except Exception as exc:
            log.stolen.append(type(exc).__name__)
def callback(d):
    log.calls += 1
"""
R25_REGISTER = "doc.history.callbacks.append(callback)\n"     # after the write: it alone is refused


@pytest.mark.parametrize("setter", R25_SETTERS, ids=[s[0] for s in R25_SETTERS])
def test_r25_a_hook_cannot_steal_the_failure_paths_token(tmp_path, monkeypatch, hooks_kept, setter):
    """Probe N1 P1: a profile or trace hook the script sets is gone when exec
    ends, so it never sees the token the failure path issues: the document
    is byte-identical, the callback it registered is removed and never
    called, the summary says nothing changed, and every hook is as before."""
    import types
    log = types.SimpleNamespace(calls=0, stolen=[])
    monkeypatch.setitem(sys.modules, R25_LOG, log)
    doc = guarded_map(tmp_path)
    callbacks = (doc.history.callbacks, tuple(doc.history.callbacks))
    entries, held, before = doc.history.entries(), stacks(doc), guarded_state(doc)
    code = (R25_STEAL.format(log=R25_LOG) + WINDOW + R25_REGISTER + R25_THREADING + setter[1]
            + "raise ValueError('boom')\n")
    result = run_text(doc, code)
    assert _hooks() == hooks_kept
    assert log.stolen == [] and log.calls == 0
    live, items = callbacks
    assert doc.history.callbacks is live and tuple(live) == items
    assert result.error.rstrip().splitlines()[-1] == "ValueError: boom", result.error
    assert stacks(doc) == held
    assert_refused(doc, result, before, entries)
    assert log.stolen == [] and log.calls == 0


R25_LATE_WRITE = """\
import sys, threading
log = sys.modules[{log!r}]
def hook(frame, event, arg):
    if (event == 'call' and doc._run is None and doc.script_running
            and frame.f_code.co_name == '_issue_stroke'):
        log.stolen.append('late')
        doc.heights[10, 10] = 1234
"""


@pytest.mark.parametrize("setter", R25_SETTERS, ids=[s[0] for s in R25_SETTERS])
def test_r25_a_hook_cannot_write_after_verification(tmp_path, monkeypatch, hooks_kept, setter):
    """Probe N1 P2: a hook cannot write between the end-of-run verification
    and the commit; the commit is the run's window alone, and undoing it
    gives the document back byte for byte."""
    import types
    log = types.SimpleNamespace(calls=0, stolen=[])
    monkeypatch.setitem(sys.modules, R25_LOG, log)
    doc = guarded_map(tmp_path)
    entries, before = doc.history.entries(), guarded_state(doc)
    value = int(doc.heights[10, 10])
    result = run_text(doc, R25_LATE_WRITE.format(log=R25_LOG) + WINDOW + R25_THREADING + setter[1])
    assert _hooks() == hooks_kept
    assert log.stolen == []
    assert result.ok and result.changed, (result.summary, result.error)
    assert int(doc.heights[10, 10]) == value
    assert doc.history.entries() == ((*entries[0], SCRIPT_LABEL), ())
    assert doc.undo() and content(doc) == before[0][0]


R25_AT_RESET = """\
import sys
log = sys.modules[{log!r}]
history = doc.history
def hook(frame, event, arg):
    if event == 'c_call' and frame.f_globals.get('__name__') == 'tededit.scripting':
        for name, call in (('undo', doc.undo), ('abandon', history.abandon_stroke),
                           ('end', history.end_stroke)):
            try:
                call()
                log.stolen.append((name, 'admitted'))
            except Exception as exc:
                log.stolen.append((name, type(exc).__name__, getattr(exc, 'error_class', None)))
sys.setprofile(hook)
"""


def test_r25_a_hook_at_the_reset_finds_no_token(tmp_path, monkeypatch, hooks_kept):
    """A profile hook still fires at the reset's own call (sys.setprofile is
    a C call). No token is issued there, so whatever it calls is refused,
    and the run commits its window alone."""
    import types
    log = types.SimpleNamespace(calls=0, stolen=[])
    monkeypatch.setitem(sys.modules, R25_LOG, log)
    doc = guarded_map(tmp_path)
    entries, before = doc.history.entries(), guarded_state(doc)
    result = run_text(doc, WINDOW + R25_AT_RESET.format(log=R25_LOG))
    assert _hooks() == hooks_kept
    refused = [(name, "WriteRefusal", "script") for name in ("undo", "abandon", "end")]
    assert log.stolen == refused, log.stolen
    assert result.ok and result.changed, (result.summary, result.error)
    assert doc.history.entries() == ((*entries[0], SCRIPT_LABEL), ())
    assert doc.undo() and content(doc) == before[0][0]


def test_r25_a_run_leaves_the_hooks_as_it_found_them(tmp_path, hooks_kept):
    """Whatever hooks were set before the run (coverage's or a debugger's
    trace under pytest, an owner's profiler) are the hooks after it, also
    when the script cleared them."""
    doc = guarded_map(tmp_path)

    def owner(frame, event, arg):
        return None
    sys.setprofile(owner)
    threading.setprofile(owner)
    try:
        result = run_text(doc, "import sys, threading\nsys.setprofile(None)\nthreading.setprofile(None)\n"
                               "sys.settrace(None)\nthreading.settrace(None)\n")
        hooks = _hooks()
    finally:
        sys.setprofile(hooks_kept[0])
        threading.setprofile(hooks_kept[2])
    assert result.ok, result.error
    assert hooks == (owner, hooks_kept[1], owner, hooks_kept[3])


# --- Ruling R26: script_run owns its transaction privately ------------
#
# The run's before windows, object snapshot, redo stack and history settings
# live in a private record. Commit and rollback read only that record, never
# doc.history.stroke's contents or the live history settings, so tampering
# with either changes nothing: the run is refused (byte-identical, no entry,
# the redo kept) or ends exactly as the untampered run on a fresh copy of the
# map ends. doc.history refuses public attribute assignment during a run.
import dataclasses

from tededit.history import History, Stroke

R26_EDITS = ("from dataclasses import replace\n"
             "write_plane('layers', np.ones_like(doc.layers))\n"
             + WINDOW +
             "doc.move_objects({11: (80.0, 80.0)})\n"
             "doc.set_sidecar(replace(doc.sidecar, protect=()), label='Unprotect')\n")
R26_ENDS = [("finishes", ""), ("raises", "raise ValueError('boom')\n")]
HISTORY_REFUSED = f"WriteRefusal: {SCRIPT_REFUSAL}"


def _content_state(doc):
    """guarded_state without the stacks (content still names the undo labels)."""
    return content(doc), plane_meta(doc), tuple(doc.pending_object_ops), tuple(doc.pending_field_ops), mask_state(doc)


def _public_history(doc):
    return {name: value for name, value in vars(doc.history).items() if not name.startswith("_")}


def r26_outcome(doc, result):
    """What a run leaves that two fresh copies of the map can compare: the
    result, the document with its stacks, and the history's public fields."""
    return result.ok, result.changed, result.summary, guarded_state(doc), _public_history(doc)


_R26_REFERENCE = {}


def r26_reference(tmp_path, code):
    """The untampered run of ``code`` on a fresh copy of guarded_map: its
    outcome, the content before the run and the content after it."""
    if code not in _R26_REFERENCE:
        folder = tmp_path / f"reference{len(_R26_REFERENCE)}"
        folder.mkdir()
        doc = guarded_map(folder)
        start = _content_state(doc)
        result = run_text(doc, code)
        _R26_REFERENCE[code] = (r26_outcome(doc, result), start, _content_state(doc))
    return _R26_REFERENCE[code]


def r26_check(tmp_path, tamper, end, *, must_refuse=False, last=None):
    """Run R26_EDITS, ``tamper`` and ``end`` on guarded_map, and the same
    without the tampering on a fresh copy: refused, or identical to it
    (with undo and redo byte-exact three times). Returns which."""
    code = R26_EDITS + end
    reference, start, finished = r26_reference(tmp_path, code)
    doc = guarded_map(tmp_path)
    entries, before = doc.history.entries(), guarded_state(doc)
    assert _content_state(doc) == start
    result = run_text(doc, R26_EDITS + tamper + end)
    if last is not None:
        assert result.error.rstrip().splitlines()[-1] == last, result.error
    if not result.ok:
        assert_refused(doc, result, before, entries)
        assert doc.history.max_entries == 200
        return "refused"
    assert not must_refuse and end == "", (result.summary, result.error)
    assert r26_outcome(doc, result) == reference
    assert doc.history.entries() == ((*entries[0], SCRIPT_LABEL), ())
    for _ in range(3):
        assert doc.undo() and _content_state(doc) == start
        assert doc.redo() and _content_state(doc) == finished
    return "identical"


def test_r26_the_reference_runs(tmp_path):
    """The table's control: the edits alone commit one Script entry (which
    unprotects the map), and with a raise change nothing."""
    finished, start, _ = r26_reference(tmp_path, R26_EDITS)
    assert finished[:3] == (True, True, "Script done: one undo entry")
    assert finished[3][0][1] == (("Before", SCRIPT_LABEL), ()) and finished[3][-1] is None
    raised = r26_reference(tmp_path, R26_EDITS + R26_ENDS[1][1])[0]
    assert raised[:3] == (False, False, "Script failed: ValueError: boom; nothing changed")
    assert raised[3][0][1] == (("Before",), ("Primed",)) and raised[3][0][0] == start[0]


# (id, the tampering, how the finishing run ends)
REVIEW_R4 = [
    ("stroke planes cleared", "doc.history.stroke.planes.clear()\n", "identical"),
    ("stroke redo_before emptied", "doc.history.stroke.redo_before = ()\n", "identical"),
    ("stroke objects_before cleared", "doc.history.stroke.objects_before = None\n", "identical"),
    ("history max_entries 0", "doc.history.max_entries = 0\n", "refused"),
    ("history max_entries 0 through vars", "vars(doc.history)['max_entries'] = 0\n", "identical"),
]


@pytest.mark.parametrize("end", R26_ENDS, ids=[e[0] for e in R26_ENDS])
@pytest.mark.parametrize("case, tamper, finished", REVIEW_R4, ids=[c[0] for c in REVIEW_R4])
def test_review_round_4_repros(tmp_path, case, tamper, finished, end):
    last = HISTORY_REFUSED if finished == "refused" else ("ValueError: boom" if end[1] else None)
    outcome = r26_check(tmp_path, tamper, end[1], last=last)
    assert outcome == ("refused" if end[1] else finished)


R26_VALUES = ("None", "()", "{}", "0", "10**9", "object()")


def _stroke_tamperings():
    """Every field of Stroke (dataclasses.fields: a new one is covered by
    default), each replaced, deleted, cleared and mutated in place."""
    rows = []
    for name in (f.name for f in dataclasses.fields(Stroke)):
        target = f"doc.history.stroke.{name}"
        rows += [(f"stroke.{name} = {value}", f"{target} = {value}\n", False) for value in R26_VALUES]
        rows += [
            (f"stroke.{name} deleted", f"del {target}\n", False),
            (f"stroke.{name} cleared", f"getattr({target}, 'clear', lambda: None)()\n", False),
            (f"stroke.{name} item set", f"v = {target}\nif isinstance(v, dict):\n    v['heights'] = object()\n"
                                        f"elif isinstance(v, list):\n    v.append(object())\n", False),
            (f"stroke.{name} popped", f"v = {target}\nif isinstance(v, dict) and v:\n    v.popitem()\n"
                                      f"elif isinstance(v, list) and v:\n    v.pop()\n", False),
        ]
    return rows


def _history_tamperings():
    """Every public field of a History (vars(): a new one is covered by
    default): assigned or deleted through the attribute (refused at once),
    and assigned, deleted, cleared and mutated in place through vars()."""
    rows = []
    for name in sorted(n for n in vars(History(None)) if not n.startswith("_")):
        item = f"vars(doc.history)[{name!r}]"
        rows += [(f"history.{name} = {value}", f"doc.history.{name} = {value}\n", True) for value in R26_VALUES]
        rows.append((f"history.{name} deleted", f"del doc.history.{name}\n", True))
        rows += [(f"vars history.{name} = {value}", f"{item} = {value}\n", False) for value in R26_VALUES]
        rows += [
            (f"vars history.{name} deleted", f"del {item}\n", False),
            (f"history.{name} cleared", f"getattr({item}, 'clear', lambda: None)()\n", False),
            (f"history.{name} appended to", f"v = {item}\nif isinstance(v, list):\n    v.append(object())\n", False),
            (f"history.{name} popped", f"v = {item}\nif isinstance(v, list) and v:\n    v.pop()\n", False),
        ]
    return rows


R26_TAMPERINGS = _stroke_tamperings() + _history_tamperings()


@pytest.mark.parametrize("end", R26_ENDS, ids=[e[0] for e in R26_ENDS])
@pytest.mark.parametrize("case, tamper, refused", R26_TAMPERINGS, ids=[c[0] for c in R26_TAMPERINGS])
def test_r26_no_public_tampering_changes_the_outcome(tmp_path, case, tamper, refused, end):
    """Each tampering, after the run's edits and before it finishes or
    raises: refused (byte-identical, no entry, the redo kept), or identical
    to the untampered run. An assignment through the history's attribute
    is refused at once (its own __setattr__)."""
    outcome = r26_check(tmp_path, tamper, end[1], must_refuse=refused, last=HISTORY_REFUSED if refused else None)
    assert outcome == "refused" or not end[1]


def test_r26_the_table_covers_every_field():
    """A field added to Stroke or to History's public state is in the table."""
    cases = {c[0] for c in R26_TAMPERINGS}
    for name in (f.name for f in dataclasses.fields(Stroke)):
        assert f"stroke.{name} cleared" in cases
    for name in ("callbacks", "evicted", "max_entries", "stroke"):
        assert f"history.{name} deleted" in cases and f"vars history.{name} = 0" in cases


def test_r26_the_history_refuses_assignment_only_during_a_run(tmp_path):
    """Outside a run the history's attributes are assigned as before (the
    editor and the tests set max_entries); inside one, through the
    attribute, never."""
    doc = guarded_map(tmp_path)
    doc.history.max_entries = 150
    assert doc.history.max_entries == 150
    result = run_text(doc, "doc.history.evicted = 5\n")
    assert result.error.rstrip().splitlines()[-1] == HISTORY_REFUSED, result.error
    assert doc.history.evicted == 0 and doc.history.max_entries == 150


# --- Ruling R28: a run captures only its owned planes; a failed commit rolls back -----
# The admitted doc.history.capture took any plane name (light, protected), so
# the private record held windows of planes the run does not own and both
# ends trusted them. During a run it refuses any other name before touching
# anything. A commit whose close raises rolls the run back from the record.
import tededit.document as document_module
from tededit.document import CAPTURE_REFUSAL

R28_REFUSED = f"WriteRefusal: {CAPTURE_REFUSAL}"
R28_FAILED = "RuntimeError: close failed"


def _capture(name):
    return f"doc.history.capture({name}, slice(0, 2), slice(0, 2))\n"


def _plane_names(doc):
    """Every attribute of the document (instance fields and properties,
    private ones included) that holds a 2-D array: its planes."""
    names = set()
    for name in dir(doc):
        if name.startswith("__"):
            continue
        try:
            value = getattr(doc, name)
        except Exception:   # noqa: BLE001 - a property this map cannot answer
            continue
        if isinstance(value, np.ndarray) and value.ndim == 2:
            names.add(name)
    return names


def test_r28_capture_refuses_every_plane_the_run_does_not_own(tmp_path):
    """Each non-owned plane of the document (and a name that is no plane,
    and one that is no string): refused at the capture, after the run's
    edits, whether the run would finish or raise; caught, the run commits
    exactly as the run without it (the capture touched nothing)."""
    (tmp_path / "probe").mkdir()
    probe = guarded_map(tmp_path / "probe")
    found = _plane_names(probe)
    assert set(GUARDED_PLANES) <= found and {"light", "protected"} <= found, found
    targets = [repr(name) for name in sorted(found - set(GUARDED_PLANES))] + ["'nope'", "['heights']"]
    for i, target in enumerate(targets):
        for end_name, end in R26_ENDS:
            folder = tmp_path / f"{i}-{end_name}"
            folder.mkdir()
            assert r26_check(folder, _capture(target), end, must_refuse=True, last=R28_REFUSED) == "refused"
        folder = tmp_path / f"{i}-caught"
        folder.mkdir()
        caught = ("try:\n    " + _capture(target) + "except Exception as exc:\n"
                  "    assert type(exc).__name__ == 'WriteRefusal', exc\n")
        assert r26_check(folder, caught, "") == "identical", target


R28_PROBE = [
    ("light, raise", _capture("'light'") + "raise ValueError('x')\n"),
    ("light then light None, finish", _capture("'light'") + "vars(doc)['light'] = None\n"),
    ("protected, raise", _capture("'protected'") + "raise ValueError('x')\n"),
]


@pytest.mark.parametrize("case, tail", R28_PROBE, ids=[c[0] for c in R28_PROBE])
def test_r28_the_reviewers_probe(tmp_path, case, tail):
    """S/rr4probe/probe_light.py: a heights window, then a capture of a
    plane the run does not own. Refused: byte-identical, no entry, the redo
    kept, protection in force."""
    doc = guarded_map(tmp_path)
    entries, before = doc.history.entries(), guarded_state(doc)
    result = run_text(doc, WINDOW + tail)
    assert result.error.rstrip().splitlines()[-1] == R28_REFUSED, result.error
    assert_refused(doc, result, before, entries)


R28_CLOSE_FAILURES = ["before the close", "after the close", "after the close at the cap"]


@pytest.mark.parametrize("mode", R28_CLOSE_FAILURES)
def test_r28_a_failed_commit_rolls_back_from_the_record(tmp_path, monkeypatch, mode):
    """The commit's close raises (before it changes anything, or after it
    pushed the entry, evicting at the cap): the run rolls back from its
    record, a failure whose summary says nothing changed and is true."""
    real = document_module._CLOSE

    def failing(history, entry, max_entries, evicted, *verdict):
        if mode != "before the close":
            real(history, entry, max_entries, evicted, *verdict)
        raise RuntimeError("close failed")

    monkeypatch.setattr(document_module, "_CLOSE", failing)
    doc = guarded_map(tmp_path)
    if mode.endswith("at the cap"):
        doc.history.max_entries = 1
    entries, before, public = doc.history.entries(), guarded_state(doc), _public_history(doc)
    dropped = [tuple(map(id, held)) for held in doc.history._dropped]
    result = run_text(doc, R26_EDITS)
    assert result.error.rstrip().splitlines()[-1] == R28_FAILED, result.error
    assert result.summary == f"Script failed: {R28_FAILED}; nothing changed"
    assert _public_history(doc) == public
    assert [tuple(map(id, held)) for held in doc.history._dropped] == dropped
    doc.history.max_entries = 200
    assert_refused(doc, result, before, entries)


# --- Ruling R30: capture windows are normalised and validated at the entry -----
# History.capture stored a stepped slice and merged it as a contiguous window,
# so a rollback or Undo wrote the wrong samples. Only a
# slice with step None or 1 whose bounds are ints (numpy's included) inside
# the plane, holding at least one value, is taken; it is stored as concrete
# start/stop ints. Anything else is refused before anything is read or stored:
# a WriteRefusal inside a run, a ValueError outside one.
from tededit.document import WINDOW_REFUSAL

R30_REFUSED = f"WriteRefusal: {WINDOW_REFUSAL}"
INDEX_OBJECT = "type('I', (), {'__index__': lambda self: 1})()"
# (id, the window's Python text): each refused as rows (cols a good slice)
R30_BAD = [
    ("step 2", "slice(0, 2, 2)"),
    ("step numpy 2", "slice(0, 4, np.int64(2))"),
    ("step -1", "slice(1, None, -1)"),
    ("step 0", "slice(0, 2, 0)"),
    ("negative start", "slice(-2, None)"),
    ("negative stop", "slice(0, -1)"),
    ("past the end", "slice(15, 18)"),
    ("empty", "slice(2, 2)"),
    ("reversed", "slice(3, 1)"),
    ("float bounds", "slice(0.0, 2.0)"),
    ("bool bounds", "slice(False, True)"),
    ("string bounds", "slice('a', 'b')"),
    ("index object bound", f"slice(0, {INDEX_OBJECT})"),
    ("an int", "0"),
    ("a list", "[0, 1]"),
    ("an array", "np.arange(2)"),
    ("None", "None"),
    ("a tuple", "(0, 2)"),
]
# Good windows in other spellings, and the concrete window each is stored as
# (the script map is 17 x 17).
R30_GOOD = [
    ("open start", "slice(None, 2)", (0, 2)),
    ("open stop", "slice(15, None)", (15, 17)),
    ("step 1", "slice(0, 2, 1)", (0, 2)),
    ("numpy bounds and step", "slice(np.int64(1), np.int32(3), np.int64(1))", (1, 3)),
    ("the whole axis", "slice(None)", (0, 17)),
]


def _window_capture(rows, cols="slice(0, 2)"):
    return f"doc.history.capture('heights', {rows}, {cols})\n"


@pytest.mark.parametrize("end", R26_ENDS, ids=[e[0] for e in R26_ENDS])
@pytest.mark.parametrize("position", ["rows", "cols"])
@pytest.mark.parametrize("case, window", R30_BAD, ids=[c[0] for c in R30_BAD])
def test_r30_a_bad_capture_window_is_refused(tmp_path, case, window, position, end):
    """Each bad window, after the run's edits (so it would merge with a
    stored one), whether the run would finish or raise: refused at the
    capture, byte-identical, no entry, the redo kept, protection in force."""
    tamper = _window_capture(window) if position == "rows" else _window_capture("slice(0, 2)", window)
    assert r26_check(tmp_path, tamper, end[1], must_refuse=True, last=R30_REFUSED) == "refused"


@pytest.mark.parametrize("case, window", R30_BAD, ids=[c[0] for c in R30_BAD])
def test_r30_a_caught_bad_window_touches_nothing(tmp_path, case, window):
    """Caught, the refused capture left the record alone: the run commits
    exactly as the run without it (Undo and Redo byte-exact)."""
    caught = ("try:\n    " + _window_capture(window) + "except Exception as exc:\n"
              "    assert type(exc).__name__ == 'WriteRefusal', exc\n")
    assert r26_check(tmp_path, caught, "") == "identical"


R30_PROBE_WRITE = "write_plane('heights', np.full((2, 2), 100), slice(0, 2), slice(0, 2))\n"


@pytest.mark.parametrize("end", R26_ENDS, ids=[e[0] for e in R26_ENDS])
@pytest.mark.parametrize("first", ["capture first", "write first"])
def test_r30_review_probe_stepped_window(tmp_path, first, end):
    """a stepped capture with a write over the
    same rows, in either order, then a finish or a raise. Refused: the
    window [0:2, 0:2] is as it was, no entry, the redo kept."""
    doc = guarded_map(tmp_path)
    entries, before = doc.history.entries(), guarded_state(doc)
    window = doc.heights[0:2, 0:2].copy()
    capture = _window_capture("slice(0, 2, 2)")
    code = (capture + R30_PROBE_WRITE if first == "capture first" else R30_PROBE_WRITE + capture) + end[1]
    result = run_text(doc, code)
    assert result.error.rstrip().splitlines()[-1] == R30_REFUSED, result.error
    assert np.array_equal(doc.heights[0:2, 0:2], window)
    assert_refused(doc, result, before, entries)


def test_r30_review_probe_caught_then_undo(tmp_path):
    """The probe's Undo path: the stepped capture caught, the write commits
    one entry, and Undo puts back exactly the window as it was."""
    doc = guarded_map(tmp_path)
    start = doc.heights.copy()
    code = ("try:\n    " + _window_capture("slice(0, 2, 2)") + "except Exception:\n    pass\n" + R30_PROBE_WRITE)
    result = run_text(doc, code)
    assert result.ok and result.changed, result.error
    after = doc.heights.copy()
    assert (after[0:2, 0:2] == 100).all()
    for _ in range(3):
        assert doc.undo() and np.array_equal(doc.heights, start)
        assert doc.redo() and np.array_equal(doc.heights, after)


@pytest.mark.parametrize("case, window, stored", R30_GOOD, ids=[c[0] for c in R30_GOOD])
def test_r30_a_good_window_is_stored_concrete(tmp_path, case, window, stored):
    """Outside a run (the editor's path): a good window in any spelling is
    stored as plain start/stop ints with no step."""
    doc = script_map(tmp_path)
    doc.history.begin_stroke("Probe")
    doc.history.capture("heights", eval(window, {"np": np}), slice(0, 2))
    doc.history.capture("layers", slice(0, 2), eval(window, {"np": np}))
    planes = doc.history.stroke.planes
    doc.history.cancel_stroke()
    rows, cols = planes["heights"].rows, planes["layers"].columns
    for found in (rows, cols):
        assert (found.start, found.stop, found.step) == (*stored, None)
        assert type(found.start) is int and type(found.stop) is int


@pytest.mark.parametrize("case, window, stored", R30_GOOD, ids=[c[0] for c in R30_GOOD])
def test_r30_a_good_window_in_a_run_commits(tmp_path, case, window, stored):
    """Inside a run a good window in another spelling is taken: with a write
    over it, the run commits one entry, and Undo and Redo are byte-exact."""
    doc = guarded_map(tmp_path)
    start = guarded_state(doc)[0][0]
    result = run_text(doc, _window_capture(window) + R30_PROBE_WRITE)
    assert result.ok and result.changed, result.error
    finished = content(doc)
    for _ in range(3):
        assert doc.undo() and content(doc) == start
        assert doc.redo() and content(doc) == finished


@pytest.mark.parametrize("case, window", R30_BAD, ids=[c[0] for c in R30_BAD])
def test_r30_outside_a_run_a_bad_window_is_a_value_error(tmp_path, case, window):
    """The editor's path: a bad window raises ValueError, and the stroke's
    windows are as they were."""
    doc = script_map(tmp_path)
    doc.history.begin_stroke("Probe")
    doc.history.capture("heights", slice(4, 6), slice(4, 6))
    held = dict(doc.history.stroke.planes)
    value = eval(window, {"np": np})
    with pytest.raises(ValueError, match=re.escape(WINDOW_REFUSAL)):
        doc.history.capture("heights", value, slice(0, 2))
    with pytest.raises(ValueError, match=re.escape(WINDOW_REFUSAL)):
        doc.history.capture("heights", slice(0, 2), value)
    assert doc.history.stroke.planes.keys() == held.keys()
    assert all(doc.history.stroke.planes[k] is v for k, v in held.items())
    doc.history.cancel_stroke()


# --- Ruling R31: whether a run changed anything is decided from bytes ---------
# A run that only took snapshots committed (dropping the redo stack) because
# something was captured, and the summary measured the history's growth, so a
# write at max_entries=0 said "no change".
# The private record's one outcome (_ScriptRun.outcome) compares its before
# state with the document; the commit and the summary both read it.
R31_SNAPSHOTS = [
    ("capture_objects", "doc.history.capture_objects()\n"),
    ("a heights capture", "doc.history.capture('heights', slice(0, 2), slice(0, 2))\n"),
    ("every owned plane and the objects",
     "for name in ('heights', 'layers', 'passability'):\n"
     "    doc.history.capture(name, slice(None), slice(None))\n"
     "doc.history.capture_objects()\n"),
    ("a write that changes nothing", "write_plane('layers', doc.layers[0:2, 0:2], slice(0, 2), slice(0, 2))\n"),
]


@pytest.mark.parametrize("case, code", R31_SNAPSHOTS, ids=[c[0] for c in R31_SNAPSHOTS])
def test_r31_a_snapshot_only_run_keeps_redo(tmp_path, case, code):
    """a run that captures but changes nothing
    is no change: ok, no entry, the document byte-identical and the primed
    redo entry kept (and it still redoes)."""
    doc = guarded_map(tmp_path)
    entries, before = doc.history.entries(), guarded_state(doc)
    result = run_text(doc, code)
    assert result.ok, result.error
    assert (result.changed, result.summary) == (False, "Script done: no change")
    assert guarded_state(doc) == before and doc.history.entries() == entries == (("Before",), ("Primed",))
    assert doc.redo() and doc.history.entries() == (("Before", "Primed"), ())


R31_EDITS = [
    ("a heights window", WINDOW),
    ("a layers window", LAYERS_WRITE),
    ("an object move", "doc.move_objects({11: (80.0, 80.0)})\n"),
    ("a sidecar edit", "from dataclasses import replace\n"
                       "doc.set_sidecar(replace(doc.sidecar, protect=()), label='Unprotect')\n"),
]


@pytest.mark.parametrize("case, code", R31_EDITS, ids=[c[0] for c in R31_EDITS])
def test_r31_a_change_at_max_entries_0_says_changed(tmp_path, case, code):
    """The non-blocking finding: with the history keeping no entries, a run
    that changes the map still reports the change and says no undo entry is
    kept (the edit stays, as any edit does with no history; Ruling R32)."""
    doc = guarded_map(tmp_path)
    doc.history.max_entries = 0
    before = content(doc)
    result = run_text(doc, code)
    assert result.ok, result.error
    assert (result.changed, result.summary) == (True, "Script done: the map changed; no undo entry is kept")
    assert content(doc)[1:] != before[1:] or content(doc)[0] != before[0]
    assert doc.history.entries() == (("Before",), ())


@pytest.mark.parametrize("case, code", R31_EDITS, ids=[c[0] for c in R31_EDITS])
def test_r31_a_change_commits_as_before(tmp_path, case, code):
    """With the default history, a change is one Script entry and says so."""
    doc = guarded_map(tmp_path)
    result = run_text(doc, code)
    assert (result.ok, result.changed, result.summary) == (True, True, "Script done: one undo entry"), result.error
    assert doc.history.entries() == (("Before", SCRIPT_LABEL), ())


R31_WRITTEN_BACK = [
    ("layers", "old = doc.layers[10:12, 0:2].copy()\n" + LAYERS_WRITE
     + "write_plane('layers', old, rows=slice(10, 12), cols=slice(0, 2))\n"),
    ("passability", "old = doc.passability[4:6, 4:6].copy()\n"
     "write_plane('passability', old + 1, rows=slice(4, 6), cols=slice(4, 6))\n"
     "write_plane('passability', old, rows=slice(4, 6), cols=slice(4, 6))\n"),
]


@pytest.mark.parametrize("case, code", R31_WRITTEN_BACK, ids=[c[0] for c in R31_WRITTEN_BACK])
def test_r31_an_edit_written_back_is_no_change_and_clears_redo(tmp_path, case, code):
    """The accepted behaviour for an edit reversed within the run (USER-GUIDE
    "One undo entry, or nothing": "A run that changes the map and then
    changes it back still clears the Redo list, as any edit does"; plan
    verification criteria's report fact): no entry, "no change", the content as before, and
    the Redo list cleared."""
    doc = guarded_map(tmp_path)
    before = content(doc)
    result = run_text(doc, code)
    assert (result.ok, result.changed, result.summary) == (True, False, "Script done: no change"), result.error
    assert content(doc) == before
    assert doc.history.entries() == (("Before",), ())


def test_r31_the_summary_reads_the_runs_verdict(tmp_path, monkeypatch):
    """One verdict: the result's changed flag is what script_run decided,
    not a count of the history (a run whose outcome is forced to "nothing"
    rolls back, and the summary agrees, though the history could not tell)."""
    import tededit.document as document_module
    monkeypatch.setattr(document_module._ScriptRun, "outcome", lambda self, document: "")
    doc = guarded_map(tmp_path)
    entries, before = doc.history.entries(), guarded_state(doc)
    result = run_text(doc, WINDOW)
    assert (result.ok, result.changed, result.summary) == (True, False, "Script done: no change")
    assert guarded_state(doc) == before and doc.history.entries() == entries


# --- Ruling R29: the document refuses public assignment and deletion in a run ---
# doc.light = ... and doc.height_scale = 2 survived failed runs and runs that
# reported no change: provenance and the restore covered a
# fixed attribute list. During a run MapDocument's own __setattr__ and
# __delattr__ refuse every public name (the document's code writes through the
# private path), and every public array it hands out is read-only.
import inspect

R29_REFUSED = f"WriteRefusal: {SCRIPT_REFUSAL}"


def _r29_names(doc):
    """Every public instance attribute and every property with a setter."""
    fields = sorted(name for name in vars(doc) if not name.startswith("_"))
    setters = sorted(name for name, value in inspect.getmembers(type(doc))
                     if isinstance(value, property) and value.fset is not None and not name.startswith("_"))
    return fields + setters


def _r29_arrays(doc):
    """Every public attribute or property that holds an ndarray."""
    found = []
    for name in dir(doc):
        if name.startswith("_"):
            continue
        try:
            value = getattr(doc, name)
        except Exception:   # noqa: BLE001 - a property this map cannot answer
            continue
        if isinstance(value, np.ndarray):
            found.append(name)
    return sorted(found)


def _r29_public(doc):
    """What guarded_state does not see: the light's bytes, the height scale
    and the public attribute names."""
    return doc.light.tobytes(), doc.height_scale, sorted(n for n in vars(doc) if not n.startswith("_"))


R29_WALK = """\
from tededit.document import SCRIPT_REFUSAL
leaked = []
for name in NAMES:
    old = getattr(doc, name, None)
    for attempt in ("assign None", "assign itself", "assign object()", "delete"):
        try:
            if attempt == "assign None":
                setattr(doc, name, None)
            elif attempt == "assign itself":
                setattr(doc, name, old)
            elif attempt == "assign object()":
                setattr(doc, name, object())
            else:
                delattr(doc, name)
        except Exception as exc:
            if type(exc).__name__ != "WriteRefusal" or str(exc) != SCRIPT_REFUSAL:
                leaked.append((name, attempt, repr(exc)))
        else:
            leaked.append((name, attempt, "not refused"))
        if getattr(doc, name, None) is not old:
            leaked.append((name, attempt, "changed"))
for name in ARRAYS:
    value = getattr(doc, name)
    if value is None:
        continue        # protected: the run's edits removed the regions
    if value.flags.writeable:
        leaked.append((name, "array", "writeable"))
    try:
        value.flat[0] = value.flat[0]
    except ValueError:
        pass
    else:
        leaked.append((name, "array", "written"))
assert not leaked, leaked
"""


def _r29_walk(doc):
    names, arrays = _r29_names(doc), _r29_arrays(doc)
    return f"NAMES = {names!r}\nARRAYS = {arrays!r}\n" + R29_WALK, names, arrays


@pytest.mark.parametrize("end", R26_ENDS, ids=[e[0] for e in R26_ENDS])
def test_r29_the_walk_every_public_attribute_is_refused(tmp_path, end):
    """Inside a run, after the run's edits: every public instance attribute
    and property with a setter, assigned (None, itself, a new object) and
    deleted, is refused with SCRIPT_REFUSAL and left as it was, and every
    public array is read-only. Finishing, the run is identical to the run
    without the walk; raising, it is refused byte-identical (the redo kept)."""
    (tmp_path / "probe").mkdir()
    walk, names, arrays = _r29_walk(guarded_map(tmp_path / "probe"))
    assert {"light", "height_scale", "history", "objects", "sidecar", "clamps", "callbacks"} <= set(names), names
    assert {"light", "heights", "layers", "passability", "protected"} <= set(arrays), arrays
    outcome = r26_check(tmp_path, walk, end[1], last="ValueError: boom" if end[1] else None)
    assert outcome == ("refused" if end[1] else "identical")


R29_REVIEW = [
    ("light replaced", "doc.light = np.full_like(doc.light, 255)\n"),
    ("height_scale set", "doc.height_scale = 2\n"),
    ("light deleted", "del doc.light\n"),
    ("height_scale deleted", "del doc.height_scale\n"),
    ("objects replaced", "doc.objects = ()\n"),
    ("a new public attribute", "doc.extra = 1\n"),
]


@pytest.mark.parametrize("end", R26_ENDS, ids=[e[0] for e in R26_ENDS])
@pytest.mark.parametrize("case, tamper", R29_REVIEW, ids=[c[0] for c in R29_REVIEW])
def test_r29_review_probe_public_state(tmp_path, case, tamper, end):
    """after the run's
    edits, ending with a finish or a raise: refused at the assignment, the
    document byte-identical (light bytes and height_scale too), no entry,
    the redo kept."""
    doc = guarded_map(tmp_path)
    entries, before, public = doc.history.entries(), guarded_state(doc), _r29_public(doc)
    scale = doc.height_scale
    result = run_text(doc, R26_EDITS + tamper + end[1])
    assert result.error.rstrip().splitlines()[-1] == R29_REFUSED, result.error
    assert _r29_public(doc) == public and doc.height_scale == scale and not hasattr(doc, "extra")
    assert_refused(doc, result, before, entries)


@pytest.mark.parametrize("case, tamper", R29_REVIEW, ids=[c[0] for c in R29_REVIEW])
def test_r29_a_caught_refusal_changes_nothing(tmp_path, case, tamper):
    """Caught, the refused assignment changed nothing: the run commits
    exactly as the run without it."""
    caught = ("try:\n    " + tamper + "except Exception as exc:\n"
              "    assert type(exc).__name__ == 'WriteRefusal', exc\n")
    assert r26_check(tmp_path, caught, "") == "identical"


@pytest.mark.parametrize("end", R26_ENDS, ids=[e[0] for e in R26_ENDS])
@pytest.mark.parametrize("write", ["doc.light[:] = 255\n", "doc.light.setflags(write=True)\n",
                                   "np.add(doc.light, 1, out=doc.light)\n"])
def test_r29_the_light_is_read_only(tmp_path, write, end):
    """The light handed out during a run cannot be written or made writable:
    ValueError at once, the light byte-identical, the run refused."""
    doc = guarded_map(tmp_path)
    entries, before, public = doc.history.entries(), guarded_state(doc), _r29_public(doc)
    result = run_text(doc, R26_EDITS + write + end[1])
    assert result.error.rstrip().splitlines()[-1].startswith("ValueError"), result.error
    assert _r29_public(doc) == public
    assert_refused(doc, result, before, entries)


def test_r29_the_light_stays_immutable_through_a_bake_and_its_undo(tmp_path):
    """compute_shadows and Undo/Redo of the bake install immutable light
    planes (they used to install writable copies, which a later run handed
    out writable)."""
    from test_sealed_trees import lit_object_map
    doc = lit_object_map(tmp_path)
    doc.set_field("env.sun_z", {"env": 0}, 20.)
    assert doc.compute_shadows()
    for step in ("bake", "undo", "redo"):
        if step == "undo":
            assert doc.undo()
        elif step == "redo":
            assert doc.redo()
        assert not doc.light.flags.writeable, step
        with pytest.raises(ValueError):
            doc.light.setflags(write=True)
    light = doc.light.tobytes()
    result = run_text(doc, "doc.light[:] = 255\n")
    assert result.error.rstrip().splitlines()[-1].startswith("ValueError"), result.error
    assert doc.light.tobytes() == light


def test_r29_outside_a_run_public_assignment_is_unchanged(tmp_path):
    """The editor's path: public attributes are assigned and deleted as
    before outside a run."""
    doc = script_map(tmp_path)
    doc.height_scale = 2
    doc.extra = 1
    del doc.extra
    assert doc.height_scale == 2 and not hasattr(doc, "extra")


# --- Ruling R32 (a): one verdict, and no script code inside it --------------
# The outcome ran outside the R28 recovery and compared with !=, while _close
# compared again with ==: a script-defined Sidecar subclass (through
# set_sidecar) could raise inside the outcome (edits kept, "nothing
# changed", redo lost) or make the two disagree ("one undo entry", no entry).
# The outcome is computed inside the recovery, _close takes it and never
# compares, and during a run set_sidecar takes only TED-Edit's own types, so
# no script code runs inside any comparison.
from tededit.document import SIDECAR_TYPES_REFUSAL

R32_TYPES_REFUSED = f"WriteRefusal: {SIDECAR_TYPES_REFUSAL}"
R32_SIDECAR = ("from dataclasses import replace\n"
               "from tededit.sidecar import Sidecar, ProtectRegion\n"
               "from tededit.object_layers import UserLayer\n"
               "s = doc.sidecar\n")
# (id, the classes it defines, the sidecar value passed to set_sidecar)
R32_NOT_EXACT = [
    ("a Sidecar subclass raising in __ne__ (probe p11)",
     "class E(Sidecar):\n    def __eq__(self, other):\n        return False\n"
     "    def __ne__(self, other):\n        raise RuntimeError('late')\n    __hash__ = Sidecar.__hash__\n",
     "E(**{f: getattr(s, f) for f in s.__dataclass_fields__ if f != 'protect'})"),
    ("a Sidecar subclass whose __eq__ flips (probe p12)",
     "class E(Sidecar):\n    armed = False\n    def __eq__(self, other):\n        return E.armed\n"
     "    def __ne__(self, other):\n        return True\n    __hash__ = Sidecar.__hash__\n",
     "E(**{f: getattr(s, f) for f in s.__dataclass_fields__ if f != 'protect'})"),
    ("a ProtectRegion subclass", "class R(ProtectRegion):\n    pass\n",
     "replace(s, protect=(R('X', ((0.0, 0.0), (40.0, 0.0), (40.0, 40.0))),))"),
    ("a str subclass as a region name", "class N(str):\n    def __eq__(self, other):\n        return True\n"
     "    __hash__ = str.__hash__\n",
     "replace(s, protect=(ProtectRegion(N('X'), ((0.0, 0.0), (40.0, 0.0), (40.0, 40.0))),))"),
    ("a float subclass in a polygon", "class F(float):\n    pass\n",
     "replace(s, protect=(ProtectRegion('X', ((F(0.0), 0.0), (40.0, 0.0), (40.0, 40.0))),))"),
    ("a tuple subclass for the regions", "class T(tuple):\n    pass\n",
     "replace(s, protect=T(s.protect))"),
    ("a list for a polygon", "",
     "replace(s, protect=(ProtectRegion('X', [(0.0, 0.0), (40.0, 0.0), (40.0, 40.0)]),))"),
    ("a UserLayer subclass", "class L(UserLayer):\n    pass\n",
     "replace(s, layers=(*s.layers, L('Mine')))"),
    ("an object as a field", "", "replace(s, extra=(('k', object()),))"),
]


def _r32_set_sidecar(classes, value):
    return R32_SIDECAR + classes + f"doc.set_sidecar({value}, label='Mine')\n"


@pytest.mark.parametrize("end", R26_ENDS, ids=[e[0] for e in R26_ENDS])
@pytest.mark.parametrize("case, classes, value", R32_NOT_EXACT, ids=[c[0] for c in R32_NOT_EXACT])
def test_r32_set_sidecar_takes_only_exact_types_in_a_run(tmp_path, case, classes, value, end):
    """Each value that is not built from TED-Edit's own types, after the
    run's edits, ending with a finish or a raise: refused at set_sidecar
    before anything is compared or stored; byte-identical, no entry, the
    redo kept, protection in force."""
    tamper = _r32_set_sidecar(classes, value)
    assert r26_check(tmp_path, tamper, end[1], must_refuse=True, last=R32_TYPES_REFUSED) == "refused"


@pytest.mark.parametrize("case, classes, value", R32_NOT_EXACT, ids=[c[0] for c in R32_NOT_EXACT])
def test_r32_a_caught_type_refusal_touches_nothing(tmp_path, case, classes, value):
    caught = ("try:\n" + "".join("    " + line + "\n" for line in _r32_set_sidecar(classes, value).splitlines())
              + "except Exception as exc:\n    assert type(exc).__name__ == 'WriteRefusal', exc\n")
    assert r26_check(tmp_path, caught, "") == "identical"


@pytest.mark.parametrize("probe", [0, 1], ids=["p11", "p12"])
def test_r32_the_reviewers_sidecar_probes(tmp_path, probe):
    """S/r5review/p11 and p12, alone on a primed map: refused, the map
    byte-identical, protection in force, the redo kept."""
    doc = guarded_map(tmp_path)
    entries, before = doc.history.entries(), guarded_state(doc)
    _, classes, value = R32_NOT_EXACT[probe]
    tail = "E.armed = True\n" if probe else ""
    result = run_text(doc, _r32_set_sidecar(classes, value) + tail)
    assert result.error.rstrip().splitlines()[-1] == R32_TYPES_REFUSED, result.error
    assert type(doc.sidecar).__name__ == "Sidecar"
    assert_refused(doc, result, before, entries)


def test_r32_exact_sidecars_still_pass(tmp_path):
    """The control: sidecars built from TED-Edit's own types (numpy floats
    in a polygon included) are taken as before."""
    doc = guarded_map(tmp_path)
    code = (R32_SIDECAR + "doc.set_sidecar(replace(s, protect=(ProtectRegion('X', ((np.float64(0.0), 0.0), "
            "(40.0, 0.0), (40.0, 40.0))),), layers=(*s.layers, UserLayer('Mine'))), label='Mine')\n")
    result = run_text(doc, code)
    assert (result.ok, result.changed) == (True, True), result.error
    assert doc.sidecar.protect[0].name == "X" and doc.sidecar.layers[-1].name == "Mine"


def test_r32_an_outcome_that_raises_is_recovered(tmp_path, monkeypatch):
    """The outcome is computed inside the R28 recovery: if it raises, the
    run is rolled back from its record (byte-identical, no entry, the redo
    kept) and the summary says nothing changed, which is true."""
    import tededit.document as document_module

    def raising(self, document):
        raise RuntimeError("outcome failed")
    monkeypatch.setattr(document_module._ScriptRun, "outcome", raising)
    doc = guarded_map(tmp_path)
    entries, before = doc.history.entries(), guarded_state(doc)
    result = run_text(doc, R26_EDITS)
    assert result.error.rstrip().splitlines()[-1] == "RuntimeError: outcome failed", result.error
    assert result.summary == "Script failed: RuntimeError: outcome failed; nothing changed"
    assert_refused(doc, result, before, entries)


@pytest.mark.parametrize("verdict", ["changed", "reverted", ""])
def test_r32_the_commit_follows_the_one_verdict(tmp_path, monkeypatch, verdict):
    """_close takes the verdict and never compares again: a verdict forced
    on a snapshot-only run (equal before and after) decides alone. CHANGED
    pushes the entry and says so; REVERTED pushes none and clears the redo;
    nothing rolls back, keeping it."""
    import tededit.document as document_module
    monkeypatch.setattr(document_module._ScriptRun, "outcome", lambda self, document: verdict)
    doc = guarded_map(tmp_path)
    result = run_text(doc, "doc.history.capture_objects()\ndoc.history.capture('heights', slice(0, 2), slice(0, 2))\n")
    assert result.ok and result.changed == (verdict == "changed"), result.error
    expected = {"changed": (("Before", SCRIPT_LABEL), ()), "reverted": (("Before",), ()),
                "": (("Before",), ("Primed",))}[verdict]
    assert doc.history.entries() == expected
    assert result.summary == ("Script done: one undo entry" if verdict == "changed" else "Script done: no change")


# --- Ruling R32 (b): the document's public state is part of the owned record --
# In-place changes to doc.errors, doc.recovery_hooks, doc.colour_overrides or
# doc.selection, and any rebinding or deletion through vars(doc), survived a
# run that said "nothing changed" (doc.errors['objects'] = 'x' disabled object
# editing afterwards; a script's recovery hook ran later, outside any run).
# The run records every public attribute by identity and each public list,
# dict and set by item identity; the document's own writes update that record
# (MapDocument._write), the end check refuses any other difference, and the
# failure path puts the record back first.
R32_CONTAINER_OPS = {
    list: ["{t}.append(object())\n", "{t}.insert(0, object())\n"],
    dict: ["{t}[object()] = 1\n", "{t}.setdefault('r32', 1)\n"],
    set: ["{t}.add(object())\n"],
}
R32_NONEMPTY_OPS = {list: ["{t}.pop()\n", "{t}.clear()\n"], dict: ["{t}.popitem()\n", "{t}.clear()\n"],
                    set: ["{t}.pop()\n", "{t}.clear()\n"]}
# guarded_map's public containers: (name, type, holds items before the run).
# test_r32_the_tables_cover_the_document checks this against a live map.
R32_CONTAINER_NAMES = [("callbacks", list, False), ("colour_overrides", dict, False), ("errors", dict, False),
                       ("pending_field_ops", list, False), ("pending_object_ops", list, False),
                       ("pending_operations", list, True), ("recovery_hooks", list, False),
                       ("selection", set, False), ("user_defined_zone_ids", set, False)]
R32_CONTAINERS = [(f"{name}: {op.strip().format(t='x')}", op.format(t=f"doc.{name}"))
                  for name, kind, full in R32_CONTAINER_NAMES
                  for op in R32_CONTAINER_OPS[kind] + (R32_NONEMPTY_OPS[kind] if full else [])]
# Pin all public attributes, including parity-wave reference/limit state and kernel zone IDs.
# The rebinding and container tables below test tampering with each one.
R32_PUBLIC = ["automatic_layers", "callbacks", "change", "clamps", "colour_overrides", "decals", "errors",
              "footprint_revision", "gesture_counter", "height", "height_reference_range", "height_scale", "heights", "history", "kind",
              "known_codes", "layer_names", "layer_z_adjust", "layers", "light", "objects", "obstacle_footprint",
              "occupancy", "original_bytes", "original_limits", "passability", "path", "pending_field_ops", "pending_object_ops",
              "pending_operations", "recovered_lighting_stale", "recovery_hooks", "revision", "script_running",
              "selection", "shield_occupation", "sidecar", "sidecar_messages", "source_changed", "space_extent",
              "texture_catalog", "tracks", "tree", "user_defined_zone_ids", "width", "zones"]
R32_REBINDINGS = ([(f"vars rebind {name}", f"vars(doc)[{name!r}] = object()\n") for name in R32_PUBLIC]
                  + [(f"vars delete {name}", f"del vars(doc)[{name!r}]\n") for name in R32_PUBLIC]
                  + [("vars add a public name", "vars(doc)['r32_extra'] = 1\n")])


def test_r32_the_tables_cover_the_document(tmp_path):
    """Every public attribute of a live guarded_map is in R32_PUBLIC, and
    every public list, dict and set in R32_CONTAINER_NAMES (with whether it
    holds items), so a new one is walked by default."""
    doc = guarded_map(tmp_path)
    public = {name: value for name, value in vars(doc).items() if not name.startswith("_")}
    assert sorted(public) == R32_PUBLIC
    assert sorted((name, type(value), bool(value)) for name, value in public.items()
                  if type(value) in R32_CONTAINER_OPS) == sorted(R32_CONTAINER_NAMES, key=lambda c: c[0])
    assert {"light", "height_scale", "errors", "recovery_hooks", "selection"} <= set(public)


@pytest.mark.parametrize("end", R26_ENDS, ids=[e[0] for e in R26_ENDS])
@pytest.mark.parametrize("case, tamper", R32_CONTAINERS + R32_REBINDINGS,
                         ids=[c[0] for c in R32_CONTAINERS + R32_REBINDINGS])
def test_r32_public_state_tampering_is_refused(tmp_path, case, tamper, end):
    """Each in-place change of a public container and each rebinding or
    deletion through vars(doc), after the run's edits, ending with a finish
    or a raise: refused, byte-identical (and every public attribute back:
    the same object, the same items), no entry, the redo kept, protection
    in force."""
    doc = guarded_map(tmp_path)
    entries, before = doc.history.entries(), guarded_state(doc)
    public = _r32_public_state(doc)
    result = run_text(doc, R26_EDITS + tamper + end[1])
    assert not result.ok, result.summary
    if not end[1]:
        assert "ScriptDirectWrite" in result.error.rstrip().splitlines()[-1], result.error
    assert _r32_public_state(doc) == public
    assert_refused(doc, result, before, entries)


def _r32_public_state(doc):
    """Every public attribute not rebuilt by the run's own restore (the
    owned attributes, planes and lists are compared by guarded_state):
    its object, and a container's items, by identity."""
    from tededit.document import OWNED, OWNED_LISTS
    skip = set(OWNED) | set(OWNED_LISTS) | {"callbacks", "history", "change", "revision", "layer_names"}
    state = {}
    for name, value in vars(doc).items():
        if name.startswith("_") or name in skip:
            continue
        items = None
        if type(value) is dict:
            items = tuple((id(k), id(v)) for k, v in value.items())
        elif type(value) in (list, set):
            items = tuple(map(id, value))
        state[name] = (id(value), items)
    return state


@pytest.mark.parametrize("case, code", [
    ("errors poisoned, raise", "doc.errors['objects'] = 'x'\nraise ValueError('boom')\n"),
    ("errors poisoned, finish", "doc.errors['objects'] = 'x'\n"),
    ("colour override, raise", "doc.colour_overrides['x'] = (1.0, 0.0, 0.0)\nraise ValueError('boom')\n"),
    ("selection, raise", "doc.selection.add(999)\nraise ValueError('boom')\n"),
    ("height_scale through vars, raise", "vars(doc)['height_scale'] = 2.0\nraise ValueError('x')\n"),
], ids=["errors raise", "errors finish", "colour override", "selection", "height_scale vars"])
def test_r32_the_reviewers_in_place_probes(tmp_path, case, code):
    """S/r5review/p6 and p15: nothing survives, and object editing still
    works afterwards."""
    doc = guarded_map(tmp_path)
    errors, overrides, selection, scale = dict(doc.errors), dict(doc.colour_overrides), set(doc.selection), \
        doc.height_scale
    result = run_text(doc, code)
    assert not result.ok and result.summary.endswith("nothing changed"), result.summary
    assert (doc.errors, doc.colour_overrides, doc.selection, doc.height_scale) == (errors, overrides, selection,
                                                                                    scale)
    assert doc.objects_editable and doc.move_objects({11: (80.0, 80.0)})


R32_HOOK = """\
import builtins
def hook(d):
    builtins.R32_HOOK_RAN = True
doc.recovery_hooks.append(hook)
"""


@pytest.mark.parametrize("end", R26_ENDS, ids=[e[0] for e in R26_ENDS])
def test_r32_a_scripts_recovery_hook_never_runs(tmp_path, end):
    """S/r5review/p13: a recovery hook the script registered is refused and
    removed, and a later failed dispatch in the editor never calls it."""
    import builtins
    doc = guarded_map(tmp_path)
    hooks = list(doc.recovery_hooks)
    result = run_text(doc, R32_HOOK + end[1])
    assert not result.ok and result.summary.endswith("nothing changed"), result.summary
    assert doc.recovery_hooks == hooks

    def failing(document):
        raise RuntimeError("consumer failed")
    doc.callbacks.append(failing)
    try:
        with pytest.raises(RuntimeError, match="consumer failed"):
            doc._apply_plane("heights", slice(0, 2), slice(0, 2), np.full((2, 2), 9, np.int16), label="Raise")
    finally:
        doc.callbacks.remove(failing)
    assert not hasattr(builtins, "R32_HOOK_RAN")


def test_r32_owned_writes_update_the_record(tmp_path):
    """The document's own rebinding during a run (clamps, the pending
    lists, the objects and the sidecar) is its own: the run commits."""
    doc = guarded_map(tmp_path)
    result = run_text(doc, R26_EDITS + "doc.apply_shape(slice(2, 4), slice(2, 4), np.full((2, 2), 30, np.int16), "
                                  "label='Ramp', clamps=2)\n")
    assert (result.ok, result.changed) == (True, True), result.error


def test_r32_a_failure_after_a_change_at_max_entries_0_says_so(tmp_path):
    """Ruling R32 (c): a held-notification callback that raises after a
    change committed with the history keeping no entries: the summary says
    the map changed and no undo entry is kept, never "one undo entry"."""
    doc = script_map(tmp_path)
    doc.history.max_entries = 0
    fired = []

    def explode(document):
        if not fired:
            fired.append(True)
            raise RuntimeError("callback")

    doc.callbacks.append(explode)
    result = run_text(doc, "write_plane('layers', np.zeros((2, 2)), rows=slice(0, 2), cols=slice(0, 2))")
    doc.callbacks.remove(explode)
    assert not result.ok and result.changed
    assert result.summary == "Script failed: RuntimeError: callback; the map changed; no undo entry is kept"


R32_FAKE_INT = ("class I(np.int64):\n    __module__ = 'numpy'\n    def __eq__(self, other):\n"
                "        raise RuntimeError('script code ran')\n    __hash__ = np.int64.__hash__\n"
                "    def __int__(self):\n        raise RuntimeError('script code ran')\n")


@pytest.mark.parametrize("window", ["slice(0, 2, I(1))", "slice(I(0), 2)"])
def test_r32_a_numpy_int_subclass_is_refused_unread(tmp_path, window):
    """Ruling R32 (d): a window bound whose class subclasses a numpy integer
    (claiming numpy's module) is refused with WINDOW_REFUSAL before any of
    its methods run."""
    doc = guarded_map(tmp_path)
    entries, before = doc.history.entries(), guarded_state(doc)
    result = run_text(doc, R32_FAKE_INT + _window_capture(window))
    assert result.error.rstrip().splitlines()[-1] == R30_REFUSED, result.error
    assert_refused(doc, result, before, entries)


# --- Ruling R32 follow-up 1: the public state is checked wherever provenance is --
# The public-state check ran only at the end of the run, while live gates read
# doc.errors (objects_editable reads 'objects', bounds_frame 'frame'): a script
# could pop the error, edit past the gate and put the error back, and the run
# committed (S/r5review/q1_toggle.py). The check is part of the one provenance
# check, so every owned operation refuses on entry (move_objects at
# _apply_objects, set_playable_bounds at _commit_settings), before anything
# is staged.
R32_GATES = [("objects", "doc.move_objects({11: (80.0, 80.0)})\n"),
             ("frame", "doc.set_playable_bounds(((40.0, 40.0), (300.0, 300.0)))\n")]   # clear of Region 1
R32_ERRORS_CHANGED = ("ScriptDirectWrite: The script changed doc.errors directly; "
                      "change it through the document's methods")


@pytest.mark.parametrize("end", R26_ENDS, ids=[e[0] for e in R26_ENDS])
@pytest.mark.parametrize("key, op", R32_GATES, ids=[g[0] for g in R32_GATES])
def test_r32_a_gate_error_toggled_round_an_operation_is_refused(tmp_path, key, op, end):
    """q1_toggle: on a map that loaded with an error, the script pops it,
    calls the gated operation and puts it back: refused at the operation,
    byte-identical, no entry, the redo kept, the error still there."""
    doc = guarded_map(tmp_path)
    doc.errors[key] = "unreadable (simulated load error)"
    errors = dict(doc.errors)
    entries, before = doc.history.entries(), guarded_state(doc)
    code = f"e = doc.errors.pop({key!r})\n" + op + f"doc.errors[{key!r}] = e\n" + end[1]
    result = run_text(doc, code)
    assert result.error.rstrip().splitlines()[-1] == R32_ERRORS_CHANGED, result.error
    assert first_frame(result.error) == ("<console>", 2), result.error
    assert doc.errors == errors
    del doc.errors[key]                 # so the redo and the protection check can run
    assert_refused(doc, result, before, entries)


R32_TOGGLES = {list: ("doc.{n}.append(o)\n", "doc.{n}.remove(o)\n"),
               dict: ("doc.{n}[o] = 1\n", "del doc.{n}[o]\n"),
               set: ("doc.{n}.add(o)\n", "doc.{n}.discard(o)\n")}


@pytest.mark.parametrize("end", R26_ENDS, ids=[e[0] for e in R26_ENDS])
@pytest.mark.parametrize("name, kind", [(c[0], c[1]) for c in R32_CONTAINER_NAMES],
                         ids=[c[0] for c in R32_CONTAINER_NAMES])
def test_r32_a_container_changed_round_an_operation_is_refused(tmp_path, name, kind, end):
    """Every public container: changed, an owned operation called, put
    back, then a finish or a raise: refused at the operation (line 3),
    byte-identical, no entry, the redo kept."""
    doc = guarded_map(tmp_path)
    entries, before = doc.history.entries(), guarded_state(doc)
    change, undo = R32_TOGGLES[kind]
    code = ("o = object()\n" + change.format(n=name) + "doc.move_objects({11: (80.0, 80.0)})\n"
            + undo.format(n=name) + end[1])
    result = run_text(doc, code)
    assert result.error.rstrip().splitlines()[-1].startswith("ScriptDirectWrite"), result.error
    assert first_frame(result.error) == ("<console>", 3), result.error
    assert_refused(doc, result, before, entries)


# --- Ruling R32 follow-up 2: a script's sidecar is immutable ---------------------
# _exact_value admitted exact dicts: a script kept a dict, put it in a
# ProtectRegion through set_sidecar and cleared it afterwards, so the committed
# polygon changed after validation (dropped as unreadable on reopen) and
# hash(doc.sidecar) raised (S/r5review/q4, q5). Only immutable exact values
# are taken: scalars, tuples and frozensets of them, and the sidecar's own
# frozen dataclasses, the shapes sidecar.read produces.
R32_DICT_POLYGON = ("from dataclasses import replace\nfrom tededit.sidecar import ProtectRegion\n"
                    "d = {(240.0, 240.0): 0, (320.0, 240.0): 0, (320.0, 320.0): 0, (240.0, 320.0): 0}\n"
                    "doc.set_sidecar(replace(doc.sidecar, protect=(ProtectRegion('Region 1', d),)), label='p')\n"
                    "d.clear()\n")


@pytest.mark.parametrize("end", R26_ENDS, ids=[e[0] for e in R26_ENDS])
def test_r32_a_dict_in_a_sidecar_is_refused(tmp_path, end):
    """q4/q5: refused at set_sidecar, the sidecar as it was (hashable), no
    entry, the redo kept, protection in force."""
    doc = guarded_map(tmp_path)
    entries, before = doc.history.entries(), guarded_state(doc)
    result = run_text(doc, R32_DICT_POLYGON + end[1])
    assert result.error.rstrip().splitlines()[-1] == R32_TYPES_REFUSED, result.error
    hash(doc.sidecar)
    assert_refused(doc, result, before, entries)


@pytest.mark.parametrize("value", ["{'a': 1}", "[1, 2]", "bytearray(b'x')", "{1, 2}"])
def test_r32_exact_value_takes_only_immutable_values(value):
    from tededit.document import _exact_value
    assert not _exact_value(eval(value))
    assert not _exact_value((1, eval(value)))
    assert _exact_value((1, frozenset((2, 3)), "x", 1.5, None, b"y", np.float64(2.0)))


def test_r32_a_loaded_sidecar_passed_back_is_taken(tmp_path):
    """The round trip: a sidecar written and read back (regions, two paths
    with an apply record and a recipe, user layers, an automatic layer, a
    reference image, unknown keys) is built from exact immutable values, and
    a run that passes it to set_sidecar is taken."""
    from tededit import paths as path_records, sidecar as sidecars
    from tededit.document import _exact_value
    from tededit.object_layers import AutoLayer, UserLayer
    from tededit.sidecar import ProtectRegion
    from tededit.reference_image import Placement
    from test_sidecar_paths import a_record, stored
    value = sidecars.Sidecar(
        (ProtectRegion("Region 1", ((100.0, 100.0), (300.0, 100.0), (300.0, 300.0))),),
        extra=(("future", "1"),),
        paths=(stored("Road A", a_record()), stored("Road B", recipe=path_records.PRESETS["River"])),
        layers=(UserLayer("Mine", (11,), hidden=True),), auto_layers=(AutoLayer("Props", locked=True),),
        reference=Placement("ref.png", 64, 64, 10.0, 20.0, 1.5, 30.0, 0.5, False))
    path = tmp_path / "loaded.tededit.json"
    sidecars.write(path, value)
    loaded, messages = sidecars.read(path)
    assert _exact_value(loaded), loaded
    doc = guarded_map(tmp_path)
    result = run_text(doc, f"from tededit import sidecar\nvalue, _ = sidecar.read({str(path)!r})\n"
                           "doc.set_sidecar(value, label='Loaded')\n")
    assert result.ok and result.changed, result.error
    assert doc.sidecar == loaded
    hash(doc.sidecar)


# --- every array the document hands out is one list ----------
# The light plane had an identity check only: `samples = doc.light;
# samples.shape = (-1,)` reported no change and left doc.light flattened, and
# building the terrain mesh then failed. HANDED_OUT is the
# one list of every ndarray the document hands out; the provenance check and
# the failed run's restore walk it, metadata, flag, buffer and content.
R6_ARRAYS = ["heights", "layers", "light", "passability", "protected"]
R6_TAMPERS = [
    ("shape", "a.shape = (-1,)\n"),
    ("dtype", "a.dtype = np.int8\n"),
    ("strides", "a.strides = (0,) + a.strides[1:]\n"),
    ("setflags write", "try:\n    a.setflags(write=True)\n    a[0, 0] = a[0, 0] + 1\nexcept ValueError:\n    pass\n"),
    ("base swap", "try:\n    a.__setstate__((1, a.shape, a.dtype, False, bytes(a.nbytes)))\n"
                  "except (ValueError, TypeError):\n    pass\n"),
    ("resize", "try:\n    a.resize(a.size, refcheck=False)\nexcept ValueError:\n    pass\n"),
]


def handed_out_arrays(doc):
    """Every public attribute and property of ``doc`` that is an ndarray."""
    names = {name for name, value in vars(doc).items() if name[:1] != "_" and isinstance(value, np.ndarray)}
    for name in dir(type(doc)):
        if name[:1] != "_" and isinstance(getattr(type(doc), name, None), property):
            try:
                value = getattr(doc, name)
            except Exception:
                continue
            if isinstance(value, np.ndarray):
                names.add(name)
    return sorted(names)


def array_state(doc):
    """Each handed-out array's content and metadata."""
    state = {}
    for name in R6_ARRAYS:
        a = getattr(doc, name)
        state[name] = None if a is None else (a.tobytes(), a.dtype.str, a.shape, a.strides,
                                               bool(a.flags.writeable), bool(a.flags.c_contiguous))
    return state


def test_r6_one_list_holds_every_handed_out_array(tmp_path):
    """The walk of a live guarded_map finds light and the protect mask, and
    the document's one list (HANDED_OUT) is exactly what the walk finds."""
    from tededit.document import HANDED_OUT
    found = handed_out_arrays(guarded_map(tmp_path))
    assert found and "light" in found and "protected" in found
    assert found == R6_ARRAYS == sorted(HANDED_OUT)


def r6_check(tmp_path, code):
    doc = guarded_map(tmp_path)
    entries, before, arrays = doc.history.entries(), guarded_state(doc), array_state(doc)
    result = run_text(doc, code)
    if result.ok:
        assert not result.changed, result.summary
    else:
        assert result.summary.endswith("; nothing changed"), result.summary
    assert array_state(doc) == arrays
    assert guarded_state(doc) == before
    from tededit.terrain import build_mesh
    build_mesh(doc.to_model())
    if not result.ok:
        assert_refused(doc, result, before, entries)
    else:
        assert doc.redo() and doc.history.entries() == ((*entries[0], *entries[1]), ())
    return result


@pytest.mark.parametrize("end", R26_ENDS, ids=[e[0] for e in R26_ENDS])
@pytest.mark.parametrize("case, tamper", R6_TAMPERS, ids=[t[0] for t in R6_TAMPERS])
@pytest.mark.parametrize("name", R6_ARRAYS)
def test_r6_handed_out_array_metadata_tampering(tmp_path, name, case, tamper, end):
    """Each metadata tampering on each handed-out array, then a finish or a
    raise: refused or restored, the document byte-identical with its
    arrays' metadata, the redo kept, the terrain mesh still built."""
    r6_check(tmp_path, f"import numpy as np\na = doc.{name}\n" + tamper + end[1])


@pytest.mark.parametrize("end", R26_ENDS, ids=[e[0] for e in R26_ENDS])
def test_r6_review_light_shape_probe(tmp_path, end):
    """refused (never "no change" with doc.light flattened)."""
    result = r6_check(tmp_path, "samples = doc.light\nsamples.shape = (-1,)\nprint(samples.mean())\n" + end[1])
    assert not result.ok
    if not end[1]:
        assert result.error.rstrip().splitlines()[-1].startswith("ScriptDirectWrite"), result.error


# --- the outcome compares final content for every kind --------
# R31's outcome classified from the operation logs: an object move or a field
# edit followed by its exact inverse made a Script entry and said "changed",
# and a sidecar changed and put back kept the redo stack, because only the
# plane log counted as written back. the rule, for
# planes, objects, fields and the sidecar alike: nothing touched rolls back
# with the redo kept; touched with the final content as before is no entry,
# "no change", the redo cleared; a difference commits.
R6_POSITION = "p = doc.object(11).position\n"
R6_KINDS = {
    "planes": {
        "untouched": "write_plane('layers', doc.layers[0:2, 0:2], slice(0, 2), slice(0, 2))\n",
        "reverted": ("old = doc.passability[4:6, 4:6].copy()\n"
                     "write_plane('passability', old + 1, rows=slice(4, 6), cols=slice(4, 6))\n"
                     "write_plane('passability', old, rows=slice(4, 6), cols=slice(4, 6))\n"),
        "changed": ("old = doc.passability[4:6, 4:6].copy()\n"
                    "write_plane('passability', old + 1, rows=slice(4, 6), cols=slice(4, 6))\n"),
    },
    "objects": {    # keep_z: a land move otherwise sets z to the ground, a real change
        "untouched": R6_POSITION + "doc.move_objects({11: (float(p[0]), float(p[1]))}, keep_z=True)\n",
        "reverted": (R6_POSITION + "doc.move_objects({11: (80.0, 80.0)}, keep_z=True)\n"
                     "doc.move_objects({11: (float(p[0]), float(p[1]))}, keep_z=True)\n"),
        "changed": "doc.move_objects({11: (80.0, 80.0)})\n",
    },
    "fields": {
        "untouched": "doc.set_playable_bounds(((20.0, 20.0), (300.0, 300.0)))\n",
        "reverted": ("doc.set_playable_bounds(((40.0, 40.0), (300.0, 300.0)))\n"
                     "doc.set_playable_bounds(((20.0, 20.0), (300.0, 300.0)))\n"),
        "changed": "doc.set_playable_bounds(((40.0, 40.0), (300.0, 300.0)))\n",
    },
    "sidecar": {
        "untouched": "doc.set_sidecar(doc.sidecar, label='Same')\n",
        "reverted": ("from dataclasses import replace\ns = doc.sidecar\n"
                     "doc.set_sidecar(replace(s, protect=()), label='Unprotect')\n"
                     "doc.set_sidecar(s, label='Protect')\n"),
        "changed": ("from dataclasses import replace\n"
                    "doc.set_sidecar(replace(doc.sidecar, protect=()), label='Unprotect')\n"),
    },
}
R6_OUTCOMES = [(kind, outcome, code) for kind, table in R6_KINDS.items() for outcome, code in table.items()]
R6_MIXED = [
    ("sidecar reverted, objects changed", R6_KINDS["sidecar"]["reverted"] + R6_KINDS["objects"]["changed"]),
    ("objects reverted, planes changed", R6_KINDS["objects"]["reverted"] + R6_KINDS["planes"]["changed"]),
    ("fields reverted, sidecar changed", R6_KINDS["fields"]["reverted"] + R6_KINDS["sidecar"]["changed"]),
    ("planes reverted, fields changed", R6_KINDS["planes"]["reverted"] + R6_KINDS["fields"]["changed"]),
]


def r6_logs(doc):
    return tuple(doc.pending_operations), tuple(doc.pending_object_ops), tuple(doc.pending_field_ops)


@pytest.mark.parametrize("kind, outcome, code", R6_OUTCOMES, ids=[f"{k}-{o}" for k, o, _ in R6_OUTCOMES])
def test_r6_outcome_by_final_content(tmp_path, kind, outcome, code):
    """Each kind in each of the three outcomes, at the finish."""
    doc = guarded_map(tmp_path)
    entries, before, logs = doc.history.entries(), guarded_state(doc), r6_logs(doc)
    start = content(doc)
    result = run_text(doc, code)
    assert result.ok, result.error
    if outcome == "changed":
        assert (result.changed, result.summary) == (True, "Script done: one undo entry")
        assert doc.history.entries() == (("Before", SCRIPT_LABEL), ())
        assert content(doc) != start
        return
    assert (result.changed, result.summary) == (False, "Script done: no change")
    if outcome == "untouched":
        assert guarded_state(doc) == before and doc.history.entries() == entries
        assert doc.redo() and doc.history.entries() == (("Before", "Primed"), ())
    else:
        # Touched and put back: no entry, the content and the logs as the
        # run found them, the redo stack cleared as any edit clears it.
        assert content(doc) == start and r6_logs(doc) == logs
        assert doc.history.entries() == (("Before",), ())
        assert not doc.redo()


@pytest.mark.parametrize("kind, outcome, code", R6_OUTCOMES, ids=[f"{k}-{o}" for k, o, _ in R6_OUTCOMES])
def test_r6_outcome_raise_rolls_back(tmp_path, kind, outcome, code):
    """The same runs ending in a raise: nothing changed, the redo kept."""
    doc = guarded_map(tmp_path)
    entries, before = doc.history.entries(), guarded_state(doc)
    result = run_text(doc, code + "raise ValueError('boom')\n")
    assert not result.ok and not result.changed
    assert result.summary.endswith("; nothing changed"), result.summary
    assert guarded_state(doc) == before and doc.history.entries() == entries
    assert doc.redo() and doc.history.entries() == (("Before", "Primed"), ())


@pytest.mark.parametrize("case, code", R6_MIXED, ids=[c[0] for c in R6_MIXED])
def test_r6_one_kind_reverted_another_changed_commits(tmp_path, case, code):
    doc = guarded_map(tmp_path)
    result = run_text(doc, code)
    assert (result.ok, result.changed, result.summary) == (True, True, "Script done: one undo entry"), result.error
    assert doc.history.entries() == (("Before", SCRIPT_LABEL), ())
