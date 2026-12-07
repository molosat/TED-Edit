"""Phase 8 M12 verification criteria: batch (X12, P8-K6, P8-K9; Decision 6): a snippet run
over a list of maps, each opened as its own document on the worker, saved to
an output folder (or over the original with Overwrite), one result per map
keyed by its index. Qt-free logic; the pipeline runs inline except for the
cancel-latency test and the worker-process tests (ruling Q5), which use
``start``: the real pipeline in a worker process, read by a thread here."""
import os

os.environ["QT_QPA_PLATFORM"] = "offscreen"

import json
import threading
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

from tededit import document, kernel
from tededit.batch import (EXISTS, MISSING, NAME_CLASH, NO_CODE, NO_FOLDER, NO_MAPS, NO_OUTPUT, NOT_TED,
                           OPEN_IN_WINDOW, READ_FROM_DISK, SAME_AS_SOURCE, STATUSES, BatchInputs, BatchJob, ProviderParts,
                           inputs_refusal, plan_targets, provider_copy, provider_parts, run_map)
from tededit.document import MapDocument, SaveRefused
from tededit.object_layers import AutoLayer, UserLayer
from tededit.templates import TemplateProvider
from editing_helpers import make_map, object_map  # noqa: F401 - fixture
from generator_helpers import doc_state
from script_helpers import batch_maps, sha

RAISE = 'write_plane("heights", doc.heights + 1)\n'


def inputs(maps, code=RAISE, **kw):
    return BatchInputs(maps=tuple(maps), code=code, **kw)


def outputs(tmp_path):
    out = tmp_path / "out"
    out.mkdir(exist_ok=True)
    return out


def listing(folder):
    return sorted(os.listdir(folder))


def run_inline(job_inputs, **kw):
    job = BatchJob(job_inputs, **kw)
    job.run_inline()
    assert job.finished
    rows = job.rows()
    assert [r.index for r in rows] == list(range(len(job_inputs.maps)))
    assert all(r.status in STATUSES for r in rows)
    return rows


def heights_of(path):
    return MapDocument(path).heights.astype(np.int32)


def test_constants():
    assert STATUSES == ("written", "overwritten", "unchanged", "refused", "failed", "stopped", "cancelled",
                        "not run")
    assert NOT_TED == "{name} is not a .ted map"
    assert MISSING == "{name} no longer exists"
    assert OPEN_IN_WINDOW == ("This map is open in the editor window; save or close it there, "
                              "or untick Overwrite originals")
    assert SAME_AS_SOURCE == ("The output would replace the original; tick Overwrite originals "
                              "or choose another folder")
    assert EXISTS == "{name} already exists in the output folder; choose an empty folder or move it"
    assert NAME_CLASH == "Another map in this batch is written as {name}"
    assert (NO_MAPS, NO_OUTPUT, NO_CODE) == ("Add maps first", "Choose an output folder, or tick Overwrite originals",
                                             "The snippet is empty")
    assert NO_FOLDER == "The output folder no longer exists; choose another"


def test_plan_targets_table(tmp_path):
    """Review Focus 3, planning half: every path rule, one row per map by
    index, each refusal on its own row and every other map planned."""
    maps = batch_maps(tmp_path, 3)
    m0, m1, m2 = maps
    src = m0.parent
    out = outputs(tmp_path)
    (out / "m2.ted").write_bytes(b"already here")
    other = batch_maps(tmp_path / "other", 1, names=["m0"])[0]
    shouting = batch_maps(tmp_path / "shouting", 1, names=["M1"])[0]
    notes = src / "notes.txt"
    notes.write_text("not a map", encoding="utf-8", newline="\n")
    gone = src / "gone.ted"
    folder_ted = src / "folder.ted"
    folder_ted.mkdir()
    a_file = tmp_path / "a_file"
    a_file.write_bytes(b"x")
    upper = Path(str(src).upper())
    orphan_out = tmp_path / "orphan_out"
    orphan_out.mkdir()
    orphan = orphan_out / "m1.tededit.json"
    orphan.write_text("{}", encoding="utf-8", newline="\n")
    cases = [
        ("clean", inputs(maps[:2], output=out), [(0, out / "m0.ted", ""), (1, out / "m1.ted", "")]),
        ("output is the source folder by case", inputs(maps[:2], output=upper),
         [(0, None, SAME_AS_SOURCE), (1, None, SAME_AS_SOURCE)]),
        ("output is the source folder through ..", inputs(maps[:1], output=src / ".." / src.name),
         [(0, None, SAME_AS_SOURCE)]),
        ("output is the source folder with a trailing slash", inputs(maps[:1], output=Path(str(src) + os.sep)),
         [(0, None, SAME_AS_SOURCE)]),
        ("the same file twice", inputs((m0, m0), output=out),
         [(0, out / "m0.ted", ""), (1, None, NAME_CLASH.format(name="m0.ted"))]),
        ("the same file twice with Overwrite", inputs((m0, Path(str(m0).upper())), overwrite=True),
         [(0, m0, ""), (1, None, NAME_CLASH.format(name="M0.TED"))]),
        ("two sources with one name", inputs((m0, other), output=out),
         [(0, out / "m0.ted", ""), (1, None, NAME_CLASH.format(name="m0.ted"))]),
        ("two names that differ only by case (outputs not yet written)", inputs((m1, shouting), output=out),
         [(0, out / "m1.ted", ""), (1, None, NAME_CLASH.format(name="M1.ted"))]),
        ("an output that exists", inputs((m1, m2), output=out),
         [(0, out / "m1.ted", ""), (1, None, EXISTS.format(name="m2.ted"))]),
        ("an orphan sidecar of the output's name (Ruling R14)", inputs((m0, m1), output=orphan_out),
         [(0, orphan_out / "m0.ted", ""), (1, None, EXISTS.format(name="m1.tededit.json"))]),
        ("the window's map with Overwrite", inputs((m0, m1), overwrite=True, open_map=Path(str(m1).upper())),
         [(0, m0, ""), (1, None, OPEN_IN_WINDOW)]),
        ("the window's map without Overwrite is read from disk", inputs((m0,), output=out, open_map=m0),
         [(0, out / "m0.ted", "")]),
        ("not a .ted and missing", inputs((notes, gone, m0), output=out),
         [(0, None, NOT_TED.format(name="notes.txt")), (1, None, MISSING.format(name="gone.ted")),
          (2, out / "m0.ted", "")]),
        ("a directory named .ted", inputs((folder_ted, m0), output=out),
         [(0, None, NOT_TED.format(name="folder.ted")), (1, out / "m0.ted", "")]),
        ("no output folder", inputs((m0,)), [(0, None, NO_OUTPUT)]),
        ("the output folder no longer exists", inputs((m0, m1), output=tmp_path / "removed"),
         [(0, None, NO_FOLDER), (1, None, NO_FOLDER)]),
        ("the output folder is a file", inputs((m0,), output=a_file), [(0, None, NO_FOLDER)]),
        ("a missing output folder with Overwrite", inputs((m0,), output=tmp_path / "removed", overwrite=True),
         [(0, m0, "")]),
    ]
    for label, job_inputs, expected in cases:
        rows = [(t.index, t.target, t.refusal) for t in plan_targets(job_inputs)]
        assert [t.source for t in plan_targets(job_inputs)] == list(job_inputs.maps), label
        assert len(rows) == len(expected), label
        for (index, target, refusal), (e_index, e_target, e_refusal) in zip(rows, expected):
            assert (index, refusal) == (e_index, e_refusal), label
            if e_target is None:
                assert target is None, label
            else:
                assert os.path.normcase(str(target)) == os.path.normcase(str(e_target)), label
    # Whole-run refusals.
    assert inputs_refusal(inputs((), output=out)) == NO_MAPS
    assert inputs_refusal(inputs((m0,))) == NO_OUTPUT
    assert inputs_refusal(inputs((m0,), code=" \n\t", output=out)) == NO_CODE
    assert inputs_refusal(inputs((m0,), output=out)) == ""
    assert inputs_refusal(inputs((m0,), overwrite=True)) == ""
    assert inputs_refusal(inputs((m0,), output=tmp_path / "removed")) == NO_FOLDER
    assert inputs_refusal(inputs((m0,), output=tmp_path / "removed", overwrite=True)) == ""
    assert (out / "m2.ted").read_bytes() == b"already here"
    assert orphan.read_text(encoding="utf-8") == "{}"


def test_each_map_is_its_own_document(tmp_path, monkeypatch):
    maps = batch_maps(tmp_path, 3)
    before = [sha(p) for p in maps]
    window = MapDocument(maps[0])
    window_state = doc_state(window)
    out = outputs(tmp_path)
    calls = []
    real_open = MapDocument.open.__func__

    def spy(cls, path, data=None, **kw):
        calls.append((Path(path), data, kw))
        return real_open(cls, path, data, **kw)

    monkeypatch.setattr(MapDocument, "open", classmethod(spy))
    rows = run_inline(inputs(maps, output=out, open_map=maps[0]))
    assert [r.status for r in rows] == ["written"] * 3
    assert calls == [(p, None, {"persist_cache": False}) for p in maps]
    for path, row in zip(maps, rows):
        assert row.target == out / path.name
        assert row.message.startswith(f"Written to {out / path.name}")
        assert np.array_equal(heights_of(out / path.name), heights_of(path) + 1)
    assert READ_FROM_DISK in rows[0].message and READ_FROM_DISK not in rows[1].message
    assert [sha(p) for p in maps] == before
    assert doc_state(window) == window_state and not window.dirty
    assert listing(out) == ["m0.ted", "m1.ted", "m2.ted"]


def test_failures_do_not_stop_the_batch(tmp_path, monkeypatch):
    """Review Focus 3, end to end: each failure on its own row by index with
    its reason; every other map completes; no file for a failed map; no
    temporary file left; sources unchanged."""
    m0, m3, m4, m5 = batch_maps(tmp_path, 4, names=["m0", "m3", "m4", "m5"])
    src = m0.parent
    notes = src / "notes.txt"
    notes.write_text("not a map", encoding="utf-8", newline="\n")
    bad = src / "bad.ted"
    bad.write_bytes(np.random.default_rng(5).integers(0, 256, 4096).astype(np.uint8).tobytes())
    maps = (m0, notes, bad, m3, m4, m5)
    before = [sha(p) for p in maps]
    out = outputs(tmp_path)
    flag = {"on": False}
    real_save = MapDocument.save

    def save(self, path=None, **kw):
        flag["on"] = self.path is not None and self.path.stem == "m4"
        try:
            return real_save(self, path, **kw)
        finally:
            flag["on"] = False

    def require_verified(check):
        if flag["on"]:
            raise SaveRefused("unverified", "the preview failed its whole-file check")

    monkeypatch.setattr(MapDocument, "save", save)
    monkeypatch.setattr(document, "_require_verified", require_verified)
    code = 'if doc.path.stem == "m3":\n    raise ValueError("broken on m3")\n' + RAISE
    rows = run_inline(inputs(maps, code=code, output=out))
    assert [r.status for r in rows] == ["written", "refused", "failed", "failed", "failed", "written"]
    assert rows[1].message == NOT_TED.format(name="notes.txt") and rows[1].target is None
    assert rows[2].message.startswith("Cannot be opened: ")
    assert rows[3].message == "Script failed: ValueError: broken on m3; nothing changed"
    assert 'raise ValueError("broken on m3")' in rows[3].output and "<snippet " in rows[3].output
    assert rows[4].message.startswith("Not saved: ") and "whole-file check" in rows[4].message
    for row in rows[1:5]:
        assert row.target is None
    assert listing(out) == ["m0.ted", "m5.ted"]
    assert [sha(p) for p in maps] == before
    assert listing(src) == sorted(p.name for p in maps)


def test_unchanged_writes_nothing(tmp_path):
    maps = batch_maps(tmp_path, 2)
    out = outputs(tmp_path)
    rows = run_inline(inputs(maps, code="print(doc.width, doc.height)\n", output=out))
    assert [(r.status, r.message, r.target) for r in rows] == [("unchanged", "No change; nothing written", None)] * 2
    assert rows[0].output == "9 9\n"
    assert listing(out) == []


def test_overwrite_saves_over_with_a_backup(tmp_path):
    m0, m1 = batch_maps(tmp_path, 2)
    original = m0.read_bytes()
    kept = sha(m1)
    expected = heights_of(m0) + 1
    rows = run_inline(inputs((m0, m1), overwrite=True, open_map=m1))
    assert [r.status for r in rows] == ["overwritten", "refused"]
    assert rows[1].message == OPEN_IN_WINDOW and sha(m1) == kept
    backups = sorted(m0.parent.glob("m0.ted.*.bak"))
    assert len(backups) == 1 and backups[0].read_bytes() == original
    assert rows[0].message == f"Saved over the original; backup {backups[0].name}"
    assert rows[0].target == m0
    assert np.array_equal(heights_of(m0), expected)
    assert listing(m0.parent) == sorted(["m0.ted", "m1.ted", backups[0].name])


def test_overwrite_a_sidecar_only_change(tmp_path):
    """With Overwrite, a snippet that changed only the sidecar saves the
    sidecar beside the original; the map file is untouched and nothing is
    backed up (the guide says so)."""
    m0, = batch_maps(tmp_path, 1)
    kept = sha(m0)
    rows = run_inline(inputs((m0,), code=LAYER.replace(RAISE, ""), overwrite=True))
    assert [(r.status, r.message, r.target) for r in rows] == [("overwritten", "Saved over the original", m0)]
    assert sha(m0) == kept
    assert listing(m0.parent) == ["m0.ted", "m0.tededit.json"]


def test_exists_is_rechecked_before_save(tmp_path):
    maps = batch_maps(tmp_path, 2)
    out = outputs(tmp_path)
    target = out / "m0.ted"
    assert [t.refusal for t in plan_targets(inputs(maps, output=out))] == ["", ""]
    code = (f'if doc.path.stem == "m0":\n    open({str(target)!r}, "wb").write(b"made by the snippet")\n' + RAISE)
    rows = run_inline(inputs(maps, code=code, output=out))
    assert [(r.status, r.message) for r in rows] == [
        ("failed", EXISTS.format(name="m0.ted")), ("written", f"Written to {out / 'm1.ted'}")]
    assert rows[0].target is None
    assert target.read_bytes() == b"made by the snippet"
    assert listing(out) == ["m0.ted", "m1.ted"]


def test_an_orphan_sidecar_is_rechecked_before_save(tmp_path):
    """Ruling R14: a sidecar of the output's name that appears after
    planning refuses the save (it would be replaced) and is left as it is."""
    maps = batch_maps(tmp_path, 2)
    out = outputs(tmp_path)
    orphan = out / "m0.tededit.json"
    code = (f'if doc.path.stem == "m0":\n    open({str(orphan)!r}, "w").write("orphan")\n' + RAISE)
    rows = run_inline(inputs(maps, code=code, output=out))
    assert [(r.status, r.message) for r in rows] == [
        ("failed", EXISTS.format(name="m0.tededit.json")), ("written", f"Written to {out / 'm1.ted'}")]
    assert orphan.read_text(encoding="utf-8") == "orphan"
    assert listing(out) == ["m0.tededit.json", "m1.ted"]


def test_the_worker_asks_before_each_save(tmp_path):
    """Rulings R13 and R16: run_map asks (the worker's ``ask``) before a
    save, and a successful save is ended by its row: no "saving false"
    line, so no kill can land between the save and the row and report a
    written map as not run. No ask for a map not saved."""
    maps = batch_maps(tmp_path, 2)
    out = outputs(tmp_path)
    code = 'if doc.path.stem == "m0":\n    ' + RAISE
    told = []

    def ask():
        told.append("ask")
        return True
    job = BatchJob(inputs(maps, code=code, output=out), emit=told.append, ask=ask)
    job.run_inline()
    assert [r.status for r in job.rows()] == ["written", "unchanged"]
    phases = [m if m == "ask" else next(iter(m)) for m in told if "armed" not in m]
    assert phases == ["ask", "row", "row"]
    assert job.saving is False


def test_a_failed_save_reports_its_end(tmp_path, monkeypatch):
    """Ruling R13: an admitted save that fails says so before its row."""
    maps = batch_maps(tmp_path, 1)
    out = outputs(tmp_path)

    def refuse(self, *args, **kwargs):
        raise SaveRefused("unverified", "refused for the test")

    monkeypatch.setattr(MapDocument, "save", refuse)
    told = []

    def ask():
        told.append("ask")
        return True
    job = BatchJob(inputs(maps, output=out), emit=told.append, ask=ask)
    job.run_inline()
    assert [r.status for r in job.rows()] == ["failed"]
    phases = [m for m in told if m == "ask" or "armed" not in m]
    assert phases == ["ask", {"saving": False}, phases[2]] and "row" in phases[2]
    assert job.saving is False


def test_time_limit_per_map(tmp_path):
    """Review Focus 3: a snippet that hangs on map 2 of 4 stops at the limit
    and the others are written."""
    maps = batch_maps(tmp_path, 4)
    out = outputs(tmp_path)
    code = 'if doc.path.stem == "m1":\n    while True:\n        pass\n' + RAISE
    started = time.monotonic()
    rows = run_inline(inputs(maps, code=code, output=out, limit_s=1))
    assert time.monotonic() - started < 1 + 0.5 + 0.5 + 10      # the limit + RETRY_S + slack, plus 4 maps
    assert [r.status for r in rows] == ["written", "stopped", "written", "written"]
    assert rows[1].message == "Script stopped after 1 s; nothing changed"
    assert "Stopped after 1 s (the time limit)" in rows[1].output
    assert 1.0 <= rows[1].elapsed_s < 1 + 0.5 + 0.5 + 2
    assert listing(out) == ["m0.ted", "m2.ted", "m3.ted"]


def test_cancel_stops_soon_and_marks_the_rest(tmp_path):
    maps = batch_maps(tmp_path, 3)
    before = [sha(p) for p in maps]
    out = outputs(tmp_path)
    marker = tmp_path / "looping"
    code = f'open({str(marker)!r}, "w").close()\nwhile True:\n    pass\n'
    job = BatchJob(inputs(maps, code=code, output=out, limit_s=30))
    job.start()
    deadline = time.monotonic() + 30
    while not marker.exists():
        assert time.monotonic() < deadline and not job.finished
        time.sleep(0.02)
    time.sleep(0.3)
    asked = time.monotonic()
    job.cancel()
    assert job.join(5.0)
    assert time.monotonic() - asked < 1.0
    assert job.finished
    rows = job.rows()
    assert [(r.index, r.status) for r in rows] == [(0, "cancelled"), (1, "not run"), (2, "not run")]
    assert rows[0].message == "Script cancelled; nothing changed"
    assert [r.message for r in rows[1:]] == ["Not run (cancelled)"] * 2
    assert [sha(p) for p in maps] == before
    assert listing(out) == []
    assert job.progress.cancelled()


def test_cancel_between_maps_and_before_the_watchdog(tmp_path, monkeypatch):
    """Ruling R1: a cancel that arrives between maps, or while a map opens
    (before its watchdog exists), leaves every map not started "not run"."""
    maps = batch_maps(tmp_path, 3)
    out = outputs(tmp_path)
    opened = []
    real_open = MapDocument.open.__func__

    def counting_open(cls, path, data=None, **kw):
        opened.append(Path(path))
        return real_open(cls, path, data, **kw)

    monkeypatch.setattr(MapDocument, "open", classmethod(counting_open))

    def cancel_after_first(target, job_inputs, job):
        result = run_map(target, job_inputs, job)
        if target.index == 0:
            job.cancel()
        return result

    job = BatchJob(inputs(maps, output=out), run=cancel_after_first)
    job.run_inline()
    assert [r.status for r in job.rows()] == ["written", "not run", "not run"]
    assert opened == [maps[0]]          # maps not started are not opened
    assert listing(out) == ["m0.ted"]

    out2 = tmp_path / "out2"
    out2.mkdir()
    holder = {}

    def open_and_cancel(cls, path, data=None, **kw):
        if Path(path).stem == "m1":
            holder["job"].cancel()
        return real_open(cls, path, data, **kw)

    monkeypatch.setattr(MapDocument, "open", classmethod(open_and_cancel))
    job = holder["job"] = BatchJob(inputs(maps, output=out2))
    job.run_inline()
    rows = job.rows()
    assert [r.status for r in rows] == ["written", "not run", "not run"]
    assert rows[1].message == "Not run (cancelled)"
    assert listing(out2) == ["m0.ted"]


def test_a_pipeline_error_is_that_maps_failure(tmp_path):
    maps = batch_maps(tmp_path, 3)
    out = outputs(tmp_path)

    def flaky(target, job_inputs, job):
        if target.index == 1:
            raise RuntimeError("boom")
        return run_map(target, job_inputs, job)

    rows = run_inline(inputs(maps, output=out), run=flaky)
    assert [(r.status, r.message) for r in rows] == [
        ("written", f"Written to {out / 'm0.ted'}"), ("failed", "Failed: RuntimeError: boom"),
        ("written", f"Written to {out / 'm2.ted'}")]


def test_read_only_map_whose_snippet_writes(tmp_path, make_map):
    """Review Focus 3: a read-only map whose snippet writes fails on its own
    row; the next map is written."""
    _, _ = make_map(33, 33, kind=2)
    ro = tmp_path / "in" / "ro.ted"
    ro.parent.mkdir()
    (tmp_path / "map.ted").replace(ro)
    good = batch_maps(tmp_path, 1, names=["good"])[0]
    before = sha(ro)
    out = outputs(tmp_path)
    rows = run_inline(inputs((ro, good), output=out))
    assert [r.status for r in rows] == ["failed", "written"]
    assert rows[0].message == "Script failed: ScriptError: write_plane: open an editable land map; nothing changed"
    assert sha(ro) == before
    assert listing(out) == ["good.ted"]


def test_rows_are_by_index(tmp_path):
    a1 = batch_maps(tmp_path / "x", 1, names=["a"])[0]
    a2 = batch_maps(tmp_path / "y", 1, names=["a"])[0]
    out = outputs(tmp_path)
    rows = run_inline(inputs((a1, a2), output=out))
    assert [(r.index, r.source, r.status) for r in rows] == [(0, a1, "written"), (1, a2, "refused")]
    assert rows[1].message == NAME_CLASH.format(name="a.ted")
    assert np.array_equal(heights_of(out / "a.ted"), heights_of(a1) + 1)


def test_sidecar_beside_the_output(tmp_path):
    m0 = batch_maps(tmp_path, 1)[0]
    doc = MapDocument(m0)
    assert doc.set_sidecar(replace(doc.sidecar, layers=(UserLayer("Kept"),)), label="Layer")
    doc.save(m0)
    source_sidecar = m0.with_suffix(".tededit.json")
    assert source_sidecar.exists()
    sidecar_sha, map_sha = sha(source_sidecar), sha(m0)
    out = outputs(tmp_path)
    code = ("from dataclasses import replace\nfrom tededit.object_layers import UserLayer\n"
            'doc.set_sidecar(replace(doc.sidecar, layers=doc.sidecar.layers + (UserLayer("Made"),)), label="x")\n'
            + RAISE)
    rows = run_inline(inputs((m0,), code=code, output=out))
    assert [r.status for r in rows] == ["written"]
    assert listing(out) == ["m0.ted", "m0.tededit.json"]
    written = MapDocument(out / "m0.ted")
    assert [layer.name for layer in written.sidecar.layers] == ["Kept", "Made"]
    assert (sha(source_sidecar), sha(m0)) == (sidecar_sha, map_sha)


def test_provider_copy(tmp_path):
    first, second = batch_maps(tmp_path, 2)
    window_doc, batch_doc = MapDocument(first), MapDocument(second)
    provider = TemplateProvider(window_doc, {1: "A"}, index=object())
    provider.game = {"foc": object()}
    from tededit.templates import XmlCatalogue
    provider.xml = XmlCatalogue({}, [], (), {})
    parts = provider_parts(provider)
    assert isinstance(parts, ProviderParts)
    assert parts.names == provider.names and parts.names is not provider.names
    assert parts.game == provider.game and parts.game is not provider.game
    assert parts.index is provider.index and parts.xml is provider.xml
    copy = provider_copy(parts, batch_doc)
    assert isinstance(copy, TemplateProvider)
    assert copy.document is batch_doc
    assert copy.names == parts.names and copy.names is not parts.names
    assert copy.index is parts.index
    assert copy.game == parts.game and copy.game is not parts.game
    assert copy.xml is parts.xml
    empty = provider_parts(None)
    assert (empty.names, empty.index, empty.game, empty.xml) == ({}, None, {}, None)


def test_batch_provider_is_the_batch_document(tmp_path):
    maps = batch_maps(tmp_path, 1)
    out = outputs(tmp_path)
    parts = ProviderParts({7: "SEVEN"}, None, {}, None)
    code = "print(provider.document is doc, provider.names[7], view, selection)\nselect([1])\n"
    rows = run_inline(inputs(maps, code=code, output=out, provider=parts))
    assert rows[0].status == "unchanged"
    assert rows[0].output == "True SEVEN None ()\nselect() is ignored in batch runs\n"


def test_worker_bulk_erase_keeps_hidden_or_locked_categories(tmp_path: Path) -> None:
    source = tmp_path / "objects.ted"
    source.write_bytes(object_map().original_bytes)
    doc = MapDocument.open(source)
    doc.set_sidecar(replace(doc.sidecar, auto_layers=(AutoLayer("Trees & plants", locked=True),)),
                    label="Lock trees")
    doc.save()
    parts = ProviderParts({}, None, {}, None, {doc.object(11).type_crc: "Trees & plants"})
    output = outputs(tmp_path)
    code = ("from tededit.object_ops import spare_protected\n"
            "targets, spared = spare_protected(doc, [placed.objectid for placed in doc.objects])\n"
            "assert spared == 3\n"
            "doc.delete_objects(targets)\n")
    job = BatchJob(inputs((source,), code=code, output=output, provider=parts))
    job.start()
    [row] = wait_rows(job)
    assert row.status == "written", row
    assert {placed.objectid for placed in MapDocument.open(output / source.name).objects} == {11, 12, 13}


LAYER = ("from dataclasses import replace\nfrom tededit.object_layers import UserLayer\n"
         'doc.set_sidecar(replace(doc.sidecar, layers=(UserLayer("Made"),)), label="x")\n' + RAISE)
# A layer holding a member: data bound to the map bytes, so phase 1 writes
# the sidecar beside the target before the install.
BOUND = ("from dataclasses import replace\nfrom tededit.object_layers import UserLayer\n"
         'doc.set_sidecar(replace(doc.sidecar, layers=(UserLayer("Bound", held=("held",)),)), label="x")\n'
         + RAISE)


def test_a_sidecar_not_written_is_in_the_row(tmp_path, monkeypatch):
    """Ruling R7: the map is installed, so the row says written, and the
    phase-3 sidecar failure is in its message."""
    m0 = batch_maps(tmp_path, 1)[0]
    out = outputs(tmp_path)

    def fail(path, *args, **kwargs):
        raise OSError("disk full")
    monkeypatch.setattr(document.sidecars, "write", fail)
    rows = run_inline(inputs((m0,), code=LAYER, output=out))
    assert [r.status for r in rows] == ["written"]
    assert rows[0].target == out / "m0.ted"
    assert rows[0].message.startswith(f"Written to {out / 'm0.ted'}; sidecar not written (")
    assert "disk full" in rows[0].message and rows[0].message.endswith(")")
    assert listing(out) == ["m0.ted"]


def test_a_failed_save_leaves_no_sidecar(tmp_path, monkeypatch):
    """Ruling R9: phase 1 writes the sidecar beside a new target, then the
    install fails: the failed map leaves no file. A sidecar that was there
    before the run is refused at planning (Ruling R14) and stays."""
    m0, m1 = batch_maps(tmp_path, 2)
    out = outputs(tmp_path)
    (out / "m1.tededit.json").write_text("{}", encoding="utf-8", newline="\n")
    phase1 = []
    real_harden = MapDocument._harden_before_install

    def harden(self, target, **kw):
        result = real_harden(self, target, **kw)
        phase1.append(document.sidecars.path_for(target).exists())
        return result

    def refuse(*args, **kwargs):
        raise OSError("disk full")
    monkeypatch.setattr(MapDocument, "_harden_before_install", harden)
    monkeypatch.setattr(kernel, "install_document", refuse)
    rows = run_inline(inputs((m0, m1), code=BOUND, output=out))
    assert [r.status for r in rows] == ["failed", "refused"]
    assert rows[0].message.startswith("Not saved: ") and "disk full" in rows[0].message
    assert rows[1].message == EXISTS.format(name="m1.tededit.json")
    assert phase1 == [True]             # phase 1 wrote the sidecar beside the target
    assert listing(out) == ["m1.tededit.json"]
    assert (out / "m1.tededit.json").read_text(encoding="utf-8") == "{}"


# Ruling Q5: the real pipeline runs in a worker process.

def wait_rows(job, timeout=60.0):
    assert job.join(timeout), job.rows()
    rows = job.rows()
    assert [r.index for r in rows] == list(range(len(job.inputs.maps)))
    return rows


def test_inputs_and_rows_cross_as_json(tmp_path):
    from tededit.batch import MapResult, inputs_from_json, inputs_to_json, row_from_json, row_to_json
    import json
    job_inputs = BatchInputs(maps=(tmp_path / "a.ted", tmp_path / "b.ted"), code="pass\n", source_name="Lift",
                             output=tmp_path / "out", overwrite=False, open_map=tmp_path / "a.ted", limit_s=7,
                             provider=ProviderParts({1: "ONE", 2: "TWO"}, object(), {"foc": object()}, object()),
                             missing=False)
    back = inputs_from_json(json.loads(json.dumps(inputs_to_json(job_inputs))))
    assert back == replace(job_inputs, provider=ProviderParts({1: "ONE", 2: "TWO"}, None, {}, None))
    for target in (None, tmp_path / "out" / "a.ted"):
        row = MapResult(3, tmp_path / "a.ted", "written", target, "Written to x", "printed\n", 1.25)
        assert row_from_json(json.loads(json.dumps(row_to_json(row)))) == row


def test_start_runs_the_pipeline_in_a_worker_process(tmp_path, monkeypatch):
    """The maps are opened, run and saved by the worker process, never in
    the editor's (MapDocument.open here refuses); the rows match an inline
    run's; the worker's provider has the map's own types and the names
    only (no game catalogue)."""
    maps = batch_maps(tmp_path, 3)
    before = [sha(p) for p in maps]
    out = outputs(tmp_path)

    def refuse(cls, *args, **kwargs):
        raise AssertionError("the editor's process opened a batch map")
    monkeypatch.setattr(MapDocument, "open", classmethod(refuse))
    code = RAISE + "print(provider.index is None, provider.game, provider.names[5], provider.document is doc)\n"
    parts = ProviderParts({5: "FIVE"}, object(), {"foc": object()}, object())
    job = BatchJob(inputs(maps, code=code, output=out, provider=parts))
    job.start()
    rows = wait_rows(job)
    assert [(r.status, r.message, r.target) for r in rows] == [
        ("written", f"Written to {out / p.name}", out / p.name) for p in maps]
    assert [r.output for r in rows] == ["True {} FIVE True\n"] * 3
    assert all(r.elapsed_s >= 0 for r in rows), rows
    for path in maps:
        assert np.array_equal(heights_of(out / path.name), heights_of(path) + 1)
    assert [sha(p) for p in maps] == before
    assert job._process is None and job.progress.done == 3


def test_a_failing_map_in_the_worker_is_its_own_row(tmp_path):
    maps = batch_maps(tmp_path, 3)
    out = outputs(tmp_path)
    (out / "m1.ted").write_bytes(b"already here")
    code = "if doc.path.stem == 'm2':\n    raise ValueError('no')\n" + RAISE
    job = BatchJob(inputs(maps, code=code, output=out))
    job.start()
    rows = wait_rows(job)
    assert [r.status for r in rows] == ["written", "refused", "failed"]
    assert rows[1].message == EXISTS.format(name="m1.ted")
    assert rows[2].message == "Script failed: ValueError: no; nothing changed"
    assert "ValueError: no" in rows[2].output and "<snippet Console text>" in rows[2].output


def test_a_worker_that_dies_fails_the_maps_it_did_not_report(tmp_path, monkeypatch):
    from tededit import batch
    maps = batch_maps(tmp_path, 2)
    out = outputs(tmp_path)
    import sys
    script = "import sys; sys.stdin.readline(); sys.stderr.write('worker broke\\n'); sys.exit(3)"
    monkeypatch.setattr(batch, "worker_command", lambda: [sys.executable, "-c", script])
    job = BatchJob(inputs(maps, output=out))
    job.start()
    rows = wait_rows(job, 30.0)
    assert [(r.status, r.message) for r in rows] == [
        ("failed", "The batch worker stopped: worker broke")] * 2
    assert listing(out) == []


def test_a_worker_that_cannot_start_fails_every_map(tmp_path, monkeypatch):
    from tededit import batch
    maps = batch_maps(tmp_path, 2)
    out = outputs(tmp_path)
    monkeypatch.setattr(batch, "worker_command", lambda: [str(tmp_path / "missing.exe")])
    job = BatchJob(inputs(maps, output=out))
    job.start()
    rows = wait_rows(job, 30.0)
    assert [r.status for r in rows] == ["failed"] * 2
    assert all(r.message.startswith("The batch worker stopped: ") for r in rows)


def test_the_worker_stops_when_the_editor_goes(tmp_path):
    """Standard input closing (the editor ended) cancels the worker's run:
    the looping map is cancelled, the rest not run, and the process ends."""
    import json
    from tededit import batch
    maps = batch_maps(tmp_path, 2)
    out = outputs(tmp_path)
    marker = tmp_path / "looping"
    code = f'open({str(marker)!r}, "w").close()\nwhile True:\n    pass\n'
    process = batch.spawn_worker()
    try:
        process.stdin.write(json.dumps(batch.inputs_to_json(inputs(maps, code=code, output=out))).encode() + b"\n")
        process.stdin.flush()
        deadline = time.monotonic() + 30
        while not marker.exists():
            assert time.monotonic() < deadline and process.poll() is None
            time.sleep(0.02)
        process.stdin.close()
        out_text, _err = process.communicate(timeout=10)
    finally:
        if process.poll() is None:
            process.kill()
            process.communicate()
    rows = [json.loads(line)["row"] for line in out_text.decode().splitlines() if '"row"' in line]
    assert [(r["index"], r["status"]) for r in rows] == [(0, "cancelled"), (1, "not run")]
    assert process.returncode == 0 and listing(out) == []


def test_another_pipeline_runs_on_a_thread_here(tmp_path):
    maps = batch_maps(tmp_path, 2)
    out = outputs(tmp_path)
    threads = []

    def fake(target, job_inputs, job):
        threads.append(threading.current_thread().name)
        return run_map(target, job_inputs, job)

    job = BatchJob(inputs(maps, output=out), run=fake)
    job.start()
    rows = wait_rows(job)
    assert [r.status for r in rows] == ["written"] * 2
    assert threads == ["tededit-batch"] * 2


def test_entrypoint_dispatches_the_batch_worker(monkeypatch):
    import runpy
    import sys
    import pytest
    from tededit import __main__ as gui
    from tededit import batch, batch_worker
    calls = []
    monkeypatch.setattr(sys, "argv", ["TED-Edit", "--batch-worker"])
    monkeypatch.setattr(batch_worker, "main", lambda: calls.append("worker") or 29)
    monkeypatch.setattr(gui, "main", lambda: pytest.fail("Worker mode started the GUI"))
    with pytest.raises(SystemExit) as exited:
        runpy.run_path(str(Path(__file__).resolve().parents[1] / "packaging/entrypoint.py"), run_name="__main__")
    assert exited.value.code == 29 and calls == ["worker"]
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    assert batch.worker_command() == [sys.executable, "--batch-worker"]


class _GatedStdin:
    """A worker's standard input whose first write (the inputs line) blocks
    until ``gate`` is set, as a large line does on a full pipe."""

    def __init__(self):
        self.gate, self.entered = threading.Event(), threading.Event()
        self.lines, self._buffer, self._writes = [], b"", 0
        self.changed = threading.Condition()

    def write(self, data):
        self._writes += 1
        if self._writes == 1:
            self.entered.set()
            assert self.gate.wait(10)
        self._buffer += data

    def flush(self):
        with self.changed:
            while b"\n" in self._buffer:
                line, self._buffer = self._buffer.split(b"\n", 1)
                self.lines.append(line)
            self.changed.notify_all()

    def close(self):
        pass


class _FakeWorker:
    """A worker process that reads nothing back until it is told "cancel"
    (then its standard output ends)."""

    def __init__(self):
        self.stdin = _GatedStdin()
        self.stdout = self
        self.stderr = self
        self.returncode = None
        self.pid = 0

    def readline(self):
        if threading.current_thread().name == "tededit-batch-errors":
            return b""
        with self.stdin.changed:
            assert self.stdin.changed.wait_for(lambda: b"cancel" in self.stdin.lines, 10)
        self.returncode = 0
        return b""

    def wait(self, timeout=None):
        return 0

    def poll(self):
        return self.returncode

    def kill(self):
        self.returncode = 1


def test_cancel_never_blocks_and_follows_the_inputs(tmp_path, monkeypatch):
    """Cancel only flags the job: while the inputs line is still being
    written (blocked on the pipe), cancel() returns at once, and the worker
    is told "cancel" after the inputs line, never before it (a "cancel" first
    made the worker die in json.loads)."""
    from tededit import batch
    maps = batch_maps(tmp_path, 2)
    out = outputs(tmp_path)
    worker = _FakeWorker()
    monkeypatch.setattr(batch, "spawn_worker", lambda: worker)
    job = BatchJob(inputs(maps, output=out))
    job.start()
    assert worker.stdin.entered.wait(10)
    asked = time.monotonic()
    job.cancel()
    assert time.monotonic() - asked < 0.5
    assert worker.stdin.lines == []
    worker.stdin.gate.set()
    rows = wait_rows(job, 10.0)
    assert len(worker.stdin.lines) == 2
    assert json.loads(worker.stdin.lines[0])["maps"] == [str(path) for path in maps]
    assert worker.stdin.lines[1] == b"cancel"
    assert [r.status for r in rows] == ["not run", "not run"]


def test_the_worker_reports_its_peak_working_set(tmp_path):
    """The batch's memory lives in the worker process: it reports its own
    peak working set last, and the job keeps it."""
    maps = batch_maps(tmp_path, 1)
    job = BatchJob(inputs(maps, output=outputs(tmp_path)))
    job.start()
    assert [r.status for r in wait_rows(job)] == ["written"]
    assert job.worker_peak_mb is not None and job.worker_peak_mb > 10.0


def test_stop_kills_a_worker_stuck_in_c(tmp_path):
    """A snippet waiting inside C ignores the cancel; stop() kills and reaps
    the worker after the grace period and the job ends, its maps not run."""
    maps = batch_maps(tmp_path, 2)
    out = outputs(tmp_path)
    marker = tmp_path / "sleeping"
    code = f'open({str(marker)!r}, "w").close()\nimport time\ntime.sleep(1000)\n'
    job = BatchJob(inputs(maps, code=code, output=out))
    job.start()
    deadline = time.monotonic() + 30
    while not marker.exists():
        assert time.monotonic() < deadline and not job.finished
        time.sleep(0.02)
    asked = time.monotonic()
    assert job.stop(0.5)
    assert time.monotonic() - asked < 0.5 + 2 * 2 + 1
    assert job.worker.poll() is not None and not job.alive()
    assert [r.status for r in job.rows()] == ["not run", "not run"]
    assert listing(out) == []


def test_a_stop_during_the_spawn_kills_the_new_worker(tmp_path, monkeypatch):
    """A stop that lands while the worker is being spawned (no process to
    kill yet) still ends it: the loop kills the worker it spawned after the
    stop. The worker here ignores its standard input."""
    import sys
    from tededit import batch
    maps = batch_maps(tmp_path, 1)
    monkeypatch.setattr(batch, "worker_command", lambda: [sys.executable, "-c", "import time; time.sleep(1000)"])
    real_spawn = batch.spawn_worker
    job = BatchJob(inputs(maps, output=outputs(tmp_path)))
    stoppers = []

    def spawn():
        process = real_spawn()
        stopper = threading.Thread(target=job.stop, args=(0.0,))
        stopper.start()
        stoppers.append(stopper)
        deadline = time.monotonic() + 10
        while not job._killed:
            assert time.monotonic() < deadline
            time.sleep(0.01)
        return process
    monkeypatch.setattr(batch, "spawn_worker", spawn)
    job.start()
    try:
        assert job.join(10.0), "the job did not end"
        assert job.worker.poll() is not None
        assert [r.status for r in job.rows()] == ["not run"]
    finally:
        for stopper in stoppers:
            stopper.join(10)
        if job.worker is not None and job.worker.poll() is None:
            job.worker.kill()
            job.worker.wait()


# Ruling R16: save admission is an acknowledged handshake. The worker asks
# ({"save": true}) and waits; the editor's reader, under the job lock,
# refuses when a cancel is pending, else sets its own saving flag and then
# replies through the writer thread; kill(unless_saving=True) reads only
# that flag.

class _Empty:
    def readline(self):
        return b""


class _PipedWorker:
    """The real worker loop (``batch_worker.serve``) on a thread here, wired
    to the editor's job through two OS pipes as a worker process is. Its
    standard output holds a save request back (sent, not yet consumed by the
    editor's reader) until ``release`` is set; ``kill`` closes the worker's
    standard input, as the end of a killed process does."""

    def __init__(self):
        from tededit import batch_worker
        to_worker, editor_in = os.pipe()
        editor_out, from_worker = os.pipe()
        self.stdin = os.fdopen(editor_in, "wb")
        self._out = os.fdopen(editor_out, "rb")
        self.stdout, self.stderr = self, _Empty()
        self.held, self.release = threading.Event(), threading.Event()
        self.returncode, self.pid, self.killed = None, 0, False
        worker_in = os.fdopen(to_worker, "r", encoding="utf-8")
        worker_out = os.fdopen(from_worker, "w", encoding="utf-8")

        def serve():
            try:
                batch_worker.serve(worker_in, worker_out)
            finally:
                worker_out.close()
                if self.returncode is None:
                    self.returncode = 0
        self._thread = threading.Thread(target=serve, name="piped-worker", daemon=True)
        self._thread.start()

    def readline(self):
        line = self._out.readline()
        if b'"save"' in line:
            self.held.set()
            assert self.release.wait(20)
        return line

    def kill(self):
        self.killed = True
        if self.returncode is None:
            self.returncode = 1
        try:
            self.stdin.close()
        except (OSError, ValueError):
            pass

    def wait(self, timeout=None):
        self._thread.join(timeout)
        return self.returncode

    def poll(self):
        return self.returncode


def admission_rig(tmp_path, monkeypatch):
    """One map whose snippet changes it, a job on a _PipedWorker, and a
    MapDocument.save that records the editor's saving flag when the save
    starts and waits for ``saved`` before saving."""
    from tededit import batch
    maps = batch_maps(tmp_path, 1)
    out = outputs(tmp_path)
    worker = _PipedWorker()
    monkeypatch.setattr(batch, "spawn_worker", lambda: worker)
    job = BatchJob(inputs(maps, output=out))
    starts, saved = [], threading.Event()
    real = MapDocument.save

    def save(self, *args, **kwargs):
        starts.append(job._remote_saving)
        assert saved.wait(20)
        return real(self, *args, **kwargs)
    monkeypatch.setattr(MapDocument, "save", save)
    return job, worker, out, starts, saved


def test_a_save_starts_only_after_the_editor_admits_it(tmp_path, monkeypatch):
    """the save request is sent but not yet consumed. The
    worker has not started saving then (it waits for the reply), so a kill
    decision there kills no save; once the reader has set the editor's flag
    and replied, the save starts, and kill(unless_saving=True) refuses
    until the map's row ends it."""
    job, worker, out, starts, saved = admission_rig(tmp_path, monkeypatch)
    job.start()
    try:
        assert worker.held.wait(30), job.rows()
        time.sleep(0.2)
        assert starts == [] and not job._remote_saving    # asked, not admitted: nothing saving
        worker.release.set()
        deadline = time.monotonic() + 20
        while not starts:
            assert time.monotonic() < deadline, job.rows()
            time.sleep(0.01)
        assert starts == [True]                 # admitted only after the editor set its flag
        assert not job.kill(unless_saving=True) and not worker.killed
        saved.set()
        rows = wait_rows(job, 30.0)
        assert [(r.status, r.target) for r in rows] == [("written", out / "m0.ted")]
        assert not job._remote_saving
    finally:
        saved.set()
        worker.release.set()


def test_a_kill_while_the_request_is_unread_kills_no_save(tmp_path, monkeypatch):
    """The reaper's decision in the window (a Cancel, then the kill): the
    request is unread, so the editor's flag is clear and the kill goes
    ahead; the worker, refused (its input closed), writes nothing and its
    map is cancelled before saving."""
    from tededit.batch import SAVE_CANCELLED
    job, worker, out, starts, saved = admission_rig(tmp_path, monkeypatch)
    job.start()
    try:
        assert worker.held.wait(30), job.rows()
        job.cancel()
        assert job.kill(unless_saving=True) and worker.killed
        worker.release.set()
        rows = wait_rows(job, 30.0)
        assert [(r.status, r.message) for r in rows] == [("cancelled", SAVE_CANCELLED)]
        assert starts == [] and listing(out) == []
        assert not job._remote_saving
    finally:
        saved.set()
        worker.release.set()


def test_a_cancel_pending_at_admission_refuses_the_save(tmp_path, monkeypatch):
    """A Cancel that lands while the request is unread: the reader refuses
    it, the editor's flag is never set, the worker writes nothing and its
    map is "cancelled" with SAVE_CANCELLED."""
    from tededit.batch import SAVE_CANCELLED
    job, worker, out, starts, saved = admission_rig(tmp_path, monkeypatch)
    flags = []
    real_append = job._append

    def append(row):
        flags.append(job._remote_saving)
        real_append(row)
    monkeypatch.setattr(job, "_append", append)
    job.start()
    try:
        assert worker.held.wait(30), job.rows()
        job.cancel()
        worker.release.set()
        rows = wait_rows(job, 30.0)
        assert [(r.status, r.message) for r in rows] == [("cancelled", SAVE_CANCELLED)]
        assert starts == [] and listing(out) == [] and flags == [False]
        assert not worker.killed
    finally:
        saved.set()
        worker.release.set()


def test_in_process_admission_decides_directly(tmp_path):
    """The thread seam and run_inline: no round trip; a cancel pending at
    admission refuses the save (nothing written, SAVE_CANCELLED), else the
    save is admitted and the map written."""
    from tededit.batch import SAVE_CANCELLED
    maps = batch_maps(tmp_path, 2)
    out = outputs(tmp_path)

    def cancel_at_admission(target, job_inputs, job):
        if target.index == 0:
            real = job._admit_save

            def admit():
                job.cancel()
                return real()
            job._admit_save = admit
        return run_map(target, job_inputs, job)

    job = BatchJob(inputs(maps, output=out), run=cancel_at_admission)
    job.run_inline()
    assert [(r.status, r.message) for r in job.rows()] == [("cancelled", SAVE_CANCELLED),
                                                           ("not run", "Not run (cancelled)")]
    assert listing(out) == [] and not job.saving
    rows = run_inline(inputs(maps, output=out))
    assert [r.status for r in rows] == ["written", "written"]


def test_a_refused_save_cancels_the_worker_at_once(tmp_path):
    """Ruling R16: the editor refuses a save only for a pending cancel or a
    kill, so the worker treats "save no" as the cancel itself and opens no
    further map before the "cancel" line arrives (here it never does)."""
    from tededit import batch, batch_worker
    maps = batch_maps(tmp_path, 2)
    out = outputs(tmp_path)
    to_worker, editor_in = os.pipe()
    editor_out, from_worker = os.pipe()
    ein = os.fdopen(editor_in, "w", encoding="utf-8")
    eout = os.fdopen(editor_out, "r", encoding="utf-8")
    win = os.fdopen(to_worker, "r", encoding="utf-8")
    wout = os.fdopen(from_worker, "w", encoding="utf-8")

    def serve():
        try:
            batch_worker.serve(win, wout)
        finally:
            wout.close()
    worker = threading.Thread(target=serve, name="refused-save-worker", daemon=True)
    worker.start()
    ein.write(json.dumps(batch.inputs_to_json(inputs(maps, output=out))) + "\n")
    ein.flush()
    rows = []

    def editor():
        for line in eout:
            message = json.loads(line)
            if "save" in message:
                ein.write("save no\n")
                ein.flush()
            elif "row" in message:
                rows.append(batch.row_from_json(message["row"]))
    reader = threading.Thread(target=editor, name="refused-save-editor", daemon=True)
    reader.start()
    try:
        worker.join(30)
        assert not worker.is_alive(), rows
        reader.join(5)
        assert [(r.status, r.message) for r in rows] == [
            ("cancelled", batch.SAVE_CANCELLED), ("not run", batch.NOT_RUN)]
        assert listing(out) == []
    finally:
        ein.close()
