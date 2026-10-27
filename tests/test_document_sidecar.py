"""The map sidecar as document state (P8-D4): undo, dirty, save, recovery."""

from pathlib import Path

import numpy as np
import pytest

from tededit import brushes, sidecar
from tededit.brushes import Brush
from tededit.document import MapDocument
from tededit.sidecar import ProtectRegion, Sidecar
from editing_helpers import flat_map, make_editable_map  # noqa: F401

SQUARE = ((100.0, 100.0), (300.0, 100.0), (300.0, 300.0), (100.0, 300.0))
ONE = Sidecar((ProtectRegion("Region 1", SQUARE),))
TWO = Sidecar((ProtectRegion("Region 1", SQUARE), ProtectRegion("Region 2", ((400.0, 400.0), (500.0, 400.0),
                                                                             (450.0, 500.0)))))


@pytest.fixture
def saved_map(flat_map):
    """flat_map written to its path, so it reopens and saves in place."""
    flat_map.path.write_bytes(flat_map.original_bytes)
    return MapDocument.open(flat_map.path)


def test_open_reads_the_sidecar_and_reports_messages(saved_map):
    path = saved_map.path
    sidecar.write(sidecar.path_for(path), ONE)
    doc = MapDocument.open(path)
    assert doc.sidecar == ONE and doc.sidecar_messages == () and not doc.dirty
    sidecar.path_for(path).write_text("{", encoding="utf-8")
    doc = MapDocument.open(path)
    assert doc.sidecar == Sidecar() and len(doc.sidecar_messages) == 1


def test_set_sidecar_is_one_undo_entry_and_dirties(saved_map):
    doc = saved_map
    assert doc.set_sidecar(ONE, label="Protect region")
    assert doc.history.labels[-1] == "Protect region"
    assert doc.dirty and doc.sidecar_dirty and not doc.map_dirty
    assert doc.undo() and doc.sidecar == Sidecar() and not doc.dirty
    assert doc.redo() and doc.sidecar == ONE
    labels = doc.history.labels
    assert not doc.set_sidecar(ONE, label="Protect region") and doc.history.labels == labels


def test_sidecar_joins_an_open_gesture(saved_map):
    doc = saved_map
    with doc.grouped("Raise"):
        brushes.raise_height(doc, Brush(radius=60, strength=40), (320, 320))
        doc.set_sidecar(ONE, label="Protect region")
    assert doc.history.labels == ("Raise",)
    assert doc.undo()
    assert doc.sidecar == Sidecar() and not doc.heights.any()


def test_cancel_stroke_restores_the_sidecar(saved_map):
    doc = saved_map
    doc.begin_stroke("Raise")
    doc.set_sidecar(ONE, label="Protect region")
    assert doc.history.cancel_stroke()
    assert doc.sidecar == Sidecar() and doc.history.labels == () and not doc.dirty


def test_mixed_undo_redo_sequence(saved_map):
    doc = saved_map
    def state():
        return doc.sidecar, doc.heights.tobytes()
    states = [state()]
    doc.set_sidecar(ONE, label="Protect region")
    states.append(state())
    brushes.raise_height(doc, Brush(radius=60, strength=40), (500, 500))
    states.append(state())
    doc.set_sidecar(Sidecar(), label="Delete protect region")
    states.append(state())
    for expected in reversed(states[:-1]):
        assert doc.undo() and state() == expected
    for expected in states[1:]:
        assert doc.redo() and state() == expected


def test_undo_past_save_is_dirty_again(saved_map):
    doc = saved_map
    doc.set_sidecar(ONE, label="Protect region")
    doc.save()
    assert not doc.dirty
    assert doc.undo() and doc.dirty and doc.sidecar_dirty
    assert doc.redo() and not doc.dirty


def test_sidecar_only_save_never_rewrites_the_map(saved_map):
    doc = saved_map
    raw, mtime = doc.path.read_bytes(), doc.path.stat().st_mtime_ns
    doc.set_sidecar(ONE, label="Protect region")
    result = doc.save()
    assert result.written is False and result.sidecar_written and result.sidecar_error is None
    assert doc.path.read_bytes() == raw and doc.path.stat().st_mtime_ns == mtime
    assert sidecar.read(sidecar.path_for(doc.path)) == (ONE, ())
    assert not doc.dirty


def test_map_and_sidecar_save_writes_both(saved_map):
    doc = saved_map
    brushes.raise_height(doc, Brush(radius=60, strength=40), (500, 500))
    doc.set_sidecar(ONE, label="Protect region")
    result = doc.save()
    assert result.written and result.sidecar_written
    assert sidecar.read(sidecar.path_for(doc.path)) == (ONE, ())
    reopened = MapDocument.open(doc.path)
    assert np.array_equal(reopened.heights, doc.heights) and reopened.sidecar == ONE


def test_unchanged_sidecar_is_not_written(saved_map):
    doc = saved_map
    brushes.raise_height(doc, Brush(radius=60, strength=40), (500, 500))
    result = doc.save()
    assert result.written and not result.sidecar_written
    assert not sidecar.path_for(doc.path).exists()


def test_save_as_writes_the_sidecar_beside_the_copy(saved_map, tmp_path):
    doc = saved_map
    doc.set_sidecar(ONE, label="Protect region")
    doc.save()
    brushes.raise_height(doc, Brush(radius=60, strength=40), (500, 500))
    target = tmp_path / "copy.ted"
    result = doc.save(path=target)
    assert result.written and result.sidecar_written
    assert sidecar.read(sidecar.path_for(target)) == (ONE, ())
    clean = MapDocument.open(target)
    other = tmp_path / "other.ted"
    result = clean.save_copy(other)
    assert result.written and result.sidecar_written
    assert sidecar.read(sidecar.path_for(other)) == (ONE, ())


@pytest.mark.parametrize("how", ["save_as", "save_copy"])
def test_save_as_over_a_map_with_regions_replaces_its_sidecar(saved_map, tmp_path, how):
    """The destination's own regions belong to the map being replaced; an
    unchanged, empty source sidecar still rewrites them."""
    doc = saved_map
    target = tmp_path / "other.ted"
    target.write_bytes(doc.original_bytes)
    sidecar.write(sidecar.path_for(target), TWO)
    brushes.raise_height(doc, Brush(radius=60, strength=40), (500, 500))
    assert doc.sidecar == Sidecar() and not doc.sidecar_dirty
    result = doc.save(path=target) if how == "save_as" else doc.save_copy(target)
    assert result.written and result.sidecar_written
    assert sidecar.read(sidecar.path_for(target)) == (Sidecar(), ())


def test_empty_sidecar_rewrites_an_existing_file(saved_map):
    doc = saved_map
    doc.set_sidecar(ONE, label="Protect region")
    doc.save()
    doc.set_sidecar(Sidecar(), label="Delete protect region")
    assert doc.save().sidecar_written
    assert sidecar.read(sidecar.path_for(doc.path)) == (Sidecar(), ())


def test_sidecar_write_failure_keeps_the_map_saved_and_dirty(saved_map, monkeypatch):
    doc = saved_map
    brushes.raise_height(doc, Brush(radius=60, strength=40), (500, 500))
    doc.set_sidecar(ONE, label="Protect region")
    def refuse(path, value):
        raise OSError("disk full")
    monkeypatch.setattr(sidecar, "write", refuse)
    result = doc.save()
    assert result.written and "disk full" in result.sidecar_error
    assert not doc.map_dirty and doc.sidecar_dirty and doc.dirty


def test_snapshot_change_flags_sidecar(saved_map):
    doc = saved_map
    doc.set_sidecar(ONE, label="Protect region")
    seen = []
    doc.callbacks.append(lambda d: seen.append(d.change))
    doc.undo()
    assert seen and seen[-1].sidecar and seen[-1].content


def test_autosave_never_pairs_mismatched_generations(tmp_path, monkeypatch):
    """The metadata carrying the new sidecar is written before the map bytes
    are installed; a failed install (or a crash between the two writes, which
    leaves the same files) must not pair the old map with the new regions."""
    from tededit import autosave, kernel
    store = autosave.AutosaveStore(tmp_path)
    store.write(b"generation one", None, map_sidecar=sidecar.to_json(ONE))
    def fail(*args, **kwargs):
        raise OSError("disk full")
    monkeypatch.setattr(kernel, "install_document", fail)
    with pytest.raises(OSError):
        store.write(b"generation two", None, map_sidecar=sidecar.to_json(TWO))
    store._lock.unlock()
    found = autosave.AutosaveStore(tmp_path).orphans()
    try:
        assert len(found) == 1 and found[0].read() == b"generation one"
        assert found[0].map_sidecar == sidecar.to_json(ONE)
    finally:
        for orphan in found:
            orphan.release()


def _invariant(store):
    """Some metadata file on disk matches the installed map copy."""
    import hashlib, json
    if not store.data_path.exists():
        return True
    digest = hashlib.sha256(store.data_path.read_bytes()).hexdigest()
    for path in (store.meta_path, store.directory / f"{store.ident}.prev.json"):
        try:
            meta = json.loads(path.read_bytes().decode("utf-8"))
        except (OSError, ValueError):
            continue            # missing or unparsable: matches nothing
        if isinstance(meta, dict) and meta.get("data_sha256") == digest:
            return True
    return False


def _recovered(tmp_path, store):
    from tededit import autosave
    store._lock.unlock()
    store._lock = None
    found = autosave.AutosaveStore(tmp_path).orphans()
    try:
        assert len(found) == 1
        return found[0].read(), found[0].map_sidecar
    finally:
        for orphan in found:
            orphan.release()


THREE = Sidecar((ProtectRegion("Region 3", ((10.0, 10.0), (60.0, 10.0), (35.0, 60.0))),))


def test_a_second_failed_install_keeps_the_matching_metadata(tmp_path, monkeypatch):
    from tededit import autosave, kernel
    store = autosave.AutosaveStore(tmp_path)
    store.write(b"generation A", None, map_sidecar=sidecar.to_json(ONE))
    assert _invariant(store)
    real = kernel.install_document
    def fail(*args, **kwargs):
        raise OSError("disk full")
    monkeypatch.setattr(kernel, "install_document", fail)
    for staged, value in ((b"generation B", TWO), (b"generation C", THREE)):
        with pytest.raises(OSError):
            store.write(staged, None, map_sidecar=sidecar.to_json(value))
        assert _invariant(store)
    monkeypatch.setattr(kernel, "install_document", real)
    assert _recovered(tmp_path, store) == (b"generation A", sidecar.to_json(ONE))


STEPS = ("rotate", "metadata", "install", "cleanup")


@pytest.mark.parametrize("step", STEPS)
def test_a_crash_at_each_step_of_a_retry_keeps_a_matching_pair(tmp_path, monkeypatch, step):
    """A succeeds, B's install fails, then the retry C stops at ``step`` (a
    crash there leaves the files as the raise does)."""
    from tededit import autosave, kernel
    store = autosave.AutosaveStore(tmp_path)
    store.write(b"generation A", None, map_sidecar=sidecar.to_json(ONE))
    real_install = kernel.install_document
    def fail(*args, **kwargs):
        raise OSError("disk full")
    monkeypatch.setattr(kernel, "install_document", fail)
    with pytest.raises(OSError):
        store.write(b"generation B", None, map_sidecar=sidecar.to_json(TWO))
    monkeypatch.setattr(kernel, "install_document", real_install)

    class Crash(Exception):
        pass

    def crash(*args, **kwargs):
        raise Crash(step)
    if step == "rotate":
        monkeypatch.setattr(autosave.os, "replace", crash)
    elif step == "metadata":
        monkeypatch.setattr(autosave, "_write_json", crash)
    elif step == "install":
        monkeypatch.setattr(kernel, "install_document", crash)
    else:
        real_unlink = Path.unlink
        def unlink(self, *args, **kwargs):
            if self.name.endswith(".prev.json"):
                raise Crash(step)
            return real_unlink(self, *args, **kwargs)
        monkeypatch.setattr(Path, "unlink", unlink)
    with pytest.raises(Crash):
        store.write(b"generation C", None, map_sidecar=sidecar.to_json(THREE))
    monkeypatch.undo()
    assert _invariant(store)
    expected = ((b"generation C", sidecar.to_json(THREE)) if step == "cleanup"
                else (b"generation A", sidecar.to_json(ONE)))
    assert _recovered(tmp_path, store) == expected


def _crash_at(monkeypatch, step):
    """Make the next write stop at ``step`` as a crash there would."""
    from tededit import autosave, kernel

    class Crash(Exception):
        pass

    def crash(*args, **kwargs):
        raise Crash(step)
    if step == "rotate":
        monkeypatch.setattr(autosave.os, "replace", crash)
    elif step == "metadata":
        monkeypatch.setattr(autosave, "_write_json", crash)
    elif step == "install":
        monkeypatch.setattr(kernel, "install_document", crash)
    else:
        real_unlink = Path.unlink
        def unlink(self, *args, **kwargs):
            if self.name.endswith(".prev.json"):
                raise Crash(step)
            return real_unlink(self, *args, **kwargs)
        monkeypatch.setattr(Path, "unlink", unlink)
    return Crash


def _a_then_failed_b(tmp_path, monkeypatch):
    from tededit import autosave, kernel
    store = autosave.AutosaveStore(tmp_path)
    store.write(b"generation A", None, map_sidecar=sidecar.to_json(ONE))
    real = kernel.install_document
    def fail(*args, **kwargs):
        raise OSError("disk full")
    monkeypatch.setattr(kernel, "install_document", fail)
    with pytest.raises(OSError):
        store.write(b"generation B", None, map_sidecar=sidecar.to_json(TWO))
    monkeypatch.setattr(kernel, "install_document", real)
    return store


EXTERNAL = {
    # What some other actor leaves at <id>.ted, and the metadata it matches.
    "replaced with B": ([b"generation B"], (b"generation B", "TWO")),
    "deleted, recreated as B": ([None, b"generation B"], (b"generation B", "TWO")),
    "deleted, recreated as A": ([None, b"generation A"], (b"generation A", "ONE")),
}


@pytest.mark.parametrize("step", STEPS)
@pytest.mark.parametrize("external", list(EXTERNAL))
def test_an_external_change_to_the_copy_then_a_crash_keeps_a_matching_pair(tmp_path, monkeypatch,
                                                                            external, step):
    """No cached knowledge: every write re-hashes the copy on disk."""
    store = _a_then_failed_b(tmp_path, monkeypatch)
    actions, (data, value) = EXTERNAL[external]
    for action in actions:
        if action is None:
            store.data_path.unlink()
        else:
            store.data_path.write_bytes(action)
    assert _invariant(store)
    Crash = _crash_at(monkeypatch, step)
    with pytest.raises(Crash):
        store.write(b"generation C", None, map_sidecar=sidecar.to_json(THREE))
    monkeypatch.undo()
    assert _invariant(store)
    expected = ((b"generation C", sidecar.to_json(THREE)) if step == "cleanup"
                else (data, sidecar.to_json({"ONE": ONE, "TWO": TWO}[value])))
    assert _recovered(tmp_path, store) == expected


def _snapshot(store):
    return {path.name: path.read_bytes() for path in store.directory.iterdir()
            if path.name.startswith(store.ident) and not path.name.endswith(".lock")}


@pytest.mark.parametrize("step", (None, *STEPS))
@pytest.mark.parametrize("target", ["ted", "json", "prev.json"])
def test_a_transient_read_error_defers_the_write_untouched(tmp_path, monkeypatch, target, step):
    """An unreadable copy or metadata file: that write raises
    AutosaveDeferred and changes nothing; the next write (or a crash in it)
    keeps a matching pair."""
    store = _a_then_failed_b(tmp_path, monkeypatch)
    before = _snapshot(store)
    assert f"{store.ident}.{target}" in before
    real = Path.read_bytes
    def flaky(self):
        if self.name == f"{store.ident}.{target}":
            raise PermissionError("sharing violation")
        return real(self)
    monkeypatch.setattr(Path, "read_bytes", flaky)
    with pytest.raises(OSError) as raised:
        store.write(b"generation C", None, map_sidecar=sidecar.to_json(THREE))
    monkeypatch.undo()
    assert type(raised.value).__name__ == "AutosaveDeferred", raised.value
    assert _snapshot(store) == before and _invariant(store)
    if step is None:
        store.write(b"generation C", None, map_sidecar=sidecar.to_json(THREE))
        expected = (b"generation C", sidecar.to_json(THREE))
    else:
        Crash = _crash_at(monkeypatch, step)
        with pytest.raises(Crash):
            store.write(b"generation C", None, map_sidecar=sidecar.to_json(THREE))
        monkeypatch.undo()
        expected = ((b"generation C", sidecar.to_json(THREE)) if step == "cleanup"
                    else (b"generation A", sidecar.to_json(ONE)))
    assert _invariant(store)
    assert _recovered(tmp_path, store) == expected


@pytest.mark.parametrize("step", (None, *STEPS))
@pytest.mark.parametrize("corrupt", ["json", "prev.json"])
def test_corrupt_metadata_matches_nothing_and_autosave_proceeds(tmp_path, monkeypatch, corrupt, step):
    """Metadata that does not parse is a known state (it matches no bytes):
    autosave goes on, never moves it into prev, never overwrites the file
    that matches the installed copy, and a crash at any step keeps a match."""
    from tededit import autosave
    if corrupt == "json":
        # A, then B's failed install: prev A is the match; current is corrupt.
        store = _a_then_failed_b(tmp_path, monkeypatch)
        store.meta_path.write_bytes(b"{")
        before = (b"generation A", sidecar.to_json(ONE))
    else:
        # A alone: current A is the match; a corrupt prev lies beside it.
        store = autosave.AutosaveStore(tmp_path)
        store.write(b"generation A", None, map_sidecar=sidecar.to_json(ONE))
        (tmp_path / f"{store.ident}.prev.json").write_bytes(b"\xff not json")
        before = (b"generation A", sidecar.to_json(ONE))
    assert _invariant(store)
    if step is None:
        store.write(b"generation C", None, map_sidecar=sidecar.to_json(THREE))
        expected = (b"generation C", sidecar.to_json(THREE))
    else:
        Crash = _crash_at(monkeypatch, step)
        with pytest.raises(Crash):
            store.write(b"generation C", None, map_sidecar=sidecar.to_json(THREE))
        monkeypatch.undo()
        expected = (b"generation C", sidecar.to_json(THREE)) if step == "cleanup" else before
    assert _invariant(store)
    assert _recovered(tmp_path, store) == expected


def test_recovery_prefers_the_matching_file_then_a_legacy_one(tmp_path):
    """A legacy (unhashed) current file with a hashed, stale previous file:
    the legacy file is taken; a hashed match always wins over it."""
    import hashlib, json
    from tededit import autosave
    data = tmp_path / "abc.ted"
    data.write_bytes(b"legacy bytes")
    (tmp_path / "abc.json").write_text(json.dumps({"map_path": None, "map_sidecar": sidecar.to_json(ONE)}),
                                       encoding="utf-8")
    (tmp_path / "abc.prev.json").write_text(json.dumps(
        {"map_path": None, "map_sidecar": sidecar.to_json(TWO), "data_sha256": "0" * 64}), encoding="utf-8")
    assert autosave._matching_meta(data)["map_sidecar"] == sidecar.to_json(ONE)
    (tmp_path / "abc.prev.json").write_text(json.dumps(
        {"map_path": None, "map_sidecar": sidecar.to_json(TWO),
         "data_sha256": hashlib.sha256(b"legacy bytes").hexdigest()}), encoding="utf-8")
    assert autosave._matching_meta(data)["map_sidecar"] == sidecar.to_json(TWO)
    (tmp_path / "abc.json").unlink()
    (tmp_path / "abc.prev.json").write_text(json.dumps(
        {"map_path": None, "map_sidecar": sidecar.to_json(TWO), "data_sha256": "0" * 64}), encoding="utf-8")
    assert autosave._matching_meta(data)["map_sidecar"] is None


def test_autosave_generations_match_after_a_good_write(tmp_path):
    from tededit import autosave
    store = autosave.AutosaveStore(tmp_path)
    store.write(b"generation one", None, map_sidecar=sidecar.to_json(ONE))
    store.write(b"generation two", None, map_sidecar=sidecar.to_json(TWO))
    assert not (tmp_path / f"{store.ident}.prev.json").exists()
    store._lock.unlock()
    found = autosave.AutosaveStore(tmp_path).orphans()
    try:
        assert found[0].read() == b"generation two" and found[0].map_sidecar == sidecar.to_json(TWO)
    finally:
        for orphan in found:
            orphan.release()
    store.clear()
    assert not any(tmp_path.glob(f"{store.ident}.*json"))


def test_recover_adopts_the_autosaved_sidecar(saved_map):
    path = saved_map.path
    data = path.read_bytes()
    doc = MapDocument.recover(data, path, map_sidecar=sidecar.to_json(TWO))
    assert doc.sidecar == TWO and doc.sidecar_dirty and doc.dirty
    same = MapDocument.recover(data, path, map_sidecar=sidecar.to_json(Sidecar()))
    assert same.sidecar == Sidecar() and not same.sidecar_dirty
