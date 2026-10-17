"""Revision invalidation and refusal fidelity of derived document reads."""

import pytest

from tededit import brushes, features, fields, kernel
from tededit.brushes import Brush
from tededit.document import MapDocument
from test_environments import environment_map, settings_map, fx  # noqa: F401


def test_environment_reads_refresh_on_edit_undo_redo_environment_save_and_reload(environment_map, monkeypatch):
    doc, raw = environment_map
    counts = {"count": 0, "current": 0}

    def counting(name, original):
        def read(data):
            counts[name] += 1
            return original(data)
        return read

    monkeypatch.setattr(kernel, "env_count", counting("count", kernel.env_count))
    monkeypatch.setattr(kernel, "current_env", counting("current", kernel.current_env))

    def check(document, count, current, fog):
        before = dict(counts)
        preview = document.preview_bytes
        for _ in range(12):
            assert document.environment_count() == count
            assert document.current_environment() == current
            assert fields.read_value(document, "env.fog_start", {"env": current}) == fog
            assert document.preview_bytes is preview
        assert counts == {key: value + 1 for key, value in before.items()}

    check(doc, 2, 0, 100)
    assert doc.set_field("env.fog_start", {"env": 0}, 110)
    check(doc, 2, 0, 110)
    assert doc.undo()
    check(doc, 2, 0, 100)
    assert doc.redo()
    check(doc, 2, 0, 110)
    assert doc.select_environment(1)
    check(doc, 2, 1, 101)
    assert doc.add_environment()
    check(doc, 3, 2, 1000)
    assert doc.undo()
    check(doc, 2, 1, 101)
    assert doc.redo()
    check(doc, 3, 2, 1000)
    assert doc.save().written
    check(doc, 3, 2, 1000)
    check(MapDocument(doc.path), 3, 2, 1000)
    check(MapDocument.from_bytes(raw), 2, 0, 100)


@pytest.mark.parametrize("read", ["environment_count", "current_environment"])
def test_cached_kernel_refusal_keeps_category_and_message(environment_map, monkeypatch, read):
    doc, _ = environment_map
    name = "env_count" if read == "environment_count" else "current_env"
    original = getattr(kernel, name)
    calls = []

    def refuse(raw):
        calls.append(raw)
        raise kernel.WriteRefusal("environment-refused", "synthetic kernel refusal")

    monkeypatch.setattr(kernel, name, refuse)
    for _ in range(10):
        with pytest.raises(kernel.WriteRefusal) as failure:
            getattr(doc, read)()
        assert failure.value.error_class == "environment-refused"
        assert str(failure.value) == "synthetic kernel refusal"
    assert len(calls) == 1
    monkeypatch.setattr(kernel, name, original)
    brushes.raise_height(doc, Brush(radius=55, strength=25), (20, 20))
    # Terrain cannot change the environment verdict, including a refusal.
    with pytest.raises(kernel.WriteRefusal):
        getattr(doc, read)()
    assert doc.select_environment(1)
    assert getattr(doc, read)() == (2 if read == "environment_count" else 1)


def test_environment_cache_survives_object_and_height_notifications(environment_map, monkeypatch):
    doc, _ = environment_map
    assert (doc.environment_count(), doc.current_environment()) == (2, 0)
    count, current = kernel.env_count, kernel.current_env

    def unexpected_read(*_):
        pytest.fail("Object/height revisions cannot invalidate environment reads")

    monkeypatch.setattr(kernel, "env_count", unexpected_read)
    monkeypatch.setattr(kernel, "current_env", unexpected_read)

    def refresh(document):
        assert (document.environment_count(), document.current_environment()) == (2, 0)

    doc.callbacks.append(refresh)
    assert doc.move_object(11, 30, 30)
    assert doc.undo() and doc.redo()
    assert brushes.raise_height(doc, Brush(radius=55, strength=25), (20, 20))
    assert doc.undo() and doc.redo()
    assert (count(doc.preview_bytes), current(doc.preview_bytes)) == (2, 0)


def test_capability_cache_reuses_results_but_observes_live_kernel_evidence(monkeypatch):
    edit = kernel.import_kernel_module("ted_edit")
    monkeypatch.setattr(edit, "DECAL_ADD_VERIFIED", True)
    first = features.capability("decals", "land", "add")
    assert first.enabled
    for _ in range(20):
        assert features.capability("decals", "land", "add") is first
    monkeypatch.setattr(edit, "DECAL_ADD_VERIFIED", False)
    refusal = features.capability("decals", "land", "add")
    assert not refusal.enabled and "DECAL_ADD_VERIFIED" in refusal.reason
    monkeypatch.setattr(edit, "DECAL_ADD_VERIFIED", True)
    assert features.capability("decals", "land", "add") is first
    assert not features.capability("decals", "space", "add").enabled
    monkeypatch.delattr(edit, "AddDecal")
    assert features.capability("decals", "land", "add").reason == "Kernel lacks the operation AddDecal"
