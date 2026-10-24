"""Identity-only read caching leaves writer gates and document behavior intact."""

import pytest

from tededit import fields, kernel
from tededit.document import MapDocument
from test_settings import settings_map, space_settings_map


@pytest.fixture(autouse=True)
def empty_parse_cache():
    kernel._readonly_parse_cache.clear()
    yield
    kernel._readonly_parse_cache.clear()


def test_identity_hits_and_equal_distinct_bytes(settings_map, monkeypatch):
    _, raw = settings_map
    distinct = bytes(bytearray(raw))
    assert distinct == raw and distinct is not raw
    fmt = kernel.import_kernel_module("ted_format")
    parse = fmt.parse
    calls = []

    def spy(data, *args, **kwargs):          # parse(data, sealed=True) on newer kernels
        calls.append(data)
        return parse(data, *args, **kwargs)

    monkeypatch.setattr(fmt, "parse", spy)
    first = kernel.parse_readonly(raw)
    assert kernel.parse_readonly(raw) is first
    assert kernel.document_kind_of(raw) == "land"
    assert kernel.parse_readonly(distinct) is not first
    assert len(calls) == 2
    assert calls[0] is raw and calls[1] is distinct
    assert kernel._readonly_parse_cache[id(raw)][0] is raw


def test_forget_keeps_only_the_named_sources(settings_map):
    _, raw = settings_map
    other, third = bytes(bytearray(raw)), bytes(bytearray(raw))
    trees = [kernel.parse_readonly(data) for data in (raw, other, third)]
    kernel.forget_readonly_parses(keep=(other,))
    assert list(kernel._readonly_parse_cache) == [id(other)]
    assert kernel.parse_readonly(other) is trees[1] and kernel.parse_readonly(raw) is not trees[0]
    kernel.forget_readonly_parses()
    assert not kernel._readonly_parse_cache


def test_eviction_is_least_recently_used(settings_map, monkeypatch):
    _, raw = settings_map
    inputs = [bytes(bytearray(raw)) for _ in range(5)]
    fmt = kernel.import_kernel_module("ted_format")
    parse = fmt.parse
    calls = []

    def spy(data, *args, **kwargs):          # parse(data, sealed=True) on newer kernels
        calls.append(data)
        return parse(data, *args, **kwargs)

    monkeypatch.setattr(fmt, "parse", spy)
    trees = [kernel.parse_readonly(data) for data in inputs[:4]]
    assert kernel.parse_readonly(inputs[0]) is trees[0]  # Refresh oldest.
    kernel.parse_readonly(inputs[4])
    assert len(kernel._readonly_parse_cache) == 4
    assert id(inputs[1]) not in kernel._readonly_parse_cache
    assert kernel.parse_readonly(inputs[0]) is trees[0]
    assert kernel.parse_readonly(inputs[1]) is not trees[1]
    assert len(calls) == 6


@pytest.mark.parametrize("fixture_name", ["settings_map", "space_settings_map"])
def test_cached_and_uncached_document_results(request, fixture_name, tmp_path, monkeypatch):
    _, raw = request.getfixturevalue(fixture_name)
    cached = kernel.parse_readonly
    fmt = kernel.import_kernel_module("ted_format")

    def exercise(parse_readonly, filename):
        monkeypatch.setattr(kernel, "parse_readonly", parse_readonly)
        doc = MapDocument.from_bytes(raw)
        states = []

        def record():
            states.append((doc.preview_bytes, fields.signature(doc), doc._settings_signature,
                           doc.dirty, doc.can_undo, doc.can_redo, doc.layer_names))

        record()
        assert doc.set_field("map.name", None, "Cached settings")
        record()
        assert doc.set_field("env.sun_diffuse", {"env": 1}, (.1, .2, .3))
        record()
        assert not doc.set_field("map.name", None, "Cached settings")
        record()
        assert doc.undo()
        record()
        assert doc.undo()
        record()
        assert doc.preview_bytes == raw and not doc.dirty
        assert doc.redo()
        record()
        assert doc.redo()
        record()
        path = tmp_path / filename
        saved = doc.save(path)
        assert saved.written and not doc.dirty
        record()
        save_bytes = path.read_bytes()
        assert doc.undo()
        record()
        assert doc.redo()
        record()
        return states, save_bytes, saved.field_operations, saved.changed_planes

    assert exercise(cached, "cached.ted") == exercise(fmt.parse, "uncached.ted")


def test_single_field_parse_budget(settings_map, monkeypatch):
    doc, _ = settings_map
    # Measured before this change: 11 parses on the first edit (initial settings
    # captured lazily), 9 on subsequent edits: 5 kernel gates + 4 editor reads.
    # Initialize settings as in the measured subsequent-edit path.
    assert doc.set_field("map.name", None, "Prime settings")
    fmt = kernel.import_kernel_module("ted_format")
    edit = kernel.import_kernel_module("ted_edit")
    parse = fmt.parse
    calls = []

    def spy(*args, **kwargs):
        calls.append(args[0])
        return parse(*args, **kwargs)

    # ted_edit imports parse by name; count that alias as well as ted_format.
    monkeypatch.setattr(fmt, "parse", spy)
    monkeypatch.setattr(edit, "parse", spy)
    assert doc.set_field("map.name", None, "Measured settings")
    # The kernel's apply_edits parses its input and its output once each
    # (an earlier kernel change; five parses before it); one new read tree.
    assert len(calls) == 3
    kernel._readonly_parse_cache.clear()
    calls.clear()
    assert doc.set_field("map.name", None, "Cold settings")
    assert len(calls) == 4  # A cold cache also needs the pre-edit read tree.
