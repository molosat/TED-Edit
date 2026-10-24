"""Placements share one kernel synthesize call without changing a byte.

stage_object_operations used to synthesize place/duplicate ops one per
call, each call parsing the whole map four times. A run of one call's
placements now goes to the kernel together when the map's team classes all
have records and the run's template indexes agree. Forcing the kernel's
table_classes_have_records to False reproduces one call per op, the old
path, which every flow here must match exactly.
"""
from dataclasses import replace

import pytest

from tededit import kernel, templates
from tededit.templates import TemplateProvider
from test_objects import NAMES, crc, fx, object_map  # noqa: F401
from test_realtime_length_changes import length_changes_local
from editing_helpers import fake_provider, object_map as prop_map


def _place(doc, provider):
    choice = next(c for c in provider.choices() if c.name == "PROP_A")
    return doc.place_objects(provider, choice, [(30, 30), (40, 30), (50, 30), (60, 30)])


def _line(doc, provider):
    choice = next(c for c in provider.choices() if c.name == "PROP_A")
    return doc.place_objects(provider, choice, [(20, 50), (35, 50), (50, 50)],
                             headings=(0., 45., 90.))


def _team_place(doc, provider):
    choice = next(c for c in provider.choices() if c.name == "DEFENDING FORCES POSITION")
    return doc.place_objects(provider, choice, [(30, 60), (60, 30)])


def _duplicate(doc, provider):
    return doc.duplicate_objects(provider, [12, 11])


def _paste(doc, provider):
    return doc.paste_objects(provider, doc.copy_objects([12, 11]), 70, 70)


FLOWS = {"place": _place, "line": _line, "team_place": _team_place,
         "duplicate": _duplicate, "paste": _paste}


def _run(object_map, flow, monkeypatch, *, one_per_call):
    doc, _ = object_map
    monkeypatch.setattr(templates, "IN_MAP_DUPLICATE_VERIFIED", True)
    populate = kernel._modules().populate
    if one_per_call:
        monkeypatch.setattr(populate, "table_classes_have_records", lambda tree: False)
    calls = []
    synthesize = populate.synthesize
    monkeypatch.setattr(populate, "synthesize",
                        lambda *a, **k: calls.append(len(a[1])) or synthesize(*a, **k))
    ids = FLOWS[flow](doc, TemplateProvider(doc, NAMES))
    monkeypatch.undo()
    return ids, doc.preview_bytes, doc.objects, calls


@pytest.mark.parametrize("flow", list(FLOWS))
def test_batched_placement_equals_one_call_per_object(object_map, flow, monkeypatch, tmp_path):
    raw = object_map[1]
    batched = _run(object_map, flow, monkeypatch, one_per_call=False)
    from tededit.document import MapDocument
    path = tmp_path / "again.ted"
    path.write_bytes(raw)
    single = _run((MapDocument(path), raw), flow, monkeypatch, one_per_call=True)
    assert batched[:3] == single[:3]
    assert set(single[3]) == {1}
    assert len(batched[3]) < len(single[3])


def test_duplicates_with_differing_same_name_templates_run_separately(monkeypatch):
    """In-map templates are the source records; two PROP_A records that
    differ make two templates of one name, which one index cannot hold."""
    doc = prop_map()
    monkeypatch.setattr(templates, "IN_MAP_DUPLICATE_VERIFIED", True)
    populate = kernel._modules().populate
    calls = []
    synthesize = populate.synthesize
    monkeypatch.setattr(populate, "synthesize",
                        lambda *a, **k: calls.append(len(a[1])) or synthesize(*a, **k))
    doc.duplicate_objects(fake_provider(doc), [11, 12, 14])
    assert calls == [1, 2]  # 11 alone; 12 (PROP_A, differs) with 14 (PROP_B)


def test_placement_parses_only_the_staged_map(object_map, monkeypatch):
    doc, _ = object_map
    provider = TemplateProvider(doc, NAMES)
    choice = next(c for c in provider.choices() if c.name == "PROP_A")
    kernel.parse_readonly(doc._object_preview_bytes)
    fmt = kernel._modules().format
    parsed = []
    original = fmt._parse
    monkeypatch.setattr(fmt, "_parse", lambda data, grammar: parsed.append(bytes(data))
                        or original(data, grammar))
    doc.place_objects(provider, choice, [(30, 30), (40, 30), (50, 30), (60, 30)])
    # Whole maps start with the root c:0 header; template records are
    # parsed inside a synthetic c:1 wrapper.
    whole_map = [data for data in parsed if data[:4] == b"\0\0\0\0"]
    # The kernel gates' one parse of the staged bytes, reused by the roster.
    # A kernel that stages placements locally (RT5) re-spans the tree it
    # built and parses no whole map.
    assert whole_map == ([] if length_changes_local() else [doc._object_preview_bytes])


def test_a_refusal_after_valid_placements_matches_one_call_per_object(object_map, monkeypatch, tmp_path):
    from tededit.document import MapDocument
    raw = object_map[1]

    def attempt(one_per_call):
        path = tmp_path / f"refuse{one_per_call}.ted"
        path.write_bytes(raw)
        doc = MapDocument(path)
        provider = TemplateProvider(doc, NAMES)
        index, template = provider.resolve(next(c for c in provider.choices() if c.name == "PROP_A"))
        populate = kernel._modules().populate
        with monkeypatch.context() as m:
            if one_per_call:
                m.setattr(populate, "table_classes_have_records", lambda tree: False)
            ids = populate.allocate_ids([o.objectid for o in doc.objects], 3)
            ops = [kernel.ObjectOperation("place", oid, (30. + 10 * n, 30., 0., 0., 0., 0.), index, template)
                   for n, oid in enumerate(ids)]
            ops[2] = replace(ops[2], index=type(index)("another build", index.templates))
            with pytest.raises(kernel.WriteRefusal) as excinfo:
                doc._apply_objects(ops, "Place objects")
        assert doc.preview_bytes == raw
        return excinfo.value.error_class, str(excinfo.value)

    assert attempt(False) == attempt(True) == (
        "editor-build", "Template index differs from the E2-proven build")


def _place_ops(doc, values):
    provider = TemplateProvider(doc, NAMES)
    index, template = provider.resolve(next(c for c in provider.choices() if c.name == "PROP_A"))
    ids = kernel._modules().populate.allocate_ids([o.objectid for o in doc.objects], len(values))
    return [kernel.ObjectOperation("place", oid, value, index, template) for oid, value in zip(ids, values)]


def test_a_kernel_refusal_inside_a_batch_matches_one_call_per_object(object_map, monkeypatch, tmp_path):
    """The third job lies outside the heightfield: the kernel refuses it
    inside the shared call with the class and message a call of its own
    gives."""
    from tededit.document import MapDocument
    raw = object_map[1]

    def attempt(one_per_call):
        path = tmp_path / f"outside{one_per_call}.ted"
        path.write_bytes(raw)
        doc = MapDocument(path)
        ops = _place_ops(doc, [(30., 30., 0., 0., 0., 0.), (40., 30., 0., 0., 0., 0.),
                               (1e6, 1e6, "terrain", 0., 0., 0.)])
        populate = kernel._modules().populate
        calls = []
        with monkeypatch.context() as m:
            if one_per_call:
                m.setattr(populate, "table_classes_have_records", lambda tree: False)
            synthesize = populate.synthesize
            m.setattr(populate, "synthesize", lambda *a, **k: calls.append(len(a[1])) or synthesize(*a, **k))
            with pytest.raises(populate.PopulateRefusal) as excinfo:
                doc._apply_objects(ops, "Place objects")
        assert doc.preview_bytes == raw
        return excinfo.value.error_class, str(excinfo.value), calls

    batched, single = attempt(False), attempt(True)
    assert batched[:2] == single[:2] and batched[0] == "position-outside-terrain"
    assert (batched[2], single[2]) == ([3], [1, 1, 1])


def test_edits_and_placements_of_one_call_stage_in_order(object_map, monkeypatch, tmp_path):
    """One call mixing families groups as move | place, place | delete."""
    from tededit.document import MapDocument
    raw = object_map[1]

    def attempt(one_per_call):
        path = tmp_path / f"mixed{one_per_call}.ted"
        path.write_bytes(raw)
        doc = MapDocument(path)
        ops = ([kernel.ObjectOperation("move", 11, (30., 40., 0.))]
               + _place_ops(doc, [(30., 30., 0., 0., 0., 0.), (40., 30., 0., 0., 0., 0.)])
               + [kernel.ObjectOperation("delete", 12)])
        ops = [replace(op, batch=7) for op in ops]
        assert [[op.kind for op in group] for group in kernel._object_groups(ops)] == [
            ["move"], ["place", "place"], ["delete"]]
        with monkeypatch.context() as m:
            if one_per_call:
                m.setattr(kernel._modules().populate, "table_classes_have_records", lambda tree: False)
            doc._apply_objects(ops, "Mixed")
        return doc.preview_bytes, doc.objects

    assert attempt(False) == attempt(True)
