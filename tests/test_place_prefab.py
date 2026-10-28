"""Phase 8 M5 verification criteria: Place prefab in the document (Decision 15): one
"Place prefab" entry that places every object of the prefab, carries the
fields each type holds and counts the rest, or refuses with nothing
changed. Replace type shares the carried-field code (Carried, _carry)."""
import os

os.environ["QT_QPA_PLATFORM"] = "offscreen"

import numpy as np
import pytest

from tededit import kernel
from tededit.document import Carried, MapDocument, PrefabPlacement, PrefabResult
from tededit.templates import TemplateChoice
from editing_helpers import make_editable_map, object_map, retype_provider  # noqa: F401

crc = kernel.import_kernel_module("crc").eaw_crc32
PROP_C = TemplateChoice("PROP_C", "index")
PROP_BARE = TemplateChoice("PROP_BARE", "index")
CARRIED = ("object.owner", "object.health", "object.enable_level", "object.render_flags",
           "object.spawns_garrisons", "object.ai_usable")


def state(doc):
    return (doc.preview_bytes, tuple((o.objectid, o.type_crc) for o in doc.objects),
            doc.history.labels, doc.dirty)


def slope_map(tmp_path):
    heights = np.repeat((np.arange(33, dtype=np.int64) * 40)[None, :], 33, axis=0).astype(np.int16)
    return make_editable_map(tmp_path, heights)


def ground(doc, x, y):
    from tededit.terrain import sample_height
    return sample_height(doc.to_model().heights, x, y)


def owned():
    """Object 12 of object_map: owner 1 and every carried raw field."""
    return object_map().carried_values(12)


def placements(choice, points, carried, team_entry=None):
    return [PrefabPlacement(choice, x, y, z, (0.0, 0.0, 30.0), team_entry, carried) for x, y, z in points]


def test_replace_type_unchanged_after_the_refactor():
    doc = object_map()
    carried = doc.carried_values(11)
    assert isinstance(carried, Carried)
    values = dict(doc.object(11).fields)
    assert dict(carried.raw) == {name: values[name] for name in CARRIED if values.get(name) is not None}
    assert len(carried.raw) == 6
    assert carried.marker_hint == doc.marker_hint(11) and carried.starting_object == doc.starting_object(11)


def test_place_prefab_one_entry_with_fields(tmp_path):
    doc = slope_map(tmp_path)
    data, ids_before = doc.preview_bytes, {o.objectid for o in doc.objects}
    carried = owned()
    points = [(100.0, 200.0, 0.0), (300.0, 200.0, 0.0), (500.0, 400.0, 10.0)]
    result = doc.place_prefab(retype_provider(doc), placements(PROP_C, points, carried, team_entry=False))
    assert isinstance(result, PrefabResult)
    assert len(result.ids) == 3 and result.off_map == 0 and result.dropped == {}
    assert doc.history.labels == ("Place prefab",)
    raw = dict(carried.raw)
    assert raw["object.owner"] == 1
    for oid, (x, y, dz) in zip(result.ids, points):
        made = doc.object(oid)
        assert made.type_crc == crc("PROP_C") and not made.has_team_entry
        fields = dict(made.fields)
        assert fields["object.owner"] == raw["object.owner"] and fields["object.health"] == raw["object.health"]
        assert made.position[2] == pytest.approx(ground(doc, x, y) + dz, abs=1e-3)
        assert made.rotation[2] == pytest.approx(30.0)
    assert ground(doc, 500.0, 400.0) > ground(doc, 100.0, 200.0)
    assert doc.undo()
    assert doc.preview_bytes == data and {o.objectid for o in doc.objects} == ids_before


def test_dropped_fields_are_counted_not_refused(tmp_path):
    doc = slope_map(tmp_path)
    carried = Carried((("object.owner", 1),), None, None)
    result = doc.place_prefab(retype_provider(doc), placements(
        PROP_BARE, [(100.0, 100.0, 0.0), (200.0, 100.0, 0.0), (300.0, 100.0, 0.0)], carried))
    assert len(result.ids) == 3 and result.dropped == {"Player Owner": 3}
    assert all(dict(doc.object(oid).fields).get("object.owner") is None for oid in result.ids)


def test_off_map_placements_are_counted(tmp_path):
    doc = slope_map(tmp_path)
    provider = retype_provider(doc)
    carried = Carried((), None, None)
    result = doc.place_prefab(provider, placements(
        PROP_C, [(-50.0, 100.0, 0.0), (100.0, 100.0, 0.0), (200.0, 100.0, 0.0)], carried))
    assert len(result.ids) == 2 and result.off_map == 1
    before = state(doc)
    with pytest.raises(kernel.WriteRefusal, match="Every object of the prefab is off the map"):
        doc.place_prefab(provider, placements(PROP_C, [(-50.0, 100.0, 0.0), (100.0, 700.0, 0.0)], carried))
    assert state(doc) == before


def test_refusal_before_staging_changes_nothing(tmp_path, monkeypatch):
    doc = slope_map(tmp_path)
    provider = retype_provider(doc)
    resolve = provider.resolve
    asked = []

    def failing(choice):
        asked.append(choice)
        if len(asked) == 3:
            raise kernel.WriteRefusal("template", "no such template")
        return resolve(choice)

    monkeypatch.setattr(provider, "resolve", failing)
    staged = []
    stage = kernel.stage_object_operations
    monkeypatch.setattr(kernel, "stage_object_operations", lambda *a: staged.append(a) or stage(*a))
    carried = Carried((), None, None)
    choices = (PROP_C, PROP_BARE, TemplateChoice("INDEX_ONLY", "index"))
    items = [PrefabPlacement(c, 100.0 + 50 * n, 100.0, 0.0, (0.0, 0.0, 0.0), None, carried)
             for n, c in enumerate((*choices, PROP_C))]
    before = state(doc)
    with pytest.raises(kernel.WriteRefusal, match="no such template"):
        doc.place_prefab(provider, items)
    assert state(doc) == before and staged == []
    assert len(asked) == 3          # once per choice: the fourth placement reuses PROP_C's


def test_kernel_refusal_at_the_field_step_cancels(tmp_path, monkeypatch):
    doc = slope_map(tmp_path)
    provider = retype_provider(doc)
    before = state(doc)
    apply = MapDocument._apply_objects
    calls = []

    def failing(self, operations, label):
        calls.append(label)
        if len(calls) == 2:
            raise kernel.WriteRefusal("test", "refused fields")
        return apply(self, operations, label)

    monkeypatch.setattr(MapDocument, "_apply_objects", failing)
    with pytest.raises(kernel.WriteRefusal, match="refused fields"):
        doc.place_prefab(provider, placements(PROP_C, [(100.0, 100.0, 0.0), (200.0, 100.0, 0.0)], owned()))
    assert len(calls) == 2
    assert state(doc) == before


def test_space_prefab_keeps_z():
    doc = object_map("space")
    carried = Carried((), None, None)
    result = doc.place_prefab(retype_provider(doc), placements(
        PROP_C, [(10.0, 20.0, -35.0), (30.0, -20.0, 40.0)], carried))
    assert [doc.object(oid).position[2] for oid in result.ids] == pytest.approx([-35.0, 40.0])
    assert [tuple(doc.object(oid).position[:2]) for oid in result.ids] == [
        pytest.approx((10.0, 20.0)), pytest.approx((30.0, -20.0))]


def test_read_only_and_stroke_refuse(tmp_path):
    doc = slope_map(tmp_path)
    provider = retype_provider(doc)
    doc.begin_stroke("Raise")
    before = state(doc)
    with pytest.raises(kernel.WriteRefusal, match="Finish the stroke"):
        doc.place_prefab(provider, placements(PROP_C, [(100.0, 100.0, 0.0)], Carried((), None, None)))
    assert state(doc) == before
