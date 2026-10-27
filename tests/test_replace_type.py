"""Phase 8 M3 verification criteria: Replace type in the document (P8-D3, P8-K3): one
"Replace type" entry that keeps position, rotation, owner, the team entry
and every field the new type holds, or refuses with nothing changed."""
import dataclasses
import os

os.environ["QT_QPA_PLATFORM"] = "offscreen"

import pytest

from tededit import cinematic, kernel, object_fields
from tededit import sidecar as sidecars
from tededit.document import MapDocument, REPLACE_TYPE, ReplaceResult
from tededit.templates import TemplateChoice
from editing_helpers import object_map, read_only_map, make_map, retype_provider  # noqa: F401

crc = kernel.import_kernel_module("crc").eaw_crc32
CARRIED = ("object.owner", "object.health", "object.enable_level", "object.render_flags",
           "object.spawns_garrisons", "object.ai_usable")
PROP_C = TemplateChoice("PROP_C", "index")
PROP_BARE = TemplateChoice("PROP_BARE", "index")


def state(doc):
    return (doc.preview_bytes, tuple((o.objectid, o.type_crc) for o in doc.objects),
            doc.history.labels, doc.dirty)


def test_replace_keeps_every_carried_field():
    doc = object_map()
    before = {o.objectid: o for o in doc.objects}
    data = doc.preview_bytes
    result = doc.replace_type((11, 12, 13), retype_provider(doc), PROP_C)
    assert isinstance(result, ReplaceResult)
    assert result.skipped_same == 0 and result.dropped == {}
    for old, new in result.mapping.items():
        source, made = before[old], doc.object(new)
        assert made.type_crc == crc("PROP_C")
        assert tuple(made.position) == tuple(source.position)
        assert tuple(made.rotation) == tuple(source.rotation)
        assert made.has_team_entry == source.has_team_entry
        for name in CARRIED:
            assert dict(made.fields).get(name) == dict(source.fields).get(name), name
    ids = {o.objectid for o in doc.objects}
    assert not ids & {11, 12, 13}
    assert doc.history.labels == (REPLACE_TYPE,) == ("Replace type",)
    assert doc.undo()
    assert doc.preview_bytes == data
    assert {o.objectid for o in doc.objects} == set(before)


def test_replace_assigns_new_ids_and_maps_them():
    doc = object_map()
    old = {o.objectid for o in doc.objects}
    result = doc.replace_type((13, 11, 12), retype_provider(doc), PROP_C)
    assert list(result.mapping) == [13, 11, 12]
    assert not set(result.mapping.values()) & old
    assert len(set(result.mapping.values())) == 3


def test_objects_already_of_the_type_are_skipped():
    doc = object_map()
    provider = retype_provider(doc)
    result = doc.replace_type((11, 14), provider, TemplateChoice("PROP_B", "map", crc("PROP_B")))
    assert result.skipped_same == 1 and list(result.mapping) == [11]
    assert 14 in {o.objectid for o in doc.objects}
    other = object_map()
    with pytest.raises(kernel.WriteRefusal, match="already PROP_B"):
        other.replace_type((14,), retype_provider(other), TemplateChoice("PROP_B", "map", crc("PROP_B")))
    assert other.history.labels == () and not other.dirty


def test_owner_that_cannot_be_held_refuses_everything():
    doc = object_map()
    before = state(doc)
    with pytest.raises(kernel.WriteRefusal, match="cannot hold an owner"):
        doc.replace_type((11, 12, 13), retype_provider(doc), PROP_BARE)
    assert state(doc) == before


def test_team_entry_mismatch_refuses_everything(monkeypatch):
    doc = object_map()
    before = state(doc)
    roster = kernel.incremental_object_roster
    old = {o.objectid for o in doc.objects}

    def flipped(data, previous, operations):
        objects = roster(data, previous, operations)
        if any(op.kind == "place" for op in operations):
            first = next(o for o in objects if o.objectid not in old)
            objects = tuple(dataclasses.replace(o, has_team_entry=not o.has_team_entry)
                            if o is first else o for o in objects)
        return objects

    monkeypatch.setattr(kernel, "incremental_object_roster", flipped)
    with pytest.raises(kernel.WriteRefusal, match="team entry"):
        doc.replace_type((11, 12, 13), retype_provider(doc), PROP_C)
    assert state(doc) == before


def test_unreadable_marker_hint_refuses_before_staging(monkeypatch):
    doc = object_map()
    provider = retype_provider(doc)
    before = state(doc)
    read = doc.marker_hint

    def hint(objectid):
        if objectid == 12:
            raise ValueError("garbled leaf")
        return read(objectid)

    calls = []
    monkeypatch.setattr(doc, "marker_hint", hint)
    monkeypatch.setattr(kernel, "stage_object_operations", lambda *a: calls.append(a))
    with pytest.raises(kernel.WriteRefusal, match="OBJECTID 12: cannot read the Marker Hint"):
        doc.replace_type((11, 12, 13), provider, PROP_C)
    assert calls == []
    assert state(doc) == before


def test_optional_fields_dropped_are_counted(monkeypatch):
    doc = object_map()
    gate = object_fields.field_gate

    def refusing(field, document, ids, **kw):
        if field.key == "health" and not set(ids) & {11, 12, 13, 14, 15, 16}:
            return False, "no health"
        return gate(field, document, ids, **kw)

    # PROP_C's own health is 100 %: a value the new record already holds is
    # kept without a write, so the sources differ from it first.
    doc.set_object_fields((11, 12, 13), "health", 50)
    monkeypatch.setattr(object_fields, "field_gate", refusing)
    before = {o.objectid: dict(o.fields) for o in doc.objects}
    result = doc.replace_type((11, 12, 13), retype_provider(doc), PROP_C)
    assert result.dropped == {"Initial Health": 3}
    for old, new in result.mapping.items():
        assert dict(doc.object(new).fields)["object.owner"] == before[old]["object.owner"]


def test_kernel_refusal_mid_way_cancels(monkeypatch):
    doc = object_map()
    before = state(doc)
    apply = MapDocument._apply_objects
    calls = []

    def failing(self, operations, label):
        calls.append(label)
        if len(calls) == 3:
            raise kernel.WriteRefusal("test", "refused delete")
        return apply(self, operations, label)

    monkeypatch.setattr(MapDocument, "_apply_objects", failing)
    with pytest.raises(kernel.WriteRefusal, match="refused delete"):
        doc.replace_type((11, 12, 13), retype_provider(doc), PROP_C)
    assert len(calls) == 3
    assert state(doc) == before


def test_sidecar_memberships_move_in_the_same_entry(monkeypatch):
    doc = object_map()
    original = doc.sidecar

    def remap(value, mapping):
        return dataclasses.replace(value, extra=(("groups", str(sorted(mapping.values()))),))

    monkeypatch.setattr(sidecars, "remap_objects", remap)
    result = doc.replace_type((11, 12), retype_provider(doc), PROP_C)
    assert doc.sidecar.extra == (("groups", str(sorted(result.mapping.values()))),)
    assert doc.history.labels == ("Replace type",)
    doc.undo()
    assert doc.sidecar == original
    assert {11, 12} <= {o.objectid for o in doc.objects}


def test_remap_objects_is_identity_in_m3():
    value = sidecars.Sidecar(protect=(sidecars.ProtectRegion("a", ((0, 0), (10, 0), (0, 10))),),
                             extra=(("later", "[1, 2]"),))
    assert sidecars.remap_objects(value, {1: 2}) == value


def test_linked_keys_counts_camera_and_target_links():
    doc = cinematic.CinematicDocument.new()
    for slot, frame, objectid in ((0, 10, 11), (0, 20, 99), (1, 10, 12)):
        index = doc.add_key(slot, frame)
        doc.link_key(slot, index, objectid, (0., 0., 0.), 0.)
    assert cinematic.linked_keys(doc, {11, 12}) == 2
    assert cinematic.linked_keys(doc, {99}) == 1
    assert cinematic.linked_keys(None, {11}) == 0


def test_replace_on_space_and_read_only_maps(read_only_map):
    space = object_map("space")
    # Owner is not writable on space maps: an owner the new record already
    # holds (PROP_C's is 0) is kept; any other refuses with nothing changed.
    before = state(space)
    with pytest.raises(kernel.WriteRefusal, match="cannot hold an owner"):
        space.replace_type((11, 12), retype_provider(space), PROP_C)
    assert state(space) == before
    result = space.replace_type((11, 13), retype_provider(space), PROP_C)
    assert len(result.mapping) == 2 and space.history.labels == ("Replace type",)
    for new in result.mapping.values():
        assert dict(space.object(new).fields)["object.owner"] == 0
    doc = read_only_map
    ids = tuple(o.objectid for o in doc.objects)[:1] or (1,)
    with pytest.raises(kernel.WriteRefusal):
        doc.replace_type(ids, retype_provider(doc), PROP_C)


def test_open_stroke_and_unknown_ids_refuse():
    doc = object_map()
    with pytest.raises(kernel.WriteRefusal):
        doc.replace_type((11, 404), retype_provider(doc), PROP_C)
    with pytest.raises(kernel.WriteRefusal):
        doc.replace_type((11, 11), retype_provider(doc), PROP_C)
    doc.begin_stroke("Raise")
    with pytest.raises(kernel.WriteRefusal, match="Finish the stroke"):
        doc.replace_type((11,), retype_provider(doc), PROP_C)
    doc.history.cancel_stroke()
    assert doc.history.labels == () and not doc.dirty


# Review fixes: a "map" To choice copies the lowest-id object of the To type,
# so its own Marker Hint, Starting Object and owner must not reach objects
# that had none, and a Starting Object is checked against the carried owner.

PROP_B_MAP = TemplateChoice("PROP_B", "map", crc("PROP_B"))


def pad_catalogue():
    """PROP_A and PROP_B are both pads; owner 0 (Rebel) and owner 1 (Empire)
    have different buildables."""
    from tededit import kernel as k
    from tededit.templates import XmlCatalogue
    parser = k.import_kernel_module("xml_tolerant")
    root, _ = parser.parse_bytes(b"""<Objects>
      <GroundBuildable Name="PROP_A"><Behavior>TACTICAL_BUILD_OBJECTS</Behavior>
        <Tactical_Buildable_Objects_Multiplayer>Empire, UC_E_Turret, Rebel, UC_R_Turret</Tactical_Buildable_Objects_Multiplayer>
      </GroundBuildable>
      <GroundBuildable Name="PROP_B"><Behavior>TACTICAL_BUILD_OBJECTS</Behavior>
        <Tactical_Buildable_Objects_Multiplayer>Empire, UC_E_Turret, Rebel, UC_R_Turret</Tactical_Buildable_Objects_Multiplayer>
      </GroundBuildable>
    </Objects>""")
    definitions = {child.attrib["Name"].upper(): child for child in root.children}
    return XmlCatalogue(definitions, ["Rebel", "Empire", "Neutral"], tuple(definitions), {"land": (), "space": ()})


def pad_crc(name):
    return kernel.import_kernel_module("ted_build_pads").type_crc(name)


def test_template_marker_hint_does_not_reach_objects_without_one():
    doc = object_map()
    doc.set_object_fields((14,), "marker_hint", "guard")     # 14 is the PROP_B template
    assert doc.marker_hint(11) is None
    result = doc.replace_type((11,), retype_provider(doc), PROP_B_MAP)
    assert doc.marker_hint(result.mapping[11]) in (None, "")
    assert doc.marker_hint(14) == "guard"
    assert doc.history.labels[-1] == REPLACE_TYPE and doc.undo()


def test_template_starting_object_does_not_reach_pads_without_one():
    from editing_helpers import pad_map
    doc = pad_map(pads=(11, 14))
    doc._apply_objects([kernel.ObjectOperation("starting_object", 14, (pad_crc("UC_E_Turret"),))], "setup")
    assert doc.starting_object(11) == 0
    provider = retype_provider(doc)
    provider.xml = pad_catalogue()
    result = doc.replace_type((11,), provider, PROP_B_MAP)
    assert doc.starting_object(result.mapping[11]) == 0


def test_starting_object_checked_against_the_carried_owner():
    from editing_helpers import pad_map
    doc = pad_map(pads=(11, 14))
    # 11 is Empire's (owner 1) with an Empire turret; the PROP_B template, 14, is Rebel's.
    doc.set_object_fields((11,), "owner", 1)
    doc.set_object_fields((14,), "owner", 0)
    doc._apply_objects([kernel.ObjectOperation("starting_object", 11, (pad_crc("UC_E_Turret"),))], "setup")
    provider = retype_provider(doc)
    provider.xml = pad_catalogue()
    result = doc.replace_type((11,), provider, PROP_B_MAP)
    new = result.mapping[11]
    assert result.dropped == {}
    assert doc.object(new).owner == 1
    assert doc.starting_object(new) == pad_crc("UC_E_Turret")


def test_a_source_without_an_owner_refuses_a_template_that_has_one():
    doc = object_map()
    doc.objects = tuple(dataclasses.replace(o, owner=None, fields=tuple(
        (k, v) for k, v in o.fields if k != "object.owner")) if o.objectid == 11 else o for o in doc.objects)
    before = (doc.preview_bytes, doc.history.labels)
    with pytest.raises(kernel.WriteRefusal, match="has no owner"):
        doc.replace_type((11,), retype_provider(doc), PROP_B_MAP)
    assert (doc.preview_bytes, doc.history.labels) == before


def test_replace_stages_exactly_three_times(monkeypatch):
    """The cost of Replace type is structural: one staging each for the
    place, the carried fields and the delete. More stagings fail here, without timing."""
    doc = object_map()
    stage = kernel.stage_object_operations
    calls = []

    def counted(*args, **kwargs):
        calls.append(len(args[1]) if len(args) > 1 else None)
        return stage(*args, **kwargs)
    monkeypatch.setattr(kernel, "stage_object_operations", counted)
    result = doc.replace_type((11, 12, 13), retype_provider(doc), PROP_C)
    assert len(result.mapping) == 3
    assert len(calls) == 3, calls
    assert doc.history.labels == (REPLACE_TYPE,)


def test_a_dropped_starting_object_clears_the_template_one():
    """The source's Starting Object is not buildable for its (carried) owner
    on the To type: it is dropped, and the template's own value must not stay
    on the new pad (review)."""
    from editing_helpers import pad_map
    from tededit.templates import XmlCatalogue
    parser = kernel.import_kernel_module("xml_tolerant")
    root, _ = parser.parse_bytes(b"""<Objects>
      <GroundBuildable Name="PROP_A"><Behavior>TACTICAL_BUILD_OBJECTS</Behavior>
        <Tactical_Buildable_Objects_Multiplayer>Empire, UC_E_Turret, Rebel, UC_R_Turret</Tactical_Buildable_Objects_Multiplayer>
      </GroundBuildable>
      <GroundBuildable Name="PROP_B"><Behavior>TACTICAL_BUILD_OBJECTS</Behavior>
        <Tactical_Buildable_Objects_Multiplayer>Rebel, UC_R_Turret</Tactical_Buildable_Objects_Multiplayer>
      </GroundBuildable>
    </Objects>""")
    definitions = {child.attrib["Name"].upper(): child for child in root.children}
    doc = pad_map(pads=(11, 14))
    doc.set_object_fields((11,), "owner", 1)
    doc.set_object_fields((14,), "owner", 0)
    doc._apply_objects([kernel.ObjectOperation("starting_object", 11, (pad_crc("UC_E_Turret"),)),
                        kernel.ObjectOperation("starting_object", 14, (pad_crc("UC_R_Turret"),))], "setup")
    provider = retype_provider(doc)
    provider.xml = XmlCatalogue(definitions, ["Rebel", "Empire", "Neutral"], tuple(definitions),
                                {"land": (), "space": ()})
    result = doc.replace_type((11,), provider, PROP_B_MAP)
    new = result.mapping[11]
    assert result.dropped == {"Starting Object": 1}
    assert doc.object(new).owner == 1
    assert doc.starting_object(new) == 0


def test_off_grid_objects_keep_their_exact_position(tmp_path):
    """Replace type never moves an object: one past the land edge keeps its
    position exactly (review: the commit helper clamped it to the edge)."""
    import numpy as np
    from editing_helpers import make_editable_map, selected_record
    doc = make_editable_map(tmp_path, np.zeros((33, 33), np.int16), objects=(
        selected_record(11, crc("PROP_A"), (-20, 200, 30), (0, 0, 0), 0),
        selected_record(12, crc("PROP_A"), (100, 100, 0), (0, 0, 0), 0)))
    result = doc.replace_type((11, 12), retype_provider(doc), PROP_C)
    assert tuple(doc.object(result.mapping[11]).position) == (-20.0, 200.0, 30.0)
    assert tuple(doc.object(result.mapping[12]).position) == (100.0, 100.0, 0.0)


def test_cannot_clear_refusal_stages_nothing(monkeypatch):
    """The To template's Starting Object cannot be cleared on a pad that had
    none: Replace type refuses before placing anything."""
    from editing_helpers import pad_map
    from tededit import document
    doc = pad_map(pads=(11, 14))
    doc._apply_objects([kernel.ObjectOperation("starting_object", 14, (pad_crc("UC_E_Turret"),))], "setup")
    assert doc.starting_object(11) == 0
    provider = retype_provider(doc)
    provider.xml = pad_catalogue()
    monkeypatch.setattr(document, "STARTING_OBJECT_WRITES_VERIFIED", False)
    stage = kernel.stage_object_operations
    calls = []

    def counted(*args, **kwargs):
        calls.append(args)
        return stage(*args, **kwargs)
    monkeypatch.setattr(kernel, "stage_object_operations", counted)
    before = state(doc)
    with pytest.raises(kernel.WriteRefusal, match="cannot be cleared"):
        doc.replace_type((11,), provider, PROP_B_MAP)
    assert calls == []
    assert state(doc) == before
