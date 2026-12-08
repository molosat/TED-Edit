"""Memberships against a moving roster (P8-K1, P8-D3, Review Focus 1): open,
delete, id reuse, Replace type, transforms, recovery and save failures."""

import hashlib

import pytest

from tededit import kernel, object_layers, object_ops, sidecar as sidecars
from tededit.document import MapDocument
from tededit.object_layers import Group, UserLayer
from tededit.templates import TemplateChoice
from editing_helpers import fake_provider, layered, object_map, retype_provider
from test_document_paths import fail_after_install
from test_map_transform import transform_map  # noqa: F401
from test_document_save import make_map  # noqa: F401

UNPROVEN = "group and layer entries could not be proven against this map"
HELD = "held group and layer entries kept but not used"


def used(layer):
    return layer.members


def held_ids(item):
    import json
    return sorted(json.loads(t)["id"] if isinstance(json.loads(t), dict) else json.loads(t) for t in item.held)


@pytest.fixture
def saved(tmp_path):
    """object_map() saved under tmp_path and reopened from there."""
    path = tmp_path / "objects.ted"
    path.write_bytes(object_map().original_bytes)
    return MapDocument.open(path)


def place_one(doc, x=300.0):
    """One new PROP_A at (x, 300): the kernel gives it the highest id + 1."""
    crc = kernel.import_kernel_module("crc").eaw_crc32("PROP_A")
    return doc.place_objects(fake_provider(doc), TemplateChoice("PROP_A", "map", crc), [(x, 300.0)])


def delete_as_older_editor(doc: MapDocument) -> None:
    # Older editors could delete a locked record without its membership metadata.
    assert doc._apply_objects([kernel.ObjectOperation("delete", 16)], "Delete old record")


def test_open_holds_entries_naming_missing_objects(saved):
    layered(saved, groups=(Group("G", (11, 12, 99)),))
    saved.save()
    doc = MapDocument.open(saved.path)
    assert doc.sidecar.groups[0].members == (11, 12) and held_ids(doc.sidecar.groups[0]) == [99]
    assert any(UNPROVEN in m for m in doc.sidecar_messages) and not doc.dirty


def test_delete_prunes_in_the_same_entry_and_undo_restores():
    doc = object_map()
    layered(doc, groups=(Group("G", (15, 16)),), layers=(UserLayer("L", (16,)),))
    labels = doc.history.labels
    assert doc.delete_objects((16,))
    assert doc.history.labels == (*labels, "Delete objects")
    assert doc.sidecar.groups == () and doc.sidecar.layers == (UserLayer("L", ()),)
    assert doc.undo()
    assert doc.sidecar.groups == (Group("G", (15, 16)),) and doc.sidecar.layers == (UserLayer("L", (16,)),)
    assert 16 in {o.objectid for o in doc.objects}


def test_a_reused_id_never_inherits_a_membership():
    doc = object_map()
    layered(doc, layers=(UserLayer("L", (16,), locked=True),))
    delete_as_older_editor(doc)
    assert place_one(doc) == [16]
    assert object_layers.layer_of(doc.sidecar, 16) is None
    assert object_ops.locked_ids(doc) == set()


def test_replace_type_moves_memberships_before_the_delete():
    doc = object_map()
    layered(doc, groups=(Group("G", (11, 12)),), layers=(UserLayer("L", (13,), locked=True),))
    labels = doc.history.labels
    result = doc.replace_type((11, 12, 13), retype_provider(doc), TemplateChoice("PROP_C", "index"))
    new = result.mapping
    assert doc.history.labels == (*labels, "Replace type")
    assert doc.sidecar.groups == (Group("G", (new[11], new[12])),)
    assert doc.sidecar.layers == (UserLayer("L", (new[13],), locked=True),)
    assert doc.undo()
    assert doc.sidecar.groups == (Group("G", (11, 12)),)
    assert doc.sidecar.layers == (UserLayer("L", (13,), locked=True),)


def test_transform_prunes_deleted_objects(transform_map):
    doc, _ = transform_map
    layered(doc, layers=(UserLayer("L", (12, 11)),), groups=(Group("G", (11, 12)),))
    assert doc.rotate_map(90.) == [12]
    assert doc.sidecar.layers == (UserLayer("L", (11,)),) and doc.sidecar.groups == ()
    assert doc.undo()
    assert doc.sidecar.layers == (UserLayer("L", (12, 11)),)


@pytest.mark.parametrize("flag", ["locked", "hidden"])
def test_a_transform_never_removes_a_locked_or_hidden_object(transform_map, flag):
    # Map transforms move locked objects with the map, but one that would
    # leave the map is a bulk deletion: refused before anything changes.
    doc, _ = transform_map
    layered(doc, layers=(UserLayer("L", (12, 11), **{flag: True}),))
    labels, raw = doc.history.labels, doc.preview_bytes
    with pytest.raises(kernel.WriteRefusal) as refused:
        doc.rotate_map(90.)
    assert refused.value.error_class == "protected-objects"
    assert doc.history.labels == labels and doc.preview_bytes == raw
    layered(doc, layers=(UserLayer("L", (11,), **{flag: True}),))
    assert doc.rotate_map(90.) == [12]           # an unprotected object may leave
    assert object_ops.protected_ids(doc) == {11}


def test_recovery_holds_entries_naming_missing_objects(saved):
    data = saved.original_bytes
    value = sidecars.to_json(sidecars.Sidecar(layers=(UserLayer("L", (11, 99)),)), roster=saved.objects)
    doc = MapDocument.recover(data, saved.path, map_sidecar=value,
                              map_sidecar_sha256=hashlib.sha256(data).hexdigest())
    assert doc.sidecar.layers[0].members == (11,) and held_ids(doc.sidecar.layers[0]) == [99]
    assert any(UNPROVEN in m for m in doc.sidecar_messages)


@pytest.mark.parametrize("metadata", ["wrong-digest", None])
def test_recovery_activates_no_membership_its_metadata_does_not_prove(saved, metadata):
    """The digest gate runs before anything is used: the autosaved sidecar
    proves its members only when the metadata names the recovered bytes."""
    data = saved.original_bytes
    value = sidecars.to_json(sidecars.Sidecar(layers=(UserLayer("L", (11, 12), locked=True),),
                                              groups=(Group("G", (13, 14)),)), roster=saved.objects)
    doc = MapDocument.recover(data, saved.path, map_sidecar=value, map_sidecar_sha256=metadata)
    assert object_ops.locked_ids(doc) == set() and doc.sidecar.groups == ()
    assert doc.sidecar.layers[0].members == () and held_ids(doc.sidecar.layers[0]) == [11, 12]
    assert any(HELD in m for m in doc.sidecar_messages)
    proven = MapDocument.recover(data, saved.path, map_sidecar=value,
                                 map_sidecar_sha256=hashlib.sha256(data).hexdigest())
    assert object_ops.locked_ids(proven) == {11, 12} and proven.sidecar.groups == (Group("G", (13, 14)),)


def test_recovery_never_trusts_a_membership_of_a_reused_id(saved):
    """The disk sidecar names 16 locked; the autosaved bytes deleted 16 and
    placed a new object that took its id. Without the autosave's own
    sidecar, the disk entry is not proven for the recovered 16."""
    layered(saved, layers=(UserLayer("L", (16, 11), locked=True),))
    saved.save()
    delete_as_older_editor(saved)
    assert place_one(saved) == [16]
    data = saved.autosave_job()()
    doc = MapDocument.recover(data, saved.path)
    assert object_ops.locked_ids(doc) == set()
    assert doc.sidecar.layers[0].members == () and held_ids(doc.sidecar.layers[0]) == [11, 16]
    # The autosave's own sidecar (written against these bytes) is proof.
    proven = MapDocument.recover(data, saved.path, map_sidecar=sidecars.to_json(saved.sidecar, roster=saved.objects),
                                 map_sidecar_sha256=hashlib.sha256(data).hexdigest())
    assert proven.sidecar.layers == (UserLayer("L", (11,), locked=True),)


def same_place_replacement(doc):
    """Delete 16 and place one of its type where it was: the kernel gives
    the new object id 16 again, at the same x, y and of the same type."""
    old = doc.object(16)
    crc = kernel.import_kernel_module("crc").eaw_crc32
    name = next(n for n in ("PROP_A", "PROP_B") if crc(n) == old.type_crc)
    delete_as_older_editor(doc)
    assert doc.place_objects(fake_provider(doc), TemplateChoice(name, "map", old.type_crc),
                             [old.position[:2]]) == [16]
    new = doc.object(16)
    assert (new.type_crc, new.position[:2]) == (old.type_crc, old.position[:2])
    proof_tells_apart(old, new)
    return old, new


def proof_tells_apart(old, new):
    """Full-record identity on its own, before any holding step: a member
    written beside ``old`` is used for ``old`` and held for ``new`` when
    nothing but its proof decides (no map digest, no recovery trust)."""
    import json
    assert object_layers.record_proof(old) != object_layers.record_proof(new)
    value = sidecars.Sidecar(layers=(UserLayer("L", (16,), locked=True),), groups=(Group("G", (16, 11)),))
    read, _ = sidecars.from_json(json.loads(json.dumps(sidecars.to_json(value, roster=[old, ELEVEN]))))
    kept, unproven, _ = object_layers.check(read, [old, ELEVEN])
    assert kept.layers[0].members == (16,) and kept.groups[0].members == (16, 11) and unproven == 0
    kept, unproven, _ = object_layers.check(read, [new, ELEVEN])
    assert kept.layers[0].members == () and kept.groups == () and unproven == 2


ELEVEN = object_map().object(11)


def test_recovery_never_lends_a_lock_to_a_replacement_at_the_same_place(saved):
    """a replacement with the same id, type and x, y passed
    the old proof. The disk sidecar's member is held, never used."""
    layered(saved, layers=(UserLayer("L", (16,), locked=True),))
    saved.save()
    same_place_replacement(saved)
    data = saved.autosave_job()()
    doc = MapDocument.recover(data, saved.path)
    assert object_ops.locked_ids(doc) == set()


def test_an_object_changed_outside_keeps_no_membership(saved, tmp_path):
    """The map changed without its sidecar (another tool): a member whose
    object kept its id, type and x, y but not its record is held; the
    unchanged members stay."""
    layered(saved, layers=(UserLayer("L", (16, 11), locked=True),))
    saved.save()
    other = tmp_path / "other.ted"
    other.write_bytes(saved.path.read_bytes())
    elsewhere = MapDocument.open(other)
    assert elsewhere.rotate_object(16, elsewhere.object(16).rotation[2] + 30.0)
    elsewhere.save()
    saved.path.write_bytes(other.read_bytes())
    doc = MapDocument.open(saved.path)
    assert object_ops.locked_ids(doc) == {11}
    assert held_ids(doc.sidecar.layers[0]) == [16]
    assert any(UNPROVEN in m for m in doc.sidecar_messages)


def test_failed_final_write_never_lends_a_membership_to_a_reused_id(saved, monkeypatch):
    layered(saved, layers=(UserLayer("L", (16,), locked=True),))
    saved.save()
    delete_as_older_editor(saved)
    assert place_one(saved) == [16]
    fail_after_install(monkeypatch)
    result = saved.save()
    assert result.sidecar_error
    monkeypatch.undo()
    doc = MapDocument.open(saved.path)
    assert object_ops.locked_ids(doc) == set()
    assert doc.sidecar.layers[0].members == () and held_ids(doc.sidecar.layers[0]) == [16]
    assert any(HELD in m for m in doc.sidecar_messages)


def test_failed_final_write_never_lends_a_lock_to_a_replacement_at_the_same_place(saved, monkeypatch):
    """install succeeds, the final write fails, the
    replacement has the same id, type and x, y. Phase 1 held the file's
    members before the install."""
    layered(saved, layers=(UserLayer("L", (16, 11), locked=True),))
    saved.save()
    same_place_replacement(saved)
    fail_after_install(monkeypatch)
    assert saved.save().sidecar_error
    monkeypatch.undo()
    doc = MapDocument.open(saved.path)
    assert object_ops.locked_ids(doc) == set()


def test_a_moved_member_keeps_its_membership_through_save_and_reopen(saved):
    layered(saved, groups=(Group("G", (11, 12)),))
    saved.save()
    saved.move_objects({11: (200.0, 200.0)})
    saved.save()
    doc = MapDocument.open(saved.path)
    assert doc.sidecar.groups == (Group("G", (11, 12)),) and doc.sidecar_messages == ()


def test_sidecar_only_change_is_dirty_and_saved_alone(saved):
    stat = saved.path.stat()
    raw = saved.path.read_bytes()
    layered(saved, layers=(UserLayer("L", (12,), hidden=True),))
    assert saved.dirty and saved.sidecar_dirty and not saved.map_dirty
    saved.save()
    assert not saved.dirty
    assert saved.path.read_bytes() == raw and saved.path.stat().st_mtime_ns == stat.st_mtime_ns
    assert MapDocument.open(saved.path).sidecar.layers == (UserLayer("L", (12,), hidden=True),)


def test_a_map_save_with_members_refuses_over_a_sidecar_changed_elsewhere(saved):
    """Phase 3 rewrites a sidecar with members after every install, so the
    changed-on-disk guard (SidecarBaseline) runs before the install."""
    from tededit.document import SaveRefused
    layered(saved, groups=(Group("G", (11, 12)),))
    saved.save()
    path = sidecars.path_for(saved.path)
    path.write_text(path.read_text(encoding="utf-8").replace('"G"', '"Elsewhere"'), encoding="utf-8")
    raw = saved.path.read_bytes()
    saved.move_objects({11: (200.0, 200.0)})
    with pytest.raises(SaveRefused) as refused:
        saved.save()
    assert refused.value.error_class == "sidecar-changed" and saved.path.read_bytes() == raw


UNREADABLE_SECTIONS = {
    "groups-newer": ("groups", {"format": 99, "items": [{"future": True}]}),
    "groups-unreadable": ("groups", {"format": 1, "items": "not a list"}),
    "layers-newer": ("layers", {"format": 99, "items": []}),
    "layers-unreadable": ("layers", {"format": 1, "items": [], "colour": "red"}),
}


def with_section(doc, case):
    """``doc``'s sidecar file holding one section this build cannot read."""
    import json
    key, value = UNREADABLE_SECTIONS[case]
    sidecars.path_for(doc.path).write_text(json.dumps({"format": 1, "protect": [], key: value}),
                                           encoding="utf-8")
    return key


@pytest.mark.parametrize("case", UNREADABLE_SECTIONS)
def test_save_as_over_a_map_with_an_unreadable_groups_or_layers_section_is_refused(tmp_path, case):
    """phase 1 refused a foreign unreadable paths section
    only. Every registered section is covered, before the map is touched."""
    from tededit.document import SaveRefused
    (tmp_path / "x").mkdir()
    (tmp_path / "y").mkdir()
    x = tmp_path / "x" / "objects.ted"
    x.write_bytes(object_map().original_bytes)
    x_doc = MapDocument.open(x)
    with_section(x_doc, case)
    before, side = x.read_bytes(), sidecars.path_for(x).read_bytes()
    y_path = tmp_path / "y" / "objects.ted"
    y_path.write_bytes(object_map().original_bytes)
    y = MapDocument.open(y_path)
    y.move_objects({11: (200.0, 200.0)})
    with pytest.raises(SaveRefused) as refused:
        y.save(x)
    assert refused.value.error_class == "sidecar-foreign"
    assert x.read_bytes() == before and sidecars.path_for(x).read_bytes() == side
    with pytest.raises(SaveRefused) as refused:
        MapDocument.open(y_path).save_copy(x)        # an unchanged copy too
    assert refused.value.error_class == "sidecar-foreign" and x.read_bytes() == before


@pytest.mark.parametrize("case", UNREADABLE_SECTIONS)
def test_an_unreadable_section_beside_bound_data_refuses_a_map_save(saved, case):
    """Own map: a section this build cannot read sits beside a map save, and
    the document holds bound data (members): refused, as path records are."""
    from tededit.document import SaveRefused
    key = with_section(saved, case)
    doc = MapDocument.open(saved.path)
    other = "layers" if key == "groups" else "groups"
    if other == "groups":
        layered(doc, groups=(Group("G", (11, 12)),))
    else:
        layered(doc, layers=(UserLayer("L", (11,)),))
    doc.save()                                          # sidecar only: the map file is not installed
    side = sidecars.path_for(saved.path).read_bytes()
    raw = saved.path.read_bytes()
    doc.move_objects({13: (200.0, 200.0)})
    with pytest.raises(SaveRefused) as refused:
        doc.save()
    assert refused.value.error_class == "sidecar-newer"
    assert saved.path.read_bytes() == raw and sidecars.path_for(saved.path).read_bytes() == side


@pytest.mark.parametrize("case", UNREADABLE_SECTIONS)
def test_an_unreadable_groups_or_layers_section_refuses_moving_transforms(transform_map, case):
    doc, _ = transform_map
    with_section(doc, case)
    doc = MapDocument.open(doc.path)
    for transform in (lambda: doc.shift_map(3, 0), lambda: doc.rotate_map(90.0)):
        with pytest.raises(kernel.WriteRefusal) as refused:
            transform()
        assert refused.value.error_class == "sidecar-unreadable"


def test_every_versioned_section_is_registered():
    """A section gets the shared rules by registering: paths, groups,
    layers, the reference image and bookmarks are all there, each with its
    reader, binding and hardening."""
    assert list(sidecars.SECTIONS) == ["paths", "groups", "layers", "reference", "bookmarks"]
    for section in sidecars.SECTIONS.values():
        assert callable(section.read) and callable(section.bound) and callable(section.harden)


def probe_section(monkeypatch, *, readable, bound=False):
    """Register a section ``probe`` (the document callers must take it from
    the registry): its calls are recorded."""
    calls = []

    def read(data, context):
        calls.append("read")
        if readable:
            return {}
        context["reasons"].append("probe kept")
        return None

    def harden(sidecar, reason):
        calls.append(("harden", reason))
        return sidecar
    monkeypatch.setitem(sidecars.SECTIONS, "probe",
                        sidecars.Section("probe", read, lambda sidecar: bound, harden))
    return calls


def with_probe(path):
    import json
    sidecars.path_for(path).write_text(json.dumps({"format": 1, "protect": [], "probe": {"format": 9}}),
                                       encoding="utf-8")


def test_the_document_takes_its_section_rules_from_the_registry(tmp_path, transform_map, monkeypatch):
    """the document callers, not only the registry's shape.
    An unregistered unknown key is kept and refuses nothing; registered and
    unreadable, it refuses Save As over its map and the moving transforms;
    registered and bound, recovery and a map save harden it."""
    from tededit.document import SaveRefused
    (tmp_path / "x").mkdir()
    (tmp_path / "y").mkdir()
    x = tmp_path / "x" / "objects.ted"
    x.write_bytes(object_map().original_bytes)
    with_probe(x)
    y_path = tmp_path / "y" / "objects.ted"
    y_path.write_bytes(object_map().original_bytes)

    def save_as():
        y = MapDocument.open(y_path)
        y.move_objects({11: (200.0, 200.0)})
        return y.save(x)
    doc, _ = transform_map
    with_probe(doc.path)
    assert save_as()                                     # not registered: an unknown key, kept
    with_probe(x)
    assert MapDocument.open(doc.path).shift_map(3, 0)
    calls = probe_section(monkeypatch, readable=False)
    with pytest.raises(SaveRefused) as refused:
        save_as()
    assert refused.value.error_class == "sidecar-foreign" and "read" in calls
    with_probe(doc.path)
    with pytest.raises(kernel.WriteRefusal) as refused:
        MapDocument.open(doc.path).rotate_map(90.0)
    assert refused.value.error_class == "sidecar-unreadable"
    calls = probe_section(monkeypatch, readable=True, bound=True)
    with_probe(x)
    data = x.read_bytes()
    MapDocument.recover(data, x)                          # no metadata: the disk sidecar is hardened
    assert any(call[0] == "harden" for call in calls if isinstance(call, tuple))
    calls.clear()
    opened = MapDocument.open(x)
    assert opened.move_objects({11: (230.0, 230.0)})   # (Save As above left 11 at 200, 200)
    assert opened.save().written                          # phase 1 hardens the file's bound data
    assert any(call[0] == "harden" for call in calls if isinstance(call, tuple))


def changed_outside(saved, tmp_path):
    """L (16, 11) locked; another tool turns 16 and saves the map without
    its sidecar: reopened, 16 is held and 11 stays locked."""
    from dataclasses import replace as _replace  # noqa: F401
    layered(saved, layers=(UserLayer("L", (16, 11), locked=True),))
    saved.save()
    other = tmp_path / "other.ted"
    other.write_bytes(saved.path.read_bytes())
    elsewhere = MapDocument.open(other)
    assert elsewhere.rotate_object(16, elsewhere.object(16).rotation[2] + 30.0)
    elsewhere.save()
    saved.path.write_bytes(other.read_bytes())
    doc = MapDocument.open(saved.path)
    assert object_ops.locked_ids(doc) == {11} and held_ids(doc.sidecar.layers[0]) == [16]
    return doc


@pytest.mark.parametrize("save", ["sidecar only", "map", "recovery"])
def test_a_held_member_stays_held_through_later_writes(saved, tmp_path, save):
    """Adversarial pass: a held member written back as a plain member was
    used again once a later write named the new map's digest (or recovery
    trusted the autosave)."""
    from dataclasses import replace
    doc = changed_outside(saved, tmp_path)
    if save == "sidecar only":
        layer = doc.sidecar.layers[0]
        layered(doc, layers=(replace(layer, hidden=True),))
    else:
        doc.move_objects({13: (200.0, 200.0)})
    if save == "recovery":
        data = doc.autosave_job()()
        again = MapDocument.recover(data, saved.path, map_sidecar=sidecars.to_json(doc.sidecar, roster=doc.objects),
                                    map_sidecar_sha256=hashlib.sha256(data).hexdigest())
    else:
        doc.save()
        again = MapDocument.open(saved.path)
    assert object_ops.locked_ids(again) == {11}
    assert held_ids(again.sidecar.layers[0]) == [16] and any(HELD in m for m in again.sidecar_messages)


def test_a_held_member_never_claims_its_object_from_another_layer(saved, tmp_path):
    from dataclasses import replace
    doc = changed_outside(saved, tmp_path)
    layered(doc, layers=(doc.sidecar.layers[0], UserLayer("M", (16, 12), hidden=True)))
    doc.save()
    again = MapDocument.open(saved.path)
    assert [layer.name for layer in again.sidecar.layers] == ["L", "M"]
    assert object_ops.protected_ids(again) == {11, 12, 16} and object_ops.locked_ids(again) == {11}


def conflicting(saved, key):
    """The saved map's sidecar written by hand with two items naming 16 (the
    second rejected as conflicting, kept unused), bound to the map's bytes."""
    import json
    proof = {oid: object_layers.record_proof(saved.object(oid)) for oid in (11, 12, 16)}
    member = {oid: {"id": oid, "proof": proof[oid]} for oid in proof}
    if key == "layers":
        items = [{"name": "A", "members": [member[16]], "hidden": False, "locked": False},
                 {"name": "B", "members": [member[16]], "hidden": False, "locked": True}]
    else:
        items = [{"name": "A", "members": [member[16], member[11]]},
                 {"name": "B", "members": [member[16], member[12]]}]
    digest = hashlib.sha256(saved.path.read_bytes()).hexdigest()
    sidecars.path_for(saved.path).write_text(json.dumps(
        {"format": 1, "protect": [], key: {"format": 1, "items": items, "map": digest}}), encoding="utf-8")
    doc = MapDocument.open(saved.path)
    assert len(doc.sidecar.raw_members) == 1
    return doc


def names_16(doc, key):
    if key == "layers":
        return object_ops.locked_ids(doc) & {16}
    return {16} & {oid for g in doc.sidecar.groups for oid in g.members}


@pytest.mark.parametrize("key", ["layers", "groups"])
def test_a_conflicting_item_never_reaches_a_replacement_through_save_and_reopen(saved, key):
    """B (16 locked, or grouped) is unused because A claims
    16. Delete 16 and place a replacement where it was: A's 16 is pruned,
    and a later save under the new map's digest must not let B read again."""
    doc = conflicting(saved, key)
    same_place_replacement(doc)
    doc.save()
    again = MapDocument.open(saved.path)
    assert not names_16(again, key) and len(again.sidecar.raw_members) >= 1
    again.move_objects({13: (200.0, 200.0)})
    again.save()                                        # and again
    assert not names_16(MapDocument.open(saved.path), key)


@pytest.mark.parametrize("key", ["layers", "groups"])
def test_a_conflicting_item_never_reaches_a_replacement_through_repeated_recovery(saved, key):
    doc = conflicting(saved, key)
    same_place_replacement(doc)
    for _ in range(3):                                  # autosave, recover (proven), autosave again
        data = doc.autosave_job()()
        doc = MapDocument.recover(data, saved.path, map_sidecar=sidecars.to_json(doc.sidecar, roster=doc.objects),
                                  map_sidecar_sha256=hashlib.sha256(data).hexdigest())
        assert not names_16(doc, key)
    doc.save()
    assert not names_16(MapDocument.open(saved.path), key)


def test_recovery_binds_a_section_an_older_build_copied_to_its_own_bytes(saved):
    """Adversarial pass: an M4 session keeps groups and layers as unknown
    keys, deletes 16, places an object that takes id 16, and autosaves the
    sections unchanged beside proven metadata. Recovery trusted every
    member; the sections name the old bytes, so their own proofs decide."""
    import json
    layered(saved, layers=(UserLayer("L", (16, 11), locked=True),), groups=(Group("G", (16, 12)),))
    saved.save()
    copied = json.loads(sidecars.path_for(saved.path).read_text(encoding="utf-8"))
    delete_as_older_editor(saved)
    assert place_one(saved) == [16]
    data = saved.autosave_job()()
    doc = MapDocument.recover(data, saved.path, map_sidecar=copied,
                              map_sidecar_sha256=hashlib.sha256(data).hexdigest())
    assert object_ops.locked_ids(doc) == {11} and held_ids(doc.sidecar.layers[0]) == [16]
    assert all(16 not in g.members for g in doc.sidecar.groups)
    # The document's own autosave (proofs of these bytes) is used whole.
    own = MapDocument.recover(data, saved.path, map_sidecar=sidecars.to_json(doc.sidecar, roster=doc.objects),
                              map_sidecar_sha256=hashlib.sha256(data).hexdigest())
    assert object_ops.locked_ids(own) == {11}


def test_bound_data_beside_an_unreadable_section_is_guarded_and_held(saved):
    """Adversarial pass: an own save beside a sidecar with a section this
    build cannot read returned before the changed-on-disk guard and the
    hardening, though a readable section held bound members."""
    import json
    from tededit.document import SaveRefused
    doc = MapDocument.open(saved.path)                   # no sidecar yet
    data = {"format": 1, "protect": [], "paths": {"format": 99, "items": []},
            "layers": {"format": 1, "map": hashlib.sha256(saved.path.read_bytes()).hexdigest(), "items": [
                {"name": "L", "members": [{"id": 16, "proof": object_layers.record_proof(doc.object(16))}],
                 "hidden": False, "locked": True}]}}
    side = sidecars.path_for(saved.path)
    side.write_text(json.dumps(data), encoding="utf-8")  # written by another build after the open
    raw = saved.path.read_bytes()
    doc.move_objects({13: (200.0, 200.0)})
    with pytest.raises(SaveRefused) as refused:
        doc.save()
    assert refused.value.error_class == "sidecar-changed" and saved.path.read_bytes() == raw
    # Read by this document, its members pruned: the file's bound data is
    # held before the map is installed, the unreadable section kept.
    doc = MapDocument.open(saved.path)
    assert object_ops.locked_ids(doc) == {16}
    same_place_replacement(doc)                          # 16 again, its layer emptied by the delete
    assert not sidecars.bound(doc.sidecar)
    doc.save()
    written = json.loads(side.read_text(encoding="utf-8"))
    again = MapDocument.open(saved.path)
    assert object_ops.locked_ids(again) == set()          # the file's 16 was held, never lent
    assert written["paths"] == {"format": 99, "items": []}
