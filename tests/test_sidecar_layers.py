"""The sidecar's groups and layers sections (X5, P8-D4): versioned, verbatim
when unreadable, and proven against the roster they were written beside."""

import json

import pytest

from tededit import object_layers, sidecar
from tededit.object_layers import AutoLayer, Group, UserLayer
from tededit.sidecar import ProtectRegion, Sidecar

SQUARE = ((100.0, 100.0), (300.0, 100.0), (300.0, 300.0), (100.0, 300.0))
FULL = Sidecar(protect=(ProtectRegion("R", SQUARE),),
               groups=(Group("Group 1", (11, 12)), Group("Group 2", (13, 14, 15))),
               layers=(UserLayer("Walls", (11,), hidden=True), UserLayer("Towers", (16, 13), locked=True, colour="#ff7700")),
               auto_layers=(AutoLayer("Other props", hidden=True),))


def round_trip(value, **kw):
    return sidecar.from_json(json.loads(json.dumps(sidecar.to_json(value, **kw))))


def test_round_trip_with_groups_and_layers():
    data = sidecar.to_json(FULL)
    assert data["format"] == 1 and data["groups"]["format"] == 1 and data["layers"]["format"] == 2
    assert round_trip(FULL) == (FULL, ())


def test_format_one_migrates_props_and_markers_and_assigns_colours() -> None:
    old = {"format": 1, "layers": {"format": 1,
           "items": [{"name": "First", "members": []}, {"name": "Second", "members": []}],
           "automatic": [{"name": "Props", "hidden": True, "locked": True},
                         {"name": "Gameplay markers", "locked": True}, {"name": "Units", "hidden": True}]}}
    migrated, messages = sidecar.from_json(old)
    assert not messages
    assert migrated.auto_layers == (*[AutoLayer(name, hidden=True, locked=True)
                                      for name in object_layers.PROP_CATEGORIES],
                                    AutoLayer("Markers", locked=True), AutoLayer("Units", hidden=True))
    assert migrated.layers[0].colour != migrated.layers[1].colour
    saved = sidecar.to_json(migrated)
    assert saved["layers"]["format"] == 2
    assert round_trip(migrated) == (migrated, ())


def test_format_two_holds_invalid_colours_and_legacy_names() -> None:
    layers = {"format": 2, "items": [{"name": "Invalid", "members": [], "colour": "blue"}],
              "automatic": [{"name": "Props", "hidden": True}]}
    value, messages = sidecar.from_json({"format": 1, "layers": layers})
    assert not value.layers and not value.auto_layers
    assert messages == ("2 unreadable layers kept but not used",)
    written = sidecar.to_json(value)["layers"]
    assert written["items"] == [held(layers["items"][0])]
    assert written["automatic"] == [held(layers["automatic"][0])]


def test_without_them_writes_what_m4_wrote():
    assert set(sidecar.to_json(Sidecar(protect=(ProtectRegion("R", SQUARE),)))) == {"format", "protect"}


@pytest.mark.parametrize("key", ["groups", "layers"])
def test_newer_sections_are_kept_verbatim(key):
    data = json.loads(json.dumps(sidecar.to_json(FULL)))
    version = getattr(object_layers, f"{key.upper()}_FORMAT") + 1
    original = {"format": version, "items": [{"x": 1}]}
    data[key] = original
    value, messages = sidecar.from_json(data)
    assert getattr(value, key) == () and object_layers.unreadable(value, key)
    assert len(messages) == 1 and f"{key} format {version}" in messages[0] and "kept but not used" in messages[0]
    other = "layers" if key == "groups" else "groups"
    assert getattr(value, other) == getattr(FULL, other) and value.protect == FULL.protect
    assert sidecar.to_json(value)[key] == original
    if key == "layers":
        assert value.auto_layers == ()


@pytest.mark.parametrize("value", [[1, 2], {"format": "1", "items": []}, {"format": 1, "items": {}},
                                   {"format": 1, "items": [], "colour": 3}])
def test_unreadable_sections_are_kept_verbatim(value):
    value_, messages = sidecar.from_json({"format": 1, "groups": value})
    assert object_layers.unreadable(value_, "groups") and value_.groups == ()
    assert messages == ("groups are not readable; kept but not used",)
    assert sidecar.to_json(value_)["groups"] == value


def test_bad_items_are_kept_verbatim_and_not_used():
    groups = [{"name": "ok", "members": [11, 12]},
              {"name": "letter", "members": [13, "a"]},
              {"name": "claimed", "members": [12, 14]},
              {"name": "one", "members": [15]},
              {"name": "extra", "members": [16, 17], "colour": "red"}]
    layers = [{"name": "Walls", "members": [11], "hidden": True, "locked": False},
              {"name": "walls", "members": [12], "hidden": False, "locked": False},
              {"name": "Twice", "members": [11], "hidden": False, "locked": False}]
    automatic = [{"name": "Props", "hidden": True, "locked": False},
                 {"name": "Vehicles", "hidden": True, "locked": False}]
    data = {"format": 1, "groups": {"format": 1, "items": groups},
            "layers": {"format": 1, "items": layers, "automatic": automatic}}
    value, messages = sidecar.from_json(data)
    assert value.groups == (Group("ok", (11, 12)),)
    assert value.layers == (UserLayer("Walls", (11,), hidden=True),)
    assert value.auto_layers == tuple(AutoLayer(name, hidden=True) for name in object_layers.PROP_CATEGORIES)
    assert messages == ("4 unreadable groups kept but not used", "3 unreadable layers kept but not used")
    written = sidecar.to_json(value)
    # Kept at their positions, written inactive ("held" added, otherwise as read).
    assert written["groups"]["items"] == [groups[0], *(held(g) for g in groups[1:])]
    assert written["layers"]["items"] == [{**layers[0], "colour": value.layers[0].colour}, *(held(la) for la in layers[1:])]
    assert written["layers"]["automatic"] == [*({**automatic[0], "name": name} for name in object_layers.PROP_CATEGORIES),
                                              held(automatic[1])]
    assert all(sidecar._partial(m) for m in messages)      # read as partial, not "ignored"
    again, _ = sidecar.from_json(json.loads(json.dumps(written)))
    assert again.groups == value.groups and again.layers == value.layers and again.auto_layers == value.auto_layers
    assert sidecar.to_json(again) == written                # held once, then as read


def held(item):
    return {**item, "held": object_layers.NOT_USED}


def _cycle(value, roster, digest, *, bound=True):
    """One write and read back, as a save and reopen does (the sections
    name ``digest``), or an autosave and recovery (``bound`` False: the
    autosave carries proofs only, recovery checks against ``digest``)."""
    data = json.loads(json.dumps(sidecar.to_json(value, roster=roster, map_digest=digest if bound else None)))
    again, _ = sidecar.from_json(data)
    return object_layers.check(again, roster, map_digest=digest)[0]


@pytest.mark.parametrize("key", ["layers", "groups"])
def test_a_conflicting_item_never_becomes_active_through_save_and_recovery(key):
    """the second, locked layer naming 16 is rejected as
    conflicting and kept raw. When the first layer's 16 is held (16 was
    replaced), a later write under a fresh map digest must not let the raw
    layer read again and lock the replacement. Groups the same."""
    old = [_obj(11, 7, 40.0, 60.0), _obj(12, 7, 50.0, 60.0), _obj(16, 9, 80.0, 60.0)]
    new = [*old[:2], _obj(16, 9, 80.0, 60.0, owner=3)]          # a replacement at the same place
    proof = {o.objectid: object_layers.record_proof(o) for o in old}
    member = [{"id": oid, "proof": proof[oid]} for oid in (16, 11)]
    if key == "layers":
        items = [{"name": "A", "members": [member[0]], "hidden": False, "locked": False},
                 {"name": "B", "members": [member[0]], "hidden": False, "locked": True}]
    else:
        items = [{"name": "A", "members": member}, {"name": "B", "members": [member[0], {"id": 12, "proof": proof[12]}]}]
    value, messages = sidecar.from_json({"format": 1, key: {"format": 1, "items": items, "map": DIGEST}})
    assert len(value.raw_members) == 1 and messages
    value = object_layers.check(value, new, map_digest="cd" * 32)[0]
    used = (lambda v: {oid for la in v.layers for oid in la.members}) if key == "layers" else \
        (lambda v: {oid for g in v.groups for oid in g.members})
    assert 16 not in used(value)
    kept = len(value.raw_members)      # B; for groups A too (one used member left: kept whole, unused)
    assert kept == (1 if key == "layers" else 2)
    for digest, bound in (("ef" * 32, True), ("ef" * 32, False), ("01" * 32, False), ("01" * 32, True)):
        value = _cycle(value, new, digest, bound=bound)          # save/reopen, autosave/recovery, again
        assert 16 not in used(value)
        assert object_layers.layer_filter(_Doc(value, new)).locked == frozenset()
        assert len(value.raw_members) == kept


def test_hardening_holds_every_member_representation():
    raw = {"name": "B", "members": [16], "hidden": False, "locked": True}
    value, _ = sidecar.from_json({"format": 1, "layers": {"format": 1, "items": [
        {"name": "A", "members": [16], "hidden": False, "locked": False}, raw]}})
    hard = sidecar.harden(value, "test")
    assert [json.loads(t) for _k, _p, t in hard.raw_members] == [{**raw, "held": "test"}]
    assert hard.layers[0].members == () and json.loads(hard.layers[0].held[0])["held"] == "test"
    assert sidecar.harden(hard, "again") == hard          # stricter only, once


def test_remap_objects_moves_memberships():
    s = Sidecar(groups=(Group("G", (11, 12)),), layers=(UserLayer("L", (11,)),))
    moved = sidecar.remap_objects(s, {11: 40})
    assert moved.groups == (Group("G", (40, 12)),) and moved.layers == (UserLayer("L", (40,)),)


def _obj(objectid, type_crc, x, y, z=0.0, *, owner=0, health=1.0, heading=0.0, fields=()):
    from tededit.model import ObjectInfo
    return ObjectInfo(objectid, type_crc, (x, y, z), (0.0, 0.0, heading), False, owner, health, fields)


DIGEST = "ab" * 32


def test_members_are_bound_to_the_map_and_to_each_whole_record():
    roster = [_obj(11, 7, 40.0, 60.0), _obj(12, 7, 60.5, 60.0), _obj(13, 8, 80.0, 60.0)]
    s = Sidecar(groups=(Group("G", (11, 12)),), layers=(UserLayer("L", (13,), locked=True),))
    data = json.loads(json.dumps(sidecar.to_json(s, roster=roster, map_digest=DIGEST)))
    assert data["groups"]["map"] == data["layers"]["map"] == DIGEST
    assert data["groups"]["items"][0]["members"] == [{"id": 11, "proof": object_layers.record_proof(roster[0])},
                                                      {"id": 12, "proof": object_layers.record_proof(roster[1])}]
    value, messages = sidecar.from_json(data)
    assert value == s and messages == ()
    # Beside the map it names (its digest): every member whose id is there is used.
    kept, unproven, held = object_layers.check(value, roster, map_digest=DIGEST)
    assert kept == s and (unproven, held) == (0, 0)
    # Beside other bytes, each member's own proof decides. A replacement
    # with the same id, type and x, y but another z, owner, heading or field
    # is another object: its membership is held, kept but not used.
    for changed in (_obj(13, 8, 80.0, 60.0, 5.0), _obj(13, 8, 80.0, 60.0, owner=2),
                    _obj(13, 8, 80.0, 60.0, heading=90.0), _obj(13, 8, 80.0, 60.0, fields=(("x", 1),))):
        kept, unproven, held = object_layers.check(value, [*roster[:2], changed], map_digest="cd" * 32)
        assert kept.groups == s.groups and unproven == 1
        assert kept.layers[0].members == () and kept.layers[0].locked
        assert json.loads(kept.layers[0].held[0]) == {"id": 13, "proof": object_layers.record_proof(roster[2]),
                                                      "held": object_layers.UNPROVEN}
        # Held for good: written back held, no later digest or trust uses it.
        again, _ = sidecar.from_json(json.loads(json.dumps(sidecar.to_json(kept, roster=roster,
                                                                              map_digest=DIGEST))))
        rebound, unproven, marked = object_layers.check(again, roster, map_digest=DIGEST)
        assert rebound.layers[0].members == () and marked == 1 and unproven == 0
    kept, unproven, held = object_layers.check(value, roster, map_digest="cd" * 32)
    assert kept == s and unproven == 0           # the same records: proven one by one
    # A missing object, or a member without a proof, is held the same way;
    # a group left with one used member is kept whole, verbatim, and not used.
    kept, unproven, held = object_layers.check(value, roster[1:], map_digest="cd" * 32)
    assert kept.groups == () and unproven == 1 and len(kept.raw_members) == 1
    bare, _ = sidecar.from_json(json.loads(json.dumps(sidecar.to_json(s))))
    kept, unproven, held = object_layers.check(bare, roster, map_digest="cd" * 32)
    assert kept.groups == () and kept.layers[0].members == () and unproven == 3
    assert object_layers.layer_filter(_Doc(kept, roster)).locked == frozenset()


class _Doc:
    def __init__(self, value, roster):
        self.sidecar, self.objects, self.automatic_layers = value, roster, None


def test_hardened_members_stay_held_whatever_proves_them():
    roster = [_obj(11, 7, 40.0, 60.0), _obj(12, 7, 60.5, 60.0)]
    s = Sidecar(layers=(UserLayer("L", (11, 12), locked=True),))
    value, _ = sidecar.from_json(json.loads(json.dumps(sidecar.to_json(s, roster=roster, map_digest=DIGEST))))
    held = sidecar.harden(value, "held for a test")
    data = json.loads(json.dumps(sidecar.to_json(held)))
    assert "map" not in data["layers"]
    assert all(m["held"] == "held for a test" for m in data["layers"]["items"][0]["members"])
    again, _ = sidecar.from_json(data)
    kept, unproven, marked = object_layers.check(again, roster, map_digest=DIGEST)
    assert kept.layers[0].members == () and marked == 2 and sidecar.to_json(kept) == data


def test_a_rewrite_without_a_roster_keeps_the_loaded_proofs():
    roster = [_obj(11, 7, 40.0, 60.0), _obj(12, 7, 60.5, 60.0)]
    s = Sidecar(groups=(Group("G", (11, 12)),))
    data = json.loads(json.dumps(sidecar.to_json(s, roster=roster, map_digest=DIGEST)))
    value, _ = sidecar.from_json(data)
    assert sidecar.to_json(value) == data


@pytest.mark.parametrize("member", [{"id": 10 ** 400, "proof": "ab"}, {"id": 13, "proof": "not a proof"},
                                    {"id": 13, "type": 1, "x": 0, "y": 0}])
def test_a_member_this_build_cannot_read_makes_an_unreadable_item(member):
    # Valid JSON a hand edit can produce: the group is kept verbatim and not
    # used; the map still opens (review finding).
    groups = [{"name": "ok", "members": [11, 12]},
              {"name": "huge", "members": [member, {"id": 14, "proof": "ab"}]}]
    value, messages = sidecar.from_json({"format": 1, "groups": {"format": 1, "items": groups}})
    assert value.groups == (Group("ok", (11, 12)),)
    assert messages == ("1 unreadable groups kept but not used",)
    assert sidecar.to_json(value)["groups"]["items"] == [groups[0], held(groups[1])]


def test_a_proof_proves_only_a_member_of_its_own_section():
    """Adversarial pass: one store of proofs let the groups' proofs of 11
    and 12 prove the layers' bare (unproven) 11 and 12."""
    roster = [_obj(11, 7, 40.0, 60.0), _obj(12, 7, 60.5, 60.0)]
    proof = {o.objectid: object_layers.record_proof(o) for o in roster}
    data = {"format": 1,
            "groups": {"format": 1, "map": DIGEST, "items": [
                {"name": "G", "members": [{"id": oid, "proof": proof[oid]} for oid in (11, 12)]}]},
            "layers": {"format": 1, "map": DIGEST, "items": [
                {"name": "L", "members": [11, 12], "hidden": False, "locked": True}]}}
    value, _ = sidecar.from_json(data)
    kept, unproven, _ = object_layers.check(value, roster, map_digest="cd" * 32)
    assert kept.groups[0].members == (11, 12)
    assert kept.layers[0].members == () and unproven == 2
    assert object_layers.layer_filter(_Doc(kept, roster)).locked == frozenset()


@pytest.mark.parametrize("key", ["groups", "layers"])
@pytest.mark.parametrize("version", [0, -1])
def test_a_format_below_one_is_refused_and_kept_verbatim(key, version, tmp_path):
    """Step-3 row 18: a section format of 0 or less is no format this editor
    knows, so it is refused with its own message (never read as format 1)
    and written back with the same JSON value, byte-stable across saves."""
    data = json.loads(json.dumps(sidecar.to_json(FULL)))
    original = {"format": version, "items": data[key]["items"]}
    data[key] = original
    value, messages = sidecar.from_json(data)
    assert object_layers.unreadable(value, key) and getattr(value, key) == ()
    assert messages == (f"{key} format {version} is not a format this editor reads; kept but not used",)
    assert sidecar.to_json(value)[key] == original
    # The saved file. A kept section is held as canonical JSON (sorted keys,
    # sidecar.Sidecar.extra), so the first save writes its value in the
    # writer's own form; from then on every save is byte-identical: the file
    # the editor wrote, read and saved again, is the same bytes, and its
    # refused section is the canonical bytes of the input's value.
    first, second = tmp_path / "first.ted.sidecar", tmp_path / "second.ted.sidecar"
    source = tmp_path / "in.ted.sidecar"
    source.write_bytes((json.dumps(data, indent=1) + "\n").encode("utf-8"))
    read, read_messages = sidecar.read(source)
    assert read == value and len(read_messages) == 1 and "kept but not used" in read_messages[0]
    sidecar.write(first, read)
    again, _messages = sidecar.read(first)
    assert again == value
    sidecar.write(second, again)
    assert second.read_bytes() == first.read_bytes()
    section = (f'"{key}": '.encode("utf-8")
               + json.dumps(original, indent=1, sort_keys=True).replace("\n", "\n ").encode("utf-8"))
    assert first.read_bytes().count(section) == 1
    assert json.loads(first.read_bytes())[key] == original
