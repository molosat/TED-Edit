"""M4b reads, preservation and atomic refusal of unverified write families."""

import importlib.util
import math
import sys

import pytest

from tededit import brushes, features, kernel
from tededit.brushes import Brush
from tededit.document import MapDocument, SaveRefused
from tededit.gamedata import GameData, find_game_roots
from test_settings import settings_map

try:
    tools = kernel.locate_kernel()
except kernel.KernelNotFound as exc:
    pytest.skip(str(exc), allow_module_level=True)
sys.path.insert(0, str(tools / "tests"))
import ted_fixtures as fx


def helper(name):
    spec = importlib.util.spec_from_file_location("m4b_kernel_" + name, tools / "tests" / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def feature_map(settings_map):
    doc, raw = settings_map
    fmt = kernel.import_kernel_module("ted_format")
    decals = kernel.import_kernel_module("ted_decals")
    tracks = helper("test_ted_tracks")
    zones = helper("test_ted_hint_zones")
    tree = fmt.parse(raw)
    terrain = tree.find_all((("c", 1), ("c", 0x101)))[0]
    decal = decals.new_decal((20, 40, 0), angle=math.pi/4, scale=(30, 15), picker=(1, 2))
    dbytes = decal.to_bytes() + decals.RawChunk(0xabc, b"opaque-decal").to_bytes()
    tbytes = tracks.track_bytes(extras=True)
    zbytes = zones.zone(zones.properties(1234, "Alpha", [("Base", 2.), ("Retreat", 4.)]),
                        connections=[(5678, 32)], cells=[(1, 2, 0), (2, 2, 1)])
    for ident, payload in ((6, dbytes), (9, tbytes)):
        terrain.body.children.extend(fmt.parse(fx.chunk(ident, payload, container_bit=True)).roots)
    tree.find_all((("c", 1),))[0].body.children.extend(
        fmt.parse(fx.chunk(0x10B, zbytes, container_bit=True)).roots)
    raw = tree.to_bytes(use_cache=False)
    doc.path.write_bytes(raw)
    return MapDocument(doc.path), raw


def feature_payloads(raw):
    tree = kernel.import_kernel_module("ted_format").parse(raw)
    return tuple(tree.find_all(path)[0].body.payload for path in (
        (("c", 1), ("c", 0x101), ("c", 6)),
        (("c", 1), ("c", 0x101), ("c", 9)), (("c", 1), ("c", 0x10B))))


def test_read_all_features_and_preserve_unknowns(feature_map):
    doc, raw = feature_map
    assert not any(name in doc.errors for name in features.FAMILIES)
    assert doc.decals[0].position == (20, 40, 0)
    assert doc.decals[0].picker == (1, 2)
    assert doc.tracks[0].widths == (66, 44, 78)
    assert dict(doc.tracks[0].properties)["segment_width"] == 50
    assert doc.zones[0].hints == (("Base", 2.), ("Retreat", 4.))
    assert doc.zones[0].connections == ((5678, 32),)
    assert doc.zones[0].cells == ((1, 2, 0), (2, 2, 1))
    assert doc.to_model().decals == doc.decals
    assert kernel.import_kernel_module("ted_format").parse(raw).to_bytes(use_cache=False) == raw


CALLS = [
    ("add_decal", (10, 20), {"picker": (1, 4)}),
    ("move_decal", (0, 30, 40), {}), ("rotate_decal", (0, .5), {}),
    ("scale_decal", (0, 20, 30), {}), ("set_decal_fields", (0,), {"intensity": .5}),
    ("delete_decal", (0,), {}), ("add_track", (), {"track_type": "road"}),
    ("add_control_point", (0, 20, 40), {}), ("move_control_point", (0, 0, 20, 30), {}),
    ("delete_control_point", (0, 0), {}), ("set_track_properties", (0,), {"opacity": .5}),
    ("set_control_point_properties", (0, 0), {"width": 50}), ("delete_track", (0,), {}),
    ("add_zone", ("New zone", (10, 20, 0)), {}),
    ("set_zone_parameters", (0,), {"name": "Beta"}),
    ("add_hint", (0, "Chokepoint", 7.25), {}), ("remove_hint", (0, 0), {}),
    ("replace_hint_token", (0, 0, "High_Ground"), {}),
    ("set_hint_value", (0, 0, 7.25), {}), ("delete_zone", (0,), {}),
]


@pytest.mark.parametrize("name,args,kwargs", CALLS, ids=[row[0] for row in CALLS])
def test_each_command_refuses_without_history_then_saves_unchanged(feature_map, tmp_path, name, args, kwargs):
    doc, raw = feature_map
    doc.set_field("env.sun_z", {"env": 0}, 20.)
    doc.undo()
    before = doc._object_snapshot(), doc.history.labels, doc.can_redo, doc.to_model()
    with pytest.raises(kernel.WriteRefusal, match="missing kernel verified") as exc:
        getattr(doc, name)(*args, **kwargs)
    assert exc.value.error_class == "feature-write-unverified"
    assert doc._object_snapshot() == before[0]
    assert doc.history.labels == before[1] and doc.can_redo == before[2]
    assert doc.preview_bytes == raw and not doc.dirty
    target = tmp_path / "copy.ted"
    assert doc.save_copy(target).written
    assert target.read_bytes() == raw
    reopened = MapDocument(target)
    assert reopened.decals == doc.decals and reopened.tracks == doc.tracks and reopened.zones == doc.zones
    assert doc.redo() and doc.undo()
    assert doc.preview_bytes == raw


def test_hint_replace_intent_and_duplicates_are_atomic(feature_map):
    doc, raw = feature_map
    hints = doc.zones[0].hints
    assert features.hint_replacement(hints, 0, "High_Ground") == (("Retreat", 4.), ("High_Ground", 2.))
    assert not doc.replace_hint_token(0, 0, "Base")
    for command in (lambda: doc.replace_hint_token(0, 0, "Retreat"), lambda: doc.add_hint(0, "Base", 1.)):
        with pytest.raises(kernel.WriteRefusal) as exc:
            command()
        assert exc.value.error_class == "duplicate-hint-token"
        assert doc.preview_bytes == raw and not doc.can_undo and not doc.dirty


def test_picker_clamp_uses_slot_count_and_does_not_modify_loaded_cell():
    assert features.clamp_picker((1, 4)) == (1, 3)
    assert features.clamp_picker((-10, 100)) == (0, 3)
    assert features.clamp_picker((5, 5), 9) == (2, 2)
    assert features.clamp_picker((5, 5), 15) == (2, 2)
    with pytest.raises(ValueError):
        features.clamp_picker((1.5, 2))


def test_refusal_mid_replay_keeps_source_and_destination(feature_map, tmp_path, monkeypatch):
    doc, raw = feature_map
    doc.move_object(11, 40, 40)
    doc.set_field("env.sun_z", {"env": 0}, 30.)
    doc.pending_operations.append(features.FeatureOperation("tracks", "set", 0, values=(("opacity", .5),)))
    target = tmp_path / "destination.ted"
    target.write_bytes(b"existing destination")
    installed = []
    monkeypatch.setattr(kernel, "install_document", lambda *a, **kw: installed.append(a))
    before = doc._object_snapshot()
    with pytest.raises(SaveRefused, match="feature-write-unverified"):
        doc.save_copy(target)
    assert not installed
    assert target.read_bytes() == b"existing destination" and doc.path.read_bytes() == raw
    assert doc._object_snapshot() == before


def test_mixed_objects_fields_planes_preserve_features_in_commit_order(feature_map):
    doc, raw = feature_map
    payloads = feature_payloads(raw)
    doc.move_object(11, 40, 40)
    doc.set_field("env.sun_z", {"env": 0}, 20.)
    brushes.raise_height(doc, Brush(radius=20, strength=1, falloff="constant"), (20, 20))
    with pytest.raises(kernel.WriteRefusal):
        doc.delete_decal(0)
    doc.set_field("env.sun_z", {"env": 0}, 60.)
    doc.rotate_object(11, 45.)
    assert isinstance(doc.pending_operations[0], kernel.ObjectOperation)
    assert isinstance(doc.pending_operations[2], kernel.PlaneOperation)
    expected = kernel.stage_operations(raw, doc.pending_operations)
    assert doc.save().written and doc.path.read_bytes() == expected
    assert feature_payloads(expected) == payloads
    while doc.can_undo:
        doc.undo()
    assert doc.dirty and doc.objects[0].rotation[2] == 0
    assert doc.save().written and feature_payloads(doc.path.read_bytes()) == payloads
    while doc.can_redo:
        doc.redo()
    assert doc.save().written and doc.path.read_bytes() == expected
    reread = MapDocument(doc.path)
    assert reread.decals == doc.decals and reread.tracks == doc.tracks and reread.zones == doc.zones


def test_generic_structural_gates_do_not_authorize_feature_writes(feature_map, monkeypatch):
    doc, raw = feature_map
    for family in features.FAMILIES:
        assert not features.capability(family).enabled
    def forbidden(*args, **kwargs):
        pytest.fail("An unverified writer must never be invoked")
    monkeypatch.setattr(kernel.import_kernel_module("ted_decals"), "write_decals", forbidden)
    monkeypatch.setattr(kernel.import_kernel_module("ted_tracks"), "write_tracks", forbidden)
    monkeypatch.setattr(kernel.import_kernel_module("ted_hint_zones").Zone, "set_name", forbidden)
    for family in features.FAMILIES:
        with pytest.raises(kernel.WriteRefusal):
            kernel.stage_operations(raw, [features.FeatureOperation(family, "delete", 0)])
    assert doc.preview_bytes == raw


def test_bad_feature_leaf_does_not_hide_other_layers(feature_map):
    doc, raw = feature_map
    fmt = kernel.import_kernel_module("ted_format")
    tree = fmt.parse(raw)
    tree.find_all((("c", 1), ("c", 0x101), ("c", 6)))[0].body = fmt.RawBody(b"bad")
    opened = MapDocument.from_bytes(tree.to_bytes(), "malformed.ted")
    assert "decals" in opened.errors and opened.decals is None
    assert opened.tracks and opened.zones and opened.heights is not None


@pytest.mark.parametrize("map_name,family", [
    ("UM11_RAIDERS_OF_THE_LOST_HOLOCRON", "decals"), ("EM09_A_NEW_WEAPON_OF_WAR", "tracks"),
    ("_MP_LAND_RYLOTH", "zones")])
def test_shipped_meg_map_reads_every_record_in_memory(map_name, family):
    roots = find_game_roots()
    for root in roots:
        game = GameData(root)
        for name in game.list(f"DATA/*{map_name}.TED"):
            source = game._source(name)
            if source is not None and source[1] is not None:
                doc = MapDocument.from_bytes(game.read(name), name)
                assert doc.kind == "land" and getattr(doc, family), f"{name} must exercise {family}"
                assert not any(f in doc.errors for f in features.FAMILIES)
                for f in features.FAMILIES:
                    for record in getattr(doc, f) or ():
                        assert record is not None
                return
    pytest.skip(f"Shipped {map_name} not found in install MEGs")
