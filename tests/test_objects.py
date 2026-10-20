"""M3 object transactions, using independently assembled kernel fixtures."""

import sys

import numpy as np
import pytest

from tededit import brushes, kernel, templates
from tededit.brushes import Brush
from tededit.document import MapDocument, SaveRefused
from tededit.templates import TemplateChoice, TemplateProvider

try:
    kernel_tools = kernel.locate_kernel()
except kernel.KernelNotFound as exc:
    pytest.skip(str(exc), allow_module_level=True)

sys.path.insert(0, str(kernel_tools / "tests"))
import ted_fixtures as fx

crc = kernel.import_kernel_module("crc").eaw_crc32
NAMES = {crc("PROP_A"): "PROP_A", crc("DEFENDING FORCES POSITION"): "DEFENDING FORCES POSITION"}


@pytest.fixture
def object_map(tmp_path):
    cells = [(x+2*y)*512 for y in range(8) for x in range(8)]
    raw = fx.land_map(
        fx.modern_object_record(11, crc("PROP_A"), (20, 20, 75), (3, 4, 15)),
        fx.modern_object_record(12, crc("DEFENDING FORCES POSITION"), (80, 80, 300), (0, 0, 30)),
        grid=fx.height_grid(8, 8, cells=cells, layers=fx.layer_list(fx.retail_like_names())),
        extra_terrain=fx.passability_chunk([1]*64),
        team_entries=(fx.team_entry(12, key=crc("DEFENDING FORCES POSITION")),))
    path = tmp_path / "objects.ted"
    path.write_bytes(raw)
    return MapDocument(path), raw


def reread(doc):
    return kernel._modules().objects.objects_roster(kernel._modules().format.parse(doc.path.read_bytes()))


@pytest.mark.parametrize("operation", ["move", "rotate", "delete"])
def test_edit_undo_redo_save_and_undo_after_save(object_map, operation):
    doc, raw = object_map
    initial = doc.objects
    if operation == "move":
        doc.move_object(11, 30, 50)
        assert doc.object(11).position == pytest.approx((30, 50, 162.5))
    elif operation == "rotate":
        doc.rotate_object(11, 90)
        assert doc.object(11).rotation == (3, 4, 90)
    else:
        doc.delete_object(12)
        assert [obj.objectid for obj in doc.objects] == [11]
    expected = doc.objects
    assert doc.dirty and doc.path.read_bytes() == raw
    assert len(doc.history.labels) == 1
    assert doc.undo() and doc.objects == initial and not doc.dirty
    assert not doc.pending_object_ops
    assert doc.redo() and doc.objects == expected
    result = doc.save()
    assert result.object_operations == 1 and result.changed_planes == ()
    assert result.backup_path.read_bytes() == raw
    assert kernel.object_roster(doc.path.read_bytes()) == expected
    assert not doc.dirty
    if operation == "delete":
        assert not kernel._modules().objects.team_entry_indices(doc.tree, 12)
    assert doc.undo() and doc.objects == initial and doc.dirty
    assert doc.redo() and not doc.dirty
    doc.undo()
    doc.save()
    assert kernel.object_roster(doc.path.read_bytes()) == initial


def test_combined_planes_and_all_object_edits_one_install(object_map, monkeypatch):
    doc, raw = object_map
    brushes.raise_height(doc, Brush(radius=20, strength=25), (30, 50))
    brushes.paint_texture_slot(doc, Brush(radius=20), (40, 40), 3)
    brushes.paint_passability(doc, Brush(radius=20), (40, 40), 256)
    doc.move_object(11, 30, 50)
    doc.rotate_object(11, 123)
    doc.delete_object(12)
    expected = doc.objects
    installs = []
    original = kernel.install_document
    def install(*args, **kwargs):
        installs.append(args)
        return original(*args, **kwargs)
    monkeypatch.setattr(kernel, "install_document", install)
    result = doc.save()
    assert len(installs) == 1 and result.object_operations == 3
    assert result.changed_planes == ("heights", "layers", "passability")
    reopened = MapDocument(doc.path)
    for plane in result.changed_planes:
        np.testing.assert_array_equal(getattr(reopened, plane), getattr(doc, plane))
    assert reopened.objects == expected
    assert result.backup_path.read_bytes() == raw


def test_bilinear_current_terrain_alt_and_clamp(object_map):
    doc, _ = object_map
    # Fractional sampling exercises all four vertices; use the current plane.
    doc.heights[2, 1] += 512
    expected = (doc.heights[2:4, 1:3].astype(float).mean()) * doc.height_scale
    doc.move_object(11, 30, 50)
    assert doc.object(11).position[2] == pytest.approx(expected)
    doc.move_object(11, -10, 99999, keep_z=True)
    assert doc.object(11).position == pytest.approx((0, 140, expected))
    doc.move_object(11, 140, 140)
    assert doc.object(11).position[2] == pytest.approx(doc.heights[-1, -1]*doc.height_scale)
    doc.save()
    assert reread(doc)[0].position == doc.object(11).position


def test_group_move_decodes_height_grid_once(object_map, monkeypatch):
    """A batch of moves validates against one decoded grid per terrain payload."""
    doc, raw = object_map
    terrain = kernel._modules().terrain
    original, reads = terrain.read_height_grid, []
    def counting(tree):
        reads.append(tree)
        return original(tree)
    monkeypatch.setattr(terrain, "read_height_grid", counting)
    kernel.object_position(doc.tree, doc.heights, 30, 50, 0.)
    reads.clear()
    doc.move_objects({11: (30, 50), 12: (60, 70)})
    assert doc.object(11).position == pytest.approx((30, 50, 162.5))
    assert len(reads) == 0
    # Different terrain bytes are a different payload: decoded afresh.
    cells = [(x+2*y)*256 for y in range(8) for x in range(8)]
    other = kernel._modules().format.parse(fx.land_map(grid=fx.height_grid(8, 8, cells=cells,
        layers=fx.layer_list(fx.retail_like_names())), extra_terrain=fx.passability_chunk([1]*64)))
    kernel.object_position(other, None, 30, 50, 0., keep_z=True)
    assert len(reads) == 1



def test_field_edit_kernel_calls_do_not_grow_with_the_selection(object_map, monkeypatch):
    """The native timing gates count kernel time apart from GUI time, so a
    redundant kernel call per edit or per object would hide there. Pin the
    kernel entry calls a field edit makes: one stage, one roster update and
    two cached parse lookups, the same for one object as for two."""
    import collections
    doc, _ = object_map
    calls = collections.Counter()
    for name in ("stage_operations", "stage_object_operations", "object_roster", "incremental_object_roster",
                 "parse_readonly", "preflight_object_moves", "object_position"):
        original = getattr(kernel, name)
        def counting(*args, __original=original, __name=name, **kwargs):
            calls[__name] += 1
            return __original(*args, **kwargs)
        monkeypatch.setattr(kernel, name, counting)
    expected = {"stage_object_operations": 1, "incremental_object_roster": 1, "parse_readonly": 2}
    for ids, value in (([11], 45.), ([11, 12], 90.)):
        calls.clear()
        doc.set_object_fields(ids, "angle_z", value)
        assert dict(calls) == expected, (ids, dict(calls))

def test_drag_is_one_history_entry(object_map):
    doc, _ = object_map
    initial = doc.objects
    doc.begin_stroke("Move objects")
    doc.move_object(11, 30, 40)
    doc.move_object(11, 40, 50)
    assert doc.objects != initial and doc.history.labels == ()
    with pytest.raises(SaveRefused, match="active-stroke"):
        doc.save()
    doc.end_stroke()
    assert doc.history.labels == ("Move objects",)
    doc.undo()
    assert doc.objects == initial


def test_refused_object_save_preserves_source_and_target(object_map, monkeypatch, tmp_path):
    doc, raw = object_map
    brushes.raise_height(doc, Brush(radius=20), (30, 50))
    doc.move_object(11, 30, 50)
    def refuse(*args, **kwargs):
        raise kernel.WriteRefusal("synthetic-object-gate", "no")
    # Object readback already gated the preview. Save validates the final
    # terrain installation without replaying those verified object writes.
    monkeypatch.setattr(kernel, "stage_document", refuse)
    target = tmp_path / "target.ted"
    target.write_bytes(b"existing")
    for path in (doc.path, target):
        with pytest.raises(SaveRefused, match="synthetic-object-gate"):
            doc.save(path)
    assert doc.path.read_bytes() == raw and target.read_bytes() == b"existing"
    assert doc.dirty and not list(tmp_path.glob("*.bak"))


@pytest.mark.parametrize("flag, command", [
    ("OBJECT_WRITES_VERIFIED", lambda doc: doc.move_object(11, 40, 40)),
    ("OBJECT_WRITES_VERIFIED", lambda doc: doc.rotate_object(11, 90)),
    ("OBJECT_DELETE_VERIFIED", lambda doc: doc.delete_object(12))])
def test_kernel_evidence_refuses_preview(object_map, monkeypatch, flag, command):
    doc, raw = object_map
    before = doc._object_snapshot()
    monkeypatch.setattr(kernel._modules().edit, flag, False)
    with pytest.raises(Exception, match="blocked"):
        command(doc)
    assert doc._object_snapshot() == before and not doc.dirty
    assert not doc.history.labels and doc.history.stroke is None
    assert doc.path.read_bytes() == raw


def test_multi_delete_coupling_refusal_is_atomic(object_map):
    doc, _ = object_map
    # Duplicate ids must refuse through resolution; no early members mutate.
    before = doc._object_snapshot()
    with pytest.raises(Exception):
        doc.delete_objects([11, 999])
    assert doc._object_snapshot() == before and not doc.history.labels


@pytest.mark.parametrize("operation", ["duplicate", "place"])
def test_in_map_synthesis_new_id_type_position_undo_redo(object_map, monkeypatch, operation):
    monkeypatch.setattr(templates, "IN_MAP_DUPLICATE_VERIFIED", True)
    doc, raw = object_map
    provider = TemplateProvider(doc, NAMES)
    initial = doc.objects
    if operation == "duplicate":
        oid, = doc.duplicate_objects(provider, [11])
        expected = doc.object(11).position
    else:
        oid = doc.place_object(provider, TemplateChoice("PROP_A", "map", crc("PROP_A")), 30, 50)
        expected = (30, 50, 162.5)
    assert oid == 13 and doc.object(oid).type_crc == crc("PROP_A")
    assert doc.object(oid).position == pytest.approx(expected)
    displayed = doc.objects
    doc.undo()
    assert doc.objects == initial and not doc.pending_object_ops and not doc.dirty
    doc.redo()
    assert doc.objects == displayed
    doc.save()
    assert kernel.object_roster(doc.path.read_bytes()) == displayed
    assert doc.path.read_bytes() != raw
    doc.undo()
    doc.save()
    assert kernel.object_roster(doc.path.read_bytes()) == initial


def test_in_map_flag_gates_api_and_save(object_map, monkeypatch):
    doc, raw = object_map
    provider = TemplateProvider(doc, NAMES)
    monkeypatch.setattr(templates, "IN_MAP_DUPLICATE_VERIFIED", False)
    with pytest.raises(kernel.WriteRefusal, match="In-map duplication is disabled"):
        doc.duplicate_objects(provider, [11])
    assert not doc.dirty and not doc.history.labels
    monkeypatch.setattr(templates, "IN_MAP_DUPLICATE_VERIFIED", True)
    doc.duplicate_objects(provider, [11])
    monkeypatch.setattr(templates, "IN_MAP_DUPLICATE_VERIFIED", False)
    with pytest.raises(SaveRefused, match="in-map-duplicate-unverified"):
        doc.save()
    assert doc.path.read_bytes() == raw and doc.dirty


def test_unknown_type_refuses_in_map_template(object_map, monkeypatch):
    doc, _ = object_map
    monkeypatch.setattr(templates, "IN_MAP_DUPLICATE_VERIFIED", True)
    with pytest.raises(Exception, match="CRC"):
        doc.duplicate_objects(TemplateProvider(doc), [11])
    assert not doc.dirty


@pytest.fixture
def template_index_path(tmp_path):
    module = kernel.import_kernel_module("ted_templates")
    record = module.normalize_record(fx.modern_object_record(1, crc("PROP_A"), (0, 0, 0), (0, 0, 0)))
    path = tmp_path / "index.json"
    module.write_index(path, editor_build=module.E2_PROVEN_EDITOR_BUILD,
                       session_id="synthetic", kind="land", records={"PROP_A": record},
                       team_entries={"PROP_A": False})
    return path


def test_index_place_without_in_map_flag(object_map, template_index_path, monkeypatch):
    monkeypatch.setattr(templates, "IN_MAP_DUPLICATE_VERIFIED", False)
    doc, _ = object_map
    provider = TemplateProvider(doc)
    provider.load_index(template_index_path)
    oid = doc.place_object(provider, TemplateChoice("PROP_A", "index"), 50, 30, heading=70)
    doc.save()
    obj = next(obj for obj in reread(doc) if obj.objectid == oid)
    assert obj.type_crc == crc("PROP_A") and obj.position == pytest.approx((50, 30, 137.5))
    assert obj.rotation == (0, 0, 70)


def test_index_wrong_build_refuses_without_replacing_loaded_index(object_map, template_index_path):
    import json
    doc, _ = object_map
    provider = TemplateProvider(doc)
    original = provider.load_index(template_index_path)
    document = json.loads(template_index_path.read_text())
    document["editor_build"] = "unproven build"
    template_index_path.write_text(json.dumps(document))
    with pytest.raises(Exception, match="E2-proven"):
        provider.load_index(template_index_path)
    assert provider.index is original and not doc.dirty


def test_staged_placement_save_refusal_leaves_file_untouched(object_map, template_index_path, monkeypatch):
    doc, raw = object_map
    provider = TemplateProvider(doc)
    provider.load_index(template_index_path)
    doc.place_object(provider, TemplateChoice("PROP_A", "index"), 40, 40)
    def refuse(*args, **kwargs):
        raise kernel.WriteRefusal("synthetic-populate-gate", "no")
    monkeypatch.setattr(kernel, "stage_document", refuse)
    with pytest.raises(SaveRefused, match="synthetic-populate-gate"):
        doc.save()
    assert doc.path.read_bytes() == raw and doc.dirty
    assert not list(doc.path.parent.glob("*.bak"))


def test_duplicate_team_class_uses_kernel_regeneration(object_map, monkeypatch):
    monkeypatch.setattr(templates, "IN_MAP_DUPLICATE_VERIFIED", True)
    doc, _ = object_map
    oid, = doc.duplicate_objects(TemplateProvider(doc, NAMES), [12])
    assert doc.object(oid).has_team_entry
    doc.save()
    assert kernel._modules().objects.team_entry_indices(doc.tree, oid)


@pytest.fixture
def space_map(tmp_path):
    raw = fx.space_map(
        fx.modern_object_record(11, crc("PROP_A"), (-1000, 1000, 75), (3, 4, 15)),
        fx.modern_object_record(12, crc("DEFENDING FORCES POSITION"), (1000, -1000, 300), (0, 0, 30)),
        dims=(8000., 6000.),
        team_entries=(fx.team_entry(12, key=crc("DEFENDING FORCES POSITION")),))
    path = tmp_path / "space.ted"
    path.write_bytes(raw)
    return MapDocument(path), raw


@pytest.mark.parametrize("operation", ["move", "rotate", "delete", "duplicate", "place"])
def test_space_commands_undo_redo_save_readback(space_object_fields, space_map, operation):
    doc, raw = space_map
    assert doc.kind == "space" and doc.objects_editable and not doc.editable
    assert doc.heights is doc.layers is doc.passability is None
    assert doc.space_extent == doc.to_model().space_extent == (8000, 6000)
    initial = doc.objects
    provider = TemplateProvider(doc, NAMES)
    if operation == "move":
        doc.move_object(11, -500, 2000)
        assert doc.object(11).position == (-500, 2000, 75)
    elif operation == "rotate":
        doc.rotate_object(11, 90)
        assert doc.object(11).rotation == (3, 4, 90)
    elif operation == "delete":
        doc.delete_object(12)
        assert [obj.objectid for obj in doc.objects] == [11]
    elif operation == "duplicate":
        oid, = doc.duplicate_objects(provider, [12])
        assert oid == 13 and doc.object(oid).has_team_entry
        assert doc.object(oid).position == doc.object(12).position
        assert doc.object(oid).rotation == doc.object(12).rotation
    else:
        oid = doc.place_object(provider, TemplateChoice("PROP_A", "map", crc("PROP_A")), -500, 2000, heading=70)
        assert oid == 13 and doc.object(oid).position == (-500, 2000, 0)
        assert doc.object(oid).rotation == (0, 0, 70)
    expected = doc.objects
    assert doc.dirty and doc.path.read_bytes() == raw and len(doc.history.labels) == 1
    assert doc.undo() and doc.objects == initial and not doc.dirty and not doc.pending_object_ops
    assert doc.redo() and doc.objects == expected
    result = doc.save()
    assert result.written and result.object_operations == 1 and result.changed_planes == ()
    assert result.backup_path.read_bytes() == raw
    reopened = MapDocument(doc.path)
    assert reopened.objects == expected and reopened.objects_editable and not doc.dirty
    assert not result.lighting_recomputed and not result.lighting_stale
    assert doc.undo() and doc.objects == initial and doc.dirty
    assert doc.redo() and not doc.dirty
    doc.undo()
    doc.save()
    assert kernel.object_roster(doc.path.read_bytes()) == initial


def test_space_position_preserves_z_and_accepts_numeric_z(space_object_fields, space_map):
    doc, _ = space_map
    assert kernel.object_position(doc.tree, None, 100, 100, 20) == (100, 100, 20)
    doc.move_object(11, 4000, -3000, z=-42)
    assert doc.object(11).position == (4000, -3000, -42)
    doc.move_object(11, 100, 200)
    assert doc.object(11).position == (100, 200, -42)
    provider = TemplateProvider(doc, NAMES)
    oid = doc.place_object(provider, TemplateChoice("PROP_A", "map", crc("PROP_A")), 0, 0, z=123)
    assert doc.object(oid).position == (0, 0, 123)


@pytest.mark.parametrize("command", [
    lambda doc, provider: doc.move_object(11, 4001, 0),
    lambda doc, provider: doc.move_objects({11: (0, 0), 12: (0, -3001)}),
    lambda doc, provider: doc.place_object(provider, TemplateChoice("PROP_A", "map", crc("PROP_A")), 0, 3001),
])
def test_space_bounds_refusal_has_no_state_change(space_map, command):
    doc, raw = space_map
    before = doc._object_snapshot()
    with pytest.raises(Exception, match="outside the space extent") as caught:
        command(doc, TemplateProvider(doc, NAMES))
    assert caught.value.error_class == "position-outside-bounds"
    assert doc._object_snapshot() == before and not doc.dirty
    assert not doc.history.labels and doc.history.stroke is None and doc.path.read_bytes() == raw


def test_space_index_place_and_dirty_save_as(space_map, tmp_path, monkeypatch):
    doc, raw = space_map
    module = kernel.import_kernel_module("ted_templates")
    record = module.normalize_record(fx.modern_object_record(1, crc("PROP_A"), (0, 0, 0), (0, 0, 0)))
    index = tmp_path / "space-index.json"
    module.write_index(index, editor_build=module.E2_PROVEN_EDITOR_BUILD,
                       session_id="synthetic", kind="space", records={"PROP_A": record},
                       team_entries={"PROP_A": False})
    provider = TemplateProvider(doc)
    provider.load_index(index)
    monkeypatch.setattr(templates, "IN_MAP_DUPLICATE_VERIFIED", False)
    oid = doc.place_object(provider, TemplateChoice("PROP_A", "index"), -100, 200, z=30)
    assert doc.object(oid).position == (-100, 200, 30)
    source = doc.path
    target = tmp_path / "copy.ted"
    target.write_bytes(b"previous destination")
    result = doc.save_copy(target)
    assert source.read_bytes() == raw and doc.path == target
    assert result.backup_path.read_bytes() == b"previous destination"
    assert MapDocument(target).objects == doc.objects and not doc.dirty


def test_space_unchanged_save_copy_runs_object_gates(space_map, tmp_path, monkeypatch):
    doc, raw = space_map
    calls = []
    for module, name in ((kernel._modules().edit, "verify_identity"),
                         (kernel._modules().edit, "verify_readback"),
                         (kernel._modules().populate, "kernel_gate")):
        original = getattr(module, name)
        def gate(*args, _name=name, _original=original, **kwargs):
            calls.append(_name)
            return _original(*args, **kwargs)
        monkeypatch.setattr(module, name, gate)
    source = doc.path
    target = tmp_path / "unchanged.ted"
    result = doc.save_copy(target)
    assert calls == ["verify_identity", "verify_readback", "kernel_gate"]
    assert result.written and doc.path == target and not doc.dirty
    assert source.read_bytes() == target.read_bytes() == raw


@pytest.mark.parametrize("dirty", [False, True])
@pytest.mark.parametrize("gate", ["verify_identity", "verify_readback", "kernel_gate"])
def test_space_save_gate_refusal_preserves_source_target_and_state(space_object_fields, space_map, tmp_path, monkeypatch, dirty, gate):
    doc, raw = space_map
    if dirty:
        doc.move_object(11, 0, 0)
    before = doc._object_snapshot()
    source = doc.path
    target = tmp_path / "refused.ted"
    target.write_bytes(b"existing")
    def refuse(*args, **kwargs):
        raise kernel.WriteRefusal("synthetic-space-gate", "refused")
    module = kernel._modules().populate if gate == "kernel_gate" else kernel._modules().edit
    monkeypatch.setattr(module, gate, refuse)
    with pytest.raises(SaveRefused, match="synthetic-space-gate"):
        doc.save_copy(target)
    assert doc.path == source and source.read_bytes() == raw and target.read_bytes() == b"existing"
    assert doc._object_snapshot() == before and doc.dirty == dirty
    assert not list(tmp_path.glob("*.bak"))


def test_space_object_parse_error_disables_edits(tmp_path):
    path = tmp_path / "broken.ted"
    doc = MapDocument.from_bytes(fx.space_map(fx.chunk(0x44C, b"bad")), path)
    assert "objects" in doc.errors and not doc.objects_editable
    with pytest.raises(kernel.WriteRefusal, match="unavailable"):
        doc.delete_object(11)


@pytest.mark.parametrize("flag, command", [
    ("OBJECT_WRITES_VERIFIED", lambda doc: doc.move_object(11, 0, 0)),
    ("OBJECT_WRITES_VERIFIED", lambda doc: doc.rotate_object(11, 90)),
    ("OBJECT_DELETE_VERIFIED", lambda doc: doc.delete_object(12)),
])
def test_space_compatibility_keeps_kernel_flags_and_registry(space_map, monkeypatch, flag, command):
    doc, _ = space_map
    fields = kernel.import_kernel_module("ted_fields")
    original_rows = {name: fields.REGISTRY[name] for name in ("object.position", "object.rotation")}
    before = doc._object_snapshot()
    monkeypatch.setattr(kernel._modules().edit, flag, False)
    with pytest.raises(Exception, match="blocked"):
        command(doc)
    assert doc._object_snapshot() == before and not doc.dirty and not doc.history.labels
    assert all(fields.REGISTRY[name] is row for name, row in original_rows.items())


def test_space_save_never_calls_terrain_writers(space_object_fields, space_map, monkeypatch):
    doc, _ = space_map
    doc.move_object(11, 0, 0)
    def terrain_write(*args, **kwargs):
        pytest.fail("Space object save called a terrain writer")
    m = kernel._modules()
    for module, name in ((m.terrain, "write_height_grid"), (m.terrain, "write_layer_indices"),
                         (m.passability, "write_passability_grid"), (m.rotate, "compute_terrain_shadows")):
        monkeypatch.setattr(module, name, terrain_write)
    assert doc.save().written
    assert MapDocument(doc.path).objects == doc.objects


def test_space_save_rechecks_bounds_before_install(space_object_fields, space_map, monkeypatch):
    doc, raw = space_map
    doc.move_object(11, 0, 0)
    def refuse(*args, **kwargs):
        raise kernel.WriteRefusal("position-outside-bounds", "changed extent")
    monkeypatch.setattr(kernel._modules().populate, "_check_space_bounds", refuse)
    with pytest.raises(SaveRefused, match="position-outside-bounds"):
        doc.save()
    assert doc.path.read_bytes() == raw and doc.dirty and not list(doc.path.parent.glob("*.bak"))


def test_shipped_space_map_move_undo_in_memory(space_object_fields, tmp_path):
    from tededit.gamedata import GameData, find_game_roots
    roots = find_game_roots()
    if not roots:
        pytest.skip("No game install found")
    for root in roots:
        game = GameData(root)
        names = [name for name in game.list("DATA/ART/MAPS/*SPACE*.TED")
                 if "_SPACE_PLANET_" in name or "_MP_SPACE_" in name]
        if not names:
            continue
        raw = game.read(names[0])
        doc = MapDocument.from_bytes(raw, tmp_path / "shipped-space.ted")
        assert doc.kind == "space" and doc.objects_editable and not doc.editable
        initial = doc.objects
        width, height = doc.space_extent
        obj = next(obj for obj in doc.objects if abs(obj.position[0]) <= width / 2
                   and abs(obj.position[1]) <= height / 2)
        x, y, z = obj.position
        doc.move_object(obj.objectid, x + (1 if x < width / 2 - 1 else -1), y)
        assert doc.dirty and doc.object(obj.objectid).position[2] == z
        assert doc.undo() and doc.objects == initial and not doc.dirty
        assert game.read(names[0]) == raw and not doc.path.exists()
        return
    pytest.skip("No shipped space map found in the game installs")


def test_space_move_rotate_follow_kernel_applicability(space_map):
    """Until the kernel widens object.position/rotation, space moves refuse untouched."""
    doc, raw = space_map
    fields = kernel.import_kernel_module("ted_fields").REGISTRY
    if fields["object.position"].applicability == "both":
        pytest.skip("kernel already applies object fields to space maps")
    assert kernel.object_capabilities("space")[0] is False
    before = (doc.objects, list(doc.pending_object_ops), doc.can_undo)
    with pytest.raises(Exception):
        doc.move_object(11, 0.0, 0.0)
        doc.save()
    doc2 = MapDocument.from_bytes(raw, doc.path)
    with pytest.raises(Exception):
        doc2.rotate_object(11, 45.0)
    assert (doc2.objects, doc2.pending_object_ops) == (MapDocument.from_bytes(raw, doc.path).objects, [])
    assert doc.path.read_bytes() == raw
