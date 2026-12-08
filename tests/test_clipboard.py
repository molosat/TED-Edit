"""Object clipboard arithmetic and transactions on kernel synthetic maps."""

from dataclasses import replace
import struct

import numpy as np
import pytest
from PySide6.QtWidgets import QApplication

from tededit import kernel
from tededit.document import MapDocument
from tededit.object_layers import Group, UserLayer, group_layer, layer_of, with_assignment
from tededit.templates import TemplateProvider
from editing_helpers import app, layered, object_map as editable_map  # noqa: F401 (app fixture)
from test_mirror_strokes import hub_for
from test_objects import NAMES, crc, fx, object_map, space_map
from test_xml_templates import catalogue

GROUP_PASTE_POINT_WORLD = (60.0, 60.0)


@pytest.mark.parametrize("operation,label", [("duplicate", "Duplicate objects"), ("paste", "Paste objects")])
@pytest.mark.parametrize("whole", [True, False])
def test_controller_copies_only_whole_groups(
    app: QApplication, operation: str, label: str, whole: bool,
) -> None:
    document: MapDocument = editable_map()
    hub = hub_for(document)
    hub.objects.provider = TemplateProvider(document, NAMES)
    group = Group("Bridge", (11, 12))
    layer = UserLayer("Scenery", (11, 12, 13))
    layered(document, groups=(group,), layers=(layer,))
    before = document.sidecar
    labels: tuple[str, ...] = document.history.labels
    hub.objects.select((12, 11, 13) if whole else (11, 13))
    if operation == "paste":
        assert hub.objects.copy()
        assert document.history.labels == labels
        ids = hub.objects.paste(GROUP_PASTE_POINT_WORLD)
    else:
        ids = hub.objects.duplicate()

    assert ids is not None and len(ids) == (3 if whole else 2)
    after = document.sidecar
    if whole:
        original, copied = after.groups
        assert original == group and copied.name != group.name
        assert set(copied.members) == set(ids[:-1])
        assert group_layer(after, copied) is after.layers[0]
    else:
        assert after.groups == (group,)
        assert all(layer_of(after, oid) is None for oid in ids)
    assert layer_of(after, ids[-1]) is None
    assert document.history.labels == (*labels, label)
    assert document.undo() and document.sidecar == before
    assert not set(ids).intersection(placed.objectid for placed in document.objects)
    assert document.redo() and document.sidecar == after


def test_part_of_a_copied_group_can_fall_outside_the_map(object_map: tuple[MapDocument, bytes]) -> None:
    document, _ = object_map
    group = Group("Bridge", (11, 12))
    layered(document, groups=(group,), layers=(UserLayer("Scenery", (11, 12)),))
    provider = TemplateProvider(document, NAMES)
    clipboard = document.copy_objects((12, 11))
    near_corner_world = 110.0
    new_id, = document.paste_objects(provider, clipboard, near_corner_world, near_corner_world)
    assert document.sidecar.groups == (group,)
    assert layer_of(document.sidecar, new_id) is None


def test_whole_group_paste_carries_its_layer_to_another_map(object_map: tuple[MapDocument, bytes]) -> None:
    source, raw = object_map
    group = Group("Bridge", (11, 12))
    layer = UserLayer("Scenery", group.members, colour="#123456")
    layered(source, groups=(group,), layers=(layer,))
    clipboard = source.copy_objects(group.members, provider=TemplateProvider(source, NAMES))
    assert source.set_sidecar(with_assignment(source.sidecar, group.members, None), label="Remove from layer")

    target = MapDocument.from_bytes(raw)
    ids: list[int] = target.paste_objects(TemplateProvider(target, NAMES), clipboard, *GROUP_PASTE_POINT_WORLD)
    copied, = target.sidecar.groups
    assert copied.members == tuple(ids)
    assert target.sidecar.layers == (replace(layer, members=tuple(ids)),)
    assert target.history.labels == ("Paste objects",)
    assert target.undo() and not target.sidecar.layers and not target.sidecar.groups


def test_repeated_clipboard_ids_do_not_create_overlapping_groups(object_map: tuple[MapDocument, bytes]) -> None:
    document, _ = object_map
    group = Group("Bridge", (11, 12))
    layered(document, groups=(group,), layers=(UserLayer("Scenery", group.members),))
    provider = TemplateProvider(document, NAMES)
    clipboard = document.copy_objects((11, 11, 12), provider=provider)
    ids: list[int] = document.paste_objects(provider, clipboard, *GROUP_PASTE_POINT_WORLD)
    original, copied = document.sidecar.groups
    assert original == group and copied.members == tuple(ids[1:])
    assert layer_of(document.sidecar, ids[0]) is None


def paste_selection(doc, provider, clipboard, *point):
    # Selection is session-owned; the controller publishes pasted ids.
    from tededit.controllers import Controllers
    from tededit.session import Session
    hub = Controllers(Session()); hub.session.set_document("map",doc)
    hub.objects.provider = provider; hub.objects.clipboard = clipboard
    return hub.objects.paste(point)


def test_centroid_binary32_selection_order():
    positions = [(20, 20, 16777216), (21, 21, 1), (22, 22, -16777216)]
    doc = MapDocument.from_bytes(fx.land_map(*[
        fx.modern_object_record(i + 1, crc("PROP_A"), p, (3, 4, 5))
        for i, p in enumerate(positions)]))
    clipboard = doc.copy_objects([1, 2, 3], provider=TemplateProvider(doc, NAMES))
    # Sequential binary32 accumulation loses the middle 1. A binary64
    # centroid would leave the second relative z at float32(2/3).
    assert clipboard[1].position[2] == 1.
    assert clipboard[1].position[2] != float(np.float32(1 - 1 / 3))
    assert [entry.source.objectid for entry in clipboard] == [1, 2, 3]
    reordered = doc.copy_objects([1, 3, 2])
    assert reordered[2].position[2] == float(np.float32(np.float32(1) - np.float32(1 / 3)))
    assert not doc.dirty and not doc.history.labels


@pytest.mark.parametrize("resolve_on_copy", [False, True])
def test_paste_land_sampler_rotation_undo_redo_save(object_map, resolve_on_copy):
    doc, _ = object_map
    provider = TemplateProvider(doc, NAMES)
    clipboard = doc.copy_objects([12, 11], **({"provider": provider} if resolve_on_copy else {}))
    before = doc.objects
    # Terrain edits after copying must affect paste height.
    doc.heights[2, 2] += 123
    grid = kernel._modules().terrain.read_height_grid(doc.tree)
    grid = replace(grid, s16_values=tuple(int(v) for v in doc.heights.ravel()))
    sampler = kernel.import_kernel_module("ted_heightmap")._terrain_height
    ids = paste_selection(doc, provider, clipboard, 60.12345, 65.98765, 500)
    assert len(ids) == 2 and doc.selection == set(ids)
    assert doc.history.labels == ("Paste objects",)
    for oid, entry in zip(ids, clipboard):
        obj = doc.object(oid)
        x = float(np.float32(np.float32(entry.position[0]) + np.float32(60.12345)))
        y = float(np.float32(np.float32(entry.position[1]) + np.float32(65.98765)))
        assert obj.position == (x, y, float(sampler(grid, x, y)))
        assert obj.rotation == entry.rotation
        assert obj.type_crc == entry.source.type_crc
    pasted = doc.objects
    assert doc.undo() and doc.objects == before
    assert doc.redo() and doc.objects == pasted
    doc.save()
    assert MapDocument(doc.path).objects == pasted


@pytest.mark.parametrize("point", [(0, 70), (140, 70), (70, 0), (70, 140),
                                   (-1, 70), (141, 70), (70, -1), (70, 141)])
def test_strict_land_extents_and_no_empty_history(object_map, point):
    doc, _ = object_map
    provider = TemplateProvider(doc, NAMES)
    clipboard = doc.copy_objects([11])
    before = doc.objects
    assert doc.paste_objects(provider, clipboard, *point) == []
    assert doc.objects == before and not doc.history.labels


def test_partial_paste_keeps_order_and_selection(object_map):
    doc, _ = object_map
    provider = TemplateProvider(doc, NAMES)
    clipboard = doc.copy_objects([12, 11])
    ids = paste_selection(doc, provider, clipboard, 110, 110)
    assert len(ids) == 1
    assert doc.object(ids[0]).type_crc == doc.object(11).type_crc
    assert doc.object(ids[0]).rotation == doc.object(11).rotation
    assert doc.selection == set(ids) and doc.history.labels == ("Paste objects",)


@pytest.mark.parametrize("resolve_on_copy", [False, True])
def test_clipboard_survives_source_edits_and_deletion(object_map, resolve_on_copy):
    doc, _ = object_map
    provider = TemplateProvider(doc, NAMES)
    clipboard = doc.copy_objects([11], **({"provider": provider} if resolve_on_copy else {}))
    doc.rotate_object(11, 99)
    doc.move_object(11, 100, 100)
    doc.delete_object(11)
    ids = doc.paste_objects(provider, clipboard, 50, 50)
    assert doc.object(ids[0]).rotation == (3, 4, 15)
    assert doc.object(ids[0]).position[:2] == (50, 50)
    doc.save()
    assert MapDocument(doc.path).objects == doc.objects


def test_space_z_binary32_and_strict_extents(space_map):
    doc, _ = space_map
    provider = TemplateProvider(doc, NAMES)
    clipboard = doc.copy_objects([11, 12], provider=provider)
    ids = doc.paste_objects(provider, clipboard, 0, 0, 0.12345678)
    assert len(ids) == 2
    for oid, entry in zip(ids, clipboard):
        assert doc.object(oid).position[2] == float(np.float32(
            np.float32(entry.position[2]) + np.float32(0.12345678)))
        assert doc.object(oid).rotation == entry.rotation
    single = doc.copy_objects([11], provider=provider)
    width, height = doc.space_extent
    for x, y in [(-width / 2, 0), (width / 2, 0), (0, -height / 2), (0, height / 2)]:
        assert doc.paste_objects(provider, single, x, y) == []


def test_empty_clipboard_is_noop(object_map):
    doc, _ = object_map
    doc.selection = {11}
    assert doc.copy_objects([]) == []
    assert doc.paste_objects(TemplateProvider(doc, NAMES), [], 50, 50) == []
    assert doc.selection == {11} and not doc.history.labels


@pytest.mark.parametrize("xml_state", ["unavailable", "fresh", "missing", "keyerror"])
@pytest.mark.parametrize("resolve_on_copy", [False, True])
def test_source_owner_and_properties(tmp_path, catalogue, monkeypatch, xml_state, resolve_on_copy):
    templates = kernel.import_kernel_module("ted_templates")
    fmt = kernel.import_kernel_module("ted_format")
    tree, record = templates.parse_record(fx.modern_object_record(
        11, crc("PROP_A"), (20, 20, 0), (3, 4, 15)))
    minis = templates.record_minis(record)
    minis.extend([
        # a new mini's span (RelSpan since kernel RT7, SrcSpan before)
        fmt.MiniNode(0x02, struct.pack("<I", 3), getattr(fmt, "RelSpan", fmt.SrcSpan)(0, 0)),
        fmt.MiniNode(0x03, struct.pack("<f", .625), getattr(fmt, "RelSpan", fmt.SrcSpan)(0, 0)),
    ])
    # parse_record wraps the framed record in three synthetic containers.
    record_bytes = tree.to_bytes(use_cache=False)[24:]
    doc = MapDocument.from_bytes(fx.land_map(record_bytes, fx.modern_object_record(
        12, crc("PROP_A"), (40, 40, 0), (0, 0, 0))), tmp_path / "properties.ted")
    provider = TemplateProvider(doc, NAMES)
    if xml_state != "unavailable":
        provider.xml = catalogue
    clipboard = doc.copy_objects([11], **({"provider": provider} if resolve_on_copy else {}))
    if xml_state == "missing":
        provider.xml = replace(catalogue, definitions={
            name: definition for name, definition in catalogue.definitions.items() if name != "PROP_A"})
    elif xml_state == "keyerror":
        resolve = provider.resolve
        def missing(choice):
            if choice.source == "xml":
                raise KeyError(choice.name)
            return resolve(choice)
        monkeypatch.setattr(provider, "resolve", missing)
    doc.delete_object(11)
    before = doc.objects
    oid, = doc.paste_objects(provider, clipboard, 30, 30)
    operation = doc.pending_object_ops[-1]
    index, pasted = provider.from_map(oid)
    if xml_state == "fresh":
        synth = kernel.import_kernel_module("ted_object_synth")
        fresh = synth.fresh_template(catalogue.definitions, catalogue.factions, "PROP_A", "land")
        assert operation.template.record_bytes == fresh.record_bytes
        assert index.templates["PROP_A"].record_bytes == templates.normalize_record(fresh.record_bytes)
        assert not operation.in_map and doc.paste_clone_count == 0
    else:
        captured = (clipboard[0].template.record_bytes if resolve_on_copy else clipboard[0].record_bytes)
        assert pasted.record_bytes == captured
        assert operation.in_map and doc.paste_clone_count == 1
    _, clone = templates.parse_record(pasted.record_bytes)
    values = {m.mini_id: m.payload for m in templates.record_minis(clone)}
    if xml_state != "fresh":
        assert struct.unpack("<I", values[0x02]) == (3,)
        assert struct.unpack("<f", values[0x03]) == (.625,)
    assert doc.object(oid).rotation == (3, 4, 15)
    after = doc.objects
    assert doc.history.labels == ("Delete objects", "Paste objects")
    assert doc.undo() and doc.objects == before
    assert doc.redo() and doc.objects == after
    doc.save()
    reopened = MapDocument(doc.path)
    assert TemplateProvider(reopened, NAMES).from_map(oid)[1].record_bytes == pasted.record_bytes


def test_land_clipboard_uses_target_space_kind(catalogue):
    source = MapDocument.from_bytes(fx.land_map(fx.modern_object_record(
        11, crc("XML_ONLY"), (20, 20, 0), (3, 4, 15))))
    provider = TemplateProvider(source)
    provider.xml = catalogue
    clipboard = source.copy_objects([11], provider=provider)
    assert clipboard[0].template.type_name == "XML_ONLY"
    target = MapDocument.from_bytes(fx.space_map())
    # Even a source-bound provider must synthesize for the target document.
    oid, = target.paste_objects(provider, clipboard, 0, 0, 123)
    op = target.pending_object_ops[-1]
    synth = kernel.import_kernel_module("ted_object_synth")
    assert op.template.record_bytes == synth.fresh_template(
        catalogue.definitions, catalogue.factions, "XML_ONLY", "space").record_bytes
    assert op.template.kind == "space" and not op.in_map
    assert target.object(oid).position == (0, 0, 123)
    assert target.object(oid).rotation == (3, 4, 15)
    assert provider.document is source
