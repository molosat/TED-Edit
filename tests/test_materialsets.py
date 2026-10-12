"""Material-list replacement using the kernel's synthetic TED grammar."""

import numpy as np
import pytest
from copy import deepcopy

from tededit import kernel
from tededit.document import MapDocument, SaveRefused
from test_settings import settings_map, fx


MATERIALS = (("c", 1), ("c", 0x101), ("c", 2))


@pytest.fixture
def material_map(settings_map):
    doc, raw = settings_map
    tree = kernel.import_kernel_module("ted_format").parse(raw)
    tree.find_all(MATERIALS)[0].raw_size_word |= 0x80000000
    raw = tree.to_bytes(use_cache=False)
    doc.path.write_bytes(raw)
    return MapDocument(doc.path), raw


def incoming_tem(raw, *, metadata_only=False):
    fmt = kernel.import_kernel_module("ted_format")
    tree = fmt.parse(raw)
    listing = tree.find_all(MATERIALS)[0]
    for index, slot in enumerate(listing.body.children):
        if not metadata_only:
            for mini in slot.body.minis:
                if mini.mini_id == 12:
                    mini.payload = (f"IMPORTED_{index}".encode() if index in (0, 7, 63) else b"") + b"\0"
        # Unlisted metadata must also affect dirty tracking and survive save.
        opaque = deepcopy(slot.body.minis[0])
        opaque.mini_id, opaque.payload = 0xEE, b"opaque"
        slot.body.minis.append(opaque)
    return kernel.import_kernel_module("ted_materialsets").export_tem(tree.to_bytes(use_cache=False))


def state(doc):
    return (doc._object_snapshot(), doc.layer_names, doc.history.labels, tuple(doc.history._redo),
            doc.history.stroke, doc.dirty, doc._initial_settings_signature)


@pytest.mark.parametrize("metadata_only", [False, True])
def test_load_exact_replacement_save_reopen_and_history(material_map, metadata_only):
    doc, raw = material_map
    module = kernel.import_kernel_module("ted_materialsets")
    tem = incoming_tem(raw, metadata_only=metadata_only)
    expected = module.load_tem(raw, tem)
    original_names = doc.layer_names
    original_cells = doc.layers.copy()
    assert doc.load_material_set(tem) and doc.dirty
    assert doc.preview_bytes == expected
    assert isinstance(doc.pending_operations[-1], kernel.MaterialSetOperation)
    assert doc.history.labels == ("Load material set",)
    assert doc.layer_names == kernel.open_document(doc.path, expected).model.layer_names
    if not metadata_only:
        assert doc.layer_names[7] == "IMPORTED_7" and doc.layer_names[1] == ""
    np.testing.assert_array_equal(doc.layers, original_cells)
    assert doc.export_material_set() == kernel.export_tem(expected) == module.export_tem(expected) == tem
    assert doc.undo() and doc.preview_bytes == raw and doc.layer_names == original_names and not doc.dirty
    assert doc.redo() and doc.preview_bytes == expected and doc.dirty
    assert doc.save().written and not doc.dirty
    assert doc.path.read_bytes() == MapDocument(doc.path).preview_bytes == expected
    assert doc.undo() and doc.preview_bytes == raw and doc.dirty
    assert doc.redo() and not doc.dirty
    assert doc.undo() and doc.save().written and doc.path.read_bytes() == raw


@pytest.mark.parametrize("tem", [b"", b"bad", fx.chunk(2, fx.chunk(3, b"")), fx.chunk(2, b"")])
def test_invalid_tem_refusal_is_atomic_with_redo(material_map, tem):
    doc, raw = material_map
    doc.load_material_set(incoming_tem(raw))
    doc.undo()
    before = state(doc)
    with pytest.raises(kernel.WriteRefusal) as exc:
        doc.load_material_set(tem)
    assert exc.value.error_class == "material-set-refused"
    assert state(doc) == before and doc.can_redo


def test_owned_bytes_and_save_revalidates(material_map, monkeypatch):
    doc, raw = material_map
    tem = bytearray(incoming_tem(raw))
    doc.load_material_set(tem)
    owned = doc.pending_operations[-1].tem
    tem[:] = b"invalid"
    assert isinstance(owned, bytes) and owned == incoming_tem(raw)
    module = kernel.import_kernel_module("ted_materialsets")
    def refuse(raw, tem):
        raise module.MaterialSetRefusal("invalid-material-set", "kernel rejection")
    monkeypatch.setattr(module, "load_tem", refuse)
    before = state(doc)
    with pytest.raises(SaveRefused, match="material-set-refused.*kernel rejection"):
        doc.save()
    assert state(doc) == before and doc.path.read_bytes() == raw


def test_export_noop_and_policy(material_map, monkeypatch):
    doc, raw = material_map
    module = kernel.import_kernel_module("ted_materialsets")
    assert doc.export_material_set() == module.export_tem(raw)
    before = state(doc)
    assert not doc.load_material_set(doc.export_material_set()) and state(doc) == before
    monkeypatch.setattr(MapDocument, "editable", property(lambda self: False))
    for action in (lambda: doc.load_material_set(incoming_tem(raw)), doc.export_material_set):
        with pytest.raises(kernel.WriteRefusal, match="editable land"):
            action()
        assert state(doc) == before
    space = MapDocument.from_bytes(fx.space_map())
    for action in (lambda: space.load_material_set(incoming_tem(raw)), space.export_material_set):
        with pytest.raises(kernel.WriteRefusal, match="editable land"):
            action()
    assert not space.dirty and not space.can_undo


def test_replay_commit_order_with_fields_and_paint(material_map):
    doc, raw = material_map
    tem = incoming_tem(raw)
    doc.set_field("terrain.layer_color", {"slot": 0}, "BEFORE")
    doc.load_material_set(tem)
    doc._apply_plane("layers", slice(0, 1), slice(0, 1), [[7]], label="Paint")
    doc.set_field("terrain.layer_color", {"slot": 7}, "AFTER")
    edit = kernel.import_kernel_module("ted_edit")
    module = kernel.import_kernel_module("ted_materialsets")
    expected, _ = edit.apply_edits(raw, [edit.SetField("terrain.layer_color", {"slot": 0}, "BEFORE")], kind="land")
    expected = module.load_tem(expected, tem)
    plane = kernel.open_document(doc.path, expected).model.layers.copy()
    plane[0, 0] = 7
    expected = kernel.stage_document(expected, {"layers": plane})
    expected, _ = edit.apply_edits(expected, [edit.SetField("terrain.layer_color", {"slot": 7}, "AFTER")], kind="land")
    assert doc.save().written and doc.path.read_bytes() == expected
