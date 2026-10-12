"""Passability command parity, replay and atomic history on kernel fixtures."""

import numpy as np
import pytest

from tededit import brushes, kernel
from tededit.brushes import Brush
from tededit.document import MapDocument
from test_document_save import make_map, fx
from test_map_transform import transform_map, snapshot


@pytest.fixture
def passreset_map(transform_map):
    doc, raw = transform_map
    fmt = kernel.import_kernel_module("ted_format")
    tree = fmt.parse(raw)
    tree.find_all((("c", 1),))[0].body.children.extend(fmt.parse(
        fx.land_bounds((20, 20, 0), (260, 260, 0))).roots)
    raw = tree.to_bytes(use_cache=False)
    doc.path.write_bytes(raw)
    return MapDocument(doc.path), raw


@pytest.mark.parametrize("kind", ["reset_passability", "convert_water"])
def test_exact_kernel_bytes_save_reopen_and_history(passreset_map, kind):
    doc, raw = passreset_map
    module = kernel.import_kernel_module("ted_passreset")
    expected = getattr(module, kind)(raw)
    assert expected != raw
    before = snapshot(doc)
    assert getattr(doc, kind)() is True
    assert doc.preview_bytes == expected
    for name in ("heights", "layers", "light"):
        np.testing.assert_array_equal(getattr(doc, name), getattr(MapDocument.from_bytes(raw), name))
    assert doc.objects == before[3]
    assert not doc.lighting_stale
    node = kernel.import_kernel_module("ted_format").parse(raw).find_all(
        kernel.import_kernel_module("ted_passability").PASSABILITY_PATH)[0]
    start = node.src_span.offset + 8
    end = start + len(node.body.payload)
    assert expected[:start] == raw[:start] and expected[end:] == raw[end:]
    np.testing.assert_array_equal(doc.passability, MapDocument.from_bytes(expected).passability)
    after = snapshot(doc)
    assert len(doc.history.labels) == 1
    assert doc.undo() and snapshot(doc)[:10] == before[:10]
    assert doc.redo() and snapshot(doc) == after
    assert doc.save().written
    assert doc.path.read_bytes() == MapDocument(doc.path).preview_bytes == expected
    assert doc.undo() and doc.preview_bytes == raw
    assert doc.redo() and doc.preview_bytes == expected
    unchanged = snapshot(doc)
    assert getattr(doc, kind)() is False
    assert snapshot(doc) == unchanged


@pytest.mark.parametrize("kind", ["reset_passability", "convert_water"])
def test_unsaved_paint_replayed_in_order(passreset_map, kind):
    doc, raw = passreset_map
    brushes.paint_passability(doc, Brush(radius=25), (80, 80), 2)
    painted = snapshot(doc)
    current = kernel.stage_operations(raw, doc.pending_operations)
    expected = getattr(kernel.import_kernel_module("ted_passreset"), kind)(current)
    assert getattr(doc, kind)()
    assert doc.preview_bytes == expected
    assert doc.undo() and snapshot(doc)[:10] == painted[:10]
    assert doc.redo()
    assert doc.save().written and doc.path.read_bytes() == expected


@pytest.mark.parametrize("kind", ["reset_passability", "convert_water"])
def test_refusal_preserves_redo_and_all_state(transform_map, monkeypatch, kind):
    doc, _ = transform_map
    doc.reset_passability()
    doc.undo()
    before = snapshot(doc)
    module = kernel.import_kernel_module("ted_passreset")
    def refuse(raw):
        raise module.PassResetRefusal("synthetic-refusal", "Cannot transform this map")
    monkeypatch.setattr(module, kind, refuse)
    with pytest.raises(kernel.WriteRefusal) as caught:
        getattr(doc, kind)()
    assert caught.value.error_class == "passability-refused"
    assert str(caught.value) == "synthetic-refusal: Cannot transform this map"
    assert snapshot(doc) == before


def test_missing_water_table_refuses_atomically(make_map):
    doc, _ = make_map()
    before = snapshot(doc)
    with pytest.raises(kernel.WriteRefusal, match="water-table-unreadable"):
        doc.convert_water()
    assert snapshot(doc) == before


@pytest.mark.parametrize("kind", ["reset_passability", "convert_water"])
def test_active_stroke_refused(transform_map, kind):
    doc, _ = transform_map
    doc.begin_stroke("Paint")
    before = snapshot(doc)
    with pytest.raises(kernel.WriteRefusal, match="Finish the stroke"):
        getattr(doc, kind)()
    assert snapshot(doc) == before
