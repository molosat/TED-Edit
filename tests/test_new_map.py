"""Generated File New templates, exact minting, and untitled guarded saves."""

import numpy as np
import pytest

from tededit import kernel
from tededit.document import MapDocument, SaveRefused


def minted(kind, size):
    blank = kernel.import_kernel_module("ted_blank")
    canvas = kernel.import_kernel_module("ted_canvas")
    parse = kernel.import_kernel_module("ted_format").parse
    raw = blank.build_new_land() if kind == "land" else blank.build_new_space()
    facts = canvas.validate_template(parse(raw), kind, "new", raw=raw)
    if kind == "land":
        dims, _ = canvas.plan_land_dims(size, None, "new", facts)
        options = {"dims": dims}
    else:
        options = {"extent": canvas.plan_space_extent(size)}
    return canvas.mint_canvas(raw, kind=kind, mode="new", light="replay",
                              facts=facts, **options).staged_bytes


@pytest.mark.parametrize("size,shape", [(None, (156, 156)), ("8x6", (187, 249))])
def test_land_equals_direct_mint(size, shape):
    raw = kernel.new_map_bytes("land", patches=size)
    assert raw == minted("land", size or "5x5")
    doc = MapDocument.from_bytes(raw)
    assert doc.path is None and not doc.dirty and not doc.can_undo
    assert doc.kind == "land" and doc.editable
    assert doc.heights.shape == shape
    assert doc.errors == {}
    assert np.all(doc.light[:156, :156] == 0)


@pytest.mark.parametrize("size", [None, "12000x8000"])
def test_space_equals_direct_mint(size):
    raw = kernel.new_map_bytes("space", extent=size)
    assert raw == minted("space", size or "10000x10000")
    doc = MapDocument.from_bytes(raw)
    assert doc.path is None and not doc.dirty
    assert doc.kind == "space" and doc.objects_editable
    assert doc.heights is None
    expected = tuple(float(axis) for axis in (size or "10000x10000").split("x"))
    assert doc.space_extent == expected


@pytest.mark.parametrize("kind", ["land", "space"])
def test_untitled_save_requires_path_then_writes_exact_bytes(kind, tmp_path):
    doc = MapDocument.new(kind)
    raw = doc.original_bytes
    with pytest.raises(SaveRefused) as caught:
        doc.save()
    assert caught.value.error_class == "path-required"
    assert doc.path is None and not doc.dirty and not list(tmp_path.iterdir())
    path = tmp_path / "new.ted"
    result = doc.save(path)
    assert result.written and result.backup_path is None
    assert path.read_bytes() == raw == doc.original_bytes
    assert doc.path == path and not doc.dirty
    assert not doc.save().written


def test_untitled_save_still_runs_guard_and_refusal_preserves_document(tmp_path, monkeypatch):
    doc = MapDocument.new("land")
    raw = doc.original_bytes
    def refuse(*args, **kwargs):
        raise kernel.WriteRefusal("forced-gate", "Synthetic save refusal")
    monkeypatch.setattr(kernel, "stage_document", refuse)
    path = tmp_path / "new.ted"
    with pytest.raises(SaveRefused, match="forced-gate"):
        doc.save(path)
    assert not path.exists() and doc.path is None and doc.original_bytes == raw


def test_edited_untitled_save_and_source_changed_check(tmp_path):
    doc = MapDocument.new("land")
    doc.heights[10, 10] += 128
    assert doc.dirty
    path = tmp_path / "new.ted"
    assert doc.save(path).written
    assert not doc.dirty and MapDocument.open(path).heights[10, 10] == 128
    saved = doc.original_bytes
    doc.heights[10, 10] += 128
    path.write_bytes(saved + b"external change")
    with pytest.raises(SaveRefused, match="source-changed"):
        doc.save()
    assert doc.dirty and doc.original_bytes == saved
    assert path.read_bytes() == saved + b"external change"


@pytest.mark.parametrize("kind,options,category", [
    ("land", {"patches": "13x5"}, "dims-out-of-range"),
    ("land", {"patches": "0x5"}, "invalid-arguments"),
    ("space", {"extent": "badx10000"}, "extent-invalid"),
    ("space", {"extent": "-1x10000"}, "extent-invalid"),
    ("space", {"extent": "nanx10000"}, "extent-invalid"),
])
def test_new_map_refusals(kind, options, category):
    with pytest.raises(kernel.WriteRefusal) as caught:
        kernel.new_map_bytes(kind, **options)
    assert caught.value.error_class == "new-map-refused"
    assert category in str(caught.value)
