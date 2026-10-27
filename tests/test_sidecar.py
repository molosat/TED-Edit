"""The map sidecar file (P8-D4): format, round trip, unreadable files, transforms."""

import json
import os
from pathlib import Path

import numpy as np
import pytest

from tededit import kernel, sidecar
from tededit.sidecar import ProtectRegion, Sidecar
from test_document_save import fx, make_map  # noqa: F401

SQUARE = ((100.0, 100.0), (300.0, 100.0), (300.0, 300.0), (100.0, 300.0))
TRIANGLE = ((400.0, 400.0), (500.0, 400.0), (450.0, 500.0))


def test_path_for_replaces_the_suffix():
    assert sidecar.path_for(Path("a/Foo.ted")) == Path("a/Foo.tededit.json")


def test_round_trip_keeps_regions_and_unknown_keys(tmp_path):
    value = Sidecar((ProtectRegion("Region 1", SQUARE), ProtectRegion("Region 2", TRIANGLE)),
                    (("layers", '{"x": 1}'),))
    path = tmp_path / "m.tededit.json"
    sidecar.write(path, value)
    assert sidecar.read(path) == (value, ())
    raw = path.read_bytes()
    assert raw.endswith(b"\n") and b"\r" not in raw
    assert json.loads(raw)["layers"] == {"x": 1} and json.loads(raw)["format"] == 1


def test_missing_file_is_empty_without_message(tmp_path):
    assert sidecar.read(tmp_path / "none.tededit.json") == (Sidecar(), ())


GOOD = {"name": "b", "polygon": [list(p) for p in SQUARE]}


@pytest.mark.parametrize("case", ["malformed", "list", "future_format", "bad_region"])
def test_unreadable_file_is_ignored_with_a_message(tmp_path, case):
    path = tmp_path / "m.tededit.json"
    text = {"malformed": "{",
            "list": "[]",
            "future_format": json.dumps({"format": 2, "protect": [GOOD]}),
            "bad_region": json.dumps({"format": 1, "protect": [
                {"name": "a", "polygon": [[0, 0], [1, 1]]}, GOOD]})}[case]
    path.write_text(text, encoding="utf-8")
    value, messages = sidecar.read(path)
    assert len(messages) == 1 and "m.tededit.json" in messages[0]
    if case == "bad_region":
        assert value.protect == (ProtectRegion("b", SQUARE),)
    else:
        assert value.protect == ()
    if case == "future_format":
        assert "format 2" in messages[0]


def test_non_finite_points_drop_the_region():
    value, reasons = sidecar.from_json({"format": 1, "protect": [
        {"name": "a", "polygon": [[0, 0], [float("nan"), 1], [5, 5]]}, GOOD]})
    assert value.protect == (ProtectRegion("b", SQUARE),) and len(reasons) == 1


def test_write_is_atomic(tmp_path, monkeypatch):
    path = tmp_path / "m.tededit.json"
    sidecar.write(path, Sidecar((ProtectRegion("old", SQUARE),)))
    before = path.read_bytes()
    def refuse(*args):
        raise OSError("disk full")
    monkeypatch.setattr(os, "replace", refuse)
    with pytest.raises(OSError):
        sidecar.write(path, Sidecar((ProtectRegion("new", TRIANGLE),)))
    assert path.read_bytes() == before
    assert not (tmp_path / "m.tededit.json.part").exists()


def test_validate_drops_regions_off_the_grid():
    off = ProtectRegion("off", ((1000.0, 0.0), (1200.0, 0.0), (1100.0, 200.0)))
    kept = ProtectRegion("on", SQUARE)
    value, messages = sidecar.validate(Sidecar((off, kept)), (33, 33))
    assert value.protect == (kept,)
    assert messages == ("1 protect region outside the map dropped",)


def test_transform_shift_matches_objects():
    value, _ = sidecar.transform(Sidecar((ProtectRegion("a", SQUARE),)), "shift", dx=2, dy=-1,
                                 old_shape=(33, 33), new_shape=(33, 33))
    assert value.protect[0].polygon == tuple((x + 40, y - 20) for x, y in SQUARE)


def test_transform_rotate_matches_the_kernel_object_rotation(make_map):
    doc, raw = make_map(14, 14, lighting=True)
    fmt = kernel.import_kernel_module("ted_format")
    tree = fmt.parse(raw)
    objects = tree.find_all((("c", 1), ("c", 0x102), ("c", 1)))[0]
    objects.body.children.extend(fmt.parse(fx.modern_object_record(11, 1234, (160, 120, 5), (0, 0, 30))).roots)
    doc.path.write_bytes(tree.to_bytes(use_cache=False))
    from tededit.document import MapDocument
    doc = MapDocument(doc.path)
    region = Sidecar((ProtectRegion("a", ((160.0, 120.0), (200.0, 120.0), (180.0, 180.0))),))
    shape = doc.heights.shape
    doc.rotate_map(90)
    (obj,) = [o for o in doc.objects if o.objectid == 11]
    moved, _ = sidecar.transform(region, "rotate", angle=90.0, old_shape=shape, new_shape=shape)
    assert moved.protect[0].polygon[0] == pytest.approx(tuple(obj.position[:2]), abs=1e-3)


def test_transform_resize_keeps_coordinates_and_validates():
    inside = ProtectRegion("in", SQUARE)
    far = ProtectRegion("far", ((500.0, 500.0), (600.0, 500.0), (550.0, 600.0)))
    value, messages = sidecar.transform(Sidecar((inside, far)), "resize",
                                        old_shape=(33, 33), new_shape=(17, 17))
    assert value.protect == (inside,) and messages == ("1 protect region outside the map dropped",)
    same, none = sidecar.transform(Sidecar((inside,)), "reset_passability",
                                   old_shape=(33, 33), new_shape=(33, 33))
    assert same == Sidecar((inside,)) and none == ()
