"""Greyscale mask import to a texture slot or a passability code through the
polygon-fill write (Phase 8 M7, verification criteria)."""

import os

os.environ["QT_QPA_PLATFORM"] = "offscreen"

import numpy as np
import pytest

pytest.importorskip("PySide6")

from tededit import grey_images, raster_import
from tededit.grey_images import GreyImage
from tededit.controllers.transfer import CHANGED
from tededit.raster_import import MaskImportOptions
from tededit.sidecar import ProtectRegion, Sidecar
from editing_helpers import (LOCKED, app, flat_map, make_editable_map, map_with_locked_slot,  # noqa: F401
                             two_layer_map)
from test_document_save import make_map  # noqa: F401
from test_materialsets import material_map  # noqa: F401
from test_settings import settings_map  # noqa: F401
from transfer_helpers import Host, collect, digest, drain, make_hub, run, state
from tests.png_helpers import png_bytes

QUADRANTS = np.array([[0, 255], [255, 0]])


def _mask(tmp_path, rows, depth=8, name="m.png"):
    path = tmp_path / name
    path.write_bytes(png_bytes(np.asarray(rows), depth=depth))
    return path


def _start(hub, host, path, options):
    host.answers["mask"] = [options]
    hub.prompts.paths.append(str(path))
    return hub.transfer.import_mask()


@pytest.fixture
def host():
    return Host()


def test_threshold_and_stretch():
    image = GreyImage(QUADRANTS.astype(np.uint8), 8, "m.png")
    inside = raster_import.mask_plan(image, (33, 33), 50.0)
    assert inside.shape == (33, 33) and inside.dtype == bool
    world = grey_images.resample(QUADRANTS, 33, 33)[::-1]
    assert np.array_equal(inside, world >= 127.5)
    assert inside[32, 32] and inside[0, 0] and not inside[32, 0] and not inside[0, 32]
    assert raster_import.mask_plan(image, (33, 33), 0.0).all()
    only = raster_import.mask_plan(image, (33, 33), 100.0)
    assert set(zip(*np.nonzero(only))) == {(0, 0), (32, 32)}
    wide = GreyImage((QUADRANTS * 257).astype(np.uint16), 16, "m16.png")
    assert np.array_equal(raster_import.mask_plan(wide, (33, 33), 50.0), inside)


@pytest.mark.parametrize("plane", ["texture", "passability"])
def test_mask_is_one_entry_and_undoes(flat_map, host, tmp_path, plane, app):
    doc = flat_map
    hub = make_hub(doc, host)
    before = digest(doc)
    value = 3 if plane == "texture" else 256
    _start(hub, host, _mask(tmp_path, QUADRANTS), MaskImportOptions(plane, value, 50.0))
    drain(host)
    label = raster_import.TEXTURE_MASK_LABEL if plane == "texture" else raster_import.PASSABILITY_MASK_LABEL
    assert doc.history.labels == (label,)
    expected = raster_import.mask_plan(GreyImage(QUADRANTS.astype(np.uint8), 8, ""), (33, 33), 50.0)
    written = doc.layers == 3 if plane == "texture" else doc.passability == 256
    assert np.array_equal(written, expected)
    doc.undo()
    assert digest(doc) == before


def test_protect_and_family_mask_hold(two_layer_map, host, tmp_path, app):
    doc = two_layer_map               # slot 2 at rows and columns 4-6, slot 0 elsewhere
    doc.set_sidecar(Sidecar((ProtectRegion("Region 1", ((300.0, 300.0), (500.0, 300.0), (500.0, 500.0),
                                                         (300.0, 500.0))),)), label="Protect region")
    doc.save()
    protected = doc.protected.copy()
    hub = make_hub(doc, host)
    hub.texture.set("mask_slots", frozenset({0}))     # slot 2's vertices are refused
    old_layers = doc.layers.copy()
    everywhere = np.full((4, 4), 255)
    _start(hub, host, _mask(tmp_path, everywhere), MaskImportOptions("texture", 5, 50.0))
    drain(host)
    kept = protected | (old_layers == 2)
    assert np.array_equal(doc.layers[kept], old_layers[kept]) and np.all(doc.layers[~kept] == 5)
    hub.passability.set("mask_codes", frozenset({1}))
    doc.apply_shape(slice(0, 2), slice(0, 2), np.zeros((2, 2), np.int16), label="Touch",
                    passability=np.full((2, 2), 32, dtype=doc.passability.dtype))
    old_codes = doc.passability.copy()
    _start(hub, host, _mask(tmp_path, everywhere, name="p.png"), MaskImportOptions("passability", 256, 50.0))
    drain(host)
    kept = protected | (old_codes != 1)
    assert np.array_equal(doc.passability[kept], old_codes[kept]) and np.all(doc.passability[~kept] == 256)


def test_refusals_change_nothing(map_with_locked_slot, host, tmp_path, app):
    doc = map_with_locked_slot
    hub = make_hub(doc, host)
    found = collect(hub)
    path = _mask(tmp_path, QUADRANTS)
    before = state(doc)
    _start(hub, host, path, MaskImportOptions("texture", LOCKED, 50.0))
    drain(host)
    assert state(doc) == before and f"Layer {LOCKED} is locked" in found[-1][1]
    names = list(doc.layer_names)
    unnamed = next(slot for slot in range(len(names)) if slot != LOCKED and not hub.texture.locked(slot))
    names[unnamed] = ""
    doc.layer_names = tuple(names)
    _start(hub, host, path, MaskImportOptions("texture", unnamed, 50.0))
    drain(host)
    assert state(doc) == before and "no texture name" in found[-1][1]
    _start(hub, host, path, MaskImportOptions("passability", 4, 50.0))
    drain(host)
    assert state(doc) == before and "KNOWN_CODES" in found[-1][1]
    _start(hub, host, _mask(tmp_path, np.zeros((3, 3)), name="none.png"), MaskImportOptions("passability", 256, 50.0))
    drain(host)
    assert state(doc) == before and "nothing to change" in found[-1][1]


def test_live_mirror_does_not_apply(flat_map, host, tmp_path, app):
    doc = flat_map
    hub = make_hub(doc, host)
    hub.session_controller.set("mirror", "X")
    corner = np.zeros((5, 5))
    corner[0, 0] = 255                 # the north-west vertex only
    _start(hub, host, _mask(tmp_path, corner), MaskImportOptions("passability", 256, 100.0))
    drain(host)
    assert set(zip(*np.nonzero(doc.passability == 256))) == {(32, 0)}


def test_stale_mask_steps_are_dropped(flat_map, host, tmp_path, app):
    doc = flat_map
    hub = make_hub(doc, host)
    found = collect(hub)
    _start(hub, host, _mask(tmp_path, QUADRANTS), MaskImportOptions("passability", 256, 50.0))
    run(host.take("transfer.mask_read"))
    plan = host.take("transfer.mask_plan")
    doc.apply_shape(slice(0, 2), slice(0, 2), np.ones((2, 2), dtype=np.int16), label="Edit")
    edited = state(doc)
    run(plan)
    assert state(doc) == edited and found[-1] == ("warning", CHANGED)
    # A second mask import supersedes the first one's read.
    _start(hub, host, _mask(tmp_path, QUADRANTS), MaskImportOptions("passability", 256, 50.0))
    first = host.take()
    _start(hub, host, _mask(tmp_path, QUADRANTS), MaskImportOptions("passability", 256, 50.0))
    count = len(host.dialogs)
    run(first)
    assert len(host.dialogs) == count and state(doc) == edited


def test_an_edit_during_the_dialog_queues_no_plan(flat_map, host, tmp_path, app):
    doc = flat_map
    hub = make_hub(doc, host)
    found = collect(hub)

    def edit_then_answer(image):
        doc.apply_shape(slice(0, 2), slice(0, 2), np.ones((2, 2), dtype=np.int16), label="Edit")
        return MaskImportOptions("passability", 256, 50.0)

    _start(hub, host, _mask(tmp_path, QUADRANTS), edit_then_answer)
    run(host.take())
    assert host.jobs == [] and doc.history.labels == ("Edit",) and found[-1] == ("warning", CHANGED)
