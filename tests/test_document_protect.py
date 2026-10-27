"""Protect regions in every plane writer; the whole-map transforms confirm
with a count (X1, P8-K2)."""

import os

os.environ["QT_QPA_PLATFORM"] = "offscreen"

import numpy as np
import pytest

pytest.importorskip("PySide6")

from tededit import brushes, protection
from tededit.brushes import Brush
from tededit.sidecar import ProtectRegion, Sidecar
from editing_helpers import flat_map, make_editable_map  # noqa: F401
from test_mirror_strokes import hub_for, stroke
from test_map_transform import canvas_map, transform_map  # noqa: F401
from test_document_save import make_map  # noqa: F401

SQUARE = ((100.0, 100.0), (300.0, 100.0), (300.0, 300.0), (100.0, 300.0))
REGION = Sidecar((ProtectRegion("Region 1", SQUARE),))
PLANE = {"Paint texture": "layers", "Paint passability": "passability"}


def protect(doc, value=REGION):
    doc.set_sidecar(value, label="Protect region")
    doc.save()
    assert not doc.dirty
    return doc.protected


@pytest.fixture
def protected_map(tmp_path):
    rng = np.random.default_rng(3)
    heights = rng.integers(-400, 400, (33, 33)).astype(np.int16)
    doc = make_editable_map(tmp_path, heights)
    protect(doc)
    return doc


def snapshot(doc):
    return {name: getattr(doc, name).copy() for name in protection.PLANES}


BRUSHES = ["Raise", "Lower", "Smooth", "Flatten", "Set height", "Noise", "Terrace", "Paint texture",
           "Paint passability"]


@pytest.mark.parametrize("tool", BRUSHES)
def test_brushes_leave_protected_vertices(protected_map, tool):
    doc = protected_map
    mask = doc.protected
    assert mask[10, 10] and not mask[10, 25]
    hub = hub_for(doc)
    settings = {"Paint texture": {"slot": 3}, "Paint passability": {"code": 32}}.get(
        tool, {"radius": 120.0, "strength": 60.0})
    if tool == "Set height":
        settings["target"] = 200.0
    before = snapshot(doc)
    stroke(hub, tool, [(2, 10), (10, 10), (18, 10), (26, 10)], **settings)
    plane = PLANE.get(tool, "heights")
    after = getattr(doc, plane)
    assert (after[mask] == before[plane][mask]).all()
    assert (after[~mask] != before[plane][~mask]).any()


def test_texture_fill_leaves_protected_vertices(protected_map):
    doc = protected_map
    mask = doc.protected
    doc.layers[:] = 0
    doc.save()
    brushes.flood_fill_layer(doc, (25, 25), 2)
    assert (doc.layers[mask] == 0).all() and (doc.layers[~mask] == 2).all()


@pytest.mark.parametrize("tool", ["Ramp", "Plateau"])
def test_ramp_and_plateau_leave_protected_vertices(protected_map, tool):
    doc = protected_map
    mask = doc.protected
    hub = hub_for(doc)
    hub.session_controller.set("tool", tool)
    shape = hub.shape
    before = doc.heights.copy()
    if tool == "Ramp":
        shape.set("ramp_ends", "Typed"); shape.set("ramp_h0", 0.0); shape.set("ramp_h1", 300.0)
        shape.add_point(40.0, 200.0); shape.add_point(600.0, 200.0)
    else:
        shape.set("plateau_target_mode", "Typed"); shape.set("plateau_target", 250.0)
        for corner in ((40.0, 40.0), (600.0, 40.0), (600.0, 600.0), (40.0, 600.0)):
            shape.add_point(*corner)
    assert shape.apply()
    assert (doc.heights[mask] == before[mask]).all()
    assert (doc.heights[~mask] != before[~mask]).any()


def test_mirrored_images_respect_protection(protected_map):
    doc = protected_map
    mask = doc.protected
    hub = hub_for(doc)
    hub.session_controller.set("mirror", "X")
    before = doc.heights.copy()
    # On the right half; its X image lands in the protected square.
    stroke(hub, "Raise", [(22, 8), (22, 12)], radius=80.0, strength=60.0)
    assert (doc.heights[mask] == before[mask]).all()
    image = mask[:, ::-1]
    assert (doc.heights[image] != before[image]).any()


def test_mirror_half_leaves_protected_vertices(protected_map):
    from test_mirror_half import provider_for
    doc = protected_map
    mask = doc.protected
    before = snapshot(doc)
    doc.mirror_half("X", "right", seam=0, renumber=False, provider=provider_for(doc))
    for name, old in before.items():
        assert (getattr(doc, name)[mask] == old[mask]).all(), name
    assert (doc.heights[~mask] != before["heights"][~mask]).any()


def test_river_passability_hook_leaves_protected_vertices(protected_map):
    doc = protected_map
    mask = doc.protected
    before = doc.passability.copy()
    count = doc._apply_plane("passability", slice(0, 33), slice(0, 33),
                             np.full((33, 33), 32, np.uint16), label="Apply river passability")
    assert count == int(np.count_nonzero(~mask & (before != 32)))
    assert (doc.passability[mask] == before[mask]).all() and (doc.passability[~mask] == 32).all()


def test_a_stroke_wholly_inside_a_region_makes_no_entry(protected_map):
    doc = protected_map
    hub = hub_for(doc)
    labels = doc.history.labels
    stroke(hub, "Raise", [(10, 10), (11, 10)], radius=40.0, strength=60.0)
    assert doc.history.labels == labels and not doc.dirty


def test_reset_passability_confirms_with_a_count(protected_map):
    doc = protected_map
    doc.passability[:] = 1
    doc.save()
    before, labels, sidecar = snapshot(doc), doc.history.labels, doc.sidecar
    counts = []
    def decline(count):
        counts.append(count)
        return False
    assert not doc.reset_passability(confirm=decline)
    assert counts and counts[0] > 0
    assert all((getattr(doc, n) == p).all() for n, p in before.items())
    assert doc.sidecar == sidecar and doc.history.labels == labels and not doc.dirty
    assert doc.reset_passability(confirm=lambda count: True)
    mask = doc.protected
    changed = int(np.count_nonzero(mask & ((doc.passability != before["passability"])
                                           | (doc.heights != before["heights"])
                                           | (doc.layers != before["layers"]))))
    assert counts[0] == changed


SMALL = ((40.0, 40.0), (100.0, 40.0), (100.0, 100.0), (40.0, 100.0))
SMALL_REGION = Sidecar((ProtectRegion("Region 1", SMALL),))


@pytest.fixture
def protected_transform_map(transform_map):
    """test_map_transform's 14 x 14 map (hint zones, lighting), with a region."""
    doc, _raw = transform_map
    protect(doc, SMALL_REGION)
    return doc


def test_shift_moves_regions_with_the_map_in_one_entry(protected_transform_map):
    doc = protected_transform_map
    before = snapshot(doc)
    labels = doc.history.labels
    assert doc.shift_map(2, 0, confirm=lambda n: True)
    assert doc.sidecar.protect[0].polygon == tuple((x + 40, y) for x, y in SMALL)
    assert doc.history.labels == (*labels, "Shift map")
    assert doc.undo()
    assert doc.sidecar == SMALL_REGION
    assert all((getattr(doc, n) == p).all() for n, p in before.items())
    assert doc.redo() and doc.sidecar.protect[0].polygon[0] == (80.0, 40.0)


def test_rotate_moves_regions(protected_transform_map):
    doc = protected_transform_map
    assert doc.rotate_map(180, confirm=lambda n: True)
    # The kernel rotates about n * 10 = 140 for 14 vertices.
    assert doc.sidecar.protect[0].polygon[0] == pytest.approx((240.0, 240.0))
    assert doc.undo() and doc.sidecar == SMALL_REGION


def test_resize_keeps_regions_and_drops_those_outside(canvas_map):
    doc, _raw = canvas_map()
    outside = ProtectRegion("Region 2", ((900.0, 900.0), (1000.0, 900.0), (1000.0, 1000.0)))
    protect(doc, Sidecar((*SMALL_REGION.protect, outside)))
    assert doc.resize_map(1, 1, confirm=lambda n: True)
    assert doc.sidecar.protect == SMALL_REGION.protect
    assert any("outside the map" in text for text in doc.sidecar_messages)
    assert doc.undo() and len(doc.sidecar.protect) == 2


def test_shrinking_away_a_protected_region_asks_with_its_count(canvas_map):
    """A region the shrinking Resize crops away entirely is dropped with
    the map; its protected vertices still count as changed, so the user is
    asked, and declining changes nothing."""
    doc, _raw = canvas_map()
    outside = ProtectRegion("Region 2", ((900.0, 900.0), (1000.0, 900.0), (1000.0, 1000.0), (900.0, 1000.0)))
    protect(doc, Sidecar((outside,)))
    expected = int(doc.protected.sum())
    assert expected > 0
    counts = []
    def decline(count):
        counts.append(count)
        return False
    before, labels = snapshot(doc), doc.history.labels
    assert not doc.resize_map(1, 1, confirm=decline)
    assert counts == [expected]
    assert doc.sidecar.protect == (outside,) and doc.history.labels == labels
    assert all((getattr(doc, n) == p).all() for n, p in before.items())


def test_declined_transform_keeps_the_lighting_state(protected_transform_map):
    """Compute shadows after an edit, then decline Reset passability: the
    in-session bake and lighting_stale are as they were."""
    doc = protected_transform_map
    brushes.raise_height(doc, Brush(radius=60, strength=40), (60, 60))
    assert doc.compute_shadows()
    stale, lit, file_lit = doc.lighting_stale, doc._lit_heights.copy(), doc._file_lit_heights
    assert file_lit is not None
    file_lit = file_lit.copy()
    counts = []
    def decline(count):
        counts.append(count)
        return False
    assert not doc.reset_passability(confirm=decline)
    assert counts and counts[0] > 0
    assert doc.lighting_stale == stale
    assert np.array_equal(doc._lit_heights, lit) and np.array_equal(doc._file_lit_heights, file_lit)


def test_no_regions_means_no_prompt(flat_map):
    called = []
    flat_map.passability[:] = 1
    flat_map.save()
    flat_map.reset_passability(confirm=called.append)
    assert called == []


def test_controller_transform_prompts_name_the_count(protected_map):
    doc = protected_map
    doc.passability[:] = 1
    doc.save()
    hub = hub_for(doc)
    before = doc.passability.copy()
    hub.prompts.answers = ["Yes", "No"]
    found = []
    hub.passability.status.connect(lambda level, text: found.append(text))
    hub.passability.reset()
    assert len(hub.prompts.asked) == 2
    assert "protected vertices" in hub.prompts.asked[1][2]
    assert (doc.passability == before).all() and not doc.dirty
    assert found[-1] == "Reset Passability cancelled; nothing changed (protected vertices kept)"


@pytest.mark.parametrize("kind", ["rotate"])
def test_declined_transform_reports_nothing_changed(protected_transform_map, kind):
    """Declining the protection confirm reports that nothing changed, never
    the transform's result ("Map rotated; 0 objects deleted"). Shift and a
    growing Resize carry the regions with their vertices, so they change no
    protected vertex and never ask; Rotate resamples and asks."""
    doc = protected_transform_map
    hub = hub_for(doc)
    found = []
    hub.session_controller.status.connect(lambda level, text: found.append(text))
    before, labels, sidecar = snapshot(doc), doc.history.labels, doc.sidecar
    hub.prompts.answers = ["No"]
    controller = hub.session_controller
    run = {"shift": lambda: controller.shift(2, 0), "rotate": lambda: controller.rotate(180.0),
           "resize": lambda: controller.resize(2, 2)}[kind]
    assert not run()
    assert hub.prompts.asked and "protected vertices" in hub.prompts.asked[-1][2]
    label = {"shift": "Shift map", "rotate": "Rotate map", "resize": "Resize map"}[kind]
    assert found == [f"{label} cancelled; nothing changed (protected vertices kept)"]
    assert not any("rotated" in text or "deleted" in text for text in found)
    assert all((getattr(doc, n) == p).all() for n, p in before.items())
    assert doc.sidecar == sidecar and doc.history.labels == labels and not doc.dirty
