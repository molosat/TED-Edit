"""The generators' snapshot, inputs and jobs (Phase 8 X10, M10 Decision 4)."""

import dataclasses
import weakref

import numpy as np
import pytest

from tededit import erosion, generators, masking, paint_rules, raster, shaping, slope_rule, symmetry_check
from tededit.d3d import overlays as ov
from tededit.paint_rules import PaintRule
from tededit.progress import Cancelled, Progress
from tededit.scatter import Filters
from generator_helpers import SCALE, generator_map, ridge_heights

SQUARE = ((100.0, 100.0), (300.0, 100.0), (300.0, 300.0), (100.0, 300.0))
TRIANGLE = ((20.0, 20.0), (620.0, 60.0), (240.0, 600.0))
BOWTIE = ((0.0, 0.0), (640.0, 640.0), (640.0, 0.0), (0.0, 640.0))      # self-intersecting: even-odd
HEIGHT_MASK = Filters(codes=None, skip_occupied=False, height_min=0.0, invert=True)
SLOT_MASK = Filters(codes=None, skip_occupied=False, slots=frozenset({0, 1}))
RULES = (PaintRule("rock", slope_min=20.0),
         PaintRule("sand", height_max=0.0, blend=60.0),
         PaintRule("GRASS", on_textures=("rock",), invert=True, height_min=30.0))


def job_inputs(doc, kind, params, *, polygon=None, filters=masking.MASK_OFF):
    scope = "Whole map" if polygon is None else "Polygon"
    return generators.JobInputs(kind, weakref.ref(doc), doc.revision, scope, polygon, filters, params)


def thermal(talus=20.0, iterations=20, update_passability=False):
    return dataclasses.replace(erosion.default_for(erosion.THERMAL), talus=talus, iterations=iterations,
                               update_passability=update_passability)


def hydraulic(iterations=30):
    return dataclasses.replace(erosion.default_for(erosion.HYDRAULIC), iterations=iterations, rain=2.0,
                               solubility=0.3)


def seeded_layers(n, seed=4):
    return np.random.default_rng(seed).integers(0, 4, (n, n)).astype(np.int16)


def grown(mask):
    """``mask`` dilated by one vertex (8-neighbourhood), computed here on its own."""
    out = mask.copy()
    n, m = mask.shape
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            src = mask[max(0, -dy):n - max(0, dy), max(0, -dx):m - max(0, dx)]
            out[max(0, dy):n - max(0, -dy), max(0, dx):m - max(0, -dx)] |= src
    return out


def sampled(surface):
    return (np.rint(surface.y / shaping.CELL).astype(int), np.rint(surface.x / shaping.CELL).astype(int))


# --- the snapshot and the editable mask -----------------------------------------

def test_snapshot_is_a_read_only_copy(tmp_path):
    doc = generator_map(tmp_path, protect=(SQUARE,), locked=(3,), layers=seeded_layers(33))
    snap = generators.take_snapshot(doc, frozenset({3}))
    for name in ("heights", "layers", "passability", "protected"):
        plane, source = getattr(snap, name), getattr(doc, name)
        assert plane is not None and not np.shares_memory(plane, source), name
        assert not plane.flags.writeable, name
        assert plane.dtype == source.dtype and np.array_equal(plane, source), name
        with pytest.raises(ValueError):
            plane[0, 0] = 1
    assert snap.heights.dtype == np.int16 and snap.layers.dtype == np.uint8
    assert snap.passability.dtype == np.uint16 and snap.protected.dtype == bool
    assert snap.layer_names == tuple(doc.layer_names) and snap.layer_names[:4] == ("grass", "rock", "sand", "snow")
    assert snap.locked_slots == frozenset({3}) and snap.zones is doc.zones and snap.height_scale == doc.height_scale
    with pytest.raises(dataclasses.FrozenInstanceError):
        snap.heights = None
    before = {name: getattr(snap, name).copy() for name in ("heights", "layers", "passability")}
    doc.apply_shape(slice(0, 4), slice(20, 24), np.full((4, 4), 1234, np.int16), label="Edit",
                    passability=np.full((4, 4), 0x100, np.uint16))
    doc.heights[30, 30] = 999       # even a direct write to the document's plane
    assert doc.heights[0, 20] == 1234 and doc.passability[0, 20] == 0x100
    for name, plane in before.items():
        assert np.array_equal(getattr(snap, name), plane), name


def _expected_whole(doc, world, x, y):
    return np.ones(world.shape, bool)


def _expected_polygon(doc, world, x, y):
    return shaping.inside_polygon(list(BOWTIE), x, y)


def _expected_height_mask(doc, world, x, y):
    return ~(world >= 0.0)


def _expected_protect(doc, world, x, y):
    return ~doc.protected


def _expected_all(doc, world, x, y):
    return shaping.inside_polygon(list(TRIANGLE), x, y) & (world < 0.0) & ~doc.protected


@pytest.mark.parametrize("polygon, filters, protect, expected", [
    (None, masking.MASK_OFF, (), _expected_whole),
    (BOWTIE, masking.MASK_OFF, (), _expected_polygon),
    (None, HEIGHT_MASK, (), _expected_height_mask),
    (None, masking.MASK_OFF, (SQUARE,), _expected_protect),
    (TRIANGLE, HEIGHT_MASK, (SQUARE,), _expected_all),
], ids=["whole map", "polygon (even-odd)", "height mask, Invert", "protect region", "all three"])
def test_editable_mask_table(tmp_path, polygon, filters, protect, expected):
    doc = generator_map(tmp_path, protect=protect)
    snap = generators.take_snapshot(doc, frozenset())
    x, y = shaping._grid(slice(0, 33), slice(0, 33))
    world = doc.heights.astype(np.float64) * doc.height_scale
    mask = generators.editable_mask(snap, polygon, filters)
    want = np.broadcast_to(expected(doc, world, x, y), world.shape)
    assert mask.dtype == bool and mask.shape == (33, 33)
    assert np.array_equal(mask, want)
    assert mask.any() and (polygon is None and not protect and filters is masking.MASK_OFF or not mask.all())
    if doc.protected is not None:
        assert doc.protected.any() and not mask[doc.protected].any()


def test_a_polygon_under_three_corners_edits_nothing(tmp_path):
    snap = generators.take_snapshot(generator_map(tmp_path), frozenset())
    assert not generators.editable_mask(snap, ((0.0, 0.0), (200.0, 200.0), (0.0, 0.0)), masking.MASK_OFF).any()


# --- erosion --------------------------------------------------------------------

@pytest.mark.parametrize("params", [thermal(), hydraulic()], ids=["thermal", "hydraulic"])
def test_erosion_job_keeps_what_it_may_not_touch(tmp_path, params):
    doc = generator_map(tmp_path, protect=(SQUARE,))
    snap = generators.take_snapshot(doc, frozenset())
    filters = Filters(codes=None, skip_occupied=False, height_max=40.0)
    inputs = job_inputs(doc, "erosion", params, polygon=TRIANGLE, filters=filters)
    preview = generators.erosion_job(snap, inputs, Progress(params.iterations))
    old = snap.heights
    editable = generators.editable_mask(snap, TRIANGLE, filters)
    assert editable.any() and not editable.all()
    assert preview.inputs is inputs
    assert preview.heights.dtype == np.int16 and preview.heights.shape == old.shape
    assert np.array_equal(preview.heights[~editable], old[~editable])
    x, y = shaping._grid(slice(0, 33), slice(0, 33))
    kept = doc.protected | ~shaping.inside_polygon(list(TRIANGLE), x, y) | (old * SCALE > 40.0)
    assert np.array_equal(preview.heights[kept], old[kept])         # each, judged on its own
    differ = preview.heights != old
    assert preview.changed == int(np.count_nonzero(differ)) > 0
    # The pass's own result, quantised; vertices whose world height did not move keep their int16.
    world = old.astype(np.float64) * snap.height_scale
    run = (erosion.thermal(world, editable, params.talus, params.iterations, Progress(params.iterations))
           if params.kind == erosion.THERMAL else
           erosion.hydraulic(world, editable, params.rain, params.solubility, params.iterations,
                             Progress(params.iterations)))
    quantised, clamps = erosion.to_heights(run, snap.height_scale)
    assert np.array_equal(preview.heights, np.where(run != world, quantised, old))
    assert preview.clamps == clamps == 0 and preview.passability is None
    delta = (preview.heights.astype(np.float64) - old) * snap.height_scale
    assert preview.lowest == pytest.approx(delta.min()) and preview.lowest < 0
    assert preview.highest == pytest.approx(delta.max()) and preview.highest > 0
    assert preview.rgba.shape == (33, 33, 4) and preview.rgba.dtype == np.uint8
    assert np.array_equal(preview.rgba[..., 3] == 0, ~differ)
    assert (preview.rgba[delta < 0] == (*generators.CUT_RGB, 255)).all()
    assert (preview.rgba[delta > 0] == (*generators.FILL_RGB, 255)).all()
    assert preview.summary == (f"Erosion preview: {preview.changed:,} vertices change (cut up to "
                               f"{abs(preview.lowest):.1f}, fill up to {preview.highest:.1f} world units)")
    assert "cut up to -" not in preview.summary      # cut and fill are magnitudes
    for name in ("heights", "rgba"):
        assert not np.shares_memory(getattr(preview, name), old)


def test_erosion_summary_names_the_clamps(tmp_path, monkeypatch):
    """The clamp count is to_heights' (a conserving pass rarely clamps, so it is forced here)."""
    real = erosion.to_heights
    monkeypatch.setattr(erosion, "to_heights", lambda world, scale: (real(world, scale)[0], 1234))
    doc = generator_map(tmp_path)
    snap = generators.take_snapshot(doc, frozenset())
    preview = generators.erosion_job(snap, job_inputs(doc, "erosion", thermal()), Progress(20))
    assert preview.clamps == 1234 and preview.changed > 0
    assert preview.summary == (f"Erosion preview: {preview.changed:,} vertices change (cut up to "
                               f"{abs(preview.lowest):.1f}, fill up to {preview.highest:.1f} world units); "
                               "1,234 vertices clamped at the height limits")


def test_update_passability_is_slope_codes_only(tmp_path):
    rng = np.random.default_rng(11)
    codes = rng.choice(np.array([0x1, 0x2, 0x20, 0x100, 0x80], np.uint16), (33, 33))
    doc = generator_map(tmp_path, protect=(SQUARE,), passability=codes)
    snap = generators.take_snapshot(doc, frozenset())
    inputs = job_inputs(doc, "erosion", thermal(talus=10.0, update_passability=True))
    preview = generators.erosion_job(snap, inputs, Progress(20))
    old, new = snap.passability, preview.passability
    assert new is not None and new.dtype == np.uint16 and new.shape == old.shape
    editable = generators.editable_mask(snap, None, masking.MASK_OFF)
    touched = grown(preview.heights != snap.heights) & editable
    assert touched.any() and not touched.all()
    reset = slope_rule.reset_slope_codes(old, preview.heights)
    assert np.array_equal(new[touched], reset[touched])
    assert np.array_equal(new[~touched], old[~touched])
    other = ~np.isin(old, (0x1, 0x2))
    assert np.array_equal(new[other], old[other])
    assert (new != old).any()
    assert not np.shares_memory(new, old)
    off = generators.erosion_job(snap, job_inputs(doc, "erosion", thermal(talus=10.0)), Progress(20))
    assert off.passability is None and np.array_equal(off.heights, preview.heights)


def test_preview_planes_are_read_only(tmp_path):
    """Final review (Minor 10): the planes Apply commits cannot be written
    after the job."""
    doc = generator_map(tmp_path, layers=seeded_layers(33))
    snap = generators.take_snapshot(doc, frozenset())
    erosion_preview = generators.erosion_job(snap, job_inputs(doc, "erosion", thermal(update_passability=True)),
                                             Progress(20))
    paint = generators.paint_job(snap, job_inputs(doc, "autopaint", (RULES, 5)), Progress(len(RULES)))
    planes = (erosion_preview.heights, erosion_preview.passability, paint.layers)
    for plane in planes:
        assert plane is not None and not plane.flags.writeable
        with pytest.raises(ValueError):
            plane[0, 0] = 1


# --- auto-paint -----------------------------------------------------------------

def test_paint_job_matches_plan(tmp_path):
    layers = seeded_layers(33)
    doc = generator_map(tmp_path, protect=(SQUARE,), locked=(3,), layers=layers)
    locked = frozenset({3})
    snap = generators.take_snapshot(doc, locked)
    inputs = job_inputs(doc, "autopaint", (RULES, 5), polygon=TRIANGLE, filters=SLOT_MASK)
    preview = generators.paint_job(snap, inputs, Progress(len(RULES)))
    heights = snap.heights
    editable = generators.editable_mask(snap, TRIANGLE, SLOT_MASK)
    slots = paint_rules.resolve(RULES, snap.layer_names, locked)
    want, counts = paint_rules.plan(heights.astype(np.float64) * snap.height_scale, slope_rule.slope_plane(heights),
                                    snap.passability, snap.layers, RULES, slots,
                                    paint_rules.slot_names(snap.layer_names), locked, 5, editable,
                                    Progress(len(RULES)))
    assert preview.inputs is inputs
    assert preview.layers.dtype == np.uint8 and np.array_equal(preview.layers, want)
    assert preview.counts == counts and sum(counts) > 0
    differ = preview.layers != snap.layers
    assert preview.changed == int(np.count_nonzero(differ)) > 0
    assert not differ[~editable].any() and not differ[snap.layers == 3].any()
    palette = raster.slot_palette()
    assert np.array_equal(preview.rgba[differ], palette[preview.layers[differ]])
    assert np.array_equal(preview.rgba[..., 3] == 0, ~differ)
    rules = ", ".join(f"rule {i}: {count:,}" for i, count in enumerate(counts, 1))
    assert preview.summary == f"Auto-paint preview: {preview.changed:,} vertices change texture; {rules}"


def test_paint_job_refuses_an_unknown_texture(tmp_path):
    doc = generator_map(tmp_path)
    snap = generators.take_snapshot(doc, frozenset())
    with pytest.raises(paint_rules.RuleRefusal, match="Rule 1: the texture gravel has no slot"):
        generators.paint_job(snap, job_inputs(doc, "autopaint", ((PaintRule("gravel"),), 1)), Progress(1))


# --- the shared builders --------------------------------------------------------

def test_surface_and_mesh_from_the_shared_builders(tmp_path):
    doc = generator_map(tmp_path, protect=(SQUARE,), layers=seeded_layers(33))
    snap = generators.take_snapshot(doc, frozenset())
    preview = generators.erosion_job(snap, job_inputs(doc, "erosion", thermal()), Progress(20))
    surface = preview.surface
    assert isinstance(surface, shaping.PredictedSurface)
    iy, ix = sampled(surface)
    assert np.array_equal(iy, np.arange(33)) and np.array_equal(ix, np.arange(33))
    assert np.array_equal(surface.z, preview.heights.astype(np.float64)[np.ix_(iy, ix)] * snap.height_scale)
    differ = preview.heights != snap.heights
    assert np.array_equal(surface.weight, differ.astype(np.float32))
    delta = preview.heights.astype(np.int32) - snap.heights
    colours = np.full(differ.shape, ov.SHAPE_SURFACE_COLOUR, np.uint32)
    colours[delta < 0] = ov.argb(tuple(v / 255 for v in generators.CUT_RGB), ov.SHAPE_SURFACE_ALPHA)
    colours[delta > 0] = ov.argb(tuple(v / 255 for v in generators.FILL_RGB), ov.SHAPE_SURFACE_ALPHA)
    vertices, indices = ov.shape_surface_mesh(surface, argb=colours)
    assert len(indices) and np.array_equal(preview.vertices, vertices) and np.array_equal(preview.indices, indices)

    paint = generators.paint_job(snap, job_inputs(doc, "autopaint", (RULES, 5)), Progress(3))
    world = snap.heights.astype(np.float64) * snap.height_scale
    vertices, indices = symmetry_check.symmetry_mesh(world, paint.rgba)
    assert len(indices) and np.array_equal(paint.vertices, vertices) and np.array_equal(paint.indices, indices)


@pytest.mark.parametrize("n", [249, 513])
def test_surface_sampling_budget(tmp_path, n):
    doc = generator_map(tmp_path, n, heights=ridge_heights(n))
    snap = generators.take_snapshot(doc, frozenset())
    preview = generators.erosion_job(snap, job_inputs(doc, "erosion", thermal(talus=5.0, iterations=1)),
                                     Progress(1))
    surface = preview.surface
    assert surface.z.size <= generators.PREVIEW_VERTICES
    iy, ix = sampled(surface)
    if n == 249:
        assert surface.z.shape == (n, n)
    else:
        assert surface.z.shape[0] < n and iy[-1] == n - 1 and ix[-1] == n - 1
    assert np.array_equal(surface.z, preview.heights.astype(np.float64)[np.ix_(iy, ix)] * snap.height_scale)


# --- nothing to do, and cancel --------------------------------------------------

def test_nothing_changes_summary(tmp_path):
    doc = generator_map(tmp_path, heights=np.zeros((33, 33), np.int16))
    snap = generators.take_snapshot(doc, frozenset())
    for params in (thermal(talus=0.0), hydraulic()):
        preview = generators.erosion_job(snap, job_inputs(doc, "erosion", params), Progress(params.iterations))
        assert preview.changed == 0 and np.array_equal(preview.heights, snap.heights)
        assert preview.summary == ("Erosion changes nothing here (the scope, the mask and the protect regions "
                                   "keep every vertex, or the terrain is already stable)")
        assert not preview.rgba.any() and not len(preview.indices) and not len(preview.vertices)
        assert preview.lowest == 0.0 and preview.highest == 0.0
    paint = generators.paint_job(snap, job_inputs(doc, "autopaint", ((PaintRule("grass"),), 1)), Progress(1))
    assert paint.changed == 0 and paint.counts == (33 * 33,)
    assert paint.summary == "Auto-paint changes nothing here"
    assert not paint.rgba.any() and not len(paint.indices)


class CancelAt(Progress):
    """Cancelled from inside ``step``: after counting step ``at``."""

    def __init__(self, total, at):
        super().__init__(total)
        self.at = at

    def step(self):
        super().step()
        if self.done == self.at:
            self.cancel()


@pytest.mark.parametrize("kind", ["thermal", "hydraulic", "autopaint"])
@pytest.mark.parametrize("at", ["before", "first", "middle", "last"])
def test_jobs_are_whole_or_raise(tmp_path, monkeypatch, kind, at):
    doc = generator_map(tmp_path, layers=seeded_layers(33))
    snap = generators.take_snapshot(doc, frozenset())
    if kind == "autopaint":
        inputs, total, job, name = job_inputs(doc, kind, (RULES, 5)), len(RULES), generators.paint_job, "PaintPreview"
    else:
        params = thermal() if kind == "thermal" else hydraulic()
        inputs, total, job, name = (job_inputs(doc, "erosion", params), params.iterations, generators.erosion_job,
                                    "ErosionPreview")
    built = []
    real = getattr(generators, name)

    def spy(*args, **kwargs):
        built.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(generators, name, spy)
    progress = CancelAt(total, {"before": 0, "first": 1, "middle": total // 2, "last": total}[at])
    if at == "before":
        progress.cancel()
    with pytest.raises(Cancelled):
        job(snap, inputs, progress)
    assert built == []
    assert progress.done == (0 if at == "before" else progress.at)
    job(snap, inputs, Progress(total))          # the spy is wired: a whole run builds one
    assert built == [1]
