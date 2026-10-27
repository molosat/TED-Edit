"""Path recipe, curve field, corridor and cliff geometry (X4), Qt-free."""

from dataclasses import replace

import numpy as np
import pytest

from tededit import paths, shaping
from tededit.paths import Recipe
from tededit.shaping import RampSpec


def field_for(points, shape, reach):
    curve, arc = paths.curve_of(points)
    return paths.path_field(curve, arc, shape, reach), curve, arc


def grid(field):
    x = np.arange(field.cols.start, field.cols.stop, dtype=np.float64)[None, :] * 20.0
    y = np.arange(field.rows.start, field.rows.stop, dtype=np.float64)[:, None] * 20.0
    return np.broadcast_arrays(x, y)


def at(field, array, x, y):
    return array[int(round(y / 20)) - field.rows.start, int(round(x / 20)) - field.cols.start]


def test_curve_resamples_every_step():
    curve, arc = paths.curve_of(((0, 0), (200, 0)))
    assert curve.shape == (21, 2)
    np.testing.assert_allclose(curve[:, 0], np.arange(0, 201, 10), atol=1e-9)
    np.testing.assert_allclose(curve[:, 1], 0, atol=1e-9)
    np.testing.assert_allclose(arc, curve[:, 0], atol=1e-9)

    points = ((0, 0), (300, 50), (500, 400))
    curve, arc = paths.curve_of(points)
    steps = np.hypot(*np.diff(curve, axis=0).T)
    assert steps.max() <= paths.STEP + 1e-9
    assert tuple(curve[0]) == (0.0, 0.0)
    assert tuple(curve[-1]) == (500.0, 400.0)

    curve, arc = paths.curve_of(((5, 5), (5, 5)))
    assert curve.shape == (0, 2) and arc.shape == (0,)


def test_field_of_a_straight_path_equals_ramp_window():
    shape = (33, 33)
    field, _, _ = field_for(((100, 320), (540, 320)), shape, 100.0)
    window = shaping.ramp_window(RampSpec((100, 320), (540, 320), 120, 40, "linear", 0, 0), shape)
    assert (field.rows, field.cols) == (window.rows, window.cols)
    weight = np.where(field.inside, shaping._smoothstep_falloff(field.distance - 60, 40), 0)
    np.testing.assert_allclose(weight, window.weight, atol=1e-6)


def test_field_side_along_and_square_ends():
    field, _, _ = field_for(((100, 100), (500, 100)), (33, 33), 150.0)
    assert at(field, field.side, 300, 200) == 1
    assert at(field, field.side, 300, 0) == -1
    assert at(field, field.along, 300, 200) == pytest.approx(200.0)
    x, _ = grid(field)
    assert not field.inside[(x < 100) | (x > 500)].any()
    assert field.inside[(x >= 100) & (x <= 500)].any()


def test_field_follows_a_bend():
    field, curve, arc = field_for(((100, 100), (400, 100), (400, 400)), (33, 33), 40.0)
    x, y = grid(field)
    near = np.full(x.shape, np.inf)
    for px, py in curve:
        near = np.minimum(near, np.hypot(x - px, y - py))
    # Square ends: leave out the vertices about the two end points.
    ends = np.minimum(np.hypot(x - 100, y - 100), np.hypot(x - 400, y - 400))
    close = (near <= 30) & (ends > 30)
    assert close.any()
    assert field.inside[close].all()
    assert (field.distance[close] <= 30 + 1e-6).all()
    # Along, read at the vertex nearest each curve sample, never goes back.
    readings = []
    for px, py in curve[::3]:
        iy, ix = int(round(py / 20)) - field.rows.start, int(round(px / 20)) - field.cols.start
        if 0 <= iy < x.shape[0] and 0 <= ix < x.shape[1] and field.inside[iy, ix]:
            readings.append(field.along[iy, ix])
    assert len(readings) > 5
    assert all(b >= a - 1e-9 for a, b in zip(readings, readings[1:]))


def test_centreline_grades():
    world = np.fromfunction(lambda iy, ix: ix * 20.0 / 2, (33, 33))
    curve, arc = paths.curve_of(((40, 300), (600, 300)))
    samples = curve[:, 0] / 2
    flat = paths.centreline(curve, arc, world, Recipe(grade="Flatten across"))
    np.testing.assert_allclose(flat, samples, atol=1e-9)
    follow = paths.centreline(curve, arc, world, Recipe(grade="Follow terrain", smoothing=100.0))
    middle = (arc >= 50) & (arc <= arc[-1] - 50)
    np.testing.assert_allclose(follow[middle], samples[middle], atol=1e-6)

    saw = np.fromfunction(lambda iy, ix: (ix % 2) * 40.0, (33, 33))
    raw = paths.centreline(curve, arc, saw, Recipe(grade="Flatten across"))
    smooth = paths.centreline(curve, arc, saw, Recipe(grade="Follow terrain", smoothing=100.0))
    assert smooth.var() < raw.var()

    down = paths.centreline(curve, arc, world, Recipe(grade="Descend", end_height=-50.0))
    assert down[0] == pytest.approx(samples[0])
    assert down[-1] == pytest.approx(-50.0)
    assert (np.diff(down) <= 1e-9).all()
    np.testing.assert_allclose(down, samples[0] + (-50.0 - samples[0]) * arc / arc[-1], atol=1e-9)


def test_corridor_bands():
    world = np.zeros((33, 33))
    recipe = Recipe(width=120, bank=40, carve=30, texture=True, texture_slot=2, texture_width=100,
                    passability="Water in the bed", grade="Flatten across")
    field, curve, arc = field_for(((100, 320), (540, 320)), world.shape, 100.0)
    centre = paths.centreline(curve, arc, world, recipe)
    plan = paths.corridor(field, world, recipe, centre, arc)
    weight, d = plan.window.weight, field.distance
    inside = field.inside
    assert (weight[inside & (d <= 60)] == 1).all()
    assert (weight[~inside | (d > 100)] == 0).all()
    np.testing.assert_allclose(plan.window.target[inside], -30.0)
    assert (plan.texture == (inside & (d <= 50))).all()
    assert (plan.water == (inside & (d <= 60))).all()
    off = paths.corridor(field, world, replace(recipe, passability="Off"), centre, arc)
    assert not off.water.any()


def test_cliff_profile():
    world = np.zeros((33, 33))
    recipe = Recipe(kind="Cliff", side="Left", height=100, face_width=40, top_width=200, bank=60)
    field, _, _ = field_for(((40, 100), (600, 100)), world.shape, 300.0)
    plan = paths.cliff(field, world, recipe)
    target, weight = plan.window.target, plan.window.weight
    assert at(field, target, 300, 120) == pytest.approx(50.0, abs=1e-9)
    assert at(field, target, 300, 200) == pytest.approx(100.0)
    d, side = field.distance, field.side
    left = field.inside & (side == 1)
    assert (weight[~left] == 0).all()
    assert (weight[d > 300] == 0).all()
    assert (plan.face == (left & (d <= 40))).all()
    lowered = paths.cliff(field, world, replace(recipe, height=-100))
    assert at(field, lowered.window.target, 300, 120) == pytest.approx(-50.0, abs=1e-9)
    right = paths.cliff(field, world, replace(recipe, side="Right"))
    assert (right.window.weight[field.inside & (side == 1)] == 0).all()
    assert (right.face == (field.inside & (side == -1) & (d <= 40))).all()


def test_track_points():
    curve, arc = paths.curve_of(((0, 0), (2000, 0)))
    points = paths.track_points(curve, arc)
    assert len(points) == 21
    np.testing.assert_allclose([p[0] for p in points], np.arange(0, 2001, 100), atol=1e-6)
    curve, arc = paths.curve_of(((0, 0), (150, 0)))
    points = paths.track_points(curve, arc)
    np.testing.assert_allclose(points, ((0, 0), (75, 0), (150, 0)), atol=1e-6)


def test_presets_are_valid():
    assert tuple(paths.PRESETS) == ("Road", "Dirt road", "River", "Path carve", "Cliff")
    for name, recipe in paths.PRESETS.items():
        # A preset leaves the slot to the map: valid once the map supplies it.
        assert recipe.texture_slot is None and recipe.end_height == 0.0
        assert set(recipe.problems()) <= {"Choose a texture slot"}, name
        assert replace(recipe, texture_slot=1).problems() == (), name
    river = paths.PRESETS["River"]
    assert river.track == "River track" and river.passability == "River rule"
    carve = paths.PRESETS["Path carve"]
    assert carve.texture is False and carve.passability == "Off"
    assert paths.PRESETS["Road"].carve == 0
    assert paths.PRESETS["Cliff"].kind == "Cliff"


def test_recipe_problems():
    assert Recipe(passability="River rule").problems()[0] == "The river rule needs a River track"
    assert "Cliff height must not be 0" in Recipe(kind="Cliff", height=0).problems()
    assert "Face width must be between 20 and 60" in Recipe(kind="Cliff", face_width=70).problems()
    assert Recipe(texture=True).problems() == ("Choose a texture slot",)
    assert Recipe().problems() == ()


def test_recipe_json_round_trip_and_rejects():
    for recipe in paths.PRESETS.values():
        assert paths.recipe_from_json(paths.recipe_to_json(recipe)) == recipe
    custom = Recipe(texture=True, texture_slot=3, end_height=-12.5)
    assert paths.recipe_from_json(paths.recipe_to_json(custom)) == custom
    data = paths.recipe_to_json(Recipe())
    assert paths.recipe_from_json({**data, "grade": "Up"}) is None
    assert paths.recipe_from_json({**data, "width": "wide"}) is None
    assert paths.recipe_from_json({**data, "texture": 1}) is None
    assert paths.recipe_from_json([1, 2]) is None
    partial = dict(data)
    del partial["bank"]
    assert paths.recipe_from_json(partial).bank == Recipe().bank


def test_overlay_edges():
    points = ((100, 300), (300, 300), (500, 300))
    corridor = paths.overlay(points, Recipe(width=120, bank=40), True)
    assert corridor.pending and corridor.points == tuple((float(x), float(y)) for x, y in points)
    assert len(corridor.edges) == 4
    middle = len(corridor.curve) // 2
    lateral = sorted(edge[middle][1] - 300 for edge in corridor.edges)
    np.testing.assert_allclose(lateral, (-100, -60, 60, 100), atol=1e-6)
    cliff = paths.overlay(points, Recipe(kind="Cliff", face_width=40, top_width=200), False)
    assert len(cliff.edges) == 2
    lateral = sorted(edge[middle][1] - 300 for edge in cliff.edges)
    np.testing.assert_allclose(lateral, (40, 240), atol=1e-6)
    assert paths.overlay(((1, 1),), Recipe(), True) is None
