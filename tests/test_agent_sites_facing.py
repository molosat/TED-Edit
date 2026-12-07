"""Base siting must check exit corridors against the resolved, rotated footprint.
Synthetic ground exercises both placement passes without game assets.
"""
from __future__ import annotations

import random

import numpy as np
import pytest

from tededit import masking
from tededit.agent.authoring import district, sites
from tededit.agent import base_layout
from tededit.agent.authoring.structure_facing import FacingContext

BASE_POSITION_WORLD = (1000.0, 1000.0)
MAP_EXTENT_WORLD = 2000.0
MAP_SIDE_VERTICES = 101
PLATE_RADIUS_WORLD = 800.0
STRUCTURE_DISTANCE_WORLD = 300.0
STRUCTURE_SIZE_WORLD = (300.0, 40.0)
EXIT_BEARING_DEGREES = 30.0
BLOCKING_HEADING_DEGREES = 90.0
TEST_SEED = 7
TYPE_SUFFIX = "COMMAND CENTER"
ENEMY_POSITION_WORLD = (1800.0, 1800.0)


@pytest.mark.parametrize("is_core", (True, False))
def test_resolved_rotation_can_reject_an_exit_corridor(
    monkeypatch: pytest.MonkeyPatch, is_core: bool,
) -> None:
    # The narrow side clears the exit; turning the long side across it must reject the site.
    monkeypatch.setitem(sites.BASE_STRUCTURE_SIZES_WORLD, TYPE_SUFFIX, STRUCTURE_SIZE_WORLD)
    monkeypatch.setattr(base_layout, "_list_bearings", lambda _: [0.0])
    monkeypatch.setattr(base_layout, "_list_core_distances_world", lambda *_: [STRUCTURE_DISTANCE_WORLD])
    outline: district.Polygon = sites.plan_clearing_outline(BASE_POSITION_WORLD, PLATE_RADIUS_WORLD, TEST_SEED)
    backing: np.ndarray = np.zeros((MAP_SIDE_VERTICES, MAP_SIDE_VERTICES), dtype=bool)
    ground: base_layout.SitingGround = base_layout.SitingGround(
        backing=backing, levelable_ground=~backing, pad_ground=~backing, heights_world=backing.astype(float),
        plate_outline=outline, plate_area=masking.polygon_plane(outline, backing.shape),
        bounds=(0.0, 0.0, MAP_EXTENT_WORLD, MAP_EXTENT_WORLD), other_bases=(ENEMY_POSITION_WORLD,),
        keep_outs=(), exits=(EXIT_BEARING_DEGREES,), exit_width_world=0.0,
        exit_reach_world=PLATE_RADIUS_WORLD, approach_crossable=~backing,
        ring_open_share_ratio=1.0, pad_seed=TEST_SEED,
    )
    plate: base_layout.CorePlate = base_layout.CorePlate(
        PLATE_RADIUS_WORLD, 0.0, (), ground.bounds, 0, 1.0, TEST_SEED,
    )
    heading_degrees = 0.0
    contexts: list[FacingContext] = []

    def resolve_heading(type_name: str, position: sites.Point, context: FacingContext) -> float:
        assert type_name == f"TEAM_00_{TYPE_SUFFIX}"
        assert context.own_base == BASE_POSITION_WORLD
        assert context.enemy_base == ENEMY_POSITION_WORLD
        assert context.yard_points == outline
        assert context.clearing_centre == pytest.approx(tuple(np.mean(outline, axis=0)))
        assert context.backing is backing
        assert context.slope_degrees is not None
        assert not context.slope_degrees[ground.plate_area].any()
        contexts.append(context)
        return heading_degrees

    monkeypatch.setattr(base_layout, "resolve_structure_heading", resolve_heading)

    def try_site() -> base_layout.TeamStructure | None:
        rng: random.Random = random.Random(TEST_SEED)
        if is_core:
            return base_layout._try_core_site(
                TYPE_SUFFIX, STRUCTURE_DISTANCE_WORLD, ground, plate, BASE_POSITION_WORLD, [], [], rng,
            )
        return base_layout._try_site(
            TYPE_SUFFIX, STRUCTURE_DISTANCE_WORLD, STRUCTURE_DISTANCE_WORLD, ground, BASE_POSITION_WORLD, [], rng,
        )

    candidate: base_layout.TeamStructure | None = try_site()
    assert candidate is not None
    assert candidate.heading_degrees == heading_degrees
    heading_degrees = BLOCKING_HEADING_DEGREES
    assert try_site() is None
    assert contexts
