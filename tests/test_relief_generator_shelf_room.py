"""ShelfRoom ceilings in relief_generator.generate_relief: the steep share and open-ground fine relief stay under
them (terraces lowering when the mounds alone cannot), the play area's relief floor wins over them, and no room keeps
the relief as before; synthetic region, family profiles, no game."""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from tededit.agent.authoring import relief_generator, relief_profile
from tededit.agent import census
from test_relief_learned_ground import ENDOR_BROAD_GROUND_PROFILE

SIDE_CELLS = 249
PLAYABLE_FIRST_CELL = 25
PLAYABLE_STOP_CELL = 224
SEED = 1
FINE_SCALE_WORLD: float = census.FINE_RELIEF_SCALE_WORLD
# Ceilings this share of the unroomed relief's own values: tight enough that both solves must act.
ROOM_RATIO = 0.7
# A fine relief ceiling the terraced ground misses even with no mounds (0.5 of its own fine relief with none), so the
# terraces must lower too.
TERRACE_ROOM_RATIO = 0.4


@pytest.fixture
def region() -> np.ndarray:
    mask: np.ndarray = np.zeros((SIDE_CELLS, SIDE_CELLS), dtype=bool)
    mask[PLAYABLE_FIRST_CELL:PLAYABLE_STOP_CELL, PLAYABLE_FIRST_CELL:PLAYABLE_STOP_CELL] = True
    return mask


@pytest.mark.parametrize("family", ("arid", "temperate"))
def test_relief_keeps_under_the_shelf_room(region: np.ndarray, family: str) -> None:
    profile: relief_profile.ReliefProfile = relief_profile.FAMILY_RELIEF_PROFILES[family]
    plain: relief_generator.GeneratedRelief = relief_generator.generate_relief(region, profile, SEED)
    open_cells: np.ndarray = relief_generator.find_open_cells(region, plain.massif_mask)
    plain_steep: float = relief_generator.measure_steep_share(plain.heights_world, region)
    plain_fine_world: float = relief_generator.measure_fine_rms_world(plain.heights_world, open_cells,
                                                                      FINE_SCALE_WORLD)
    room: relief_generator.ShelfRoom = relief_generator.ShelfRoom(ROOM_RATIO * plain_steep,
                                                                  ROOM_RATIO * plain_fine_world, FINE_SCALE_WORLD)
    roomed: relief_generator.GeneratedRelief = relief_generator.generate_relief(region, profile, SEED,
                                                                                shelf_room=room)
    assert np.array_equal(roomed.massif_mask, plain.massif_mask)
    assert relief_generator.measure_steep_share(roomed.heights_world, region) <= room.max_steep_share
    assert (relief_generator.measure_fine_rms_world(roomed.heights_world, open_cells, FINE_SCALE_WORLD)
            <= room.max_fine_rms_world)


def test_terraces_lower_when_no_mounds_still_miss_the_fine_room(region: np.ndarray) -> None:
    """Tatooine 6x6: the terrace flanks alone read 2.71-3.49 against the reference's shelf-free 2.71."""
    plain: relief_generator.GeneratedRelief = relief_generator.generate_relief(region, ENDOR_BROAD_GROUND_PROFILE, SEED)
    open_cells: np.ndarray = relief_generator.find_open_cells(region, plain.massif_mask)
    room: relief_generator.ShelfRoom = relief_generator.ShelfRoom(
        ROOM_RATIO * relief_generator.measure_steep_share(plain.heights_world, region),
        TERRACE_ROOM_RATIO * relief_generator.measure_fine_rms_world(plain.heights_world, open_cells, FINE_SCALE_WORLD),
        FINE_SCALE_WORLD)
    roomed: relief_generator.GeneratedRelief = relief_generator.generate_relief(region, ENDOR_BROAD_GROUND_PROFILE,
                                                                                SEED, shelf_room=room)
    assert (relief_generator.measure_fine_rms_world(roomed.heights_world, open_cells, FINE_SCALE_WORLD)
            <= room.max_fine_rms_world)


@pytest.mark.parametrize("family", ("arid", "temperate"))
def test_relief_floor_wins_over_the_shelf_room(region: np.ndarray, family: str) -> None:
    """the eased lumps left the play area under the relief a mountain frame needs."""
    profile: relief_profile.ReliefProfile = relief_profile.FAMILY_RELIEF_PROFILES[family]
    plain: relief_generator.GeneratedRelief = relief_generator.generate_relief(region, profile, SEED)
    open_cells: np.ndarray = relief_generator.find_open_cells(region, plain.massif_mask)
    room: relief_generator.ShelfRoom = relief_generator.ShelfRoom(
        ROOM_RATIO * relief_generator.measure_steep_share(plain.heights_world, region),
        ROOM_RATIO * relief_generator.measure_fine_rms_world(plain.heights_world, open_cells, FINE_SCALE_WORLD),
        FINE_SCALE_WORLD)
    roomed_world: float = relief_generator.measure_neighbour_rms_world(
        relief_generator.generate_relief(region, profile, SEED, shelf_room=room).heights_world, region)
    plain_world: float = relief_generator.measure_neighbour_rms_world(plain.heights_world, region)
    assert roomed_world < plain_world
    floor_world: float = 0.5 * (roomed_world + plain_world)
    floored: relief_generator.GeneratedRelief = relief_generator.generate_relief(
        region, profile, SEED, shelf_room=replace(room, min_neighbour_rms_world=floor_world))
    assert relief_generator.measure_neighbour_rms_world(floored.heights_world, region) >= floor_world
