"""R5a relief profile on real shipped maps: the massif inventory, band spectrum and corridor width that
relief_profile learns. Needs TEDEDIT_GAME_ROOT; the generator tests live in
test_agent_relief_massifs."""
from __future__ import annotations

import numpy as np
import pytest

from tededit import headless, kernel, shaping
from tededit.agent.authoring import relief_profile
from tededit.agent import census, reference
from tededit.document import MapDocument
from test_agent_terrain_w7 import configured_game_root

try:
    kernel.locate_kernel()
except kernel.KernelNotFound as error:
    pytest.skip(str(error), allow_module_level=True)

# Endor 10-20 massifs standing 70-100 over the trend, Felucia 8-14 standing 100-130.
EXPECTED_MASSIFS: dict[str, tuple[int, int, float, float]] = {
    "_MP_LAND_ENDOR.TED": (10, 20, 70.0, 100.0), "_MP_LAND_FELUCIA.TED": (8, 14, 100.0, 130.0)}
# The profile's corridor is read between massifs on the medial ridge cells, the route census's between all heaps on a
# thinned skeleton; on shipped maps they agree within this share.
CORRIDOR_AGREEMENT_RATIO = 0.2
# The massif band carries the most energy on every shipped land map a reviewd (Endor 24.9 against 16.4 and 9.1).
MASSIF_BAND_MIN_LUMP_BAND_RATIO = 1.0


def _open_shipped(map_name: str) -> MapDocument:
    stock: headless.Game = reference.stock_context(headless.load_game(configured_game_root()))
    return MapDocument.from_bytes(stock.data.read("DATA/ART/MAPS/" + map_name), persist_cache=False)


@pytest.mark.parametrize("map_name", tuple(EXPECTED_MASSIFS))
def test_shipped_massif_planets_measure_discrete_massifs(map_name: str) -> None:
    document: MapDocument = _open_shipped(map_name)
    heights_world: np.ndarray = document.heights.astype(np.float64) * document.height_scale
    region: np.ndarray = census.build_relief_region(document)
    profile: relief_profile.ReliefProfile = relief_profile.measure_relief_profile(heights_world, region)
    region_km2: float = float(region.sum()) * shaping.CELL ** 2 / relief_profile.SQUARE_WORLD_PER_KM2
    min_count, max_count, min_rise_world, max_rise_world = EXPECTED_MASSIFS[map_name]
    assert min_count <= round(profile.massifs_per_km2 * region_km2) <= max_count
    assert min_rise_world <= profile.massif_body_rise_world <= max_rise_world
    assert profile.massif_area_p50_hectares <= profile.massif_area_p90_hectares
    assert profile.massif_band_rms_world >= MASSIF_BAND_MIN_LUMP_BAND_RATIO * profile.lump_band_rms_world
    route_corridor_world: float = reference.measure_relief_corridor_width_world(document)
    assert abs(profile.corridor_width_p50_world / route_corridor_world - 1.0) <= CORRIDOR_AGREEMENT_RATIO
