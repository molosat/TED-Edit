"""place_rock_shelves' fine relief budget reads the session and the reference the same way: on one shipped map, its
generated-heap reading (massifs recorded as generated) equals its reference reading; needs the stock game."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from tededit import headless
from tededit.agent import census, tools_shelves, tools_terrain
from tededit.document import MapDocument
from tededit.gamedata import find_game_roots

REFERENCE_MAP_PATH = "DATA/ART/MAPS/_MP_LAND_TATOOINE.TED"


@pytest.fixture(scope="module")
def tatooine() -> MapDocument:
    roots: list[Path] = find_game_roots()
    if not roots:
        pytest.skip("Stock game data is unavailable")
    game: headless.Game = headless.load_game(roots[0])
    return MapDocument.from_bytes(game.data.read(REFERENCE_MAP_PATH), persist_cache=False)


def test_session_and_reference_fine_relief_read_the_same_ground(tatooine: MapDocument) -> None:
    massifs: np.ndarray = tools_shelves.find_reference_massif_ground(tatooine)
    assert massifs.any()
    reference_world: float = tools_shelves.measure_reference_fine_relief_rms_world(tatooine)
    tools_terrain.GENERATED_HEAP_CELLS[tatooine] = massifs
    try:
        session_world: float = tools_shelves.measure_session_fine_relief_rms_world(tatooine)
    finally:
        del tools_terrain.GENERATED_HEAP_CELLS[tatooine]
    assert session_world == reference_world
    # Off the massifs the reading leaves out the exposed flanks the map-wide census reading carries.
    assert reference_world < census.measure_fine_relief_rms_world_units(tatooine)
