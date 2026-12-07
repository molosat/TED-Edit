"""Ridge texture measures on synthetic ridges: a ridge with side spurs reads more
ragged, thinner in parts and more varied in width than a plain straight one. No game needed."""
from __future__ import annotations

import numpy as np

from tededit import shaping
from tededit.agent.authoring import relief_raster, ridge_texture

GRID_CELLS = 160
RIDGE_ROW = 80
RIDGE_COLUMNS = slice(20, 140)
# Every flank rises this many world units per world unit (56 degrees, Steep under any slope rule) up to the crest.
FLANK_RISE_RATIO = 1.5
CREST_HEIGHT_WORLD = 160.0
SPUR_COLUMNS: tuple[int, ...] = (40, 65, 90, 115)
SPUR_LENGTH_CELLS = 18


def _ridge_heights(spine: np.ndarray) -> np.ndarray:
    distance_world: np.ndarray = relief_raster.measure_distance_cells(spine) * shaping.CELL
    return np.maximum(CREST_HEIGHT_WORLD - FLANK_RISE_RATIO * distance_world, 0.0)


def _measure(spine: np.ndarray) -> ridge_texture.RidgeTexture:
    heights_world: np.ndarray = _ridge_heights(spine)
    region: np.ndarray = np.ones(spine.shape, dtype=bool)
    return ridge_texture.measure_ridge_texture(heights_world, region, heights_world > 0.0, 0.0)


def test_spurred_ridge_reads_more_ragged_than_a_plain_one() -> None:
    plain_spine: np.ndarray = np.zeros((GRID_CELLS, GRID_CELLS), dtype=bool)
    plain_spine[RIDGE_ROW, RIDGE_COLUMNS] = True
    spurred_spine: np.ndarray = plain_spine.copy()
    for column in SPUR_COLUMNS:
        spurred_spine[RIDGE_ROW:RIDGE_ROW + SPUR_LENGTH_CELLS, column] = True
    plain: ridge_texture.RidgeTexture = _measure(plain_spine)
    spurred: ridge_texture.RidgeTexture = _measure(spurred_spine)
    assert spurred.perimeter_ratio > plain.perimeter_ratio
    assert spurred.thin_share > plain.thin_share
    assert spurred.width_cv > plain.width_cv
    # One massif reads no spread of crest heights.
    assert plain.massif_peak_log_sd == 0.0


def test_flat_ground_reads_no_ridges() -> None:
    flat: np.ndarray = np.zeros((GRID_CELLS, GRID_CELLS))
    region: np.ndarray = np.ones(flat.shape, dtype=bool)
    assert ridge_texture.measure_ridge_texture(flat, region, np.zeros(flat.shape, dtype=bool),
                                               0.0) == ridge_texture.EMPTY_RIDGE_TEXTURE
