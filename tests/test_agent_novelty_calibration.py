"""T22 novelty calibration: the warning threshold read from a reference's null correlation, and Endor's relief null
measured against the other shipped maps (needs TEDEDIT_GAME_ROOT)."""
from __future__ import annotations

import numpy as np
import pytest

from tededit import headless, kernel
from tededit.agent.authoring import relief_profile
from tededit.agent import novelty_calibration, reference, tools_relief
from tededit.document import MapDocument
from test_agent_terrain_w7 import configured_game_root

try:
    kernel.locate_kernel()
except kernel.KernelNotFound as error:
    pytest.skip(str(error), allow_module_level=True)

ENDOR_REFERENCE = "DATA/ART/MAPS/_MP_LAND_ENDOR.TED"
# fresh relief read 0.904, 0.859 and 0.841 against Endor and the agent spent every rerun on it.
R41_FOREST_RELIEF_CORRELATION = 0.841
# A copy of the reference moved by a few cells: copied terrain the warning must still catch.
COPY_SHIFT_CELLS = 3
NULL_WITHOUT_HEADROOM = 0.9
TYPICAL_NULL_CORRELATION = 0.7


def test_warning_sits_a_margin_over_the_null_and_never_past_copy_level() -> None:
    assert novelty_calibration.choose_warning_correlation(None) == relief_profile.NOVELTY_MAX_CORRELATION
    assert novelty_calibration.choose_warning_correlation(TYPICAL_NULL_CORRELATION) == pytest.approx(
        TYPICAL_NULL_CORRELATION + novelty_calibration.NOVELTY_NULL_MARGIN)
    assert (novelty_calibration.choose_warning_correlation(NULL_WITHOUT_HEADROOM)
            == novelty_calibration.NOVELTY_COPY_CORRELATION)
    assert not novelty_calibration.is_novelty_exceeded({})


def test_endor_relief_null_is_above_the_fixed_threshold_and_copies_still_warn() -> None:
    game: headless.Game = headless.load_game(configured_game_root())
    stock: headless.Game = reference.stock_context(game)
    document: MapDocument = MapDocument.from_bytes(stock.data.read(ENDOR_REFERENCE), persist_cache=False)
    raster: novelty_calibration.Raster = tools_relief.build_relief_raster(document)
    null_correlation: float | None = novelty_calibration.read_reference_null_correlation(
        game, novelty_calibration.RELIEF_HEIGHTS_KIND, ENDOR_REFERENCE, raster, tools_relief.build_relief_raster,
        relief_profile.measure_max_reference_correlation)
    # Unrelated shipped maps already pass the fixed 0.8 against Endor (Hypori 0.82), so it warned on fresh relief.
    assert null_correlation is not None and null_correlation > relief_profile.NOVELTY_MAX_CORRELATION
    assert not novelty_calibration.is_novelty_exceeded(
        novelty_calibration.describe_novelty(R41_FOREST_RELIEF_CORRELATION, null_correlation))
    copied_world: np.ndarray = np.roll(raster[0], COPY_SHIFT_CELLS, axis=(0, 1))
    copy_correlation: float = relief_profile.measure_max_reference_correlation(copied_world, raster[1], *raster)
    assert novelty_calibration.is_novelty_exceeded(
        novelty_calibration.describe_novelty(copy_correlation, null_correlation))
