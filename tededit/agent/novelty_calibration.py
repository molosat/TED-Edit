"""Per-reference novelty calibration (T22): how strongly unrelated shipped maps already correlate with a reference.

Owns the reference's null correlation (the highest max_reference_correlation of any other planet's map in the role's
pool against it), its cache per game install, raster kind and reference map, and the warning threshold read
from it. Callers pass the raster builder and the correlation measure; this module does not decide what a warning says.
"""
from __future__ import annotations

from collections.abc import Callable
from typing import TypedDict
from weakref import WeakKeyDictionary

import numpy as np

from tededit import headless
from tededit.agent.authoring import relief_profile
from tededit.document import MapDocument
from tededit.gamedata import GameData

from . import layer_profiles, reference

# A generated raster must beat the best unrelated shipped map by this much before it reads as copied. Unrelated maps
# score up to 0.82 against Endor's heights (Hypori), so the fixed 0.8 warned on fresh relief.
NOVELTY_NULL_MARGIN = 0.1
# Copied terrain reads 0.95 and more; a reference whose null sits near it still warns there.
NOVELTY_COPY_CORRELATION = 0.95

# Raster kinds, each with its own null per reference.
RELIEF_HEIGHTS_KIND = "relief heights"
PAINT_TONE_KIND = "paint tone"
TRAIL_WEB_KIND = "trail web"
DESTINATION_PATTERN_KIND = "destination pattern"
# A raster over a map and the region it is judged on.
Raster = tuple[np.ndarray, np.ndarray]
RasterBuilder = Callable[[MapDocument], Raster | None]
# (session values, session region, reference values, reference region) -> highest correlation.
Correlator = Callable[[np.ndarray, np.ndarray, np.ndarray, np.ndarray], float]

# Nulls are role-specific because the same named reference can be used with either pool.
_NULL_CORRELATIONS: WeakKeyDictionary[GameData, dict[tuple[str, str, str], float | None]] = WeakKeyDictionary()


class NoveltyReading(TypedDict):
    max_reference_correlation: float
    reference_null_correlation: float | None
    novelty_warning_correlation: float


# A tool's novelty result: a reading, or empty when there is no reference to compare.
NoveltyResult = NoveltyReading | dict[str, object]


def choose_warning_correlation(null_correlation: float | None) -> float:
    """The reference's null plus NOVELTY_NULL_MARGIN, at most NOVELTY_COPY_CORRELATION; the fixed
    relief_profile.NOVELTY_MAX_CORRELATION without a null."""
    if null_correlation is None:
        return relief_profile.NOVELTY_MAX_CORRELATION
    return min(null_correlation + NOVELTY_NULL_MARGIN, NOVELTY_COPY_CORRELATION)


def describe_novelty(correlation: float, null_correlation: float | None) -> NoveltyReading:
    return NoveltyReading(max_reference_correlation=round(correlation, 3),
                          reference_null_correlation=None if null_correlation is None else round(null_correlation, 3),
                          novelty_warning_correlation=round(choose_warning_correlation(null_correlation), 3))


def is_novelty_exceeded(reading: NoveltyResult) -> bool:
    """Whether a reading (or an empty one, never exceeded) passes its warning threshold."""
    correlation: object = reading.get("max_reference_correlation")
    if correlation is None:
        return False
    return float(correlation) > float(reading["novelty_warning_correlation"])


def read_reference_null_correlation(game: headless.Game, kind: str, reference_map: str, reference_raster: Raster,
                                    build_raster: RasterBuilder, correlate: Correlator, *,
                                    role: str = layer_profiles.ROLE_SKIRMISH) -> float | None:
    """The highest correlation of any other planet's raster (build_raster) in the role's pool with the
    reference's, measured once per game install and cached. Maps of the reference's own planet are left out: they may
    share its design. None when no other map builds a raster."""
    cached: dict[tuple[str, str, str], float | None] = _NULL_CORRELATIONS.setdefault(game.data, {})
    key: tuple[str, str, str] = (role, kind, reference_map.casefold())
    if key not in cached:
        cached[key] = _measure_null_correlation(game, reference_map, reference_raster, build_raster, correlate, role)
    return cached[key]


def _measure_null_correlation(game: headless.Game, reference_map: str, reference_raster: Raster,
                              build_raster: RasterBuilder, correlate: Correlator, role: str) -> float | None:
    stock: headless.Game = reference.stock_context(game)
    candidates: list[tuple[str, str]]
    if role == layer_profiles.ROLE_CAMPAIGN:
        candidates = [(row["map"], layer_profiles.pool_planet(row).casefold())
                      for row in layer_profiles.read_pool_rows(game, role)]
    else:
        candidates = [(item.map, (item.planet or "").casefold())
                      for item in reference.list_reference_maps(stock.data, kind="land")]
    wanted: str = reference_map.casefold()
    reference_planet: str = next((planet for map_path, planet in candidates if map_path.casefold() == wanted), "")
    best: float | None = None
    for map_path, planet in candidates:
        is_same_planet: bool = bool(reference_planet) and planet == reference_planet
        if map_path.casefold() == wanted or is_same_planet:
            continue
        document: MapDocument = MapDocument.from_bytes(stock.data.read(map_path), persist_cache=False)
        if role == layer_profiles.ROLE_SKIRMISH and (document.num_players() or 0) < reference.MIN_SKIRMISH_PLAYERS:
            continue
        raster: Raster | None = build_raster(document)
        if raster is None:
            continue
        correlation: float = correlate(raster[0], raster[1], reference_raster[0], reference_raster[1])
        best = correlation if best is None else max(best, correlation)
    return best
