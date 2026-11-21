"""Objects whose drawn models reach into a bridge deck: any triangle over the deck's drawn footprint that rises above its
walk surface shows through the deck or hides the units on it. Read-only; place_bridge clears or refuses what it finds
and blockers reports it. It measures object models only: terrain under and over a deck is bridge_decks' job."""
from __future__ import annotations

from dataclasses import dataclass, field
import logging
import math
from typing import Any
import weakref

import numpy as np

from tededit import placement_tools
from tededit.gamedata import GameData

from . import bridge_decks
from .registry import AgentContext

_LOG: logging.Logger = logging.getLogger(__name__)

# an earlier run in game (r7-repaired a6 maps): canopy trees standing beside the forest north deck spread over its south half, a
# rock cluster 41 world units past the south deck's end pushed a flank through it, and Tatooine rock spires beside both
# desert decks rose 130 over their north edges; every pivot stood outside the deck, so a pivot test missed them all.
# Deck points are sampled this far apart, half a terrain cell; tuned apart from bridge_decks' ground cover step.
DECK_SAMPLE_STEP_WORLD = 10.0
# place_bridge lifts the deck this far over its causeway (BRIDGE_DECK_LIFT_WORLD); a model surface this little over
# the walk surface is ground cover pressed flat under the deck's edge, not a visible intrusion.
DECK_INTRUSION_TOLERANCE_WORLD = 1.0
# Pivots farther than this outside a deck are not measured: the widest shipped dressing model, the Endor canopy tree,
# reaches 224 world units from its pivot.
DECK_INTRUSION_SEARCH_WORLD = 300.0
# Spawn and base position markers draw only in the editor, never in game.
EDITOR_ONLY_NAME_SUFFIX = "_MARKER"


@dataclass(frozen=True)
class DrawnModel:
    triangles: np.ndarray        # (n, 3, 3) pivot-relative world corners
    reach_world: float           # farthest horizontal corner from the pivot


@dataclass(frozen=True)
class DeckIntrusion:
    object_id: int
    type_name: str
    position: tuple[float, float]
    height_above_deck_world: float


# (type name, position, rotation, deck) of one measured object: placed objects rarely move between edits.
HeightKey = tuple[str, tuple[float, ...], tuple[float, ...], bridge_decks.BridgeDeck]


@dataclass
class _GameModelCache:
    # Type name -> its drawn model, None when the type draws no readable model (markers, proxies).
    models: dict[str, DrawnModel | None] = field(default_factory=dict)
    heights_world: dict[HeightKey, float] = field(default_factory=dict)


# Measured heights kept per game before the cache starts over (a few hundred objects stand near a map's decks).
MAX_CACHED_HEIGHTS = 50_000
# One cache per loaded game: the blocker guard measures the same objects round every deck before and after each edit,
# and an ALO parse costs milliseconds. Weak keys drop it with the game.
_MODEL_CACHES: weakref.WeakKeyDictionary[GameData, _GameModelCache] = weakref.WeakKeyDictionary()


def find_deck_intrusions(context: AgentContext, deck: bridge_decks.BridgeDeck) -> list[DeckIntrusion]:
    """Every object (the bridge itself aside) whose drawn model rises more than DECK_INTRUSION_TOLERANCE_WORLD over the
    deck's walk surface anywhere over its drawn footprint. Empty without game data: no model can be read then."""
    if context.game is None:
        return []
    cache: _GameModelCache = _MODEL_CACHES.setdefault(context.game.data, _GameModelCache())
    if len(cache.heights_world) > MAX_CACHED_HEIGHTS:
        cache.heights_world.clear()
    objects: list[Any] = list(context.document.objects)
    pivots: np.ndarray = np.array([placed.position[:2] for placed in objects], dtype=np.float64).reshape(-1, 2)
    distances_world: np.ndarray = bridge_decks.measure_deck_distances_world(deck, pivots)
    intrusions: list[DeckIntrusion] = []
    for index in np.flatnonzero(distances_world <= DECK_INTRUSION_SEARCH_WORLD):
        placed: Any = objects[index]
        name: str = context.provider.type_name(placed)
        if placed.objectid == deck.object_id or name.upper().endswith(EDITOR_ONLY_NAME_SUFFIX):
            continue
        key: HeightKey = (name, tuple(placed.position), tuple(placed.rotation), deck)
        if key not in cache.heights_world:
            cache.heights_world[key] = _measure_object(context.game, cache, name, placed, deck,
                                                       float(distances_world[index]))
        if cache.heights_world[key] > DECK_INTRUSION_TOLERANCE_WORLD:
            intrusions.append(DeckIntrusion(placed.objectid, name, (float(pivots[index, 0]), float(pivots[index, 1])),
                                            cache.heights_world[key]))
    return intrusions


def _measure_object(game: Any, cache: _GameModelCache, name: str, placed: Any, deck: bridge_decks.BridgeDeck,
                    distance_world: float) -> float:
    """The object's height over the deck's walk surface; -inf when its model draws nothing over the deck."""
    model: DrawnModel | None = _read_drawn_model(game.data, game.catalogue, cache, name)
    if model is None or distance_world > model.reach_world:
        return -math.inf
    return _measure_height_above_deck(model, placed, deck,
                                      bridge_decks.sample_footprint_points(deck, DECK_SAMPLE_STEP_WORLD))


def _read_drawn_model(game_data: GameData, catalogue: Any, cache: _GameModelCache,
                      type_name: str) -> DrawnModel | None:
    if type_name in cache.models:
        return cache.models[type_name]
    try:
        triangles: np.ndarray = placement_tools.read_drawn_triangles(game_data, catalogue, type_name)
    except ValueError:
        # A type whose model cannot be read (a marker, a proxy, or a missing or corrupt archive file) is treated as
        # drawing nothing: this check adds to the in-game review and must not block every edit over one bad model.
        _LOG.warning("Deck intrusion check skips %s: its model cannot be read", type_name)
        cache.models[type_name] = None
        return None
    model: DrawnModel | None = None
    if len(triangles):
        model = DrawnModel(triangles, float(np.hypot(triangles[..., 0], triangles[..., 1]).max()))
    cache.models[type_name] = model
    return model


def _measure_height_above_deck(model: DrawnModel, placed: Any, deck: bridge_decks.BridgeDeck,
                               deck_points: np.ndarray) -> float:
    """How far the model's highest surface over the deck rises above the deck's walk surface (negative when it stays
    below). Heading alone turns the model: the agent tools place scenery level."""
    base_world: float = float(placed.position[2])
    rises_above_deck: np.ndarray = (model.triangles[:, :, 2].max(axis=1) + base_world
                                    > deck.surface_world + DECK_INTRUSION_TOLERANCE_WORLD)
    offsets: np.ndarray = deck_points - np.asarray(placed.position[:2], dtype=np.float64)
    within_reach: np.ndarray = np.hypot(offsets[:, 0], offsets[:, 1]) <= model.reach_world
    if not rises_above_deck.any() or not within_reach.any():
        return -math.inf
    angle: float = math.radians(float(placed.rotation[2]) + bridge_decks.QUARTER_TURN_DEGREES)
    cosine: float = math.cos(angle)
    sine: float = math.sin(angle)
    reached: np.ndarray = offsets[within_reach]
    local_points: np.ndarray = np.column_stack((cosine * reached[:, 0] + sine * reached[:, 1],
                                                -sine * reached[:, 0] + cosine * reached[:, 1]))
    surfaces: np.ndarray = placement_tools.measure_highest_surfaces(model.triangles[rises_above_deck], local_points)
    if np.isnan(surfaces).all():
        return -math.inf
    return float(np.nanmax(surfaces)) + base_world - deck.surface_world
