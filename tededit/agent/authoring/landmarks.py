"""Planet families and the landmark catalogue: which composed landmarks suit a planet and where their
props go. Pure layout only; the agent tool resolves types against the game, shapes terrain and places."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Literal

from . import district
from tededit.agent.authoring.structure_facing import (
    FacingContext,
    is_structure_type,
    read_front_profile,
    resolve_structure_heading,
)

Point = tuple[float, float]

FAMILY_TEMPERATE = "temperate"
FAMILY_ARID = "arid"
FAMILY_FROZEN = "frozen"
FAMILY_SWAMP = "swamp"
FAMILY_VOLCANIC = "volcanic"
FAMILY_URBAN = "urban"
FAMILIES: tuple[str, ...] = (
    FAMILY_TEMPERATE, FAMILY_ARID, FAMILY_FROZEN, FAMILY_SWAMP, FAMILY_VOLCANIC, FAMILY_URBAN,
)
# The same six families as a type, for tool arguments that name one (keep it in step with FAMILIES).
Family = Literal["temperate", "arid", "frozen", "swamp", "volcanic", "urban"]
# Shipped land skirmish planets by the ground and props their maps use (map.planet_name tags).
PLANET_FAMILIES: dict[str, str] = {
    "alderaan": FAMILY_TEMPERATE, "bothawui": FAMILY_TEMPERATE, "corellia": FAMILY_TEMPERATE,
    "dantooine": FAMILY_TEMPERATE, "dathomir": FAMILY_TEMPERATE, "endor": FAMILY_TEMPERATE,
    "naboo": FAMILY_TEMPERATE, "saleucami": FAMILY_TEMPERATE, "yavin": FAMILY_TEMPERATE,
    "tatooine": FAMILY_ARID, "ryloth": FAMILY_ARID, "geonosis": FAMILY_ARID, "utapau": FAMILY_ARID,
    "honoghr": FAMILY_ARID, "hypori": FAMILY_ARID, "kessel": FAMILY_ARID,
    "hoth": FAMILY_FROZEN, "polus": FAMILY_FROZEN,
    "dagobah": FAMILY_SWAMP, "felucia": FAMILY_SWAMP,
    "shola": FAMILY_VOLCANIC, "mustafar": FAMILY_VOLCANIC,
    "mandalore": FAMILY_URBAN, "bespin": FAMILY_URBAN, "kamino": FAMILY_URBAN, "coruscant": FAMILY_URBAN,
    # campaign: W_Temp*, w_temprock*, or W_Mud under blue, storm, desert, or murky skies.
    "abregadorae": FAMILY_TEMPERATE, "atzerri": FAMILY_TEMPERATE, "bestine": FAMILY_TEMPERATE,
    "carida": FAMILY_TEMPERATE, "eriadu": FAMILY_TEMPERATE, "kashyyyk": FAMILY_TEMPERATE,
    "kuat": FAMILY_TEMPERATE, "muunilinst": FAMILY_TEMPERATE, "myrkr": FAMILY_TEMPERATE,
    "thyferra": FAMILY_TEMPERATE, "wayland": FAMILY_TEMPERATE,
    # campaign: W_Sand_* or W_GeoRockChannel under murky, storm, smog, or volcanic orange skies.
    "byss": FAMILY_ARID, "fondor": FAMILY_ARID, "korriban": FAMILY_ARID, "rattatak": FAMILY_ARID,
    # campaign: W_Snow_Sm under snow, blue, or storm skies.
    "alzociii": FAMILY_FROZEN, "ilum": FAMILY_FROZEN,
    # campaign: W_Dirt, W_Mud, or W_SmoothDirt under murky skies with rain.
    "fresia": FAMILY_SWAMP, "jabiim": FAMILY_SWAMP, "nalhutta": FAMILY_SWAMP,
    # campaign: W_Lava_* under evening desert skies with ash.
    "aetenii": FAMILY_VOLCANIC, "sullust": FAMILY_VOLCANIC,
    # campaign: W_Road or W_Urban_* paving under desert, murky, blue, or storm skies.
    "anaxes": FAMILY_URBAN, "bonadan": FAMILY_URBAN, "corulag": FAMILY_URBAN,
    "manaan": FAMILY_URBAN, "moncalimari": FAMILY_URBAN, "taris": FAMILY_URBAN,
}

LAYOUT_CLUSTER = "cluster"
LAYOUT_RING = "ring"
LAYOUT_TRAIL = "trail"
LAYOUT_WALLED = "walled"
TERRAIN_LEVEL = "level"
TERRAIN_MOUND = "mound"
TERRAIN_CRATER = "crater"
# A landmark this wide fills about a third of the default skirmish camera frame, enough to read as one feature.
DEFAULT_LANDMARK_RADIUS_WORLD = 260.0
CLUSTER_CORE_RATIO = 0.35
RING_RADIUS_RATIO = 0.8
RING_JITTER_SPACING_RATIO = 0.25
TRAIL_START_RATIO = 0.45
# Half the centrepiece plus half again keeps satellites clear of its footprint.
CENTREPIECE_CLEARANCE_RATIO = 0.75
TRAIL_END_RATIO = 1.8
TRAIL_SPREAD_RATIO = 0.35
WALL_GATE_COUNT = 3
GATE_HALF_DEGREES = 22.0
PLACEMENT_ATTEMPTS_PER_PROP = 30
FULL_TURN_DEGREES = 360.0
HALF_TURN_DEGREES = 180.0
QUARTER_TURN_DEGREES = 90.0


@dataclass(frozen=True)
class LandmarkRecipe:
    kind: str
    description: str
    families: tuple[str, ...]
    centre_types: tuple[str, ...]
    satellite_types: tuple[str, ...]
    satellite_count: int
    layout: str
    terrain: str
    radius_world: float = DEFAULT_LANDMARK_RADIUS_WORLD


# Type names come from the stock FoC catalogue; the tool keeps only those the configured game defines.
CATALOGUE: tuple[LandmarkRecipe, ...] = (
    LandmarkRecipe(
        "ruin_field", "Broken walls and foundations around one larger ruin on levelled ground.",
        (FAMILY_TEMPERATE, FAMILY_ARID, FAMILY_SWAMP, FAMILY_URBAN),
        ("PROP_RUINS07", "PROP_RUINS05", "PROP_RUINS03", "PROP_RUINS01", "PROP_TEMPERATE_SITHTOMB"),
        ("PROP_RUINS00", "PROP_RUINS02", "PROP_RUINS04", "PROP_RUINS06", "PROP_RUINS_A", "PROP_RUINS_B",
         "PROP_RUINS_C", "PROP_RUINS_D", "PROP_TEMPERATE_SITHSTATUE"),
        9, LAYOUT_CLUSTER, TERRAIN_LEVEL),
    LandmarkRecipe(
        "crashed_ship", "A wreck in a shallow impact crater with a debris trail behind it.",
        FAMILIES,
        ("PROP_ACCLAMATOR_WRECK_2", "PROP_LRS_WRECK", "PROP_CRASHED_SHUTTLE"),
        ("PROP_DEBRIS_GEN_00", "PROP_DEBRIS_GEN_02", "PROP_DEBRIS_GEN_03", "PROP_DEBRIS_GEN_04",
         "PROP_DEBRIS_GEN_06", "PROP_DEBRIS_GEN_07", "PROP_DEBRIS_GEN_08", "PROP_DEBRIS_GEN_09"),
        8, LAYOUT_TRAIL, TERRAIN_CRATER, 300.0),
    LandmarkRecipe(
        "rock_formation", "A raised outcrop crowned by large rock forms with boulders at its foot.",
        (FAMILY_TEMPERATE,),
        ("PROP_ROCKFORM_03", "PROP_ROCKFORM_04"),
        ("PROP_ROCK_CLUSTER_03BIG", "PROP_ROCK_CLUSTER_02BIG", "PROP_TEMPROCK_CLUSTER_03", "PROP_TEMPROCK_CLUSTER_02"),
        7, LAYOUT_CLUSTER, TERRAIN_MOUND, 240.0),
    LandmarkRecipe(
        "rock_formation", "A raised outcrop of sandstone forms with boulders at its foot.",
        (FAMILY_ARID,),
        ("PROP_TATOOINE_ROCKFORM00_BIG", "PROP_GEONOSIS_ROCKFORM00", "PROP_TATOOINE_ROCKFORM02"),
        ("PROP_TATOOINE_ROCKFORM00", "PROP_GEONOSIS_ROCKFORM01", "PROP_ROCK_CLUSTER_03", "PROP_ROCK_CLUSTER_02"),
        7, LAYOUT_CLUSTER, TERRAIN_MOUND, 260.0),
    LandmarkRecipe(
        "rock_formation", "A raised outcrop of swamp rock forms.",
        (FAMILY_SWAMP,),
        ("PROP_ROCKFORM_03", "PROP_ROCKFORM_04", "PROP_SALEUCAMI_BULBROCK"),
        ("PROP_ROCKFORM_00", "PROP_SALEUCAMI_BULBROCK_SML", "PROP_ENDRROCK_CLUSTER_02"),
        7, LAYOUT_CLUSTER, TERRAIN_MOUND, 240.0),
    LandmarkRecipe(
        "rock_formation", "An ice ridge with fallen ice rock around it.",
        (FAMILY_FROZEN,),
        ("PROP_ICE_MOUNTAIN00", "PROP_ICE_MOUNTAIN01"),
        ("PROP_ICERCKSLIDE_00", "PROP_TEMPROCK_CLUSTER_02", "PROP_TEMPROCK_CLUSTER_03"),
        8, LAYOUT_CLUSTER, TERRAIN_MOUND, 280.0),
    LandmarkRecipe(
        "rock_formation", "Volcanic rock forms and crystal on a raised crust.",
        (FAMILY_VOLCANIC,),
        ("PROP_VOLCANO_ROCKFORM01", "PROP_VOLCANO_ROCKFORM02", "PROP_VOLCANO_CRYSTAL_PURPLE"),
        ("PROP_VOLCANO_ROCKCLUST_A", "PROP_VOLCANO_ROCKCLUST_B", "PROP_VOLCANO_ROCKCLUST_D", "PROP_VOL_STEAM00"),
        8, LAYOUT_CLUSTER, TERRAIN_MOUND, 220.0),
    LandmarkRecipe(
        "monument", "A temple or tomb on a levelled plaza ringed by statues.",
        (FAMILY_TEMPERATE, FAMILY_URBAN),
        ("PROP_MASSASSI_TEMPLE", "PROP_URBAN_JEDITEMPLE", "PROP_TEMPERATE_SITHTOMB"),
        ("PROP_URBAN_STATUE_A", "PROP_URBAN_STATUE_B", "PROP_URBAN_STATUE_C", "PROP_TEMPERATE_SITHSTATUE",
         "PROP_GUNGAN_HEAD_STATUE"),
        8, LAYOUT_RING, TERRAIN_LEVEL, 300.0),
    LandmarkRecipe(
        "fortress", "A walled compound with gates and a watch tower on levelled ground.",
        (FAMILY_ARID, FAMILY_FROZEN, FAMILY_VOLCANIC, FAMILY_URBAN),
        ("PROP_GEONOSIS_TOWER_04", "PROP_GUARD_TOWER"),
        ("PROP_URBAN_HALFWALL_B", "PROP_URBAN_HALFWALL_E", "PROP_GIRDERWALL_BIG"),
        10, LAYOUT_WALLED, TERRAIN_LEVEL, 240.0),
)


@dataclass(frozen=True)
class SizedType:
    """A catalogue type with its measured horizontal size, centred on the pivot."""

    name: str
    size_x_world: float
    size_y_world: float

    @property
    def footprint(self) -> district.Footprint:
        return (self.size_x_world, self.size_y_world,
                -self.size_x_world * district.HALF_RATIO, -self.size_y_world * district.HALF_RATIO)

    @property
    def extent_world(self) -> float:
        return max(self.size_x_world, self.size_y_world)


@dataclass(frozen=True)
class LandmarkProp:
    type_name: str
    position: Point
    heading: float
    footprint: district.Polygon


def family_for_planet(planet: str | None) -> str | None:
    if not planet:
        return None
    return PLANET_FAMILIES.get(planet.strip().casefold())


def recipes_for_family(family: str) -> tuple[LandmarkRecipe, ...]:
    return tuple(recipe for recipe in CATALOGUE if family in recipe.families)


def choose_centrepiece(candidates: tuple[SizedType, ...], target_extent_world: float) -> SizedType:
    """The candidate whose larger side is nearest the landmark's target size."""
    return min(candidates, key=lambda entry: abs(entry.extent_world - target_extent_world))


def plan_landmark(
    recipe: LandmarkRecipe,
    centre: Point,
    scale_ratio: float,
    heading_degrees: float,
    centrepiece: SizedType,
    satellites: tuple[SizedType, ...],
    seed: int,
) -> tuple[LandmarkProp, ...]:
    rng: random.Random = random.Random(f"{seed}:landmark:{recipe.kind}")
    # A large centrepiece widens the landmark so its satellites stand clear of it.
    radius_world: float = max(recipe.radius_world * scale_ratio, centrepiece.extent_world * CENTREPIECE_CLEARANCE_RATIO)
    inner_ratio: float = max(CLUSTER_CORE_RATIO, centrepiece.extent_world * district.HALF_RATIO / radius_world)
    occupied: list[district.Polygon] = []
    props: list[LandmarkProp] = [_place(centrepiece, centre, heading_degrees, occupied)]
    # Larger landmarks gain satellites with their area, not their radius.
    count: int = max(1, round(recipe.satellite_count * scale_ratio * scale_ratio))
    if not satellites:
        return tuple(props)
    if recipe.layout == LAYOUT_WALLED:
        props.extend(_plan_walls(centre, radius_world, satellites, rng, occupied))
        return tuple(props)
    for index in range(count):
        candidate: LandmarkProp | None = _plan_satellite(
            recipe.layout, index, count, centre, radius_world, inner_ratio, heading_degrees,
            rng.choice(satellites), rng, occupied,
        )
        if candidate is not None:
            props.append(candidate)
    return tuple(props)


def _place(entry: SizedType, position: Point, heading_degrees: float,
           occupied: list[district.Polygon]) -> LandmarkProp:
    footprint: district.Polygon = district.rectangle(position, heading_degrees, entry.footprint)
    occupied.append(footprint)
    return LandmarkProp(entry.name, position, heading_degrees, footprint)


def _plan_satellite(
    layout: str, index: int, count: int, centre: Point, radius_world: float, inner_ratio: float,
    heading_degrees: float, entry: SizedType, rng: random.Random, occupied: list[district.Polygon],
) -> LandmarkProp | None:
    for _ in range(PLACEMENT_ATTEMPTS_PER_PROP):
        position: Point = _propose_position(layout, index, count, centre, radius_world, inner_ratio, heading_degrees, rng)
        heading: float = (
            math.degrees(math.atan2(centre[1] - position[1], centre[0] - position[0]))
            if layout == LAYOUT_RING else rng.uniform(0.0, FULL_TURN_DEGREES)
        )
        if is_structure_type(entry.name):
            heading = resolve_structure_heading(entry.name, position, FacingContext(clearing_centre=centre))
        footprint: district.Polygon = district.rectangle(position, heading, entry.footprint)
        if any(district.intersects(footprint, other) for other in occupied):
            continue
        occupied.append(footprint)
        return LandmarkProp(entry.name, position, heading, footprint)
    return None


def _propose_position(
    layout: str, index: int, count: int, centre: Point, radius_world: float, inner_ratio: float,
    heading_degrees: float, rng: random.Random,
) -> Point:
    if layout == LAYOUT_RING:
        # Evenly spaced with jitter, so the ring reads as deliberate but not machined.
        spacing_degrees: float = FULL_TURN_DEGREES / count
        angle_degrees: float = index * spacing_degrees + rng.uniform(-1.0, 1.0) * spacing_degrees * RING_JITTER_SPACING_RATIO
        ring_world: float = radius_world * RING_RADIUS_RATIO
        angle: float = math.radians(angle_degrees)
        return centre[0] + ring_world * math.cos(angle), centre[1] + ring_world * math.sin(angle)
    if layout == LAYOUT_TRAIL:
        # Debris lies behind the wreck along its approach, spreading wider with distance.
        along_ratio: float = rng.uniform(max(TRAIL_START_RATIO, inner_ratio), TRAIL_END_RATIO)
        across_ratio: float = rng.uniform(-1.0, 1.0) * TRAIL_SPREAD_RATIO * along_ratio
        back: float = math.radians(heading_degrees + HALF_TURN_DEGREES)
        side: float = back + math.radians(QUARTER_TURN_DEGREES)
        return (centre[0] + radius_world * (along_ratio * math.cos(back) + across_ratio * math.cos(side)),
                centre[1] + radius_world * (along_ratio * math.sin(back) + across_ratio * math.sin(side)))
    # Cluster: an even spread between the centrepiece's edge and the landmark radius (square root keeps area density even).
    distance_ratio: float = inner_ratio + (1.0 - inner_ratio) * math.sqrt(rng.random())
    angle = rng.uniform(0.0, 2.0 * math.pi)
    return (centre[0] + radius_world * distance_ratio * math.cos(angle),
            centre[1] + radius_world * distance_ratio * math.sin(angle))


def _plan_walls(
    centre: Point, radius_world: float, walls: tuple[SizedType, ...], rng: random.Random,
    occupied: list[district.Polygon],
) -> list[LandmarkProp]:
    """Wall modules end to end around a ring, leaving gates so the compound never closes a lane."""
    gate_offset_degrees: float = rng.uniform(0.0, FULL_TURN_DEGREES)
    gates: tuple[float, ...] = tuple(
        gate_offset_degrees + index * FULL_TURN_DEGREES / WALL_GATE_COUNT for index in range(WALL_GATE_COUNT)
    )
    circumference_world: float = 2.0 * math.pi * radius_world
    props: list[LandmarkProp] = []
    along_world: float = 0.0
    while along_world < circumference_world:
        entry: SizedType = rng.choice(walls)
        length_world: float = entry.extent_world
        middle_degrees: float = math.degrees((along_world + length_world * district.HALF_RATIO) / radius_world)
        along_world += length_world
        if any(_angle_between(middle_degrees, gate) < GATE_HALF_DEGREES for gate in gates):
            continue
        angle: float = math.radians(middle_degrees)
        position: Point = (centre[0] + radius_world * math.cos(angle), centre[1] + radius_world * math.sin(angle))
        # The long side follows the ring's tangent.
        tangent_degrees: float = middle_degrees + QUARTER_TURN_DEGREES
        heading: float = tangent_degrees if entry.size_x_world >= entry.size_y_world else middle_degrees
        if read_front_profile(entry.name).wall_axis_degrees is not None:
            heading = resolve_structure_heading(entry.name, position, FacingContext(wall_run_degrees=tangent_degrees))
        footprint: district.Polygon = district.rectangle(position, heading, entry.footprint)
        if any(district.intersects(footprint, other) for other in occupied):
            continue
        occupied.append(footprint)
        props.append(LandmarkProp(entry.name, position, heading, footprint))
    return props


def _angle_between(first_degrees: float, second_degrees: float) -> float:
    difference: float = (first_degrees - second_degrees) % FULL_TURN_DEGREES
    return min(difference, FULL_TURN_DEGREES - difference)
