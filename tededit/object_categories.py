"""Resolve object types for the browser, document and agent without Qt."""

from collections.abc import Mapping
from functools import lru_cache
import re
from typing import Protocol

TREES = "Trees & plants"
GROUND_COVER = "Ground cover"
ROCKS = "Rocks & cliffs"
BUILDINGS = "Building props & ruins"
LIGHTS = "Lights & lamps"
FENCES = "Fences & walls"
DEBRIS = "Debris & clutter"
STORY_CINEMATIC = "Story & cinematic"
SPACE_PROPS = "Space props"
OTHER_PROPS = "Other props"
MARKERS = "Markers"
UNITS = "Units"
STRUCTURES = "Structures"
UNCATEGORISED = "Uncategorised"

PROP_CATEGORIES = (TREES, GROUND_COVER, ROCKS, BUILDINGS, LIGHTS, FENCES, DEBRIS, STORY_CINEMATIC,
                   SPACE_PROPS, OTHER_PROPS)
CHIPS = (*PROP_CATEGORIES, MARKERS, UNITS, STRUCTURES, UNCATEGORISED)

CATEGORY_COLOURS = {
    TREES: "#4d9b65", GROUND_COVER: "#91a958", ROCKS: "#9b887c", BUILDINGS: "#b68155",
    LIGHTS: "#dab653", FENCES: "#9c6a59", DEBRIS: "#a57c7b", STORY_CINEMATIC: "#c07a9a",
    SPACE_PROPS: "#6f86b8", OTHER_PROPS: "#857eab",
    MARKERS: "#49a3ad", UNITS: "#5c8dcc", STRUCTURES: "#a475ba", UNCATEGORISED: "#858996",
}

TREE_KEYWORDS = ("TREE", "BUSH", "SHRUB", "PALM", "CACTUS", "CATTAIL", "VINE", "FOLIAGE",
                 "FLORA", "PLANT", "TRUNK", "STUMP", "PINE", "SABERLEAF", "TENDRIL",
                 "CONIFER", "UQALIP", "BAMBOO", "CANOPY", "MAPLE", "MUSHCAP")
GROUND_COVER_KEYWORDS = ("GRASS", "FLOWER", "MOSS", "FERN", "LILY", "REED", "GROUND_COVER",
                         "GROUNDCOVER", "SHROOM", "LICHEN", "WEED", "LEAF_LITTER")
ROCK_KEYWORDS = ("ROCK", "BOULDER", "CLIFF", "STALAG", "STALAC", "STONE", "CRYSTAL",
                 "ASTEROID", "LAVASPIRE", "ICE_MOUNTAIN", "ICERCK", "_MNT_", "RANCOR_CAVE")
BUILDING_KEYWORDS = ("BUILDING", "BLDG", "HOUSE", "_HUT_", "RUIN", "HANGAR", "HANGER", "GARAGE",
                     "TEMPLE", "TOWER", "BUNKER", "SHELTER", "SHACK", "BRIDGE", "ARCH",
                     "COLUMN", "FACTORY", "DOCK", "DOORWAY", "STAIR", "PLATFORM", "PYLON",
                     "PALACE", "PRISON", "TOMB", "BUILDFACADE", "CIV_STRUCTURE", "URBAN_BLOCK",
                     "TUNNEL", "BASEDOOR")
LIGHT_KEYWORDS = ("LAMP", "LIGHTPOST", "LIGHT_POST", "STREETLIGHT", "FLOODLIGHT", "SPOTLIGHT",
                  "TORCH", "LANTERN", "BEACON", "LIGHTPOLE", "LIGHT_POLE", "ALARM_LIGHT",
                  "LIGHTBEAM", "HEATLIGHT")
FENCE_KEYWORDS = ("FENCE", "WALL", "BARRICADE", "_GATE", "RAILING", "BARRIER")
DEBRIS_KEYWORDS = ("CRATE", "BARREL", "DEBRIS", "SCRAP", "RUBBLE", "CONTAINER", "WRECK",
                    "TRASH", "JUNK", "DUMPSTER", "CANISTER", "BOX", "PALLET", "TANK",
                    "BREAKOFF", "SACK", "SAND_BAG", "SANDBAG", "CHAIR", "TABLE", "BENCH")

# Specific uses win over generic words in names such as STONE_WALL.
PROP_RULES = (
    (LIGHTS, LIGHT_KEYWORDS), (FENCES, FENCE_KEYWORDS), (BUILDINGS, BUILDING_KEYWORDS),
    (GROUND_COVER, GROUND_COVER_KEYWORDS), (TREES, TREE_KEYWORDS), (ROCKS, ROCK_KEYWORDS),
    (DEBRIS, DEBRIS_KEYWORDS),
)
# Mission and cutscene props are tagged Props_Story or Cin_*; they hide together whatever they depict.
STORY_TAG_WORDS = ("STORY",)
CINEMATIC_TAG_PREFIX = "CIN"
SPACE_PROP_TAG = "SPACEPROP"
STRUCTURE_TAG_WORDS = ("STRUCTURE", "BUILDABLE", "STARBASE")
UNIT_TAG_WORDS = ("UNIT", "INFANTRY", "VEHICLE", "COMPANY", "SQUADRON", "HERO", "TRANSPORT",
                  "FIGHTER", "CORVETTE", "FRIGATE", "CAPITAL")
CHIP_CACHE_SIZE = 16_384
RAW_TYPE_CRC = re.compile(r"0X[0-9A-F]{8}")


class _Tagged(Protocol):
    tag: str


def editor_category(definitions: Mapping[str, _Tagged], name: str) -> str:
    node = definitions.get(name.upper())
    return node.tag if node is not None else "Unknown"


@lru_cache(maxsize=CHIP_CACHE_SIZE)
def browser_chip(tag: str, name: str, override: str | None = None) -> str:
    if override in CHIPS:
        return override
    tag, name = tag.upper(), name.upper()
    if "PROP" in tag:
        is_story = tag.startswith(CINEMATIC_TAG_PREFIX) or any(word in tag for word in STORY_TAG_WORDS)
        if is_story:
            return STORY_CINEMATIC
        # Delimit short fragments such as GATE so FRIGATE stays out of fences.
        name = f"_{name.replace(' ', '_')}_"
        for category, keywords in PROP_RULES:
            if any(keyword in name for keyword in keywords):
                return category
        # Keywords come first on space maps too (asteroids stay rocks); a space-wide category would hide everything.
        return SPACE_PROPS if SPACE_PROP_TAG in tag else OTHER_PROPS
    if "MARKER" in tag:
        return MARKERS
    if any(keyword in tag for keyword in STRUCTURE_TAG_WORDS):
        return STRUCTURES
    if any(keyword in tag for keyword in UNIT_TAG_WORDS):
        return UNITS
    return UNCATEGORISED if tag in ("", "UNKNOWN") else OTHER_PROPS
