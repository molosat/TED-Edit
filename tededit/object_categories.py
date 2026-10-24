"""The editor category tag and stable browser chip precedence."""
from functools import lru_cache

CHIPS = ("Props", "Units", "Structures", "Markers", "Vegetation")


def editor_category(definitions, name) -> str:
    node = definitions.get(name.upper())
    return node.tag if node is not None else "Unknown"


@lru_cache(maxsize=16384)
def browser_chip(category, name) -> str:
    tag, name = category.upper(), name.upper()
    if "MARKER" in tag: return "Markers"
    if any(word in tag for word in ("STRUCTURE", "BUILDABLE", "STARBASE")): return "Structures"
    if any(word in tag for word in ("UNIT", "INFANTRY", "VEHICLE", "COMPANY", "SQUADRON", "HERO",
                                    "TRANSPORT", "FIGHTER", "CORVETTE", "FRIGATE", "CAPITAL")): return "Units"
    if "PROP" in tag and any(word in name for word in ("TREE", "PLANT", "FOLIAGE", "BUSH", "GRASS", "FERN", "SHRUB", "FLORA")):
        return "Vegetation"
    return "Props"
