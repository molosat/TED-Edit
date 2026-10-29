"""The budget readout's reference (Phase 8 X6): the largest count of objects,
decals, AI zones and tracks over the shipped maps, printed as JSON with the
map holding each maximum. Read-only: it writes no file.

    py -3.12 -m tededit.tools.budget_scan [--game DIR]
"""

import argparse
import json
import sys
from pathlib import Path

from ..gamedata import GameData, find_game_roots

KINDS = ("objects", "decals", "zones", "tracks")
PREFIX = "DATA/ART/MAPS/"


def scan(data):
    """{kind: {"value": n, "map": path}} over every shipped .TED map, plus
    "maps" (how many were read) and "unreadable" (paths that failed)."""
    from ..document import MapDocument
    best = {kind: {"value": 0, "map": None} for kind in KINDS}
    read, unreadable = 0, []
    for path in data.list(PREFIX + "*"):
        if not path.upper().startswith(PREFIX) or not path.upper().endswith(".TED"):
            continue
        try:
            document = MapDocument.from_bytes(data.read(path), Path(path.rsplit("/", 1)[-1]))
        except Exception:
            unreadable.append(path)
            continue
        read += 1
        for kind in KINDS:
            records = getattr(document, kind, None)
            if records is None or kind in document.errors:
                continue
            if len(records) > best[kind]["value"]:
                best[kind] = {"value": len(records), "map": path}
    return {**best, "maps": read, "unreadable": unreadable}


def main(argv=None):
    parser = argparse.ArgumentParser(prog="py -m tededit.tools.budget_scan",
                                     description="The largest object, decal, zone and track counts of the shipped maps")
    parser.add_argument("--game", help="the game folder (default: the first one found)")
    args = parser.parse_args(argv)
    root = args.game
    if root is None:
        roots = find_game_roots()
        if not roots:
            print("No game folder found; pass --game", file=sys.stderr)
            return 2
        root = roots[0]
    result = scan(GameData(root))
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
