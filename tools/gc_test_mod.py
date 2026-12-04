"""Writes and removes a throwaway FoC test mod that plays one .ted as a planet's galactic conquest land map.
The Heart of the Maw campaign starts an infantry-first Imperial army one hyperspace hop from the Rebel base.
Its stormtroopers reveal the tactical map. The tool never touches the game folder or any real mod.

    py -3.12 tools/gc_test_mod.py install <game root> <map.ted> <planet>
    py -3.12 tools/gc_test_mod.py remove <mod folder>

Launch with: swfoc.exe LANGUAGE=ENGLISH MODPATH=<mod folder> -WINDOWED  (docs/testing-gc-ingame.md).
"""

from __future__ import annotations

import argparse
import re
import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tededit.gamedata import GameData  # noqa: E402

CAMPAIGN_NAME = "Sandbox_Heart_Of_The_Maw_Empire"
CAMPAIGN_FILE = "CAMPAIGNS_UNDERWORLD_GC.XML"
# Corellia is the Empire's home in this campaign; the attack army starts there.
ATTACKER_PLANET = "Corellia"
# A Modpath containing a space loads no mod at all, so the folder lives under the temp directory.
MOD_FOLDER_NAME = "tededit_gc_test_mod"
# Written into the mod so remove_gc_test_mod never deletes a folder it did not create.
SENTINEL_NAME = "TEDEDIT_GC_TEST_MOD"
DEFENDER_FORCES = ("R_Ground_Barracks", "R_Ground_Light_Vehicle_Factory", "R_Ground_Base_Shield",
                   "R_Ground_Turbolaser_Tower", "Rebel_Infantry_Squad", "Rebel_Infantry_Squad",
                   "Rebel_Light_Tank_Brigade")
# The Star Destroyers escort the army: the Rebel AI sends a cruiser to defend the planet's orbit, and a lost
# space battle takes the carried army with it (first spike run, 2026-12-02).
# Land infantry first because only infantry can capture reinforcement points and landing capacity starts full.
ATTACKER_FORCES = (
    "Star_Destroyer",
    "Star_Destroyer",
    "Imperial_Stormtrooper_Squad",
    "Imperial_Stormtrooper_Squad",
    "Imperial_Stormtrooper_Squad",
    "Imperial_Stormtrooper_Squad",
    "Imperial_Heavy_Assault_Company",
    "Imperial_Anti_Infantry_Brigade",
    "Imperial_Heavy_Scout_Squad",
)
ATTACKER_REVEAL_RANGE_WORLD_UNITS = 10000
# The stormtrooper (the Imperial_Stormtrooper_Squad member) is defined here; the game matches file names
# case-insensitively, so the mod's copy overrides the shipped one under this name.
INFANTRY_FILE = "GroundInfantry.xml"
# The intro logos are blanked so the main menu appears in seconds (format reference fast-boot kit).
SKIPPED_MOVIES = ("Logo1", "Logo2")


def read_land_map_name(planets_xml: str, planet: str) -> str:
    """The planet's Land_Tactical_Map file name from PLANETS.XML."""
    block: re.Match[str] | None = re.search(rf'<Planet Name="{re.escape(planet)}">(.*?)</Planet>', planets_xml,
                                            re.S | re.I)
    if block is None:
        raise ValueError(f"PLANETS.XML has no planet {planet!r}")
    found: re.Match[str] | None = re.search(r"<Land_Tactical_Map>\s*(\S+)\s*</Land_Tactical_Map>", block.group(1))
    if found is None:
        raise ValueError(f"{planet} has no Land_Tactical_Map")
    return found.group(1)


def find_route_name(routes_xml: str, planet: str) -> str:
    """The shipped trade route joining the attacker planet and the target, in either direction."""
    for first, second in ((ATTACKER_PLANET, planet), (planet, ATTACKER_PLANET)):
        pattern: str = (rf'<TradeRoute Name="([^"]+)">\s*<Point_A>\s*{re.escape(first)}\s*</Point_A>\s*'
                        rf"<Point_B>\s*{re.escape(second)}\s*</Point_B>")
        found: re.Match[str] | None = re.search(pattern, routes_xml, re.I)
        if found is not None:
            return found.group(1)
    raise ValueError(f"No shipped trade route joins {ATTACKER_PLANET} and {planet}; pick a planet next to it")


def rewire_campaign(campaigns_xml: str, planet: str, route: str) -> str:
    """The campaign file with the test campaign's target planet held by Rebels and an army at the attacker planet."""
    block_pattern: str = rf'(<Campaign Name="{CAMPAIGN_NAME}">)(.*?)(</Campaign>)'
    block: re.Match[str] | None = re.search(block_pattern, campaigns_xml, re.S)
    if block is None:
        raise ValueError(f"{CAMPAIGN_FILE} has no campaign {CAMPAIGN_NAME}")
    body: str = re.sub(rf"\s*<Starting_Forces>\s*\w+\s*,\s*{re.escape(planet)}\s*,[^<]*</Starting_Forces>", "", block.group(2),
                       flags=re.I)
    body = _add_list_entry(body, "Locations", planet)
    body = _add_list_entry(body, "Trade_Routes", route)
    forces: list[str] = [f"<Starting_Forces> Rebel, {planet}, {unit} </Starting_Forces>" for unit in DEFENDER_FORCES]
    forces += [f"<Starting_Forces> Empire, {ATTACKER_PLANET}, {unit} </Starting_Forces>" for unit in ATTACKER_FORCES]
    body += "\n" + "\n".join(forces) + "\n"
    return campaigns_xml[:block.start()] + block.group(1) + body + block.group(3) + campaigns_xml[block.end():]


def _add_list_entry(body: str, tag: str, entry: str) -> str:
    found: re.Match[str] | None = re.search(rf"<{tag}>(.*?)</{tag}>", body, re.S)
    if found is None:
        raise ValueError(f"{CAMPAIGN_NAME} has no <{tag}>")
    entries: list[str] = [item.strip() for item in found.group(1).split(",") if item.strip()]
    if entry.casefold() in (item.casefold() for item in entries):
        return body
    return body[:found.start(1)] + "\n" + ",\n".join([*entries, entry]) + "\n" + body[found.end(1):]


def blank_intro_movies(movies_xml: str) -> str:
    for movie in SKIPPED_MOVIES:
        movies_xml = re.sub(rf'(<Movie Name="{movie}">.*?<Movie_File>)[^<]*(</Movie_File>)', r"\1\2", movies_xml,
                            flags=re.S)
    return movies_xml


def reveal_attacker_infantry(infantry_xml: str) -> str:
    """Give Stormtroopers enough sight to inspect the base while preserving the rest of the XML text."""
    block: re.Match[str] | None = re.search(
        r"<GroundInfantry\s+Name\s*=\s*(['\"])Stormtrooper\1\s*>(?P<body>.*?)</GroundInfantry\s*>",
        infantry_xml,
        re.I | re.S,
    )
    if block is None:
        raise ValueError("GroundInfantry.xml has no Stormtrooper block")

    # Fog hid the in-base slots in the 2026-12-02 run.
    reveal_tag: str = f"<Land_FOW_Reveal_Range>{ATTACKER_REVEAL_RANGE_WORLD_UNITS}</Land_FOW_Reveal_Range>"
    body: str = block.group("body")
    updated_body: str
    replacements: int
    updated_body, replacements = re.subn(
        r"<Land_FOW_Reveal_Range\s*>[^<]*</Land_FOW_Reveal_Range\s*>", reveal_tag, body, flags=re.I,
    )
    if replacements == 0:
        updated_body = body + reveal_tag
    return infantry_xml[:block.start("body")] + updated_body + infantry_xml[block.end("body"):]


def install_gc_test_mod(game_root: Path, ted_path: Path, planet: str) -> Path:
    """Writes the map, campaign, fast boot and infantry sight overrides and returns the launch Modpath."""
    game: GameData = GameData(game_root)

    def read_text(name: str) -> str:
        return game.read(f"DATA/XML/{name}").decode("latin-1")

    land_map: str = read_land_map_name(read_text("PLANETS.XML"), planet)
    route: str = find_route_name(read_text("TRADEROUTES.XML"), planet)
    infantry_xml: str = reveal_attacker_infantry(read_text(INFANTRY_FILE))
    mod_folder: Path = Path(tempfile.gettempdir()) / MOD_FOLDER_NAME
    if mod_folder.exists():
        remove_gc_test_mod(mod_folder)
    maps_folder: Path = mod_folder / "Data" / "Art" / "Maps"
    xml_folder: Path = mod_folder / "Data" / "XML"
    maps_folder.mkdir(parents=True)
    xml_folder.mkdir(parents=True)
    (mod_folder / SENTINEL_NAME).write_text(f"{planet} <- {ted_path}\n", encoding="utf-8")
    shutil.copyfile(ted_path, maps_folder / land_map)
    (xml_folder / CAMPAIGN_FILE).write_text(rewire_campaign(read_text(CAMPAIGN_FILE), planet, route), encoding="latin-1")
    (xml_folder / "MOVIES.XML").write_text(blank_intro_movies(read_text("MOVIES.XML")), encoding="latin-1")
    (xml_folder / INFANTRY_FILE).write_text(infantry_xml, encoding="latin-1")
    print(f"Test mod at {mod_folder}: {land_map} overridden; campaign {CAMPAIGN_NAME} (Galactic Conquest, "
          f"Heart of the Maw, Empire) has the army at {ATTACKER_PLANET} one hop from Rebel {planet} via {route}")
    return mod_folder


def remove_gc_test_mod(mod_folder: Path) -> None:
    if not (mod_folder / SENTINEL_NAME).is_file():
        raise ValueError(f"{mod_folder} is not a GC test mod (no {SENTINEL_NAME}); not deleting it")
    shutil.rmtree(mod_folder)
    print(f"Removed test mod {mod_folder}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    install = commands.add_parser("install")
    install.add_argument("game_root", type=Path)
    install.add_argument("ted_path", type=Path)
    install.add_argument("planet")
    remove = commands.add_parser("remove")
    remove.add_argument("mod_folder", type=Path)
    arguments: argparse.Namespace = parser.parse_args()
    if arguments.command == "install":
        install_gc_test_mod(arguments.game_root, arguments.ted_path, arguments.planet)
    else:
        remove_gc_test_mod(arguments.mod_folder)


if __name__ == "__main__":
    main()
