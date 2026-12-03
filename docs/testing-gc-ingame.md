# Testing a galactic conquest land map in game

How to play one `.ted` as a planet's galactic conquest (GC) land battle in Forces of Corruption, and what the
first run showed. The tool is `tools/gc_test_mod.py`; it writes a throwaway mod and never touches the game folder.

## What the test mod does

`install` copies the `.ted` over the planet's `Land_Tactical_Map` (from `PLANETS.XML`), and rewires one campaign:
Galactic Conquest, Heart of the Maw, played as the Empire. Only that planet and Corellia, the Empire's home in
this campaign, change:

- the planet's stock starting forces are removed and replaced with a small Rebel base (barracks, light vehicle
  factory, base shield, turbolaser tower) and a few Rebel units;
- an Imperial army waits at Corellia, escorted by two Star Destroyers. The escort is needed: the Rebel AI sends a
  cruiser to the planet's orbit, and when the space battle is lost, the army aboard is lost with it;
- the planet and the trade route that joins it to Corellia are added to the campaign if missing. The planet must
  sit next to Corellia on a shipped route; `install` names the route or refuses;
- the intro logo movies are blanked so the main menu appears in seconds.

The mod folder lives under the temp directory, because a `Modpath` containing a space loads no mod at all.

## Running it

1. Close every `StarWarsG.exe` / `swfoc.exe` and wait 30 s. Two game instances at once can crash the GPU driver.
2. Snapshot the game folder's file list and hashes, and export
   `HKCU\Software\Petroglyph\StarWars FOC\Profiles\Profile0`.
3. `py -3.12 tools/gc_test_mod.py install "<game root>/corruption" <map.ted> Tatooine`
4. Launch `swfoc.exe LANGUAGE=ENGLISH MODPATH=<printed mod folder> -WINDOWED` with Steam running.
5. In the game: Single Player, Galactic Conquest, Heart of the Maw, side Empire, Start Game.
6. Load the army: select Corellia and zoom into the planet (magnifier at the bottom left of the galaxy view). Drag
   each ground unit from the planet's unit board into Fleet 1. Zoom out, then drag the fleet icon onto the
   target planet. Keep the game running: a paused galaxy ignores these drags.
7. Win the space battle. Auto-resolve works.
8. Zoom into the target planet and drag ground units from the fleet onto the planet's base layout. The planetary
   battle prompt appears; Begin. **Land infantry in the first wave** (see below).
9. Afterwards: quit, run `py -3.12 tools/gc_test_mod.py remove <mod folder>`, re-hash the game folder and compare,
   and diff the profile export. The launcher rewrites `corruption/log/PGCrashCollector.txt` on every launch; that
   change is expected.

## Placing GC markers with the editor tools

- Markers placed by the agent tools take the GC convention owner 3, as on the shipped campaign maps.
- `Base Shield`, `Power Generator`, `In Base Special`, `Out Base Special` and `Turbolaser Structure Position`
  markers need an explicit heading. Without one, placement fails with "No accessible front/apron".

## What the first run showed (2026-12-02, Tatooine)

The test map was a copy of `_MP_LAND_TATOOINE.TED` with these markers added by hand: one attacker entry, four
defending forces positions, a base shield, a power generator, three In Base Special slots, two turbolaser
slots, one Out Base Special slot, a `Reinforcement_Point_Plus3_Cap` and a defender retreat marker.

| Check | Result |
|---|---|
| The attacker lands at the entry | Pass. Both waves landed at the `Attacker Entry Position`. |
| The planet's structures appear on their slots | Pass for the base shield (at its marker, with its dome) and both turbolaser towers (side by side, as their markers are). Barracks and factory were not seen: fog of war and the defence ended both waves first. |
| The defender's army appears at the defending forces positions | Pass. Rebel T2-B tanks and infantry stood at the defending positions inside the shield. |
| Reinforcements can be called down at the reinforcement point | Pass. The game read the marker as a capacity 3 point. Capturing it raised unit capacity from 0 to 3, and a unit dragged from the reinforcement panel landed in its zone. |
| The AI defender moves and fights | Pass. Rebel infantry left the base to attack the walkers at the reinforcement point; the turbolasers and tanks destroyed both waves. |

Lessons for the procedure:

- Only infantry capture a reinforcement point. A first wave of walkers cannot capture one, and unit capacity
  stays 0 until a point is held, so nothing more can land. Land infantry first.
- Call for Reinforcements is the third button in the column beside the minimap. The landing zone is the hologram
  around a held point; a unit dropped outside it does not land.
- Two waves did not reach the In Base Special slots. To confirm every slot, a later run should start with a
  bigger army, or with no fog on the attacker's infantry (`Land_FOW_Reveal_Range`).

Open findings for the GC layers:

- The In Base Special, Out Base Special, power generator and retreat markers are placed but not yet confirmed in
  game.
- No marker was ignored or misplaced among those that were seen.
