# Testing a galactic conquest land map in game

How to play one `.ted` as a planet's galactic conquest (GC) land battle in Forces of Corruption, check the five
things the spec asks for, and leave the machine as it was. Three tools do the parts that do not need eyes:

- `tools/gc_test_mod.py` writes the throwaway mod;
- `tools/gc_ingame_run.py` owns one run folder: preflight, setup, launch, window focus, recording and a verified
  cleanup;
- `tools/gc_ingame_evidence.py` draws the map's markers over a minimap capture, records the checks and writes the
  report.

The menus and the invasion itself are played by hand.

## What the test mod does

`install` copies the `.ted` over the planet's `Land_Tactical_Map` (from `PLANETS.XML`), and rewires one campaign:
Galactic Conquest, Heart of the Maw, played as the Empire. Only that planet and Corellia, the Empire's home in
this campaign, change:

- the planet's stock starting forces are removed and replaced with a small Rebel base (barracks, light vehicle
  factory, base shield, turbolaser tower) and a few Rebel units;
- an Imperial army waits at Corellia: two Star Destroyers, then four stormtrooper companies, then three vehicle
  companies. The escort is needed: the Rebel AI sends a cruiser to the planet's orbit, and when the space battle
  is lost, the army aboard is lost with it. Infantry come first because only infantry capture reinforcement
  points;
- the stormtroopers see the whole tactical map (`Land_FOW_Reveal_Range` 10000 in the mod's `GroundInfantry.xml`),
  so the defenders and every slot can be checked;
- the planet and the trade route that joins it to Corellia are added to the campaign if missing. The planet must
  sit next to Corellia on a shipped route; `install` names the route or refuses;
- the intro logo movies are blanked so the main menu appears in seconds.

The mod folder lives under the temp directory, because a `Modpath` containing a space loads no mod at all.

## Running it

Every command takes `--run-folder DIR`; one folder holds one run (`run.json`, captures, `battle.mp4`).

1. `py -3.12 tools/gc_ingame_run.py preflight`. It refuses while any game process runs (two instances at once
   can crash the GPU driver; wait 30 s after the last one exits). It also checks Steam's launch state: a direct
   launch quits about 0.2 s after start when `HKCU\Software\Valve\Steam\ActiveProcess` `pid` is not the live
   `steam.exe` or `ActiveUser` is 0, which happens after a Steam restart. Preflight prints the values
   `--fix-steam` would write; pass `--fix-steam` only after the owner's OK.
2. `py -3.12 tools/gc_ingame_run.py start <map.ted> Tatooine`. It snapshots the game folder and the `Profile0`
   registry values, installs the mod, and turns a profiling `d3d9.dll` proxy off (`d3d9_profile.ini`, written only
   when none exists).
3. `py -3.12 tools/gc_ingame_run.py launch`, from an interactive terminal. It keeps running until the game exits, so a stall guard that kills its whole process tree on exit
   cannot take the game with it. Then `focus`, and `record <seconds>` in the background (8 fps, 1280 px wide).
4. In the game: Single Player, Galactic Conquest, Heart of the Maw, Easy, side Empire, Start Game;
   close the objectives panel.
5. Load the army: select Corellia and zoom into the planet (magnifier at the bottom left of the galaxy view). Drag
   each ground unit from the planet's unit board into Fleet 1; leave the heroes. Zoom out, then drag the fleet
   icon onto the target planet. Keep the game running: a paused galaxy ignores these drags.
6. Auto-resolve the space battle, return to the galaxy, select the planet and zoom in.
7. Drag the stormtroopers from the fleet onto the base layout; Begin. **Land infantry first.**
8. Capture a reinforcement point with the infantry. Unit capacity starts full with the landed company (2/2 in the
   2026-12-04 run); a second held point raised it to 2/5. Call for Reinforcements is the third button in the
   column beside the minimap; drop units inside the hologram zone around a held point.
9. Advance on the base and watch the defence.
10. Capture the full client at moments that show each check, then
    `py -3.12 tools/gc_ingame_evidence.py overlay <capture.png> --minimap-rect LEFT TOP RIGHT BOTTOM --out <overlay.png>` to draw the map's markers
    over the minimap (it shows the playable bounds). Record each check with
    `py -3.12 tools/gc_ingame_evidence.py check <id> pass|fail --capture <png> --note <text>`, for the ids
    `defenders_at_positions`, `structures_on_slots`, `attacker_at_entry`, `reinforcements_at_points` and
    `ai_defends`, and write the page with `report --out <html>`.
11. `py -3.12 tools/gc_ingame_run.py finish`. It stops only the game whose `MODPATH` is this run's mod, removes the
    mod and the ini, and compares the game folder and profile with the snapshots. Files every launch rewrites
    (`log/PGCrashCollector.txt`, the `_*.txt` logs, `d3d9_profile.log`) are ignored; any other change exits 1.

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

## What the second run showed (2026-12-04, Tatooine)

The test map was the milestone 2 desert build (style Rattatak 01, so the ground is red in game): every campaign
marker placed by the agent's gameplay and routes layers.

| Check | Result |
|---|---|
| The attacker lands at the entry | Pass. The stormtroopers came down at the bottom-left entry. |
| The planet's structures appear on their slots | Pass. On the minimap the structures sat at the power generator, a turbolaser slot and the base shield marker. |
| The defender's army appears at the defending forces positions | Pass, judged by eye: T2-B tanks held positions among the base buildings inside the shield. The overlay now replaces this judgement. |
| Reinforcements can be called down at owned reinforcement points | Pass. All three points showed where they were placed; capacity went 2/2 to 2/5 with the second point, and an AT-AT and AT-STs landed in the zone. |
| The AI defender moves and fights | Pass. Rebel infantry came out to meet the walkers; the tanks and turbolasers destroyed them. |

The game first quit 0.2 s after every launch, the unmodded game too. A Steam restart cleared it once the restarted
Steam's `ActiveProcess` values were set (preflight now checks this).

## What the first tool-driven run showed (2026-12-04, Tatooine)

The same map, run end to end with the tools above: all five checks passed and `finish` found the game folder and
profile unchanged. The minimap overlay put the attacker entry under the landed company, structures on the base
shield, power generator, turbolaser and two In Base Special markers, and the three Rebel units on Defending Forces
Positions. A captured point raised unit capacity to 2/3 and its zone took a shuttle drop; the turbolaser, infantry
and speeders then destroyed the attack. The run found two tool bugs, both fixed: the stall guard killed the game when
`launch` returned, and `record` overwrote checks recorded while it ran.
