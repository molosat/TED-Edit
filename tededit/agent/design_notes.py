"""Design notes on how Petroglyph's shipped skirmish maps are built, served to agents
through the map_design_notes prompt (and the make_space_map prompt for space). Observations only:
the per-map numbers come from map_census and reference_profile at run time.
"""

# Drawn from all 48 shipped FoC skirmish maps (24 land, 24 space) rendered with
# the game shaders, and from their census rows (symmetry scores 2026-11-08).
INTRODUCTION = """
Map design notes: how Petroglyph's shipped skirmish maps are built.
Use them with map_census (every shipped map, filterable) and reference_profile
(one map or planet in detail): those tools give the numbers for the requested
type; these notes say what the numbers add up to.
"""

LAND_NOTES = """
Land: overall shape
- Fair, not mirrored. Most land maps balance travel distance and objective
  placement, not the terrain itself: bases sit at comparable distances from
  the captures, but the ground between them differs. map_census symmetry
  scores for shipped land skirmish maps run from 0.61 to 0.79; only Bespin's
  cloud-city disc reaches 0.92. A natural map scoring above about 0.85 reads
  as an exact mirror and looks generated. Place the two bases first, then put
  the landmark off the base-to-base axis so the halves cannot match.
- Strong geometry is reserved for built places: radial or rotational layouts
  appear where the setting is a structure (Bespin's city disc, Kamino's
  platforms, Utapau's sinkhole, the basin rings of Felucia and Ryloth). Urban
  and industrial maps (Hypori, Mandalore, Dathomir's prison) use straight walls
  and streets but lay them out irregularly: blocks of different sizes, streets
  that jog, walls that stop.
- A city rarely fills the map as one centred compound. Mandalore keeps its
  built district to one side with a ragged edge, and natural ground, trenches
  and rivers cover the rest; its streets run along the map axes, blocks differ in
  size, and the two sides are not mirror images. Its pavement and street
  textures are in reference_profile layers.paint (slot_shares, slot_carriers).
- Use build_district for urban and industrial neighbourhoods in a polygon covering
  part of the map; dress the remaining ground as natural terrain or ruins.
- City streets are lined with facade blocks, not detached towers or domed houses.
  Take building_types from the reference city's own buildings (reference_profile
  prop_types).
- Natural frames: the playable area is framed by something the planet would
  have (sea, cliffs, dense forest, lava, sky beyond a city edge). A map never
  ends at a flat bare edge.
- One or two landmark features carry the map (a river, a road, a fortress,
  lava fields, a central basin). Lanes and choke points come out of those
  features rather than being cut into flat ground.

Land: terrain
- Landforms are broad and irregular at several scales: ridges, plateaus with
  eroded edges, basins and valleys. Sharp-walled rectangular plateaus belong
  only to built settings.
- Cliffs separate lanes and frame the edges; ramps and gentle slopes open the
  routes. Most playable ground is flat to rolling (see the slope bands).

Land: measured reference values
- Typical medians from stock FoC (24 land skirmish maps) and a community mod
  (361), respectively: slots above 0.5 percent share 14.5 / 13; texture transition
  share 0.23 / 0.18; neighbour RMS height delta 8.9 / 7.6 world units; mean slope
  12.1 / 9.7 degrees; cliff share 0.066 / 0.042; objects per hectare 0.40 / 0.54;
  populated categories 7.5 / 15. Stock land object_clustering_ratio (Clark-Evans,
  non-marker XY placements) ranges about 0.63 to 0.90, median about 0.74; lower
  means more clustered. Stock height-band shares (below_zero, low,
  middle, high) are typically 0.18, 0.30, 0.27, 0.12; these independent medians
  need not sum to one. Use compare_to_census for the requested map's cohort,
  rather than treating these overall medians as universal targets.

Land: textures
- Several ground families use many material slots at several scales: a base
  ground, a second ground in broad patches, rock on steep slopes, a path or road
  texture along routes, and accents (grass, mud, snow, ash) in smaller patches.
- Texture follows terrain: rock on slopes, dirt along paths, grass or sand on
  flats, wet textures by water. Broad, low-contrast mottling of two or three
  similar grounds is normal everywhere; high-contrast noise blotches unrelated
  to the landforms read as generated, unless the planet's ground is like that
  (Geonosis, Hypori).
- Roads are painted textures with dressing along them, winding with the
  terrain; ruler-straight only in cities.

Land: objects
- Dressing is clustered, never spread evenly: trees in clumps and belts along
  ridges and borders, rocks at cliff feet, debris and props around structures
  and along roads.
- Density is highest at the frame and around landmarks, lowest in the open
  fighting ground; bases and captures sit in readable clearings.
- Captures sit on or near the landmark features and contested routes, with a
  few closer to each base.

Land: what the best mod maps add
- Drawn from community skirmish maps rendered with the game shaders.
- The playable ground sits lower than a rugged rim of mountains, cliffs or
  canyon walls, so the map is a bowl or valley with its frame raised around it.
- No ground is left smooth: low micro-relief (small hills, ripples, erosion
  gullies) covers the flats, and cliff bands use rock textures and rock props
  rather than bare steep terrain.
- Lanes are worn dirt paths with soft, uneven edges that loop and branch around
  the landforms; rivers and trenches meander and get darker bank textures.
- Bridge approaches are as wide as the deck and blend into the banks.
- Objects come in dense stands (forests on slopes, ruins around a landmark,
  props at a base) separated by open ground with only a few small rocks.

Land: sizes and teams
- Size grows with player count: 2 players about 3,720 world units square,
  4 players about 3,720 to 5,580, 6 players about 4,340 to 6,200, 8 players
  6,200 to 7,440.
- Every land skirmish map has two team bases (Team_00 and Team_01) with spawn
  markers for each player, whatever the player count.
"""

SPACE_NOTES = """
Space
- One large planet near the middle of the view is the centrepiece, sometimes
  with a moon or a second planet.
- Asteroids are small clumps scattered loosely around the map, mostly toward
  the edges, not long straight belts. Where a belt appears it is broken and
  curved, and still made of clumps.
- Coloured nebula haze fills the background; ion-storm style nebulae sit at the
  edges and corners. A few maps carry a set piece instead (the Kuat shipyard
  ring, The Maw's cluster, Geonosis's rings); Bespin replaces space with gas
  cloud.
- Layouts are open; fairness comes from the start positions, mining and capture
  positions and clear arrival lanes. Space maps are about 10,000 to 20,000
  world units square, most often 12,000.
"""

COMMON_FAULTS = """
Common faults to avoid
- Exact mirror symmetry of terrain, textures or props on a natural planet.
- Rectangular raised blocks used as walls or plateaus outside built settings.
- One texture over most of the map, or noise patterns unrelated to terrain.
- Props evenly spaced, in rows or grids, or one type repeated in a line.
- Flat empty ground between lanes; straight roads on natural planets.
- Ring or oval roads, ruler-straight rivers, and canyons built from separate
  straight pieces with square ends; a centred square compound or a grid of
  mirror-image blocks.
- A map that ends at a bare edge instead of a natural frame.
- Space: a straight asteroid line, one giant asteroid as the centrepiece, or
  no planet.
"""


def notes_for(kind: str) -> str:
    """The notes for one map kind ("land" or "space"), or for both with "all"."""
    if kind not in ("land", "space", "all"):
        raise ValueError("kind must be land, space or all")
    sections: list[str] = [INTRODUCTION]
    if kind in ("land", "all"):
        sections.append(LAND_NOTES)
    if kind in ("space", "all"):
        sections.append(SPACE_NOTES)
    sections.append(COMMON_FAULTS)
    return "".join(sections)
