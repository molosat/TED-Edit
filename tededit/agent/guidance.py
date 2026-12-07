"""Map-making instructions exposed as MCP prompts; no generation logic lives here.
The land prompt is the layered method (measure, generate, gate per layer, in build order); design notes are served only
by the map_design_notes prompt for land. Every number in the prose is interpolated from the module that enforces it.
"""

from mcp import types
from tededit import gameplay
from tededit.agent.authoring import district

from . import design_notes
from .census import DRY_MAP_MAX_WATER_BED_SHARE, FAR_OUTSIDE_IQR_RATIO
from .layer_profiles import RELIEF_CLASS_TOOL_HINTS
from .reference import GRID_SPACING_WORLD_UNITS
from .tools_relief import MAX_RELIEF_RERUNS
from .tools_review import LAYER_NAMES, MAX_REVIEW_SCORE, MIN_REVIEW_SCORE, MIN_SAVE_SCORE
from .tools_water import BED_SHARE_GATE_FACTOR_RATIO, POND_COUNT_GATE_RATIO

NOTES_PROMPT_NAME = "map_design_notes"
# Hard cap on the land workflow's length: a review sized the layered method at about 1,200 words, replacing about
# 4,400 words of planet recipes that agents skimmed.
LAND_WORD_BUDGET = 1600
# past a couple of reruns a generator only churns. shape_reference_relief enforces this cap; the prompt
# applies the same cap to every layer gate.
MAX_LAYER_GATE_RERUNS = MAX_RELIEF_RERUNS
# The format kernel's new maps have this many grid cells along each patch (8 patches make 4,960 world units).
# The kernel owns the number, so test_agent_guidance checks it against a real new map.
KERNEL_CELLS_PER_PATCH = 31
WORLD_UNITS_PER_PATCH = KERNEL_CELLS_PER_PATCH * GRID_SPACING_WORLD_UNITS
QUALITY_AND_SAFETY = """
An ugly map is a failure even if it is valid.
Avoid procedural-looking maps: flat empty ground, one texture tiled everywhere,
props in grids or evenly spaced, hard texture seams, and terrain that rises like
noise rather than Petroglyph's landforms.
Preserve the user's work: save with backups and keep each edit undoable.
Use only validated map-editing tools, never arbitrary code inside TED-Edit.
Read game and mod assets; write only user-named maps, sidecars and backups or
TED-Edit's own map folders. Do not modify the game install, registry, arbitrary
files or network. Registration is a separate user setup action.
Keep Modern and Legacy behavior and timing unchanged for users without an agent;
do not add chrome beyond the small connection indicator.
Read game_folders before beginning. Re-read state after concurrent user edits.
After a failed tool call, read its error, inspect the relevant state, correct the
arguments and retry. A refused tool call changes nothing: change the one argument it names, and
after two refusals use the fallback the workflow gives. Keep iterating instead of stopping.
Every warning names what to do; do it, or state in one sentence why not, before the next
tool call. Repeating a call that warned the same way is a failure.
"""
SKIRMISH_REQUIREMENTS = """
Quality bar G4: the generated map must look at least as good as Petroglyph's shipped maps.
Build a requested map from new_land_map or new_space_map. Open shipped and mod
maps only to study them; never save one as the result unless the user asked to
modify or derive from that map (save_map_as then needs derived_from_reference).
Ask whether to work live or in the background if the user has not specified.
Live needs the editor and Agent bridge on. Use standard FoC skirmish conventions.
check_map must show no errors. Warnings also produced by shipped reference maps
of the same type are acceptable; FoC land normally has two consecutive team base
markers even with map.num_players set to 4, 6 or 8 (E3 warning).
Do not hand-draw base-to-base roads with carve_path when plan_layout and apply_layout can plan them;
use carve_path for rivers and short connectors, generate_canyon for canyons.
write_plane is for repairs of a few vertices; never rewrite terrain regions with it.
"""
# Space maps are not layered: these two sections serve SPACE_WORKFLOW only. Saves are refused until record_review
# holds a review newer than the last edit with every score at least MIN_SAVE_SCORE.
SPACE_REVIEW_RUBRIC = f"""
   Score every compared view with record_review: what the reference shows, what yours shows,
   the worst defect from its named list, and a score from 1 to 5. A view below {MIN_SAVE_SCORE} is not
   at G4: name the defect a stranger would point at first (square plates, straight lines, props past
   the edge, foreign pavement and bare steep slopes come before busy relief), fix it with
   the tool its hint names, re-render that view and record it again. Before repeating the same defect at
   the same score, re-read the overview numbers and the image for a defect you have not named;
   record_review refuses to repeat the previous worst defect unless an edit since then used a tool that
   fixes it, and refuses 4 or 5 on a base row whose plate is pavement on a natural planet or square. A refused tool call is not a
   fix. Stop and report instead of saving only after two recorded reviews in a row name the same
   defect at the same score with map edits between them. Quote the recorded rubric in your final report.
   """
SPACE_CENSUS_GATE = f"""
   Run compare_to_census and fix every far departure (more than
   {FAR_OUTSIDE_IQR_RATIO} interquartile range beyond the nearest quartile), or explain
   why the requested design needs it, before claiming G4. Pass frame_type (mountain, plateau or
   none) from the first comparison, chosen with the design; never change it to silence a departure.
   Repair every slope-layer straight_band finding and every far reference-planet departure.
   Rim departures are never design exceptions. A rim departure with rim_relief_ratio above the cohort
   means the play area is too flat: add interior hills, then call frame_map again. Near departures are normal
   variation (shipped maps have several) and need no chasing. No comparison maps, or a metric
   listed under unverified_metrics, means that evidence is missing, never a pass. Check trees,
   rocks and other props separately: clustered prop piles do not make evenly spread trees clustered. A layout_similarity departure means the map
   reproduces the named shipped map; redesign the layout until it clears.
   """
RELIEF_GENERATOR_CHOICES = "; ".join(f"{relief_class}: {hint}" for relief_class, hint in RELIEF_CLASS_TOOL_HINTS.items())
LAND_CONTRACT = """
Contract. Build a new map from measurements only: shipped maps are measured, never copied. Start with
map_census for land maps of the requested type and size, then list_reference_maps and reference_profile
for the planet, and render shipped maps of that type. Choose the reference once, in this order:
the planet's own shipped skirmish map; else the planet
family's pool (pass family to every layer tool); else the cohort of all shipped land skirmish maps.
Report unavailable reference data as a limitation; never claim reference quality without it. G4 means every
layer gate passed, or is reported not_at_g4 with its metric and value. Pass mode (live or background) to
new_land_map, then its session id to every later tool.
"""
LAND_LAYERS = f"""
Layers, in build order: measure, generate with the named tool, gate.
1. Frame. Measure the reference's size_world_units and terrain.frame_type. Create the map with new_land_map:
   width_patches and height_patches are the size in world units divided by {WORLD_UNITS_PER_PATCH:g}. Call
   set_playable_bounds at the reference's playable_inset_world per side. After list_terrain_textures and
   environment_fields, one set_map_fields call sets map.name, map.num_players, map.planet_name (target null) and the reference's texture
   set as terrain.layer_color {{slot: index}}: every texture layers.paint slot_shares and layers.water shore_slots
   name, largest share first, before any generator paints. copy_environment from the reference so compare_views
   share its light. Place Team_00 and Team_01 (place_marker kind team) near opposite edges;
   captures follow routes (capture_point_count default). Gate: none.
2. Relief. Measure terrain.relief_class. Generate with the class's tool
   ({RELIEF_GENERATOR_CHOICES}); on a massif or base_backing warning, undo_edit, reseed once; then
   fit_base_approaches. Never switch the relief class; report trouble as a tool defect.
   place_rock_shelves (polygon: the playable bounds; texture_slot: the darkest rock slot) only when shelves fall
   short. Cut canyons with generate_canyon (its landform_class;
   outlet at an edge). Never smooth across massifs nor stack shape_landform, sculpt or scale_heights over generated
   relief. Gate: playable_mean_slope_degrees, playable_steep_share, relief_blob_kurtosis and the tier_ level shares
   within their reference limits.
2b. Rim. frame_map with the frame_type, skipped for none; it sizes the rim from the interior and caps it at the
   reference's, so it follows relief. Fill each uncovered_stretches entry per suggested_fill. Gate: frame_map accepts
   only rims inside the shipped cohort; then compare_to_census rim_ metrics (dunes: frame_type mountain).
3. Water. Measure layers.water. Generate channels with carve_path recipe River, one bending polyline at its default depth (crossing_points
   on open banks where lanes will cross), place_bridge each crossing, type omitted, then sink_ponds; never hand-set the water table.
   On tiers River drapes; end it at an edge or water, unbridged.
   Gate: water_bed_share less River channels within a factor of {BED_SHARE_GATE_FACTOR_RATIO:g}, pond density at least
   {POND_COUNT_GATE_RATIO:g} of the reference's; a dry reference allows at most {DRY_MAP_MAX_WATER_BED_SHARE:g}.
   After water, recheck relief gates; rerun frame_map. sink_ponds again tops ponds up after edits.
4. Routes. Every route has a reason: a base, capture or place. Measure layers.routes with its purpose_ metrics.
   Cross rivers and canyons with place_bridge before plan_markers, never a bridge object; place plan_layout's
   suggested_crossings. On the finished terrain (again after channel, bridge or base edits), plan_markers picks
   captures and reinforcement points both bases reach by equal road; place each with place_marker, never
   hand-place extras. Place build pads before plan_layout; pad trails reach them. plan_layout (seed;
   trail_mesh defaults to learned has_loops) lists destinations and
   routes with ends_at; apply_layout at once with the same arguments plus texture_slot (the reference's trail
   slot, when it paints trails) and, when the profile has loops,
   core_slot. On a spread refusal reseed plan_markers; raise suggested_landforms before the final plan. Regrade
   over-limit trails (regrade_route); fix exit warnings where they point, then replan. Then fit_base_approaches again.
   Gate: has_capture_lane, is_balanced, is_mirror_free and every purpose_gate invariant; report learned and relief
   entries; route_gate only describes.
5. Paint. Measure layers.paint: slot shares and luminance, which slots carry edge contrast, patch size.
   Generate with paint_from_reference after relief, water, routes; it owns all paint, border included, except
   roads, plates, pavement, shores. Gate: its pass flags (texture_edge_contrast). A missing edge carrier names the layer and tool that
   paint it: fix it there. Later paint_texture only repairs spots; report wrong balance as a profile defect.
6. Dressing. Measure reference_profile count_per_hectare per category, prop_types and clustering_ratio.
   After build_base_site, close_forest_ground (seed): woods beyond the road shoulder take infantry only and back bases.
   Where the reference has woods, generate_woodland (seed) then fills the land between trails. Then scatter_objects
   preset reference_dressing (polygon, min_spacing, seed) places the reference's prop types at their densities;
   other presets, only where it warns, need density_per_hectare. Rim scenery uses allow_outside_playable. Gate: forest_gate; compare_to_census object_ and density metrics;
   find_regular_shapes object_row and edge_overhang.
7. Set pieces. Measure urban_modules and list_landmark_kinds. Generate: place_landmark on a plan_layout
   landmark site, off the base-to-base axis; a district per Built settings. Gate: build_district's
   district_measurements and compare_to_census urban_ metrics.
8. Gameplay. Measure reference_profile.gameplay_layout. FoC land uses Team_00 and Team_01 bases for any player
   count: players share their team base. build_base_site stands each Team reinforcement point; place_marker kind
   spawn, the reference's count, round it; neutral points use place_marker kind
   neutral_reinforcement. Generate each base with build_base_site before forest (structures true, no pad_slot);
   it pads far structures. Never move bases or spawns after relief. Add zones and AI hint zones
   (generate_ai_zones). Gate: clear every gameplay shortfall compare_to_census lists before saving;
   gameplay_completeness.is_complete must be true (native spawn houses are optional). check_map with full true shows
   no errors; choke_report gives each lane a choke near a capture or pad, lined with cover (place its
   cover_repairs); balance_report and playability_report gates pass.
9. Look. Generate with set_skydome and bake_lighting. Gate: the look line under the compare_views overview
   names the same environment as the reference.
"""
LAND_HARD_RULES = f"""
Hard rules, on every layer:
- No copying: no tool output may reproduce shipped heights, paint or layouts. A max_reference_correlation
  warning (above novelty_warning_correlation) means rerun that generator with another seed.
- No mirrors: halves differ in terrain, paint and props; plan_layout's is_mirror_free holds and
  find_regular_shapes reports no mirrored_layout. Leave check_map's mirror argument unset.
- No straight bands outside districts: a straight_band, convex_blob, straight edge or arc outside a
  build_district area is never intentional. Run find_regular_shapes after relief, water and paint; fix every finding.
- Protected roads and plates keep their paint; include_protected repaints one only on purpose.
- Every feature has a reason (a road reaches a place, cover lines a choke); numbers check it, never set it.
- Bases never bare: every base is a build_base_site plate.
- Rim never a tray: a raised frame around a flat interior is the tray rim defect; add interior relief, never rim.
"""
LAND_REFERENCE_STUDY = """
Reference study. The layer tools read the reference's profiles themselves: pass the same reference_map or
family to each. After a census cache bump, the first call measures every shipped land map for a few minutes;
wait, never retry. With no planet map, tools and compare_to_census fall back to the
family pool and label it "family <name> (n maps)": its interquartile range is a gate to check, never a
target. Call that layer a family gate in your report. map_design_notes holds observations on shipped maps, on
demand.
"""
LAND_REVIEW_AND_STOP = f"""
Review and stop rules. Review layer by layer in build order. Fix a far departure (more than
{FAR_OUTSIDE_IQR_RATIO} interquartile range beyond the nearest quartile) on the layer that owns it; near
departures are normal variation and need no chasing. Stop fixing a layer once its gate passes, and never return
to an earlier layer for a later layer's metric. A rerun calls the same generator again with another seed, at most
{MAX_LAYER_GATE_RERUNS} times for its gate (tools refuse past their own caps); then report that layer not_at_g4
with its metric and value and continue. Run compare_to_census after each layer; render compare_views after paint
and after gameplay with views [{{view: game}}] and no target, so both sides show each base, the densest
cluster, the landmark, the district and the whole playable area at the same scale. Score every view with one
record_review row: view_label, reference_shows, mine_shows, worst_defect (one of the defects the tool lists),
score from {MIN_REVIEW_SCORE} to {MAX_REVIEW_SCORE} and layer (one of {', '.join(LAYER_NAMES)}). A score below
{MIN_SAVE_SCORE} needs evidence: gate_metric and gate_value from a failing compare_to_census, check_map or
playability_report gate on that layer, or second_view naming another row showing the same defect. Without
evidence the row is unverified and does not block saving. A verified defect seen again after a fixing edit
marks its layer not_at_g4: report it and continue, never stop. Save with save_map_as (session and path) or
save_map (session); backups are kept. A save is refused until the last record_review follows the last edit;
pass unreviewed_reason only when the user asks to save unreviewed. The save returns the per-layer scorecard.
Quote it and the recorded rubric in your final report. Offer to test in game; ask the user first before
calling test_in_game on the saved, clean map.
"""
LAND_BUILT_SETTINGS = f"""
Built settings. A city or industrial area is a set piece (Set pieces layer) on the finished ground. Read
reference_profile urban_modules, then call build_district once over an outline sized to its
district_area_share_ratio and placed as its edge_contact says, its shorter side at least
{district.MIN_DISTRICT_SHORT_LONG_SIDE_RATIO:g} of its longer side. On tiers put it wholly on one terrace from
shape_reference_tiers' terraces. Pass the reference city's own building, wall and tunnel types from prop_types;
a wall-and-tunnel reference (urban_modules rampart_layout) takes composition walled. build_district paves,
streets and builds itself: never repaint the polygon or scatter buildings over it, and resolve every warning
it gives. On a built planet put each base on a yard block or just outside the district, on pavement.
"""
LAND_SPACE_POINTER = """
Space maps follow the make_space_map prompt instead.
"""
LAND_WORKFLOW = (LAND_CONTRACT + LAND_LAYERS + LAND_HARD_RULES + LAND_REFERENCE_STUDY + LAND_REVIEW_AND_STOP
                 + LAND_BUILT_SETTINGS + LAND_SPACE_POINTER)
SPACE_WORKFLOW = f"""
1. First call map_census for space maps of the requested type and size,
   using its field, density, symmetry and backdrop descriptors to choose references.
   Call list_reference_maps and reference_profile for shipped space maps,
   then render one or two shipped maps. Report unavailable reference data as a
   limitation; do not claim reference quality without it.
2. Plan size, symmetry, bases, lanes, choke points and zones; render the plan as
   an overlay and check it.
3. Use environment_fields and set_map_fields to set map.name, map.num_players and
   map.planet_name (target null). Texture slots are land-only: for land, begin
   with list_terrain_textures and assign reference slots using set_map_fields;
   space uses the reference field and backdrop sets.
   Block out asteroid, debris and nebula fields with density fills and palettes.
4. Refine field density, clustering and Z spread to match the reference. Build asteroid belts with
   space_belt (one curve or arc with gaps), not hand-placed clumps.
5. Place space props, structures and clusters, then scatter; preserve travel lanes.
6. Follow reference_profile.gameplay_layout for team bases and spawn counts;
   players share their team base, so do not assume one base per player.
   Place gameplay markers, start positions, zones, AI hint zones and bounds
   where supported by the space-map conventions.
   Match shipped space build-pad kinds and mining pads from the measured gameplay layout.
   Run compare_to_census and clear every gameplay shortfall before saving; gameplay_completeness.is_complete must be true.
7. Set the backdrop and planets, environment and skydome; land terrain, texture
   painting, roads, rivers, erosion and lighting bake are replaced by space steps.
8. Run check_map (no errors) and balance_report (space arrival costs must stay within the shipped spread);
   render game-camera views and compare
   with reference renders using compare_views.{SPACE_REVIEW_RUBRIC}{SPACE_CENSUS_GATE}Fix and repeat until G4 is met.
   Missing game-shader rendering or incomplete assets cannot establish quality.
9. Save with save_map_as or save_map (backups preserved). Offer to test in game;
   ask the user first before calling test_in_game on the saved, clean map.
"""
GC_WORKFLOW = """
Write a brief with map_type gc_land from the user's description. Include their planet or
environment family and any requested features, size, gameplay counts, style map, seeds or name.
The gameplay keys are reinforcement_points, building_slots (in-base special slots), garrisons,
bunkers, build_pads and defender_positions.
Ask only for fields that have no default, such as the planet or family when neither was given.
Call preview_brief. Show the summary and every default it resolved, including the reference pool,
planet tag, style map, dimensions, feature locations, gameplay counts, map name and seeds.

On approval, call build_map with the brief.
read_build waits up to a minute for the next layer; call it again until the status is not running.
Use the returned session to review the working map.
Skip the skirmish-only tools build_base_site and generate_woodland on GC maps.

The GC quality bar is the build scorecard, check_map errors and campaign findings, and how the
generated map looks beside its shipped style map. Report layers short of the bar with their failing
measures and report any check_map errors and campaign findings. Compare game-camera views against
the style map with compare_views, then record the visual findings with record_review. To fix a
problem, edit the brief and build again, for example by changing the style map, a feature or one
layer's seed. The skeleton follows the brief seed.
Review the new build before saving under the user's chosen name with save_map_as.
"""

PROMPT_WORKFLOWS: dict[str, tuple[str, str]] = {
    "make_land_map": ("Build a complete land skirmish map to G4.", SKIRMISH_REQUIREMENTS + LAND_WORKFLOW),
    "make_space_map": ("Build a complete space skirmish map to G4.",
                       SKIRMISH_REQUIREMENTS + SPACE_WORKFLOW + design_notes.notes_for("space")),
    "make_map": ("Build a Galactic Conquest land map from a description.", GC_WORKFLOW),
}
PROMPT_NAMES: tuple[str, ...] = tuple(PROMPT_WORKFLOWS)


def list_prompts() -> types.ListPromptsResult:
    notes_prompt: types.Prompt = types.Prompt(
        name=NOTES_PROMPT_NAME, description="How Petroglyph's shipped skirmish maps are built, for reference.",
        arguments=[types.PromptArgument(name="kind", required=False,
                                        description="land, space or all (default all)")])
    return types.ListPromptsResult(prompts=[
        *(types.Prompt(name=name, description=description,
                       arguments=[types.PromptArgument(name="description", required=True,
                                                       description="The user's map description")])
          for name, (description, _) in PROMPT_WORKFLOWS.items()),
        notes_prompt,
    ])


def get_prompt(name: str, arguments: dict[str, str]) -> types.GetPromptResult:
    if name == NOTES_PROMPT_NAME:
        if set(arguments) - {"kind"}:
            raise ValueError("map_design_notes takes only kind")
        return _user_message(design_notes.notes_for(arguments.get("kind", "all")))
    if name not in PROMPT_WORKFLOWS:
        raise ValueError(f"Unknown prompt {name!r}")
    if set(arguments) != {"description"} or not arguments["description"].strip():
        raise ValueError("Supply the user's non-empty description")
    workflow: str = PROMPT_WORKFLOWS[name][1]
    return _user_message(QUALITY_AND_SAFETY + workflow + "\nUser description:\n" + arguments["description"])


def _user_message(text: str) -> types.GetPromptResult:
    return types.GetPromptResult(messages=[types.PromptMessage(
        role="user", content=types.TextContent(type="text", text=text))])
