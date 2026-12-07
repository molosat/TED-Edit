# TED-Edit agent guide

For people driving TED-Edit through MCP. See the [user guide](USER-GUIDE.md) for editing by hand and
finding controls in Modern or Legacy.

## Connect a client and choose a session

Set the game and mod folders in TED-Edit. The standalone build includes `tededit-mcp.exe` beside
`TED-Edit.exe`. Install MCP from source with `py -3.12 -m pip install -e .[agent]`, then run
`tededit-mcp` from that Python environment's Scripts folder.

Choose **Tools > Set up agent...**, or **Tools > TED-Edit > Set up agent...** in Legacy. Select Claude
Desktop or Claude Code, review the config path and `mcpServers.tededit` entry, then confirm and
restart the client. Keep the client closed while applying configuration from the command line to avoid
concurrent writes.

```powershell
tededit-mcp --register claude_desktop --dry-run
tededit-mcp --register claude_code --dry-run
```

Omit `--dry-run` to apply. Desktop uses `%APPDATA%/Claude/claude_desktop_config.json` and Code uses
`~/.claude.json` in user scope. `--config-root` redirects them to
`AppData/Roaming/Claude/claude_desktop_config.json` and `.claude.json` under an isolated root. If
Desktop's **Settings > Developer > Edit Config** opens a different location, use that file for manual
setup. For another MCP client, add a local stdio server named `tededit` with `command` set to the full
executable path and `args` set to `[]`. The client starts the server.

- **Background mode** opens and edits files separately from the editor. Use `game_folders` to check
  what configuration the session sees.
- **Live mode** edits the current map or opens or creates one in the editor. Turn on **Tools > Agent
  bridge** (**Tools > TED-Edit > Agent bridge** in Legacy). **Agent connected** and the current tool
  appear in the status area. **Stop agent** cancels the current call, disconnects and turns off the
  bridge.

Two sessions cannot write the same map at once. Live edits are undoable. If an editor change conflicts
with a long-running call, the bridge recomputes once and reports a conflict if the map changes again.
A cancelled call leaves the map as it was before that call.

## Plan, build and check a map

Use `make_land_map` or `make_space_map` with `description`. For design notes alone, use
`map_design_notes` with optional `kind` of `land`, `space` or `all`.

1. Query `map_census` for the requested kind and size, then call `list_reference_maps` and
   `reference_profile`. Render the shipped references. Report missing reference data when it prevents
   comparison.
2. Make a new map with `new_land_map` or `new_space_map`. Plan the layout, review the overlay, and set
   the map name, planet, player count and playable bounds. Assign texture slots and copy a suitable
   environment before evaluating the look.
3. Build landforms and crossings or space fields. Place gameplay markers, dress the ground and check
   routes against the references. For natural land, shape and erode the blockout so its outlines
   follow the landscape.
4. Run `check_map`, `balance_report` and `compare_to_census`. Compare renders, repair what you can,
   record the review and save. If a call fails, inspect its error and the map before retrying with
   corrected arguments.

### Find references and assets

Use `map_census` with `source` of `stock` (default), `mod` or `both`. Filters include `kind`, `role`,
`planet`, `min_players`, `max_players`, `min_size_world_units`, `max_size_world_units`, `min_symmetry`
and `descriptor`. Size uses the longer placement side. Use `target_size_world_units` to rank nearby
sizes first. `limit` restricts the returned rows (default 30), and summaries cover all matches.
Specify `source` in detailed queries when a mod may override a stock map.

The reference and asset tools can run without `session` against configured game data. Pass a session
to use its map and game or mod context. Use `list_reference_maps` and `reference_profile` for
comparable maps and their layouts, `list_terrain_textures` for materials, `object_catalogue` for
types, `list_bridges` for crossings, and `list_backdrop_types` and `list_palettes` for space art.

`open_map` can read a game-relative path such as `DATA/ART/MAPS/_MP_LAND_CORELLIA.TED` in background
mode, including packed maps and configured mod overrides. An open game asset is editable in memory.
Saving it to a user path requires `save_map_as` with `derived_from_reference: true`. Use that flag
when the user wants a variant of the reference.

### Set material slots and environment

Use `environment_fields` to inspect field names, targets and current values. Use `set_map_fields` to
change related fields in one edit. Set `map.num_players` and `map.planet_name` with a null target. To
assign a colour texture to slot 0, pass an entry in `fields` like this.

```json
{"name":"terrain.layer_color","target":{"slot":0},"value":"texture_name"}
```

Use `list_terrain_textures` with optional `filter` before assigning names. Use
`new_land_map.environment_preset` or `set_environment.preset` for a listed preset path, filename stem
or an existing `.tee` path.

`copy_environment` takes `reference_map` as a game-relative or local `.ted` path. Source and
destination must be the same kind. On land it copies the entire set and selects the reference's
current environment. On space it copies fields and requires equal record counts. Copy before comparing
so lighting and fog match. `check_map` can call out a single land environment or disabled land fog.
Check the reference before changing either.

## Shape land and preserve prior work

### Build hills, ridges, dunes and canyons

Use `plateau` for blockout and `shape_landform` for relief. `shape_landform` takes a world polygon or
an open `points` polyline with `width`, a `kind` of `hills`, `ridges`, `dunes`, `mesa`, `basin` or
`canyon`, plus `amplitude` and `feature_scale` in world units, `edge_roughness` from 0 to 1, and
`seed`. Optional `height` supplies an absolute mesa or basin target bounded by amplitude.

- Spread hills and ridges across the area. Stacking the same interior outline can leave a visible rim.
  If the overlap warning appears, undo and vary the shape. Hills, dunes and ridges can reduce the
  requested amplitude to stay within the playable steepness budget. Inspect the applied amplitude
  before continuing.
- For dunes, `feature_scale` has a 400-world-unit minimum. Optional `direction` is wind travel in
  degrees from +X towards +Y. For ridges it is the ridge axis.
- Canyon needs a polyline. The curve preserves endpoints and rounds tight bends. A steepness limit can
  reduce the applied depth. Read `requested_depth_world_units` and `applied_depth_world_units` and
  widen the canyon if it needs to be deeper. Canyon `dress_walls` defaults to true and uses available
  rock props from the planet family. Use `false` for terrain only. Check the warning when no dressing
  could be placed.

Agent `plateau` and polygon `paint_texture` default to `edge_roughness: 0.3`. Use `0` for an exact
edge on a built platform. Long straight path or canyon calls warn, and retrying the same straight
line, including in reverse, can be refused even after undo. Bend the line before retrying. Break up
long narrow raised polygons with offset hills or substantial changes in direction.

### Frame the playable area

Call `frame_map` after setting playable bounds and shaping the interior. Use `frame_type: mountain`
for lobed hills and spurs, `dunes` for a dune frame, `plateau` for a raised shelf, or `none` to skip
the frame. A mountain frame may require more interior relief. For a dune frame, pass its returned
`comparison_frame_type` to `compare_to_census`.

`mass_count`, `gap_count`, `spur_count` and `rim_area_target` control the shape and coverage. Optional
`texture_slot` paints steep faces. Use `open_gaps` for intentional road or river exits. Each gap takes
either a world `point` projected to the nearest map edge or `perimeter_world_units` measured
counterclockwise from (0, 0), south edge first. `width_world_units` defaults to 200.

Check `uncovered_stretches` and use the suggested water or scenery where needed. If the frame refuses,
follow its returned `fix` before repeating. Rebuilding replaces the old frame and drops subsequent
edits in its border band. Finish the frame before manually dressing its edges.

### Adjust relief and repair height data

- `offset_heights(delta, polygon?, falloff?)` adds a signed world height. `scale_heights(factor,
  pivot_height, polygon?, falloff?)` scales relief around a world-height pivot. Use a non-negative
  factor. Zero flattens to the pivot.
- `smooth_relief(feature_scale?, blend?, polygon?, falloff?)` softens small bumps and rills while
  keeping broad hills. `feature_scale` is 100–1,000 world units (default 300), and `blend` is 0–1
  (default 0.8). Polygon edits with any of these three tools need at least 120 world units of
  `falloff`. Omit the polygon for a whole-map edit.
- `smooth_relief` preserves recorded base plates, district pavement and stored path corridors. After
  smoothing, use `repaint_ground_slot` if the result flags stranded rock paint. On already busy
  ground, smooth first. `erode` can introduce more rills.
- `write_plane` height windows larger than 2% of the grid require `repair: true` and a non-empty
  `reason`. That limit uses the requested window size. Use a terrain tool for ordinary regional
  shaping.
- `ramp(start, end, width, side_falloff?)` defaults to a side falloff of half the width. A ramp longer
  than 18% of the shorter side warns once per session and later long ramps are refused. Use a bending
  `carve_path` Ford for longer crossings.

Stored River, Cliff and Path carve corridors also hold their relief against later hills, dunes,
ridges, raise/lower/noise and whole-map height scaling. Keep the sidecar with the map so recorded
paths and protected areas survive reopening.

### Paint ground and slope materials

Use `paint_texture` polygons for ground patches. `opacity` sets the fraction to cover with seeded
patches. Use `auto_paint` to set textures by height or slope. `band_jitter` ranges from 0 to 1 and
defaults to 1. Use 0 for exact thresholds on built ground. A narrow-band warning is a cue to widen the
height or slope range or paint a patch.

For ground variation, `auto_paint` accepts `mottle` with `slots` (two or three related slots),
`fine_scale`, `coarse_scale` and `strength`. The default scales are 80 and 280 world units and the
default strength is 0.4. `rules` can be omitted when `mottle` is supplied. On natural planets, keep
blends within 40 world units and avoid positive `slope_min` below 18°, which the tool refuses. Use a
polygon patch for rock on gentle ground.

`paint_texture` and `auto_paint` preserve recorded base plates, wheel marks, districts and the
remaining painted bands of stored paths. `include_protected: true` allows deliberate repainting of
these areas. It still respects editor Protect regions and slot locks. When steep faces remain bare,
paint a rock slot on them and inspect the result from the game camera. If `paint_passability` warns
about an impassable area on gentle open ground, check the intended obstacle and the route in the map.

## Lay out roads, crossings and gameplay

### Plan roads and apply the plan

Run `plan_layout` on finished terrain. It reads Team_00 and Team_01 bases and capture markers or takes
`bases` and `captures`. Use `avoid` polygons, `lane_count` (default 2), `choke_count` (default 2) and
`seed`. Review the overlay for routes separated by landforms, balanced capture distances and landmark
sites away from the base axis. Shape any `suggested_landforms` and plan again before applying.

For secondary trails, use `trail_mesh: true`, `trail_share_ratio` (default 0.14) and `trail_width`
(default 80 world units). Use the intended width when planning. The tool adds up to 48 trails subject
to balance. Primary road plans avoid closed loops formed with branches. The trail option allows
secondary loops.

`apply_layout` takes the same layout inputs plus `recipe` (Dirt road, Road or Path carve),
`texture_slot` and optional `width`. It applies the last stored plan. Replan after changes to terrain
height or scale, bounds, layout parameters or relevant markers. Capture travel spread above 10%
warrants review, and the apply limit is 15%. `forget_path` removes a stored record by name and leaves
the carved terrain and texture in place.

### Carve paths and cross them

`carve_path` requires `texture_slot` for Road, Dirt road and River. Optional `width`, `texture_width`
and `carve_depth` are in world units. `meander` and `width_variation` range from 0 to 1. Use 0 for
built settings and `seed` to repeat the same curve. Meander keeps both endpoints. The agent's Ford
recipe uses a bending polyline from bank to bank, uses their heights to grade the route, and takes no
`carve_depth`.

River creates a ribbon in the same edit. Arid and volcanic planets get a dry bed without a track or
water passability. To change a ribbon texture, use `edit_track` with `set_track_texture` or its
`texture` alias.

Call `list_bridges` before carving to find a suitable type and usable span. `place_bridge(start, end,
type)` grades the approaches and places the bridge as one edit. Both the selected model and the map
family's maximum measured span can constrain the crossing. Size the banks to the listed usable span,
which already deducts a total 40 world units for bearing overlap. Use `approach_length` (default 160),
`shoulder` (default 20) and optional `texture_slot` for the approaches. Keep the road at least as wide
as the deck. Use a ford if the gap cannot fit a suitable bridge.

### Place starts and objectives

Follow `reference_profile.gameplay_layout` and its `maps[].objects`. FoC land skirmishes can use two
team bases for four or more players. Place the corresponding Neutral `Team_NN_Spawn_Point_Marker`
objects with `place_objects`. In `place_marker`, `kind: "team"` and `kind: "start"` place a base
marker. `kind: "buildpad_position"` places a separate build-pad position.

Before saving a skirmish map, use `compare_to_census` and inspect `gameplay_completeness` and every
`gameplay_*` far departure. The gate uses same-kind stock maps with the same player count and a
longest side within a factor of 1.5. Each required category must reach the minimum used by those
peers. A missing cohort leaves completeness unverified. Faction-owned pads do not satisfy Neutral
requirements. Use the returned deficits and concrete type names to place missing points, then run
`check_map` and `balance_report` for reachability.

Use `choke_report` for shortest routes between team bases for infantry and vehicles. Look at
unreachable lanes, narrow sections, nearby objectives and cover. Confirm routes with the balance
report or a game test. After `place_objects`, inspect `overlaps` and `extra_separation_world` if
structures collide. The warning does not undo placement.

## Dress land and space

### Scatter stands and outcrops

`scatter_objects` takes `types_with_weights` or a `preset`, a `polygon` and `density_per_hectare`
(10,000 square world units per hectare). Set `min_spacing`, terrain filters and `seed`. Polygons over
four hectares cluster by default. `cluster_count: 0` makes an even fill. Positive `cluster_count`,
`cluster_radius_world` or `cluster_falloff` can enable clustering on smaller areas. Higher falloff
concentrates objects nearer each centre.

With configured game data and `map.planet_name` set, try `forest_stand`, `rock_outcrop`,
`desert_scrub` or `forest_floor` for palettes drawn from comparable shipped maps. If the preset lacks
suitable models, supply weighted types. `undergrowth_types_with_weights` adds a denser layer around
cluster centres. Presets and undergrowth require clusters. Agent scatter allows up to 16,384 objects
across all layers. Spacing and terrain constraints can underfill the area, so inspect the actual
count.

The default clip is the playable rectangle. Use `playable_margin_world` for a narrow scenic margin, or
`allow_outside_playable: true` for rim scenery within the map extent. Edge clearance may drop large
models. Check `rim_clipped_count` and inspect the rim.

`place_rock_shelves(polygon, texture_slot, count?, shelves_per_100_hectares?, seed?, dress?)` places
short steep features and optionally dresses them. Without `count` it tops up to a reference density.
Explicit amounts can be refused if they exceed the stock limit. Use the returned reference and reduce
the amount.

### Build a district, base or landmark

`build_district` takes an `area` polygon and optional `building_types` such as
`[{"type":"TYPE_NAME","weight":1}]`. `composition: "frontage"` lines streets with facades and fills
gaps with walls. `"walled"` makes fenced blocks with facades along the spine. `street_width` defaults
to 70 and `block_size_range` to [300, 700], in world units. `edge_raggedness`, `density` and `seed`
vary the footprint and fill. `wall_types` and `clutter_types` override defaults. Pass `[]` to disable
either.

Give optional `streets` to use a supplied street layout. `pavement_slot` paints blocks and streets.
`street_slot` adds street material to axis-aligned segments, and `spine_road_slot` can paint the road
continuation. `foundation_height` levels blocks when provided. Automatic foundations refuse more than
30 world units of exposed edge relief. `spine` and `landmark_block` default to true. Use
`landmark_types` to select the plaza prop or `[]` for a bare plaza.

Check `skipped_types` for unreadable or oversized models. The height cap for buildings is 210 world
units. Interior buildings are further limited by the facade height when it can be measured. Check
`frontage_gap_ratio` for streets that need smaller facades, different blocks or more walls. A rebuild
over a recorded district replaces its own objects, ground paint and protection record as one undoable
edit.

`build_base_site` targets `team` (default 0) or `base_id`. Place gameplay structures first, with
enough room inside playable bounds for the clearing and falloff. A fitted radius under 300 world units
is refused. Natural planets require ground textures for the pad. Built districts allow pavement.
`preserve_pad_slot: true` retains an eligible requested material. `fringe_slot` and `road_slot`
control worn edges and approaches. Use `dressing_types` and `dressing_count` to override prop choices
and quantity. The cap is 130 props.

Plan lanes before dressing the base. The approach can join a nearby road when the join preserves the
route layout. A rebuild replaces the tool's own props, wheel marks and plate records. A base clearing
inside a district must fit its effective minimum block size. An allowed clearing can remove district
objects on that ground.

`list_landmark_kinds` checks the available choices for a `planet` or `family`. Use `place_landmark` at
`position` for a `ruin_field`, `crashed_ship`, `rock_formation`, `monument` or `fortress`. `scale`
changes its size and optional `texture_slot` paints underneath. Leave clearance around gameplay
markers. A placement that makes a start, pad or capture point newly unreachable is refused.

### Lay out a space belt

`space_belt` takes a `curve` polyline or an `arc` with `centre`, `radius_world`, `start_degrees` and
`end_degrees`. Angles run counterclockwise from +X with a signed sweep up to 360°. `width_world` is
full belt width. Use either a built-in asteroid `palette` or asteroid `types_with_weights`.
`density_per_hectare` defaults to 0.006. Each field object can render many rocks.

`gap_positions` are fractions from 0 to 1 along the curve, and `gap_width_fraction` defaults to 0.06
of the curve length. `z_spread` defaults to [-80, 80] relative to type layer depth. Use `min_spacing`
and `seed` and check the returned target and actual count. A second call adds another belt.

```json
{"curve":[[-4000,-1500],[-1000,500],[2500,2000]],"width_world":1800,"gap_positions":[0.45],"gap_width_fraction":0.12,"palette":"Asteroid fields (built-in)","z_spread":[-120,80],"seed":11}
```

## Inspect, review and save

### Inspect the map and compare renders

Read `find_regular_shapes` to locate long bands, regular textures or contours, closed roads, rows,
strong mirrors, square plates and overhanging props. Use each finding's world coordinates and repair
hint. An empty result covers only the shapes the tool checked.

Run `compare_to_census` on the open map, including unsaved edits. Use `source` and `reference_map`
when you need to select the comparison explicitly. Inspect far departures in gameplay, relief, edges,
dressing and layout. An absent comparison is a reason to broaden filters or report missing evidence.
If a layout matches a shipped map too closely, change the layout before proceeding.

`render_view` with `view: "game"` and no target returns the bases, densest cluster, largest landmark
and whole playable area. Use `target: [x,y]` for a single shot. Game captures hide editor markers
while retaining textured ribbons. `compare_views` uses the same camera and world scale on both map
halves and adds `whole playable area (top)`. It also adds a `district` pair for a recorded district.
Use `reference_map` for the read-only half. Captures default to JPEG. Request `format: "png"` for
exact pixels. Images share a 4 MiB base64 budget and the result can resize them to fit.

### Record the review

After the last edit, call `record_review` with `rows`. Include each reviewed view, including `whole
playable area (top)` and `district` when returned. Every row needs a unique non-empty `view_label`,
evidence in `reference_shows` and `mine_shows`, a `worst_defect`, an integer `score` from 1 to 5 and a
`layer` (`frame`, `relief`, `water`, `routes`, `paint`, `dressing`, `set_pieces`, `gameplay` or
`look`). To verify a score below 4, cite a failing `gate_metric` and its `gate_value` from the same
layer, or give a `second_view` label for another row showing the same defect.

Accepted defects are `tray rim`, `stretched cliff texture`, `bare base plate`, `repeating blotch
pattern`, `confetti scatter`, `ring road`, `mirrored halves`, `straight canyon segment`, `identical
facades`, `black shadow slabs`, `missing landmark`, `straight terrain band`, `busy relief`,
`rock-painted hills`, `square base plate`, `foreign pavement`, `hard terrain step`, `props over the
map edge`, `bare steep slope` and `none`.

An overview with shape findings above the reference's count cannot score 4–5 or claim `none`. A
favourable overview also requires fixing a carved canyon wider than 300 world units and shallower than
60, or a flagged shallow river. Fix square or foreign-paved plates before scoring a base favourably.
Record what the render shows and repair that location. A repeated defect after edits must have had a
corresponding repair attempt. For `busy relief`, use `smooth_relief` or `shape_reference_relief`.

```json
{"rows":[{"view_label":"base 1","reference_shows":"Trees frame the clearing","mine_shows":"The perimeter trees leave the approach open","worst_defect":"none","score":4,"layer":"dressing"}]}
```

### Save or test

`save_map` and `save_map_as` require a non-empty `map.name`, a current review and all required
comparison rows. Edits, undo or redo make a review stale. A verified score below 4 blocks saving the
first time. Repair the defect and review again. If it recurs after a fixing edit, report the layer and
defect and continue with the rest of the map. Unverified low rows are recorded for follow-up. For a
user-requested draft or automated save-path test, pass a non-empty `unreviewed_reason` to skip the
visual review gate. Playability, name, writer and reference-copy requirements still apply. Use the
save tools directly in live or background mode.

Before a normal save, review `check_map` errors and fix them. Compare warnings with the reference. A
normal shared-start FoC layout can issue a player-count warning. Replacing a file keeps the ordinary
`.bak` backup.

The optional `test_in_game` tool copies a saved, clean map into a mod test slot and launches the game.
It requires configured game and mod folders. The client must ask the map maker before the launch. Pass
`session` and optionally `slot` and `windowed`. Defaults are the first shipped slot of the right kind
and windowed launch. Reusing a slot backs up the previous map to the returned `backup_path`. Find the
map in the lobby by its stored name.
