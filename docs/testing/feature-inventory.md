# TED-Edit feature inventory (origin/master c1b8b7db)

Read-only sweep of the command registry, both shells, every QDialog, the controllers, the
CLI, the MCP server and `docs/USER-GUIDE.md`. Paths are relative to the repo root. "Modern" =
rail / context bar / right panel / bottom browser; "Legacy" = classic menus, tool pane, toolbars,
docks (Legacy-only additions live under each menu's trailing **TED-Edit** submenu, see
`tededit/ui/classic/menus.py:299`). Shortcuts come from the `Command(...)` declaration.

Tags: **[L]** land-only, **[S]** space-only, **[.ted] [.tec] [.rec] [.tee] [.tem] [.png]...** file-type
specific. "Proof" is what a scripted journey should assert.

Command-id count: 264 registered ids (198 static declarations + generated families: `tool.*` x4, `rail.0-9`,
`view.toggle_*` x5, `decals.*` x7, `tracks.*` x14, `zones.*` x16, `{height,texture,passability}.mask_polygon_{draw,clear}`,
`cinematic.{new,open,save,save_as}`). Generators: `controllers/session_controller.py:336,343`,
`controllers/view.py:167`, `controllers/features.py:107`, `controllers/terrain.py:291`, `controllers/sequences.py:331`.

---

## 1. Application, files and session

| Feature | Modern / Legacy / key | Source | Proof |
|---|---|---|---|
| `files.new_land` New land map (1-12 patches per axis, 5x5 default) [L][.ted] | File > New Land... / File > New Land / Ctrl+L, Ctrl+N | `controllers/session_controller.py:255`, `ui/new_map_dialog.py:9` | doc kind=land, width=31*p+1; title "untitled" |
| New space map (world-unit extent, kernel-validated) [S] | File > New Space... / File > New Space / (Legacy label shows Ctrl+P) | `session_controller.py:257` | doc kind=space; refusal text for bad extents |
| Open map (.ted) | File > Open... / same / Ctrl+O | `session_controller.py:259` | doc path set, title, objects loaded |
| Open by drag-drop onto the window / by CLI arg `TED-Edit.exe map.ted` | drop / launch arg | `ui/main_window.py:5237`, `tededit/__main__.py` | doc opened |
| `files.recent_files` Recent files | File > Recent files / File (4 inline + More recent files) | `ui/main_window.py:5212`, `ui/classic/menus.py:30` | menu lists path; choosing opens it |
| `files.save` Save (writes .bak on replace; sidecar-only save when only sidecar changed) | File > Save / same / Ctrl+S | `session_controller.py:260`, `sidecar.py:425` | file bytes changed, `.bak` exists, dirty cleared |
| `files.save_as` Save As | File > Save As... / same / Ctrl+Shift+S, Ctrl+A | `session_controller.py:262` | new file + `<map>.tededit.json` beside it if sidecar data |
| `files.revert` Revert (asks when dirty) | File > Revert / same / Ctrl+R | `session_controller.py:264` | doc equals disk, history empty |
| Recompute lighting on save (baked lighting) [L] | File > Recompute lighting on save (checkbox) / File > TED-Edit, Tools dock | `ui/main_window.py:1343`, `session_controller.py:229` | save status "lighting recomputed"; C9 clears |
| Compute Terrain Shadows [L] | Tools > Compute Terrain Shadows / Tools > Compute Terrain Shadows / Ctrl+E | `session_controller.py:291` | lighting plane changed, undo entry |
| `edit.undo_redo` Undo / Redo (document history) | Edit > Undo/Redo / same / Ctrl+Z, Alt+Backspace / Ctrl+Y, Ctrl+Shift+Z | `session_controller.py:280-281` | doc state rolls back/forward |
| History list (jump to any entry) | right panel History tab / (Legacy: none; uses Undo) | `ui/shells/history_tab.py:7` | cursor moves, doc matches entry |
| Checkpoint create / list / jump / show differences / delete (session-only, max 20) | Edit > Checkpoint..., Checkpoints... (History tab list) / Edit > TED-Edit > ... (Checkpoints window) | `controllers/checkpoints.py:42-52`, `ui/checkpoint_list.py:95`, `checkpoints.py:141` | list rows; jump restores state with no new history entry; diff report text |
| Map sidecar `<map>.tededit.json` (protect regions, paths, groups, layers, reference image) | implicit on save | `sidecar.py:76,181` | sidecar file bytes |
| Autosave interval (Off/2/5/10 min) | Settings > Autosave / same; also session setting | `ui/main_window.py:1557`, `autosave.py:179` | `%LOCALAPPDATA%\TED-Edit\autosave` copy appears while dirty |
| Crash recovery prompt (Recover / Discard / Later) | on next launch | `ui/main_window.py:5367` | recovered doc opens dirty with original path |
| Idle whole-file verifier, "unverified" indicator | Modern context-bar button / Legacy status bar | `ui/idle_verify.py`, `ui/shells/modern.py:163` | indicator hidden for a valid map |
| Quit (prompts on unsaved) | File > Quit / File > Exit / Ctrl+Q | `session_controller.py:278` | process exits; autosave copy removed |
| Profiles (mod folder + game folder + test slot): switch, save as, update, rename, delete | Settings page profile combo, Settings > Profiles / menu-bar Profile box, Settings > Profiles | `controllers/profiles.py:56-64`, `profiles.py` | QSettings values; game data reload |
| Game folder / Choose mod folder / Clear mod folder | Settings > ... / same | `session_controller.py:293-297` | type catalogue reloads; "Where defined" badges change |
| Template index | Settings > Template index... / same | `session_controller.py:299` | catalogue source changes |
| Thumbnails settings / Retry failed / Rebuild | Settings > Thumbnails?, Retry failed thumbnails, Rebuild Thumbnails (Modern-only commands) | `session_controller.py:301-305`, `ui/settings_thumbnails.py` | progress pill; cache rebuilt |
| Reset hints (banner + veteran hints) | Settings page button, Settings > Reset hints | `session_controller.py:307` | `modern/bannerSeen` cleared, banner returns |
| About | Help > About / toolbar About | `session_controller.py:309` | about box |
| Switch interface Modern/Legacy (session survives) | View > Interface, Settings > Interface, "Switch to Legacy" button / same / Ctrl+Shift+L | `session_controller.py:310-316`, `ui/interface_switch.py` | shell name, doc+selection+undo preserved |
| Theme dark/light (Modern only) | Settings page combo, View > Theme | `session_controller.py:319-323` | `themeVariant` setting, palette |
| 3D renderer OpenGL / Direct3D 9 (game shaders) + Retry 3D | Settings page combo, Settings > 3D renderer / same | `ui/main_window.py:1534`, `session_controller.py:327` | `terrainRenderer`; fallback notice if d3dx9 missing |
| Graphics quality: Shader LOD, Water LOD, Detail | View > Graphics quality / View (DX9/DX8/Fixed; High/Med/Low; 0-3) | `ui/graphics_quality.py`, `ui/classic/menus.py:101` | view settings; D3D render changes |
| Original numeric limits (editor bounds and angle wrap) | View > Original numeric limits / View > TED-Edit | `ui/main_window.py:1444` | field ranges change |
| Key hints strip | View > Key hints | `ui/main_window.py:1452`, `ui/shells/chips.py` | strip visible |
| Command palette (search all commands) | Ctrl+K / Tools > TED-Edit > Command palette | `session_controller.py:334`, `ui/palette.py:8` | palette lists command; Enter dispatches |
| Tool switch by number keys 1-0 (Height..Environment) and Ctrl+F1-F4 | rail / Tools > Texture/Height/Scene/Object View | `session_controller.py:336-345` | active tool/page |
| Modern welcome banner, toasts, veteran hints | first launch | `ui/shells/modern.py:42`, `ui/hints.py` | banner text |

## 2. Views, camera and overlays

| Feature | Reach | Source | Proof |
|---|---|---|---|
| 2D map (pan MMB/RMB, wheel zoom, cursor readout: height, slot, passability, surface) | 2D tab / 2D Map workspace | `ui/map_view.py:128` | status readout text |
| 3D view (OpenGL or D3D9), workspaces 3D View / 2D Map | view tabs / View > 3D View, 2D Map | `ui/terrain3d.py`, `ui/d3d_view.py:532`, `ui/classic/menus.py:204` | active workspace |
| Fit (F), Map camera | View > Fit, View > Map camera | `controllers/view.py:164-165` | view transform |
| `view.camera_modes` Camera modes Perspective / Overhead (Ctrl+D) / Game camera (hold Space) / Home (Home) / Centre on (selection) | View > Camera, camera chips / View > View Map Overhead, Lock Camera, Reset Camera | `controllers/camera.py:31-39` | camera pose; map file unchanged |
| Tactical preview (game camera limits, footprint inside bounds %) | View > Camera > Tactical preview | `controllers/tactical.py:58` | status line distance/pitch/% |
| Opening cameras per start, Next opening camera (E9) | View > Camera > Opening camera / Next opening camera | `controllers/tactical.py:61`, `ui/main_window.py:1481` | preview centred on last Team_NN_Spawn_Point_Marker |
| View toggles Objects (Ctrl+H) / Passability (Ctrl+P) / Wireframe (Ctrl+W) / Water (Ctrl+I) / Fog (Ctrl+F) | view chips, Layers tab / View (classic labels) | `controllers/view.py:167` | layer visibility |
| Layers panel with opacity: height, light, texture, passability, objects + toggles shadows, soft shadows, heat, heat debug, bloom, particles, protect, slope heat map, footprints, openness (chokes, per locomotor class), symmetry differences, reference image, arrival lines [S], reinforcement zones, object ranges | Layers tab / Layers dock, View (Soft Shadows, Bloom, Heat Distortions, Show Object Ranges) | `controllers/view.py:15-92`, `ui/docks.py:36` | overlay pixels; never a document change |
| View By Faction filter, ranges for selection, elevation | View > View By Faction (Legacy) / layer settings | `controllers/view.py` (faction_filter, ranges_selection, elevation) | filtered markers |
| Anti-Aliasing toggle (Legacy) | View > Anti-Aliasing | `ui/classic/menus.py:195` | D3D AA |
| Grid Off / Cell / Patch / Custom (+ Custom grid... step dialog), Compass | View > Grid, View > Compass | `controllers/view.py:137,170`, `ui/view_dialogs.py:15` | grid drawn; `grid_units` setting |
| Reference image load / place (centre, scale, rotation, opacity) / fit / lock / remove [L] [.png] | View > Reference image | `controllers/reference.py:99-108`, `ui/view_dialogs.py:45` | sidecar `reference` section; undo entry |
| Measure tool (M): horizontal + draped length, rise, grade, steepest slope; Backspace/Esc; Clear | rail Measure / Tools > Measure, Ruler mode | `controllers/measure.py:37-40` | segment table; doc unchanged |
| Budget readout (objects/decals/zones/tracks/lights vs shipped max, `? + !`) | status bar segment | `budget.py`, `ui/classic/status.py:76` | readout text |
| Legacy status bar (11 panes), Status Bar toggle Ctrl+B, Toolbar toggle Ctrl+T | View | `ui/classic/status.py:76`, `ui/classic/menus.py:31` | panes visible |
| Minimap / overhead snapshot navigation | Modern viewport | `ui/minimap.py:269` | click recentres view |

## 3. Height and terrain shape [L]

| Feature | Reach | Source | Proof |
|---|---|---|---|
| `height.brushes` Height brushes Raise / Lower / Smooth / Flatten / Set height / Noise / Terrace (radius, strength, falloff, shape, target, seed, smooth weight, cadence, build-up, flatten source, lower water) | rail Height (1) + context bar / Height page operation selector | `controllers/terrain.py:42,613` | heights plane delta under stroke; one undo per stroke |
| Terrace step / jitter / corner / seed / Re-roll | Height tool details / Height page > Terrace | `terrain.py:710` | stepped heights |
| `height.brush_size` Brush size [ / ], Alt+click pick value, Alt+wheel strength, Alt+Shift+wheel size | keys | `terrain.py:713-715,56` | radius setting changes |
| Brush image (grey PNG tip, angle, once) [.png] | Height details > Brush image / Height page Advanced | `terrain.py:707` | stamped shape matches image |
| Brush presets save / delete / apply (per family) | Tools > Brush presets; Presets group | `controllers/presets.py:59-62`, `brush_presets.py` | `brush_presets.json` in user library |
| Mask filters (height min/max, slope min/max, slots, passability codes, AI zones, mask polygon draw/clear, invert) for height, texture, passability | Advanced / tool details | `terrain.py:291-300` (mask_commands) | edits limited to mask |
| Protect regions draw / delete / delete all | Height > Protect / Height page > Protect | `controllers/protect.py:40-45` | sidecar `protect`; brushes skip inside |
| Round heights (whole map or Plateau polygon, step) | Height details / Height page Advanced | `terrain.py:705` | heights multiples of step |
| Ramp (width, side falloff, Linear/S-curve, ends From terrain/Typed, keep walkable, update passability) Apply/Cancel | Height > Ramp / Height page > Ramp | `controllers/shaping.py:116-118` | sloped corridor; passability codes |
| Plateau (target mode/target, tiers, border, Raise and lower / Raise only / Lower only) | Height > Plateau | `shaping.py:108` | flat polygon at target |
| Paths: presets Road / Dirt road / River / Path carve / Cliff, kinds Corridor/Cliff, width, bank, grade, smoothing, end height, carve, texture + slot + width, track, passability, side, face/top width, impassable; New / Add / Delete / Apply / Cancel | Height > Path / Height page > Path | `controllers/paths.py:147-155`, `paths.py:27,120` | heights carved, texture painted, optional track record, sidecar `paths` |
| Water table height (Height page) | Height page > Water Settings | `terrain.py` (water_table_height) | water field |
| Height map panel: Min/Max, Recompute, preview, Load PNG / Save As PNG (8-bit) [.png] | Height details / Height page > Height Map | `terrain.py:699-703`, `ui/height_map.py` | heights rescaled / PNG bytes |
| Live mirror Off / X / Y / Diagonal (square) / 180 / 4-way for brushes, Ramp, Plateau, new objects | context bar Mirror / Tools dock, Advanced | `session_controller.py:240` | symmetric edits |

## 4. Texture and materials [L]

| Feature | Reach | Source | Proof |
|---|---|---|---|
| Paint texture: Draw / Sample / Fill / Polygon (lasso with Shift+drag; Enter/Esc) | rail Texture (2) / Texture page + sub-mode toolbar | `terrain.py:988,995` | texture plane slot changes |
| Texture slot grid with thumbnails and slot search; choose texture for a slot (Available Resources dialog) | Texture details / Texture Set group | `ui/classic/slot_grid.py`, `ui/resource_dialog.py:18` | layer material name |
| Layer material fields: texture, bump, surface type, diffuse/specular, shininess, scale, Z/tilt angle, lock, hard edge, hole | Texture details / Material Settings | `ui/classic/pages.py:89-102` | layer record bytes |
| Slot tools: Replace slot, Swap slots, Clear unused (scope whole map or polygon), usage table | Texture details / Advanced | `terrain.py:1020-1024`, `ui/slot_usage.py` | cell slot counts change |
| Material set Save / Load [.tem] (64 slots) | Texture details / Texture Set > Load/Save; Settings > Layer materials | `controllers/environment.py:126-128` | .tem bytes; slots replaced, one undo |
| Texture/passability mask import [.png] | File > Import > Texture or passability mask... | `controllers/transfer.py:127`, `ui/transfer_dialogs.py:241` | plane painted from mask |
| Auto-paint rules (texture by name, height/slope ranges, preview, apply) | Tools > Auto-paint... | `controllers/generators.py:121`, `ui/generator_windows.py:454` | texture plane; one undo |

## 5. Passability and water [L]

| Feature | Reach | Source | Proof |
|---|---|---|---|
| Paint passability Draw / Polygon, code, radius | rail Passability (3) / Texture or Height page "Paint passability" | `terrain.py:1299` | passability plane |
| Reset Passability / Reset slopes | Tools > ... / Edit > Reset Passability | `terrain.py:1317-1320` | codes recomputed |
| Convert Water | Tools > Convert Water / Edit > Convert Water | `terrain.py:1415` | passability under water set |
| Water settings: render mode None/Water/Lava/Ice, table height, opacity, edge fade, reflection/refraction distortion, colours, textures, bump/water scroll size-tilt-velocity-direction (labels change for Lava) | rail Water (4) / Water page | `terrain.py:1382-1407` | water fields; D3D water/lava render |
| Apply river passability (track) | Tracks details / Tracks page | `controllers/features.py:30` | passability along river |

## 6. Map transforms and generators

| Feature | Reach | Source | Proof |
|---|---|---|---|
| Shift Map [L] | Tools > Shift Map... | `session_controller.py:282`, `ui/transform_dialogs.py:19` | all planes and objects offset; sidecar moved |
| Rotate Map [L] | Tools > Rotate Map... | `session_controller.py:283`, `transform_dialogs.py:43` | rotated planes/objects |
| Resize Map | Tools > Resize Map... | `session_controller.py:285`, `transform_dialogs.py:65` | new dimensions |
| Mirror Map Half (mode, source side, seam, Team_NN renumbering) [L] | Tools > Mirror Map Half... | `session_controller.py:288`, `ui/mirror_dialog.py:28` | symmetric heights/objects; team ids renumbered |
| Erosion Thermal / Hydraulic (talus, iterations, rain...) preview + Apply | Tools > Erosion... | `controllers/generators.py:117`, `ui/generator_windows.py:238` | heights changed, one undo; settings in QSettings |

## 7. Import and export

| Feature | Reach | Source | Proof |
|---|---|---|---|
| Height map import 16-bit PNG or R16 [L] | File > Import > Height map... | `controllers/transfer.py:123`, `ui/transfer_dialogs.py:172` | heights plane |
| Height map export 16-bit PNG / R16 [L] | File > Export > ... | `transfer.py:135-139` | file bytes (16-bit) |
| Region from another map (rect, parts Heights/Textures/Passability/Objects, seam Match/None) [L] | File > Import > Region from another map... | `transfer.py:131`, `ui/transfer_dialogs.py:302`, `region_import.py` | copied block; source file untouched |
| Objects import CSV/JSON | File > Import > Objects... | `transfer.py:143` | objects added, one undo |
| Selected / All objects export CSV/JSON | File > Export > ... | `transfer.py:147-150` | file rows = objects |
| Export lobby preview (DDS to mod Textures, preview dialog) | File > Export lobby preview... / Tools > TED-Edit | `session_controller.py:268`, `ui/preview_dialog.py:9` | `<mod>\Data\Art\Textures\<name>.DDS` |
| Generate Map Preview Image (original editor's preview) | File > Generate Map Preview Image... / Tools > Generate Map Preview Image | `session_controller.py:266` | image file |
| Environment set Save / Load / Merge [.tee] | Environment details / Nature page > Environment Set Operations | `controllers/environment.py:120-124` | .tee bytes; record list replaced/appended |

## 8. Objects

| Feature | Reach | Source | Proof |
|---|---|---|---|
| Select (click, marquee, lasso; Ctrl/Shift add) | rail Objects (5) mode Select / Objects page Select | `controllers/objects.py:88,471` | selection set |
| Place (type tree/asset browser, click, drag-rotate, Ctrl+drag line with Spacing, Escape, Cell Snap, Random Angle) | Objects > Place, asset browser card / Objects page, Add List | `objects.py:362`, `ui/asset_browser.py`, `ui/classic/object_tree.py:82` | object count +n, type/pos |
| Place at view centre | Objects details | `objects.py:502` | object at view centre |
| Eyedropper (pick type from map) | Objects mode Eyedropper / Sample | `objects.py:88` | placement type set |
| Asset browser (search, list/grid, category chips, thumbnails, "where defined" badge, Assign to layer, preview window) | Modern bottom "Assets" | `ui/asset_browser.py:391,486` | filtered cards |
| Clear Object List (Legacy Add List) | Objects page | `objects.py:504` | add list empty |
| Move (drag, gizmo), rotate Q/E (5 deg), R (+15 deg), relative edit | viewport / Edit > Rotate | `objects.py:505-514` | positions/headings |
| Delete / Cut / Copy / Paste / Duplicate | Edit menu / Delete, Ctrl+X, Ctrl+C, Ctrl+V, Ctrl+J (Duplicate) | `objects.py:507-512` | object list changes |
| Selected object properties (type, owner/faction, position, heading, fields) | Selection tab / Properties dock, Objects page Selected Object | `ui/docks.py:1080`, `ui/shells/selection_tab.py` | object fields bytes |
| Replace type (selection or all of a type) | Edit > Replace type... | `objects.py:581`, `ui/replace_type_dialog.py:10` | type ids changed |
| Arrange: Align, Distribute, Circle, Grid, Snap headings, Face a point | Edit > Arrange | `objects.py:547-557` | positions/headings |
| Drop to terrain, Raise by | Edit > ... | `objects.py:560-562` | z values |
| Select by owner / category / type / inside AI zone | Edit > Select by | `objects.py:564-573` | selection set |
| Group / Ungroup (sidecar) | Edit > Group (Ctrl+Shift+G) / Ungroup (Ctrl+Shift+U) | `objects.py:576-579` | sidecar groups; click selects group |
| Object layers new/rename/delete/assign/unassign/hide/lock (sidecar) | Layers tab, Edit > Layers / Layers dock | `controllers/object_layers.py:74-87` | sidecar layers; hidden/locked behaviour |
| Favourites pin/unpin type | Edit > Pin/Unpin | `controllers/favourites.py:58-60` | favourites list (user library) |
| Outliner (incremental object tree) | Outliner tab / Objects dock (Object Overview) | `ui/shells/outliner_tab.py:47` | rows = objects |
| Remove All Teams (Legacy original; a no-op on loaded maps) | Tools > Remove All Teams | `ui/classic/menus.py:198` | nothing changes (status tip) |
| Start markers / reinforcement points / capture points / build pads placed as object types (`Team_NN_Base_Position_Marker`, `Team_NN_Spawn_Point_Marker`, `Reinforcement_Point*`, CAPTURE_POINT types) with owner | Place tool + Properties owner | `gameplay.py`, `controllers/gameplay.py:317` | Gameplay panel rows; C5 findings |

## 9. Spline, scatter, palettes, prefabs

| Feature | Reach | Source | Proof |
|---|---|---|---|
| Place along spline (types, interval, jitter, heading, offset, skip occupied, fixed height, seed; Apply/Cancel/Re-roll) | Objects mode Spline / Objects page Advanced | `objects.py:516-520`, `controllers/spline_tool.py` | n objects along curve |
| Scatter Rate (objects per second, radius) | Objects mode Scatter, Fill=Rate | `objects.py:367` | objects added while held |
| Density fill: Brush / Ring / Polygon shapes, density, spacing, random heading, max slope, height min/max, codes, skip occupied, seed, depth; Place field / Cancel field | Objects Scatter Fill=Density; Edit > Scatter field | `objects.py:459,537-539`, `controllers/density_tool.py` | objects in field |
| Z spread / Z spread +-50 [S] | Scatter field | `objects.py:543` | z values spread |
| Reapply scatter / Re-roll scatter seed | Edit > Scatter field | `objects.py:529-532` | replaced objects |
| Weighted type palette (add/remove/clear, name, built-in palettes load) | Objects details / Place type dock | `objects.py:420,523-527`, `ui/palette_editor.py`, `palettes_builtin.py` | palette rows; scatter mix |
| Prefabs save selection / place (rotate 90) / cancel / rename / delete | Edit > Save selection as prefab..., Prefabs panel / Prefabs dock | `controllers/prefabs.py:118-129`, `ui/prefab_panel.py:62` | user-library prefab file; objects placed |

## 10. Decals, tracks, AI zones [L]

| Feature | Reach | Source | Proof |
|---|---|---|---|
| Decals: place, place at centre, move, rotate, scale, Apply fields (render mode x14, scale X/Y + lock, angle, intensity, atlas picker 4x4), delete | rail Decals (6) / Decal page; Edit > Delete decal | `controllers/features.py:28,321` | decal records |
| Tracks: Ctrl+Shift+click new, Shift+click add point, finish/cancel, texture browse/set, type Shoreline/Road/River, widths, U/V scroll, opacities, U stretch, clamp U/V, Z adjust, move/delete point, delete track | rail Tracks (7) / Tracks page | `features.py:30,630` | track records |
| AI zones: add/delete, paint/erase cells (Circle/Square, radius), connect (connection type), set centre, name, colour, hints (token/value add/remove/replace), mark all user defined, reset zones, reset connections, auto connect, Generate zones (Automatically Generate AI Hint Zones) with preserve user zones | rail AI Zones (8) / AI Data page | `features.py:35,940` | zone records/cells/connections |

## 11. Map settings, environment, lighting

| Feature | Reach | Source | Proof |
|---|---|---|---|
| Map Properties: name, type, faction owner, planet name, game types, Custom Map, Player Mode, Number Players (num_players), Map Levels, size display, edge bounds insets, raw playable corners | Tools > Map Properties... / File > Map Properties / Ctrl+M | `session_controller.py:289`, `ui/map_properties_dialog.py:37` | header fields; one undo on OK |
| Settings panels (Map, Camera, Environment Lighting/Fill/Sky Dome/Weather/Bloom, Water, Layer materials, Clouds) with live colour dialog | Environment/Water details / View > Panels > Settings | `ui/settings_dock.py:405`, `ui/colour_dialog.py:29` | field bytes; undoable |
| Playable bounds drag (handles, snap 20/1, protect check) | Tools > Drag playable bounds, Gameplay panel | `controllers/bounds.py:58` | corner fields, "Playable bounds" undo |
| Environments: Available list, Add / Remove / Current; View By Weather Type filter | rail Environment (0) / Nature page | `controllers/environment.py:117-118` | record count; current index |
| Sun (intensity, Z, tilt, ambient/specular/diffuse, shadow colour), Fill lights 1-2, Mirror Sun, Force Fill Light Alignment | Environment details / Nature page | `environment.py:119`, `ui/classic/pages.py:232-254` | env record fields |
| Fog start/end/colour/enabled | Nature page | `pages.py:240-243` | env fields; D3D fog |
| Sky domes Dome1/Dome2 + Z/tilt | Nature page > Sky Dome | `pages.py:257-263` | env fields; 3D sky |
| Weather, weather scenario, wind heading/speed, clouds size/speed/texture | Nature page > Weather Settings | `pages.py:266-271` | env fields |
| Bloom cutoff/strength/size | Nature page > Bloom | `pages.py:273-276` | env fields |

Note: the map stores several environment records plus a supported-weather mask; the guide's in-game
check (2026-10-12) found the game uses the *current* record. Whether the game randomizes between
records by weather is not asserted anywhere in the code.

## 12. Gameplay, validation, testing

| Feature | Reach | Source | Proof |
|---|---|---|---|
| Gameplay panel (starts, team family, reinforcement points, build pads, capture points by player; header counts; marker/owner warnings) | Gameplay tab / Gameplay dock | `ui/gameplay_panel.py:232` | rows, warnings |
| Balance report (locomotor class, speed, show paths) run/cancel | Gameplay panel | `controllers/gameplay.py:115-118` | table rows; path overlay |
| Check map C1-C12 (bounds, buried, unknown type, owner, start markers, unreachable, zone links, river w/o water, lighting stale, lobby preview, symmetry, opening camera); click finding to select; check on save; tolerances | Tools > Check map (F7), Check tab / Check Map dock | `gameplay.py:120`, `lint.py:27`, `ui/check_panel.py:24` | findings list |
| Test in game (save, choose game/mod/slot/windowed, install into _MP_ slot, launch MODPATH) | File > Test in game... / Tools > Test Map In Game / Ctrl+G | `session_controller.py:270`, `ui/test_game.py:33`, `testgame.py:76` | slot .TED bytes in mod; game process |
| Test again (save, install, lobby preview, close running game, relaunch) | File > Test again / F5 | `session_controller.py:274`, `ui/game_log.py:65` | same + DDS preview |
| Game Log (new/changed log files after a run, Refresh) | Game Log tab / Game Log dock | `ui/game_log.py:388` | file list |

## 13. Space maps [S]

| Feature | Reach | Source | Proof |
|---|---|---|---|
| Place backdrop or planet (type, bearing, distance, background read) | Tools > Place backdrop or planet... | `controllers/backdrop.py:78`, `ui/backdrop_dialog.py:23` | object added at bearing/distance |
| Ring/Polygon fields, Z spread, built-in palettes | see section 9 | `objects.py:459,543` | objects |
| Arrival guide lines layer, no-arrival circles, space playable bounds | Layers | `controllers/view.py:50-52` | overlay |
| Space Gameplay panel (spawn/entry points) | Gameplay tab | `docs/USER-GUIDE.md:3745` | rows |

## 14. Cinematics, replays, animation

| Feature | Reach | Source | Proof |
|---|---|---|---|
| Cinematic .tec New/Open/Save/Save As (.tec.bak), own Undo/Redo [.tec] | rail Cinematics (9) / Cinematic page, Cinematics dock | `controllers/sequences.py:334-404` | .tec bytes |
| Tracks Camera/Target/FOV/Roll/Shake/Fog; key table; Add/Delete key; transitions Spline/Linear/Cut/Rotate; link/unlink key to selected object | Cinematic page tabs | `sequences.py:398-411` | key records |
| Timeline scrub, key strip, Play/Pause/Stop, Prev/Next key, total/start/end frames, auto key, preserve Z, preview actor animations | Cinematic page | `sequences.py:422-431`, `ui/key_strip.py` | frame; preview camera |
| Look through camera, camera/target track keys | Cinematic page / Tools > TED-Edit | `sequences.py:414-419` | 3D view pose |
| Capture frames (width, height, folder, shot name) | Cinematic page > Capture Options | `sequences.py:435-437` | PNG sequence in folder |
| Replay .rec New/Open/Save/Save As (.rec.bak), Undo/Redo, total frames 100-3600, add/delete event (Move/Attack fields), objects/target/position from selection, play/pause/stop/prev/next frame, player id [.rec] | Cinematic page Events tab / Tools > Replay Events, Events dock | `sequences.py:1077-1110`, `ui/events_dock.py:142` | .rec bytes; markers move in view |
| Animation / Frame Events (browse model animations, 3D preview, Load Frame Event File, edit events, audition sound, show all) | rail Animation / Tools > Animation, toolbar | `ui/animation.py:84`, `ui/main_window.py:1398` | event file bytes; map untouched |

## 15. Scripting, macros, batch

| Feature | Reach | Source | Proof |
|---|---|---|---|
| Python console (run on open map, one undo entry or none, time limit, traceback) | Tools > Python console (Console tab) / Console dock | `controllers/scripting.py:103`, `ui/console_panel.py:101`, `scripting.py:344` | output text; doc change as one undo |
| Snippets Save / Load / Delete | Console | `snippets.py` | `snippets.json` in user library |
| Macros (run a snippet) | Tools > Macros | `ui/main_window.py:1431` | doc change |
| Batch run (maps/folder, snippet, output folder or overwrite, modeless) | Tools > Macros > Batch run... | `scripting.py:106`, `ui/batch_dialog.py:47`, `batch.py` | output .ted files |

## 16. Agent, MCP, CLI

| Feature | Reach | Source | Proof |
|---|---|---|---|
| Set up agent (Claude Desktop / Code config, preview, confirm) | Tools > Set up agent... | `session_controller.py:251`, `ui/agent_setup_dialog.py:13` | config JSON `mcpServers.tededit` |
| Agent bridge (live mode), Agent connected indicator, Stop agent | Tools > Agent bridge (checkable) | `session_controller.py:253`, `ui/agent_bridge.py`, `ui/agent_indicator.py:16` | indicator; agent edits as labelled undo entries |
| `tededit-mcp` server: 100 tools (open/new/save/close, read/write planes, sculpt/plateau/ramp/terrace/erode/shape_landform/canyon/woodland/ponds/shelves, paint/auto_paint/paint_from_reference, objects/scatter/spline/prefab/markers/landmarks/base sites/districts, decals/tracks/AI zones, environment/skydome/bake lighting, space belt/density/backdrop, check/balance/playability/choke reports, census/reference compare, render_view/compare_views, plan/apply layout, test_in_game, undo_edit, sessions) + prompts make_land_map / make_space_map | stdio MCP | `agent/server.py`, `agent/registry.py`, `agent/tools_*.py` | tool results; saved maps |
| `tededit-mcp --register claude_desktop|claude_code [--dry-run] [--config-root]` | CLI | `agent/server.py:221` | plan text / config file |
| `tededit-cli lint <map> [--mod --game --mirror --full --json]` | CLI | `cli.py:81` | exit 0/1/2, findings |
| `tededit-cli preview <map> <out.png> [--size --mod --game]` | CLI | `cli.py:88` | PNG bytes |

## 17. Legacy-only presentation

Standard toolbar (New, Open, Save, Cut, Copy, Paste, About), sub-mode bar (Draw, Sample, Fill, Scatter,
Ruler per page), panels bar (nine pages), tool pane (9 pages, Advanced groups), 15 docks under
View > Panels with Reset layout (`ui/shells/legacy.py:43`), Tool pages menu, Additional commands menu,
classic labels/shortcuts (`ui/classic/menus.py:52-100`), classic cursors (`ui/classic/cursors.py`),
inline 4 recent files, Profile box on the menu bar, original-editor "unavailable" template rows
(Anti-Alias, Explosion Jitter, Reaction, Inertia, Current Faction Owner) that are deliberately inert.

## 18. Cross-check against docs/USER-GUIDE.md

In the guide, not in the code sweep above: nothing substantive; every heading maps to a row.
In the code, missing or thin in the guide:
- **Animation / Frame Events** tool (rail entry and Tools > Animation): no guide section.
- **Command palette** (Ctrl+K): mentioned in passing only (guide line 1726).
- **Generate Map Preview Image...** (distinct from Export lobby preview): no description.
- **Remove All Teams**: listed only; it does nothing on loaded maps.
- **Asset browser** (Modern bottom) has no own section (only "Where a type is defined").
- **History tab** jump-to-entry, **Minimap**, **Retry 3D** recovery: brief or absent.
- **Graphics quality** menus (Shader/Water LOD, Detail) and **Anti-Aliasing**: menu listing only.
- MCP tools such as `paint_cliff_facings`, `fit_base_approaches`, `regrade_route`, `remove_crossing`, `close_forest_ground` are documented in the long Agent section, not in a table.

---

## (a) Features a scripted journey cannot reasonably drive

- **Test in game / Test again launch and anything game-visible** (lobby list, lighting in battle,
  AI behaviour): needs the retail game, Steam ActiveProcess, a display awake and minutes per run; risk
  of overlapping instances crashing the GPU driver. A journey can assert the install (slot .TED and
  DDS bytes) with launch stubbed, but not the in-game effect.
- **Game Log** content: only populated by a real game exit/crash.
- **Direct3D 9 renderer visuals** (water/lava, bloom, heat, soft shadows, particles, fog, AA, graphics
  LOD): require the d3dx9 runtime and a real GPU surface; offscreen runs fall back to OpenGL. Assert
  settings only, or run as a separate native lane.
- **Crash recovery**: needs an unclean process exit then relaunch; scriptable only as a two-process
  harness (kill -9, relaunch, answer the prompt).
- **Agent setup / Agent bridge with a real client**: writes the user's Claude config and needs an
  external MCP client; drive with `--config-root` and an in-process fake client instead.
- **Real game data dependence**: thumbnails, catalogue, "where defined", backdrop types, decal atlas,
  Check C3/C10, footprints for balance need the installed game folder (and a mod folder).
- **Cinematic Capture** to disk and **Animation audition sound**: GPU readback and audio output.
- **Autosave timing** (2-10 minute cadence): needs clock injection to be practical.
- **Profiles switching** writes real QSettings and reloads game data; needs an isolated settings scope.
- **Legacy-only inert template rows and Remove All Teams**: nothing observable to assert.

## (b) Proposed journeys (2-5 minutes each)

1. **First land map** - New Land 5x5, Raise/Lower/Smooth strokes, brush size [ ], Undo/Redo, Save As, Revert, reopen from Recent files. Proof: .ted bytes, .bak, history.
2. **Shaping a valley** - Set height, Flatten, Noise, Terrace + Re-roll, brush image tip, Round heights, Protect region then a brush across it, sidecar save. Proof: heights masked by protect; sidecar JSON.
3. **Ramps, plateaus and paths** - Plateau polygon (Raise only), Ramp S-curve with update passability, Path Road preset Apply, River preset with track, Cliff kind. Proof: heights, passability codes, track record, sidecar paths.
4. **Painting the ground** - Paint texture Draw, Sample, Fill, Polygon; slot texture choice; material fields; mask filters (slope); Replace/Swap/Clear unused slots; Material set Save/Load (.tem). Proof: texture plane, .tem bytes.
5. **Generators** - Erosion Thermal then Hydraulic, Auto-paint rules preview/apply, Compute Terrain Shadows, Recompute lighting on save. Proof: two undo entries, lighting baked, C9 clean.
6. **Water and passability** - Water rail: table height, render mode Water then Lava, colours/scroll; Paint passability Draw/Polygon; Reset slopes, Reset Passability, Convert Water; slope heat map + openness layers. Proof: water fields, passability plane.
7. **Placing a base** - Asset browser search, Place, Ctrl+drag line with spacing, Eyedropper, rotate Q/E/R, properties owner, Cut/Copy/Paste/Duplicate/Delete, Replace type, Drop to terrain, Raise by. Proof: object list.
8. **Organising objects** - Lasso, Select by owner/type/zone, Arrange (align, distribute, circle, grid, snap headings, face point), Group/Ungroup, Layers new/assign/hide/lock, Favourites pin, Outliner, Prefab save/place rotated/rename/delete. Proof: positions, sidecar groups/layers, prefab file.
9. **Dressing with scatter** - Spline placement with palette + Re-roll, Scatter Rate, Density Brush/Ring/Polygon fields, Reapply scatter, Re-roll seed, built-in palette. Proof: object counts per type.
10. **Decals, tracks, AI zones** - Decal place/move/rotate/scale/render mode, track Ctrl+Shift+click road + points + widths + river passability, zones add/paint/connect/hints/auto connect/Generate zones. Proof: feature records; C7/C8 results.
11. **Gameplay setup and checks** - Place Team_00/01 base and spawn markers, reinforcement and capture points (Neutral owners), Map Properties players/levels/name/bounds, Drag playable bounds, Gameplay panel warnings, Balance report, Check map C1-C12 click-to-select, check on save. Proof: findings, header fields.
12. **Environment and look** - Environment Add/Remove/Current, sun/fill/Mirror Sun, fog, sky domes, wind/clouds, bloom, .tee Save/Load/Merge, Settings panels colour dialog, renderer switch + Retry 3D. Proof: env records, .tee bytes.
13. **Symmetric multiplayer map** - Live mirror X then 4-way brushes and object placement, Mirror Map Half with Team renumbering, symmetry layer, Check C11, tactical preview + opening cameras. Proof: mirrored planes/objects, C11/C12.
14. **Map transforms and imports** - Shift, Rotate, Resize, 16-bit height import/export (PNG, R16), 8-bit height PNG load/export, mask import, Region from another map, objects CSV/JSON export then import. Proof: dimensions, file bytes round-trip.
15. **Views, camera and workflow aids** - Fit, Overhead/Perspective/Game camera/Home/Centre, view toggles Ctrl+H/P/W/I/F, layers opacity, grid Cell/Patch/Custom, compass, reference image load/place/fit/lock/remove, Measure, checkpoints create/diff/jump/delete, History jump, command palette. Proof: view state, sidecar reference, doc restored by jump.
16. **Space map** - New Space, place ships/props, backdrop/planet by bearing, Ring and Polygon density fields with Z spread, arrival lines, space bounds, Gameplay space rows, Check map. Proof: objects, z spread.
17. **Cinematic and replay** - New .tec, camera/target keys with transitions, link key to object, scrub/play, look through, Save .tec; New .rec, Move/Attack events from selection, total frames, play/step, Save .rec; Animation tool open/browse/load event file. Proof: .tec/.rec bytes, .bak on overwrite.
18. **Scripting and automation** - Console script edit (one undo), timeout handling, snippet save/load/delete, Macros run, Batch run over two maps to an output folder; `tededit-cli lint` and `preview` on the result. Proof: output maps, CLI exit codes, PNG.
19. **Interface parity and settings** - Same short edit in Modern and Legacy (switch with Ctrl+Shift+L mid-session), theme dark/light, Legacy docks/panels/reset layout/toolbar/status bar toggles, profiles save/switch, autosave interval, key hints, original numeric limits, Reset hints. Proof: doc/undo preserved across switch, settings.
20. **Agent live session** (fake MCP client) - Agent bridge on, list_sessions, open_map live, sculpt + place_marker + check_map, Stop agent, undo the agent's entries; background-mode new_land_map/save_map; `--register --dry-run --config-root`. Proof: labelled undo entries, saved file, plan text.
