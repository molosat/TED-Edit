# Architecture map

One line per system, grouped by layer. Each heading links to the area file with the full detail
(shared state, events, edge cases). [HOW-IT-WORKS](HOW-IT-WORKS.md) is the guided tour.

## Kernel ([detail](architecture/kernel.md))

- **Format kernel** (`kernel/eaw_formats/`) — parses, edits and byte-exactly writes `.ted`/`.tec` maps and other game formats; `tededit/kernel.py` is the editor's only way in.
- **Native TED accelerator** (`kernel/native/ted_native/`) — optional Rust speed-up for `.ted` parsing, encoding and terrain shadows, checked against the Python reader; `TED_NATIVE=0` turns it off.

## Document and game data ([detail](architecture/document.md))

- **MapDocument** (`tededit/document.py`) — one open map: every edit, change notification, undo entry and the guarded save. UI-free. Mixins split it by area: `document_script_runs.py` (script runs and agent steps), `document_save.py` (replay base, autosave and recovery, verification, save), `document_terrain.py` (terrain edits), `document_objects.py` (object edits).
- **Loose-file walks** (`tededit/gamedata.py`) — one cached walk of each Data folder's loose files, shared by the terrain, sky, object, particle and footprint loading jobs.
- **Object categories, layers and groups** (`tededit/object_categories.py`, `object_layers.py`) resolve types from XML and per-mod profile overrides. The template provider caches chips and supplies a type lookup to the document, including in headless and batch runs. The sidecar owns member-wise group and layer assignments, the user-layer index, colours, hide and lock state, and camera bookmarks. Object copies carry complete group memberships through the clipboard.
- **Camera bookmarks** (`tededit/camera_bookmarks.py`, `controllers/view.py`) — immutable 2D and 3D poses in nine sidecar slots. MainWindow holds a recalled 3D pose until the renderer opens and clears it on map replacement.
- **Cyclic collection policy** (`tededit/collector.py`) — when Python's cyclic collector runs: paused around heavy kernel calls, and only on the GUI thread while a window is open.
- **AI preservation flags** (`tededit/document.py`, `controllers/features.py`) — session-only marks that keep AI hint zones through Reset and Generate; never written to the map.
- **Animation / frame events** (`tededit/animation_events.py`, `ui/animation.py`) — the AnimationSFXMaps table: line records, conflict-checked saves and the frame-clock viewer.
- **Recording command preview** (`tededit/replay_preview.py`) — rebuilds actor command state from a recording's entries on every seek; holds no persistent state.
- **Original editor compatibility** (`tededit/original_brushes.py`, `controllers/terrain.py`) — the original editor's fixed brush masks, smoothing arithmetic and stroke cadence.
- **Straight brush strokes** (`tededit/controllers/terrain.py`, `tededit/ui/viewport_input.py`) — `StrokeEngine` shares the last committed endpoint per brush family across viewports and clears it on map replacement. The input router previews that endpoint to the cursor in `FeatureOverlays`.
- **Numeric edit policy** (`tededit/original_limits.py`) — opt-in clamps and wrapping that match the original editor's limits; applies to edits only, never to loading.
- **Terrain stamp shapes** (`tededit/terrain_stamps.py`) — builds clipped height targets from shape handles and measures mesa cliffs with the passability slope rule.

## Session and controllers ([detail](architecture/controllers.md))

- **Session and controllers** (`tededit/session.py`, `tededit/controllers/`) — own the open documents, histories, tools, settings and commands; both shells bind to the same schema.
- **Stamp tool** (`tededit/controllers/shaping.py`, `tededit/ui/viewport_input.py`) — the shared viewport router feeds the cursor ghost and one-click commit. The shaping controller caches the preview and shares the mask, mirror and undo path with Ramp and Plateau.
- **Outside playable bounds** (`tededit/controllers/view.py`) — the persisted "dim outside the playable area" view setting shared by both shells.
- **Placement choice** (`tededit/controllers/objects.py`) — validates the object type to place against the full catalogue, so Place and Scatter work before any picker is built.
- **Variant families** (`tededit/variant_family.py`) — match type-name suffixes and order the enabled placement choices for variant cycling.
- **Layer focus** (`tededit/controllers/object_layers.py`) owns the map's view-only checked layers and indexed focus snapshot. `focus_changed` updates the Layers table and MainWindow, which applies 2D marker styles and supplies the visible ring batch to either 3D renderer.
- **Scatter** (`tededit/controllers/density_tool.py`, `tededit/scatter.py`) — pending scatter field geometry and seeded density sampling; `scatter_changed` redraws the outline and ghosts.
- **Spline groups** (`tededit/spline_groups.py`, `controllers/spline_tool.py`) — spline control points, settings and member IDs, stored in the map sidecar and redrawn as guides.
- **Nature settings** (`tededit/controllers/environment.py`, `ui/settings_dock.py`) — Force Fill alignment and the game resource choices shared by both shells.

## Window and Modern shell ([detail](architecture/ui.md))

- **MainWindow** (`tededit/ui/main_window.py`) — the window: views, docks, menus, background game-data loading and the open document. Mixins split it by area: `main_window_menus.py` (menu bar), `main_window_loading.py` (game data, the background task lane and map-load progress), `main_window_thumbnails.py` (thumbnail work).
  Signal wiring is in the `_connect_*` methods; each background `TaskKind` result goes to its `_TASK_RESULT_HANDLERS` entry.
- **Session log and crash reports** (`tededit/app_log.py`, `ui/crash_report.py`) — one log per run in `%LOCALAPPDATA%\TED-Edit\logs` (Python logging, uncaught errors, Qt warnings, native crash stacks, every controller status report; the profile path shown as `~`). The launch after a session died copies its log to the Desktop and shows one recovery dialog. Help > Show log files opens the folder.
- **Map load overlay** (`tededit/ui/main_window.py`, `ui/view_host.py`) — covers the viewports while a map opens or reverts and holds input until loading finishes or `MAP_LOAD_OVERLAY_MAX_MS` passes.
- **Overlay style and shapes** (`tededit/overlay_style.py`, `overlay_shapes.py`) — the Modern viewport's guide shapes and their pixel sizes, cached per renderer.
- **Reinforcement zones** (`tededit/drop_zones.py`) — builds land drop and capture rings and space no-arrival circles from XML radii cached by `gameplay.TypeTable`.
- **Available Resources / Map Properties** (`ui/resource_dialog.py`, `ui/map_properties_dialog.py`) — texture picker and map metadata dialogs; OK applies one undoable change, Cancel nothing.
- **Shell lifecycle** (`tededit/ui/shells/`, `ui/interface_switch.py`) — mounting, parking and rolling back the Modern and Legacy shells around one view host.
- **ContextBar, KeyHintStrip, Interface toggle** (`ui/shells/context_bar.py`, `chips.py`, `ui/interface_toggle.py`) — Modern's tool settings and commands, viewport navigation reminders, and the Modern/Legacy switch.
- **Shell tool cursors** (`tededit/ui/shells/`, `ui/classic/cursors.py`) — the active shell chooses the tool cursor; Legacy draws its own.
- **3D viewport Esc routing** (`tededit/ui/viewport_input.py`, `ui/shells/`) — preview and gesture handlers get first use of Esc. Once those handlers are done and no brush stroke is held, Modern returns to Select. Legacy retains its existing Esc behavior. While mounted, Modern installs `EscapeRouter` on `QApplication` so Esc from non-text chrome reaches `ViewportInput.handle_escape`. The pill’s Cancel follows the same Esc route.
- **HintPill** (`tededit/ui/shells/hint_pill.py`) sits at the bottom centre of the Modern viewport and says what the active tool wants next. ModernShell refreshes it when the tool, brush gesture, object mode, placement type, scatter shape or zone mode changes, and when a draft (shape, path, spline, field or track) starts, grows or ends. It emits `done_clicked`, `apply_clicked`, and `cancel_clicked`. ModernShell routes them to `escape_from_tool`, `gesture_key` with Enter, and `handle_escape` with Esc, respectively.
- **Thumbnails** (`tededit/thumbnails/`) — object-type cards rendered in a worker process, cached on disk with an index, paused during strokes and map loads.
- **Modern sequence editors** (`tededit/ui/cinematics.py`, `ui/events_dock.py`) — cinematic and replay editors whose selection follows the same record through undo and reordering.

## Legacy (Classic) shell ([detail](architecture/ui-classic.md))

- **Classic pane and pages** (`tededit/ui/classic/pages.py`, `pane.py`, `template_layout.py`) — nine lazily built pages laid out from the original editor's dialog rectangles.
- **Classic field editors** (`ui/classic/field_row.py`, `float_spin.py`, `swatch_button.py`, `page_editors.py`, `ui/scatter_editors.py`) — original-style rows, spins, swatches, pickers, bounds.
- **Classic browsers and docks** (`ui/classic/object_tree.py`, `texture_loader.py`, `lazy_dock.py`, `cinematic.py`) — object tree, texture images, lazily created docks and cinematic panels.
- **Classic chrome** (`ui/classic/toolbars.py`, `style.py`, `menus.py`, `status.py`) — Legacy-only toolbars, styling, menu labels, shortcuts and the status bar.

## Drawing ([detail](architecture/d3d.md))

- **TerrainScene** (`tededit/d3d/scene.py`) — the Direct3D 9 terrain's per-chunk meshes, blend textures and draws, culled to the camera.
- **Native terrain blend uploads** (`native/tedrender/tedrender.cpp`) — reuses one staging texture per size and format; device loss clears it.
- **Graphics quality** (`tededit/d3d/quality.py`, `controllers/view.py`) — the immutable quality request and preset; changes recreate the renderer's resources.
- **OpenGL fallback renderer** (`tededit/ui/terrain3d.py`) — the 3D view when Direct3D 9 cannot start. Frozen: new rendering features go to Direct3D 9 only.
- **Direct3D 9 crash guard** (`tededit/ui/renderer_crash_guard.py`) — a lock file held while Direct3D 9 runs; a launch that finds it left by a dead session switches to OpenGL.
- **Startup guard** (`tededit/ui/startup_guard.py`) — a lock file held until the window has been up 15 s; a launch that finds it left by a dead process backs up and resets the settings (game and mod folders kept) and clears the caches.
- **Map previews** (`tededit/rendered_preview.py`, `tededit/map_preview.py`) — the top-down rendered preview export and the original 256 x 256 TGA preview.

## Agent ([platform](architecture/agent.md), [editing tools](architecture/agent-tools.md), [map generation](architecture/agent-map-generation.md))

- **Agent authoring** (`tededit/agent/authoring/`) owns the MCP tools' map generators, planners and structure-facing catalogue. `tests/test_agent_authoring_boundary.py` checks that editor code never imports this package directly (agent modules the editor uses may).
- **Agent tool layer** (`tededit/agent/registry.py`) — Qt-free tool registry and validation. An `agent_step` tool's edit is one labelled undo entry, rolled back if refused;
  an `own`-transaction tool commits its own entry: an edit-guard refusal undoes it, but a refused entry count keeps its edits. A no-op leaves none.
- **MCP server** (`agent/server.py`, `tools_render.py`) — serves the registry over stdio; stores and pages large replies; encodes review images within one byte budget.
- **Agent sessions and bridge** (`agent/sessions.py`, `ui/agent_bridge.py`) — background documents, or a token-authenticated local pipe into the running editor.
- **Agent guidance and setup** (`agent/guidance.py`, `register_clients.py`, `ui/agent_setup_dialog.py`) — the land-map prompt (the layered method) and client registration.
- **Agent review, undo and game test** (`agent/tools_review.py`, `views.py`, `tools_undo.py`, `tools_sessions.py`) — scored review gates and views, agent undo, Test in game.
- **Shipped-map self-check** (`agent/shipped_self_check.py`) — runs the agent's checks over every shipped land skirmish map and writes a report.
- **Agent terrain tools** (`agent/tools_terrain.py`, `tools_paint.py`, `tools_write.py`, `tools_shelves.py`, `tools_canyon.py`) — brushes, noise landforms, raw writes, rock shelves, canyons.
- **Agent layout, objects and space** (`agent/tools_frame.py`, `tools_layout.py`, `tools_objects.py`, `tools_space.py`) — frames, lane plans, scatter, feature-bound props, space belts.
- **Route regrade** (`agent/route_regrade.py`, `tools_layout.regrade_route`) — ramps a stored land route's bed where its grade is over the climb limit.
- **Agent sites and districts** (`agent/tools_sites.py`, `tools_district.py`) handle base plates, backing pockets, plate protection, landmarks and districts.
- **Agent measurements** (`agent/playability.py`, `tools_chokes.py`, `regularity.py`, `blockers.py`) — read-only base approaches, lane chokes, space arrivals, regular shapes, in-game blockers.
- **Reference profiles** (`agent/reference.py`, `layer_profiles.py`, `novelty_calibration.py`) — measure shipped maps per layer, pool them per planet, calibrate novelty warnings.
- **Relief and tiers** (`agent/tools_relief.py`, `tools_tiers.py`, `base_separators.py`, `base_approaches.py`, `marker_inset.py`) — learned relief, tiers, base rings and marker insets.
- **Water, forest and paint** (`agent/tools_water.py`, `river_crossings.py`, `draped_streams.py`, `tools_forest.py`, `tools_woodland.py`, `tools_paint_reference.py`) — learned layers.
- **Route layer** (`agent/tools_layout.py`) plans learned trail webs and routes to bases, captures, pads and ponds.
- **GC map builder** (`agent/map_brief.py`, `map_builder.py`, `map_layers.py`, `gc_*.py`) — turns a described Galactic Conquest request into a built, checked and saved land map.

## Tooling and tests ([detail](architecture/tooling.md))

- **Native inventory and execution** (`tools/run_natives.py`) — runs the native (real-window) tests one process per file, in two tiers.
- **Scripted journeys** (`tests/journeys/`) — drive a real editor window with real input and compare each step with an approved baseline.
- **GC in-game test kit** (`tools/gc_test_mod.py`, `gc_ingame_run.py`) — plays a map as a Galactic Conquest planet through a throwaway mod and records the checks.
- **Doc figures and README screenshots** (`tools/render_doc_figures.py`, `tools/capture_readme_screens.py`) — regenerate the images under `docs/images/`.

## How it flows

- Launch: dead-session check -> Desktop crash report -> session log -> startup guard and renderer fallback -> window -> one recovery dialog.
- Open: file -> `kernel.open_document` -> `MapDocument` -> `Session.set_document` -> views and docks.
- Edit: view input -> controller (`StrokeEngine`) -> `MapDocument` edit and history -> change notification -> Session -> views and docks.
- Save: `MapDocument.save` -> `kernel.stage_document` (writers and gates) -> atomic install.
- Agent call: MCP request -> schema validation -> session lookup -> `run_tool` in one document transaction -> edit guards -> reply.
- Live call: bridge envelope -> token check -> document identity check -> worker on a snapshot -> revision check -> GUI transaction -> reply.
- Classic tool: session tool notification -> pane routing -> lazy page -> schema binder; a page action goes back through the session controller.
- GC layers: frame -> campaign skeleton -> relief -> rim -> water -> paint -> site links -> gameplay -> routes -> dressing -> look.
