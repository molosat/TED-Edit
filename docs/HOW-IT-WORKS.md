# How TED-Edit works

This code tour follows a map from disk through an edit to saving. It also covers drawing the
map, sharing one editor between two interfaces, building a new map with the agent tools, and
testing the code. Each section pairs a figure with a short explanation and the files to open
first.
[The architecture map](architecture.md) has the full index of systems; this tour follows the
main paths through them.

Paths are relative to the repository root.

## The big picture

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/big-picture-dark.png">
  <img src="images/big-picture-light.png" alt="Layer diagram. Three ways in at the top: the editor window, the command line and the MCP server. Inside the window, the Modern or Legacy shell leads through the OpenGL or Direct3D 9 view to the controllers, and the console panel, Macros menu and batch runs lead to scripting.py. The command line goes through cli.py and the MCP server through agent/. Every path ends at MapDocument, and the format kernel sits under it.">
</picture>

TED-Edit is a Python 3.12 program built on PySide6. At the bottom, the format kernel in
`kernel/eaw_formats` reads and writes the game's files. Above it, a `MapDocument` holds one open
map: its height, texture and passability arrays, its objects, its undo history and its save.

Callers use `MapDocument` methods directly, without a shared command layer.
The editor window drives the document through one controller per tool. The window has two
interfaces, Modern and Legacy, which are two layouts over the same tools
([Two shells, one editor](#two-shells-one-editor) explains them). The command line
(`py -m tededit lint` and `py -m tededit preview`) opens a document without a window and never
writes it. The MCP (Model Context Protocol) server (`py -m tededit mcp`) registers its own tools
in `tededit/agent/`, and every tool that edits runs as one undo step labelled "Agent:" and the
tool's title. To run MCP from source, install the agent extra with `pip install -e .[agent]`.

The Python console runs inside the editor window as a panel
(`tededit/ui/console_panel.py`). The console, the Macros menu and batch runs all hand their code
to `tededit/scripting.py`, which runs it against a document as a single undo entry named
"Script", or leaves no entry at all when the run fails or changes nothing.

**Where to look**

- [`tededit/__main__.py`](../tededit/__main__.py): starts the window, or hands `lint`, `preview` and `mcp` to the command line or the MCP server.
- [`tededit/document.py`](../tededit/document.py): `MapDocument`, with every edit, notification, undo and save.
- [`tededit/scripting.py`](../tededit/scripting.py): the one script runner behind the console, macros and batch runs.
- [`tededit/ui/console_panel.py`](../tededit/ui/console_panel.py): the console panel, shown as a tab in Modern and a dock in Legacy.
- [`tededit/agent/registry.py`](../tededit/agent/registry.py): how agent tools are registered and wrapped in one undo step each.

## Repository map

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/repository-map-dark.png">
  <img src="images/repository-map-light.png" alt="Folder diagram of the top-level folders (tededit, kernel, native, tests, tools, packaging) and the main parts of tededit (document.py, kernel.py, controllers, ui, d3d, agent), above a bar chart of lines of code per area.">
</picture>

The repository has one Python package, `tededit`, beside the format kernel and a small C++
renderer. The kernel is separate from the editor so the file code has no Qt dependencies and
can be tested on its own. The editor reaches it only through `tededit/kernel.py`, which uses the
frozen bundle's kernel when frozen and the repository's `kernel/` folder when run from source.
It imports kernel modules on first use.

Inside `tededit/` there are four large subpackages. `ui/` builds the window, `controllers/` holds
the tool logic that both interfaces share, `d3d/` draws the Direct3D 9 scene and `agent/` provides
the MCP tools. Most of the other modules sit directly in `tededit/` and each owns one system,
such as brushes, object placement or a gameplay check. Many of them import no Qt, so the
controllers, the scripts and the agent tools can all call them.

The chart counts code lines in the published tree, excluding tests. Bars with plain-word labels
group the top-level modules of `tededit/` by job, using the `TEDEDIT_GROUPS` table in
`tools/render_doc_figures.py`. The map generators group is large because it holds the terrain
and layout planning behind the agent's map-building tools.

**Where to look**

- [`tededit/kernel.py`](../tededit/kernel.py): finds and loads the kernel; every kernel call goes through it.
- [`tededit/ui/main_window.py`](../tededit/ui/main_window.py): the window that owns the views, the docks and the open document.
- [`tededit/controllers/__init__.py`](../tededit/controllers/__init__.py): builds one controller per tool, in a fixed order.
- [`tededit/agent/server.py`](../tededit/agent/server.py): the MCP server's entry point.
- [`pyproject.toml`](../pyproject.toml): the dependencies, the three commands and the test paths.

## Opening a map

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/opening-a-map-dark.png">
  <img src="images/opening-a-map-light.png" alt="Five steps from top to bottom: the .ted file on disk, ted_format.parse turning bytes into a chunk tree, the kernel's record readers, MapDocument holding numpy arrays and object records, and the 2D map and 3D view.">
</picture>

`MainWindow.open_map` calls `MapDocument.open(path)`. The document asks `kernel.open_document`
for the file's bytes, a parse and the decoded arrays, and keeps the bytes as `original_bytes`.

The parser in `ted_format.py` works on structure only. A chunk is an 8-byte header (a 32-bit
type id and a 32-bit size word) followed by its body. A grammar lists the chunk paths whose
bodies hold child chunks and the ones that hold short records with a one-byte id and length.
A body is decoded only when its path is on that list and its records fill it exactly. Any other
body stays as raw bytes, and the writer puts raw bytes back unchanged. The top bit of the size
word is a flag the writer also keeps as read.

Record readers then take typed values out of the tree. `ted_terrain.read_height_grid` gives the
terrain's 32-bit cells, each holding a 16-bit height, a texture index and a baked light value.
`ted_paint` reads the texture layer table, and `ted_passability` and `ted_objects` read their
records. A reader that fails adds an entry to the document's `errors` instead of stopping the
open, so a map with one unreadable layer opens with the rest.

`show_document` passes the document to the session and views, and registers the window for
callbacks so it receives notifications of every later edit.

**Where to look**

- [`kernel/eaw_formats/ted_format.py`](../kernel/eaw_formats/ted_format.py): the chunk tree, the grammar and the structural writer.
- [`tededit/kernel.py`](../tededit/kernel.py): `open_document` and `_model_from_tree` turn the tree into arrays and records.
- [`tededit/model.py`](../tededit/model.py): `MapModel` and `ObjectInfo`, the snapshot the views draw from.
- [`tededit/ui/main_window.py`](../tededit/ui/main_window.py): `open_map` and `show_document`.

## Making an edit

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/making-an-edit-dark.png">
  <img src="images/making-an-edit-light.png" alt="Sequence diagram with six lifelines: View, Controllers, Brushes, MapDocument, History and Listeners. The press opens a stroke. Each stamp applies a brush window, captures the old values, notifies the listeners and redraws. The release pushes one undo entry and sends the merged change. Undo copies the old windows back and sends a notification that redraws the views.">
</picture>

A brush stroke starts in a view. The 2D map or the 3D view emits `stroke_started`, and the
window passes it to `StrokeEngine.begin` in `controllers/terrain.py`. The engine reads the
tool's settings once, at the press, and opens a stroke on the document's history.

A stamp is one application of the brush, repeated as the mouse moves. Each stamp calls a
function in `brushes.py`, such as `raise_height`. It computes new values for
a small window of the height array and calls `MapDocument._apply_plane`, which handles every
brush, shape and fill write. That method leaves protected cells unchanged, records the
window's old values in the open stroke, writes the new values and queues the change for the
next save. It then notifies the listeners with a `Change` from `changes.py` that names the plane
and the window, so the views redraw only that rectangle.

Releasing the mouse ends the stroke. The history keeps one entry with the old and new values of
every window the stroke touched, plus a snapshot of the objects, since a height stroke can move
objects that sit on the ground. The document sends one more notification with the merged
change, and the window refreshes what it skipped during the drag.

Undo does not go back through the tool or its controller. `Session.undo` calls
`MapDocument.undo`, the history copies the old windows back, and the document sends a
notification. From there the listeners redraw the same way they do after an edit.

**Where to look**

- [`tededit/controllers/terrain.py`](../tededit/controllers/terrain.py): `StrokeEngine`, with the press, the stamps and the release.
- [`tededit/brushes.py`](../tededit/brushes.py): the brush arithmetic, in numpy.
- [`tededit/document.py`](../tededit/document.py): `_apply_plane`, `begin_stroke`, `end_stroke`, `undo` and `_notify`.
- [`tededit/history.py`](../tededit/history.py): strokes, captured windows and undo entries.
- [`tededit/changes.py`](../tededit/changes.py): what a notification says has changed.
- [`tededit/session.py`](../tededit/session.py): the listener that passes each edit on to the controllers and docks.

## Saving without damage

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/saving-dark.png">
  <img src="images/saving-light.png" alt="Three columns of a land map's chunks. Read shows each chunk and its role. Edit marks only the terrain cells chunk as changed. Write marks that chunk as encoded again and every other chunk as the same bytes. Below, four steps: refuse early, stage, prove and install.">
</picture>

`MapDocument.save` refuses early in three cases, in this order. An untitled map has no path
yet, so it needs Save As. An open stroke must end before saving. If another program has changed
the file on disk since it was opened, the save stops to avoid overwriting that change.

The save starts from the bytes it opened or last saved and applies the queued edits through
the kernel's writers in `kernel.stage_document`. A height edit rewrites only the low 16 bits
of each cell it changed;
the texture index and light bytes in the same 32-bit cells stay as they were read. The writer
encodes the edited chunk and copies the rest of the file from the earlier bytes. Where it
cannot prove that shortcut, it encodes the whole tree, which gives the same bytes.

Gates check the result before anything reaches the disk. A differential gate compares the
staged bytes with the earlier ones and fails if any byte outside the edited cells changed. The
staged bytes are parsed again and must encode back to the same bytes, and a registry gate
reads the edited records back. A failed gate raises `SaveRefused` and leaves both the file and
the document as they were.

The kernel installs the file atomically. By default it copies the old file to a timestamped
backup. It writes the new bytes to a temporary file in the same folder, flushes it to disk and
renames it over the map.
With a game install present, the kernel's corpus test checks that every stock map parses and
writes back byte for byte.

**Where to look**

- [`tededit/document.py`](../tededit/document.py): `save` and its refusals.
- [`tededit/kernel.py`](../tededit/kernel.py): `stage_document`, which runs the writers and gates, and `install_document`.
- [`kernel/eaw_formats/ted_edit.py`](../kernel/eaw_formats/ted_edit.py): edit planning, verification and the atomic install.
- [`kernel/eaw_formats/ted_terrain.py`](../kernel/eaw_formats/ted_terrain.py): the height and texture layer writers.
- [`tests/test_document_save.py`](../tests/test_document_save.py): checks that each kind of save changes only the bytes it should.
- [`kernel/tests/test_ted_corpus.py`](../kernel/tests/test_ted_corpus.py): the stock-map round trip.

## Drawing the map

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/drawing-dark.png">
  <img src="images/drawing-light.png" alt="Three views: the 2D map, the OpenGL view and the Direct3D 9 view. Below, a flow chart of the renderer choice. The Direct3D 9 setting loads tedrender.dll and opens the Direct3D 9 view; if that fails it falls through to OpenGL. The OpenGL setting opens an OpenGL 3.3 context and the OpenGL view; if that fails the 3D view is unavailable and the 2D map still works.">
</picture>

The window shows the map in two views. The 2D map (`ui/map_view.py`) is a Qt graphics view of
images that `raster.py` colours from the arrays: shaded heights, texture layers and
passability, with objects and features drawn on top. It needs no GPU.

The 3D view has two renderers. OpenGL (`ui/terrain3d.py`) is the default. It draws the terrain
with the editor's own GLSL shaders to approximate the game's look. Direct3D 9
(`ui/d3d_view.py`, with its scenes in `tededit/d3d/`) hosts a native child window and calls the
C++ DLL built from `native/tedrender` through ctypes. It loads the game's compiled `.fxo`
effects from `Data/Art/Shaders` in your install, so terrain, water, sky and objects go through
the game's own shader code. When a mod overrides an effect with a loose file, the view watches
that file and reloads it.

The fallback rule is in `create_terrain_view` in `ui/main_window.py`. If Direct3D 9 is chosen
but the DLL is missing, Python is not 64-bit, or Qt is not on its Windows platform, the status
bar reads "Using OpenGL (approximate)" with the reason, and the window builds the OpenGL view.
If OpenGL 3.3 cannot start either, the 3D tab says "3D view unavailable" and offers Retry 3D.
The 2D map keeps working in both cases.

Both renderers build one vertex per height sample and two triangles per cell, but they split
each cell along a different diagonal. `terrain_surface.py` records each renderer's diagonal so
overlays drawn on the terrain follow that renderer's triangles.

**Where to look**

- [`tededit/ui/main_window.py`](../tededit/ui/main_window.py): `create_terrain_view`, the renderer choice and its fallback.
- [`tededit/ui/terrain3d.py`](../tededit/ui/terrain3d.py): the OpenGL 3.3 view.
- [`tededit/ui/d3d_view.py`](../tededit/ui/d3d_view.py): the Direct3D 9 view's native window and frame pacing.
- [`tededit/d3d/renderer.py`](../tededit/d3d/renderer.py): the ctypes binding to the tedrender DLL.
- [`tededit/d3d/effects.py`](../tededit/d3d/effects.py): finds the game's compiled effects and watches loose files.
- [`native/tedrender/README.md`](../native/tedrender/README.md): what the Direct3D 9 renderer draws and how to build it.

## Two shells, one editor

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/two-shells-dark.png">
  <img src="images/two-shells-light.png" alt="The Modern and Legacy shells both feed into the Binder, which connects to the controllers and their schema, which act on the Session and MapDocument. Beside them, the views stay in a ShellFrame, and a live switch swaps one shell for the other.">
</picture>

The window has two interfaces. Modern (`ui/shells/modern.py`) is the default. Legacy
(`ui/shells/legacy.py` and `ui/classic/`) copies the layout, menus and status bar of the
original Petroglyph editor. A shell only builds and places widgets. It holds nothing that has
to survive a switch: the `Session` holds the documents, selection and undo history.

Each controller declares its settings and commands once, in `SETTINGS` and `COMMANDS`, with the
types from `controllers/schema.py`. A shell builds controls for them, and its `Binder`
(`ui/bindings.py`) keeps each control and its setting in sync in both directions. The rules for
when a command applies, and the reason shown when it does not, are written once on the
controller, so both shells show the same state.

The 2D map and the 3D view sit in the centre of a `ShellFrame` (`ui/view_host.py`) and never
change parent; a shell fills the regions around them. `ui/interface_switch.py` swaps shells
while a map is open, as a transaction. It blocks input, builds the new shell, waits for the 3D
view to draw a frame, and goes back to the old shell if any step fails or times out.

A few commands exist only in Legacy. Modern disables them with the reason "Not in the Modern
interface yet. Switch to Legacy to use it."

**Where to look**

- [`tededit/ui/shells/__init__.py`](../tededit/ui/shells/__init__.py): the `Shell` base class and the settings both menu bars show.
- [`tededit/controllers/schema.py`](../tededit/controllers/schema.py): `Setting` and `Command`, the schema both shells bind to.
- [`tededit/ui/bindings.py`](../tededit/ui/bindings.py): the two-way bindings between widgets and settings.
- [`tededit/ui/view_host.py`](../tededit/ui/view_host.py): the `ShellFrame` that keeps the views in place.
- [`tededit/ui/interface_switch.py`](../tededit/ui/interface_switch.py): the live switch and its rollback.

## Making a map

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/map-generation-dark.png">
  <img src="images/map-generation-light.png" alt="Pipeline diagram of how the agent tools build a new land map. At the top, map_census measures every shipped map, reference_profile reads one reference map, and layer_profiles.py turns them into one learned profile per layer; the reference is the planet's own skirmish map, else its planet family's pool, else every shipped land map. Below, the layers in build order, each with its generating tools and its gate: 1 Frame (new_land_map, set_playable_bounds), 2 Relief (shape_reference_relief, shape_reference_tiers), 2b Rim (frame_map), 3 Water (carve_path, place_bridge, sink_ponds), 4 Routes (plan_markers, plan_layout, apply_layout), 5 Paint (paint_from_reference), 6 Dressing (close_forest_ground, generate_woodland, scatter_objects), 7 Set pieces (place_landmark, build_district), 8 Gameplay (build_base_site, place_marker, generate_ai_zones) and 9 Look (set_skydome, bake_lighting). A failing gate reruns the generator with another seed at most twice. Below the layers, a Galactic Conquest map is one background build: preview_brief resolves the brief, build_map runs the frame, places the campaign skeleton inside the playable bounds and runs the remaining layers, and read_build returns the scorecard, check_map errors, a working map and an overview. At the bottom, the checks run after every layer (compare_to_census, find_regular_shapes and the novelty check) and the review and save steps (compare_views, record_review, then save_map_as, which is refused until a review follows the last edit).">
</picture>

The MCP server can build a new land skirmish map from a short description. The `make_land_map`
prompt (`tededit/agent/guidance.py`) gives the method, and the tools do the work. Nothing is
copied from a shipped map. `census.py` measures every shipped map once and caches the rows, and
`layer_profiles.py` turns the chosen reference into one learned profile per layer: the planet's
own skirmish map, else the pool of its planet family, else every shipped land map.

The map is built in layers, in a fixed order: frame, relief, rim, water, routes, paint,
dressing, set pieces, gameplay and look. Each layer is measured from the reference, generated by
its own tool with a seed, and gated against the reference's limits. Modules such as
`relief_generator.py`, `layout_planner.py` and `paint_profile.py` live in `tededit/agent/authoring/`.
The `tools_*.py` modules in `tededit/agent/` wrap them as tools, each one undo step. A gate that
still fails after two reruns is reported, and the build moves on rather than going back.

`compare_to_census` checks every measure against the range of the shipped maps after each layer,
and `find_regular_shapes` looks for the straight bands, rows and mirrored halves that make a map
look generated. At the end, `compare_views` renders game-camera views beside the reference's and
`record_review` stores a score for each. `save_map_as` refuses to save until a review follows the
last edit, and returns a scorecard per layer.

AI-generated Galactic Conquest maps are a Preview: the first version of the feature, which will keep
improving, so a generated map may still need hand edits.

A Galactic Conquest land map is built in one call. The `make_map` prompt has the agent write a
brief that names a planet or environment family and any features you asked for, and
`preview_brief` shows the defaults: the shipped style map, map size, gameplay counts and a seed
per layer. Once you approve it, `build_map` starts a background session. It runs the frame, then
sets the defender yard and reinforcement anchors and places the attacker entry and first defender
position. Relief, rim, water and paint run before gameplay and routes. Dressing follows routes,
leaving 40 world units around each marker, and the look layer applies the environment and lighting.
`read_build` shows the current layer, and at the end the scorecard, `check_map` errors and campaign findings, a working `.ted` in
TED-Edit's maps folder and an overview. The same brief and seed build the same map, so to revise
it the agent changes the style map, a feature or one layer's seed and builds again, then reviews
the result before saving it under your chosen name.

The campaign arrangement profile measures marker counts and positions relative to the defender
yard or the line from the entry to the base. It looks first at the planet's campaign maps, then
at maps in the environment family, then across the campaign pool. When a kind is missing from
a narrower pool, the profile records where it found samples. The gameplay layer draws counts
and positions from those measurements and uses any counts you set in the brief. It moves each
target to nearby standable ground, gives defender structure slots explicit headings, and places
reinforcement points on ground vehicles can reach from the entry. The scorecard records any
markers that could not be placed.

The campaign route layer reads those markers from the map. The main road links the attacker
entry and the placed reinforcement points, then stops at the edge of the defender yard.
Spurs lead to bunkers and build-pad clusters. The layer bends the roads while keeping their
centre lines clear of structure slots and checks that vehicles can reach every road end.

The campaign rules in `check_map` require exactly one attacker entry (C13), check reachability
from that entry to reinforcement points, defending forces positions and bunkers (C14), and flag
reinforcement markers whose type lacks the `_Cap` suffix (C15).

**Where to look**

- [`tededit/agent/guidance.py`](../tededit/agent/guidance.py): the `make_land_map` prompt, with the layers, their tools and their gates.
- [`tededit/agent/census.py`](../tededit/agent/census.py): the cached measurements of every shipped map and the comparison against them.
- [`tededit/agent/layer_profiles.py`](../tededit/agent/layer_profiles.py): the learned profile per layer and how the reference is chosen.
- [`tededit/agent/gc_layout.py`](../tededit/agent/gc_layout.py) measures campaign marker arrangements.
- [`tededit/agent/gc_gameplay.py`](../tededit/agent/gc_gameplay.py) places the campaign gameplay markers.
- [`tededit/agent/gc_routes.py`](../tededit/agent/gc_routes.py) plans and carves the campaign roads.
- [`tededit/agent/tools_relief.py`](../tededit/agent/tools_relief.py): a typical layer tool, from profile to generated relief and its report.
- [`tededit/agent/tools_review.py`](../tededit/agent/tools_review.py): review records, layer gates and the guarded save.
- [`tededit/agent/map_builder.py`](../tededit/agent/map_builder.py): the Galactic Conquest background build, from brief to scorecard.

## Tests

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/tests-dark.png">
  <img src="images/tests-light.png" alt="Three test suites, the offscreen suite, the kernel tests and the native tests, with what each covers and how it runs, above a bar chart of the number of tests each suite collects.">
</picture>

The offscreen suite is every file in `tests/` except `tests/test_native_*.py`. It runs with
`QT_QPA_PLATFORM=offscreen`, so it builds real windows and widgets without showing them. It
covers the document, history and saving, the controllers, both shells, the agent tools and the
command line. Most tests build their maps from hand-assembled bytes in
`kernel/tests/ted_fixtures.py`, so they need no game data; the few that need the game or a real
map skip without one. `tests/conftest.py` gives every test a fresh settings folder and a hang
guard that stops tests that never return.

The kernel tests in `kernel/tests/` cover parsing, editing and writing for each format. They run
in the same pytest call as the offscreen suite. With a game install, the corpus test also
round-trips every stock map.

The native tests open real Direct3D 9 and OpenGL windows on Windows and check pixels, input and
timing budgets on a real map. `tools/run_natives.py` runs each file in its own process, in two
tiers: behaviour first, then timing on a quiet machine. Only a run of every native file in both
tiers can report green; any smaller run is labelled partial.

The chart's counts come from `pytest --collect-only` on the published tree.

**Where to look**

- [`tests/conftest.py`](../tests/conftest.py): the per-test settings folder, shared fixtures and the hang guard's wiring.
- [`kernel/tests/ted_fixtures.py`](../kernel/tests/ted_fixtures.py): `.ted` bytes built by hand, so tests ship no game files.
- [`tests/test_document_save.py`](../tests/test_document_save.py): byte-level tests of the save path.
- [`tools/run_natives.py`](../tools/run_natives.py): the native test runner, its tiers and its verdicts.
- [`docs/testing-natives.md`](testing-natives.md): how to run the native tests and how a run is judged.
