# TED-Edit user guide

[First run](#install-and-first-run) · [Layouts](#modern-and-legacy-layouts) · [Files and recovery](#open-save-checkpoints-autosave-and-recovery) · [Views](#views-and-layers) · [Terrain](#terrain) · [Objects](#objects) · [Decals, tracks and AI zones](#decals-tracks-and-ai-zones) · [Space maps](#space-maps) · [Settings](#map-settings-and-environments) · [Cinematics and Events](#cinematics-tec-and-events-rec) · [Gameplay checks](#gameplay-panel-balance-report-and-check-map-f7) · [Test in game](#test-in-game-ctrlg-and-test-again-f5) · [Scripting](#python-console-macros-and-batch) · [Claude](#using-claude) · [Shortcuts](#keyboard-shortcuts) · [Limitations](#known-limitations)

## Install and first run

### Installing and running

Keep the entire `dist\TED-Edit` folder together, including `_internal`, and launch `TED-Edit.exe` from
it. The standalone build includes Python. You can open a map by passing its path to the executable or
by dropping a `.ted` file onto the running editor.

TED-Edit looks for Empire at War and Forces of Corruption installations, including Steam installs. To
correct the location, use **Settings > Game folder…** and select the game folder that contains `Data`.
Use **Settings > Choose mod folder…** for your mod's textures and object types. TED-Edit reads these
assets from your installation. If textures are unavailable, the terrain uses palette colours.

The 3D view uses **Direct3D 9** by default, which runs the game's own shaders. It requires the
DirectX End-User Runtime (June 2010), which supplies `d3dx9_43.dll`. If the runtime is missing, the
status bar reports the switch to OpenGL. Install the runtime with Microsoft's DirectX End-User Runtime
web installer. If Direct3D 9 crashes TED-Edit, the next launch switches to OpenGL and tells you. To
choose a renderer yourself, use **Settings > 3D renderer**. The OpenGL view is approximate and requires
desktop OpenGL 3.3. You can still use **2D Map** if 3D fails to start.

If you switch between mods, use **Settings > Profiles > Save settings as profile...** to store the
current game folder, mod folder and test slot together. Choose a saved profile with **Profile** on the
Legacy menu bar or on the Modern Settings page. After changing a folder or test slot, use **Update
profile from current settings** to store the change.

## Modern and Legacy layouts

Use the **Modern** switch on the top bar, just left of **More**, or press `Ctrl+Shift+L`. You can also
choose **View > Interface > Legacy**. Switching layouts keeps the map, edits, history and selection.
In Legacy, the **Modern** switch is at the right end of the menu bar.

- **Modern** puts tool choices on the bar, tool-specific settings on their pages, and **Layers**,
  **Gameplay** and **Check** in the right panel. Use the **Height** entry to find terrain operations
  such as **Ramp**, **Plateau** and **Path**. The Objects mode on the bar includes **Spline** and
  **Scatter**. The pill at the bottom of the view says what the tool wants next. To leave a tool,
  press **Done** or `Esc`; **Select** at the top of the rail is where you land. While you are placing
  points, `Esc` first cancels the points, and **Apply** or `Enter` finishes them.
- **Legacy** opens on **3D View**, with **2D Map** next to it. Choose a tool from the toolbar to
  change the page in the left pane. **Height** includes passability and shaping operations. **AI
  Data** opens zone tools. Expand **Advanced** for less-used controls or drag the pane divider to give
  the controls more room.

In Legacy, look for TED-Edit additions in the **TED-Edit** submenu at the end of each classic menu.
Open extra docks with **Panels** in the **View** menu. **Reset layout** in **Panels** restores the
tool pane and toolbars and hides the extra docks. If Legacy opened in 2D after a renderer failure, use
**Retry 3D** to try the 3D view again.

## Open, save, checkpoints, autosave and recovery

### Open or start a map

Choose **File > Open…**, drop a `.ted` onto the editor, or pick a map from **File > Recent files**. To
start from a template, use **File > New Land...** or **File > New Space...**. A land map takes **Width
(patches)** and **Height (patches)** from 1 to 12 each. Space dimensions are in world units and
default to 10,000 per side. **Save** asks for the destination the first time.

Use **File > Save** (`Ctrl+S`) to write the map or **File > Save As…** to keep a separate copy. In
Legacy the copy command is **File > Save As...**. Replacing an existing map makes a `.bak` backup. The
status bar reports the save and lighting results. **File > Revert** (`Ctrl+R`) reloads from disk and
discards unsaved edits and session history.

**Edit > Undo** (`Ctrl+Z`) reverses a whole terrain stroke, object drag or AI zone cell drag at once.
**Edit > Redo** (`Ctrl+Y`) reapplies it. Object, settings and feature history can still be used after
a save.

Keep `<map>.tededit.json` beside its `.ted` when you move a map you plan to edit again. This sidecar
stores TED-Edit data such as paths, protect regions, reference image placement, groups and object
layers. **Save As** carries that data to the new copy. If the map or its sidecar has changed on disk
and **Save** is refused, use **Save As** to preserve your work.

### Mark a point in your undo history

Choose **Edit > Checkpoint...** and name the point before trying a change. Open **Edit >
Checkpoints...** and select it. **Jump** undoes or redoes to that point. **Show differences** marks
height changes in orange, texture changes in cyan, passability in purple and changed objects with red
blocks. **Hide differences** clears the overlay.

Checkpoints last only while their history entries are available in the current session. If you want a
version you can reopen later, use **Save As**.

### Recover after an unexpected close

**Settings > Autosave** offers **Off**, 2, 5 or 10 minutes. The default is 10 minutes. Autosave keeps
a separate recovery copy of unsaved work. The next launch after an unexpected close offers
**Recover**, **Discard** or **Later**.

**Recover** opens the copy as an unsaved edit of the original. **Save** writes back to the original,
or use **Save As** if someone changed the original after the recovery copy was made. **Discard**
deletes the copy. **Later** offers it again at the next launch.

## Views and layers

### Navigate and inspect

Use **2D Map** for overhead editing. Middle- or right-drag to pan and wheel at the cursor to zoom.
Press `F` or use **View > Fit** to see the whole map. In **3D View**, left-drag to orbit, middle-drag
or `Shift`+left-drag to pan, and wheel to zoom. With focus in the 3D view, `R` resets its navigation
camera.

Use **View > Bookmarks** to go to, save or clear slots 1–9. Each slot stores the 2D centre and zoom
and the 3D camera if it has been opened. Bookmarks are saved with the map's sidecar, and saving or
clearing a slot can be undone. Bookmark shortcuts work outside text fields.

Check the cursor readout for world position, terrain height, texture slot, slope and passability.
Below the water table it also gives water depth. On land it can name the objects or shields blocking
the ground under the cursor.

- **View > Camera > Game camera** shows the game's opening camera angle at the current target. In 3D,
  hold `Space` for a quick look and release to return. **Perspective** switches back from the camera
  mode.
- **View > Camera > Tactical preview** applies the game's zoom and camera limits. Wheel to zoom,
  right-drag or use arrows to pan, and orbit to turn. The yellow outline in 2D shows the camera's
  ground coverage. Press `Esc` to leave the preview.
- **View > Camera > Opening camera** lists the map's starts. Pick one to see the opening view for that
  start.
- **View > Grid** adds a land grid at **Cell**, **Patch** or a custom spacing. **View > Compass** adds
  direction arrows to the 3D views.

### Show the information you need

Use the **Layers** tab in Modern or the **Layers** dock in Legacy. Toggle visibility and, where
available, adjust opacity. The 3D view has its own **Layers** drop-down beside the camera chips.

The object Layers table shows a count for each user layer and category. **Hide** removes objects
from the view and **Lock** prevents selection and edits. Both apply if either the object's user
layer or its category has the box checked. Hidden objects still count for occupancy and checks.
Right-click a user layer and choose **Set colour...** to change its swatch.

The Outliner lists user layers, with groups nested beneath them. **No layer** holds objects without
a user layer, by category. Ungrouped objects are listed by type. The layer filter can also show a category, and search shows matching objects in a flat list.

Tick **Focus** on one or more rows to tint their objects and dim other markers in 2D. In 3D, focused
objects have coloured rings at their bases. Large sets show the nearest rings. Use **Frame focus**
to fit the 2D view to the focused objects, or **Clear focus** to remove the highlighting. Focus resets
when you open or replace a map.

For terrain work, turn on **Height**, **Texture layer** or **Passability**. Use **Slope heat map** to
find abrupt slopes and preview where a full **Reset Passability** would change painted codes. For
layout work, **Footprints** shows obstacle rectangles and **Openness (chokes)** highlights tight
passages for the selected **Openness class**. Footprints are estimates and may extend past the
collision shape used in game.

Use **Measure** (`M`) and click points to check horizontal and draped distances, rise and grade.
`Backspace` removes the last point, and `Esc` clears the measurement.

To trace a plan, load a PNG with **View > Reference image > Reference image...**. Use **Place
reference image...** to adjust its centre, scale, rotation and opacity. **Fit reference image to map**
centres and fits it. Use **Lock reference image** when aligned or toggle its **Reference image** layer
to hide it while you work. The sidecar stores the placement and full image path.

## Terrain

### Sculpt with brushes or terrace a slope

Choose a height operation in **Tools** and left-drag in **2D Map**. Use **Raise**, **Lower**,
**Smooth**, **Flatten**, **Set height** or **Noise**. Set **Shape**, **Radius**, **Strength** and
**Falloff** before painting. **Set height** uses **Target height**. With **Flatten**, set **Flatten
to** to **Press point** for the height where you start or **Pick from selection** to use the ground
under selected objects.

Use `[` and `]` for a smaller or larger brush. Under height, texture and passability tools,
`Alt`+click samples the height, slot or code under the cursor. `Alt`+wheel adjusts **Strength** where
the brush has it, `Alt+Shift`+wheel adjusts size and `Alt`+middle-click centres the 2D view. To reuse
a brush, choose **Tools > Brush presets > Save brush preset...**, then select it from **Preset**.
With the brush image off, hold `Shift` to preview a line from the last stroke and click to paint it.

Choose **Terrace** to shape ground into steps. Set **Terrace step** to the height between levels. Add
**Jitter** for uneven levels and raise **Corner** to soften the shoulders. The same **Terrace seed**
keeps the levels consistent across strokes.

### Make a ramp or level a plateau

Choose **Ramp** and click the start and end. Set **Width**, **Side falloff** and **Profile**, then
choose **End heights** from the terrain or type them. **Keep walkable** can **Warn** about steep cells
or **Lengthen** the ramp to reduce the slope.

Choose **Plateau** and click at least three corners, or `Shift`+drag a lasso. With **Target** set to
**Pick**, the first corner sets the height. `Ctrl`+click to sample a different height, or choose
**Typed** and enter **Target height**. Set **Border falloff** to blend the edge and use **Mode** to
choose whether the operation can raise, lower or do both.

For either shape, press `Enter` or choose **Apply** to commit the preview. `Backspace` removes the
last point and `Esc` cancels. **Update passability** refreshes Clear and Steep in the changed area.
Check the resulting path in the passability overlay before placing gameplay markers.

Choose **Stamp** from the height operations, then pick **Crater**, **Mesa**, **Hill** or **Basin**.
Adjust the handles and move the outline over the map in 2D or 3D. Press `R` or `Shift`+`R` to turn it
15° or 90°. Click once to apply. **Blend** softens the outer edge, and reusing the **Seed** keeps the
roughness pattern. On a mesa, the note beneath **Cliff steepness** reports whether most of the cliff
is Steep at the cursor. Stamps respect Protect, height masks and live mirror.

### Lay out a road, river or cliff

Choose **Path** and click points in 2D or 3D. Pick a **Preset** such as **Road**, **Dirt road**,
**River**, **Path carve** or **Cliff**. Set **Width** and **Bank falloff**. For a road or channel
adjust **Grade** and **Carve depth**. Use **Paint texture** and **Texture slot** to paint the bed. Set
**Track** to create a road or river ribbon and choose **Passability** if the recipe should mark water.

Choose **Add** to store the outline for later or **Apply** (`Enter`) to store it and shape the
terrain. Select a stored path to drag points, click to add a point to the end, or `Ctrl`+click to
remove a point. Reapplying restores the ground affected by the earlier apply where it can, then
applies the new recipe. **Delete** removes the stored path while leaving its applied terrain and track
in place.

### Bring in or export a height map

Use **File > Import > Height map (16-bit PNG or R16)...** to resample a height map to the current
grid. Acceptable sources include grayscale PNG and raw R16. Set **R16 width** for a rectangular raw
file. **Min** and **Max** map the lowest and highest samples to world heights. Choose **Whole map** or
draw a pending **Plateau** outline and choose **Plateau polygon** to limit the import to that area.

Use **File > Export > Height map as 16-bit PNG...** or **Height map as R16...** and keep the Min and
Max reported in the status bar if you want to restore the same heights on import. Include the
extension in the filename.

The **Height Map** controls also offer **Load...**, **Recompute** and **Export PNG...**. **Recompute**
scales the current relief to the entered range. **Export PNG...** writes a lossy 8-bit image.
**Load...** uses an opaque 8-bit PNG's red channel and can resize the map and reset passability when
the image size differs from the grid.

### Paint textures

Open **Settings > Layer materials** in Legacy or **Material Settings** on the Modern Texture page to
assign a texture to an empty slot. Choose **Paint texture**, pick the **Texture slot**, then choose
the **Mode**.

| Mode | How to use it |
| --- | --- |
| **Draw** | Drag to paint the slot with the brush. |
| **Sample** | Click an existing texture to pick its slot and return to **Draw**. |
| **Fill** | Click a connected region to replace the texture across that region. |
| **Polygon** | Click corners or `Shift`+drag a lasso, then press `Enter` or **Apply**. |

In **Draw** mode, `Shift`+click paints a line from your last texture stroke. It also works with the passability brush.

Use **File > Import > Texture or passability mask...** to paint from a grayscale PNG. Choose **Texture
slot** and **Threshold (%)**. The image stretches across the map, and vertices at or above the
threshold receive the chosen slot. Use the 3D view to check how the actual textures meet.

To retouch a whole slot, use **Replace slot** or **Swap slots** beneath the **Slot usage** table. Set
**Where** to **Polygon** to limit the change to a pending texture outline.

### Paint passability and mark water

Choose **Paint passability**, pick a **Passability code**, then drag or use **Polygon** and **Apply**.
For a PNG mask, use **File > Import > Texture or passability mask...** with **Passability code**. Read
the **Passability** legend to see which unit classes each code blocks.

Use **Tools > Reset Passability (slope codes only)** to refresh Clear and Steep while preserving water
and other painted codes. **Tools > Reset Passability** replaces every code, including hand-painted
ones, so check **Slope heat map** before running it. In Legacy, find the full reset under **Edit** and
the slope-only reset under **Edit > TED-Edit**.

Set the water level with **Water Table Height** under **Water Settings**. To lower a basin, use
**Lower** with **Stop at the water table**. It stops at the table and marks newly lowered vertices
there as Water. **Tools > Convert Water** marks impassable interior cells as Water when all four
corners are at or below the water table. In Legacy, **Convert Water** is under **Edit**. For a river
ribbon, use **Apply river passability** on its track.

### Erode or auto-paint an area

Open **Tools > Erosion...** for slopes and drainage. **Kind** **Thermal** moves material downhill on
steep ground. **Hydraulic** uses rain and runoff. Choose **Whole map** or draw an unapplied
**Plateau** and choose **Plateau polygon**. Turn on **Preview**, inspect the red cuts and blue fills,
then choose **Apply**. Enable **Update passability (Clear and Steep only)** if you want to refresh
slope codes around the changed ground.

Open **Tools > Auto-paint...** to paint by height, slope or the current ground cover. **Add** a rule,
choose its **Texture**, set the ranges and give **Blend** a width to soften the boundary. Later rules
paint over earlier ones. Choose **Whole map** or draw a pending texture polygon and choose **Fill
texture polygon**. Turn on **Preview**, check the result, then choose **Apply**. Save useful
combinations under **Rule sets**.

To repeat terrain strokes and new object placements across the map, choose **Mirror** and pick an axis
or rotation. The ghosts show the copies before you commit. Team markers place once. Paths, erosion and
auto-paint apply only to the chosen area.

After height work, check **Recompute lighting on save** to refresh terrain shadows. The lighting bake
requires a square land grid.

## Objects

### Place, select, move and rotate

Find a type in **Place type**, select it and choose **Place**. Click to place one, drag to place at
the press point facing the cursor, or `Ctrl`+drag to preview a line and release to place it.
**Spacing** adds a gap between models in the line. For land types without a team entry, **Cell Snap**
looks for a free terrain cell. If the editor refuses because an obstacle's footprint is unknown, fix
the type or switch off snapping.
In the viewport, press `<` or `>` to cycle the selected type's variants, or the Add List if it has no family.

Choose **Select** and click an object marker. `Shift`+click adds to the selection. The **Objects**
dock filters by type name and centres the view on the object you select. Drag selected objects in 2D
to move them. Hold `Alt` to retain their current Z on land. For headings, use **Edit > Rotate heading
+15°** or `R` with the selection in 2D. `Shift`+wheel rotates by five degrees per notch.

Use **Properties** to change fields for the whole selection. A value marked **Mixed** differs between
members. **± mode** adds an offset to each object's own value and lets you change land Z as a height
above the ground. Use **Edit > Duplicate objects** (`Ctrl+J`) to clone the selection or **Edit >
Delete objects** (`Delete`) to remove the selection.

The asset browser and **Edit > Select by > Select by category** use the same object categories.
Right-click a type in the browser or an object in the Outliner and choose **Set category...**.
That choice applies to every instance of the type in the current mod, across maps. Pick
**Automatic (from game XML)** to clear the override.

### Arrange or group a selection

Use **Edit > Arrange** or the **Arrange** controls in **Properties** in Legacy and the right panel in
Modern. **Align** lines up an X or Y coordinate. **Distribute evenly** spaces three or more objects
along an axis. **Arrange on circle** and **Arrange on grid** position the selection by radius or grid
spacing. **Snap headings** rounds headings to the selected step. **Face a point** turns the objects
towards your next click.

Select two or more objects and choose **Edit > Group** (`Ctrl+Shift+G`). Clicking a group member on
the map selects the group. To edit one object, select its row in the object list. **Edit > Ungroup**
(`Ctrl+Shift+U`) dissolves the group.

In **Layers**, use **New** and **Assign selection** to make a user layer for a set of objects.
Assign or remove any group member to move the whole group. When you group objects from different
layers, the layer with the most members wins. Objects with no user layer count together, and ties
go to the first tied user layer in the list. If a map opens with a split group, TED-Edit reports it and
keeps its memberships until you assign the group again.

Duplicate or copy and paste a whole group to create a new group in the source layer. Pasting into
another map reuses or creates a layer with that name. Copying part of a group creates individual objects.

The sidecar saves groups, user layers, colours and each map's hide and lock settings.
The Outliner and Legacy Objects list show each object's user layer or category colour. Use
**Select focused** to replace the selection with the focused objects you can see and edit.

### Place along a spline

Choose **Spline** mode and click at least two distinct points. Drag handles to adjust the curve,
`Ctrl`+click a handle to remove it, or press `Backspace` to remove the last point. Choose the current
type or a weighted **Palette**, then set **Interval**, **Heading** and any jitter. **Skip occupied**
keeps placements off blocked cells. For rails or walls on land, **Fixed height** puts each object at
the same **Height**.

Check the yellow ghosts and press `Enter` or **Place along spline**. `Esc` or **Cancel spline** clears
the preview. Placement is one undo step. The result is a set of ordinary objects you can edit
individually.

### Scatter props or fill an area

Choose **Scatter**. Under **Fill**, **Rate** sprays the current type while you hold the mouse button.
**Density** places objects per 10,000 square world units using the shared **Palette**, or the current
type if the palette is empty. Set **Minimum spacing** and, on land, limit slope, height or
**Passability** where needed. Existing palette objects count towards the target density.

For a Density **Brush**, drag to see the ghosts and release to place. `Ctrl`+drag erases palette
objects under the brush. **Reapply scatter** removes existing palette objects that fail the current
filters or spacing. It acts on the selection, or across the map with no selection.

Under **Field > Shape**, use **Ring** to click a centre and outer edge. **Ring inner (%)** sets the
hole. Use **Polygon** to click the area boundary. Move the handles as needed, then press `Enter` or
choose **Edit > Scatter field > Place field**. Press `Esc` to discard the outline. If a fill exceeds
the 1,000-object limit, lower the density or use smaller fields.

### Reuse a layout as a prefab

Select the objects and choose **Save selection as prefab...**. Find the result under **Prefabs** in
the Modern asset browser or the Legacy **Prefabs** dock. Double-click it or click **Place**. Move the
ghost, use `R` or `Shift+R` to turn it by 15° or 90°, and click to place. Use `Esc` or **Stop
placing** when done. Land and space prefabs are specific to their map kind.

## Decals, tracks and AI zones

These are land tools. Choose **Decals**, **Tracks** or **AI Zones** in **Tools** and use the
corresponding tab in **Decals, Tracks and AI Zones**.

### Place or edit a decal

In **Decal Properties**, set **Render Mode**, **Scale X**, **Scale Y**, **Angle (degrees)**,
**Intensity** and **Picker column** and **Picker row**. Choose **Place decal**, then click the map.
Click an existing decal to select it and drag to move it, or use **Move**, **Rotate**, **Scale** and
**Apply fields**. **Delete decal** removes the selection.

### Draw a track or mark a river

In **Track**, choose **New track** and click at least three points, then **Finish track**. Select the
track and set **Texture**, then click **Set texture**. Use a `.tga` or `.dds` basename. Use **Current
Control Point** to choose an individual point to move, resize or delete. **Apply track width** updates
all points.

For a river, set **Type** to **River**, use **Apply properties** and choose **Apply river
passability**. This replaces the codes under the river with Water as one undo step.

### Build and connect AI zones

In **AI Zone Parameters**, use **Add zone**, enter **Current Zone Name** and choose **Apply
parameters**. Use **Paint cells** to claim unowned cells and **Erase cells** to remove cells from the
selected zone. **Set centre** places its centre marker.

Choose a **Connection type**, then **Connect** and click another zone's cell to toggle that connection
in both directions. **Auto connect** adds links based on adjacent cells and passability. **Reset
connections** clears links across the map. Use **Hint Token**, **Hint Value** and **Add hint** to add
hints.

**Generate zones** fills uncovered playable areas with **Preserve user defined zones** on. Turning that
option off replaces all zones, and either mode rebuilds connections.

## Space maps

### Scatter an asteroid field

Open **Scatter**, select **Density** and choose **Ring** or **Polygon** under **Shape**. In **Saved
palettes**, choose **Asteroid rocks (built-in)** or **Asteroid fields (built-in)**. You can also use
the built-in space junk and nebula palettes. Adjust density and spacing, inspect the ghosts and press
`Enter` to place them.

Set **Depth** to **Layer depth** to use each type's game XML depth plus an offset between **Z spread
minimum** and **Z spread maximum**. **Edit > Scatter field > Z spread ±50** sets a small spread in one
step. Layer depth needs depth information for every palette type. Use **Zero** if you want the field
at Z = 0.

### Add a planet or backdrop

Choose **Tools > Place backdrop or planet...** and select a type from your loaded game data. Set
**Bearing** and **Distance** to place it around the playable centre and **Offset** to move it above or
below its layer depth. **Preview from game camera** shows the ghost from the space camera. Choose
**Place** when the composition works or **Cancel** to restore your earlier view.

## Map settings and environments

### Change the name, camera or playable area

Open **Settings** through **View**. Use **Map** to edit the stored name seen in the skirmish list,
**Camera** for the map camera and **Water** for water settings. Fields commit when you finish editing,
select a value or accept a colour. Use the map's undo and save controls for these edits.

Choose **Tools > Drag playable bounds** and use the **Select** tool to drag an edge of the yellow
playable rectangle in 2D or 3D. Objects outside the draft bounds are ringed in red. Release to apply
as one edit, or press `Esc` to cancel.

### Set lighting, sky or weather

Use **Current environment** to choose which record the map uses. **Environment index** in the field
panels chooses which record you are editing. The **Environment · Lighting**, **Environment · Fill
Light**, **Environment · Sky Dome**, **Environment · Weather** and **Environment · Bloom** panels
expose the corresponding fields for that record.

Use **Add** in **Environment** for another record or **Remove** for the current one. Under
**Environment Set**, **Save...** exports the record list to `.tee`, **Load...** replaces the list and
**Merge...** appends records. Merging resets the imported records' cloud and wind settings, so check
those fields afterwards.

## Cinematics (.tec) and Events (.rec)

### Key and preview a cinematic camera

Open **Cinematics** through **View**. The dock has its own **New**, **Open**, **Save**, **Save As**,
**Undo** and **Redo** for `.tec` files. In Legacy, the **Cinematic** page also exposes the tracks.
Pick a track and use **Frame** or the slider to scrub. Click **Add Key** at the desired frame, then
edit the key table.

To attach a camera or target key, select it and one map object, then choose **Link To Selected
Object**. Use **Look Through Camera (3D)** to check the result. Glory cinematics go in the mod's
`Data\Art\Cinematics` and play through the game's Cinematic View. Save the cinematic separately from
the map.

### Author recording events

Open **Events** through **View**, or use **Tools > Replay Events** in Legacy. Set **Total Frames** and
use **Add Event** to start a Move at the current frame. Edit the frame, player and type in the table.
**Objects From Selection** changes the IDs, **Position From Selection** supplies a Move destination
and **Target From Selection** supplies an Attack target.

The orange markers show Move destinations. For a game replay, use runtime IDs from a game recording so
the game can resolve the actors. Save the `.rec` with the Events dock's own **Save** control.

## Gameplay panel, balance report and Check map (F7)

### Find starts and gameplay markers

Open **Gameplay** in the Modern right panel or through **View** in Legacy. The panel groups the roster
by team or owner and warns about issues such as missing or duplicate starts, player-count mismatches
and markers outside playable bounds. Double-click a row or warning to select and centre on the
objects.

For FoC land skirmish, check that each team has a usable Neutral spawn marker. A team with only
faction-owned spawn markers can start without units. On space maps the panel lists starbases, mining
facilities, spawn and entry points, and planet structure slots. Turn on **Arrival guide lines** or
**Reinforcement zones** in **Layers**. On land, the solid ring shows the drop range and the dashed
circle shows the capture range.

### Compare ground routes

In **Balance report**, choose the **Locomotor class**, then click **Run balance report**. Compare the
route to each team's nearest pad, its three nearest pads and its nearest enemy start. The report flags
unreachable targets and contested pads. **Show paths** draws the routes to the nearest pads and
between starts. Enter **Speed** to see travel times. Run again when the report says **Stale**.

### Jump to problems

Use **Tools > Check map** or press `F7`. Click a finding to centre on it. Check errors first, then
warnings for issues such as out-of-bounds objects, unknown types, unreachable targets, disconnected
zones, river passability and stale lighting. Enable **Check map on save** to rerun it after each save.

## Test in game (Ctrl+G) and Test again (F5)

Press `Ctrl+G` or choose **File > Test in game…** (**Tools > Test Map In Game** in Legacy). Save if
prompted, then select your game folder, mod folder and a multiplayer slot of the right kind. The test
replaces the slot's `.TED` in the mod and launches FoC with that mod. In skirmish setup, look for the
map's stored name with its player-count prefix.

The lobby picture is a separate DDS named for the installed map file. **File > Export map preview…**
writes it under `Data\Art\Textures`. **Rendered** uses the Direct3D view and its visible layers.
**Flat** is also available for land. To update an existing DDS, select **Replace the existing map
preview**.

**File > Test again** (`F5`) saves pending edits without a prompt, installs the map into the
remembered slot and relaunches. In Legacy find **Test again** under **Tools > TED-Edit**. The **Test
again (F5)** settings in the test dialog control two things.

- **Export the map preview with the test** updates the slot's lobby DDS on land. An existing preview
  from outside TED-Edit is backed up before replacement.
- **Close a running game first** offers **Ask**, **Always** and **Never**. If you leave the game
  running, TED-Edit installs the map and preview and skips launching a second copy.

Use **Game Log** after a test to see new or changed files from the game's log folder. A test without a
retail game crash may leave the panel empty.

## Python console, macros and batch

Open **Tools > Python console**, enter a script and click **Run** or press `Ctrl+Return` in the
editor. It runs on the open map. Use only scripts you trust, because they run with TED-Edit's file and
program access. Use **Save...** to keep the text as a snippet, then **Tools > Macros** to run it
again.

Use **Tools > Macros > Batch run...** for files on disk. Choose **Add maps...** or **Add folder...**,
pick a **Snippet** and set **Output folder**, then click **Run**. It reads the saved files, so save
any open changes you want included. **Overwrite originals** instead writes over the input maps and
backs up replaced map files.

Scripts reading `doc.automatic_layers` get a read-only lookup of category names keyed by type CRC. Use `Markers` in
place of `Gameplay markers` and the ten prop categories in place of `Props`. With a loaded
catalogue, missing types map to `Uncategorised`. A document with no catalogue or overrides has
`None` for this lookup.

## Using Claude

Set the game and mod folders in TED-Edit first. Choose **Tools > Set up agent...** or **Tools >
TED-Edit > Set up agent...** in Legacy. Select Claude Desktop or Claude Code, review the config entry,
confirm and restart Claude. The standalone editor includes `tededit-mcp.exe` beside `TED-Edit.exe`.

The command-line equivalent is below. Run the command for your client. Add `--dry-run` to preview the
registration.

```powershell
tededit-mcp --register claude_desktop
tededit-mcp --register claude_code
```

Ask Claude to check `game_folders`, inspect a shipped map, suggest why a route is blocked, or make a
specific edit. Use background mode to work on files separately. For live edits, turn on **Tools >
Agent bridge** or **Tools > TED-Edit > Agent bridge** in Legacy. **Stop agent** cancels the current
call and disconnects it.

AI map building is a **Preview** and needs touch-ups. Use `make_land_map` or `make_space_map` with
your layout, player count and terrain or field plan. Open the result, inspect the terrain and starts,
and test in game before using it in a mod. The [agent guide](AGENT-GUIDE.md) lists every tool and its
limits.

## Keyboard shortcuts

| Key | Action |
| --- | --- |
| `Ctrl+L` | Create a land map. |
| `Ctrl+P` | Toggle the passability overlay. |
| `Ctrl+D` | Show the overhead camera. |
| `Ctrl+S` | **Save**. |
| `Ctrl+Shift+S` / `Ctrl+A` | **Save As…** in Modern / **Save As...** in Legacy. |
| `Ctrl+R` | **Revert** to the file on disk. |
| `Ctrl+Z` / `Ctrl+Y` | **Undo** / **Redo**. |
| `Ctrl+Shift+L` | Switch between Modern and Legacy. |
| `Ctrl+F1` to `Ctrl+F4` | Texture, height, scene and object tools, respectively. |
| `F` | Fit the 2D map in the view. |
| `Ctrl+1` to `Ctrl+9` | Save a camera bookmark. |
| `Alt+1` to `Alt+9` | Recall a camera bookmark. |
| `Space` | Hold in 3D for **Game camera**. |
| `[` / `]` | Decrease / increase brush size. |
| `Enter` / `Esc` | Apply / cancel a pending shape or placement preview. |
| `Backspace` | Remove the last point in a pending shape or spline. |
| `R` | Rotate selected objects in 2D, or reset the camera with focus in 3D. |
| `Ctrl+X` / `Ctrl+C` / `Ctrl+V` | Cut / copy / paste objects. |
| `Ctrl+J` | **Duplicate objects**. |
| `Delete` | Delete selected objects with the object tool active. |
| `Ctrl+Shift+G` / `Ctrl+Shift+U` | Group / ungroup selected objects. |
| `F7` | **Check map**. |
| `Ctrl+G` / `F5` | **Test in game…** / **Test again**. |
| `Ctrl+Return` | Run the script with focus in the Python console editor. |

## Known limitations

- Space maps support object editing, space settings and fields. Terrain brushes, lighting bakes and
  land feature authoring require a land map.
- Track display flags and spacing are read-only. Some decal effects, including stencil darkening and
  heat distortion, are skipped in the preview.
- **Events** previews Move destinations. The game skips Kill entries, and Petroglyph's editor drops
  Deploy and UnDeploy on load. Unrecognized cinematic tracks and recording entries are preserved on
  save and are read-only.
