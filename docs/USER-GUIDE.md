# TED-Edit user guide

## What TED-Edit edits

TED-Edit opens and edits Empire at War and Forces of Corruption map files.
Use it to work on land terrain, map objects, decals, tracks and AI zones.
Space maps support object editing without land terrain tools.

The application works with three file types:

- `.ted`: land and space maps.
- `.tec`: cinematic camera files.
- `.rec`: game recordings and cinematic events.

Cinematic cameras and recordings stay in separate files alongside your map.
Saving a map does not save either of those files.

Textures come from your own game installation. The packaged application
doesn't include game textures or shipped maps.

## Phase 8 tools at a glance

The quality-of-life tools added in Phase 8, by area, with links to their
sections:

- **X1 Terrain control:** [Terrace](#terrace), [Mask filters](#mask-filters),
  [Protect regions](#protect-regions), [Round heights](#round-heights),
  [Ramp and Plateau](#ramp-and-plateau),
  [The map sidecar file](#the-map-sidecar-file).
- **X2 Texture and passability tools:** [Layers](#layers) (the slope heat
  map),
  [Sample and Fill](#sample-and-fill), [Polygon fill](#polygon-fill),
  [Slot tools](#slot-tools), [Thumbnails and search](#thumbnails-and-search),
  [Passability painting](#passability-painting),
  [Reset Passability and Convert Water](#reset-passability-and-convert-water).
- **X3 Object editing:** [Moving and rotating](#moving-and-rotating),
  [Replace type](#replace-type), [Arrange](#arrange),
  [Drop to terrain and Raise by](#drop-to-terrain-and-raise-by),
  [Lasso and Select by](#lasso-and-select-by).
- **X4 Roads, rivers, carving and cliffs:** [Paths](#paths).
- **X5 Prefabs, groups and layers:** [Groups](#groups),
  [Layers, hide and lock](#layers-hide-and-lock), [Prefabs](#prefabs).
- **X6 Balance and validation:** [Profiles](#profiles),
  [Budget readout](#budget-readout), [Playable bounds](#playable-bounds),
  [Check map](#check-map), [Command line](#command-line).
- **X7 Import and export:**
  [Import a region from another map](#import-a-region-from-another-map),
  [16-bit height maps](#16-bit-height-maps-file--import-and-export),
  [Texture mask import](#texture-mask-import), [Brush image](#brush-image),
  [Object tables](#object-tables-csv-and-json).
- **X8 Views and workflow:** [Checkpoints](#checkpoints),
  [Grid and compass](#grid-and-compass), [Reference image](#reference-image),
  [Brush presets](#brush-presets),
  [Alt keys under the brushes](#alt-keys-under-the-brushes),
  [Favourites](#favourites).
- **X9 Space maps:**
  [Ring and Polygon fields](#density-fill-ring-and-polygon-fields),
  [Z spread](#density-fill-z-spread-on-space-maps),
  [Built-in palettes](#density-fill-built-in-palettes),
  [Space maps](#space-maps), [Backdrops and planets](#backdrops-and-planets),
  [Space maps in the Gameplay panel](#space-maps-in-the-gameplay-panel).
- **X10 Generators:**
  [Generators: erosion and auto-paint](#generators-erosion-and-auto-paint),
  [Erosion](#erosion), [Auto-paint](#auto-paint).
- **X11 Camera:** [Game camera](#game-camera),
  [Tactical preview](#tactical-preview),
  [Opening cameras and C12](#opening-cameras-and-c12).
- **X12 Python console and macros:**
  [Python console, macros and batch](#python-console-macros-and-batch),
  [What a script sees](#what-a-script-sees),
  [One undo entry, or nothing](#one-undo-entry-or-nothing),
  [The time limit](#the-time-limit),
  [Snippets and Tools > Macros](#snippets-and-tools--macros),
  [Batch run](#batch-run).

## Installing and running

Keep the whole `dist\TED-Edit` folder together, including its supporting
files and `_internal` folder. Copying just `TED-Edit.exe` isn't enough.

Launch `TED-Edit.exe` from that folder. You can also give it a map path:

```powershell
.\TED-Edit.exe "C:\MyMod\Data\Art\Maps\_MP_LAND_UTAPAU.TED"
```

The package includes Python and the libraries the application needs.
You don't need a separate Python installation to run it.

**Settings > 3D renderer > Direct3D 9** draws the map with the game's own
shaders. It needs the DirectX End-User Runtime (June 2010), which provides
`d3dx9_43.dll`; most machines with the game installed already have it. If it
is missing, TED-Edit uses the OpenGL renderer and says so in the status bar.
Install the runtime from Microsoft's DirectX End-User Runtime web installer.

### The Legacy interface

**View > Interface > Legacy** (or `Ctrl+Shift+L`) shows the classic layout of
Petroglyph's original editor, in a light classic Windows look. Modern is not
changed by it.

- **Startup.** Legacy opens on the **3D View** tab, the first tab; **2D Map**
  is the second. If the 3D view cannot start, Legacy opens on the 2D Map and
  offers **Retry 3D**.
- **Title.** The window title reads `<map> * - TED-Edit` with a plain hyphen
  (Modern keeps `<map> * — TED-Edit`).
- **Menus.** The menu bar reads **File, Edit, View, Tools, Settings, Help**, in
  the original's order. Each menu starts with the original's items and lists
  TED-Edit's own commands after a separator:
  - **File** lists the four most recent maps inline (`1 name.ted` to
    `4 name.ted`); the rest are under **More recent files**. **Map
    Properties** (`Ctrl+M`) is here, and **Exit** closes TED-Edit.
  - **Edit** has Undo, Redo, Cut, Copy and Paste, then **Reset Passability**
    and **Convert Water**, then TED-Edit's object commands.
  - **View** is the original's list of view toggles: **Status Bar**
    (`Ctrl+B`), **Wireframe** (`Ctrl+W`), **Hide Objects** (`Ctrl+H`, checked
    while objects are hidden), **View Passability** (`Ctrl+P`), **View Water**
    (`Ctrl+I`), **View Fog** (`Ctrl+F`), **View Map Overhead** (`Ctrl+D`),
    **View By Faction**, **Show Object Ranges**, **Lock Camera** (the game
    camera), **Reset Camera** (`Home`), **Soft Shadows**, **Bloom** and
    **Heat Distortions**. TED-Edit's camera, grid, compass, reference image,
    interface and theme items follow, and **Panels** lists every dock's
    toggle.
  - **Tools** starts with **Texture View**, **Height View**, **Scene View**
    and **Object View** (`Ctrl+F1` to `Ctrl+F4`), **Compute Terrain
    Shadows**, **Export lobby preview...**, **Rotate Map...**, **Test in
    game...** and **Test again**, and **Object Overview** (the Objects dock).
- **Status bar.** Eleven panes, left to right: the 3D view's draw calls and
  frame time with the decal, zone, track and light counts (the budget
  tooltip is unchanged); `Mouse X Y` in view pixels; `3D Hit X Y Z` under the
  cursor; the cursor readout (see **2D Map**), with the hovered object's name
  and the ruler; `n of m` for the hovered object; `N Objects`; `SHIFT` and
  `CNTRL` while held; and `CAP`, `NUM` and `SCRL` while those locks are on. A
  status message replaces the first pane for 10 seconds, or until the next
  message; its tooltip keeps the message.
- **Tool pane.** One pane on the left whose page changes with the tool. It is
  278 logical pixels wide by default; drag its divider to widen it. Pages
  scroll with the mouse wheel, and less used controls sit in collapsed
  **Advanced** groups. The nine pages are **Texture** (slot thumbnails,
  material and brush settings), **Height** (the operation selector, which also
  holds passability, Ramp, Plateau, Protect and Path, plus brush, shaping,
  water table and height map commands), **Water**, **Environment**,
  **Objects** (a category tree with a filter, Add List, Preview and
  properties), **AI Data** (zones), **Decal**, **Tracks** and **Cinematic**.
- **Toolbars.** **Standard** (New, Open, Save, Cut, Copy, Paste, About), the
  sub-mode bar (Draw, Sample, Fill, Scatter, Ruler, for the current page) and
  the panels bar (the nine pages). Checked buttons show the current page and
  mode. **View > Toolbar** (`Ctrl+T`) shows or hides the Standard bar.
- **Panels.** TED-Edit's other docks (the Tool list, Layers, Objects,
  Properties, Settings, Cinematics, Events and more) start hidden; open them
  from **View > Panels**. **View > Panels > Reset layout** puts the Tool pane
  and toolbars back and hides the extra panels.
- **Cinematic page.** The tabs **Camera, Target, Events, FOV, Roll, Shake** and
  **Fog** sit in one row; use the arrows when they do not all fit. A track tab
  picks the track; **Events** shows the recording editor. The camera editor and
  the recording editor each have two homes: the page, and the **Cinematics**
  or **Events** panel. Opening the panel moves the editor into it and closing
  the panel moves it back, keeping rows, selection and typed input.
  **Tools > Replay Events** opens the Events tab.
- **Cursors.** Raise and Lower show up and down arrows, Paint texture shows a
  brush and its Fill mode a bucket, drawn for TED-Edit and sharp at any display
  scale. Modern keeps its cursors.

TED-Edit looks for your game installation automatically, including Steam
installations. If it hasn't found the right folder, choose
**Settings > Game folder…** and select the game folder containing `Data`.

### Profiles

A profile is a named set of the **mod folder**, the **game folder** and the
**test slot**. Switch between them with the **Profile** box at the right of
the menu bar (Legacy), on Modern's Settings page, or in
**Settings > Profiles**. TED-Edit first checks that the profile's folders
exist: if one is missing it says so and changes nothing. Otherwise it writes
the three settings and reloads the game data in the background; a prefab
waiting to be placed must be chosen again.

**Default** is the settings you had when TED-Edit started. It lives in
memory until you save a profile change. The **Settings > Profiles** commands:

- **Save settings as profile...** saves the current three settings under a
  name (it asks before replacing one) and makes it active.
- **Update profile from current settings** stores the current settings in
  the active profile. Choosing a folder with **Game folder…** or
  **Choose mod folder…** never changes a profile by itself.
- **Rename profile...** and **Delete profile** work on the active profile;
  Default cannot be renamed or deleted. Deleting the active profile switches
  to Default, applying its settings and reloading the game data; when one of
  Default's folders no longer exists, the profile is not deleted (switch to
  another profile first).

Profiles are kept in `profiles.json` in your user library, beside
`prefabs.json`: `%APPDATA%\tededit`, or the folder the
`TEDEDIT_USER_LIBRARY` environment variable names. Each write re-reads the
file, so a profile another TED-Edit window saved is kept. A file TED-Edit
cannot read, or one written by a newer version, is never rewritten; the
commands are disabled and say why.

TED-Edit reads the game's data the way the game does, including the retail
patch archives. Textures, maps and type names match what the game shows.
The Add Object list of XML types follows Petroglyph's editor, which does not
read the patch archives. If textures can't be loaded, the 3D terrain uses
palette colours as a fallback.

## New maps

Choose **File > New Land...** (`Ctrl+L`) or **File > New Space...** (`Ctrl+P`)
to create a map. TED-Edit generates Petroglyph's File New templates in code;
you do not need a blank map saved from the editor.

For land, set **Width (patches)** and **Height (patches)** from 1 to 12.
The default is 5 × 5 patches, or 156 × 156 vertices. Each axis has
`31 × patches + 1` vertices, with 20 world units per vertex. The dialog
shows the resulting vertex and world dimensions as you change the size.

For space, enter width and height in world units. Both default to 10000.
The dialog validates the extent with the kernel and shows any refusal.
Both axes must be finite, positive and exactly representable in the map's
number format, including their half extents. Correct a refused size to continue.

The map opens as **Untitled** and starts clean until you edit it.
**Save** asks for a path on the first save, even if you have made no edits.
Creating another map, opening a map or closing after edits offers
**Save**, **Discard** and **Cancel**. Cancelling or a refused size keeps
the current map.

New maps retain the editor's unlit template lighting. For land, enable
**Recompute lighting on save** to compute terrain shadows; the status bar
reminds you after creation. Leave it unchecked for rectangular land maps,
because the lighting baker requires a square grid. Save the map before
using it with Cinematics, Events or exporting a lobby preview.

## Opening and saving maps

Choose **File > Open…** to open a `.ted` file. You can also drop a map onto
the application or choose it from **File > Recent files**.

Use **File > Save** (`Ctrl+S`) to save the current map.
Use **File > Save As…** (`Ctrl+Shift+S`) to choose another destination.
Save As is useful when starting from a copy of a shipped map.

**File > Revert** (`Ctrl+R`) reloads the map from its file on disk, discarding
unsaved edits and the Undo history. When the map has unsaved edits, TED-Edit
asks first; **Cancel** keeps the session unchanged. The active tool stays
selected. Petroglyph's editor reloads without asking.

Saving creates an automatic `.bak` backup when replacing an existing file.
The status bar reports the saved filename, lighting result and backup path.
It also reports when the map is unchanged.

If saving is refused, TED-Edit shows a **Save refused** message.
The source map and any Save As destination remain untouched.

Use the map's history controls to reverse edits:

- **Edit > Undo**: `Ctrl+Z`.
- **Edit > Redo**: `Ctrl+Y` or `Ctrl+Shift+Z`.

A terrain drag is one undo step. Object drags and AI zone cell drags are
also grouped, so you can undo a whole gesture.
Object, settings and feature history remains usable after saving.

A refused object or feature edit appears in the status bar and changes
nothing. This is where the application's kernel checks affect editing.
Settings errors appear in the settings dock.

When the map has unsaved edits, the application
offers **Save**, **Discard** and **Cancel**.

### Checkpoints

A checkpoint names a point in this session's map history so you can go
back to it or see what changed since. Checkpoints are never saved: they
are not in the map, the [sidecar file](#the-map-sidecar-file), the autosave copy or the settings.

- **Edit > Checkpoint...** asks for a name (`Checkpoint 1`, `Checkpoint 2`
  and so on by default). Names are unique ignoring case; at most 20
  checkpoints are kept.
- **Edit > Checkpoints...** shows the list: in Modern, under the History
  tab's entries (the list appears with the first checkpoint); in Legacy, a
  **Checkpoints** window. Each row shows the history entry it names, or
  `initial state`.
- **Jump** undoes or redoes to the selected checkpoint. It adds no history
  entry.
- **Show differences** compares the map now with the map when the
  checkpoint was made, on a worker, and tints what changed in 2D and both
  3D views: orange for heights, cyan for texture slots, purple for
  passability, white where two or more changed at a vertex, and a red block
  around each object added, removed or moved (a replaced type counts as
  removed plus added). The status bar gives the counts. The tint is
  replaced after each edit, a moment after you stop. A plane whose size or
  readability differs between the two (after **Resize Map**, for example)
  is named as `not compared` instead of being drawn as changed. **Hide
  differences** removes the tint.
- **Delete** forgets the selected checkpoint.

A checkpoint whose history entry is gone is dropped, and the status bar
says why once: its entry `fell out of the 200-entry history`, or `was
undone and replaced by a new edit`. Undoing past a checkpoint keeps it
while the entry can still be redone; a stroke started and cancelled after
the undo drops nothing. Opening, reverting or replacing the map clears every
checkpoint and the tint.

### The map sidecar file

TED-Edit keeps its own data about a map, such as the protect regions (see
[Protect regions](#protect-regions)) and the reference image placement (see
[Reference image](#reference-image)), in a sidecar file beside it: `<map>.tededit.json` next to
`<map>.ted`. The game and Petroglyph's editor never read it. A map without
TED-Edit data has no sidecar.

A sidecar change is an edit like any other: it is one **Undo** step and marks
the map unsaved. When only the sidecar changed, **Save** writes the sidecar
alone and leaves the map file untouched. **Save As** writes a sidecar beside
the new copy. The status bar says whether the sidecar was written; if it could
not be written, the map is still saved, TED-Edit warns, and the map stays
unsaved so you can try again. When a save writes the map file and paths with
apply records are involved (in the sidecar already there or in the map you
are saving), it goes in two steps: first the sidecar is written with every
record marked held (see [Paths](#paths)), then the map, then the final sidecar. If
the sidecar already there cannot be read, or the first write fails, the map
is not saved either. If only the final write fails, the records on disk stay
held, so no record meets terrain it was not taken from; save again to write
it. This holds for **Save**, **Save As** (also over another map, whose own
paths are held) and saving a recovered map. A save with no paths writes no
extra file. If the map file on disk changed since you opened or saved it
(another TED-Edit window saved it, say), **Save** is refused, even when only
the sidecar changed; use **Save As**. The same goes for the sidecar itself:
when another program changed, created or deleted it since you opened or
saved the map, a save that would write it is refused, and nothing is
changed. A save that does not need to write the sidecar leaves it alone. Autosave and
**Recover** carry the sidecar too. A recovered copy holds every path record
unless its own autosaved sidecar is proven to belong to it (copies from older
TED-Edit versions, or without their sidecar, also when the map file itself is
gone, are not), and the recovery copy it keeps holds them too.
**Test in game** never copies it into the game folder.

If the sidecar was written by a newer TED-Edit, or its contents cannot be
read, it is kept exactly as it is and the status bar says why when the map
opens: its protect regions and paths are not shown, they cannot be edited,
and **Shift Map**, **Rotate Map**, **Resize Map** and loading a height map
are refused, because they would leave that data pointing at the wrong
ground. Saving writes the file back unchanged. If a newer TED-Edit writes
the sidecar while the map is open here, a save that would rewrite it, or
would leave this map's paths beside new terrain, is refused with a message;
use **Save As**. (A file that is not valid
JSON at all is ignored.) Paths this build cannot read inside a readable
sidecar are kept as written and not shown. Protect regions that
fall outside the map, or have fewer than three corners, are dropped with a
message.

The sidecar also holds the map's paths (see **Paths**). A TED-Edit build from
before paths keeps them when it saves the sidecar. Paths written by a newer
TED-Edit are kept but not shown, and the Path tool is disabled for that map
so nothing is written beside them. **Shift Map**, **Rotate Map**, **Resize
Map** and loading a height map move the paths with the map and drop what
their last apply recorded (the status bar says so), so the next apply of each
path puts nothing back.

The sidecar also holds the map's groups and object layers (see
[Groups](#groups) and [Layers, hide and lock](#layers-hide-and-lock)). Each section records which map file it was
written beside, and each member carries a fingerprint of the whole object it
names (type, position, heading, owner and every other value). When the map
opens beside a different map file (it was changed without its sidecar), a
member is used only if its object still matches its fingerprint exactly. Any
other entry, and one naming an object that is gone, is **held**: kept in the
file, but it groups, hides and locks nothing, and the status bar counts it on
every open. A held entry never comes back by itself; lock, hide or group the
object again if you want it. An entry TED-Edit cannot use at all (two
layers naming the same object, a group of one, a hand edit it cannot read)
is written back held too, so it never starts working later. Recovery checks
entries against the recovered map the same way, and holds every entry when
the autosave cannot be shown to belong to it; a save holds the file's
entries before it replaces the map, so a failure part-way never lends a lock
to a different object. An object whose id another object shares cannot join
a layer or a group.

A groups or layers section written by a newer TED-Edit, or one this build
cannot read, is kept exactly as written and not used: its groups do not
select together, its layers hide and lock nothing, and their commands are
disabled for that map. As with stored paths, Shift, Rotate, Resize and a
height map load are refused beside it, a save over another map with such a
sidecar is refused, and so is a map save beside your own map's when the map
also holds groups, layers or path records.

### Autosave and recovery

While a map has unsaved edits, TED-Edit keeps a recovery copy every 10
minutes (**Settings > Autosave**: Off, 2, 5 or 10 minutes). The copy lives in
your local application data folder (`TED-Edit\autosave`), never next to the
map. Autosave does not change the map file, the unsaved marker or the Undo
history. The copy is removed when you save, discard the changes, undo back
to the saved state (at the next autosave) or close normally.

If TED-Edit closes without that (a crash or a power cut), the next launch
offers the copy: **Recover** opens it as an unsaved edit of the original map,
so **Save** writes it to the map's own file and **Revert** goes back to the
file on disk (if the map file changed since the copy was made, TED-Edit warns
and refuses to save over it; use **Save As**); **Discard** deletes the copy; **Later** keeps it for the next
launch. A copy belonging to another TED-Edit window that is still open is
never offered.

The window size and the arrangement of the docks are restored at the next
launch.

## Cut, Copy and Paste objects

With **Select** active, select objects and choose **Edit > Copy objects**
(`Ctrl+C`). Copy keeps their arrangement relative to the selection's centroid
and preserves all three rotation values. The clipboard stays in this running
application, even if you edit or delete the original objects or open another map.

Choose **Edit > Paste objects** (`Ctrl+V`) to place the group at the last mouse
world position over the 2D map. If the cursor has left the map, Paste uses the
view centre. Objects on or outside any terrain edge are skipped. Land objects
sit at the current terrain height; space objects keep their relative height.
The status bar reports pasted and skipped counts. The pasted objects become
the selection, and the whole paste is one Undo step.

**Edit > Cut objects** (`Ctrl+X`) copies the selection exactly like Copy, then
deletes it as one Undo step, as Petroglyph's editor does. Undo restores the
objects; the clipboard keeps the cut objects. Cut is available only when
the selection can be both copied and deleted.

Paste creates fresh objects of the copied types, as Petroglyph's editor does,
with the owner and properties a newly placed object gets. Only arrangement
and rotation are copied. Without game XML, or when a type cannot be
synthesized, Paste falls back to cloning and says so in the status bar.
**Edit > Duplicate objects** (`Ctrl+D`) is a TED-Edit command with no editor
equivalent. It still clones the source owner and properties. Object type names
must be available from game data or a template index.

## Map transforms

These commands are available in the **Tools** menu for editable land maps.
Finish any active brush or object drag before using them. All three commands work
with unsaved edits, and each adds one step to **Edit > Undo**. Undo restores
the previous terrain, objects, features, lighting and settings; Redo reapplies
the transform. A refused transform appears in the status bar and changes nothing.

[Protect regions](#protect-regions) do not stop whole-map commands. When
Shift, Rotate, Resize, Reset passability, Convert water, Load height map or
Recompute heights would change protected vertices, TED-Edit first asks with
the number of protected vertices it would change; **No** changes nothing.
The regions move with the map on **Shift Map** and **Rotate Map**, and keep
their coordinates on **Resize Map**; a region left outside the map is dropped
with a message. Undo restores them with the map.

### Shift Map

Choose **Tools > Shift Map...** and enter integer x and y offsets in vertices.
One vertex is 20 world units. Each offset can be at most the map's grid size
in either direction. A zero shift leaves the map unchanged.

Terrain, texture layers, baked light, passability and AI hint cells wrap around
the grid. Objects, AI zone centres and team positions translate with the map.
Their world positions do not wrap.

**Move tracks** and **Move decals** start unchecked. Petroglyph's editor leaves
tracks and decals at their original world positions. Check either option to
translate those features too; this is a TED-Edit extra.

### Rotate Map

Choose **Tools > Rotate Map...** and enter an angle greater than 0 and less
than 360 degrees. The angle control steps by 0.5 degrees. Rotation uses the
map centre and is lossy: terrain is resampled, passability is regenerated from
slope, and terrain lighting is re-baked.

Objects outside the inset area from 100 to grid size × 20 − 100 world units
on either axis are deleted, along with their team entries. The status bar
reports the number of deleted objects. AI hints, tracks and decals stay in
place. Use **Edit > Undo** to revert the rotation, including deleted objects.

### Resize Map

Choose **Tools > Resize Map...** to grow or shrink a land map. The dialog shows
the current size in patches and vertices. Set **Width (patches)** and
**Height (patches)** independently from 1 to 12. Each axis has `31 × patches + 1`
vertices; each vertex is 20 world units. The resulting dimensions and world
size update as you change the controls. Choosing the current size changes nothing.

Resize keeps the overlapping terrain anchored at the bottom-left corner,
like Petroglyph's editor. New area uses the editor's fill. Terrain heights,
texture layers, baked lighting and passability grow or shrink together.
Objects and AI zones keep their positions, even outside a smaller map.

**Edit > Undo** restores the previous dimensions and contents in one step;
**Redo** reapplies the resize. The views rebuild for the new dimensions.
Resize works with unsaved brush edits, and Save replays edits in their original
order. Source maps whose dimensions do not follow the patch rule are refused.
Shift Map and Rotate Map require a square grid; after a rectangular resize,
they report a refusal and leave the map unchanged.
For rectangular maps, uncheck **Recompute lighting on save**; the lighting
baker also requires a square grid.

## Import a region from another map

**File > Import > Region from another map...** copies a rectangle of
another land map into this one. The source is opened on a worker,
read-only: its file, its sidecar and the zone cache are never written. A
dialog then asks for:

- the source rectangle's corner, width and height, in vertices (at least
  2 × 2), and the target corner on this map. The rectangle is copied one
  to one, with no scaling or rotation, and must lie inside both maps;
- the parts: **Heights**, **Textures**, **Passability** and **Objects**.
  A part either map cannot read is disabled, with the reason;
- the **Seam**: `Match the border` (default) moves the copied heights by
  the mean difference along the target rectangle's border, so the edges
  meet; `None` copies the source heights as they are.

**Textures** maps each source slot used in the rectangle to the target slot
of the same name (ignoring case), or else to the lowest free slot (unnamed,
unused and unlocked), which gets the name in the same undo entry. Source
slots that share a name share that one target slot. Without
game data, naming a slot needs the layer table's bump-texture entry, which
maps saved by Petroglyph's editor have; when a name must be added to a map
without it, the whole import is refused.

**Objects** clones the source objects inside the rectangle (edges
included) byte for byte: owner, properties and behaviours come from the
source records. Each gets a new id above this map's highest and joins no
group or layer. It keeps its height above the ground. An object whose
record TED-Edit cannot check (for example a type with no known name) is
listed, and you choose **Skip** or **Cancel**. Objects already in the target
rectangle stay, including hidden and locked ones, and are reseated on the
new ground.

The import honours each family's [mask filters](#mask-filters) and protect regions and is
one undo entry. Choosing the map's own file copies from its saved file, not
from unsaved edits; the status bar says "from the saved file".

### Import and export messages

| Message | Meaning |
|---|---|
| The map changed while the import was prepared; import again | The map was edited while the file was chosen or read, or while the dialog was open. Nothing was written. |
| Finish the stroke first, then import again | A brush stroke is open. |
| Open an editable land map | The command needs an editable land map. |
| The PNG is a palette image / grey with alpha / N-bit colour | Save the image as 8- or 16-bit greyscale without alpha. |
| The PNG is not greyscale: its red, green and blue differ | An RGB PNG is accepted only when its channels are equal. |
| The PNG is not opaque: some pixels have alpha below 255 | Remove the transparency. |
| N samples are not a square: type the width | Set **R16 width** for a rectangular R16 file. |
| The width W does not divide the N samples | The R16 width does not match the file. |
| Draw a Plateau with at least three corners first | The `Plateau polygon` target needs a pending polygon. |
| The mapped heights do not fit this map's range: lower Max or raise Min | The heights would leave the 16-bit range. |
| The file name must end with … | Type the suffix in the save dialog. |
| … is a map's sidecar name; choose another name | Export never writes over a `.tededit.json` file. |
| Unknown column 'name' / Unknown key 'name' | The table has a column TED-Edit does not write. |
| The JSON file is format N, written by a newer TED-Edit | Update TED-Edit to read it. |
| The table is for a space map; this is a land map | Object tables keep their map kind. |
| The file is not UTF-8 text: save it as UTF-8 | Save the CSV as UTF-8. |
| line N: … / object N: … | A bad row, listed before anything is placed. |
| Region import works between land maps only | The source or this map is a space map. |
| No free texture slot for: names | Free or rename a slot, or leave **Textures** out. |
| Source slot N is used in the rectangle but has no texture name | The source's slot is unnamed: nothing can be matched. |
| Layer N is locked | The import would paint a locked slot. |
| Passability code 0xN is not known to this map | Leave **Passability** out. |
| The copied heights would leave the 16-bit height range | Choose another seam or rectangle. |

## Symmetry

Symmetric multiplayer maps can be built half by half. Every mirror works about
the grid centre, x = (width − 1) × 10 and y = (height − 1) × 10 world units,
where each terrain vertex lands exactly on another vertex.

### Live mirror

The **Mirror** choice (under the tool buttons in the **Tools** dock; on the
Modern context bar and in Tool Details for the Height, Texture, Passability,
Shape and Objects tools) repeats your edits on the other side of the map:

- **Off**: no mirror (the default; it is not saved with the map).
- **X**: left and right. **Y**: top and bottom.
- **Diagonal**: across the line x = y. Square maps only; on other maps the
  choice is disabled and its tooltip says why.
- **180°**: the point opposite through the centre.
- **4-way**: X and Y together, four copies in all.

It applies to the height brushes (**Terrace** included), texture and
passability painting, texture **Fill**, the texture and passability
**Polygon** fills, **Ramp**, **Plateau**, and new objects: single, line,
spline, rate scatter and density scatter placement (the Brush and the
**Ring** and **Polygon** fields) and prefabs. **Paths**, **Erosion** and
**Auto-paint** are not mirrored.
The orange axis and every mirrored copy of the brush outline, ramp, plateau or
placement ghost are drawn in the 2D map and the 3D view; cinematic captures
leave them out. Where the playable bounds are not symmetric about the grid
centre, their own centre is drawn beside the axis in grey.

- A brush stroke and its copies are one Undo step. Where copies overlap, near
  the axis, each vertex takes the strongest copy once, never double strength.
  **Flatten** levels every copy to the height read at the press, and **Noise**
  mirrors its pattern.
- A mirrored Ramp or Plateau is one Undo step; **Update passability** works on
  each copy's own area.
- Mirrored objects are placed in the same Undo step, with their headings
  mirrored (heading 0 faces +y; X gives 360 − h, Y 180 − h, Diagonal 270 − h,
  180° h + 180). **Cell Snap** finds each copy its own free cell. A copy that
  would fall off the map, or on top of its own source on the axis, is skipped.
- A `Team_NN_` marker type is placed once, where you click, and the status bar
  says its copies were skipped: one team never gets two markers.
- Moving, rotating, deleting (including a density scatter's `Ctrl` erase) and
  editing existing objects, and decals, tracks, zones and cinematics, are never
  mirrored.

Props turn; they do not flip. A .ted object has no mirrored scale (OBSERVED:
its record holds a position and three Euler angles, with no scale or mirror
field), so an asymmetric model copied across an axis is rotated, not
reflected: a building whose door is on its left still has it on its left.

### Mirror Map Half

**Tools > Mirror Map Half...** (editable land maps) copies one side of the map
over the other. Choose the mirror (X, Y, Diagonal, 180° or 4-way) and the side
to copy from: a half, a triangle for Diagonal, or a quadrant for 4-way.

- Heights, texture layers and passability are copied exactly. **Seam
  smoothing** (0 to 16 vertices, 4 by default) then smooths the heights that
  many vertices either side of each axis once, as the Smooth brush does.
- Objects on the other side are deleted. Each object on the copied side gets
  a copy at its mirrored position, with its heading mirrored, its height
  following the terrain and its owner and properties kept. Objects on an axis
  stay and are copied only where their mirror image is elsewhere.
- **Renumber Team_NN types** (on by default): with T teams among the copied
  side's `Team_NN_` markers, numbered 00 to T − 1, the copy of team i in the
  k-th mirrored part becomes team k × T + i (one team per side gives 00 and
  01; one team per quadrant gives 00 to 03). It needs the game folder's XML,
  every renumbered type in the catalogue and at most 8 teams; otherwise the
  copies keep their types and the status bar says why.

The dialog states how many objects will be deleted and copied before anything
changes, lists what is not mirrored (AI zones and hints, tracks, decals,
cinematics, lighting, water and the map header; start positions follow from
the Team markers at save) and warns when the playable bounds are not symmetric
about the grid centre. The whole operation is one Undo step, "Mirror map".

## The map views and layers

### 2D Map

The **2D Map** tab is the editing view. It shows terrain information and
object markers from above, with positive world y pointing upwards.

- Drag with the middle or right mouse button to pan.
- Use the mouse wheel to zoom at the cursor.
- Choose **View > Fit**, or press `F`, to fit the map in the window.

The status bar shows the position under the cursor, terrain height,
texture slot and texture name, and passability information. After those
fields it adds:

- **surface**: the height between vertices, interpolated as the editor
  draws the terrain.
- **slope**: the steepest slope at the nearest vertex, in degrees.
- **Steep by rule**: shown when the editor's Reset slope rule would mark
  that vertex Steep.
- **water**: the depth below the map's water table, shown only under water.
- **blocked by**: on land maps, the objects whose runtime occupancy or 2D
  obstacle footprint covers the vertex, and the raised base shields whose
  ring passes through it, for example
  `blocked by Rebel Outpost #12 (footprint), shield of Shield Generator #40`.
  Each is named by its type and object id; a footprint match says
  `(footprint)`. Up to three are listed, then `+n more`. Only types whose
  footprints have already been read count: TED-Edit reads them in the
  background after game data loads and never on a cursor move, so a type
  still loading names nothing until it arrives. An object whose footprint
  could not be read (its model, sizes, proxy or variant chain) is neither
  clear nor blocked: within five cells of it the readout adds
  `footprint unknown: Wall #21`, and its shield still reports as usual.
  After the objects change,
  the field returns once the cursor rests for a moment, and it is not shown
  while a mouse button is held.

The 3D view shows the same readout under every tool, but not while you drag
the camera. In Legacy the status bar's context pane shows it; in Modern the
message segment of the status strip shows it.

Space maps show a dark canvas with the map extent, a world grid and
object markers. Fit uses the whole extent even when objects occupy only
a small part of the map.

### 3D View

Select **3D View** to inspect textured terrain, baked lighting and object
markers. The passability overlay can also be shown there.

- Left-drag to orbit.
- Middle-drag or `Shift`+left-drag to pan.
- Use the wheel to zoom.
- Press `R` while the 3D view has focus to reset its navigation camera.

Use the 2D view for terrain and object editing gestures.
The 3D view requires desktop OpenGL 3.3. If it can't start, the tab reports
the problem and the 2D map remains available.

### Game camera

**View > Camera > Game camera**, the **Game camera** chip, or holding
`Space` in a 3D view shows the game's opening camera at the current target:
on land pitch 55 at distance 460, on space maps pitch 50 at distance 1900.
These are the game's values for a fully zoomed-out camera and the distance
of an opening camera (E8, E9). They come from `TACTICALCAMERAS.XML` in the
game data, or from the built-in FoC values when no game data is loaded. The
view keeps the editor's projection (55 degrees across the pane). Release
`Space`, or choose **Perspective**, to return to the earlier pose.
**Overhead** puts the earlier pose back, then shows the map from overhead. The Game camera only changes the view. It never changes the map's
stored camera or any setting.

### Tactical preview

**View > Camera > Tactical preview** shows the 3D view through the game's
tactical camera, with the game's limits applied. The command palette lists
it too. It has no shortcut. The preview starts at the current target and
yaw, zoomed fully out, and switches to the 3D tab. Only an opening camera
starts at yaw 0. The status line
gives the distance, the pitch and how much of the view lies inside the
playable bounds. It says "no playable bounds" when the map stores none,
and "no view footprint" with the reason when the view cannot be cut at
z = 0 (for example when it reaches the horizon).

The camera follows `TACTICALCAMERAS.XML` (E8, OBSERVED), or the built-in
FoC values when there is no game data or the file cannot be read. The
status line then ends with the reason, for example "(built-in camera
values: no game data)", as C12 does. Changing the game data while the
preview is on poses the camera again and repeats the status line.

- **Wheel**: each notch zooms by the game's `Distance_Per_Mouse_Unit`.
  Zooming stops at either end. On land the distance runs from 170 to 460
  and the pitch follows it, from 27 degrees zoomed in to 55 zoomed out.
  Between the spline's points the values are interpolated in straight
  lines (THEORY). On
  space maps the distance runs from 200 to 1900 at pitch 50. Partial wheel
  steps add up.
- **Pan**: right-drag, and the arrow keys, move the target. On land the
  target stays on the terrain, kept at least `Min_Height_Above_Terrain`
  above it (THEORY: not tested in game).
- **Yaw**: an orbit drag and `Ctrl`+Left or Right turn the camera. You cannot
  change the pitch: a vertical orbit drag and `Ctrl`+Up or Down do nothing.
- **Projection**: the game keeps a vertical view angle of 42.65 degrees. A
  wider pane shows more to the sides, not less above and below.
- `Alt`+wheel under the height, texture and passability tools still changes
  the brush and does not zoom.

While the preview is on, the 2D map outlines the visible area in yellow, and
in Modern the minimap draws the same outline instead of its usual view
shape. The outline is where the view meets the plane z = 0, as the game's
minimap draws it. It updates with each step, terrain edit, resize and
change of game data. It has no Layers row because it belongs to the
preview. A click on the minimap or an `Alt`+middle-click in 2D moves the
preview there and keeps it on.

The preview ends, and the camera returns to the pose it had before, when you
press `Esc` in a 3D view or the 2D map (an erosion or auto-paint preview
ends first), choose **Tactical preview** again or **Perspective**, switch
the interface or the 3D renderer, or turn on **Look Through Camera (3D)**. **Overhead**, **Game camera** and
**Home** end it the same way, then show their own camera. Switching the map
ends it without restoring: the new map's camera applies. When another
command moves the camera, for example the backdrop helper's **Preview from
game camera** or resetting the 3D camera, the preview ends and that
command's camera stays. The backdrop helper's **Cancel** then returns the
camera to the pose it had before the preview. Holding `Space`
does nothing while the preview is on.

The preview only changes the view. It never changes the map, the undo
history, the map's stored camera or any setting.

### Opening cameras and C12

**View > Camera > Opening camera** lists the map's starts. Choose one to see
its opening camera in the tactical preview. **Next opening camera** steps
through them in order, continuing from the last one shown. The status
line gives the start, the distance and pitch, how certain the placement
is, and how much of the view lies inside the playable bounds, with the
built-in values' reason as above. Once you zoom, pan, turn or re-centre the
preview, the menu no longer marks that start.

The opening camera follows E9, OBSERVED in game on FoC skirmish maps: it
centres on the team's last `Team_NN_Spawn_Point_Marker` in the map's object
order (not the highest id or the largest x), at yaw 0 looking toward +y,
zoomed fully out: land 460 at pitch 55, space 1900 at pitch 50. A start is a
team's `Team_NN_Base_Position_Marker`; on an EaW-layout map (one with no
`Team_NN_Base_Position_Marker`) it is an owner: on space each skirmish
starbase's owner, on land each owner of a `Player_0_Spawn_Point_Marker` or of
a faction reinforcement point (`Reinforcement_Point_Rebel`, `_Empire` or
`_Underworld`, plain or PlusN). Every shipped EaW land skirmish map places
one of each per side, and no Galactic Conquest or story land map places
either; faction-owned build pads do not make a start (they lie on GC maps,
and Pirates own some). With the game data's faction list the owner named
Neutral makes no start. Markers are matched by type, so the list works
without the game data or the catalogue.

A team with no spawn marker gets no starting units, and its opening camera is
the map's stored camera target, at yaw 0 and zoomed fully out (OBSERVED in game
on a FoC land skirmish, E9 a). A team whose `Team_NN_Spawn_Point_Marker`s are
all owned by a faction rather than Neutral is treated the same: OBSERVED
whichever faction owns them (E2 a owned them by Empire on a Rebel team, and
in-game session 1 by the player's own faction); the label says so. The editor counts a
spawn marker only when it is Neutral, so a team with some Neutral ones opens at
its last Neutral one. In-game session 3 saw this in one layout (an Empire
marker first in file order and two Neutral after it: the starting units and
the camera at the last Neutral one); other layouts were not run, so the menu
marks the mixed case THEORY. The menu lists
it as "map camera (no spawn marker)" or "map camera (no Neutral spawn
marker)". Owners are judged only once the game data's faction list is
loaded; without it every spawn marker counts.

These cases were not tested in game, so the menu marks them THEORY and the
status line says why:

- a team with no usable spawn marker on a map with no stored camera uses its
  base-position marker;
- the map-camera opening on a space map (E9 a was run on land);
- an EaW-layout start with no `Player_0_Spawn_Point_Marker` of its owner on
  a map with no stored camera uses its starbase, or on land its faction
  reinforcement point (else its first Player_0 marker);
- a campaign map (one with an `Attacker Entry Position` or a `Defending
  Forces Position`).

A team with spawn markers but no base-position marker is not a start.

On the EaW layout a start opens at the last `Player_0_Spawn_Point_Marker`
its owner owns, in file order. On space the camera there is OBSERVED (in-game
session 2, E9 b: on EaW space Hoth the Rebel player opened at its Player_0
marker, not at the last of its seven markers). On land it is partly OBSERVED:
the starting units arrive at the owner's last Player_0 marker (E2 c: the
Empire AI's units came at the last Empire-owned one), but a human player's
camera there was not seen, so the camera placement is THEORY, carried over
from E9 b. A faction-owned `Player_1`..`Player_7` marker or one with no owner
belongs to no start. A start whose owner owns no Player_0 marker opens at the
map's stored camera target, and its player gets no starting units (OBSERVED
on EaW land skirmish, E2 c: with both Rebel markers Neutral, or the Rebel
Player_0 marker owned by Empire, the Rebel player held its base, pads and
reinforcement point but got no units, and the camera opened at the stored
target; and on EaW space skirmish, in-game session 3: with the Rebel
Player_0 marker deleted on Hoth, the Rebel station came with no fleet and the
camera opened at the stored target); the menu lists it as "map camera (no
Player_0 spawn marker)". With
no stored camera it opens at the start object (THEORY). Player_0 markers
whose positions are not finite (a corrupt record) count as none, and that
case is THEORY: it was never tested in game.

Check map's rule **C12** warns about each start whose opening view lies less
than half inside the playable bounds. For a team with no usable spawn marker,
or an EaW-layout start whose owner owns no Player_0 marker, it also adds an
info finding: the team (player) gets no starting units. It is OBSERVED on a
FoC land skirmish for a team with no spawn marker (E9 a) and for spawn
markers owned by any faction, the team's own included (E2 a and in-game
session 1), OBSERVED on EaW land and space skirmishes for the EaW layout
(E2 c, in-game session 3), and THEORY for a team on space and on a campaign
map; the finding says which. It
measures a 16:9 view, since the
player's screen size varies (THEORY). The warning gives the share, the
distance and the pitch. C12 uses the loaded game's camera values. Without
game data it uses the built-in FoC values and says so in the message.
Changing the game folder marks the findings stale. C12 is silent on a map
with no starts (C5 reports those). It reports "Skipped" when the map has no
playable bounds or when a view cannot be computed.

### Grid and compass

**View > Grid** draws lines over land maps in 2D and on the 3D terrain:
**Cell** every vertex (20 units), **Patch** every 16 cells, or **Custom**
every **Custom grid...** units. **Off** hides it. In 3D the grid follows
the ground; on a large map the 3D step doubles until the lines fit, and the
**Grid** row's tooltip names the step used. The 3D grid is rebuilt a moment
after an edit, never during a stroke. Grids are not drawn on space maps.

**View > Compass** shows +x and +y arrows in the 3D views' bottom-left
corner. Neither the grid nor the compass appears in previews or cinematic
captures.

### Reference image

**View > Reference image > Reference image...** loads a PNG (at most
8192 x 8192 pixels in all: a longer, narrower image of the same area is
accepted) and places it over the whole map at half opacity. It is
drawn under the objects and analysis overlays in 2D and draped on the
terrain in 3D. The placement is recorded in the map's sidecar file, never
in the map, with the image's full path, and is one Undo step like other
sidecar changes (see [The map sidecar file](#the-map-sidecar-file)).

- **Place reference image...** sets the centre (x, y), scale (world units
  per pixel), rotation (degrees, counter-clockwise) and opacity.
- **Fit reference image to map** centres it and makes it as large as fits.
- **Lock reference image** freezes the placement until you unlock it.
- **Remove reference image** forgets it.

The **Reference image** layer row shows or hides it. Shift Map and Rotate
Map move it with the map. When the file is missing the placement is kept
and the status bar says so once.

### Layers

In Modern the rows below are the right panel's **Layers** tab. The 3D view's
own layers, from Objects to AI Zones, are also in the **Layers** drop-down
beside the camera chips at the view's top right, a checkable menu.

The **Layers** dock has visibility checkboxes and opacity sliders for:

- **Height**.
- **Baked light**.
- **Texture layer**.
- **Passability**.
- **Objects**.
- **Decals**.
- **Tracks**.
- **AI Zones**.
- **Protect regions** (land maps; on by default, a checkbox only): the
  protect regions' outlines (see [Protect regions](#protect-regions)).
- **Slope heat map** (land maps): each vertex's slope, described below.
- **Footprints** (land maps): each object's obstacle rectangle, described below.
- **Openness (chokes)** (land maps): how far each spot is from the nearest
  obstacle, described below.
- **Symmetry differences** (land maps): where the map breaks the live mirror,
  described below.
- **Object ranges**: shield and weapon range rings of placed objects, in
  the 2D map and the Direct3D 9 view (the OpenGL 3D view does not draw
  them). **Selection only** limits them to the
  selected objects. Types whose range cannot be read without game data have
  no ring, and the status bar counts them once per map.
- **Reference image** (land maps): the reference image, described above.
- **Arrival guide lines** (space maps; off by default, a checkbox only): the
  lines from each spawn and entry point to the playable centre, described
  under the Gameplay panel. On land maps the row is disabled ("Space maps
  only").
- **Reinforcement zones** (off by default, a checkbox only): drop rings round
  reinforcement points on land and no-arrival circles round stations and
  merchant docks on space, in the 2D map and both 3D views, described under
  the Gameplay panel.

**Elevation colours** adds a height colour ramp to the 2D terrain.
The texture legend associates slot colours with texture names.
The passability legend explains its colours; unknown values appear magenta.
Each code's row also names the unit classes it blocks (infantry, vehicles,
hover) by the measured passability matrix. Air units were not measured, and
code 0x4 (Obstacle) is unresolved as a painted code. The 3D Passability
overlay draws the cells objects occupy at runtime as Obstacle; those are not
painted codes. Modern's **Layers** tab shows the same legend below its layer
controls.

The **Slope heat map** layer is off by default and is a checkbox only. When you turn
it on, TED-Edit computes it in the background and the status bar reports how
many vertices are Steep and how many a Reset would change. It shows, in the
2D map at 60% opacity and in the 3D view at 50%:

- each vertex's slope, green on flat ground, yellow at the Reset rule's
  threshold (about 16.3 degrees) and red at 45 degrees and steeper;
- a white contour along the Reset rule's Steep boundary;
- magenta marks on the vertices whose code a whole-map **Reset Passability**
  would change, the two-cell border included. The marks are a preview; the
  layer never changes the map.

After a height or passability edit the layer recomputes once, a moment after
the last change, and not while a brush stroke is in progress. Opening another
map clears it.

In the 3D view this layer, the Footprints, Openness, Symmetry differences
and checkpoint differences layers and the auto-paint preview lie on the
terrain the view draws, on maps of every size. On a map of more than 32,768
cells the 3D view colours blocks of cells (3 x 3 on a 513 x 513 map); the 2D
map still shows every vertex.

The **Footprints** layer is also off by default and a checkbox only. It
fills each object's full obstacle rectangle (Obstacle_Width and the other
sizes, or the model's collision box) in its owner's colour, at 50% opacity
in the 2D map and 45% in the 3D view. Twelve owner colours repeat for higher
owners, and objects without an owner are grey. Where two objects overlap,
the later one in the object list shows. The rectangles are not yet trimmed
to the collision mesh, so they can be larger than what blocks units in game;
the layer's tooltip says so. The 3D Passability overlay's runtime Obstacle
cells are separate and unchanged.

TED-Edit computes the layer in the background from the footprints it has
already read. Types still being read show nothing at first: the status bar
counts them, and the layer recomputes when they arrive. Types whose model or
sizes could not be read show nothing and stay in that count. The selected
objects' cells are outlined in yellow, in 2D and 3D; changing the selection
updates only the outlines. After an object or height edit the layer
recomputes once, and not during a drag or stroke.

The **Openness (chokes)** layer is off by default. It colours each vertex a
unit of the chosen class can cross by its distance, in world units, to the
nearest obstacle: red within 60 units (a narrow passage), then orange, yellow
and green from 400 units on. An obstacle is any of:

- a passability code the class cannot cross, by the measured passability
  matrix (the same one the legend and the Balance report use);
- an object's obstacle footprint (the rectangles the Footprints layer shows);
- the area outside the playable bounds.

Choose the class with **Openness class** under the layer's checkbox:
Ground infantry, Ground vehicle (the default) or Hover. Hidden objects count, as they do
in game. TED-Edit computes the layer in the background; the status bar
reports how many crossable vertices lie within 60 units of an obstacle, and
how many object types are still being read (they count once they arrive) or
could not be read (an obstacle whose model or sizes are unreadable). Those
types are not counted as obstacles, so the layer may show more room than
the game has; switching game or reloading the catalogue reads them again.
The layer shows at 60% opacity in the 2D map and 50% in the 3D view, and
recomputes once after a height, passability, object or bounds edit, not
during a stroke or drag.

The **Symmetry differences** layer compares the map with its image under the
live mirror mode (**Mirror** in the Tools settings; see [Live mirror](#live-mirror)). With the
mirror Off it is disabled, and its tooltip says so. It marks:

- orange: vertices whose height differs from their mirror image by more than
  the **Symmetry height tolerance** (2 raw height steps by default);
- cyan: vertices whose texture slot differs;
- magenta: vertices that differ in both;
- red rings: objects with no counterpart of the same type within the
  **Symmetry tolerance** (20 units by default) of their mirror image. A
  `Team_NN` object matches any team's, because Mirror Map Half renumbers
  teams; an object on the mirror axis matches itself. Hidden objects count.
  Without the game data a type has no name, so TED-Edit cannot tell a
  `Team_NN` type from another: such an object with something at its mirror
  image is not compared (the status bar counts it) rather than marked.

Both tolerances are on the Check map settings (see Check map, rule C11).
The status bar reports the counts. The layer recomputes once after a height,
texture or object edit, and when the mirror mode or a tolerance changes.

Both layers clear when you switch game or profile and recompute once the
new game's data arrives; a result read under another game is never shown.
On a map whose object list cannot be read (and, for Openness, whose
playable bounds cannot be read) both layers are disabled and show nothing:
the status bar and the checkbox's tooltip say why, rather than drawing a
map with no objects.

Decal, track and zone overlays start hidden. Unreadable layers are disabled;
their tooltips explain why, while other readable parts of the map still show.

Use **View** to show or hide the application's docks.

### Budget readout

The status bar's budget segment counts what the map holds: objects, decals,
AI zones, tracks (space maps leave out zones and tracks) and lights, for
example `1,204 objects, 12 decals, 40 zones, 18 tracks, 96 lights`. Hidden
objects count. Lights are the lights in the placed objects' models, so they
are known only once the object models are loaded:

- `?` means the count is unknown: the list is unreadable, or no models are
  loaded yet for the lights; the tooltip says why.
- `+` means a lower bound: some types' models are not loaded yet.
- `!` means the count is above the largest one in any shipped map.

The tooltip shows each count against that reference, the largest count in
any of the 269 FoC maps (5,957 objects, 65 decals, 183 AI zones, 231 tracks)
and 2,060 lights (a FoC Galactic Conquest map). A `!` is a warning sign, not
a known failure.

Objects were measured in game on a FoC land skirmish (E7): maps of 6,000 to
96,000 objects all loaded and played. Control came after about 11 s up to
24,000 objects, 53 s at 48,000 and about 5 min at 96,000. The objects row
says so, and from 40,000 objects the tooltip adds a load-time advisory. The
threshold is an estimate between the measured 24,000 (about 11 s) and 48,000
(53 s). The other kinds, space maps and EaW were not measured (THEORY). The readout
updates once after an edit, never during a stroke or drag. In Legacy the
object count is its own pane (`N Objects`) and the other counts follow the
render statistics in the first pane, with the same marks and tooltip.

### Measure

The **Measure** tool (`M`, the Measure button in the **Tools** dock, or the
Measure entry on the Modern rail) measures over the terrain in the 2D map or
the 3D view. Click points to build a line. The status bar shows, in total and
for the last segment (the segment table in Tool Details, or under the Measure
button in Legacy, lists every segment and the total):

- the horizontal length in units and cells;
- the draped length over the terrain;
- the rise and the grade;
- the steepest slope along the line.

The line follows the ground in the 3D view. `Backspace` removes the last
point and `Esc` (or **Clear**) clears the line. Measuring never changes the
map. Switching tool or map clears it. Measure needs terrain heights, so
it is off on space maps; the Objects **Ruler** mode, which is unchanged,
measures there.

## Terrain tools

Choose a brush in the **Tools** dock, then left-drag across **2D Map**.
Terrain brushes are available on land maps with readable terrain.

The height brushes are:

- **Raise**: raise terrain under the brush.
- **Lower**: lower terrain under the brush.
- **Smooth**: smooth terrain heights.
- **Flatten**: flatten terrain under the brush.
- **Set height**: use the **Target height** value.
- **Noise**: add height noise using **Noise seed**.
- **Terrace**: snap terrain under the brush to level steps.

Set **Shape** to `circle` or `square` and adjust **Radius** in world units.
The `[` and `]` keys make the brush smaller and larger.

**Strength** controls the brush amount. **Falloff** offers `smooth`,
`linear`, `constant` and `spherical` profiles for the brush influence.
**Target height** is enabled for Set height; **Noise seed** is enabled for Noise.

**Flatten to** is `Press point`, the ground where the stroke starts, or
`Pick from selection`, the average ground under the selected objects. With no
selection, the stroke is refused and the status bar says why.

**Stop at the water table** (Lower) stops lowering at the map's water table,
and the vertices it brings there get Water passability. It is disabled when
the map has no water table.

#### Brush presets

**Tools > Brush presets > Save brush preset...** saves the active tool
family's brush (height, texture or passability) under a name: its shape,
radius, strength and falloff, and the filters that mean the same on every
map (the [mask filters](#mask-filters)' height and slope ranges,
passability codes and **Invert**). Slot and zone filters are per map and
are not saved. Saving an existing name asks before replacing it. **Delete brush preset...** removes one.

Presets live in `brush_presets.json` in your user library, beside the
prefab library, and are shared by every map and window. Each family shows a
**Presets** group with a **Preset** choice once it has a preset; choosing
one applies every value at once, or none when one of them is refused (for
example a passability code this game does not know). The file is read once
the window shows and after each save. A file that cannot be read, or that a
newer TED-Edit wrote, is never rewritten: saving is disabled and says why.

#### Alt keys under the brushes

Under the height, texture and passability tools, in 2D and 3D:

- **Alt+click** picks the value under the cursor into the tool: the ground
  height into **Target height** (Set height uses it; the tool you are on is
  kept), the texture slot, or the passability code. It never edits the
  map, never adds a polygon corner and never moves the camera.
- **Alt+wheel** changes **Strength** by 25 % a notch, and **Alt+Shift+wheel**
  the brush size. The view never zooms. Passability has no strength, so
  Alt+wheel there only says so.
- **Alt+middle-click** centres the 2D view on the cursor.

Alt+click no longer centres the 2D view under these tools: use
Alt+middle-click. Every other tool keeps its Alt keys. Releasing Alt after
an Alt+wheel leaves the menu bar alone; a bare Alt press and release still
opens the menus.

#### Brush image

**File > Import > Brush image...** loads a greyscale PNG (8- or 16-bit, or
an RGB PNG whose channels are equal and opaque) as the height brushes'
image. White raises (or lowers) at full strength and black not at all. The
image is read on a worker and kept at most 256 pixels per side. A
**Brush image** group then appears with the height brushes:

- **Use brush image** stamps the image instead of the brush **Shape** and
  **Falloff**. The image fills a square whose half side is the **Radius**,
  and the stamp is multiplied by **Strength**.
- **Image angle** turns the image counter-clockwise, in degrees.
- **One stamp per click** makes a click stamp the image once. Dragging and
  holding add nothing more, which makes a height stamp tool.

The brush outline shows the turned square. The image is kept for this
session only and is not saved in the settings. Loading another image
replaces it.

### Terrace

**Terrace** moves terrain under the brush toward evenly spaced levels.

- **Terrace step** is the height between levels, in world units.
- **Jitter** moves each level by up to half this fraction of a step. The
  levels come from **Terrace seed**, so every stroke with the same seed uses
  the same levels. **Re-roll** picks a new seed.
- **Corner** is 0 for sharp steps; toward 1 the outer part of each step slopes
  back toward the terrain.

Each stroke is one undo entry labelled Terrace.

### Mask filters

The **Mask** group limits which vertices a brush, shape or fill may change.
Height tools (with Ramp and Plateau), texture tools and passability tools
each keep their own mask.

- **Height at least** and **Height at most**, in world units (empty is off).
- **Slope at least** and **Slope at most**, in degrees (0 and 90 are off).
- **Texture slots**, **Passability** and **AI zones**: tick the values to
  allow; none ticked allows any.
- **Mask polygon**: only vertices inside the polygon. **Draw mask polygon**
  takes the Protect tool's gesture without leaving the brush: click three or
  more corners or `Shift`+drag a lasso, then press `Enter` or double-click
  (`Esc`, or choosing a tool, cancels and keeps the old polygon).
  **Clear mask polygon** removes it. The group shows its corner count, and
  the polygon is outlined in blue dots in the 2D map and the 3D view while a
  tool of its family is chosen.
- **Invert mask** changes only the vertices the mask refuses.

The filters combine: a vertex must pass every one that is set, and Invert
flips the result. While a mask is active, the vertices under the brush it
refuses are drawn as grey dots in the 2D map and the 3D view. A stroke that
changes nothing makes no undo entry.

Mask filters are settings of this session, not part of the map: they are not
saved with it and Undo does not change them. The mask polygon belongs to the
map it was drawn on: opening another map clears it, and so do **Shift map**
and **Rotate map**, which move the ground under it (the status bar says so).
**Resize map** and a height map load keep its coordinates, as they keep the
protect regions'.

### Protect regions

A protect region is an area no brush, shape, fill or paint can change.
Choose **Protect** (after Plateau in the Tools dock; in Modern, an operation
of the Height entry), then click three or more corners or `Shift`+drag a
lasso, and press `Enter` or double-click. Each region is one undo entry.

The regions are listed under **Protect regions** in the Layers dock (Modern:
the Layers panel), with **Draw**, **Delete** and **Delete all**. Their
outlines are drawn in orange in the 2D map and the 3D view while the
**Protect regions** layer is shown. Mirror images never fall inside a region.
Regions are saved in the map's sidecar file (see
[The map sidecar file](#the-map-sidecar-file)).

### Round heights

**Round heights...** rounds terrain heights to the **Round to** grid, over
the whole map or inside the pending Plateau polygon (**Round**). It asks first
with the number of vertices it will change, follows the height [mask filters](#mask-filters) and the
protect regions, and is one undo entry.

### Ramp and Plateau

**Ramp** and **Plateau** shape terrain in one step instead of a stroke. In
Legacy they are buttons in the **Tools** dock. In Modern they are operations
of the Height entry. They work in the 2D map and the 3D view on editable land
maps. Space maps have no heights, so the tools are disabled there.

Both tools work the same way:

1. Click the points. A preview outline appears and the map is not changed.
2. Press `Enter`, double-click or choose **Apply** to apply the shape. It is
   one undo entry.
3. `Backspace` removes the last point. `Esc` or **Cancel** abandons the shape.

Switching tool, map or interface also cancels a pending shape. Objects
standing on changed terrain are reseated, as they are after a brush stroke.

**Ramp** takes two clicks, the start and the end. Drag either end's yellow
handle to move it.

- **Width** and **Side falloff** set its footprint.
- **Profile** is `Linear` or `S-curve`.
- **End heights** is `From terrain`, which uses the ground under each click,
  or `Typed`, which uses **Start height** and **End height**.
- **Keep walkable** is off by default. `Warn` marks in red the vertices that
  the editor's Reset slope rule would make Steep. `Lengthen` moves the lower
  end out until none are Steep. If no length up to four times the drawn one
  works, the status bar reports it.

**Plateau** fills an area with a level top.

- Click three or more corners, or `Shift`+drag to draw a lasso.
- **Target** `Pick` uses the ground under the first corner. `Ctrl`+click
  anywhere to pick another height. `Typed` uses **Target height**.
  `Pick from selection` uses the average ground under the selected objects.
- **Tiers** snaps the target to the nearest multiple of its step; 0 is off.
- **Border falloff** blends the edge into the terrain around it.
- **Mode** is `Raise and lower`, `Raise only` or `Lower only`.

**Update passability** sets Clear or Steep inside the changed area by the
editor's Reset slope rule. It changes only Clear and Steep cells and leaves
every other passability code alone.

### Paths

A path is a curve you keep with the map and apply as a road, a river, a
carved track or a cliff. Choose **Path** (after Protect in the Tools dock; in
Modern, an operation of the Height entry). It works in the 2D map and the 3D
view on editable land maps.

**Drawing and storing.** Click points on the terrain. The curve runs through
every point, with dashed edges showing the recipe's width; nothing on the map
changes yet. **Add** stores the points as a path in the **Paths** list, named
`Path 1`, `Path 2` and so on. **Apply** on clicked points stores and applies
them in one step. `Backspace` removes the last point; `Esc` drops the clicked
points.

**The list.** Selecting a path shows its points and loads its recipe into the
settings. Double-click a row (or press `F2`) to rename it. **New** deselects
the path so the next clicks start a new one. **Delete** removes the path from
the list only: its applied terrain and track stay, and undoing its Apply
removes them.

**Editing points.** With a path selected, drag a point to move it, click to
add a point at the end, and `Ctrl`+click a point to remove it. A path keeps
at least two points. Each change is one undo entry. Editing points or
settings never changes the terrain by itself: only **Apply** does.

**Apply.** Press `Enter` or choose **Apply**. The whole apply is one undo
entry: the terrain, the texture, the passability, the reseated objects, the
path's track and its record. Objects standing in the changed area keep their
height above the ground. [Protect regions](#protect-regions) apply; the brush masks and live
mirror do not.

**Applying again.** Each apply remembers what it changed. Applying the path
again first puts back the terrain it changed, wherever nobody has edited it
since, and then applies the current recipe, so the same recipe twice gives the
same terrain and a path never carves twice. Vertices edited since the last
apply keep their edits, plane by plane (a texture painted over the road keeps
its texture, while its heights still follow the new apply). When there are
such vertices, TED-Edit asks first and names how many; **No** changes
nothing. A protect region drawn later also keeps its vertices. If the apply
would write a texture slot that is locked, including putting back a slot the
last apply painted over, nothing is changed and the status bar names the slot.

A path whose last apply record TED-Edit cannot read, is missing one of the
heights, texture and passability (every record holds all three), or does not
fit the map's size, or whose recipe holds a value it
does not know (from a newer build, say), is listed as held. It is
kept exactly as written, and it cannot be applied. Being held is remembered:
the sidecar marks the path, so it stays held after a save, a reload, an
autosave recovery and Shift, Rotate or Resize Map (which leave a held path's
record alone), even if its record would now fit. Delete it to start over;
its terrain stays.

**The path's track.** A path with a track replaces its own track on each
apply, but only when it can prove the track is its own: the track at the
recorded position must have exactly the raw bytes the record holds, unknown
ones included, and no other track may have the same bytes. Otherwise the old
track is left in place, a new one is created, and the status bar says so.
That happens when the track was deleted, moved, retextured, duplicated or
changed in any byte, when an earlier track was deleted, and for a record
written before TED-Edit stored the raw bytes.

**The recipe.**

- **Preset** loads `Road`, `Dirt road`, `River`, `Path carve` or `Cliff`.
  Changing a setting afterwards shows `Custom`. A preset leaves the
  **Texture slot** and the **End height** alone, because they belong to the
  map.
- **Kind** is `Corridor` (a road, river or carve) or `Cliff`.
- **Width** is the bed's width, and **Bank falloff** blends it into the
  terrain beyond.
- **Grade**: `Flatten across` keeps the ground height along the path, with
  each cross-section flat. `Follow terrain` smooths that height along the path
  over **Smoothing** units. `Descend` runs from the ground at the first point
  down (or up) to **End height**.
- **Carve depth** cuts the bed below the grade; 0 is a road on the ground.
- **Paint texture** paints **Texture slot** over **Texture width**. A locked
  slot is refused.
- **Track** creates a `Road track` or a `River track` along the path, as wide
  as the bed. Its texture is the editor's default; change it with the Tracks
  tool.
- **Passability** is `Off`, `Water in the bed (0x20)` over the width, or
  `River rule (0x20 under the River track)`, the cells the river track rule
  marks (it needs a River track). Passability is written only when you choose
  it.

**Path carve** is the `Path carve` preset: a 40-unit cut with no texture and
no passability.

**Cliff.** A cliff raises one side of the path, **Raised side** `Left` or
`Right` of the direction from the first point to the last. The side rises by
**Height** over **Face width** (20 to 60 units: a near-vertical face), stays
at full height for **Top width**, then falls back to the terrain over **Bank
falloff**. A negative height lowers the side instead. **Impassable face
(0x100)** marks the face's vertices Impassable. A face's texture stretches
along its slope. A layer's **Tilt angle**, with its **Z angle** facing the
cliff, removes the stretch for faces facing that way; faces turned 90 degrees
from it stay stretched. This was checked in game with Z angle 0 (E13,
OBSERVED), and the game matches the D3D9 preview face for face; other Z
angles follow the same texgen formula but are THEORY in game, so paint the face with a tilted
layer (shipped rock layers mostly use 35 to 90 degrees) and check it there.

Paths are saved in the map's sidecar file (see
[The map sidecar file](#the-map-sidecar-file)).

### Height map import and export

The **Height Map** section in the **Tools** dock is available for editable land
maps when no brush stroke is active. **Min** and **Max** show the current terrain
range in world units, including unsaved brush edits. Set them before importing
or recomputing heights.

**Load...** reads a PNG's red channel: 0 maps to Min and 255 maps to Max, with
intermediate values scaled linearly. Use 8-bit channels and fully opaque pixels;
16-bit-per-channel images and any non-opaque alpha pixel are refused. Green and
blue do not affect imported heights. The image's bottom row maps to Y = 0.
Its top row maps to the highest Y row covered by the image.

Images need at least 2 rows and 2 columns. A different image size resizes the
map to the next `31 × patches + 1` vertex count on each axis, as in Petroglyph's
editor. The grid stays anchored at the origin. Uncovered vertices keep their
old height or the resize fill. Playable bounds stay unchanged. All passability
becomes Steep. Objects keep their height above the old ground. Undo restores
everything, including the old grid size. Images too large for the resize cap
are refused. An image that matches the grid keeps the existing passability.

**Recompute** rescales the existing terrain relief to the entered Min/Max range.
A flat source stays flat at Min; a Max below Min also collapses it to Min.
Load and Recompute each add one Undo entry. Objects follow the ground, retaining
their height above it. Existing baked lighting becomes stale; use
**Recompute lighting on save** to update it.

**Export PNG...** writes the current heights as an opaque, 8-bit grayscale RGB
PNG, with all three channels equal and the same top-to-bottom orientation as
import. It normalizes the current terrain range to 0–255; flat terrain exports
as zero. Export is lossy because the signed 16-bit terrain samples are reduced
to 8-bit pixels. The PNG does not store Min/Max, so keep those world-height
values if you intend to import it later.

#### 16-bit height maps (File > Import and Export)

**File > Import > Height map (16-bit PNG or R16)...** reads a 16-bit or
8-bit greyscale PNG, an RGB PNG whose three channels are equal and opaque,
or a raw R16 file (`.r16` or `.raw`: little-endian 16-bit samples, no
header). The file is read on a worker. A dialog then shows its size, bit
depth and sample range and asks for:

- **Min** and **Max**, in world units: the file's lowest sample becomes
  Min and its highest becomes Max, with the rest scaled linearly between.
  They start at the map's current range.
- **Target**: `Whole map`, or `Plateau polygon` to stretch the image over
  the pending Plateau polygon's box and write only inside it. Draw the
  polygon with **Plateau** first; it is read when you choose the command.
- **R16 width** for an R16 file that is not square. OK stays disabled
  while the width does not divide the sample count.

In the import dialogs (height map, mask and region), OK stays disabled
while a number box holds text that is not a complete number inside its
range; the dialog names the box and the range. Leaving the box or
pressing Enter keeps what you typed rather than putting the old value
back. Numbers use a dot for decimals whatever the system language. The
arrow keys and the mouse wheel step from the number shown, into the
range when it is outside.

The image is resampled to the map's grid; the map is never resized (the
8-bit **Load...** above still resizes). The import honours the height mask
filters and [protect regions](#protect-regions), keeps objects at their height above the ground
and is one undo entry. Heights that would leave the map's 16-bit range are
refused, never clamped.

**File > Export > Height map as 16-bit PNG...** and **Height map as R16...**
write the heights stretched from their own range to 0–65535. The status
bar gives the Min and Max to type on import to restore the heights
exactly; the import dialog's default Min and Max are the map's own range,
so a file exported from this map comes back exactly with the defaults. The
heights are read when you choose the command: an edit made while the save
dialog is open is not in the file. The file name must already end with
`.png`, or `.r16` or `.raw`; TED-Edit never appends a suffix and never
writes over a map's sidecar name. The file is written on a worker, in full
or not at all.

In-game check (observed 2026-10-12, unattended scripted run): a copy of shipped
`_MP_LAND_RYLOTH` with a concentric-ridge PNG loaded at Min 0 and Max 300, with
lighting recomputed on save, listed in FoC's land skirmish list, loaded and
played. The tactical minimap showed the imported ridge bands, and units and
props stood on the new ground.

### Texture painting

Choose **Paint texture**, select a **Texture slot**, then paint the map.
The selector shows named slots and their texture names.
Maps can use texture slots from 0 to 63.

To assign a texture to an empty slot, use the settings dock's
**Layer materials** panel first. You can then paint with that slot.

Changing a slot's colour texture also sets its bump texture, as Petroglyph's
texture picker does. Once game data has loaded, TED-Edit looks for a texture
named after the colour texture plus `_b`, `_bc` or `_bump`, in that order,
and uses the first one that exists. If none exists, the slot keeps its
current bump texture. Before game data loads, TED-Edit uses the colour name
plus `_b`.

The 2D texture layer uses slot colours. Inspect the actual game textures
in the 3D view.

#### Sample and Fill

The texture tool's **Mode** is `Draw`, `Sample`, `Fill` or `Polygon`.

- **Sample** picks the slot under a click as the **Texture slot** and returns
  to `Draw`.
- **Fill** floods the clicked cell's slot region (cells joined by an edge,
  not a corner) with the selected slot. It is one undo entry.

Both refuse a locked slot. Fill honours the texture [mask filters](#mask-filters), live
mirror (each mirrored click seeds the fill too) and protect regions.

#### Texture mask import

**File > Import > Texture or passability mask...** reads a greyscale PNG,
stretches it over the whole map and writes every vertex whose value reaches
the **Threshold (%)** (a percentage of white). Choose **Texture slot** and one
of the map's named slots. The write is the polygon fill's: it refuses a
locked slot and honours the texture mask filters and protect regions. It is
one undo entry.

#### Polygon fill

In `Polygon` mode, click three or more corners, or `Shift`+drag a lasso, then
press `Enter`, double-click or choose **Apply** to paint every vertex inside
the outline with the selected slot. `Backspace` removes the last corner and
`Esc` or **Cancel** abandons the polygon, as for Plateau. The fill is one
undo entry. It honours a locked slot, the texture mask filters, [live mirror](#live-mirror)
and protect regions. Polygon fill works in the 2D map and the 3D view.

#### Slot tools

Under the slot materials (Legacy: **Settings > Layer materials**; Modern:
the Texture entry's **Material Settings**), the **Slot usage** table lists
how many vertices use each slot, and the slot tools work on whole slots:

- **Replace slot** paints every vertex of **Replace slot** with **With slot**.
- **Swap slots** trades the vertices of the two slots. Each slot keeps its
  material; only the painted cells move. Both slots must have a texture name.
- **Where** is `Whole map`, or `Polygon` for only the inside of the pending
  Polygon-mode outline (with its live-mirror images). Draw the outline in
  Paint texture's Polygon mode first.
- **Clear unused slots...** lists the named slots that no vertex uses and,
  after you confirm, empties their texture names. Their bump textures and
  every painted cell are unchanged. Locked slots are skipped.

Each command is one undo entry. Replace and Swap honour [protect regions](#protect-regions) and
locked slots, but not the texture mask filters, which belong to the brushes
and fills. The status bar reports the vertices changed, or why nothing was.

#### Thumbnails and search

Once game data has loaded, the slot picker's list shows each slot's texture
as a small thumbnail beside its colour swatch. The **Layer slot** list in
**Settings > Layer materials** shows them too. The three quick-pick slot
buttons keep their colours. A slot shows its colour swatch alone until its
thumbnail is ready, and again after its texture name changes, until the new
texture's thumbnail is ready. Switching the game folder clears the thumbnails
until the new game's are ready.

In Modern, type into the slot picker to search: it matches any part of the
slot's number or texture name. In Legacy, type into **Find slot** under
**Texture slot** in the Tools dock: it lists the same matches, and choosing
one (or pressing `Enter` for the first) selects that slot.

### Material sets (.tem)

On editable land maps, open **Settings > Layer materials** and choose
**Material Set Save...** or **Material Set Load...**. The file dialogs use
**Material Files (*.tem)**. Save exports the current preview, including
unsaved material edits.

A `.tem` contains the map's whole 64-slot layer material list. Load replaces
every slot without remapping painted cells. Existing painted cells keep their
slot numbers and display the imported materials at those slots. Layer names
and the texture selector refresh after Load, Undo and Redo.

Load adds one undo entry and marks changed materials dirty. Save the map to
persist the replacement. Invalid material sets leave the preview and undo/redo
history untouched. These commands are disabled on space and read-only maps.

### Passability painting

Choose **Paint passability**, select a **Passability code**, then paint.
Turn on the Passability layer to inspect your changes.

Set **Mode** to `Polygon` to fill an outline with the code instead, as
texture Polygon fill does: click corners or `Shift`+drag a lasso, then
`Enter` or **Apply**. It honours the passability [mask filters](#mask-filters), live mirror
and protect regions, and is one undo entry.

**File > Import > Texture or passability mask...** with **Passability
code** writes one of the map's known codes where the PNG reaches the
threshold, as the texture mask import does, through the polygon fill. It
honours the passability mask filters and protect regions.

### Reset Passability and Convert Water

For editable land maps, **Tools > Reset Passability** replaces every passability
code, including painted codes. It asks for confirmation before applying the
reset. The slope rule computes terrain normals, encodes them with the editor's
normal table, then marks cells impassable (0x02) when the decoded normal's Z
component is below 0.96. Other cells become Clear (0x01). A two-cell border
around the map is always impassable.

**Tools > Reset Passability (slope codes only)**, just above it, applies the
same rule but changes only Clear (0x01) and Steep (0x02) cells. Water,
painted codes and every other code stay. It asks no confirmation, honours
protect regions and reports the cells changed and the protected vertices
kept. Turn on the **Slope heat map** layer first to see, in magenta, what a full Reset
would change.

**Tools > Convert Water** changes interior impassable cells (exactly 0x02)
inside the playable bounds to Water (0x20) when all four corner height samples
are at or below the water table. Cells with other codes stay unchanged. The
map must have readable water-table and playable-bounds settings.

Both commands are disabled during a brush stroke. Each changed result adds
one Undo entry and refreshes the passability preview. Heights, baked lighting
and objects stay unchanged. The status bar reports the number of changed
cells, or the reason a command was refused.

### Baked lighting

Height edits make the map's existing baked lighting stale.
**Recompute lighting on save** is available in both the File menu and
the Tools dock. Enable it to bake lighting when saving the map.

The option is automatically checked when lighting first becomes stale.
The save result in the status bar tells you whether lighting was recomputed,
left stale or unchanged.

### Generators: erosion and auto-paint

**Tools > Erosion...** and **Tools > Auto-paint...** (after **Place backdrop
or planet...**) open a window for each generator. The windows are modeless:
you can keep working in the map while one is open. Both need an editable
land map; on a space or read-only map the commands are disabled and say why.

Both windows work the same way:

1. Set the parameters and the **Scope**.
2. Turn on **Preview**. The generator runs in the background, with a
   progress bar and **Cancel**, and the map is not changed. The summary under
   the progress bar says how many vertices would change.
3. Choose **Apply** to commit what the preview shows. It is one undo entry.
   Apply stays disabled until a current preview has arrived, and when the
   preview changes nothing.

Apply commits exactly the preview you see, never a new computation.
Vertices inside protect regions, vertices the family's [mask filters](#mask-filters) refuse
and vertices outside the scope never change. Every number box must hold a
complete number in its range: while one does not, Preview and Apply are
disabled and the window shows the box and its range.

#### Erosion

Erosion wears the terrain down, as rock slides (thermal) or as water
carrying soil downhill (hydraulic). One Apply runs one pass, chosen by
**Kind**. To run both, apply one, then the other: that makes two undo
entries.

- **Kind** `Thermal` moves material downhill wherever the slope to a
  neighbour is steeper than **Talus angle** (0-89 degrees, default 35).
  **Iterations** is 1-1000 (default 50). The total height of the terrain it
  may change stays the same.
- **Kind** `Hydraulic` rains **Rain** world units of water on every vertex
  each iteration (0-100, default 1.0). The water dissolves soil in proportion
  to **Solubility** (0-1, default 0.1), flows downhill, half of it
  evaporates each iteration, and the soil settles where the water slows.
  **Iterations** is 1-2000 (default 100). Soil still carried over a
  protected or masked vertex when the pass ends is dropped, so the terrain
  near those vertices can end slightly lower.
- Nothing flows off the edge of the map.
- **Update passability (Clear and Steep only)** is off by default. When on,
  the changed area and the vertices around it get Clear or Steep by the
  editor's Reset slope rule (see **Reset Passability and Convert Water**);
  every other code stays. It is disabled on a map without passability.
- **Scope** is `Whole map` or `Plateau polygon`: the polygon of a pending
  Plateau (click its corners, or `Shift`+drag a lasso, with the Plateau tool,
  and leave it unapplied). The height mask filters and the protect regions
  apply as well.

The preview is drawn in the 2D map as a tint, red where the terrain is
lowered (cut) and blue where it is raised (fill). The 3D view shows the new
surface as an x-ray, coloured the same way, as Ramp and Plateau show
theirs. On maps larger than 256 x 256 vertices the 3D surface is sampled, so
small scattered changes can be missed there; the 2D tint shows every vertex.

**Apply** is one undo entry, **Erosion**, holding the heights, the
passability when **Update passability** is on, and the objects reseated on
the new ground (locked and hidden objects too, as after a brush stroke). The
status bar says `Erosion applied: <n> vertices, <m> objects reseated`.
**Undo** restores the map exactly as it was.

The window remembers its parameters between sessions.

#### Auto-paint

Auto-paint paints texture slots by rules: for example sand below a height,
grass above it and rock on steep slopes.

The rule table has one row per rule:

- **Texture**: a texture by name, from the map's named slots. Because rules
  name textures, a rule set works on any map that has those textures.
- **Height min** and **Height max**, in world units; empty is no limit.
- **Slope min** and **Slope max**, in degrees (0-90); empty is no limit.
  Slope max must be above 0.
- **Blend**, in world units (0-400, default 0). Across a band this wide on
  the rule's edge, a vertex takes the rule's texture with a chance that falls
  from 1 to 0, so the edge dithers instead of cutting sharply. A vertex holds
  one texture, so a blend is always a dither.

Under the table, **Selected rule's mask** limits the selected rule to
vertices with the ticked **Passability** codes and the ticked **On
textures** (the vertex's current texture); none ticked allows any.
**Invert** turns the mask around; with nothing ticked it does nothing. A
texture in the mask that the map does not have matches nothing.

- **Add** adds a rule on the texture tool's current slot. **Remove**, **Up**
  and **Down** edit the list. Rules lower in the list paint over earlier
  ones, and every rule is judged on the map as it was before Auto-paint.
- **Seed** (0-2147483647, default 1) fixes the blend's dither: the same
  rules and seed always give the same result. **Re-roll** picks a new seed.
- **Scope** is `Whole map` or `Fill texture polygon`: the pending polygon of
  Paint texture's Polygon mode. The texture mask filters and the protect
  regions apply as well.
- A rule whose texture has no slot on this map, or whose slot is locked, is
  refused with the rule's number. Vertices that hold a locked slot are never
  painted.

The preview is a tint in the 2D map and the 3D view, in each new slot's
colour where the texture changes. The summary gives the count per rule.
**Apply** is one undo entry, **Auto-paint**.

**Rule sets** keep the rules and the seed under a name. Choose a set under
**Rule set** to load it; **Save...** asks for a name (the loaded set's name
by default) and replaces a set of the same name; **Delete...** asks first.
Rule sets live in `paint_rules.json` in your user library, beside
`brush_presets.json`, and are shared by every map and window. The file is
read once the window shows and after each save. A file that cannot be read,
or that a newer TED-Edit wrote, is never rewritten: saving is disabled and
the window says why, but Preview and Apply still work. Sets that cannot be
read are kept in the file and not shown.

#### What ends a preview

A preview is view state: ending it never changes the map. These end it and
turn Preview off:

- `Esc` in the 2D map or the 3D view while a preview is shown. The first
  `Esc` ends every preview only; a pending Plateau or polygon stays until
  the next `Esc`. While nothing is shown yet (the preview is still being
  computed, waits for the stroke or the lasso, or failed), `Esc` does what
  it always does (it ends the lasso or cancels the pending Plateau) and
  Preview stays on.
- `Esc` in the window, its **Close** button or its title bar close: the
  window closes.
- **Cancel**, which also stops a running job at its next iteration.
- **Apply**.
- Opening another map, or switching interface (`Erosion preview ended
  (interface switch)`). The windows stay open.

A theme switch keeps the preview. Any change to the map (the first stamp of
a brush stroke, Undo, Redo, an object move, a protect region) or to the
parameters, the scope, its polygon or the mask filters clears the preview at
once. While Preview is on, it is computed again 0.3 s after the change,
after you release the stroke or finish the lasso.

#### Messages for erosion and auto-paint

A refusal of Preview or Apply, of a typed parameter, of a scope or of a
rule-set command appears in the status bar after `Erosion: ` or
`Auto-paint: `, and the window shows the reason alone. The other messages
below (the failed, refused, cancelled and ended reports, the seed, the saved
settings and the rule-set file) appear exactly as shown.

| Where | Message | What to do |
|---|---|---|
| Both | `Erosion and auto-paint are for editable land maps` | The commands are disabled on space and read-only maps. |
| Both | `Open an editable land map` | Open an editable land map. |
| Erosion | `Draw a Plateau with at least three corners first` | With the Plateau tool, click three corners (or `Shift`+drag), or choose Scope `Whole map`. |
| Auto-paint | `Draw a Fill texture polygon with at least three corners first` | With Paint texture in Polygon mode, click three corners, or choose Scope `Whole map`. |
| Both | `the scope must be one of Whole map, Plateau polygon` (erosion) or `Whole map, Fill texture polygon` (auto-paint) | Choose one of the listed scopes. |
| Erosion | `Iterations must be between 1 and 1000` (Thermal) or `1 and 2000` (Hydraulic) | Type a count in the range. |
| Erosion | `Talus angle must be between 0 and 89 degrees` | Type an angle in the range. |
| Erosion | `Rain must be between 0 and 100 world units per iteration` | Type a value in the range. |
| Erosion | `Solubility must be between 0 and 1` | Type a value in the range. |
| Both | `<box>: type a number from <min> to <max>` (`, or leave it empty for no limit` for a range cell) | Finish the number or correct it. |
| Auto-paint | `This map has no texture layers` | The map has no texture plane to paint. |
| Auto-paint | `Add a rule first` | Choose **Add**. |
| Auto-paint | `Rule <n>: Texture must not be empty` | Choose a texture for the rule. |
| Auto-paint | `Rule <n>: <field> is above <field>` | Lower the minimum or raise the maximum. |
| Auto-paint | `Rule <n>: Slope min must be between 0 and 90 degrees` (or Slope max) | Type a slope from 0 to 90. |
| Auto-paint | `Rule <n>: Slope max must be above 0; leave it empty for no maximum` | Type a slope above 0, or empty the cell. |
| Auto-paint | `Rule <n>: Blend must be between 0 and 400 world units` | Type a blend in the range. |
| Auto-paint | `Rule <n>: <field> must be a finite number` | Correct the number. |
| Auto-paint | `Rule <n>: Passability codes: 0x<code> is not a known code` | A loaded rule names a code this build does not know; untick it. |
| Auto-paint | `Rule <n>: the texture <name> has no slot on this map (give it a slot in Layer materials first)` | Give the texture a slot, or choose another texture. |
| Auto-paint | `Rule <n>: slot <s> (<name>) is locked` | Unlock the slot, or choose another texture. |
| Auto-paint | `Seed must be a whole number between 0 and 2147483647` | Type a seed in the range. |
| Apply | `No current preview: turn Preview on and wait for it` | Turn on Preview and wait for the summary. |
| Apply | `The map changed since the preview; it is being recomputed` | Wait for the new preview, then apply. |
| Apply | `Finish the stroke first` | Release the stroke, then apply. |
| Apply | `Erosion changes nothing here (the scope, the mask and the protect regions keep every vertex, or the terrain is already stable)` | Widen the scope or the mask, or change the parameters. |
| Apply | `Auto-paint changes nothing here` | Change the rules, the scope or the mask. |
| Apply | `Erosion refused: <reason>` or `Auto-paint refused: <reason>` | The write was refused and the map is unchanged; the reason says why. |
| Preview | `Erosion preview failed: <reason>` or `Auto-paint preview failed: <reason>` | Nothing is shown; the reason says why. It is reported once per failure. |
| Preview | `Erosion cancelled` or `Auto-paint cancelled` | Cancel stopped the job; the map is unchanged. |
| Preview | `Erosion preview ended (interface switch)` or `Auto-paint preview ended (interface switch)` | Turn Preview on again. |
| Erosion | `The saved erosion settings could not be read; using the defaults` | Shown once at start; set the parameters again. |
| Rule sets | `paint_rules.json could not be read; fix or move it to save rule sets` | Fix or move the file; it is never rewritten. |
| Rule sets | `paint_rules.json was written by a newer TED-Edit` | Use the newer TED-Edit to change the rule sets. |
| Rule sets | `<n> unreadable rule sets kept but not shown` | Those sets stay in the file; fix them there. |
| Rule sets | `The rule-set library was not saved: <reason>` | The file could not be written; nothing changed. |
| Rule sets | `No rule set named <name>` | The set was deleted elsewhere; choose another. |

## Objects

Choose **Select** in Tools and click a nearby object marker.
Hold `Shift` to add objects to the selection.
Hover over a marker to see its resolved type name.

The **Objects** dock lists the map objects. Its filter searches object
names, and selecting rows updates the selection in the map view.
Selecting an object in the dock centres the view on it.

### Moving and rotating

Drag the selection in 2D to move it. On land, positions stay within the
terrain bounds and objects take their height from the current terrain.
Hold `Alt` during the drag to retain their existing z positions.

Use **Edit > Rotate heading +15°**, or press `R`, to rotate the selection.
`Shift`+wheel rotates selected objects by 5 degrees per wheel step.

The **Properties** dock edits the whole selection. A field whose value
differs between the selected objects shows **Mixed**; typing a value sets it
on every selected object as one Undo step. Identity, type and team-entry
information are read-only.

Check **± mode** to make typed numbers add to each object's own value
instead: **x**, **y**, **z**, the three angles, **Vertical Offset**,
**Initial Health** (kept within 0-100%) and **Enable Level** (never below 0).
The fields show **± 0** while the mode is on. Objects without a stored value
for the field are skipped and counted in the status bar. Land **z** is
editable only in ± mode: the change is kept as the object's height above the
ground, so later reseats keep it.

Space objects also allow editing z. Moving them retains their current z
unless you explicitly change it. Out-of-bounds space moves are refused.

### Replace type

**Edit > Replace type...** replaces objects of one type with another, as one
Undo step. Choose the **From** type (one of the map's types, preset to the
primary selected object's), the **To** type and **Where**: **Selection**,
**Whole map**, or **Inside the last lasso** (the last outline drawn with the
Select tool's Lasso shape). The dialog counts the objects it will replace.

Each new object is the To type's own record with new object ids, at the old
position and heading. The owner and team entry are kept; if the new type
cannot hold them, nothing changes and the status bar says why. Initial
Health, Enable Level, reflection, garrison spawning and AI use are carried
when the new type accepts them; the status bar lists the fields it could not
carry. Objects that are already the To type are skipped. Protect regions are
areas, not object lists, so a replace leaves them as they are. If the open cinematic has
Camera or Target keys linked to a replaced object, a warning counts them:
those keys keep the old id.

### Arrange

The **Arrange** group (Legacy: the Properties dock; Modern: the right panel)
and **Edit > Arrange** work on the selection:

- **Align** moves the objects' x or y (**Align axis**) to the selection's
  lowest, middle or highest value (**Align to**).
- **Distribute evenly** spaces three or more objects evenly on the axis
  between the first and the last.
- **Arrange on circle** places them on a circle of **Radius** around their
  centre, in angular order from **Start angle**, facing the centre, facing
  outward, or keeping their headings (**Facing**).
- **Arrange on grid** places them in selection order on a grid of
  **Columns** and **Spacing**, from their lowest x and y.
- **Snap headings** rounds each heading to the **Snap step** (15, 45 or 90
  degrees).
- **Face a point** waits for a click with the Select tool, in 2D or 3D, and
  turns each object toward it. `Esc` cancels.

Each is one Undo step. On land, the objects stay on the map and keep their
height above the ground.

### Drop to terrain and Raise by

**Drop to terrain** (land maps) sets each selected object's z to the ground
under it. **Raise by** adds its value (negative lowers) to each object's z;
reseats keep the change as an offset above the ground. Both are one Undo
step.

### Lasso and Select by

The Select tool's **Select shape** chooses **Marquee** (a rectangle) or
**Lasso** (a free outline). Drag on empty ground to draw it. Release selects
the objects inside; `Ctrl` or `Shift` adds them to the selection. A lasso
whose points lie on one line selects nothing.

**Edit > Select by** selects every visible object that matches the primary
selected object: **Select by owner**, **Select by category** (the Place type
categories; needs the game XML), **Select by type**, or **Select inside AI
zone** (land maps; the zone of the primary object's cell). Hold `Shift` when
choosing to add to the selection. Objects without an owner or outside every
zone never match.

Right-click a row in the Legacy **Objects** dock or the Modern outliner for
Select by, Replace type, Drop to terrain and Raise by. A row that is not
selected becomes the primary selection first. Right-dragging in the map
views still pans.

### Groups

Select two or more objects and choose **Edit > Group** (`Ctrl+Shift+G`).
From then on a click on any member, or a marquee or lasso that takes one,
selects the whole group in the 2D map and the 3D view. A row of the Objects
dock or the outliner still selects one member, which is how you edit one
member alone. **Edit > Ungroup** (`Ctrl+Shift+U`) dissolves the groups of the
selected objects. An object belongs to one group at most (grouping it again
moves it), groups do not nest, and a group left with fewer than two members
(after a delete, say) dissolves. Group and Ungroup are each one **Undo** step
and are saved in the [map's sidecar](#the-map-sidecar-file); the map file does not change.

### Layers, hide and lock

The **Layers** list (Legacy: the Layers dock; Modern: the Layers tab) has the
map's user layers and four automatic layers: **Gameplay markers**, **Props**
(vegetation included), **Units** and **Structures**, the asset browser's
chips. The automatic layers need the game XML; without it, and for a type the
catalogue does not know, an object is in no automatic layer, so hiding or
locking one never touches an unknown.

**New**, **Rename** and **Delete** manage user layers; **Assign selection**
moves the selected objects into the chosen user layer (an object is in one
user layer at most) and **Remove selection** takes them out. **Edit > Layers**
has New layer, Assign and Remove too. The **Hide** and **Lock** check boxes
(or **Hide or show** and **Lock or unlock**) work on user and automatic
layers alike. Every layer change, hide and lock included, is one **Undo**
step that marks the map unsaved and is saved in the [sidecar](#the-map-sidecar-file); the map file
does not change.

A hidden object is not drawn or picked in any view, but it still counts:
in occupancy, **Cell Snap**, the balance report and Check map. A locked
object is drawn but cannot be picked, selected or edited: clicks, the
marquee, the lasso, Select by, list rows, dragging, nudging, Properties,
Delete, Replace type and the arrange commands all skip it (the status bar
counts what was skipped). Locking or hiding a layer drops its objects from
the selection. Terrain edits still reseat locked objects and map transforms
still move them. No command removes a locked or hidden object you did not
pick: **Mirror map half** keeps them on the target side, Erase scatter and
Reapply scatter leave them (they still count for spacing), and a Shift,
Rotate or Resize that would move one off the map is refused.

The Legacy **Objects** dock and the Modern outliner show each object's layer
in a **Layer** column, with a filter that shows the objects of one layer.

### Placing, duplicating and deleting

Search for a type in the **Place type** dock, choose it, then choose
**Place** in Tools. Each map click places one object. Drag to place at the
press point and rotate toward the cursor. Hold `Ctrl` and drag to preview a
line of that type. Release to place the line in one Undo step. Press `Escape`
to cancel an unfinished placement without changing the map. The status bar
shows the count placed. TED-Edit's Place tool needs no `Shift` modifier.
Space placement defaults to z = 0.

**Spacing** adds a gap from 0.00 to 100.00 world units. The line step is this
gap plus the model's X extent across all mesh bounds, without Scale_Factor.
Land lines use Land_Model_Name and space lines use Space_Model_Name, including
inherited model names. When model bounds are unavailable, the step is Spacing
plus 20 world units. The status bar reports this fallback.

**Cell Snap** snaps land placements and dragged moves of objects without a
team entry to free 20 by 20 world cells. It applies to each object in a line.
Cell indices are `int((x + 10) / 20)` and `int((y + 10) / 20)`, truncated
toward zero. The snapped point is `(20 * cx, 20 * cy)`. Passability reads
`[cy, cx]` without a row flip. Codes 0 and 1 are free only inside the strict
playable bounds and outside land-obstacle footprints. Units do not block.
With game data, obstacle dimensions come from XML or scaled land-model bounds.
TED-Edit samples the rotated rectangle every 10 units. These rectangles are
not trimmed to the model's collision shape, as they are in Petroglyph's editor.
Without game data, only saved codes and playable bounds apply. A moving object
does not block itself. Earlier objects in a line block only if they are land
obstacles. Snap keeps the editor's ring order and searches rings 0 through 9.
Out-of-grid cells are blocked. If no cell is free, it keeps the unsnapped point.
If the game data has an obstacle type whose footprint cannot be read (its
model, its sizes, its proxy or its variant chain), TED-Edit cannot tell which
cells that obstacle covers. Cell Snap placements, scatters and moves, and
**Skip occupied** in the spline and Density tools, then refuse: nothing
changes, and the status bar names the type. Turn Cell Snap or Skip occupied
off to place without them, or fix the type and switch the game again. Types
still being read when a map opens do not block snapping; they count once
they arrive.
Snapped objects take their height from terrain. Cell Snap does not affect
space maps or team-object moves.

Petroglyph's own Scatter Radius, Scatter Intensity, Current/List and Random
Angle controls do nothing in its proven editor build (they feed a scatter
routine the build never enters). TED-Edit's **Scatter** mode replaces them; see
[Scattering](#scattering).

Available placement types come from the current map and, optionally,
an external index chosen through **Settings > Template index…**.

- **Edit > Duplicate objects** (`Ctrl+D`) duplicates the selection.
- **Edit > Delete objects** (`Delete`) removes the selection.

These commands are undoable. Legacy object records from shipped maps are
upgraded automatically for duplication, copying and placement. Once game data
is indexed, the placement list also offers every object type used in any
shipped map of the same kind, marked **(game)**. The first background build
takes about half a minute; later sessions reuse a validated cache.

With game data configured, the **(xml)** list matches the types Petroglyph's
editor offers in its Add Object tree for that map kind. It hides types with
`Is_Editor_Placed` false, skydomes, and types without a model or units for that
kind. The list includes a mod's own types when the
configured game data includes the mod. These objects are built exactly as
Petroglyph's editor builds a newly placed object. The owner defaults to the
first affiliated faction in faction load order, or Neutral if none matches.
Team entries follow the editor's fixed set of types.

Space maps support selection, movement, heading rotation, Properties,
placement, duplication and deletion. Their terrain brushes and lighting
recomputation are unavailable.

### Favourites

**Edit > Pin type to Favourites** keeps the type to place in your
favourites, and **Unpin type from Favourites** removes it. There is one
list for land maps and one for space maps, shared by every game and
[profile](#profiles), in `favourites.json` in your user library.

- In Modern, a **Favourites** chip appears after **Prefabs** once the map
  kind has a favourite, and lists only those cards. A card's right-click
  menu offers **Pin to Favourites** or **Unpin from Favourites**.
- In Legacy, a list appears under the **Place type** dock's type picker
  with the first favourite; click a row to place that type.

A favourite this game or map does not offer is kept in the file. Legacy's
list shows it as a disabled row with `Not in this game or map`; Modern's
**Favourites** chip shows no card for it. It comes back with a game or map
that offers it. The recent types (the **Add List**) are
unchanged. A favourites file that cannot be read, or that a newer TED-Edit
wrote, is never rewritten; pinning is disabled and says why.

### Where a type is defined

Once game data has loaded, each type shows where its XML definition was
read from: the mod folder whose files supply it, **Expansion** (Forces of
Corruption) or **Base game**. As in the game, only the files listed in
`GameObjectFiles.xml` count, and when several of them define a type, the
first one listed is named. A mod that replaces a file under the same name
supplies every type in it. TED-Edit uses that same definition everywhere it
reads a type (placement, properties, models, categories, thumbnails and the
3D view's sky domes), so a type defined only in a file the list leaves out is
unknown to TED-Edit, as it is to the game. A listed file that is missing is
skipped.

- In Modern, the asset browser's card shows it as a badge on the thumbnail,
  at the end of the row in list mode, in the card's tooltip and in the
  preview.
- In Legacy, hover over a type in the **Place type** list: the tooltip says
  `Defined by: ...`.

A type that no game XML defines, such as one known only from the map,
shows nothing.

### Placing along a spline

The **Spline** mode (the Mode list in the **Place type** dock, or the Objects
mode on the Modern bar) lays props along a curve. Click on the map to add
control points; the curve passes through every point. Drag a point to move it,
`Ctrl`+click a point to remove it, and press `Backspace` to remove the last
one. Right-click and the middle button keep navigating. Points may lie past
the map edge: the objects there are dropped, never moved onto the edge, and
the status bar counts them.

Yellow ghosts show every object before anything is written. Press `Enter`, or
**Place along spline**, to place them all as one Undo step; `Escape` or
**Cancel spline** discards the spline. Changing mode, tool, interface or map
also discards it. A spline needs two different points.

- **Types**: the current type, or types drawn from the **Palette**, a list of
  types with weights from 1 to 100. **Add current type to palette**,
  **Remove current type from palette** and **Clear palette** edit it, and each
  row's weight can be changed in the list. The palette is saved under its
  **Palette name** (default `Default`) and restored when TED-Edit starts; type
  the name of a saved palette to load it, or a new name to save the current
  palette under it. Spline and density scatter share the palette.
- **Interval**: world units between objects along the curve. 0 uses the line
  tool's step (Spacing plus the model's X extent).
- **Jitter along** and **Jitter across**: move each object up to that far
  along the curve or to either side of it.
- **Heading**: **Along tangent** faces each object along the curve, plus the
  **Angle**; **Random** picks a heading; **Fixed** uses the **Angle** itself.
- **Skip occupied** (on by default): skips a position whose cell fails Cell
  Snap's free-cell test (Clear or unset, inside the playable bounds, not under
  an obstacle); each placed object blocks the ones after it. Spline objects
  are not snapped to cells.
- **Fixed height** (land maps): every object gets one height instead of the
  terrain height under it, for a wall or a bridge rail along the curve.
  **Height** is that world height; with it off, the height is the terrain
  under the first point. The ghosts show it, and it can be changed until the
  spline is placed.
- **Seed**: the jitter, random headings and palette types are drawn from this
  seed and the spline's number since the map was opened, so the ghosts are
  exactly what `Enter` places and repeating the same steps after opening the
  map gives the same result. **Re-roll spline seed** picks a new seed.

Without Fixed height, objects take their height from the terrain. They take
their owner from the usual placement rule. A spline is not stored: once
placed, its objects are ordinary objects, and a later terrain edit under them
reseats them keeping their height above the ground, as it does any object.
The .ted record stores each object's height, Petroglyph's editor writes it
(its Vertical Offset) and shipped maps use it; that the game keeps a land
object at a height off the terrain has not been checked in game.

### Scattering

The **Scatter** mode (the Mode list in the **Place type** dock, or the Objects
mode on the Modern bar) sprays objects under a ring the size of **Radius**.
Its **Fill** chooses how:

- **Rate** (the default) places the current type at **Objects per second**
  while the button is held, as one Undo step per hold.
- **Density** fills the ring to a **Density**: objects per 10,000 square world
  units (a radius-100 ring covers 31,416, so a density of 2 aims for about six
  objects there). The objects come from the **Palette** by weight, or are the
  current type when the palette is empty. With placeable types in the palette,
  no current type is needed.

With **Density**, hold the button and drag. The ring is stamped every quarter
radius along the drag, and yellow ghosts show every object before anything is
written. Release places them all as one Undo step ("Scatter objects"), and the
status bar counts them; when nothing fits, it says so. Changing mode, tool,
interface or map discards an unfinished stroke.

- Palette objects already in the ring count toward the density, so painting
  over the same place again does not pile objects up. Other objects are not
  counted, but with **Skip occupied** their footprints block the ground.
- **Minimum spacing**: world units between scattered objects, new and
  existing palette objects alike.
- **Random heading**: a random heading for each object; off, every object
  faces heading 0.
- **Maximum slope** (degrees, as the cursor readout's slope; 0 = off),
  **Minimum height** and **Maximum height** (each off until checked), and
  **Passability** (the codes objects may land on; Clear only by default) limit
  where objects go. Space maps have no terrain, so these four are disabled
  there, and their tooltips say why.
- **Skip occupied** (on by default) skips the cells under an object's obstacle
  footprint; each scattered object blocks the ones after it.
- **Seed**: positions, types and headings are drawn from this seed and the
  stroke's number since the map was opened, so the ghosts are exactly what
  release places. **Re-roll scatter seed** picks a new seed.

Hold `Ctrl` and drag to erase instead: every palette object under the ring is
deleted on release, as one Undo step ("Erase scatter"). Objects of other types
stay. Erasing goes by the palette's type names, so it works even where those
types cannot be placed.

**Reapply scatter** checks the palette objects already placed (the selected
ones, or every one on the map when nothing is selected) against the current
filters and spacing, and deletes those that fail, as one Undo step ("Reapply
scatter"). Where two are too close, the older one stays. The status bar counts
the objects removed.

With **Mirror** on, the copies are scattered too. Each drawn object is tried
at its own position and every copy: each one that passes the filters, spacing
and free cells on its own side is placed, and the others are skipped. So a
press on either side of the axis gives the same objects, even where only one
side is open ground. A `Team_NN_` marker type is placed once, at the press.
Erasing is not mirrored.

#### Density fill: Ring and Polygon fields

The first time you choose the **Density** fill, a **Field** group appears with
it (Legacy: under the Density group; Modern: in the Objects tab). Its
**Shape** chooses how the fill is drawn:

- **Brush** (the default): drag to fill the ring cursor, as above. `Ctrl`
  erases.
- **Ring**: click the centre, then the outer edge. Later clicks move the edge.
  **Ring inner (%)** (60 by default, 0 to 95) is the inner edge as a share of
  the outer radius; 0 fills a disc.
- **Polygon**: click each corner. The polygon is closed for you, and a
  self-crossing outline counts by the even-odd rule.

Clicks only draw the outline and its handles; nothing is written. The fill is
computed when the editor is idle after each click, and its yellow ghosts show
every object it would place, by the same Density, Minimum spacing, filters,
Seed and [Mirror](#live-mirror) rules as the Brush. Palette objects already inside the shape
count toward the density, locked and hidden ones too, and none is removed:
a field only places. Shapes work on land and space maps alike.

- Drag a handle to move it. The outline follows the drag, and the fill is
  computed again when you release.
- `Ctrl`+click a handle to remove it. `Backspace` removes the last point.
- `Enter` (**Edit > Scatter field > Place field**) places the ghosts as one
  Undo step ("Scatter objects"). A preview older than its inputs is computed
  again first; Enter never places an out-of-date result.
- `Esc` (**Edit > Scatter field > Cancel field**) discards the field.
- A field that Enter refuses stays on screen until you fix it or press `Esc`.
- Changing the tool, mode, fill or shape, opening another map or changing the
  game folder's catalogue discards a pending field. Undo, Redo and map edits
  recompute it at idle. Losing the window's focus ends a handle drag and
  keeps the point where it was dragged.
- `Ctrl`+click away from a handle does not erase in a Ring or Polygon: it says
  "Erase uses the Brush shape".

One fill places at most 1,000 objects, and its shape's box may hold at most
100,000 candidates at the density; past either limit it is refused before
anything is drawn. Lower the density or draw a smaller shape.

#### Density fill: Z spread on space maps

On a space map the Field group also has **Depth**:

- **Zero** (the default): every object at z = 0, as Place does on space.
- **Layer depth**: each object at its type's `Layer_Z_Adjust` from the game
  XML, plus an offset between **Z spread minimum** and **Z spread maximum**
  (world units, -2000 to 2000). That is how the shipped space maps lay out
  their asteroids and nebulae (E10). The two spread boxes are read-only while
  Depth is Zero.

**Edit > Scatter field > Z spread ±50** sets Layer depth with offsets from
-50 to 50. The offsets come from their own stream of the Seed, so a seed's
x, y, types and headings are the same in both modes, and the ghosts' z is
exactly what Enter or release places. Layer depth needs every palette type's
depth from the game XML: without it, the fill is refused and names the types.
When an impassable asteroid type lands more than 500 units off its layer, the
status bar says how many. In FoC a rock 1000 units below its layer still
blocked pathing; other offsets are untested (E10).

These rows are hidden on land maps.

#### Density fill: built-in palettes

On space maps the Field group's **Saved palettes** list starts with five
read-only palettes made from the shipped EaW and FoC maps, weighted by how
often each type appears there: **Asteroid rocks**, **Asteroid fields**,
**Space junk**, **Nebulae** and **Ion nebulae** (each named "(built-in)").
Your saved palettes follow, on both map kinds. Choosing one loads it into the
**Palette**; typing a built-in's name in **Palette name** loads it too, on
either map kind and in the Spline mode.

A built-in is never written to your settings. Edit its weights or types and
the status bar says it is read-only; type a new palette name to save your
version. A saved palette of yours that happens to carry a built-in's name is
left alone and not listed.

### Prefabs

A prefab is a saved set of objects you can stamp again. Select the objects
and choose **Save selection as prefab...** (Edit menu, the object lists'
context menu, or the Prefabs panel), then name it. TED-Edit keeps each
object's type, its position relative to the set's centre, its height above
the ground (on space maps, its z about the set's mean), its heading, team
entry and owner and other fields, with a small picture of the 2D map.

The **Prefabs** panel is the asset browser's **Prefabs** chip in Modern and
the **Prefabs** dock in Legacy (View menu; it opens tabbed with Place type).
It lists three starter prefabs (Base layout, Build-pad ring and
Reinforcement cluster), which cannot be changed, then yours. Double-click a
prefab, or choose it and press **Place**: the Objects tool switches to Place
and a ghost of the prefab follows the cursor in every view, with the live
mirror's images when [Mirror](#live-mirror) is on. `R` turns the ghost 15 degrees and
`Shift+R` 90, with the pointer still. Each click places the whole prefab as
one **Place prefab** step: every object on the ground at its saved height
above it, with the fields its type can hold; the status bar names fields
that could not be kept, objects off the map and objects that land in a
hidden or locked layer, and the new objects are selected. The prefab stays
armed for the next click; `Esc`, another mode or type, another map or a
change of the game data stops it (**Stop placing** does too).

When a prefab uses types the current catalogue lacks, TED-Edit names them
when you arm it and asks whether to skip those objects or cancel. A prefab
saved from a land map places only on land maps, and a space one on space
maps.

Your prefabs live in one file, `%APPDATA%\tededit\prefabs.json` (the
`TEDEDIT_USER_LIBRARY` environment variable names another folder). A file
written by a newer TED-Edit, or one that cannot be read, is never rewritten:
saving, renaming and deleting are disabled with the reason, and placing still
works. Every save reads the file again first, so prefabs another TED-Edit
window saved meanwhile are kept.

### Object tables (CSV and JSON)

**File > Export > Selected objects (CSV or JSON)...** and **All objects (CSV
or JSON)...** write one row per object. "All objects" includes
[hidden and locked](#layers-hide-and-lock) objects. The objects are read when you choose the command: an edit
made while the save dialog is open is not in the file. An object with a
position, angle or carried value that is not a finite number refuses the
export (the import would refuse it). The file name must end with `.csv` or
`.json`. The columns are:

| Column | Value |
|---|---|
| `id` | The object's id (written for reference; ignored on import) |
| `type` | The type name, or `0x` and the type's CRC when no name is known |
| `x`, `y`, `z` | The position in world units (`z` empty: on the ground) |
| `heading`, `angle_x`, `angle_y` | The three rotation angles |
| `team_entry` | `1` or `0`; empty keeps the type's default |
| `owner`, `health`, `enable_level`, `render_flags`, `spawns_garrisons`, `ai_usable` | The raw values Replace type carries |
| `marker_hint`, `starting_object` | The Marker Hint text and the Starting Object |

Numbers are written so a round trip gives the same 32-bit values. CSV files
are UTF-8 with a header row. JSON files hold `{"format": 1, "kind": "land",
"objects": [...]}` with one object per line. An empty cell, or JSON `null`,
means no value. A CSV file whose quoting is broken (an unclosed quote, or
text after a closing quote) is refused whole, naming the line.

**File > Import > Objects (CSV or JSON)...** reads the file on a worker and
places its rows as one undo entry. Every imported object gets a new id
above the map's highest; it joins no group or layer. Types resolve as
Place prefab resolves them; a `0x` name resolves only to a type already on
this map. Positions are used as written: never snapped to the cell grid,
never clamped. On land, `z` is the world height and an empty `z` stands the
object on the ground.

A row that cannot be placed is a bad row: an unknown type, a value that is
not a finite 32-bit number, or a position outside the map. TED-Edit lists
the bad rows by line (CSV) or as "object n" (JSON) and asks **Place** the
others or **Cancel**. When every row is bad, nothing is placed. The new
objects become the selection; the status bar notes values the new types
cannot hold, and new objects inside a hidden or locked layer.

## Decals, tracks and AI zones

Choose **Decals**, **Tracks** or **AI Zones** in Tools, and use the
**Decals, Tracks and AI Zones** dock. Its tabs are **Decal Properties**,
**Track** and **AI Zone Parameters**.

These tools are for land maps. While a feature tool is active, object
editing shortcuts and terrain brushes are disabled.
Disabled commands have tooltips explaining their availability.

### Decals

Set **Render Mode**, **Scale X**, **Scale Y**, **Angle (degrees)**,
**Intensity**, **Picker column** and **Picker row** for placement.
The picker coordinates run from 0 to 3.

Click **Place decal**, then click the map to place with those settings.
This explicit placement mode also works over an occupied area.
Clicking an existing decal selects it and ends explicit placement.

Drag a selected decal to move it. The dock also has **Move**, **Rotate**,
**Scale** and **Apply fields** controls for applying the corresponding inputs.
Use **Delete decal** or the Delete key while the Decals tool is active.

The overlay shows decal atlas textures when game data is available, with
oriented rectangles for selection.

### Tracks

Click **New track**, then click the map to place at least three points.
The pending points appear as a line. Click **Finish track** to create and select
the track. New points follow the terrain height and start with width 20;
the default texture is `W_Generic_White.tga`.
**Cancel track** or Escape clears the pending points. Switching tools or opening
another map also cancels placement.

Select an existing track in the Track tab to edit it.
**Add track** makes a copy of that complete track; **Delete track** removes it.
Choose or type a texture in **Texture**, then click **Set texture** to apply it.
The list includes the map's textures and W_ textures from your loaded game data.
Use a .tga or .dds basename without a folder path. A refused texture appears
in the status bar and leaves the track unchanged.

Use **Current Control Point** to choose a point and edit its position or width:

- **Add point** appends a point using the entered position and width.
- **Move point** applies the entered position to the selected point.
- **Delete point** removes the selected point.
- **Apply point width** applies the selected point's width.
- **Apply track width** applies a width change across all points.

**Apply properties** applies the track property inputs.
**Z Adjust** applies only to rivers.

For a track with **Type** set to **River** and at least three points, click
**Apply river passability** to mark cells under the selected river as **Water**
(0x20), replacing their previous passability codes. This is one undoable edit;
the status bar reports how many cells changed. Petroglyph's editor applies this
only with the passability overlay on. TED-Edit always applies it when pressed.

Tracks are drawn as lines through their control points, rather than the
game's curved track mesh. Petroglyph's editor reverses the track list when
loading and saving, so its track numbers can run in the opposite order.

### AI zones

Select a zone from the list, by clicking one of its cells, or by clicking
its centre marker. Centre markers also let you select empty zones.

**Add zone** creates an empty zone at the ground point under the centre
of the 2D view. It is selected and named `New Zone N`.
Change **Current Zone Name**, then use **Apply parameters** to rename it.

**Delete zone** removes the selected zone and other zones' connections to it.
The overlay shows filled cells, centre markers and connection lines.

The four geometry modes are mutually exclusive. Use them when their
buttons are enabled; switching to another tool ends the active mode.

- **Paint cells**: drag to add unowned cells to the selected zone.
- **Erase cells**: drag to remove cells belonging to the selected zone.
- **Connect**: click another zone's cell to toggle the chosen connection type.
- **Set centre**: click the map to set the selected zone's ground-level centre.

For cell painting, **Brush** offers **Circle** and **Square**.
**Cell radius** runs from 0 to 10; zero affects one cell.
Cells are 20 world units across. One drag creates one undo step.
Painting never takes cells from another zone, and erasing affects only
the selected zone. Neither action automatically moves the zone centre.

For Connect, choose a **Connection type** first.
Clicking adds that type in both directions; clicking again removes that
type in both directions while retaining other connection types.

**Reset connections** clears connections for every zone, keeping cells,
centres, names and hints. **Auto connect** adds connections based on
neighbouring zone cells and map passability; it doesn't remove existing links.
Both act on the whole map without requiring a selected zone, and are undoable.

To edit hints, select a **Hint Token** and enter a **Hint Value**.
Use **Add hint** to add one. For an existing selected hint, use
**Apply hint value**, **Replace token** or **Remove hint**.
Changing the input alone doesn't change an existing hint.
Duplicate tokens are refused, and the displayed hint order can change after edits.

## Map settings panels

Open the **Settings** dock through View. The panels show fields applicable
to the current map. Disabled fields remain visible for inspection.

- **Map**: map settings, including the stored name and read-only dimensions.
- **Camera**: map camera settings.
- **Environment · Lighting**, **Environment · Fill Light**, **Environment · Sky Dome**,
  **Environment · Weather** and **Environment · Bloom**: environment settings.
- **Water**: water settings, including bump scrolling.
- **Layer materials**: settings for individual texture slots.
- **Clouds**: the read-only terrain cloud texture.

Use **Environment index** to choose which environment record to edit.
Use **Layer slot** to choose a material slot, including empty slots.

Angles display in degrees. Colour fields offer **Colour…** and channel
inputs from 0 to 255. **Unset** appears only on fields that support it.

Text and number edits commit when you finish editing; selecting an enum,
toggling Unset or accepting a colour also commits the change.
There is no separate apply button for these panels.
Settings edits use the map's undo/redo and Save controls.

Space maps with a readable object roster allow settings edits wherever the
kernel registry marks a field writable and applicable to space.

### Playable bounds

The 2D map draws the playable rectangle as a yellow outline, for land and
space maps alike, matching the 3D view's boundary.

**Tools > Drag playable bounds** (also on the Gameplay panel, under
**Playable bounds**) shows a handle on the middle of each edge, in 2D and
3D. With the Select tool in Select mode, drag an edge to move it; the cursor
changes over an edge. The edge snaps to 20 units on land and whole units in
space, and stays at least 20 units from the opposite edge and inside the
map. Esc or a lost focus cancels the drag. Releasing writes the two corner
fields as one **Playable bounds** undo entry. A drag that would move a
[protect region](#protect-regions)'s vertices into or out of the bounds is refused, as is one
leaving a zero width or height; the status bar says why and nothing changes. While the mode is on, objects
outside the bounds are ringed in red, following the draft while you drag.

The mode is disabled, with the reason, without a map, on a map whose
settings TED-Edit cannot edit, or when the stored bounds are in a form it
cannot drag (for example an inverted rectangle or one with no width or
height). Undo, opening another map,
another tool or turning the mode off cancels an open drag. Check map's C1
finds objects outside the bounds.

### Environments and environment sets

The **Environment** tab shows the **Available** record count and the map's
**Current environment** by name. Changing the current environment updates the
map's fog and cloud mirrors. The **Environment index** selectors in the other
environment panels choose which record their field editors edit; they do not
change the map's current environment.

**Add** appends the editor's default record, names it **Environment N** (N is
the new record count), and makes it current. **Remove** deletes the current
record and picks the previous record, or index 0 when removing the first.
Remove is disabled when only one record remains.

**Mirror Sun** sets the current record's Fill Light 1 Z angle to Sun Z + 180
degrees, subtracting 360 once when the result reaches 360, and sets its tilt
to the negative Sun tilt. Fill Light 2 stays unchanged. The kernel matches
the editor's binary32 arithmetic, including its 57.295776 conversion constant.
**Force Fill Light Alignment** is editor UI state and is not stored in the map.

Under **Environment Set**, **Save...** exports the current preview's record
list to a `.tee` file. This file is the raw environment record list, including
its optional end marker; it contains no map header or current-environment index.
**Load...** replaces the records from a `.tee`, retaining the current index
when valid. The kernel clamps an out-of-range index to the last imported
record; that clamp has not been confirmed by an editor capture.
**Merge...** appends the imported records and keeps the current index. Merge
resets each imported record's cloud texture to `W_Clouds00`, wind heading to 0,
wind speed to 2, and cloud size to 500. Other imported fields remain unchanged.
Load and Merge refresh the current fog/cloud mirrors and rebuild the header's
supported-weather mask from all records. Add, Remove and current selection
preserve that mask.

Record operations use the map's Undo, Redo and Save controls, including undo
after saving. Refusals appear in the settings dock and leave the document and
history unchanged. Controls are disabled under the read-only policy, and the
kernel must accept the map's environment layout for these operations.

In-game check (observed 2026-10-12, unattended scripted run): **Add** on a copy
of shipped `_MP_LAND_RYLOTH`, followed by a red sun, red ambient light and dense
red fog on the new current record (index 1), produced a map that loaded and
played in FoC. The battlefield rendered under the red lighting and fog, so the
game uses the map's current environment, not record 0.

## Cinematics and Events

### Cinematics: .tec camera files

Open the **Cinematics** dock through View.
Its **New**, **Open**, **Save** and **Save As** buttons manage `.tec` files.
Its **Undo** and **Redo** buttons affect the cinematic's own history.
Replacing an existing file creates a `.tec.bak` backup.

Choose a camera track and edit its key table. The camera data covers
camera position, target, field of view, roll, shake and fog.
Use **Frame** or the timeline slider to scrub the preview.

**Add Key** adds at the current frame; **Delete Key** removes the selected key.
Duplicate key frames are refused. Transition choices include **Spline**,
**Linear**, **Cut** and **Rotate**.

To link a Camera or Target key, select the key and exactly one map object,
then use **Link To Selected Object**. **Unlink** removes the link.
Map object movement, rotation and deletion update the linked preview.

The 2D view draws the camera and target paths and current sight line.
Enable **Look Through Camera (3D)** to preview through the cinematic camera.
Disabling it restores the navigation camera.

Glory cinematics are loaded from a mod's `Data\Art\Cinematics` folder.
They play in the game's Cinematic View, reached with the clapper button
or its hotkey. They don't play in the normal tactical camera.
Saving a `.tec` beside a map doesn't itself make the game trigger it.

### Events: .rec recordings

Open the **Events** dock through View.
Its **New**, **Open**, **Save** and **Save As** buttons manage `.rec` files.
Its **Undo** and **Redo** buttons affect the recording's own history.
Replacing an existing file creates a `.rec.bak` backup.

**Total Frames** sets the recording length, from 100 to 3600 frames.
The table and selected-entry controls edit the event frame, player and type.
Move events enable destination coordinates; Attack events enable target
and hard point inputs.

Use **Add Event** to create a Move with the current frame, player and map
selection. Use **Delete Event** to remove the selected entry.

- **Objects From Selection** replaces the entry's object IDs.
- **Target From Selection** uses one selected object as an Attack target.
- **Position From Selection** uses one selected object's position for a Move.

The orange 2D markers show Move destinations, with lines from available
map objects. This is a destination preview, not a replay simulation.
Saving writes the currently open map's absolute path into the recording.

Kill entries play only in Petroglyph's editor; the game skips them.
Game recordings use the game's runtime object IDs, not the map's object IDs.
For entries to act in a game replay, use IDs from a game recording.
A Move authored with those IDs has been tested in game; Attack, Animation
and Deploy have not been verified there.

Deploy and UnDeploy can be authored, but Petroglyph's editor drops them on load.

## Space maps

Space maps have no terrain. Besides the object tools, they have the Ring and
Polygon fields, the Z spread and the built-in palettes (under
[Scattering](#scattering)), the backdrop helper below, and the space kinds
and arrival lines of the Gameplay panel (see
[Space maps in the Gameplay panel](#space-maps-in-the-gameplay-panel)).

### Backdrops and planets

**Tools > Place backdrop or planet...** places one background object: a
planet, moon, black hole, Death Star position or other type the game XML
marks `In_Background` and not a space obstacle. The command needs a space
map, the game XML, an editable map and no open stroke; otherwise it is
disabled and says why.

- The type list is read in the background ("Reading backdrop types..."), so
  the dialog opens at once. Planets come first, then moons, black holes, the
  Death Star and the rest, each by name. Types whose `In_Background` cannot
  be read are left out and counted.
- **Bearing** (degrees; 0 is +y, 90 is +x, clockwise) and **Distance** (a
  multiple of the playable half-extent, the smaller half side of the playable
  rectangle) put the object around the playable centre.
- **Offset** (world units, -12000 to 2000) is added to the type's layer depth
  (`Layer_Z_Adjust`), shown with its read-only `Scale_Factor`. **Heading** is
  in degrees. Choosing a type fills its defaults: planets and other types at
  distance 0.5, 1500 below their layer; moons, black holes and the Death Star
  at 1.2, past the playable edge (a small moon 3000 below, the Death Star
  3500 below, a black hole on its layer).
- The readout shows the position. A distance that takes the object outside
  the map's space extent shows the reason instead, Place refuses it, and
  nothing changes.
- **Preview from game camera** moves the 3D camera to the game's space camera
  (its pitch, field of view and largest distance, 1900 in FoC, from the game
  data, as the Game camera uses them) at the playable
  centre, and shows the object as a ghost in both views. The camera looks
  from -y toward +y: the game camera at yaw 0 looks toward +y (OBSERVED,
  E9). The preview follows each change of the boxes.
- **Place** places it as one Undo step ("Place backdrop"), selects it and
  keeps the camera. **Cancel** clears the ghost and puts the camera back
  where it was before the first preview.

The ghost and the camera are view state: they change nothing in the map.

### Messages for space fields, the Z spread, palettes and backdrops

| Where | Message | What to do |
|---|---|---|
| Ring or Polygon | `Scatter refused: Click the ring's outer edge` | Click the edge, then press `Enter`. |
| Ring or Polygon | `Scatter refused: A ring needs an outer radius above 0` | Drag the edge handle away from the centre. |
| Ring or Polygon | `Scatter refused: A polygon needs 3 corners` | Click more corners. |
| Ring or Polygon | `Scatter refused: The polygon encloses no area` | The corners are on one line; move one. |
| Ring or Polygon | `Scatter refused: The shape's box holds <n> candidates at this density; lower the density or draw a smaller shape` | Lower the density or draw a smaller shape. |
| Ring or Polygon | `Scatter refused: This fill would place <n> objects (1,000 at most); lower the density or the shape` | Lower the density or the shape. |
| Ring or Polygon | `Scatter objects: nothing placed; the filters, the spacing or the objects already there left no room` | The shape is off the map, outside the space extent or full. |
| Ring or Polygon | `Click on the map to start a ring or a polygon` | `Enter` with no field: click first. |
| Ring or Polygon | `Erase uses the Brush shape` | Choose the Brush shape to erase. |
| Z spread | `Scatter refused: Layer depth needs the game XML for: <types>` | Choose the game folder, remove those types, or use Depth Zero. |
| Z spread | `Scatter refused: The Z spread is empty (its minimum is above its maximum)` | Lower the minimum or raise the maximum. |
| Z spread | `Scattered <n> objects (<m> impassable asteroids placed more than 500 units off their layer: in FoC a rock 1000 below its layer still blocked pathing; other offsets are untested (E10))` | A note after placing (with any other notes, separated by `;`); nothing is refused. |
| Palettes | `Palette <name> loaded (read-only)` | A built-in was loaded. |
| Palettes | `Built-in palette <name> is read-only: type a new palette name to save your changes` | Type a new palette name to keep your edits. |
| Backdrops | `Backdrops and planets are space map objects` | Open a space map. |
| Backdrops | `Needs the game XML (Settings > Game folder)` | Choose the game folder. |
| Backdrops | `Object editing is unavailable on this map` | The map is read-only. |
| Backdrops | `Finish the stroke first` | Release the stroke, then try again. |
| Backdrops | `Place backdrop: The position (<x>, <y>) lies outside the map's space extent; lower the distance` | Lower the distance or change the bearing. |
| Backdrops | `Place backdrop: The map changed while the dialog was open; open it again` | Close the dialog and open it again. |
| Backdrops | `Place backdrop: <type> has no template` | That type cannot be placed with this game data. |
| Backdrops | `Backdrop types: <reason>` | The list could not be read; check the game folder. |

## Gameplay, balance and Check map

These panels read the map; they change nothing in it. In Legacy they are the
**Gameplay** and **Check Map** docks (hidden at first; **View** shows them); in
Modern they are the **Gameplay** and **Check** tabs of the right panel.

### Gameplay panel

The panel lists the map's gameplay objects, grouped by player: each Team
(`Team_NN_` types) and then each owner.

- **Start**: a `Team_NN_Base_Position_Marker`. **Team family**: any other
  `Team_NN_` type. **Reinforcement point**: a `Reinforcement_Point` type, or
  a `Team_NN_Reinforcement_Point` type, which is listed under its team as
  the team's own reinforcement point. In game, for a Rebel player (E4,
  OBSERVED): the Team point is the player's at start, the generic and
  `Plus2_Cap` points can be captured, and a placed faction point
  (`Reinforcement_Point_Rebel`) cannot. Team ownership at start for Empire
  and Consortium was seen in in-game session 1, and units dragged from the
  reinforcement palette land only within about 250 of an owned point
  (in-game session 2, OBSERVED). A captured point adds no unit capacity: with
  the generic and `Plus2_Cap` points held the cap stayed 9, and a 10th company
  could not be dropped (OBSERVED, in-game session 3, FoC land skirmish).
  **Build pad**: an object with a Starting Object leaf. **Capture point**: a
  type with the `CAPTURE_POINT` behaviour in the game XML.
- The header shows the header's player count (`num_players`), how many Team
  base markers run from Team_00 without a gap, and the count of each kind.
- Warnings, each with its confidence: a gap in the Team base markers (save
  writes the start positions up to the gap and stops), a team with two base
  markers (save uses the first in the object list), a player count that
  differs from the consecutive base markers, also when there are none
  (OBSERVED, E3: the skirmish lobby lists a map as (`num_players`), opens
  that many player rows whatever the markers, and does not list a map whose
  `num_players` is below 2), objects owned past the game
  data's factions, gameplay objects outside the playable bounds, and the
  owner warnings below.
- Owner warnings (OBSERVED in game on a FoC land skirmish, E2). Shipped FoC
  maps keep every `Team_NN_` marker Neutral, and a team starts from Neutral
  markers. The panel warns about:
  - a team's `Team_NN_` markers owned by a faction, not Neutral. The game
    still gave the team a faction-owned structure marker (E2 a);
  - a team's `Team_NN_Spawn_Point_Marker`s that are not Neutral. When none
    of them is Neutral, the team gets no starting units: OBSERVED when they
    are owned by any faction, the team's own included (E2 a ran Empire
    markers on a Rebel team; in-game session 1 ran the team's own). With some
    Neutral ones the team still gets its starting units (in-game sessions 1
    and 3); with an Empire marker first in file order and two Neutral after
    it they arrived at the last Neutral one and the Empire one went unused
    (OBSERVED, session 3); other layouts are THEORY. The warning does not say
    where the opening camera goes: View > Camera > Opening camera shows it,
    with its own confidence (see Opening cameras and C12);
  - on land, a reinforcement point or a build or bunker pad (not a `Team_NN_`
    marker) owned by a faction, not Neutral: it is not present at game start
    (E2 b: OBSERVED for reinforcement points and the bunker pad, THEORY for a
    skirmish build pad, whose area was fogged in the test; in in-game session
    3 two copied build pads at the edge of sight, one Neutral, did not appear
    either, so the copies or the fog may be at fault).

  These need the game data's faction list and apply to maps with a
  `Team_NN_Base_Position_Marker` (the FoC layout). EaW-layout maps own their
  starts, spawn markers and pads by faction, and in game those start held
  (OBSERVED, E2 c, in-game session 2 on EaW land: the Rebel bases, pads,
  walls and reinforcement point were the player's), so they get no owner
  warning for those. One warning is theirs instead:
  - an EaW-layout start (see Opening cameras) whose owner owns no
    `Player_0_Spawn_Point_Marker`: its player gets no starting units
    (OBSERVED, E2 c, on EaW land skirmish, and on EaW space skirmish in
    in-game session 3; THEORY on a campaign map and when its Player_0
    markers' positions are not finite). The warning
    also says where the opening goes, by the same rule as the opening
    camera: the stored map camera, or on a map with no stored camera its
    start object (THEORY). It needs no faction list: without the game data
    C4 still lists it beside its Skipped note. On an EaW land map the panel's
    notes also list its starts by owner.

  On space maps the Team
  warnings are THEORY (E2 a was run on land, and TED-Edit cannot set an owner
  on space to test it), and on a campaign map (one
  with an `Attacker Entry Position` or a `Defending Forces Position`) every
  owner warning is THEORY (E2 was run on skirmish maps).
- Double-click a row or a warning to select its objects and centre both
  views on them.

Without the game folder's XML only the name and build-pad rules apply: no
capture points, no faction list, and the panel says so.

#### Space maps in the Gameplay panel

On a space map the panel uses the space kinds, in this order (names match
whole and in any case; E12, from the shipped space maps):

- **Start**: a `Team_NN_Base_Position_Marker`, or a
  `Skirmish_Rebel_Star_Base_1`, `Skirmish_Empire_Star_Base_1` or
  `Skirmish_Underworld_Star_Base_1` starbase.
- **Mining facility**: `Mineral_Extractor_Pad`, or a type whose `Text_ID` is
  `TEXT_ASTEROID_MINING_FACILITY` (so a mod's own mining type counts).
- **Spawn or entry point**: `Team_NN_Spawn_Point_Marker`,
  `Player_N_Spawn_Point_Marker` and `Attacker Entry Position`. Where arriving
  ships actually come in is THEORY.
- **Defender setup**: `Defending Forces Position`.
- **Planet structure slot**: `Space Station Position`, `Orbital Special
  Structure Position` and `Death_Star_Position`.
- **Team family** (any other `Team_NN_` type), **Build pad** and **Capture
  point**, as on land. The neutral stations (Hutt asteroid base, merchant
  dock, sensor pod, gravity well station, construction pod) carry the
  `CAPTURE_POINT` behaviour, so they are capture points.

Space has no reinforcement kind: no shipped space map places a reinforcement
point, and the panel notes where space reinforcements may arrive: in game
(one FoC space skirmish, in-game session 2) arrival was refused within about
2000 of an enemy station and 800 of a merchant dock, and allowed in open
space, over an asteroid field and beside a rock (OBSERVED, E12).
The space warnings, each naming its objects:

- a Team with a base marker but no `Team_NN_Space_Station`, or no
  `Team_NN_Spawn_Point_Marker` (OBSERVED, the FoC skirmish layout);
- `Player_N` spawn markers owned by an owner with no starbase (OBSERVED, the
  EaW layout). A spawn marker with no owner is listed under "No owner" and is
  never counted for anyone.

**Player count on space.** The skirmish lobby rule (E3) was measured on land
maps, so on space a player count that differs is a note marked THEORY, not a
warning: "num_players is n but the map has k space starts (THEORY on space:
...)". k is the consecutive Team base markers, or, on a map without them, the
number of starbase owners. A map with no space start (a Galactic Conquest or
story map) gets no note.

**Reinforcement zones.** The panel's **Reinforcement zones** checkbox (the
same switch as the Layers row; off by default, land and space) draws, in the
2D map and on the 3D views:

- on land, a green ring round each reinforcement point, its type's
  `Reinforcement_Enabling_Radius` (250 on every shipped point). In game a
  unit dragged from the reinforcement palette lands only inside the ring of a
  point the player owns (OBSERVED, E4, in-game session 2: a hero dropped at
  the edge landed about 245 from the point; only a Rebel player dropped);
- on space, a magenta circle round each object whose type has a
  `Reinforcement_Prevention_Radius`: 2000 round the starbases and the
  `Team_NN_Space_Station` markers (which take their starbases' radius), 800
  round `Skirmish_Merchant_Dock`, and others round asteroid bases and the
  gravity-well station. In game space reinforcements were refused inside
  about 1750 to 1850 of an enemy station marker and 745 to 815 of a merchant
  dock (OBSERVED, E12, one FoC space skirmish), and within about 1000 to 1300
  of a Neutral `Skirmish_Hutt_Asteroid_Base` (XML 1000; OBSERVED roughly,
  in-game session 3); the other types are THEORY.

The game draws only the rings of the player's own points and refuses arrival
near enemy stations and these neutral structures; in-game session 2 saw no
refusal round the player's own base. The layer draws every zone, whoever
owns it. A
marker type the game replaces takes the first type its
`Marker_For_Specific_Object_Type` list names that has the radius. A type
whose radius the game XML does not give (or without the game data) has no
zone; none is guessed. Ground base shields also carry a prevention radius on
land; they are not drawn (not tested in game).

**Arrival guide lines.** On a space map the panel has an **Arrival guide
lines** checkbox (the same switch as the Layers row; off by default). It
draws a line from each spawn and entry point to the centre of the playable
rectangle (the space extent's centre, (0, 0), without one), in the 2D map and
flat on the play plane in the 3D view. A field the line crosses (its
`Space_Obstacle_Radius` circle, measured in 2D) is outlined:

- red: the type is `Is_Impassable_Asteroid` in the game XML, and the line is
  red. Ships path round it (OBSERVED in FoC, E10): a corvette and a
  Nebulon-B ordered straight through an `Asteroid Huge` kept 295 to 400
  from its centre, outside its 280 radius, at z 0, -140 and -1140, and
  skirted a `_NonPassable` fake field at z 0 outside its 700. Other depths,
  and EaW, are untested;
- amber: an `Is_Asteroid_Field` that is not impassable, and the line is amber
  when it crosses no red one. It does not block: a corvette crossed one
  (OBSERVED in FoC, E10). A Nebulon-B, which takes asteroid damage (its XML
  has `ASTEROID_FIELD_DAMAGE`; the corvette's has not), lost shield and hull
  only while moving inside one, none while sitting still, and was routed
  round it when ordered across (OBSERVED in FoC for the Nebulon-B, E10);
- blue: the line crosses nothing flagged;
- grey: the line crosses nothing flagged, but some objects' asteroid flags are
  unknown (no game XML for their type, or a flag that is not yes or no).

Nebulae and radius-0 junk never flag. Hidden objects count. The panel adds a
warning for each line that crosses impassable or damaging fields, naming
them, and a note counting the objects whose flags are unknown. The lines
follow every edit, Undo and Redo when the editor is idle, and change nothing
in the map. Check map lists the space warnings and the arrival warnings under
C5.

### Balance report

The **Balance report** group of the Gameplay panel measures ground paths from
each start (the first base marker of each Team) to the other starts, the pads
and the capture points.

- **Locomotor class**: Ground infantry, Ground vehicle (the default) or
  Hover. Each class crosses the passability codes the measured passability
  matrix allows it; every figure is labelled with the class and "by the
  measured passability matrix".
- Paths move between terrain vertices, straight or diagonal, never cutting a
  blocked corner, and are blocked by objects' footprints (which need the game
  folder) and raised base shields. An object's own footprint does not block
  the paths to and from it, wherever they cross it; each end joins the
  nearest crossable vertex within 3 vertices (60 units), or the target is
  unreachable.
- **Run balance report** runs it in the background; **Cancel balance
  report** stops it. The table shows, per Team, the nearest pad, the sum of
  the three nearest pads and the nearest enemy start; a spread (the largest
  minus the smallest, over the mean) above 10 % is a warning. Contested pads
  (the two nearest starts within 10 %) and unreachable targets are listed.
- Under it, **Start to start** lists every distance between two starts, and
  **Start to pads and capture points** the distance from each start to every
  pad and capture point, under the class and Speed labels.
- **Speed** (units per second, empty by default) adds the time each distance
  takes, without running again.
- **Show paths** draws the start-to-start paths and each start's path to its
  nearest pad in the 2D map and the 3D view; cinematic captures leave them
  out.
- The report is marked **Stale** (and its paths are hidden) when anything it
  measured changes: an edit, Undo or Redo, the game folder's catalogue, the
  class or the obstacle footprints. A run that finishes after such a change
  is shown stale too. Run it again to refresh it; opening another map clears
  it. Double-click a row or a cell to select and centre on its object.

### Check map

**Tools > Check map** (**F7**, or **Check map** on the panel) runs these rules
and lists the findings, errors first, then warnings, then info. Click a
finding to select its objects and centre both views on it.

| Rule | Finding | Confidence |
| --- | --- | --- |
| C1 | an object outside the playable bounds (warning) | OBSERVED (geometry); effect THEORY |
| C2 | a land object more than the **Buried tolerance** (5 units) below the ground plus its type's `Layer_Z_Adjust` (warning), or more than 50 above (info) | THEORY |
| C3 | a type the loaded game XML does not define (warning) | OBSERVED; load effect OBSERVED for one prop type, other classes THEORY (E6): the game loaded a skirmish with an unknown prop type without crashing (one case, 2026-10-23) |
| C4 | a gameplay object owned past the faction list (error); the Gameplay panel's owner warnings: a `Team_NN_` marker or spawn marker that is not Neutral, on land a faction-owned reinforcement point or pad, and an EaW-layout start whose owner owns no `Player_0_Spawn_Point_Marker` (warnings) | OBSERVED; the owner warnings OBSERVED (E2 a, b) on FoC land skirmish maps as each warning says, own-faction spawn owners included (a build pad THEORY), the EaW one OBSERVED (E2 c) on EaW land and (in-game session 3) space skirmish maps, the others THEORY on space; all THEORY on campaign maps |
| C5 | the Gameplay panel's start and player-count warnings; on space maps also its layout and arrival-line warnings | as the panel |
| C6 | a start, pad or capture point that start 0 (Team_00's base marker) cannot reach, for ground vehicles (warning) | OBSERVED (graph) |
| C7 | an AI zone with no connections (warning) | OBSERVED |
| C8 | a River track whose ribbon cells lack the Water code (warning; **Apply river passability** writes it) | OBSERVED |
| C9 | the lighting bake is stale (warning) | OBSERVED |
| C10 | no lobby preview at `<mod>/Data/Art/Textures/<map file name>.DDS` (info) | OBSERVED |
| C11 | under the live mirror mode, an object with no counterpart of its type within the **Symmetry tolerance** (warning), and each 16 by 16 vertex patch whose heights or slots differ from their mirror image (warning, at most 50, then one info line) | OBSERVED (geometry) |
| C12 | a start whose opening view (16:9, see Opening cameras and C12) lies less than half inside the playable bounds (warning); a team with no usable spawn marker, or an EaW-layout start with no Player_0 marker of its owner, gets no starting units (info) | OBSERVED (E8, E9) for a FoC skirmish team with a spawn marker; on FoC land, at the map camera with no starting units for a team with no spawn marker (E9 a) or whose spawn markers are all owned by a faction, its own included (E2 a, in-game session 1); the EaW layout at its owner's last Player_0 spawn marker (the camera OBSERVED on space, E9 b; on land the units' arrival OBSERVED, E2 c, the camera there THEORY), and on EaW land and space at the map camera with no starting units without one (E2 c, in-game session 3); each other start (some Neutral spawn markers, seen in one layout only, a team's map camera on space, an EaW starbase or start-object fallback, campaign maps) THEORY, as its finding says |

A rule that cannot run says so in an info finding starting "Skipped" with the
reason: C3 and C4's faction checks need the game folder's XML (C4 still lists
the EaW Player_0 warning without it), C10 a mod folder (**Settings >
Choose mod folder…**), C6 Team_00's base marker, C7 a readable AI zone list
and C8 a land map with passability and readable tracks, and C12 playable
bounds (and, for each start, an opening view it can compute). C11 adds nothing
while the [live mirror](#live-mirror) is Off, and is skipped on space maps; its two tolerances,
**Symmetry tolerance** (20 units) and **Symmetry height tolerance** (2 raw
height steps), are with the Check map settings. The Symmetry differences
layer shows every differing vertex. A check whose
inputs change while it runs (an edit, the catalogue, the tolerance, a save, the
map's file name, the mod folder or its lobby preview) waits for the edits to
settle, saying so, then starts over; if the map keeps changing (five restarts,
or 500 idle turns of changes) it stops and says why, and you check again when
you are done. Once a check has finished, such a change marks the list stale
until you check again; a lobby preview written or removed outside the editor
is noticed when you come back to the window or show the Check panel. **Check map on save** (off by default) runs the check
after each save.

## Testing a map in game

Use **File > Test in game…** (**Ctrl+G**). Save when prompted, then choose
the game folder, mod folder, and a land or space multiplayer slot. The dialog
remembers the last slot and windowed setting. Testing replaces that slot's
`.TED` file in the mod and launches FoC with `MODPATH`. Pick the map from the
skirmish list after the game opens; the list shows the map's stored name.

Petroglyph's editor used a `QUICKLOAD` launch that the retail game does not
support, so TED-Edit installs into a mod skirmish slot instead.
Observed 2026-10-12: a map installed into the Hoth slot of a probe mod this way
launched FoC windowed on that mod and appeared in the land skirmish list under
its stored name.

As a manual fallback, put the saved `.ted` in your mod's `Data\Art\Maps` folder.
For a skirmish test, use an existing MP slot filename. The documented land
tests used `_MP_LAND_UTAPAU.TED` in a probe mod.

The stored map name is what the skirmish list shows, with a player-count
prefix. For example, the edited Ryloth map appeared as
`(3) TEDEDIT M2 PLATEAU` while occupying the Utapau slot.
Launch the game with that mod and select the map in skirmish setup.

The lobby picture is a separate DDS texture named for the map filename,
not an image stored inside the `.ted`.
Using the Utapau slot without replacing its preview shows Utapau's picture
with the edited map's start markers.

Use **Settings > Mod folder…** to choose a mod folder.
**File > Export lobby preview…** asks for the destination mod folder and
renders a top-down preview to `Data\Art\Textures\<map filename stem>.DDS`.
Use **Export** in the preview dialog. If replacing a preview, enable
**Replace the existing lobby preview** first.
The exporter refuses the game's own Data folder.

### Test again (F5)

**File > Test again** (**F5**) repeats the test with one key, using the
game folder, mod folder, slot and Windowed choice the Test in Game dialog
remembered:

1. It saves the map when it has unsaved changes (no prompt).
2. It installs the map into the slot, as Test in game does.
3. When **Export the lobby preview with the test** is on (the default), it
   writes the lobby preview as `<mod>\Data\Art\Textures\<SLOT>.DDS`. The
   game reads a map's lobby picture by its file name, and the installed
   map is named after the slot, so this is the picture the skirmish list
   shows for it. The preview is rewritten on every run, as the slot's
   `.TED` is. When the file there is not one TED-Edit wrote (TED-Edit
   remembers the last preview it wrote for each slot), it is first copied
   once to `<SLOT>.DDS.bak`, and the status bar says so. An earlier backup
   is never overwritten: a different file goes to `.bak2`, `.bak3` and so
   on. A failed preview leaves the old file as it was, says why, and the
   test still runs. Space maps get no preview (no terrain to draw).
4. If the game is already running, **Close a running game first** decides
   what happens: **Ask** (the default) asks first, **Always** closes it,
   and **Never** leaves it running. Closing asks the game's window to
   close and terminates the game if it is still running 10 seconds later.
   When the game is left running, nothing is launched; the slot and the
   preview are still installed. Only `swfoc.exe` or `StarWarsG.exe`
   running from the game folder counts as the game; nothing else is ever
   closed.
5. It waits for the game to exit and then 5 seconds more (an immediate
   relaunch can fail), and launches the game.

Without remembered settings (no slot yet, a game folder without the game,
or a slot of the other map kind) F5 opens the Test in Game dialog first;
**OK** there stores the settings and Test again carries on. Both options
are in that dialog, in the **Test again (F5)** group. **Test in game…**
(Ctrl+G) is unchanged: it installs and launches, and it does not export
the preview or close a running game.

While Test again closes the game or waits to relaunch, or while a launched
game is still starting (its launcher has exited and the game has not
appeared yet, for at most 10 seconds), pressing F5 again is refused, and
the status bar says why. Pressing F5 while the launched game runs closes
it (as the option says) and launches again; the game TED-Edit just
launched counts as running even before the process list shows it, so F5
never starts a second copy beside it. Opening another map cancels a
pending close or relaunch and leaves the game as it is.

Right before it launches, Test again checks once more, and only this check
lets the launch through. It launches nothing, and says why, while a game it
launched earlier is still starting or running, or could not be followed
to its end; while any game runs under the game folder; and when the
process list, or a game process in it, cannot be read. When the game
folder holds only `StarWarsG.exe`, that is the game itself, so there is no
launcher hand-over: the run ends when that game exits.

F5 always runs the save gate: an edit still typed in a panel is checked
and applied first (an invalid one stops F5 and says why), and the map is
saved when it then has unsaved changes. Only a game that TED-Edit has
checked, through the process it holds, to be `swfoc.exe` or
`StarWarsG.exe` under the game folder is asked to close or terminated;
the check is made again just before a terminate. If Windows cannot say
whether the game is still running, Test again stops there and says why;
it never takes that for an exit, so nothing is launched beside it.

### Game Log

The **Game Log** panel (a Legacy dock in the View menu, hidden at first;
the **Game Log** tab on the Modern right panel) lists the files in the
game's log folder (`log` under the game folder) that are new or changed
since Test again launched the game. The list fills when the game exits,
when you press **Refresh**, and when you come back to TED-Edit after the
run. Select a file to read its text (the last 256 KB of a long file).
The retail game writes only crash and collector logs (`CrashLog.txt`,
`PGCrashCollector.txt`), so a run without a crash may list nothing.
A log folder that does not exist yet lists nothing; one that cannot be
read is reported in the panel and the status bar, never shown as empty.
UTF-16 logs are read by the mark at the start of the file, also when only
their tail is shown.

## Messages for presets, views, checkpoints and favourites

| Where | Message | What to do |
|---|---|---|
| Brush presets | `Choose a height, texture or passability tool first` | Choose a brush, then save or delete a preset. |
| Brush presets | `This tool family has no brush presets` | Save one first. |
| Brush presets | `A brush preset named <name> was saved meanwhile; choose another name` | Another window saved that name; pick another. |
| Brush presets | `Brush preset <name> was not applied: <setting> <value>: <reason>` | Nothing changed; the preset holds a value this map or game refuses. |
| Brush presets | `Brush preset <name> could not be read` | The preset is damaged in the file. |
| Alt+click | `Picking a value needs an open land map` | Open a land map. |
| Alt+click | `Point at the terrain` | Click on the terrain, not the sky. |
| Alt+click | `The <plane> plane is unreadable` | The map's plane cannot be read; nothing is picked. |
| Alt+click | `Slot <n> has no name` | The slot under the cursor has no texture. |
| Alt+click | `Code 0x<n> is not a known passability code` | The code under the cursor is not one the editor knows. |
| Alt+wheel | `Paint passability has no strength` | Use Alt+Shift+wheel for the size. |
| Object ranges | `<n> types' ranges unknown (no game data)` | Set the game folder to read their ranges. |
| Reference image | `The reference image needs a land map` | Open a land map. |
| Reference image | `The reference image needs an editable map` | The map is read-only. |
| Reference image | `No reference image is placed` | Load one first. |
| Reference image | `The reference image is locked; unlock it first` | Use **Lock reference image** again to unlock. |
| Reference image | `Finish the stroke first, then load the reference image again` | The stroke was open when the image arrived; load it again. |
| Reference image | `<file> is not a PNG image`, `<file> is <w> x <h> pixels; a reference image is at most 8192 x 8192` | Choose a smaller PNG. |
| Reference image | `Reference image <file> not found; its placement is kept` | Restore the file, or remove the image. |
| Reference image | `This map's reference image record was written by a newer TED-Edit or cannot be read; it is kept as it is and cannot be changed` | Open the map in the newer TED-Edit. |
| Reference image | `The reference image now lies outside the map; its placement is kept` | After a Shift or Rotate Map: Fit or Place it again. |
| Checkpoints | `Finish the stroke first, then make a checkpoint` | Release the mouse first. |
| Checkpoints | `History jump refused while a stroke is open` | Release the mouse first. |
| Checkpoints | `A checkpoint needs a name`, `A checkpoint named "<name>" already exists` | Choose another name. |
| Checkpoints | `20 checkpoints at most; delete one first` | Delete one. |
| Checkpoints | `Checkpoint "<name>" dropped: its entry fell out of the 200-entry history` | The entry is too old to reach. |
| Checkpoints | `Checkpoint "<name>" dropped: its entry was undone and replaced by a new edit` | The edit it named is gone. |
| Favourites | `Choose a type to place first` | Choose a type to place. |
| Favourites | `This type is already a favourite`, `This type is not a favourite` | Use the other command. |
| Favourites | `Not in this game or map` | The type is kept; it returns with a game or map that offers it. |

## Python console, macros and batch

**Tools > Python console** (after **Brush presets**) opens the Console: a
tab at the end of the Modern right panel, or the **Python Console** dock in
Legacy (hidden until you open it). It runs Python you type on the open map,
inside TED-Edit. **Tools > Macros** runs a saved snippet, and **Tools >
Macros > Batch run...** runs one over a list of map files.

**Security:** Scripts run inside TED-Edit with the same rights as the
editor: they can read and write any file you can and run any program. Run
only code you wrote or have read. TED-Edit does not sandbox scripts.

The one-undo-entry guard (see
[One undo entry, or nothing](#one-undo-entry-or-nothing)) holds against
changes a script makes through the public methods and attributes of `doc`
and `doc.history`: during a run they admit only their edits and read-only
queries, and refuse attribute assignment. It does not hold against code that rewrites TED-Edit's modules or classes,
uses private (`_`-prefixed) members or function internals
(`object.__setattr__`), plays `gc` or `__del__` tricks, or starts threads. A profile or trace function a script
sets ends with the script.

The Console holds an editor, **Run** (`Ctrl+Return` while the editor has
the focus), the **Time limit (s)**, the **Snippet** controls, the output log and
**Clear output**. The editor's text and the log are kept across interface
switches.

### What a script sees

Each run starts with a fresh set of names; nothing carries over from the
previous run.

- `doc`: the open map's document (`None` with no map open). Change it
  through its own methods, such as `doc.move_objects`, `doc.set_field`,
  `doc.replace_type`, `doc.place_prefab`, `doc.apply_shape`,
  `doc.set_playable_bounds` and `doc.reset_slope_passability`. During a run
  its attributes are read-only: assigning or deleting one (`doc.height_scale
  = 2`, `doc.light = ...`, `doc.sidecar = ...`) is refused, and the arrays it
  hands out (`doc.heights`, `doc.layers`, `doc.passability`, `doc.light`,
  `doc.protected`) cannot be written. Map state with no edit method, such as
  the baked light plane or the height scale, cannot be changed by a script.
  Changing one of its lists, dictionaries or sets in place
  (`doc.errors[...] = ...`, `doc.selection.add(...)`,
  `doc.recovery_hooks.append(...)`) or replacing an attribute through
  `vars(doc)` is refused at the script's next edit or at the end of the
  run, even if it was put back in between, and everything is put back.
  `doc.set_sidecar` takes only a sidecar built from TED-Edit's own types
  (`dataclasses.replace(doc.sidecar, ...)` with plain tuples, strings and
  numbers; no lists, dictionaries or sets). A sidecar read back with
  `tededit.sidecar.read` is taken as it is.
- `selection`: the selected object ids when the run started, as a tuple.
- `view`: a read-only snapshot taken when the run started: `view.centre`
  (the view's centre in world x and y, or `None`), `view.cursor` (the
  cursor's world position, or `None`) and `view.tool` (the current tool's
  name). It is never a window or widget.
- `provider`: the object types this map and game offer, as the editor uses
  them (`provider.choices()`).
- `write_plane(name, values, rows=None, cols=None)`: writes `values` into the
  plane `"heights"`, `"layers"` or `"passability"` over the window `rows` x
  `cols` (slices; the whole grid by default) and returns how many values
  changed. `values` must have the window's shape and hold whole numbers in
  the plane's range. A heights write reseats the objects on the terrain, as
  the Ramp tool does; on a map whose objects are read-only it refuses when an
  object in the window would have to move.
  [Protect regions](#protect-regions) keep their vertices.
- `select(ids)`: selects those objects when the run ends without an error.
  Locked, hidden and filtered-out objects are left out, and the status bar
  says `<n> objects not selected (locked, hidden or missing)` (`1 object` for
  one).
- `print(...)` writes to the output log. `input()` is not available: it
  fails with `input() is not available in scripts`.
- `np` (numpy), `math`, and TED-Edit's own modules `arrange`, `masking`,
  `object_ops`, `openness`, `paint_rules`, `raster`, `scatter`, `seeded`,
  `shaping`, `slope_rule`, `splines`, `symmetry` and `terrain`. Any other
  standard module can be imported.

Raise the heights of a 40 x 40 vertex window by 20 units:

```python
rows, cols = slice(40, 80), slice(40, 80)
write_plane("heights", doc.heights[rows, cols].astype(int) + 20, rows, cols)
```

Replace the type of every selected object:

```python
choice = next(c for c in provider.choices() if c.name.upper() == "PROP_TREE_01")
result = doc.replace_type(selection, provider, choice)
print(len(result.mapping), "objects replaced")
```

### One undo entry, or nothing

A run that changes the map adds exactly one undo entry, **Script**: Undo
puts back the map as it was before the run, and Redo the map as the run
left it. The views update once, when the run ends. These end a run without
any change, without an undo entry, and with the dirty flag and the Redo list
as they were:

- a run that changes nothing, including one that only reads or takes
  snapshots (`doc.history.capture_objects()`): whether a run changed the map
  is decided from the map's contents at the end, not from what it captured;
- a syntax error (nothing runs);
- any exception the script does not catch, including `exit()`,
  `sys.exit(...)`, `quit()` and `KeyboardInterrupt`;
- the time limit, or Cancel in a batch;
- a direct write to a plane or to `doc.protected`: during a run they are
  read-only, so `doc.heights[3, 3] += 1` fails at once with `ValueError:
  assignment destination is read-only`;
- assigning or deleting an attribute of `doc` or `doc.history`: refused at
  once with `This command can't join the script's single undo entry; run it
  from its menu after the script`;
- any other change made around the document's methods: a plane,
  `doc.light` or `doc.protected` changed another way (its flag set back, its
  dtype, shape or strides changed, its buffer replaced) or a list it
  holds changed in place (`doc.pending_operations.pop()`). The document's next command, or
  the end of the run, fails with `The script changed doc.<plane> directly;
  write planes with write_plane() so the change is undoable`, `The script
  changed doc.light directly; change it through the document's methods` or
  `The script replaced doc.<attribute> directly; change it through the
  document's methods`, before it changes anything, and everything is put
  back as the document last left it;
- an uncaught refusal of undo control: the run owns its one entry, so
  `doc.undo()`, `doc.redo()`, `doc.end_stroke()`, `doc.begin_stroke(...)`
  and the history's `undo`, `redo`, `begin_stroke`, `end_stroke`,
  `cancel_stroke` and `abandon_stroke` fail with `This command can't join
  the script's single undo entry; run it from its menu after the script`,
  before they touch anything, whatever the script has done to `doc.history`
  first. A script that catches the error keeps its run as it was.

The log shows the traceback, naming your script's lines (`<console>` or
`<snippet NAME>`) and no frame of TED-Edit's runner. The status bar shows
`Script done: one undo entry`, `Script done: no change`, `Script failed:
<the error's last line>; nothing changed` or `Script stopped after <n> s;
nothing changed`. When the history keeps no undo entries, a run that changes
the map shows `Script done: the map changed; no undo entry is kept`. If an
error comes after the run's change was committed (a change callback that
fails once the run has ended, say), the status bar shows `Script failed:
<the error's last line>; its one undo entry was kept`, or `Script failed:
<the error's last line>; the map changed; no undo entry is kept` when the
history keeps no entries.

When a document method that joins the Script entry in several steps
(`apply_shape`, `replace_type`, `place_prefab`, `set_playable_bounds`,
`set_sidecar` or `clear_layer_colors`), or a `with doc.grouped(...)` block,
fails part-way and your script catches the error, the map goes back to
where it was just before that call or block; the rest of the run is kept. When nothing else in the run changed the map, the run ends
as `Script done: no change` and the Redo list is kept, as after a failed
edit in the editor.

A run that changes the map and then changes it back (a plane window written
back, an object moved back, a setting or the sidecar set back) shows
`Script done: no change` and adds no entry, but still clears the Redo list,
as any edit does.

Commands that cannot be part of one undo entry are refused inside a script.
During a run the document and its history admit only their edits (the
methods that join the Script entry) and their read-only queries; every other
method of `doc` and `doc.history`, and opening another map, is refused
before it reads or changes anything. An uncaught refusal ends the run like
any error:

| Inside a script | Refusal |
|---|---|
| `shift_map`, `rotate_map`, `resize_map`, `convert_water`, `reset_passability`, `load_height_map`, `recompute_height_map` | `Whole-map transforms can't run inside a script (they can't join its undo entry); run them as commands from the Tools menu` |
| `import_region`, `plan_path`, `apply_path`, `mirror_half`, `replay_from_checkpoint`, `compute_shadows` | `This command can't join the script's single undo entry; run it from its menu after the script` |
| `save`, `save_copy`, `undo`, `redo`, stroke control, `verification_check`, any other method that is not an edit or a query | `This command can't join the script's single undo entry; run it from its menu after the script` |
| Assigning or deleting an attribute of `doc` (`height_scale`, `light`, `objects`, ...) or of `doc.history` (`max_entries`, `stroke`, ...), reading `doc.history.last_restored` | `This command can't join the script's single undo entry; run it from its menu after the script` |
| `doc.history.capture(name, rows, cols)` of a plane other than heights, layers or passability | `A script's undo entry holds only the heights, layers and passability planes` |
| `doc.history.capture(name, rows, cols)` whose `rows` or `cols` is not a slice with step 1 inside the plane holding at least one value | `A capture window is a slice with step 1 inside the plane, holding at least one value` |
| `doc.set_sidecar(value, ...)` with a value not built from TED-Edit's own types (a subclass, a list or a dict for a tuple, another object) | `A script's sidecar is built from TED-Edit's own types only (no subclasses; tuples, not lists)` |

The run keeps its own record of what it changed, the Redo list it found and
the history's settings, and builds its undo entry (or puts everything back)
from that record alone. Changing the contents of `doc.history.stroke` has no
effect on the outcome.

Change callbacks (`doc.callbacks`, `doc.history.callbacks`) are held while
the script runs and called once after it ends, so none runs inside a run. A
script cannot add, remove or replace a callback: the change is refused at
its next edit or at the end of the run (`The script replaced doc.callbacks
directly; change it through the document's methods`, or
`doc.history.callbacks`), and the lists go back to what they were.
Scripts are not sandboxed: a thread a script starts can keep running after
the run ends, and acts as your own code would in the editor, outside the
run's single undo entry.

### The time limit

**Time limit (s)** (1-3600 s, 30 by default) applies to the Console, the macros
and each map of a batch; it is kept between sessions. At the limit the
script is stopped and the run changes nothing. The limit stops Python code
only: a call that waits inside a library (`time.sleep`, a network read, a
large numpy operation) stops when that call returns. The stop arrives as an
exception that is not an `Exception`, so `except Exception:` lets it
through. A script that catches `BaseException`, or uses a bare `except:`,
inside an endless loop can swallow every stop: the time limit then cannot
end it, and the editor has to be closed (in a batch, Cancel ends the map's
worker process after 2 s). Catch `Exception` instead. While a box holds an
incomplete number, Run is disabled with `Time limit: type a number from 1
to 3600`.

A Console run blocks the editor until it ends, with a wait cursor, because
the run is one undo entry and nothing may edit the map in between. The
Console therefore has no Cancel button: the time limit is its cancel.

### Snippets and Tools > Macros

**Save...** stores the editor's text as a snippet under a name you type
(at most 80 characters; an existing name asks before it is replaced),
**Load** puts a snippet's code in the editor and **Delete...** removes one.
Snippets live in `snippets.json` in your user library, beside
`brush_presets.json`, and are shared by every map and window; another
window's save is seen at the next use.

**Tools > Macros** lists the snippets by name; choosing one runs it on the
open map, exactly as the Console runs it. When a macro fails, the Console
opens with the traceback. With no snippets the menu says **No saved
snippets**.

A `snippets.json` that cannot be read, or that a newer TED-Edit wrote, is
shown read-only with its reason in the Console, the Macros menu and the
Batch dialog, and is never rewritten; the Console still runs its own text.
Snippets the editor cannot read are kept in the file and written back
unchanged.

### Batch run

**Batch run...** opens a modeless window (you can keep working while it
runs):

1. **Add maps...** or **Add folder...** (its `.ted` files) build the list; a
   file is listed once however it is spelled. **Remove** and **Clear** edit
   it.
2. **Snippet**: `Console text` (the Console editor's text) or a saved
   snippet.
3. **Output folder**: each changed map is written there under its own file
   name. A map the snippet did not change is not written. An existing file
   in the output folder is never replaced, a sidecar of an output map's
   name (`<name>.tededit.json`) included.
4. **Overwrite originals** instead saves each changed map over its own
   file, keeping a `.bak` backup beside it as **File > Save** does. Run asks
   `Save over <n> original maps? Each gets a backup.` first. When the
   snippet changed only a map's sidecar, the map file is left as it is and
   only the sidecar beside it is saved over, with no backup of either; its
   row reads `Saved over the original` without a backup name.
5. **Time limit (s)**: the same limit as the Console's (see
   [The time limit](#the-time-limit)), applied to each map.
6. **Run**. Each map is opened as its own document, one at a time in a
   separate background process, never the map open in the window, so the
   editor stays responsive; the progress bar counts the maps. **Cancel**
   stops the running map's script and marks the maps not started as not
   run. If the background process has not stopped 2 seconds after Cancel
   (a script waiting inside a call, or a map still opening), it is ended
   and its unfinished maps are marked not run; a map being saved at that
   moment finishes its save first, so no partial file is left. Run is
   enabled again once the batch has ended. Closing the window cancels the
   batch too and ends a background process still running 2 seconds later.
   A new Run waits for the batch it replaces to end before its first map.

The inputs are taken when you choose Run; changing the Console text or the
library afterwards does not change a running batch. Run stays disabled with
the reason while `Add maps first`, `Choose an output folder, or tick
Overwrite originals`, `The output folder no longer exists; choose another`,
`The snippet is empty` or `No snippet named <name>` holds. Before Run, the
table already shows each map that will be refused.

A map's sidecar is saved beside its output map, as **File > Save As** does.
A map listed while it is open in the window is read from disk, without the
window's unsaved changes.

Batch documents have no footprint, occupancy or `Layer_Z_Adjust` hooks (the
window sets those for its own map only): **Cell Snap** and occupancy-aware
placement do not apply in a batch. The batch process loads no game data:
`provider` offers the map's own object types and their names only. `view` is
`None`, `selection` is `()`, and `select()` only prints `select() is ignored
in batch runs`.

Each map gets one row (**Map**, **Result**, **Details**), in list order,
and one map's failure never stops the others or touches their files:

| Result | Details |
|---|---|
| written | `Written to <output path>` |
| overwritten | `Saved over the original; backup <backup name>` (no backup for a change to the sidecar only) |
| unchanged | `No change; nothing written` |
| refused | `<name> is not a .ted map`, `<name> no longer exists`, `This map is open in the editor window; save or close it there, or untick Overwrite originals` (with Overwrite), `The output would replace the original; tick Overwrite originals or choose another folder`, `<name> already exists in the output folder; choose an empty folder or move it` (the output map, or its sidecar), or `Another map in this batch is written as <name>` (also with Overwrite, for a map listed twice) |
| failed | `Cannot be opened: <reason>`, `Script failed: <error>; nothing changed`, `Not saved: <reason>` (the map's checks refused the save; nothing was written), `<name> already exists in the output folder; ...` or `The output folder no longer exists; choose another` (found again just before the save) |
| stopped | `Script stopped after <n> s; nothing changed` |
| cancelled | `Script cancelled; nothing changed`, or `Cancelled before saving; nothing written` (Cancel came after the script ran, before its save began) |
| not run | `Not run (cancelled)` |
| failed | `The batch worker stopped: <reason>` (the background process ended before it reported the map) |
| failed | `Failed: <reason>` (an unexpected error while the map was processed) |
| cancelled | `Cancelled` (Cancel stopped the map while it was being processed) |

A written map whose sidecar could not be saved adds `; sidecar not written
(<reason>)`; a map read from disk adds `; read from disk; unsaved changes in
the window are not included`. At the end the status bar says `Batch done:
<w> written, <u> unchanged, <f> failed`: written counts the written and
overwritten maps, and failed counts the refused, failed and stopped ones.
When any map was cancelled or not run, `, <n> not run` follows, counting
those maps.

Under the rows, a read-only details pane shows the selected row in full:
its message, then what its snippet printed and, for a failed map, the
traceback. The Details cell's tooltip carries the same text. Before Run,
the pane shows the selected map's planned refusal; a new Run clears it
until the selected map has a result.

The output folder is checked again just before each save, but a file
another program creates in the moment between that check and the save can
still be replaced.

### Messages for the console, macros and batch

| Where | Message | What to do |
|---|---|---|
| Console | `Finish the stroke first` | Release the mouse, then run. |
| Console | `A script is already running` | Wait for the run to end. |
| Console | `Time limit must be a whole number of seconds from 1 to 3600` | Type a limit in the range. |
| Console | `The saved script time limit could not be read; using 30 s` | Shown once at start; set the limit again. |
| `write_plane` | `write_plane: values have shape (<r>, <c>); the window is (<r>, <c>)` | Pass values of the window's shape. |
| `write_plane` | `write_plane: heights values must be whole numbers from -32768 to 32767` (or the layers and passability ranges) | Round and clip the values. |
| `write_plane` | `write_plane: this map has no passability plane` | The map has no such plane. |
| `write_plane` | `write_plane: open an editable land map`, `write_plane: no map is open` | Open an editable land map. |
| `write_plane` | `write_plane: unknown plane '<name>'; use heights, layers or passability` | Use one of the three names. |
| `write_plane` | `write_plane: rows must be a slice` (or `cols`) | Pass a slice, such as `slice(40, 80)`, not a number or a list. |
| `write_plane` | `write_plane: rows must be a non-empty slice with step 1` (or `cols`) | Pass a plain slice. |
| `select` | `select: ids must be whole numbers` | Pass object ids, such as `selection` or a list of integers. |
| `input` | `input() is not available in scripts` | Set the values in the code instead. |
| Snippets | `A snippet needs a name`, `A snippet name has at most 80 characters` | Type another name. |
| Snippets | `A snippet has at most 1000000 characters` | Shorten the code. |
| Snippets | `No snippet named <name>` | It was deleted elsewhere; choose another. |
| Snippets | `snippets.json could not be read; fix or move it to save snippets` | Fix or move the file; it is never rewritten. |
| Snippets | `snippets.json was written by a newer TED-Edit` | Use the newer TED-Edit to change the snippets. |
| Snippets | `<n> unreadable snippets kept but not shown` | Those snippets stay in the file; fix them there. |
| Snippets | `The snippet library was not saved: <reason>` | The file could not be written; nothing changed. |

## Command line

Two commands check or preview a map without opening the editor. Run them
with Python from the source folder (`py -m tededit lint ...`) or through the
`tededit-cli` command an installed package provides. Neither writes the map,
its sidecar, TED-Edit's settings or your user library. A map file that is
itself named `lint` opens in the editor as `.\lint`.

```powershell
py -m tededit lint MAP [--mod DIR] [--game DIR] [--mirror MODE] [--full] [--json]
py -m tededit preview MAP OUT.png [--size N] [--mod DIR] [--game DIR]
```

**lint** runs Check map's rules and prints one line per finding (severity,
rule, place, message), errors first, then the summary line:

- Game data loads only with `--mod` or `--game`, so a plain `lint` is quick.
  Without it, C3 and C4 report "Skipped". `--game` names the game folder;
  with only `--mod`, TED-Edit looks for the game as the editor does and
  names the folder it found on the error stream. A
  folder that does not exist, or game data that cannot be read, stops the
  command with exit code 2; it never runs without the game you asked for.
- C12 uses the game camera values from the game data that `--game` or
  `--mod` loads, and the built-in FoC values otherwise, as its message says.
- C6, the balance path search, runs only with `--full`; otherwise one info
  line says it was skipped.
- `--mirror` (`Off`, `X`, `Y`, `Diagonal`, `180°` or `4-way`; default `Off`)
  is the mirror mode rule C11 compares against.
- `--json` prints `{"format": 1, "map", "summary", "errors", "warnings",
  "info", "findings": [...]}`, each finding with `rule`, `title`,
  `severity`, `confidence`, `message`, `objectids` and `position` (world x
  and y, or null for the whole map).

**preview** renders the terrain-only lobby preview, as **Test in game**
writes it, to a PNG of `--size` pixels a side (512 by default). It needs a
desktop with OpenGL 3.3: without it the command writes nothing and exits
with code 3, rather than the editor's simpler software image. `OUT` must end
in `.png` and must not be the map itself (nor a hard link to it or a data
stream on it), and `--size` is at most 16384. `--game` or `--mod` adds the
game's terrain textures.

Exit codes: 0 when no finding is an error (warnings allowed), 1 when one is,
2 for a usage mistake, an unreadable map or game data, or a map that was not
fully checked (a rule failed to run, or could not read something the map
stores: the object list, the heightfield, the passability grid, the playable
bounds, the AI zones or the tracks), and 3 when the GL preview is
unavailable. A check skipped on purpose (C6 without `--full`) or a feature
the map does not have (no AI zones, no playable bounds) is not a failure.

## Known limitations

- Space maps have no land terrain tools, lighting bake or feature authoring.
  Their settings panels allow only writable fields applicable to space.
- Track display flags and spacing are shown read-only; Petroglyph's editor
  has no control for them either.
- **Generate zones** runs Automatically Generate AI Hint Zones on the whole land map,
  including maps with no zones. **Preserve existing zones** is checked by default: it
  keeps loaded zones and generates zones only for uncovered playable cells. Uncheck
  it to replace every zone. Connections are rebuilt either way. The status bar shows
  the resulting zone count; a warning names any crash guards and explains that
  Petroglyph's editor would crash and TED-Edit applied safe fallbacks. With Preserve on,
  output matches Petroglyph's editor byte for byte on Polus, Shola and Hoth. With it
  off, Polus matches in every field except zone IDs (the editor uses memory addresses;
  TED-Edit numbers them) and the connection order those IDs determine.
- The 2D view previews decals with their atlas slot and tracks with their
  texture on the editor's ribbon mesh, using the editor's texture stretch and
  opacity rules. Both views honour decal render modes: modes 3 and 6
  multiply, modes 1 and 4 add, mode 0 is opaque, and other modes use
  alpha-over. Stencil Darken (8, 9) and Heat (10) are skipped: the editor
  draws them only inside stencil shadows or as screen distortion. Depth and
  bump effects are approximated. The 2D view shows tracks unlit at time zero.
  The 3D view drapes decals on the terrain and draws tracks as their own
  meshes, lit like the terrain with the track shader's specular highlight,
  and animates U and V scroll as the editor does.
- Cinematic fog uses clip-space distance when looking through the cinematic
  camera. Colour comes from mini `0x01` (decompiled). Spline and Linear keys
  use eased lerps; Cut and Rotate hold. A single fog key activates at its frame.
  Before several fog keys, TED-Edit clamps to the first values; the engine can
  extrapolate or divide by zero.
  With game data configured, **Preview actor animations** (on by default) attaches
  linked keys to `MuzzleA_00` or `MuzzleA_01` during the latest applicable Events
  dock Animation clip, then adds the key offset without rotating it. The dock
  shows the bone and file or a missing-data note. Missing bones use the object
  position with the unrotated offset; unavailable assets use ordinary heading
  resolution. Attachment holds at `max(0, frame_count - 2)` after the clip finishes.
  Preview starts with no previous animation, so no crossfade applies. It
  uses uniform model scale.
  A missing linked object uses the stored camera-key position without erasing the link.
- Empty Camera or Target tracks use the world origin. A camera-only cinematic
  can override the 3D view. FOV defaults to 55 degrees and roll to 0 before the
  first key. All scalar transitions except Cut use eased linear interpolation.
  Roll Cut preserves an engine quirk: the held degrees equal the stored value
  times `180 / pi`.
- Unrecognized cinematic tracks and recording entries are preserved for
  saving, but aren't editable.
- Events preview destinations only. Kill doesn't play in game, game replay
  IDs differ from map IDs, and Petroglyph's editor drops Deploy and UnDeploy.
