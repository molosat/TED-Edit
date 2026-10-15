# Native D3D9 terrain renderer

TED-Edit can load the game's compiled D3D9 effects into a native child HWND in
its 3D tab. Phase 1 draws land terrain with `TerrainRenderBump`, technique
`bump`, using the editor recipe in the design notes.
Phase 2 draws decals and tracks after it through the game's Prim effects,
using the design notes.
Phase 3 draws water, lava and ice through `TerrainWater/Lava/Ice`, with
reflection, refraction and sky-cube render targets, using
the design notes.
Phase 4 draws the sky domes from the game's ALO models and clears to the map's
colour, using the design notes; space maps open with their
star sphere and nebula.
Phase 5a draws the map's objects as static ALO meshes through the game's mesh
effects (planets and asteroids included), using
the design notes. Phase 5b adds skinned meshes, trees,
grass and the engine's mesh LOD choice, using
the design notes. Phase 6 adds the objects' stencil shadow
volumes and the shadow darken pass (hard, or soft with a blur), using
the design notes.
OpenGL remains the default and provides an approximate fallback.
Choose **Settings > 3D renderer > Direct3D 9 (game shaders, experimental)**
to use it. If the DLL or its runtime cannot load, or Qt is not using the
Windows platform, the application reports the reason and tries OpenGL.
The standalone `d3d_spike` command remains available for diagnostics.

## Build and run

Use Windows, 64-bit Python 3.12 with the project's numpy/PySide6 dependencies,
Visual Studio 2022 Build Tools with the C++ workload and Windows SDK, and the
June 2010 DirectX SDK. The build script expects these directories:

```
C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools
C:\Program Files (x86)\Microsoft DirectX SDK (June 2010)
```

Install the June 2010 DirectX runtime's x64 D3DX9_43.dll and the VC++ x64 runtime
on the machine running the spike. The modern Windows SDK alone does not provide
D3DX9. No game assets are bundled.

From the repository root, in cmd.exe:

```bat
native\tedrender\build.cmd
set TEDEDIT_GAME=C:\path\to\Star Wars Empire at War\corruption
py -3.12 -m tededit.tools.d3d_spike C:\maps\MAP.ted
```

`TEDEDIT_GAME` is optional when `find_game_roots()` finds the installation.
The map loader also needs TED-Edit's usual kernel setup. Use a land map with
at least two height samples on each axis. Missing colour textures use grey
and produce a diagnostic; missing normal maps use a flat normal texture.
Unset `QT_QPA_PLATFORM` if it selects offscreen or minimal.

The script calls `vcvars64.bat`, compiles with `/LD /O2 /EHsc /W4 /std:c++17 /MD`,
and links d3d9.lib, d3dx9.lib and user32.lib. It writes
`tededit/native/tedrender.dll`; intermediates go into `native/tedrender/build`.
The source includes windows.h before the legacy DirectX headers to avoid mixing
their Windows definitions. vcvars supplies the Windows SDK include paths.
The script appends the DX SDK to `INCLUDE` after those paths. This deliberately
uses `INCLUDE` rather than `/I` for the DX SDK, because MSVC searches every `/I`
before `INCLUDE`; `/I` would defeat the requested Windows SDK precedence.

## Game data and shader iteration

Use **Settings > Choose mod folder** to mount a mod root containing `Data`.
**Clear mod folder** restores the base game layers. `GameData(root, mods=[...])`
mounts each mod above the selected install and its base-game fallback; the last
mod wins. Each layer's loose files override its own manifest-ordered MEGs.
Background name, template, feature and terrain texture loading use these mounts.

`EffectLibrary.resolve("TerrainRenderBump.fx")` searches the compiled name in
`DATA/ART/SHADERS/`, then `DATA/ART/SHADERS/TERRAIN/`, then
`DATA/ART/SHADERS/ENGINE/`. GameData selects the highest layer for each candidate.
The resolver returns `(data, path, loose)`. Winning loose files are watched for
changes, including saves that replace the file. A successful reload rebinds the
scene parameters. A failed reload retains the previous effect and reports the
D3DX diagnostic in the status bar.

## Offscreen capture

```bat
py -3.12 -m tededit.tools.render_capture C:\maps\MAP.ted --out out.png --width 1280 --height 720 --game C:\game\corruption --mod C:\mods\Example --camera map --fov 55
py -3.12 -m tededit.tools.render_capture C:\maps\MAP.ted --out out.png --camera 34,70,200,300,0,460
```

`--game` uses install discovery and `TEDEDIT_GAME` when omitted. `--mod` is
optional. The default camera is the saved map camera. An explicit pose has
pitch/yaw in degrees, then target x/y/z and distance in world units. Width and
height default to 1280 and 720. The tool creates a hidden native QWidget for the
device HWND, shares `TerrainScene`, `PrimScene`, `WaterScene` and `SkyScene`
with the 3D tab (and `ObjectScene`), and writes PNG through QImage. `--no-prims` leaves out decals and tracks; `--no-water`
leaves out water, lava and ice (drawn with the scroll clock at 0); `--no-sky`
leaves out the sky domes and the map's clear colour (the pre-Phase 4 frame);
`--no-objects` leaves out the map objects (the pre-Phase 5 frame). Space
maps are accepted and use the space camera planes (near 10, far 100000).
It never shows the window or presents a frame. Missing DLLs and invalid scene
inputs produce a clear stderr diagnostic and a nonzero exit code.

## Terrain inputs and verification

`TerrainScene` is shared by the view and capture tool. It builds one mesh per
31 x 31 cell chunk, with 1024 vertices and one uint32 index buffer containing
all of that chunk's layer passes. Chunks are row-major, passes ascend by slot,
and cells use the editor's diagonal and triangle order. Each pass binds its own
32 x 32 binary blend map, textures, texgen and materials through an effect
parameter block. Vertex colours are white; the retail terrain shader ignores
baked light bytes. Sky, objects and shadows are not drawn yet.

Lighting uses the current environment marker through the kernel, including
sun diffuse/specular, fill SH matrices, fog and cloud planes. Original colour,
normal and cloud DDS/TGA bytes resolve through the active game/mod mounts and
are decoded by D3DX. Effect reload rebuilds all pass parameter blocks before
replacing the old effect. Failed reloads retain the existing scene.

THEORY: layer `hole` corresponds to the exclusion byte +0x82, and `hard_edge`
to +0x81; partial final chunks clamp repeated vertices; cloud planes use inverse
wind_size with zero heading/scroll; an unreadable current marker falls back to
environment 0. These are isolated and commented in the Python modules.

Left drag orbits, middle drag or shift-left drag pans, the wheel zooms, and R
resets the terrain home view. View > Map camera restores the saved pose. The
camera is RH, Z up, with horizontal FOV 55 degrees and near/far 1/60000.
The viewport follows its pane's aspect; `render_capture --editor-stretch`
reproduces the editor's fixed 4:3 frame for comparisons. Matrices are float32
D3DX row-vector matrices: `point @ world @ view @ projection`.

## Decals and tracks (Phase 2)

`PrimScene` (`tededit/d3d/prim_scene.py`) follows the terrain in the editor's
order: every track (marker lines, ribbon, spline; tracks in reverse map order,
as the editor draws a loaded map), then one decal batch per render mode,
ascending. Geometry, colours and states come from `tededit/d3d/prims.py`, a
float32 port of the editor's code with no Qt or DLL. Each mode loads its Prim
effect from `DATA/ART/SHADERS/ENGINE/` and runs its first valid technique, as the
editor does. Every frame sets WORLD identity, the camera's VIEW and PROJECTION,
three directional lights and PrimDiffuseAlpha's material. Decal modes 0–2
keep their techniques' `Lighting = false` (pass41 D5, a design decision not to
copy the editor's left-over-material quirk). Decals bind
`D_MASTER_DECAL` on stage 0; ribbons bind their track texture and a
D3DTS_TEXTURE0 scroll. Modes 8, 9, 10 and 13 are skipped and reported. Effect
hot reload covers the Prim effects. Map decals are drawn although the editor
draws only decals placed in its session (pass41 D1, a flaw not copied).

## Water, lava and ice (Phase 3)

`WaterScene` (`tededit/d3d/water_scene.py`) follows the prims. Its inputs come
from `tededit/d3d/water.py`, a float32 port with no Qt or DLL: the terrain
fields and scroll banks, the per-mode constants and texture roles, the chunk
meshes (FVF 0xD2, cells with a corner below the level, the editor's
shore-fade vertex alpha) and the mirrored and oblique-clipped pass cameras.
Each frame, for the modes that need them, it clears the 128² sky cube's six
faces to `water_sky_color`, then renders the 512² reflection (Water, Ice) and
refraction (Water) targets from the terrain chunks' baked textures through
`TerrainRenderBaked` t0, then draws the wet chunks through the mode's effect,
technique t0. The 256² baked chunk textures are rendered once per terrain
rebuild with the editor's top-down orthographic camera, ambient 0.5 and a
white cloud texture. Missing water textures use white and are reported;
other failures suspend the water and report "Water not drawn" while the
terrain keeps drawing. The Layers dock Water toggle is the editor's View
Water. Phase 4 renders the sky domes into the cube faces and Ice's reflection;
objects (P5) are not in the passes yet.

## Sky domes (Phase 4)

`SkyScene` (`tededit/d3d/sky_scene.py`) draws the environment's primary and
secondary domes. `tededit/d3d/sky.py` (no Qt or DLL) resolves the dome types
from the game XML, reads their ALOs through `tededit/alo.py`, and computes
each sub-mesh's world (the terrain box centre or the space origin, the dome
angles, `Scale_Factor` and the mesh's bone; the sun billboard faces the eye),
its `m_sphAll` per pass and its engine constants. The background texture
request parses the models and textures (`SKY_ASSETS_KEY`). Each item has one
effect instance per pass (main, cube, reflection). Order: `In_Background`
domes (space) first without depth writes, then terrain, prims and the opaque
sky meshes, water, and the transparent sky meshes. The cube faces draw the
domes at the origin with the sun at intensity 0.5 and `m_time` 0. Land frames
clear to `water_sky_color`; space frames clear to black (the editor keeps the
previous map's colour). A missing texture uses white; a missing effect or
mesh drops that item; each is reported as "Sky not drawn: ..." while the rest
of the view keeps drawing. Planets, asteroids and the domes' particle proxies
are Phase 5 (planets and asteroids are drawn by Phase 5a as map objects).

## Map objects (Phase 5a)

`ObjectScene` (`tededit/d3d/objects_scene.py`) draws the map's objects. Its
inputs come from `tededit/d3d/objects.py` (no Qt or DLL): the object request
(the map's type CRCs), the type resolution (`Land_Model_Name` or
`Space_Model_Name`, `Scale_Factor`, `In_Background`, damage thresholds and
alternates, `No_Colorization_Color`, capture-point and build-pad behaviours),
the factions' colours, each object's world (position, z rotation + 90°,
`Scale_Factor`, the mesh's bone; billboard mode 5 bones turn with the wind
heading), the drawn sub-meshes (the damage alternate for the object's
health, hidden meshes and meshes on invisible bones left out; collision
meshes drawn), team colour and the per-frame and per-draw constants. The
ALOs and textures load in their own background task (`load_object_assets`,
"Loading map objects…"), cached by name in an `ObjectAssetCache` that lives until the game or mod
folder changes; each failure is reported per item and the rest still draw.

Each (model, mesh, sub-mesh, background) gets one effect instance and its
engine technique (`tr_select_engine_technique`: the first technique that
validates with a LOD annotation up to DX9), its phase and vertex type from the
effect's `_ALAMO_RENDER_PHASE` and `_ALAMO_VERTEX_TYPE` strings, a declaration
mesh (`tr_set_decl_mesh`) in the ALO format's layout, and its material values
and textures set directly on that effect. Each visible draw records one block of
frame and per-object constants (`tr_record_block`); blocks are re-recorded
only when the camera, lighting or that object change. Object edits re-place
only the changed objects; materials survive a rebuild when their model and
textures are unchanged. Effects load within a 25 ms budget per frame so the
GUI stays responsive. Order: `In_Background` objects (space planets) with the
background sky, then a depth-only clear (topology 2), terrain, prims, the
opaque objects (TerrainMesh first), the opaque sky, water, the transparent sky
and the transparent objects sorted back to front. Objects outside the view
frustum are culled. Shadow, heat, occluded and collision effects are never
drawn. The Layers dock Objects toggle is the editor's Hide Objects.

## Skinned meshes, trees, grass and LOD (Phase 5b)

Phase 5b draws the families Phase 5a left out:

- **LOD:** every mesh LOD of an object is placed, and each frame picks one per
  object as the engine does: the object's model box (every mesh's bounds through
  its bone) is placed in the world, and the largest squared screen distance
  between its centre and the centre moved by one world-axis extent, times
  4 × 10.995574, gives a factor f in [0, 1]. The drawn LOD is
  clamp(int((maxLod + 1) · f), 0, maxLod); meshes without `_LOD` draw at
  every LOD. Higher LOD numbers are more detailed.
- **Skinned (RSkin*):** the editor draws placed units in their rest pose. The
  sub-mesh's `alD3dVertRSkin*` declaration packs the normal as SHORT4
  (trunc(n · 16384), w the palette index) and, for RSkinNU2, the UV as SHORT2
  (trunc(uv · 4096)). The block carries `SKINMATRIXARRAY`: 24 row-vector 4×4
  matrices (entry 0 identity, every other the object's placement) that D3DX
  stores as the effect's float4x3 palette. Members a company spawns around
  itself are not drawn; the status line counts the companies.
- **Trees (`Tree.fx`):** each draw's block also carries `WIND_BEND_VECTOR`,
  computed from the scene clock (seconds since the view started, wrapping at
  28800 s), the map's wind (`wind_speed` along `wind_heading`) and the object's
  box centre and scaled height. When only the clock moves, the tree blocks
  alone are re-recorded.
- **Grass (`Grass.fx`):** `alD3dVertGrass` (SHORT2 UV, the clump centre as a
  second texture coordinate) and `WIND_GRASS_PARAMS` among the frame constants.
  Grass, whose phase is SemiOpaque, sorts with the transparent draws.

The frame's camera, lighting, fog, FOW and wind values are set once on each
effect when they change (`tr_set_values`); each draw's block holds only its
per-object values. All visible draws' blocks are recorded in one call per
layout (`tr_record_blocks`), as direct blocks (the values and their setters,
applied by the draw) rather than D3DX parameter blocks, and replaced in place so
their IDs stay. The scene keeps the ready draws in flat arrays, so culling, the
LOD choice, sorting and the draw records are vectorized; `Renderer._draws`
converts uniform draw lists in one numpy step. The objects' reflection cube is
re-rendered only when the sky, its lighting or the device changed
(`tr_reset_generation`). Pass the trace's `m_time` to
`render_capture --time` to match an editor frame's wind.

## Shadows (Phase 6)

Phase 6 draws shadows:

- **Volumes:** every `MeshShadowVolume` / `RSkinShadowVolume` sub-mesh of a
  placed object, through the game's effect (technique `t0_zfail`: two-sided
  z-fail stencil, ref 1, masks 0x3f, colour writes off). They draw after the
  opaque sky and before the water. Frame constants add
  `SHADOW_EXTRUSION_DISTANCE` (200, 0, 0, 0), and the volumes' projection
  carries the shadow phase's depth bias (P[3][2] + 0.001). They are culled by
  their bounds swept along the extrusion. Sun-facing card bones (billboard
  mode 4) turn away from the sun.
- **Darken:** one clip-space quad (topology 3) in the environment's shadow
  colour (env 0x17, alpha 0) through `StencilDarken.fx`: stencil NOTEQUAL 0,
  mask 0x4f, ZERO/SRCCOLOR. It is drawn only when volumes were drawn.
- **Soft shadows** (off by default, as in the editor):
  `StencilDarkenToAlpha.fx` writes alpha 0 where the stencil is set; a frame
  copy (topology 4) copies the target, and `StencilDarkenFinalBlur.fx` samples
  the copy on stages 0–3 (texture `FRAME_TEXTURE`, -2) to blend the shadow
  colour by four blurred alpha taps. This needs destination alpha, so the
  window's back buffer is A8R8G8B8 where available (`tr_back_buffer_alpha`);
  the desktop format remains the fallback, and soft shadows then fall back to
  hard ones. Captures and targets are always A8R8G8B8.
- **Decal modes 8 and 9** now draw through their effects.

## Heat and bloom (Phase 7)

Phase 7 draws the editor's post passes. `PostScene`
(`tededit/d3d/post.py`) appends them after the transparent list:

- **Scene copy:** with Heat or Bloom on, topology 5 copies the frame (point
  StretchRect) into a full-size A8R8G8B8 target.
- **Heat** (on by default): topology 6 clears the colour only to 0x008080FF.
  The heat phase's objects (`MeshHeat`/`RSkinHeat`, farthest first) then
  draw, the frame is copied into the distortion target, and `SceneHeat.fx`
  draws a clip-space quad that samples the scene copy offset by the
  distortion (`DistortionAmount`, the effect's 0.25).
- **Bloom** (off by default): topology 7 switches the render target to a
  quarter-size target (truncated; no depth surface, its viewport). Three
  `SceneBloom.fx` instances, each restricted to one pass by
  `tr_set_effect_pass`, run the bright pass, four blur passes ping-ponging
  between two such targets (`BloomIteration` 0..3), and, after topology 7
  with -1 restores the frame and topology 2 clears depth, the ONE/INVSRCCOLOR
  combine. The editor sets the back buffer back between bloom passes; TED-Edit
  restores it once, with the same pixels (pass47 D5). `BloomCutoff`, `BloomStrength` and `BloomSize` are env 0x24, 0x23
  and 0x28.
- Each quad's `m_resolutionConstants` is (w, h, 0.5/w, 0.5/h) of its target.
- **Technique rules** (`FUN_140127800`): `tr_select_engine_technique` skips a
  technique whose `VENDOR_FILTER_0..9` annotation equals the adapter's vendor
  id (`tr_adapter_vendor`; on AMD, `SceneHeat` runs `t1_ati`). Every draw
  leaves out a technique's trailing pass annotated `AlamoCleanup`. Before
  Phase 7 such passes (Tree, Grass, terrain, water, sky) drew the geometry a
  second time.
- **Decal mode 10** (`PrimHeat`) draws with a copy of the frame before its
  batch bound to `SceneTexture`, which the engine leaves unbound (pass47 D3).

## Editor overlays (Phase 8)

Phase 8 draws the editor's overlays. `OverlayScene`
(`tededit/d3d/overlay_scene.py`) builds them from `tededit/d3d/overlays.py`:

- **View Passability / Wireframe:** `TerrainPassability.fx` loaded twice, each
  instance restricted to one pass by `tr_set_effect_pass`; every chunk's solid
  pass, then every chunk's wire pass, replace the terrain passes. FVF 0x152
  chunks carry the per-vertex colours; the material is bound as
  `materialDiffuse`/`materialSpecular`.
- **Brush blob and selection highlight:** FVF 0x142 triangle lists through
  `PrimAlpha`, the blob with `editor_select_overlay.tga` sampled at level 0
  only (MIPFILTER NONE: the editor's copy has no mips), the highlight with
  `select_overlay.tga`; the boundary is a `PrimOpaque` line list after the
  post tail.
- **View Wireframe** turns fog off for the whole frame
  (`TerrainScene.set_fog_off`).
- **Track ribbons** draw without depth writes (`PrimDiffuseAlpha` sets none,
  and every draw starts with them on).
- **Prim depth bias:** the engine draws prims with near 1.3 (k = −0.3). A
  state preset entry of kind 4 (`STATE_TRANSFORM`) sets D3DTS_PROJECTION to a
  matrix stored with `tr_set_texture_transform`; `PrimScene` stores the biased
  projection under id 4096 and puts the entry in its presets. Once
  `tr_set_fixed_function` has set the frame's world, view and projection,
  they are set again before each draw, so the bias stays with the draws whose
  preset selects it. The matrices are CPU-side and survive
  a device reset.

## C ABI and ownership

Every export is `extern "C" __declspec(dllexport) int __cdecl`. There is one
renderer per process, owned by the caller's child HWND. Call all functions on
the creating GUI thread and destroy the renderer before destroying that HWND.
The Python wrapper enforces thread ownership and supports explicit `close()`
and a context manager. The Qt widget cleans up on close and application exit.

| Exports | Contract |
| --- | --- |
| `tr_create(HWND, width, height)`, `tr_resize(width, height)`, `tr_destroy()` | Windowed D3D9Ex device with an A8R8G8B8 back buffer (the desktop format if that fails), D24S8 automatic depth/stencil, ResetEx on resize |
| `tr_back_buffer_alpha()` | 1 when the back buffer keeps destination alpha (A8R8G8B8), else 0 |
| `tr_load_effect(bytes, size, err, errlen)` | D3DXCreateEffect with a shared effect pool; returns effect ID |
| `tr_effect_technique(effect, name, len)` | Copies the selected technique name |
| `tr_effect_string(effect, key, out, len)` | Copies a string parameter such as `_ALAMO_RENDER_PHASE`; -2 when the effect lacks it |
| `tr_effect_fixed_function(effect)` | 1 when pass 0 of the selected technique binds no vertex shader (a fixed-function technique such as `MeshAlpha`'s), else 0 |
| `tr_select_engine_technique(effect, max_lod)` | The engine's choice: skips `max_viewport` techniques, LOD annotations above max_lod (FIXEDFUNCTION 0, DX8 1, DX8ATI 2, other 3) and techniques whose `VENDOR_FILTER_0..9` equals the adapter's vendor id, and selects the first that validates |
| `tr_adapter_vendor()` | The device adapter's PCI vendor id (0x1002 AMD, 0x10DE NVIDIA, 0x8086 Intel) |
| `tr_set_effect_pass(effect, pass)` | Restricts the effect's draws to one pass of its technique; -1 restores every pass but a trailing `AlamoCleanup` pass. Selecting a technique clears the restriction |
| `tr_set_technique(effect, name)` | Validate and select a named technique; terrain requires `bump` |
| `tr_create_alpha_texture(w, h, alpha)` | Copy uint8 alpha to white A4R4G4B4, falling back to A8R8G8B8; returns texture ID |
| `tr_begin_param_block(effect)`, `tr_end_param_block(effect)`, `tr_delete_param_block(id)` | Record setters; end returns an owned block ID; delete before releasing its textures |
| `tr_set_render_state_preset(id, pairs, count)` | Copy count uint32 D3DRS/value pairs |
| `tr_set_state_preset(id, quads, count)` | Copy count uint32 (kind, stage, state, value) records: kind 0 render state, 1 texture stage state, 2 sampler state, 3 material index, 4 transform (state D3DTS_VIEW, D3DTS_PROJECTION or D3DTS_WORLD set to the matrix stored under id value by `tr_set_texture_transform`) |
| `tr_set_prim_mesh(vertices, vertex_count, stride, fvf, indices, index_count, index_size)` | Copies raw FVF vertices and 16- or 32-bit triangle indices, or no indices (index_count 0) for line lists; returns mesh ID |
| `tr_set_fixed_function(world, view, projection, lights, light_count, materials, material_count)` | Per-frame row-vector matrices, up to 8 raw D3DLIGHT9 (104 bytes, enabled as lights 0..n-1) and 1–16 raw D3DMATERIAL9 (68 bytes); applied before every draw with material 0 |
| `tr_set_texture_transform(id, m16)` | Stores a matrix (id 0..65535) for draws to select as D3DTS_TEXTURE0, or for a kind 4 preset entry to set as a transform |
| `tr_load_texture(bytes, size)` | D3DX DDS/TGA decoder (cube DDS files, `DDSCAPS2_CUBEMAP`, become cube textures); returns texture ID |
| `tr_set_mesh(positions, normals, colors, vertex_count, indices, index_count)` | Copies xyz/xyz/D3DCOLOR arrays and uint32 triangle indices; returns mesh ID |
| `tr_set_decl_mesh(vertices, vertex_count, stride, elements, element_count, indices, index_count, index_size)` | Copies raw vertices with 1–16 stream-0 elements given as int32 (offset, D3DDECLTYPE, D3DDECLUSAGE, usage index) quads, and 16- or 32-bit triangle indices; the mesh owns its vertex declaration; returns mesh ID |
| `tr_set_matrix(effect, key, m16)`, `tr_set_matrix_array(effect, key, matrices, count)` | Row-vector float32 matrices; count is matrices, not floats |
| `tr_set_vector(effect, key, v4)`, `tr_set_float_array(effect, key, floats, count)` | Four-component vector or count scalar floats |
| `tr_set_texture(effect, key, texture_id)` | Binds an owned texture |
| `tr_record_block(effect, count, keys, sizes, values)` | Records a parameter block in one call: count NUL-separated keys, their float counts and the concatenated floats; 16 floats set a matrix, a multiple of 16 on a matrix-class parameter a matrix array, 4 a vector, any other count a float array; keys the effect lacks are skipped; returns the block ID |
| `tr_record_blocks(rows, effects, count, keys, sizes, values, ids, done)` | Records rows direct blocks with one layout (as `tr_record_block`): row i for effects[i] from values + i × (sum of sizes); ids[i] -1 for a new block or a block of that effect to replace in place; writes the IDs and the rows recorded to *done, and on a failure stops at row *done with its old block intact. Keys are looked up once per run of one effect, whose first row is also set on the effect so bad values fail here |
| `tr_set_values(effect, count, keys, sizes, values)` | Sets values laid out as `tr_record_block`'s on the effect itself, without a block |
| `tr_reset_generation()` | The number of successful device resets so far (each empties render targets) |
| `tr_render(r, g, b, draw_list, draw_count)` | draw_count records of ten int32 fields (below); clears colour/depth/stencil and runs every technique pass but a trailing `AlamoCleanup` pass (or the pass `tr_set_effect_pass` chose) |
| `tr_capture(width, height, draws, draw_count, r, g, b, out_rgba)` | Same draw records; writes width*height*4 top-down RGBA bytes to the caller buffer; no Present |
| `tr_create_target(w, h, cube)` | A8R8G8B8 render target (cube: w x w, six faces) with its own D24S8 depth; usable as a texture ID; recreated empty after reset |
| `tr_render_target(target, face, argb, draws, count)` | Clears the target or cube face to argb, depth 1, stencil 0 and draws the records into it; restores the back buffer, depth and viewport; rejects a draw that samples its own target (stage texture, block value or effect binding) |
| `tr_bake_texture(target)` | Copies a 2D target into a new texture with a full mip chain from `D3DXFilterTexture(D3DX_DEFAULT)`; the SYSTEMMEM copy rebuilds it after reset |
| `tr_read_texture(id, face, level, w, h, out_rgba)` | Reads a target face or a baked level as top-down RGBA; w and h must equal the level's size |
| `tr_release_effect(id)`, `tr_release_mesh(id)`, `tr_release_texture(id)` | Release replaced resources; IDs are reusable and must be removed from draw lists before release |
| `tr_last_error(buf, len)` | Copies the last diagnostic into a NUL-terminated caller buffer |

Draw records have the C layout `struct Draw { int32_t effect, mesh, start_index,
primitive_count, block, preset, post_preset, texture, topology, texture_transform; };`
(40 bytes, no pointers). Topology 0 draws indexed triangles: start index counts
indices and primitive count counts triangles. Topology 1 draws a non-indexed line
list: start index is the first vertex and primitive count counts lines. Topology 2
clears depth and stencil only (every other field ignored); it separates the
background objects from the scene. Topology 3 draws a non-indexed triangle list
(start index is the first vertex, primitive count counts triangles) with
identity world, view and projection transforms: the clip-space darken quads.
Topology 4 draws nothing: it ends the scene, copies the bound render target
into the frame copy (an A8R8G8B8 DEFAULT-pool texture sized to the target,
point filter) and begins the scene again. A later draw whose texture is -2
(`FRAME_TEXTURE`) binds the copy to stages 0–3; a list using -2 before any
copy is rejected. Topologies 5–7 also draw nothing (Phase 7): 5 copies the
bound render target into the 2D target `texture` (point StretchRect, stretched
to its size); 6 clears the colour only to the D3DCOLOR in `start_index`
(passed as int32); 7 makes the 2D target `texture` the render target with no
depth surface and a viewport of its size, and with texture -1 restores the
frame's target, depth surface and viewport (also restored at the frame's
end). While a target is bound, a draw that samples it, a copy into it and a
depth clear are rejected. A
primitive count of -1 means the whole mesh (start 0). Block, presets, texture and
texture transform -1 omit that feature. Presets apply before BeginPass, so effect
states take precedence; post presets apply after BeginPass, as the engine's prim
overrides do. Texture binds device stage 0. Python still accepts `(effect, mesh)`
pairs and six-field terrain records and expands them to full records. Device
state, including transforms and material, is restored between draws and after the
frame, including failure paths, from a D3DSBT_ALL state block taken at frame start.
Such a block records only the lights that existed when it was created, so lights
0..n-1 set by `tr_set_fixed_function` stay set and enabled after the first prim
frame. Every prim draw sets them again, and the terrain's shaders ignore
fixed-function lighting. Rebuild the DLL with the wrapper:
earlier draw ABIs are incompatible and rejected by the export probe.

Status functions return 0 for success, 1 for a transient skipped frame/reset,
-1 for native failure, -2 for an unknown parameter key, -3 for invalid arguments,
and -4 when the renderer is unavailable. Resource creation returns a nonnegative
ID, including zero, or a negative failure status. Parameter lookup tries the
semantic first, then the parameter name. Strings are copied into caller buffers
and truncated to leave room for NUL. Input buffers only need to live for the call.

Capture caches a non-multisampled A8R8G8B8 render target, matching D24S8 depth
surface, and A8R8G8B8 system-memory readback surface by size. It renders with the
same pass loop as the viewport, uses GetRenderTargetData, converts BGRA to RGBA
row by row respecting surface pitch, and restores the previous render target,
depth surface and viewport even on failure. Cached capture surfaces and the frame
copy are released before device reset. Python `Renderer.capture(width, height, draw_list, clear)`
returns a contiguous `(height, width, 4)` uint8 array and raises on skipped or
failed captures. All resource and capture calls use the creating GUI thread.

Meshes and decoded textures use the default pool with retained CPU data for
rebuilding after ResetEx. Alpha textures first try MANAGED, then DEFAULT on
9Ex, with SYSTEMMEM staging for upload. Managed textures survive reset. Effect
lost/reset callbacks bracket the rebuild; block texture references are cleared
before reset and blocks are recreated against the new textures afterward. A
block keeps each value's floats and setter (matrix, matrix array, vector, float
array, texture) and the rebuild replays the same calls: the raw bytes of a
4×4 matrix do not fit a float4x3 parameter such as the skin palette. Direct
blocks need no rebuild.
D3DXCreateTextureFromFileInMemory automatically uses the
default pool on a 9Ex device, as specified in [Microsoft's loader documentation](https://learn.microsoft.com/en-us/windows/win32/direct3d9/d3dxcreatetexturefromfileinmemory).
The usual managed pool is [unsupported on 9Ex](https://learn.microsoft.com/en-us/windows/win32/direct3d9/d3dpool).

## Tests and remaining verification

```bat
set QT_QPA_PLATFORM=offscreen
py -3.12 -m pytest tests/test_d3d_post.py tests/test_d3d_shadows.py tests/test_d3d_camera.py tests/test_d3d_effects.py tests/test_d3d_scene.py tests/test_d3d_renderer.py tests/test_d3d_terrain.py tests/test_d3d_prims.py tests/test_d3d_prim_scene.py tests/test_d3d_water.py tests/test_d3d_water_scene.py tests/test_ui_d3d.py tests/test_render_capture.py tests/test_gamedata.py tests/test_ui_gamedata.py tests/test_preview.py tests/test_alo.py tests/test_d3d_sky.py tests/test_d3d_sky_scene.py tests/test_d3d_objects.py
```

The camera and missing-DLL checks work headlessly. The native smoke test skips
without the DLL or under offscreen/minimal Qt platforms; with the DLL, it creates
a hidden native child widget, captures at independent sizes, clears/presents,
resizes, captures again after reset, draws an FVF triangle and a line list
through a fixed-function effect, records batched blocks with a float4x3
palette (in place, a failing row, and again after a reset), renders into a 2D
and a cube target, bakes and reads back a mip level, counts a z-fail stencil
volume under an occluder and darkens it through a screen quad, writes stencil
alpha, copies the frame and samples the copy (also after a reset), leaves out
an `AlamoCleanup` pass, draws one chosen pass, skips a vendor-filtered
technique, runs a target copy, colour clear and target switch chain read back
before and after a reset, rejects sampling a bound target, and destroys the
device.
It does not verify the retail effect's pixels.

MSVC compilation, SDK header compatibility, hardware presentation, retail FXO
technique execution, fog output, and visible Qt overlay behavior must be checked
on the development machine. No native build or graphical success is claimed here.
