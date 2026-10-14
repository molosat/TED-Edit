# Native D3D9 terrain renderer

TED-Edit can load the game's compiled D3D9 effects into a native child HWND in
its 3D tab. Phase 0 draws the terrain heightfield with `TerrainRenderBaked`
and layer 0's original DDS/TGA colour texture. OpenGL remains the default.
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
at least two height samples on each axis and a named layer 0 colour texture.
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

`EffectLibrary.resolve("TerrainRenderBaked.fx")` searches the compiled name in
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
device HWND, shares `TerrainScene` with the 3D tab, and writes PNG through QImage.
It never shows the window or presents a frame. Missing DLLs and invalid scene
inputs produce a clear stderr diagnostic and a nonzero exit code.

## What to inspect

Left drag orbits; the wheel zooms. The camera uses a right-handed Z-up world,
a 55-degree vertical FOV, and near/far planes of 1/10000. Matrices are contiguous
float32 D3DX row-vector matrices: `point @ world @ view @ projection`.
Terrain positions, normals and indices come directly from `terrain.build_mesh`;
vertex colours are white D3DCOLOR values.

Middle drag or shift-left drag pans; R resets the terrain home view.
**View > Map camera** restores the saved `camera.pitch`, `camera.yaw`,
`camera.target` and `camera.distance` fields, read through the kernel field API.
The D3D tab starts at that pose when it is available.

THEORY: handedness, vertical rather than horizontal FOV, and the saved
angle-to-eye convention still need capture calibration. Pitch is assumed to be
elevation above horizontal and yaw rotation about +Z, so
`eye = target + distance * (cos(p)*cos(y), cos(p)*sin(y), sin(p))`.
`editor_camera_eye` isolates this assumption for later correction.

The panel shows the first valid effect technique, every attempted parameter's
binding result, and successful presentations per second. An unknown parameter
is reported individually, allowing a developer to inspect the effect's actual
interface. The spike sets WORLD, VIEW, PROJECTION, WORLDVIEW,
WORLDVIEWPROJECTION, VIEWPROJECTION, EYE_POSITION, FOG_VALS, diffuseTexU,
diffuseTexV and diffuseTexture. FOG_VALS is `(0, 0)`, intended to disable the
distance-fog scale/bias term; confirm the retail effect's output visually.
Layer blending, engine light/cloud/FOW bindings, and other map content are
outside Phase 0. The shipped terrain shaders do not read vertex colour; white
vertex colours do not supply terrain lighting. P1 will bind environment SH,
lighting and layer materials. P2 adds decals/tracks, P5a adds objects, and P8
adds editor overlays and cinematic look-through. Their viewport setters accept
the application's calls but currently leave the terrain-only scene unchanged.

The yellow QLabel has its own native child HWND. The panel checks Qt visibility,
HWND identities and the Win32 parent relationship. These checks cannot establish
that its pixels appear above D3D; inspect the label while drawing and resizing.
Try minimizing/restoring, moving between monitors, and resizing the splitter.
Presentation skips are transient. A fatal native error prints to stderr and
exits nonzero, including a missing DLL or runtime dependency.

## C ABI and ownership

Every export is `extern "C" __declspec(dllexport) int __cdecl`. There is one
renderer per process, owned by the caller's child HWND. Call all functions on
the creating GUI thread and destroy the renderer before destroying that HWND.
The Python wrapper enforces thread ownership and supports explicit `close()`
and a context manager. The Qt widget cleans up on close and application exit.

| Exports | Contract |
| --- | --- |
| `tr_create(HWND, width, height)`, `tr_resize(width, height)`, `tr_destroy()` | Windowed D3D9Ex device, D24S8 automatic depth/stencil, ResetEx on resize |
| `tr_load_effect(bytes, size, err, errlen)` | D3DXCreateEffect with a shared effect pool; returns effect ID |
| `tr_effect_technique(effect, name, len)` | Copies the first technique accepted by FindNextValidTechnique |
| `tr_load_texture(bytes, size)` | D3DX DDS/TGA decoder; returns texture ID |
| `tr_set_mesh(positions, normals, colors, vertex_count, indices, index_count)` | Copies xyz/xyz/D3DCOLOR arrays and uint32 triangle indices; returns mesh ID |
| `tr_set_matrix(effect, key, m16)`, `tr_set_matrix_array(effect, key, matrices, count)` | Row-vector float32 matrices; count is matrices, not floats |
| `tr_set_vector(effect, key, v4)`, `tr_set_float_array(effect, key, floats, count)` | Four-component vector or count scalar floats |
| `tr_set_texture(effect, key, texture_id)` | Binds an owned texture |
| `tr_render(r, g, b, draw_list, draw_count)` | draw_count pairs, flattened as effect/mesh/effect/mesh; clears colour/depth/stencil and runs every technique pass |
| `tr_capture(width, height, draws, draw_count, r, g, b, out_rgba)` | Same draw pairs; writes width*height*4 top-down RGBA bytes to the caller buffer; no Present |
| `tr_release_effect(id)`, `tr_release_mesh(id)`, `tr_release_texture(id)` | Release replaced resources; IDs are reusable and must be removed from draw lists before release |
| `tr_last_error(buf, len)` | Copies the last diagnostic into a NUL-terminated caller buffer |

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
depth surface and viewport even on failure. Cached capture surfaces are released
before device reset. Python `Renderer.capture(width, height, draw_list, clear)`
returns a contiguous `(height, width, 4)` uint8 array and raises on skipped or
failed captures. All resource and capture calls use the creating GUI thread.

Meshes and textures use the default pool with retained CPU data for rebuilding
after ResetEx. Effect lost/reset callbacks bracket the rebuild; texture parameters
are rebound afterward. D3DXCreateTextureFromFileInMemory automatically uses the
default pool on a 9Ex device, as specified in [Microsoft's loader documentation](https://learn.microsoft.com/en-us/windows/win32/direct3d9/d3dxcreatetexturefromfileinmemory).
The usual managed pool is [unsupported on 9Ex](https://learn.microsoft.com/en-us/windows/win32/direct3d9/d3dpool).

## Tests and remaining verification

```bat
set QT_QPA_PLATFORM=offscreen
py -3.12 -m pytest tests/test_d3d_camera.py tests/test_d3d_effects.py tests/test_d3d_scene.py tests/test_d3d_renderer.py tests/test_ui_d3d.py tests/test_gamedata.py tests/test_ui_gamedata.py
```

The camera and missing-DLL checks work headlessly. The native smoke test skips
without the DLL or under offscreen/minimal Qt platforms; with the DLL, it creates
a hidden native child widget, captures at independent sizes, clears/presents,
resizes, captures again after reset, and destroys the device.
It does not verify the retail effect's pixels.

MSVC compilation, SDK header compatibility, hardware presentation, retail FXO
technique execution, fog output, and visible Qt overlay behavior must be checked
on the development machine. No native build or graphical success is claimed here.
