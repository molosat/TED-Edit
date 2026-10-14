# Native D3D9 / game FXO spike

This spike loads the game's compiled D3D9 effects into a native child HWND in
TED-Edit. It draws the existing terrain mesh with layer 0's colour texture.
It is a standalone experiment, separate from the editor's OpenGL viewport.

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

## What to inspect

Left drag orbits; the wheel zooms. The camera uses a right-handed Z-up world,
a 55-degree vertical FOV, and near/far planes of 1/10000. Matrices are contiguous
float32 D3DX row-vector matrices: `point @ world @ view @ projection`.
Terrain positions, normals and indices come directly from `terrain.build_mesh`;
vertex colours are white D3DCOLOR values.

The panel shows the first valid effect technique, every attempted parameter's
binding result, and successful presentations per second. An unknown parameter
is reported individually, allowing a developer to inspect the effect's actual
interface. The spike sets WORLD, VIEW, PROJECTION, WORLDVIEW,
WORLDVIEWPROJECTION, VIEWPROJECTION, EYE_POSITION, FOG_VALS, diffuseTexU,
diffuseTexV and diffuseTexture. FOG_VALS is `(0, 0)`, intended to disable the
distance-fog scale/bias term; confirm the retail effect's output visually.
Layer blending, engine light/cloud/FOW bindings, and other map content are
outside this terrain-only experiment. The effect's baked-terrain path should
use the supplied white vertex light.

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
| `tr_last_error(buf, len)` | Copies the last diagnostic into a NUL-terminated caller buffer |

Status functions return 0 for success, 1 for a transient skipped frame/reset,
-1 for native failure, -2 for an unknown parameter key, -3 for invalid arguments,
and -4 when the renderer is unavailable. Resource creation returns a nonnegative
ID, including zero, or a negative failure status. Parameter lookup tries the
semantic first, then the parameter name. Strings are copied into caller buffers
and truncated to leave room for NUL. Input buffers only need to live for the call.

Meshes and textures use the default pool with retained CPU data for rebuilding
after ResetEx. Effect lost/reset callbacks bracket the rebuild; texture parameters
are rebound afterward. D3DXCreateTextureFromFileInMemory automatically uses the
default pool on a 9Ex device, as specified in [Microsoft's loader documentation](https://learn.microsoft.com/en-us/windows/win32/direct3d9/d3dxcreatetexturefromfileinmemory).
The usual managed pool is [unsupported on 9Ex](https://learn.microsoft.com/en-us/windows/win32/direct3d9/d3dpool).

## Tests and remaining verification

```bat
py -3.12 -m pytest tests/test_d3d_camera.py tests/test_d3d_renderer.py
```

The camera and missing-DLL checks work headlessly. The native smoke test skips
without the DLL or under offscreen/minimal Qt platforms; with the DLL, it creates
a hidden native child widget, clears/presents, resizes, and destroys the device.
It does not verify the retail effect's pixels.

MSVC compilation, SDK header compatibility, hardware presentation, retail FXO
technique execution, fog output, and visible Qt overlay behavior must be checked
on the development machine. No native build or graphical success is claimed here.
