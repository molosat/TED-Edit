# Drawing

Detail for the [architecture map](../architecture.md): what each system owns, its shared state
and its events.

- **TerrainScene** (`tededit/d3d/scene.py`) — owns the D3D terrain's per-chunk meshes, blend textures and pass draws. Each `sync` culls `draws` to the chunks whose bounding box the camera's frustum can touch; `pass_inputs`, `chunk_meshes` and `chunk_serials` stay complete for the water bake, reflections and verifiers. No events.

- **Native terrain blend uploads** (`native/tedrender/tedrender.cpp`) reuse one system-memory staging texture per size and format on the GUI thread. Device loss, reset and shutdown clear the staging cache. Each blend texture retains its own alpha bytes for reset.

- **Graphics quality**: immutable `d3d/quality.py::GraphicsQuality` carries requests, preset gate and mesh ratio; `controllers/view.py` owns it, and `ui/graphics_quality.py` supplies shared Legacy/Modern actions. `D3DView` recreates material/scene resources on changes. Native `tr_set_quality`/`tr_get_quality` expose requested/current levels; all effect loads and explicit technique selections respect capabilities and shader/water annotations. Water targets follow current Water LOD; mesh choice uses the preset ratio. Particle/texture preset reduction remains pending exact table evidence.

- **OpenGL fallback renderer** (`tededit/ui/terrain3d.py`, with the GL map preview `render_gl_preview`) — the 3D view when Direct3D 9 cannot start (e.g. macOS, a missing DLL; `ui/main_window.py` falls back to it). Frozen a design decision: no new features or parity work, new rendering features go to Direct3D 9 only; its tests stay.
- **Direct3D 9 crash guard** (`tededit/ui/renderer_crash_guard.py`) — process-wide state: `_running_lock`, the `QLockFile` `%LOCALAPPDATA%\TED-Edit\direct3d9-running.lock`, taken when `create_terrain_view` builds a Direct3D 9 view and released only when `__main__.main` returns. A native crash cannot be reported by the view, so `__main__` checks for a lock left by a dead session before the window is built, saves `terrainRenderer` as OpenGL and says so in a dialog. One lock per user: a second live session runs unguarded.
- **Crash log** (`tededit/crash_log.py`) — `faulthandler` writes native crash stacks to `%LOCALAPPDATA%\TED-Edit\crash.log`, one header line per launch; the windowed build has no console.
- **Startup guard** (`tededit/ui/startup_guard.py`) — process-wide state: `_starting_lock`, the `QLockFile` `%LOCALAPPDATA%\TED-Edit\starting-up.lock`, taken by `__main__.main` before the window is built and released `STARTUP_SETTLED_MS` after it is shown (or on exit). A launch that finds it left by a dead process writes `settings-backup-<time>.ini` beside it, removes every setting but `KEPT_SETTINGS`, deletes `CACHE_FOLDERS` (never `autosave`) and says so in a dialog. Runs before the Direct3D 9 crash guard, so a reset renderer choice skips that guard's fallback.

- **RenderedPreview** (`tededit/rendered_preview.py`) — top-down D3D capture for the map preview export; called by MainWindow's export; no events.

- **Original map preview** (`tededit/map_preview.py`) writes a separate 256 x 256 TGA beneath `Data/Art/Textures/MapPreview`; it reuses the terrain-only software renderer and TGA writer. The DDS lobby exporter remains independent. Full original scene and space preview rendering remain pending.
