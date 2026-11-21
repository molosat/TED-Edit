# TED-Edit

TED-Edit is a map editor for Star Wars: Empire at War and its expansion, Forces of
Corruption. It opens, edits and saves the games' `.ted` land and space maps, `.tec`
cinematic camera files and `.rec` game recordings. When you save, untouched data is
written back byte for byte as it was read.

The full manual is the [user guide](docs/USER-GUIDE.md).

## Features

- Terrain sculpting with the original editor's brushes, plus terracing, ramps,
  plateaus, masks and protected regions. Texture and passability painting, water,
  and 16-bit height map import and export.
- Object placement, moving, rotating, replacing and arranging, with scatter tools,
  cut, copy and paste, and previews read from your own game install.
- Decals, tracks, AI zones, and map settings for environment, lighting, weather,
  fog and skydomes.
- Space maps: objects, asteroid fields, backdrops and planets.
- Two interfaces. Modern is the default; Legacy copies the layout of the original
  Petroglyph editor.
- 3D views in OpenGL or Direct3D 9. The Direct3D 9 view draws the map with the
  game's own shaders.
- Gameplay checks for start markers, captures, reachability and balance, and a
  "test in game" loop.
- `.tec` camera and `.rec` recording editing next to the map.
- A Python console, macros, and batch runs over many maps.
- An MCP server (`tededit-mcp`) so Claude Desktop or Claude Code can inspect and
  edit an open map with the same commands the editor uses.

TED-Edit reads textures, models and shipped maps from your own game installation. It
does not include any game data.

## Install and run from source

TED-Edit needs Windows and Python 3.12.

```powershell
py -3.12 -m pip install -e .
py -3.12 -m tededit                          # open the editor
py -3.12 -m tededit "C:\path\to\MAP.ted"     # open a map directly
```

The editable install also adds the `tededit`, `tededit-cli` and `tededit-mcp` commands
to that Python environment. Set your game and mod folders in the editor's settings the
first time it runs. The Direct3D 9 renderer needs the DirectX End-User Runtime
(June 2010); without it, TED-Edit falls back to OpenGL and says so.

`packaging/build.py` builds a standalone Windows folder (`dist\TED-Edit`) with
PyInstaller. The user guide's "Installing and running" section covers that build.

## The format kernel

Code for the game file formats lives under `kernel/`.

- `kernel/eaw_formats/` parses, edits and writes `.ted`, `.tec` and `.rec` maps and
  recordings, and the other game formats: MEG archives, DAT string tables, MTD, LUP,
  ALA and XML.
- `kernel/tests/` holds the kernel's own tests.

The editor accesses the kernel only through `tededit/kernel.py`. It loads `kernel/`. [docs/architecture.md](docs/architecture.md)
maps the rest of the code.

## Tests

The main suite runs without a display or the game:

```powershell
$env:QT_QPA_PLATFORM = "offscreen"
$env:PYTHONPATH = "."
py -3.12 -m pip install pytest pytest-xdist
py -3.12 -m pytest -q -n 3 tests kernel/tests
```

Tests that need the game or real maps skip when those are absent. The native tests
(`tests/test_native_*.py`) open real Direct3D 9 and OpenGL windows. They need Windows
and a game install; [docs/testing-natives.md](docs/testing-natives.md) explains how to
run them.

## License

TED-Edit is released under the [MIT License](LICENSE).
