# TED-Edit

TED-Edit is a map editor for Star Wars: Empire at War and its expansion, Forces of Corruption.

![The Modern interface with a land map open in the 3D view, showing terrain, water and placed objects](docs/images/screens/hero-modern-3d.png)

TED-Edit opens, edits and saves the games' `.ted` land and space maps, `.tec` cinematic
camera files and `.rec` game recordings. Saving preserves untouched data byte for byte.
TED-Edit reads textures, models and shipped maps from your own game installation. It does not
include any game data.

See the [user guide](docs/USER-GUIDE.md) for the full manual.

<table>
  <tr>
    <td width="33%" valign="top">
      <img src="docs/images/screens/legacy-shell.png" width="280" alt="The same land map in the Legacy interface">
      <br>
      The Legacy interface keeps the layout of Petroglyph's original editor.
    </td>
    <td width="33%" valign="top">
      <img src="docs/images/screens/space-map.png" width="280" alt="A space map open in the editor">
      <br>
      Space maps support object tools, asteroid fields, backdrops and planets.
    </td>
    <td width="33%" valign="top">
      <img src="docs/images/screens/gameplay-checks.png" width="280" alt="The gameplay checks panel listing findings for a map">
      <br>
      Check map lists errors first, then warnings. Click a finding to jump to it.
    </td>
  </tr>
</table>

## Features

### Terrain

- Sculpting with the original editor's brushes, plus terracing, ramps, plateaus and paths for
  roads, rivers and cliffs.
- Texture and passability painting, water, erosion and auto-paint.
- A live mirror for symmetric maps, and 16-bit height map import and export.

### Objects

- Placement, moving, rotating and arranging, with previews read from your own game install.
- Scatter and density fills, prefabs, decals, tracks and AI zones.

### Space

- Asteroid fields as ring or polygon fills, with built-in palettes.
- Backdrops and planets, previewed from the game's space camera.

### Views

- Two interfaces. Modern is the default; Legacy copies the layout of the original Petroglyph
  editor.
- 3D views in OpenGL or Direct3D 9. The Direct3D 9 view draws the map with the game's own
  shaders.

### Checks

- Check map (F7) finds out-of-bounds objects, unknown types, unreachable targets and other
  problems, and a balance report compares the starts.
- Test in game (Ctrl+G) installs the map into a mod skirmish slot and launches Forces of
  Corruption.

### Automation

- A Python console, macros and batch runs over many maps.
- An MCP server (`tededit-mcp`) so Claude Desktop or Claude Code can inspect and edit maps,
  in the background or live in an open editor window.

## Install and run from source

TED-Edit needs Windows and Python 3.12.

```powershell
py -3.12 -m pip install -e .
py -3.12 -m tededit                          # open the editor
py -3.12 -m tededit "C:\path\to\MAP.ted"     # open a map directly
```

The editable install adds the `tededit`, `tededit-cli` and `tededit-mcp` commands
to that Python environment. To run MCP from source, install the agent extra with
`py -3.12 -m pip install -e .[agent]`. Set your game and mod folders in the editor's
settings the first time it runs. The Direct3D 9 renderer needs the DirectX End-User Runtime
(June 2010); without it, TED-Edit falls back to OpenGL and says so.

`packaging/build.py` builds a standalone Windows folder (`dist\TED-Edit`) with
PyInstaller. The user guide's "Installing and running" section covers that build.

## How it works

The format kernel reads and writes the game files. The editor loads it from the frozen
bundle or, when run from source, from `kernel/` in this repository. A `MapDocument`
above it holds one open map with its undo history for the editor, command line and MCP server.
[How TED-Edit works](docs/HOW-IT-WORKS.md) follows a map from opening through an edit to saving,
with the files to read first. The [architecture map](docs/architecture.md) lists every system.
The [.ted format specification](docs/ted-format.md) documents the map file format for other tool authors.

<a href="docs/HOW-IT-WORKS.md">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/big-picture-dark.png">
    <img src="docs/images/big-picture-light.png" width="480" alt="Layer diagram: the editor window, the command line and the MCP server at the top, each leading down to MapDocument, with the format kernel under it">
  </picture>
</a>

## Tests

The main suite runs without a display or the game:

```powershell
$env:QT_QPA_PLATFORM = "offscreen"
$env:PYTHONPATH = "."
py -3.12 -m pip install -e ".[agent,test]"
py -3.12 -m pytest -q -n 3 tests kernel/tests
```

Tests that need the game or real maps skip when those are absent. The native tests
(`tests/test_native_*.py`) open real Direct3D 9 and OpenGL windows. They need Windows
and a game install; [docs/testing-natives.md](docs/testing-natives.md) explains how to
run them.

## License

TED-Edit is released under the [MIT License](LICENSE).
