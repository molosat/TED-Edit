<!-- Owns the frozen reachability list's provenance; this is a regeneration recipe, not a UI test. -->
# Regenerating the pre-Classic reachability baseline

The JSON was derived from `pre-classic-baseline`,
without importing the working tree's `tededit` package. Each module was read
with `git show <revision>:<path>` and loaded under its original module name.
A read-only `git archive` extracted into a separate scratch directory is an
alternative: run Python there, with that revision's package and tests on
`sys.path`.

Use the offscreen environment documented for the UI tests. Point
`LOCALAPPDATA`, `APPDATA`, `TEDEDIT_USER_LIBRARY`, `TEDEDIT_AUTOSAVE_DIR` and
`TEDEDIT_GOLDEN_DIR` at scratch directories before importing the editor.
Replace `main_window.QSettings` with an empty scratch INI factory, set
`main_window.find_game_roots` to return an empty list, and replace
`main_window.create_terrain_view` with that revision's `FakeTerrainView`
from `tests/test_ui_shells.py`. These are the same isolation and renderer
substitutions that its offscreen window fixtures use.

Create a `QApplication` and `MainWindow`, leaving the default Legacy shell
mounted. Open no map, provide no game roots, and do not force lazy groups to
build. Collect the result immediately after construction:

```python
surface: set[str] = window.shell.reachable()
setting_keys: list[str] = sorted(surface & {key for key, _ in window.controllers.registry.settings()})
command_ids: list[str] = sorted(surface & {key for key, _ in window.controllers.registry.commands()})
```

Write those two arrays, the full revision, and the JSON's existing `source`
string. Compare the arrays before replacing the frozen file. Current Classic
page declarations and land/space exposure results are deliberately absent
from the derivation; the test measures them against this earlier surface.
