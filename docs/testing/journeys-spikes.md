# Journeys M0 spikes

Findings of the three M0 spikes for the scripted end-to-end journeys
(the design notes). Each section settles one
"how" before journey code is written. Measured during a journey capture test in a Windows test environment.

## How the spikes opened the editor

Every spike ran a throwaway script outside the repo that built a real, visible
`MainWindow` the way `tests/test_native_ui_modern.py` (`make_window`) and
`tests/test_native_map_preview.py` (`open_in_d3d`) do, with the conftest isolation copied:

- `LOCALAPPDATA`, `APPDATA`, `TEDEDIT_AUTOSAVE_DIR`, `TEDEDIT_USER_LIBRARY` and
  `TEDEDIT_GOLDEN_DIR` pointed at a fresh temp folder before any `tededit` import;
- `tededit.ui.main_window.QSettings` replaced by an ini file in that folder;
- `ThumbnailManager._spawn` replaced by a no-op before the window was built (thumbnails
  stay placeholders, and the "Thumbnails 0 / 3124" pill stays);
- `find_game_roots()` kept real: the window reads the installed game (shaders, textures,
  object models). It only reads the install.

The window was `MainWindow()`, `resize(1600, 900)` (client area; the frame is 1600x931 with
the title bar), `show()`, `apply_saved_interface()` (Modern), then `open_map` on a copy of
a real Myrkr land map (1,971 objects, water render mode 1), `view_host.show_workspace("3d")`,
and a wait for `current_assets_ready` plus `not view._objects.uploads_pending` (11-13 s
warm). Everything was scheduled with `timers.call_later` on `app.exec()`, never polled with
`QTest.qWait`. The window was made `HWND_TOPMOST` without activation (`keep_on_top`) and
brought to the foreground with a bare Alt tap followed by `SetForegroundWindow`; the
foreground check held for every run. `HKCU\Software\tededit` was read with `winreg`
before the first spike and after each run and never changed.

One leak to remember: the isolated ini's `recentFiles` holds the full path of the copied
map. If that folder is under the user profile, the Recent files menu shows the Windows
user name. Journeys must copy fixtures under `%PUBLIC%\Documents\TED-Edit\journey-workspace\` (or another folder outside
the profile) for the identity scan to pass.

## Video capture

### Method

A 20 s recording of the 1600x900 client area while a `QTimer` turned the 3D camera
0.6 degrees every 16 ms. During it: a magenta topmost window from a separate process
covered the middle of the viewport at 8-11 s, and at 12-16 s the orbit stopped and the
real cursor (`SetCursorPos`) circled over the static right panel. Every method encoded with
`-c:v libx264 -preset veryfast -crf 18 -pix_fmt yuv420p`. Each video was decoded frame by
frame and checked for a flat viewport (standard deviation under 3), repeated viewport
frames while orbiting, frames with magenta (cover leaked) and frames with a cursor-shaped
change over the panel. The cursor check was validated by a positive control
(`gfxcapture` with `capture_cursor=1`: 68 cursor frames). CPU is ffmpeg's own `-benchmark`
(user + system over real time); 100% is the capacity of one logical processor.

### Results

| Method | Frames (of 600) | Dropped | ffmpeg CPU | Editor fps, median | Black or flat 3D view | Tearing | Cover leaks | Cursor leaks |
|---|---|---|---|---|---|---|---|---|
| none (baseline) | - | - | - | 26.6 | - | - | - | - |
| `gdigrab` desktop region | 545 | 55 | 125% | 23.0 | no (0) | no | yes (89 frames) | no |
| `gdigrab` `title=` window | 595 | 5 | 96% | 21.7 | no (0) | no | no | no |
| `ddagrab` region (Desktop Duplication) | 599 | 0 | 106% | 22.3 | no (0) | no | yes (92 frames) | no (alone, see below) |
| `gfxcapture` by HWND (Windows Graphics Capture) | 600 | 0 | 102% | 22.6 | no (0) | no | no | no |

- No method gave a black 3D view: on Windows 11 every one of them reads the DWM-composed
  image, so the D3D9 child window is captured like any other pixel. Tearing was checked by
  eye on contact sheets (every 45th frame) and on full-size frames; none was seen, as
  expected when DWM composes whole frames.
- "Repeated viewport frames" was 144-196 per method, the same with or without capture.
  The editor draws this map at 22-27 fps while orbiting, under the 30 fps recording rate,
  so about a quarter of the recorded frames repeat the previous one. Recording itself costs
  the editor about 4 fps (26.6 to 22-23).
- `gdigrab` of the desktop region cannot keep 30 fps at 1600x900 (9% dropped) and costs
  the most CPU. `gdigrab title=` keeps up but needs the exact window title, which changes
  with the open map and the dirty flag.
- Window capture (`gfxcapture`, and `gdigrab title=`) records only the editor's own
  top-level window: a covering window does not show, and neither do the editor's popups.
  A follow-up run recorded both methods at once while the File menu was open and a
  tooltip showed: `ddagrab` shows both, `gfxcapture` shows neither. Menus, combo lists,
  tooltips, the command palette and every dialog are separate top-level windows in Qt.
- `ddagrab draw_mouse=0` left the cursor out when it ran alone (positive and negative
  probes on a flat window: 142 cursor pixels with `draw_mouse=1`, 0 with `draw_mouse=0`).
  While a `gfxcapture` session ran at the same time, the cursor showed in `ddagrab` frames
  even with `draw_mouse=0` (probably a software cursor during a Graphics Capture session;
  not confirmed). Never run the two together.
- `ddagrab` captures monitor `output_idx` (0 is the primary display); the window must sit
  on that monitor and the offsets are relative to it.
- Setup: none beyond ffmpeg on PATH. configured test tools has `gdigrab`, `ddagrab` and
  `gfxcapture`; no Python capture package is needed (none is installed). Cap was not
  needed.
- Start and stop: the first encoded frame was reported 1.7 s after `Popen` (the `-progress`
  report period is 0.5 s, so 1.2-1.7 s); writing `q` to ffmpeg's stdin finalised the MP4 in
  0.23 s with exit code 0. 20 s at 1600x900 is about 15 MB.

### Chosen method

`ddagrab` of the window's client rectangle at 30 fps, encoded with libx264:

```
ffmpeg -hide_banner -y -nostats -progress pipe:1 -f lavfi -i "ddagrab=output_idx=0:framerate=30:draw_mouse=1:offset_x=<client x>:offset_y=<client y>:video_size=1600x900,hwdownload,format=bgra" -c:v libx264 -preset veryfast -crf 18 -pix_fmt yuv420p <run folder>\<journey>\video.mp4
```

Why `ddagrab` and not window capture:

- It records what is really on screen, which is what the spec's real-frame check needs:
  a covered or invisible window shows up as a wrong or flat frame instead of being hidden
  by a capture that sees through occlusion.
- It shows menus, dropdowns, tooltips and dialogs that open over the window. A journey
  step that opens a menu would show nothing under window capture.
- 0 dropped frames and about one core, the lowest of the full-rate methods.

What follows from it:

- The supervisor reads the client rectangle (`window.geometry()`, physical pixels at
  100%) from the editor process once the window is placed, and the window must not move
  during the recording.
- `draw_mouse=1` on purpose: the journeys move the real cursor along eased paths so that a
  reviewer can follow the input. Stills never come from the video, so the cursor in the
  footage does not affect the diff. Use `draw_mouse=0` if a cursor-free video is wanted;
  it works when no Graphics Capture session runs.
- A popup or dialog that extends past the 1600x900 rectangle is cut at its edge.
- File-dialog steps are on screen inside the rectangle, so they are in the footage. The
  record marks them `not_footage`, and the report should blank or skip those time ranges.
- Start ffmpeg, wait for the first `frame=` line on the `-progress` pipe with a non-zero
  count, then start the first step; log each step's wall-clock start so the supervisor can
  cut the per-step real frame at `step start - first frame time`. Stop with `q` on stdin;
  kill only if it does not exit within a few seconds.
- The neutral backdrop window from the spec is not needed for this footage: the topmost
  editor fills the recorded rectangle, and nothing outside it is recorded. Keep it only
  to keep other applications hidden while the run is watched live.

## Deterministic stills

### Method

Myrkr again, with its water table raised to 40 units above the ground at the camera target
(`controllers.height.commit_record("water_table_height", ...)`) so water fills the top of
the view, plus its objects and their particles. The cursor was parked off the window at
(2550, 1430). In each session: 10 composed stills 500 ms apart with nothing frozen, then
the freeze below, then 10 more. Four sessions (A, B and D without particles in the still,
C with them). Every pair was compared per region with `tededit.tools.golden.overlay_compare`
and `compare` at their defaults, and by exact pixel equality.

The composed still:

1. `window.grab()` of the 1600x900 client area. The D3D9 view has no paint engine, so its
   rectangle in the grab carries nothing usable.
2. The 3D view at its own pixel size (1237x576) through `Renderer.capture`, with the view's
   own camera and its editing overlays (brush, selection): `view._sync_scene(renderer,
   advance_particles=False)` then `renderer.capture(w, h, view._scene_draws(editing=True),
   view.clear_colour)`, alpha forced to 255, painted at the view's offset. No Present, no
   device reset.
3. Each visible `shell.overlay_groups` widget (camera chips, key hint strip, minimap,
   toasts) grabbed and painted back on top, because step 2 paints over them.

`D3DView.capture_agent_frame` is not usable here: it renders a square `size_px` frame with
a square projection, so it cannot match a 1237x576 view.

Against the screen (the client area grabbed from the desktop right after, scene frozen,
particles in both), every region passed both comparisons: the viewport matched exactly
(0.0% of pixels over tolerance), the status row to 0.07% (the render readout). A still
without particles differs from the screen in 1.0% of viewport pixels, which
`overlay_compare` passes and `compare` flags. A still takes 33-65 ms. It does not need the
foreground: session B lost the foreground before its stills and still composed correctly.

### Sources of change and the switch that freezes each

| Source | Region | Measured | Freeze |
|---|---|---|---|
| Water bump scroll and cloud scroll (scene clock) | viewport | 0.5 s of scene time changes 62% of viewport pixels, 5.7% by more than 8 levels | Pin the clock. The view reads `monotonic()` from `tededit.ui.d3d_view` (`monotonic() - view._clock`), so replace `tededit.ui.d3d_view.monotonic` with a function returning `view._clock + 5.0` while frozen. The live frames then draw the same scene too. |
| Particles (smoke, fire) | viewport | in 2.5% of viewport pixels; 0.5 s of live play changes 2.6-2.9% | The pinned clock stops their advance (elapsed 0), so stills within a session are identical. Their state depends on how long the session ran, so across runs they differ: leave them out of the still (`view._capture_leaves_out_particles = True` around the capture). |
| Render readout "N draws · X ms" | status | changes at every poll; 7% of the status row | `window.render_stats_timer.stop()` and `window._show_render_stats(f"{draws} draws")` |
| Thumbnail progress pill "Thumbnails n / 3124" | menu bar | counts on even with `ThumbnailManager._spawn` a no-op (0 to 242 seen); 0.4-9.6% of the menu bar | `window.thumbnail_manager.blockSignals(True)`, then `shell.thumbnail_pill.hide()`. Hiding alone is not enough: the next progress update shows it again. |
| Cursor hover and the brush outline | viewport, any hovered control | none once parked | Park the cursor off the window before the still. |
| Banner "Close" button drawn highlighted | context bar (banner row) | 0.15% of the region, in session B only, the one that had lost the foreground | Foreground check before every still; a still from a window that is not in the foreground is an environment failure. |
| Keyboard focus | menu bar | the Alt tap used to take the foreground leaves the menu bar focused (`focusWidget()` was the `QMenuBar`) | Not visible in the stills, but the next key goes to the menu bar: press Esc or click into the window after taking the foreground. |
| Toasts, tooltips | over the viewport, anywhere | none appeared in these runs | Hide `shell.toasts` and call `QToolTip.hideText()` before the still. |
| Thumbnail cards in the asset browser | bottom panel | stable (placeholders, as the worker never starts) | Keep `_spawn` a no-op, or drain the queue (see "Not tried"). |

### Results with the freeze

- 10 frozen stills in a row in each of sessions A, B, C (particles in) and D: every region
  bit-identical (0 changed pixels), so 0 flags from either comparison. Without the freeze
  the viewport was flagged 6 of 9 times by `overlay_compare` and 9 of 9 by `compare`, the
  status row 6 and 2-5 of 9, the menu bar 6-9 of 9; the other regions never changed.
- Across sessions (A vs B, D vs B, particles out): viewport, left rail, right panel, bottom
  panel and status bit-identical; menu bar identical once the pill is silenced (D vs B);
  the only cross-session difference left was the highlighted banner button above.
- `overlay_compare` is not lenient on thin regions: the 26 px menu bar failed it for a
  pill count change, because one changed block row is a whole "line" there.

### Recipe, regions and tolerances

Before each still:

1. Wait for idle (no pending tasks for the map generation, no object uploads).
2. Park the cursor off the window; hide tooltips and toasts.
3. Check that the window is in the foreground; if not, the step is an environment failure.
4. Pin the scene clock (`d3d_view.monotonic` returns `view._clock + 5.0`), stop the render
   readout timer and show the draw count only, block the thumbnail manager's signals and
   hide the pill.
5. Compose the still (grab, view capture without particles, overlay groups on top).
6. Thaw: restore `d3d_view.monotonic`, unblock the manager, restart `render_stats_timer`.
   The pill comes back at its next update.

Regions at 1600x900 in Modern with the panel at its default width, in window coordinates
(x, y, width, height). Compute them from the widgets at each still rather
than store them, since the panel width and the shell change them:

| Region | Widget | Rect |
|---|---|---|
| `menu_bar` | client top down to the shell's top bar | 0, 0, 1600, 26 |
| `context_bar` | `shell.top` (banner row and context bar) | 0, 26, 1600, 72 |
| `left_rail` | `shell.rail` | 0, 98, 56, 582 |
| `viewport` | `window.terrain_view` | 58, 100, 1237, 576 |
| `right_panel` | `shell.right_panel` | 1304, 98, 296, 582 |
| `bottom_panel` | `shell.browser` | 0, 680, 1600, 196 |
| `status` | the `shell.status` row, full width | 0, 876, 1600, 24 |

Legacy needs its own region map (docks and toolbars); these spikes did not measure it.

Tolerances: `compare(channel_tolerance=8, max_fraction=0.0005)` for every region, with
`overlay_compare` at its defaults as a second opinion on the viewport only. Both give zero
flags on the frozen stills, which are bit-identical. The default `max_fraction` of 0.005
would let the 26 px menu bar hide a changed word (one word is about 0.4% of it), hence
the tighter fraction. With particles left out the viewport needs no looser rule.

Not tried: the fake thumbnail backend (`TEDEDIT_THUMBNAIL_BACKEND=fake`, as the tests use)
with a real worker would let the queue drain, hide the pill by itself and put cards in the
browser. It starts a worker process, which these spikes were told not to do. Fixed
particle seeds per step, instead of leaving particles out, would need the particle scene
rebuilt at each freeze; not measured.

## Control resolution

### Method

One real window in Modern on Myrkr. Every action was real input: `SendInput` with the
`MOUSEINPUT`/`KEYBDINPUT`/`INPUT` structures from `tests/test_native_phase8.py`
(`_send_inputs`), the cursor placed with `SetCursorPos` (the process is DPI-aware; at 100%
Qt's global coordinates are screen pixels). Each action was proven from editor state, not
from pixels. Then the Save As dialog was driven from a separate process, and both shells
were walked for controls that have no address.

### Results

| Target | Lookup rule | Real input | Proof | Result |
|---|---|---|---|---|
| Rail tool (Height) | `window.shell.rail_buttons["Height"]` (each `RailButton` also carries the `railEntry` property) | click at the button's centre | `shell.entry == "Height"`, button checked, `controllers.tool() == "Raise"` | pass |
| Context-bar field (brush size) | `window.shell.context_bar.controls["height.radius"]`, a `ValueSlider` whose object name is the setting key; its line edit is `.inner` | click the field, Ctrl+A, type `250` as Unicode key events, Enter | `controllers.height.get("radius") == 250.0` | pass |
| Viewport stroke, map A to B | world points around the camera target, z from `view.ground_height_at`; `view.project(points)` gives view-local pixels, then `view.mapToGlobal` | move to A, left down, 24 moves 15 ms apart to B, left up | heights hash changed; Undo reads "Undo Raise" | pass; `view.pick_ground` at A's pixel lands 0.09 world units from A |
| Menu command `edit.undo` | `window.command_actions["edit.undo"]`; its menu from `action.associatedObjects()`, walked up through each menu's `menuAction()` until the owner is the `QMenuBar`; click `menuBar().actionGeometry(top.menuAction())`, wait for the menu to show, click `menu.actionGeometry(action)` | two clicks | heights hash back to the value before the stroke | pass |
| Menu command `file.save_as`, then the native dialog | same rule (File) | two clicks, then the dialog (below) | file written under `%PUBLIC%\Documents\TED-Edit\journey-workspace\spike\`, window title shows its name | pass, 3.9 s from the first click to the saved file |

Rules learned on the way:

- A menu can sit in more than one parent. Modern puts the window menus inside a menu
  button too (a `QMenu` with an empty title), so a walk that takes the first `QMenu` owner
  opened File while looking for Edit. Stop at the menu whose `menuAction()` is owned by
  `window.menuBar()`.
- Every command action is also added to the window (`self.addAction`, for its shortcut),
  so `associatedObjects()` includes the `MainWindow`. Looking for "a visible widget showing
  this action" must accept only buttons (`QAbstractButton` whose `defaultAction()` is the
  action), never the window or a view. In Modern, `interface.legacy` has no such button:
  the Modern/Legacy toggle is a `ToggleSwitch` wired to the action by code, so that
  command resolves to its menu entry (Settings > Interface) or needs its own rule.
- Taking the foreground with an Alt tap leaves the menu bar in keyboard mode
  (`focusWidget()` is the `QMenuBar`). Send Esc before the first step.
- A step that opens a modal native dialog blocks inside the dialog's own message loop.
  Qt timers keep firing there, so the runner's scheduled callbacks keep running, but
  nothing may wait on the click's return. Start the dialog driver before the click.
- The isolated window's Save As dialog opens in the folder of the open map. With the
  fixture copied under the user profile, the dialog's address bar and file list show the
  profile path. Fixtures must live under `%PUBLIC%\Documents\TED-Edit\journey-workspace\`.

### The native Save As dialog

Library: the .NET UI Automation client (`UIAutomationClient`, `UIAutomationTypes`) in
Windows PowerShell 5.1, run as a separate process (`powershell.exe -NoProfile -File`).
Nothing to install. `comtypes` and `pywinauto` are not installed for any local Python; the
Python route would need `pip install comtypes` (or `pywinauto`, which pulls it in), not
measured. The driver must be a separate process anyway: UI Automation calls from the
editor's GUI thread into its own dialog risk a deadlock.

Rule that worked:

1. Find the editor's top-level element by process id (`RootElement`, children,
   `ProcessIdProperty`). The dialog is not a child of the root: UI Automation lists it under
   its owner, the main window, as a child with class `#32770` and the dialog's title
   ("Save map as").
2. Under it, the file-name box is the element with automation id `1001` (a descendant);
   the Save button is the child with automation id `1`. Both ids are locale-independent.
3. The .NET client reports both as `Pane` with no Value or Invoke pattern (it loads no
   client-side proxies for these Win32 controls), so the driver acts through their native
   window handles (`Current.NativeWindowHandle`): `WM_SETTEXT` with the path on the edit,
   then `BM_CLICK` on the button.

Timings: assemblies loaded in 73-86 ms, the dialog found 2.0 s after the driver started
(it starts before the menu click), the path set and Save pressed by 2.4 s, the editor's
save finished 3.9 s after the first menu click.

Failure modes seen: searching the root's children for `#32770` finds nothing (owned
window); matching the controls by control type finds nothing (`Pane`, not `Edit` or
`Button`); `GetCurrentPattern(ValuePattern)` throws "Unsupported Pattern". The plain
keyboard route (the spec's choice outside journey 1) looks workable: the dialog opened with
the file name box focused and its text selected (seen on screen); typing into it was not
exercised.

### Widgets without an address

A walk of every visible, enabled `QAbstractButton`, `QComboBox`, `QAbstractSlider`,
`QLineEdit`, `QAbstractSpinBox`, `QTabBar` and `QAbstractItemView` (Qt's own `qt_*`
internals skipped), with Modern on the Height tool and Legacy right after the switch. An
address is one of: a `QToolButton` whose default action's data is a command id, a non-empty
object name, an accessible name, or a `railEntry` property.

| Shell | Interactive, visible | By object name | By command id | No address | No address, but has text |
|---|---|---|---|---|---|
| Modern (Height) | 48 | 22 | 0 | 26 | 18 |
| Legacy (Height page) | 49 | 29 | 4 | 16 | 11 |

No widget in either shell had an accessible name set. The 26 in Modern:

- 13 are parts of a named control: the line edit and slider inside a `ValueSlider` and the
  combo and its line edit inside a choice control, whose ancestor carries the setting key
  as object name (`height.radius`, `height.operation`, `height.shape`, `height.strength`,
  `height.falloff`, `session.mirror`). Rule: the nearest named ancestor plus the child's
  role (`.inner`, `.slider`).
- 11 are in the asset browser (`thumbnailBrowser`): the "Assets" and "List" buttons, the
  search box and the 8 category buttons (Props to Prefabs). Only their text identifies them.
- the context bar's "More" button and one scroll bar.

The 16 in Legacy: the 11 panel-bar and mode-bar tool buttons (`classicPanelBar`: Texture,
Height, Water, ... ; `classicModeBar`: Ruler), which carry text but no command action, the
two mask checkboxes (`height.mask_height_min`/`max` are their parents' names), the tool
page's two scroll bars, and the dock tab bar.

The UI Automation view of the same windows exposes Qt's object path as the automation id
(`QApplication.MainWindow.shellFrame`), so a widget with an object name is also reachable
from outside the process.

### Lookup rules for verification criteria

1. Command: `window.command_actions[command_id]`. Prefer a visible button whose
   `defaultAction()` is that action; otherwise the menu path that ends at the menu bar
   (above). Fail with `ControlNotFound(command_id, reason)` when the action is disabled or
   in no reachable menu.
2. Rail tool: `shell.rail_buttons[entry]` (Modern); Legacy's panel bar buttons by text
   until they get names.
3. Setting field: `shell.context_bar.controls[setting_key]` (Modern bar) and the Legacy
   tool page's control with that object name; the typed part is `.inner`.
4. Map point: `view.project([(x, y, view.ground_height_at(x, y))])`, then
   `view.mapToGlobal`; check the point lies inside the view and `pick_ground` round-trips
   it within a world unit.
5. Native dialog: the separate UI Automation driver above.

`test_every_interactive_widget_is_addressable` should count a child of a named setting
control as addressed and start its ratchet near 12 (Modern: browser and More button) plus
16 (Legacy) unaddressed, at this window size and on these pages; other pages and docks
were not walked.

## The M1 ten-run gate

Journey 1 (`j01_first_land_map.py`, 27 steps) was run ten times in a row with
`py -3.12 -m tests.journeys run --journey j01 --repeat 10` on 2026-11-23, on the same
test machine, against a baseline approved from a single run of the same code. It took three
attempts.

| Attempt | Code | Passes ok | Change groups | What flagged |
|---|---|---|---|---|
| 1 | 3469e98c | 9 of 10 | 0 | Pass 10 failed at step 11 (Raise stroke after saving): the native renderer refused a draw ("Invalid draw index range"), the editor fell back to Legacy's 2D map, and the still then had no region map. The editor process did not exit afterwards, so the supervisor stopped it after 180 s. |
| 2 | 3469e98c | 10 of 10 | 1 each in 3 passes | The minimap in the stills of step 14 (Revert) or 16 (Reopen from Recent files): 27,430 pixels, up to 40 levels, the minimap drawn in the neutral ground colour in one picture and in the slot textures' colours in the other. |
| 3 | 2fb5ca5d | 10 of 10 | 0 | Nothing. |

The minimap flag was a timing gap, fixed at its source: the slot thumbnails arrive as a
window task and recolour the minimap after it, through a 250 ms debounce and a
thread-pool render, and the runner's idle wait did not cover that. The runner now also
waits for the minimap to settle (`is_minimap_settled` in `runner.py`). Steps 14 to 16
then always show the slot colours. No tolerance was changed.

The renderer failure is an editor bug, not noise; it did not come back in the 21 passes
after it. The native renderer reuses a released mesh's slot for the next mesh, so a draw
that still names a released mesh fails this check when a smaller mesh took the slot.
Which scene keeps such a draw is not known yet.

Numbers from the third attempt, all ten passes:

- Wall time per pass, from launch to the final journey.json: 90.1-90.9 s. Building
  and publishing the report for the ten passes took a further 50 s.
- Sum of the step durations: 65.2-65.8 s. Video: 69.2-69.7 s, 2,073-2,090 frames at
  30 fps. 26 real frames per pass (step 10, the native Save As dialog, is blanked and has
  none); no flat viewport.
- Verdicts: 27 of 27 steps ok in every pass, 0 change groups, 0 structural changes,
  0 steps marked slower, 0 identity findings.
- `HKCU\Software\tededit` read with `winreg` before the first run and after the gate:
  unchanged.
