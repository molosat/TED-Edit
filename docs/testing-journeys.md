# Running the scripted journeys

A journey drives a real, visible editor window through a user's path with
real mouse and keyboard input. Each step acts, waits for the editor to
settle, records a still, a state snapshot and a real frame from a screen
recording, then proves from editor state that it worked. A run is compared with an approved baseline, and the
report shows what changed. The code is in `tests/journeys/`; journey 1 is
`j01_first_land_map.py` (a new land map, height strokes, undo and redo,
Save As, Save, Revert and Recent files).

Journeys take the display, the mouse and the keyboard. Run them on the
test machine, with nobody using it, one run at a time.

## Run, approve and read the report

```
py -3.12 -m tests.journeys run --journey j01
py -3.12 -m tests.journeys run --journey j01 --repeat 10
py -3.12 -m tests.journeys approve <run folder> --journey j01 --pass 3
py -3.12 -m tests.journeys report <run folder>
```

`run` without `--journey` runs every `tests/journeys/j<NN>_*.py`. Journey
files are named `j<NN>_*.py`, never `test_*.py`, so pytest never collects
them: they run only through this command. Each journey runs in a fresh
editor process. `--repeat N` runs each journey N
times. The run prints one line per journey run (`j01: ok`, or the verdict
and its message), then the report's local path and the
run folder on the last line. The exit code is 0 when every journey is
`ok`, 1 when any failed, and 2 for an environment problem, preflight
included.

`approve` makes one pass of a run the journey's baseline. Without
`--pass` it takes the first `ok` pass; it refuses a pass that is not `ok`.
The old baseline is replaced only once the new copy is complete. Approve
again after any change that is meant to change the pictures, and after a
game change that the report calls "not comparable": a baseline is not
comparable only when the hash of the game's inputs differs from the run's.
An editor change never makes it so; it shows up as changed steps.

`report` rebuilds a run's report, for example after approving a new
baseline.

The report has six sections, in this order:

1. **Hard failures**: journey folders the supervisor left without a
   `journey.json`, journeys whose verdict is not `ok`, and steps whose
   verdict is not `ok` or that carry a message, each with its message.
2. **Journeys**: one line per journey run with its verdict, the baseline
   it was compared with (approval time and commit) or why it was not
   compared, and its number of change groups.
3. **Change groups**, per journey run: "No approved baseline yet",
   "Baseline not comparable" or "The run recorded no steps" (a setup
   failure) when there is nothing to compare.
   Otherwise the steps that do not line up with the baseline (a different
   name, a step missing or new, no still or regions file, a still of
   another size), listed and not compared; then the stills that differ
   from the baseline, grouped by region and by the same difference. Each
   group lists its steps and shows the first one's baseline still, the
   run's still, and an overlay with the changed pixels in magenta. Only
   stills are compared; the state snapshot is not.
4. **Every step**: still thumbnail, a link to the real frame, coverage
   ids, verdict, duration.
5. **Videos**: the baseline and the run side by side.
6. **Step durations**: each step against the baseline step of the same
   index and name; one more than 50% slower is marked "slower".

A clean run reads "0 change group(s)" and "No step changed".

## The machine lock and preflight

Before it starts, `run` checks the machine. Any problem stops the run
with exit code 2, and nothing is recorded.

| Preflight item | What it means |
|---|---|
| display asleep | The display is off. A recording would be black. Wake it and keep the lid open. |
| game running | `StarWarsG.exe` or `swfoc.exe` is running. A game takes the GPU and the foreground. |
| machine lock held by ... | Another session holds `%PUBLIC%\Documents\TED-Edit\runner-locks\MACHINE_BUSY`. Wait for it. Never delete a lock you did not create. |
| stale lock from a dead TED-Edit journeys run | A journeys supervisor was killed and left its lock. `run` removes such a lock by itself before preflight. |
| notifications not muted | Focus Assist (Do Not Disturb) is off, so a toast could cover a step. Turn it on. |
| DPI is N%, need 100% | The primary display is not at 100% scaling. The regions and real input assume 100%. |
| could not list processes / could not read the display's DPI | The check itself failed. The run does not start on a machine it could not check. |

The machine lock is a folder, `%PUBLIC%\Documents\TED-Edit\runner-locks\MACHINE_BUSY`, taken with
`mkdir`. Its `owner` file names the holder; ours reads `TED-Edit journeys
(tests.journeys supervisor, pid N), started <UTC time>`. `run` holds it
from the first journey to the last, keeps the display awake while it
holds it, and releases it before the report is built.

The natives runner (`tools/run_natives.py`) does not take the lock.
Whoever runs natives takes it by hand, and preflight cannot see a natives
run that did not: check that none is running before you start journeys.

## Where the files live

| Folder | What it holds |
|---|---|
| `%PUBLIC%\Documents\TED-Edit\journey-workspace\<journey id>\` | The journey's isolated editor: settings ini, profile folders, autosave, library, fixtures and saved maps. Outside the user profile on purpose, so no path the editor shows carries the user name. |
| `%LOCALAPPDATA%\TED-Edit\journeys\runs\<UTC stamp>\` | One run: `run.json` (the commit the run started at, whether the work tree had uncommitted changes, the UTC start), `report.html`, `overlays/`, and one folder per journey run (`j01`, or `j01-r01`, `j01-r02`, ... with `--repeat`). |
| `...\runs\<stamp>\<journey run>\` | `journey.json` (the record), `stills/` with a `.regions.json` per still, `real_frames/`, `video.mp4`, `editor.log`, `ffmpeg.log`, and the handshake files. |
| `%LOCALAPPDATA%\TED-Edit\journeys\baseline\<journey id>\` | The approved baseline: a copy of one pass plus `approved.json` (run, pass, the run's commit and dirty flag from its `run.json`, approval time). For a run folder older than `run.json`, the commit is HEAD when approving and `commit_source` says `approve-time HEAD`. |

The editor never touches `HKCU\Software\tededit`. It reads the game folder
from there once and keeps its own settings in the ini file above.

## Identity rules

A report may be shared, so a run must not carry the Windows user name,
the home path or the machine name.

- The supervisor scans the journey message, step names, step messages
  and every string value in each step's state snapshot (window title,
  visible text, undo labels). A finding fails the journey. Findings name
  the kind ("user name"), never the value.
- The same strings are redacted before the CLI prints them and before
  `journey.json` is written. Keys are not scanned. Values under keys
  ending in `_sha256` are content hashes and are neither scanned nor
  redacted.
- File-dialog steps are blanked to black in the video, with a 1 s margin,
  and get no real frame: the dialog's sidebar shows the owner's folders.
- ffmpeg runs with relative file names, so its messages carry no path.

What is not redacted: the CLI's last line is the local run folder, which
sits under `%LOCALAPPDATA%` and so contains the user name. `approved.json` holds the full run
folder path. All of these are local only; do not paste them as they are.

## Coverage ids

Every step names the features it covers, as coverage ids. A coverage id
is the backticked `<area>.<feature>` at the start of a row's Feature cell
in `docs/testing/feature-inventory.md`, for example `files.save_as` or
`height.brushes`. A step may only use ids that exist there:
`tests/test_journeys_runner.py` reads the inventory and fails on an
unknown id. To cover a new feature, add the id to its inventory row
first.

## Known limits

- **One screen at 100% DPI.** The recording is the primary display, and
  the regions and real input assume 100% scaling.
- **Particles are left out of the stills.** Their state depends on how
  long the session ran, so they would differ between runs. They are in
  the video and the real frames.
- **Thumbnails stay placeholders.** The thumbnail worker never starts, so
  the asset browser shows placeholder cards.
- **Modern only.** Legacy's panel-bar and mode-bar tool buttons have no
  address yet, and Legacy has no region map. Both are deferred to M2.
- **Step-end frames land about 0.3 s early.** The first-frame time still
  contains the encoder's delay, so a real frame can show the moment just
  before the step's last change. It does not affect the stills or the
  comparison.
