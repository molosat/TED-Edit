"""Live side-by-side captures of the Legacy shell against the original editor
(the recorded test results): runs TED-Edit on the real display with an isolated
profile, opens a map, captures the surfaces a milestone touched and, given the
reference captures, places each beside its original as pairs/<surface>.png.

It never writes the user's settings, LOCALAPPDATA or APPDATA: the window's
QSettings becomes an ini file and every profile folder (LOCALAPPDATA, APPDATA,
the autosave folder, the user library) points under --out before TED-Edit is
imported. Product code is not changed. Windows only (screen grabs, Win32
foreground calls); needs Pillow.

    py -3.12 tools/ui_capture_pairs.py --map <map.ted> --out <folder>
        [--game <game folder>] [--reference <folder of REF captures>]
        [--renderer Direct3D9|OpenGL] [--scale 1.5] [--surfaces main_window,mode_*]
        [--space-map <space.ted> --surfaces main_window,mode_*,space_main_window]
    py -3.12 tools/ui_capture_pairs.py --pairs-only --out <folder> --reference <folder> --map <map.ted>

Exit codes: 0 every capture is valid evidence; 1 a step failed, the map did
not open, or the 3D view never presented (flat or absent); 2 the run hung.
--allow-flat-3d accepts a flat 3D view (chrome-only evidence) and says so in
the log and in the main-window pair captions.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import sys
import time
import traceback
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from PySide6.QtWidgets import QToolBar, QWidget

    from tededit.ui.main_window import MainWindow

REPOSITORY = Path(__file__).resolve().parents[1]
MODE_SURFACES = {"mode_texture": ("texture", "40_mode_texture.png"),
                 "mode_height": ("height", "40_mode_height.png"),
                 "mode_water": ("water", "M_water_panel.png"),
                 "mode_environment": ("environment", "M_nature_panel.png"),
                 "mode_objects": ("objects", "40_mode_objects.png"),
                 "mode_aidata": ("zones", "M_aidata_panel.png"),
                 "mode_decal": ("decals", "40_mode_decal.png"),
                 "mode_tracks": ("tracks", "40_mode_tracks.png"),
                 "mode_cinematic": ("cinematics", "M_cinematic_panel.png")}
CHROME_SURFACES = ("chrome_menubar_toolbars", "toolbars_original_only")
SURFACES = ("startup", "main_window", "statusbar", "menus", *CHROME_SURFACES, *MODE_SURFACES, "space_main_window")
DEFAULT_SURFACES = tuple(surface for surface in SURFACES if surface != "space_main_window")
STEP_TIMEOUT_MS = 15 * 60 * 1000       # the whole run; a hung run exits with code 2
RENDER_WAIT_STEPS = 40                  # one second each, for the 3D view to show something
FLAT_STDDEV = 3.0                       # a 3D view this flat has not rendered yet
RENDER_POLL_MS = 1000
SETTLE_MS = 2500
SHOW_WAIT_MS = 1500                     # after showing the window and after choosing the interface
OPEN_WAIT_MS = 3000                     # after open_map, before the startup capture
MENU_ACTIVATE_WAIT_MS = 300
MENU_SETTLE_MS = 700
MENU_CLOSE_WAIT_MS = 400
# A menu shot covers the window's top-left corner at least this far, and the menu with a margin.
MENU_GRAB_MIN_WIDTH_PX = 1200
MENU_GRAB_MIN_HEIGHT_PX = 1100
MENU_GRAB_MARGIN_PX = 40
CAPTION_HEIGHT_PX = 34
CAPTION_FONT_PX = 22
CAPTION_INSET_PX = (6, 5)               # caption text position inside its strip
CAPTION_PADDING_PX = 12
PAIR_GAP_PX = 8
MAIN_WINDOW_PAIR_SCALE_RATIO = 0.5      # two full main windows side by side at half size
MISSING_ORIGINAL_COLOUR = (70, 30, 30)
MISSING_ORIGINAL_TEXT_COLOUR = (255, 255, 255)
BACKGROUND = (40, 40, 40)
CAPTION = (255, 220, 120)
# Crops of the reference captures (taken at about 150% display scale).
REFERENCE_STATUS_BAR = (0, 1350, 2582, 1390)
# Structural strips only: reference captures are about 150% display scale.
REFERENCE_CHROME = (0, 0, 2582, 135)
REFERENCE_TOOLBARS = (0, 60, 2582, 135)
REFERENCE_MENUS = ("file", "edit", "view", "tools", "help")
# Beside the shots: what the captures are valid evidence of, so a later
# --pairs-only rebuild keeps the "3D NOT PRESENTED" captions.
VALIDITY_FILE = "capture.json"


def write_validity(shots: Path, *, flat_3d: bool) -> None:
    (shots / VALIDITY_FILE).write_text(json.dumps({"flat_3d": flat_3d}) + "\n", encoding="utf-8")


def read_flat_3d(shots: Path) -> bool:
    """The recorded flat-3D state. Only a record whose "flat_3d" is a real
    boolean counts; a missing, unreadable or malformed record means the 3D
    view is not evidence, so a rebuild keeps the warning."""
    path = shots / VALIDITY_FILE
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):       # missing, unreadable, truncated or not JSON
        return True
    flat_3d = record.get("flat_3d") if isinstance(record, dict) else None
    return flat_3d if isinstance(flat_3d, bool) else True


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--map", required=True, type=Path, help="the reference map (.ted) to open")
    parser.add_argument("--space-map", type=Path, help="space map for the space_main_window surface")
    parser.add_argument("--out", required=True, type=Path, help="captures, pairs and the isolated profile go here")
    parser.add_argument("--game", type=Path, help="the game folder (for textures and objects)")
    parser.add_argument("--reference", type=Path, help="the original editor's captures; pairs are built when given")
    parser.add_argument("--renderer", default="Direct3D9", choices=("Direct3D9", "OpenGL"))
    parser.add_argument("--scale", type=float, help="QT_SCALE_FACTOR for the run (1.5 approximates the reference)")
    parser.add_argument("--surfaces", default=",".join(DEFAULT_SURFACES),
                        help="comma-separated: " + ", ".join(SURFACES))
    parser.add_argument("--pairs-only", action="store_true", help="only rebuild the pairs from earlier shots")
    parser.add_argument("--allow-flat-3d", action="store_true",
                        help="continue when the 3D view never presents: the captures are chrome-only evidence")
    return parser.parse_args(argv)


def isolate(out: Path) -> Path:
    """Point every profile folder under ``out`` before TED-Edit is imported."""
    profile = out / "profile"
    for name, variable in (("user", "LOCALAPPDATA"), ("roaming", "APPDATA"), ("autosave", "TEDEDIT_AUTOSAVE_DIR"),
                           ("library", "TEDEDIT_USER_LIBRARY")):
        folder = profile / name
        folder.mkdir(parents=True, exist_ok=True)
        os.environ[variable] = str(folder)
    return profile


class CaptureInvalid(RuntimeError):
    """The scene the captures need did not come about; the run exits 1."""


class Capture:
    """Drives the window through generator steps on the Qt event loop."""

    def __init__(self, args: argparse.Namespace, profile: Path) -> None:
        from PySide6.QtCore import QSettings
        from PySide6.QtWidgets import QApplication, QMessageBox
        self.args = args
        self.shots = args.out / "shots"
        self.shots.mkdir(parents=True, exist_ok=True)
        self.log_path = args.out / "capture_log.txt"
        ini = str(profile / "tededit.ini")

        def settings(*_args: object) -> QSettings:
            return QSettings(ini, QSettings.Format.IniFormat)

        from tededit.ui import main_window
        main_window.QSettings = settings          # the window's settings: an ini file, never the registry
        seed = settings()
        if args.game is not None:
            seed.setValue("gameFolder", str(args.game))
        seed.setValue("terrainRenderer", args.renderer)
        seed.setValue("interface", "legacy")
        seed.sync()
        for kind in ("critical", "warning", "information", "question"):
            setattr(QMessageBox, kind, staticmethod(self._message_box(kind)))
        self.main_window = main_window
        self.app = QApplication.instance() or QApplication(["tededit-capture"])
        self.window = None
        self.surfaces: set[str] = {surface for surface in args.surfaces.split(",") if surface}
        if "mode_*" in self.surfaces:
            self.surfaces.remove("mode_*")
            self.surfaces.update(MODE_SURFACES)
        self.flat_3d = False

    def log(self, *parts: object) -> None:
        line = time.strftime("%H:%M:%S ") + " ".join(str(part) for part in parts)
        with open(self.log_path, "a", encoding="utf-8") as handle:
            handle.write(line + "\n")

    def _message_box(self, kind: str) -> Callable[..., object]:
        from PySide6.QtWidgets import QMessageBox

        def answer(*args: object, **_kwargs: object) -> object:
            self.log("MESSAGEBOX", kind, [str(arg) for arg in args[1:3]])
            return QMessageBox.StandardButton.No if kind == "question" else QMessageBox.StandardButton.Ok
        return answer

    # -- screen ----------------------------------------------------------------

    def _hwnd(self) -> ctypes.c_void_p:
        return ctypes.c_void_p(int(self.window.winId()))

    def front(self) -> None:
        user32 = ctypes.windll.user32
        no_size_move_activate = 0x1 | 0x2 | 0x10
        user32.SetWindowPos(self._hwnd(), ctypes.c_void_p(-1), 0, 0, 0, 0, no_size_move_activate)
        user32.SetForegroundWindow(self._hwnd())

    def frame_rect(self) -> tuple[int, int, int, int]:
        import ctypes.wintypes as wintypes
        rect = wintypes.RECT()
        ctypes.windll.user32.GetWindowRect(self._hwnd(), ctypes.byref(rect))
        return rect.left, rect.top, rect.right, rect.bottom

    def grab(self, name: str, box: tuple[int, int, int, int], *, bring_front: bool = True) -> Path:
        from PIL import ImageGrab
        if bring_front:            # never with a menu open: SetForegroundWindow closes the popup
            self.front()
        self.app.processEvents()
        self.require_editor_on_screen(name, box)
        path = self.shots / f"{name}.png"
        ImageGrab.grab(bbox=box, all_screens=True).save(path)
        self.log("SHOT", name, box, "title=", self.window.windowTitle())
        return path

    def require_editor_on_screen(self, name: str, box: tuple[int, int, int, int]) -> None:
        # Another app (a game launch, Steam) can take the foreground mid-run; a grab
        # then saves its pixels under our name, so the shot's centre must be ours.
        import ctypes.wintypes as wintypes
        user32 = ctypes.windll.user32
        user32.WindowFromPoint.argtypes = [wintypes.POINT]
        user32.WindowFromPoint.restype = wintypes.HWND
        centre = wintypes.POINT((box[0] + box[2]) // 2, (box[1] + box[3]) // 2)
        owner_pid = wintypes.DWORD()
        user32.GetWindowThreadProcessId(user32.WindowFromPoint(centre), ctypes.byref(owner_pid))
        if owner_pid.value != os.getpid():
            raise CaptureInvalid(f"{name}: another process (pid {owner_pid.value}) covers the editor")

    def widget_box(self, widget: QWidget) -> tuple[int, int, int, int]:
        from PySide6.QtCore import QPoint
        # Screen grabs are in device pixels; Qt geometry is logical.
        ratio = widget.devicePixelRatioF()
        top_left = widget.mapToGlobal(QPoint(0, 0))
        return (round(top_left.x() * ratio), round(top_left.y() * ratio),
                round((top_left.x() + widget.width()) * ratio), round((top_left.y() + widget.height()) * ratio))

    def capture_chrome(self) -> None:
        window: MainWindow = self.window
        bars: tuple[QToolBar, ...] = window.shell.toolbars.bars
        menu_box: tuple[int, int, int, int] = self.widget_box(window.menuBar())
        bottom_px: int = max(self.widget_box(bar)[3] for bar in bars)
        if "chrome_menubar_toolbars" in self.surfaces:
            self.grab("legacy_chrome_menubar_toolbars", (*menu_box[:3], bottom_px))
        if "toolbars_original_only" in self.surfaces:
            # "Original only" means the three original-style bars, excluding
            # the profile corner and workspace, not a claim about copied art.
            top_px: int = min(self.widget_box(bar)[1] for bar in bars)
            self.grab("legacy_toolbars_original_only", (menu_box[0], top_px, menu_box[2], bottom_px))

    def view_is_flat(self) -> bool | None:
        from PIL import ImageGrab, ImageStat
        view = self.window.terrain_view
        if view is None or not view.isVisible():
            return None
        left, top, right, bottom = self.widget_box(view)
        width, height = right - left, bottom - top
        image = ImageGrab.grab(bbox=(left + width // 4, top + height // 4, left + 3 * width // 4,
                                     top + 3 * height // 4), all_screens=True)
        return max(ImageStat.Stat(image).stddev) < FLAT_STDDEV

    # -- steps -----------------------------------------------------------------

    def wait_render(self) -> Iterator[int]:
        for _ in range(RENDER_WAIT_STEPS):
            yield RENDER_POLL_MS
            if self.view_is_flat() is False:
                return
        if not self.args.allow_flat_3d:
            raise CaptureInvalid("the 3D view is still flat or absent: no valid main-window evidence")
        self.flat_3d = True
        self.log("WARN: the 3D view is still flat or absent; --allow-flat-3d: chrome-only evidence")

    def menus(self) -> Iterator[int]:
        bar = self.window.menuBar()
        for action in bar.actions():
            menu = action.menu()
            if menu is None or not action.isVisible():
                continue
            label = action.text().replace("&", "").lower()
            bar.setActiveAction(action)
            yield MENU_ACTIVATE_WAIT_MS
            if not menu.isVisible():
                menu.popup(bar.mapToGlobal(bar.actionGeometry(action).bottomLeft()))
            yield MENU_SETTLE_MS
            left, top, _right, _bottom = self.frame_rect()
            menu_box = self.widget_box(menu)
            right = max(left + MENU_GRAB_MIN_WIDTH_PX, menu_box[2] + MENU_GRAB_MARGIN_PX)
            bottom = max(top + MENU_GRAB_MIN_HEIGHT_PX, menu_box[3] + MENU_GRAB_MARGIN_PX)
            self.grab(f"legacy_menu_{label}", (left, top, right, bottom), bring_front=False)
            self.log("MENU", label, [entry.text() for entry in menu.actions()])
            menu.hide()
            yield MENU_CLOSE_WAIT_MS

    def run(self) -> Iterator[int]:
        window = self.window = self.main_window.MainWindow()
        window.show()
        window.showMaximized()
        yield SHOW_WAIT_MS
        self.front()
        window.apply_saved_interface()
        yield SHOW_WAIT_MS
        started = time.time()
        opened = window.open_map(str(self.args.map))
        self.log("open", opened, round(time.time() - started, 1), "s", "shell", window.shell.name,
                 "workspace", window.view_host.current_workspace())
        if not opened:
            raise CaptureInvalid(f"the map did not open: {self.args.map}")
        yield OPEN_WAIT_MS
        if "startup" in self.surfaces:
            self.grab("legacy_main_window_startup_tab", self.frame_rect())
        yield from self.wait_render()
        write_validity(self.shots, flat_3d=self.flat_3d)
        yield SETTLE_MS
        if "main_window" in self.surfaces or "statusbar" in self.surfaces:
            self.grab("legacy_main_window", self.frame_rect())
        if "statusbar" in self.surfaces:
            self.grab("legacy_statusbar", self.widget_box(window.statusBar()))
        if any(surface in self.surfaces for surface in CHROME_SURFACES):
            self.capture_chrome()
        if "menus" in self.surfaces:
            yield from self.menus()
        for surface, (page_id, _reference) in MODE_SURFACES.items():
            if surface in self.surfaces:
                if not window.shell.tool_pane.select_page(page_id):
                    raise CaptureInvalid(f"page {page_id} is unavailable for the capture map")
                yield SETTLE_MS
                self.grab("legacy_" + surface, self.frame_rect())
        if "space_main_window" in self.surfaces:
            if self.args.space_map is None:
                raise CaptureInvalid("space_main_window needs --space-map")
            if not window.open_map(str(self.args.space_map)):
                raise CaptureInvalid("the space capture map did not open")
            if window.document.kind != "space":
                raise CaptureInvalid("--space-map must name a space map")
            yield OPEN_WAIT_MS
            yield from self.wait_render()
            self.grab("legacy_space_main_window", self.frame_rect())
        if self.args.reference is not None:
            for path in build_pairs(self.shots, self.args.reference, self.args.out / "pairs", flat_3d=self.flat_3d):
                self.log("PAIR", path)
        self.log("DONE")

    def start(self) -> int:
        from tededit.ui.timers import call_later
        self._steps = self.run()
        # call_later, never a lambda or a context singleShot (PySide retains those).
        call_later(0, self.app, self._step)
        call_later(STEP_TIMEOUT_MS, self.app, self._timed_out)
        self.app.exec()
        return 2                                    # finish() exits the process; reaching here is a hang

    def _step(self) -> None:
        from tededit.ui.timers import call_later
        try:
            delay = next(self._steps)
        except StopIteration:
            self.finish(0)
            return
        except Exception:  # noqa: BLE001  (logged; the run must end and release the display)
            self.log("FAIL", traceback.format_exc())
            self.finish(1)
            return
        call_later(delay, self.app, self._step)

    def _timed_out(self) -> None:
        self.log("TIMEOUT")
        self.finish(2)

    def finish(self, code: int) -> None:
        window = self.window
        try:
            if window is not None:
                window.autosave.close()
                if window.terrain_view is not None and hasattr(window.terrain_view, "cleanup"):
                    window.terrain_view.cleanup()
                window._detach_tasks()
                window._detach_document()
                window.hide()
        except Exception:  # noqa: BLE001  (logged; exiting anyway)
            self.log("cleanup", traceback.format_exc())
        self.log("exit", code)
        os._exit(code)


# -- pairs ---------------------------------------------------------------------------

def build_pairs(shots: Path, reference: Path, pairs: Path, *, flat_3d: bool = False) -> list[Path]:
    """Original left (or top), Legacy right (or bottom), each captioned. With
    ``flat_3d`` the main-window captions say the 3D area is not evidence."""
    from PIL import Image, ImageDraw, ImageFont
    pairs.mkdir(parents=True, exist_ok=True)
    try:
        font = ImageFont.truetype("segoeui.ttf", CAPTION_FONT_PX)
    except OSError:
        font = ImageFont.load_default()

    def captioned(image: Image.Image, text: str) -> Image.Image:
        width = max(image.width, int(ImageDraw.Draw(image).textlength(text, font=font)) + CAPTION_PADDING_PX)
        out = Image.new("RGB", (width, image.height + CAPTION_HEIGHT_PX), BACKGROUND)
        out.paste(image, (0, CAPTION_HEIGHT_PX))
        ImageDraw.Draw(out).text(CAPTION_INSET_PX, text, fill=CAPTION, font=font)
        return out

    def side(left: Image.Image, right: Image.Image, left_text: str, right_text: str, name: str,
             scale: float = 1.0, vertical: bool = False) -> Path:
        if scale != 1.0:
            left = left.resize((int(left.width * scale), int(left.height * scale)), Image.LANCZOS)
            right = right.resize((int(right.width * scale), int(right.height * scale)), Image.LANCZOS)
        left, right = captioned(left, left_text), captioned(right, right_text)
        if vertical:
            out = Image.new("RGB", (max(left.width, right.width), left.height + right.height + PAIR_GAP_PX),
                            BACKGROUND)
            out.paste(left, (0, 0))
            out.paste(right, (0, left.height + PAIR_GAP_PX))
        else:
            out = Image.new("RGB", (left.width + right.width + PAIR_GAP_PX, max(left.height, right.height)),
                            BACKGROUND)
            out.paste(left, (0, 0))
            out.paste(right, (left.width + PAIR_GAP_PX, 0))
        path = pairs / f"{name}.png"
        out.save(path)
        return path

    def load(folder: Path, name: str) -> Image.Image | None:
        path = folder / name
        return Image.open(path).convert("RGB") if path.exists() else None

    made: list[Path] = []
    original = load(reference, "00_main_window.png")
    for ours_name, pair in (("legacy_main_window.png", "main_window"),
                            ("legacy_main_window_startup_tab.png", "main_window_startup_tab")):
        ours = load(shots, ours_name)
        if original is not None and ours is not None:
            caption = f"LEGACY {ours_name}" + (" (3D NOT PRESENTED: chrome only)" if flat_3d else "")
            made.append(side(original, ours, "ORIGINAL 00_main_window.png", caption, pair,
                             MAIN_WINDOW_PAIR_SCALE_RATIO))
    for surface, crop in zip(CHROME_SURFACES, (REFERENCE_CHROME, REFERENCE_TOOLBARS)):
        ours = load(shots, f"legacy_{surface}.png")
        if original is not None and ours is not None:
            made.append(side(original.crop(crop), ours, "ORIGINAL chrome", "LEGACY " + surface,
                             surface, vertical=True))
    for surface, (_page_id, reference_name) in MODE_SURFACES.items():
        ours = load(shots, f"legacy_{surface}.png")
        theirs = load(reference, reference_name)
        if ours is not None and theirs is not None:
            made.append(side(theirs, ours, f"ORIGINAL {reference_name}", f"LEGACY {surface}", surface,
                             MAIN_WINDOW_PAIR_SCALE_RATIO))
    space = load(shots, "legacy_space_main_window.png")
    space_reference = load(reference, "space_main_window.png")
    if space is not None and space_reference is not None:
        made.append(side(space_reference, space, "ORIGINAL space", "LEGACY space", "space_main_window",
                         MAIN_WINDOW_PAIR_SCALE_RATIO))
    status = load(shots, "legacy_statusbar.png")
    if original is not None and status is not None:
        made.append(side(original.crop(REFERENCE_STATUS_BAR), status, "ORIGINAL status bar",
                         "LEGACY status bar", "statusbar", vertical=True))
    for label in (*REFERENCE_MENUS, "settings"):
        ours = load(shots, f"legacy_menu_{label}.png")
        theirs = load(reference, f"01_menu_{label}.png")
        if ours is None:
            continue
        if theirs is None:
            theirs = Image.new("RGB", (ours.width, ours.height), MISSING_ORIGINAL_COLOUR)
            ImageDraw.Draw(theirs).text((CAPTION_PADDING_PX, CAPTION_PADDING_PX), "ORIGINAL: no such menu",
                                        fill=MISSING_ORIGINAL_TEXT_COLOUR, font=font)
        made.append(side(theirs, ours, f"ORIGINAL 01_menu_{label}.png", f"LEGACY legacy_menu_{label}.png",
                         f"menu_{label}"))
    return made


def main(argv: list[str]) -> int:
    args = parse_args(argv)
    args.out = args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.scale:
        os.environ["QT_SCALE_FACTOR"] = str(args.scale)
    profile = isolate(args.out)
    sys.path.insert(0, str(REPOSITORY))
    if not args.pairs_only:
        return Capture(args, profile).start()        # exits the process when the run ends
    if args.reference is None:
        print("--reference is required to build pairs")
        return 1
    shots = args.out / "shots"
    for path in build_pairs(shots, args.reference, args.out / "pairs", flat_3d=read_flat_3d(shots)):
        print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
