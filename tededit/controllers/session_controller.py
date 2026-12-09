"""Map-wide settings and commands (the design notes recorded test results, §2.2).

Commands that need a dialog (Open, Save As, Shift Map...) ask the host to run
the dialog; the map edits themselves run here and report through status.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any
from collections.abc import Callable

from PySide6.QtCore import Signal

from .. import kernel, symmetry
from ..protection import protection_confirm
from ..ui.renderer_crash_guard import DEFAULT_RENDERER, DIRECT3D9, OPENGL
from .base import ToolController
from .schema import Applicability, Command, Setting, StateSource

if TYPE_CHECKING:
    from ..document import MapDocument
    from ..model import MapModel
    from ..cinematic import CinematicDocument
    from ..document import MapDocument, MirrorResult
    from ..protection import ProtectionConfirm
    from ..replay import ReplayDocument
    from ..symmetry import MirrorOverlay

NO_UNSAVED_MAP_CHANGES_REASON = "No unsaved map changes"
EXPORT_LOBBY_PREVIEW_REASON = "Open a land or space map saved on disk"

AUTOSAVE_MINUTES = (0, 2, 5, 10)
RENDERERS = ((OPENGL, "OpenGL (approximate)"),
             (DIRECT3D9, "Direct3D 9 (game shaders)"))


def _doc(controller: SessionController) -> MapDocument | None:
    return controller.session.map_document


def _can_save_now(controller: SessionController) -> bool:
    doc = _doc(controller)
    return doc is not None and (doc.editable or getattr(doc, "objects_editable", False))


def _can_save(controller: SessionController) -> Applicability:
    return Applicability.when(_can_save_now(controller), "Open an editable map")


def _test_game(controller: SessionController) -> Applicability:
    doc = _doc(controller)
    return Applicability.when(_can_save_now(controller) or (doc is not None and not doc.dirty and doc.path is not None),
                              "Open a map saved on disk")


def _revert(controller: "SessionController") -> Applicability:
    document: MapDocument | None = _doc(controller)
    if document is None or document.path is None:
        return Applicability.when(False, "Open a map saved on disk")
    # LF8 follows the original dirty-document gate only in the Legacy shell.
    if controller.interface() == "legacy" and not document.dirty:
        return Applicability.when(False, NO_UNSAVED_MAP_CHANGES_REASON)
    return Applicability.when(True, "")


def _export(controller: SessionController) -> Applicability:
    doc, model = _doc(controller), getattr(controller.host, "model", None)
    return Applicability.when(model is not None and model.heights is not None
                              and (doc is None or doc.path is not None), "Open a land map saved on disk")


def _export_lobby_preview(controller: "SessionController") -> Applicability:
    """Land maps need a heightfield for Flat; a space map exports Rendered only,
    which frames its extent from the saved document."""
    document: MapDocument | None = _doc(controller)
    if document is not None and document.kind == "space":
        return Applicability.when(document.path is not None, EXPORT_LOBBY_PREVIEW_REASON)
    model: MapModel | None = getattr(controller.host, "model", None)
    has_heightfield: bool = model is not None and model.heights is not None
    return Applicability.when(has_heightfield and (document is None or document.path is not None),
                              EXPORT_LOBBY_PREVIEW_REASON)


def _count(n: int, one: str, many: str) -> str:
    return f"{n} {one if n == 1 else many}"


def _land_transform(controller: SessionController) -> Applicability:
    doc = _doc(controller)
    return Applicability.when(doc is not None and doc.editable and doc.kind == "land",
                              "Open an editable land map")


def _resize_available(controller: "SessionController") -> Applicability:
    document: MapDocument | None = _doc(controller)
    return Applicability.when(document is not None and document.settings_editable, "Open an editable map")


def _has_map(controller: SessionController) -> Applicability:
    return Applicability.when(_doc(controller) is not None, "Open a map")


def _shadows(controller: SessionController) -> Applicability:
    """The lighting gate's reason (Decision 9): land maps with terrain only."""
    doc = _doc(controller)
    kind = getattr(doc, "kind", None)    # partial viewer documents carry no kind
    if kind == "space":
        return Applicability.when(False, "Space maps have no editable terrain or lighting")
    return Applicability.when(kind == "land" and getattr(doc, "editable", False)
                              and getattr(doc, "light", None) is not None, "Open an editable land map")


def _target(controller: SessionController) -> tuple[str, CinematicDocument | MapDocument | ReplayDocument | None]:
    """The document Undo and Redo act on: the last edited one (Session.target)."""
    kind = controller.session.target
    return kind, (_doc(controller) if kind == "map" else controller.session.document(kind))


def _undo(controller: SessionController) -> Applicability:
    _kind, doc = _target(controller)
    return Applicability.when(doc is not None and doc.can_undo, "Nothing to undo")


def _redo(controller: SessionController) -> Applicability:
    _kind, doc = _target(controller)
    return Applicability.when(doc is not None and doc.can_redo, "Nothing to redo")


SEQUENCE_EDITS = {"cinematic": "cinematic edit", "replay": "replay edit"}


from .schema import Choice
from .terrain import SESSION_TOOLS, SHAPE_TOOLS, STAMP_TOOL

# The paint tools name their Polygon mode (X2).
PAINT_TOOL_TIPS = {"Paint texture": "Paint texture: drag to paint the slot; Mode Sample, Fill or Polygon "
                                    "(click corners or Shift+drag a lasso, then Enter fills)",
                   "Paint passability": "Paint passability: drag to paint the code; Mode Polygon "
                                        "(click corners or Shift+drag a lasso, then Enter fills)"}
SHAPE_TOOL_TIPS = {"Ramp": "Ramp: click the start and the end, then Enter (Esc cancels)",
                   "Plateau": "Plateau: click corners or Shift+drag a lasso, then Enter (Esc cancels)",
                   STAMP_TOOL: "Stamp: click to apply once. R turns it 15°, Shift+R 90°",
                   "Protect": ("Protect: click corners or Shift+drag a lasso, then Enter (Esc cancels); no height, "
                               "texture or passability write changes the region"),
                   "Path": ("Path: click points, or choose a path in the list; drag a point to move it and "
                            "Ctrl+click it to remove it; Enter applies the recipe as one undo entry (Esc cancels)")}
SHAPE_UNAVAILABLE = "Ramp, Plateau, Stamp, Protect and Path need an editable land map (space maps have no heights)"


def _tool_available(controller: SessionController, tool: str, place: bool) -> bool:
    doc = controller.map_document
    editable = doc is not None and doc.editable
    from ..features import TOOLS
    if tool == "Select":
        return True
    if tool == "Cinematics":
        return True
    if tool == "Measure":
        # Lengths over the terrain: space maps have no heights (the Objects
        # Ruler measures there).
        return doc is not None and doc.heights is not None
    if tool == "Water":
        return (doc is not None and getattr(doc, "kind", "unknown") == "land"
                and getattr(doc, "settings_editable", False))
    if tool == "Environment":
        if doc is None:
            return False
        try:
            from .. import fields
            return bool(fields.list_fields(doc))
        except Exception:
            return False
    if tool in TOOLS:
        # Tool selection is read-only browsing; authoring stays evidence-gated.
        return doc is not None and getattr(doc, "kind", "unknown") == "land"
    if tool == "Place":
        return doc is not None and place
    if tool == "Paint texture":
        return editable and doc.layers is not None and "texture" not in doc.errors
    if tool == "Paint passability":
        return editable and doc.passability is not None
    if tool in SHAPE_TOOLS:
        return editable and getattr(doc, "kind", "unknown") == "land"
    return editable


def _tool_choices(controller: SessionController) -> tuple[Choice, ...]:
    place = controller.hub.objects.can_place()
    return tuple(Choice(tool, tool, _tool_available(controller, tool, place), controller.tool_tooltip(tool) or "")
                 for tool in SESSION_TOOLS)


def _mirror_choices(controller: SessionController) -> tuple[Choice, ...]:
    """The live mirror modes (W4); Diagonal only on square maps, every mode
    only on maps with a terrain grid, each refusal with its reason."""
    doc = controller.map_document
    width, height = (getattr(doc, "width", 0), getattr(doc, "height", 0)) if doc is not None else (0, 0)
    result = []
    for mode in symmetry.MODES:
        usable, reason = symmetry.available(mode, width, height)
        if doc is None and mode != "Off":
            usable, reason = False, "Open a map"
        result.append(Choice(mode, mode, usable, reason))
    return tuple(result)


def _mirror_valid(controller: SessionController, value: str) -> str:
    choice = next((c for c in _mirror_choices(controller) if c.value == value), None)
    if choice is None:
        return f"Unknown mirror mode {value}"
    return "" if choice.enabled else choice.reason


def _lighting(controller: SessionController) -> Applicability:
    doc = controller.map_document
    return Applicability.when(doc is not None and doc.editable, "Open an editable map",
                              "Height edits make baked lighting stale.")


class SessionController(ToolController):
    id = "session"
    title = "Session"
    attribute = "session_controller"
    # Emitted once configure has taken a new map: views rebuild what reads
    # map_document (the mirror overlay), which still named the previous map
    # while the session announced the replacement.
    map_configured = Signal()

    def set(self, name: str, value: int | str, *, force: bool = False) -> bool:
        if name == "tool" and value != self.get("tool"):
            choice = next((c for c in self.choices("tool") if c.value == value), None)
            if choice is None or not choice.enabled:
                self.report("warning", choice.reason if choice and choice.reason else f"{value} is unavailable")
                return False
            self.hub.end_stroke()
        if name == "tool" and value in ("Select", "Place") and hasattr(self.hub, "objects"):
            objects = self.hub.objects
            if not getattr(objects, "_changing_mode", False):
                mapped = "Place" if objects.get("mode") in ("Place", "Scatter", "Spline") else "Select"
                if mapped != value:
                    objects.set("mode", value)
        changed = super().set(name, value, force=force)
        if name == "theme" and changed:
            self.request_refresh()        # theme.dark / theme.light availability follows the value
            self.hub.notify_actions()     # the window's menu actions read it through _update_actions
        return changed

    SETTINGS = (
        Setting("tool", str, "Select", "Tool", "Tools", 0, choices=_tool_choices),
        Setting("recompute_lighting", bool, False, "Recompute lighting on save", "Tools", 1,
                applicability=_lighting),

        Setting("autosave_minutes", int, 10, "Autosave", "Settings", 2, state_source=StateSource.SESSION,
                choices=tuple((m, f"Every {m} minutes" if m else "Off") for m in AUTOSAVE_MINUTES)),
        Setting("renderer", str, DEFAULT_RENDERER, "3D renderer", "Settings", 3, state_source=StateSource.SESSION,
                choices=RENDERERS, modern=True),
        # Decision 12 (D16): the modifiers held with viewport focus ("SHIFT",
        # "CTRL", "SHIFT CTRL" or ""), published by the viewport input and
        # shown by the status readouts.
        Setting("modifiers", str, "", "Held modifiers", "Status", 4, modern=True,
                tooltip="Modifier keys held while the viewport has focus"),
        # Decision 14 (D10): the Modern theme variant, persisted by the window
        # as themeVariant and applied live to every Modern root; Legacy is never themed.
        Setting("theme", str, "dark", "Theme", "Settings", 5, state_source=StateSource.SESSION,
                choices=(("dark", "Dark"), ("light", "Light")), modern=True,
                tooltip="Modern interface colours: dark (default) or light"),
        # Live mirror (Phase 7 W4, Decision 10): session state, not saved.
        Setting("mirror", str, "Off", "Mirror", "Tools", 6, state_source=StateSource.SESSION,
                choices=_mirror_choices, validation=_mirror_valid,
                tooltip="Mirror brushes, Ramp, Plateau and new objects about the grid centre: "
                        "X (left-right), Y (top-bottom), Diagonal (square maps), 180° or 4-way"),
    )

    COMMANDS = (
        Command("agent.setup", "Set up agent...", "set_up_agent", target_document="none"),
        Command("agent.bridge", "Agent bridge", "toggle_agent_bridge", target_document="none"),
        Command("file.new_land", "New &Land...", "new_land", shortcut=("Ctrl+L", "Ctrl+N"),
                legacy_alias="New Land"),
        Command("file.new_space", "New &Space...", "new_space",
                legacy_alias="New Space"),
        Command("file.open", "&Open…", "open", shortcut=("std:Open",)),
        Command("file.save", "&Save", "save", shortcut=("Ctrl+S",), availability=_can_save),
        Command("file.save_as", "Save &As…", "save_as", shortcut=("Ctrl+Shift+S", "Ctrl+A"), availability=_can_save),
        Command("file.revert", "&Revert", "revert", shortcut=("Ctrl+R",), availability=_revert),
        Command("file.export_map_preview", "Generate Map Preview Image...", "export_map_preview",
                availability=_export, legacy_alias="Generate Map Preview"),
        Command("file.export_preview", "Export map preview…", "export_preview", availability=_export_lobby_preview),
        Command("file.test_in_game", "Test in game…", "test_in_game", shortcut=("Ctrl+G",),
                availability=_test_game),
        # Phase 7 W7 (B24): save, install, preview, close a running game if
        # allowed, relaunch; the Test in Game dialog when nothing is remembered.
        Command("file.test_again", "Test again", "test_again", shortcut=("F5",),
                availability=_test_game,
                tooltip="Test again: save, install to the remembered slot, export the map preview, "
                        "close the running game if allowed and launch (F5)"),
        Command("app.quit", "&Quit", "quit", target_document="none", shortcut=("std:Quit",)),
        Command("edit.undo", "Undo", "undo", shortcut=("Ctrl+Z", "Alt+Backspace"), availability=_undo),
        Command("edit.redo", "Redo", "redo", shortcut=("Ctrl+Y", "Ctrl+Shift+Z"), availability=_redo),
        Command("map.shift", "Shift Map...", "shift_map", availability=_land_transform, legacy_alias="Shift Map"),
        Command("map.rotate", "Rotate Map...", "rotate_map", availability=_land_transform,
                legacy_alias="Rotate Map"),
        Command("map.resize", "Resize Map...", "resize_map", availability=_resize_available,
                legacy_alias="Resize Map"),
        # Phase 7 W4 (J13): TED-Edit only, no key.
        Command("map.mirror_half", "Mirror Map Half...", "mirror_map_half", availability=_land_transform),
        Command("map.properties", "Map Properties…", "map_properties", shortcut=("Ctrl+M",),
                availability=_has_map, legacy_alias="Map Properties"),
        Command("map.compute_shadows", "Compute Terrain Shadows", "compute_shadows", shortcut=("Ctrl+E",),
                availability=_shadows, legacy_alias="Compute Terrain Shadows"),
        Command("settings.game_folder", "Game folder…", "choose_game_folder", target_document="none"),
        Command("settings.mod_folder", "Choose mod folder…", "choose_mod_folder", target_document="none"),
        Command("settings.clear_mod_folder", "Clear mod folder", "clear_mod_folder", target_document="none"),
        Command("settings.template_index", "Template index…", "choose_template_index", target_document="none"),
        Command("settings.thumbnails", "Thumbnails?", "open_thumbnail_settings", target_document="none",
                modern=True),
        Command("thumbnails.rebuild", "Rebuild Thumbnails", "rebuild_thumbnails", target_document="none",
                modern=True),
        Command("thumbnails.retry_failed", "Retry failed thumbnails", "retry_failed_thumbnails", target_document="none",
                modern=True),
        Command("hints.reset", "Reset hints", "reset_hints", target_document="none",
                modern=True),
        Command("help.about", "&About", "about", target_document="none"),
        Command("help.show_logs", "Show &log files", "show_logs", target_document="none", modern=True,
                tooltip="Open the folder of TED-Edit's session logs, to attach to a bug report"),
        Command("interface.toggle", "Switch interface", "toggle_interface", target_document="none",
                shortcut=("Ctrl+Shift+L",), modern=True,
                legacy_alias="Toggle interface"),
        Command("interface.legacy", "Legacy", "use_legacy", target_document="none",
                availability=lambda c: Applicability.when(c.interface() != "legacy", "Already in Legacy"),
                modern=True),
        Command("interface.modern", "Modern", "use_modern", target_document="none",
                availability=lambda c: Applicability.when(c.interface() != "modern", "Already in Modern"),
                modern=True),
        Command("theme.dark", "Dark", "use_dark_theme", target_document="none",
                availability=lambda c: Applicability.when(c.get("theme") != "dark", "Already dark"),
                modern=True,
                tooltip="Dark Modern colours (the default); Legacy is unchanged"),
        Command("theme.light", "Light", "use_light_theme", target_document="none",
                availability=lambda c: Applicability.when(c.get("theme") != "light", "Already light"),
                modern=True,
                tooltip="Light Modern colours; Legacy is unchanged"),
        Command("renderer.retry_3d", "Retry 3D", "retry_3d", target_document="none",
                availability=lambda c: Applicability.when(bool(getattr(c.host, "renderer_failure", ""))
                                                          and not getattr(getattr(c.host, "renderer_recovery", None), "retry_pending", False)
                                                          and not getattr(getattr(c.host, "renderer_recovery", None), "recovery_pending", False),
                                                          "The 3D view is available"),
                modern=True),

        Command("palette.open", "Command palette", "open_palette", target_document="none", shortcut=("Ctrl+K",)),
        *(Command(f"tool.{name}", label, handler, target_document="none", shortcut=(key,))
          for name, label, handler, key in (("texture", "Texture", "choose_texture", "Ctrl+F1"),
              ("height", "Height", "choose_height", "Ctrl+F2"), ("environment", "Scene", "choose_environment", "Ctrl+F3"),
              ("objects", "Objects", "choose_objects", "Ctrl+F4"))),
        # Events has no rail entry: it is the Cinematics tool's replay page (Decision 10).
        Command("tool.events", "Replay Events", "show_events", target_document="none", legacy_alias="Events"),
        *(Command(f"rail.{key}", label, handler, target_document="none", shortcut=(key,), scope="viewport",
                  legacy_alias="AI Data" if key == "8" else None)
          for key, label, handler in (("1", "Height", "choose_height"), ("2", "Texture", "choose_texture"),
              ("3", "Passability", "choose_passability"), ("4", "Water", "choose_water"), ("5", "Objects", "choose_objects"),
              ("6", "Decals", "choose_decals"), ("7", "Tracks", "choose_tracks"), ("8", "AI Zones", "choose_zones"),
              ("9", "Cinematics", "choose_cinematics"), ("0", "Environment", "choose_environment"))),
    )

    def open_thumbnail_settings(self) -> bool:
        return self._host_call("open_thumbnail_settings")

    def rebuild_thumbnails(self) -> bool:
        return self._host_call("rebuild_thumbnails")

    def retry_failed_thumbnails(self) -> bool:
        manager = getattr(self.host, "thumbnail_manager", None)
        if manager is None:
            return False
        manager.retry(list(manager.cache.failures()))
        return True

    def open_palette(self) -> bool:
        return self._host_call("open_palette")

    def reset_hints(self) -> bool:
        return self._host_call("reset_hints")

    def choose_height(self) -> bool:
        return self.set("tool", self.hub.height.get("operation"))

    def choose_texture(self) -> bool:
        return self.set("tool", "Paint texture")

    def choose_passability(self):
        return self.set("tool", "Paint passability")

    def choose_water(self):
        return self.set("tool", "Water")

    def choose_objects(self) -> bool:
        return self.hub.objects.set("mode", self.hub.objects.get("mode"), force=True)

    def choose_decals(self):
        return self.set("tool", "Decals")

    def choose_tracks(self):
        return self.set("tool", "Tracks")

    def choose_zones(self):
        return self.set("tool", "AI Zones")

    def choose_cinematics(self):
        return self.set("tool", "Cinematics")

    def show_events(self) -> bool:
        """The Cinematics tool with the replay events page shown."""
        if self.get("tool") != "Cinematics" and not self.set("tool", "Cinematics"):
            return False
        return self._host_call("show_tool_page", "events")

    def choose_environment(self):
        return self.set("tool", "Environment")

    # Dialog-backed commands: the host runs the dialog and calls back.
    def new_land(self):
        return self.host.new_land()

    def new_space(self):
        return self.host.new_space()

    def open(self, path=None):
        return self.host.open_map(path) if path else self.host.choose_map()

    def save(self, path=None):
        return self.host.save_map(path=path) if path else self.host.save_map()

    def save_as(self):
        return self.host.save_as()

    def revert(self):
        return self.host.revert_map()

    def export_map_preview(self) -> bool:
        return self.host.export_original_map_preview()

    def export_preview(self):
        return self.host.export_lobby_preview()

    def test_in_game(self):
        return self.host.test_in_game()

    def test_again(self):
        return self.host.test_again()

    def quit(self):
        return self.host.close()

    def choose_game_folder(self):
        return self.host.choose_game_folder()

    def choose_mod_folder(self):
        return self.host.choose_mod_folder()

    def clear_mod_folder(self):
        return self.host.clear_mod_folder()

    def choose_template_index(self):
        return self.host.choose_template_index()

    def about(self):
        return self.host.show_about()

    def show_logs(self) -> None:
        self.host.show_log_folder()

    # Edits that run here.
    def undo(self) -> bool:
        self.hub.end_stroke()
        _kind, doc = _target(self)
        return bool(doc is not None and doc.can_undo and doc.undo())

    def redo(self) -> bool:
        self.hub.end_stroke()
        _kind, doc = _target(self)
        return bool(doc is not None and doc.can_redo and doc.redo())

    def _history_text(self, verb: str, label: str | None) -> str:
        return f"{verb} {label}" if label else verb

    def _label(self, side: str) -> str | None:
        kind, doc = _target(self)
        if doc is None:
            return None
        if kind == "map":
            return getattr(doc.history, f"{side}_label")
        return SEQUENCE_EDITS[kind] if getattr(doc, f"can_{side}") else None

    def undo_text(self) -> str:
        return self._history_text("Undo", self._label("undo"))

    def redo_text(self) -> str:
        return self._history_text("Redo", self._label("redo"))

    def shift_map(self, **parameters) -> bool:
        return self.shift(**parameters) if parameters else self.host.shift_map()

    def rotate_map(self, **parameters):
        return self.rotate(**parameters) if parameters else self.host.rotate_map()

    def resize_map(self, **parameters):
        return self.resize(**parameters) if parameters else self.host.resize_map()

    def mirror_map_half(self, **parameters) -> MirrorResult:
        return self.mirror_half(**parameters) if parameters else self.host.mirror_map_half()

    def map_properties(self) -> bool:
        """J1: the Map group of the settings, in whichever shell is up."""
        return self._host_call("show_map_properties")

    def compute_shadows(self) -> bool:
        """J7 (Decision 9): bake the lighting into the preview as one undo
        entry, and let the next save bake through the kernel."""
        doc = _doc(self)
        self.hub.end_stroke()
        if self.guarded("", doc.compute_shadows) is None:
            return False
        self.set("recompute_lighting", True)
        self.report("info", "Lighting recomputed; it is written at the next save")
        return True

    def _transform(self, operation: Callable[..., Any], message: Callable[..., Any],
                   confirm: ProtectionConfirm | None = None, *, moves: bool = False) -> bool | list:
        doc = self.session.map_document
        revision = getattr(doc, "revision", None)
        try:
            result = operation()
        except Exception as exc:
            self.report("error", kernel.error_message(exc))
            return False
        if confirm is not None and confirm.declined:
            self.report("info", confirm.message)
            return False
        self.report("info", message(result))
        doc = self.session.map_document
        for text in getattr(doc, "sidecar_messages", ()) if doc is not None else ():
            self.report("warning", text)
        if moves and doc is not None and getattr(doc, "revision", None) != revision:
            self._drop_mask_polygons()
        return result

    def _drop_mask_polygons(self) -> None:
        """Shift and Rotate move the ground under the families' mask polygons
        (row 1.7). The polygons are session settings outside the undo
        history, so they cannot follow an undo of the move: they are cleared.
        Resize and a height map load keep the coordinates, as they keep the
        protect regions'."""
        from .terrain import FAMILIES
        cleared = 0
        for family in FAMILIES:
            controller = self.hub.by_id(family)
            if controller.get("mask_polygon"):
                cleared += bool(controller.set("mask_polygon", ()))
        if cleared:
            self.report("warning", f"{_count(cleared, 'mask polygon', 'mask polygons')} cleared: the map moved "
                                   "under it")

    def shift(self, dx: float, dy: float, move_tracks: bool = False, move_decals: bool = False) -> bool:
        doc = _doc(self)
        confirm = protection_confirm(self.prompts, "Shift map", True)
        return self._transform(lambda: doc.shift_map(dx, dy, move_tracks=move_tracks, move_decals=move_decals,
                                                     confirm=confirm),
                               lambda changed: "Map shifted" if changed else "Map unchanged", confirm, moves=True)

    def resize(self, width_patches: int, height_patches: int) -> bool:
        doc = _doc(self)
        confirm = protection_confirm(self.prompts, "Resize map", True)
        return self._transform(lambda: doc.resize_map(width_patches, height_patches, confirm=confirm),
                               lambda changed: "Map resized" if changed else "Map unchanged", confirm)

    def rotate(self, angle: float) -> list:
        doc = _doc(self)

        def message(deleted: list) -> str:
            noun = "object" if len(deleted) == 1 else "objects"
            return f"Map rotated; {len(deleted)} {noun} deleted"
        confirm = protection_confirm(self.prompts, "Rotate map", True)
        return self._transform(lambda: doc.rotate_map(angle, confirm=confirm), message, confirm, moves=True)

    def mirror_half(self, mode: str, source: str, seam: int, renumber: bool,
                    progress: Callable[..., Any] | None = None) -> MirrorResult | None:
        """Mirror map half (W4) with the window's template provider; reports
        the counts, why Team_NN types were kept and any warning."""
        doc = _doc(self)
        try:
            result = doc.mirror_half(mode, source, seam, renumber, self.hub.objects.provider, progress=progress)
        except Exception as exc:
            # Never silent: the status bar shows it and mirror_message keeps
            # it for the caller (the window, the native test).
            self.mirror_message = f"Mirror Map Half failed: {kernel.error_message(exc)}"
            self.report("error", self.mirror_message)
            return None
        text = (f"Map mirrored: {_count(result.deleted, 'object', 'objects')} deleted, "
                f"{_count(result.copied, 'copy', 'copies')} made")
        if result.renumbered:
            text += f", {_count(result.renumbered, 'Team_NN type', 'Team_NN types')} renumbered"
        notes = [note for note in (result.kept_types, *result.warnings) if note]
        self.mirror_message = "; ".join([text, *notes])
        self.report("warning" if notes else "info", self.mirror_message)
        return result

    def tool_tooltip(self, tool: str) -> str | None:
        from ..features import TOOLS, capability
        from ..templates import IN_MAP_NOTICE
        if tool in TOOLS:
            return "Select to inspect. " + capability(TOOLS[tool], getattr(self.map_document, "kind", "unknown")).reason
        if tool == "Place":
            return "Click to place the selected type" if self.hub.objects.can_place() else IN_MAP_NOTICE
        if tool == "Measure":
            if self.map_document is None:
                return "Open a map"
            if self.map_document.heights is None:
                return "Measure needs terrain heights (space maps have none; the Objects Ruler measures there)"
            return ("Measure: click points for lengths, rise and grade (M; Backspace removes the last, "
                    "Esc clears)")
        if tool in SHAPE_TOOLS:
            place = self.hub.objects.can_place()
            return SHAPE_TOOL_TIPS[tool] if _tool_available(self, tool, place) else SHAPE_UNAVAILABLE
        from .terrain import FAMILY_ALT_TIP, HEIGHT_TOOLS
        if tool in PAINT_TOOL_TIPS:
            return f"{PAINT_TOOL_TIPS[tool]}. {FAMILY_ALT_TIP}"
        if tool in HEIGHT_TOOLS:
            return FAMILY_ALT_TIP          # the Alt keys (X8, P8-D10)
        return None

    def mirror_mode(self) -> str:
        """The live mirror mode the edits apply: the setting when it is usable
        on the current map, else "Off"."""
        mode = self.get("mirror")
        doc = self.map_document
        if mode == "Off" or doc is None:
            return "Off"
        return mode if symmetry.available(mode, doc.width, doc.height)[0] else "Off"

    def mirror_overlay(self) -> MirrorOverlay | None:
        """The views' MirrorOverlay (axes, and the playable bounds' own centre
        when they are not symmetric), kept while its inputs are unchanged."""
        doc = self.map_document
        mode = self.mirror_mode()
        if mode == "Off" or doc is None:
            return None
        # As MapDocument._cached_read: a live colour preview's overrides (a
        # new tuple per access) change no bounds, so they are not in the key.
        key = (mode, id(doc), doc.width, doc.height, doc.settings_revision[:2])
        cached = getattr(self, "_mirror_overlay", None)
        if cached is not None and cached[0][:4] == key[:4] and all(
                a is b for a, b in zip(cached[0][4], key[4])):
            return cached[1]
        try:
            bounds = doc.playable_bounds() if doc.kind == "land" else None
        except Exception:
            bounds = None
        value = symmetry.overlay(mode, doc.width, doc.height, bounds)
        if cached is not None and cached[1] == value:
            value = cached[1]
        self._mirror_overlay = (key, value)
        return value

    def configure(self, document: MapDocument | None) -> None:
        super().configure(document)
        if self.get("mirror") != "Off" and _mirror_valid(self, self.get("mirror")):
            # A mode the new map cannot use (Diagonal on a rectangular map,
            # any mode on a space map) does not carry over.
            self.set("mirror", "Off")
        editable = document is not None and document.editable
        if not editable:
            self.set("recompute_lighting", False)
        # Configure judges Place by editability (the selected type is checked later), as before.
        if not _tool_available(self, self.get("tool"), editable):
            self.set("tool", "Select", force=True)
        self.map_configured.emit()

    def interface(self) -> str:
        shell = getattr(self.host, "shell", None)
        return getattr(shell, "name", "legacy")

    def _host_call(self, name: str, *args) -> bool | None:
        call = getattr(self.host, name, None)
        if call is None:
            self.report("error", "Interface switching is not available here")
            return False
        return call(*args)

    def toggle_interface(self) -> bool:
        return self._host_call("request_interface", "modern" if self.interface() == "legacy" else "legacy")

    def toggle_agent_bridge(self) -> None:
        self._host_call("toggle_agent_bridge")

    def set_up_agent(self) -> None:
        self._host_call("set_up_agent")

    def use_legacy(self) -> bool:
        return self._host_call("request_interface", "legacy")

    def use_modern(self) -> bool:
        return self._host_call("request_interface", "modern")

    def use_dark_theme(self) -> bool:
        return self.set("theme", "dark")

    def use_light_theme(self) -> bool:
        return self.set("theme", "light")

    def retry_3d(self):
        return self._host_call("retry_3d")
