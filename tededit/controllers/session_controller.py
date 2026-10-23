"""Map-wide settings and commands (the design notes recorded test results, §2.2).

Commands that need a dialog (Open, Save As, Shift Map...) ask the host to run
the dialog; the map edits themselves run here and report through status.
"""

from .. import kernel
from .base import ToolController
from .schema import Applicability, Command, Setting, StateSource

AUTOSAVE_MINUTES = (0, 2, 5, 10)
RENDERERS = (("OpenGL", "OpenGL (approximate)"),
             ("Direct3D9", "Direct3D 9 (game shaders, experimental)"))


def _doc(controller):
    return controller.session.map_document


def _can_save_now(controller):
    doc = _doc(controller)
    return doc is not None and (doc.editable or getattr(doc, "objects_editable", False))


def _can_save(controller):
    return Applicability.when(_can_save_now(controller), "Open an editable map")


def _test_game(controller):
    doc = _doc(controller)
    return Applicability.when(_can_save_now(controller) or (doc is not None and not doc.dirty and doc.path is not None),
                              "Open a map saved on disk")


def _revert(controller):
    doc = _doc(controller)
    return Applicability.when(doc is not None and doc.path is not None, "Open a map saved on disk")


def _export(controller):
    doc, model = _doc(controller), getattr(controller.host, "model", None)
    return Applicability.when(model is not None and model.heights is not None
                              and (doc is None or doc.path is not None), "Open a land map saved on disk")


def _land_transform(controller):
    doc = _doc(controller)
    return Applicability.when(doc is not None and doc.editable and doc.kind == "land",
                              "Open an editable land map")


def _has_map(controller):
    return Applicability.when(_doc(controller) is not None, "Open a map")


def _shadows(controller):
    """The lighting gate's reason (Decision 9): land maps with terrain only."""
    doc = _doc(controller)
    kind = getattr(doc, "kind", None)    # partial viewer documents carry no kind
    if kind == "space":
        return Applicability.when(False, "Space maps have no editable terrain or lighting")
    return Applicability.when(kind == "land" and getattr(doc, "editable", False)
                              and getattr(doc, "light", None) is not None, "Open an editable land map")


def _target(controller):
    """The document Undo and Redo act on: the last edited one (Session.target)."""
    kind = controller.session.target
    return kind, (_doc(controller) if kind == "map" else controller.session.document(kind))


def _undo(controller):
    _kind, doc = _target(controller)
    return Applicability.when(doc is not None and doc.can_undo, "Nothing to undo")


def _redo(controller):
    _kind, doc = _target(controller)
    return Applicability.when(doc is not None and doc.can_redo, "Nothing to redo")


SEQUENCE_EDITS = {"cinematic": "cinematic edit", "replay": "replay edit"}


from .schema import Choice
from .terrain import SESSION_TOOLS, SHAPE_TOOLS

SHAPE_TOOL_TIPS = {"Ramp": "Ramp: click the start and the end, then Enter (Esc cancels)",
                   "Plateau": "Plateau: click corners or Shift+drag a lasso, then Enter (Esc cancels)"}
SHAPE_UNAVAILABLE = "Ramp and Plateau need an editable land map (space maps have no heights)"


def _tool_available(controller, tool, place):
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


def _tool_choices(controller):
    place = controller.hub.objects.can_place()
    return tuple(Choice(tool, tool, _tool_available(controller, tool, place), controller.tool_tooltip(tool) or "")
                 for tool in SESSION_TOOLS)


def _lighting(controller):
    doc = controller.map_document
    return Applicability.when(doc is not None and doc.editable, "Open an editable map",
                              "Height edits make baked lighting stale.")


class SessionController(ToolController):
    id = "session"
    title = "Session"
    attribute = "session_controller"

    def set(self, name, value, *, force=False):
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
        Setting("renderer", str, "OpenGL", "3D renderer", "Settings", 3, state_source=StateSource.SESSION,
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
    )

    COMMANDS = (
        Command("file.new_land", "New &Land...", "new_land", shortcut=("Ctrl+L",), transaction_boundary="file",
                legacy_alias="New Land"),
        Command("file.new_space", "New &Space...", "new_space", transaction_boundary="file",
                legacy_alias="New Space"),
        Command("file.open", "&Open…", "open", shortcut=("std:Open",), transaction_boundary="file"),
        Command("file.save", "&Save", "save", shortcut=("Ctrl+S",), availability=_can_save,
                transaction_boundary="file"),
        Command("file.save_as", "Save &As…", "save_as", shortcut=("Ctrl+Shift+S",), availability=_can_save,
                transaction_boundary="file"),
        Command("file.revert", "&Revert", "revert", shortcut=("Ctrl+R",), availability=_revert,
                transaction_boundary="file"),
        Command("file.export_preview", "Export lobby preview…", "export_preview", availability=_export,
                transaction_boundary="file", legacy_alias="Generate Map Preview"),
        Command("file.test_in_game", "Test in game…", "test_in_game", shortcut=("Ctrl+G",),
                availability=_test_game, transaction_boundary="file"),
        Command("app.quit", "&Quit", "quit", target_document="none", shortcut=("std:Quit",),
                transaction_boundary="none"),
        Command("edit.undo", "Undo", "undo", shortcut=("Ctrl+Z",), availability=_undo),
        Command("edit.redo", "Redo", "redo", shortcut=("Ctrl+Y", "Ctrl+Shift+Z"), availability=_redo),
        Command("map.shift", "Shift Map...", "shift_map", availability=_land_transform, legacy_alias="Shift Map"),
        Command("map.rotate", "Rotate Map...", "rotate_map", availability=_land_transform,
                legacy_alias="Rotate Map"),
        Command("map.resize", "Resize Map...", "resize_map", availability=_land_transform,
                legacy_alias="Resize Map"),
        Command("map.properties", "Map Properties…", "map_properties", shortcut=("Ctrl+M",),
                availability=_has_map, transaction_boundary="none", legacy_alias="Map Properties"),
        Command("map.compute_shadows", "Compute Terrain Shadows", "compute_shadows", shortcut=("Ctrl+E",),
                availability=_shadows, legacy_alias="Compute Terrain Shadows"),
        Command("settings.game_folder", "Game folder…", "choose_game_folder", target_document="none",
                transaction_boundary="none"),
        Command("settings.mod_folder", "Choose mod folder…", "choose_mod_folder", target_document="none",
                transaction_boundary="none"),
        Command("settings.clear_mod_folder", "Clear mod folder", "clear_mod_folder", target_document="none",
                transaction_boundary="none"),
        Command("settings.template_index", "Template index…", "choose_template_index", target_document="none",
                transaction_boundary="none"),
        Command("settings.thumbnails", "Thumbnails?", "open_thumbnail_settings", target_document="none",
                transaction_boundary="none", modern=True),
        Command("thumbnails.rebuild", "Rebuild Thumbnails", "rebuild_thumbnails", target_document="none",
                transaction_boundary="none", modern=True),
        Command("thumbnails.retry_failed", "Retry failed thumbnails", "retry_failed_thumbnails", target_document="none",
                transaction_boundary="none", modern=True),
        Command("hints.reset", "Reset hints", "reset_hints", target_document="none",
                transaction_boundary="none", modern=True),
        Command("help.about", "&About", "about", target_document="none", transaction_boundary="none"),
        Command("interface.toggle", "Switch interface", "toggle_interface", target_document="none",
                shortcut=("Ctrl+Shift+L",), transaction_boundary="none", modern=True,
                legacy_alias="Toggle interface"),
        Command("interface.legacy", "Legacy", "use_legacy", target_document="none",
                availability=lambda c: Applicability.when(c.interface() != "legacy", "Already in Legacy"),
                transaction_boundary="none", modern=True),
        Command("interface.modern", "Modern", "use_modern", target_document="none",
                availability=lambda c: Applicability.when(c.interface() != "modern", "Already in Modern"),
                transaction_boundary="none", modern=True),
        Command("theme.dark", "Dark", "use_dark_theme", target_document="none",
                availability=lambda c: Applicability.when(c.get("theme") != "dark", "Already dark"),
                transaction_boundary="none", modern=True,
                tooltip="Dark Modern colours (the default); Legacy is unchanged"),
        Command("theme.light", "Light", "use_light_theme", target_document="none",
                availability=lambda c: Applicability.when(c.get("theme") != "light", "Already light"),
                transaction_boundary="none", modern=True,
                tooltip="Light Modern colours; Legacy is unchanged"),
        Command("renderer.retry_3d", "Retry 3D", "retry_3d", target_document="none",
                availability=lambda c: Applicability.when(bool(getattr(c.host, "renderer_failure", ""))
                                                          and not getattr(getattr(c.host, "renderer_recovery", None), "retry_pending", False)
                                                          and not getattr(getattr(c.host, "renderer_recovery", None), "recovery_pending", False),
                                                          "The 3D view is available"),
                transaction_boundary="none", modern=True),

        Command("palette.open", "Command palette", "open_palette", target_document="none", shortcut=("Ctrl+K",),
                transaction_boundary="none"),
        *(Command(f"tool.{name}", label, handler, target_document="none", shortcut=(key,), transaction_boundary="none")
          for name, label, handler, key in (("texture", "Texture", "choose_texture", "Ctrl+F1"),
              ("height", "Height", "choose_height", "Ctrl+F2"), ("environment", "Scene", "choose_environment", "Ctrl+F3"),
              ("objects", "Objects", "choose_objects", "Ctrl+F4"))),
        # Events has no rail entry: it is the Cinematics tool's replay page (Decision 10).
        Command("tool.events", "Replay Events", "show_events", target_document="none", legacy_alias="Events",
                transaction_boundary="none"),
        *(Command(f"rail.{key}", label, handler, target_document="none", shortcut=(key,), scope="viewport",
                  transaction_boundary="none", legacy_alias="AI Data" if key == "8" else None)
          for key, label, handler in (("1", "Height", "choose_height"), ("2", "Texture", "choose_texture"),
              ("3", "Passability", "choose_passability"), ("4", "Water", "choose_water"), ("5", "Objects", "choose_objects"),
              ("6", "Decals", "choose_decals"), ("7", "Tracks", "choose_tracks"), ("8", "AI Zones", "choose_zones"),
              ("9", "Cinematics", "choose_cinematics"), ("0", "Environment", "choose_environment"))),
    )

    def open_thumbnail_settings(self):
        return self._host_call("open_thumbnail_settings")

    def rebuild_thumbnails(self):
        return self._host_call("rebuild_thumbnails")

    def retry_failed_thumbnails(self):
        manager = getattr(self.host, "thumbnail_manager", None)
        if manager is None:
            return False
        manager.retry(list(manager.cache.failures()))
        return True

    def open_palette(self):
        return self._host_call("open_palette")

    def reset_hints(self):
        return self._host_call("reset_hints")

    def choose_height(self):
        return self.set("tool", self.hub.height.get("operation"))

    def choose_texture(self):
        return self.set("tool", "Paint texture")

    def choose_passability(self):
        return self.set("tool", "Paint passability")

    def choose_water(self):
        return self.set("tool", "Water")

    def choose_objects(self):
        return self.hub.objects.set("mode", self.hub.objects.get("mode"), force=True)

    def choose_decals(self):
        return self.set("tool", "Decals")

    def choose_tracks(self):
        return self.set("tool", "Tracks")

    def choose_zones(self):
        return self.set("tool", "AI Zones")

    def choose_cinematics(self):
        return self.set("tool", "Cinematics")

    def show_events(self):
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

    def export_preview(self):
        return self.host.export_lobby_preview()

    def test_in_game(self):
        return self.host.test_in_game()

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

    # Edits that run here.
    def undo(self):
        self.hub.end_stroke()
        _kind, doc = _target(self)
        return bool(doc is not None and doc.can_undo and doc.undo())

    def redo(self):
        self.hub.end_stroke()
        _kind, doc = _target(self)
        return bool(doc is not None and doc.can_redo and doc.redo())

    def _history_text(self, verb, label):
        return f"{verb} {label}" if label else verb

    def _label(self, side):
        kind, doc = _target(self)
        if doc is None:
            return None
        if kind == "map":
            return getattr(doc.history, f"{side}_label")
        return SEQUENCE_EDITS[kind] if getattr(doc, f"can_{side}") else None

    def undo_text(self):
        return self._history_text("Undo", self._label("undo"))

    def redo_text(self):
        return self._history_text("Redo", self._label("redo"))

    def shift_map(self, **parameters):
        return self.shift(**parameters) if parameters else self.host.shift_map()

    def rotate_map(self, **parameters):
        return self.rotate(**parameters) if parameters else self.host.rotate_map()

    def resize_map(self, **parameters):
        return self.resize(**parameters) if parameters else self.host.resize_map()

    def map_properties(self):
        """J1: the Map group of the settings, in whichever shell is up."""
        return self._host_call("show_map_properties")

    def compute_shadows(self):
        """J7 (Decision 9): bake the lighting into the preview as one undo
        entry, and let the next save bake through the kernel."""
        doc = _doc(self)
        self.hub.end_stroke()
        if self.guarded("", doc.compute_shadows) is None:
            return False
        self.set("recompute_lighting", True)
        self.report("info", "Lighting recomputed; it is written at the next save")
        return True

    def _transform(self, operation, message):
        try:
            result = operation()
        except Exception as exc:
            self.report("error", kernel.error_message(exc))
            return False
        self.report("info", message(result))
        return result

    def shift(self, dx, dy, move_tracks=False, move_decals=False):
        doc = _doc(self)
        return self._transform(lambda: doc.shift_map(dx, dy, move_tracks=move_tracks, move_decals=move_decals),
                               lambda changed: "Map shifted" if changed else "Map unchanged")

    def resize(self, width_patches, height_patches):
        doc = _doc(self)
        return self._transform(lambda: doc.resize_map(width_patches, height_patches),
                               lambda changed: "Map resized" if changed else "Map unchanged")

    def rotate(self, angle):
        doc = _doc(self)

        def message(deleted):
            noun = "object" if len(deleted) == 1 else "objects"
            return f"Map rotated; {len(deleted)} {noun} deleted"
        return self._transform(lambda: doc.rotate_map(angle), message)

    def tool_tooltip(self, tool):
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
        return None

    def configure(self, document):
        super().configure(document)
        editable = document is not None and document.editable
        if not editable:
            self.set("recompute_lighting", False)
        # Configure judges Place by editability (the selected type is checked later), as before.
        if not _tool_available(self, self.get("tool"), editable):
            self.set("tool", "Select", force=True)

    def interface(self):
        shell = getattr(self.host, "shell", None)
        return getattr(shell, "name", "legacy")

    def _host_call(self, name, *args):
        call = getattr(self.host, name, None)
        if call is None:
            self.report("error", "Interface switching is not available here")
            return False
        return call(*args)

    def toggle_interface(self):
        return self._host_call("request_interface", "modern" if self.interface() == "legacy" else "legacy")

    def use_legacy(self):
        return self._host_call("request_interface", "legacy")

    def use_modern(self):
        return self._host_call("request_interface", "modern")

    def use_dark_theme(self):
        return self.set("theme", "dark")

    def use_light_theme(self):
        return self.set("theme", "light")

    def retry_3d(self):
        return self._host_call("retry_3d")
