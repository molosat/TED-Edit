"""View state shown by both shells (the design notes recorded test results): layer
visibility, opacity and elevation colours in settings, and camera bookmarks
in the map sidecar."""

from __future__ import annotations

from PySide6.QtCore import Signal
from .. import balance, drop_zones, footprints, openness, symmetry_check
from ..camera_bookmarks import BOOKMARK_SLOTS, Bookmark, bookmark_in, is_valid_bookmark, with_bookmark, without_bookmark
from ..sidecar import UNREADABLE_TEXT, section_unreadable
from .base import ToolController
from ..d3d.quality import (DETAIL_CHOICES, DETAIL_POST_EFFECTS_MIN, SHADER_LEVEL_MAX, WATER_LEVEL_MAX,
                           GraphicsQuality, SHADER_CHOICES, WATER_CHOICES, detail_preset)
from ..model import MapModel
from ..overlay_style import MODERN_STYLE
from dataclasses import replace
from functools import partial
from typing import TYPE_CHECKING
from .schema import Applicability, Command, NumericPresentation, Setting, StateSource

if TYPE_CHECKING:
    from ..document import MapDocument
    from ..ui.viewport_input import ViewportSurface
    from . import Controllers

LAYER_LABELS = {
    "height": "Height", "light": "Baked light", "texture": "Texture layer",
    "passability": "Passability", "objects": "Objects",
    "decals": "Decals", "tracks": "Tracks", "zones": "AI Zones",
    # The editor's View Water: the D3D view's water, lava or ice (pass42).
    "water": "Water",
    # The editor's View Shadows (on) and Soft Shadows (off): the D3D view's
    # stencil shadow volumes and darken pass (pass46).
    "shadows": "Shadows", "soft_shadows": "Soft shadows",
    # The editor's View Heat (on) and Bloom (off): the D3D view's heat
    # distortion and bloom passes after the transparent phase (pass47).
    "heat": "Heat", "bloom": "Bloom",
    # The editor's View > Heat Distortions > Heat Debug (off): the heat
    # objects drawn plainly in the transparent phase (pass51).
    "heat_debug": "Heat debug",
    # The editor's View Wireframe (off): the D3D view's terrain wireframe
    # overlay (pass48).
    "wireframe": "Wireframe",
    # The editor's View Fog (on): the environment's distance fog (pass49).
    "fog": "Fog",
    # The editor's View > Show Object Ranges (off): yellow range rings (pass51).
    "ranges": "Object ranges",
    # Particle systems (pass53): the editor has no switch and always draws them.
    "particles": "Particles",
    # Phase 8 X1: the protect regions' outlines (2D and 3D).
    "protect": "Protect regions",
    # Phase 8 X2: slope in degrees, the Reset contour and the would-change marks (2D and 3D).
    "slope": "Slope heat map",
    # Phase 8 X3: each object's full obstacle rectangle in its owner's colour (2D and 3D).
    "footprints": "Footprints",
    # Phase 8 X6: the distance to the nearest obstacle for a locomotor class (2D and 3D).
    "openness": "Openness (chokes)",
    # Phase 8 X6: what differs from its image under the live mirror mode (2D and 3D).
    "symmetry": "Symmetry differences",
    # Phase 8 X8: the map's reference image (View > Reference image), 2D and 3D.
    "reference": "Reference image",
    # Phase 8 M9 (X9, E10): each spawn or entry point's line to the playable centre (space, 2D and 3D).
    "arrival": "Arrival guide lines",
    # In-game session 2 (E4, E12): reinforcement drop rings on land, no-arrival circles on space (2D and 3D).
    "drop_zones": "Reinforcement zones",
}
# Layers drawn all-or-nothing, without an opacity slider.
TOGGLE_ONLY_LAYERS = ("water", "shadows", "soft_shadows", "heat", "bloom", "heat_debug", "wireframe", "fog",
                      "ranges", "particles", "protect", "slope", "footprints", "openness", "symmetry",
                      "reference", "arrival", "drop_zones")
# Layers that only the Direct3D 9 view draws, with their tooltips.
D3D_LAYER_NOTES = {"water": "Water, lava and ice in the Direct3D 9 view",
                   "shadows": "Object shadows in the Direct3D 9 view (land maps)",
                   "soft_shadows": "Blurred shadow edges in the Direct3D 9 view (the editor's Soft Shadows)",
                   "heat": "Heat distortion in the Direct3D 9 view (the editor's Heat)",
                   "bloom": "Bloom glow in the Direct3D 9 view, from the map's environment (the editor's Bloom)",
                   "heat_debug": ("Heat-distortion objects drawn as plain transparent objects in the Direct3D 9 view "
                                  "(the editor's Heat Debug)"),
                   "wireframe": "Terrain wireframe overlay in the Direct3D 9 view (the editor's Wireframe)",
                   "fog": "The environment's distance fog in the Direct3D 9 view (the editor's View Fog)",
                   "ranges": ("Shield and weapon range rings of placed objects, in the 2D map and the "
                              "Direct3D 9 view (the editor's Show Object Ranges)"),
                   "particles": ("Particle systems (smoke, sparks, weather, space dust) in the Direct3D 9 view; "
                                 "the editor always draws them")}
# Tooltips of layers every view draws (after D3D_LAYER_NOTES).
LAYER_TOOLTIPS = {"footprints": footprints.NOTE, "openness": openness.NOTE, "symmetry": symmetry_check.NOTE,
                  "reference": ("The map's reference image under the objects in 2D and draped on the 3D "
                                "terrain (View > Reference image); hiding it changes nothing in the map"),
                  "arrival": ("Lines from each spawn and entry point to the playable centre; fields they cross are "
                              "red (impassable: in FoC ships went round rocks and a fake field, E10) or amber "
                              "(asteroid field: passable; in FoC it damaged an ASTEROID_FIELD_DAMAGE ship only "
                              "while it moved, E10); grey where some objects' asteroid flags are unknown"),
                  "drop_zones": drop_zones.NOTE}
# Why a layer this map kind cannot show is unavailable (else "Unavailable").
LAYER_UNAVAILABLE = {
    "arrival": "Space maps only",
    "outside_dim": "Requires land terrain",
}

DEFAULT_VISIBLE = ("height", "texture", "objects", "water", "shadows", "heat", "fog", "particles", "protect",
                   "reference")
DEFAULT_OPACITY = {"height": 100, "light": 25, "texture": 35, "passability": 35, "objects": 100}
SETTINGS_GROUP = "view/"
OUTSIDE_DIM_LABEL = "Dim outside playable bounds"
OUTSIDE_DIM_SETTING = "outside_dim_visible"
TRACKS_VISIBLE_SETTING = "tracks_visible"
OUTSIDE_DIM_ORDER = 108
FULL_OPACITY_PERCENT = 100
LAYER_OPACITY_RANGE_PERCENT = (0, FULL_OPACITY_PERCENT)
LAYER_OPACITY_PRESENTATION = NumericPresentation(display_decimals=0, suffix="%", step=1,
                                                slider_range=LAYER_OPACITY_RANGE_PERCENT)


def _layer_settings() -> tuple[Setting, ...]:
    settings: list[Setting] = []
    for order, (key, label) in enumerate(LAYER_LABELS.items()):
        settings.append(Setting(f"{key}_visible", bool, key in DEFAULT_VISIBLE, label, "Layers", 2 * order,
                                state_source=StateSource.VIEW,
                                applicability=lambda c, k=key: c.layer_applicability(k, slider=False)))
        settings.append(Setting(f"{key}_opacity", int, DEFAULT_OPACITY.get(key, 100), f"{label} opacity",
                                "Layers", 2 * order + 1, state_source=StateSource.VIEW,
                                range=LAYER_OPACITY_RANGE_PERCENT, presentation=LAYER_OPACITY_PRESENTATION,
                                applicability=lambda c, k=key: c.layer_applicability(k, slider=True)))
        if key == "ranges":
            # Phase 8 X8: rings of the selected objects only.
            settings.append(Setting("ranges_selection", bool, False, "Selection only", "Layers", 2 * order + 1,
                                    state_source=StateSource.VIEW,
                                    applicability=lambda c: c.layer_applicability("ranges", slider=False),
                                    tooltip="Draw the range rings of the selected objects only"))
    settings.append(Setting("elevation", bool, False, "Elevation colours", "Layers", 2 * len(LAYER_LABELS),
                            state_source=StateSource.VIEW, applicability=lambda c: c.elevation_applicability()))
    settings.append(Setting("key_hints", bool, True, "Key hints", "View", 2 * len(LAYER_LABELS) + 1,
                            state_source=StateSource.VIEW))
    settings.append(Setting("openness_class", str, balance.DEFAULT_CLASS, "Openness class", "Layers",
                            2 * len(LAYER_LABELS) + 2, state_source=StateSource.VIEW,
                            choices=tuple((c, balance.CLASS_NAMES[c]) for c in balance.CLASSES),
                            applicability=lambda c: c.layer_applicability("openness", slider=False),
                            tooltip="The locomotor class whose obstacles the Openness layer measures from"))
    settings.append(Setting("faction_filter", object, frozenset(), "View By Faction", "Layers",
                            100, state_source=StateSource.VIEW, editor_id="faction_filter"))
    # Phase 8 X8: land grids in 2D and 3D, and the 3D views' compass.
    settings.append(Setting("grid", str, "Off", "Grid", "Layers", 101, state_source=StateSource.VIEW,
                            choices=tuple((mode, mode) for mode in GRID_MODES),
                            applicability=lambda c: c.grid_applicability(),
                            tooltip="Grid lines on land maps: every cell (20 units), every patch (16 cells) "
                                    "or every Custom grid units (View > Grid > Custom grid...)"))
    settings.append(Setting("grid_units", float, 100.0, "Custom grid units", "View", 102,
                            state_source=StateSource.VIEW, range=(1.0, 100000.0), decimals=1))
    settings.append(Setting("compass", bool, True, "Compass", "Layers", 103, state_source=StateSource.VIEW,
                            tooltip="The +x (red) and +y (green) arrows in the 3D view's bottom-left corner"))
    settings.extend((
        Setting("shader_lod", int, SHADER_LEVEL_MAX, "Shader LOD", "Graphics", 105, choices=SHADER_CHOICES, state_source=StateSource.VIEW),
        Setting("water_lod", int, WATER_LEVEL_MAX, "Water LOD", "Graphics", 106, choices=WATER_CHOICES, state_source=StateSource.VIEW),
        Setting("detail", int, SHADER_LEVEL_MAX, "Detail Settings", "Graphics", 107, choices=DETAIL_CHOICES, state_source=StateSource.VIEW),
    ))
    settings.append(Setting("original_limits", bool, False, "Original numeric limits", "Compatibility", 104,
                            state_source=StateSource.VIEW,
                            tooltip="Constrain edits to the original editor's bounds; loaded values stay untouched"))
    settings.append(Setting(
        OUTSIDE_DIM_SETTING, bool, False, OUTSIDE_DIM_LABEL, "Layers", OUTSIDE_DIM_ORDER,
        state_source=StateSource.VIEW, applicability=lambda controller: controller.layer_applicability(
            "outside_dim", slider=False
        ),
    ))
    return tuple(settings)


GRID_MODES = ("Off", "Cell", "Patch", "Custom")


def layer_data(model: MapModel) -> dict[str, object | None]:
    """The data each layer draws; None marks a layer this model cannot show."""
    space = model.kind == "space"
    return {"height": model.heights, "light": model.light, "texture": model.layers,
            "passability": model.passability, "objects": model.objects, "decals": model.decals,
            "tracks": model.tracks, "zones": model.zones,
            "water": None if space else model.heights, "shadows": None if space else model.objects,
            "soft_shadows": None if space else model.objects, "heat": model.kind, "bloom": model.kind,
            "heat_debug": model.kind, "wireframe": None if space else model.heights,
            "fog": None if space else model.heights, "ranges": model.objects, "particles": model.kind,
            "protect": None if space else model.heights, "slope": None if space else model.heights,
            "footprints": None if space else model.objects,
            "openness": None if space or model.heights is None else model.passability,
            "symmetry": None if space else model.heights, "reference": None if space else model.heights,
            "arrival": model.objects if space else None, "drop_zones": model.objects,
            "outside_dim": None if space else model.heights}


def _bookmark_availability(controller: ViewController, slot: int | None) -> Applicability:
    document: MapDocument | None = controller.map_document
    if document is None:
        return Applicability.when(False, "Open a map")
    if document.sidecar.read_failed:
        return Applicability.when(False, "The map's sidecar could not be read")
    if document.sidecar.raw_top is not None:
        return Applicability.when(False, UNREADABLE_TEXT)
    if section_unreadable(document.sidecar, "bookmarks"):
        return Applicability.when(False, "The bookmarks section is unreadable or uses a newer format")
    if slot is not None and bookmark_in(document.sidecar, slot) is None:
        return Applicability.when(False, f"Bookmark {slot} is empty")
    return Applicability.when(controller.host is not None, "Open an editor window")


class ViewController(ToolController):
    visibility_changed = Signal()
    id = "view"
    title = "View"
    attribute = "view"
    SETTINGS = _layer_settings()
    COMMANDS = (
        Command("view.fit", "&Fit", "fit", target_document="none", shortcut=("F",)),
        Command("view.map_camera", "Map camera", "map_camera", target_document="none"),
        *(Command(f"view.toggle_{layer}", f"View {layer.capitalize()}", f"toggle_{layer}", target_document="none",
            shortcut=(key,), legacy_alias="View Passability" if layer == "passability" else None)
          for layer, key in (("objects", "Ctrl+H"), ("passability", "Ctrl+P"), ("wireframe", "Ctrl+W"), ("water", "Ctrl+I"), ("fog", "Ctrl+F"))),
        Command("view.grid_custom", "Custom grid...", "grid_custom", target_document="none",
                tooltip="Choose the custom grid's step in world units"),
        *(Command(f"view.bookmark_{operation}_{slot}", f"{label} bookmark {slot}", f"bookmark_{operation}",
                  availability=partial(_bookmark_availability, slot=None if operation == "save" else slot),
                  shortcut=(f"{modifier}+{slot}",) if modifier else (), scope="window", handler_args=(slot,))
          for slot in BOOKMARK_SLOTS
          for operation, label, modifier in (("save", "Save", "Ctrl"), ("go", "Go to", "Alt"), ("clear", "Clear", ""))),
    )

    def __init__(self, hub: Controllers) -> None:
        super().__init__(hub)
        # An unset track preference follows the viewport style until the user chooses.
        self._values.pop(TRACKS_VISIBLE_SETTING)
        self.model = None
        self.notice = ""
        self.graphics_quality = GraphicsQuality()
        self.current_shader_lod = SHADER_LEVEL_MAX
        self.current_water_lod = WATER_LEVEL_MAX

    def attached(self) -> None:
        settings = getattr(self.host, "settings", None)
        if settings is not None:
            for setting in self.SETTINGS:
                if setting.name in ("shader_lod", "water_lod", "detail"):
                    continue
                stored = settings.value(SETTINGS_GROUP + setting.name)
                if stored is None:
                    continue
                if setting.type is object:
                    continue
                if setting.type is str:
                    if stored in tuple(value for value, _label in setting.choices or ()):
                        self._values[setting.name] = stored
                    continue
                try:
                    value = ((stored in (True, "true", "1", 1)) if setting.type is bool
                             else float(stored) if setting.type is float else int(stored))
                except (TypeError, ValueError):
                    continue
                if not setting.check(self, value):
                    self._values[setting.name] = value
        self.session.document_replaced.connect(self._on_session_document_replaced)
        self.changed.connect(self._persist)
        self.hub.session_controller.changed.connect(self._session_changed)

    def _on_session_document_replaced(self, kind: str, document: object) -> None:
        if document is not None and kind in ("map", "cinematic"):
            document.original_limits = bool(self.get("original_limits"))
            if kind == "cinematic":
                document.numeric_frame_limit = self.hub.cinematics.get("total_frames")

    def _session_changed(self, name: str) -> None:
        if name == "mirror":       # the Symmetry differences layer needs a live mirror mode
            self.request_refresh()

    def get(self, name: str) -> object:
        if name == TRACKS_VISIBLE_SETTING and name not in self._values:
            surface: ViewportSurface | None = getattr(self.host, "view", None)
            return surface is not None and surface.overlay_style == "modern"
        return super().get(name)

    def set(self, name: str, value, *, force: bool = False) -> bool:
        if name == "faction_filter":
            value = frozenset(value)
        if name == "detail":
            self.graphics_quality = detail_preset(int(value))
            value = self.graphics_quality.detail
            for key, selected in (("shader_lod", self.graphics_quality.requested_shader),
                                  ("water_lod", self.graphics_quality.requested_water),
                                  ("shadows_visible", value == SHADER_LEVEL_MAX), ("soft_shadows_visible", value == SHADER_LEVEL_MAX),
                                  ("heat_visible", value >= DETAIL_POST_EFFECTS_MIN), ("bloom_visible", value >= DETAIL_POST_EFFECTS_MIN)):
                super().set(key, selected, force=True)
        elif name == "shader_lod":
            self.graphics_quality = self.graphics_quality.select_shader(int(value))
        elif name == "water_lod":
            self.graphics_quality = replace(self.graphics_quality, requested_water=int(value))
        if name == "original_limits":
            for kind in ("map", "cinematic"):
                document = self.session.document(kind)
                if document is not None:
                    document.original_limits = bool(value)
        old = self.get(name)
        accepted = super().set(name, value, force=force)
        if accepted and old != self.get(name) and name in ("objects_visible", "faction_filter"):
            self.visibility_changed.emit()
        return accepted

    def owner_choices(self) -> list[tuple[int | None, str]]:
        doc = self.session.map_document
        owners = sorted({o.owner for o in doc.objects if o.owner is not None}) if doc else []
        catalogue = getattr(self.hub.objects.provider, "xml", None)
        factions = catalogue.factions if catalogue else []
        return [(None, "All")] + [(o, factions[o] if o < len(factions) else f"Owner {o}") for o in owners]

    def toggle_objects(self) -> bool:
        return self.set("objects_visible", not self.get("objects_visible"))

    def bookmark_save(self, slot: int) -> bool:
        document: MapDocument = self.map_document
        if document.history.stroke is not None:
            self.hub.end_stroke()  # A bookmark edit gets its own undo entry.
        mark: Bookmark = self.host.current_bookmark(slot)
        if not is_valid_bookmark(mark):
            self.report("warning", "Bookmark not saved: camera pose is out of range or non-finite")
            return False
        return document.set_sidecar(with_bookmark(document.sidecar, mark), label=f"Save bookmark {slot}")

    def bookmark_go(self, slot: int) -> None:
        document: MapDocument = self.map_document
        mark: Bookmark | None = bookmark_in(document.sidecar, slot)
        assert mark is not None, f"Bookmark {slot} must be filled before recall"
        self.host.show_bookmark(mark)

    def bookmark_clear(self, slot: int) -> bool:
        document: MapDocument = self.map_document
        if document.history.stroke is not None:
            self.hub.end_stroke()
        return document.set_sidecar(without_bookmark(document.sidecar, slot), label=f"Clear bookmark {slot}")

    def _persist(self, name: str) -> None:
        settings = getattr(self.host, "settings", None)
        if settings is not None and name not in ("faction_filter", "shader_lod", "water_lod", "detail"):
            settings.setValue(SETTINGS_GROUP + name, self._values[name])

    def configure_model(self, model: MapModel) -> None:
        self.model = model
        self.notice = ("Space map; object editing available, terrain tools unavailable." if model.kind == "space"
                       else "No readable heightfield; showing objects on a neutral canvas." if model.heights is None
                       else "")
        self.request_refresh()

    def layer_available(self, key: str) -> bool:
        model = self.model
        return (model is not None and layer_data(model)[key] is not None
                and not model.errors.get(key, ""))

    def layer_applicability(self, key: str, *, slider: bool) -> Applicability:
        model = self.model
        if model is None:
            return Applicability.when(False, "Open a map")
        if key == "outside_dim" and slider:
            return Applicability.when(False, "Outside-bounds dimming uses a fixed opacity")
        error = model.errors.get(key, "")
        enabled = self.layer_available(key)
        unknown = self.hub.overlays.tint_unknown(key) if key in ("openness", "symmetry") and enabled else ""
        if unknown:
            return Applicability.when(False, unknown, unknown)      # unreadable inputs: unknown, not drawn
        if key == "symmetry" and enabled and not error and self.hub.session_controller.mirror_mode() == "Off":
            tooltip = symmetry_check.MIRROR_REASON if slider else f"{symmetry_check.MIRROR_REASON}. {LAYER_TOOLTIPS[key]}"
            return Applicability.when(False, symmetry_check.MIRROR_REASON, tooltip)
        unavailable = LAYER_UNAVAILABLE.get(key, "Unavailable")
        if slider:
            tooltip = error or f"Opacity: {self.get(f'{key}_opacity')}%"
        else:
            tooltip = error or (unavailable if not enabled
                                else D3D_LAYER_NOTES.get(key, "") or LAYER_TOOLTIPS.get(key, ""))
        return Applicability.when(enabled, error or unavailable, tooltip)

    def grid_applicability(self) -> Applicability:
        model = self.model
        if model is None:
            return Applicability.when(False, "Open a map")
        land = model.kind == "land" and model.heights is not None
        tooltip = self.setting("grid").tooltip
        step = getattr(self.host, "grid_step_3d", None)
        used = step() if callable(step) else None
        if land and used is not None:
            tooltip += f"; drawn every {used:g} units in 3D"
        return Applicability.when(land, "Grids are for land maps", tooltip if land else None)

    def grid_custom(self) -> bool:
        """View > Grid > Custom grid...: the units, then the Custom grid."""
        ask = getattr(self.host, "ask_grid_units", None)
        units = ask(self.get("grid_units")) if ask is not None else None
        if units is None:
            return False
        return self.set("grid_units", units) and self.set("grid", "Custom")

    def elevation_applicability(self) -> Applicability:
        if self.model is None:
            return Applicability.when(True)  # the old checkbox stayed enabled before a map opened
        return Applicability.when(self.layer_available("height"), "No heightfield",
                                  self.model.errors.get("height", ""))

    def state(self, key: str) -> tuple[bool, float]:
        is_visible: bool = self.layer_available(key) and self.get(f"{key}_visible")
        if key == "outside_dim":
            return is_visible, MODERN_STYLE.outside_dim_ratio
        return is_visible, self.get(f"{key}_opacity") / FULL_OPACITY_PERCENT

    def show_layer(self, key: str) -> None:
        self.set(f"{key}_visible", True)

    def fit(self) -> None:
        self.host.view.fit()

    def map_camera(self) -> None:
        self.host._reset_map_camera()

    def toggle_passability(self) -> bool:
        return self.set("passability_visible", not self.get("passability_visible"))

    def toggle_wireframe(self) -> bool:
        return self.set("wireframe_visible", not self.get("wireframe_visible"))

    def toggle_water(self) -> bool:
        return self.set("water_visible", not self.get("water_visible"))

    def toggle_fog(self) -> bool:
        return self.set("fog_visible", not self.get("fog_visible"))
