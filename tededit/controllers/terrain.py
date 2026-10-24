"""Height, Texture, Passability and Water tools, and the brush stroke engine
(the design notes recorded test results). Independent brushes serve each terrain family;
the per-tool brush memory of §3.1 survives tool changes."""

from pathlib import Path
from dataclasses import replace

import numpy as np

from .. import brushes, fields, kernel, symmetry
from ..brushes import Brush
from ..raster import grid_to_world
from .base import ToolController
from .schema import Applicability, Command, CommitPolicy, Parameter, Setting, StateSource, ValueState, Visibility

# Ramp and Plateau (W1): gesture tools beside the height brushes, with no brush.
SHAPE_TOOLS = ("Ramp", "Plateau")
TOOL_NAMES = ("Select", "Place", "Raise", "Lower", "Smooth", "Flatten", "Set height", "Noise", *SHAPE_TOOLS,
              "Paint texture", "Paint passability", "Decals", "Tracks", "AI Zones", "Measure")
LEGACY_BUTTON_TOOLS = TOOL_NAMES
SESSION_TOOLS = (*LEGACY_BUTTON_TOOLS, "Water", "Environment", "Cinematics")
BRUSH_SETTINGS = ("shape", "radius", "strength", "falloff", "target", "seed")
HEIGHT_TOOLS = ("Raise", "Lower", "Smooth", "Flatten", "Set height", "Noise")
FAMILIES = {"height": HEIGHT_TOOLS, "texture": ("Paint texture",),
            "passability": ("Paint passability",)}


def family_of(tool):
    return next((name for name, tools in FAMILIES.items() if tool in tools), None)

# Brush operations by tool; looked up on the brushes module at call time.
OPERATIONS = {"Raise": "raise_height", "Lower": "lower_height", "Smooth": "smooth", "Flatten": "flatten",
              "Set height": "set_height", "Noise": "noise", "Paint texture": "paint_texture_slot",
              "Paint passability": "paint_passability"}


def read_height_png(path):
    """The red channel of an opaque 8-bit PNG (refusals as kernel.WriteRefusal)."""
    from PySide6.QtGui import QImage, qAlpha, qRed
    # Qt can down-convert some 16-bit PNGs, so check the source IHDR as well
    # as the decoded format before extracting 8-bit qRed.
    with Path(path).open("rb") as source:
        header = source.read(25)
    image = QImage(str(path))
    if image.isNull():
        raise kernel.WriteRefusal("invalid-image", "Could not decode the height map PNG")
    if ((header[:8] == b"\x89PNG\r\n\x1a\n" and len(header) == 25 and header[24] == 16)
            or image.format() in (QImage.Format.Format_Grayscale16, QImage.Format.Format_RGBX64,
                                  QImage.Format.Format_RGBA64, QImage.Format.Format_RGBA64_Premultiplied)):
        raise kernel.WriteRefusal("invalid-image", "Height maps require 8-bit channels; 16-bit images are unsupported")
    red = np.empty((image.height(), image.width()), dtype=np.uint8)
    for y in range(image.height()):
        for x in range(image.width()):
            pixel = image.pixel(x, y)
            if qAlpha(pixel) != 255:
                raise kernel.WriteRefusal("invalid-image", "Height maps must be opaque; the PNG contains non-opaque alpha")
            red[y, x] = qRed(pixel)
    return red


def write_height_png(path, red):
    from PySide6.QtGui import QImage
    rgb = np.repeat(red[:, :, None], 3, axis=2)
    image = QImage(rgb.data, red.shape[1], red.shape[0], rgb.strides[0], QImage.Format.Format_RGB888).copy()
    if not image.save(str(path), "PNG"):
        raise kernel.WriteRefusal("image-write-failed", "Could not write the height map PNG")


def _feature_tool(tool):
    from ..features import TOOLS
    return tool in TOOLS


def _terrain(controller):
    """Brush controls follow the old Tools dock: editable map and a non-feature tool."""
    return controller.terrain_editable() and not _feature_tool(controller.hub.tool())


def _brush_control(controller):
    return Applicability.when(_terrain(controller), "Open an editable land map and pick a terrain tool")


def _for_tool(tool):
    return lambda c: Applicability.when(_terrain(c) and c.hub.tool() == tool, f"Used by {tool}")


def _height_bounds(controller):
    doc = controller.map_document
    if doc is not None and doc.editable and doc.kind == "land":
        return (-32768 * doc.height_scale, 32767 * doc.height_scale)
    return (0.0, 99.99)


def _height_map(controller):
    return Applicability.when(controller.height_map_available(), "Open an editable land map")


class TerrainController(ToolController):
    """Shared by the terrain tools: refresh when the active tool changes."""

    def attached(self):
        self.hub.session_controller.changed.connect(self._session_changed)

    def _session_changed(self, name):
        if name == "tool":
            self.request_refresh()

    def terrain_editable(self):
        doc = self.map_document
        return doc is not None and doc.editable

    def brush(self):
        return Brush(self.get("shape"), self.get("radius"),
                     self.get("strength") if "strength" in self._settings else 1,
                     self.get("falloff") if "falloff" in self._settings else "constant")

    def scale_radius(self, factor):
        low, high = self.setting("radius").bounds(self)
        return self.set("radius", min(high, max(low, round(self.get("radius") * factor, 2))))


class HeightController(TerrainController):
    id = "height"
    title = "Height"
    attribute = "height"
    rail = "Height"
    legacy_tools = HEIGHT_TOOLS

    SETTINGS = (
        Setting("operation", str, "Raise", "Operation", "Brush", -1,
                choices=tuple((t, t) for t in (*HEIGHT_TOOLS, *SHAPE_TOOLS)),
                editor_id="segmented", applicability=_brush_control, surface="bar"),
        Setting("shape", str, "circle", "Shape", "Brush", 0, choices=(("circle", "circle"), ("square", "square")),
                applicability=_brush_control),
        Setting("radius", float, 100.0, "Radius", "Brush", 1, range=(1.0, 100000.0), decimals=2,
                applicability=_brush_control, key_hint="[ ]"),
        Setting("strength", float, 1.0, "Strength", "Brush", 2, range=(0.0, 1000000.0), decimals=3,
                applicability=_brush_control),
        Setting("falloff", str, "smooth", "Falloff", "Brush", 3,
                choices=tuple((name, name) for name in ("smooth", "linear", "constant", "spherical")),
                applicability=_brush_control),
        Setting("target", float, 0.0, "Target height", "Brush", 4, range=(-100000.0, 100000.0), decimals=3,
                applicability=_for_tool("Set height")),
        Setting("seed", int, 0, "Noise seed", "Brush", 5, range=(-2147483647, 2147483647),
                applicability=_for_tool("Noise")),
        Setting("build_up", bool, False, "Build up while held", "Brush", 6, applicability=_brush_control),
        Setting("height_min", float, 0.0, "Min", "Height Map", 6, range=_height_bounds, decimals=3,
                applicability=_height_map, commit_policy=CommitPolicy.EDITING_FINISHED),
        Setting("height_max", float, 0.0, "Max", "Height Map", 7, range=_height_bounds, decimals=3,
                applicability=_height_map, commit_policy=CommitPolicy.EDITING_FINISHED),
    )
    SETTINGS = tuple(replace(s, surface="bar") if s.name in BRUSH_SETTINGS else s for s in SETTINGS)
    COMMANDS = (
        Command("height.load_png", "Load...", "load_png", parameters=(Parameter("path", str, "PNG file"),),
                availability=_height_map, legacy_alias="Load height map"),
        Command("height.recompute", "Recompute", "recompute", availability=_height_map,
                legacy_alias="Recompute height map"),
        Command("height.export_png", "Export PNG...", "export_png", parameters=(Parameter("path", str, "PNG file"),),
                availability=_height_map, transaction_boundary="file", legacy_alias="Export height map"),
        Command("brush.smaller", "Smaller brush", "smaller", target_document="none", shortcut=("[",),
                transaction_boundary="none", scope="viewport"),
        Command("brush.larger", "Larger brush", "larger", target_document="none", shortcut=("]",),
                transaction_boundary="none", scope="viewport"),
    )

    def configure(self, document):
        changed_document = not self._has_configuration or document is not self.map_document
        super().configure(document)
        if changed_document:
            self.refresh_range()

    def brush(self):
        return Brush(self.get("shape"), self.get("radius"), self.get("strength"), self.get("falloff"))

    def scale_radius(self, factor):
        low, high = self.setting("radius").bounds(self)
        self.set("radius", min(high, max(low, round(self.get("radius") * factor, 2))))

    def smaller(self):
        controller = self.hub.by_id(family_of(self.hub.tool()) or "height")
        return controller.scale_radius(1 / 1.25) if controller else False

    def larger(self):
        controller = self.hub.by_id(family_of(self.hub.tool()) or "height")
        return controller.scale_radius(1.25) if controller else False

    def _session_changed(self, name):
        if name == "tool" and self.hub.tool() in (*HEIGHT_TOOLS, *SHAPE_TOOLS):
            super().set("operation", self.hub.tool())
        super()._session_changed(name)

    def set(self, name, value, *, force=False):
        if name == "operation" and value in (*HEIGHT_TOOLS, *SHAPE_TOOLS) and self.hub.tool() != value:
            return self.hub.session_controller.set("tool", value, force=force)
        return super().set(name, value, force=force)

    def height_map_available(self):
        doc = self.map_document
        return bool(doc is not None and doc.editable and doc.kind == "land" and doc.history.stroke is None)

    def refresh_range(self):
        """Re-read Min/Max on actual document replacement or edit, never shell sync."""
        doc = self.map_document
        values = (0.0, 0.0)
        if doc is not None and doc.editable and doc.kind == "land":
            try:
                low, high = doc.height_range()
            except Exception as exc:
                self.report("error", kernel.error_message(exc))
                return
            values = (round(float(low), 3), round(float(high), 3))
        self._values["height_min"], self._values["height_max"] = values
        # Always announce: the range depends on the document even when the values repeat.
        self.changed.emit("height_min")
        self.changed.emit("height_max")

    def load_png(self, path):
        doc = self.map_document
        try:
            red = read_height_png(path)
            h, w = red.shape
            if min(h, w) < 2:
                raise kernel.WriteRefusal("invalid-image", "Height maps require at least 2 rows and columns")
            if (w, h) != (doc.width, doc.height) and not self.prompts.confirm(
                    "Resize map", f"The image is {w} × {h}; the map is {doc.width} × {doc.height}. Resize the map to the image?"):
                return False
            changed, resized = doc.load_height_map(red, self.get("height_min"), self.get("height_max"))
        except Exception as exc:
            self.report("error", kernel.error_message(exc))
            return False
        if resized:
            self.report("info", f"Height map loaded; map resized to {doc.width} x {doc.height} vertices "
                                "to fit the image; passability reset to Steep")
        else:
            self.report("info", "Height map loaded" if changed else "Height map unchanged")
        return changed

    def recompute(self):
        try:
            changed = self.map_document.recompute_height_map(self.get("height_min"), self.get("height_max"))
        except Exception as exc:
            self.report("error", kernel.error_message(exc))
            return False
        self.report("info", "Height map recomputed" if changed else "Height map unchanged")
        return changed

    def export_png(self, path):
        doc = self.map_document
        try:
            current, opened = doc._replay_operations()
            if not np.array_equal(doc.heights, opened.heights):
                current = kernel.stage_document(current, {"heights": doc.heights})
            write_height_png(path, np.asarray(kernel.export_heights(current), dtype=np.uint8))
        except Exception as exc:
            self.report("error", kernel.error_message(exc))
            return False
        self.report("info", f"Height map exported: {path}")
        return True


def _slot_choices(controller):
    doc = controller.map_document
    if doc is None:
        return ()
    maximum = kernel.layer_index_max()
    return tuple((slot, f"{slot}: {name}") for slot, name in enumerate(doc.layer_names)
                 if name and slot <= maximum)


class TextureController(TerrainController):
    id = "texture"
    title = "Texture"
    attribute = "texture"
    rail = "Texture"
    legacy_tools = ("Paint texture",)
    SETTINGS = (
        Setting("mode", str, "Draw", "Mode", "Brush", -1, choices=tuple((v, v) for v in ("Draw", "Sample", "Fill")),
                editor_id="segmented", applicability=_for_tool("Paint texture"), surface="bar"),
        *(replace(s, surface="bar") for s in HeightController.SETTINGS if s.name in ("shape", "radius", "strength", "falloff")),
        Setting("slot", int, None, "Texture slot", "Brush", 6, editor_id="layer_swatches", choices=_slot_choices,
                applicability=_for_tool("Paint texture"), surface="bar"),
        Setting("layer_material", object, None, "Material settings", "Material Settings", 7,
                state_source=StateSource.RECORDS, editor_id="layer_material", applicability=_for_tool("Paint texture")),
    )

    def attached(self):
        self.changed.connect(self._material_slot_changed)

    def _material_slot_changed(self, name):
        if name == "slot":
            environment = self.hub.environment
            targets = dict(environment.get("targets") or {})
            targets["Layer materials"] = self.material_target()
            environment.set("targets", targets)

    def locked(self, slot):
        if self.map_document is None or slot is None:
            return False
        return bool(fields.read_value(self.map_document, "terrain.layer_lock", {"slot": slot}))

    def refuse_locked(self, slot):
        if self.locked(slot):
            self.report("warning", f"Layer {slot} is locked")
            return True
        return False

    def sample(self, gx, gy):
        doc = self.map_document
        if doc is None or doc.layers is None or not (0 <= gx < doc.width and 0 <= gy < doc.height):
            self.report("warning", "Choose a terrain cell")
            return None
        slot = int(doc.layers[int(gy), int(gx)])
        self.set("slot", slot); self.set("mode", "Draw")
        return slot

    def fill(self, gx, gy):
        if self.refuse_locked(self.get("slot")):
            return 0
        self.hub.end_stroke()
        doc = self.map_document
        mode = self.hub.session_controller.mirror_mode()
        mirrored = ()
        if mode != "Off" and doc is not None and doc.width and doc.height:
            # Live mirror (W4): the click's vertex images seed the fill too.
            mirrored = tuple((round(mx / 20), round(my / 20)) for mx, my, _k in symmetry.images(
                mode, int(gx) * 20.0, int(gy) * 20.0, doc.width, doc.height))
        try:
            return brushes.flood_fill_layer(doc, (gx, gy), self.get("slot"), mirrored=mirrored)
        except Exception as exc:
            self.report("error", kernel.error_message(exc))
            return 0

    def material_fields(self):
        return tuple(f for f in fields.list_fields(self.map_document) if f.group == "Layer materials") if self.map_document else ()

    def material_target(self):
        return {"slot": self.get("slot")} if self.get("slot") is not None else None

    def commit_material(self, name, value):
        return self.hub.environment.commit_field(name, self.material_target(), value)

    def record_value(self, name):
        return {f.name: fields.read_field(self.map_document, f.name, self.material_target()) for f in self.material_fields()}

    def configure(self, document):
        self.configured = document
        self._has_configuration = True
        values = [choice.value for choice in self.choices("slot")]
        self._values["slot"] = values[0] if values else None
        self.changed.emit("slot")
        self.request_refresh()

    def refresh(self):
        # Keep the chosen slot when it still exists (material-set load, undo).
        values = [choice.value for choice in self.choices("slot")]
        fallback = values[0] if values else None
        if self._values["slot"] not in values and self._values["slot"] != fallback:
            self._values["slot"] = fallback
            self.changed.emit("slot")
        super().refresh()


def _passability_edit(controller):
    doc = controller.session.map_document
    return Applicability.when(doc is not None and doc.editable and doc.kind == "land"
                              and doc.history.stroke is None, "Open an editable land map")


def _map_command(controller, kind, label, *, confirm=False):
    doc = controller.session.map_document
    if confirm and not controller.prompts.confirm(
            label, "Replace every passability code, including painted codes? This can be undone."):
        return None
    before = doc.passability.copy()
    hub = controller.hub
    try:
        hub.pending_window = (None, "passability")
        getattr(doc, kind)()
        count = int(np.count_nonzero(before != doc.passability))
        controller.report("info", f"{label}: {count} cells changed")
        return count
    except Exception as exc:
        controller.report("error", kernel.error_message(exc))
        return None
    finally:
        hub.pending_window = None


class PassabilityController(TerrainController):
    id = "passability"
    title = "Passability"
    attribute = "passability"
    rail = "Passability"
    legacy_tools = ("Paint passability",)
    SETTINGS = (
        *(replace(s, surface="bar") for s in HeightController.SETTINGS if s.name in ("shape", "radius")),
        Setting("code", int, None, "Passability code", "Brush", 7,
                choices=lambda c: tuple((code, f"{name} (0x{code:X})") for code, name in c.codes.items()),
                applicability=_for_tool("Paint passability"), surface="bar"),
    )
    COMMANDS = (
        Command("passability.reset", "Reset Passability", "reset", availability=_passability_edit),
    )

    def __init__(self, hub):
        super().__init__(hub)
        self.codes = {}

    def set_codes(self, codes):
        self.codes = dict(codes)
        self._values["code"] = next(iter(self.codes), None)
        self.changed.emit("code")

    def reset(self):
        return _map_command(self, "reset_passability", "Reset Passability", confirm=True)


WATER_FIELDS = {
    **{name: f"terrain.water_{name}" for name in (
        "table_height", "render_mode", "opacity", "fallback_opacity", "edge_fade_depth", "edge_fade_opacity",
        "reflection_distortion", "refraction_distortion", "color_1", "color_2", "bump_high", "bump_low", "texture_2")},
    **{f"{bank}_scroll_{name}": f"terrain.{bank}_scroll_{name}"
       for bank in ("bump", "water") for name in ("size", "tilt", "velocity", "direction")},
}
WATER_NAMES = tuple(WATER_FIELDS)
UNUSED = "Unused"
# Decision 11 (inventory section 11): per Render Mode, the editor relabels the
# two scrolling banks (headings), the two colours and the three textures.
# Values are never rewritten; an Unused field is inert until the mode changes.
WATER_LABELS = {
    "None": {"bump": UNUSED, "water": UNUSED, "color_1": UNUSED, "color_2": UNUSED,
             "bump_high": UNUSED, "bump_low": UNUSED, "texture_2": UNUSED},
    "Water": {"bump": "Bump scrolling", "water": "Water Texture scrolling", "color_1": "Color", "color_2": UNUSED,
              "bump_high": "High LOD", "bump_low": "Low LOD", "texture_2": UNUSED},
    "Lava": {"bump": "Lava scrolling", "water": "Crust scrolling", "color_1": "Crust Specular", "color_2": UNUSED,
             "bump_high": "Lava Texture", "bump_low": "Crust Texture", "texture_2": "Crust Bump"},
    "Ice": {"bump": "Ice Texture", "water": "Bump Texture", "color_1": "Ice Diffuse", "color_2": UNUSED,
            "bump_high": "Ice Texture", "bump_low": "Ice Bump", "texture_2": UNUSED},
}


def _water_bounds(controller, name):
    registry = kernel.import_kernel_module("ted_fields").REGISTRY
    return registry[WATER_FIELDS[name]].constraints.get("range")


def _water_setting(name, order):
    colour = name.startswith("color_")
    text = name in ("render_mode", "bump_high", "bump_low", "texture_2")
    return Setting(name, tuple if colour else str if text else float, None,
        name.replace("_", " ").capitalize(), "Water Settings" if order < 8 else "Texture/Color" if order < 13 else "Behavior", order,
        state_source=StateSource.RECORDS, commit_policy=CommitPolicy.EDITING_FINISHED,
        editor_id="colour" if colour else "resource" if name in ("bump_high", "bump_low", "texture_2") else "",
        choices=tuple((v, v) for v in ("None", "Water", "Lava", "Ice")) if name == "render_mode" else None,
        range=lambda c, n=name: _water_bounds(c, n), value_state=lambda c, n=name: c.record_state(n),
        applicability=lambda c, n=name: c.record_applicability(n),
        surface="bar" if order < 3 else "details")


class WaterController(TerrainController):
    id = "water"
    title = "Water"
    attribute = "water"
    rail = "Water"
    session_tools = ("Water",)
    SETTINGS = tuple(_water_setting(name, order) for order, name in enumerate(WATER_NAMES))
    COMMANDS = (
        Command("water.convert", "Convert Water", "convert", availability=_passability_edit),
    )

    def convert(self):
        return _map_command(self, "convert_water", "Convert Water")

    def configure(self, document):
        old = self.map_document if self._has_configuration else None
        if old is not document and old is not None and self._document_changed in old.callbacks:
            old.callbacks.remove(self._document_changed)
        self.configured = document
        self._has_configuration = True
        self._capture_records()
        self.request_refresh()
        if document is not None and self._document_changed not in document.callbacks:
            document.callbacks.append(self._document_changed)

    def _document_changed(self, *_):
        if getattr(getattr(self.map_document, "change", None), "resync", False):
            self._record_signature = None    # recovery: decode again
        # Record bytes a settings read can see change only with the settings
        # revision (or a feature edit): other edits keep the decode.
        if not self._capture_records():
            return
        for name in WATER_NAMES:
            self.changed.emit(name)
        self.request_refresh()

    def _capture_records(self):
        """Decode once when record bytes change, before notifying UI consumers."""
        doc = self.map_document
        # Object edits replace the record bytes but never a settings read
        # (MapDocument.settings_revision): keep the decode across them. Every
        # settings writer and transform, Undo/Redo of one and Save replace the
        # revision; feature edits are included for good measure.
        revision = getattr(doc, "settings_revision", None)
        signature = (doc, getattr(doc, "_object_preview_bytes", None)) if revision is None else (
            doc, *revision[:2], getattr(doc, "decals", None), getattr(doc, "tracks", None),
            getattr(doc, "zones", None))
        previous = getattr(self, "_record_signature", None)
        if (previous is not None and len(previous) == len(signature)
                and all(a is b for a, b in zip(previous, signature))):
            return False
        self._record_signature = signature
        self._record_reads, self._record_states = {}, {}
        specs = {spec.name: spec for spec in fields.list_fields(doc)} if doc is not None else {}
        for name in WATER_NAMES:
            try:
                read = fields.read_field(doc, self.field_for(name)) if doc is not None else None
                self._record_reads[name] = read
                spec = specs.get(self.field_for(name))
                reason = getattr(read, "state", "Open a map with readable Water settings")
                if getattr(read, "ambiguous_kind", None):
                    reason += f": {read.ambiguous_kind}"
                if doc is not None and doc.kind == "space":
                    state = Applicability(Visibility.HIDDEN, "Water settings apply to land maps")
                else:
                    state = Applicability.when(doc is not None and doc.settings_editable and spec is not None
                        and spec.access == "read-write" and read.state in ("value", "unset"), reason)
                self._record_states[name] = state
            except Exception as exc:
                self._record_reads[name] = None
                self._record_states[name] = Applicability.when(False, kernel.error_message(exc))
        return True

    def field_for(self, name):
        return WATER_FIELDS[name]

    def preview_field(self, name):
        return WATER_FIELDS.get(name)

    RELABEL_ON = ("render_mode",)

    def render_mode(self):
        """The mode the labels follow, or None when the record is unset or unreadable."""
        mode = self.get("render_mode") if self.map_document is not None else None
        return mode if mode in WATER_LABELS else None

    def heading_for(self, bank):
        """The heading of a scrolling bank ("bump" or "water") in the current mode."""
        mode = self.render_mode()
        if mode is None:
            return {"bump": "Bump scrolling", "water": "Water Texture scrolling"}[bank]
        return WATER_LABELS[mode][bank]

    def label_for(self, name):
        mode = self.render_mode()
        if mode is not None and name in WATER_LABELS[mode]:
            return WATER_LABELS[mode][name]
        for bank in ("bump", "water"):
            if name.startswith(f"{bank}_scroll_") and mode is not None:
                return f"{self.heading_for(bank)}: {name.rsplit('_', 1)[1]}"
        return super().label_for(name)

    def is_unused(self, name):
        mode = self.render_mode()
        if mode is None:
            return False
        if name in WATER_LABELS[mode]:
            return WATER_LABELS[mode][name] == UNUSED
        return any(name.startswith(f"{bank}_scroll_") and WATER_LABELS[mode][bank] == UNUSED
                   for bank in ("bump", "water"))

    def record_read(self, name):
        return getattr(self, "_record_reads", {}).get(name)

    def record_value(self, name):
        if self.map_document is None:
            return None
        try:
            read = self.record_read(name)
            return read.value if read.state in ("value", "unset") else None
        except Exception:
            return None

    def record_state(self, name):
        try:
            return ValueState.UNSET if self.record_read(name).state == "unset" else ValueState.CONCRETE
        except Exception:
            return ValueState.CONCRETE

    def record_applicability(self, name):
        state = getattr(self, "_record_states", {}).get(name,
            Applicability.when(False, "Open a map with readable Water settings"))
        if state.enabled and self.is_unused(name):
            reason = f"Unused in {self.render_mode()} mode"
            return Applicability.when(False, reason, reason)
        return state

    def commit_record(self, name, value):
        state = self.record_applicability(name)
        if not state.enabled:
            self.report("warning", state.reason)
            return False
        try:
            changed = self.map_document.set_field(self.field_for(name), None, value)
        except Exception as exc:
            self.report("error", kernel.error_message(exc))
            return False
        if not changed:
            self.changed.emit(name)
            self.request_refresh()
        return True


class StrokeEngine:
    """A brush drag: the settings are read once at press, then stamped every
    radius/4 world units (formerly MainWindow._begin_stroke/_stroke_step/_move_stroke)."""

    def __init__(self, hub):
        self.hub = hub
        self.settings = None
        self.position = None
        self.distance = 0.0
        self.document = None
        self.bounds = None
        # Each object's height above the terrain at the press, for the
        # objects a stamp's window reaches (filled stamp by stamp).
        self.offsets = {}
        self.original_positions = {}
        self._world = None              # the press's world heights
        self._cells = None              # objects by (row, column) cell, for the offsets
        self.preflighted_objects = set()
        self.mode = "primary"
        self.base_tool = None
        self.elapsed = 0.0
        self.mirror = "Off"        # live mirror (W4), read once at the press

    @property
    def active(self):
        return self.settings is not None

    def begin(self, gx, gy, *, mode="primary"):
        hub = self.hub
        doc = hub.session.map_document
        if self.active or (doc is not None and doc.history.stroke is not None):
            hub.end_stroke()
        if doc is None or not doc.editable:
            hub.height.report("warning", "Open an editable land map")
            return False
        tool = hub.tool()
        if tool not in OPERATIONS or mode not in ("primary", "invert", "smooth"):
            return False
        if tool == "Paint texture" and hub.texture.refuse_locked(hub.texture.get("slot")):
            return False
        self.mode, self.base_tool = mode, tool
        effective = "Smooth" if mode == "smooth" and tool in HEIGHT_TOOLS else tool
        if mode == "invert" and tool in ("Raise", "Lower"):
            effective = "Lower" if tool == "Raise" else "Raise"
        self.document = doc
        self.mirror = hub.session_controller.mirror_mode()
        self.bounds, self.offsets, self.original_positions = None, {}, {}
        self.preflighted_objects.clear()
        if tool in HEIGHT_TOOLS:
            self._prepare_offsets(doc)
            try:
                rows, cols, _ = brushes.mirrored_window(hub.height.brush(), grid_to_world(gx, gy),
                                                        doc.width, doc.height, self.mirror)
                bounds = (rows.start, rows.stop, cols.start, cols.stop)
                self._note_offsets(bounds)
                self.preflighted_objects.update(doc.preflight_reseat(
                    self.offsets, bounds, checked=self.preflighted_objects))
            except Exception as exc:
                self._clear()
                hub.height.report("error", kernel.error_message(exc))
                return False
        self.settings = (effective, hub.brush_for(tool), hub.height.get("target"), hub.height.get("seed"),
                         hub.texture.get("slot"), hub.passability.get("code"))
        doc.begin_stroke(effective)
        self.position = np.array(grid_to_world(gx, gy), dtype=float)
        self.distance = 0
        self.elapsed = 0.0
        self.step(self.position)
        hub.notify_actions()
        return self.active

    def step(self, centre):
        hub = self.hub
        doc = self.document
        tool, brush, target, seed, slot, code = self.settings
        plane = "layers" if tool == "Paint texture" else "passability" if tool == "Paint passability" else "heights"
        kwargs = {"Set height": {"target": target}, "Noise": {"seed": seed},
                  "Paint texture": {"slot": slot}, "Paint passability": {"code": code}}.get(tool, {})
        if self.mirror == "Off":
            rows, columns, _ = brushes.weights(brush, centre, doc.width, doc.height)
        else:
            # Live mirror (W4): one operation over the union of the stamp's
            # images, their weights combined by maximum (P7-K2); Flatten's
            # target is the press's, and Noise samples its source vertices.
            rows, columns, weight, canonical = brushes.mirrored_stamp(brush, centre, doc.width, doc.height,
                                                                      self.mirror)
            kwargs = {**kwargs, "window": (rows, columns, weight)}
            if tool == "Noise":
                kwargs["canonical"] = canonical
        hub.pending_window = ((rows, columns), plane)
        try:
            before = doc.heights[rows, columns].copy() if plane == "heights" else None
            if plane == "heights":
                bounds = (rows.start, rows.stop, columns.start, columns.stop)
                self._note_offsets(bounds)
                self.preflighted_objects.update(doc.preflight_reseat(
                    self.offsets, bounds, checked=self.preflighted_objects))
            getattr(brushes, OPERATIONS[tool])(doc, brush, centre, **kwargs)
            if before is not None:
                ys, xs = np.nonzero(before != doc.heights[rows, columns])
                if len(ys):
                    bounds = (rows.start + int(ys.min()), rows.start + int(ys.max()) + 1,
                              columns.start + int(xs.min()), columns.start + int(xs.max()) + 1)
                    old = self.bounds
                    self.bounds = bounds if old is None else (min(old[0], bounds[0]), max(old[1], bounds[1]),
                                                             min(old[2], bounds[2]), max(old[3], bounds[3]))
        except Exception as exc:
            # A preflight failure on a later stamp must cancel the transaction
            # explicitly. Finishing it could successfully reseat earlier stamps
            # and silently commit a partial stroke after this stamp was refused.
            hub.pending_window = None
            self.bounds = None
            doc.history.cancel_stroke()
            hub.end_stroke()
            hub.height.report("error", kernel.error_message(exc))
            hub.prompts.error("Brush refused", kernel.error_message(exc))
        finally:
            hub.pending_window = None

    def move(self, gx, gy):
        if self.settings is None:
            return
        end = np.array(grid_to_world(gx, gy), dtype=float)
        start = self.position.copy()
        delta = end - start
        length = float(np.linalg.norm(delta))
        spacing = self.settings[1].radius / 4
        travel = spacing - self.distance
        while length > 0 and travel <= length:
            self.step(start + delta * (travel / length))
            if self.settings is None:
                return
            travel += spacing
        self.distance = (self.distance + length) % spacing
        self.position = end

    def set_modifier(self, invert):
        if self.active and self.mode != "smooth" and self.base_tool in ("Raise", "Lower"):
            tool = ("Lower" if self.base_tool == "Raise" else "Raise") if invert else self.base_tool
            self.settings = (tool, *self.settings[1:])

    def hold(self, dt_ms):
        if not self.active or self.base_tool not in HEIGHT_TOOLS or not (
                self.mode == "smooth" or self.hub.height.get("build_up")):
            self.elapsed = 0.0
            return 0
        self.elapsed += max(0.0, float(dt_ms))
        count = 0
        while self.active and self.elapsed >= 100:
            self.elapsed -= 100
            self.step(self.position)
            count += 1
        return count

    def _prepare_offsets(self, doc):
        """Index the objects by cell for _note_offsets. A stamp changes only
        vertices inside its window, and every object whose bilinear support
        touches the window lies in the window's reseat bounds, so an object
        first reached by a later stamp still stands on its press heights."""
        self._world = doc.heights.astype(np.float32) * doc.height_scale
        objects = doc.objects
        if len({o.objectid for o in objects}) != len(objects):
            # Duplicated ids: one offset per id, the last record's, as before.
            self._cells = None
            self._note_all(objects)
            return
        cells = {}
        width, height = doc.width, doc.height
        for obj in objects:
            column = min(max(obj.position[0] / 20, 0), width - 1)
            row = min(max(obj.position[1] / 20, 0), height - 1)
            cells.setdefault((int(row), int(column)), []).append((row, column, obj))
        self._cells = cells

    def _note_all(self, objects):
        from ..terrain import sample_height
        world = self._world
        self.offsets = {o.objectid: o.position[2] - sample_height(world, *o.position[:2]) for o in objects}

    def _note_offsets(self, bounds):
        """The press offsets of the objects ``bounds`` (a stamp's window, as
        MapDocument._reseat_candidates reads it) reaches."""
        cells = self._cells
        if cells is None:
            return
        from ..terrain import sample_height
        r0, r1, c0, c1 = bounds
        offsets, world = self.offsets, self._world
        for row in range(max(0, int(r0) - 1), int(r1) + 1):
            for column in range(max(0, int(c0) - 1), int(c1) + 1):
                for gy, gx, obj in cells.get((row, column), ()):
                    if (obj.objectid not in offsets and c0 - 1 <= gx <= c1 and r0 - 1 <= gy <= r1):
                        offsets[obj.objectid] = obj.position[2] - sample_height(world, *obj.position[:2])

    def _prepare_finish(self):
        if self.document is not None and self.bounds is not None:
            self.document.reseat_objects(self.offsets, self.bounds)
        self._clear()

    def _clear(self):
        self.settings = self.document = self.position = self.bounds = None
        self.offsets, self.original_positions = {}, {}
        self._world = self._cells = None
        self.preflighted_objects.clear()
        self.elapsed = 0.0
        self.distance = 0.0
        self.base_tool = None
        self.mirror = "Off"

    def end(self):
        return self.hub.end_stroke()
