"""Height, Texture, Passability and Water tools, and the brush stroke engine
(the design notes recorded test results). One brush serves every terrain tool, as before;
the per-tool brush memory of §3.1 is Phase 2."""

from pathlib import Path

import numpy as np

from .. import brushes, kernel
from ..brushes import Brush
from ..raster import grid_to_world
from .base import ToolController
from .schema import Applicability, Command, CommitPolicy, Parameter, Setting

TOOL_NAMES = ("Select", "Place", "Raise", "Lower", "Smooth", "Flatten", "Set height", "Noise",
              "Paint texture", "Paint passability", "Decals", "Tracks", "AI Zones")
BRUSH_SETTINGS = ("shape", "radius", "strength", "falloff", "target", "seed")
HEIGHT_TOOLS = ("Raise", "Lower", "Smooth", "Flatten", "Set height", "Noise")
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


class HeightController(TerrainController):
    id = "height"
    title = "Height"
    attribute = "height"
    rail = "Height"
    legacy_tools = HEIGHT_TOOLS

    SETTINGS = (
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
        Setting("height_min", float, 0.0, "Min", "Height Map", 6, range=_height_bounds, decimals=3,
                applicability=_height_map, commit_policy=CommitPolicy.EDITING_FINISHED),
        Setting("height_max", float, 0.0, "Max", "Height Map", 7, range=_height_bounds, decimals=3,
                applicability=_height_map, commit_policy=CommitPolicy.EDITING_FINISHED),
    )
    COMMANDS = (
        Command("height.load_png", "Load...", "load_png", parameters=(Parameter("path", str, "PNG file"),),
                availability=_height_map, legacy_alias="Load height map"),
        Command("height.recompute", "Recompute", "recompute", availability=_height_map,
                legacy_alias="Recompute height map"),
        Command("height.export_png", "Export PNG...", "export_png", parameters=(Parameter("path", str, "PNG file"),),
                availability=_height_map, transaction_boundary="file", legacy_alias="Export height map"),
        Command("brush.smaller", "Smaller brush", "smaller", target_document="none", shortcut=("[",),
                transaction_boundary="none"),
        Command("brush.larger", "Larger brush", "larger", target_document="none", shortcut=("]",),
                transaction_boundary="none"),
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
        self.scale_radius(1 / 1.25)

    def larger(self):
        self.scale_radius(1.25)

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
        Setting("slot", int, None, "Texture slot", "Brush", 6, editor_id="layer_swatches", choices=_slot_choices,
                applicability=_for_tool("Paint texture")),
    )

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
        if self._values["slot"] not in values:
            self._values["slot"] = values[0] if values else None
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
        Setting("code", int, None, "Passability code", "Brush", 7,
                choices=lambda c: tuple((code, f"{name} (0x{code:X})") for code, name in c.codes.items()),
                applicability=_for_tool("Paint passability")),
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


class WaterController(TerrainController):
    id = "water"
    title = "Water"
    attribute = "water"
    rail = "Water"
    COMMANDS = (
        Command("water.convert", "Convert Water", "convert", availability=_passability_edit),
    )

    def convert(self):
        return _map_command(self, "convert_water", "Convert Water")


class StrokeEngine:
    """A brush drag: the settings are read once at press, then stamped every
    radius/4 world units (formerly MainWindow._begin_stroke/_stroke_step/_move_stroke)."""

    def __init__(self, hub):
        self.hub = hub
        self.settings = None
        self.position = None
        self.distance = 0.0

    @property
    def active(self):
        return self.settings is not None

    def begin(self, gx, gy):
        hub = self.hub
        doc = hub.session.map_document
        if doc is None or not doc.editable:
            return
        tool = hub.tool()
        self.settings = (tool, hub.height.brush(), hub.height.get("target"), hub.height.get("seed"),
                         hub.texture.get("slot"), hub.passability.get("code"))
        doc.begin_stroke(tool)
        hub.notify_actions()
        self.position = np.array(grid_to_world(gx, gy), dtype=float)
        self.distance = 0
        self.step(self.position)
        hub.notify_actions()

    def step(self, centre):
        hub = self.hub
        doc = hub.session.map_document
        tool, brush, target, seed, slot, code = self.settings
        plane = "layers" if tool == "Paint texture" else "passability" if tool == "Paint passability" else "heights"
        rows, columns, _ = brushes.weights(brush, centre, doc.width, doc.height)
        kwargs = {"Set height": {"target": target}, "Noise": {"seed": seed},
                  "Paint texture": {"slot": slot}, "Paint passability": {"code": code}}.get(tool, {})
        hub.pending_window = ((rows, columns), plane)
        try:
            getattr(brushes, OPERATIONS[tool])(doc, brush, centre, **kwargs)
        except Exception as exc:
            hub.end_stroke()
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

    def end(self):
        self.settings = None
