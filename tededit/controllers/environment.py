"""Map settings, environments and material sets (the design notes recorded test results).

The configured document is the one the settings panel shows (the session's map
only before the first configure call; configure(None) disables it). Edits report ("ok", "") or ("notice", message); the
Legacy Settings dock shows the message in its notice, as before.
"""

from __future__ import annotations

import math
from pathlib import Path
import struct
from types import ModuleType
from typing import TYPE_CHECKING, Any
from collections.abc import Callable

from .. import fields, kernel
from .base import ToolController
from .schema import Applicability, Command, Parameter, Setting, StateSource

if TYPE_CHECKING:
    from ..document import MapDocument

ENVIRONMENT_TOOLTIP = "Map current environment; updates fog and cloud mirrors"
FILL_LIGHT_NUMBERS = (1, 2)
ENVIRONMENT_FOG_CHUNK_ID = 0x02
FILL_LIGHT_SEPARATION_DEGREES = 120.0
HALF_TURN_DEGREES = 180.0
FULL_TURN_DEGREES = 360.0
ORIGINAL_RADIANS_TO_DEGREES_RATIO = 57.295776
FILL_ALIGNMENT_REASON = "Turn off Force Fill Light Alignment to edit fill light angles"
FILL_ANGLE_FIELDS = frozenset(("env.fill1_z", "env.fill1_tilt", "env.fill2_z", "env.fill2_tilt"))


def _float32(value: float) -> float:
    return struct.unpack("<f", struct.pack("<f", value))[0]


def _mirror_available(controller: EnvironmentController) -> Applicability:
    if controller.get("force_fill"):
        return Applicability.when(False, "Turn off Force Fill Light Alignment to mirror the sun")
    return _environment_fields(controller)


def _environment_fields(controller: EnvironmentController) -> Applicability:
    document: MapDocument | None = controller.map_document
    count: int
    error: str
    count, error = controller.environment_count()
    can_edit: bool = document is not None and document.settings_editable and count > 0
    return Applicability.when(can_edit, error or "Open a map whose environments can be edited")


def _can_use_single_space_environment(document: MapDocument, refusal: kernel.WriteRefusal) -> bool:
    is_unsupported_space: bool = (document.kind == "space"
        and getattr(refusal.__cause__, "error_class", None) == "unsupported-kind")
    if not is_unsupported_space:
        return False
    environment_module: ModuleType = kernel.import_kernel_module("ted_envsets")
    tree: Any = fields.view(document).ted
    if tree.find_all(environment_module._TPROPS):
        return False
    try:
        records: list[Any] = environment_module._records(
            environment_module._one(tree, environment_module._LIST, environment_module.ChunkBody))
        marker: Any = environment_module._one(tree, environment_module._MARKER, environment_module.RawBody)
        environment_module._one(tree, environment_module._ENV + (("c", ENVIRONMENT_FOG_CHUNK_ID),),
                                environment_module.RawBody)
        marker_offset: int = environment_module._marker_cell(marker)
        current_index: int = struct.unpack_from("<I", marker.body.payload, marker_offset)[0]
    except environment_module.EnvSetRefusal:
        # The caller re-raises the original gate refusal; malformed structures must stay unavailable.
        return False
    return len(records) == 1 and current_index == 0


def _environments(controller: EnvironmentController, *, two: bool = False) -> Applicability:
    doc = controller.map_document
    count, error = controller.environment_count()
    operation_error: str = getattr(controller, "_environment_operation_error", "")
    ok = doc is not None and doc.settings_editable and count > (1 if two else 0) and not operation_error
    return Applicability.when(ok, operation_error or error or "Open a map whose environments can be edited")


def _materials(controller: EnvironmentController) -> Applicability:
    doc = controller.map_document
    return Applicability.when(doc is not None and doc.editable and doc.kind == "land",
                              "Open an editable land map")


def _settings_editable(controller: EnvironmentController) -> Applicability:
    doc = controller.map_document
    return Applicability.when(doc is not None and doc.settings_editable, "Open a map whose settings can be edited")


def _path(name: str) -> tuple[Parameter, ...]:
    return (Parameter("path", str, name),)


class EnvironmentController(ToolController):
    id = "environment"
    title = "Environment"
    attribute = "environment"
    rail = "Environment"
    session_tools = ("Environment",)

    SETTINGS = (
        Setting("environment", int, None, "Current environment", "Environment", 0, surface="bar",
                state_source=StateSource.RECORDS, choices=lambda c: c.environment_choices(),
                applicability=lambda c: c.environment_applicability()),
        Setting("fields", object, None, "Map settings", "Settings", 1, state_source=StateSource.RECORDS,
                editor_id="map_fields", applicability=_settings_editable),
        Setting("targets", object, None, "Field targets", "Settings", 2, editor_id="field_targets"),
        Setting("force_fill", bool, True, "Force Fill Light Alignment", "Environment", 3,
                state_source=StateSource.SESSION, editor_id="nature_alignment", applicability=_environment_fields),
    )
    COMMANDS = (
        Command("environment.add", "Add", "add", availability=_environments),
        Command("environment.remove", "Remove", "remove", availability=lambda c: _environments(c, two=True)),
        Command("environment.mirror_sun", "Mirror Sun", "mirror_sun", availability=_mirror_available),
        Command("environment.save", "Save...", "save", parameters=_path("Environment set"),
                availability=_environments, legacy_alias="Environment Set Save"),
        Command("environment.load", "Load...", "load", parameters=_path("Environment set"),
                availability=_environments, legacy_alias="Environment Set Load"),
        Command("environment.merge", "Merge...", "merge", parameters=_path("Environment set"),
                availability=_environments, legacy_alias="Environment Set Merge"),
        Command("materials.save", "Material Set Save...", "save_material_set", parameters=_path("Material set"),
                availability=_materials, legacy_alias="Save Material Set"),
        Command("materials.load", "Material Set Load...", "load_material_set", parameters=_path("Material set"),
                availability=_materials, legacy_alias="Load Material Set"),
    )

    def configure(self, document: MapDocument | None) -> None:
        changed_document = not self._has_configuration or document is not self.map_document
        old = self.map_document if self._has_configuration else None
        if old is not document and old is not None and self._document_changed in old.callbacks:
            old.callbacks.remove(self._document_changed)
        self.configured = document
        self._has_configuration = True
        self._capture_environment()
        if document is not None and self._document_changed not in document.callbacks:
            document.callbacks.append(self._document_changed)
        self.request_refresh()
        if changed_document:
            super().load({"targets": {}})  # state loading; self.load(path) imports a file
            self.normalize_targets()

    def _capture_environment(self) -> bool:
        doc = self.map_document
        signature = (doc, getattr(doc, "_settings_signature", None), getattr(doc, "original_bytes", None))
        previous = getattr(self, "_environment_signature", None)
        if previous is not None and all(a is b for a, b in zip(previous, signature)):
            return False
        self._environment_signature = signature
        self._environment_count, self._environment_error = 0, ""
        self._environment_operation_error = ""
        self._environment_choices, self._current_environment = (), None
        if doc is None:
            return True
        try:
            try:
                self._environment_count = doc.environment_count()
                self._current_environment = doc.current_environment()
            except kernel.WriteRefusal as exc:
                if not _can_use_single_space_environment(doc, exc):
                    raise
                # New space maps have no land-only mirrors required by the kernel's set-operation gate.
                self._environment_operation_error = kernel.error_message(exc)
                self._environment_count, self._current_environment = 1, 0
            current = fields.view(doc)
            self._environment_choices = tuple((target, current.get("env.name", {"env": target}).value
                or f"Environment {target + 1}") for target in range(self._environment_count))
        except Exception as exc:
            self._environment_error = kernel.error_message(exc)
        return True

    def _document_changed(self, *_) -> None:
        self.reload()

    def normalize_targets(self) -> None:
        """Only document changes may remove a target; retain every valid choice."""
        targets = dict(self.get("targets") or {})
        available = {}
        if self.map_document is not None:
            try:
                for spec in fields.list_fields(self.map_document):
                    if spec.name.startswith("env.") or spec.group == "Layer materials":
                        available[spec.group] = spec.targets
            except Exception:
                return  # partial documents keep their stored state
        normalized = {group: targets.get(group) if targets.get(group) in choices
                      else (choices[0] if choices else None) for group, choices in available.items()}
        if normalized != targets:
            self.set("targets", normalized)

    def environment_count(self) -> tuple[int, str]:
        return getattr(self, "_environment_count", 0), getattr(self, "_environment_error", "")

    def environment_choices(self) -> tuple:
        count, error = self.environment_count()
        if error or not count:
            return ()
        return self._environment_choices

    def environment_applicability(self) -> Applicability:
        doc = self.map_document
        count, error = self.environment_count()
        return Applicability.when(doc is not None and doc.settings_editable and count > 0,
                                  error or "Open a map whose environments can be edited",
                                  error or ENVIRONMENT_TOOLTIP)

    def record_value(self, name: str):
        doc = self.map_document
        if doc is None:
            return None
        try:
            return self._current_environment if name == "environment" else fields.view(doc)
        except Exception:
            return None

    def commit_record(self, name: str, value: Any) -> bool:
        doc = self.map_document
        if name == "environment":
            if self._environment_operation_error and value == self._current_environment:
                return True
            return self._apply(lambda: doc.select_environment(value))
        field, target, new = value
        return self._apply(lambda: self.apply_field(doc, field, target, new))

    def set(self, name: str, value: object, *, force: bool = False) -> bool:
        if name != "force_fill" or not value or self.get("force_fill"):
            return super().set(name, value, force=force)
        document: MapDocument | None = self.map_document
        if document is not None and not self._apply(lambda: self._align_current_fills(document)):
            return False
        return super().set(name, value, force=force)

    def rename_current(self, name: str) -> bool:
        index: int | None = self.get("environment")
        if index is None:
            return False
        # The original substitutes the one-based constructor name when Current is emptied.
        return self.commit_field("env.name", {"env": index}, name or f"Environment {index + 1}")

    def apply_field(self, document: MapDocument, name: str, target: dict[str, int] | None, value: object) -> bool:
        """Use the same coupling for committed fields and pending shell-switch drafts."""
        if name not in ("env.sun_z", "env.sun_tilt") or not self.get("force_fill"):
            return document.set_field(name, target, value)
        with document.grouped(f"Set {name}"):
            changed: bool = document.set_field(name, target, value)
            return self._align_fills(document, target) or changed

    def _align_current_fills(self, document: MapDocument) -> bool:
        with document.grouped("Align fill lights"):
            return self._align_fills(document, {"env": self.get("environment")})

    def _align_fills(self, document: MapDocument, target: dict[str, int] | None) -> bool:
        sun_z_degrees: float = fields.read_value(document, "env.sun_z", target)
        sun_tilt_degrees: float = fields.read_value(document, "env.sun_tilt", target)
        # Match the original light handlers' binary32 degree intermediates before converting back to radians.
        conversion_ratio: float = _float32(ORIGINAL_RADIANS_TO_DEGREES_RATIO)
        radians_per_degree_ratio: float = _float32(math.radians(1.0))
        angle_degrees: float = _float32(_float32(math.radians(sun_z_degrees)) * conversion_ratio)
        tilt_degrees: float = _float32(-_float32(_float32(math.radians(sun_tilt_degrees)) * conversion_ratio))
        stored_tilt_degrees: float = math.degrees(_float32(tilt_degrees * radians_per_degree_ratio))
        changed = False
        for light_number in FILL_LIGHT_NUMBERS:
            angle_degrees = _float32(angle_degrees + FILL_LIGHT_SEPARATION_DEGREES)
            if angle_degrees >= FULL_TURN_DEGREES:
                angle_degrees = _float32(angle_degrees - FULL_TURN_DEGREES)
            stored_angle_degrees: float = math.degrees(_float32(angle_degrees * radians_per_degree_ratio))
            changed = document.set_field(f"env.fill{light_number}_z", target, stored_angle_degrees) or changed
            changed = document.set_field(f"env.fill{light_number}_tilt", target, stored_tilt_degrees) or changed
        return changed

    def set_resource_choices(self, choices: dict[tuple[str, str], tuple[str, ...]]) -> None:
        self._resource_choices: dict[tuple[str, str], tuple[str, ...]] = choices
        self.changed.emit("resource_choices")

    def resource_choices(self, name: str) -> tuple[str, ...]:
        kind: str = getattr(self.map_document, "kind", "land")
        return getattr(self, "_resource_choices", {}).get((kind, name), ())

    def commit_field(self, name: str, target: dict[str, float] | None,
                     value: float | str | tuple[float, float, float] | None) -> bool:
        return self.set("fields", (name, target, value))

    def commit_resource(self, name: str, target: dict[str, int] | None, value: str,
                        initialize_matching_bump: bool) -> bool:
        if not _settings_editable(self).enabled:
            return False
        return self._apply(lambda: self.map_document.set_field(
            name, target, value, initialize_matching_bump=initialize_matching_bump))

    def reload(self) -> None:
        """The document changed under the panel: re-announce the current environment."""
        if self._capture_environment():
            self.normalize_targets()
            self.changed.emit("environment")
        self.request_refresh()

    def _apply(self, operation: Callable[..., Any]) -> bool:
        try:
            operation()
        except Exception as exc:
            self.report("notice", kernel.error_message(exc))
            return False
        self._capture_environment()
        self.report("ok", "")
        return True

    def add(self) -> bool:
        return self._apply(lambda: self.map_document.add_environment())

    def remove(self) -> bool:
        return self._apply(lambda: self.map_document.remove_environment())

    def mirror_sun(self) -> bool:
        if self._environment_operation_error:
            return self._apply(self._mirror_single_environment)
        return self._apply(lambda: self.map_document.mirror_sun())

    def _mirror_single_environment(self) -> bool:
        document: MapDocument = self.map_document
        target: dict[str, int] = {"env": self.get("environment")}
        conversion_ratio: float = _float32(ORIGINAL_RADIANS_TO_DEGREES_RATIO)
        radians_per_degree_ratio: float = _float32(math.radians(1.0))
        sun_z_degrees: float = fields.read_value(document, "env.sun_z", target)
        sun_tilt_degrees: float = fields.read_value(document, "env.sun_tilt", target)
        angle_degrees: float = _float32(_float32(_float32(math.radians(sun_z_degrees)) * conversion_ratio)
                                       + HALF_TURN_DEGREES)
        if angle_degrees >= FULL_TURN_DEGREES:
            angle_degrees = _float32(angle_degrees - FULL_TURN_DEGREES)
        tilt_degrees: float = _float32(-_float32(_float32(math.radians(sun_tilt_degrees)) * conversion_ratio))
        with document.grouped("Mirror Sun"):
            changed: bool = document.set_field("env.fill1_z", target,
                math.degrees(_float32(angle_degrees * radians_per_degree_ratio)))
            return document.set_field("env.fill1_tilt", target,
                math.degrees(_float32(tilt_degrees * radians_per_degree_ratio))) or changed

    def save(self, path: str) -> bool:
        path = Path(path)
        if path.suffix.lower() != ".tee":
            path = path.with_suffix(".tee")
        return self._apply(lambda: path.write_bytes(self.map_document.export_environment_set()))

    def load(self, path):
        return self._apply(lambda: self.map_document.load_environment_set(Path(path).read_bytes()))

    def merge(self, path):
        return self._apply(lambda: self.map_document.merge_environment_set(Path(path).read_bytes()))

    def save_material_set(self, path: str) -> bool:
        path = Path(path)
        if path.suffix.lower() != ".tem":
            path = path.with_suffix(".tem")
        return self._apply(lambda: path.write_bytes(self.map_document.export_material_set()))

    def load_material_set(self, path: str) -> bool:
        for spec in self.hub.texture.material_fields():
            if spec.name == "terrain.layer_lock":
                for target in spec.targets:
                    if self.hub.texture.refuse_locked(target["slot"]):
                        return False
        return self._apply(lambda: self.map_document.load_material_set(Path(path).read_bytes()))
