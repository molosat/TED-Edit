"""Map settings, environments and material sets (the design notes recorded test results).

The configured document is the one the settings panel shows (the session's map
only before the first configure call; configure(None) disables it). Edits report ("ok", "") or ("notice", message); the
Legacy Settings dock shows the message in its notice, as before.
"""

from pathlib import Path

from .. import fields, kernel
from .base import ToolController
from .schema import Applicability, Command, Parameter, Setting, StateSource

ENVIRONMENT_TOOLTIP = "Map current environment; updates fog and cloud mirrors"


def _environments(controller, *, two=False):
    doc = controller.map_document
    count, error = controller.environment_count()
    ok = doc is not None and doc.settings_editable and count > (1 if two else 0)
    return Applicability.when(ok, error or "Open a map whose environments can be edited")


def _materials(controller):
    doc = controller.map_document
    return Applicability.when(doc is not None and doc.editable and doc.kind == "land",
                              "Open an editable land map")


def _settings_editable(controller):
    doc = controller.map_document
    return Applicability.when(doc is not None and doc.settings_editable, "Open a map whose settings can be edited")


def _path(name):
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
    )
    COMMANDS = (
        Command("environment.add", "Add", "add", availability=_environments),
        Command("environment.remove", "Remove", "remove", availability=lambda c: _environments(c, two=True)),
        Command("environment.mirror_sun", "Mirror Sun", "mirror_sun", availability=_environments),
        Command("environment.save", "Save...", "save", parameters=_path("Environment set"),
                availability=_environments, transaction_boundary="file", legacy_alias="Environment Set Save"),
        Command("environment.load", "Load...", "load", parameters=_path("Environment set"),
                availability=_environments, legacy_alias="Environment Set Load"),
        Command("environment.merge", "Merge...", "merge", parameters=_path("Environment set"),
                availability=_environments, legacy_alias="Environment Set Merge"),
        Command("materials.save", "Material Set Save...", "save_material_set", parameters=_path("Material set"),
                availability=_materials, transaction_boundary="file", legacy_alias="Save Material Set"),
        Command("materials.load", "Material Set Load...", "load_material_set", parameters=_path("Material set"),
                availability=_materials, legacy_alias="Load Material Set"),
    )

    def configure(self, document):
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

    def _capture_environment(self):
        doc = self.map_document
        signature = (doc, getattr(doc, "_settings_signature", None), getattr(doc, "original_bytes", None))
        previous = getattr(self, "_environment_signature", None)
        if previous is not None and all(a is b for a, b in zip(previous, signature)):
            return False
        self._environment_signature = signature
        self._environment_count, self._environment_error = 0, ""
        self._environment_choices, self._current_environment = (), None
        if doc is None:
            return True
        try:
            self._environment_count = doc.environment_count()
            self._current_environment = doc.current_environment()
            current = fields.view(doc)
            self._environment_choices = tuple((target, current.get("env.name", {"env": target}).value
                or f"Environment {target + 1}") for target in range(self._environment_count))
        except Exception as exc:
            self._environment_error = kernel.error_message(exc)
        return True

    def _document_changed(self, *_):
        self.reload()

    def normalize_targets(self):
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

    def environment_count(self):
        return getattr(self, "_environment_count", 0), getattr(self, "_environment_error", "")

    def environment_choices(self):
        count, error = self.environment_count()
        if error or not count:
            return ()
        return self._environment_choices

    def environment_applicability(self):
        doc = self.map_document
        count, error = self.environment_count()
        return Applicability.when(doc is not None and doc.settings_editable and count > 0,
                                  error or "Open a map whose environments can be edited",
                                  error or ENVIRONMENT_TOOLTIP)

    def record_value(self, name):
        doc = self.map_document
        if doc is None:
            return None
        try:
            return self._current_environment if name == "environment" else fields.view(doc)
        except Exception:
            return None

    def commit_record(self, name, value):
        doc = self.map_document
        if name == "environment":
            return self._apply(lambda: doc.select_environment(value))
        field, target, new = value
        return self._apply(lambda: doc.set_field(field, target, new))

    def commit_field(self, name, target, value):
        return self.set("fields", (name, target, value))

    def reload(self):
        """The document changed under the panel: re-announce the current environment."""
        if self._capture_environment():
            self.normalize_targets()
            self.changed.emit("environment")
        self.request_refresh()

    def _apply(self, operation):
        try:
            operation()
        except Exception as exc:
            self.report("notice", kernel.error_message(exc))
            return False
        self._capture_environment()
        self.report("ok", "")
        return True

    def add(self):
        return self._apply(lambda: self.map_document.add_environment())

    def remove(self):
        return self._apply(lambda: self.map_document.remove_environment())

    def mirror_sun(self):
        return self._apply(lambda: self.map_document.mirror_sun())

    def save(self, path):
        path = Path(path)
        if path.suffix.lower() != ".tee":
            path = path.with_suffix(".tee")
        return self._apply(lambda: path.write_bytes(self.map_document.export_environment_set()))

    def load(self, path):
        return self._apply(lambda: self.map_document.load_environment_set(Path(path).read_bytes()))

    def merge(self, path):
        return self._apply(lambda: self.map_document.merge_environment_set(Path(path).read_bytes()))

    def save_material_set(self, path):
        path = Path(path)
        if path.suffix.lower() != ".tem":
            path = path.with_suffix(".tem")
        return self._apply(lambda: path.write_bytes(self.map_document.export_material_set()))

    def load_material_set(self, path):
        for spec in self.hub.texture.material_fields():
            if spec.name == "terrain.layer_lock":
                for target in spec.targets:
                    if self.hub.texture.refuse_locked(target["slot"]):
                        return False
        return self._apply(lambda: self.map_document.load_material_set(Path(path).read_bytes()))
