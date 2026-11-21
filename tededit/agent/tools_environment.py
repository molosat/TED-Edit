"""Qt-free map, terrain and environment field edits; lighting baking happens on save."""
from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

from tededit import definitions, fields, headless, kernel
from tededit.document import AgentNotificationFailed, MapDocument

from .catalogue_match import closest_names
from .registry import AgentContext, AgentToolError, ToolSpec, register
from .results import ToolResult

SPACE_LIGHTING_REASON = "Space maps have no editable terrain or lighting"
RECTANGULAR_LIGHTING_REASON = "terrain grid length must be 4*N*N for positive integer N"
SKYDOME_CATEGORIES: dict[str, tuple[str, str]] = {
    "land": ("landprimaryskydome", "landsecondaryskydome"),
    "space": ("spaceprimaryskydome", "spacesecondaryskydome"),
}
SPACE_PRESET_RECORD_REASON = (
    "Space presets require one environment record; full multi-environment sets "
    "are unsupported on space maps; use set_environment(fields)"
)
WORLD_SIZE_FIELDS = frozenset({"map.world_width", "map.world_height"})
# A land copy also carries the reference's water material (opacities, bump and colour textures, the water and bump
# scrolling), which lives in map fields outside the environment set: shipped Dantooine's 0.8-opaque water over a blue
# fallback read as a dry bed at the new map's 0.5. The table and the render mode stay the session's
# own: the water tools set them for the session's own ground.
WATER_MATERIAL_FIELD_PREFIXES: tuple[str, ...] = ("terrain.water_", "terrain.bump_scroll_")
WATER_PLACEMENT_FIELDS = frozenset({"terrain.water_table_height", "terrain.water_render_mode"})


def environment_target(context: AgentContext, arguments: dict[str, object]) -> int:
    if "environment" in arguments:
        return cast(int, arguments["environment"])
    # New space maps lack terrain mirror records required by current_environment's
    # gate. A single environment is unambiguous without those land-only records.
    names: fields.Field = next(field for field in fields.list_fields(context.document) if field.name == "env.name")
    if len(names.targets) == 1:
        return cast(int, names.targets[0]["env"])
    return context.document.current_environment()


def read_current_environment_name(document: MapDocument) -> str | None:
    """The name of the environment the map renders under; None when the record has no name or no readable marker."""
    names: fields.Field = next(field for field in fields.list_fields(document) if field.name == "env.name")
    # A single record is the rendered one; new space maps lack the land mirrors current_environment reads.
    if len(names.targets) == 1:
        index: int = cast(int, names.targets[0]["env"])
    else:
        try:
            index = document.current_environment()
        except kernel.WriteRefusal:
            # A map whose current marker the kernel cannot decode still renders; its review shows the name as
            # unknown rather than refusing the comparison.
            return None
    name: object = fields.read_value(document, "env.name", {"env": index})
    return str(name) if name else None


def read_environment_preset(game: headless.Game | None, name: str) -> bytes:
    path: Path = Path(name).expanduser()
    if path.is_file() and path.suffix.casefold() == ".tee":
        return path.read_bytes()
    names: list[str] = sorted(game.data.list("DATA/*.TEE")) if game is not None else []
    for registered in names:
        if name.replace("\\", "/").casefold() in (registered.casefold(), Path(registered).stem.casefold()):
            return game.data.read(registered)
    raise AgentToolError(f"Unknown environment preset {name!r}; valid presets: {', '.join(names) or '(none)'}; "
                         "or supply an existing .tee file path")


def read_space_preset_fields(context: AgentContext, contents: bytes) -> dict[str, object]:
    # Stock space TEE records predate cloud fields required by the full-set
    # writer. Decode present fields with kernel codecs, then use normal space
    # field writes so no land terrain mirrors or missing fields are invented.
    module: Any = kernel.import_kernel_module("ted_envsets")
    available: set[str] = {field.name for field in fields.list_fields(context.document)
                           if field.name.startswith("env.") and field.access == "read-write"}
    values: dict[str, object] = {}
    try:
        _listing: Any
        records: list[Any]
        _listing, records = module._tee(contents)
        if len(records) != 1:
            raise AgentToolError(SPACE_PRESET_RECORD_REASON)
        present: set[int] = {mini.mini_id for mini in records[0].body.minis}
        row: Any
        for row in module.ted_fields.REGISTRY.values():
            if row.name not in available or row.mini_id not in present:
                continue
            payload: bytes = module._mini(records[0], row.mini_id).payload
            values[row.name] = None if row.codec.is_unset(payload) else row.codec.decode(payload)
    except (module.EnvSetRefusal, module.ted_fields.CodecInvalid) as error:
        raise AgentToolError(f"Invalid space environment preset: {error}") from error
    for slot, category in zip(("primary", "secondary"), SKYDOME_CATEGORIES["space"], strict=True):
        name: object = values.get(f"env.skydome_{slot}")
        if not name:
            continue
        definitions_by_name: dict[str, Any] = (definitions.parsed_xml(context.game.data).definitions
                                               if context.game is not None else {})
        matches_space: bool = any(key.casefold() == str(name).casefold() and node.tag.casefold() == category
                                  for key, node in definitions_by_name.items())
        if not matches_space:
            raise AgentToolError(f"Preset skydome {name!r} is not a space {slot} skydome; "
                                 "choose a space lighting preset from list_environment_presets")
    if not values:
        raise AgentToolError("Preset contains no writable space environment fields")
    return values


def list_water_material_changes(document: MapDocument, reference: MapDocument) -> dict[str, object]:
    """The reference's water material values (WATER_MATERIAL_FIELD_PREFIXES less WATER_PLACEMENT_FIELDS) that differ
    from the document's, by field name."""
    changes: dict[str, object] = {}
    for field in fields.list_fields(reference):
        is_material: bool = field.name.startswith(WATER_MATERIAL_FIELD_PREFIXES)
        if not is_material or field.name in WATER_PLACEMENT_FIELDS:
            continue
        value: object = fields.read_value(reference, field.name)
        if fields.read_value(document, field.name) != value:
            changes[field.name] = value
    return changes


def copy_environment(context: AgentContext, arguments: dict[str, object]) -> ToolResult:
    """Copy a same-kind reference's land set or compatible space fields in one undo step.

    Space requires equal record counts and equal read-only fields until the kernel
    supports full-set space imports. Land copies every raw environment record and the
    reference's water material (opacities, bump textures, scrolling), never its water
    table or render mode.
    """
    reference_map: str = cast(str, arguments["reference_map"])
    path: Path = Path(reference_map).expanduser()
    try:
        if path.is_file():
            contents: bytes = path.read_bytes()
        elif context.game is not None:
            contents = context.game.data.read(reference_map)
        else:
            raise AgentToolError("Reference map was not found locally; configure a game for DATA/ART/MAPS paths")
        reference: MapDocument = MapDocument.from_bytes(contents)
    except (OSError, ValueError) as error:
        raise AgentToolError(f"Cannot read reference map {reference_map!r}: {error}") from error
    if reference.kind != context.document.kind:
        raise AgentToolError(
            f"Cannot copy {reference.kind} environments onto a {context.document.kind} map; "
            "choose a reference of the same map kind")
    environment_set: bytes = b""
    current_environment: int = 0
    is_same_set: bool = False
    water_changes: dict[str, object] = {}
    if reference.kind == "land":
        environment_set = reference.export_environment_set()
        # The set alone leaves the session's own current marker, so compare_views would light the two halves
        # differently; the reference's selection is copied too.
        current_environment = reference.current_environment()
        is_same_set = environment_set == context.document.export_environment_set()
        water_changes = list_water_material_changes(context.document, reference)
        is_same_selection: bool = context.document.current_environment() == current_environment
        if is_same_set and is_same_selection and not water_changes:
            return ToolResult("Environment set unchanged", {
                "changed": False, "reference_map": reference_map, "current_environment": current_environment,
                "current_environment_name": read_current_environment_name(context.document)})
    warning: str | None = None
    try:
        with context.document.agent_step("Agent: Copy environment"):
            if reference.kind == "space":
                result: ToolResult = copy_space_environment_fields(context, reference, reference_map)
            else:
                if not is_same_set:
                    context.document.load_environment_set(environment_set)
                context.document.select_environment(current_environment)
                for name, value in water_changes.items():
                    context.document.set_field(name, None, value)
                environment_name: str | None = read_current_environment_name(context.document)
                result = ToolResult(f"Copied reference environment set; current environment {current_environment} "
                                    f"({environment_name}); {len(water_changes)} water material fields copied", {
                    "changed": True, "reference_map": reference_map,
                    "current_environment": current_environment, "current_environment_name": environment_name,
                    "water_material_copied": sorted(water_changes)})
    except AgentNotificationFailed as error:
        warning = str(error)
    return ToolResult(result.summary, result.data, warning=warning)


def copy_space_environment_fields(
    context: AgentContext, reference: MapDocument, reference_map: str,
) -> ToolResult:
    # Space records lack the terrain mirrors required by the kernel's full-set
    # writer. Existing field writes preserve the destination's space structure.
    source_fields: tuple[fields.Field, ...] = fields.list_fields(reference)
    names: fields.Field = next(field for field in source_fields if field.name == "env.name")
    destination_names: fields.Field = next(field for field in fields.list_fields(context.document)
                                           if field.name == "env.name")
    if len(names.targets) != len(destination_names.targets):
        raise AgentToolError("Space environment copy needs equal environment counts; "
                             "the kernel cannot replace a space environment list")
    changed = False
    for field in source_fields:
        if not field.name.startswith("env."):
            continue
        for target in field.targets:
            value: object = fields.read_value(reference, field.name, target)
            if field.access == "read-write":
                changed = context.document.set_field(field.name, target, value) or changed
            elif fields.read_value(context.document, field.name, target) != value:
                raise AgentToolError(f"Cannot copy read-only space field {field.name}")
    return ToolResult("Copied space environment fields", {"changed": changed, "reference_map": reference_map})


def set_environment(context: AgentContext, arguments: dict[str, object]) -> ToolResult:
    if "preset" in arguments:
        if "fields" in arguments or "environment" in arguments:
            raise AgentToolError("Supply preset or fields/environment, not both")
        contents: bytes = read_environment_preset(context.game, cast(str, arguments["preset"]))
        if context.document.kind == "space":
            return set_environment(context, {"fields": read_space_preset_fields(context, contents)})
        changed: bool = context.document.load_environment_set(contents)
        return ToolResult("Loaded environment preset", {"changed": changed})
    if "fields" not in arguments:
        raise AgentToolError("Supply preset or fields")
    values: dict[str, object] = cast(dict[str, object], arguments["fields"])
    environment: int = environment_target(context, arguments)
    if any(not name.startswith("env.") for name in values):
        raise AgentToolError("Environment fields must start with env.")
    available: dict[str, fields.Field] = {field.name: field for field in fields.list_fields(context.document)}
    for name in values:
        if name not in available or available[name].access != "read-write":
            raise AgentToolError(f"Environment field {name!r} is unknown or read-only")
    changed = False
    edit: Any = kernel.import_kernel_module("ted_edit")
    try:
        for name, value in values.items():
            changed = context.document.set_field(name, {"env": environment}, value) or changed
    except edit.TedEditError as error:
        raise AgentToolError(str(error)) from error
    return ToolResult("Updated environment" if changed else "Environment unchanged", {"changed": changed})


def set_map_fields(context: AgentContext, arguments: dict[str, object]) -> ToolResult:
    """Set listed map/terrain fields atomically; use environment_fields for names, types and targets.

    fields is an array of {name, target, value}; target is null for map/water
    settings or {slot: index} for layer materials. World size is not editable.
    """
    changes: list[dict[str, Any]] = cast(list[dict[str, Any]], arguments["fields"])
    available: dict[str, fields.Field] = {field.name: field for field in fields.list_fields(context.document)}
    for change in changes:
        name: str = change["name"]
        field: fields.Field | None = available.get(name)
        if name in WORLD_SIZE_FIELDS:
            raise AgentToolError("World size is not editable with set_map_fields")
        is_allowed_namespace: bool = name.startswith(("map.", "terrain."))
        is_writable: bool = field is not None and field.access == "read-write"
        if not is_allowed_namespace or not is_writable:
            raise AgentToolError(f"Map/terrain field {name!r} is unknown, read-only or outside map./terrain.; "
                                 "camera fields and world size are not editable; use environment_fields")
        if change.get("target") not in field.targets:
            raise AgentToolError(f"Invalid target for {name!r}; listed targets: {field.targets}")
    if context.game is not None and any(change["name"] == "terrain.layer_color" for change in changes):
        if context.game.data.texture_catalog is None:
            context.game.data.cache_ui_catalogs()
        context.document.texture_catalog = context.game.data.texture_catalog
    changed = False
    warning: str | None = None
    edit: Any = kernel.import_kernel_module("ted_edit")
    try:
        # Catalogue attachment must happen before the sealed run; the field
        # writes themselves can then share its rollback and no-op redo handling.
        with context.document.agent_step("Agent: Set map fields"):
            for change in changes:
                changed = context.document.set_field(change["name"], change.get("target"), change["value"]) or changed
    except AgentNotificationFailed as error:
        warning = str(error)
    except edit.TedEditError as error:
        raise AgentToolError(str(error)) from error
    return ToolResult("Updated map fields" if changed else "Map fields unchanged", {"changed": changed}, warning=warning)


def set_skydome(context: AgentContext, arguments: dict[str, object]) -> ToolResult:
    slot: str = cast(str, arguments.get("slot", "primary"))
    name: str = cast(str, arguments["name"])
    if name:
        category: str = SKYDOME_CATEGORIES[context.document.kind][0 if slot == "primary" else 1]
        names: list[str] = ([] if context.game is None else [
            key for key, node in definitions.parsed_xml(context.game.data).definitions.items()
            if node.tag.casefold() == category])
        registered: str | None = next((key for key in names if key.casefold() == name.casefold()), None)
        if registered is None:
            raise AgentToolError(
                f"Unknown {context.document.kind} {slot} skydome {name!r}; "
                f"closest names: {closest_names(names, name)}; use list_environment_presets")
        name = registered
    return set_environment(context, {
        "fields": {f"env.skydome_{slot}": name or None},
        "environment": environment_target(context, arguments),
    })


def list_environment_presets(context: AgentContext, arguments: dict[str, object]) -> ToolResult:
    presets: list[str] = []
    skydomes: list[dict[str, str]] = []
    if context.game is not None:
        presets = sorted(context.game.data.list("DATA/*.TEE"))
        categories: tuple[str, str] = SKYDOME_CATEGORIES[context.document.kind]
        for name, node in definitions.parsed_xml(context.game.data).definitions.items():
            if node.tag.casefold() in categories:
                skydomes.append({"name": name, "slot": "primary" if node.tag.casefold() == categories[0] else "secondary"})
    names: fields.Field = next(field for field in fields.list_fields(context.document) if field.name == "env.name")
    environments: list[dict[str, object]] = [
        {"environment": target["env"], "name": fields.read_value(context.document, "env.name", target)}
        for target in names.targets]
    inapplicable: list[dict[str, str]] = []
    if context.document.kind == "space" and context.game is not None:
        applicable: list[str] = []
        for name in presets:
            try:
                read_space_preset_fields(context, context.game.data.read(name))
            except AgentToolError as error:
                inapplicable.append({"name": name, "reason": str(error)})
            else:
                applicable.append(name)
        presets = applicable
    return ToolResult(f"{len(presets)} applicable environment sets, {len(skydomes)} skydomes", {
        "presets": presets, "skydomes": skydomes, "environments": environments,
        "preset_kind": "space-environment" if context.document.kind == "space" else "full-set",
        "inapplicable_presets": inapplicable})


def bake_lighting(context: AgentContext, arguments: dict[str, object]) -> ToolResult:
    enabled: bool = cast(bool, arguments["on"])
    if enabled:
        if context.document.kind == "space":
            raise AgentToolError(SPACE_LIGHTING_REASON)
        if not context.document.editable or context.document.light is None:
            raise AgentToolError("Lighting needs an editable land map")
        if context.document.heights.shape[0] != context.document.heights.shape[1]:
            raise AgentToolError(RECTANGULAR_LIGHTING_REASON)
    context.save_options.recompute_lighting = enabled
    return ToolResult("Lighting will be recomputed on save" if enabled else "Lighting bake disabled", {
        "recompute_lighting": enabled})


def register_environment_tools() -> None:
    environment: dict[str, object] = {"type": "integer", "minimum": 0}
    specifications: tuple[
        tuple[str, Callable[[AgentContext, dict[str, object]], ToolResult], dict[str, object], list[str], bool], ...
    ] = (
        ("set_map_fields", set_map_fields, {"fields": {"type": "array", "items": {
            "type": "object", "required": ["name", "value"], "additionalProperties": False,
            "properties": {"name": {"type": "string"}, "target": {}, "value": {}}}}}, ["fields"], True),
        ("copy_environment", copy_environment, {"reference_map": {
            "type": "string", "description": "Local .ted or configured-game DATA/ART/MAPS path. Land replaces the full set; space requires equal record counts and equal read-only fields."}}, ["reference_map"], True),
        ("set_environment", set_environment, {"fields": {"type": "object"}, "environment": environment,
                                                "preset": {"type": "string", "description": "Listed preset name or .tee path; land replaces the full set; space imports one compatible record into the active environment."}}, [], True),
        ("set_skydome", set_skydome, {"name": {"type": "string"}, "environment": environment,
                                     "slot": {"type": "string", "enum": ["primary", "secondary"]}}, ["name"], True),
        ("list_environment_presets", list_environment_presets, {}, [], False),
        ("bake_lighting", bake_lighting, {"on": {"type": "boolean"}}, ["on"], False),
    )
    for name, run, properties, required, mutates in specifications:
        description: str = ("Set the session's lighting-on-save policy; square land grids only. No map edit."
                            if name == "bake_lighting" else run.__doc__ or name.replace("_", " ").capitalize())
        register(ToolSpec(name, name.replace("_", " ").capitalize(), description,
                          {"type": "object", "properties": properties, "required": required,
                           "additionalProperties": False}, mutates, run,
                          transaction="own" if name in {"set_map_fields", "copy_environment"} else "agent_step"))
