"""UI-free registry metadata and total reads over the current preview.

Values use the kernel API units: notably f32_radians already reads/writes
degrees, and RGB values are float channels in [0, 1]. No codec is reimplemented.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .document import MapDocument

from . import kernel


@dataclass(frozen=True)
class Field:
    name: str
    group: str
    label: str
    codec_name: str
    access: str
    constraints: dict
    targets: tuple
    grade: str
    applicability: str = "both"


def _group(name):
    if name.startswith("map."):
        return "Map"
    if name.startswith("camera."):
        return "Camera"
    if name == "terrain.cloud_texture":
        return "Clouds"
    if name.startswith("terrain.layer_"):
        return "Layer materials"
    if name.startswith("terrain."):
        return "Water"
    # Dialog 134 parity groups, normalized to the panel vocabulary. The
    # checklist has no locus for swatches, so these use their registry names.
    leaf = name.split(".", 1)[1]
    if leaf.startswith("fill"):
        subgroup = "Fill Light"
    elif leaf.startswith(("skydome", "dome")):
        subgroup = "Sky Dome"
    elif leaf.startswith("bloom") or leaf == "weather_cutoff":
        subgroup = "Bloom"
    elif leaf.startswith(("weather", "wind", "cloud")):
        subgroup = "Weather"
    else:
        subgroup = "Lighting"
    return f"Environment/{subgroup}"


def view(document):
    # Record previews are already held by MapDocument; reading controls must
    # not invoke the preview/serialization path, even for cache validation.
    data = document._object_preview_bytes if hasattr(document, "_object_preview_bytes") else document.preview_bytes
    cached = getattr(document, "_field_view_cache", None)
    # Keyed on the bytes alone, so a height stroke's stamps share one view.
    if cached is not None and cached[0] is data:
        return cached[1]
    tree = getattr(document, "tree", None)
    # MapDocument's opening tree already owns these exact immutable bytes.
    # After an edit it may describe an older preview, so check source identity.
    if tree is None or getattr(tree, "_source", None) is not data:
        tree = kernel.parse_readonly(data)
    else:
        kernel._remember_readonly(data, tree)
    current = kernel.import_kernel_module("ted_views").MapView(tree, kernel.document_kind(tree))
    document._field_view_cache = (data, current)
    return current


def list_fields(document: MapDocument) -> tuple[Field, ...]:
    """List applicable settings, including absent and read-only rows.

    Targets are precisely the kernel's {'env': index} / {'slot': index}
    selectors. Counts come from record paths, never from field presence, so a
    missing mini cannot renumber an environment or sparse layer slot.
    """
    current = view(document)
    registry = kernel.import_kernel_module("ted_fields").REGISTRY
    result = []
    for spec in registry.values():
        if spec.applicability not in ("both", current.kind):
            continue
        if (spec.name.startswith("object.") or spec.codec_name.startswith("grid_")
                or spec.name in {"terrain.height", "terrain.passability"}):
            continue
        selector = "env" if spec.name.startswith("env.") else (
            "slot" if spec.name.startswith("terrain.layer_") else None)
        targets = (None,)
        if selector:
            count = sum(len(current.ted.find_all(p.path)) for p in spec.paths)
            targets = tuple({selector: index} for index in range(count))
        # The local adapter verifies renames while the external registry still marks env.name read-only.
        result.append(Field(spec.name, _group(spec.name),
                            spec.name.split(".", 1)[1].replace("_", " ").capitalize(),
                            spec.codec_name, "read-write" if spec.name == "env.name" else spec.access,
                            dict(spec.constraints), targets, spec.grade,
                            spec.applicability))
    return tuple(result)


def read_field(document, name, target=None):
    """Return the kernel's five-state FieldRead, without guessing missing values."""
    return view(document).get(name, target=target)


def read_value(document, name, target=None):
    """Decoded API value; None for unset/absent/unknown/ambiguous reads.

    Use read_field when the distinction matters (as it does in the dock).
    """
    return read_field(document, name, target).value


def signature(document):
    """Settings snapshot, including unlisted mirrors repaired by SetField.

    Retain the kernel's bytes of settings records, not the brush grids or
    object records. Terrain's shadow-valid mini belongs to the lighting bake,
    rather than settings. This also detects a same-value mirror repair.
    """
    current = view(document)
    registry = kernel.import_kernel_module("ted_fields").REGISTRY
    specs = list_fields(document)
    # Retain the complete list (count, records and optional end marker), the
    # current combo marker, and the header's supported-weather mask.
    env_list = (("c", 1), ("c", 0x100), ("c", 4))
    paths = {(("c", 0),), env_list, (("c", 1), ("c", 0x100), ("c", 8))}
    for field in specs:
        row = registry[field.name]
        paths.update(p.path for p in row.paths)
        paths.update(tuple(c["path"]) for c in row.concomitants if "path" in c)
    records = []
    terrain_props = (("c", 1), ("c", 0x101), ("c", 0))
    for path in sorted(paths):
        for node in current.ted.find_all(path):
            if path == env_list:
                span = node.src_span
                payload = document.preview_bytes[span.offset:span.offset + span.length]
            elif hasattr(node.body, "minis"):
                payload = tuple((mini.mini_id, mini.payload) for mini in node.body.minis
                                if path != terrain_props or mini.mini_id != 0x11)
            elif hasattr(node.body, "payload"):
                payload = node.body.payload
            else:
                continue
            records.append((path, payload))
    return tuple(records)
