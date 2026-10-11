"""UI-free decal, track and AI-zone reads and evidence-gated intents.

The current kernel has codecs but no verified command staging contract for
these families. Do not turn structural round trips into write authorization.
"""

from dataclasses import dataclass, fields
import math

from . import kernel


FAMILIES = ("decals", "tracks", "zones")
TOOLS = {"Decals": "decals", "Tracks": "tracks", "AI Zones": "zones"}
HINT_TOKENS = ("Chokepoint", "High_Ground", "Base_Entry", "Base_Perch_Point", "Base", "Retreat")


@dataclass(frozen=True)
class Capability:
    enabled: bool
    reason: str


def capability(family, kind="land", command=None):
    """Fail closed; future kernel evidence requires an explicit adapter update."""
    missing = {
        "decals": "ted_decals.write_decals/new_decal: missing kernel verified write flag and command identity/readback gate",
        "tracks": "ted_tracks.write_tracks: missing kernel verified write flag and command identity/readback gate; no add/move/delete point or new-track writer",
        "zones": "ted_hint_zones: missing kernel verified write flag, whole-map write function and command identity/readback gate; no new-zone writer",
    }
    reason = missing[family]
    if kind != "land":
        reason = "Land-only TED-Edit feature; no space-map kernel evidence. " + reason
    return Capability(False, reason)


@dataclass(frozen=True)
class FeatureOperation:
    family: str
    command: str
    index: int | None = None
    point: int | None = None
    values: tuple = ()


COMMANDS = {
    "decals": {"add", "move", "rotate", "scale", "set", "delete"},
    "tracks": {"add", "add_point", "move_point", "delete_point", "set", "set_point", "delete"},
    "zones": {"add", "set", "add_hint", "remove_hint", "replace_hint", "set_hint_value", "delete"},
}


def stage(before, operations):
    """Refuse before calling any low-level writer or changing caller state."""
    tree = kernel.import_kernel_module("ted_format").parse(before)
    kind = kernel.document_kind(tree)
    for op in operations:
        if op.family not in COMMANDS or op.command not in COMMANDS[op.family]:
            raise kernel.WriteRefusal("unsupported-operation", "Unknown feature operation")
        gate = capability(op.family, kind, op.command)
        raise kernel.WriteRefusal("feature-write-unverified", gate.reason)
    return before


def clamp_picker(picker, slot_count=16):
    """Pass14 §1: clamp each atlas cell to floor(sqrt(slot count)) - 1."""
    if isinstance(slot_count, bool) or not isinstance(slot_count, int) or slot_count < 1:
        raise ValueError("Master_Decal_Slot_Count must be a positive integer")
    if len(picker) != 2 or any(isinstance(v, bool) or not isinstance(v, int) for v in picker):
        raise ValueError("Picker requires integer column and row")
    maximum = math.isqrt(slot_count) - 1
    return tuple(max(0, min(v, maximum)) for v in picker)


@dataclass(frozen=True)
class DecalInfo:
    position: tuple | None
    angle: float | None
    scale: tuple | None
    render_mode: int | None
    intensity: float | None
    picker: tuple | None


@dataclass(frozen=True)
class TrackInfo:
    texture: str
    points: tuple
    widths: tuple
    properties: tuple


@dataclass(frozen=True)
class ZoneInfo:
    zone_id: int | None
    name: str | None
    centre: tuple | None
    hints: tuple
    connections: tuple
    cells: tuple
    hint_count: int | None


def read(tree):
    """Read independent leaves with kernel parsers; absent is distinct from bad.

    Return immutable display snapshots. No record object is shared with an
    editable kernel tree. Unknown bytes remain in the original map image.
    """
    result = dict.fromkeys(FAMILIES)
    errors = {}
    paths = {"decals": (("c", 1), ("c", 0x101), ("c", 6)),
             "tracks": (("c", 1), ("c", 0x101), ("c", 9)),
             "zones": (("c", 1), ("c", 0x10B))}

    def track_info(track):
        properties = track.properties
        return TrackInfo(track.texture, tuple(track.points), tuple(track.widths),
            tuple((f.name, getattr(properties, f.name)) for f in fields(properties)))

    for family, path in paths.items():
        try:
            nodes = tree.find_all(path)
            if not nodes:
                continue
            if len(nodes) != 1:
                raise ValueError(f"Expected exactly one {family} leaf")
            if family == "decals":
                decoded = kernel.import_kernel_module("ted_decals").read_decals(tree)
                result[family] = tuple(DecalInfo(d.position, d.angle, d.scale, d.render_mode,
                                               d.intensity, d.picker) for d in decoded.decals)
            elif family == "tracks":
                decoded = kernel.import_kernel_module("ted_tracks").read_tracks(tree)
                result[family] = tuple(track_info(t) for t in decoded.tracks)
            else:
                fmt = kernel.import_kernel_module("ted_format")
                if not isinstance(nodes[0].body, fmt.RawBody):
                    raise ValueError("AI zones require a RawBody")
                decoded = kernel.import_kernel_module("ted_hint_zones").parse(nodes[0].body.payload)
                result[family] = tuple(ZoneInfo(z.zone_id, z.name, z.centre,
                    tuple((h.token, h.value) for h in z.hints),
                    tuple((c.target_id, c.code) for c in z.connections), tuple(z.cells), z.hint_count)
                    for z in decoded.zones)
        except Exception as exc:
            errors[family] = kernel.error_message(exc)
    return result, errors


def hint_replacement(hints, index, token):
    """Pass28 §3 intent: remove old, append new at the retained weight.

    This is an intent/value helper, not a binary writer. Duplicate tokens are
    refused, and an unchanged combo selection is a no-op.
    """
    if isinstance(index, bool) or not isinstance(index, int) or not 0 <= index < len(hints):
        raise kernel.WriteRefusal("hint-resolution", "Select one existing hint")
    if token not in HINT_TOKENS:
        raise kernel.WriteRefusal("unknown-hint-token", "Choose an audited hint token")
    old, value = hints[index]
    if old == token:
        return tuple(hints)
    if any(t == token for t, _ in hints):
        raise kernel.WriteRefusal("duplicate-hint-token", "The zone already has this hint token")
    return tuple(h for i, h in enumerate(hints) if i != index) + ((token, value),)
