"""The budget readout (Phase 8 X6, P8-D9), Qt-free: objects, decals, AI
zones, tracks and lights on the current map, each against the largest count
of that kind in a shipped map.

The engine's real limits are not measured (E7), so the reference is THEORY.
An unknown count shows "?" and a partial one "+", never 0; hidden objects
are counted (P8-D11). "Lights" are the ALO lights of the placed objects'
models, known only for the models already loaded."""

from dataclasses import dataclass

KINDS = ("objects", "decals", "zones", "tracks", "lights")
LABELS = {"objects": "Objects", "decals": "Decals", "zones": "AI zones", "tracks": "Tracks", "lights": "Lights"}
# The largest count of each kind in any shipped map, from
# `py -3.12 -m tededit.tools.budget_scan` on 2026-10-28 (269 FoC maps, none
# unreadable): objects SKIRMISH_DEMO_LAND_ALDERAAN, decals and tracks
# UM11_RAIDERS_OF_THE_LOST_HOLOCRON, zones TM06_LAND_MULTIPLAYER. lights is
# None: no scan reads models.
REFERENCE: dict[str, int | None] = {"objects": 5957, "decals": 65, "zones": 183, "tracks": 231, "lights": None}
REFERENCE_NOTE = ("THEORY until E7 is measured: each reference is the largest count in a shipped map, "
                  "not a measured limit")
HIDDEN_NOTE = "Hidden objects are counted (P8-D11)"
MODELS_NOT_LOADED = "the object models are not loaded"


@dataclass(frozen=True)
class Count:
    kind: str
    value: int | None          # None: unknown
    partial: bool = False      # a lower bound: some types are still unknown
    reason: str = ""


@dataclass(frozen=True)
class Budget:
    counts: tuple = ()

    def _over(self, count):
        reference = REFERENCE.get(count.kind)
        return count.value is not None and reference is not None and count.value > reference

    @property
    def over(self):
        return tuple(c.kind for c in self.counts if self._over(c))

    @property
    def text(self):
        parts = []
        for c in self.counts:
            if c.value is None:
                value = "?"
            else:
                value = f"{c.value:,}" + ("+" if c.partial else "") + ("!" if self._over(c) else "")
            parts.append(f"{value} {c.kind}")
        return ", ".join(parts)

    @property
    def tooltip(self):
        if not self.counts:
            return ""
        lines = []
        for c in self.counts:
            reference = REFERENCE.get(c.kind)
            value = "?" if c.value is None else f"{c.value:,}" + ("+" if c.partial else "")
            against = "(no reference)" if reference is None else f"(largest shipped map: {reference:,})"
            line = f"{LABELS[c.kind]}: {value} {against}"
            if c.reason:
                line += f"; {c.reason}"
            lines.append(line)
        return "\n".join((*lines, REFERENCE_NOTE, HIDDEN_NOTE))


def _feature(document, kind):
    error = (getattr(document, "errors", None) or {}).get(kind)
    if error:
        return Count(kind, None, reason=str(error))
    records = getattr(document, kind, None)
    if records is None:
        if getattr(document, "kind", "land") == "space" and kind in ("zones", "tracks"):
            return None              # a space map has none: left out
        return Count(kind, 0)        # the map stores no such list
    return Count(kind, len(records))


def count(document, lights):
    """The Budget of ``document`` (None: an empty readout). ``lights`` is
    ``(per type CRC light count, missing types)`` from the loaded models, or
    None when no models are loaded."""
    if document is None:
        return Budget()
    objects = document.objects
    unreadable = (getattr(document, "errors", None) or {}).get("objects")
    if unreadable:
        # The kernel could not read the list: its count and its lights are unknown, never 0.
        counts = [Count("objects", None, reason=str(unreadable))]
    else:
        counts = [Count("objects", len(objects))]
    for kind in ("decals", "zones", "tracks"):
        found = _feature(document, kind)
        if found is not None:
            counts.append(found)
    if unreadable:
        counts.append(Count("lights", None, reason="the object list is unreadable"))
    elif lights is None:
        counts.append(Count("lights", None, reason=MODELS_NOT_LOADED))
    else:
        per_type, missing = lights
        value = 0
        for obj in objects:
            value += per_type.get(obj.type_crc, 0)
        counts.append(Count("lights", value, partial=missing > 0,
                            reason=f"{missing} types' models not loaded yet" if missing else ""))
    return Budget(tuple(counts))
