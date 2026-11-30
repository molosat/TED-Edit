"""The budget readout (Phase 8 X6, P8-D9), Qt-free: objects, decals, AI
zones, tracks and lights on the current map, each against the largest count
of that kind in a shipped map.

Each reference is the largest count in a shipped map, not a measured
limit. Objects on FoC land are measured (E7, ruling G5): a map of
96,000 loaded and played, and from 40,000 the load is slow, which the
tooltip says. In-game session 1 (2026-11-02) measured the other land kinds
and objects on FoC space the same way: each loaded and played at the count
its tooltip line gives, with no failure found, so no limit is known. EaW
stays THEORY. An unknown count
shows "?" and a partial one "+", never 0; hidden objects are counted
(P8-D11). "Lights" are the ALO lights of the placed objects' models, known
only for the models already loaded."""

from dataclasses import dataclass

KINDS = ("objects", "decals", "zones", "tracks", "lights")
# Budget.text writes an unknown count as "<UNKNOWN_COUNT> <kind>" (e.g. "? lights").
UNKNOWN_COUNT = "?"
LABELS = {"objects": "Objects", "decals": "Decals", "zones": "AI zones", "tracks": "Tracks", "lights": "Lights"}
# The largest count of each kind in any shipped map, from
# `py -3.12 -m tededit.tools.budget_scan` on 2026-10-28 (269 FoC maps, none
# unreadable): objects SKIRMISH_DEMO_LAND_ALDERAAN, decals and tracks
# UM11_RAIDERS_OF_THE_LOST_HOLOCRON, zones TM06_LAND_MULTIPLAYER. lights is
# the M13 E-fact pass's count of the models' lights (FoC GC Rattatak 01, an
# outlier; ruling G5, 2026-11-01); budget_scan reads no models.
REFERENCE: dict[str, int | None] = {"objects": 5957, "decals": 65, "zones": 183, "tracks": 231, "lights": 2060}
REFERENCE_NOTE = ("Each reference is the largest count in a shipped map, not a measured limit. FoC loaded and "
                  "played maps far past every reference (measured, E7) and no limit was reached; EaW is THEORY")
# E7, measured in game on 2026-11-01 (the design notes): a FoC land skirmish loaded
# and played 60 s at each of 6,000 to 96,000 objects; control after about 11 s up to 24,000, 53 s at
# 48,000 and 323 s at 96,000. In-game session 1 (2026-11-02, the design notes): one FoC
# skirmish each, loaded and played 60 s with control after 13 s (lights, decals, zones), 18 s (tracks)
# and 26 s (space objects); no failure, so these are floors, not limits.
MEASURED = {"objects": "FoC land loaded and played at 96,000 objects (measured, E7)",
            "decals": "FoC land loaded and played at 4,000 decals (measured, E7)",
            "zones": "FoC land loaded and played at 784 AI zones (measured, E7)",
            "tracks": "FoC land loaded and played at 4,000 tracks (measured, E7)",
            "lights": "FoC land loaded and played at 8,004 lights (measured, E7)"}
MEASURED_SPACE = {"objects": "FoC space loaded and played at 16,000 objects (measured, E7)"}
SLOW_LOAD_OBJECTS = 40000
SLOW_LOAD_NOTE = ("Load time: maps of 40,000 objects or more may load slowly. In testing a map loaded in about "
                  "11 s at 24,000 objects, 53 s at 48,000 and about 5 min at 96,000 (FoC land, E7); 40,000 is an "
                  "estimate between 24,000 and 48,000")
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
    # MEASURED and the load advisory are FoC land facts (E7), MEASURED_SPACE FoC space ones.
    land: bool = True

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
                value = UNKNOWN_COUNT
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
            value = UNKNOWN_COUNT if c.value is None else f"{c.value:,}" + ("+" if c.partial else "")
            against = "(no reference)" if reference is None else f"(largest shipped map: {reference:,})"
            line = f"{LABELS[c.kind]}: {value} {against}"
            measured = MEASURED if self.land else MEASURED_SPACE
            if c.kind in measured:
                line += f"; {measured[c.kind]}"
            if c.reason:
                line += f"; {c.reason}"
            lines.append(line)
            if self.land and c.kind == "objects" and c.value is not None and c.value >= SLOW_LOAD_OBJECTS:
                lines.append(SLOW_LOAD_NOTE)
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
    return Budget(tuple(counts), getattr(document, "kind", "land") != "space")
