"""Prefabs (X5, P8-D5): save the selection as a named prefab in the user's
library, arm one with a cursor ghost that rotates and follows the live
mirror, and place it as one "Place prefab" entry.

The library is a file under %APPDATA% (``tededit.prefabs``); every write
re-reads it, applies the one change and saves, so another window's
additions survive. Arming resolves every type once and caches the layout;
a pointer move (``ghost``) only does array arithmetic and the mirror
images, with no kernel call, template resolution or import.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from zlib import crc32
from typing import TYPE_CHECKING, Any
from collections.abc import Callable

import numpy as np
from PySide6.QtCore import Signal

from .. import kernel, prefabs
from ..document import PrefabPlacement
from .base import ToolController
from .schema import Applicability, Command, Setting, StateSource
from .terrain import STAMP_TOOL

if TYPE_CHECKING:
    from . import Controllers
    from ..cinematic import CinematicDocument
    from ..document import Carried, MapDocument
    from ..prefabs import Library, Prefab, PrefabObject
    from ..replay import ReplayDocument
    from ..templates import TemplateChoice, TemplateProvider

STARTER_NAME = "That name belongs to a starter prefab"
STARTER_LOCKED = "Starter prefabs cannot be changed"
CATALOGUE_CHANGED = "The catalogue changed; choose the prefab again"
IN_LAYER = "; some are in a hidden or locked layer"
PREFAB_QUARTER_TURN_DEG = 90.0


@dataclass(frozen=True)
class _Armed:
    """The armed prefab's cached layout (only the objects whose types
    resolved): per object the choice, the type CRC, the relative xy, the
    z offset, the rotation and the carried values."""
    prefab: prefabs.Prefab
    choices: tuple
    crcs: tuple
    rel: np.ndarray            # (n, 2)
    z: np.ndarray              # (n,)
    rotations: tuple           # (rx, ry, heading)
    headings: np.ndarray       # (n,)
    team_entries: tuple
    carried: tuple
    skipped: int
    catalogue: tuple = ()      # what the types resolved against (_catalogue)


def _catalogue(provider: TemplateProvider):
    """The objects a prefab's types resolve against: the provider and its
    index, game catalogues and XML. A refresh for the map's own types
    (a type placed or undone) keeps them; new game data replaces one."""
    return (provider, getattr(provider, "index", None), getattr(provider, "game", None),
            getattr(provider, "xml", None))


def _arm_reason(c: PrefabController) -> tuple[bool, str]:
    doc = c.session.map_document
    if doc is None or not hasattr(doc, "place_prefab"):
        return False, "Open a map"
    if c.hub.objects.provider is None:
        return False, "Open a map"
    editable, _, _ = c.hub.objects.capabilities()
    if not editable:
        return False, "Object editing is unavailable on this map"
    prefab = c.current()
    if prefab is None:
        return False, "Choose a prefab"
    if prefab.kind != doc.kind:
        return False, f"{prefab.name} was saved from a {prefab.kind} map"
    return True, ""


def _place(c: PrefabController) -> Applicability:
    return Applicability.when(*_arm_reason(c))


def _save(c: PrefabController) -> Applicability:
    library = c.known_library()
    if not library.writable:
        return Applicability.when(False, library.reason)
    doc = c.session.map_document
    if doc is None or not hasattr(doc, "carried_values"):
        return Applicability.when(False, "Open a map")
    return Applicability.when(bool(c.hub.objects.selected_ids()), "Select objects")


def _user_prefab(c: PrefabController) -> Applicability:
    library = c.known_library()
    if not library.writable:
        return Applicability.when(False, library.reason)
    prefab = c.current()
    if prefab is None:
        return Applicability.when(False, "Choose a prefab")
    return Applicability.when(not prefab.builtin, STARTER_LOCKED)


def _armed(c: PrefabController) -> Applicability:
    return Applicability.when(c.armed(), "Place a prefab first")


def _rotate_quarter_available(controller: PrefabController) -> Applicability:
    if controller.hub.tool() == STAMP_TOOL:
        return controller.hub.registry.state("shape.stamp_turn_quarter")
    return _armed(controller)


class PrefabController(ToolController):
    id = "prefabs"
    title = "Prefabs"
    attribute = "prefabs"
    rail = None

    library_changed = Signal()
    armed_changed = Signal(bool)

    SETTINGS = (
        Setting("prefab", object, None, "Prefab", "Prefabs", 0, state_source=StateSource.SESSION,
                editor_id="prefab_list",
                tooltip="Saved sets of objects: the starter prefabs, then yours (in %APPDATA%\\tededit)"),
    )
    COMMANDS = (
        Command("prefabs.save", "Save selection as prefab...", "save_selection", availability=_save,
                tooltip="Save the selected objects as a prefab in your library"),
        Command("prefabs.place", "Place prefab", "arm", availability=_place,
                tooltip="Place the chosen prefab: click the map; R turns it 15°, Shift+R 90°"),
        Command("prefabs.cancel", "Cancel prefab", "disarm", availability=_armed, target_document="none"),
        # A window shortcut, as R is: Legacy's 2D map has no viewport actions.
        Command("prefabs.rotate_quarter", "Rotate prefab 90°", "rotate_quarter", availability=_rotate_quarter_available,
                shortcut=("Shift+R",)),
        Command("prefabs.rename", "Rename prefab...", "rename", availability=_user_prefab,
                tooltip="Rename the chosen prefab"),
        Command("prefabs.delete", "Delete prefab", "delete", availability=_user_prefab,
                tooltip="Delete the chosen prefab from your library"),
    )

    def __init__(self, hub: Controllers) -> None:
        super().__init__(hub)
        self._library = None
        self._armed = None
        self._angle = 0.0

    def attached(self) -> None:
        objects = self.hub.objects
        objects.transients_cleared.connect(self._transients_cleared)
        objects.changed.connect(self._objects_changed)
        self.session.document_replaced.connect(self._replaced)

    # -- the library ------------------------------------------------------

    @property
    def library(self) -> prefabs.Library:
        """The user's library as last read; read now when nothing read it
        yet (the window reads it at idle after it shows)."""
        if self._library is None:
            self._library, messages = prefabs.load()
            for message in messages:
                self.report("warning", message)
        return self._library

    def known_library(self) -> prefabs.Library:
        """The library as last read, without reading it: availability runs
        inside clicks and refreshes. Unread, it is an empty writable one
        (every write re-reads the file and refuses an unreadable one)."""
        return self._library if self._library is not None else prefabs.Library()

    def reload(self) -> None:
        """Read the library again; notify only when it differs from the one
        shown (the window reads it at idle after it shows)."""
        before = self.known_library()
        self._library, messages = prefabs.load()
        for message in messages:
            self.report("warning", message)
        if self._library != before:
            self.library_changed.emit()
            self.notify()

    def shown(self, *, load: bool = True) -> tuple[prefabs.Prefab, ...]:
        """The starters, then the user's prefabs (``load=False``: as last
        read, without reading the file)."""
        library = self.library if load else self.known_library()
        return (*prefabs.STARTERS, *library.prefabs)

    def find(self, name: str | None) -> Prefab | None:
        return next((p for p in self.shown(load=False) if p.name == name), None)

    def current(self) -> Prefab | None:
        return self.find(self.get("prefab"))

    def arm_reason(self, prefab: Prefab | None = None) -> tuple[bool, str]:
        """(ok, reason) for placing ``prefab`` (default: the current one)."""
        if prefab is None:
            return _arm_reason(self)
        doc = self.session.map_document
        if doc is not None and prefab.kind != getattr(doc, "kind", prefab.kind):
            return False, f"{prefab.name} was saved from a {prefab.kind} map"
        return True, ""

    def notify(self) -> None:
        self.availability_changed.emit()
        if hasattr(self.hub, "notify_actions"):
            self.hub.notify_actions()

    def _write(self, change: Callable[..., Any]) -> bool:
        """Apply ``change(library) -> library`` to the file as it is now and
        save, under the library's lock (prefabs.update). Returns False
        (reported) when the file cannot be written."""
        try:
            updated = prefabs.update(change)
        except prefabs.LibraryReadOnly as exc:
            self._library, _ = prefabs.load()
            self.report("warning", str(exc))
            self.library_changed.emit()
            self.notify()
            return False
        except OSError as exc:
            self.report("warning", f"The prefab library was not saved: {exc}")
            return False
        if updated is None:
            return False
        self._library = updated
        self.library_changed.emit()
        self.notify()
        return True

    def _ask_name(self, title: str, default: str = ""):
        name = self.prompts.text(title, "Name", default)
        if name is None or not name.strip():
            return None
        name = name.strip()
        if any(p.name == name for p in prefabs.STARTERS):
            self.report("warning", STARTER_NAME)
            return None
        return name

    def save_selection(self, name: str | None = None) -> bool:
        state = _save(self)
        if not state.enabled:
            self.report("warning", state.reason)
            return False
        doc = self.session.map_document
        objects = self.hub.objects
        provider = objects.provider
        ids = tuple(objects.selected_ids())
        rows = []
        try:
            for oid in ids:
                obj = doc.object(oid)
                type_name = provider.type_name(obj) if provider is not None else None
                if not type_name or type_name.startswith("0x"):
                    self.report("warning", f"OBJECTID {oid}: its type has no name in this catalogue")
                    return False
                carried = doc.carried_values(oid)
                ground = (float(_ground(doc, np.array([obj.position[0]]), np.array([obj.position[1]]))[0])
                          if doc.kind == "land" else None)
                rows.append((type_name, tuple(float(v) for v in obj.position),
                             tuple(float(v) for v in obj.rotation), ground, obj.has_team_entry, carried.raw,
                             carried.marker_hint, carried.starting_object))
        except kernel.WriteRefusal as exc:
            self.report("warning", f"Prefab not saved: {kernel.error_message(exc)}")
            return False
        name = self._ask_name("Save prefab") if name is None else name
        if name is None:
            return False
        if any(p.name == name for p in prefabs.STARTERS):
            self.report("warning", STARTER_NAME)
            return False
        replacing = any(p.name == name for p in prefabs.load()[0].prefabs)
        if replacing:
            answer = self.prompts.ask("Save prefab", f"Replace the prefab {name}?", buttons=("Replace", "Cancel"),
                                      default="Cancel")
            if answer != "Replace":
                return False
        prefab = prefabs.capture(name, doc.kind, rows)
        thumbnail = getattr(self.host, "prefab_thumbnail", None)
        if thumbnail is not None:
            from dataclasses import replace
            prefab = replace(prefab, thumbnail=thumbnail(ids))
        conflict = []

        def add(library: Library) -> Library | None:
            # Checked again under the lock: another window may have saved
            # this name since the question (never replaced unasked).
            if not replacing and any(p.name == name for p in library.prefabs):
                conflict.append(f"A prefab named {name} was saved meanwhile; choose another name")
                return None
            return prefabs.with_prefab(library, prefab)
        if not self._write(add):
            for text in conflict:
                self.report("warning", text)
            return False
        self.set("prefab", name)
        self.report("info", f"Saved prefab {name} ({len(rows)} objects)")
        return True

    def rename(self) -> bool:
        state = _user_prefab(self)
        if not state.enabled:
            self.report("warning", state.reason)
            return False
        old = self.get("prefab")
        name = self._ask_name("Rename prefab", old)
        if name is None or name == old:
            return False
        if any(p.name == name for p in prefabs.load()[0].prefabs):
            self.report("warning", f"A prefab named {name} exists")
            return False
        conflict = []

        def rename(library):
            # Checked again under the lock: another window may have saved
            # this name, or removed the prefab, since the question.
            if any(p.name == name for p in library.prefabs):
                conflict.append(f"A prefab named {name} exists")
            elif not any(p.name == old for p in library.prefabs):
                conflict.append(f"The prefab {old} is no longer in the library")
            return None if conflict else prefabs.renamed(library, old, name)
        if not self._write(rename):
            for text in conflict:
                self.report("warning", text)
            return False
        self.set("prefab", name)
        self.report("info", f"Renamed prefab {old} to {name}")
        return True

    def delete(self) -> bool:
        state = _user_prefab(self)
        if not state.enabled:
            self.report("warning", state.reason)
            return False
        name = self.get("prefab")
        if self.prompts.ask("Delete prefab", f"Delete the prefab {name}?", buttons=("Delete", "Cancel"),
                            default="Cancel") != "Delete":
            return False
        if not self._write(lambda library: prefabs.without_prefab(library, name)):
            return False
        if self._armed is not None and self._armed.prefab.name == name:
            self.disarm()
        self.set("prefab", None)
        self.report("info", f"Deleted prefab {name}")
        return True

    # -- arming -------------------------------------------------------------

    def armed(self) -> bool:
        return self._armed is not None

    def armed_crcs(self) -> tuple:
        return tuple(dict.fromkeys(self._armed.crcs)) if self._armed is not None else ()

    def arm(self, name: str | None = None) -> bool:
        if name is not None:
            self.set("prefab", name)
        ok, reason = _arm_reason(self)
        if not ok:
            self.report("warning", reason)
            return False
        prefab = self.current()
        provider = self.hub.objects.provider
        by_name = {}
        for choice in provider.choices():
            by_name.setdefault(choice.name.upper(), choice)
        resolved, missing = {}, []
        for type_name in prefab.types:
            choice = choice_for(provider, type_name, by_name)
            try:
                if choice is None:
                    raise KeyError(type_name)
                provider.resolve(choice)
            except (kernel.WriteRefusal, KeyError, ValueError):
                missing.append(type_name)
                continue
            resolved[type_name] = choice
        kept = [o for o in prefab.objects if o.type_name in resolved]
        if not kept:
            text = f"None of {prefab.name}'s types are in this catalogue"
            self.prompts.warn("Place prefab", text)
            self.report("warning", text)
            return False
        if missing:
            k = len(prefab.objects) - len(kept)
            text = (f"{prefab.name} uses types this catalogue lacks: {', '.join(missing)} "
                    f"({k} of {len(prefab.objects)} objects). Skip them, or cancel?")
            if self.prompts.ask("Place prefab", text, buttons=("Skip", "Cancel"), default="Cancel") != "Skip":
                return False
        kernel.import_kernel_module("ted_populate")
        choices = tuple(resolved[o.type_name] for o in kept)
        crcs = tuple(c.type_crc if c.type_crc is not None else crc32(c.name.upper().encode("ascii")) & 0xffffffff
                     for c in choices)
        armed = _Armed(prefab, choices, crcs,
                       np.array([(o.x, o.y) for o in kept], dtype=np.float64).reshape(-1, 2),
                       np.array([o.z for o in kept], dtype=np.float64),
                       tuple(tuple(o.rotation) for o in kept),
                       np.array([o.rotation[2] for o in kept], dtype=np.float64),
                       tuple(o.team_entry for o in kept),
                       tuple(_carried(o) for o in kept), len(prefab.objects) - len(kept),
                       _catalogue(provider))
        objects = self.hub.objects
        if objects.get("mode") != "Place":
            objects.set("mode", "Place")     # its cancel_transients runs before the prefab is armed
        self._armed, self._angle = armed, 0.0
        self.armed_changed.emit(True)
        self.notify()
        self.report("info", f"Placing {prefab.name}: click the map; R turns it 15°, Shift+R 90°, Esc stops")
        return True

    def disarm(self, reason=None) -> bool:
        if self._armed is None:
            return False
        self._armed = None
        self._angle = 0.0
        if reason:
            self.report("info", reason)
        self.armed_changed.emit(False)
        self.notify()
        return True

    def rotate_ghost(self, delta: float) -> bool:
        if self._armed is None:
            return False
        self._angle = (self._angle + delta) % 360.0
        self.armed_changed.emit(True)
        return True

    def rotate_quarter(self) -> bool:
        # Shift+R is one window shortcut; the Stamp tool borrows it for a quarter turn.
        if self.hub.tool() == STAMP_TOOL:
            return bool(self.hub.registry.run("shape.stamp_turn_quarter"))
        return self.rotate_ghost(PREFAB_QUARTER_TURN_DEG)

    def catalogue_changed(self) -> None:
        armed = self._armed
        if armed is None:
            return
        now = _catalogue(self.hub.objects.provider)
        if len(now) != len(armed.catalogue) or any(a is not b for a, b in zip(now, armed.catalogue)):
            self.disarm(CATALOGUE_CHANGED)

    def _transients_cleared(self) -> None:
        self.disarm()

    def _objects_changed(self, name: str) -> None:
        if name == "placement_type" or (name == "mode" and self.hub.objects.get("mode") != "Place"):
            self.disarm()

    def _replaced(self, kind: str, _document: CinematicDocument | MapDocument | ReplayDocument | None) -> None:
        if kind == "map":
            self.disarm()

    # -- the ghost and placing ----------------------------------------------

    def _layout(self, point: tuple[float, float, float]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Each kept object's (x, y, z offset or z, heading) at ``point``."""
        armed = self._armed
        theta = math.radians(self._angle)
        c, s = math.cos(theta), math.sin(theta)
        rel = armed.rel
        xs = rel[:, 0] * c - rel[:, 1] * s + point[0]
        ys = rel[:, 0] * s + rel[:, 1] * c + point[1]
        headings = (armed.headings + self._angle) % 360.0
        return xs, ys, headings

    def _images(self, xs: np.ndarray, ys: np.ndarray, headings: np.ndarray) -> list:
        """The live-mirror images, one ``seen`` set for the whole prefab:
        (source index, x, y, heading)."""
        from .. import symmetry
        objects = self.hub.objects
        # Every original first: an image on any object of the prefab is skipped.
        seen = {symmetry.position_key(float(x), float(y)) for x, y in zip(xs, ys)}
        result = []
        for n, choice in enumerate(self._armed.choices):
            images, _note = objects.mirror_images([(float(xs[n]), float(ys[n]))], float(headings[n]), choice, seen)
            result.extend((n, ix, iy, h) for ix, iy, h in images)
        return result

    def ghost(self, point: tuple[float, float, float] | None) -> tuple[tuple[tuple, ...], tuple]:
        """``(ghosts, images)`` at ``point``, each ``(crc, (x, y, z),
        heading)``; ``((), ())`` when nothing is armed."""
        armed, doc = self._armed, self.session.map_document
        if armed is None or doc is None or point is None:
            return (), ()
        xs, ys, headings = self._layout(point)
        land = doc.kind == "land"
        zs = _ground(doc, xs, ys) + armed.z if land else armed.z + float(point[2])
        ghosts = tuple((crc, (float(x), float(y), float(z)), float(h))
                       for crc, x, y, z, h in zip(armed.crcs, xs, ys, zs, headings))
        images = self._images(xs, ys, headings)
        if images:
            ix = np.array([i[1] for i in images]); iy = np.array([i[2] for i in images])
            offsets = armed.z[[i[0] for i in images]]
            izs = _ground(doc, ix, iy) + offsets if land else offsets + float(point[2])
            images = tuple((armed.crcs[n], (float(x), float(y), float(z)), float(h))
                           for (n, x, y, h), z in zip(images, izs))
        return ghosts, tuple(images)

    def place_at(self, point: tuple[float, float, float] | None) -> tuple[int, ...] | None:
        armed, doc = self._armed, self.session.map_document
        if armed is None or doc is None or point is None:
            return None
        xs, ys, headings = self._layout(point)
        land = doc.kind == "land"

        def z_of(n: int) -> float:
            return float(armed.z[n]) if land else float(armed.z[n] + point[2])

        placements = [PrefabPlacement(armed.choices[n], float(xs[n]), float(ys[n]), z_of(n),
                                      (*armed.rotations[n][:2], float(headings[n])), armed.team_entries[n],
                                      armed.carried[n]) for n in range(len(armed.choices))]
        placements += [PrefabPlacement(armed.choices[n], float(x), float(y), z_of(n),
                                       (*armed.rotations[n][:2], float(h)), armed.team_entries[n],
                                       armed.carried[n]) for n, x, y, h in self._images(xs, ys, headings)]
        objects = self.hub.objects
        try:
            result = doc.place_prefab(objects.provider, placements)
        except Exception as exc:
            self.report("warning", f"Prefab not placed: {kernel.error_message(exc)}")
            self.notify()
            return None
        objects.select(result.ids)
        text = f"Placed {armed.prefab.name}: {len(result.ids)} objects"
        if result.off_map:
            text += f"; {result.off_map} off the map skipped"
        if result.dropped:
            text += "; not carried: " + ", ".join(f"{label} ({count})" for label, count in result.dropped.items())
        if armed.skipped:
            text += f"; {armed.skipped} skipped (missing types)"
        if any(not objects.visible(oid) or not objects.pickable(oid) for oid in result.ids):
            text += IN_LAYER
        self.report("info", text)
        return result.ids


def choice_for(provider: TemplateProvider, name: str, by_name: dict) -> TemplateChoice | None:
    """The choice placing ``name``: the XML's with the game XML, else the
    map's own type of that name, else the template index's (``by_name``:
    the provider's choices by upper-case name). Place prefab and the object
    table import share it."""
    from ..templates import TemplateChoice
    if getattr(provider, "xml", None) is not None:
        return TemplateChoice(name, "xml")
    return by_name.get(name.upper())


def _ground(doc: MapDocument, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    """World ground heights under (xs, ys): the sampled raw heights times
    the height scale, never a whole-plane conversion."""
    from ..terrain import sample_heights
    return sample_heights(doc.heights, xs, ys) * doc.height_scale


def _carried(o: PrefabObject) -> Carried:
    from ..document import Carried
    return Carried(tuple(o.fields), o.marker_hint, o.starting_object)
