"""Import and export (Phase 8 X7): height maps, masks, the brush image,
object tables and regions from another map.

Every import runs the same steps: the file dialog, a background read, the
options dialog (the last cancel point), a background plan, then the commit
on the GUI thread through an existing write path. Each background step
carries a ``Request``; its result or failure applies only while it is the
latest request of its import, for the same document and game, with no
stroke open and (for a plan) the map unchanged since the options were
read. A stale result or failure is dropped silently; a map changed under a
plan is dropped with ``CHANGED``.

Exports copy what they write on the GUI thread at the command, then encode
and write in the background through ``user_library.atomic_write_bytes``.
"""

from __future__ import annotations

from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any
from collections.abc import Callable

import numpy as np

from .. import (brushes, grey_images, kernel, masking, object_table, raster_import, region_import, shaping,
               user_library)
from ..document import IMPORT_REGION
from .base import ToolController
from .requests import Request
from .schema import Applicability, Command

if TYPE_CHECKING:
    from . import Controllers
    from ..cinematic import CinematicDocument
    from ..document import MapDocument
    from ..grey_images import GreyImage, ImageRefused
    from ..object_table import ObjectRow, TableRefused
    from ..raster_import import HeightImportOptions, MaskImportOptions
    from ..region_import import RegionOptions, RegionRefused, SourceMap
    from ..replay import ReplayDocument

CHANGED = "The map changed while the import was prepared; import again"
STROKE = "Finish the stroke first, then import again"
EDITABLE_LAND = "Open an editable land map"
SIDECAR_SUFFIX = ".tededit.json"
HEIGHT_SUFFIXES = {"png": (".png",), "r16": (".r16", ".raw")}
HEIGHT_FILTERS = {"png": "PNG images (*.png)", "r16": "R16 height maps (*.r16 *.raw)"}
HEIGHT_TITLES = {"png": "Export height map as 16-bit PNG", "r16": "Export height map as R16"}
OBJECTS_LABEL = "Import objects"
OBJECT_FILTER = "Object tables (*.csv *.json)"
REGION_LABEL = IMPORT_REGION


def editable_land(document: MapDocument | None) -> bool:
    return (document is not None and document.editable and document.kind == "land"
            and document.heights is not None)


def _editable_land(c: TransferController) -> Applicability:
    return Applicability.when(editable_land(c.map_document), EDITABLE_LAND)


def _readable_heights(document: MapDocument | None) -> bool:
    return (document is not None and getattr(document, "kind", None) == "land"
            and getattr(document, "heights", None) is not None
            and not (getattr(document, "errors", None) or {}).get("height"))


def _heights_readable(c: TransferController) -> Applicability:
    return Applicability.when(_readable_heights(c.map_document), "Open a land map with readable heights")


def _objects_editable(c: TransferController) -> Applicability:
    document = c.map_document
    return Applicability.when(document is not None and getattr(document, "objects_editable", False),
                              "Open a map whose objects can be edited")


def _objects_exportable(c: TransferController) -> Applicability:
    document = c.map_document
    return Applicability.when(document is not None and bool(getattr(document, "objects", ())), "Open a map with objects")


def _selection_exportable(c: TransferController) -> Applicability:
    state = _objects_exportable(c)
    if not state.enabled:
        return state
    return Applicability.when(bool(c.hub.objects.selected_ids()), "Select the objects to export first")


def _crc_name(name: str):
    """The CRC a ``0x%08X`` type name stands for, else None."""
    if len(name) == 10 and name[:2] in ("0x", "0X"):
        try:
            return int(name[2:], 16)
        except ValueError:
            return None
    return None


def _same_file(a: Path, b: Path) -> bool:
    try:
        return Path(a).resolve() == Path(b).resolve()
    except OSError:
        return False


def suffix_refusal(path, suffixes) -> str:
    """Why ``path`` cannot be written as this format ("" when it can): a
    name must already end with one of ``suffixes`` (never appended after the
    dialog), and never names a sidecar."""
    name = Path(path).name.lower()
    if name.endswith(SIDECAR_SUFFIX):
        return f"{Path(path).name} is a map's sidecar name; choose another name"
    if not name.endswith(tuple(suffixes)):
        return f"The file name must end with {' or '.join(suffixes)}"
    return ""


class _Import:
    """One import's state across its steps (captured before any dialog)."""

    def __init__(self, path: str, options=None, polygon=None) -> None:
        self.path, self.options, self.polygon = Path(path), options, polygon


class TransferController(ToolController):
    id = "transfer"
    title = "Import and export"
    attribute = "transfer"
    rail = None

    COMMANDS = (
        Command("transfer.import_heights", "Height map (16-bit PNG or R16)...", "import_heights",
                availability=_editable_land,
                tooltip="Import a 16-bit or 8-bit greyscale PNG or an R16 file into the whole map or the "
                        "pending Plateau polygon, mapped to the Min and Max you type"),
        Command("transfer.import_mask", "Texture or passability mask...", "import_mask",
                availability=_editable_land,
                tooltip="Import a greyscale PNG stretched to the map and thresholded to a texture slot or a "
                        "passability code (through the polygon-fill write)"),
        Command("transfer.import_region", "Region from another map...", "import_region",
                availability=_editable_land,
                tooltip="Copy a rectangle of another land map's heights, texture slots (matched by name), "
                        "passability and objects (new ids) into this map as one undo entry"),
        Command("transfer.export_heights_png", "Height map as 16-bit PNG...", "export_heights_png",
                availability=_heights_readable,
                tooltip="Write the heights as a 16-bit greyscale PNG; the status gives the Min and Max "
                        "that restore them"),
        Command("transfer.export_heights_r16", "Height map as R16...", "export_heights_r16",
                availability=_heights_readable,
                tooltip="Write the heights as little-endian 16-bit R16; the status gives the Min and Max "
                        "that restore them"),
        Command("transfer.import_objects", "Objects (CSV or JSON)...", "import_objects",
                availability=_objects_editable,
                tooltip="Place the rows of a CSV or JSON object table as one undo entry with new ids; "
                        "rows that cannot be placed are listed by line first"),
        Command("transfer.export_selected_objects", "Selected objects (CSV or JSON)...", "export_selected_objects",
                availability=_selection_exportable,
                tooltip="Write the selected objects as a CSV or JSON object table"),
        Command("transfer.export_all_objects", "All objects (CSV or JSON)...", "export_all_objects",
                availability=_objects_exportable,
                tooltip="Write every object, hidden and locked ones included, as a CSV or JSON object table"),
    )

    def __init__(self, hub: Controllers) -> None:
        super().__init__(hub)
        self._serial = 0
        self._latest = {}            # import kind -> its latest Request
        # The host holds deliveries weakly: every started request is held here
        # until it is delivered, so each result reaches its handler once (an
        # export always reports; a stale import is judged stale there).
        self._running = set()
        self.remembered = {}         # dialog name -> its last values, for the session (never QSettings)

    def attached(self) -> None:
        self.session.document_replaced.connect(self._document_replaced)

    def _document_replaced(self, kind: str, _document: CinematicDocument | MapDocument | ReplayDocument | None) -> None:
        if kind == "map":
            self._forget_documents()

    def game_changed(self) -> None:
        """A game or profile switch: every request read under the old game is stale."""
        self._forget_documents()

    def _forget_documents(self) -> None:
        """Every request that read a document is stale; the brush image and
        the exports (no document) are not."""
        self._latest = {kind: request for kind, request in self._latest.items() if request.document is None}

    # -- requests ----------------------------------------------------------

    def _generation(self) -> int:
        return getattr(self.host, "game_generation", 0)

    def _inputs(self, document: MapDocument) -> tuple[int, int, int]:
        """A step's inputs: the document, the game and the revision it reads.
        Every step of an import is judged against them, so an edit at any
        point (during a read, a dialog, a plan) refuses with CHANGED."""
        return (id(document), self._generation(), document.revision)

    def _start(self, kind: str, step: str, operation: Callable[..., Any], *, handler: Callable[..., Any],
               document: MapDocument, inputs: tuple[int, int, int]) -> Request:
        """Run ``operation`` on the host's pool (at once without a host) as
        the latest request of import ``kind``: a new step or a new import of
        the same kind supersedes every earlier one."""
        self._serial += 1
        request = Request(partial(self._delivered, handler), self._serial, document, inputs)
        self._latest[kind] = request
        self._running.add(request)
        runner = getattr(self.host, "run_background", None)
        if callable(runner):
            runner(f"transfer.{kind}_{step}", operation, request.deliver)
        else:
            try:
                result = operation()
            except Exception as exc:
                result = exc
            request.deliver(result)
        return request

    def _delivered(self, handler: Callable[..., Any], result, request: Request) -> bool:
        self._running.discard(request)
        return handler(result, request)

    def _judge(self, request: Request, kind: str) -> str | None:
        """None when ``request`` may apply now; "" when it is stale (dropped
        silently); otherwise the reason it is refused."""
        if self._latest.get(kind) is not request:
            return ""
        document = request.document
        if document is None:
            return None
        if document is not self.session.map_document or request.inputs[1] != self._generation():
            return ""
        if document.history.stroke is not None:
            return STROKE
        if document.revision != request.inputs[2]:
            return CHANGED
        return None

    def _fresh(self, request, kind) -> bool:
        return self._judge(request, kind) is None

    def _admit(self, request: Request, kind: str, result, label: str) -> bool:
        """True when a delivered ``result`` may be used. A result and a
        failure follow one rule: a stale request is dropped silently, a
        refused one (stroke, map changed) reports the refusal, and only a
        fresh request's failure is reported as such."""
        reason = self._judge(request, kind)
        if reason == "":
            return False
        if reason:
            self._refused(label, reason)
            return False
        if isinstance(result, Exception):
            self.report("error", f"{label}: {kernel.error_message(result)}")
            return False
        return True

    def _refused(self, label: str, reason: str) -> None:
        self.report("warning", reason if reason == CHANGED else f"{label}: {reason}")

    def _recheck(self, request: Request, kind: str, label: str) -> bool:
        """After a modal step: still the latest, the same document and game,
        no stroke, and the map at the revision the request read."""
        reason = self._judge(request, kind)
        if reason:
            self._refused(label, reason)
        return reason is None

    def _dialog(self, name: str, *args: object) -> HeightImportOptions | MaskImportOptions | RegionOptions | None:
        method = getattr(self.host, name, None)
        return method(*args) if callable(method) else None

    def _import_target(self, label: str) -> MapDocument | None:
        """The session map when it can take an import, else None (reported)."""
        document = self.session.map_document
        if not editable_land(document):
            self.report("warning", f"{label}: {EDITABLE_LAND}")
            return None
        if document.history.stroke is not None:
            self.report("warning", f"{label}: {STROKE}")
            return None
        return document

    def _choose(self, document: MapDocument, path, title: str, pattern: str, *, save: bool = False) -> str:
        """The path from the argument or the file dialog; "" when cancelled or
        when the map was replaced while the dialog was open."""
        if not path:
            chooser = self.prompts.choose_save if save else self.prompts.choose_open
            path = chooser(title, "", pattern)
        if not path or self.session.map_document is not document:
            return ""
        return str(path)

    # -- height maps -------------------------------------------------------

    def import_heights(self, path=None, options=None) -> bool:
        label = raster_import.HEIGHT_LABEL
        document = self._import_target(label)
        if document is None:
            return False
        polygon = self.hub.height.pending_plateau()       # before any dialog takes the focus
        inputs = self._inputs(document)      # before the chooser: an edit while it is open refuses the read
        path = self._choose(document, path, "Import height map", "Height maps (*.png *.r16 *.raw)")
        if not path:
            return False
        job = _Import(path, options, polygon)
        self._start("heights", "read", partial(grey_images.read_heightfile, job.path),
                    handler=partial(self._heights_read, job), document=document,
                    inputs=inputs)
        return True

    def _heights_read(self, job: _Import, result: GreyImage | ImageRefused, request: Request) -> bool:
        label = raster_import.HEIGHT_LABEL
        if not self._admit(request, "heights", result, label):
            return False
        document = request.document
        if isinstance(result, grey_images.R16Samples):
            values, kind, bits = result.samples, "r16", 16
            side = result.square_side() or 0
            width = height = side
        else:
            values, kind, bits = result.values, "png", result.bits
            height, width = result.values.shape
        low, high = raster_import.sample_range(values)
        map_min, map_max = (float(v) for v in document.height_range())
        info = raster_import.HeightImportInfo(job.path.name, kind, width, height, bits, low, high,
                                              int(values.size), map_min, map_max, job.polygon)
        options = job.options if job.options is not None else self._dialog("height_import_dialog", info)
        if options is None or not self._recheck(request, "heights", label):
            return False
        polygon = None
        if options.target == "Plateau polygon":
            if job.polygon is None:
                self.report("warning", f"{label}: {raster_import.NO_POLYGON}")
                return False
            polygon = job.polygon
        elif options.target != "Whole map":
            self.report("warning", f"{label}: unknown target {options.target!r}")
            return False
        shape, scale = document.heights.shape, document.height_scale

        def plan():
            image = result if isinstance(result, grey_images.GreyImage) else \
                grey_images.shape_r16(result, options.r16_width)
            return raster_import.height_plan(image, shape, hmin=float(options.hmin), hmax=float(options.hmax),
                                             scale=scale, polygon=polygon)

        self._start("heights", "plan", plan, handler=partial(self._heights_planned, job), document=document,
                    inputs=self._inputs(document))
        return True

    def _heights_planned(self, job, plan, request) -> bool:
        label = raster_import.HEIGHT_LABEL
        if not self._admit(request, "heights", plan, label):
            return False
        document = request.document
        new, count = raster_import.height_write(document, plan, self.hub.height.filters())
        if not count:
            self.report("info", f"{label}: nothing to change (protected or masked vertices kept)")
            return False
        try:
            self.hub.pending_window = ((plan.rows, plan.cols), "heights")
            document.apply_shape(plan.rows, plan.cols, new, label=label, offsets=document.ground_offsets())
        except Exception as exc:
            self.report("error", f"{label} refused: {kernel.error_message(exc)}")
            return False
        finally:
            self.hub.pending_window = None
        self.report("info", f"Imported {job.path.name}: {count} vertices changed")
        return True

    def export_heights_png(self, path=None):
        return self.export_heights("png", path)

    def export_heights_r16(self, path=None):
        return self.export_heights("r16", path)

    def export_heights(self, fmt, path=None) -> bool:
        title = HEIGHT_TITLES[fmt]
        document = self.session.map_document
        if not _readable_heights(document):
            self.report("warning", f"{title}: open a land map with readable heights")
            return False
        if document.history.stroke is not None:
            self.report("warning", f"{title}: finish the stroke first")
            return False
        # The map is read before the save dialog: what is exported is the map
        # at the command, whatever lands while the dialog is open.
        heights, scale = document.heights.copy(), document.height_scale
        path = self._choose(document, path, title, HEIGHT_FILTERS[fmt], save=True)
        if not path:
            return False
        refusal = suffix_refusal(path, HEIGHT_SUFFIXES[fmt])
        if refusal or document.history.stroke is not None:
            self.report("warning", f"{title}: {refusal or 'finish the stroke first'}; nothing was written")
            return False
        target = Path(path)

        def write():
            samples, low, high = raster_import.export_samples(heights, scale)
            data = grey_images.encode_png16(samples) if fmt == "png" else grey_images.encode_r16(samples)
            user_library.atomic_write_bytes(target, data)
            return samples.shape, low, high

        self._start("export_heights", "write", write, handler=partial(self._heights_exported, target, title),
                    document=None, inputs=None)
        return True

    def _heights_exported(self, target, title: str, result, _request) -> bool:
        # The file was written (or not) in the worker: always say which.
        if isinstance(result, Exception):
            self.report("error", f"{title}: {kernel.error_message(result)}; nothing was written")
            return False
        (rows, cols), low, high = result
        self.report("info", f"Height map exported: {target.name} ({cols} × {rows}); "
                            f"Min {raster_import.world_text(low)}, Max {raster_import.world_text(high)}: "
                            "import with these to restore the heights")
        return True

    # -- masks -------------------------------------------------------------

    def import_mask(self, path=None, options=None) -> bool:
        label = "Import mask"
        document = self._import_target(label)
        if document is None:
            return False
        inputs = self._inputs(document)      # before the chooser: an edit while it is open refuses the read
        path = self._choose(document, path, "Import texture or passability mask", "PNG images (*.png)")
        if not path:
            return False
        job = _Import(path, options)
        self._start("mask", "read", partial(grey_images.read_png, job.path),
                    handler=partial(self._mask_read, job), document=document, inputs=inputs)
        return True

    def _mask_read(self, job: _Import, image: GreyImage | ImageRefused, request: Request) -> bool:
        label = "Import mask"
        if not self._admit(request, "mask", image, label):
            return False
        document = request.document
        options = job.options if job.options is not None else self._dialog("mask_import_dialog", image)
        if options is None or not self._recheck(request, "mask", label):
            return False
        if options.plane not in raster_import.MASK_PLANES:
            self.report("warning", f"{label}: unknown plane {options.plane!r}")
            return False
        shape, threshold = document.heights.shape, options.threshold
        self._start("mask", "plan", partial(raster_import.mask_plan, image, shape, threshold),
                    handler=partial(self._mask_planned, job, options), document=document,
                    inputs=self._inputs(document))
        return True

    def _mask_planned(self, job: _Import, options: MaskImportOptions, inside: np.ndarray, request: Request) -> bool:
        plane, label = raster_import.MASK_PLANES[options.plane]
        if not self._admit(request, "mask", inside, label):
            return False
        document = request.document
        family = options.plane
        if family == "texture" and self.hub.texture.refuse_locked(options.value):
            return False
        rows, cols = slice(0, inside.shape[0]), slice(0, inside.shape[1])
        window = shaping.Window(rows, cols, inside.astype(np.float32), np.zeros(inside.shape))
        window = masking.apply_to_window(document, window, self.hub.by_id(family).filters())
        try:
            self.hub.pending_window = ((rows, cols), plane)
            changed = brushes.fill_window(document, window, plane, options.value, label=label)
        except Exception as exc:
            self.report("error", f"{label} refused: {kernel.error_message(exc)}")
            return False
        finally:
            self.hub.pending_window = None
        if not changed:
            self.report("info", f"{label}: nothing to change (protected or masked vertices kept)")
            return False
        self.report("info", f"{label}: {job.path.name} set {changed} vertices")
        return True

    # -- object tables -----------------------------------------------------

    def import_objects(self, path=None):
        """Place an object table's rows as one entry with new ids (P8 X7).
        Returns the new ids (None when nothing was placed; with a background
        host, None at once and the ids at delivery)."""
        label = OBJECTS_LABEL
        document = self.session.map_document
        if document is None or not document.objects_editable:
            self.report("warning", f"{label}: open a map whose objects can be edited")
            return None
        if document.history.stroke is not None:
            self.report("warning", f"{label}: {STROKE}")
            return None
        inputs = self._inputs(document)      # before the chooser: an edit while it is open refuses the read
        path = self._choose(document, path, label, OBJECT_FILTER)
        if not path:
            return None
        job, placed = _Import(path), []
        self._start("objects", "read", partial(object_table.read_table, job.path, document.kind),
                    handler=partial(self._objects_read, job, placed), document=document,
                    inputs=inputs)
        return placed[0] if placed else None

    def _objects_read(self, job: _Import, placed: list, result: TableRefused | tuple[tuple[ObjectRow, ...], tuple],
                      request: Request) -> bool:
        label = OBJECTS_LABEL
        if not self._admit(request, "objects", result, label):
            return False
        document = request.document
        rows, problems = result
        where = "line" if job.path.suffix.lower() == ".csv" else "object"
        placements, bad = self._placements(document, rows, where)
        problems = sorted((*problems, *bad), key=lambda problem: problem.line)
        total = len(placements) + len(problems)
        if not placements:
            text = (f"{job.path.name} has no rows" if not total else
                    f"None of the {total} rows can be placed: " + _listed(problems))
            self.prompts.warn(label, text)
            self.report("warning", f"{label}: {text}")
            return False
        if problems:
            text = (f"{len(problems)} of {total} rows cannot be placed: {_listed(problems)}. "
                    f"Place the other {len(placements)}, or cancel?")
            if self.prompts.ask(label, text, buttons=("Place", "Cancel"), default="Cancel") != "Place":
                return False
            if not self._recheck(request, "objects", label):
                return False
        objects = self.hub.objects
        try:
            result = document.place_prefab(objects.provider, placements, label=label, absolute_z=True)
        except Exception as exc:
            self.report("error", f"{label} refused: {kernel.error_message(exc)}")
            return False
        from .prefabs import IN_LAYER
        objects.select(result.ids)
        text = f"Imported {len(result.ids)} objects (new ids)"
        if result.dropped:
            text += "; not carried: " + ", ".join(f"{name} ({count})" for name, count in result.dropped.items())
        if any(not objects.visible(oid) or not objects.pickable(oid) for oid in result.ids):
            text += IN_LAYER
        self.report("info", text)
        placed.append(result.ids)
        return True

    def _placements(self, document, rows, where):
        """Each row's PrefabPlacement, or a RowProblem naming its line: the
        type resolved by the prefab rule (a ``0x`` CRC name only to this
        map's own type, never the XML), and x, y, z and the angles rounded
        to binary32 and kept inside the map (never clamped, never snapped)."""
        from ..document import Carried, PrefabPlacement
        from ..templates import TemplateChoice
        from .prefabs import choice_for
        provider = self.hub.objects.provider
        by_name = {}
        for choice in provider.choices():
            by_name.setdefault(choice.name.upper(), choice)
        crcs = {obj.type_crc for obj in document.objects}
        resolved = {}

        def resolve(name: str):
            if name not in resolved:
                crc = _crc_name(name)
                if crc is not None:
                    choice = TemplateChoice(f"0x{crc:08X}", "map", crc) if crc in crcs else None
                else:
                    choice = choice_for(provider, name, by_name)
                try:
                    if choice is not None:
                        provider.resolve(choice)
                except (kernel.WriteRefusal, KeyError, ValueError):
                    choice = None
                resolved[name] = choice
            return resolved[name]

        xmin, xmax, ymin, ymax = document.placement_bounds()
        land = document.kind == "land"
        placements, problems = [], []
        for row in rows:
            choice = resolve(row.type)
            if choice is None:
                problems.append(object_table.RowProblem(row.line, f"{where} {row.line}: unknown type {row.type}"))
                continue
            x, y, angle_x, angle_y, heading = (float(np.float32(v)) for v in
                                               (row.x, row.y, row.angle_x, row.angle_y, row.heading))
            z = float(np.float32(row.z)) if row.z is not None else (None if land else 0.0)
            if not (xmin <= x <= xmax and ymin <= y <= ymax):
                problems.append(object_table.RowProblem(
                    row.line, f"{where} {row.line}: ({x:g}, {y:g}) is outside the map"))
                continue
            placements.append(PrefabPlacement(choice, x, y, z, (angle_x, angle_y, heading), row.team_entry,
                                              Carried(row.raw, row.marker_hint, row.starting_object)))
        return placements, problems

    def export_selected_objects(self, path=None):
        return self.export_objects("selection", path)

    def export_all_objects(self, path=None):
        return self.export_objects("all", path)

    def export_objects(self, scope, path=None) -> bool:
        """Write the selected (or every) object as a CSV or JSON table: the
        objects and the values read from the map's parse are taken on the
        GUI thread at the command (before the save dialog); the records are
        then built from those immutable objects, named, serialised and
        written atomically in the background."""
        title = "Export objects"
        document = self.session.map_document
        if document is None or not document.objects:
            self.report("warning", f"{title}: open a map with objects")
            return False
        if document.history.stroke is not None:
            self.report("warning", f"{title}: finish the stroke first")
            return False
        objects = self.hub.objects
        ids = (tuple(objects.selected_ids()) if scope == "selection"
               else tuple(obj.objectid for obj in document.objects))
        if not ids:
            self.report("warning", f"{title}: select the objects to export first")
            return False
        # The ids, objects, behaviours and names are read on the GUI thread
        # before the save dialog: one snapshot of the map at the command.
        try:
            snap = object_table.snapshot(document, ids)
        except Exception as exc:
            self.report("warning", f"{title}: {kernel.error_message(exc)}; nothing was written")
            return False
        names = region_import.type_names(objects.provider)    # copied; the CRCs are computed in the worker
        path = self._choose(document, path, title, OBJECT_FILTER, save=True)
        if not path:
            return False
        refusal = suffix_refusal(path, object_table.SUFFIXES)
        if refusal or document.history.stroke is not None:
            self.report("warning", f"{title}: {refusal or 'finish the stroke first'}; nothing was written")
            return False
        target, kind = Path(path), document.kind

        def write():
            records = object_table.records_from(snap, object_table.name_function(region_import.name_table(names)))
            text = (object_table.to_json(records, kind) if target.suffix.lower() == ".json"
                    else object_table.to_csv(records))
            user_library.atomic_write_bytes(target, text.encode("utf-8"))
            return len(records)

        self._start("export_objects", "write", write, handler=partial(self._objects_exported, target, title),
                    document=None, inputs=None)
        return True

    def _objects_exported(self, target, title: str, result, _request) -> bool:
        # The file was written (or not) in the worker: always say which.
        if isinstance(result, Exception):
            self.report("error", f"{title}: {kernel.error_message(result)}; nothing was written")
            return False
        self.report("info", f"Exported {result} objects to {target.name}")
        return True

    # -- a region of another map -------------------------------------------

    def import_region(self, path=None, options=None) -> bool:
        """Copy a rectangle of another land map into this one (P8 X7): the
        source read in the background, the options dialog, the plan in the
        background, the Skip-or-Cancel prompt for objects that cannot be
        cloned, then ``MapDocument.import_region`` as one entry."""
        label = REGION_LABEL
        document = self._import_target(label)
        if document is None:
            return False
        names = region_import.type_names(self.hub.objects.provider)    # copied before any dialog
        inputs = self._inputs(document)      # before the chooser: an edit while it is open refuses the read
        path = self._choose(document, path, "Import a region from another map", "Maps (*.ted)")
        if not path:
            return False
        job = _Import(path, options)
        own = document.path is not None and _same_file(job.path, document.path)
        self._start("region", "read", partial(region_import.read_source, job.path, names),
                    handler=partial(self._region_read, job, own), document=document,
                    inputs=inputs)
        return True

    def _region_read(self, job: _Import, own: bool, source: RegionRefused | SourceMap, request: Request) -> bool:
        label = REGION_LABEL
        if not self._admit(request, "region", source, label):
            return False
        document = request.document
        texture = self.hub.texture
        locked = frozenset(slot for slot in range(len(document.layer_names or ())) if texture.locked(slot))
        target = region_import.target_snapshot(document, locked)
        options = job.options if job.options is not None else self._dialog("region_import_dialog", source, target)
        if options is None or not self._recheck(request, "region", label):
            return False
        self._start("region", "plan", partial(region_import.plan_region, source, target, options),
                    handler=partial(self._region_planned, job, own), document=document,
                    inputs=self._inputs(document))
        return True

    def _region_planned(self, job, own, plan, request) -> bool:
        label = REGION_LABEL
        if not self._admit(request, "region", plan, label):
            return False
        document = request.document
        if plan.skipped:
            count = len(plan.skipped)
            listed = "; ".join(plan.skipped[:10]) + (f"; and {count - 10} more" if count > 10 else "")
            text = (f"{count} objects in the rectangle cannot be copied: {listed}. "
                    f"Skip them and import the rest, or cancel?")
            if self.prompts.ask(label, text, buttons=("Skip", "Cancel"), default="Cancel") != "Skip":
                return False
            if not self._recheck(request, "region", label):
                return False
        hub = self.hub
        filters = {"heights": hub.height.filters(), "layers": hub.texture.filters(),
                   "passability": hub.passability.filters()}
        try:
            result = document.import_region(plan, filters=filters, label=label)
        except Exception as exc:
            self.report("error", f"{label} refused: {kernel.error_message(exc)}")
            return False
        objects = hub.objects
        if result.ids:
            objects.select(result.ids)
        vertices = sum(result.changed.values())
        if not vertices and not result.ids and not result.names_added:
            self.report("info", f"{label}: nothing to change (protected or masked vertices kept)")
            return True
        text = (f"Imported a region of {job.path.name}{' from the saved file' if own else ''}: "
                f"{vertices} vertex values changed, {len(result.ids)} objects copied (new ids)")
        if result.names_added:
            text += "; texture slots named: " + ", ".join(f"{slot} {name}" for slot, name in result.names_added)
        if result.reseated:
            text += f"; {result.reseated} objects reseated"
        if any(not objects.visible(oid) or not objects.pickable(oid) for oid in result.ids):
            from .prefabs import IN_LAYER
            text += IN_LAYER
        self.report("info", text)
        return True


def _listed(problems, limit: int = 10):
    """The first ``limit`` problems, then how many more."""
    text = "; ".join(problem.text for problem in problems[:limit])
    if len(problems) > limit:
        text += f"; and {len(problems) - limit} more"
    return text
