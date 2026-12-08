# MapDocument's terrain edits: whole-map transforms, height maps, shapes, region import, paths, mirroring, plane
# writes and baked lighting. Does not own objects (document_objects.py) or the brushes (brushes.py).

import math
from collections.abc import Callable
from dataclasses import replace
from typing import TYPE_CHECKING
import numpy as np
from . import kernel, object_layers, protection, sidecar as sidecars, spline_groups
from .changes import FULL, plane_change
from .document import (APPLY_PATH, _bbox, IMPORT_REGION, _mean3, MirrorPlan, MirrorResult, PathPlan, PathResult,
                       RegionResult, RESET_SLOPES, TRANSFORM_IN_SCRIPT, _Unchanged, _union)
# Names tests patch, and names document.py defines below MapDocument, are read as
# document_module.NAME so patches reach this code and late names resolve at call time. Import document.py first.
from . import document as document_module

if TYPE_CHECKING:
    from .templates import TemplateProvider


class MapDocumentTerrain:
    """The terrain half of MapDocument; mixed into MapDocument, never used alone."""

    def _transform_sidecar(self, operation, opened):
        """(the sidecar after ``operation``, its messages, the protected
        vertices it changes as a callable count)."""
        old_shape, new_shape = (self.height, self.width), (opened.model.height, opened.model.width)
        kind = operation.kind
        moved, messages = sidecars.transform(
            self.sidecar, kind, dx=getattr(operation, "dx", 0) or 0, dy=getattr(operation, "dy", 0) or 0,
            angle=getattr(operation, "angle", 0.0) or 0.0, old_shape=old_shape, new_shape=new_shape)

        def count():
            parameter = ((operation.dx, operation.dy) if kind == "shift"
                         else operation.angle if kind == "rotate" else None)
            mask = protection.protected_mask(moved.protect, new_shape)
            source = protection.source_index(kind, parameter, old_shape, new_shape)
            old = {name: getattr(self, name) for name in protection.PLANES}
            new = {"heights": opened.heights, "layers": opened.model.layers,
                   "passability": opened.model.passability}
            # Protected vertices the new grid no longer holds (a shrinking
            # Resize, Rotate's corners) are changed too, even when their
            # region is dropped with them.
            removed = protection.removed_count(protection.protected_mask(self.sidecar.protect, old_shape),
                                               source)
            return protection.changed_count(mask, old, new, source) + removed
        return moved, messages, count

    def _apply_map_transform(self, operation: kernel.MapTransformOperation, label: str, *,
                             confirm: Callable[[int], bool] | None = None,
                             join_stroke: bool = False) -> tuple[bool, list[int] | tuple[()]]:
        can_resize_space: bool = self.kind == "space" and operation.kind == "resize" and self.settings_editable
        if not can_resize_space and (self.kind != "land" or not self.editable):
            raise kernel.WriteRefusal("read-only-map", "Map transforms require editable land")
        if not join_stroke:
            self._require_no_stroke("Finish the stroke before transforming the map", script_message=TRANSFORM_IN_SCRIPT)
        if operation.kind in sidecars.DROPS_RECORDS and sidecars.unreadable_sections(self.sidecar, map_bound_only=True):
            # Data this build cannot read cannot be moved with the map, and
            # would name the wrong ground for a build that reads it.
            raise kernel.WriteRefusal("sidecar-unreadable", sidecars.UNREADABLE_TEXT
                                      + "; Shift, Rotate, Resize and a height map load are refused")
        lighting = self._lit_heights, self._file_lit_heights
        if self._file_lit_heights is not None:
            # The transform works from the replayed file light; the in-session
            # bake (compute_shadows) is dropped with it.
            self._lit_heights, self._file_lit_heights = self._file_lit_heights, None
        # Brushes are deferred in preview_bytes. Replay them before transforming,
        # and retain any direct plane changes as ordered intents as well.
        origin, current, opened = self._replay_with_plan()
        extra = []
        for name, baseline in (("heights", opened.heights), ("layers", opened.model.layers),
                               ("passability", opened.model.passability)):
            plane = getattr(self, name)
            if baseline is not None and not np.array_equal(plane, baseline):
                extra.append(kernel.PlaneOperation(name, (0, self.height), (0, self.width), plane.tobytes()))
        current = kernel.stage_operations(current, extra)
        staged, deleted = kernel.stage_map_transform(current, operation)
        if staged == current:
            if operation.kind in ("heightmap_load", "heightmap_recompute"):
                requested_range: tuple[float, float] = (operation.hmin, max(operation.hmin, operation.hmax))
                if requested_range != self.height_reference_range:
                    self.height_reference_range = requested_range
                    self._transform_state = (*self._transform_state[:-1], requested_range)
                    self._notify(FULL)
                    return True, deleted
            return False, deleted
        from . import object_ops
        _, spared = object_ops.spare_protected(self, deleted)
        if spared:
            # A bulk route never removes a locked or hidden object (P8-D11).
            self._lit_heights, self._file_lit_heights = lighting
            raise kernel.WriteRefusal("protected-objects", f"{spared} locked or hidden objects would leave the map; "
                                      "unlock or show their layers first")
        opened = kernel.open_document(self.path, staged)
        # Protect regions do not apply to whole-map transforms: the user
        # confirms the count of protected vertices changed (X1); Rotate,
        # Shift and Resize move the regions with the map.
        moved, messages = self.sidecar, ()
        if (self.sidecar.protect or self.sidecar.paths or self.sidecar.raw_items
                or self.sidecar.reference is not None):
            # Paths (X4) and the reference image (X8) move with the map too;
            # only regions are counted.
            moved, messages, count = self._transform_sidecar(operation, opened)
            if confirm is not None and self.sidecar.protect:
                changed = count()
                if changed and not confirm(changed):
                    # Declined: nothing changes, the in-session bake included.
                    self._lit_heights, self._file_lit_heights = lighting
                    return False, ()
        if operation.kind == "shift" and spline_groups.read_groups(moved):
            from . import fields

            world_width: float | None = fields.read_value(self, "map.world_width")
            cell_world: float = protection.CELL if world_width is None else world_width / self.width
            moved = spline_groups.shift_groups(
                moved, self.objects, self.preview_bytes, opened.model.objects, staged,
                (operation.dx * cell_world, operation.dy * cell_world),
            )
        else:
            moved = spline_groups.prune_members(moved, opened.model.objects, staged)
        settings = self._settings_snapshot(staged)
        initial = self._settings_snapshot(self.preview_bytes) if self._initial_settings_signature is None else None
        # All staging/readback must succeed before clearing redo or mutating state.
        # A prior save may have baked lighting since the last transform.
        self._transform_state = (self._transform_state[0], *self._transform_snapshot()[1:])
        automatic: bool = self.history.stroke is None
        if automatic:
            self.begin_stroke(label)
        self.history.capture_objects()
        self.pending_operations.extend([*extra, operation])
        # Replayed from the verified checkpoint through the full gates.
        self._object_preview_bytes, self.tree, self._check = staged, opened.tree, None
        self._preview_origin = origin
        self.width, self.height = opened.model.width, opened.model.height
        self.space_extent = opened.model.space_extent
        self._own(heights=None if opened.heights is None else opened.heights.copy(),
                  layers=None if opened.model.layers is None else opened.model.layers.copy(),
                  passability=None if opened.model.passability is None else opened.model.passability.copy())
        self.light = self._readonly(opened.model.light)
        self._own(objects=opened.model.objects, decals=opened.model.decals, tracks=opened.model.tracks,
                  zones=opened.model.zones)
        self.layer_names, self.errors = opened.model.layer_names, dict(opened.model.errors)
        # Ids survive the transform; members it deleted leave their groups
        # and layers in the same entry (locked objects move with the map).
        moved, _ = object_layers.prune(moved, {o.objectid for o in self.objects})
        self._own(sidecar=moved)
        self.sidecar_messages = messages
        if initial is not None:
            self._initial_settings_signature = initial
        self._settings_signature = settings
        if operation.kind == "rotate":
            self._lit_heights = self.heights.copy()
        elif operation.kind == "shift":
            # The shift wraps the baked light plane with the heightfield.
            self._lit_heights = np.roll(self._lit_heights, (operation.dy, operation.dx), axis=(0, 1))
        elif self.heights is not None:
            # Preserve stale lighting in the overlap; the kernel's new fill
            # has matching heights/light and needs no additional bake.
            lit = self.heights.copy()
            rows = min(lit.shape[0], self._lit_heights.shape[0])
            columns = min(lit.shape[1], self._lit_heights.shape[1])
            lit[:rows, :columns] = self._lit_heights[:rows, :columns]
            self._lit_heights = lit
        if operation.kind in ("heightmap_load", "heightmap_recompute"):
            self.height_reference_range = (operation.hmin, max(operation.hmin, operation.hmax))
        elif operation.kind == "resize" and self.heights is not None:
            self.height_reference_range = tuple(map(float, self.height_range()))
        self._transform_state = self._transform_snapshot()
        if automatic:
            self.end_stroke()
        self._notify(FULL)
        return True, deleted

    def shift_map(self, dx, dy, *, move_tracks=False, move_decals=False, confirm=None):
        changed, _ = self._apply_map_transform(kernel.MapTransformOperation(
            "shift", dx=dx, dy=dy, move_tracks=move_tracks, move_decals=move_decals), "Shift map",
            confirm=confirm)
        return changed

    def reset_passability(self, *, confirm=None):
        changed, _ = self._apply_map_transform(
            kernel.MapTransformOperation("reset_passability"), "Reset Passability", confirm=confirm)
        return changed

    def reset_slope_passability(self):
        """Reset Passability on the Clear and Steep codes only (X2): every other
        code is kept and protect regions are honoured (the plane hook). One
        entry, or none when nothing changes. Returns (changed, protected_kept):
        the vertices written, and the protected vertices the rule would have
        changed."""
        if self.kind != "land" or not self.editable:
            raise kernel.WriteRefusal("read-only-map", "Open an editable land map")
        self._require_no_stroke("Finish the stroke first", joins_script=True)
        if self.passability is None or self.heights is None:
            raise kernel.WriteRefusal("plane-unavailable", "passability is not readable on this map")
        from . import slope_rule
        target = slope_rule.reset_slope_codes(self.passability, self.heights)
        mask = self.protected
        kept = 0 if mask is None else int(np.count_nonzero(mask & (target != self.passability)))
        changed = self._apply_plane("passability", slice(0, self.height), slice(0, self.width), target,
                                    label=RESET_SLOPES)
        return changed, kept

    def convert_water(self, *, confirm=None):
        changed, _ = self._apply_map_transform(
            kernel.MapTransformOperation("convert_water"), "Convert Water", confirm=confirm)
        return changed

    def rotate_map(self, angle, *, confirm=None):
        _, deleted = self._apply_map_transform(kernel.MapTransformOperation("rotate", angle=angle), "Rotate map",
                                               confirm=confirm)
        return deleted

    def _resize_operation(self, width: int, height: int) -> kernel.MapTransformOperation:
        # Land sizes are in patches; space sizes are the world-unit extent.
        if self.kind == "space":
            return kernel.MapTransformOperation("resize", extent_world_units=(float(width), float(height)))
        return kernel.MapTransformOperation("resize", width_patches=width, height_patches=height)

    def resize_map(self, width: int, height: int, *,
                   confirm: Callable[[int], bool] | None = None) -> bool:
        """Width and height are patches on a land map and world units on a space map."""
        changed, _ = self._apply_map_transform(self._resize_operation(width, height),
                                              "Resize map", confirm=confirm)
        return changed

    def height_range(self):
        """Min/Max spins: binary32 sample extremes times the height scale.

        Same values as the kernel's height_range on the staged map, read from
        the live sample plane so per-edit refreshes stay cheap.
        """
        scale = np.float32(self.height_scale)
        return (np.float32(np.float32(self.heights.min()) * scale),
                np.float32(np.float32(self.heights.max()) * scale))

    def load_height_map(self, red, hmin, hmax, *, confirm=None):
        """Load top-first pixels and return (changed, grid_resized)."""
        try:
            red = np.asarray(red)
        except (TypeError, ValueError) as exc:
            raise kernel.WriteRefusal("invalid-image", "Height map must be a rectangular integer array") from exc
        if red.ndim != 2 or min(red.shape) < 2:
            raise kernel.WriteRefusal("invalid-image", "Height map requires at least 2 rows and columns")
        if red.dtype.kind not in "ui" or np.any(red < 0) or np.any(red > 255):
            raise kernel.WriteRefusal("invalid-image", "Red-channel values must be integers 0..255")
        old_size = self.width, self.height
        changed, _ = self._apply_map_transform(kernel.MapTransformOperation(
            "heightmap_load", hmin=hmin, hmax=hmax, red=red.astype(np.uint8).tobytes(),
            red_width=red.shape[1], red_height=red.shape[0]), "Load height map", confirm=confirm)
        return changed, old_size != (self.width, self.height)

    def recompute_height_map(self, hmin, hmax, *, confirm=None):
        changed, _ = self._apply_map_transform(kernel.MapTransformOperation(
            "heightmap_recompute", hmin=hmin, hmax=hmax, reference_range=self.height_reference_range), "Recompute height map", confirm=confirm)
        return changed

    def apply_shape(self, rows, cols, heights, *, label, passability=None, offsets=None, clamps=0):
        """One undo entry for a Ramp or Plateau (W1): the heights window, the
        optional passability window (the same rows and columns), then the
        objects reseated as a stroke reseats them. Returns the count of
        changed vertices and moved objects."""
        if not self.editable or self.kind != "land":
            raise kernel.WriteRefusal("read-only-map", "Open an editable land map")
        self._require_no_stroke("Finish the stroke first", joins_script=True)
        # One notification for the whole shape: the views redraw its window once.
        with self._hold_notifications(), self.grouped(label):
            changed = self._apply_plane("heights", rows, cols, heights, label=label, clamps=clamps)
            if passability is not None and self.passability is not None:
                changed += self._apply_plane("passability", rows, cols, passability, label=label)
            if offsets:
                changed += self.reseat_objects(offsets, (rows.start, rows.stop, cols.start, cols.stop))
        return changed

    def import_region(self, plan, *, filters, label=IMPORT_REGION) -> RegionResult:
        """Commit a ``region_import.RegionPlan`` as one entry (X7): the slot
        names, then the heights, slots and passability (each kept where its
        family's mask refuses, and where protected: ``_apply_plane``), the
        objects already there reseated, then the clones with new ids, each
        standing at the new ground plus its height above the source ground.
        ``filters`` maps each plane to its family's mask filters, judged on
        the map before the import. Refuses before anything is staged when
        the map moved past the plan; a failure anywhere cancels the group."""
        from . import masking
        from .terrain import sample_height
        if not self.editable or self.kind != "land":
            raise kernel.WriteRefusal("read-only-map", "Open an editable land map")
        self._require_no_stroke("Finish the stroke first")
        if self.revision != plan.revision or self.heights.shape != tuple(plan.shape):
            raise kernel.WriteRefusal("stale-plan", "The map changed since the import was planned; import again")
        if plan.objects and not self.objects_editable:
            raise kernel.WriteRefusal("read-only-map", "Object editing is unavailable on this map")
        rows, cols = plan.rows, plan.cols
        writes = {}
        for name in ("heights", "layers", "passability"):
            values = getattr(plan, name)
            if values is None:
                continue
            if getattr(self, name) is None:
                raise kernel.WriteRefusal("plane-unavailable", f"{name} is not readable on this map")
            keep = ~masking.window_mask(self, rows, cols, filters.get(name))
            writes[name] = np.where(keep, getattr(self, name)[rows, cols], values).astype(getattr(self, name).dtype)
        offsets = self.ground_offsets() if "heights" in writes else {}
        # A slot is named only when the import paints it (a masked or
        # protected rectangle names nothing).
        painted = set()
        if "layers" in writes:
            moved = writes["layers"] != self.layers[rows, cols]
            if self.protected is not None:
                moved &= ~self.protected[rows, cols]
            fresh = writes["layers"][moved]
            painted = {int(v) for v in np.unique(fresh)}
        names_added = tuple((slot, name) for slot, name in plan.names_added if slot in painted)
        changed, ids, reseated = {}, (), 0
        with self._hold_notifications(), self.grouped(label):
            for slot, name in names_added:
                self.set_field("terrain.layer_color", {"slot": int(slot)}, name)
            for name, values in writes.items():
                changed[name] = self._apply_plane(name, rows, cols, values, label=label)
            if offsets and changed.get("heights"):
                reseated = self.reseat_objects(offsets, (rows.start, rows.stop, cols.start, cols.stop))
            if plan.objects:
                ids = self._clone_region_objects(plan.objects, label, sample_height)
        return RegionResult(tuple(ids), changed, names_added, reseated)

    def _clone_region_objects(self, objects, label, sample_height):
        """One "duplicate" staging of ``objects`` (region_import.RegionObject)
        from their record bytes, byte for byte, with new ids."""
        templates = kernel.import_kernel_module("ted_templates")
        m = kernel._modules()
        world = self.heights.astype(np.float32) * self.height_scale
        top_x, top_y = (self.width - 1) * protection.CELL, (self.height - 1) * protection.CELL
        operations = []
        ids = m.populate.allocate_ids([obj.objectid for obj in self.objects], len(objects))
        for oid, obj in zip(ids, objects):
            x, y = float(np.float32(obj.x)), float(np.float32(obj.y))
            z = float(np.float32(sample_height(world, x, y) + obj.above))
            if not (all(math.isfinite(v) for v in (x, y, z)) and 0.0 <= x <= top_x and 0.0 <= y <= top_y):
                raise kernel.WriteRefusal("region-object", f"Object {obj.source_id} would not stand on this map")
            template = templates.Template(obj.name, "land", obj.record_bytes, obj.team_entry)
            index = templates.TemplateIndex(templates.E2_PROVEN_EDITOR_BUILD, {obj.name: template})
            position = kernel.object_position(self.tree, self.heights, x, y, z, keep_z=True)
            operations.append(kernel.ObjectOperation("duplicate", oid, (*position, *obj.rotation),
                                                     index, template, True))
        self._apply_objects(operations, label)
        return tuple(ids)

    def _path_gate(self, command):
        gate = self.feature_capability("tracks", command)
        if not gate.enabled:
            raise kernel.WriteRefusal("feature-write-unverified", gate.reason)

    def plan_path(self, path, *, index):
        """The Apply of ``path`` (X4) as a ``PathPlan``, reading only.

        ``index`` names the stored path being re-applied (its record is
        restored first: P8-K4), or None for a new one. Every refusal comes
        here, before ``apply_path`` touches anything."""
        from . import paths as recipes, shaping
        from .terrain import sample_heights
        if not self.editable or self.kind != "land" or self.heights is None:
            raise kernel.WriteRefusal("read-only-map", "Open an editable land map")
        self._require_no_stroke("Finish the stroke first")
        if sidecars.paths_unreadable(self.sidecar):
            raise kernel.WriteRefusal("paths-unreadable", "This map's paths were written by a newer TED-Edit")
        if index is not None and not 0 <= index < len(self.sidecar.paths):
            raise kernel.WriteRefusal("path-missing", "Select a stored path")
        # Unknown means don't touch: an unreadable record or recipe value.
        held = path.held() or (self.sidecar.paths[index].held() if index is not None else None)
        if held:
            raise kernel.WriteRefusal("path-held", f"{held}; it cannot be applied")
        if index is not None:
            last = self.sidecar.paths[index]
            if last.record is not None and not recipes.record_complete(last.record):
                raise kernel.WriteRefusal("path-held", f"{last.name}'s last apply record is incomplete, so a "
                                          "re-apply could carve twice; it cannot be applied")
        recipe = path.recipe
        curve, arc = recipes.curve_of(path.points)
        if len(curve) < 2:
            raise kernel.WriteRefusal("path-degenerate", "A path needs two distinct points")
        problems = recipe.problems()
        if problems:
            raise kernel.WriteRefusal("path-recipe", problems[0])
        corridor = recipe.kind == "Corridor"
        texture = corridor and recipe.texture
        river = corridor and recipe.passability == "River rule"
        writes_passability = (river or corridor and recipe.passability == "Water in the bed"
                              or not corridor and recipe.impassable)
        wants_track = corridor and recipe.track != "None"
        if texture:
            names, slot = tuple(self.layer_names or ()), recipe.texture_slot
            if self.layers is None:
                raise kernel.WriteRefusal("plane-unavailable", "texture slots are not readable on this map")
            if not (0 <= slot < len(names)) or not names[slot]:
                raise kernel.WriteRefusal("layer-slot-empty", f"Slot {slot} has no texture name")
        if writes_passability and self.passability is None:
            raise kernel.WriteRefusal("plane-unavailable", "passability is not readable on this map")
        record = self.sidecar.paths[index].record if index is not None else None
        if wants_track:
            for command in ("new_track", "set", "set_width"):
                self._path_gate(command)
        if record is not None and record.track is not None:
            self._path_gate("delete")
        if river:
            self._path_gate("apply_river_passability")

        # 1-3. Full-plane copies, the record's own writes undone where nobody
        # edited them since (protected vertices are left alone).
        restored = {name: getattr(self, name).copy() for name in recipes.PLANE_DTYPES
                    if getattr(self, name) is not None}
        shape = restored["heights"].shape
        protected = self.protected
        kept, carry, kept_vertices, stale, box = {}, {}, 0, False, None
        record_index = None
        if record is not None:
            result = recipes.restore(restored, record, protected)
            kept, kept_vertices, stale, box = result.kept, result.kept_vertices, result.stale, result.box
            carry = result.carry
            if not stale:
                record_index = recipes.record_arrays(record)[0]
        # 4. The new footprint over the restored ground. The grade reads the
        # ground the path was first applied over: vertices kept (edited since)
        # or protected still hold the old apply's heights, and sampling those
        # would pull the new grade.
        ground = restored["heights"]
        if "heights" in carry:
            ground = ground.copy()
            index_kept, before_kept, _after = carry["heights"]
            ground.reshape(-1)[index_kept] = before_kept
        world = ground.astype(np.float32) * self.height_scale
        field = recipes.path_field(curve, arc, shape, recipes.reach_of(recipe))
        if field is None:
            raise kernel.WriteRefusal("path-off-map", "The path must lie on the map")
        wr, wc = field.rows, field.cols
        if corridor:
            centre = recipes.centreline(curve, arc, world, recipe)
            planned = recipes.corridor(field, world, recipe, centre, arc)
            window, paint, marks, code = planned.window, planned.texture, planned.water, recipes.WATER
        else:
            planned = recipes.cliff(field, world, recipe)
            window, paint = planned.window, np.zeros(field.inside.shape, dtype=bool)
            marks = planned.face if recipe.impassable else np.zeros(field.inside.shape, dtype=bool)
            code = recipes.IMPASSABLE
        footprint = (window.weight > 0) | paint | marks
        # 5. Protected vertices and each plane's vertices edited since are
        # not written by this apply.
        size = field.inside.shape
        guard = (protected[wr, wc] if protected is not None else np.zeros(size, dtype=bool))
        width = shape[1]

        def edited(name):
            mask = np.zeros(size, dtype=bool)
            flat = kept.get(name)
            if flat is not None and len(flat):
                iy, ix = flat // width - wr.start, flat % width - wc.start
                inside = (iy >= 0) & (iy < size[0]) & (ix >= 0) & (ix < size[1])
                mask[iy[inside], ix[inside]] = True
            return mask

        weight = np.where(guard | edited("heights"), 0.0, window.weight).astype(np.float32)
        paint = paint & ~guard & ~edited("layers")
        marks = marks & ~guard & ~edited("passability")
        # 6-7. The new values written into the restored planes, cut over the
        # union of the record's box and the new window.
        new_heights, clamps = shaping.blend(restored["heights"][wr, wc],
                                            shaping.Window(wr, wc, weight, window.target), self.height_scale)
        rows = _union(box[0] if box else None, wr)
        cols = _union(box[1] if box else None, wc)
        final = {name: plane[rows, cols].copy() for name, plane in restored.items()}
        local = (slice(wr.start - rows.start, wr.stop - rows.start), slice(wc.start - cols.start, wc.stop - cols.start))
        final["heights"][local] = new_heights
        if paint.any():
            final["layers"][local][paint] = recipe.texture_slot
        if marks.any():
            final["passability"][local][marks] = code
        # Every slot the restore or the new paint would write must be
        # unlocked (refused here, before any mutation).
        if "layers" in final:
            from . import fields
            written = final["layers"][final["layers"] != self.layers[rows, cols]]
            for slot in np.flatnonzero(np.bincount(written, minlength=1)) if written.size else ():
                if fields.read_value(self, "terrain.layer_lock", {"slot": int(slot)}):
                    raise kernel.WriteRefusal("layer-locked", f"Layer {int(slot)} is locked")
        # 8. The footprint's flat indices (row-major, so sorted).
        written = (weight > 0) | paint | marks
        iy, ix = np.nonzero(written)
        touched = ((iy + wr.start) * width + (ix + wc.start)).astype(np.intp)
        # Protected vertices this apply leaves alone: in the footprint or the record.
        seen = np.zeros((rows.stop - rows.start, cols.stop - cols.start), dtype=bool)
        seen[local] = footprint
        if record_index is not None and len(record_index):
            seen[record_index // width - rows.start, record_index % width - cols.start] = True
        protected_kept = int(np.count_nonzero(seen & protected[rows, cols])) if protected is not None else 0
        # 9. Every object's height over the current ground, as Ramp measures it.
        current = self.heights.astype(np.float32) * self.height_scale
        objects = tuple(self.objects)
        xy = np.array([o.position[:2] for o in objects], dtype=np.float64).reshape(-1, 2)
        ground = sample_heights(current, xy[:, 0], xy[:, 1]) if len(objects) else ()
        offsets = {o.objectid: o.position[2] - float(z) for o, z in zip(objects, ground)}
        # 10-11. The path's earlier track, and the new one's points.
        old_track, lost = None, False
        if record is not None and record.track is not None:
            old_track = recipes.resolve_track(self.tracks or (), record.track)
            lost = old_track is None
        points = recipes.track_points(curve, arc) if wants_track else None
        return PathPlan(self.revision, self.sidecar, index, replace(path, record=None), rows, cols, restored,
                        final, touched, kept, carry, kept_vertices, protected_kept, clamps, stale, old_track, lost,
                        points, offsets)

    def apply_path(self, plan: PathPlan, *, label: str = APPLY_PATH,
                   before_commit: Callable[[], None] | None = None) -> PathResult:
        """Commit ``plan`` as one undo entry: the earlier track deleted, the
        planes written (through the protection hook), the objects reseated,
        the new track created, the river rule, then the path's record in the
        sidecar. A plan the document moved past is refused."""
        from . import paths as recipes
        if not self.editable or self.kind != "land" or self.heights is None:
            raise kernel.WriteRefusal("read-only-map", "Open an editable land map")
        self._require_no_stroke("Finish the stroke first")
        if self.revision != plan.revision or self.sidecar is not plan.sidecar:
            raise kernel.WriteRefusal("stale-plan", "The map changed since the path was planned; apply again")
        recipe = plan.path.recipe
        rows, cols = plan.rows, plan.cols
        width = self.heights.shape[1]
        before = {name: getattr(self, name)[rows, cols].copy() for name in plan.final}
        tracks, sidecar = self.tracks, self.sidecar
        track, river_cells, reseated, beyond = None, 0, 0, 0
        touched = plan.touched
        try:
            with self._hold_notifications(), self.grouped(label):
                if plan.old_track is not None:
                    self.delete_track(plan.old_track)
                for name in recipes.PLANE_DTYPES:
                    if name in plan.final:
                        self._apply_plane(name, rows, cols, plan.final[name], label=label,
                                          clamps=plan.clamps if name == "heights" else 0)
                if plan.offsets:
                    reseated = self.reseat_objects(plan.offsets, (rows.start, rows.stop, cols.start, cols.stop))
                if plan.track_points is not None:
                    self.new_track(plan.track_points)
                    track = len(self.tracks) - 1
                    # SetTrackWidth adds one delta to every width; new tracks start equal.
                    self.set_track_width(track, 0, recipe.width)
                    if recipe.track == "River track":
                        self.set_track_properties(track, track_type=2)
                if recipe.kind == "Corridor" and recipe.passability == "River rule":
                    cells = self._river_cells(track)
                    if cells:
                        r, c = (np.asarray(v, dtype=np.intp) for v in np.asarray(cells, dtype=np.intp).T)
                        flat = r * width + c
                        held = plan.kept.get("passability")
                        keep = np.isin(flat, held) if held is not None and len(held) else np.zeros(len(flat), bool)
                        rr, cc = r[~keep], c[~keep]
                        river_cells = len(rr)
                        if river_cells:
                            r0, c0 = int(rr.min()), int(cc.min())
                            box = (slice(r0, int(rr.max()) + 1), slice(c0, int(cc.max()) + 1))
                            values = self.passability[box].copy()
                            # River cells beyond the planned box this write changes.
                            outside = ~((rr >= rows.start) & (rr < rows.stop) & (cc >= cols.start) & (cc < cols.stop))
                            beyond = int(np.count_nonzero(outside & (values[rr - r0, cc - c0] != recipes.WATER)))
                            values[rr - r0, cc - c0] = recipes.WATER
                            self._apply_plane("passability", *box, values, label=label)
                        touched = np.union1d(touched, flat).astype(np.intp)
                ref = None
                if track is not None:
                    info = self.tracks[track]
                    ref = recipes.TrackRef(track, recipes.track_fingerprint(info), info.raw_sha256)
                # The record: this apply's footprint, plus the earlier record's
                # entries it left alone (kept or protected), carried unchanged.
                index = touched
                if plan.carry:
                    index = np.union1d(touched, np.concatenate([c[0] for c in plan.carry.values()])).astype(np.intp)
                old = {name: plan.restored[name].reshape(-1)[index].copy() for name in plan.final}
                new = {name: getattr(self, name).reshape(-1)[index].copy() for name in plan.final}
                for name, (at, was, now) in plan.carry.items():
                    if name in old:
                        position = np.searchsorted(index, at)
                        old[name][position], new[name][position] = was, now
                # Every record holds all three planes (a plane the map lacks:
                # equal empty entries), so a missing one always means damage.
                for name, dtype in recipes.PLANE_DTYPES.items():
                    if name not in old:
                        old[name] = new[name] = np.zeros(len(index), dtype=dtype)
                record = recipes.make_record(self.heights.shape, index, old, new, ref)
                items = list(self.sidecar.paths)
                stored = replace(plan.path, record=record, record_source=None)
                if plan.index is None:
                    items.append(stored)
                else:
                    items[plan.index] = stored
                self.set_sidecar(replace(self.sidecar, paths=tuple(items)), label=label)
                if before_commit is not None:
                    before_commit()
                # Distinct vertices changed: over the box, plus river cells beyond it.
                diff = np.zeros(before["heights"].shape, dtype=bool)
                for name, values in before.items():
                    diff |= getattr(self, name)[rows, cols] != values
                changed = int(np.count_nonzero(diff)) + beyond
                if not changed and not reseated and self.tracks == tracks and self.sidecar == sidecar:
                    # The same recipe again (its track deleted and made again
                    # identically): drop the group, so no entry (P7-D5).
                    raise _Unchanged
        except _Unchanged:
            track = plan.old_track
        return PathResult(changed, reseated, track, plan.kept_vertices, plan.protected_kept, plan.clamps,
                          plan.track_lost, plan.stale_record, river_cells)

    def mirror_plan(self, mode, source):
        """The objects Mirror map half (W4) would delete and copy: every
        object off the source side is deleted; every object on it (axis
        included) is copied to each mirrored image that is not the object's
        own place (an object on an axis is its own image there) and lies on
        the grid. The dialog states these counts before it runs (P7-K5)."""
        from . import object_ops, symmetry
        w, h = self.width, self.height
        deleted, copies, sources, off_grid = [], [], 0, 0
        for obj in self.objects if self.kind == "land" else ():
            x, y = float(obj.position[0]), float(obj.position[1])
            if not symmetry.in_source(mode, source, x, y, w, h, closed=True):
                deleted.append(obj.objectid)
                continue
            seen, made = {(x, y)}, False
            for mx, my, k in symmetry.point_images(mode, x, y, w, h):
                if (mx, my) in seen:
                    continue
                seen.add((mx, my))
                if not symmetry.on_grid(mx, my, w, h):
                    off_grid += 1
                    continue
                copies.append((obj, mx, my, k, symmetry.mirror_heading(mode, k, float(obj.rotation[2]))))
                made = True
            sources += made
        # A bulk route never removes a locked or hidden object (P8-D11).
        deleted, kept = object_ops.spare_protected(self, deleted)
        return MirrorPlan(tuple(deleted), tuple(copies), sources, off_grid, kept)

    def mirror_half(self, mode: str, source: str, seam: int, renumber: bool,
                    provider: "TemplateProvider | None", progress: Callable[[str], None] | None = None,
                    *, before_commit: Callable[[], None] | None = None) -> MirrorResult:
        """Mirror map half (Phase 7 W4), one undo entry "Mirror map": every
        per-vertex plane (heights, texture slots, passability) is copied
        from the source side to the target exactly; the seam band, ``seam``
        vertices either side of each axis, is smoothed once with the Smooth
        brush's 3 x 3 mean (heights only). The target's objects are deleted
        and each source object is copied to its mirrored position with its
        heading mirrored, z re-sampled (the ground plus its own offset),
        owner and fields kept; with ``renumber``, Team_NN types are
        renumbered (Decision 11) when the game XML offers every target type.
        Objects left in place are reseated where the seam moved the ground.
        ``progress(text)`` hears each stage. One notification at the end."""
        from . import symmetry
        from .gameplay import team_of
        from .templates import TemplateProvider
        from .terrain import sample_height
        if not self.editable or self.kind != "land":
            raise kernel.WriteRefusal("read-only-map", "Open an editable land map")
        self._require_no_stroke("Finish the stroke first")
        reason = symmetry.check_half(mode, source, self.width, self.height)
        if reason:
            raise kernel.WriteRefusal("mirror-half", reason)
        seam = int(seam)
        if not 0 <= seam <= 16:
            raise kernel.WriteRefusal("mirror-half", "Seam smoothing is 0 to 16 vertices")
        report = progress or (lambda text: None)
        warnings = []
        if not self.mirror_bounds_symmetric(mode):
            warnings.append("The playable bounds are not symmetric about the grid centre")
        plan = self.mirror_plan(mode, source)
        if plan.protected_kept:
            warnings.append(f"{plan.protected_kept} locked or hidden object{'' if plan.protected_kept == 1 else 's'} "
                            "on the target side kept")
        if plan.off_grid:
            warnings.append(f"{plan.off_grid} mirrored {'copy' if plan.off_grid == 1 else 'copies'} "
                            "off the map skipped")
        if (plan.deleted or plan.copies) and not self.objects_editable:
            warnings.append("Objects are not editable on this map: they were left as they are")
            plan = MirrorPlan((), (), 0, plan.off_grid)

        # Team_NN renumbering (Decision 11), decided before anything changes.
        # T is every team on the source side, the axis included (an object
        # on an axis is its own image there but its team still counts).
        provider = provider if provider is not None else TemplateProvider(self)
        deleted_ids = set(plan.deleted)
        source_teams = {team_of(provider.type_name(obj)) for obj in self.objects
                        if obj.objectid not in deleted_ids} - {None}
        teams = {obj.objectid: provider.type_name(obj) for obj, *_ in plan.copies}
        teams = {oid: name for oid, name in teams.items() if team_of(name) is not None}
        targets, kept = {}, ""
        if renumber and teams:
            if getattr(provider, "xml", None) is None:
                kept = "Renumbering Team_NN types needs the game XML; the copies keep their types"
            else:
                choices = {c.name.upper(): c for c in provider.choices()}
                mapping = symmetry.team_renumber(source_teams, symmetry.image_count(mode))
                names = mapping if isinstance(mapping, str) else symmetry.renumbered_types(
                    sorted(set(teams.values())), mapping, lambda n: n.upper() in choices)
                if isinstance(names, str):
                    kept = f"Team_NN types kept: {names}"
                else:
                    targets = {key: choices[name.upper()] for key, name in names.items()}

        old_world = self.heights.astype(np.float32) * self.height_scale
        offsets = {obj.objectid: float(obj.position[2]) - sample_height(old_world, *obj.position[:2])
                   for obj in self.objects}
        sy, sx, target = symmetry.source_vertices(mode, source, self.width, self.height)
        band = symmetry.seam_band(mode, source, self.width, self.height, seam)
        copied = renumbered = 0
        with self._hold_notifications(), self.grouped("Mirror map"):
            report("Mirroring the terrain")
            for name in ("heights", "layers", "passability"):
                plane = getattr(self, name)
                if plane is None:
                    continue
                new, region = plane[sy, sx], target
                if name == "heights" and band.any():
                    new = np.where(band, _mean3(new), new)
                    region = target | band
                if region.any():
                    rows, cols = _bbox(region)
                    self._apply_plane(name, rows, cols, new[rows, cols], label="Mirror map")
            report("Writing the objects")
            world = self.heights.astype(np.float32) * self.height_scale
            deleted = set(plan.deleted)
            operations = []
            for obj in self.objects:
                if obj.objectid in deleted:
                    continue
                z = float(np.float32(sample_height(world, *obj.position[:2]) + offsets[obj.objectid]))
                if abs(z - obj.position[2]) > 1e-5:
                    operations.append(kernel.ObjectOperation("move", obj.objectid, (*obj.position[:2], z)))
            populate = kernel.import_kernel_module("ted_populate")
            ids = iter(populate.allocate_ids([o.objectid for o in self.objects], len(plan.copies)))
            synthesis, templates, failed = [], {}, {}
            for obj, x, y, k, heading in plan.copies:
                z = float(np.float32(sample_height(world, x, y) + offsets[obj.objectid]))
                value = (x, y, z, *obj.rotation[:2], heading)
                choice = targets.get((teams.get(obj.objectid), k))
                try:
                    if choice is not None:
                        # The source's own record with the renumbered type: every
                        # field, hint, pad and behaviour it has, and none it lacks.
                        key = (obj.objectid, choice.name.upper())
                        if key not in templates:
                            templates[key] = self._retyped_template(provider, obj.objectid, choice.name)
                        index, template = templates[key]
                        synthesis.append(kernel.ObjectOperation("duplicate", next(ids), value, index,
                                                                template, True))
                        renumbered += 1
                    else:
                        if obj.objectid not in templates:
                            templates[obj.objectid] = provider.from_map(obj.objectid)
                        index, template = templates[obj.objectid]
                        synthesis.append(kernel.ObjectOperation("duplicate", next(ids), value, index,
                                                                template, True))
                except Exception as exc:
                    # A type the provider cannot template (no name without
                    # the game data, say): this copy is skipped and reported.
                    message = kernel.error_message(exc)
                    failed[message] = failed.get(message, 0) + 1
                    continue
                copied += 1
            for message, count in failed.items():
                warnings.append(f"{count} {'copy' if count == 1 else 'copies'} not made: {message}")
            # Copies first: the kernel allocates their ids over the roster
            # before the deletes, as allocate_ids did; then their fields and
            # the reseat moves. The deletes are a kernel call of their own:
            # its read-back refuses one edit call that deletes a record before
            # one it moves or edits (the record indices shift; the real map).
            operations = synthesis + operations
            if operations:
                self._apply_objects(operations, "Mirror map")
            if plan.deleted:
                self._apply_objects([kernel.ObjectOperation("delete", oid) for oid in plan.deleted],
                                    "Mirror map")
            if before_commit is not None:
                before_commit()
        return MirrorResult(len(plan.deleted), copied, renumbered, kept, tuple(warnings))

    @staticmethod
    def _retyped_template(provider, objectid, name):
        """(index, template) of the map object ``objectid``'s own record
        with its type CRC (c:4B0 mini 01) set to ``name``: a renumbered
        Mirror map half copy keeps every byte of its source but the type,
        so a destination type's defaults, hint or pad never leak in and
        nothing the source lacks appears. The kernel validates it as it
        validates any in-map template."""
        import struct
        index, template = provider.from_map(objectid)
        module = kernel.import_kernel_module("ted_templates")
        crc = kernel.import_kernel_module("crc").eaw_crc32
        name = name.upper()
        ted, record = module.parse_record(template.record_bytes)
        minis = module.record_minis(record) or ()
        types = [m for m in minis if m.mini_id == 1]
        if len(types) != 1:
            raise kernel.WriteRefusal("no-template", "The source record has no single type CRC")
        types[0].payload = struct.pack("<I", crc(name))
        data = ted.to_bytes(use_cache=False)[len(module.wrap_record(b"")):]
        parsed, retyped = module.parse_record(data)
        build = module.E2_PROVEN_EDITOR_BUILD
        module.validate_template(parsed, retyped, name, template.kind, build, build)
        result = module.Template(name, template.kind, data, template.team_entry)
        return module.TemplateIndex(build, {name: result}), result

    def mirror_bounds_symmetric(self, mode):
        """Whether the playable bounds mirror onto themselves under ``mode``
        (within a vertex); True when the map has none to read."""
        from . import symmetry
        try:
            bounds = self.playable_bounds()
        except Exception:
            return True
        return bounds is None or symmetry.bounds_symmetric(bounds, self.width, self.height, mode)

    def _apply_plane(self, name, rows, columns, values, *, label, clamps=0):
        run = self._run
        if run is not None and not run.depth:
            # A document-owned operation (Ruling R18), inlined here rather
            # than decorated: brushes call this per stamp, and outside a run
            # the only added work is the one attribute test above.
            return self._owned_call(document_module.MapDocument._apply_plane, self, name, rows, columns, values,
                                    label=label, clamps=clamps)
        # The owned copy during a script run (verified on entry), else the live plane.
        plane = getattr(self, name) if run is None else self._plane_source(name)
        if name in protection.PLANES:
            # Protect regions (X1, P8-K2): the one hook every brush, shape,
            # fill, mirror and generator write passes through.
            mask = self.protected
            if mask is not None:
                keep = mask[rows, columns]
                if keep.any():
                    values = np.where(keep, plane[rows, columns], values).astype(plane.dtype)
        changed = plane[rows, columns] != values
        count = int(np.count_nonzero(changed))
        self._write("clamps", self.clamps + clamps)
        if not count:
            return 0
        automatic = self.history.stroke is None
        if automatic:
            self.begin_stroke(label)
        self.history.capture_objects()
        self.history.capture(name, rows, columns)
        if run is None:
            plane[rows, columns] = values
        else:
            self._write_window(name, rows, columns, values)
        if name == "heights":
            window_heights: np.ndarray = plane[rows, columns].astype(np.float32) * np.float32(self.height_scale)
            old_min, old_max = self.height_reference_range
            self._write("height_reference_range",
                        (min(old_min, float(window_heights.min())), max(old_max, float(window_heights.max()))))
            self._transform_state = (*self._transform_state[:-1], self.height_reference_range)
        self.pending_operations.append(kernel.PlaneOperation(
            name, (rows.start, rows.stop), (columns.start, columns.stop),
            plane[rows, columns].tobytes()))
        if automatic:
            self.end_stroke()
        self._notify(plane_change(name, (rows, columns)))
        return count

    def compute_shadows(self):
        """Bake the lighting into the preview now, as one undoable, dirtying
        entry (Decision 9). The kernel's lighting gate admits only its own bake,
        so the plane comes from the bytes a Save with recompute_lighting would
        write; nothing is written, and the next Save bakes through the kernel
        again. Returns True when the preview changed."""
        if self.kind == "space":
            raise kernel.WriteRefusal("terrain-unavailable", "Space maps have no editable terrain or lighting")
        if self.kind != "land" or not self.editable or self.light is None:
            raise kernel.WriteRefusal("read-only-map", "Lighting needs an editable land map")
        self._require_no_stroke("Finish the stroke before computing shadows")
        staged = self._stage_current(recompute_lighting=True)
        baked = kernel.open_document(self.path, staged).model.light
        if baked is None or baked.shape != self.light.shape:
            raise kernel.WriteRefusal("lighting-gate", "the baked lighting does not fit the map")
        lit_before, lit_after = self._lit_heights, self.heights.copy()
        rows, columns = self.light.shape
        stroke = self.begin_stroke("Compute Terrain Shadows")
        self.history.capture("light", slice(0, rows), slice(0, columns))
        # The light plane stays an immutable buffer (Ruling R29: no one it
        # is handed to, a script included, can write it): the bake installs
        # a new one rather than writing into a writable copy.
        self.light = self._readonly(baked)
        stroke.lit_heights = (lit_before, lit_after)      # undo and redo move the stale check with the plane
        file_lit_heights = self._file_lit_heights
        if file_lit_heights is None:
            self._file_lit_heights = lit_before           # the file's light stays stale until a baking save
        self._lit_heights = lit_after
        entries = len(self.history._undo)
        self.end_stroke()
        changed = len(self.history._undo) != entries
        if not changed:
            self._file_lit_heights = file_lit_heights     # the file already holds this plane
        self._notify(plane_change("light", None))
        return changed

    def _lighting_restored(self, restored, which):
        """After undo/redo: a bake entry carries the lit heights of each side."""
        if restored and self.history.last_restored is not None:
            entry = self.history.last_restored[0]
            lit = getattr(entry, "lit_heights", None)
            if lit is not None:
                before, after = lit
                self._lit_heights = before if which == "before" else after
                self._file_lit_heights = None if which == "before" else before
        return restored
