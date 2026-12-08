# MapDocument's object edits: object reads and behaviours, moves, rotations, placement, footprints and occupied
# cells, type replacement, prefabs, copy and paste, reseating. Does not own features (decals, tracks, zones).

import struct
from collections.abc import Iterable, Sequence
from typing import TYPE_CHECKING, Any
import numpy as np
from . import kernel, object_layers, object_ops, sidecar as sidecars, spline_groups
from .changes import NOTHING, Change, object_delta, operation_ids
from .document import (BEHAVIOUR_CACHES, _behaviour_writable, Carried, _CARRIED_KEY, carried_raw, footprint_refusal,
                       ObjectClipboardEntry, _owned_operation, PLACE_PREFAB, PrefabResult, _REPLACE_REQUIRED,
                       REPLACE_TYPE, ReplaceResult, _template_behaviours)
# Names tests patch, and names document.py defines below MapDocument, are read as
# document_module.NAME so patches reach this code and late names resolve at call time. Import document.py first.
from . import document as document_module

if TYPE_CHECKING:
    from .templates import TemplateChoice, TemplateProvider


class MapDocumentObjects:
    """The object half of MapDocument; mixed into MapDocument, never used alone."""

    def _object_snapshot(self):
        run = self._run
        if run is not None:
            # During a script run a snapshot reads only the owned record
            # (Ruling R18 (b)), never the live attributes or lists.
            owned, lists = self._owned, run.lists
            return (lists["pending_object_ops"][1], owned["objects"], self._object_preview_bytes,
                    lists["pending_field_ops"][1], lists["pending_operations"][1], self._settings_signature,
                    owned["decals"], owned["tracks"], owned["zones"], self._transform_state, self._check,
                    self._preview_origin, owned["sidecar"])
        return (tuple(self.pending_object_ops), self.objects, self._object_preview_bytes,
                tuple(self.pending_field_ops), tuple(self.pending_operations), self._settings_signature,
                self.decals, self.tracks, self.zones, self._transform_state, self._check,
                self._preview_origin, self.sidecar)

    def _restore_objects(self, state: tuple[Any, ...], *, layer_names: tuple[str, ...] | None = None) -> None:
        (operations, objects, self._object_preview_bytes,
         fields, ordered, self._settings_signature, decals, tracks, zones,
         transform_state, self._check, self._preview_origin, sidecar) = state
        self._own(objects=objects, decals=decals, tracks=tracks, zones=zones, sidecar=sidecar)
        # Public attributes, written through the private path: a restore
        # runs during script runs too (Ruling R29).
        self._write("pending_object_ops", list(operations))
        self._write("pending_field_ops", list(fields))
        self._write("pending_operations", list(ordered))
        if transform_state[0] != self._transform_state[0]:
            self._write("tree", kernel.parse_sealed(self.preview_bytes))
            if self.kind == "space":
                self.space_extent = kernel.space_extent(self.tree)
            _, light, lit_heights, errors, shape, planes, _ = transform_state
            self._write("height", shape[0])
            self._write("width", shape[1])
            # Whole planes belong to the transform snapshot: History's brush
            # windows cannot assign an array whose dimensions have changed.
            values = dict(planes)
            for name, dtype in (("heights", np.int16), ("layers", np.uint8),
                                ("passability", np.uint16)):
                data = values.get(name)
                self._own(**{name: None if data is None else
                             np.frombuffer(data, dtype=dtype).reshape(shape).copy()})
            self._write("light", None if light is None else
                         np.frombuffer(light, dtype=np.uint8).reshape(shape))
            self._lit_heights = (None if lit_heights is None else
                                np.frombuffer(lit_heights, dtype=np.int16).reshape(shape).copy())
            self._file_lit_heights = None
            self._write("errors", dict(errors))
        # Brush undo restores the reference range even when preview bytes did not change.
        self._write("height_reference_range", transform_state[-1])
        self._transform_state = transform_state
        if self._run is not None:
            self._record_lists()        # restored by the document's own restore
        if layer_names is None:
            self._refresh_layer_names()
        else:
            self._write("layer_names", layer_names)

    def object_occurrences(self):
        """Index the already parsed roster once per object snapshot."""
        if getattr(self, "_indexed_objects", None) is not self.objects:
            index = {}
            for obj in self.objects:
                index.setdefault(obj.objectid, []).append(obj)
            self._indexed_objects, self._object_index = self.objects, index
        return self._object_index

    def object(self, objectid):
        matches = self.object_occurrences().get(objectid, ())
        if len(matches) != 1:
            reason = (f"Object {objectid} is ambiguous: {len(matches)} records share this id"
                      if matches else f"Object {objectid} is missing")
            raise kernel.WriteRefusal("object-resolution", reason)
        return matches[0]

    @_owned_operation
    def _apply_objects(self, operations: Sequence[kernel.ObjectOperation], label: str, *,
                       copied_sidecar: sidecars.Sidecar | None = None) -> bool:
        if not self.objects_editable:
            raise kernel.WriteRefusal("read-only-map", "Object editing is unavailable on this map")
        from dataclasses import replace
        self._object_batch = getattr(self, "_object_batch", 0) + 1
        operations = [replace(op, batch=self._object_batch) for op in operations]
        # Validate every member before changing display, history or pending ops.
        with kernel.deferred_staging() as debts:
            staged = kernel.stage_object_operations(self._object_preview_bytes, operations)
        if staged == self._object_preview_bytes:
            return False
        # The check comes first, from the debts this call collected (their
        # trees are pinned already), before any other read of the bytes.
        check = self._check_after(staged, debts, operations)
        objects = kernel.incremental_object_roster(staged, self.objects, operations)
        added, removed, changed = object_delta(self.objects, objects)
        touched = operation_ids((), operations) - added - removed
        if added or removed:
            present = {o.objectid for o in objects}
            touched = frozenset(oid for oid in touched if oid in present)
        automatic = self.history.stroke is None
        if automatic:
            self.begin_stroke(label)
        self.history.capture_objects()
        self.pending_object_ops.extend(operations)
        self.pending_operations.extend(operations)
        self._object_preview_bytes, self._check = staged, check
        self._own(objects=objects)
        sidecar_changed = False
        if copied_sidecar is not None and copied_sidecar is not self.sidecar:
            self._own(sidecar=copied_sidecar)
            sidecar_changed = True
        if removed and object_layers.has_members(self.sidecar):
            # In the same entry: a later object that reuses a freed id never
            # inherits its group or layer, and Undo restores both together.
            value, count = object_layers.prune(self.sidecar, {o.objectid for o in objects})
            if count:
                self._own(sidecar=value)
                sidecar_changed = True
        # Behaviour edits can change record bytes without changing the decoded roster.
        if removed or (changed | touched):
            spline_sidecar: sidecars.Sidecar = spline_groups.prune_members(self.sidecar, objects, staged)
            if spline_sidecar is not self.sidecar:
                self._own(sidecar=spline_sidecar)
                sidecar_changed = True
        if automatic:
            self.end_stroke()
        self._notify(Change(objects_added=added, objects_removed=removed, objects_changed=changed | touched,
                            sidecar=sidecar_changed))
        return True

    def marker_hint(self, objectid):
        """The object's Marker Hint text, None without a 0x482 leaf (kernel read)."""
        return self._behaviour_read("marker_hint", objectid)

    def starting_object(self, objectid):
        """A build pad's Starting Object CRC (0 for None), None when not a pad."""
        return self._behaviour_read("starting_object", objectid)

    def _behaviour_read(self, name, objectid):
        """ted_marker_hints.marker_hint / ted_build_pads.starting_object over
        the preview's read-only parse, with one object index per preview.

        The kernel readers resolve the OBJECTID with a fresh ObjectIndex, a
        scan of every record, per call; the Properties panel reads both for
        each selected object on every refresh (77 objects: 154 scans, about
        0.4 s on a real map). The tree is immutable, so one index answers
        every lookup exactly as a fresh one would. Values and refusals are
        kept with the preview bytes that produced them, for the last few
        previews: undo and redo bring back earlier bytes (the same objects),
        and the panel reads every selected object again."""
        data = self._object_preview_bytes
        recent = getattr(self, "_behaviour_caches", ())
        if not recent or recent[0][0] is not data:
            cache = next((entry for entry in recent if entry[0] is data), None)
            if cache is None:
                cache = self._carried_behaviours(data, recent[0] if recent else None)
            elif not cache[2] and recent:
                # Undo or redo back to these bytes, whose index went when
                # they left the front: the departing index, if it is proven
                # to answer for them, saves a scan of every record.
                carried = self._carried_index(recent[0])
                if carried is not None:
                    cache[2].extend(carried)
            others = tuple(entry for entry in recent if entry is not cache)
            for older in others:
                older[2].clear()      # keep their values, not their trees' indexes
            recent = self._behaviour_caches = (cache, *others[:BEHAVIOUR_CACHES - 1])
        cache = recent[0]
        key = (name, objectid)
        try:
            value, message = cache[1][key]
        except (KeyError, TypeError):
            value, message = self._read_behaviour(name, objectid, cache[2])
            try:
                cache[1][key] = (value, message)
            except TypeError:
                pass  # an unhashable id is answered, not kept
        if message is not None:
            raise ValueError(message)
        return value

    def _carried_behaviours(self, data, previous):
        """A behaviour cache for ``data`` (the new preview) that keeps what
        ``previous`` (the last preview's cache) proves still holds.

        Its object index answers exactly as a fresh one when the new parse
        lists as many records and each holds the OBJECTID the record at its
        place held: the same record node (a copy-on-write edit shares every
        record it did not touch; on a sealed tree, nodes do not change), or a new one
        whose transform reads the same id. The index reads nothing else. A
        kept value's record is that same node, or its lookup refused (which
        depends on the index alone). Anything else starts empty."""
        entry = (data, {}, [])
        carried = self._carried_index(previous)
        if carried is None:
            return entry
        objects = kernel.import_kernel_module("ted_objects")
        index, records = carried
        before = previous[2][1]
        entry[2].extend(carried)
        for key, result in previous[1].items():
            try:
                row = index.resolve(key[1])
            except objects.ObjectError:
                entry[1][key] = result
                continue
            if records[row] is before[row]:
                entry[1][key] = result
        return entry

    def _carried_index(self, previous):
        """(index, records) for the current preview's parse from
        ``previous`` (another preview's behaviour cache), or None: its index
        answers exactly as a fresh one when the current parse lists as many
        records and each holds the OBJECTID the record at its place held
        (the same sealed node, or a new one whose transform reads the same
        id); the index reads nothing else."""
        if previous is None or not previous[2] or previous[2][1] is None:
            return None
        from . import fields
        objects = kernel.import_kernel_module("ted_objects")
        index, before = previous[2]
        ted = fields.view(self).ted
        if not kernel.is_sealed(ted):
            return None             # shared nodes are unchanged only where sealed
        try:
            records = objects._object_records(ted)
        except objects.ObjectError:
            return None
        if len(records) != len(before):
            return None
        for old, record in zip(before, records):
            if old is record:
                continue
            minis, old_minis = objects._transform_minis(record), objects._transform_minis(old)
            if (minis is None or old_minis is None
                    or objects._u32(minis, objects._OBJECTID) != objects._u32(old_minis, objects._OBJECTID)):
                return None
        return index, records

    def _read_behaviour(self, name, objectid, index_holder):
        """(value, refusal message) as the kernel reader returns or raises
        it: the same resolution, framing and leaf checks, then the kernel's
        own leaf decoder."""
        from . import fields
        objects = kernel.import_kernel_module("ted_objects")
        leaf_type, module_name, decoder = self._BEHAVIOUR_READS[name]
        module = kernel.import_kernel_module(module_name)
        if not index_holder:
            ted = fields.view(self).ted
            # A failing record list refuses every lookup inside the index.
            try:
                records = objects._object_records(ted)
            except objects.ObjectError:
                records = None
            index_holder.extend((objects.ObjectIndex(ted), records))
        index, records = index_holder
        try:
            record = records[index.resolve(objectid)]
        except objects.ObjectError as exc:
            return None, str(exc)
        try:
            if not isinstance(record.body, kernel.import_kernel_module("ted_format").ChunkBody):
                raise ValueError("object record is not chunk-framed")
            leaves = [node for node in record.body.children if node.type_id == leaf_type]
            if len(leaves) > 1:
                raise ValueError(f"object has multiple 0x{leaf_type:03X} chunks")
            if not leaves:
                return None, None
            if decoder is not None:
                return getattr(module, decoder)(leaves[0]), None
            offset = module._starting_offset(leaves[0])
            return struct.unpack_from("<I", leaves[0].body.payload, offset)[0], None
        except ValueError as exc:
            return None, str(exc)

    def pad_ids(self):
        """The objectids whose record carries a Starting Object leaf (0x476),
        the build pads (Phase 7 W6). One scan of the object list per object
        preview, kept with those bytes (the read-only parse is cached with
        them too); an unreadable list has no pads."""
        data = self._object_preview_bytes
        cached = getattr(self, "_pad_cache", None)
        if cached is not None and cached[0] is data:
            return cached[1]
        from . import fields
        objects = kernel.import_kernel_module("ted_objects")
        ids = set()
        try:
            for record in objects._object_records(fields.view(self).ted):
                if any(child.type_id == 0x476 for child in getattr(record.body, "children", ())):
                    minis = objects._transform_minis(record)
                    objectid = objects._u32(minis, 0x00) if minis else None
                    if objectid is not None:
                        ids.add(objectid)
        except Exception:
            ids = set()
        self._pad_cache = (data, frozenset(ids))
        return self._pad_cache[1]

    def num_players(self):
        """The header's num_players (c:0 m:0x02), None when absent; kept
        with the settings revision as playable_bounds is."""
        def read(ted):
            views = kernel.import_kernel_module("ted_views")
            return views.MapView(ted, kernel.document_kind(ted)).get("map.num_players").value
        return self._cached_read("num_players", read)

    def field_values(self, objectids, key):
        from .object_fields import MIXED, display_value, field_for
        field = field_for(key)
        values = [display_value(self.object(oid), field, self) for oid in objectids]
        return values[0] if values and all(value == values[0] for value in values) else MIXED

    def set_object_fields(self, objectids, key, value) -> None:
        from .object_fields import field_for, field_operations
        ids = tuple(objectids); field = field_for(key)
        self._apply_objects(field_operations(field, self, ids, value), f"Edit {field.label}")

    def move_objects(self, positions, *, keep_z=False, cell_snap=False):
        """Move x/y pairs; space maps also accept explicit x/y/z triples."""
        import math
        from functools import partial
        from .placement_tools import resolve_move_positions
        from .terrain import sample_height
        objects = {oid: self.object(oid) for oid in positions}
        for coordinates in positions.values():
            if len(coordinates) not in (2, 3):
                raise kernel.WriteRefusal("invalid-position", "Position requires x/y or space x/y/z")
            if not all(math.isfinite(float(v)) for v in coordinates):
                raise kernel.WriteRefusal("invalid-position", "Position must be finite")
            if len(coordinates) == 3 and self.kind != "space":
                raise kernel.WriteRefusal("terrain-z", "Land object z follows terrain")
        world = None if self.heights is None else self.heights.astype(np.float32) * self.height_scale
        resolved = resolve_move_positions(objects, positions, kind=self.kind,
            land_extent=((self.width-1)*20., (self.height-1)*20.),
            height_at=partial(sample_height, world), keep_z=keep_z, cell_snap=cell_snap,
            passability=self.passability,
            blocked=self.obstacle_cells(exclude=positions) if cell_snap else (),
            bounds=self.playable_bounds() if cell_snap and self.kind == "land" else None,
            footprints={obj.type_crc: self.known_footprint(obj.type_crc)
                        for obj in objects.values()} if cell_snap else {})
        return self._move_resolved_objects(resolved)

    def move_snapped_objects(self, resolved, positions, *, footprints, keep_z=False):
        """Stage a Cell Snap move a preview resolved (the viewport's drag):
        ``resolved`` its positions, ``positions`` the unsnapped targets and
        ``footprints`` (type crc -> dims) every footprint the resolution
        consulted, the map's types. The staging boundary (a review round
        11): each type's current footprint is read through known_footprint,
        so a failed one refuses before anything is staged; when any differs
        from what the preview read, the move is resolved again from the
        current ones (move_objects) instead of staging the preview's."""
        if self.kind == "land":
            current = {crc: self.known_footprint(crc)
                       for crc in {obj.type_crc for obj in self.objects if obj.type_crc is not None}}
            if current != footprints:
                return self.move_objects(positions, keep_z=keep_z, cell_snap=True)
        return self._move_resolved_objects(resolved)

    def _move_resolved_objects(self, resolved, label="Move objects"):
        """Commit the shared resolver's positions, retaining per-move drag Z.
        Never positions snapped to cells from footprints read earlier: those
        stage through move_snapped_objects."""
        # Keep the kernel's frame/permission/bounds validation at commit only.
        positions = kernel.object_positions(self.tree, self.heights, resolved.values(), keep_z=True)
        operations = [kernel.ObjectOperation("move", oid, position)
                      for oid, position in zip(resolved, positions)]
        return self._apply_objects(operations, label)

    def _changed_positions(self, resolved):
        """``resolved`` without the objects whose stored binary32 position it
        repeats (within the reseat's 1e-5), so an unchanged object stages
        nothing."""
        out = {}
        for oid, position in resolved.items():
            current = self.object(oid).position
            if any(abs(float(a) - float(b)) > 1e-5 for a, b in zip(position, current)):
                out[oid] = position
        return out

    def move_objects_keeping_offset(self, positions, *, label, headings=None) -> bool:
        """Move objects to new (x, y), each keeping its height above the
        ground as reseats and Mirror map half do (Phase 8 X3 arrange). On
        land x and y are clamped to the grid and z is ground(new) plus the
        object's offset over ground(old); on space z is unchanged.
        ``headings`` (object id -> heading, or a callable (object id, final
        (x, y)) -> heading or None, so a heading follows the clamped
        position) rotates in the same call (Arrange on circle). One object
        transaction; False when nothing changes."""
        import math
        from .object_fields import ground_height
        resolved = {}
        land = self.kind == "land"
        extent = ((self.width - 1) * 20., (self.height - 1) * 20.)
        for oid, coordinates in positions.items():
            obj = self.object(oid)
            x, y = (float(v) for v in coordinates[:2])
            if not (math.isfinite(x) and math.isfinite(y)):
                raise kernel.WriteRefusal("invalid-position", "Position must be finite")
            z = float(obj.position[2])
            if land:
                x = max(0., min(x, extent[0]))
                y = max(0., min(y, extent[1]))
                z = ground_height(self, x, y) + (z - ground_height(self, *obj.position[:2]))
            resolved[oid] = tuple(float(np.float32(v)) for v in (x, y, z))
        moved = self._changed_positions(resolved)
        if callable(headings):
            # From the positions actually written: a move within the 1e-5
            # tolerance is dropped, so that object keeps its stored position.
            final = {oid: (moved[oid] if oid in moved else tuple(self.object(oid).position))[:2]
                     for oid in resolved}
            found = {oid: headings(oid, xy) for oid, xy in final.items()}
            headings = {oid: heading for oid, heading in found.items() if heading is not None}
        resolved = moved
        rotations = {}
        for oid, heading in (headings or {}).items():
            rotation = self.object(oid).rotation
            if abs(float(np.float32(heading)) - float(rotation[2])) > 1e-5:
                rotations[oid] = (*rotation[:2], float(heading))
        if not resolved and not rotations:
            return False
        if not rotations:
            return self._move_resolved_objects(resolved, label)
        moved = kernel.object_positions(self.tree, self.heights, resolved.values(), keep_z=True)
        operations = [*(kernel.ObjectOperation("move", oid, position) for oid, position in zip(resolved, moved)),
                      *(kernel.ObjectOperation("rotate", oid, value) for oid, value in rotations.items())]
        return self._apply_objects(operations, label)

    def offset_objects_z(self, deltas, *, label) -> bool:
        """Add each delta to its object's stored z: the write the Vertical
        Offset field makes, which land reseats keep as an offset. One object
        transaction; False when nothing changes."""
        resolved = {}
        for oid, dz in deltas.items():
            if not dz:
                continue
            x, y, z = self.object(oid).position
            resolved[oid] = (float(x), float(y), float(z) + float(dz))
        if not resolved:
            return False
        return self._move_resolved_objects(resolved, label)

    def drop_objects_to_terrain(self, objectids, *, label="Drop to terrain") -> bool:
        """Set each object's z to the terrain under it (the move resolver's
        sample, as a move without keep_z). Objects already on the ground
        stage nothing. Space maps have no terrain."""
        from functools import partial
        from .placement_tools import resolve_move_positions
        from .terrain import sample_height
        if self.kind != "land" or self.heights is None:
            raise kernel.WriteRefusal("terrain-z", "Space maps have no terrain")
        ids = tuple(dict.fromkeys(objectids))
        objects = {oid: self.object(oid) for oid in ids}
        world = self.heights.astype(np.float32) * self.height_scale
        resolved = resolve_move_positions(objects, {oid: tuple(objects[oid].position[:2]) for oid in ids},
            kind=self.kind, land_extent=((self.width-1)*20., (self.height-1)*20.),
            height_at=partial(sample_height, world))
        resolved = self._changed_positions(resolved)
        if not resolved:
            return False
        return self._move_resolved_objects(resolved, label)

    def offset_object_fields(self, objectids, key, delta, *, label) -> tuple[int, tuple[int, ...]]:
        """Add ``delta`` to each object's own value of ``key`` (the ± mode).

        Angles add without wrapping, Vertical Offset adds to z, Initial
        Health adds to the display percent clamped to [0, 100], and Enable
        Level adds round(delta) clamped at 0. An object with no stored value
        is skipped and returned. One object transaction; returns (objects
        written, ids skipped), and (0, skipped) when nothing changes."""
        from .object_fields import display_value, field_for, field_operations
        field = field_for(key)
        ids = tuple(dict.fromkeys(objectids))
        delta = float(delta)
        if not delta:
            return 0, ()
        if key == "vertical_offset":
            return (len(ids) if self.offset_objects_z({oid: delta for oid in ids}, label=label) else 0), ()
        operations, skipped = [], []
        for oid in ids:
            current = display_value(self.object(oid), field, self)
            if current is None:
                skipped.append(oid)
                continue
            if field.kind == "angle3":
                value = float(current) + delta
            elif key == "health":
                value = min(100., max(0., float(current) + delta))
            elif key == "enable_level":
                value = max(0, int(current) + round(delta))
            else:
                raise kernel.WriteRefusal("relative-field", f"{field.label} has no relative edit")
            operations.extend(field_operations(field, self, (oid,), value))
        written = len(ids) - len(skipped)
        if not operations:
            return 0, tuple(skipped)
        applied = self._apply_objects(operations, label)
        return (written if applied else 0), tuple(skipped)

    def move_object(self, objectid, x, y, *, keep_z=False, z=None):
        coordinates = (x, y) if z is None else (x, y, z)
        return self.move_objects({objectid: coordinates}, keep_z=keep_z)

    def rotate_objects(self, headings, *, label="Rotate objects"):
        operations = [kernel.ObjectOperation("rotate", oid, (*self.object(oid).rotation[:2], heading))
                      for oid, heading in headings.items()]
        return self._apply_objects(operations, label)

    def rotate_object(self, objectid, heading):
        return self.rotate_objects({objectid: heading})

    def delete_objects(self, objectids: Iterable[int], *, label: str = "Delete objects") -> bool:
        ids, spared = object_ops.spare_protected(self, objectids)
        # Compound edits rely on the entire deletion succeeding before they
        # record replacements. Selective erase tools filter their targets first.
        if spared:
            raise kernel.WriteRefusal("protected-objects", f"{spared} objects are hidden or locked")
        return self._apply_objects([kernel.ObjectOperation("delete", oid) for oid in ids], label)

    def delete_object(self, objectid):
        return self.delete_objects([objectid])

    def footprint_state(self, type_crc):
        """The raw footprint state (dims, None or placement_tools.Unresolved)
        for the analysis layers, which report a failed one as unknown, and
        for the tools' per-session caches, which warm the host's cache with
        it for their previews. Never a footprint to occupy cells with."""
        return self.obstacle_footprint(type_crc) if type_crc is not None else None

    def known_footprint(self, type_crc):
        """``type_crc``'s footprint (dims or None) for an edit that consults
        occupancy: Cell Snap placement and moves, Skip occupied, and
        obstacle_cells. The one check: a footprint that
        failed to resolve refuses the edit, before anything is staged, with
        WriteRefusal "footprint-unknown" naming the type; it is never taken
        as empty. It always reads the hook's current state, never a state a
        caller kept: a worker failure delivered after a
        tool warmed its cache refuses the next commit. A type still
        resolving on a worker (None from the hook meanwhile) keeps the
        earlier behaviour."""
        state = self.footprint_state(type_crc)
        refusal = footprint_refusal(type_crc, state)
        if refusal is not None:
            raise refusal
        return state

    def _footprint_cells(self, type_crc, position, heading):
        from .placement_tools import footprint_cells
        dims = self.known_footprint(type_crc) if type_crc is not None else None
        return footprint_cells(*position[:2], heading, *dims) if dims else set()

    def occupied_cells(self):
        """The cells the editor's runtime occupancy marks (pass52): each
        LAND_OBSTACLE footprint sample (runtime dims) kept only where a
        vertical ray hits the footprint model's collision triangles; a type
        without Fine_Tune_Occupied_Passability keeps every sample
        (placement_tools.occupancy).

        Each object's cells are kept between calls while its type, position,
        rotation and occupancy entry are unchanged: the ray tests take about
        0.5 s on a shipped 6000-object map, and the overlay asks again on
        every edit."""
        cells = set()
        if self.kind != "land":
            return cells
        previous, memo = getattr(self, "_occupied_memo", {}), {}
        for obj in self.objects:
            own = document_module.MapDocument._own_cells(self, obj, previous, memo)
            if own:
                cells.update(own)
        self._occupied_memo = memo
        return cells

    def _own_cells(self, obj, previous, memo):
        """One object's occupied cells (occupied_cells), from either memo or
        computed and stored in ``memo``; None for a type that occupies nothing."""
        from .placement_tools import footprint_cells, occupied_triangles
        runtime = self.occupancy(obj.type_crc)
        if not runtime:
            return None
        key = (int(obj.type_crc), tuple(float(v) for v in obj.position),
               tuple(float(v) for v in obj.rotation))
        hit = previous.get(key) or memo.get(key)
        if hit is not None and hit[0] is runtime:
            own = hit[1]
        else:
            dims, mesh = runtime
            triangles = None if mesh is None else occupied_triangles(mesh, obj.position, obj.rotation)
            own = frozenset(footprint_cells(*obj.position[:2], obj.rotation[2], *dims, triangles=triangles))
        memo[key] = (runtime, own)
        return own

    def object_cells(self, objectid):
        """The cells one object occupies (the cells occupied_cells unions for
        it), from the same per-object memo; empty off land or for a type
        that occupies nothing."""
        if self.kind != "land":
            return frozenset()
        memo = getattr(self, "_occupied_memo", None)
        if memo is None:
            memo = self._occupied_memo = {}
        return document_module.MapDocument._own_cells(self, self.object(objectid), memo, memo) or frozenset()

    def shield_cells(self):
        """{(x, y): bits} of the cells raised base shields occupy as
        secondary occupants (placement_tools.shield_ring_cells, pass52)."""
        from .placement_tools import shield_ring_cells
        cells = {}
        if self.kind == "land":
            for obj in self.objects:
                shield = self.shield_occupation(obj.type_crc)
                if shield:
                    for cell in shield_ring_cells(obj.position[0], obj.position[1], shield[0]):
                        cells[cell] = cells.get(cell, 0) | int(shield[1])
        return cells

    def obstacle_cells(self, *, exclude=()):
        blocked = set()
        if self.kind == "land":
            for obj in self.objects:
                if obj.objectid not in exclude:
                    blocked.update(self._footprint_cells(obj.type_crc, obj.position, obj.rotation[2]))
        return blocked

    def placement_positions(self, positions, *, cell_snap=False, type_crc=None, heading=0., headings=None,
                            cell_snaps=None):
        from .placement_tools import resolve_placement_positions
        snaps = cell_snap if cell_snaps is None else any(cell_snaps)
        return resolve_placement_positions(
            positions, position_at=lambda x, y: kernel.object_position(self.tree, self.heights, x, y, 0.),
            kind=self.kind, passability=self.passability,
            blocked=self.obstacle_cells() if snaps else set(),
            bounds=self.playable_bounds() if snaps and self.kind == "land" else None,
            footprint=self.known_footprint(type_crc) if snaps and self.kind == "land" and type_crc is not None else None,
            heading=heading, headings=headings, cell_snap=cell_snap, cell_snaps=cell_snaps)

    def place_object(self, provider, choice, x, y, *, heading=0., label="Place object", z=None,
                     cell_snap=False):
        return self.place_objects(provider, choice, [(x, y)], heading=heading, label=label,
                                  z=z, cell_snap=cell_snap)[0]

    def place_objects(self, provider, choice, positions, *, heading=0., label="Place objects",
                      z=None, cell_snap=False, headings=None, cell_snaps=None, choices=None, zs=None):
        """Place ``choice`` at each position, in one object transaction.

        ``choices`` (one per position, Phase 7 spline placement) places
        several types in the same transaction; it never snaps to cells.
        ``zs`` (one per position, space maps only: M9's Z spread) stages each
        z through the same ``object_position(..., keep_z=True)`` and space
        bounds check a single ``z`` uses."""
        positions = tuple(positions)
        if zs is not None:
            zs = tuple(zs)
            if self.kind != "space":
                raise ValueError("Per-object z is for space maps")
            if len(zs) != len(positions):
                raise ValueError("Each placement position needs a z")
            if z is not None:
                raise ValueError("Pass one z or one per position, not both")
        if choices is not None:
            choices = tuple(choices)
            if len(choices) != len(positions):
                raise ValueError("Each placement position needs a type")
            if cell_snap or (cell_snaps is not None and any(cell_snaps)):
                raise ValueError("Mixed-type placement does not snap to cells")
        individual = headings is not None or cell_snaps is not None
        headings = (heading,) * len(positions) if headings is None else tuple(headings)
        if len(headings) != len(positions):
            raise ValueError("Each placement position needs a heading")
        if cell_snaps is not None:
            cell_snaps = tuple(cell_snaps)
            if len(cell_snaps) != len(positions):
                raise ValueError("Each placement position needs a snap setting")
        index, template = provider.resolve(choice)
        if choices is None:
            resolved = ((index, template),) * len(positions)
        else:
            # One resolution per distinct type (setdefault would evaluate
            # resolve() for every position).
            by_choice = {choice: (index, template)}
            for c in choices:
                if c not in by_choice:
                    by_choice[c] = provider.resolve(c)
            resolved = tuple(by_choice[c] for c in choices)
        crc = kernel.import_kernel_module("crc").eaw_crc32(choice.name)
        points = self.placement_positions(positions, cell_snap=cell_snap, type_crc=crc, heading=heading,
                                          headings=headings if individual else None,
                                          cell_snaps=cell_snaps)
        if z is not None:
            points = [point if self.kind == "land" and (cell_snap if cell_snaps is None else cell_snaps[n])
                      else kernel.object_position(self.tree, self.heights, *point[:2], z, keep_z=True)
                      for n, point in enumerate(points)]
        if zs is not None:
            points = [kernel.object_position(self.tree, self.heights, *point[:2], zs[n], keep_z=True)
                      for n, point in enumerate(points)]
        populate = kernel.import_kernel_module("ted_populate")
        ids = populate.allocate_ids([obj.objectid for obj in self.objects], len(points))
        sources = (choice,) * len(positions) if choices is None else choices
        operations = [kernel.ObjectOperation("duplicate" if label == "Duplicate objects" else "place",
            oid, (*position, 0., 0., angle), index_, template_, source.source == "map")
            for oid, position, angle, (index_, template_), source in zip(ids, points, headings, resolved, sources)]
        if operations:
            self._apply_objects(operations, label)
        return ids

    def duplicate_objects(self, provider: "TemplateProvider", objectids: Sequence[int]) -> list[int]:
        operations: list[kernel.ObjectOperation] = []
        populate = kernel.import_kernel_module("ted_populate")
        ids = populate.allocate_ids([obj.objectid for obj in self.objects], len(objectids))
        for oid, new_id in zip(objectids, ids):
            obj = self.object(oid)
            index, template = provider.from_map(oid)
            operations.append(kernel.ObjectOperation("duplicate", new_id,
                (*obj.position, *obj.rotation), index, template, True))
        groups: dict[int, object_layers.CopiedGroup] = object_layers.copied_groups(self.sidecar, objectids)
        copied_sidecar: sidecars.Sidecar = object_layers.with_copied_groups(
            self.sidecar, groups.values(), dict(zip(objectids, ids))) if groups else self.sidecar
        self._apply_objects(operations, "Duplicate objects", copied_sidecar=copied_sidecar)
        return ids

    def replace_type(self, objectids: Iterable[int], provider: "TemplateProvider", choice: "TemplateChoice", *,
                     label: str = REPLACE_TYPE) -> ReplaceResult:
        """Replace each object with a fresh template of ``choice`` (P8-D3, X3).

        One undo entry keeps positions, rotations, owners and every other field
        the new type holds, deletes the old objects and remaps sidecar memberships.
        Existing team entries are retained; entries required by the destination
        are added. Unreadable or incompatible carried values refuse the whole
        command before anything is staged.
        """
        import dataclasses
        import math
        if not self.objects_editable:
            raise kernel.WriteRefusal("read-only-map", "Object editing is unavailable on this map")
        self._require_no_stroke("Finish the stroke first", joins_script=True)
        ids = tuple(objectids)
        if len(set(ids)) != len(ids):
            raise kernel.WriteRefusal("object-resolution", "An object is listed twice")
        sources = [self.object(oid) for oid in ids]
        index, template = provider.resolve(choice)
        name = choice.name.upper()
        target_crc = kernel.import_kernel_module("crc").eaw_crc32(choice.name)
        targets = [obj for obj in sources if obj.type_crc != target_crc]
        skipped = len(sources) - len(targets)
        if not targets:
            raise kernel.WriteRefusal("replace-type", f"Every target is already {name}")
        # Read every carried value now: an unreadable one refuses before staging.
        # Both behaviours are kept even when empty: the To template's own hint
        # or Starting Object must not reach an object that had none.
        carried = [(obj, self.carried_values(obj.objectid)) for obj in targets]
        # Each new object takes its source's exact position: the commit helper
        # clamps land coordinates to the grid, and Replace type never moves one.
        if self.kind == "land":
            positions = [tuple(float(v) for v in obj.position) for obj in targets]
            if not all(math.isfinite(v) for position in positions for v in position):
                raise kernel.WriteRefusal("invalid-position", "Position must be finite")
        else:
            positions = kernel.object_positions(self.tree, self.heights,
                                                [tuple(obj.position) for obj in targets], keep_z=True)
        indices = {}
        for team_entry in {obj.has_team_entry for obj in targets}:
            # A team-assignable destination must keep its placement template's
            # entry even when replacing a prop without one (kernel census gate).
            variant: Any = dataclasses.replace(template, team_entry=team_entry or template.team_entry)
            indices[team_entry] = (type(index)(index.editor_build, {variant.type_name: variant}), variant)
        # The Marker Hint and Starting Object writes, decided before anything is
        # staged from the To template's own record (every new object is that
        # record): a refusal here leaves the map untouched.
        behaviour_writes, dropped = self._behaviour_writes(
            [(obj.objectid, f"OBJECTID {obj.objectid}", values, template, name, obj.owner)
             for obj, values in carried], provider, required=_REPLACE_REQUIRED)
        with self._hold_notifications(), self.grouped(label):
            populate = kernel.import_kernel_module("ted_populate")
            new_ids = populate.allocate_ids([o.objectid for o in self.objects], len(targets))
            mapping = dict(zip((obj.objectid for obj in targets), new_ids))
            self._apply_objects([kernel.ObjectOperation(
                "place", new, (*position, *obj.rotation), *indices[obj.has_team_entry],
                choice.source == "map") for obj, new, position in zip(targets, new_ids, positions)], label)
            for obj, new in zip(targets, new_ids):
                if self.object(new).has_team_entry != (obj.has_team_entry or template.team_entry):
                    raise kernel.WriteRefusal(
                        "team-entry", f"{name} cannot keep the team entry of OBJECTID {obj.objectid}")
            for text, count in self._carry(
                    [(mapping[obj.objectid], values) for obj, values in carried], provider,
                    required=_REPLACE_REQUIRED, label=label,
                    behaviours={mapping[old]: writes for old, writes in behaviour_writes.items()},
                    sources={new: old for old, new in mapping.items()}, name=name).items():
                dropped[text] = dropped.get(text, 0) + count
            # The memberships move before the delete, whose prune would
            # otherwise drop them with the old ids.
            remapped = sidecars.remap_objects(self.sidecar, mapping)
            if remapped != self.sidecar:
                self.set_sidecar(remapped, label=label)
            self._apply_objects([kernel.ObjectOperation("delete", obj.objectid) for obj in targets], label)
        return ReplaceResult(mapping, skipped, dropped)

    def carried_values(self, objectid) -> Carried:
        """The values Replace type and Place prefab carry from ``objectid``;
        an unreadable Marker Hint or Starting Object refuses."""
        return self.carried_of((self.object(objectid),))[0]

    def carried_of(self, objects) -> tuple:
        """``carried_values`` of each ``ObjectInfo`` of ``objects`` (the
        current roster's), in one pass."""
        return tuple(Carried(carried_raw(obj), hint, pad)
                     for obj, (hint, pad) in zip(objects, self.behaviours_of(objects)))

    def behaviours_of(self, objects) -> tuple:
        """(Marker Hint, Starting Object) of each ``ObjectInfo`` of
        ``objects`` (the current roster's), read from the preview's parse;
        an unreadable one refuses. The part of ``carried_of`` that reads the
        document: the object table export reads it for every object at the
        command (about 2000 on a large map) and the rest in the worker."""
        marker_hint, starting_object = self.marker_hint, self.starting_object
        out = []
        for obj in objects:
            objectid, key = obj.objectid, "marker_hint"
            try:
                hint = marker_hint(objectid)
                key = "starting_object"
                pad = starting_object(objectid)
            except ValueError as exc:
                from .object_fields import field_for
                raise kernel.WriteRefusal("replace-type", f"OBJECTID {objectid}: cannot read the "
                                                          f"{field_for(key).label}: {exc}") from exc
            out.append((hint, pad))
        return tuple(out)

    def _behaviour_writes(self, items, provider, *, required):
        """Each new object's Marker Hint and Starting Object writes, decided
        before anything is staged. ``items`` are ``(key, who, Carried, To
        template, type name, owner)``. A carried value the type cannot hold
        is dropped and counted; where the template's own value would then
        stand in and cannot be cleared, a behaviour in ``required`` refuses
        and any other is counted as dropped. Returns ({key: [(field,
        value)]}, {label: count})."""
        from .object_fields import field_for
        held_by, writes_by, dropped = {}, {}, {}
        for key_, who, carried, template, name, owner in items:
            held = held_by.get(id(template))
            if held is None:
                held = held_by[id(template)] = _template_behaviours(template)
            writes = writes_by[key_] = []
            for key in ("marker_hint", "starting_object"):
                value = getattr(carried, key)
                field = field_for(key)
                empty = "" if key == "marker_hint" else 0
                new_value = held[key]
                template_set = new_value is not None and new_value != empty
                clearable = (not template_set
                             or _behaviour_writable(key, held, provider, template.type_name, owner, empty))
                if value is None or value == empty:
                    if not template_set:
                        continue
                    if clearable:
                        writes.append((field, empty))
                    elif key in required:
                        raise kernel.WriteRefusal(
                            "replace-type", f"{who} has no {field.label}; {name}'s "
                            f"{field.label} cannot be cleared on the new object")
                    else:
                        dropped[field.label] = dropped.get(field.label, 0) + 1
                elif _behaviour_writable(key, held, provider, template.type_name, owner, value):
                    writes.append((field, value))
                else:
                    # Dropped: the To template's own value must not stand in for it.
                    if template_set:
                        if clearable:
                            writes.append((field, empty))
                        elif key in required:
                            raise kernel.WriteRefusal(
                                "replace-type", f"{who}: its {field.label} cannot be "
                                f"carried and {name}'s cannot be cleared")
                    dropped[field.label] = dropped.get(field.label, 0) + 1
        return writes_by, dropped

    def _carry(self, pairs, provider, *, required, label, behaviours=None, sources=None, name=""):
        """Stage one ``_apply_objects`` writing to each new object of
        ``pairs`` ((new id, Carried)) the raw fields its type holds and its
        decided behaviour writes. A field the type cannot hold is dropped
        and counted, unless it is the owner and "owner" is in ``required``
        (then the whole command refuses), and so is a field name this editor
        does not carry. Returns the dropped labels and counts."""
        from . import object_fields
        from .object_fields import field_for, field_operations
        dropped, operations = {}, []
        for new, carried in pairs:
            who = f"OBJECTID {sources[new] if sources else new}"
            made = dict(self.object(new).fields)
            raw = dict(carried.raw)
            if ("owner" in required and made.get("object.owner") is not None
                    and raw.get("object.owner") is None):
                raise kernel.WriteRefusal("owner", f"{who} has no owner; {name} would give it one")
            for kernel_name, value in carried.raw:
                key = _CARRIED_KEY.get(kernel_name)
                if key is None:
                    dropped[kernel_name] = dropped.get(kernel_name, 0) + 1
                elif object_fields.field_gate(field_for(key), self, (new,))[0]:
                    operations.append(kernel.ObjectOperation("field", new, (kernel_name, value)))
                elif made.get(kernel_name) == value:
                    continue        # not writable here, but the new record already holds it
                elif key == "owner" and "owner" in required:
                    raise kernel.WriteRefusal("owner", f"{name} cannot hold an owner ({who})")
                else:
                    for dropped_key in (("reflection", "refraction") if key == "reflection" else (key,)):
                        text = field_for(dropped_key).label
                        dropped[text] = dropped.get(text, 0) + 1
            for field, value in (behaviours or {}).get(new, ()):
                operations.extend(field_operations(field, self, (new,), value))
        # Separate stagings: deletes shift the record occurrences an edit in
        # the same call resolved (the kernel refuses it as a conflict).
        if operations:
            self._apply_objects(operations, label)
        return dropped

    def placement_bounds(self):
        """(xmin, xmax, ymin, ymax), inclusive: where a placed object may
        stand. The land grid, or a space map's extent around its centre."""
        m = kernel._modules()
        if self.kind == "land":
            grid = m.terrain.read_height_grid(self.tree)
            cell = m.terrain.CELL_WORLD_UNITS
            return 0., (grid.width - 1) * cell, 0., (grid.height - 1) * cell
        width, height = kernel.space_extent(self.tree)
        return -width / 2, width / 2, -height / 2, height / 2

    def place_prefab(self, provider, placements, *, label=PLACE_PREFAB, absolute_z=False) -> PrefabResult:
        """Place every object of a prefab in one entry (P8-D5, X5): each new
        object of its placement's type at its x, y (z: the height above the
        ground on land, the z on space) and rotation, with its team entry
        when given, carrying every field its type holds; a field it cannot
        hold is dropped and counted, never refused. Placements off the map
        are left out and counted. Every template is resolved before anything
        is staged, so a refusal there changes nothing.

        ``absolute_z`` (the object table import, X7): a land z is the world
        z itself, and a z of None stands the object on the ground."""
        import dataclasses
        import math
        from dataclasses import replace as replaced
        if not self.objects_editable:
            raise kernel.WriteRefusal("read-only-map", "Object editing is unavailable on this map")
        self._require_no_stroke("Finish the stroke first", joins_script=True)
        placements = tuple(placements)
        m = kernel._modules()
        if self.kind == "land":
            grid = m.terrain.read_height_grid(self.tree)
            grid = replaced(grid, s16_values=tuple(int(v) for v in self.heights.ravel()))
            sampler = kernel.import_kernel_module("ted_heightmap")._terrain_height
        bounds = self.placement_bounds()
        inside = [p for p in placements
                  if all(math.isfinite(v) for v in (p.x, p.y, 0.0 if p.z is None else p.z, *p.rotation))
                  and (p.z is not None or absolute_z)
                  and bounds[0] <= p.x <= bounds[1] and bounds[2] <= p.y <= bounds[3]]
        off_map = len(placements) - len(inside)
        if not inside:
            raise kernel.WriteRefusal("prefab", "Every object of the prefab is off the map")
        resolved, indices = {}, {}
        for p in inside:
            if p.choice not in resolved:
                resolved[p.choice] = provider.resolve(p.choice)
            key = (p.choice, p.team_entry)
            if key not in indices:
                index, template = resolved[p.choice]
                if p.team_entry is not None and p.team_entry != template.team_entry:
                    template = dataclasses.replace(template, team_entry=p.team_entry)
                    index = type(index)(index.editor_build, {template.type_name: template})
                indices[key] = (index, template)
        positions = []
        for p in inside:
            if self.kind != "land":
                z = 0.0 if p.z is None else p.z
            elif absolute_z:
                z = float(sampler(grid, p.x, p.y)) if p.z is None else p.z
            else:
                z = float(sampler(grid, p.x, p.y)) + p.z
            positions.append(kernel.object_position(self.tree, self.heights, p.x, p.y, z, keep_z=True))
        behaviour_writes, dropped = self._behaviour_writes(
            [(n, f"Object {n + 1} of the prefab", p.carried, indices[(p.choice, p.team_entry)][1],
              p.choice.name.upper(), dict(p.carried.raw).get("object.owner"))
             for n, p in enumerate(inside)], provider, required=frozenset())
        with self._hold_notifications(), self.grouped(label):
            populate = kernel.import_kernel_module("ted_populate")
            ids = tuple(populate.allocate_ids([o.objectid for o in self.objects], len(inside)))
            self._apply_objects([kernel.ObjectOperation(
                "place", oid, (*position, *p.rotation), *indices[(p.choice, p.team_entry)],
                p.choice.source == "map") for oid, position, p in zip(ids, positions, inside)], label)
            for oid, p in zip(ids, inside):
                if p.team_entry is not None and self.object(oid).has_team_entry != p.team_entry:
                    raise kernel.WriteRefusal(
                        "team-entry", f"{p.choice.name.upper()} cannot keep the prefab's team entry")
            for text, count in self._carry(
                    [(oid, p.carried) for oid, p in zip(ids, inside)], provider, required=frozenset(),
                    label=label, behaviours={ids[n]: writes for n, writes in behaviour_writes.items()}).items():
                dropped[text] = dropped.get(text, 0) + count
        return PrefabResult(ids, off_map, dropped)

    def copy_objects(self, objectids: Iterable[int], *,
                     provider: "TemplateProvider | None" = None) -> list[ObjectClipboardEntry]:
        """Copy in caller selection order without changing history.

        A provider resolves templates immediately, as Duplicate does. Without
        one, capture the same normalized record bytes and resolve the name at
        paste time. Neither path needs a live source object after this call.
        Keep the type name and record for Paste's clone fallback. With game
        XML, Paste creates fresh objects and copies only arrangement and rotation.
        """
        from .templates import TemplateChoice
        objects = [self.object(oid) for oid in objectids]
        if not objects:
            return []
        groups: dict[int, object_layers.CopiedGroup] = object_layers.copied_groups(
            self.sidecar, [obj.objectid for obj in objects])
        f = np.float32
        sums = [f(0), f(0), f(0)]
        for obj in objects:
            sums = [f(total + f(value)) for total, value in zip(sums, obj.position)]
        reciprocal = f(f(1) / f(len(objects)))
        centre = [f(total * reciprocal) for total in sums]
        entries = []
        if provider is None:
            m = kernel._modules()
            templates = kernel.import_kernel_module("ted_templates")
            tree = m.format.parse(self.preview_bytes)
            pre = m.populate.preflight(tree)
            # One scan of the list for every id (resolve_objectid scans it per call).
            index_of = (m.objects.ObjectIndex(tree).resolve if hasattr(m.objects, "ObjectIndex")
                        else (lambda objectid: m.objects.resolve_objectid(tree, objectid)))
        for obj in objects:
            index = template = None
            record_bytes = b""
            if provider is not None:
                index, template = provider.from_map(obj.objectid)
                # Own the index mapping as well as the immutable record bytes.
                index = type(index)(index.editor_build, {template.type_name: template})
            else:
                row = index_of(obj.objectid)
                span = pre.object_list.body.children[row].src_span
                record_bytes = templates.normalize_record(
                    templates.upgrade_legacy_record(
                        self.preview_bytes[span.offset:span.offset + span.length]))
            relative = tuple(float(f(f(value) - c)) for value, c in zip(obj.position, centre))
            entries.append(ObjectClipboardEntry(obj, relative, tuple(obj.rotation),
                                                index, template, record_bytes, self.kind,
                                                copied_group=groups.get(obj.objectid)))
        return entries

    def paste_objects(self, provider: "TemplateProvider", clipboard: Sequence[ObjectClipboardEntry],
                      px: float, py: float, pz: float = 0.) -> list[int]:
        """Paste fresh types, or captured clones, in one object transaction."""
        self._write("paste_clone_count", 0)
        if not clipboard:
            return []
        from dataclasses import replace
        from .templates import TemplateChoice
        if provider.document is not self:
            from copy import copy
            provider = copy(provider)
            provider.document = self
        f = np.float32
        m = kernel._modules()
        kind = kernel.document_kind(self.tree)
        if kind == "land":
            grid = m.terrain.read_height_grid(self.tree)
            grid = replace(grid, s16_values=tuple(int(v) for v in self.heights.ravel()))
            bounds = (0., (grid.width - 1) * m.terrain.CELL_WORLD_UNITS,
                      0., (grid.height - 1) * m.terrain.CELL_WORLD_UNITS)
            sampler = kernel.import_kernel_module("ted_heightmap")._terrain_height
        else:
            width, height = kernel.space_extent(self.tree)
            bounds = (-width / 2, width / 2, -height / 2, height / 2)
        surviving = []
        point = tuple(f(value) for value in (px, py, pz))
        for entry in clipboard:
            x, y, z = (float(f(f(rel) + value)) for rel, value in zip(entry.position, point))
            if not (bounds[0] < x < bounds[1] and bounds[2] < y < bounds[3]):
                continue
            if kind == "land":
                z = float(sampler(grid, x, y))
            # Keep the explicitly computed z; never invoke the movement sampler.
            position = kernel.object_position(self.tree, self.heights, x, y, z, keep_z=True)
            index, template = entry.index, entry.template
            name = template.type_name if template is not None else provider.type_name(entry.source)
            in_map = True
            if provider.xml is not None:
                try:
                    index, template = provider.resolve(TemplateChoice(name, "xml"))
                    in_map = False
                except (kernel.WriteRefusal, KeyError):
                    pass
            if template is None:
                templates = kernel.import_kernel_module("ted_templates")
                template = templates.Template(name, entry.kind, entry.record_bytes, entry.source.has_team_entry)
                index = templates.TemplateIndex(templates.E2_PROVEN_EDITOR_BUILD, {name: template})
            surviving.append((entry, position, index, template, in_map))
        ids = m.populate.allocate_ids([obj.objectid for obj in self.objects], len(surviving))
        operations = [kernel.ObjectOperation("duplicate", oid, (*position, *entry.rotation),
                                               index, template, in_map)
                      for oid, (entry, position, index, template, in_map) in zip(ids, surviving)]
        if operations:
            groups: dict[int, object_layers.CopiedGroup] = {
                entry.source.objectid: entry.copied_group for entry, *_ in surviving if entry.copied_group is not None}
            copied_sidecar: sidecars.Sidecar = self.sidecar
            if groups:
                mapping: dict[int, int] = {survivor[0].source.objectid: oid for oid, survivor in zip(ids, surviving)}
                copied_sidecar = object_layers.with_copied_groups(self.sidecar, groups.values(), mapping)
            self._apply_objects(operations, "Paste objects", copied_sidecar=copied_sidecar)
        self._write("paste_clone_count", sum(in_map for _, _, _, _, in_map in surviving))
        self._notify(NOTHING)      # the paste count; the objects were notified above
        return ids

    def _reseat_candidates(self, offsets, bounds):
        r0, r1, c0, c1 = bounds
        return tuple(o for o in self.objects if o.objectid in offsets
                     and c0 - 1 <= min(max(o.position[0] / 20, 0), self.width - 1) <= c1
                     and r0 - 1 <= min(max(o.position[1] / 20, 0), self.height - 1) <= r1)

    def preflight_reseat(self, offsets, bounds, *, checked=()):
        """Check new candidates before a stamp and return their approved ids."""
        from . import fields
        objects = tuple(o for o in self._reseat_candidates(offsets, bounds) if o.objectid not in checked)
        if objects:
            if not self.objects_editable:
                raise kernel.WriteRefusal("read-only-map", "Objects cannot be seated on this terrain")
            kernel.preflight_object_moves(fields.view(self), (o.objectid for o in objects))
        return {o.objectid for o in objects}

    def reseat_objects(self, offsets, bounds):
        from .terrain import sample_height
        objects = self._reseat_candidates(offsets, bounds)
        if not objects:
            return 0
        world = self.heights.astype(np.float32) * self.height_scale
        operations = []
        for obj in objects:
            z = sample_height(world, *obj.position[:2]) + offsets[obj.objectid]
            # Compare the actual binary32 payload, with a small absolute
            # tolerance for interpolation noise. Do not stage unchanged objects
            # in the brush's rectangular bounds or gaps between stamps.
            z = float(np.float32(z))
            if abs(z - obj.position[2]) > 1e-5:
                operations.append(kernel.ObjectOperation("move", obj.objectid, (*obj.position[:2], z)))
        return len(operations) if operations and self._apply_objects(operations, "Seat objects") else 0

    def ground_offsets(self):
        """Each object's z minus the ground under it (``terrain.sample_heights``
        of the live heights), read before a height write so ``apply_shape``
        reseats objects keeping their height above the ground."""
        from .terrain import sample_heights
        objects = tuple(self.objects)
        if not objects or self.heights is None:
            return {}
        world = self.heights.astype(np.float32) * self.height_scale
        xy = np.array([o.position[:2] for o in objects], dtype=np.float64).reshape(-1, 2)
        ground = sample_heights(world, xy[:, 0], xy[:, 1])
        return {o.objectid: o.position[2] - float(z) for o, z in zip(objects, ground)}
