# MapDocument's save side: the replay base and save points, autosave and recovery, the whole-file verification,
# staging and the guarded save, sidecar writes and save_copy. Does not own the kernel writers (kernel.py, verify.py).

import hashlib
import json
from dataclasses import replace
from pathlib import Path
import numpy as np
from . import kernel, object_layers, sidecar as sidecars, verify
from .collector import paused
from .document import (_copied_base, _extends, _independent_of_light_copy, _replay, _replay_planes, ROOT_COPIES_HELD,
                       SAVE_POINTS, SaveRefused, SaveResult, SIDECAR_SKIP, SIDECAR_VERBATIM, SIDECAR_WRITE)
# Names tests patch, and names document.py defines below MapDocument, are read as
# document_module.NAME so patches reach this code and late names resolve at call time. Import document.py first.
from . import document as document_module


class MapDocumentSave:
    """The save half of MapDocument; mixed into MapDocument, never used alone."""

    @property
    def _object_base_bytes(self):
        """The replay base of a state no save holds: the opened bytes with
        the light of each baking save since copied in, in the order of those
        saves (a save no longer makes the copy; a replay that needs it does,
        once, and the result is kept)."""
        while self._root_copies:
            self._copy_root_light()
        if self._root_refusal is not None:
            raise self._root_refusal.with_traceback(None)
        return self._root_base

    def _copy_root_light(self):
        """Copy the oldest owed bake's light into the replay base; a refusal
        replaces every copy still owed (each later one starts from it)."""
        try:
            self._root_base = kernel.retain_baked_lighting(self._root_base, self._root_copies[0])
        except Exception as exc:
            self._root_refusal = exc.with_traceback(None)
            self._root_copies = ()
            raise
        self._root_copies = self._root_copies[1:]

    def _reachable_operations(self):
        """The pending operations of every state undo, redo or the current
        one can show."""
        yield self.pending_operations
        for entry in (*self.history._undo, *self.history._redo):
            for state in (entry.objects_before, entry.objects_after):
                if state is not None:
                    yield state[4]

    def _settle_root(self):
        """When every reachable state extends the oldest save's operations,
        that save becomes the replay base of the states no save holds: no
        replay can reach the opened bytes or the lighting copies they owe (the
        oldest save holds the latest bake's light: a baking save resets the
        saves), so those are released. Cheap: identity checks only.

        A later baking save's light is then copied into that save's bytes
        instead of the opened bytes', so the base moves only past operations
        a copy commutes with (_independent_of_light_copy): every operation
        between the current base and that save must be one."""
        if not self._save_points:
            return
        prefix, saved = self._save_points[0]
        if self._root_prefix is prefix and not self._root_copies and self._root_refusal is None:
            return
        held = self._root_prefix
        if not _extends(prefix, held) or not all(map(_independent_of_light_copy, prefix[len(held):])):
            return
        if all(_extends(operations, prefix) for operations in self._reachable_operations()):
            self._root_prefix, self._root_base = prefix, saved
            self._root_copies, self._root_refusal = (), None

    @property
    def replay_base_pending(self):
        """Whether settle_replay_base has work: more owed lighting copies
        than ROOT_COPIES_HELD."""
        return len(self._root_copies) > ROOT_COPIES_HELD

    def settle_replay_base(self):
        """At idle (the window's settle, never in a save): release the
        opened bytes and their owed copies when nothing can replay from them,
        else make the oldest owed copy while more than ROOT_COPIES_HELD wait.
        The copy is the one a replay would make, from the same inputs in the
        same order; a refusal is kept for that replay (not raised here).
        Returns whether more copies wait."""
        self._settle_root()
        if self.replay_base_pending:
            try:
                self._copy_root_light()
            except Exception:
                pass            # kept in _root_refusal: the replay that needs the base raises it
        return self.replay_base_pending

    def _save_point(self, operations):
        """(the newest save whose operations ``operations`` extend, the
        operations after it), else (None, all of them)."""
        operations = tuple(operations)
        for point in reversed(self._save_points):
            if _extends(operations, point[0]):
                return point, operations[len(point[0]):]
        return None, operations

    def _replay_plan(self, operations):
        """((operations, bytes) a replay of ``operations`` starts from, the
        operations it replays): the newest save they extend, else the
        opened bytes with their lighting copies."""
        point, rest = self._save_point(operations)
        if point is not None:
            return point, rest
        prefix = self._root_prefix
        if not _extends(rest, prefix):
            # _settle_root released the base only when no reachable state
            # needed it; refuse rather than replay from another base.
            raise kernel.WriteRefusal("replay-base-released",
                                      "the edits do not extend the replay base; reopen the map")
        return (prefix, self._object_base_bytes), rest[len(prefix):]

    def _replay_operations(self):
        _, current, opened = self._replay_with_plan()
        return current, opened

    def _replay_with_plan(self, planes=None):
        point, operations = self._replay_plan(self.pending_operations)
        current, read, self._replay_checkpoint = _replay(
            point[1], operations, self.path, self.light, self.preview_bytes, self._replay_checkpoint,
            planes=planes)
        return point, current, read

    def _save_base(self):
        """Use verified previews when deferred planes commute with all intents.

        Object writes touch records/index entries; brush windows replace only
        terrain sample bits. Settings, features and transforms keep ordered
        replay: they can change terrain dependencies or whole-map layout.
        When the preview was staged from the save the replay starts from,
        only the intents since that save are deferred (the earlier ones are
        in its bytes), so only those decide.
        The original replay checkpoint and history snapshots stay intact.
        Returns (bytes, their terrain planes as kernel.terrain_planes keys).
        """
        if self.kind != "land":
            # Space saves retain the established bounds revalidation path.
            return self._replayed_planes()
        point, operations = self._save_point(self.pending_operations)
        if point is None or point is not self._preview_origin:
            operations = self.pending_operations
        for op in operations:
            if isinstance(op, kernel.PlaneOperation):
                continue
            if kernel._local_object_operation(op):
                edit = kernel.import_kernel_module("ted_edit")
                if (op.kind == "delete" and not edit.OBJECT_DELETE_VERIFIED
                        or op.kind in ("move", "rotate", "field") and not edit.OBJECT_WRITES_VERIFIED
                        or op.kind == "marker_hint" and not document_module.MARKER_HINT_WRITES_VERIFIED
                        or op.kind == "starting_object" and not document_module.STARTING_OBJECT_WRITES_VERIFIED):
                    return self._replayed_planes()
                if op.in_map:
                    from .templates import IN_MAP_DUPLICATE_VERIFIED
                    if not IN_MAP_DUPLICATE_VERIFIED:
                        return self._replayed_planes()
                continue
            return self._replayed_planes()
        # The planes open_document would read, from the preview's cached
        # read-only parse: no second parse, roster or feature decode.
        planes = kernel.terrain_planes(self.preview_bytes)
        # Undo can restore a pre-bake preview while the replay checkpoint keeps
        # saved lighting. Leave that reconciliation to the established path.
        if not np.array_equal(self.light, planes["light"]):
            return self._replayed_planes()
        return self.preview_bytes, planes

    def _replayed_planes(self):
        _, current, planes = self._replay_with_plan(kernel.terrain_planes)
        return current, planes

    def autosave_job(self):
        """Capture the current state and return a callable that stages it.

        The capture runs on the caller's thread; the callable may run on a
        worker. It returns map bytes that went through the same kernel replay
        and gates as save, and it never touches this document: not its file,
        its dirty state or its history.
        """
        if self.history.stroke is not None:
            raise SaveRefused("active-stroke", "finish the stroke before autosaving")
        point, operations = self._save_point(self.pending_operations)
        # The replay base's owed lighting copies, when the replay needs them,
        # are made on the worker (and not kept: the document's own replay
        # makes and keeps them).
        root = None
        if point is None:
            if self._root_refusal is not None:
                raise SaveRefused(getattr(self._root_refusal, "error_class", type(self._root_refusal).__name__),
                                  str(self._root_refusal))
            prefix = self._root_prefix
            if not _extends(operations, prefix):
                raise SaveRefused("replay-base-released", "the edits do not extend the replay base")
            root, operations = (self._root_base, self._root_copies), operations[len(prefix):]
        path, light, preview, checkpoint = self.path, self.light, self.preview_bytes, self._replay_checkpoint
        planes = {name: plane.copy() for name in ("heights", "layers", "passability")
                  if (plane := getattr(self, name)) is not None}
        check = self._check

        def stage():
            # The copy is the replay's, but it stands for this preview: an
            # unverified preview is never autosaved (the check runs here, on
            # the worker, when the idle verifier has not run it yet).
            document_module._require_verified(check)
            base = point[1] if root is None else _copied_base(*root)
            current, baseline, _ = _replay(base, operations, path, light, preview, checkpoint,
                                           planes=_replay_planes)
            changed = {name: plane for name, plane in planes.items()
                       if baseline.get(name) is not None and not np.array_equal(plane, baseline[name])}
            return kernel.stage_document(current, changed)
        return stage

    @property
    def source_digest(self):
        """SHA-256 of the file state this document's edits started from."""
        return hashlib.sha256(self.original_bytes).hexdigest()

    @classmethod
    def recover(cls, data: bytes, path: str | Path | None = None, *, source_digest=None,
                lighting_stale=False, map_sidecar=None, map_sidecar_sha256=None, **kwargs):
        """Open autosaved bytes as an unsaved edit of the map at ``path``.

        The document keeps ``path`` and is dirty against the file on disk, so
        Save writes the recovered state there and Revert reloads the original.
        ``source_digest`` is the digest of the file the edits started from;
        when the file on disk no longer matches it, ``source_changed`` is set
        and Save to ``path`` is refused with source-changed (Save As works).
        """
        document = cls(path, data, **kwargs)
        disk = None
        if document.path is not None and document.path.is_file():
            disk = document.path.read_bytes()
        document.source_changed = (disk is not None and source_digest is not None
                                   and hashlib.sha256(disk).hexdigest() != source_digest)
        # Save compares the disk with original_bytes before replacing it; an
        # empty value never matches an existing file.
        document.original_bytes = disk if disk is not None and not document.source_changed else b""
        document._saved_transform_state = (disk, *document._saved_transform_state[1:])
        document.recovered_lighting_stale = bool(lighting_stale and document.heights is not None)
        # The autosaved sidecar proves its bound data (path records, group
        # and layer members) belongs to these bytes only when its metadata
        # names their digest. Otherwise (no sidecar, legacy or mismatched
        # metadata, the map gone) every section's bound data is held before
        # anything uses it (sidecars.harden, the one recovery gate); the
        # held sidecar is what later autosaves keep.
        proven = map_sidecar is not None and map_sidecar_sha256 == hashlib.sha256(data).hexdigest()
        if map_sidecar is not None:
            # The disk sidecar stays the saved one; the autosaved one is the
            # document's, so it is dirty when they differ.
            value, messages = sidecars.from_json(map_sidecar)
        else:
            value, messages = document._raw_sidecar
        if not proven:
            from . import paths as recipes
            value = sidecars.harden(value, recipes.HOLD_RECOVERED)
        # Proven or not, members are then bound to the recovered bytes like
        # any open: a section the autosave copied unchanged (written by an
        # older build) names other bytes, so its own proofs decide.
        recovered, more = document._validated_sidecar(value, messages, data=data)
        document._own(sidecar=recovered)
        document.sidecar_messages = more
        return document

    # --- whole-file verification (real-time editing RT3, verify.py) -------

    def _check_after(self, staged, debts, operations):
        """The check of ``staged``, which one staging call produced from the
        current preview with ``operations``; ``debts`` is what that call's
        ``kernel.deferred_staging`` collected (None: unknown, verified only by a
        replay)."""
        return verify.PreviewCheck.after_edit(
            self._check, staged, debts, self._replay_route([*self.pending_operations, *operations]))

    def _replay_route(self, operations):
        """A callable that rebuilds the object preview the pending
        ``operations`` describe from the verified bytes it was staged from
        (the preview's origin: the opened bytes, a save or a replay's base),
        through the kernel's full gates. Brush windows after the last map
        transform stage at save, not into the preview, so they are left out."""
        (prefix, base), operations = self._preview_origin, tuple(operations)
        if not _extends(operations, prefix):
            # Not this preview's operations: nothing to rebuild it from (the
            # check then fails closed, as for any replay that differs).
            prefix, base = (), self._root_base
        operations = operations[len(prefix):]
        last = max((i for i, op in enumerate(operations) if isinstance(op, kernel.MapTransformOperation)),
                   default=-1)
        operations = tuple(op for i, op in enumerate(operations)
                           if i < last or not isinstance(op, kernel.PlaneOperation))

        def replay():
            return kernel.stage_operations_from(None, base, operations)[0]
        return replay

    @property
    def verification(self):
        """verify.VERIFIED, PENDING or FAILED: the state of the (bytes, tree)
        pair the document shows now. Undo and redo restore a pair together
        with its state; a failed pair cannot be saved or autosaved."""
        return verify.VERIFIED if self._check is None else self._check.state

    @property
    def verification_error(self):
        """Why the current pair failed verification, else None."""
        return None if self._check is None else self._check.error

    @property
    def verification_check(self):
        """The current pair's verify.PreviewCheck, None when verified."""
        return self._check

    def verify_now(self):
        """Run the current pair's owed checks on this thread; returns the state."""
        return verify.VERIFIED if self._check is None else self._check.ensure()

    @paused
    def replay_from_checkpoint(self):
        """Rebuild the preview from the last verified checkpoint: the saved
        or opened bytes, with every pending operation since replayed through
        the kernel's full gates (the save replay, without its resume point), and
        adopt that as one undoable entry. Brush windows replay too, so the
        new preview carries the planes as a map transform's does.

        Returns True when the replay changed the preview bytes. A kernel
        refusal leaves the document as it was (still unverified)."""
        self._require_no_stroke("Finish the stroke before replaying")
        origin, operations = self._replay_plan(self.pending_operations)
        current, opened, checkpoint = _replay(origin[1], operations, self.path, self.light, self.preview_bytes)
        settings = self._settings_snapshot(current)
        changed = current != self.preview_bytes
        self.begin_stroke("Replay from the verified state")
        self.history.capture_objects()
        self._object_preview_bytes, self._check = current, None
        self._preview_origin = origin
        self._replay_checkpoint = checkpoint
        model = opened.model
        self._own(objects=model.objects, decals=model.decals, tracks=model.tracks, zones=model.zones)
        self._settings_signature = settings
        self.layer_names = model.layer_names
        self.end_stroke()
        self._notify()
        return changed

    def _stage_current(self, *, recompute_lighting=False):
        """The bytes Save installs for the current state, through the kernel's
        replay and gates. Keeps the replay checkpoint for undo after save. The
        safe preview path coalesces independent terrain samples; other intents
        keep ordered brush windows (e.g. naming a slot before painting it).
        No field/record bytes are reconstructed by TED-Edit."""
        return self._stage_with_base(recompute_lighting=recompute_lighting)[0]

    def _stage_with_base(self, *, recompute_lighting=False):
        """_stage_current's bytes, the bytes it staged from and their planes."""
        replayed, base = self._save_base()
        planes = {name: getattr(self, name) for name in ("heights", "layers", "passability")
                  if base[name] is not None and not np.array_equal(getattr(self, name), base[name])}
        # Published: a save adopts the staged bytes, and the adopted state
        # (and a later lighting copy of a replay base) reads that parse.
        staged = kernel.stage_document(replayed, planes, recompute_lighting=recompute_lighting,
                                       publish=True)
        return staged, replayed, base

    def _saved_state(self, target, staged, replayed, base):
        """What save adopts from ``staged``: (tree, light, objects, decals,
        tracks, zones, layer names), as open_document(target, staged) reads it.

        When the staged bytes are the current preview (a save after object,
        feature or behaviour edits), the preview's cached parse, its planes and
        the document's own roster and features already describe exactly those
        bytes: no parse or roster decode. So they do when the save staged
        brush planes or a bake onto the preview: the kernel's differential
        gates proved that only those terrain samples (and the shadow flag)
        changed, and stage_document published the staged parse. Anything
        else opens the bytes."""
        if (staged is self.preview_bytes or replayed is self.preview_bytes) and self.kind == "land":
            try:
                light = (base if staged is replayed else kernel.terrain_planes(staged))["light"]
                return (kernel.parse_readonly(staged), light, self.objects, self.decals,
                        self.tracks, self.zones, kernel.layer_names(staged))
            except Exception:
                pass        # an unreadable plane or layer table: the open below decides
        opened = kernel.open_document(target, staged)
        # Published like an edit's read-back parse: the next edit stages from
        # these bytes, and the long-lived tree leaves the collector's scans.
        kernel._remember_readonly(staged, opened.tree)
        model = opened.model
        return opened.tree, model.light, model.objects, model.decals, model.tracks, model.zones, model.layer_names

    @paused
    def save(self, path: str | Path | None = None, *, backup: bool = True, recompute_lighting: bool = False,
             bake_when_clean: bool = False) -> SaveResult:
        # bake_when_clean: agents ask for a bake on an unchanged map; the editor's Save
        # of a clean map stays a no-op whatever its Recompute lighting setting says.
        bake_requested: bool = recompute_lighting and bake_when_clean
        target = self.path if path is None else Path(path)
        if target is None:
            raise SaveRefused("path-required", "choose a path for the untitled map")
        if self.path is None and not self.dirty:
            return self.save_copy(target, backup=backup, recompute_lighting=recompute_lighting)
        counts = self._changes()
        own = self.path is not None and target.resolve() == self.path.resolve()
        if not self.dirty and not bake_requested:
            return SaveResult(target, False, (), {}, self.clamps, False, self.lighting_stale)
        if self.history.stroke is not None:
            raise SaveRefused("active-stroke", "finish the stroke before saving")
        if own and target.exists():
            # Checked before the sidecar-only route too: a sidecar written
            # beside terrain another save installed would pair its records
            # with that terrain.
            try:
                changed = target.read_bytes() != self.original_bytes
            except OSError as exc:
                raise SaveRefused(type(exc).__name__, str(exc)) from exc
            if changed:
                raise SaveRefused("source-changed", "the map on disk changed since it was opened or saved")
        if own and not self.map_dirty and target.exists() and not bake_requested:
            return self._save_sidecar_only(target)
        try:
            # Before anything is staged or written: the preview's deferred
            # whole-file checks, synchronously when the idle verifier has
            # not run them. A failure marks the document unverified.
            document_module._require_verified(self._check)
            staged, replayed, base = self._stage_with_base(recompute_lighting=recompute_lighting)
            if staged is not self.preview_bytes and staged == self.preview_bytes:
                staged = self.preview_bytes        # equal bytes: keep the cached parse's key
            # All reads needed to adopt the saved state precede installation.
            tree, light, objects, decals, tracks, zones, names = self._saved_state(
                target, staged, replayed, base)
            outcome, seen = self._harden_before_install(target, own=own)
            backup_path = kernel.install_document(target, staged, backup=backup)
        except SaveRefused:
            raise
        except Exception as exc:
            raise SaveRefused(getattr(exc, "error_class", type(exc).__name__), str(exc)) from exc
        # Phase 3: the final sidecar, as phase 1 decided.
        written, error, state = self._write_sidecar(target, new_target=not own, outcome=outcome, roster=objects,
                                                    map_bytes=staged)
        if state is not None:
            self._sidecar_baseline.wrote(state)
        elif not own:
            self._sidecar_baseline.moved(seen)  # what phase 1 read or wrote there
        result = SaveResult(target, True, tuple(counts), counts, self.clamps,
                            recompute_lighting, self.lighting_stale and not recompute_lighting,
                            backup_path, len(self.pending_object_ops), len(self.pending_field_ops),
                            written, error)
        # The saved hint-zone leaf opens with these bytes next time; an
        # edit's zone decode skipped the disk cache.
        from .features import persist_zone_decode
        persist_zone_decode(tree)
        self.path, self.original_bytes, self.tree = target, staged, tree
        self.light = self._readonly(light)
        # The next replay starts from these bytes (they hold every operation
        # so far, the bake included); a replay of a state before this save
        # starts from an earlier save or the opened bytes, and a bake here
        # owes that base its light (_object_base_bytes copies it then).
        point = (tuple(self.pending_operations), staged)
        if recompute_lighting:
            if self._root_refusal is None:
                self._root_copies += (staged,)
            self._save_points = (point,)        # the earlier saves hold another light
        else:
            self._save_points = (*self._save_points, point)[-SAVE_POINTS:]
        self._preview_origin, self._replay_checkpoint = point, (staged, (), staged)
        self._settle_root()
        self._object_preview_bytes, self._check = staged, None
        self._own(objects=objects)
        self._saved_objects = self.objects
        self._saved_object_ops = tuple(self.pending_object_ops)
        self._own(decals=decals, tracks=tracks, zones=zones)
        self._saved_features = (self.decals, self.tracks, self.zones)
        self._saved_settings_signature = self._settings_signature
        self.layer_names = names
        self._saved = self._snapshots()
        self._saved_transform_state = self._transform_state
        if recompute_lighting:
            self._lit_heights = self.heights.copy()
            self.recovered_lighting_stale = False
        elif self._file_lit_heights is not None:
            self._lit_heights = self._file_lit_heights   # the in-session bake was not written
        self._file_lit_heights = None
        self.clamps = 0
        self._notify_saved()
        return result

    def _target_sidecar(self, path):
        """(state, parsed JSON or None, Sidecar) of the sidecar file at
        ``path``; the state is ABSENT when there is none. Any OSError
        refuses the save; a file that is not JSON (or not UTF-8) is read by
        nobody and parses to None."""
        try:
            raw = path.read_bytes()
        except FileNotFoundError:
            return sidecars.ABSENT, None, sidecars.Sidecar()
        except OSError as exc:
            raise SaveRefused("sidecar-read", f"{path.name}: {exc} (the map was not saved)") from exc
        digest = sidecars.state_of(raw)
        try:
            data = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, ValueError):
            return digest, None, sidecars.Sidecar()
        return digest, data, sidecars.from_json(data)[0]

    def _harden_before_install(self, target, *, own):
        """Phase 1 of every save that installs a map file (P8-K4, the
        two-phase rule). Returns (outcome, the state of the target's sidecar
        after this phase, as read or written). The outcome phase 3 honours:

        - ``SIDECAR_SKIP``: no path record on either side; the sidecar is
          written only when it changed (or the target is new), as before.
        - ``SIDECAR_WRITE``: a record on either side. The sidecar beside
          ``target`` now holds every record held (the file's own and this
          document's; written here unless it already did), and phase 3
          writes the final sidecar whatever changed.
        - ``SIDECAR_VERBATIM``: the file there is one this build cannot
          represent (a newer format, unreadable top level or paths), beside
          the map's own file, the document has no path record and its
          sidecar would not change it: phase 3 leaves it alone.

        Refuses before anything is installed: an existing sidecar that
        cannot be read (any OSError), a failed hardening write, and a file
        this build cannot represent beside another map, or beside its own
        when the document has a path record or would rewrite it."""
        from . import paths as recipes
        path = sidecars.path_for(target)
        mine = self.sidecar
        # Data bound to the map bytes, of any registered section (path
        # records, group and layer members): held on disk before the install.
        has_records = sidecars.bound(mine)
        digest, data, on_disk = self._target_sidecar(path)
        seen = digest                   # the target's state after this phase
        disk_records = sidecars.bound(on_disk)
        if data is not None and sidecars.unreadable_sections(on_disk, map_bound_only=True):
            if not own:
                raise SaveRefused("sidecar-foreign", f"{path.name} beside {target.name} was written by a newer "
                                  "TED-Edit (or cannot be read); save under another name")
            if has_records:
                raise SaveRefused("sidecar-newer", f"a newer TED-Edit has written this map's data ({path.name}); "
                                  "saving here would overwrite it, so save under another name")
            if not disk_records:
                if self.sidecar_dirty:
                    self._sidecar_baseline.guard(path, digest)
                    return SIDECAR_SKIP, seen     # this document read it: its own copy is written back
                return SIDECAR_VERBATIM, seen
            # Bound data of a readable section beside the unreadable one:
            # guarded and held below like any other (to_json keeps the
            # unreadable section verbatim).
        if own and (has_records or disk_records or self.sidecar_dirty):
            self._sidecar_baseline.guard(path, digest)
        if not has_records and not disk_records:
            return SIDECAR_SKIP, seen         # no record on either side: the file is left alone
        reason = recipes.HOLD_SAVING if own else recipes.HOLD_REPLACED
        disk = sidecars.harden(on_disk, reason)

        def key(item):                  # an item as written, whatever its hold reason
            return json.dumps({k: v for k, v in item.items() if k != "held"} if isinstance(item, dict) else item,
                              sort_keys=True)
        written = {key(item) for item in sidecars.to_json(disk).get("paths", {}).get("items", [])}
        # Only this document's paths that carry a record matter here: a
        # path without one pairs with no terrain (and would duplicate the
        # file's own entry for it).
        recorded = tuple(p for p in mine.paths if p.record is not None or p.raw_record is not None)
        extra_paths = tuple(p for p in sidecars.harden(replace(mine, protect=(), extra=(), paths=recorded),
                                                       recipes.HOLD_SAVING).paths
                            if key(recipes.path_to_json(p)) not in written)
        extra_raw = tuple(item for item in sidecars.harden(mine, recipes.HOLD_SAVING).raw_items
                          if key(json.loads(item[1])) not in written)
        end = len(disk.paths) + len(disk.raw_items) + len(extra_paths)     # after everything else
        hardened = replace(disk, paths=(*disk.paths, *extra_paths),
                           raw_items=(*disk.raw_items, *((end + i, text) for i, (_, text) in enumerate(extra_raw))))
        if data is None or sidecars.to_json(hardened) != data:
            try:
                seen = sidecars.write(path, hardened)
            except OSError as exc:
                raise SaveRefused("sidecar-write", f"{path.name}: {exc} (the map was not saved)") from exc
            if own:
                self._sidecar_baseline.wrote(seen)
        if own:
            self._saved_sidecar = None  # the file no longer holds the saved sidecar
        return SIDECAR_WRITE, seen

    def _write_sidecar(self, target, *, new_target, outcome=SIDECAR_SKIP, roster=None, map_bytes=None):
        """After the map is installed: write the sidecar beside ``target``
        when it changed, or when the target is new and either it holds
        something or the target already has a sidecar (Save As over another
        map: its sidecar must match the map now saved there). An empty
        sidecar is not written where no file exists. ``outcome`` is phase
        1's: SIDECAR_WRITE always writes (a record on either side; the file
        there holds them held), SIDECAR_VERBATIM never does. A sidecar with
        group or layer members is always written, with proofs of ``roster``
        (the objects installed). A failure does
        not raise: the map stays saved, the hardened file stays (every
        record held), and the sidecar dirty. Returns (written, error, the
        state written or None)."""
        path = sidecars.path_for(target)
        if outcome == SIDECAR_VERBATIM:
            return False, None, None
        members = roster is not None and object_layers.has_members(self.sidecar)
        if not (outcome == SIDECAR_WRITE or self.sidecar_dirty or members
                or (new_target and (not self.sidecar.empty or path.exists()))):
            return False, None, None
        if self.sidecar.empty and not path.exists():
            self._saved_sidecar = self.sidecar
            return False, None, None
        try:
            state = sidecars.write(path, self.sidecar if roster is None else sidecars.bind(
                self.sidecar, roster, None if map_bytes is None else hashlib.sha256(map_bytes).hexdigest()))
        except OSError as exc:
            # The file beside the map does not hold this sidecar: the
            # document stays dirty, so a retry rewrites it and the autosave
            # keeps its recovery copy.
            self._saved_sidecar = None
            return False, f"{path.name}: {exc}", None
        self._saved_sidecar = self.sidecar
        return True, None, state

    def _save_sidecar_only(self, target):
        """Save when only the sidecar changed: the map file is not touched
        (P8-D4, P8-K10). Nothing was saved when the write fails."""
        path = sidecars.path_for(target)
        written = False
        current, _, _ = self._target_sidecar(path)
        self._sidecar_baseline.guard(path, current)
        if not (self.sidecar.empty and current == sidecars.ABSENT):
            try:
                state = sidecars.write(path, sidecars.bind(self.sidecar, self.objects,
                                                           hashlib.sha256(self.original_bytes).hexdigest()))
            except OSError as exc:
                self._saved_sidecar = None      # dirty: a retry rewrites it (the file is unchanged)
                raise SaveRefused("sidecar-write", f"{path.name}: {exc}") from exc
            self._sidecar_baseline.wrote(state)
            written = True
        self._saved_sidecar = self.sidecar
        result = SaveResult(target, False, (), {}, self.clamps, False, self.lighting_stale,
                            sidecar_written=written)
        self._notify_saved()
        return result

    def save_copy(self, path: str | Path, *, backup: bool = True, recompute_lighting: bool = False) -> SaveResult:
        """Save As from source bytes, including an unchanged document.

        Dirty documents already stage their original bytes through save(). An
        unchanged copy must also run the gates before installing any bytes.
        """
        if self.dirty or (self.path is not None and Path(path).resolve() == self.path.resolve()):
            return self.save(path, backup=backup, recompute_lighting=recompute_lighting)
        if self.history.stroke is not None:
            raise SaveRefused("active-stroke", "finish the stroke before saving")
        target = Path(path)
        # An unchanged document shows a verified pair: the opened bytes, or
        # the saved ones, which passed the pre-save check (save above).
        try:
            staged = kernel.stage_document(self.original_bytes, {}, recompute_lighting=recompute_lighting)
            opened = kernel.open_document(target, staged)
            outcome, seen = self._harden_before_install(target, own=False)
            backup_path = kernel.install_document(target, staged, backup=backup)
        except SaveRefused:
            raise
        except Exception as exc:
            raise SaveRefused(getattr(exc, "error_class", type(exc).__name__), str(exc)) from exc
        self.path, self.original_bytes, self.tree = target, staged, opened.tree
        self.light = self._readonly(opened.model.light)
        if recompute_lighting:
            # The replay base owes this bake's light (_object_base_bytes);
            # the saves before it hold another light.
            if self._root_refusal is None:
                self._root_copies += (staged,)
            self._save_points, self._replay_checkpoint = (), None
        self._preview_origin = (tuple(self.pending_operations), staged)
        self._object_preview_bytes, self._check = staged, None
        if recompute_lighting:
            self._lit_heights = self.heights.copy()
            self.recovered_lighting_stale = False
        elif self._file_lit_heights is not None:
            self._lit_heights = self._file_lit_heights   # the in-session bake was not written
        self._file_lit_heights = None
        written, error, state = self._write_sidecar(target, new_target=True, outcome=outcome,
                                                    roster=opened.model.objects, map_bytes=staged)
        self._sidecar_baseline.moved(seen if state is None else state)
        result = SaveResult(target, True, (), {}, self.clamps, recompute_lighting,
                            self.lighting_stale, backup_path, sidecar_written=written, sidecar_error=error)
        self.clamps = 0
        self._notify_saved()
        return result
