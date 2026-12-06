# MapDocument's script runs and agent steps: the owned record of a run (Ruling R18), its provenance
# checks, the stroke the run issues and the one-entry edit transaction. Does not own the run guard (document.py).

from collections.abc import Iterator
from contextlib import AbstractContextManager, contextmanager
import numpy as np
from . import kernel
from .changes import NOTHING, plane_change
from .history import CHANGED, REVERTED, Stroke, _set as _private_set, _unset as _private_unset
from .document import (AgentNotificationFailed, ATTRIBUTE_REPLACED, _bbox, CACHE_CHANGED, CAPTURE_REFUSAL, _CONTAINERS,
                       ENTRY_KEPT, _FrozenArray, HANDED_OUT, _items, _MISSING, NO_ENTRY_KEPT, OWNED, OWNED_ATTRIBUTES,
                       OWNED_LISTS, OWNED_PLANES, _OwnedPlane, PLANE_CHANGED, _reinstate_history,
                       _release_transaction_notifications, _same_contents, _same_items, SCRIPT_LABEL, SCRIPT_REFUSAL,
                       ScriptDirectWrite, _ScriptRun, UNRECORDED)
# Names tests patch, and names document.py defines below MapDocument, are read as
# document_module.NAME so patches reach this code and late names resolve at call time. Import document.py first.
from . import document as document_module


class MapDocumentScriptRuns:
    """The script run half of MapDocument; mixed into MapDocument, never used alone."""

    def _own(self, **values):
        """Set guarded attributes (OWNED) as the document's own change and
        record each value: the one record of what the document produced,
        which a script run's provenance check (``_check_provenance``)
        compares the live attributes with (Rulings R15, R18). Every replacement of an OWNED attribute in the
        document's code goes through here."""
        run = self._run
        if run is not None:
            run.touched = True              # an edit applied
        for name, value in values.items():
            self._write(name, value)       # public: refused to a script during a run (R29)
            self._owned[name] = value
            if run is not None and name in OWNED_PLANES:
                # A plane the document installs during a run: its copy and
                # metadata become the record, and it is handed out read-only.
                run.planes.pop(name, None)
                if value is not None:
                    run.planes[name] = _OwnedPlane(value)

    def _write(self, name, value):
        """The document's own write of its attribute ``name``: the one
        writer (Ruling R32). It goes round the public refusal (R29) and,
        during a script run, the run's record of the public state takes the
        new value, so the end check knows it for the document's own."""
        _private_set(self, name, value)
        run = self._run
        if run is not None and name == "light":
            run.frozen.pop(name, None)      # the document's own light plane (HANDED_OUT)
            if isinstance(value, np.ndarray):
                run.frozen[name] = _FrozenArray(value)
        if run is not None and name[:1] != "_" and name not in UNRECORDED:
            run.public[name] = value
            if type(value) in _CONTAINERS:
                run.contents[name] = (value, _items(value))
            else:
                run.contents.pop(name, None)

    def _check_public(self) -> str:
        """The public-state part of ``_check_provenance`` (Ruling R32): ""
        when every public attribute outside UNRECORDED is the object the
        record holds, none was added or deleted, and each recorded container
        holds its recorded items; else the refusal text. Identity only."""
        run = self._run
        public = run.public
        seen = 0
        for name, value in vars(self).items():
            if name[:1] == "_" or name in UNRECORDED:
                continue
            seen += 1
            if public.get(name, _MISSING) is not value:
                return ATTRIBUTE_REPLACED.format(name=name)
        if seen != len(public):
            missing = next(name for name in public if name not in vars(self))
            return ATTRIBUTE_REPLACED.format(name=missing)
        for name, (container, items) in run.contents.items():
            if not _same_contents(container, items):
                return CACHE_CHANGED.format(name=name)
        return ""

    def _restore_public(self):
        """A failed run's first step: the public state as the run found it
        (Ruling R32), every attribute the same object, a container the same
        items, a public name the script added removed, before anything
        reads them."""
        run = self._run
        live = vars(self)
        for name in [name for name in live if name[:1] != "_" and name not in UNRECORDED
                     and name not in run.start]:
            _private_unset(self, name)
        for name, value in run.start.items():
            if live.get(name, _MISSING) is not value:
                _private_set(self, name, value)
        for name, (container, items) in run.start_contents.items():
            if _same_contents(container, items):
                continue
            if type(container) is dict:
                dict.clear(container)
                dict.update(container, items)
            elif type(container) is set:
                set.clear(container)
                set.update(container, items)
            else:
                container[:] = items

    def owned(self, name):
        """What the document's own code last set ``name`` (one of OWNED) to."""
        return self._owned.get(name)

    def adopt_owned(self):
        """Record the live OWNED values as the document's own: a script run
        starts from the document as it is."""
        for name in OWNED:
            self._owned[name] = getattr(self, name)

    def _begin_owned_run(self):
        """A script run starts from the document as it is: its live values
        become the owned record, each plane gets a private copy and is
        handed out read-only, and the pending lists' items are recorded."""
        self.adopt_owned()
        run = _ScriptRun()
        for name in OWNED_PLANES:
            plane = getattr(self, name)
            if plane is not None:
                run.planes[name] = _OwnedPlane(plane)
        run.memo = self._protected_memo
        light = getattr(self, "light", None)
        if isinstance(light, np.ndarray):
            run.frozen["light"] = _FrozenArray(light)
        if run.memo is not None:
            run.frozen["protected"] = run.start_mask = _FrozenArray(run.memo[1])
        run.history = self.history
        # The history's public fields at the start (R26): the commit uses
        # these settings, and both ends put the fields back to them.
        run.settings = {name: value for name, value in vars(self.history).items() if not name.startswith("_")}
        # The callback lists (object and items): no document-owned operation
        # registers a callback, so they stay as the run found them (R24).
        run.hooks = tuple((name, owner, owner.callbacks, tuple(owner.callbacks))
                          for name, owner in (("callbacks", self), ("history.callbacks", self.history)))
        # The public state (R32): references only, no copy of any plane.
        public = {name: value for name, value in vars(self).items()
                  if name[:1] != "_" and name not in UNRECORDED}
        run.public, run.start = public, dict(public)
        run.contents = {name: (value, _items(value)) for name, value in public.items()
                        if type(value) in _CONTAINERS}
        run.start_contents = dict(run.contents)
        self._run = run
        document_module._SCRIPT_THREAD.running = True       # construction refused in this thread (R22)
        self._record_lists()

    def _end_owned_run(self):
        """The run is over (committed, abandoned or verified): every plane's
        flag goes back to what it was, so the editor path is unchanged."""
        run, self._run = self._run, None
        if run is None:
            return
        document_module._SCRIPT_THREAD.running = False
        for record in run.planes.values():
            try:
                record.array.flags.writeable = record.writeable
            except ValueError:
                pass            # not settable on this object (an array the run found read-only)

    def _record_lists(self):
        """The pending lists as the document's own operations left them."""
        self._run.lists = {name: (getattr(self, name), tuple(getattr(self, name))) for name in OWNED_LISTS}

    def _check_provenance(self) -> str:
        """The one provenance check of a script run (Ruling R18): "" when
        every guarded attribute, the history's stroke (the run's own, R21),
        the callback lists (R24),
        each plane, pending list and the protect mask cache is what the
        document's own operations produced, and the public state is its
        record (``_check_public``, R32), else the refusal text. Every document-owned operation and savepoint calls it
        on entry, and the run's end calls it; outside a run it is ""."""
        run = self._run
        if run is None:
            return ""
        owned = self._owned
        for name in OWNED_ATTRIBUTES:
            if getattr(self, name, _MISSING) is not owned.get(name):
                return ATTRIBUTE_REPLACED.format(name=name)
        if getattr(self, "history", _MISSING) is not run.history:
            return ATTRIBUTE_REPLACED.format(name="history")
        if getattr(self.history, "stroke", _MISSING) is not run.stroke:
            return ATTRIBUTE_REPLACED.format(name="history.stroke")
        for name, owner, items_list, items in run.hooks:
            if getattr(owner, "callbacks", _MISSING) is not items_list or not _same_items(items_list, items):
                return ATTRIBUTE_REPLACED.format(name=name)
        frozen = run.frozen
        for name in HANDED_OUT:             # every array the document hands out
            if name in OWNED_PLANES:
                live, record = getattr(self, name, _MISSING), run.planes.get(name)
                if record is None:
                    if live is not None:
                        return PLANE_CHANGED.format(name=name)
                    continue
                if (live is not record.array or not record.intact() or live.flags.writeable
                        or not np.array_equal(live, record.copy)):
                    return PLANE_CHANGED.format(name=name)
            elif name == "protected":
                memo = self._protected_memo
                if memo is not None:
                    record = frozen.get(name)
                    if (record is None or record.array is not memo[1] or not record.intact()
                            or not self._mask_intact(memo)):
                        return CACHE_CHANGED.format(name=name)
            else:
                live, record = getattr(self, name, _MISSING), frozen.get(name)
                if record is None:
                    if live is not None:
                        return CACHE_CHANGED.format(name=name)
                elif live is not record.array or not record.intact():
                    return CACHE_CHANGED.format(name=name)
        for name, (items_list, items) in run.lists.items():
            live = getattr(self, name, _MISSING)
            if live is not items_list or not _same_items(live, items):
                return ATTRIBUTE_REPLACED.format(name=name)
        # The public state (R32) at the same points: live gates read it
        # (objects_editable and bounds_frame read doc.errors), so a change
        # put back before the end is refused at the operation it served.
        return self._check_public()

    def _owned_call(self, method, *args, **kwargs):
        """Run a document-owned operation at depth 0 of a script run: the
        provenance check first, the pending lists recorded on the way out."""
        run = self._run
        self._require_provenance()
        run.depth += 1
        try:
            return method(*args, **kwargs)
        finally:
            run.depth -= 1
            if not run.depth:
                self._record_lists()

    def _require_provenance(self):
        text = self._check_provenance()
        if text:
            raise ScriptDirectWrite(text)

    @staticmethod
    def _mask_intact(memo):
        (_, shape), mask = memo
        return (mask.dtype == np.bool_ and mask.shape == shape and mask.flags.c_contiguous
                and not mask.flags.writeable)

    def _run_plane(self, name):
        """The owned copy History.capture reads during a script run: a plane
        the run owns, else a WriteRefusal before anything is touched, so the
        private record never holds a window of another plane (Ruling R28).
        A name that is not a plain string is refused unread."""
        record = self._run.planes.get(name) if type(name) is str else None
        if record is None:
            raise kernel.WriteRefusal("script", CAPTURE_REFUSAL)
        return record.copy

    def _plane_source(self, name):
        """Where snapshots read a plane: the owned copy during a script run
        (Ruling R18 (b)), the live plane otherwise."""
        run = self._run
        if run is not None:
            record = run.planes.get(name)
            if record is not None:
                return record.copy
        return getattr(self, name)

    def _write_window(self, name, rows, columns, values):
        """The document's one write of a plane window. During a run the
        owned copy takes it, and so does the live plane (verified on entry),
        whose flag is lifted for the write only."""
        run = self._run
        record = None if run is None else run.planes.get(name)
        if record is None:
            getattr(self, name)[rows, columns] = values
            return
        record.copy[rows, columns] = values
        run.touched = True                  # an edit applied
        plane = record.array
        plane.flags.writeable = True
        try:
            plane[rows, columns] = values
        finally:
            plane.flags.writeable = False

    def _install_planes(self):
        """Make every live plane the owned copy, never writing into an array
        that may have been changed: the handed-out object is written in place
        (whole) only while its metadata is its own and its flag can be
        lifted; otherwise an intact copy is installed through ``_own``.
        Returns the Change naming what the live planes now show differently."""
        change = NOTHING
        for name, record in list(self._run.planes.items()):
            live = getattr(self, name, _MISSING)
            plane = record.array
            if record.intact():
                window = None
                if live is plane:
                    differs = plane != record.copy
                    if not differs.any():
                        continue
                    window = _bbox(differs)
                try:
                    plane.flags.writeable = True
                except ValueError:
                    pass
                else:
                    try:
                        plane[...] = record.copy
                    finally:
                        plane.flags.writeable = False
                    if live is not plane:
                        self._write(name, plane)
                        self._owned[name] = plane
                    change = change.merge(plane_change(name, window))
                    continue
            # Broken in place (dtype, shape, strides): an intact copy, whole.
            self._own(**{name: record.copy.copy()})
            change = change.merge(plane_change(name, None))
        return change

    def _restore_windows(self, windows):
        """History's abandon during a run: the captured ``before`` windows go
        into the owned copies, which are then installed (``_install_planes``);
        returns what the install changed beyond those windows. Outside a run,
        the windows are written into the live planes as before (None)."""
        run = self._run
        if run is None:
            for name, plane in windows.items():
                getattr(self, name)[plane.rows, plane.columns] = plane.before
            return None
        for name, plane in windows.items():
            record = run.planes.get(name)
            if record is None:
                getattr(self, name)[plane.rows, plane.columns] = plane.before
            else:
                record.copy[plane.rows, plane.columns] = plane.before
        return self._install_planes()

    def _reinstall_owned(self):
        """A failed run's last step: every guarded value back to the owned
        record (every array of HANDED_OUT, attributes, the pending lists' items), the callback
        lists as the run found them (before the held notifications go out,
        so a callback the script registered is never called, R24), and the
        protect mask cache as the run found it (or dropped, if it was broken)."""
        run = self._run
        self._install_planes()
        for name in OWNED_ATTRIBUTES:
            value = self._owned.get(name)
            if getattr(self, name, _MISSING) is not value:
                self._write(name, value)
        for name in OWNED_PLANES:
            if name not in run.planes and getattr(self, name, _MISSING) is not None:
                self._write(name, None)  # a plane the map does not have stays absent
        for name, (items_list, items) in run.lists.items():
            if getattr(self, name, _MISSING) is not items_list or not _same_items(items_list, items):
                items_list[:] = items
                self._write(name, items_list)
        for _, owner, items_list, items in run.hooks:
            if not _same_items(items_list, items):
                items_list[:] = items
            if getattr(owner, "callbacks", _MISSING) is not items_list:
                # The private path: History refuses assignment during a run.
                _private_set(owner, "callbacks", items_list)
        # The arrays of HANDED_OUT past the planes: the
        # light plane as the document last set it (a fresh object with the
        # recorded metadata when the one handed out was changed), and the
        # protect mask the run found while it is intact (else dropped, to be
        # built again).
        for name in HANDED_OUT[len(OWNED_PLANES):]:
            if name == "protected":
                memo, record = run.memo, run.start_mask
                self._protected_memo = (memo if memo is not None and record is not None and record.intact()
                                        and self._mask_intact(memo) else None)
                continue
            record, live = run.frozen.get(name), getattr(self, name, _MISSING)
            if record is None:
                if live is not None:
                    self._write(name, None)
            elif live is not record.array or not record.intact():
                self._write(name, record.restored())

    def _issue_stroke(self, function, history, *args):
        """script_run's own stroke control: History's ``function`` (bound at
        import, so neither an instance attribute nor a class patch a script
        made can stand in for it: Ruling R25 (b)) called on ``history``. The token names that one function: the
        run guard admits it alone and spends the token on entry, so nothing
        it calls, a callback included, is admitted (Rulings R20, R22, R23)."""
        self._run_issued = function
        try:
            return function(history, *args)
        finally:
            self._run_issued = None

    def _require_no_stroke(self, message="Finish the stroke first", *, joins_script=False,
                           script_message=SCRIPT_REFUSAL):
        """The one "a stroke is open" refusal: ``message`` outside a script
        run; inside one, a command that ``joins_script`` (through ``grouped``)
        passes and any other refuses with ``script_message``. Inside a run it
        reads only the private run flag, never the script-reachable stroke
        or ``script_running`` (Ruling R22)."""
        if self._run is not None:
            if joins_script:
                return
            raise kernel.WriteRefusal("script", script_message)
        if self.history.stroke is None:
            return
        if self.script_running:
            if joins_script:
                return
            raise kernel.WriteRefusal("script", script_message)
        raise kernel.WriteRefusal("active-stroke", message)

    @contextmanager
    def script_run(self) -> Iterator[Stroke]:
        with self._edit_transaction(SCRIPT_LABEL) as stroke:
            yield stroke

    def agent_step(self, label: str) -> AbstractContextManager[Stroke]:
        self._require_no_stroke()
        return self._edit_transaction(label, agent_notifications=True)

    @contextmanager
    def _edit_transaction(self, label: str, *, agent_notifications: bool = False) -> Iterator[Stroke]:
        """An edit run as one undo entry with the supplied label or nothing (X12, P8-D8).
        Yields the open stroke. Any BaseException abandons the stroke (every
        captured window, the object snapshot, the clamps count and the redo
        stack restored) and is re-raised; a run that captured nothing is
        abandoned too, keeping the redo stack.

        The document's and the history's notifications are held for the
        whole run and go out once after it, when script_running is clear
        (Ruling R23): no callback, a script-registered one included, runs
        inside a run, and every consumer still hears of the commit or the
        abandon. Each hold is put back to the level the run found, so a
        nested hold that a second watchdog shot cut short cannot leave the
        views frozen.

        Whether the run changed anything is the private record's one
        outcome (``_ScriptRun.outcome``, Ruling R31), from bytes: nothing
        (a run that captured nothing, or only snapshots) rolls back with the
        redo stack kept; a change commits, even when the history keeps no
        entries; a write written back commits nothing and clears the redo
        stack, as any edit does. ``_run_verdict`` records the verdict for
        scripting.run's result (a change at max_entries=0 keeps no entry,
        and says so: Ruling R32)."""
        completed = False
        self._run_verdict = verdict = ""
        self._require_no_stroke()
        self.script_running = True
        clamps = self.clamps
        history = self.history
        held, history_held = self._held, history._hold_notifications()
        self._held = held + 1
        try:
            self._begin_owned_run()
            run = self._run
            stroke = self._issue_stroke(document_module._BEGIN_STROKE, history, label)
            run.stroke = stroke             # part of the owned record (R21)
            # The private transaction (R26): the redo stack the run found
            # leaves the public stroke, which only mirrors the run from here.
            run.label, run.redo_before = stroke.label, stroke.redo_before
            stroke.redo_before = ()
            try:
                yield stroke
                # The end of the run: the same provenance check (R18), the
                # public state included (R32).
                self._require_provenance()
            except BaseException:
                # Restores read only the owned record (R18 (b)) and the
                # private transaction (R26): the run's own history rolls
                # back what the run recorded, whatever the document, the
                # history's stroke or its settings hold now (R21).
                self._write("history", history)
                self._restore_public()      # first: the restore below reads them (R32)
                self._issue_stroke(document_module._ABANDON_STROKE, history)
                _reinstate_history(history, run.settings, keep=("stroke",))
                self._reinstall_owned()
                self._write("clamps", clamps)
                raise
            # Verified: the live document is the owned record, and no
            # script code runs from here on, so the commit reads the planes
            # and objects live; the transaction and the settings come from
            # the private record (R26).
            self._end_owned_run()
            _private_set(history, "stroke", None)
            settings = run.settings
            if run.empty():
                document_module._ROLL_BACK(history, run.entry())
                _reinstate_history(history, settings, keep=("stroke",))
                self._write("clamps", clamps)
            else:
                # The verdict and the commit cannot complete apart: both
                # run inside the recovery (Ruling R32), and the close takes
                # the verdict instead of comparing again. A failure in
                # either is rolled back from the private record (Ruling
                # R28): the stacks as the run found them (the close may have
                # pushed, evicted and dropped), the windows, the objects and
                # the redo stack restored, the settings and the clamps put
                # back; then it is raised, so the result says nothing
                # changed and is true.
                undo, dropped = history._undo[:], history._dropped[:]
                try:
                    outcome = run.outcome(self)
                    if outcome:
                        document_module._CLOSE(history, run.entry(), settings["max_entries"], settings["evicted"],
                                               outcome)
                    else:
                        document_module._ROLL_BACK(history, run.entry())
                except BaseException:
                    history._undo[:] = undo
                    _private_set(history, "_dropped", dropped)
                    _private_set(history, "stroke", None)
                    document_module._ROLL_BACK(history, run.entry())
                    _reinstate_history(history, settings, keep=("stroke",))
                    self._write("clamps", clamps)
                    raise
                if outcome:
                    _reinstate_history(history, settings, keep=("stroke", "evicted"))
                else:
                    _reinstate_history(history, settings, keep=("stroke",))
                    self._write("clamps", clamps)
                if outcome == CHANGED:
                    verdict = ENTRY_KEPT if settings["max_entries"] else NO_ENTRY_KEPT
                elif agent_notifications and outcome == REVERTED:
                    # A staged agent edit must clear Redo even if it wrote back the original content.
                    verdict = REVERTED
            completed = True
        finally:
            self._run_verdict = verdict
            self._end_owned_run()
            self._run_issued = None
            self.script_running = False
            notification_failures: list[str] | None = [] if agent_notifications and completed else None
            try:
                _release_transaction_notifications(self._release_notifications, held, notification_failures)
            finally:
                _release_transaction_notifications(history._release_notifications, history_held, notification_failures)
            if notification_failures:
                raise AgentNotificationFailed("; ".join(notification_failures))
