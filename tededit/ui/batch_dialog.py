"""The Batch dialog (Phase 8 X12, M12 Decision 8): modeless, one instance
(``MainWindow.batch_dialog`` creates or raises it).

The dialog holds only its inputs (the map list, the snippet choice, the
output folder and Overwrite originals); everything else is the controller's
(``hub.scripting``): the whole-run refusal (``batch_refusal``), the planned
targets shown before Run (``batch_targets``), the time limit, and the current
job's rows and progress, keyed by the map's index in the run. Its slots are
bound methods connected in ``__init__`` and disconnected in ``release()``.
Closing the dialog while a batch runs cancels it.

Under the results, a read-only details pane shows the selected row in full
(M13 verification criteria): its message, then what the snippet printed and, for a failed
map, the traceback (``MapResult.message`` and ``output``). The Details cell
keeps the one-line message, with the same full text as its tooltip.
"""

from __future__ import annotations

import os
from pathlib import Path

from PySide6.QtWidgets import (QAbstractItemView, QCheckBox, QComboBox, QDialog, QFormLayout, QHBoxLayout,
                               QHeaderView, QLabel, QLineEdit, QListWidget, QPlainTextEdit, QProgressBar,
                               QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget)

from .. import batch
from .console_panel import button, commit_limit, limit_box, limit_reason, show_limit

OVERWRITE_NOTE = "Each original is replaced; a backup is kept beside it"
MAP_PATTERN = "Maps (*.ted)"
COLUMNS = ("Map", "Result", "Details")
FOLDER_UNREADABLE = "The folder {name} could not be read: {error}"


def _key(path) -> str:
    return os.path.normcase(str(Path(path).resolve()))


def details_text(message: str, output: str) -> str:
    """A row's full text: its message, then (after a blank line) what the
    snippet printed and any traceback."""
    output = output.rstrip()
    return f"{message}\n\n{output}" if output else message


class BatchDialog(QDialog):
    """Maps, Snippet, Output folder, Overwrite originals, Time limit; Run and
    Cancel; the progress bar and the results table; Close."""

    def __init__(self, controller, parent=None):
        super().__init__(parent)
        self.controller = controller
        self.setModal(False)
        self.setWindowTitle("Batch run")
        self.setObjectName("batchDialog")
        self.resize(640, 520)
        self._maps = []                 # resolved paths, in the order added, no file twice
        self._details = []              # each shown row's full text, by row index
        self._showing_job = controller.batch_running()
        self._directory = ""
        layout = QVBoxLayout(self)

        layout.addWidget(QLabel("Maps"))
        self.map_list = QListWidget()
        self.map_list.setObjectName("mapList")
        self.map_list.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        layout.addWidget(self.map_list, 1)
        row = QHBoxLayout()
        self.add_maps_button = button("Add maps...", self._add_maps_clicked, "addMapsButton")
        self.add_folder_button = button("Add folder...", self._add_folder_clicked, "addFolderButton")
        self.remove_button = button("Remove", self._remove_clicked, "removeButton")
        self.clear_button = button("Clear", self._clear_clicked, "clearButton")
        for widget in (self.add_maps_button, self.add_folder_button, self.remove_button, self.clear_button):
            row.addWidget(widget)
        row.addStretch(1)
        layout.addLayout(row)

        form = QFormLayout()
        self.snippet_box = QComboBox()
        self.snippet_box.setObjectName("snippetBox")
        self.snippet_box.currentIndexChanged.connect(self._inputs_changed)
        form.addRow("Snippet", self.snippet_box)
        self.library_reason = QLabel("")
        self.library_reason.setObjectName("libraryReason")
        self.library_reason.setWordWrap(True)
        form.addRow(self.library_reason)
        output = QWidget()
        output_row = QHBoxLayout(output)
        output_row.setContentsMargins(0, 0, 0, 0)
        self.output_line = QLineEdit()
        self.output_line.setObjectName("outputLine")
        self.output_line.setReadOnly(True)
        self.output_line.setPlaceholderText("Choose a folder for the written maps")
        self.choose_button = button("Choose...", self._choose_clicked, "chooseButton")
        output_row.addWidget(self.output_line, 1)
        output_row.addWidget(self.choose_button)
        form.addRow("Output folder", output)
        self.overwrite_box = QCheckBox("Overwrite originals")
        self.overwrite_box.setObjectName("overwriteBox")
        self.overwrite_box.toggled.connect(self._inputs_changed)
        form.addRow(self.overwrite_box)
        self.overwrite_note = QLabel(OVERWRITE_NOTE)
        self.overwrite_note.setObjectName("overwriteNote")
        self.overwrite_note.setWordWrap(True)
        form.addRow(self.overwrite_note)
        self.limit_box = limit_box(controller, "batchLimit")
        self.limit_box.changed.connect(self._limit_typed)
        self.limit_box.editingFinished.connect(self.commit_limit)
        form.addRow("Time limit (s)", self.limit_box)
        layout.addLayout(form)

        self.reason = QLabel("")
        self.reason.setObjectName("reason")
        self.reason.setWordWrap(True)
        layout.addWidget(self.reason)
        row = QHBoxLayout()
        self.run_button = button("Run", self._run_clicked, "runButton")
        self.cancel_button = button("Cancel", self._cancel_clicked, "cancelButton")
        row.addWidget(self.run_button)
        row.addWidget(self.cancel_button)
        self.progress = QProgressBar()
        self.progress.setObjectName("progressBar")
        row.addWidget(self.progress, 1)
        layout.addLayout(row)

        self.table = QTableWidget(0, len(COLUMNS))
        self.table.setObjectName("resultsTable")
        self.table.setHorizontalHeaderLabels(COLUMNS)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.verticalHeader().setVisible(False)
        self.table.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.currentCellChanged.connect(self._current_changed)
        layout.addWidget(self.table, 2)
        self.details = QPlainTextEdit()
        self.details.setObjectName("detailsText")
        self.details.setReadOnly(True)
        self.details.setPlaceholderText("Select a map to see its details")
        layout.addWidget(self.details, 1)
        row = QHBoxLayout()
        row.addStretch(1)
        self.close_button = button("Close", self.close, "closeButton")
        row.addWidget(self.close_button)
        layout.addLayout(row)

        self._listening = True
        for signal, slot in self._connections():
            signal.connect(slot)
        self._show_progress(0, 0)
        self.reread_library()

    def _connections(self):
        controller = self.controller
        return ((controller.library_changed, self.reread_library),
                (controller.batch_changed, self._batch_changed),
                (controller.batch_progress, self._show_progress),
                (controller.limit_changed, self._limit_changed),
                (controller.console_text_changed, self._console_text_changed))

    # -- the inputs ---------------------------------------------------------------------------

    def source(self) -> tuple:
        """The chosen item's identity, (kind, name) (Ruling R17)."""
        data = self.snippet_box.currentData()
        return batch.CONSOLE_SOURCE if data is None else batch.source_identity(data)

    def output(self):
        return self.output_line.text() or None

    def inputs(self):
        """(maps, source, output, overwrite) as the controller takes them."""
        return (tuple(self._maps), self.source(), self.output(), self.overwrite_box.isChecked())

    def _add(self, paths):
        known = {_key(path) for path in self._maps}
        for path in paths:
            path = Path(path).resolve()
            if _key(path) in known:
                continue
            known.add(_key(path))
            self._maps.append(path)
            self.map_list.addItem(str(path))
            self._directory = str(path.parent)
        self._inputs_changed()

    def _add_maps_clicked(self, _checked=False):
        paths = self.controller.prompts.choose_open_many("Add maps", self._directory, MAP_PATTERN)
        if paths:
            self._add(paths)

    def _add_folder_clicked(self, _checked=False):
        folder = self.controller.prompts.choose_folder("Add a folder of maps", self._directory)
        if not folder:
            return
        folder = Path(folder)
        try:
            found = [p for p in folder.iterdir() if p.suffix.lower() == ".ted" and p.is_file()]
        except OSError as exc:      # gone, or not readable: nothing is added
            self.controller.report("warning", FOLDER_UNREADABLE.format(name=folder.name or str(folder),
                                                                       error=exc.strerror or exc))
            return
        self._add(sorted(found, key=lambda p: p.name.casefold()))

    def _remove_clicked(self, _checked=False):
        rows = sorted({self.map_list.row(item) for item in self.map_list.selectedItems()}, reverse=True)
        for row in rows:
            self.map_list.takeItem(row)
            del self._maps[row]
        self._inputs_changed()

    def _clear_clicked(self, _checked=False):
        self.map_list.clear()
        self._maps.clear()
        self._inputs_changed()

    def _choose_clicked(self, _checked=False):
        folder = self.controller.prompts.choose_folder("Output folder", self.output_line.text() or self._directory)
        if folder:
            self.output_line.setText(str(Path(folder)))
            self._inputs_changed()

    def _limit_typed(self):
        self._update()                      # Run and the reason follow every key; the save waits

    def commit_limit(self):
        """The edit ended (or a run starts, or the dialog or window closes):
        save the limit the box names."""
        commit_limit(self.limit_box, self.controller)

    def _console_text_changed(self):
        """The console's text is the "Console text" source's code: Run is
        re-derived when it changes."""
        if self.source() == batch.CONSOLE_SOURCE:
            self._inputs_changed()

    def _inputs_changed(self, *_):
        if not self.controller.batch_running():
            self._showing_job = False   # the table shows the new plan, not the last run
        self._update()

    # -- rereading the controller --------------------------------------------------------------

    def reread_library(self):
        """The snippet combo ("Console text" and the library's names) and the
        library's read-only reason. Each item's data is its identity, (kind,
        name) (Ruling R17), so a snippet named like the console caption is
        that snippet. A chosen snippet that left the library stays chosen,
        so Run says it is missing (the controller decides)."""
        library = self.controller.snippets()
        current = self.source()
        items = [(batch.CONSOLE_TEXT, batch.CONSOLE_SOURCE),
                 *((name, batch.snippet_source(name)) for name in library.names())]
        identities = [identity for _, identity in items]
        if current not in identities:
            items.append((current[1], current))
            identities.append(current)
        self.snippet_box.blockSignals(True)
        self.snippet_box.clear()
        for text, identity in items:
            self.snippet_box.addItem(text, identity)
        self.snippet_box.setCurrentIndex(identities.index(current))
        self.snippet_box.blockSignals(False)
        self.library_reason.setText(library.reason)
        self.library_reason.setVisible(bool(library.reason))
        self._update()

    def _limit_changed(self, limit):
        show_limit(self.limit_box, limit)
        self._update()

    def _batch_changed(self):
        """A job's rows moved (or a job replaced another): the inputs did
        not, so while the job's rows are shown only they and the buttons are
        redrawn (a poll tick that carries a row stays within its 1 ms; the
        reason is re-derived only when an input or the library changes)."""
        if self._showing_job:
            self._update_buttons(self.reason.text())
            self._show_rows()
        else:
            self._update()

    def _show_progress(self, done, total):
        self.progress.setRange(0, max(total, 1))
        self.progress.setValue(min(done, max(total, 1)))
        self.progress.setFormat(f"{done} of {total}")
        self._update_buttons(self.reason.text())     # the inputs did not move: only running did

    def reason_now(self) -> str:
        return limit_reason(self.limit_box) or self.controller.batch_refusal(*self.inputs())

    def _update_buttons(self, reason=None):
        running = self.controller.batch_running()
        if reason is None:
            reason = self.reason_now()
        self.reason.setText(reason)
        self.run_button.setEnabled(not reason and not running)
        self.cancel_button.setEnabled(running)

    def _update(self):
        overwrite = self.overwrite_box.isChecked()
        self.output_line.setEnabled(not overwrite)
        self.choose_button.setEnabled(not overwrite)
        self.overwrite_note.setVisible(overwrite)
        self.remove_button.setEnabled(bool(self._maps))
        self.clear_button.setEnabled(bool(self._maps))
        reason = self.reason_now()
        self._update_buttons(reason)
        if self._showing_job:
            self._show_rows()
        else:
            self._show_plan(reason)

    def _fill(self, rows):
        """``rows`` of (map, result, message, full text): the table's three
        columns, the Details cell's tooltip and the details pane."""
        self.table.setRowCount(len(rows))
        self._details = [texts[3] for texts in rows]
        for index, texts in enumerate(rows):
            for column, text in enumerate(texts[:3]):
                item = self.table.item(index, column)
                if item is None:
                    item = QTableWidgetItem(text)
                    self.table.setItem(index, column, item)
                elif item.text() != text:
                    item.setText(text)
                if column == 2 and item.toolTip() != texts[3]:
                    item.setToolTip(texts[3])
        self._show_details()

    def _current_changed(self, _row, _column, _previous_row, _previous_column):
        self._show_details()

    def _show_details(self):
        """The selected row's full text (none when no row is selected)."""
        row = self.table.currentRow()
        text = self._details[row] if 0 <= row < len(self._details) else ""
        if self.details.toPlainText() != text:
            self.details.setPlainText(text)

    def _show_plan(self, reason):
        """The planned targets before Run: each map's own refusal (none while
        a whole-run refusal holds, which the reason line says)."""
        if reason or not self._maps:
            self._fill([(path.name, "", "", "") for path in self._maps])
            return
        targets = self.controller.batch_targets(*self.inputs())
        self._fill([(target.source.name, "refused" if target.refusal else "", target.refusal, target.refusal)
                    for target in targets])

    def _show_rows(self):
        """The current job's rows by index; maps not run yet show their name."""
        results = {row.index: row for row in self.controller.batch_rows()}
        rows = []
        for index, path in enumerate(self.controller.batch_maps()):
            row = results.get(index)
            rows.append((path.name, "", "", "") if row is None
                        else (path.name, row.status, row.message, details_text(row.message, row.output)))
        self._fill(rows)

    # -- Run, Cancel, Close ---------------------------------------------------------------------

    def _run_clicked(self, _checked=False):
        self._update()
        if self.reason_now() or self.controller.batch_running():
            return
        self.commit_limit()             # the job takes the controller's limit
        shown = self._showing_job
        self._showing_job = True        # start_batch's own batch_changed shows the new job's rows
        if not self.controller.start_batch(*self.inputs()):
            self._showing_job = shown
        self._update()

    def _cancel_clicked(self, _checked=False):
        self.controller.cancel_batch()
        self._update()

    def release(self):
        """Stop following the controller and cancel a running batch (the
        dialog is closing)."""
        if not self._listening:
            return
        self._listening = False
        for signal, slot in self._connections():
            signal.disconnect(slot)
        if self.controller.batch_running():
            self.controller.cancel_batch()

    def done(self, result):
        self.commit_limit()
        self.release()
        super().done(result)
