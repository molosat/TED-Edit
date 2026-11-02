"""The Python console (Phase 8 X12, M12 Decision 8): one panel shared by the
Modern "Console" tab (added at the first ``RightPanel.show_console``) and the
Legacy ``ConsoleDock`` (hidden by default).

The panel holds no state of its own: the controller (``hub.scripting``) owns
the editor's text (``console_text``, written on every edit, Ruling R10 e),
the output log (``output_text()``, reread on every ``output_appended``, R10
d), the time limit and the snippet library as last read. Its slots are bound
methods connected in ``__init__`` and disconnected in ``release()``.

Ctrl+Return runs the editor's text only while the editor has focus (no
application shortcut, P8-Q5). The time limit is a ``NumberBox``: a text that
is not a whole number of seconds in range disables Run with the reason and
the controller is not called. A limit is saved when its edit ends (Return or
focus out) or a run starts, never per key: typing "3601" never saves "360".
"""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QFontDatabase, QTextCursor
from PySide6.QtWidgets import (QComboBox, QDockWidget, QFormLayout, QHBoxLayout, QLabel, QPlainTextEdit,
                               QPushButton, QVBoxLayout, QWidget)

from .. import scripting
from .bindings import dock_context
from .transfer_dialogs import NumberBox

LIMIT_REASON = "Time limit: type a number from {low} to {high}"
CONSOLE_TAB = "consolePanel"     # the panel's object name (Modern restores its tab by it)


def limit_box(controller, name):
    """The time limit's number box (1-3600 s, integer), showing the controller's."""
    box = NumberBox("int", scripting.MIN_LIMIT_S, scripting.MAX_LIMIT_S, controller.time_limit())
    box.setObjectName(name)
    return box


def limit_reason(box) -> str:
    """Why the box keeps Run disabled ("" when its text is a limit)."""
    if box.value() is not None:
        return ""
    return LIMIT_REASON.format(low=scripting.MIN_LIMIT_S, high=scripting.MAX_LIMIT_S)


def commit_limit(box, controller):
    """Save the limit ``box`` names (nothing while its text is not a limit,
    or names the saved one). Called only when an edit ends, a run starts or
    the window closes, never per key: "3601" never saves "360" on the way."""
    value = box.value()
    if value is not None and value != controller.time_limit():
        controller.set_time_limit(int(value))


def show_limit(box, limit):
    """Show the controller's limit unless the box already names it, or holds
    the user's unfinished text."""
    if box.value() == limit or box.value() is None:
        return
    box.blockSignals(True)
    box.setValue(limit)
    box.blockSignals(False)


def utf16_length(text) -> int:
    """``text``'s length in UTF-16 units (a QTextDocument position)."""
    return len(text.encode("utf-16-le")) // 2


def button(text, slot, name):
    widget = QPushButton(text)
    widget.setObjectName(name)
    widget.setAutoDefault(False)
    widget.clicked.connect(slot)
    return widget


class ConsoleEditor(QPlainTextEdit):
    """The script editor: monospace; Ctrl+Return (or Ctrl+Enter) asks for a
    run instead of adding a line."""

    run_requested = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("consoleEditor")
        self.setFont(QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont))
        self.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        self.setTabChangesFocus(False)

    def keyPressEvent(self, event):
        if (event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter)
                and event.modifiers() & Qt.KeyboardModifier.ControlModifier):
            event.accept()
            self.run_requested.emit()
            return
        super().keyPressEvent(event)


class ConsolePanel(QWidget):
    """The editor, Run, the snippet controls, the time limit, the output log
    and Clear output."""

    def __init__(self, controller, parent=None):
        super().__init__(parent)
        self.controller = controller
        self.setObjectName(CONSOLE_TAB)
        self._library_read = False      # the library is read when the panel is first shown
        self._writable = True
        layout = QVBoxLayout(self)
        self.editor = ConsoleEditor(self)
        self.editor.setPlainText(controller.console_text)
        self.editor.setPlaceholderText("Python: doc, selection, view, provider, write_plane, select, np, math")
        self.editor.textChanged.connect(self._text_changed)
        self.editor.run_requested.connect(self._run_clicked)
        layout.addWidget(self.editor, 2)

        row = QHBoxLayout()
        self.run_button = button("Run", self._run_clicked, "runButton")
        self.run_button.setToolTip("Run the editor's text on the open map (Ctrl+Return): one undo entry")
        row.addWidget(self.run_button)
        form = QFormLayout()
        self.limit_box = limit_box(controller, "consoleLimit")
        self.limit_box.changed.connect(self._limit_typed)
        self.limit_box.editingFinished.connect(self.commit_limit)
        form.addRow("Time limit (s)", self.limit_box)
        row.addLayout(form)
        row.addStretch(1)
        layout.addLayout(row)
        self.reason = QLabel("")
        self.reason.setObjectName("reason")
        self.reason.setWordWrap(True)
        layout.addWidget(self.reason)

        snippets_row = QHBoxLayout()
        snippets_row.addWidget(QLabel("Snippet"))
        self.snippet_box = QComboBox()
        self.snippet_box.setObjectName("snippetBox")
        self.snippet_box.setMinimumContentsLength(12)
        snippets_row.addWidget(self.snippet_box, 1)
        self.load_button = button("Load", self._load_clicked, "loadButton")
        self.save_button = button("Save...", self._save_clicked, "saveButton")
        self.delete_button = button("Delete...", self._delete_clicked, "deleteButton")
        for widget in (self.load_button, self.save_button, self.delete_button):
            snippets_row.addWidget(widget)
        layout.addLayout(snippets_row)
        self.library_reason = QLabel("")
        self.library_reason.setObjectName("libraryReason")
        self.library_reason.setWordWrap(True)
        self.library_reason.hide()
        layout.addWidget(self.library_reason)

        self.log = QPlainTextEdit(self)
        self.log.setObjectName("consoleLog")
        self.log.setReadOnly(True)
        self.log.setFont(QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont))
        self.log.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        self.log.setUndoRedoEnabled(False)   # appends and trims edit it in place: keep no history
        layout.addWidget(self.log, 3)
        self._shown = ""                # the log as shown last, and its length in UTF-16 units
        self._shown_units = 0
        self._shown_clears = None       # output_trim() as shown last (None: nothing shown yet)
        self._shown_trimmed = 0
        clear_row = QHBoxLayout()
        clear_row.addStretch(1)
        self.clear_button = button("Clear output", self._clear_clicked, "clearButton")
        clear_row.addWidget(self.clear_button)
        layout.addLayout(clear_row)

        self._listening = True
        for signal, slot in self._connections():
            signal.connect(slot)
        self._output_changed()
        self._update()

    def _connections(self):
        controller = self.controller
        return ((controller.output_appended, self._output_changed),
                (controller.library_changed, self.reread_library),
                (controller.limit_changed, self._limit_changed))

    # -- rereading the controller ---------------------------------------------------------

    def showEvent(self, event):
        super().showEvent(event)
        self.reread_text()
        if not self._library_read:
            self.reread_library()

    def reread(self):
        """The editor's text and the library from the controller (the
        console is being shown: another shell's panel or another window may
        have moved them)."""
        self.reread_text()
        self.reread_library()

    def reread_text(self):
        text = self.controller.console_text
        if self.editor.toPlainText() != text:
            self.editor.setPlainText(text)

    def _output_changed(self, _text=""):
        """Show ``output_text()`` (the cap trims the log's start and Clear
        empties it). Between two Clears the log only grows at its end and is
        trimmed at its start, so ``output_trim()`` says what to edit in place:
        the start trimmed since the last show is deleted and the new end
        inserted, work in proportion to those two, never to the log. After a
        Clear, or when the document does not hold what was shown, the log is
        shown whole."""
        log = self.controller.output_text()
        clears, trimmed = self.controller.output_trim()
        shown = self._shown
        dropped = trimmed - self._shown_trimmed
        kept = len(shown) - dropped
        if clears == self._shown_clears and dropped == 0 and len(log) == len(shown):
            return
        document = self.log.document()
        if (clears == self._shown_clears and dropped >= 0 and 0 <= kept <= len(log)
                and document.characterCount() - 1 == self._shown_units):    # one position per unit shown
            cursor = QTextCursor(document)
            units = self._shown_units
            if dropped:
                removed = utf16_length(shown[:dropped])
                cursor.setPosition(removed, QTextCursor.MoveMode.KeepAnchor)
                cursor.removeSelectedText()
                units -= removed
            added = log[kept:]
            cursor.movePosition(QTextCursor.MoveOperation.End)
            cursor.insertText(added)
            units += utf16_length(added)
        else:
            self.log.setPlainText(log)
            units = utf16_length(log)
        self._shown, self._shown_units = log, units
        self._shown_clears, self._shown_trimmed = clears, trimmed
        bar = self.log.verticalScrollBar()
        bar.setValue(bar.maximum())

    def reread_library(self):
        """The snippet combo and the read-only reason from ``snippets()``."""
        self._library_read = True
        library = self.controller.snippets()
        names = library.names()
        current = self.snippet_box.currentText()
        self.snippet_box.blockSignals(True)
        self.snippet_box.clear()
        self.snippet_box.addItems(names)
        if current in names:
            self.snippet_box.setCurrentIndex(names.index(current))
        self.snippet_box.blockSignals(False)
        self.library_reason.setText(library.reason)
        self.library_reason.setVisible(bool(library.reason))
        self._writable = library.writable
        self._update()

    def _limit_changed(self, limit):
        show_limit(self.limit_box, limit)
        self._update()

    def _update(self):
        reason = limit_reason(self.limit_box)
        self.reason.setText(reason)
        self.run_button.setEnabled(not reason)
        has_name = self.snippet_box.count() > 0
        writable = self._writable
        self.load_button.setEnabled(has_name)
        self.save_button.setEnabled(writable)
        self.delete_button.setEnabled(writable and has_name)

    # -- the controls ------------------------------------------------------------------------

    def _text_changed(self):
        self.controller.console_text = self.editor.toPlainText()

    def _limit_typed(self):
        self._update()                      # Run and the reason follow every key; the save waits

    def commit_limit(self):
        """The edit ended (or a run starts, or the window closes): save the
        limit the box names."""
        commit_limit(self.limit_box, self.controller)

    def _run_clicked(self, _checked=False):
        self._update()
        if limit_reason(self.limit_box):
            return                          # the controller is not called
        self.commit_limit()
        self.controller.run_console(self.editor.toPlainText())

    def _clear_clicked(self, _checked=False):
        self.controller.clear_output()

    def _load_clicked(self, _checked=False):
        code = self.controller.snippet_code(self.snippet_box.currentText())
        if code is not None:
            self.editor.setPlainText(code)  # textChanged writes console_text
            self.editor.setFocus(Qt.FocusReason.OtherFocusReason)

    def _save_clicked(self, _checked=False):
        code = self.editor.toPlainText()    # read before the name prompt
        self.controller.save_snippet(code)
        self.reread_library()

    def _delete_clicked(self, _checked=False):
        self.controller.delete_snippet(self.snippet_box.currentText())
        self.reread_library()

    def release(self):
        """Stop following the controller (the panel is going away)."""
        if not self._listening:
            return
        self._listening = False
        for signal, slot in self._connections():
            signal.disconnect(slot)


class ConsoleDock(QDockWidget):
    """The Legacy dock around the shared panel ("Python Console", hidden by
    default; Tools > Python console and the View menu show it)."""

    def __init__(self, parent=None, controllers=None, binder=None):
        super().__init__("Python Console", parent)
        self.setObjectName("consoleDock")
        controllers, _binder = dock_context(parent, controllers, binder)
        self.panel = ConsolePanel(controllers.scripting, self)
        self.setWidget(self.panel)

    def release(self):
        panel = getattr(self, "panel", None)
        if panel is not None:
            panel.release()
