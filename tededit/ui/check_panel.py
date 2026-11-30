"""The Check panel (Phase 7 W6): Check map's findings, shared by the Legacy
"Check Map" dock and the Modern "Check" tab.

Run (map.check, F7) starts the controller's check; the findings arrive
sorted errors, warnings, info. Clicking a finding selects its objects and
centres both views on it (or on its position). An edit marks the list
stale until the next run; a replaced map clears it.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QDockWidget, QFormLayout, QHBoxLayout, QLabel, QPushButton, QTreeWidget,
                               QTreeWidgetItem, QVBoxLayout, QWidget)

from .bindings import Binder, dock_context
from .gameplay_panel import centre_and_select

if TYPE_CHECKING:
    from .main_window import MainWindow

COLUMNS = ("Severity", "Rule", "Finding", "Place", "Confidence")
SEVERITY_LABELS = {"error": "Error", "warning": "Warning", "info": "Info"}
CHECK_SETTINGS = ("gameplay.check_on_save", "gameplay.check_buried_tolerance", "gameplay.symmetry_tolerance",
                  "gameplay.symmetry_height_tolerance")
STALE_LINE = "Stale: the map or the check's settings changed since this check ran."


class CheckPanel(QWidget):
    def __init__(self, window: MainWindow, binder: Binder, parent: QWidget | None = None,
                 *, modern: bool = False) -> None:
        super().__init__(parent)
        self.setObjectName("checkPanel")
        self.window = window
        self.controller = window.controllers.gameplay
        self.scope = binder.scope(self)
        self.shown_findings = None     # the findings the list shows (identity)
        self.rebuilds = 0              # list rebuilds (tests read it)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        row = QHBoxLayout()
        _controller, command = window.controllers.registry.command("map.check")
        self.run_button = QPushButton(command.plain_label, self)
        self.run_button.setObjectName("map.check")
        self.run_button.setToolTip(command.description)
        self.scope.bind_command(self.run_button, "map.check")
        row.addWidget(self.run_button)
        row.addStretch(1)
        layout.addLayout(row)
        from .controls import build_control, configure_modern_form
        form = QFormLayout()
        if modern:
            configure_modern_form(form, inset_px=0)
            form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        self.controls = {}
        registry = window.controllers.registry
        for key in CHECK_SETTINGS:
            _controller, setting = registry.setting(key)
            control: QWidget | None = build_control(self.scope, key, setting, self, modern=modern)
            assert control is not None, f"The Check panel needs its own control for {key}"
            self.controls[key] = control
            if modern and setting.type is bool:
                form.addRow(control)
            else:
                form.addRow("" if setting.type is bool else setting.label, control)
        layout.addLayout(form)
        self.status = QLabel(self)
        self.status.setObjectName("checkStatus")
        self.status.setWordWrap(True)
        if modern:
            self.status.setTextFormat(Qt.TextFormat.PlainText)
            self.status.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        layout.addWidget(self.status)
        self.list = QTreeWidget(self)
        self.list.setObjectName("checkFindings")
        self.list.setColumnCount(len(COLUMNS))
        self.list.setHeaderLabels(COLUMNS)
        self.list.setRootIsDecorated(False)
        self.list.setUniformRowHeights(True)
        self.list.setWordWrap(True)
        self.list.itemClicked.connect(self._finding_clicked)
        layout.addWidget(self.list, 1)
        self._stale = True
        self.scope._links.connect(self.controller.check_changed, self.check_changed)

    def check_changed(self):
        self._stale = True
        if self.isVisible():
            self.show_findings()

    def showEvent(self, event):
        super().showEvent(event)
        self.controller.recheck_inputs()      # inputs changed outside the editor (C10's preview)
        if self._stale:
            self.show_findings()

    def show_findings(self):
        """The controller's state line and findings; the list is rebuilt only
        for a new set of findings."""
        self._stale = False
        controller = self.controller
        lines = [controller.check_message] if controller.check_message else []
        if controller.findings is not None and controller.check_stale:
            lines.insert(0, STALE_LINE)
        self.status.setText("\n".join(lines))
        findings = controller.findings
        if findings is self.shown_findings:
            return
        self.shown_findings = findings
        self.rebuilds += 1
        self.list.clear()
        items = []
        for finding in findings or ():
            item = QTreeWidgetItem([SEVERITY_LABELS[finding.severity], finding.rule, finding.message,
                                    finding.place, finding.confidence])
            item.setData(0, Qt.UserRole, finding)
            item.setToolTip(2, finding.message)
            items.append(item)
        self.list.addTopLevelItems(items)

    def finding_rows(self):
        """(severity, rule, message) per row, in list order (tests read it)."""
        return [tuple(self.list.topLevelItem(i).text(c) for c in (0, 1, 2)) for i in range(self.list.topLevelItemCount())]

    def _finding_clicked(self, item, _column=0):
        finding = item.data(0, Qt.UserRole)
        if finding is not None:
            centre_and_select(self.window, finding.objectids, finding.position)

    def release(self):
        self.scope.release()


class CheckDock(QDockWidget):
    """The Legacy dock around the shared panel."""

    def __init__(self, parent=None, controllers=None, binder=None):
        super().__init__("Check Map", parent)
        self.setObjectName("checkDock")
        _controllers, binder = dock_context(parent, controllers, binder)
        self.panel = CheckPanel(parent, binder, self)
        self.setWidget(self.panel)

    def release(self):
        panel = getattr(self, "panel", None)
        if panel is not None:
            panel.release()
