"""The Gameplay panel (Phase 7 W6): the map's gameplay objects by player,
the start and player counts and the marker warnings. One widget serves the
Legacy dock and the Modern right tab.

The rows update incrementally: a report is compared with the one shown and
only the rows whose object changed are touched. While the panel is hidden it
only records that the report is stale and catches up when shown.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

from PySide6.QtCore import QAbstractTableModel, QModelIndex, QPointF, Qt, Signal
from PySide6.QtGui import QStandardItem, QStandardItemModel
from PySide6.QtWidgets import (QAbstractItemView, QCheckBox, QDockWidget, QFormLayout, QFrame, QGroupBox, QHBoxLayout,
                               QLabel, QListWidget, QListWidgetItem, QPushButton, QScrollArea, QTableView,
                               QTreeView, QVBoxLayout, QWidget)

from .. import balance, drop_zones, gameplay
from .bindings import Binder, dock_context
from .theme.tokens import PANEL_ROW_GAP_PX
from .timers import call_later

if TYPE_CHECKING:
    from .main_window import MainWindow

COLUMNS = ("Kind", "Type", "ID", "Owner", "Position")
BALANCE_COLUMNS = ("Team", "Nearest pad", "Three nearest pads", "Nearest enemy start")
BALANCE_SETTINGS = ("gameplay.balance_class", "gameplay.balance_speed", "gameplay.balance_paths")
BALANCE_COMMANDS = ("gameplay.balance", "gameplay.balance_cancel")
BALANCE_STALE_LINE = "Stale: the map, the catalogue or the class changed since this report ran."


def _plural(label, map_kind):
    """A summary label's plural: "ies" for a "y" on space; land keeps
    Phase 7's pinned "s" ("Team familys")."""
    if map_kind == "space" and label.endswith("y"):
        return label[:-1] + "ies"
    return label + "s"


def distance_text(report, distance, other=None):
    """A distance at the report's Speed ("420 (8.4 s)"); "unreachable" for inf."""
    import math
    if distance is None or not math.isfinite(distance):
        return "unreachable"
    text = f"{distance:.0f}"
    seconds = report.seconds_of(distance)
    if seconds is not None:
        text += f" ({seconds:.1f} s)"
    return text if other is None else f"{text} to {other}"


class ReportTableModel(QAbstractTableModel):
    """A read-only table of a balance report's texts. A delivery replaces
    the rows in one reset (no per-cell items); the view asks only for the
    cells it paints. Qt.UserRole is the object a double-click selects."""

    def __init__(self, columns=(), parent=None):
        super().__init__(parent)
        self._columns = tuple(columns)
        self._row_headers = None
        self._texts = ()
        self._targets = ()

    def show(self, texts=(), targets=(), *, columns=None, row_headers=None):
        """Rows of texts and the parallel rows of target object ids."""
        self.beginResetModel()
        self._texts, self._targets = texts, targets
        if columns is not None:
            self._columns = tuple(columns)
        self._row_headers = row_headers
        self.endResetModel()

    def rowCount(self, parent=QModelIndex()):
        return 0 if parent.isValid() else len(self._texts)

    def columnCount(self, parent=QModelIndex()):
        return 0 if parent.isValid() else len(self._columns)

    def data(self, index, role=Qt.DisplayRole):
        if role == Qt.DisplayRole:
            return self._texts[index.row()][index.column()]
        if role == Qt.UserRole:
            return self._targets[index.row()][index.column()]
        return None

    def headerData(self, section, orientation, role=Qt.DisplayRole):
        if role != Qt.DisplayRole:
            return None
        if orientation == Qt.Horizontal:
            return self._columns[section] if section < len(self._columns) else None
        if self._row_headers is not None and section < len(self._row_headers):
            return self._row_headers[section]
        return str(section + 1)


def report_table(name, parent, columns=()):
    """A read-only view over a ReportTableModel."""
    view = QTableView(parent)
    view.setObjectName(name)
    view.setModel(ReportTableModel(columns, view))
    view.setEditTriggers(QAbstractItemView.NoEditTriggers)
    return view


def centre_and_select(window, objectids, position=None):
    """Select the objects and centre both views on the first visible one,
    or on world ``position`` (x, y) when none is (a finding without objects
    leaves the selection alone)."""
    objects = window.controllers.objects
    ids = [oid for oid in objectids if objects.visible(oid)]
    if objectids:
        objects.select(ids)
    doc = window.session.map_document
    if doc is None:
        return False
    obj = next((o for o in doc.objects if o.objectid == ids[0]), None) if ids else None
    if obj is not None:
        x, y = float(obj.position[0]), float(obj.position[1])
    elif position is not None:
        x, y = float(position[0]), float(position[1])
    else:
        return False
    window.controllers.camera.centre_on(x, y)
    view = getattr(window, "view", None)
    if view is not None and hasattr(view, "centerOn"):
        view.centerOn(QPointF(x / 20, -y / 20))
    return True


class GameplayRows(QStandardItemModel):
    """Rows grouped by player. ``rebuilds`` counts full rebuilds and
    ``row_updates`` the rows touched incrementally."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setHorizontalHeaderLabels(COLUMNS)
        self.document = None
        self.rows = {}         # objectid -> Row shown
        self.items = {}        # objectid -> first column item
        self.groups = {}       # player -> group item
        self.factions = None
        self.rebuilds = 0
        self.row_updates = 0

    def _owner_text(self, owner):
        if owner is None:
            return ""
        factions = self.factions
        return f"{owner} ({factions[owner]})" if factions and 0 <= owner < len(factions) else str(owner)

    def _group(self, player):
        item = self.groups.get(player)
        if item is None:
            item = QStandardItem()
            item.setEditable(False)
            item.setSelectable(False)
            item.setData(player, Qt.UserRole + 1)
            key = gameplay.player_key(player)
            position = sum(gameplay.player_key(other) < key for other in self.groups)
            self.invisibleRootItem().insertRow(position, [item] + [self._blank() for _ in COLUMNS[1:]])
            self.groups[player] = item
        return item

    @staticmethod
    def _blank():
        item = QStandardItem()
        item.setEditable(False)
        item.setSelectable(False)
        return item

    def _label_group(self, player):
        item = self.groups[player]
        item.setText(f"{gameplay.player_label(player, self.factions)} ({item.rowCount()})")

    def _cells(self, row):
        x, y = row.position[:2]
        texts = (gameplay.KIND_LABELS[row.kind], row.name, str(row.objectid), self._owner_text(row.owner),
                 f"{x:.0f}, {y:.0f}")
        cells = []
        for text in texts:
            item = QStandardItem(text)
            item.setEditable(False)
            item.setData(row.objectid, Qt.UserRole)
            item.setToolTip(f"{text} — {gameplay.KIND_CONFIDENCE[row.kind]}")
            cells.append(item)
        return cells

    def _remove(self, objectid):
        row = self.rows.pop(objectid)
        item = self.items.pop(objectid)
        group = self.groups[row.player]
        group.removeRow(item.row())
        if group.rowCount():
            self._label_group(row.player)
        else:
            self.invisibleRootItem().removeRow(group.row())
            del self.groups[row.player]

    def _add(self, row):
        group = self._group(row.player)
        cells = self._cells(row)
        # Keep each group in object-list order of ids.
        position = next((i for i in range(group.rowCount())
                         if group.child(i, 0).data(Qt.UserRole) > row.objectid), group.rowCount())
        group.insertRow(position, cells)
        self.rows[row.objectid], self.items[row.objectid] = row, cells[0]
        self._label_group(row.player)

    def rebuild(self, report, document):
        self.rebuilds += 1
        self.removeRows(0, self.rowCount())
        self.rows, self.items, self.groups = {}, {}, {}
        self.document = document
        self.factions = None if report is None else report.factions
        for row in () if report is None else report.rows:
            self._add(row)

    def show_report(self, report, document):
        """Bring the rows to ``report``: a new map or faction list rebuilds;
        otherwise only rows that differ are removed, added or replaced."""
        factions = None if report is None else report.factions
        if document is not self.document or factions != self.factions:
            self.rebuild(report, document)
            return
        wanted = {} if report is None else {row.objectid: row for row in report.rows}
        for objectid in [oid for oid, row in self.rows.items() if wanted.get(oid) != row]:
            self._remove(objectid)
            self.row_updates += 1
        for objectid, row in wanted.items():
            if objectid not in self.rows:
                self._add(row)
                self.row_updates += 1


class GameplayPanel(QWidget):
    def __init__(self, window: MainWindow, binder: Binder, parent: QWidget | None = None,
                 *, modern: bool = False) -> None:
        super().__init__(parent)
        self.setObjectName("gameplayPanel")
        self.window = window
        self.controller = window.controllers.gameplay
        self.scope = binder.scope(self)
        self._stale = True
        self._scheduled = False
        layout: QVBoxLayout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        body: QWidget = self
        if modern:
            # RightPanel inserts the tab title above this scroll area.
            scroll: QScrollArea = QScrollArea(self)
            scroll.setObjectName("gameplayScroll")
            scroll.setFrameShape(QFrame.Shape.NoFrame)
            scroll.setWidgetResizable(True)
            body = QWidget()
            layout.addWidget(scroll)
            layout = QVBoxLayout(body)
            layout.setContentsMargins(0, 0, 0, 0)
            layout.setSpacing(PANEL_ROW_GAP_PX)
            scroll.setWidget(body)
        self.header = QLabel(body)
        self.header.setObjectName("gameplayHeader")
        self.header.setWordWrap(True)
        layout.addWidget(self.header)
        self.tree = QTreeView(body)
        self.tree.setObjectName("gameplayRows")
        self.tree.setUniformRowHeights(True)
        self.tree.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.tree.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.tree.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.model = GameplayRows(self)
        self.tree.setModel(self.model)
        self.tree.doubleClicked.connect(self._row_activated)
        layout.addWidget(self.tree, 3)
        self.warnings_label = QLabel("Warnings", body)
        if modern:
            self.warnings_label.setProperty("role", "title")
        layout.addWidget(self.warnings_label)
        self.warnings = QListWidget(body)
        self.warnings.setObjectName("gameplayWarnings")
        self.warnings.setWordWrap(True)
        self.warnings.itemDoubleClicked.connect(self._warning_activated)
        layout.addWidget(self.warnings, 1)
        self.notes = QLabel(body)
        self.notes.setObjectName("gameplayNotes")
        self.notes.setWordWrap(True)
        self.notes.setProperty("role", "muted")
        layout.addWidget(self.notes)
        # M9: the space arrival lines' layer (view.arrival_visible), hidden on land.
        self.arrival_check = QCheckBox("Arrival guide lines", body)
        self.arrival_check.setObjectName("arrivalCheck")
        self.arrival_check.hide()
        self.scope.bind(self.arrival_check, "view.arrival_visible")
        layout.addWidget(self.arrival_check)
        # The reinforcement zones' layer (view.drop_zones_visible): drop rings on land (E4),
        # no-arrival circles on space (E12).
        self.zones_check = QCheckBox("Reinforcement zones", body)
        self.zones_check.setObjectName("zonesCheck")
        self.zones_check.setToolTip(drop_zones.NOTE)
        self.scope.bind(self.zones_check, "view.drop_zones_visible")
        layout.addWidget(self.zones_check)
        self._build_balance(layout, modern=modern)
        self._build_bounds(layout, modern=modern)
        if modern:
            # These views scroll independently. Keep their viewport heights stable
            # while the outer scroll area reflows word-wrapped report text.
            scrolling_views: tuple[QAbstractItemView, ...] = (
                self.tree, self.warnings, self.balance_table, self.balance_pairs, self.balance_targets,
            )
            for view in scrolling_views:
                view.setFixedHeight(view.sizeHint().height())
        self.scope._links.connect(self.controller.report_stale, self.report_stale)
        self.scope._links.connect(self.controller.balance_changed, self.balance_changed)
        self._balance_stale = True

    def _build_bounds(self, layout: QVBoxLayout, *, modern: bool) -> None:
        """The playable bounds' edge handles (X6): Drag playable bounds."""
        from .controls import build_control, configure_modern_form
        box = QGroupBox("Playable bounds", self)
        box.setObjectName("gameplayBounds")
        form = QFormLayout(box)
        _controller, setting = self.window.controllers.registry.setting("bounds.handles")
        self.bounds_handles = build_control(self.scope, "bounds.handles", setting, box, modern=modern)
        if modern:
            configure_modern_form(form)
            form.addRow(self.bounds_handles)
        else:
            form.addRow("", self.bounds_handles)
        layout.addWidget(box)

    def _build_balance(self, layout: QVBoxLayout, *, modern: bool) -> None:
        """The balance report (W6): class, Speed, paths, Run and Cancel, the
        state line, the labels and warnings, and the per-player table."""
        from .controls import build_control, configure_modern_form
        box = QGroupBox("Balance report", self)
        box.setObjectName("gameplayBalance")
        form = QFormLayout(box)
        if modern:
            configure_modern_form(form)
        form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        registry = self.window.controllers.registry
        self.balance_controls = {}
        for key in BALANCE_SETTINGS:
            _controller, setting = registry.setting(key)
            control: QWidget | None = build_control(self.scope, key, setting, box, modern=modern)
            assert control is not None, f"The Gameplay panel needs its own control for {key}"
            self.balance_controls[key] = control
            if modern and setting.type is bool:
                form.addRow(control)
            else:
                form.addRow("" if setting.type is bool else setting.label, control)
        buttons = QHBoxLayout()
        self.balance_buttons = {}
        for cid in BALANCE_COMMANDS:
            _controller, command = registry.command(cid)
            button = QPushButton(command.label, box)
            button.setObjectName(cid)
            button.setToolTip(command.description)
            self.scope.bind_command(button, cid)
            buttons.addWidget(button)
            self.balance_buttons[cid] = button
        form.addRow(buttons)
        self.balance_status = QLabel(box)
        self.balance_status.setObjectName("balanceStatus")
        self.balance_status.setWordWrap(True)
        if modern:
            self.balance_status.setTextFormat(Qt.TextFormat.PlainText)
            self.balance_status.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        form.addRow(self.balance_status)
        self.balance_labels = QLabel(box)
        self.balance_labels.setObjectName("balanceLabels")
        self.balance_labels.setWordWrap(True)
        self.balance_labels.setProperty("role", "muted")
        form.addRow(self.balance_labels)
        self.balance_table = report_table("balanceTable", box, BALANCE_COLUMNS)
        self.balance_table.verticalHeader().setVisible(False)
        self.balance_table.doubleClicked.connect(self._cell_activated)
        form.addRow(self.balance_table)
        self.balance_findings = QLabel(box)
        self.balance_findings.setObjectName("balanceFindings")
        self.balance_findings.setWordWrap(True)
        form.addRow(self.balance_findings)
        # W6's detail: every start-to-start distance, and each start's
        # distance to every pad and capture point (rows: targets).
        self.balance_detail_label = QLabel(box)
        self.balance_detail_label.setObjectName("balanceDetailLabel")
        self.balance_detail_label.setWordWrap(True)
        self.balance_detail_label.setProperty("role", "muted")
        form.addRow(self.balance_detail_label)
        self.balance_pairs = report_table("balancePairs", box)
        self.balance_pairs.doubleClicked.connect(self._cell_activated)
        form.addRow(QLabel("Start to start", box))
        form.addRow(self.balance_pairs)
        self.balance_targets = report_table("balanceTargets", box)
        self.balance_targets.doubleClicked.connect(self._cell_activated)
        form.addRow(QLabel("Start to pads and capture points", box))
        form.addRow(self.balance_targets)
        layout.addWidget(box)

    # Updates.
    def report_stale(self):
        self._stale = True
        if self.isVisible() and not self._scheduled:
            self._scheduled = True
            call_later(0, self, self._idle_flush)

    def _idle_flush(self):
        self._scheduled = False
        if self.isVisible():
            self.flush()

    def showEvent(self, event):
        super().showEvent(event)
        if self._stale:
            self.flush()
        if self._balance_stale:
            self.show_balance()

    def balance_changed(self):
        self._balance_stale = True
        if self.isVisible():
            self.show_balance()

    def show_balance(self):
        """Show the controller's balance state and report."""
        self._balance_stale = False
        controller = self.controller
        report = controller.balance
        self.balance_status.setText(controller.balance_message)
        if report is None:
            self.balance_labels.setText("")
            self.balance_findings.setText("")
            self.balance_detail_label.setText("")
            self.balance_table.model().show()
            for detail in (self.balance_pairs, self.balance_targets):
                detail.model().show(columns=())
            return
        lines = list(report.labels) + list(report.warnings)
        if controller.balance_stale:
            lines.insert(0, BALANCE_STALE_LINE)
        self.balance_labels.setText("\n".join(lines))
        texts, targets = [], []
        for entry in report.table:
            enemy = None if entry.nearest_enemy_team is None else f"Team {entry.nearest_enemy_team:02d}"
            pad = None if entry.nearest_pad_id is None else f"pad {entry.nearest_pad_id}"
            texts.append((f"Team {entry.team:02d}", distance_text(report, entry.nearest_pad, pad),
                          distance_text(report, entry.three_pads), distance_text(report, entry.nearest_enemy, enemy)))
            pad_target = entry.objectid if entry.nearest_pad_id is None else entry.nearest_pad_id
            targets.append((entry.objectid, pad_target, entry.objectid, entry.objectid))
        self.balance_table.model().show(texts, targets)
        findings = []
        if report.spreads:
            findings.append("Spread: " + ", ".join(f"{balance.COLUMNS[column]} {value * 100:.0f} %"
                                                  for column, value in report.spreads.items()))
        if report.contested:
            findings.append("Contested: " + ", ".join(str(oid) for oid in report.contested))
        if report.unreachable:
            findings.append("Unreachable: " + ", ".join(str(oid) for oid in report.unreachable))
        self.balance_findings.setText("\n".join(findings))
        self._show_details(report)

    def _show_details(self, report):
        """The start-to-start matrix and the start-to-target table, with
        the class and Speed labels (every value at the report's Speed)."""
        self.balance_detail_label.setText("\n".join(report.labels))
        teams = [team for team, _oid in report.starts]
        start_ids = dict(report.starts)
        headers = [f"Team {team:02d}" for team in teams]
        texts = [tuple("-" if a == b else distance_text(report, report.start_pairs.get((min(a, b), max(a, b)), math.inf))
                       for b in teams) for a in teams]
        row_ids = tuple(start_ids[b] for b in teams)
        self.balance_pairs.model().show(texts, [row_ids] * len(teams), columns=headers, row_headers=headers)
        targets = sorted(report.kinds.items(), key=lambda item: (item[1] is not gameplay.Kind.PAD, item[0]))
        texts = [tuple(distance_text(report, report.targets.get((team, oid), math.inf)) for team in teams)
                 for oid, _kind in targets]
        self.balance_targets.model().show(texts, [(oid,) * len(teams) for oid, _kind in targets], columns=headers,
                                          row_headers=[f"{gameplay.KIND_LABELS[kind]} {oid}" for oid, kind in targets])

    def _cell_activated(self, index):
        """Double-click on a balance cell: centre on and select its object."""
        objectid = index.data(Qt.UserRole)
        if objectid is not None:
            centre_and_select(self.window, [objectid])

    def flush(self):
        """Show the current report (read now if the map or catalogue changed)."""
        self._stale = False
        failure = None
        try:
            report = self.controller.marker_report()
        except Exception as exc:
            report, failure = None, exc
        self.model.show_report(report, self.window.session.map_document)
        self.tree.expandAll()
        self._show_summary(report)
        if failure is not None:
            from ..kernel import error_message
            self.notes.setText(f"The gameplay report failed: {error_message(failure)}")

    def _show_summary(self, report):
        self.arrival_check.setVisible(report is not None and report.kind == "space")
        if report is None:
            self.header.setText("Open a map to list its gameplay objects.")
            self.warnings.clear()
            self.notes.setText("")
            return
        players = "not set" if report.num_players is None else str(report.num_players)
        counts = {kind: sum(row.kind is kind for row in report.rows) for kind in gameplay.kinds_for(report.kind)}
        self.header.setText(
            f"Players (num_players): {players} · consecutive Team base markers: {report.consecutive_starts}\n"
            + ", ".join(f"{_plural(gameplay.KIND_LABELS[kind], report.kind)}: {count}"
                        for kind, count in counts.items()))
        self.warnings.clear()
        for warning in report.warnings:
            item = QListWidgetItem(f"{warning.message} [{warning.confidence}]")
            item.setData(Qt.UserRole, tuple(warning.objectids))
            item.setData(Qt.UserRole + 1, warning.code)
            item.setToolTip(item.text())
            self.warnings.addItem(item)
        self.warnings_label.setText(f"Warnings ({len(report.warnings)})")
        self.notes.setText("\n".join(report.notes))

    def warning_texts(self):
        return [self.warnings.item(i).text() for i in range(self.warnings.count())]

    # Activation.
    def _row_activated(self, index):
        objectid = index.siblingAtColumn(0).data(Qt.UserRole)
        if objectid is not None:
            centre_and_select(self.window, [objectid])

    def _warning_activated(self, item):
        centre_and_select(self.window, item.data(Qt.UserRole) or ())

    def release(self):
        self.scope.release()


class GameplayDock(QDockWidget):
    """The Legacy dock around the shared panel."""

    def __init__(self, parent=None, controllers=None, binder=None):
        super().__init__("Gameplay", parent)
        self.setObjectName("gameplayDock")
        _controllers, binder = dock_context(parent, controllers, binder)
        self.panel = GameplayPanel(parent, binder, self)
        self.setWidget(self.panel)

    def release(self):
        panel = getattr(self, "panel", None)
        if panel is not None:
            panel.release()
