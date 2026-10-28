"""The Prefabs panel (X5, P8-D5), shared by Modern's asset browser ("Prefabs"
chip) and Legacy's Prefabs dock: the starter prefabs, then the user's, as
icons; Place, Stop placing, Save selection as prefab..., Rename... and Delete
bound to the prefab commands. A double-click places. A binder control for
``prefabs.prefab`` (the current prefab's name)."""

import math

from PySide6.QtCore import QPointF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QIcon, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (QAbstractItemView, QGridLayout, QListView, QListWidget, QListWidgetItem,
                               QPushButton, QVBoxLayout, QWidget)

from ..prefabs import THUMBNAIL
from .theme import apply_theme

BUTTONS = (("prefabs.place", "Place"), ("prefabs.cancel", "Stop placing"),
           ("prefabs.save", "Save selection as prefab..."), ("prefabs.rename", "Rename..."),
           ("prefabs.delete", "Delete"))
ICON = 64


def _layout_pixmap(prefab):
    """The prefab drawn from its layout: a dot and a heading tick per
    object, fitted to the square."""
    pixmap = QPixmap(THUMBNAIL, THUMBNAIL)
    pixmap.fill(QColor("#1d232c"))
    objects = prefab.objects
    if not objects:
        return pixmap
    xs = [o.x for o in objects]
    ys = [o.y for o in objects]
    span = max(max(xs) - min(xs), max(ys) - min(ys), 1.0)
    margin = 16
    scale = (THUMBNAIL - 2 * margin) / span
    cx, cy = (max(xs) + min(xs)) / 2, (max(ys) + min(ys)) / 2
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    pen = QPen(QColor("#e8c547"), 2)
    painter.setPen(pen)
    painter.setBrush(QColor("#e8c547"))
    for o in objects:
        point = QPointF(THUMBNAIL / 2 + (o.x - cx) * scale, THUMBNAIL / 2 - (o.y - cy) * scale)
        painter.drawEllipse(point, 3.5, 3.5)
        # Heading 0 faces +y (placement_tools.facing_angle); screen y is down.
        theta = math.radians(o.rotation[2] + 90.0)
        painter.drawLine(point, point + QPointF(10 * math.cos(theta), -10 * math.sin(theta)))
    painter.end()
    return pixmap


def prefab_icon(prefab) -> QIcon:
    """The prefab's saved thumbnail, or, without one or with bytes that do
    not decode, its layout drawn."""
    if prefab.thumbnail:
        pixmap = QPixmap()
        if pixmap.loadFromData(prefab.thumbnail, "PNG") and not pixmap.isNull():
            return QIcon(pixmap)
    return QIcon(_layout_pixmap(prefab))


class PrefabPanel(QWidget):
    edited = Signal()
    committed = Signal()
    cancelled = Signal()

    def __init__(self, controller, parent=None):
        super().__init__(parent)
        self.controller = controller
        self.setObjectName("prefabPanel")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.list = QListWidget(self)
        self.list.setObjectName("prefabList")
        self.list.setViewMode(QListView.ViewMode.IconMode)
        self.list.setResizeMode(QListView.ResizeMode.Adjust)
        self.list.setMovement(QListView.Movement.Static)
        self.list.setIconSize(QSize(ICON, ICON))
        self.list.setGridSize(QSize(ICON + 40, ICON + 36))
        self.list.setWordWrap(True)
        self.list.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.list.currentItemChanged.connect(self._current_changed)
        self.list.itemDoubleClicked.connect(self._double_clicked)
        layout.addWidget(self.list, 1)
        grid = QGridLayout()
        self.buttons = {}
        for n, (command_id, text) in enumerate(BUTTONS):
            button = QPushButton(text, self)
            button.setObjectName(command_id)
            grid.addWidget(button, n // 2, n % 2)
            self.buttons[command_id] = button
        layout.addLayout(grid)
        self._value = None
        self._filling = False
        self._shown = None
        self._icons = {}
        controller.library_changed.connect(self._fill)
        controller.session.document_replaced.connect(self._replaced)
        self._fill()

    def bind_commands(self, scope):
        for command_id, button in self.buttons.items():
            scope.bind_command(button, command_id)

    def names(self):
        return [self.list.item(n).data(Qt.ItemDataRole.UserRole) for n in range(self.list.count())]

    def _replaced(self, kind, _document):
        if kind == "map":
            self._fill(force=True)

    def _icon(self, prefab):
        key = (prefab.name, prefab.thumbnail, prefab.objects)
        icon = self._icons.get(key)
        if icon is None:
            icon = self._icons[key] = prefab_icon(prefab)
        return icon

    def _fill(self, force=False):
        shown = self.controller.shown(load=False)     # the window reads the library at idle
        doc = self.controller.session.map_document
        kind = getattr(doc, "kind", None)
        key = (shown, kind)
        if key == self._shown and not force:
            return
        self._shown = key
        self._filling = True
        try:
            self.list.clear()
            for prefab in shown:
                item = QListWidgetItem(self._icon(prefab), prefab.name, self.list)
                item.setData(Qt.ItemDataRole.UserRole, prefab.name)
                ok, reason = self.controller.arm_reason(prefab)
                tip = "Starter prefab" if prefab.builtin else f"{len(prefab.objects)} objects"
                if not ok:
                    item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEnabled)
                    tip = reason
                item.setToolTip(tip)
            self._select(self._value)
        finally:
            self._filling = False

    def _select(self, name):
        names = self.names()
        self.list.setCurrentRow(names.index(name) if name in names else -1)

    def _current_changed(self, current, _previous):
        if self._filling or current is None:
            return
        self.controller.set("prefab", current.data(Qt.ItemDataRole.UserRole))

    def _double_clicked(self, item):
        self.controller.set("prefab", item.data(Qt.ItemDataRole.UserRole))
        self.controller.hub.registry.run("prefabs.place")

    # The binder contract.
    def binding_value(self):
        return self._value

    def set_binding_value(self, value):
        self._value = value
        self._fill()
        self._filling = True
        try:
            self._select(value)
        finally:
            self._filling = False

    def set_value_state(self, state): pass
    def capture_draft(self, key): return None
    def clear_draft(self): pass
    def draft_focus_widget(self): return self.list


def prefab_list(scope, key, setting, parent):
    controller = scope._binder.registry.setting(key)[0]
    control = PrefabPanel(controller, parent)
    scope.bind(control, key)
    control.bind_commands(scope)
    apply_theme(control)
    return control
