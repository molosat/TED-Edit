"""A single non-scrolling prefix of a controller's common settings."""
from PySide6.QtCore import QTimer, Signal
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QMenu, QToolButton, QWidget
from ..controls import PAGE_PARTS, build_control
from ..theme import apply_theme, theme_batch


class ContextBar(QFrame):
    details_requested = Signal(str)

    def __init__(self, binder, parent=None):
        super().__init__(parent)
        self.scope = binder.scope(self)
        self.registry = binder.registry
        self.setObjectName("modernContextBar")
        self.setFixedHeight(44)
        self.row = QHBoxLayout(self)
        self.row.setContentsMargins(8, 0, 8, 0)
        self.row.setSpacing(6)
        self.pages = {}
        self.controls = {}
        self.controller_id = ""
        self._revealed_key = ""
        self._overflow_timer = QTimer(self)
        self._overflow_timer.setSingleShot(True)
        self._overflow_timer.timeout.connect(self._overflow)
        self.scope._links.connect(self.registry.setting("objects.mode")[0].changed, self._objects_changed)
        self.hints = QLabel(self)
        self.hints.setProperty("role", "muted")
        self.more = QToolButton(self)
        self.more.setText("More ▾")
        self.more.clicked.connect(self._more_clicked)
        self.more_menu = QMenu(self.more)
        self.more.setMenu(self.more_menu)
        self.more.setPopupMode(QToolButton.ToolButtonPopupMode.MenuButtonPopup)
        self.row.addStretch(1)
        self.row.addWidget(self.hints)
        self.row.addWidget(self.more)

    @theme_batch()
    def show_controller(self, controller_id):
        self._revealed_key = ""
        if self.controller_id == controller_id and controller_id in self.pages:
            self.pages[controller_id][0].show()
            self._schedule_overflow()
            return
        self.controller_id = controller_id
        for page, _controls, _rows in self.pages.values():
            page.hide()
        if controller_id not in self.pages:
            page = QWidget(self)
            layout = QHBoxLayout(page)
            layout.setContentsMargins(0, 0, 0, 0)
            layout.setSpacing(6)
            controls, rows = {}, []
            entries = [(key, setting) for key, (controller, setting) in self.registry.settings()
                       if controller.id == controller_id and setting.surface == "bar"]
            for key, setting in sorted(entries, key=lambda pair: pair[1].pane_order):
                if setting.editor_id in PAGE_PARTS:   # shown by its page editor
                    continue
                holder = QWidget(page)
                row = QHBoxLayout(holder)
                row.setContentsMargins(0, 0, 0, 0)
                row.setSpacing(4)
                label = QLabel(setting.label, holder)
                control = build_control(self.scope, key, setting, holder)
                row.addWidget(label)
                row.addWidget(control)
                layout.addWidget(holder)
                controls[key] = control
                rows.append((key, holder))
            self.row.insertWidget(0, page)
            self.pages[controller_id] = page, controls, rows
            apply_theme(page)
        page, self.controls, _rows = self.pages[controller_id]
        page.show()
        self.hints.setText({"height": "Ctrl lower · MMB smooth", "texture": "Draw · Sample · Fill",
                            "passability": "LMB / MMB paint", "objects": "Shift wheel type · Q/E rotate"}.get(controller_id, ""))
        self._schedule_overflow()

    def _more_clicked(self):
        self.details_requested.emit("")

    def _overflow_selected(self):
        self.details_requested.emit(self.sender().objectName())

    def _objects_changed(self, name):
        if name == "mode" and self.controller_id == "objects":
            self._schedule_overflow()

    def _schedule_overflow(self):
        if self.isVisible() and not self._overflow_timer.isActive():
            self._overflow_timer.start(0)

    def reveal_editor(self, widget):
        for controller_id, (_page, controls, rows) in self.pages.items():
            for key, control in controls.items():
                if widget is control or control.isAncestorOf(widget):
                    self.show_controller(controller_id)
                    # Reserve room for the actual draft rather than focusing
                    # its separate Tool Details editor. Keep it visible on
                    # subsequent resize/overflow passes until navigation.
                    self._revealed_key = key
                    self._overflow()
                    self.layout().activate()
                    return True
        return False

    def showEvent(self, event):
        super().showEvent(event)
        self._schedule_overflow()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._schedule_overflow()

    def _overflow(self):
        self._overflow_timer.stop()
        if self.controller_id not in self.pages:
            return
        self.more_menu.clear()
        available = max(0, self.width()-self.more.sizeHint().width()-self.hints.sizeHint().width()-44)
        rows = self.pages[self.controller_id][2]
        used = sum(holder.sizeHint().width()+6 for key, holder in rows if key == self._revealed_key)
        suffix = False
        for key, holder in rows:
            if key in ("objects.scatter_rate", "objects.scatter_radius") and self.registry.setting(key)[0].get("mode") != "Scatter":
                holder.hide()
                continue
            if key == self._revealed_key:
                holder.show()
                continue
            width = holder.sizeHint().width()
            suffix = suffix or used+width > available
            holder.setVisible(not suffix)
            if suffix:
                action = self.more_menu.addAction(self.registry.setting(key)[1].label)
                action.setObjectName(key)
                control = self.controls[key]
                action.setEnabled(control.isEnabled())
                action.setToolTip(control.toolTip())
                action.triggered.connect(self._overflow_selected)
            else:
                used += width+6
        # The same menu also supports keyboard access through the More button.
        self.more.setToolTip("Open Tool Details; Down opens the overflowing settings")
