"""Bespoke Modern object controls, sharing Legacy's frozen draft implementation."""
from PySide6.QtCore import QSize
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import QFormLayout, QLabel, QVBoxLayout, QWidget

from ..controllers.schema import Setting
from .bindings import _BindingScope
from .docks import ObjectPropertiesMixin
from .theme import apply_theme
from .timers import call_later
from .theme.widgets import SearchableChoice


class AddList(QLabel):
    """Read-only recent choices; placement and Clear Object List own mutations."""
    def __init__(self, scope, key, setting, parent=None):
        super().__init__(parent)
        self.controller = scope._binder.registry.setting(key)[0]
        self.setWordWrap(True)
        scope._links.connect(self.controller.changed, self.refresh)
        self.refresh()

    def refresh(self, *_):
        self.setText(", ".join(c.name for c in self.controller.get("add_list")) or "No recent types")


class TypePicker(QWidget):
    def __init__(self, scope, key, setting, parent=None):
        super().__init__(parent)
        self.controller = scope._binder.registry.setting(key)[0]
        self.icon = QLabel(self)
        self._failed_card = None
        self._stale = self._refresh_scheduled = False
        self.icon.setFixedSize(24, 24)
        self.choice = SearchableChoice((), self)  # filled when first shown
        self.combo = self.choice.combo
        self.combo.setMinimumContentsLength(8)
        self.choice.setMaximumWidth(180)
        from PySide6.QtWidgets import QHBoxLayout
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(self.icon)
        row.addWidget(self.choice)
        self.setFocusProxy(self.choice.draft_focus_widget())
        scope.bind(self.choice, key)
        scope._links.connect(self.controller.changed, self.refresh)
        scope._links.connect(self.controller.types_changed, self._types_changed)
        scope._links.connect(self.controller.availability_changed, self.refresh)
        manager = getattr(self.controller.host, "thumbnail_manager", None)
        if manager is not None:
            scope._links.connect(manager.card_ready, self._card_ready)
            scope._links.connect(manager.card_failed, self._card_failed)
            scope._links.connect(manager.progress, self._progress_changed)
        self.refresh()

    def _types_changed(self):
        self._choices_signature = None
        self.refresh()

    def _card_ready(self, name, kind, path):
        choice = self.controller.get("placement_type")
        doc = self.controller.session.map_document
        if choice and choice.name == name and doc and doc.kind == kind:
            self._failed_card = None
            self._image_signature = None
            self.refresh()

    def _card_failed(self, name, kind, reason):
        choice = self.controller.get("placement_type")
        doc = self.controller.session.map_document
        if choice and choice.name == name and doc and doc.kind == kind:
            self._failed_card = name, kind
            self._image_signature = None
            self.refresh()

    def _progress_changed(self, done, total):
        if done == 0:
            self._failed_card = None
            self._image_signature = None
            self.refresh()

    def showEvent(self, event):
        super().showEvent(event)
        # Thousands of types: fill after the first frame, not inside a swap.
        if self._stale and not self._refresh_scheduled:
            self._refresh_scheduled = True
            call_later(0, self, self._shown)

    def _shown(self):
        self._refresh_scheduled = False
        if self._stale and self.isVisible():
            self.refresh()

    def refresh(self, *_):
        # A hidden picker (Legacy, another tool's page) catches up when shown.
        if not self.isVisible():
            self._stale = True
            return
        self._stale = False
        choice = self.controller.get("placement_type")
        doc = self.controller.session.map_document
        provider = self.controller.provider
        signature = (id(provider), id(getattr(provider, "xml", None)), id(getattr(provider, "index", None)),
                     id(getattr(provider, "game", None)), id(getattr(provider, "names", None)),
                     id(getattr(provider, "document", None)), self.controller._map_types,
                     getattr(doc, "kind", None), self.controller.get("type_search"))
        if signature != getattr(self, "_choices_signature", None):
            self._choices_signature = signature
            self.choice.replace_choices(self.controller.placement_choices(), choice)
        manager = getattr(self.controller.host, "thumbnail_manager", None)
        path = manager.path(choice.name, doc.kind) if manager and choice and doc else None
        if choice and doc and self._failed_card == (choice.name, doc.kind):
            path = None
        image_signature = choice, path
        if image_signature == getattr(self, "_image_signature", None):
            return
        self._image_signature = image_signature
        # QPixmap's filename cache can retain bytes after a same-path rebuild.
        self.icon.setPixmap(QPixmap.fromImage(QImage(str(path))).scaled(24, 24) if path else QPixmap())
        self.icon.setText("" if path else "◇")

    def sizeHint(self):
        return QSize(180, 28)


class ObjectPropertiesEditor(ObjectPropertiesMixin, QWidget):
    def __init__(self, scope: _BindingScope, key: str = "objects.properties", setting: Setting | None = None,
                 parent: QWidget | None = None, *, show_type: bool = True) -> None:
        QWidget.__init__(self, parent)
        self.scope = scope
        controller = scope._binder.registry.setting(key)[0]
        ObjectPropertiesMixin.__init__(self, parent, controller.hub, scope, modern=True)
        if not show_type:
            self.type_name.parentWidget().layout().setRowVisible(self.type_name, False)
        self.binder._links.connect(controller.session.selection_changed, self.refresh)
        self.binder._links.connect(controller.objects_changed, self.refresh)
        self.binder._links.connect(controller.hidden_changed, self.refresh)
        self.binder._links.connect(controller.session.document_replaced, self.refresh)
        self.binder._links.connect(controller.availability_changed, self.refresh)
        self._stale = False
        self._signature = None
        self.refresh()
        apply_theme(self)

    def _set_properties_body(self, body):
        body.layout().setRowWrapPolicy(QFormLayout.WrapAllRows)
        body.layout().setFieldGrowthPolicy(QFormLayout.AllNonFixedFieldsGrow)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(body)

    def showEvent(self, event):
        super().showEvent(event)
        if self._stale:
            self.refresh()

    def _refuse_primary(self, reason):
        self._signature = None
        super()._refuse_primary(reason)

    def _inputs(self):
        doc = self.controller.session.map_document
        controller = self.controller
        provider = controller.provider
        names = getattr(provider, "names", {})
        # The roster and hidden set are replaced whenever objects change, so
        # their identity stands for the objects' values.
        identities = (doc, controller._roster, controller._hidden, provider, names,
                      getattr(provider, "xml", None), getattr(doc, "preview_bytes", None))
        values = (getattr(doc, "objects_editable", None), getattr(doc, "kind", None), controller.session.selection,
                  frozenset(self._drafts), tuple(self._pending_meta), controller.get("relative_edit"))
        return identities, values

    def refresh(self, *_):
        # One edit notifies several times with the same inputs; configure once.
        inputs = self._inputs()
        previous = self._signature
        if previous is not None and previous[1] == inputs[1] and all(
                a is b for a, b in zip(previous[0], inputs[0])):
            return
        if not self.isVisible():
            # Hidden (Legacy, an inactive tab or page): configure when shown,
            # and hold no reference to a replaced document meanwhile.
            self._stale, self._signature = True, None
            return
        self._stale = False
        self._signature = inputs
        doc, names = inputs[0][0], inputs[0][4]
        self.configure(None, names, bool(doc and doc.objects_editable), space=bool(doc and doc.kind == "space"))

    def refresh_values(self):
        self.refresh()
