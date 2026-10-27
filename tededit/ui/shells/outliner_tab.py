"""Incremental object tree. Edits touch only the supplied object ids.

While the tab is hidden (another tab, Legacy) it only records what changed
and catches up once when shown."""
from PySide6.QtCore import QItemSelectionModel, QSortFilterProxyModel, Qt
from PySide6.QtGui import QColor, QStandardItem, QStandardItemModel
from PySide6.QtWidgets import QAbstractItemView, QLineEdit, QTreeView, QVBoxLayout, QWidget


class OutlinerTab(QWidget):
    def __init__(self, window, binder, parent=None):
        super().__init__(parent)
        self.window, self.controller = window, window.controllers.objects
        self.scope = binder.scope(self)
        self.document = None
        self.rows, self.groups, self.paths, self.counts = {}, {}, {}, {}
        self._syncing = False
        self._selected_ids = set()
        self._hidden = frozenset()
        self._stale_rebuild = True
        self._stale_ids = set()
        self._stale_all = self._stale_hidden = self._stale_selection = False
        layout = QVBoxLayout(self)
        self.search = QLineEdit(self)
        self.search.setPlaceholderText("Search objects…")
        self.tree = QTreeView(self)
        self.tree.setHeaderHidden(True)
        self.tree.setUniformRowHeights(True)
        self.tree.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.tree.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.model = QStandardItemModel(self)
        self.proxy = QSortFilterProxyModel(self)
        self.proxy.setSourceModel(self.model)
        self.proxy.setRecursiveFilteringEnabled(True)
        self.proxy.setAutoAcceptChildRows(True)
        self.proxy.setFilterCaseSensitivity(Qt.CaseInsensitive)
        self.proxy.setFilterRole(Qt.ToolTipRole)
        self.tree.setModel(self.proxy)
        self.search.textChanged.connect(self.filter_rows)
        self.tree.selectionModel().selectionChanged.connect(self.select_rows)
        self.tree.doubleClicked.connect(self.centre_object)
        # The object menu (X3): Select by, Replace type, Drop and Raise.
        self.tree.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.tree.customContextMenuRequested.connect(self.context_menu)
        layout.addWidget(self.search)
        layout.addWidget(self.tree)
        self.scope._links.connect(self.controller.objects_changed, self.objects_changed)
        self.scope._links.connect(self.controller.hidden_changed, self.hidden_changed)
        self.scope._links.connect(window.session.document_replaced, self.document_replaced)
        self.scope._links.connect(window.session.selection_changed, self.sync_selection)
        self.scope._links.connect(self.controller.availability_changed, self.catalogue_changed)
        self._catalogue_signature = self.catalogue_signature()

    def catalogue_signature(self):
        provider = self.controller.provider
        return id(provider), id(getattr(provider, "names", None)), id(getattr(provider, "xml", None))

    def catalogue_changed(self):
        signature = self.catalogue_signature()
        if signature != self._catalogue_signature:
            self._catalogue_signature = signature
            if not self.isVisible():
                self._stale_all = True
                return
            self.objects_changed(tuple(self.rows))

    def document_replaced(self, kind, document):
        if kind == "map" and document is not self.document:
            self._replaced()

    def _replaced(self):
        self._stale_rebuild = True
        if not self.isVisible():
            return
        if self.window.session.map_document is None:
            # Opening a map first detaches the old one; empty the tree without
            # a rebuild, so the new map is the only one built.
            self._reset(None)
            self._stale_rebuild = False
        else:
            self.rebuild()

    def _rebuild_pending(self):
        return self._stale_rebuild or self.window.session.map_document is not self.document

    def showEvent(self, event):
        super().showEvent(event)
        self.flush()

    def flush(self):
        """Apply everything recorded while hidden; a replaced map rebuilds."""
        if self._rebuild_pending():
            self.rebuild()
            return
        ids, self._stale_ids = self._stale_ids, set()
        if self._stale_all:
            ids.update(self.rows)
        self._stale_all = False
        if ids:
            self.objects_changed(tuple(ids))
        if self._stale_hidden:
            self._stale_hidden = False
            self.hidden_changed(self.controller.hidden_ids())
        if self._stale_selection:
            self.sync_selection()

    def _reset(self, document):
        self._stale_all = self._stale_hidden = False
        self._stale_ids.clear()
        self.document = document
        self.model.clear()
        self.rows, self.groups, self.paths, self.counts = {}, {}, {}, {}
        self._selected_ids.clear()

    def rebuild(self):
        self._stale_rebuild = False
        self._syncing = True
        self._reset(self.window.session.map_document)
        for obj in getattr(self.document, "objects", ()):
            self.update_object(obj.objectid)
        self._hidden = self.controller.hidden_ids()
        self._syncing = False
        self.sync_selection()

    def _group(self, path):
        if path not in self.groups:
            parent = self._group(path[:-1]) if len(path) > 1 else self.model.invisibleRootItem()
            item = QStandardItem(str(path[-1]))
            item.setEditable(False)
            item.setSelectable(False)
            item.setToolTip(" / ".join(map(str, path)))
            parent.appendRow(item)
            self.groups[path], self.counts[path] = item, 0
        return self.groups[path]

    def _change_counts(self, path, delta):
        for size in range(1, len(path)+1):
            key = path[:size]
            self.counts[key] += delta
            self.groups[key].setText(f"{key[-1]} ({self.counts[key]})")

    def _remove(self, oid):
        item = self.rows.pop(oid)
        path = self.paths.pop(oid)
        item.parent().removeRow(item.row())
        self._change_counts(path, -1)
        for size in range(len(path), 0, -1):
            key = path[:size]
            if self.counts[key]:
                break
            group = self.groups.pop(key)
            parent = group.parent() or self.model.invisibleRootItem()
            parent.removeRow(group.row())
            del self.counts[key]
        self._selected_ids.discard(oid)

    def update_object(self, oid):
        obj = self.controller._roster.get(oid)
        if obj is None:
            if oid in self.rows:
                self._remove(oid)
            return
        provider = self.controller.provider
        name = getattr(provider, "names", {}).get(obj.type_crc, f"0x{obj.type_crc:08X}")
        from ...templates import TemplateChoice
        category = provider.category(TemplateChoice(name, "map", obj.type_crc)) if provider else "Unknown"
        catalogue = getattr(provider, "xml", None)
        factions = catalogue.factions if catalogue else ()
        owner = (factions[obj.owner] if obj.owner is not None and 0 <= obj.owner < len(factions)
                 else f"Owner {obj.owner}" if obj.owner is not None else "No owner")
        path = owner, category, name
        if oid in self.rows and self.paths[oid] != path:
            self._remove(oid)
        if oid not in self.rows:
            item = QStandardItem()
            item.setEditable(False)
            item.setData(oid, Qt.UserRole)
            self._group(path).appendRow(item)
            self.rows[oid], self.paths[oid] = item, path
            self._change_counts(path, 1)
        item = self.rows[oid]
        item.setText(f"{oid} · " + ", ".join(f"{p:.2f}" for p in obj.position))
        item.setToolTip(" / ".join(path) + f" / {oid}")
        self._set_visibility(oid)

    def _set_visibility(self, oid):
        visible = self.controller.visible(oid)
        item = self.rows[oid]
        item.setEnabled(visible)
        item.setSelectable(visible)
        item.setForeground(QColor("#c5cfdd" if visible else "#697381"))

    def objects_changed(self, ids):
        if self._rebuild_pending():
            self._replaced()
            return
        if not self.isVisible():
            self._stale_ids.update(ids)
            return
        self._syncing = True
        try:
            for oid in ids:
                self.update_object(oid)
        finally:
            self._syncing = False
        self.sync_selection()

    def hidden_changed(self, ids):
        if self._rebuild_pending():
            return
        if not self.isVisible():
            self._stale_hidden = True
            return
        self._syncing = True
        for oid in self._hidden ^ ids:
            if oid in self.rows:
                self._set_visibility(oid)
        self._hidden = ids
        self._syncing = False
        self.sync_selection()

    def select_rows(self, *_):
        if self._syncing:
            return
        ids = [i.data(Qt.UserRole) for i in self.tree.selectionModel().selectedRows()]
        self.controller.select(oid for oid in ids if oid in self.rows and self.controller.visible(oid))

    def filter_rows(self, query):
        self._syncing = True
        try:
            self.proxy.setFilterFixedString(query)
            self._selected_ids = {i.data(Qt.UserRole) for i in self.tree.selectionModel().selectedRows()}
        finally:
            self._syncing = False
        self.sync_selection()

    def sync_selection(self, *_):
        if self._rebuild_pending():
            return
        if not self.isVisible():
            self._stale_selection = True
            return
        self._stale_selection = False
        ids = set(self.controller.selected_ids())
        self._syncing = True
        try:
            for oid in self._selected_ids ^ ids:
                item = self.rows.get(oid)
                if item is not None:
                    index = self.proxy.mapFromSource(item.index())
                    flag = QItemSelectionModel.Select if oid in ids else QItemSelectionModel.Deselect
                    self.tree.selectionModel().select(index, flag | QItemSelectionModel.Rows)
            self._selected_ids = ids
        finally:
            self._syncing = False

    def context_menu(self, pos):
        from ..object_menu import show_object_menu
        index = self.tree.indexAt(pos)
        objectid = index.data(Qt.UserRole) if index.isValid() else None
        show_object_menu(self.window, self.tree, objectid if isinstance(objectid, int) else None,
                         self.tree.viewport().mapToGlobal(pos))

    def centre_object(self, index):
        obj = self.controller._roster.get(index.data(Qt.UserRole))
        if obj is not None and self.controller.visible(obj.objectid):
            self.window.controllers.camera.centre_on(*obj.position[:2])
