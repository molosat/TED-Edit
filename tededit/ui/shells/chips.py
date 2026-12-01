"""Small controller-bound viewport groups; refresh only reads cached state."""
from PySide6.QtCore import QMargins, QSize, Qt
from PySide6.QtGui import QAction, QFontMetrics
from collections.abc import Callable

from PySide6.QtWidgets import QButtonGroup, QFrame, QHBoxLayout, QLabel, QMenu, QPushButton, QVBoxLayout, QWidget

from ..command_dispatch import CommandDispatcher
from ..theme import apply_theme
from ..theme.tokens import PANEL_INSET_PX, PANEL_ROW_GAP_PX
from ...controllers import Controllers
from ...controllers.view import LAYER_LABELS, OUTSIDE_DIM_LABEL

LAYERS = ("objects", "passability", "wireframe", "particles", "shadows", "fog", "water", "decals",
          "tracks", "heat", "ranges", "zones", "outside_dim")
MENU_LABELS: dict[str, str] = {**LAYER_LABELS, "ranges": "Ranges", "outside_dim": OUTSIDE_DIM_LABEL}
LAYER_SUPPORT = {"wireframe": "set_wireframe", "particles": "set_show_particles",
                 "shadows": "set_show_shadows", "fog": "set_show_fog",
                 "water": "set_show_water", "heat": "set_post", "ranges": "set_show_ranges",
                 "zones": "set_zones"}
KEY_HINT_HORIZONTAL_INSET_PX = 8
KEY_HINT_VERTICAL_INSET_PX = 4


class _Group(QFrame):
    def __init__(self, hub, parent=None):
        super().__init__(parent)
        self.hub = hub
        self.active = False
        self.setProperty("role", "overlay")

    def set_active(self, active):
        if self.active == active:
            return
        self.active = active
        self.setEnabled(active)
        self.setVisible(active)
        if active:
            self.refresh()


class EmptyCanvas(_Group):
    def __init__(self, hub: Controllers, dispatcher: CommandDispatcher) -> None:
        super().__init__(hub)
        self.setObjectName("emptyCanvas")
        self.setEnabled(False)
        self.dispatcher = dispatcher
        self.title = QLabel("Open a map", self)
        self.title.setObjectName("emptyCanvasTitle")
        self.title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.open_button = QPushButton("Open map…", self)
        self.open_button.setObjectName("emptyCanvasOpenMap")
        self.open_button.setProperty("role", "primary")
        self.new_button = QPushButton("New map…", self)
        self.new_button.setObjectName("emptyCanvasNewMap")
        self.new_menu = QMenu(self.new_button)
        self.new_button.setMenu(self.new_menu)
        for label, command in (("Land map", "file.new_land"), ("Space map", "file.new_space")):
            action = self.new_menu.addAction(label)
            action.setData(command)
        actions = QHBoxLayout()
        actions.setSpacing(PANEL_ROW_GAP_PX)
        actions.addWidget(self.open_button)
        actions.addWidget(self.new_button)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(PANEL_INSET_PX, PANEL_INSET_PX, PANEL_INSET_PX, PANEL_INSET_PX)
        layout.setSpacing(PANEL_ROW_GAP_PX)
        layout.addWidget(self.title)
        layout.addLayout(actions)
        self.open_button.clicked.connect(self._on_open_clicked)
        self.new_menu.triggered.connect(self._on_new_triggered)

    def set_active(self, active: bool) -> None:
        self.active = active
        # On activation the shell supplies its theme variant before showing the card.
        if not active:
            self.refresh()

    def refresh(self, variant: str | None = None) -> None:
        is_needed: bool = self.active and self.hub.session.map_document is None
        is_shown: bool = not self.isHidden()
        if is_needed == is_shown:
            return
        if is_needed:
            apply_theme(self, variant, independent=True)
        self.setEnabled(is_needed)
        self.setVisible(is_needed)

    def _on_open_clicked(self) -> None:
        self.dispatcher.dispatch("file.open", parent=self)

    def _on_new_triggered(self, action: QAction) -> None:
        self.dispatcher.dispatch(action.data(), parent=self)


class CameraChips(_Group):
    """The camera modes, then one Layers drop-down: the view's only chips
   ."""
    def __init__(self, hub, parent=None, *, renderer=None):
        super().__init__(hub, parent)
        self.setObjectName("cameraChips")
        row = QHBoxLayout(self)
        row.setContentsMargins(4, 4, 4, 4)
        row.setSpacing(2)
        self.buttons = {}
        self.group = QButtonGroup(self)
        self.group.setExclusive(True)
        for mode in ("Perspective", "Overhead", "Game camera"):
            button = QPushButton(mode, self)
            button.setObjectName("camera.mode." + mode)
            button.setCheckable(True)
            self.group.addButton(button)
            button.clicked.connect(lambda _checked=False, mode=mode: self.choose(mode))
            row.addWidget(button)
            self.buttons[mode] = button
        self.layers_button = QPushButton("Layers", self)
        self.layers_button.setObjectName("view.layers_menu")
        self.layers_button.setToolTip("Show or hide the view's layers (also in View and the Layers tab)")
        self.layer_menu = LayerMenu(hub, self.layers_button, renderer=renderer)
        self.layers_button.setMenu(self.layer_menu)
        row.addWidget(self.layers_button)
        apply_theme(self)
        self.refresh()

    def choose(self, mode):
        self.hub.camera.set("mode", mode)
        self.refresh()

    def refresh(self, *_):
        for mode, button in self.buttons.items():
            button.setChecked(self.hub.camera.get("mode") == mode)
            enabled = self.hub.session.map_document is not None
            if button.testAttribute(Qt.WidgetAttribute.WA_ForceDisabled) == enabled:
                button.setEnabled(enabled)
        self.layer_menu.refresh()


class LayerMenu(QMenu):
    """The view's layers as one vertical checkable menu, opened from the
    camera chips' Layers button; a layer the map or the installed renderer
    cannot show is disabled with its reason as the tooltip."""
    def __init__(self, hub: object, parent: QWidget | None = None, *,
                 renderer: Callable[[], object] | None = None) -> None:
        super().__init__(parent)
        self.hub = hub
        self.renderer = renderer or (lambda: None)
        self.setObjectName("layerMenu")
        self.setToolTipsVisible(True)
        self.items = {}
        for key in LAYERS:
            action = self.addAction(MENU_LABELS[key])
            action.setObjectName("view." + key + "_visible")
            action.setCheckable(True)
            action.triggered.connect(lambda checked=False, key=key: self.hub.view.set(key + "_visible", checked))
            self.items[key] = action
        self.aboutToShow.connect(self.refresh)
        self.refresh()

    def refresh(self, *_):
        controller = self.hub.view
        renderer = self.renderer()
        for key, action in self.items.items():
            applicability = controller.layer_applicability(key, slider=False)
            reason = ("Unavailable in the installed renderer" if key in LAYER_SUPPORT
                      and not callable(getattr(renderer, LAYER_SUPPORT[key], None)) else
                      applicability.reason)
            action.setChecked(bool(controller.get(key + "_visible")))
            action.setEnabled(bool(applicability.enabled and not reason))
            action.setToolTip(reason or applicability.tooltip or "")


class KeyHintStrip(_Group):
    def __init__(self, hub: Controllers, parent: QWidget | None = None, *, context_hint: bool = False) -> None:
        super().__init__(hub, parent)
        self.setObjectName("keyHintStrip")
        self._uses_context_hint = context_hint
        self._gesture = ""
        row: QHBoxLayout = QHBoxLayout(self)
        row.setContentsMargins(KEY_HINT_HORIZONTAL_INSET_PX, KEY_HINT_VERTICAL_INSET_PX,
                               KEY_HINT_HORIZONTAL_INSET_PX, KEY_HINT_VERTICAL_INSET_PX)
        self.label = QLabel(self)
        self.label.setTextFormat(Qt.TextFormat.PlainText)
        self.label.setWordWrap(True)
        row.addWidget(self.label)
        apply_theme(self)
        self.refresh()

    def sizeHint(self) -> QSize:
        # QLabel's wrapped size hint favors a narrow, tall box. Ask the overlay
        # host for one line first; its height-for-width pass wraps only as needed.
        metrics: QFontMetrics = self.label.fontMetrics()
        margins: QMargins = self.layout().contentsMargins()
        return QSize(metrics.horizontalAdvance(self.label.text()) + margins.left() + margins.right(),
                     metrics.height() + margins.top() + margins.bottom())

    def set_context_gesture(self, gesture: str) -> None:
        if gesture != self._gesture:
            self._gesture = gesture
            self.refresh()

    def refresh(self, *_: object) -> None:
        show_navigation: bool = self.hub.view.get("key_hints")
        # The bar supplies the current tool's wording. A drawing instruction stays
        # visible when the mapper turns off the optional navigation reminders.
        tool_hints: list[str] = [] if self._uses_context_hint else self._registered_tool_hints()
        navigation: list[str] = [*tool_hints, "RMB pan", "Ctrl+RMB orbit", "Home map camera"] if show_navigation else []
        self.label.setText("  ".join(filter(None, (self._gesture, *navigation))))
        has_map: bool = self.hub.session.map_document is not None
        self.setVisible(self.active and has_map and bool(self._gesture or show_navigation))

    def _registered_tool_hints(self) -> list[str]:
        tool: str = self.hub.session_controller.get("tool")
        labels: dict[str, str] = {"height.primary": "LMB sculpt", "height.invert": "Ctrl invert",
                  "height.smooth": "MMB smooth", "passability.paint_middle": "MMB paint class",
                  "terrain.primary": "LMB draw / sample / fill" if tool == "Paint texture" else "LMB paint",
                  "zones.paint": "Shift+drag Paint", "zones.erase": "Shift+MMB Erase",
                  "zones.ctrl_click": "Ctrl+click Create/centre", "tracks.start": "Ctrl+Shift+click New track",
                  "tracks.extend": "Shift+click Add point", "decals.place": "Shift+click Place decal",
                  "cinematics.pick": "LMB drag marker", "cinematics.link": "Ctrl+click Link object",
                  "cinematic.toggle_look_through": "V look-through", "cinematic.camera_track": "C/T track",
                  "cinematic.target_track": "C/T track"}
        # Viewport shortcuts carry no tool set; these command prefixes belong to one tool's hints.
        shortcut_tools: dict[str, tuple[str, ...]] = {"cinematic.": ("Cinematics",)}
        pointer: list[str] = []
        keys: list[str] = []
        for gesture in self.hub.registry.gestures():
            label: str | None = labels.get(gesture.operation_id)
            tools: frozenset[str] | tuple[str, ...] | None = gesture.tools
            if tools is None:
                tools = next((owners for prefix, owners in shortcut_tools.items()
                              if gesture.operation_id.startswith(prefix)), None)
            group: list[str] = keys if gesture.trigger == "shortcut" else pointer
            is_for_tool: bool = tools is not None and tool in tools
            if gesture.enabled and is_for_tool and label and label not in pointer + keys:
                group.append(label)
        return pointer + keys
