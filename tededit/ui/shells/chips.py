"""Small controller-bound viewport groups; refresh only reads cached state."""
from PySide6.QtCore import QSize, Qt
from collections.abc import Callable

from PySide6.QtWidgets import QButtonGroup, QFrame, QHBoxLayout, QLabel, QMenu, QPushButton, QWidget

from ..theme import apply_theme
from ...controllers.view import LAYER_LABELS, OUTSIDE_DIM_LABEL

LAYERS = ("objects", "passability", "wireframe", "particles", "shadows", "fog", "water", "decals",
          "tracks", "heat", "ranges", "zones", "outside_dim")
MENU_LABELS: dict[str, str] = {**LAYER_LABELS, "ranges": "Ranges", "outside_dim": OUTSIDE_DIM_LABEL}
LAYER_SUPPORT = {"wireframe": "set_wireframe", "particles": "set_show_particles",
                 "shadows": "set_show_shadows", "fog": "set_show_fog",
                 "water": "set_show_water", "heat": "set_post", "ranges": "set_show_ranges",
                 "zones": "set_zones"}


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
    def __init__(self, hub, parent=None):
        super().__init__(hub, parent)
        self.setObjectName("keyHintStrip")
        row = QHBoxLayout(self)
        row.setContentsMargins(8, 4, 8, 4)
        self.label = QLabel(self)
        self.label.setTextFormat(Qt.TextFormat.PlainText)
        self.label.setWordWrap(True)
        row.addWidget(self.label)
        apply_theme(self)
        self.refresh()

    def sizeHint(self):
        # QLabel's wrapped size hint favors a narrow, tall box. Ask the overlay
        # host for one line first; its height-for-width pass wraps only as needed.
        metrics = self.label.fontMetrics()
        return QSize(metrics.horizontalAdvance(self.label.text()) + 16, metrics.height() + 8)

    def refresh(self, *_):
        tool = self.hub.session_controller.get("tool")
        labels = {"height.primary": "LMB sculpt", "height.invert": "Ctrl invert",
                  "height.smooth": "MMB smooth", "passability.paint_middle": "MMB paint class",
                  "terrain.primary": "LMB draw / sample / fill" if tool == "Paint texture" else "LMB paint",
                  "zones.paint": "Shift+drag Paint", "zones.erase": "Shift+MMB Erase",
                  "zones.ctrl_click": "Ctrl+click Create/centre", "tracks.start": "Ctrl+Shift+click New track",
                  "tracks.extend": "Shift+click Add point", "decals.place": "Shift+click Place decal",
                  "cinematics.pick": "LMB drag marker", "cinematics.link": "Ctrl+click Link object",
                  "cinematic.toggle_look_through": "V look-through", "cinematic.camera_track": "C/T track",
                  "cinematic.target_track": "C/T track"}
        # Viewport shortcuts carry no tool set; these command prefixes belong to one tool's hints.
        shortcut_tools = {"cinematic.": ("Cinematics",)}
        pointer, keys = [], []   # pointer gestures first, then the tool's keys
        for gesture in self.hub.registry.gestures():
            label = labels.get(gesture.operation_id)
            tools = gesture.tools
            if tools is None:
                tools = next((owners for prefix, owners in shortcut_tools.items()
                              if gesture.operation_id.startswith(prefix)), None)
            group = keys if gesture.trigger == "shortcut" else pointer
            if gesture.enabled and tools is not None and tool in tools and label and label not in pointer + keys:
                group.append(label)
        specific = pointer + keys
        self.label.setText("  ".join((*specific, "RMB pan", "Ctrl+RMB orbit", "Home map camera")))
        self.setVisible(self.active and self.hub.view.get("key_hints"))
