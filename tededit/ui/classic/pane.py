"""Classic tool pages bind presentation rows to the shared controllers.
The pane owns page/tool routing; named widget systems own their editors.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from math import dist
from typing import TYPE_CHECKING, Callable

from PySide6.QtCore import QSize, Qt, Signal, QSignalBlocker
from PySide6.QtGui import QAction, QActionGroup, QFont, QColor, QPalette, QShowEvent, QWheelEvent
from PySide6.QtWidgets import (QAbstractSpinBox, QCheckBox, QComboBox, QDockWidget, QGroupBox,
                               QLabel, QLineEdit, QPushButton, QSizePolicy,
                               QRadioButton, QSlider, QSpinBox, QStackedWidget, QWidget)

from ...controllers.schema import Applicability, Command, CommitPolicy, Registry, Setting
from ...controllers.terrain import HEIGHT_TOOLS, SHAPE_TOOLS, uses_original_passability
from ... import fields
from ...original_brushes import TED_EDIT_STYLE
from ...features import TOOLS as FEATURE_TOOLS
from ..bindings import DockScroll, Links, _write_text
from ..key_strip import EVENT_COLOUR, TRACK_COLOURS
from ..timers import call_later
from .float_spin import DISPLAY_DECIMAL_PLACES, SPIN_FONT_SIZE_PT, ClassicFloatSpin
from .pages import CINEMATIC_PAGE_ID, PAGES, PAGE_BY_ID, Group, Page, Row
from .style import READOUT_PROPERTY, apply_classic, mark_legacy_owned
from .template_layout import (TemplateLayout, UNAVAILABLE_REASON, PANE_FOOTPRINT_PX, READOUT_FACE_COLOUR,
                              is_blank_template_group)

if TYPE_CHECKING:
    from ...document import MapDocument
    from ...cinematic import CinematicDocument
    from ...cinematic_eval import CinematicSample
    from ...controllers import Controllers
    from ...controllers.environment import EnvironmentController
    from ...controllers.base import ToolController
    from ...controllers.objects import ObjectsController
    from ...features import TrackInfo, ZoneInfo
    from ...model import ObjectInfo
    from ..bindings import _BindingScope
    from ..interface_switch import InterfaceSwitcher
    from ..main_window import MainWindow
    from ..shells.legacy import LegacyShell

PANE_WIDTH_PX = PANE_FOOTPRINT_PX
TEMPLATE_BODY_WIDTH_PX = 278
MAX_WIDGET_SIZE_PX = (1 << 24) - 1
ENVIRONMENT_VIEW_ALL_CONTROL_ID = 1119
OBJECT_CURRENT_CONTROL_ID = 1129
CHOICE_MIN_CHARACTERS = 6
DEFAULT_TIMELINE_END_FRAME = 600
SIGNED_INT_MIN = -(2 ** 31)
SIGNED_INT_MAX = 2 ** 31 - 1
# Matches the original editor's tooltip.
ENVIRONMENT_TOOLTIP = "Environment (Nature)"
LAND_PAGE_REASON = "This page requires a land map"
ZONE_TOGGLE_MODES = {"zone_paint_toggle": "paint_cells", "zone_connect_toggle": "connect"}
# legacy-classic section 3.5 delegates these render-mode captions to WaterController.
WATER_SKY_COLOUR_CONTROL_ID = 1160
WATER_MODE_LABEL_KEYS = frozenset(("color_1", "color_2", "bump_high", "bump_low", "texture_2"))
SMOOTH_WEIGHT_CONTROL_ID = 1008
EXPLOSION_JITTER_CONTROL_ID = 1088
CINEMATIC_UNSUPPORTED_REASON = "Not yet supported"
# Smooth Weight retains its original read-only presentation without a binding.
ENABLED_PLACEHOLDER_IDS: dict[str, frozenset[int]] = {
    "height": frozenset((SMOOTH_WEIGHT_CONTROL_ID,)),
}
PASSABILITY_REASON = "Select Paint passability to edit the terrain passability code"
# Advanced aggregate editors keep their existing optional panel homes.
EDITOR_PANELS = {"texture": "settings", "environment": "settings", "water": "settings", "objects": "properties",
                 "cinematics": "cinematics", "events": "events", "prefabs": "prefabs",
                 "protect": "layers", "paths": "tools", "measure": "tools",
                 "decals": "features", "tracks": "features", "zones": "features"}


def cinematic_timeline_range(document: CinematicDocument | None, frame: int, total_frames: int) -> tuple[int, int]:
    # At least 0 to DEFAULT_TIMELINE_END_FRAME, widened for frame, total frames, and every key frame plus duration.
    first_frame: int = min(0, frame, total_frames)
    last_frame: int = max(DEFAULT_TIMELINE_END_FRAME, frame, total_frames)
    if document is not None:
        for track in document.tec.slots:
            for key in track.records:
                if hasattr(key, "frame"):
                    first_frame = min(first_frame, key.frame)
                    last_frame = max(last_frame, key.frame + max(0, getattr(key, "duration", 0)))
    return max(SIGNED_INT_MIN, first_frame), min(SIGNED_INT_MAX, last_frame)


@dataclass
class PageRow:
    spec: Row
    key: str
    control: QWidget
    label: QLabel | None
    controller: ToolController | None = None
    setting: Setting | None = None
    command: Command | None = None
    refresh: Callable[[], None] | None = None
    resource_name: QLineEdit | None = None


class ClassicPage(DockScroll):
    def __init__(self, pane: ToolPane, spec: Page) -> None:
        super().__init__()
        self.setParent(pane.stack)
        self._links: Links = Links()
        self.pane: ToolPane = pane
        self.spec: Page = spec
        self.setObjectName("classicPage_" + spec.id)
        self.setWidgetResizable(True)
        self.setFrameShape(self.Shape.NoFrame)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self._dirty = True
        self._timeline_cache_key: tuple[CinematicDocument | None, int] | None = None
        self._timeline_extents: tuple[int, int] = (0, DEFAULT_TIMELINE_END_FRAME)
        self._strip_cache_key: tuple[CinematicDocument | None, int, int | None] | None = None
        self._built = False
        self._refresh_scheduled = False
        self._content_dirty = True
        self._shown_states: tuple[Applicability | None, ...] = ()
        self._field_specs_snapshot: bytes | None = None
        self._field_specs: dict[str, fields.Field] = {}
        self.rows: list[PageRow] = []
        self.groups: dict[str, QGroupBox] = {}
        self._group_contents: dict[str, QWidget] = {}
        self._deferred_groups: dict[str, Group] = {}
        self.controls: dict[str, list[QWidget]] = {}
        self.water_headings: dict[str, QLabel] = {}
        body: QWidget = QWidget(self)
        self.setWidget(body)
        self.scope: _BindingScope = pane.shell.binder.scope(self, active=self._can_refresh_bindings)
        self.brush_glyphs: list[QWidget] = []
        body.setFixedWidth(TEMPLATE_BODY_WIDTH_PX)
        self.template_layout: TemplateLayout = TemplateLayout(self, body)
        for group in spec.groups:
            self._build_group(group)
        self.template_layout.apply()
        self._register_handlers()
        self._built = True

    def wheelEvent(self, event: QWheelEvent) -> None:
        # The original pane scrolls only through its scrollbar (static-surfaces section 1, OBSERVED).
        event.ignore()

    def minimumSizeHint(self) -> QSize:
        return QSize(0, 0)

    def _build_group(self, spec: Group) -> None:
        group: QGroupBox = QGroupBox(spec.label, self.widget())
        group.setObjectName("classicGroup_" + self.spec.id + "_" + spec.label)
        self.groups[spec.label] = group
        if spec.show_when is not None or is_blank_template_group(self.spec.id, spec.label):
            group.setFlat(True)
            group.setTitle("")
        group.setProperty("showWhen", spec.show_when)
        group.setProperty("advanced", spec.advanced)
        self._group_contents[spec.label] = self.widget()
        if spec.show_when is not None:
            self._deferred_groups[spec.label] = spec
        else:
            self._build_group_rows(spec, self.widget())

    def _build_group_rows(self, spec: Group, content: QWidget) -> None:
        for row in spec.rows:
            bindings: tuple[tuple[str, str], ...] = tuple(dict.fromkeys(("", key) for _tool, key in row.bind_by_tool)) or (("", row.key),)
            for _tool, key in bindings:
                control: QWidget = self._build_control(row, key, content)
                if row.control_id is not None:
                    control.setMinimumSize(0, 0)
                    control.setMaximumSize(MAX_WIDGET_SIZE_PX, MAX_WIDGET_SIZE_PX)
                caption: str = row.label or self._label_for(key)
                is_fidelity_group: bool = row.control_id is not None and not row.template_extra
                self_labelled: bool = is_fidelity_group and isinstance(control, (QPushButton, QCheckBox))
                show_caption: bool = bool(caption) and row.show_label and not is_fidelity_group
                label: QLabel | None = QLabel(caption, content) if show_caption else None
                if isinstance(control, QCheckBox) and self_labelled:
                    control.setText(caption)
                if label is not None:
                    label.setWordWrap(True)
                    label.setBuddy(control)
                registry: Registry = self.pane.shell.window.controllers.registry
                controller: ToolController | None = None
                setting: Setting | None = None
                command: Command | None = None
                if key in registry._settings:
                    controller, setting = registry.setting(key)
                elif key in registry._commands:
                    controller, command = registry.command(key)
                    if row.control_id is None and label is not None:
                        control.setText("Run")
                if isinstance(control, QCheckBox) and setting is not None:
                    # The binder snapshots captions for mixed/unset states.
                    # Capture the Classic caption, after fidelity layout chose it.
                    self.scope.bind(control, key, signal=control.clicked if row.widget_id == "track_clamp" else None)
                resource_name: QLineEdit | None = control.name if isinstance(getattr(control, "choose", None), QPushButton) else None
                self.rows.append(PageRow(row, key, control, label, controller, setting, command,
                                         getattr(control, "refresh", None), resource_name))
                self.controls.setdefault(key or row.widget_id, []).append(control)
                self.template_layout.place_row(self.rows[-1], spec.label)

    def ensure_group_built(self, label: str, *, refresh: bool = True) -> None:
        spec: Group | None = self._deferred_groups.get(label)
        if spec is None:
            return
        from ..shells.legacy import top_levels
        from .style import TopLevels

        content: QWidget = self._group_contents[label]
        watcher: TopLevels = top_levels(self.pane.shell.window)
        was_watching: bool = watcher.is_watching
        watcher.stop_watching()
        first_row: int = len(self.rows)
        try:
            self._build_group_rows(spec, content)
            self.template_layout.apply()
            self._register_row_handlers(self.rows[first_row:])
            del self._deferred_groups[label]
            # Operation groups can be visited in any order; row lookups retain inventory order.
            row_order: dict[int, int] = {id(row): index for index, row in enumerate(
                row for group in self.spec.groups for row in group.rows)}
            self.rows.sort(key=lambda row: row_order[id(row.spec)])
            control_order: dict[QWidget, int] = {row.control: index for index, row in enumerate(self.rows)}
            for controls in self.controls.values():
                controls.sort(key=control_order.__getitem__)
            # A page refresh already in progress will populate the selected operation's new controls.
            if refresh:
                self.refresh()
            apply_classic(content)
        finally:
            if was_watching:
                watcher.start_watching()

    def reveal_setting(self, key: str, *, group_label: str | None = None) -> QWidget | None:
        hub: Controllers = self.pane.shell.window.controllers
        candidates: list[Group] = [group for group in self.spec.groups if group_label is None or group.label == group_label]
        # Shared operation keys should reveal the current tool's instance before an inventory fallback.
        candidates.sort(key=lambda group: group.show_when is not None and hub.tool() not in group.show_when)
        for spec in candidates:
            declared: Row | None = next((row for row in spec.rows
                if key in (row.key, row.widget_id) or any(bound == key for _tool, bound in row.bind_by_tool)), None)
            if declared is None:
                continue
            if spec.show_when is not None:
                if hub.tool() not in spec.show_when:
                    # Side effect: switches the shared active tool, because an
                    # operation group is shown only while its tool is active.
                    hub.session_controller.set("tool", next(tool for tool in self.spec.tools if tool in spec.show_when))
            self.ensure_group_built(spec.label)
            group: QGroupBox = self.groups[spec.label]
            control: QWidget = next(row.control for row in self.rows if row.spec is declared
                                    and (row.key == key or declared.widget_id == key))
            self.ensureWidgetVisible(control)
            control.setFocus()
            return control
        return None

    def _label_for(self, key: str) -> str:
        registry: Registry = self.pane.shell.window.controllers.registry
        if key in registry._settings:
            setting: Setting = registry.setting(key)[1]
            return setting.legacy_alias or setting.label
        if key in registry._commands:
            return registry.command(key)[1].legacy_alias or registry.command(key)[1].plain_label
        return ""

    def _build_control(self, row: Row, key: str, parent: QWidget) -> QWidget:
        registry: Registry = self.pane.shell.window.controllers.registry
        control: QWidget
        if row.widget_id == "brush_glyph":
            from .page_editors import BrushGlyph
            control = BrushGlyph(self.pane.shell, parent)
            self.brush_glyphs.append(control)
        elif row.widget_id == "height_preview":
            from .height_preview import HeightPreview
            control = HeightPreview(self, parent)
        elif row.widget_id == "environment_filter":
            control = QRadioButton(row.label, parent)
            control.setChecked(row.control_id == ENVIRONMENT_VIEW_ALL_CONTROL_ID)
        elif row.widget_id == "unavailable":
            from .template_rectangles import ControlTemplate, DIALOGS
            template: ControlTemplate = next(item for item in DIALOGS[self.spec.dialog_id] if item.id == row.control_id)
            if template.kind == "ComboBox":
                control = QComboBox(parent)
            elif template.kind == "PGSpeedSpin":
                control = ClassicFloatSpin(parent)
            elif template.kind in ("ListBox", "SysListView32"):
                from PySide6.QtWidgets import QListWidget
                control = QListWidget(parent)
            elif template.button_style == "BS_AUTORADIOBUTTON":
                control = QRadioButton(row.label, parent)
                control.setChecked(row.control_id == ENVIRONMENT_VIEW_ALL_CONTROL_ID)
                if self.spec.id == "objects":
                    control.setChecked(row.control_id == OBJECT_CURRENT_CONTROL_ID)
                    control.setLayoutDirection(Qt.LayoutDirection.RightToLeft)
            elif template.kind == "Button":
                control = QCheckBox(row.label, parent) if template.button_style in ("BS_AUTOCHECKBOX", "BS_CHECKBOX") else QPushButton(row.label, parent)
            else:
                control = QLineEdit(parent)
            is_enabled_presentation: bool = (row.control_id in ENABLED_PLACEHOLDER_IDS.get(self.spec.id, ())
                or self.spec.id == "objects" and isinstance(control, QRadioButton))
            control.setEnabled(is_enabled_presentation)
            if is_enabled_presentation and isinstance(control, ClassicFloatSpin):
                control.setReadOnly(True)
            if self.spec.id == "cinematics" and row.control_id == EXPLOSION_JITTER_CONTROL_ID:
                control.setChecked(True)
            control.setToolTip(UNAVAILABLE_REASON)
        elif row.widget_id == "cinematic_tracks":
            # Defer page widget imports until their owning page is constructed.
            from .cinematic import CinematicTracks
            control = CinematicTracks(self, parent)
        elif row.widget_id == "cinematic_extras":
            control = self.controls["cinematics.slot"][0].extra_body
        elif row.widget_id == "cinematic_timeline":
            from .cinematic import VerticalTimeline
            control = VerticalTimeline(parent)
            control.setRange(0, DEFAULT_TIMELINE_END_FRAME)
            self.scope.bind(control, key)
        elif row.widget_id == "cinematic_key_strip":
            # Defer page widget imports until their owning page is constructed.
            from .cinematic import VerticalKeyStrip
            control = VerticalKeyStrip(parent)
        elif row.widget_id == "texture_slot_search":
            from .slot_grid import ClassicSlotSearch
            control = ClassicSlotSearch(self.controls["texture.slot"][0], parent)
        elif row.widget_id == "slot_grid":
            from .slot_grid import SlotGrid
            control = SlotGrid(self.pane.shell, self.scope, parent)
        elif row.widget_id == "object_type_tree":
            from .object_tree import ObjectTypeTree
            control = ObjectTypeTree(self.pane.shell, self.scope, parent)
        elif row.widget_id == "object_add_list":
            from .object_tree import AddListCombo
            control = AddListCombo(self.pane.shell, self.scope, parent)
        elif row.widget_id == "object_preview":
            from .object_tree import ObjectPreview
            control = ObjectPreview(self.pane.shell, parent)
        elif row.widget_id == "zone_colour":
            from .swatch_button import SwatchButton
            controller: ToolController = self.pane.shell.window.controllers.zones
            control = SwatchButton(controller, "zones.colour", parent)
            self.scope.bind(control, key, signal=control.colour_selected)
        elif row.widget_id == "object_properties":
            from .page_editors import ClassicObjectProperties
            control = ClassicObjectProperties(self.pane.shell, self.scope, parent)
        elif row.widget_id in ("zone_list", "zone_connections", "zone_hints"):
            from .page_editors import ZoneList
            control = ZoneList(self.pane.shell.window.controllers.zones, key, self.scope, parent)
        elif row.widget_id in ("zone_count", "zone_centre", "track_counts", "environment_available",
                               "cinematic_selected_object", "cinematic_distance"):
            control = QLineEdit(parent)
            control.setReadOnly(True)
            if row.widget_id in ("zone_centre", "environment_available", "cinematic_selected_object", "cinematic_distance"):
                control.setProperty(READOUT_PROPERTY, True)
                # The Classic style replaces this stylesheet when it takes ownership.
                control.setStyleSheet(f"QLineEdit {{ background-color: {READOUT_FACE_COLOUR}; color: black; "
                                     "border: 1px solid; border-color: white #a0a0a0 #a0a0a0 white; }")
            if row.widget_id == "environment_available":
                control.setAlignment(Qt.AlignmentFlag.AlignCenter)
            if key:
                self.scope.register_editor(key, control)
        elif row.widget_id in ZONE_TOGGLE_MODES:
            control = QPushButton(row.label, parent)
            control.setCheckable(True)
            command_key: str = "zones." + ZONE_TOGGLE_MODES[row.widget_id]
            self.scope.bind_command(control, command_key, run=False)
        elif row.widget_id == "track_clamp":
            from .page_editors import ClampCheckBox
            control = ClampCheckBox(parent)
        elif key == "decals.picker":
            from .page_editors import ClassicDecalPicker
            control = ClassicDecalPicker(self.pane.shell, self.scope, parent)
            self.scope.register_editor(key, control)
        elif row.widget_id == "height_operation":
            control = QComboBox(parent)
            from ...original_brushes import STYLES
            for style in STYLES:
                control.addItem(style, style)
            for tool in (*HEIGHT_TOOLS, *SHAPE_TOOLS, "Paint passability"):
                label: str = f"TED-Edit: {tool}" if tool in HEIGHT_TOOLS else "Passability" if tool == "Paint passability" else tool
                control.addItem(label, tool)
            self.scope.register_editor(key, control)
        elif row.widget_id == "object_mode":
            control = QComboBox(parent)
            for mode in ("Select", "Place", "Spline"):
                control.addItem(mode, mode)
            self.scope.register_editor(key, control)
        elif row.widget_id == "texture_brush_style":
            control = QComboBox(parent)
            from ...original_brushes import STYLES
            for style in STYLES:
                control.addItem(style, style)
            for shape in ("circle", "square"):
                control.addItem(f"TED-Edit: {shape}", shape)
            control.addItem("Passability", "Paint passability")
            self.scope.register_editor(key, control)
        elif key == "tracks.texture":
            control = QPushButton("None", parent)
            self.scope.register_editor(key, control)
        elif key in registry._commands:
            control = QPushButton(row.label or self._label_for(key), parent)
            self.scope.bind_command(control, key, run=False)
        elif row.widget_id.startswith("field:"):
            from .field_row import ClassicField
            control = ClassicField(self, row.widget_id.removeprefix("field:"), key, parent)
        elif key in registry._settings:
            control = self._setting_control(key, registry.setting(key)[1], parent)
        else:
            control = QLabel(row.label or row.widget_id.replace("_", " ").capitalize(), parent)
            control.setWordWrap(True)
        control.setObjectName(row.widget_id or key)
        control.setAccessibleName(row.label or self._label_for(key))
        if not control.toolTip() and not isinstance(control, QCheckBox):
            control.setToolTip(row.label or self._label_for(key))
        if row.widget_id == "unavailable":
            QWidget.setToolTip(control, CINEMATIC_UNSUPPORTED_REASON if self.spec.id == "cinematics" else UNAVAILABLE_REASON)
        control.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        if isinstance(control, QComboBox):
            control.setMinimumContentsLength(CHOICE_MIN_CHARACTERS)
            control.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        return control

    def _setting_control(self, key: str, setting: Setting, parent: QWidget) -> QWidget:
        control: QWidget
        if key == "environment.environment":
            from ..settings_dock import CurrentEnvironmentCombo
            control = CurrentEnvironmentCombo(self.pane.shell.window.controllers.environment, parent)
            self.scope.bind(control, key, signal=control.currentIndexChanged)
            return control
        if setting.editor_id == "optional_number":
            from .page_editors import ClassicOptionalNumber
            controller: ToolController = self.pane.shell.window.controllers.registry.setting(key)[0]
            bounds: tuple[float, float] | None = setting.bounds(controller)
            control = (ClassicOptionalNumber("", parent, low=bounds[0], high=bounds[1]) if bounds is not None
                       else ClassicOptionalNumber("", parent))
            control.spin.setToolTip(setting.tooltip or setting.label)
            self.scope.bind(control, key)
            return control
        if key in ("decals.position", "tracks.point_position"):
            from .page_editors import ClassicPositionEdit
            control = ClassicPositionEdit(parent)
            self.scope.bind(control, key)
            return control
        if setting.editor_id == "resource":
            from .page_editors import TextureResource
            control = TextureResource(self.pane.shell, parent)
            control.name.hide()
            self.scope.register_editor(key, control)
            return control
        if setting.editor_id == "colour":
            from .field_row import ClassicSwatchButton
            controller: ToolController = self.pane.shell.window.controllers.registry.setting(key)[0]
            control = ClassicSwatchButton(controller, controller.preview_field(setting.name), parent)
            self.scope.bind(control, key, signal=control.colour_selected)
            return control
        if setting.type is bool:
            return QCheckBox(parent)
        if setting.choices is not None:
            control = QComboBox(parent)
        elif setting.type is int:
            control = QSpinBox(parent)
            control.setRange(SIGNED_INT_MIN, SIGNED_INT_MAX)
            control.setFont(QFont("MS Shell Dlg", SPIN_FONT_SIZE_PT))
        elif setting.type is float:
            control = ClassicFloatSpin(parent, decimals=setting.decimals)
        elif setting.type is str:
            control = QLineEdit(parent)
        else:
            control = QPushButton("Edit...", parent)
            control.setProperty("editorKey", key)
            self.scope.register_editor(key, control)
            return control
        if isinstance(control, (QSpinBox, ClassicFloatSpin)):
            control.setAlignment(Qt.AlignmentFlag.AlignCenter)
            control.setKeyboardTracking(setting.commit_policy is not CommitPolicy.EDITING_FINISHED)
        self.scope.bind(control, key)
        return control

    def _register_handlers(self) -> None:
        links: Links = self._links
        if self.spec.id == "objects":
            objects: ObjectsController = self.pane.shell.window.controllers.objects
            links.connect(objects.changed, self._on_objects_changed)
            links.connect(objects.availability_changed, self._on_objects_availability_changed)
        # legacy-classic sections 3.3-3.8 project summaries and brush state beyond
        # binder-owned fields; object roster/availability uses the listeners above.
        for family in self.spec.controllers:
            if family == "objects":
                continue
            controller: ToolController = self.pane.shell.window.controllers.by_id(family)
            links.connect(controller.changed, self._on_controller_changed)
            links.connect(controller.availability_changed, self._on_controller_availability_changed)
            if family in ("zones", "tracks", "decals"):
                links.connect(controller.record_loaded, self._on_controller_record_loaded)
        if self.spec.id == CINEMATIC_PAGE_ID:
            links.connect(self.pane.shell.window.session.selection_changed, self._on_session_selection_changed)
            links.connect(self.pane.shell.window.session.playback_changed, self._on_session_playback_changed)
        links.connect(self.pane.shell.window.session.document_edited, self._on_session_document_edited)
        links.connect(self.pane.shell.window.session.document_replaced, self._on_session_document_replaced)
        # Deferred groups wire their own rows in ensure_group_built.
        self._register_row_handlers(self.rows)

    def _register_row_handlers(self, rows: list[PageRow]) -> None:
        links: Links = self._links
        registry: Registry = self.pane.shell.window.controllers.registry
        for row in rows:
            if row.spec.widget_id == "environment_filter":
                links.connect(row.control.toggled, self._on_environment_filter_toggled)
            elif row.spec.widget_id in ZONE_TOGGLE_MODES:
                mode: str = ZONE_TOGGLE_MODES[row.spec.widget_id]
                links.connect(row.control.clicked, partial(self._on_zone_mode_clicked, mode))
            elif row.spec.widget_id == "cinematic_key_strip":
                links.connect(row.control.frame_clicked, self._on_key_strip_frame_clicked)
            elif row.spec.widget_id == "height_operation":
                links.connect(row.control.activated, partial(self._on_operation_activated, row.control))
            elif row.spec.widget_id == "texture_brush_style":
                links.connect(row.control.activated, partial(self._on_brush_style_activated, row.control))
            elif row.spec.widget_id == "object_mode":
                links.connect(row.control.activated, partial(self._on_object_mode_activated, row.control))
            elif isinstance(getattr(row.control, "choose", None), QPushButton):
                links.connect(row.control.choose.clicked, partial(self._on_resource_clicked, row.key, row.control))
            elif row.key == "tracks.texture":
                links.connect(row.control.clicked, self.pane.shell.window.controllers.tracks.browse_texture)
            elif row.key in registry._commands:
                links.connect(row.control.clicked, partial(self._on_command_clicked, row.key))
            elif isinstance(row.control, QPushButton) and row.control.property("editorKey"):
                links.connect(row.control.clicked, partial(self._on_editor_clicked, row.key))

    def _on_environment_filter_toggled(self, _checked: bool) -> None:
        self._refresh_environment_filter()

    def _refresh_environment_filter(self) -> None:
        controller: EnvironmentController = self.pane.shell.window.controllers.environment
        document: MapDocument | None = controller.map_document
        combo: QComboBox = self.controls["environment.environment"][0]
        show_all: bool = next(row.control.isChecked() for row in self.rows
            if row.spec.control_id == ENVIRONMENT_VIEW_ALL_CONTROL_ID)
        selected: int | None = controller.get("environment")
        weather: object = (fields.read_value(document, "env.weather", {"env": selected})
            if not show_all and document is not None and selected is not None else None)
        # Hide popup rows without changing the binder's indices or current draft.
        for index in range(combo.count()):
            target: int = combo.itemData(index)
            matches_weather: bool = show_all or document is None or fields.read_value(document, "env.weather", {"env": target}) == weather
            combo.view().setRowHidden(index, not show_all and not matches_weather)

    def _on_key_strip_frame_clicked(self, frame: int) -> None:
        self.pane.shell.window.controllers.cinematics.set("frame", frame)

    def _on_controller_changed(self, _name: str) -> None:
        if self.can_refresh():
            for glyph in self.brush_glyphs:
                glyph.update()
        self.request_refresh()

    def _on_controller_availability_changed(self) -> None:
        self.request_refresh(content_changed=False)

    def _on_controller_record_loaded(self) -> None:
        # Selecting records with equal editable values still changes summaries.
        self.request_refresh()

    def _on_session_selection_changed(self, _selection: tuple[int, ...]) -> None:
        self.request_refresh()

    def _on_session_playback_changed(self, kind: str, _frame: int) -> None:
        if kind == "cinematic":
            self.request_refresh()

    def _on_session_document_edited(self, kind: str, _document: object) -> None:
        if kind == "map" or self.spec.id == CINEMATIC_PAGE_ID:
            self.request_refresh()

    def _on_session_document_replaced(self, kind: str, _document: object) -> None:
        if kind == "map" or self.spec.id == CINEMATIC_PAGE_ID:
            self.request_refresh()

    def _on_zone_mode_clicked(self, mode: str, checked: bool) -> None:
        self.pane.shell.window.controllers.zones.set("zone_mode", mode if checked else "")
        self.refresh()

    def _on_resource_clicked(self, key: str, control: QWidget, _checked: bool = False) -> None:
        selected: str | None = control.choose_name()
        if selected is not None:
            controller: ToolController
            setting: Setting
            controller, setting = self.pane.shell.window.controllers.registry.setting(key)
            controller.set(setting.name, selected)
        self.refresh()

    def _on_objects_changed(self, _name: str) -> None:
        if self.can_refresh():
            self.refresh()
        else:
            self.request_refresh()

    def _on_objects_availability_changed(self) -> None:
        if self.can_refresh() and self._read_row_states() != self._shown_states:
            self.refresh()
        else:
            self.request_refresh(content_changed=False)

    def _on_command_clicked(self, key: str, _checked: bool = False) -> None:
        self.pane.shell.window.command_dispatcher.dispatch(key)

    def _on_editor_clicked(self, key: str, _checked: bool = False) -> None:
        family: str = key.split(".", 1)[0]
        name: str = "placement" if family == "objects" and key != "objects.properties" else EDITOR_PANELS.get(family, "tools")
        dock: QDockWidget = self.pane.shell.docks[name]
        dock.show()
        dock.raise_()
        if name == "features":
            dock.tabs.setCurrentIndex(tuple(FEATURE_TOOLS.values()).index(family))
        if name == "settings":
            dock.show_group("Layer materials" if family == "texture" else "Water" if family == "water" else "Environment/Lighting")

    def _on_operation_activated(self, control: QComboBox, index: int) -> None:
        from ...original_brushes import STYLES
        hub: Controllers = self.pane.shell.window.controllers
        choice: str = control.itemData(index)
        hub.height.set("original_style", choice if choice in STYLES else TED_EDIT_STYLE)
        if choice not in STYLES:
            hub.session_controller.set("tool", choice)

    def _on_object_mode_activated(self, control: QComboBox, index: int) -> None:
        self.pane.shell.window.controllers.objects.set("mode", control.itemData(index))
        self.refresh()

    def _on_brush_style_activated(self, control: QComboBox, index: int) -> None:
        choice: str = control.itemData(index)
        hub: Controllers = self.pane.shell.window.controllers
        from ...original_brushes import STYLES
        if choice in STYLES:
            hub.texture.set("original_style", choice)
            self.refresh()
            return
        hub.texture.set("original_style", TED_EDIT_STYLE)
        if choice == "Paint passability":
            hub.session_controller.set("tool", choice)
            return
        family: str = "passability" if hub.tool() == "Paint passability" else "texture"
        hub.by_id(family).set("shape", choice)
        self.refresh()

    def _can_refresh_bindings(self) -> bool:
        # Retained current bindings join the existing swap-end binder batch;
        # the page's layout and bespoke editors still wait until finished.
        return (self._built and not self.pane._selecting and self.pane.current_page_id == self.spec.id
                and not self.pane.shell._parked)

    def can_refresh(self) -> bool:
        return self._can_refresh_bindings() and self.pane.shell.window.interface_switcher.pending is None

    def get_field_spec(self, document: MapDocument, name: str) -> fields.Field | None:
        preview: bytes = document._object_preview_bytes
        # Every field in this page reads the same immutable record snapshot.
        # Enumerating targets per row repeats hundreds of kernel path walks.
        if self._field_specs_snapshot is not preview:
            self._field_specs_snapshot = preview
            self._field_specs = {spec.name: spec for spec in fields.list_fields(document)}
        return self._field_specs.get(name)

    def mark_stale(self) -> None:
        self._dirty = True
        self._content_dirty = True

    def request_refresh(self, *, content_changed: bool = True) -> None:
        self._dirty = True
        self._content_dirty |= content_changed
        if self.can_refresh() and not self._refresh_scheduled:
            self._refresh_scheduled = True
            call_later(0, self, self._refresh_if_dirty)

    def _refresh_if_dirty(self) -> None:
        self._refresh_scheduled = False
        if self._dirty and self.can_refresh():
            # The window's chrome turn repeats availability after tool routing.
            # It cannot invalidate an already populated page with equal gates.
            if self._content_dirty or self._read_row_states() != self._shown_states:
                self.refresh()
            else:
                self._dirty = False

    def _read_row_states(self) -> tuple[Applicability | None, ...]:
        states: dict[tuple[ToolController, object], Applicability] = {}
        rows: list[Applicability | None] = []
        for row in self.rows:
            state: Applicability | None = None
            if row.setting is not None:
                key: tuple[ToolController, object] = (row.controller, row.setting.applicability)
                if key not in states:
                    states[key] = row.setting.applies(row.controller)
                state = states[key]
            elif row.command is not None:
                state = row.command.state(row.controller)
            rows.append(state)
        return tuple(rows)

    def refresh(self) -> None:
        self._dirty = True
        if not self.can_refresh():
            return
        self._dirty = False
        self._content_dirty = False
        shell: LegacyShell = self.pane.shell
        hub: Controllers = shell.window.controllers
        tool: str = hub.tool()
        for spec in self.spec.groups:
            if spec.show_when is not None and tool in spec.show_when:
                self.ensure_group_built(spec.label, refresh=False)
        self._shown_states = self._read_row_states()
        self.scope.refresh()
        for group in self.groups.values():
            group_tools: frozenset[str] | None = group.property("showWhen")
            group.setVisible(group_tools is None or tool in group_tools)
        caption_controls: dict[QLabel, QWidget] = {}
        for row, state in zip(self.rows, self._shown_states):
            group_tools: frozenset[str] | None = self.groups[self.template_layout.row_groups[row.control]].property("showWhen")
            shown: bool = group_tools is None or tool in group_tools
            shown = shown and (row.spec.show_when is None or tool in row.spec.show_when)
            if row.spec.bind_by_tool:
                shown = shown and (tool, row.key) in row.spec.bind_by_tool
            if row.setting is not None:
                shown = shown and not state.hidden
            row.control.setVisible(shown)
            if row.label is not None:
                if shown and row.label.property("templateCaption") is not False:
                    caption_controls[row.label] = row.control
        for row in self.rows:
            if row.label is not None:
                row.label.setVisible(row.label in caption_controls)
                if row.label in caption_controls:
                    row.label.setBuddy(caption_controls[row.label])
        self._refresh_display(hub, tool)
        self.template_layout.apply()

    def _refresh_row_caption(self, row: PageRow, hub: Controllers) -> None:
        if row.label is None:
            return
        caption: object = row.label.property("templateCaption")
        if self.spec.id == "water":
            name: str = row.key.removeprefix("water.")
            if row.spec.control_id == WATER_SKY_COLOUR_CONTROL_ID:
                caption = ""
            elif name in ("bump_scroll_tilt", "water_scroll_tilt"):
                caption = "Tilt"
            elif name in WATER_MODE_LABEL_KEYS:
                # The original leaves unused colour faces and the third
                # unused texture unlabelled, but names the first two Unused.
                is_blank: bool = hub.water.is_unused(name) and name in ("color_1", "color_2", "texture_2")
                caption = "" if is_blank else hub.water.label_for(name)
        if isinstance(caption, str):
            _write_text(row.label, caption)

    def _refresh_display(self, hub: Controllers, tool: str) -> None:
        controller: ToolController
        setting: Setting
        for glyph in self.brush_glyphs:
            glyph.update()
        for bank, heading in self.water_headings.items():
            _write_text(heading, hub.water.heading_for(bank))
        for row, state in zip(self.rows, self._shown_states):
            if row.spec.widget_id == "cinematic_timeline":
                document: CinematicDocument | None = hub.cinematics.document
                frame: int = hub.cinematics.get("frame")
                revision: int = document.revision if document is not None else 0
                timeline_cache_key: tuple[CinematicDocument | None, int] = (document, revision)
                if timeline_cache_key != self._timeline_cache_key:
                    self._timeline_extents = cinematic_timeline_range(document, 0, 0)
                    self._timeline_cache_key = timeline_cache_key
                first_frame: int
                last_frame: int
                first_frame, last_frame = self._timeline_extents
                total_frames: int = hub.cinematics.get("total_frames")
                with QSignalBlocker(row.control):
                    row.control.setRange(max(SIGNED_INT_MIN, min(first_frame, frame, total_frames)),
                        min(SIGNED_INT_MAX, max(last_frame, frame, total_frames)))
                    row.control.setValue(frame)
            elif row.spec.widget_id == "cinematic_key_strip":
                document: CinematicDocument | None = hub.cinematics.document
                slot: int | None = hub.cinematics.get("slot")
                revision: int = document.revision if document is not None else 0
                strip_cache_key: tuple[CinematicDocument | None, int, int | None] = (document, revision, slot)
                timeline: QSlider = self.controls["cinematics.frame"][0]
                row.control.set_range(timeline.minimum(), timeline.maximum())
                if strip_cache_key != self._strip_cache_key:
                    frames: list[int] = ([key.frame for key in document.slot(slot).records if hasattr(key, "frame")]
                                         if document is not None and slot is not None else [])
                    row.control.set_keys(frames, TRACK_COLOURS.get(slot, EVENT_COLOUR))
                    self._strip_cache_key = strip_cache_key
                row.control.set_frame(hub.cinematics.get("frame"))
            elif row.spec.widget_id == "cinematic_distance":
                sample: CinematicSample | None = hub.cinematics.sample()
                has_camera_target: bool = (sample is not None and sample.camera is not None
                                           and sample.target is not None)
                distance: float = dist(sample.camera, sample.target) if has_camera_target else 0.
                _write_text(row.control, f"{distance:.{DISPLAY_DECIMAL_PLACES}f}")
            elif row.spec.widget_id == "cinematic_selected_object":
                selection: tuple[int, ...] = hub.session.selection
                object_id: int | None = selection[0] if selection else None
                selected_name: str = "None"
                if object_id is not None and hub.session.map_document is not None:
                    matches: list[ObjectInfo] | tuple[()] = hub.session.map_document.object_occurrences().get(object_id, ())
                    selected_name = "Unavailable"
                    if len(matches) == 1:
                        selected_type_crc: int = matches[0].type_crc
                        selected_name = self.pane.shell.window.type_names.get(selected_type_crc, str(object_id))
                _write_text(row.control, selected_name)
            if row.refresh is not None:
                row.refresh()
            self._refresh_row_caption(row, hub)
            if self.spec.id == "water" and row.key.startswith("water."):
                name: str = row.key.split(".", 1)[1]
                caption: str = row.spec.label
                if name in WATER_MODE_LABEL_KEYS:
                    caption = hub.water.label_for(name)
                if row.control.accessibleName() != caption:
                    row.control.setAccessibleName(caption)
                row.control.setEnabled(row.control.isEnabled() and not hub.water.is_unused(name))
            if row.spec.widget_id == "zone_count":
                _write_text(row.control, len(hub.zones.records()))
            elif row.spec.widget_id == "zone_centre":
                zone: ZoneInfo | None = hub.zones.current()
                has_centre: bool = zone is not None and zone.centre is not None
                _write_text(row.control, ", ".join(f"{coordinate:.0f}" for coordinate in zone.centre) if has_centre else "")
            elif row.spec.widget_id == "track_counts":
                track: TrackInfo | None = hub.tracks.current()
                properties: dict[str, object] = dict(track.properties) if track is not None else {}
                _write_text(row.control, f"{len(track.points)} / {properties['display_flags']} / "
                            f"{properties['spacing']:.{DISPLAY_DECIMAL_PLACES}f}" if track is not None else "")
            elif row.spec.widget_id in ZONE_TOGGLE_MODES:
                mode: str = ZONE_TOGGLE_MODES[row.spec.widget_id]
                with QSignalBlocker(row.control):
                    row.control.setChecked(hub.zones.get("zone_mode") == mode)
                state: Applicability = hub.zones.gate(mode)
                row.control.setEnabled(state.enabled)
                tooltip: str = state.reason or row.spec.label
                if row.control.toolTip() != tooltip:
                    row.control.setToolTip(tooltip)
            elif row.spec.widget_id == "environment_available":
                _write_text(row.control, len(hub.environment.environment_choices()))
                self._refresh_environment_filter()
            if row.setting is not None:
                controller, setting = row.controller, row.setting
                if row.resource_name is not None:
                    _write_text(row.resource_name, controller.get(setting.name) or "")
                    _write_text(row.control.choose, controller.get(setting.name) or "None")
                    row.control.setEnabled(state.enabled)
                    if row.control.statusTip() != state.reason:
                        row.control.setStatusTip(state.reason)
                if isinstance(row.control, QPushButton) and setting.type is object:
                    row.control.setEnabled(state.enabled)
                    tooltip = state.reason or setting.tooltip or setting.label
                    if row.control.toolTip() != tooltip:
                        row.control.setToolTip(tooltip)
            # Connect Zone uses the interactive mode gate above, not the command
            # gate that requires two selected zones (legacy-classic section 3.8).
            elif row.command is not None and row.spec.widget_id != "zone_connect_toggle":
                if row.control.statusTip() != state.reason:
                    row.control.setStatusTip(state.reason)
            if row.key == "tracks.texture":
                _write_text(row.control, hub.tracks.get("texture") or "None")
                row.control.setEnabled(hub.tracks.gate("set_texture").enabled)
                reason: str = hub.tracks.gate("set_texture").reason
                if row.control.statusTip() != reason:
                    row.control.setStatusTip(reason)
            elif row.key == "tracks.segment_width" and isinstance(row.control, ClassicFloatSpin):
                row.control.display_decimals = 0
                _write_text(row.control.lineEdit(), row.control.textFromValue(row.control.value()))
            if row.key == "passability.code" and row.label is not None:
                row.label.setEnabled(row.control.isEnabled())
            if row.key in ("cinematics.frame", "cinematics.start_frame", "cinematics.end_frame") and isinstance(row.control, QAbstractSpinBox):
                row.control.setReadOnly(True)
                if row.control.palette().color(QPalette.ColorRole.Base) != QColor(READOUT_FACE_COLOUR):
                    palette: QPalette = row.control.palette()
                    palette.setColor(QPalette.ColorRole.Base, QColor(READOUT_FACE_COLOUR))
                    row.control.setPalette(palette)
            if row.key == "tracks.apply_river_passability":
                # Command dispatch still validates the controller gate on click.
                row.control.setEnabled(hub.session.map_document is not None)
            if row.spec.widget_id == "height_operation":
                row.control.setCurrentIndex(row.control.findData(hub.height.get("original_style") if hub.height.get("original_style") != TED_EDIT_STYLE else tool))
            elif row.spec.widget_id == "object_mode":
                row.control.setCurrentIndex(row.control.findData(hub.objects.get("mode")))
            elif row.spec.widget_id == "texture_brush_style":
                shape: str = "Paint passability" if tool == "Paint passability" else hub.texture.get("original_style") if hub.texture.get("original_style") != TED_EDIT_STYLE else hub.texture.get("shape")
                row.control.setCurrentIndex(row.control.findData(shape))
            elif row.key == "passability.code":
                controller, setting = row.controller, row.setting
                row.control.setEnabled(state.enabled and (tool == "Paint passability" or uses_original_passability(hub)))
                if row.label is not None:
                    row.label.setEnabled(row.control.isEnabled())
                reason: str = (state.reason or PASSABILITY_REASON) if tool != "Paint passability" and not uses_original_passability(hub) else state.reason
                tooltip = reason or setting.tooltip or setting.label
                if row.control.toolTip() != tooltip:
                    row.control.setToolTip(tooltip)


    def release(self) -> None:
        # Lazy imports avoid loading page editor implementations before a page is visited.
        from .cinematic import CinematicTracks
        from .field_row import ClassicField
        # A constructor can fail before its track control is registered as a row.
        for tracks in self.findChildren(CinematicTracks):
            tracks.release()
        links: Links | None = getattr(self, "_links", None)
        if links is not None:
            links.release()
        scope: _BindingScope | None = getattr(self, "scope", None)
        if scope is not None:
            scope.release()
        # A field can fail midway through construction, before it becomes a row.
        for field in self.findChildren(ClassicField):
            field.release()
        for row in getattr(self, "rows", ()):
            if isinstance(row.control, ClassicField):
                continue
            release: Callable[[], None] | None = getattr(row.control, "release", None)
            if release is not None:
                release()


class ToolPane(QDockWidget):
    # The pane announces page routing; the toolbar follows without building a page.
    page_selected = Signal(str)

    def __init__(self, shell: LegacyShell) -> None:
        super().__init__("Tool pane", shell.window)
        self.shell: LegacyShell = shell
        self.setObjectName("toolPaneDock")
        self.setAllowedAreas(Qt.DockWidgetArea.LeftDockWidgetArea)
        self.setFeatures(QDockWidget.DockWidgetFeature.NoDockWidgetFeatures)
        self.setTitleBarWidget(QWidget(self))
        self.stack: QStackedWidget = QStackedWidget(self)
        self.stack.setObjectName("classicToolPages")
        self.setWidget(self.stack)
        self.pages: dict[str, ClassicPage] = {}
        self.placeholders: dict[str, QWidget] = {}
        self.last_tools: dict[str, str] = {}
        self.current_page_id = ""
        self._selecting = False
        self.page_actions: dict[str, QAction] = {}
        self._links: Links = Links()
        group: QActionGroup = QActionGroup(self)
        group.setExclusive(True)
        for spec in PAGES:
            placeholder: QWidget = QWidget(self.stack)
            self.placeholders[spec.id] = placeholder
            self.stack.addWidget(placeholder)
            action: QAction = QAction(spec.label, self)
            action.setCheckable(True)
            action.setData(spec.id)
            group.addAction(action)
            self.page_actions[spec.id] = action
        self._register_handlers()
        shell.binder.register_editor("session.tool", self)
        mark_legacy_owned(self)
        apply_classic(self)
        self.hide()

    def showEvent(self, event: QShowEvent) -> None:
        from ..timers import call_later
        if self.shell.window.interface_switcher.pending is None:
            call_later(0, self, self.shell.apply_initial_layout)
        # Build the page skipped while hidden; if startup has since asked for
        # Modern, the parked pane builds none.
        call_later(0, self, self.sync)
        super().showEvent(event)

    def _register_handlers(self) -> None:
        for action in self.page_actions.values():
            self._links.connect(action.triggered, partial(self._on_page_action_triggered, action))
        self._links.connect(self.shell.window.controllers.session_controller.changed, self._on_session_changed)
        self._links.connect(self.shell.window.session.document_replaced, self._on_document_replaced)

    def _on_page_action_triggered(self, action: QAction, _checked: bool = False) -> None:
        self.select_page(action.data())

    def _on_session_changed(self, name: str) -> None:
        if name == "tool":
            self.sync()

    def _on_document_replaced(self, _kind: str, _document: object) -> None:
        self.sync()

    def page_reason(self, page_id: str) -> str:
        document: MapDocument | None = self.shell.window.session.map_document
        is_space: bool = document is not None and getattr(document, "kind", None) == "space"
        return LAND_PAGE_REASON if is_space and PAGE_BY_ID[page_id].land_only else ""

    def select_page(self, page_id: str) -> bool:
        if self.page_reason(page_id):
            return False
        spec: Page = PAGE_BY_ID[page_id]
        tool: str = self.last_tools.get(page_id, spec.tools[0])
        # Tool notifications fan out through controllers and back into sync().
        # Route first, then populate once all synchronous notifications settle.
        self._selecting = True
        # ToolPane.sync and Toolbars._sync_modes read current_page_id during
        # tool notifications: both must route the shared tool to its target home.
        previous_page_id: str = self.current_page_id
        self.current_page_id = page_id
        try:
            with self.shell.binder.batched():
                self.shell.window.controllers.session_controller.set("tool", tool)
        finally:
            self._selecting = False
            self.current_page_id = previous_page_id
        self._show_page(page_id)
        return True

    def sync(self) -> None:
        tool: str = self.shell.window.controllers.tool()
        current: Page | None = PAGE_BY_ID.get(self.current_page_id)
        # Measure has several homes; Height is the fallback when the current page has none.
        home: Page = PAGE_BY_ID["height"] if tool == "Measure" else next(page for page in PAGES if tool in page.tools)
        page_id: str = current.id if current is not None and tool in current.tools else home.id
        self.last_tools[page_id] = tool
        for name, action in self.page_actions.items():
            reason: str = self.page_reason(name)
            action.setEnabled(not reason)
            tooltip: str = ENVIRONMENT_TOOLTIP if name == "environment" else PAGE_BY_ID[name].label
            tooltip = reason or tooltip
            if action.toolTip() != tooltip:
                action.setToolTip(tooltip)
            status: str = reason or PAGE_BY_ID[name].label
            if action.statusTip() != status:
                action.setStatusTip(status)
        self._show_page(page_id)

    def _show_page(self, page_id: str) -> None:
        if self._selecting:
            return
        page_changed: bool = self.current_page_id != page_id
        self.current_page_id = page_id
        self.page_actions[page_id].setChecked(True)
        switcher: InterfaceSwitcher = self.shell.window.interface_switcher
        # A parked pane can follow tool changes without constructing a page
        # in Modern or inside the request-to-readiness timing window.
        window: MainWindow = self.shell.window
        is_mounted_or_starting: bool = window.shell is None or window.shell is self.shell
        # Startup builds Legacy before the window shows and then mounts the saved
        # interface: a page is a third of a second nobody sees unless Legacy stays.
        can_build: bool = (is_mounted_or_starting and not self.shell._parked and switcher.pending is None
                           and self.isVisible())
        built_page: bool = page_id not in self.pages and can_build
        if built_page:
            self._build_page(page_id)
        shown_page: QWidget = self.pages.get(page_id, self.placeholders[page_id])
        self.stack.setCurrentWidget(shown_page)
        if page_id in self.pages:
            page = self.pages[page_id]
            needs_refresh: bool = can_build and not built_page and (page_changed or page._dirty)
            if needs_refresh:
                page.refresh()
        if page_changed:
            self.page_selected.emit(page_id)

    def _build_page(self, page_id: str) -> None:
        from ..shells.legacy import top_levels
        from .style import TopLevels

        # A complete tree gets one style walk; the application filter would
        # otherwise style each child as construction polishes it.
        watcher: TopLevels = top_levels(self.shell.window)
        was_watching: bool = watcher.is_watching
        watcher.stop_watching()
        page: ClassicPage = ClassicPage.__new__(ClassicPage)
        index: int = self.stack.indexOf(self.placeholders[page_id])
        try:
            try:
                ClassicPage.__init__(page, self, PAGE_BY_ID[page_id])
                # Populate and style while hidden so Qt lays out the finished tree once.
                page.refresh()
                apply_classic(page)
                self.stack.removeWidget(self.placeholders[page_id])
                self.stack.insertWidget(index, page)
                self.stack.setCurrentWidget(page)
            except Exception:
                page.release()
                self.stack.removeWidget(page)
                if self.stack.indexOf(self.placeholders[page_id]) < 0:
                    self.stack.insertWidget(index, self.placeholders[page_id])
                page.setParent(None)
                page.deleteLater()
                raise
            self.pages[page_id] = page
        finally:
            if was_watching:
                watcher.start_watching()

    def release(self) -> None:
        links: Links | None = getattr(self, "_links", None)
        if links is not None:
            links.release()
        pages: dict[str, ClassicPage] = getattr(self, "pages", {})
        for page in pages.values():
            page.release()
