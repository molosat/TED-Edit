"""Legacy's Arrange group (Phase 8 X3): the arrange settings and a button per
Arrange command, shown in the Properties dock below the fields."""
from PySide6.QtWidgets import QComboBox, QDoubleSpinBox, QGroupBox, QLabel, QPushButton, QSpinBox, QVBoxLayout

SETTINGS = (("align_axis", QComboBox), ("align_to", QComboBox), ("circle_radius", QDoubleSpinBox),
            ("circle_start", QDoubleSpinBox), ("circle_facing", QComboBox), ("grid_columns", QSpinBox),
            ("grid_spacing", QDoubleSpinBox), ("snap_step", QComboBox), ("raise_offset", QDoubleSpinBox))
COMMANDS = ("objects.align", "objects.distribute", "objects.arrange_circle", "objects.arrange_grid",
            "objects.snap_headings", "objects.face_point", "objects.drop_to_terrain", "objects.raise_by")


class ArrangeGroup(QGroupBox):
    def __init__(self, controllers, binder, parent=None):
        super().__init__("Arrange", parent)
        self.setObjectName("arrangeGroup")
        controller = controllers.objects
        layout = QVBoxLayout(self)
        self.widgets = {}
        for name, kind in SETTINGS:
            widget = kind(self)
            widget.setObjectName("objects." + name)
            layout.addWidget(QLabel(controller.setting(name).label, self))
            layout.addWidget(widget)
            binder.bind(widget, "objects." + name)
            self.widgets[name] = widget
        self.buttons = {}
        for cid in COMMANDS:
            button = QPushButton(controllers.registry.command(cid)[1].label, self)
            button.setObjectName(cid)
            layout.addWidget(button)
            binder.bind_command(button, cid)
            self.buttons[cid] = button
