"""Renderer-independent section 3.1 inventory; routers consume operation_id."""

from __future__ import annotations
from typing import TYPE_CHECKING

from .schema import GestureEntry
from .terrain import GESTURE_SHAPE_TOOLS, HEIGHT_TOOLS, LINE_TOOLS, MASK_POLYGON_TOOL, POLYGON_FILLS, STAMP_TOOL

if TYPE_CHECKING:
    from .schema import Registry

# Above the plain brush rows, which also match Shift+click because they ignore modifiers.
STROKE_LINE_PRIORITY = 35


def register_gestures(registry: Registry) -> None:
    all_mods = ("Ctrl", "Shift", "Alt")
    def row(id: str, tools: tuple[str, ...] | None = None, buttons: tuple = (), mods: tuple = (),
            ignored: tuple = all_mods, priority: int = 20, trigger: str = "pointer", key: str | None = None,
            operation: str | None = None, enabled: bool = True, reason: str = "",
            modes: tuple[str, ...] | None = None) -> None:
        registry.add_gesture(GestureEntry(id, operation or id, None,
            frozenset(tools) if tools is not None else None, trigger, frozenset(buttons), key,
            frozenset(mods), frozenset(ignored), "viewport", priority, enabled, reason, frozenset(modes) if modes is not None else None))
    row("height.primary_raise_lower", ("Raise", "Lower"), ("LMB",), ignored=("Shift", "Alt"), operation="height.primary")
    row("height.primary_other", HEIGHT_TOOLS[2:], ("LMB",), operation="height.primary")
    row("height.invert", ("Raise", "Lower"), ("LMB",), ("Ctrl",), ("Shift", "Alt"))
    row("height.smooth", HEIGHT_TOOLS, ("MMB",))
    row("passability.paint_middle", ("Paint passability",), ("MMB",))
    row("terrain.primary", ("Paint texture", "Paint passability"), ("LMB",))
    row("terrain.line", LINE_TOOLS, ("LMB",), ("Shift",), ignored=("Ctrl",), priority=STROKE_LINE_PRIORITY)
    row("objects.pick", ("Select",), ("LMB",), ignored=("Ctrl", "Alt"), modes=("Select",))
    row("objects.drag", ("Select",), ("LMB",), trigger="drag", priority=30, modes=("Select",))
    # Phase 8 X6: an edge of the playable bounds, only while "Drag playable
    # bounds" is on and the cursor is over an edge (gesture_available).
    row("bounds.edge", ("Select",), ("LMB",), ignored=("Ctrl", "Shift", "Alt"), priority=35, modes=("Select",))
    row("objects.marquee", ("Select",), ("LMB",), trigger="drag", priority=20, modes=("Select",))
    row("objects.select_type", ("Select",), ("LMB",), trigger="double-click", modes=("Select",))
    row("objects.place", ("Place",), ("LMB",), priority=30, modes=("Place",))
    row("objects.place_shift", ("Select",), ("LMB",), mods=("Shift",), ignored=("Alt",),
        priority=30, modes=("Select",), operation="objects.place")
    row("objects.place_line", ("Place",), ("LMB",), mods=("Ctrl", "Shift"), ignored=("Alt",), priority=40, modes=("Place",))
    row("objects.place_line_shift", ("Select",), ("LMB",), mods=("Ctrl", "Shift"), ignored=("Alt",),
        priority=40, modes=("Select",), operation="objects.place_line")
    for mode in ("Eyedropper", "Scatter", "Ruler"):
        row(f"objects.{mode.lower()}", ("Select", "Place"), ("LMB",), modes=(mode,))
    # The Scatter mode's Density fill (W5): Ctrl erases, as brushes invert.
    # Available only in the Density fill (gesture_available), so the Rate
    # fill keeps Ctrl+LMB as objects.scatter, which ignores modifiers.
    row("objects.scatter_erase", ("Select", "Place"), ("LMB",), ("Ctrl",), ("Shift", "Alt"), priority=40,
        modes=("Scatter",))
    # The Density fill's Ring and Polygon shapes (M9 Decision 6): clicks add
    # points; a press on a handle drags it and Ctrl+click on one removes it
    # (available over a handle). All three only in those shapes, where
    # objects.scatter and objects.scatter_erase are unavailable
    # (gesture_available). Enter, Backspace and Esc are handled by the
    # routers while a field is pending, as for the Spline mode.
    row("objects.field_point", ("Select", "Place"), ("LMB",), ignored=("Shift", "Alt"), priority=30,
        modes=("Scatter",))
    row("objects.field_drag", ("Select", "Place"), ("LMB",), ignored=("Shift", "Alt"), priority=45,
        modes=("Scatter",))
    row("objects.field_remove", ("Select", "Place"), ("LMB",), ("Ctrl",), ("Shift", "Alt"), priority=45,
        modes=("Scatter",))
    # The Spline mode (W3, Phase 7 verification criteria): clicks add control points; a press
    # on a point drags it and Ctrl+click on one removes it (available only
    # over a point). Enter, Backspace and Esc are handled by the routers
    # while a spline is pending (Decision 4a).
    row("objects.spline_point", ("Select", "Place"), ("LMB",), ignored=("Shift", "Alt"), modes=("Spline",))
    row("objects.spline_drag", ("Select", "Place"), ("LMB",), ignored=("Shift", "Alt"), priority=40,
        modes=("Spline",))
    row("objects.spline_remove", ("Select", "Place"), ("LMB",), ("Ctrl",), ("Shift", "Alt"), priority=40,
        modes=("Spline",))
    row("tracks.pick", ("Tracks",), ("LMB",), ignored=("Alt",))
    # Ramp and Plateau (W1, Phase 7 Decision 2). A press on a ramp end handle
    # drags it; Enter, Return, Backspace and Esc are handled by the routers
    # while a shape is pending (Decision 4a), never as command shortcuts.
    point_tools: tuple[str, ...] = tuple(tool for tool in GESTURE_SHAPE_TOOLS if tool != STAMP_TOOL)
    row("shape.point", point_tools, ("LMB",), ignored=())
    row("stamp.apply", (STAMP_TOOL,), ("LMB",), ignored=("Shift",))
    row("shape.pick_target", ("Plateau",), ("LMB",), ("Ctrl",), ignored=())
    row("shape.lasso", ("Plateau", "Protect", *POLYGON_FILLS.values(), MASK_POLYGON_TOOL), ("LMB",), ("Shift",),
        ignored=())
    row("shape.handle", ("Ramp",), ("LMB",), ignored=(), priority=30)
    row("shape.commit", point_tools, ("LMB",), ignored=(), trigger="double-click")
    # The Path tool (X4): clicks add points; a press on a point drags it and
    # Ctrl+click on one removes it (both only over a point). Enter, Backspace
    # and Esc are handled by the routers while a path is pending or selected.
    # The operations carry the controller id ("paths") so its
    # gesture_available decides the handle rows.
    row("path.point", ("Path",), ("LMB",), ignored=("Shift", "Alt"), operation="paths.point")
    row("path.handle", ("Path",), ("LMB",), ignored=("Shift", "Alt"), priority=30, operation="paths.handle")
    row("path.remove", ("Path",), ("LMB",), ("Ctrl",), ("Shift", "Alt"), priority=40, operation="paths.remove")
    # The Measure tool (W2, Decision 3): clicks add points.
    row("measure.point", ("Measure",), ("LMB",), ignored=())
    row("camera.pan", buttons=("RMB",), ignored=("Shift", "Alt"), priority=0)
    row("camera.orbit_right", buttons=("RMB",), mods=("Ctrl",), ignored=("Shift", "Alt"), priority=0)
    row("camera.orbit_middle", buttons=("MMB",), priority=0)
    row("objects.cycle_placement", ("Place",), mods=("Shift",), ignored=("Ctrl", "Alt"), trigger="wheel", modes=("Place",))
    row("objects.cycle_placement_shift", ("Select",), mods=("Shift",), ignored=("Ctrl", "Alt"),
        trigger="wheel", modes=("Select",), operation="objects.cycle_placement")
    row("camera.zoom", trigger="wheel", priority=0)
    # Alt keys (Phase 8 X8, P8-D10 a and b): under the height, texture and
    # passability tools (and the paint tools' polygon fills) Alt+click picks
    # the value under the cursor and Alt+wheel / Alt+Shift+wheel change the
    # brush strength / size instead of zooming.
    family_tools = (*HEIGHT_TOOLS, "Paint texture", "Paint passability", *POLYGON_FILLS.values())
    row("terrain.pick", family_tools, ("LMB",), ("Alt",), ignored=("Ctrl", "Shift"), priority=30)   # as 2D
    row("brush.strength_wheel", family_tools, mods=("Alt",), ignored=(), trigger="wheel", priority=30)
    row("brush.size_wheel", family_tools, mods=("Alt", "Shift"), ignored=(), trigger="wheel", priority=30)
    for key in ("Left", "Right", "Up", "Down"):
        row(f"camera.arrow_{key.lower()}", trigger="key-hold", key=key, ignored=("Shift", "Alt"), priority=0,
            operation="camera.arrow")
        row(f"camera.arrow_orbit_{key.lower()}", trigger="key-hold", key=key, mods=("Ctrl",), ignored=("Shift", "Alt"),
            priority=0, operation="camera.arrow")
    row("camera.hold_game", trigger="key-hold", key="Space", ignored=(), priority=0)
    # Phase 4 feature gestures (the recorded test results). AI Zones rows match the
    # zones.zone_mode value ("" when no mode is active).
    zones, any_mode = ("AI Zones",), ("", "paint_cells", "erase_cells", "connect", "set_centre")
    row("decals.pick", ("Decals",), ("LMB",), ignored=("Ctrl", "Alt"))
    row("decals.place", ("Decals",), ("LMB",), ("Shift",), ("Alt",))
    row("tracks.start", ("Tracks",), ("LMB",), ("Ctrl", "Shift"), ("Alt",))
    row("tracks.extend", ("Tracks",), ("LMB",), ("Shift",), ("Alt",))
    row("zones.click", zones, ("LMB",), ignored=("Alt",), modes=("", "connect", "set_centre"))
    row("zones.paint", zones, ("LMB",), ("Shift",), ("Alt",), modes=("", "paint_cells", "erase_cells", "set_centre"))
    row("zones.erase", zones, ("MMB",), ("Shift",), ("Alt",), modes=any_mode)
    row("zones.paint_active", zones, ("LMB",), ignored=("Alt",), modes=("paint_cells",), operation="zones.paint")
    row("zones.erase_active", zones, ("LMB",), ignored=("Alt",), modes=("erase_cells",), operation="zones.erase")
    row("zones.erase_middle", zones, ("MMB",), ignored=("Alt",), modes=("paint_cells", "erase_cells"),
        operation="zones.erase")
    row("zones.create_or_move", zones, ("LMB",), ("Ctrl",), ("Alt",), modes=any_mode, operation="zones.ctrl_click")
    # Phase 5 cinematic marker gestures (inventory §16.1): LMB seeds, selects
    # and drags markers (Shift during a drag moves only z); Ctrl+LMB links the
    # hovered object to the selected Camera/Target key.
    row("cinematics.pick", ("Cinematics",), ("LMB",), ignored=("Shift", "Alt"))
    row("cinematics.link", ("Cinematics",), ("LMB",), ("Ctrl",), ("Shift", "Alt"))

    from dataclasses import replace
    for entry in registry.gestures():
        if entry.operation_id in ("objects.rotate_left", "objects.rotate_right"):
            registry._gestures[entry.id] = replace(entry, modes=frozenset({"Select"}))
