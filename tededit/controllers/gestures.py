"""Renderer-independent section 3.1 inventory; routers consume operation_id."""
from .schema import GestureEntry
from .terrain import HEIGHT_TOOLS


def register_gestures(registry):
    all_mods = ("Ctrl", "Shift", "Alt")
    def row(id, tools=None, buttons=(), mods=(), ignored=all_mods, priority=20,
            trigger="pointer", key=None, operation=None, enabled=True, reason=""):
        registry.add_gesture(GestureEntry(id, operation or id, None,
            frozenset(tools) if tools is not None else None, trigger, frozenset(buttons), key,
            frozenset(mods), frozenset(ignored), "viewport", priority, enabled, reason))
    row("height.primary_raise_lower", ("Raise", "Lower"), ("LMB",), ignored=("Shift", "Alt"), operation="height.primary")
    row("height.primary_other", HEIGHT_TOOLS[2:], ("LMB",), operation="height.primary")
    row("height.invert", ("Raise", "Lower"), ("LMB",), ("Ctrl",), ("Shift", "Alt"))
    row("height.smooth", HEIGHT_TOOLS, ("MMB",))
    row("passability.paint_middle", ("Paint passability",), ("MMB",))
    row("terrain.primary", ("Paint texture", "Paint passability"), ("LMB",))
    row("objects.pick", ("Select",), ("LMB",))
    row("tracks.pick", ("Tracks",), ("LMB",), ignored=("Alt",))
    row("camera.pan", buttons=("RMB",), ignored=("Shift", "Alt"), priority=0)
    row("camera.orbit_right", buttons=("RMB",), mods=("Ctrl",), ignored=("Shift", "Alt"), priority=0)
    row("camera.orbit_middle", buttons=("MMB",), priority=0)
    row("objects.cycle_placement", ("Place",), mods=("Shift",), ignored=("Ctrl", "Alt"), trigger="wheel")
    row("camera.zoom", trigger="wheel", priority=0)
    for key in ("Left", "Right", "Up", "Down"):
        row(f"camera.arrow_{key.lower()}", trigger="key-hold", key=key, ignored=("Shift", "Alt"), priority=0,
            operation="camera.arrow")
        row(f"camera.arrow_orbit_{key.lower()}", trigger="key-hold", key=key, mods=("Ctrl",), ignored=("Shift", "Alt"),
            priority=0, operation="camera.arrow")
    row("camera.hold_game", trigger="key-hold", key="Space", ignored=(), priority=0)
    reason = "3D gesture delivered in Phase 4"
    for id, tools, button, mods in (
        ("zones.paint", ("AI Zones",), "LMB", ("Shift",)),
        ("zones.erase", ("AI Zones",), "MMB", ("Shift",)),
        ("zones.paint_active", ("AI Zones",), "LMB", ()),
        ("zones.erase_active", ("AI Zones",), "MMB", ()),
        ("zones.create_or_move", ("AI Zones",), "LMB", ("Ctrl",)),
        ("tracks.start", ("Tracks",), "LMB", ("Ctrl", "Shift")),
        ("tracks.extend", ("Tracks",), "LMB", ("Shift",))):
        row(id, tools, (button,), mods, ("Alt",), enabled=False, reason=reason)
