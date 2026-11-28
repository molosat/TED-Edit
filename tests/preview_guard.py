"""Qt-free instrumentation for the native preview guards (Phase 7): which
kernel calls and game-data reads happen, and in which scope of a tool.

The native suites import it; ``test_preview_guard.py`` checks offscreen that
the guard catches what it is meant to."""

# The kernel entry points an object edit waits on. Callers reach them as
# kernel.<name>, so patching the module attribute times every call.
KERNEL_WORK = {"tededit.kernel": ("stage_operations", "stage_object_operations", "object_roster",
    "incremental_object_roster", "parse_readonly", "preflight_object_moves", "object_position")}

PREVIEW_READS = ("import_kernel_module", "document_kind")

# The Spline mode's scopes (the default).
SPLINE_SCOPES = (("prepare", "prepare"), ("preview", "_preview"), ("idle", "_idle_prepare"))

# The Density fill's: the press (begin, its refusal and any preparation it
# runs), replays and stamps ("preview"), and the idle preparation and timer callback.
DENSITY_SCOPES = (("press", "begin"), ("prepare", "prepare"), ("preview", "_compute"),
                  ("idle", "_idle_prepare"), ("idle", "_on_replay_timer_elapsed"))
DENSITY_READS = (*PREVIEW_READS, "object_capabilities")

# The scope a read is charged to when several are open: the most specific.
PRECEDENCE = ("preview", "idle", "press", "prepare")


def preview_reads(monkeypatch, doc, tool=None, scopes=None, names=PREVIEW_READS):
    """Record each kernel call (the KERNEL_WORK targets and ``names``: module
    imports and header reads) and game-data footprint read as (scope, name):
    "preview" inside preview generation, "idle" inside the idle preparation,
    "press" inside a press (the Density fill's begin), "prepare" inside a
    synchronous prepare (within a gesture or a setting change) and "other"
    elsewhere (the command refresh reads the header kind, for instance).
    ``tool`` and ``scopes`` ((scope, method), ...) name the tool's methods;
    the default is the Spline mode's."""
    from tededit import kernel
    if tool is None:
        from tededit.controllers import spline_tool
        tool, scopes = spline_tool.SplineTool, SPLINE_SCOPES
    reads, stack = [], []

    def scope_now():
        for scope in PRECEDENCE:
            if scope in stack:
                return scope
        return "other"

    def scoped(scope, original):
        def run(*args, **kwargs):
            stack.append(scope)
            try:
                return original(*args, **kwargs)
            finally:
                stack.pop()
        return run

    def recorded(name, original):
        def run(*args, **kwargs):
            reads.append((scope_now(), name))
            return original(*args, **kwargs)
        return run

    for scope, name in scopes:
        monkeypatch.setattr(tool, name, scoped(scope, getattr(tool, name)))
    for name in (*KERNEL_WORK["tededit.kernel"], *names):
        monkeypatch.setattr(kernel, name, recorded(name, getattr(kernel, name)))
    monkeypatch.setattr(doc, "obstacle_footprint", recorded("obstacle_footprint", doc.obstacle_footprint))
    return reads


def gesture_reads(reads):
    """The reads a gesture made itself (press, preview, synchronous prepare)."""
    return [read for read in reads if read[0] in ("press", "preview", "prepare")]
