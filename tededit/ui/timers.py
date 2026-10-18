"""Single-shot callbacks that never keep their targets alive."""

import weakref

from PySide6.QtCore import QTimer


def call_later(delay_ms, context, method, *targets):
    """Run ``method(*targets)`` after ``delay_ms`` while ``context`` lives.

    PySide keeps a context-bound single-shot functor alive when the context is
    destroyed before the timer fires (closing a window, or a WinIdChange during
    teardown). A functor holding a bound method or a view kept the deleted
    window's scenes, effects and game data alive, so this one holds only weak
    references and does nothing once ``method``'s object or a target is gone."""
    method_ref = weakref.WeakMethod(method)
    target_refs = [weakref.ref(target) for target in targets]

    def call():
        bound = method_ref()
        values = [ref() for ref in target_refs]
        if bound is not None and all(value is not None for value in values):
            bound(*values)
    QTimer.singleShot(delay_ms, context, call)
