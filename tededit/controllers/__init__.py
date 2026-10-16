"""The main window's controllers (the design notes recorded test results).

One controller per tool, one for Events and one for the session. The hub
builds them in CONTROLLER_CLASSES order, registers their schema entries and
holds what they share: the raster window a running edit touches (read by the
main window's document callback) and, from verification criteria, the brush stroke engine.
"""

from .base import Prompts, ToolController  # noqa: F401  (re-exported)
from .schema import Registry

CONTROLLER_CLASSES = []


class Controllers:
    def __init__(self, session, host=None, prompts=None):
        self.session = session
        self.host = host
        self.prompts = prompts if prompts is not None else Prompts()
        self.pending_window = None
        self.registry = Registry()
        self._items = []
        for cls in CONTROLLER_CLASSES:
            controller = cls(self)
            setattr(self, cls.attribute, controller)
            self._items.append(controller)
            self.registry.add(controller)
        for controller in self._items:
            controller.attached()

    def all(self):
        return tuple(self._items)

    def by_id(self, controller_id):
        return self.registry.controller(controller_id)

    def tool(self):
        """The active tool name. verification criteria moves this into the session controller."""
        dock = getattr(self.host, "tools_dock", None)
        return dock.tool if dock is not None else "Select"

    def for_tool(self, tool):
        return next((c for c in self._items if tool in c.legacy_tools), None)

    def notify_actions(self):
        update = getattr(self.host, "_update_actions", None)
        if callable(update):
            update()

    def end_stroke(self):
        """The host's full stroke end (views included), or the documents' alone headless."""
        end = getattr(self.host, "_end_stroke", None)
        if callable(end):
            end()
        else:
            self.close_strokes()

    def close_strokes(self):
        document = self.session.map_document
        if document is not None and getattr(document, "history", None) is not None \
                and document.history.stroke is not None:
            document.end_stroke()

    def close_transients(self):
        self.close_strokes()
        for controller in self._items:
            controller.close_transients()

    def refresh(self):
        for controller in self._items:
            controller.refresh()

from .session_controller import SessionController  # noqa: E402
from .view import ViewController  # noqa: E402

CONTROLLER_CLASSES.extend([SessionController, ViewController])

from .objects import ObjectsController  # noqa: E402

CONTROLLER_CLASSES.append(ObjectsController)
