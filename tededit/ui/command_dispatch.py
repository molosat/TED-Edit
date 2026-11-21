"""One UI path collector for menus, Legacy panels and later Modern controls."""
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal, Mapping
from PySide6.QtWidgets import QFileDialog
from .. import kernel


@dataclass(frozen=True)
class PathPrompt:
    mode: Literal["open", "save"]
    title: str
    filter: str


PATH_PROMPTS = {
    "replay.open": PathPrompt("open", "Open replay", "Game Recordings (*.rec)"),
    "replay.save_as": PathPrompt("save", "Save replay", "Game Recordings (*.rec)"),
    "height.load_png": PathPrompt("open", "Load height map", "PNG images (*.png)"),
    "height.export_png": PathPrompt("save", "Export height map", "PNG images (*.png)"),
    "materials.load": PathPrompt("open", "Load Material Set", "Material Files (*.tem)"),
    "materials.save": PathPrompt("save", "Save Material Set", "Material Files (*.tem)"),
    "environment.load": PathPrompt("open", "Load Environment Set", "Environment Sets (*.tee)"),
    "environment.merge": PathPrompt("open", "Merge Environment Set", "Environment Sets (*.tee)"),
    "environment.save": PathPrompt("save", "Save Environment Set", "Environment Sets (*.tee)"),
}


class CommandDispatcher:
    def __init__(self, window):
        self.window = window

    def dispatch(self, command_id, *, parameters: Mapping[str, object] | None = None, parent=None):
        hub = self.window.controllers
        registry = hub.registry
        controller, command = registry.command(command_id)
        state = registry.state(command_id)
        if not state.enabled:
            controller.report("warning", state.reason)
            return False
        document = controller.map_document if command.target_document == "map" else hub.session.document(command.target_document) if command.target_document != "none" else None
        session_document = hub.session.map_document
        values = dict(parameters or {})
        prompt = PATH_PROMPTS.get(command_id)
        if prompt is not None and not values.get("path"):
            dialog = QFileDialog.getOpenFileName if prompt.mode == "open" else QFileDialog.getSaveFileName
            # Modal ownership always follows the active window, including parked panel triggers.
            owner = self.window.window()
            if command_id in ("replay.open", "replay.save_as"):
                # Replay panels share the controller's folder and injectable dialog prompts.
                choose_path: Callable[[str, str, str], str] = controller.prompts.choose_open if prompt.mode == "open" else controller.prompts.choose_save
                path = choose_path(prompt.title, controller.folder(), prompt.filter)
            else:
                path, _ = dialog(owner, prompt.title, "", prompt.filter)
            if not path:
                return False
            values["path"] = path
        current = controller.map_document if command.target_document == "map" else hub.session.document(command.target_document) if command.target_document != "none" else None
        if current is not document or hub.session.map_document is not session_document:
            controller.report("warning", "The command's document was replaced")
            return False
        state = registry.state(command_id)
        if not state.enabled:
            controller.report("warning", state.reason)
            return False
        missing = [p.name for p in command.parameters if p.name not in values]
        if missing:
            controller.report("warning", "Required parameters: " + ", ".join(missing))
            return False
        reports = []
        def capture(level, text):
            reports.append((level, text))
        controller.status.connect(capture)
        try:
            result = registry.run(command_id, **values)
            if result is False and not any(level in ("warning", "error") for level, _ in reports):
                notices = [text for level, text in reports if level == "notice" and text]
                if notices:
                    controller.report("warning", notices[-1])
            return result
        except Exception as exc:
            controller.report("error", kernel.error_message(exc))
            return False
        finally:
            controller.status.disconnect(capture)
