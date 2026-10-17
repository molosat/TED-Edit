"""Camera command metadata. Surface attachment and pose behavior land in M2."""
from .base import ToolController
from .schema import Applicability, Command


def _not_ready(_):
    return Applicability.when(False, "Camera adapter is not ready")


class CameraController(ToolController):
    id = attribute = "camera"
    title = "Camera"
    COMMANDS = (
        Command("camera.overhead", "Overhead", "overhead", target_document="none", shortcut=("Ctrl+D",),
                availability=_not_ready, transaction_boundary="view"),
        Command("camera.home", "Home", "home", target_document="none", shortcut=("Home",), scope="viewport",
                availability=_not_ready, transaction_boundary="view", legacy_alias="Reset Camera"),
        Command("camera.perspective", "Perspective", "perspective", target_document="none", availability=_not_ready,
                transaction_boundary="view"),
        Command("camera.game", "Game camera", "game", target_document="none", availability=_not_ready,
                transaction_boundary="view"),
    )

    def overhead(self):
        return False

    def home(self):
        return False

    def perspective(self):
        return False

    def game(self):
        return False
