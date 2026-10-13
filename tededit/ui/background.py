"""Qt worker tasks: disk/archive work stays outside the GUI thread."""

from PySide6.QtCore import QObject, QRunnable, Signal, Slot

from ..dds import decode_dds, decode_tga
from ..gamedata import GameData, texture_path, type_names


class TaskSignals(QObject):
    finished = Signal(object, object)


class Task(QRunnable):
    def __init__(self, key, operation):
        super().__init__()
        self.key, self.operation = key, operation
        self.signals = TaskSignals()

    @Slot()
    def run(self):
        try:
            result = self.operation()
        except Exception as exc:
            result = exc
        self.signals.finished.emit(self.key, result)


def index_install(root):
    data = GameData(root)
    return data, type_names(data)


def build_object_templates(root, names):
    # Each job owns its GameData and archive cache.
    from ..game_templates import load_or_build
    return load_or_build(GameData(root), names)


def load_slot_images(root, names):
    # Each job owns its archive cache; switching installs or indexing names can
    # never mutate the same GameData concurrently.
    data = GameData(root)
    images, failures = {}, []
    for slot, name in enumerate(names):
        if not name:
            continue
        try:
            path = texture_path(data, name)
            if path is None:
                raise FileNotFoundError(name)
            extension = path.rsplit(".", 1)[-1].lower()
            decoder = {"dds": decode_dds, "tga": decode_tga}.get(extension)
            if decoder is None:
                raise ValueError(f"Unsupported terrain texture extension: {extension}")
            images[slot] = decoder(data.read(path))
        except Exception as exc:
            failures.append(f"{slot}: {exc}")
    return images, failures


def load_feature_textures(root, names):
    """Load the decal atlas and requested tracks with a job-owned archive cache."""
    data = GameData(root)
    images, failures = {}, []
    atlas_name = "d_master_decal.dds"
    for name in dict.fromkeys((atlas_name, *(name.lower() for name in names if name))):
        try:
            path = texture_path(data, name)
            if path is None:
                raise FileNotFoundError(name)
            extension = path.rsplit(".", 1)[-1].lower()
            decoder = {"dds": decode_dds, "tga": decode_tga}.get(extension)
            if decoder is None:
                raise ValueError(f"Unsupported feature texture extension: {extension}")
            images[name] = decoder(data.read(path))
        except Exception as exc:
            failures.append(f"{name}: {exc}")
    atlas = images.get(atlas_name)
    return atlas, {name.lower(): images[name.lower()] for name in names
                   if name and name.lower() in images}, failures
