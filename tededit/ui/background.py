"""Qt worker tasks: disk/archive work stays outside the GUI thread."""

import shiboken6
from PySide6.QtCore import QObject, QRunnable, Signal, Slot

from ..dds import decode_dds, decode_tga
from ..gamedata import GameData, background_ready, texture_path, type_names


class TaskSignals(QObject):
    finished = Signal(object, object)


class Task(QRunnable):
    def __init__(self, key, operation, ready=None):
        super().__init__()
        self.key, self.operation = key, operation
        self.ready = ready
        self.signals = TaskSignals()

    @Slot()
    def run(self):
        token = background_ready.set(self.ready)
        try:
            if self.ready is not None:
                self.ready.wait()
            result = self.operation()
        except Exception as exc:
            result = exc
        finally:
            background_ready.reset(token)
        # The receiver can be gone by now: PySide deletes this parentless
        # signals object while tearing the application down at exit, and the
        # global pool still waits for running workers. Nobody is left to take
        # the result, so it is dropped.
        if not shiboken6.isValid(self.signals):
            return
        try:
            self.signals.finished.emit(self.key, result)
        except RuntimeError:
            # Deleted between the check and the emit; anything else is real.
            if shiboken6.isValid(self.signals):
                raise


def _mod_options(mods):
    # Preserve the existing empty-mod call contract, including test providers
    # which replace GameData with a minimal root-only reader.
    return {"mods": mods} if mods else {}


def index_install(root, mods=()):
    data = GameData(root, **_mod_options(mods))
    names = type_names(data)
    data.cache_ui_catalogs()
    return data, names


def build_object_templates(root, names, mods=()):
    # Each job owns its GameData and archive cache. A cache miss scans every
    # shipped map in worker processes, so the GIL stays free for the GUI.
    from ..game_templates import build_out_of_process, load_or_build
    return load_or_build(GameData(root, **_mod_options(mods)), names, builder=build_out_of_process)


def cancel_object_templates():
    """Kill running template workers; a stale or closing window drops their result."""
    from ..game_templates import cancel_builds
    cancel_builds()


def thumbnail_sources(root, mods=(), cache_root=None):
    """Fresh live-renderer policies, constructed away from the GUI thread."""
    options = dict(_mod_options(mods), cache_root=cache_root)
    return GameData(root, **options), GameData(root, patches=False, **options)


def build_xml_catalogue(root, mods=()):
    """Read the editor's Add Object list without constructing any templates."""
    from .. import kernel
    from ..definitions import parsed_xml
    from ..templates import XmlCatalogue

    # Petroglyph's Add Object tree ignores patches: pass38, section 7.
    game = GameData(root, patches=False, **_mod_options(mods))
    synth = kernel.import_kernel_module("ted_object_synth")
    parser = kernel.import_kernel_module("xml_tolerant")
    parsed = parsed_xml(game)
    definitions = parsed.definitions
    factions = synth.load_factions(game.read)

    def tree(path):
        # The shared parse holds every DATA/XML/*.XML; anything else is read as before.
        root = parsed.roots.get(path.upper())
        if root is None:
            root, _warnings = parser.parse_bytes(game.read(path))
        return root

    names = {}
    for entry in tree("DATA/XML/GAMEOBJECTFILES.XML").children:
        if entry.tag.upper() != "FILE":
            continue
        file_root = tree("DATA/XML/" + entry.text.strip().replace("\\", "/"))
        for child in file_root.children:
            name = next((value for key, value in child.attrib.items() if key.upper() == "NAME"), None)
            if name:
                names.setdefault(name.upper(), None)
    offered = {}
    for kind in ("land", "space"):
        kind_names = []
        for name in names:
            try:
                if synth.editor_offers(definitions, name, kind):
                    kind_names.append(name)
            except (KeyError, ValueError):
                # A broken definition chain only excludes this type.
                continue
        offered[kind] = tuple(kind_names)
    from ..object_categories import editor_category
    return XmlCatalogue(definitions, factions, tuple(names), offered,
                        {name: editor_category(definitions, name) for name in names})


def load_slot_images(root, names, mods=()):
    # Each job owns its archive cache; switching installs or indexing names can
    # never mutate the same GameData concurrently.
    data = GameData(root, **_mod_options(mods))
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


def load_slot_thumbnails(root, names, mods=(), size=16):
    """The slot picker's thumbnails (X2): each named slot's texture, decoded
    and area-averaged to ``size`` square. (images by slot, failures)."""
    from ..raster import downscale_rgba
    images, failures = load_slot_images(root, names, mods)
    return {slot: downscale_rgba(image, size) for slot, image in images.items()}, failures


def load_feature_textures(root, names, mods=()):
    """Load the decal atlas and requested tracks with a job-owned archive cache."""
    data = GameData(root, **_mod_options(mods))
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
