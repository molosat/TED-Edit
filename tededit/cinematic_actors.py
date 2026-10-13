"""Read-only cinematic actor attachment sampling, without Qt or game assets."""

from collections import OrderedDict
import math
from pathlib import PurePosixPath

from .kernel import import_kernel_module


class CinematicActors:
    """Resolve type inheritance and keep a bounded cache of parsed ALO/ALA files.

    ``bone_position`` takes an ALA frame. ``attachment_position`` takes elapsed
    cinematic frames and applies the type speed and ALA fps. None means ordinary
    heading resolution when assets are unavailable. The clip plays once and
    holds max(0, frame_count - 2); the object stays CINEMATIC and attached.
    Cinematic_Anim_Blend_Seconds crossfades only from a previous animation.
    Preview starts from the cinematic clip, so no blend is applied.
    A valid clip without either muzzle bone returns the object's own position.
    ``reason``, ``bone`` and ``file`` describe the most recent request for the UI.
    """

    def __init__(self, game_data, cache_size=32):
        self.game_data = game_data
        self.cache_size = max(1, cache_size)
        self._parsed = OrderedDict()
        self._definitions = None
        self.reason = self.bone = self.file = ""

    def _xml(self, path):
        return import_kernel_module("xml_tolerant").parse_bytes(self.game_data.read(path))[0]

    def _index(self):
        definitions, errors = {}, []
        listing = getattr(self.game_data, "list", None)
        paths = (listing("DATA/XML/*.XML") if callable(listing)
                 else ["DATA/XML/GAMEOBJECTFILES.XML"])
        pending = list(paths)
        seen = set()
        while pending:
            path = pending.pop(0).replace("\\", "/").upper()
            if path in seen:
                continue
            seen.add(path)
            try:
                root = self._xml(path)
            except Exception as exc:
                errors.append(f"Cannot read {path}: {type(exc).__name__}")
                continue
            for child in root.children:
                name = next((v for k, v in child.attrib.items() if k.casefold() == "name"), None)
                if name:
                    definitions.setdefault(name.casefold(), {
                        tag.tag.casefold(): tag.text.strip() for tag in child.children if tag.text.strip()})
                elif not callable(listing) and child.text.strip().upper().endswith(".XML"):
                    reference = child.text.strip().replace("\\", "/").upper()
                    pending.append(reference if reference.startswith("DATA/") else "DATA/XML/" + reference)
        self._definitions = definitions
        self._index_reason = errors[0] if errors else ""

    def _tags(self, type_name, visiting=None):
        if self._definitions is None:
            self._index()
        name = type_name.casefold()
        visiting = set() if visiting is None else visiting
        if name in visiting:
            raise ValueError(f"Cyclic actor type inheritance: {type_name}")
        tags = self._definitions.get(name)
        if tags is None:
            raise ValueError(self._index_reason or f"Actor type not found: {type_name}")
        visiting.add(name)
        base = tags.get("variant_of_existing_type")
        inherited = self._tags(base, visiting) if base else {}
        return dict(inherited, **tags)

    def _load(self, kind, path):
        key = kind, path.upper()
        if key not in self._parsed:
            try:
                parser = import_kernel_module("alamo_anim")
                parsed = getattr(parser, "parse_" + kind)(self.game_data.read(path))
                entry = parsed, ""
            except Exception as exc:
                entry = None, f"Cannot load {path}: {type(exc).__name__}"
            self._parsed[key] = entry
            while len(self._parsed) > self.cache_size:
                self._parsed.popitem(last=False)
        self._parsed.move_to_end(key)
        parsed, reason = self._parsed[key]
        if reason:
            raise ValueError(reason)
        return parsed

    def _actor(self, type_name, is_space):
        tags = self._tags(type_name)
        preferred, other = ("space_model_name", "land_model_name") if is_space else ("land_model_name", "space_model_name")
        model = tags.get(preferred) or tags.get(other)
        if not model:
            raise ValueError(f"No model tag for {type_name}")
        stem = PurePosixPath(model.replace("\\", "/")).stem.upper()
        model_file = f"DATA/ART/MODELS/{stem}.ALO"
        index = int(tags.get("cinematic_anim_index", "0"))
        self.file = f"DATA/ART/MODELS/{stem}_CINEMATIC_{index:02d}.ALA"
        speed = float(tags.get("cinematic_anim_speed", "1"))
        scale = float(tags.get("scale_factor", "1"))
        if not all(math.isfinite(v) for v in (speed, scale)):
            raise ValueError(f"Non-finite actor speed or scale: {type_name}")
        return model_file, self._load("animation", self.file), speed, scale

    def _position(self, model_file, animation, frame, scale, position, heading):
        if not math.isfinite(frame):
            raise ValueError("Non-finite animation frame")
        frame = min(frame, max(0., animation.frame_count - 2.))
        skeleton = self._load("skeleton", model_file)
        c, s = math.cos(math.radians(heading))*scale, math.sin(math.radians(heading))*scale
        x, y, z = position
        matrix = (c, -s, 0., x, s, c, 0., y, 0., 0., scale, z)
        parser = import_kernel_module("alamo_anim")
        for bone in ("MuzzleA_00", "MuzzleA_01"):
            world = parser.bone_world_matrix(skeleton, animation, frame, bone, object_matrix=matrix)
            if world is not None:
                self.bone = bone
                return world[3], world[7], world[11]
        self.reason = f"No MuzzleA_00 or MuzzleA_01 in {model_file}; using object position"
        return tuple(position)

    def _request(self, type_name, is_space, frame, position, heading, cinematic):
        self.reason = self.bone = self.file = ""
        try:
            model, animation, speed, scale = self._actor(type_name, is_space)
            if cinematic:
                frame = frame * speed * (animation.fps / 30.)
            return self._position(model, animation, frame, scale, position, heading)
        except Exception as exc:
            # Preview data is optional. Even kernel or virtual filesystem errors
            # must stay within this UI-free boundary.
            self.reason = (str(exc).splitlines() or [type(exc).__name__])[0][:240]
            return None

    def bone_position(self, type_name, is_space, anim_frame, position, heading):
        return self._request(type_name, is_space, anim_frame, position, heading, False)

    def attachment_position(self, type_name, is_space, elapsed_frames, position, heading):
        return self._request(type_name, is_space, elapsed_frames, position, heading, True)
