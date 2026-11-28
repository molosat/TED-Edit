"""Thumbnail identity uses winning content, never archive location metadata."""
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import time
from typing import TYPE_CHECKING, Callable, Literal, TypedDict

from ..alo import parse_alo
from ..d3d.objects import model_key, resolve_type, _model_textures, shield_meshes
from ..definitions import definitions as shared_definitions
from ..gamedata import texture_path, type_crc
from ..kernel import import_kernel_module

if TYPE_CHECKING:
    from ..gamedata import GameData


@dataclass(frozen=True)
class ThumbnailKey:
    type_name: str
    kind: Literal['land', 'space']
    digest: str


class AssetPolicy(TypedDict):
    game: str
    mods: list[str]
    patches: bool


class ThumbnailIndexStamp(TypedDict):
    renderer: str
    game: str
    mods: list[str]


def policy(data: 'GameData') -> AssetPolicy:
    return AssetPolicy(game=str(data.root), mods=[str(path) for path in getattr(data, 'mods', ()) or ()],
                       patches=bool(getattr(data, 'patches', True)))


def index_stamp(asset_policy: AssetPolicy, renderer_version: str) -> ThumbnailIndexStamp:
    """What every card key hashes that is known before the XML catalogue: the
    renderer build and the install (game folder, mods). The last session's
    index is used only under an equal stamp, so a rebuilt tedrender.dll or
    another install never shows its cards; any other change (an edited mod
    file) shows the old card only until the fingerprint pass replaces it."""
    return ThumbnailIndexStamp(renderer=renderer_version, game=asset_policy['game'], mods=asset_policy['mods'].copy())


def from_policy(value, *, cache_root=None):
    from ..gamedata import GameData
    return GameData(value['game'], mods=value['mods'], patches=value['patches'], cache_root=cache_root)


def canonical_element(element):
    """The tolerant XML tree's canonical text, preserving child order."""
    return (element.tag.upper(), sorted((k.upper(), v.strip()) for k, v in element.attrib.items()),
            (element.text or '').strip(), [canonical_element(c) for c in element.children])


def resolve_definition(xml, name, kind, definitions=None):
    synth = import_kernel_module('ted_object_synth')
    if definitions is None:
        definitions = shared_definitions(xml)
    chain = synth._type_chain(definitions, name)
    return resolve_type(synth, definitions, name, type_crc(name), kind), chain


def effect_path(data, name):
    # Same candidate order as EffectLibrary.resolve; no QObject on a pool thread.
    stem = Path(name.replace('\\', '/')).stem.upper()
    for folder in ('', 'TERRAIN/', 'ENGINE/'):
        path = f'DATA/ART/SHADERS/{folder}{stem}.FXO'
        if data.exists(path):
            return path
    return f'DATA/ART/SHADERS/{stem}.FXO'


def fingerprint_type(gamedata, xml_gamedata, type_name, *, kind: Literal['land', 'space'],
                     renderer_version: str, format_version: int = 1) -> ThumbnailKey | None:
    return _fingerprint(gamedata, xml_gamedata, type_name, kind=kind,
                        renderer_version=renderer_version, format_version=format_version)


def _fingerprint(gamedata, xml_gamedata, type_name, *, kind, renderer_version,
                 format_version=1, definitions=None):
    if kind not in ('land', 'space'):
        raise ValueError('Expected land or space thumbnail kind')
    otype, chain = resolve_definition(xml_gamedata, type_name, kind, definitions)
    if not otype.model:
        return None
    path = 'DATA/ART/MODELS/' + model_key(otype)
    dependencies = {path: gamedata.content_hash(path)}
    if dependencies[path] is not None:
        model = parse_alo(gamedata.read(path))
        for name in sorted(_model_textures(model, shield_meshes(otype.shield_mesh))):
            texture = texture_path(gamedata, name) or f'DATA/ART/TEXTURES/{name.upper()}'
            dependencies[texture] = gamedata.content_hash(texture)
        for mesh in model.meshes:
            for sub in mesh.submeshes:
                effect = effect_path(gamedata, sub.shader)
                dependencies[effect] = gamedata.content_hash(effect)
        # Material parameters are embedded in the ALO, already covered above.
    value = dict(identity=gamedata.identity(), asset_policy=policy(gamedata),
                 xml_policy=policy(xml_gamedata), kind=kind,
                 chain=[canonical_element(e) for e in chain], dependencies=dependencies,
                 renderer=renderer_version, format=format_version)
    digest = hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                       ensure_ascii=True).encode('utf-8')).hexdigest()
    return ThumbnailKey(type_name, kind, digest)


class FingerprintBatches:
    """One request's resolvers and parsed XML catalogue, shared by its batches.

    Built lazily by the first batch, on a pool thread. The manager runs one
    batch at a time, so no two threads use it at once. ``cancelled`` is
    polled between setup steps and types: a stopped manager drops the result
    anyway, and the resolvers hold the game's archives in memory.
    ``paused`` is polled between types: a paused batch returns the rows it
    has, so it stops holding the GIL while the user strokes or drags.
    """

    def __init__(self, asset_policy: dict, xml_policy: dict, renderer_version: str, cache_root: Path | None,
                 cancelled: Callable[[], bool] | None = None,
                 paused: Callable[[], bool] | None = None) -> None:
        self.asset_policy, self.xml_policy = asset_policy, xml_policy
        self.renderer_version, self.cache_root = renderer_version, cache_root
        self.cancelled = cancelled or (lambda: False)
        self.paused: Callable[[], bool] = paused or (lambda: False)
        self._resolvers = None

    def run(self, choices, budget_s=None):
        """Rows for a prefix of ``choices``: all of them, or as many as fit in
        ``budget_s`` seconds of fingerprinting (at least one), or those done
        before a pause (possibly none)."""
        # A batch queued before a pause may start during it: the resolvers'
        # setup alone is seconds of Python.
        if self.paused():
            return []
        if self._resolvers is None:
            data = from_policy(self.asset_policy, cache_root=self.cache_root)
            if self.cancelled():
                return []
            xml = from_policy(self.xml_policy, cache_root=self.cache_root)
            if self.cancelled():
                return []
            self._resolvers = data, xml, shared_definitions(xml)
        data, xml, definitions = self._resolvers
        deadline = None if budget_s is None else time.perf_counter() + budget_s
        results = []
        for name, kind in choices:
            if self.cancelled() or self.paused():
                return results
            try:
                key = _fingerprint(data, xml, name, kind=kind, renderer_version=self.renderer_version,
                                   definitions=definitions)
                results.append((name, kind, key, '' if key else 'No model for this type'))
            except Exception as exc:
                results.append((name, kind, None, str(exc)))
            if deadline is not None and time.perf_counter() >= deadline:
                break
        return results


def fingerprint_choices(asset_policy, xml_policy, choices, renderer_version, cache_root, cancelled=None):
    """Every choice in one call; the XML catalogue is parsed once."""
    batches = FingerprintBatches(asset_policy, xml_policy, renderer_version, cache_root, cancelled)
    results = batches.run(choices)
    return [] if batches.cancelled() else results
