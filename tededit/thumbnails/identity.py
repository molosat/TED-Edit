"""Thumbnail identity uses winning content, never archive location metadata."""
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Literal

from ..alo import parse_alo
from ..d3d.objects import model_key, resolve_type, _model_textures, shield_meshes
from ..gamedata import texture_path, type_crc
from ..kernel import import_kernel_module


@dataclass(frozen=True)
class ThumbnailKey:
    type_name: str
    kind: Literal['land', 'space']
    digest: str


def policy(data):
    return dict(game=str(data.root), mods=[str(p) for p in getattr(data, 'mods', ()) or ()],
                patches=bool(getattr(data, 'patches', True)))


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
        definitions = synth.load_definitions(xml.read, lambda: xml.list('DATA/XML/*.XML'))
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


def fingerprint_choices(asset_policy, xml_policy, choices, renderer_version, cache_root, cancelled=None):
    """One task owns both resolvers and parses the XML catalogue once.

    ``cancelled`` is polled between types: a stopped manager drops the
    result anyway, and the resolvers hold the game's archives in memory.
    """
    cancelled = cancelled or (lambda: False)
    data = from_policy(asset_policy, cache_root=cache_root)
    if cancelled():
        return []
    xml = from_policy(xml_policy, cache_root=cache_root)
    if cancelled():
        return []
    synth = import_kernel_module('ted_object_synth')
    definitions = synth.load_definitions(xml.read, lambda: xml.list('DATA/XML/*.XML'))
    results = []
    for name, kind in choices:
        if cancelled():
            return []
        try:
            key = _fingerprint(data, xml, name, kind=kind, renderer_version=renderer_version,
                               definitions=definitions)
            results.append((name, kind, key, '' if key else 'No model for this type'))
        except Exception as exc:
            results.append((name, kind, None, str(exc)))
    return results
