"""Content-only identities against generated installs; all caches are injectable."""
import hashlib
import os
import struct
from pathlib import Path

import pytest

from tededit import gamedata as gd
from tededit.gamedata import GameData
from tededit.kernel import import_kernel_module
from tededit.thumbnails.identity import fingerprint_type
from tededit.thumbnails.cache import ThumbnailCache
from test_alo import sky_alo


def write(root, name, data):
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


class Install:
    def __init__(self, root):
        self.root = root
        self.cache = root.parent / 'hashes'
        self.mods = []
        self.xml = (b'<Root><Prop Name="A"><Land_Model_Name>a.alo</Land_Model_Name>'
                    b'<Space_Model_Name>a.alo</Space_Model_Name><Scale_Factor>1</Scale_Factor></Prop>'
                    b'<Prop Name="Child"><Variant_Of_Existing_Type>A</Variant_Of_Existing_Type></Prop>'
                    b'<Prop Name="B"><Land_Model_Name>b.alo</Land_Model_Name></Prop></Root>')
        write(root, 'Data/XML/GameObjectFiles.xml', b'<Files><File>types.xml</File></Files>')
        self.set_xml(self.xml)
        for name in ('a', 'b', 'c'):
            raw = sky_alo().replace(b'W_', b'B_') if name == 'b' else sky_alo()
            write(root, f'Data/Art/Models/{name}.alo', raw)
        for name in ('W_Sky', 'W_Clouds', 'W_Sun', 'B_Sky', 'B_Clouds', 'B_Sun'):
            write(root, f'Data/Art/Textures/{name}.dds', name.encode())

    def set_xml(self, xml, root=None):
        write(root or self.root, 'Data/XML/types.xml', xml)

    def sources(self):
        options = dict(mods=self.mods, cache_root=self.cache)
        return GameData(self.root, **options), GameData(self.root, patches=False, **options)

    def key(self, name='A', **options):
        return fingerprint_type(*self.sources(), name, kind=options.pop('kind', 'land'),
                                renderer_version=options.pop('renderer_version', 'fake-1'), **options)

    def pack(self, files, name='Patch.meg'):
        return write(self.root, 'Data/' + name, import_kernel_module('meg_format').build(files))


@pytest.fixture
def install(tmp_path, monkeypatch):
    monkeypatch.setenv('LOCALAPPDATA', str(tmp_path / 'user'))
    return Install(tmp_path / 'game')


def test_faction_colour_change_does_not_change_thumbnail(install, monkeypatch):
    from dataclasses import replace
    from types import SimpleNamespace
    import numpy as np
    from tededit.d3d import objects
    from tededit.thumbnails.identity import policy
    from tededit.thumbnails.worker import fake_png, load_job_assets
    from tededit.tools.render_capture import capture_object, THUMBNAIL_TEAM_COLOUR
    from test_d3d_objects import ObjectRenderer, assets_for

    assets = assets_for(names=('HOUSE', 'PAD'))
    # Spy on both disk faction loading and the per-object faction colour lookup.
    lookups = []
    monkeypatch.setattr(objects, 'load_factions', lambda *args: lookups.append('load') or ())
    monkeypatch.setattr(objects, 'colorization', lambda *args: lookups.append('colour'))

    def fake_image():
        data, xml = install.sources()
        job = dict(type='A', kind='land', asset_policy=policy(data), xml_policy=policy(xml),
                   cache_root=str(install.cache))
        return fake_png(load_job_assets(job), 'A', 192, 0, data)

    write(install.root, 'Data/XML/FactionFiles.xml', b'<Files><File>Factions.xml</File></Files>')
    factions = b'<Factions><Faction Name="Zero"><Color>255,0,0,255</Color></Faction></Factions>'
    write(install.root, 'Data/XML/Factions.xml', factions)
    before, image = install.key(), fake_image()
    write(install.root, 'Data/XML/Factions.xml', factions.replace(b'255,0,0,255', b'0,0,255,255'))
    assert install.key() == before and fake_image() == image
    assert not lookups

    class Capture(ObjectRenderer):
        def capture(self, width, height, draws, clear):
            colours = [value for value in self.values.values() if isinstance(value, np.ndarray)
                       and value.shape == (4,) and np.array_equal(value, THUMBNAIL_TEAM_COLOUR)]
            assert colours
            return np.full((height, width, 4), (127, 127, 127, 255), dtype=np.uint8)

    # Build colourized and capture-point types, then forbid all faction access.
    class ForbiddenFactions:
        def __iter__(self):
            pytest.fail('Capture consulted faction colours')
    assets = replace(assets, factions=ForbiddenFactions())
    monkeypatch.setattr(objects, 'colorization', lambda *args: pytest.fail('Capture used faction lookup'))
    effects = SimpleNamespace(resolve=lambda name: SimpleNamespace(data=name.encode()))
    for name in ('HOUSE', 'PAD'):
        [rgba] = capture_object(Capture(), effects, assets, name, [(192, 0)])
        assert rgba.shape == (192, 192, 4)


def test_replaced_model_changes_digest(install):
    a, b = install.key(), install.key('B')
    write(install.root, 'Data/Art/Models/a.alo', sky_alo(dome_lift=99))
    assert install.key() != a
    assert install.key('B') == b


def test_replaced_texture_changes_digest(install):
    before, unrelated = install.key(), install.key('B')
    write(install.root, 'Data/Art/Textures/W_Sky.dds', b'replacement')
    assert install.key() != before
    assert install.key('B') == unrelated


def test_parent_scale_factor_change_invalidates(install):
    before = [install.key(n) for n in ('A', 'Child', 'B')]
    install.set_xml(install.xml.replace(b'>1<', b'>2<'))
    after = [install.key(n) for n in ('A', 'Child', 'B')]
    assert after[0] != before[0] and after[1] != before[1]
    assert after[2] == before[2]


@pytest.mark.parametrize('replacement', [b'<Land_Model_Name>c.alo</Land_Model_Name>', b'<Scale_Factor>4</Scale_Factor>'])
def test_retail_patch_xml_ignored_under_live_policy(install, replacement):
    before = install.key()
    install.pack([('DATA/XML/TYPES.XML', b'<Root><Prop Name="A">' + replacement + b'</Prop></Root>')])
    assert install.key() == before


def test_warm_memo_same_size_meg_replacement_invalidates(install):
    (install.root / 'Data/Art/Models/a.alo').unlink()
    raw, new = sky_alo(), sky_alo(dome_lift=99)
    assert len(raw) == len(new)
    path = install.pack([('DATA/ART/MODELS/A.ALO', raw)])
    data, xml = install.sources()
    old_hash = data.content_hash('DATA/ART/MODELS/A.ALO')
    old = fingerprint_type(data, xml, 'A', kind='land', renderer_version='fake-1')
    stat = path.stat()
    install.pack([('DATA/ART/MODELS/A.ALO', new)])
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1000000000))
    assert path.stat().st_size == stat.st_size
    assert data.content_hash('DATA/ART/MODELS/A.ALO') == hashlib.sha256(new).hexdigest() != old_hash
    assert fingerprint_type(data, xml, 'A', kind='land', renderer_version='fake-1') != old


def test_shared_patch_meg_ignored_xml_keeps_asset_digest(install):
    (install.root / 'Data/Art/Models/a.alo').unlink()
    files = [('DATA/XML/TYPES.XML', b'<Root/>'), ('DATA/ART/MODELS/A.ALO', sky_alo())]
    install.pack(files)
    before = install.key()
    files[0] = ('DATA/XML/TYPES.XML', b'<Root><Ignored>longer XML</Ignored></Root>')
    install.pack(files)
    assert install.key() == before


def test_unrelated_types_sharing_xml_file_stay_stable(install):
    test_parent_scale_factor_change_invalidates(install)


@pytest.mark.parametrize('field', ['model', 'scale'])
def test_mod_xml_override_changes_model_or_scale_invalidates(install, field):
    mod = install.root.parent / 'mod'
    install.set_xml(install.xml, mod)
    install.mods = [mod]
    a, b = install.key(), install.key('B')
    changed = install.xml.replace(b'a.alo', b'c.alo') if field == 'model' else install.xml.replace(b'>1<', b'>3<')
    install.set_xml(changed, mod)
    assert install.key() != a
    assert install.key('B') == b


@pytest.mark.parametrize('asset', ['model', 'texture'])
def test_retail_patch_asset_changes_invalidate(install, asset):
    name, raw = ('DATA/ART/MODELS/A.ALO', sky_alo()) if asset == 'model' else ('DATA/ART/TEXTURES/W_SKY.DDS', b'old')
    (install.root / ('Data/Art/Models/a.alo' if asset == 'model' else 'Data/Art/Textures/W_Sky.dds')).unlink()
    install.pack([(name, raw)])
    a, unrelated = install.key(), install.key('B')
    install.pack([(name, sky_alo(dome_lift=99) if asset == 'model' else b'new')])
    assert install.key() != a
    assert install.key('B') == unrelated


def test_mod_shader_override_invalidates(install):
    mod = install.root.parent / 'mod'
    (mod / 'Data').mkdir(parents=True)
    install.mods = [mod]
    a = install.key()
    write(mod, 'Data/Art/Shaders/Skydome.fxo', b'compiled shader')
    assert install.key() != a
    a = install.key()
    # ALO materials are embedded; an overriding ALO changes material values.
    material = sky_alo().replace(struct.pack('<4f', .5, .5, .5, 0), struct.pack('<4f', .75, .5, .5, 0))
    assert material != sky_alo()
    write(mod, 'Data/Art/Models/a.alo', material)
    assert install.key() != a


def test_kind_changes_digest(install):
    assert install.key(kind='land').digest != install.key(kind='space').digest


def test_mod_order_changes_winner_without_rename(install):
    mods = [install.root.parent / n for n in ('one', 'two')]
    for i, mod in enumerate(mods):
        write(mod, 'Data/Art/Models/a.alo', sky_alo(dome_lift=i))
    install.mods = mods
    first = install.key()
    install.mods = mods[::-1]
    assert install.key() != first


def test_loose_beats_meg_fingerprint(install):
    (install.root / 'Data/Art/Models/a.alo').unlink()
    install.pack([('DATA/ART/MODELS/A.ALO', sky_alo())])
    a = install.key()
    write(install.root, 'Data/Art/Models/a.alo', sky_alo(dome_lift=10))
    assert install.key() != a


def test_game_roots_isolated(install):
    other = Install(install.root.parent / 'other')
    assert install.key() != other.key()


def test_version_invalidation(install):
    a = install.key()
    assert install.key(renderer_version='fake-2') != a
    assert install.key(format_version=2) != a


def test_cache_atomic_and_failures(install, tmp_path):
    cache = ThumbnailCache(tmp_path / 'thumbs')
    key = install.key()
    cache.root.mkdir(parents=True, exist_ok=True)
    (cache.root / (key.digest + '.tmp')).write_bytes(b'incomplete')
    assert cache.get(key) is None
    cache.put(key, b'png', [b'still'] * 4)
    assert cache.get(key).read_bytes() == b'png'
    assert all((cache.root / f'{key.digest}-{yaw}.png').read_bytes() == b'still' for yaw in (0, 90, 180, 270))
    cache.fail(key, 'broken')
    assert cache.failures() == {('A', 'land'): 'broken'}
    assert ThumbnailCache(cache.root).failures() == cache.failures()
    cache.clear()
    assert not cache.failures() and cache.get(key) is None


def test_missing_source_and_no_model(install):
    data, xml = install.sources()
    assert data.source_fingerprint('DATA/MISSING') is None
    assert data.content_hash('DATA/MISSING') is None
    install.set_xml(b'<Root><Prop Name="Empty"/></Root>')
    assert install.key('Empty') is None


def test_content_hash_uses_injectable_disk_memo(install, monkeypatch):
    data, _ = install.sources()
    path = 'DATA/ART/MODELS/A.ALO'
    digest = data.content_hash(path)
    assert digest == hashlib.sha256(data.read(path)).hexdigest()
    def unexpected(*args):
        pytest.fail('A fresh memo must avoid reading asset bytes')
    monkeypatch.setattr(data, 'read', unexpected)
    assert data.source_fingerprint(path) is not None
    assert data.content_hash(path) == digest
    gd.flush_hash_memos()
    assert (install.cache / 'content-hashes.json').is_file()
    # Only the freshness-key hash and content hashes are persisted.
    assert str(install.root) not in (install.cache / 'content-hashes.json').read_text(encoding='utf-8')
