"""Retail patch precedence and the editor catalogue use synthetic installs."""

import pytest

from tededit import gamedata as gd
from tededit.kernel import KernelNotFound, import_kernel_module


@pytest.fixture
def meg():
    try:
        return import_kernel_module("meg_format")
    except KernelNotFound as exc:
        pytest.skip(str(exc))


@pytest.fixture
def root(tmp_path):
    root = tmp_path / "corruption"
    (root / "Data").mkdir(parents=True)
    return root


def pack(root, meg, name, files):
    path = root / "Data" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(meg.build(files))
    return path


def manifest(root, *names):
    xml = "<MegaFiles>" + "".join(f"<File>{name}</File>" for name in names) + "</MegaFiles>"
    (root / "Data/MegaFiles.xml").write_text(xml)


@pytest.mark.parametrize("with_manifest", [True, False])
def test_patch_order_and_removal(root, meg, with_manifest):
    path = r"DATA\XML\Shared.xml"
    # Mixed case also tests discovery of unlisted patch files.
    archives = [pack(root, meg, name, [(path, value)]) for name, value in (
        ("config.meg", b"config"), ("pAtCh.MEG", b"patch"),
        ("PATCH2.meg", b"patch2"), ("64pATCH.Meg", b"64patch"))]
    if with_manifest:
        manifest(root, "config.meg")
    for expected in (b"64patch", b"patch2", b"patch", b"config"):
        assert gd.GameData(root).read(path) == expected
        archives.pop().unlink()


def test_patch2_beats_later_manifest_archive(root, meg):
    path = r"DATA\ART\MAPS\Shared.ted"
    for name, value in (("config.meg", b"config"), ("Maps.meg", b"maps"),
                        ("Patch2.meg", b"patch2")):
        pack(root, meg, name, [(path, value)])
    manifest(root, "config.meg", "Maps.meg")
    assert gd.GameData(root).read(path) == b"patch2"


def test_fallback_places_patches_after_alphabetical_base_megs(root, meg):
    path = r"DATA\XML\Shared.xml"
    for name in ("ZBase.meg", "Patch2.meg", "64Patch.meg", "ABase.meg", "Patch.meg"):
        pack(root, meg, name, [(path, name.encode())])
    game = gd.GameData(root)
    assert [p.name for p in game._layers[-1][1]] == [
        "ABase.meg", "ZBase.meg", "Patch.meg", "Patch2.meg", "64Patch.meg"]
    assert game.read(path) == b"64Patch.meg"
    assert gd.GameData(root, patches=False).read(path) == b"ZBase.meg"


def test_manifest_patches_mount_once_in_fixed_order(root, meg):
    path = r"DATA\XML\Shared.xml"
    for name in ("config.meg", "Patch.meg", "Patch2.meg", "64Patch.meg"):
        pack(root, meg, name, [(path, name.encode())])
    manifest(root, "64Patch.meg", "Patch2.meg", "Patch.meg", "config.meg",
             r"DATA\PATCH2.MEG")
    game = gd.GameData(root)
    assert [p.name for p in game._layers[-1][1]] == [
        "config.meg", "Patch.meg", "Patch2.meg", "64Patch.meg"]
    assert game.read(path) == b"64Patch.meg"
    editor = gd.GameData(root, patches=False)
    assert [p.name for p in editor._layers[-1][1]] == ["config.meg"]
    assert editor.read(path) == b"config.meg"


def test_loose_file_beats_all_patches(root, meg):
    for name in ("config.meg", "Patch.meg", "Patch2.meg", "64Patch.meg"):
        pack(root, meg, name, [(r"DATA\XML\Shared.xml", b"packed")])
    manifest(root, "config.meg")
    loose = root / "Data/XML/Shared.xml"
    loose.parent.mkdir()
    loose.write_bytes(b"loose")
    assert gd.GameData(root).read("DATA/XML/SHARED.XML") == b"loose"


@pytest.mark.parametrize("with_manifest", [True, False])
def test_editor_view_excludes_patch_contents(root, meg, with_manifest):
    shared = r"DATA\XML\Shared.xml"
    pack(root, meg, "config.meg", [(shared, b"config")])
    for name in ("Patch.meg", "Patch2.meg", "64Patch.meg"):
        pack(root, meg, name, [(shared, b"patch"),
                              (r"DATA\XML\PatchOnly.xml", b"only patch")])
    if with_manifest:
        manifest(root, "Patch2.meg", "config.meg", "64Patch.meg", "Patch.meg")
    editor = gd.GameData(root, patches=False)
    assert editor.read(shared) == b"config"
    assert editor.list("DATA/XML/*.XML") == ["DATA/XML/SHARED.XML"]
    assert not editor.exists("DATA/XML/PATCHONLY.XML")
    with pytest.raises(FileNotFoundError):
        editor.read("DATA/XML/PATCHONLY.XML")
    assert gd.GameData(root).exists("DATA/XML/PATCHONLY.XML")


def test_base_and_corruption_patch_layers(root, meg):
    base = root.parent / "GameData"
    shared, base_only = r"DATA\XML\Shared.xml", r"DATA\XML\BaseOnly.xml"
    pack(base, meg, "config.meg", [(shared, b"base config"), (base_only, b"base config")])
    pack(base, meg, "64Patch.meg", [(shared, b"base patch"), (base_only, b"base patch")])
    pack(root, meg, "config.meg", [(shared, b"foc config")])
    patch = pack(root, meg, "Patch.meg", [(shared, b"foc patch")])
    manifest(base, "config.meg")
    manifest(root, "config.meg")
    game = gd.GameData(root)
    assert game.read(shared) == b"foc patch"
    assert game.read(base_only) == b"base patch"
    assert gd.GameData(base).read(shared) == b"base patch"
    editor = gd.GameData(root, patches=False)
    assert editor.read(shared) == b"foc config"
    assert editor.read(base_only) == b"base config"
    patch.unlink()
    assert gd.GameData(root).read(shared) == b"foc config"


def test_cache_identity_explicitly_includes_readonly_patches_flag(root):
    # Even identical source sets must have distinct identities.
    game, editor = gd.GameData(root), gd.GameData(root, patches=False)
    assert game.patches is True
    assert editor.patches is False
    assert game._cache_key() != editor._cache_key()
    with pytest.raises(AttributeError):
        game.patches = False


def test_type_name_caches_keep_game_and_editor_views_separate(root, meg, monkeypatch, tmp_path):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "user"))
    path = r"DATA\XML\Units.xml"
    pack(root, meg, "config.meg", [(path, b'<Root><Type Name="EDITOR_TYPE"/></Root>')])
    pack(root, meg, "Patch2.meg", [(path, b'<Root><Type Name="GAME_TYPE"/></Root>')])
    manifest(root, "config.meg")
    for patches, name in ((True, "GAME_TYPE"), (False, "EDITOR_TYPE"),
                          (True, "GAME_TYPE"), (False, "EDITOR_TYPE")):
        assert gd.type_names(gd.GameData(root, patches=patches)) == {gd.type_crc(name): name}
    assert len(list(gd._cache_dir().glob("types-*.json"))) == 2


def test_xml_catalogue_uses_editor_view(root, meg):
    pytest.importorskip("PySide6")
    from tededit.ui.background import build_xml_catalogue

    def files(name, faction):
        return [
            (r"DATA\XML\GAMEOBJECTFILES.XML", b"<Root><File>Units.xml</File></Root>"),
            (r"DATA\XML\FACTIONFILES.XML", b"<Root><File>Factions.xml</File></Root>"),
            (r"DATA\XML\Factions.xml", f'<Root><Faction Name="{faction}"/></Root>'.encode()),
            (r"DATA\XML\Units.xml", f'<Root><Type Name="{name}"><Land_Model_Name>prop.alo</Land_Model_Name></Type></Root>'.encode()),
        ]

    pack(root, meg, "config.meg", files("EDITOR_TYPE", "EditorFaction"))
    pack(root, meg, "Patch2.meg", files("PATCH_TYPE", "PatchFaction") + [
        (r"DATA\XML\PatchOnly.xml", b'<Root><Type Name="PATCH_ONLY"/></Root>')])
    manifest(root, "config.meg")
    assert b"PATCH_TYPE" in gd.GameData(root).read("DATA/XML/UNITS.XML")
    catalogue = build_xml_catalogue(root)
    assert catalogue.names == ("EDITOR_TYPE",)
    assert catalogue.factions == ["EditorFaction"]
    assert "EDITOR_TYPE" in catalogue.definitions
    assert "PATCH_TYPE" not in catalogue.definitions
    assert "PATCH_ONLY" not in catalogue.definitions
    assert catalogue.offered == {"land": ("EDITOR_TYPE",), "space": ()}
