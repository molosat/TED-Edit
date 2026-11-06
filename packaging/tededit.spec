# PyInstaller spec: run through packaging/build.py to stage the kernel first.
from pathlib import Path
from PyInstaller.utils.hooks import collect_submodules

root = Path(SPECPATH).parent
qt_excludes = [
    "QtWebEngineCore", "QtWebEngineWidgets", "QtWebEngineQuick",
    "Qt3DCore", "Qt3DRender", "Qt3DInput", "Qt3DLogic", "Qt3DExtras", "Qt3DAnimation",
    "QtQuick3D", "QtMultimedia", "QtMultimediaWidgets", "QtCharts",
    "QtDataVisualization", "QtPdf", "QtPdfWidgets",
]
a = Analysis(
    [str(root / "packaging" / "entrypoint.py")],
    pathex=[str(root)],
    # renderer.py loads the DLL from tededit/native beside the package.
    binaries=[(str(root / "tededit" / "native" / "tedrender.dll"), "tededit/native")],
    datas=[(str(root / "packaging" / "staging" / "kernel"), "kernel"),
           (str(root / "tededit" / "ui" / "classic" / "icons"), "tededit/ui/classic/icons")],
    hiddenimports=collect_submodules("OpenGL"),
    excludes=["PySide6." + name for name in qt_excludes],
    noarchive=False,
)
pyz = PYZ(a.pure)
exe = EXE(pyz, a.scripts, [], exclude_binaries=True, name="TED-Edit",
          debug=False, strip=False, upx=False, console=False)
coll = COLLECT(exe, a.binaries, a.datas, strip=False, upx=False, name="TED-Edit")
