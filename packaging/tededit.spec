# PyInstaller spec: run through packaging/build.py to stage the kernel first.
from pathlib import Path
from PyInstaller.utils.hooks import collect_submodules

# mcp.cli is the SDK's optional developer CLI; importing it without typer exits the analysis.
mcp_modules = collect_submodules("mcp", filter=lambda name: not name.startswith("mcp.cli"))

root = Path(SPECPATH).parent
# One .ico for both executables and the running window (tededit/__main__.py loads it too).
app_icon = str(root / "tededit" / "ui" / "app_icon.ico")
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
           (str(root / "tededit" / "ui" / "classic" / "icons"), "tededit/ui/classic/icons"),
           # structure_facing reads its catalogue beside the module, at run time.
           (str(root / "tededit" / "agent" / "authoring" / "structure_fronts.json"), "tededit/agent/authoring"),
           (app_icon, "tededit/ui")],
    hiddenimports=collect_submodules("OpenGL") + mcp_modules,
    excludes=["PySide6." + name for name in qt_excludes],
    noarchive=False,
)
pyz = PYZ(a.pure)
exe = EXE(pyz, a.scripts, [], exclude_binaries=True, name="TED-Edit",
          debug=False, strip=False, upx=False, console=False, icon=app_icon)
agent = Analysis(
    [str(root / "packaging" / "agent_entrypoint.py")],
    pathex=[str(root)],
    hiddenimports=mcp_modules,
    excludes=["PySide6." + name for name in qt_excludes],
    noarchive=False,
)
agent_pyz = PYZ(agent.pure)
agent_exe = EXE(agent_pyz, agent.scripts, [], exclude_binaries=True, name="tededit-mcp",
                debug=False, strip=False, upx=False, console=True, icon=app_icon)
coll = COLLECT(exe, agent_exe, a.binaries, a.datas, agent.binaries, agent.datas,
               strip=False, upx=False, name="TED-Edit")
