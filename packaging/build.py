"""Stage the kernel and build the GUI and console MCP executables in one Windows onedir."""

from pathlib import Path
import os
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tededit.kernel import locate_kernel

# Audited package-local runtime assets. Keep this list explicit so tests,
# evidence corpora, maps and repository tooling cannot enter a release.
# The current kernel package contains Python sources only. ted_stages' optional
# CLI evidence pins live outside the package and are not used by TED-Edit.
RUNTIME_DATA = ()


def stage_kernel(tools: Path, destination: Path) -> None:
    source = tools / "eaw_formats"
    destination = destination.resolve()
    staging = (ROOT / "packaging" / "staging").resolve()
    if not destination.is_relative_to(staging):
        raise ValueError("Kernel staging destination must stay inside packaging/staging")
    if destination.exists():
        shutil.rmtree(destination)
    package = destination / "eaw_formats"
    package.mkdir(parents=True)
    for path in sorted(source.rglob("*.py")):
        relative = path.relative_to(source)
        if any(part in {"tests", "__pycache__"} or part.startswith(".")
               for part in relative.parts) or path.name.startswith("test_"):
            continue
        target = package / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
    for relative in RUNTIME_DATA:
        target = package / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source / relative, target)
    commit = "unknown"
    # Restricted automation can forbid all git subprocesses.
    if os.environ.get("TEDEDIT_SKIP_KERNEL_GIT") != "1":
        try:
            result = subprocess.run(["git", "-C", str(tools), "rev-parse", "HEAD"],
                                    capture_output=True, text=True, timeout=10, check=True)
            commit = result.stdout.strip() or "unknown"
        except (OSError, subprocess.SubprocessError):
            pass
    (destination / "KERNEL_VERSION").write_text(commit + "\n", encoding="utf-8")


def require_renderer(root: Path) -> Path:
    """The release ships the native Direct3D 9 renderer; OpenGL is only the fallback."""
    dll = root / "tededit" / "native" / "tedrender.dll"
    if not dll.is_file():
        raise FileNotFoundError(f"Missing {dll}. Build native/tedrender/build.cmd first.")
    return dll


def main() -> int:
    require_renderer(ROOT)
    stage_kernel(locate_kernel(), ROOT / "packaging" / "staging" / "kernel")
    subprocess.run([sys.executable, "-m", "PyInstaller", "--noconfirm",
                    "--distpath", str(ROOT / "dist"), "--workpath", str(ROOT / "build"),
                    str(ROOT / "packaging" / "tededit.spec")], cwd=ROOT, check=True)
    distribution: Path = ROOT / "dist" / "TED-Edit"
    for executable_name in ("TED-Edit.exe", "tededit-mcp.exe"):
        if not (distribution / executable_name).is_file():
            raise FileNotFoundError(f"The build did not produce {executable_name}")
    print(distribution, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
