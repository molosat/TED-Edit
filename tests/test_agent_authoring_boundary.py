"""Editor code outside tededit/agent/ never imports tededit.agent.authoring directly; imports are parsed, not run."""

import ast
from collections.abc import Iterator
from importlib.util import resolve_name
from pathlib import Path
from tokenize import open as open_python_source


REPOSITORY_ROOT: Path = Path(__file__).resolve().parent.parent
EDITOR_ROOT: Path = REPOSITORY_ROOT / "tededit"
AGENT_ROOT: Path = EDITOR_ROOT / "agent"
AUTHORING_PACKAGE = "tededit.agent.authoring"
MODULE_LOADERS = {"import_module", "__import__"}
MODULE_NAME_POSITION = 0
IMPORT_MODULE_PACKAGE_POSITION = 1


def read_literal_argument(call: ast.Call, name: str, position: int) -> str | None:
    argument: ast.expr | None = (
        call.args[position] if position < len(call.args)
        else next((keyword.value for keyword in call.keywords if keyword.arg == name), None)
    )
    if isinstance(argument, ast.Constant) and isinstance(argument.value, str):
        return argument.value
    return None


def read_literal_import(call: ast.Call) -> str | None:
    loader: ast.expr = call.func
    if isinstance(loader, ast.Attribute):
        loader_name: str = loader.attr
    elif isinstance(loader, ast.Name):
        loader_name = loader.id
    else:
        return None
    if loader_name not in MODULE_LOADERS:
        return None
    module: str | None = read_literal_argument(call, "name", MODULE_NAME_POSITION)
    if not module or not module.startswith("."):
        return module
    if loader_name != "import_module":
        return module
    package: str | None = read_literal_argument(call, "package", IMPORT_MODULE_PACKAGE_POSITION)
    return resolve_name(module, package) if package else module


def iter_imported_modules(node: ast.AST, package: str) -> Iterator[str]:
    if isinstance(node, ast.Import):
        yield from (alias.name for alias in node.names)
    elif isinstance(node, ast.ImportFrom):
        target: str = "." * node.level + (node.module or "")
        module: str = resolve_name(target, package)
        yield module
        yield from (f"{module}.{alias.name}" for alias in node.names)
    elif isinstance(node, ast.Call):
        literal: str | None = read_literal_import(node)
        if literal:
            yield literal


def find_authoring_imports(path: Path) -> Iterator[str]:
    package: str = ".".join(path.parent.relative_to(REPOSITORY_ROOT).parts)
    with open_python_source(path) as source:
        tree: ast.Module = ast.parse(source.read(), filename=str(path))
    for node in ast.walk(tree):
        modules: Iterator[str] = iter_imported_modules(node, package)
        if any(module == AUTHORING_PACKAGE or module.startswith(AUTHORING_PACKAGE + ".") for module in modules):
            yield f"{path.relative_to(REPOSITORY_ROOT)}:{node.lineno}: {ast.unparse(node)}"


def test_editor_has_no_authoring_imports() -> None:
    violations: list[str] = [
        violation
        for path in sorted(EDITOR_ROOT.rglob("*.py"))
        if not path.is_relative_to(AGENT_ROOT)
        for violation in find_authoring_imports(path)
    ]
    assert not violations, "\n".join(violations)
