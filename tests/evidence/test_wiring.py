"""Boundary guards for ``bibr.evidence``.

``bibr.evidence`` reads finished exports only and must stay decoupled from
``bibr.pipeline`` and ``bibr.document`` (no ML runtime or internal doclayer
coupling).
"""

from __future__ import annotations

import ast
import importlib
import pkgutil
import subprocess
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]
_FORBIDDEN = ("bibr.pipeline", "bibr.document")


def _imported_modules(path: Path, tree: ast.AST) -> list[tuple[int, str]]:
    package = list(path.relative_to(_REPO).with_suffix("").parts)[:-1]
    found: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found.extend((node.lineno, alias.name) for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                base = package[: len(package) - node.level + 1]
                module = ".".join(base + ([node.module] if node.module else []))
            else:
                module = node.module or ""
            found.append((node.lineno, module))
            found.extend((node.lineno, f"{module}.{alias.name}") for alias in node.names)
    return found


def test_evidence_never_imports_pipeline_or_document_layer():
    offenders: list[str] = []
    for path in sorted((_REPO / "bibr" / "evidence").rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for line, module in _imported_modules(path, tree):
            if any(module == bad or module.startswith(f"{bad}.") for bad in _FORBIDDEN):
                offenders.append(f"{path.relative_to(_REPO)}:{line} -> {module}")
    assert offenders == []


def test_importing_every_evidence_module_leaves_pipeline_and_document_unloaded():
    code = (
        "import importlib, pkgutil, sys\n"
        "import bibr.evidence as evidence\n"
        "names = [info.name for info in pkgutil.walk_packages(evidence.__path__, 'bibr.evidence.')]\n"
        "for name in names:\n"
        "    importlib.import_module(name)\n"
        "print(len(names))\n"
        "bad = sorted(n for n in sys.modules if n.startswith(('bibr.pipeline', 'bibr.document')))\n"
        "print(bad)\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=True,
        cwd=_REPO,
    )
    imported, loaded = proc.stdout.strip().splitlines()
    assert int(imported) >= 2
    assert loaded == "[]"


def test_evidence_package_exports_are_importable():
    import bibr.evidence as evidence

    for name in evidence.__all__:
        assert getattr(evidence, name) is not None
    # Verify submodules load cleanly via pkgutil.
    for info in pkgutil.walk_packages(evidence.__path__, "bibr.evidence."):
        importlib.import_module(info.name)
