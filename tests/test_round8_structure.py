"""Runde 8 – Übersichtlichkeit als prüfbare Regel: Aufteilung der Project-Fassade, Dokumentation, keine Fallen."""

import ast
import inspect
from pathlib import Path

from ki_baukasten import Project

ROOT = Path(__file__).resolve().parent.parent / "ki_baukasten"
PARTS = ROOT / "project_parts"


def _runtime_names(tree: ast.AST, name: str) -> list[int]:
    """Zeilen, in denen ``name`` zur Laufzeit benutzt wird (nicht in Typangaben, nicht im Import)."""
    in_annotation: set[int] = set()
    for node in ast.walk(tree):
        if getattr(node, "returns", None) is not None:
            in_annotation |= {id(n) for n in ast.walk(node.returns)}
        if isinstance(node, ast.arg) and node.annotation is not None:
            in_annotation |= {id(n) for n in ast.walk(node.annotation)}
        if isinstance(node, ast.AnnAssign):
            in_annotation |= {id(n) for n in ast.walk(node.annotation)}
    return [n.lineno for n in ast.walk(tree)
            if isinstance(n, ast.Name) and n.id == name and id(n) not in in_annotation and isinstance(n.ctx, ast.Load)]


def test_project_parts_never_reference_project_at_runtime():
    """In den Teilmodulen ist ``Project`` nur für Typangaben importiert – zur Laufzeit wäre der Name undefiniert
    (``type(self)`` benutzen). Statische Prüfungen sehen das wegen des TYPE_CHECKING-Imports nicht."""
    bad = {f.name: _runtime_names(ast.parse(f.read_text(encoding="utf-8")), "Project")
           for f in PARTS.glob("*.py")}
    assert not {k: v for k, v in bad.items() if v}, bad


def test_every_module_and_public_project_method_is_documented():
    missing = [str(f.relative_to(ROOT)) for f in ROOT.rglob("*.py")
               if len(ast.get_docstring(ast.parse(f.read_text(encoding="utf-8"))) or "") < 60]
    assert not missing, f"Module ohne ausreichende Erklärung: {missing}"
    undocumented = [n for n, m in inspect.getmembers(Project)
                    if not n.startswith("_") and callable(m) and not (m.__doc__ or "").strip()]
    assert not undocumented, f"Öffentliche Methoden ohne Erklärung: {undocumented}"


def test_project_is_assembled_from_thematic_parts():
    mixins = [c for c in Project.__mro__ if c.__module__.startswith("ki_baukasten.project_parts.")]
    assert len(mixins) == 10
    assert len(Path(ROOT / "project.py").read_text(encoding="utf-8").splitlines()) < 600     # nur noch die Fassade
    owners = {}
    for cls in mixins:                                       # keine Methode doppelt in zwei Teilen (sonst gewinnt still)
        for name, value in vars(cls).items():
            if callable(value) and not name.startswith("__"):
                assert name not in owners, f"'{name}' steht in {owners.get(name)} und {cls.__name__}"
                owners[name] = cls.__name__
