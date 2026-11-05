"""
ki_baukasten.core.runtime
=========================

Kleine Laufzeit-Abfragen, die Modelle brauchen, um sich beim **Export** (``torch.export``,
TorchScript-Tracing) und unter ``torch.compile`` richtig zu verhalten – z. B. datenabhängige
Verzweigungen vermeiden oder eine export-taugliche Rechenweise wählen.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

import torch

#: > 0, solange ``analysis.export.torch_export`` läuft. Der nicht-strikte Export älterer PyTorch-Versionen (vor
#: ``torch.compiler.is_exporting``) gibt sich sonst nicht zu erkennen. Ein schlichtes Modul-Attribut, damit auch
#: Dynamo (strikter Export) es lesen kann.
_EXPORT_DEPTH = 0


@contextmanager
def export_scope() -> Iterator[None]:
    """Markiert einen laufenden Export (siehe ``is_exporting``)."""
    global _EXPORT_DEPTH
    _EXPORT_DEPTH += 1
    try:
        yield
    finally:
        _EXPORT_DEPTH -= 1


def export_marked() -> bool:
    """``True`` innerhalb von ``export_scope()``."""
    return _EXPORT_DEPTH > 0


def is_exporting() -> bool:
    """``True`` während ``torch.export`` oder ``torch.jit.trace`` (Formen/Werte sind dann symbolisch)."""
    exporting = getattr(torch.compiler, "is_exporting", None)
    return bool(_EXPORT_DEPTH > 0 or torch.jit.is_tracing() or (exporting is not None and exporting()))


def is_compiling() -> bool:
    """``True`` während ``torch.compile``/``torch.export`` den Code verfolgt."""
    return bool(torch.compiler.is_compiling() or torch.jit.is_tracing())


# ---------------------------------------------------------------------------------------------- Numerik-Schalter
def numerics_state() -> dict:
    """Prozessweite torch-Schalter, die das Training setzt (zum späteren Wiederherstellen)."""
    return {
        "deterministic": torch.are_deterministic_algorithms_enabled(),
        "deterministic_warn_only": torch.is_deterministic_algorithms_warn_only_enabled(),
        "matmul_precision": torch.get_float32_matmul_precision(),
        "cudnn_benchmark": torch.backends.cudnn.benchmark,
        "cudnn_deterministic": torch.backends.cudnn.deterministic,
    }


def restore_numerics(state: dict) -> None:
    """Zustand aus ``numerics_state()`` wiederherstellen (Determinismus, Matmul-Präzision, cuDNN).

    Ohne das blieben z. B. ``training.deterministic`` oder ``memory.matmul_precision`` nach ``train()`` im ganzen
    Prozess aktiv und veränderten fremden Code (andere Projekte, eigene Skripte)."""
    torch.use_deterministic_algorithms(state["deterministic"], warn_only=state["deterministic_warn_only"])
    torch.set_float32_matmul_precision(state["matmul_precision"])
    torch.backends.cudnn.benchmark = state["cudnn_benchmark"]
    torch.backends.cudnn.deterministic = state["cudnn_deterministic"]
