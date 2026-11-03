"""Gemeinsamer Datentyp aller Datensatz-Erzeuger (eigene Datei, damit sich ``datasets``, ``files`` und ``domains``
nicht gegenseitig importieren müssen)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class DatasetBundle:
    """Ergebnis eines Datensatzes: Trainings-/Validierungsdaten + Zusatzinfos."""

    train: Any
    val: Any = None
    info: dict[str, Any] = field(default_factory=dict)
    test: Any = None            # optionale, nie fürs Training benutzte Testmenge (Project.test)
