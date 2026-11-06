"""
ki_baukasten.core.errors
========================

Alle Fehlerklassen des Baukastens an einem Ort.

Warum eigene Fehlerklassen?
---------------------------
Ein Baukasten mit tausenden Einstellmöglichkeiten lebt davon, dass Fehler
*sofort* und *verständlich* gemeldet werden. Ein Tippfehler wie
``num_haeds`` darf nicht stillschweigend ignoriert werden, sonst trainiert
man stundenlang ein Modell mit falschen Einstellungen.

Darum:

* Jede Fehlermeldung nennt den **vollständigen Pfad** der Einstellung
  (z. B. ``model.block.attention.num_heads``).
* Bei unbekannten Namen werden **Vorschläge** gemacht ("Meinten Sie ...?").
* Alle Fehler erben von ``KIBaukastenError`` – so kann man mit einem
  einzigen ``except`` alle Baukasten-Fehler abfangen.
"""

from __future__ import annotations

import difflib
from typing import Iterable


#: Fehlercodes der Grundprüfungen (jede Einstellung prüft sich beim Setzen selbst). Die Codes der vorab beschriebenen
#: Unverträglichkeiten (KB-2xx, KB-3xx) stehen in ``core.rules`` – ``python -m ki_baukasten regeln`` listet alle.
ERROR_CODES: dict[str, str] = {
    "KB-001": "Unbekannte Einstellung (Tippfehler?)",
    "KB-002": "Falscher Typ",
    "KB-003": "Wert außerhalb des erlaubten Bereichs",
    "KB-004": "Wert nicht in der Auswahl",
    "KB-005": "Wert von der Prüffunktion der Einstellung abgelehnt",
    "KB-006": "Leerer Wert (None) nicht erlaubt",
    "KB-007": "Liste mit falscher Länge",
    "KB-008": "Daten fehlen oder passen nicht (z. B. Daten aus dem Speicher nicht erneut übergeben)",
    "KB-010": "Einstellungen widersprechen sich (Querprüfung eines Bausteins)",
}


class KIBaukastenError(Exception):
    """Basisklasse aller Fehler des KI-Baukastens.

    ``code`` (z. B. ``"KB-203"``) ordnet den Fehler einer dokumentierten Fehlerart zu, ``path`` nennt die betroffene
    Einstellung – beides auch maschinenlesbar, z. B. für Oberflächen oder automatische Suchen."""

    code: str | None = None
    path: str | None = None


class ConfigError(KIBaukastenError, ValueError):
    """Eine Einstellung hat einen ungültigen Wert oder Typ.

    Erbt zusätzlich von ``ValueError``, damit auch generischer Code, der
    ``ValueError`` erwartet, korrekt reagiert. Meldung: ``KB-003 [pfad] Text`` (Code nur, wenn bekannt).
    """

    def __init__(self, message: str, path: str | None = None, code: str | None = None):
        self.path = path
        self.code = code
        self.detail = message
        if path:
            message = f"[{path}] {message}"
        if code:
            message = f"{code} {message}"
        super().__init__(message)


class UnknownParameterError(ConfigError, AttributeError):
    """Es wurde eine Einstellung angesprochen, die es nicht gibt.

    Erbt von ``AttributeError``, weil der Zugriff ``cfg.tippfehler``
    sich wie ein normaler Attributfehler anfühlen soll.
    """

    def __init__(self, name: str, available: Iterable[str], path: str | None = None, owner: str = ""):
        available = list(available)
        hint = suggest(name, available)
        where = f" in '{owner}'" if owner else ""
        message = f"Unbekannte Einstellung '{name}'{where}."
        if hint:
            message += f" Meinten Sie: {hint}?"
        elif available:
            shown = ", ".join(available[:12])
            more = " ..." if len(available) > 12 else ""
            message += f" Verfügbar: {shown}{more}"
        super().__init__(message, path, "KB-001")


class RegistryError(KIBaukastenError, KeyError):
    """Eine Komponente (z. B. eine Aktivierungsfunktion) ist nicht registriert."""

    def __str__(self) -> str:  # KeyError setzt sonst Anführungszeichen um die Meldung
        return str(self.args[0]) if self.args else ""


class BuildError(KIBaukastenError, RuntimeError):
    """Beim Zusammenbauen eines Modells / Systems ist etwas schiefgegangen."""


class TrainingError(KIBaukastenError, RuntimeError):
    """Fehler während des Trainings (z. B. NaN-Verluste, fehlende Daten)."""


class CompositionError(TrainingError, ValueError):
    """Modell, Daten und Paradigma passen nicht zusammen – erkannt beim ersten Trainingsschritt.

    Die Meldung beschreibt Modell, Paradigma, Formen/Datentypen der Daten und gibt Hinweise; die ursprüngliche
    PyTorch-Ausnahme hängt als Ursache (``__cause__``) daran. Erbt zusätzlich von ``ValueError``, damit bestehende
    ``except ValueError``-Stellen weiter greifen.

    ``code`` (z. B. ``"KB-251"``) und ``paths`` (beteiligte Einstellungen) ordnen den Fehler maschinenlesbar zu –
    z. B. für einen Meta-Lerner, der aus Fehlschlägen lernt."""

    def __init__(self, message: str = "", code: str | None = None, paths: list[str] | tuple[str, ...] | None = None):
        super().__init__(message)
        self.code = code
        self.paths = list(paths or [])
        self.path = self.paths[0] if self.paths else None


class IncompatibleSettingsError(ConfigError, CompositionError):
    """Eine **vorab beschriebene** Unverträglichkeit (``core.rules``) – gemeldet, *bevor* Modell oder Trainer gebaut
    werden, mit Code und betroffener Einstellung je Befund.

    ``issues`` enthält alle Befunde (``RuleIssue``: ``code``, ``path``, ``message``, ``fix``, ``auto_fix``); ``code`` und
    ``path`` sind die des ersten. Erbt von ``ConfigError`` *und* ``CompositionError``: Code, der bisher die späte
    Erstschritt-Diagnose abfing, greift unverändert."""

    def __init__(self, issues: list, headline: str = "Unverträgliche Einstellungen"):
        self.issues = list(issues)
        first = self.issues[0]
        lines = [f"{headline} – erkannt vor dem Bauen:"]
        for issue in self.issues:
            lines.append(f"  - {issue.code} [{issue.path}] {issue.message}" + (f" → {issue.fix}" if issue.fix else ""))
        lines.append("  (python -m ki_baukasten regeln erklärt jeden Code; projekt.check() listet die Befunde.)")
        ConfigError.__init__(self, "\n".join(lines))
        self.code, self.path = first.code, first.path
        self.paths = list(dict.fromkeys(i.path for i in self.issues))


class MissingDependencyError(KIBaukastenError, ImportError):
    """Eine gewählte Einstellung braucht ein Zusatzpaket, das nicht installiert ist (Meldung nennt Paket und Ersatz)."""


def suggest(name: str, candidates: Iterable[str], n: int = 3) -> str:
    """Liefert die ähnlichsten Kandidaten als lesbaren Text (für "Meinten Sie ...?").

    Nutzt ``difflib`` (Standardbibliothek) mit einer moderaten Ähnlichkeits-
    schwelle von 0.6 – niedrig genug für typische Tippfehler, hoch genug,
    um keinen Unsinn vorzuschlagen.
    """
    matches = difflib.get_close_matches(name, list(candidates), n=n, cutoff=0.6)
    return " / ".join(f"'{m}'" for m in matches)
