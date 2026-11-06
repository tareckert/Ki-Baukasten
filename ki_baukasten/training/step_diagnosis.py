"""
ki_baukasten.training.step_diagnosis
====================================

**Verständliche Meldung, wenn der allererste Trainingsschritt scheitert.**

Passen Modell, Daten und Paradigma nicht zusammen (z. B. ein MLP auf Token-IDs, zu wenige Ausgänge für die
Klassenzahl, ein Diffusionsmodell im Paradigma ``supervised``), meldet PyTorch tief aus dem Inneren etwas wie
``mat1 and mat2 shapes cannot be multiplied (64x2 and 16x128)``. Diese Datei übersetzt solche Fehler – nur beim
**ersten** Schritt, denn genau dann liegt es fast immer an der Zusammenstellung – in eine ``TrainingError`` mit:

* was gescheitert ist (Originalmeldung, erste Zeile),
* Modell, Paradigma und Form/Datentyp jedes Datenfelds,
* konkreten Hinweisen je Fehlerart.

Die Originalausnahme bleibt als Ursache angehängt (``raise … from exc``), nichts wird verschluckt.
"""

from __future__ import annotations

import re
from typing import Any

import torch

#: Fehlerarten, die beim ersten Schritt fast immer eine unpassende Zusammenstellung bedeuten.
DIAGNOSE_TYPES = (RuntimeError, TypeError, IndexError, KeyError, AttributeError, ValueError)

#: Fehlerarten der Erstschritt-Diagnose: Code → (Muster in der Fehlermeldung, beteiligte Einstellungen).
#: Reihenfolge = Reihenfolge der Hinweise unten; ohne Treffer gilt KB-250.
DIAGNOSIS_CODES: dict[str, tuple[str, tuple[str, ...]]] = {
    "KB-251": ("Datentypen passen nicht (Token-IDs vs. Kommazahlen)", ("model", "data")),
    "KB-252": ("Mehr Klassen/Token als Modell-Ausgänge", ("model.output_dim", "data")),
    "KB-253": ("Formen passen nicht (Ein-/Ausgabegrößen)", ("model.input_dim", "model.output_dim", "data")),
    "KB-254": ("Paradigma ruft das Modell anders auf", ("training.paradigm", "model")),
    "KB-255": ("BatchNorm mit einem Beispiel je Batch", ("training.batch_size", "model")),
    "KB-256": ("Andere Dimensionalität der Daten", ("model", "data")),
    "KB-250": ("Unbekannte Unverträglichkeit beim ersten Schritt", ("model", "training.paradigm", "data")),
}

#: (Muster in der Fehlermeldung, Hinweis) – der erste passende Hinweis wird gezeigt, weitere ergänzen.
_HINTS: list[tuple[str, str]] = [
    (r"must have the same dtype|dtypes match|Long and Float|Float and Long|'indices'.*scalar type|expected scalar type Long",
     "Datentypen passen nicht: Token-IDs (ganze Zahlen) brauchen ein Modell mit Einbettung (z. B. input_type = "
     "'tokens' oder ein Sprachmodell), Messwerte ein Modell für kontinuierliche Eingaben."),
    (r"Target -?\d+ is out of bounds|out of bounds|index \d+ is out of bounds",
     "Die Daten haben mehr Klassen (bzw. Token) als das Modell Ausgänge: output_dim bzw. die letzte Schicht an die "
     "Klassenzahl/Vokabulargröße anpassen (auto_fit_dims = True setzt das automatisch)."),
    (r"shapes cannot be multiplied|size of tensor a .* must match|is invalid for input of size|"
     r"Expected input batch_size|expected input\[|input\.size\(-1\) must be equal|stack expects each tensor",
     "Formen passen nicht: Ein-/Ausgabegrößen des Modells stimmen nicht mit den Daten bzw. der vorigen Schicht "
     "überein. auto_fit_dims = True lässt Größen aus den Daten setzen; bei eigenen Schichten die Breiten prüfen."),
    (r"unexpected keyword argument|missing \d+ required positional argument|has no attribute 'shape'|"
     r"has no attribute 'float'",
     "Das Paradigma ruft das Modell anders auf, als dieses es erwartet – Paradigma, Modell und Daten passen nicht "
     "zusammen (Beispiele: Diffusionsmodell ↔ Paradigma 'diffusion', Encoder-Decoder ↔ 'seq2seq', mehrere "
     "Modalitäten ↔ Fusionsmodell)."),
    (r"Expected more than 1 value per channel",
     "BatchNorm braucht im Training mehr als ein Beispiel je Batch: batch_size erhöhen oder eine andere "
     "Normalisierung (layernorm, groupnorm) wählen."),
    (r"only batches of spatial targets|Expected 3D \(unbatched\) or 4D|Expected \d+D",
     "Die Daten haben eine andere Dimensionalität als das Modell erwartet (z. B. Bilder vs. Tabellen vs. "
     "Sequenzen): ein zum Datentyp passendes Modell bzw. die passende Aufgabe (task) wählen."),
]


def describe_batch(batch: Any, depth: int = 0) -> list[str]:
    """Form und Datentyp jedes Felds eines Batches als Textzeilen."""
    pad = "    " * depth
    if isinstance(batch, torch.Tensor):
        return [f"{pad}{tuple(batch.shape)} {str(batch.dtype).replace('torch.', '')}"]
    if isinstance(batch, dict):
        lines = []
        for key, value in batch.items():
            if isinstance(value, (dict, list, tuple)):
                lines.append(f"{pad}{key}:")
                lines += describe_batch(value, depth + 1)
            else:
                desc = describe_batch(value)[0].strip() if isinstance(value, torch.Tensor) else type(value).__name__
                lines.append(f"{pad}{key}: {desc}")
        return lines
    if isinstance(batch, (list, tuple)):
        lines = []
        for i, value in enumerate(batch[:6]):
            lines += [f"{pad}[{i}] " + line.strip() for line in describe_batch(value)]
        return lines
    return [f"{pad}{type(batch).__name__}"]


def hints_for(message: str) -> list[str]:
    """Passende Hinweise zu einer Fehlermeldung (leer, wenn keiner passt)."""
    return [hint for pattern, hint in _HINTS if re.search(pattern, message, flags=re.IGNORECASE)]


def diagnosis_code(message: str) -> tuple[str, list[str]]:
    """(Code, beteiligte Einstellungen) zu einer Fehlermeldung – erste passende Fehlerart, sonst KB-250."""
    codes = [c for c in DIAGNOSIS_CODES if c != "KB-250"]
    for (pattern, _hint), code in zip(_HINTS, codes):
        if re.search(pattern, message, flags=re.IGNORECASE):
            return code, list(DIAGNOSIS_CODES[code][1])
    return "KB-250", list(DIAGNOSIS_CODES["KB-250"][1])


def first_step_diagnosis(trainer: Any, batch: Any, exc: BaseException) -> str:
    """Meldung für einen gescheiterten ersten Trainingsschritt."""
    first_line = (str(exc).strip().splitlines() or [""])[0][:300]
    model = getattr(trainer.model, "_orig_mod", trainer.model)
    paradigm = getattr(getattr(trainer.cfg, "paradigm", None), "name", "?")
    code, paths = diagnosis_code(str(exc))
    lines = [f"{code} Der erste Trainingsschritt ist gescheitert – Modell, Daten und Paradigma passen so nicht zusammen.",
             f"  Fehlerart: {DIAGNOSIS_CODES[code][0]} · beteiligt: {', '.join(paths)}",
             f"  Fehler: {type(exc).__name__}: {first_line}",
             f"  Modell: {type(model).__name__} · Paradigma: {paradigm}",
             "  Daten im Batch:"]
    lines += ["    " + line for line in describe_batch(batch)[:20]]
    hints = hints_for(str(exc)) or [
        "Zuletzt geänderte Einstellungen prüfen; project.compat() bzw. 'python -m ki_baukasten kompatibel' zeigt "
        "bekannte Unverträglichkeiten."]
    lines.append("  Hinweise:")
    lines += [f"    • {h}" for h in hints]
    lines.append("  (Die vollständige Originalmeldung steht in der Ursache dieser Ausnahme.)")
    return "\n".join(lines)


__all__ = ["DIAGNOSE_TYPES", "DIAGNOSIS_CODES", "describe_batch", "diagnosis_code", "first_step_diagnosis",
           "hints_for"]
