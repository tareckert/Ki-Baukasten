"""
Beispiel 34 – Bausteine für automatische KI-Entwicklung
=======================================================

* Daten direkt aus dem Speicher: Project.from_tensors wählt Vorlage und Größen aus den Formen
* Suchraum automatisch aus den Einstellungs-Beschreibungen (statt fest 4 Einstellungen)
* Unverträglichkeiten vorab – mit Code und betroffener Einstellung, bevor gebaut wird
* train() liefert ein vollständiges Ergebnis (Abbruchgrund, Parameter, MACs, Lernkurve)
* Gewichtsvererbung: ein breiterer Nachkomme startet beim trainierten Elternteil
* Formel-Optimierer (Lion als Formel) und Formel-Normalisierung

Ausführen:  python examples/34_automatische_ki_entwicklung.py
"""

import warnings

import torch

from ki_baukasten import IncompatibleSettingsError, Project
from ki_baukasten.workflow.space import describe_space

warnings.simplefilter("ignore")
LEISE = {"training.verbose": False, "deployment.show_after_training": False, "training.callbacks": [],
         "training.logging.backends": [], "training.max_steps": 80}

# --- 1. Daten aus dem Speicher ---------------------------------------------------------------------------
torch.manual_seed(0)
x = torch.randn(600, 6)
y = (x[:, 0] * x[:, 1] > 0).long() + (x[:, 2] > 0.5).long()          # 3 Klassen
p = Project.from_tensors(x, y, **LEISE)
print(f"Vorlage: {p.config.model.name}, input_dim={p.config.model.args.input_dim}, "
      f"output_dim={p.config.model.args.output_dim}, Aufgabe={p.config.data.args.task}")

# --- 2. Suchraum aus den Beschreibungen ------------------------------------------------------------------
raum = p.search_space(level="fortgeschritten", groups=["struktur", "training"])
print("\n" + "\n".join(describe_space(raum).splitlines()[:8]) + "\n  …")

# --- 3. Unverträglichkeit vorab ------------------------------------------------------------------------
falsch = Project.from_tensors(x, y, **LEISE, **{"training.paradigm": "masked_lm"})
try:
    falsch.train()
except IncompatibleSettingsError as exc:
    print(f"\nVorab erkannt: {exc.code} bei {exc.paths} – gebaut wurde nichts: {falsch.model is None}")

# --- 4. Vollständiges Ergebnis ---------------------------------------------------------------------------
ergebnis = p.train()
print("\n" + ergebnis.summary())

# --- 5. Gewichtsvererbung ------------------------------------------------------------------------------
breiter = Project.from_tensors(x, y, **LEISE, **{"model.hidden_dims": [256, 256, 128]})
print("\n" + str(breiter.morph_from(p)))
print("Nachkomme nach 80 Schritten:", round(breiter.train().final["val_loss"], 4),
      "| Elternteil:", round(ergebnis.final["val_loss"], 4))

# --- 6. Neues per Formel: Lion-Regel und DyT-Normalisierung ----------------------------------------------
formel = Project.from_tensors(x, y, **LEISE, **{
    "training.optimizer": {"name": "formel", "args": {"lr": 1e-3, "m": "beta2 * m + (1 - beta2) * g",
                                                      "rule": "-lr * sign(beta1 * m_prev + (1 - beta1) * g)"}},
    "model.layer.norm": {"name": "formel", "expression": "g * tanh(c * x) + b", "learnable": "c=0.5"}})
r = formel.train()
print(f"\nFormel-Optimierer + Formel-Norm: Verlust {r.curve['start']:.3f} → {r.curve['end']:.3f} ({r.stopped_by})")
